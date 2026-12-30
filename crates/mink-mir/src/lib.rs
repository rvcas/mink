pub mod opt;

use std::collections::{HashMap, HashSet};
use std::fmt::Write;

pub use mink_mono::ExternFuncId;
pub use mink_types::MAX_GC_TRACEABLE_BYTES;
pub use opt::{OptLevel, OptStats, optimize_package, optimize_package_with_level};

use mink_ast::{
    Ast, BinaryOp, ExprId, ExprKind, PatternId, ReceiverKind, StmtId, StmtKind, UnaryOp,
};
use mink_mono::{MonoFuncId, MonoPlan, VtableId};
use mink_sema::{
    BuiltinCall, CaptureSource, ConstValue, FmtArgConv, FmtCallInfo, FmtCallKind, MethodDispatch,
    ReceiverMode, Resolution, ResolvedPattern, TypedPackage,
};
use mink_span::{Interner, PkgId, Span, Symbol, SyntaxContext};
use mink_types::{
    EnumDef, EnumLayout, GlobalId, InterfaceDef, InterfaceId, InterfaceImpl, LayoutCache, LocalId,
    MacroIntrinsic, NewtypeDef, NominalGuardSet, OwnerType, StdIntrinsic, Storage, StructDef, TyId,
    TyKind, TypeArena, TypeLayout, compute_guarded_owners, enum_layout_of, layout_fields_cached,
    layout_of, layout_of_cached, subst::substitute_ty_checked,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockId(pub u32);

impl BlockId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Debug, Clone)]
pub struct MirVtable {
    pub id: VtableId,
    pub name: String,
    pub interface: InterfaceId,
    pub concrete_ty: TyId,
    pub methods: Vec<MonoFuncId>,
    pub super_vtables: Vec<VtableId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutOverflowKind {
    Array,
    Type,
    GoPack,
}

#[derive(Debug, Clone)]
pub struct ArraySizeOverflow {
    pub ty_name: String,
    pub span: Span,
    pub gc_limit: bool,
    pub layout_aborted: bool,
    pub kind: LayoutOverflowKind,
}

#[derive(Debug, Clone)]
pub struct MirGlobal {
    pub id: GlobalId,
    pub pkg: PkgId,
    pub name: String,
    pub link_name: String,
    pub ty: TyId,
    pub layout: TypeLayout,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct MirExternFunc {
    pub id: ExternFuncId,
    pub name: String,
    pub c_link_name: String,
    pub link_libs: Vec<String>,
    pub params: Vec<TyId>,
    pub ret: TyId,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct MirPackage {
    /// Import path per [`PkgId`] (`""` for [`PkgId::ROOT`], e.g. `"util"` or `"std/fmt"`).
    pub pkg_import_paths: Vec<String>,
    pub types: TypeArena,
    pub structs: Vec<StructDef>,
    pub enums: Vec<EnumDef>,
    pub newtypes: Vec<NewtypeDef>,
    pub interfaces: Vec<InterfaceDef>,
    pub impls: Vec<InterfaceImpl>,
    pub vtables: Vec<MirVtable>,
    pub globals: Vec<MirGlobal>,
    /// Reachable `extern "C"` declarations (kept separate from `functions`).
    pub extern_funcs: Vec<MirExternFunc>,
    /// Deduplicated `#[link(name = "...")]` library names across reachable `extern_funcs`.
    pub link_libs: Vec<String>,
    /// Synthetic `fn __mink_pkg_init(owner_tag: u64) -> ()` present iff `!globals.is_empty()`.
    /// Always appended right after user functions so user `MonoFuncId`s never shift.
    pub pkg_init: Option<MonoFuncId>,
    pub functions: Vec<MirFunction>,
    pub assoc_overflows: Vec<Span>,
    pub array_size_overflows: Vec<ArraySizeOverflow>,
}

impl MirPackage {
    pub fn layout_of(&mut self, ty: TyId) -> TypeLayout {
        layout_of(
            ty,
            &mut self.types,
            &self.structs,
            &self.enums,
            &self.newtypes,
            &self.impls,
        )
    }

    pub fn enum_layout_of(&mut self, ty: TyId) -> EnumLayout {
        enum_layout_of(
            ty,
            &mut self.types,
            &self.structs,
            &self.enums,
            &self.newtypes,
            &self.impls,
        )
    }

    pub fn format_ty(&self, ty: TyId) -> String {
        let mut out = String::new();
        let mut truncated = false;
        self.format_ty_into(ty, &mut out, &mut truncated);
        out
    }

    fn format_ty_into(&self, ty: TyId, out: &mut String, truncated: &mut bool) {
        const MAX_DISPLAY_BYTES: usize = 2048;

        if *truncated {
            return;
        }
        if out.len() >= MAX_DISPLAY_BYTES {
            out.push_str("...");
            *truncated = true;
            return;
        }
        match self.types.kind(ty) {
            TyKind::Unit => out.push_str("()"),
            TyKind::Bool => out.push_str("bool"),
            TyKind::Int => out.push_str("int"),
            TyKind::Uint => out.push_str("uint"),
            TyKind::I8 => out.push_str("i8"),
            TyKind::I16 => out.push_str("i16"),
            TyKind::I32 => out.push_str("i32"),
            TyKind::I64 => out.push_str("i64"),
            TyKind::U8 => out.push_str("u8"),
            TyKind::U16 => out.push_str("u16"),
            TyKind::U32 => out.push_str("u32"),
            TyKind::U64 => out.push_str("u64"),
            TyKind::F32 => out.push_str("f32"),
            TyKind::F64 => out.push_str("f64"),
            TyKind::String => out.push_str("string"),
            TyKind::Ast => out.push_str("Ast"),
            TyKind::Ptr(inner) => {
                out.push('*');
                self.format_ty_into(*inner, out, truncated);
            }
            TyKind::Slice(elem) => {
                out.push_str("[]");
                self.format_ty_into(*elem, out, truncated);
            }
            TyKind::Array(elem, len) => {
                let _ = write!(out, "[{len}]");
                self.format_ty_into(*elem, out, truncated);
            }
            TyKind::Map(k, v) => {
                out.push_str("map[");
                self.format_ty_into(*k, out, truncated);
                if *truncated {
                    return;
                }
                out.push(']');
                self.format_ty_into(*v, out, truncated);
            }
            TyKind::Chan(elem) => {
                out.push_str("chan ");
                self.format_ty_into(*elem, out, truncated);
            }
            TyKind::Struct(sid, args) => {
                let _ = write!(out, "struct#{}", sid.0);
                if !args.is_empty() {
                    out.push('[');
                    for (i, &a) in args.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        self.format_ty_into(a, out, truncated);
                        if *truncated {
                            return;
                        }
                    }
                    out.push(']');
                }
            }
            TyKind::Enum(eid, args) => {
                let _ = write!(out, "enum#{}", eid.0);
                if !args.is_empty() {
                    out.push('[');
                    for (i, &a) in args.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        self.format_ty_into(a, out, truncated);
                        if *truncated {
                            return;
                        }
                    }
                    out.push(']');
                }
            }
            TyKind::Newtype(nid, args) => {
                let _ = write!(out, "newtype#{}", nid.0);
                if !args.is_empty() {
                    out.push('[');
                    for (i, &a) in args.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        self.format_ty_into(a, out, truncated);
                        if *truncated {
                            return;
                        }
                    }
                    out.push(']');
                }
            }
            TyKind::Interface(iid) => {
                let _ = write!(out, "interface#{}", iid.0);
            }
            TyKind::Option(inner) => {
                out.push_str("Option[");
                self.format_ty_into(*inner, out, truncated);
                if *truncated {
                    return;
                }
                out.push(']');
            }
            TyKind::Result(ok, err) => {
                out.push_str("Result[");
                self.format_ty_into(*ok, out, truncated);
                if *truncated {
                    return;
                }
                out.push_str(", ");
                self.format_ty_into(*err, out, truncated);
                if *truncated {
                    return;
                }
                out.push(']');
            }
            TyKind::Tuple(elems) => {
                out.push('(');
                for (i, &e) in elems.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    self.format_ty_into(e, out, truncated);
                    if *truncated {
                        return;
                    }
                }
                out.push(')');
            }
            TyKind::Func {
                params,
                ret,
                variadic,
            } => {
                out.push_str("fn(");
                for (i, &p) in params.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    if *variadic && i + 1 == params.len() {
                        out.push_str("...");
                        if let TyKind::Slice(elem) = self.types.kind(p) {
                            self.format_ty_into(*elem, out, truncated);
                        } else {
                            self.format_ty_into(p, out, truncated);
                        }
                    } else {
                        self.format_ty_into(p, out, truncated);
                    }
                    if *truncated {
                        return;
                    }
                }
                out.push(')');
                if *ret != TyId::UNIT {
                    out.push(' ');
                    self.format_ty_into(*ret, out, truncated);
                }
            }
            TyKind::Param(idx, _) => {
                let _ = write!(out, "P{idx}");
            }
            TyKind::Assoc { base, .. } => {
                self.format_ty_into(*base, out, truncated);
                if *truncated {
                    return;
                }
                out.push_str(".Assoc");
            }
            TyKind::IntVar(_) => out.push_str("{integer}"),
            TyKind::FloatVar(_) => out.push_str("{float}"),
            TyKind::TypeVar(_) => out.push('_'),
            TyKind::Error => out.push_str("<error>"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct MirFunction {
    pub id: MonoFuncId,
    pub pkg: PkgId,
    /// `true` for monomorphized generic specializations, default interface methods,
    /// generic closures, and synthetic entry helpers (`__mink_pkg_init`, `__mink_extern_wrap_*`).
    pub is_mono_instance: bool,
    pub name: String,
    pub span: Span,
    pub is_closure: bool,
    pub captures: Vec<LocalId>,
    pub params: Vec<LocalId>,
    pub locals: Vec<MirLocal>,
    pub return_ty: TyId,
    pub blocks: Vec<BasicBlock>,
    pub panic_unwind_bb: Option<BlockId>,
}

#[derive(Debug, Clone)]
pub struct MirLocal {
    pub id: LocalId,
    pub name: String,
    pub ty: TyId,
    pub storage: Storage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projection {
    Deref,
    Field(u32),
    VariantField {
        variant_idx: u32,
        field_idx: u32,
    },
    /// Bounds-checked slice element indexing `slice[index_local]`.
    Index(LocalId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlaceBase {
    Local(LocalId),
    Global(GlobalId),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Place {
    pub base: PlaceBase,
    pub projections: Vec<Projection>,
}

impl Place {
    pub fn local(id: LocalId) -> Self {
        Self {
            base: PlaceBase::Local(id),
            projections: Vec::new(),
        }
    }

    pub fn global(id: GlobalId) -> Self {
        Self {
            base: PlaceBase::Global(id),
            projections: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub stmts: Vec<MirStmt>,
    /// Parallel to `stmts` (strict invariant: `stmt_spans.len() == stmts.len()`).
    pub stmt_spans: Vec<Span>,
    pub term: Terminator,
    pub term_span: Span,
}

impl BasicBlock {
    /// Retains statements matching `keep`, keeping `stmt_spans` in exact lockstep.
    pub fn retain_stmts(&mut self, mut keep: impl FnMut(&MirStmt) -> bool) {
        debug_assert_eq!(self.stmts.len(), self.stmt_spans.len());
        let mut write = 0usize;
        for read in 0..self.stmts.len() {
            if keep(&self.stmts[read]) {
                if write != read {
                    self.stmts.swap(write, read);
                    self.stmt_spans.swap(write, read);
                }
                write += 1;
            }
        }
        self.stmts.truncate(write);
        self.stmt_spans.truncate(write);
    }
}

/// Asserts that every [`BasicBlock`] in `func` maintains `stmt_spans.len() == stmts.len()`.
pub fn assert_func_spans_valid(func: &MirFunction) {
    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        assert_eq!(
            bb.stmts.len(),
            bb.stmt_spans.len(),
            "MIR span invariant violated in `{}` bb{bb_idx}: {} stmts vs {} stmt_spans",
            func.name,
            bb.stmts.len(),
            bb.stmt_spans.len()
        );
    }
}

/// Asserts that every function in `pkg` maintains parallel `stmt_spans` length invariants.
pub fn assert_package_spans_valid(pkg: &MirPackage) {
    for func in &pkg.functions {
        assert_func_spans_valid(func);
    }
}

#[derive(Debug, Clone)]
pub enum GoTarget {
    Direct(MonoFuncId),
    Dynamic {
        receiver: Operand,
        interface: InterfaceId,
        method_idx: u32,
    },
    Indirect {
        callee: Operand,
        ret_ty: TyId,
    },
}

#[derive(Debug, Clone)]
pub enum MirSelectCase {
    Recv {
        chan: Operand,
        elem_ty: TyId,
        dst: Option<LocalId>,
    },
    Send {
        chan: Operand,
        value: Operand,
        elem_ty: TyId,
    },
}

#[derive(Debug, Clone)]
pub enum MirStmt {
    HeapAlloc {
        dst: LocalId,
        layout: TypeLayout,
    },
    Assign {
        dst: Place,
        rvalue: Rvalue,
    },
    MapSet {
        map: Operand,
        key: Operand,
        key_ty: TyId,
        val: Operand,
        val_ty: TyId,
    },
    MapDelete {
        map: Operand,
        key: Operand,
        key_ty: TyId,
    },
    MapSnapshot {
        map: Operand,
        keys_dst: LocalId,
        vals_dst: Option<LocalId>,
    },
    GoSpawn {
        target: GoTarget,
        args: Vec<Operand>,
        arg_tys: Vec<TyId>,
    },
    ChanSend {
        chan: Operand,
        value: Operand,
        elem_ty: TyId,
    },
    ChanClose {
        chan: Operand,
    },
    GcCollect,
    PanicLeave,
    PanicRethrow,
    MacroIntrinsicVoid {
        kind: MacroIntrinsic,
        args: Vec<Operand>,
    },
    StdIntrinsicVoid {
        kind: StdIntrinsic,
        args: Vec<Operand>,
    },
    /// Registers a pointer-bearing package global slot with the GC under `owner_tag`
    /// (`0` for AOT; unique non-zero tag per `JitProgram` for `Drop` unregistration).
    RegisterGlobal {
        global: GlobalId,
        owner_tag: Operand,
    },
}

#[derive(Debug, Clone)]
pub enum Rvalue {
    Use(Operand),
    ZeroInit,
    Unary {
        op: UnaryOp,
        operand: Operand,
    },
    Binary {
        op: BinaryOp,
        lhs: Operand,
        rhs: Operand,
    },
    Cast {
        operand: Operand,
        src_ty: TyId,
        dst_ty: TyId,
    },
    AddrOf(Place),
    Aggregate(Vec<Operand>),
    ArrayRepeat {
        elem: Operand,
        elem_ty: TyId,
        len: u64,
    },
    EnumInit {
        variant_idx: u32,
        fields: Vec<Operand>,
    },
    EnumTag(Operand),
    /// Packs a concrete value (heap-boxed when `!via_ptr`) or pointer (`via_ptr`) together
    /// with its static vtable pointer into a 16-byte interface fat pointer.
    MakeInterface {
        vtable: VtableId,
        value: Operand,
        value_ty: TyId,
        via_ptr: bool,
    },
    /// O(1) fat-pointer upcast from subinterface `src_interface` to transitive superinterface
    /// `target_interface` by loading `*(old_vtable + (own_methods + super_slot) * 8)`.
    UpcastInterface {
        src: Operand,
        src_interface: InterfaceId,
        target_interface: InterfaceId,
        super_slot: u32,
    },
    MakeClosure {
        func: MonoFuncId,
        captures: Vec<Operand>,
    },
    MakeFnValue {
        func: MonoFuncId,
    },
    Recover,
    StrLit(String),
    StrConcat {
        lhs: Operand,
        rhs: Operand,
    },
    StrEq {
        lhs: Operand,
        rhs: Operand,
        invert: bool,
    },
    StrIndex {
        base: Operand,
        index: Operand,
    },
    StrDecodeRune {
        base: Operand,
        offset: Operand,
    },
    StrFromRune {
        rune: Operand,
        src_ty: TyId,
    },
    StrToBytes(Operand),
    BytesToStr(Operand),
    StrToRunes(Operand),
    RunesToStr(Operand),
    SliceAlloc {
        elem_ty: TyId,
        cap: Operand,
    },
    SliceAppend {
        slice: Operand,
        elem: Operand,
        elem_ty: TyId,
    },
    SliceSub {
        base: Operand,
        base_ty: TyId,
        low: Option<Operand>,
        high: Option<Operand>,
    },
    Len {
        target: Operand,
        target_ty: TyId,
    },
    Cap {
        target: Operand,
        target_ty: TyId,
    },
    MapNew {
        key_ty: TyId,
        val_ty: TyId,
    },
    MapGet {
        map: Operand,
        key: Operand,
        key_ty: TyId,
        val_ty: TyId,
    },
    ChanNew {
        elem_ty: TyId,
        cap: Operand,
    },
    ChanRecv {
        chan: Operand,
        elem_ty: TyId,
    },
    Select {
        cases: Vec<MirSelectCase>,
        has_default: bool,
    },
    MacroIntrinsic {
        kind: MacroIntrinsic,
        args: Vec<Operand>,
    },
    StdIntrinsic {
        kind: StdIntrinsic,
        args: Vec<Operand>,
    },
}

#[derive(Debug, Clone)]
pub enum Operand {
    Place(Place),
    ConstInt(i64, TyId),
    ConstFloat(u64, TyId),
    ConstBool(bool),
}

#[derive(Debug, Clone)]
pub enum Terminator {
    Goto(BlockId),
    Branch {
        cond: Operand,
        then_bb: BlockId,
        else_bb: BlockId,
    },
    Call {
        callee: MonoFuncId,
        args: Vec<Operand>,
        dst: Option<LocalId>,
        next: BlockId,
    },
    /// Indirect call through a 16-byte `fn(...)` fat pointer `{ fn_ptr, env_ptr }`.
    CallIndirect {
        callee: Operand,
        args: Vec<Operand>,
        param_tys: Vec<TyId>,
        ret_ty: TyId,
        dst: Option<LocalId>,
        next: BlockId,
    },
    /// Dynamic fat-pointer interface method call through the receiver's vtable.
    VtableCall {
        receiver: Operand,
        interface: InterfaceId,
        method_idx: u32,
        args: Vec<Operand>,
        dst: Option<LocalId>,
        next: BlockId,
    },
    /// Foreign C ABI call (`extern "C"`) with GC syscall guard.
    CallExtern {
        callee: ExternFuncId,
        args: Vec<Operand>,
        dst: Option<LocalId>,
        next: BlockId,
    },
    PanicRaise {
        msg: Operand,
    },
    Return(Option<Operand>),
    Unreachable,
}

#[derive(Clone)]
enum DeferTarget {
    Direct(MonoFuncId),
    Extern(ExternFuncId),
    Dynamic {
        interface: InterfaceId,
        method_idx: u32,
    },
    Indirect {
        callee_local: LocalId,
        param_tys: Vec<TyId>,
        ret_ty: TyId,
    },
}

struct DeferSlot {
    active_flag: LocalId,
    target: DeferTarget,
    arg_locals: Vec<LocalId>,
    span: Span,
}

/// Lowers a monomorphized Mink package into a fully concrete, typed CFG mid-level IR.
pub fn lower_package(
    ast: &Ast,
    typed: &TypedPackage,
    plan: &MonoPlan,
    interner: &Interner,
) -> MirPackage {
    let mut types = typed.types.clone();
    types.precompute_newtype_peels(&typed.newtypes, &typed.impls);

    let vtables: Vec<MirVtable> = plan
        .vtables
        .iter()
        .map(|v| MirVtable {
            id: v.id,
            name: v.name.clone(),
            interface: v.interface,
            concrete_ty: v.concrete_ty,
            methods: v.methods.clone(),
            super_vtables: v.super_vtables.clone(),
        })
        .collect();

    let mut assoc_overflows: Vec<Span> = Vec::new();
    let mut validator = NominalValidator {
        guards: compute_guarded_owners(&types, &typed.structs, &typed.enums, &typed.newtypes),
        ..NominalValidator::default()
    };
    let mut extern_funcs: Vec<MirExternFunc> = Vec::with_capacity(plan.extern_funcs.len());
    for mef in &plan.extern_funcs {
        for &pty in &mef.params {
            validator.validate(&mut types, typed, pty, mef.span, &mut assoc_overflows);
            types.precompute_newtype_peels(&typed.newtypes, &typed.impls);
            types.ensure_newtype_peels_deep(pty, &typed.newtypes, &typed.impls);
        }
        validator.validate(
            &mut types,
            typed,
            mef.return_ty,
            mef.span,
            &mut assoc_overflows,
        );
        types.precompute_newtype_peels(&typed.newtypes, &typed.impls);
        types.ensure_newtype_peels_deep(mef.return_ty, &typed.newtypes, &typed.impls);
        extern_funcs.push(MirExternFunc {
            id: mef.id,
            name: mef.name.clone(),
            c_link_name: mef.c_link_name.clone(),
            link_libs: mef.link_libs.clone(),
            params: mef.params.clone(),
            ret: mef.return_ty,
            span: mef.span,
        });
    }
    let link_libs = plan.link_libs.clone();
    let base_wrapper_id = plan.functions.len() + usize::from(!plan.global_init_order.is_empty());
    let mut extern_wrapper_ids: Vec<Option<MonoFuncId>> = vec![None; extern_funcs.len()];
    for (slot, &ext_id) in plan.extern_wrappers_needed.iter().enumerate() {
        extern_wrapper_ids[ext_id.index()] = Some(MonoFuncId((base_wrapper_id + slot) as u32));
    }

    let mut functions = Vec::with_capacity(
        plan.functions.len()
            + usize::from(!plan.global_init_order.is_empty())
            + plan.extern_wrappers_needed.len(),
    );
    for mono in &plan.functions {
        let sig = &typed.functions[mono.orig_func.index()];
        let has_recv = !matches!(sig.receiver, ReceiverKind::None);
        let mut fn_overflowed = false;
        let (concrete_return_ty, ret_ov) =
            substitute_ty_checked(&mut types, sig.return_ty, &mono.type_args, &typed.impls);
        if ret_ov {
            if !assoc_overflows.contains(&sig.return_span) {
                assoc_overflows.push(sig.return_span);
            }
            fn_overflowed = true;
        } else if validator.validate(
            &mut types,
            typed,
            concrete_return_ty,
            sig.return_span,
            &mut assoc_overflows,
        ) {
            fn_overflowed = true;
        }
        types.precompute_newtype_peels(&typed.newtypes, &typed.impls);
        types.ensure_newtype_peels_deep(concrete_return_ty, &typed.newtypes, &typed.impls);

        let mut locals: Vec<MirLocal> = Vec::with_capacity(typed.func_locals[sig.id.index()].len());
        for (idx, l) in typed.func_locals[sig.id.index()].iter().enumerate() {
            let name = if has_recv && idx == 0 {
                "self".to_owned()
            } else {
                interner.resolve(l.name).to_owned()
            };
            let (concrete_ty, loc_ov) =
                substitute_ty_checked(&mut types, l.ty, &mono.type_args, &typed.impls);
            if loc_ov {
                if !assoc_overflows.contains(&l.span) {
                    assoc_overflows.push(l.span);
                }
                fn_overflowed = true;
            } else if validator.validate(
                &mut types,
                typed,
                concrete_ty,
                l.span,
                &mut assoc_overflows,
            ) {
                fn_overflowed = true;
            }
            types.precompute_newtype_peels(&typed.newtypes, &typed.impls);
            types.ensure_newtype_peels_deep(concrete_ty, &typed.newtypes, &typed.impls);
            let storage = match l.storage {
                Storage::Heap => Storage::Heap,
                Storage::Stack => Storage::Stack,
                Storage::Register => {
                    if types.is_aggregate(concrete_ty) {
                        Storage::Stack
                    } else {
                        Storage::Register
                    }
                }
            };
            locals.push(MirLocal {
                id: l.id,
                name,
                ty: concrete_ty,
                storage,
            });
        }
        if fn_overflowed {
            continue;
        }
        let param_count = sig.total_param_count();
        let params: Vec<LocalId> = (0..param_count).map(|i| LocalId(i as u32)).collect();
        let captures: Vec<LocalId> = sig.captures.iter().map(|c| c.local_in_closure).collect();

        let body = sig.body.expect("non-extern function missing body");
        let mut defer_stmts = Vec::new();
        collect_defer_stmts(ast, body, &mut defer_stmts);

        let fn_span = sig.name_span.or(ast.stmt_span(body));
        let end_span = ast.stmt_span(body).end_point().or(fn_span);

        let mut builder = FnBuilder {
            ast,
            typed,
            plan,
            extern_wrapper_ids: &extern_wrapper_ids,
            interner,
            orig_func: Some(mono.orig_func),
            mono_id: mono.id,
            type_args: &mono.type_args,
            types: &mut types,
            return_ty: concrete_return_ty,
            locals: &mut locals,
            blocks: Vec::new(),
            current: BlockId(0),
            current_span: fn_span,
            loop_stack: Vec::new(),
            defers: Vec::new(),
            defer_stmt_to_slot: HashMap::new(),
            assoc_overflows: &mut assoc_overflows,
            validator: &mut validator,
        };
        builder.new_block(); // entry bb0

        for stmt_id in defer_stmts {
            builder.register_defer_slot(stmt_id);
        }

        builder.lower_stmt(body);

        builder.with_span(end_span, |builder| {
            if !builder.is_terminated(builder.current) {
                if builder.types.peel_newtype(concrete_return_ty) == TyId::UNIT {
                    builder.emit_return(None);
                } else {
                    builder.terminate(Terminator::Unreachable);
                }
            }
        });

        let panic_unwind_bb = if builder.defers.is_empty() {
            None
        } else {
            let unwind_bb = builder.new_block();
            builder.current = unwind_bb;
            builder.with_span(end_span, |builder| {
                builder.emit_defer_chain();
                builder.push_stmt(MirStmt::PanicRethrow);
                if builder.types.peel_newtype(concrete_return_ty) == TyId::UNIT {
                    builder.terminate(Terminator::Return(None));
                } else {
                    let zero_ret = builder.new_temp(concrete_return_ty);
                    builder.push_stmt(MirStmt::Assign {
                        dst: Place::local(zero_ret),
                        rvalue: Rvalue::ZeroInit,
                    });
                    builder.terminate(Terminator::Return(Some(Operand::Place(Place::local(
                        zero_ret,
                    )))));
                }
            });
            Some(unwind_bb)
        };

        let blocks = builder.blocks;
        functions.push(MirFunction {
            id: mono.id,
            pkg: sig.pkg,
            is_mono_instance: !mono.type_args.is_empty(),
            name: mono.link_name.clone(),
            span: fn_span,
            is_closure: sig.is_closure,
            captures,
            params,
            locals,
            return_ty: concrete_return_ty,
            blocks,
            panic_unwind_bb,
        });
    }

    // Build package globals table and validate their types.
    let mut globals: Vec<MirGlobal> = Vec::with_capacity(plan.globals.len());
    for mg in &plan.globals {
        validator.validate(&mut types, typed, mg.ty, mg.span, &mut assoc_overflows);
        types.precompute_newtype_peels(&typed.newtypes, &typed.impls);
        types.ensure_newtype_peels_deep(mg.ty, &typed.newtypes, &typed.impls);
        let orig_global = &typed.globals[mg.orig_global.index()];
        let raw_name = interner.resolve(orig_global.name).to_owned();
        globals.push(MirGlobal {
            id: mg.id,
            pkg: orig_global.pkg,
            name: raw_name,
            link_name: mg.link_name.clone(),
            ty: mg.ty,
            layout: TypeLayout::default(),
            span: mg.span,
        });
    }

    // Synthesize `fn __mink_pkg_init(owner_tag: u64) -> ()` iff `!plan.global_init_order.is_empty()`.
    // Appended at the end of `functions` so user `MonoFuncId` indices never shift.
    let mut pkg_init: Option<MonoFuncId> = None;
    if !plan.global_init_order.is_empty() && assoc_overflows.is_empty() {
        let init_id = MonoFuncId(functions.len() as u32);
        pkg_init = Some(init_id);
        let mut init_locals = vec![MirLocal {
            id: LocalId(0),
            name: "owner_tag".to_owned(),
            ty: TyId::U64,
            storage: Storage::Register,
        }];
        let init_params = vec![LocalId(0)];
        let init_span = globals.first().map(|g| g.span).unwrap_or(Span::DUMMY);
        let mut builder = FnBuilder {
            ast,
            typed,
            plan,
            extern_wrapper_ids: &extern_wrapper_ids,
            interner,
            orig_func: None,
            mono_id: mink_mono::GLOBAL_INIT_MONO_ID,
            type_args: &[],
            types: &mut types,
            return_ty: TyId::UNIT,
            locals: &mut init_locals,
            blocks: Vec::new(),
            current: BlockId(0),
            current_span: init_span,
            loop_stack: Vec::new(),
            defers: Vec::new(),
            defer_stmt_to_slot: HashMap::new(),
            assoc_overflows: &mut assoc_overflows,
            validator: &mut validator,
        };
        builder.new_block(); // entry bb0

        // Register all globals first (pure-scalar globals are pruned after layout validation below)
        // so GC can trace every initialized global even if a later global's initializer triggers GC.
        for &gid in &plan.global_init_order {
            let gspan = globals[gid.index()].span;
            builder.with_span(gspan, |builder| {
                builder.push_stmt(MirStmt::RegisterGlobal {
                    global: gid,
                    owner_tag: Operand::Place(Place::local(LocalId(0))),
                });
            });
        }
        // Lower each global's initializer in topological order.
        for &gid in &plan.global_init_order {
            if !builder.is_terminated(builder.current) {
                let gspan = globals[gid.index()].span;
                let init_expr = plan.globals[gid.index()].init;
                builder.with_span(gspan, |builder| {
                    builder.lower_expr_into(init_expr, Place::global(gid));
                });
            }
        }
        if !builder.is_terminated(builder.current) {
            builder.emit_return(None);
        }
        let blocks = builder.blocks;
        functions.push(MirFunction {
            id: init_id,
            pkg: PkgId::ROOT,
            is_mono_instance: true,
            name: "__mink_pkg_init".to_owned(),
            span: init_span,
            is_closure: false,
            captures: Vec::new(),
            params: init_params,
            locals: init_locals,
            return_ty: TyId::UNIT,
            blocks,
            panic_unwind_bb: None,
        });
    }

    // Synthesize on-demand 2-block wrappers for `extern "C"` functions referenced as
    // first-class `fn` values or spawned via `go c_fn(...)`.
    if assoc_overflows.is_empty() {
        for &ext_id in &plan.extern_wrappers_needed {
            let ext = &extern_funcs[ext_id.index()];
            let wrap_id = MonoFuncId(functions.len() as u32);
            debug_assert_eq!(extern_wrapper_ids[ext_id.index()], Some(wrap_id));
            let mut wrap_locals = Vec::with_capacity(ext.params.len() + 1);
            let mut wrap_params = Vec::with_capacity(ext.params.len());
            let mut call_args = Vec::with_capacity(ext.params.len());
            for (i, &pty) in ext.params.iter().enumerate() {
                let lid = LocalId(i as u32);
                wrap_params.push(lid);
                wrap_locals.push(MirLocal {
                    id: lid,
                    name: format!("_p{i}"),
                    ty: pty,
                    storage: Storage::Register,
                });
                call_args.push(Operand::Place(Place::local(lid)));
            }
            let ret_local = if types.peel_newtype(ext.ret) == TyId::UNIT {
                None
            } else {
                let lid = LocalId(wrap_locals.len() as u32);
                wrap_locals.push(MirLocal {
                    id: lid,
                    name: "_ret".to_owned(),
                    ty: ext.ret,
                    storage: Storage::Register,
                });
                Some(lid)
            };
            let bb0 = BasicBlock {
                stmts: Vec::new(),
                stmt_spans: Vec::new(),
                term: Terminator::CallExtern {
                    callee: ext_id,
                    args: call_args,
                    dst: ret_local,
                    next: BlockId(1),
                },
                term_span: ext.span,
            };
            let bb1 = BasicBlock {
                stmts: Vec::new(),
                stmt_spans: Vec::new(),
                term: Terminator::Return(ret_local.map(|l| Operand::Place(Place::local(l)))),
                term_span: ext.span,
            };
            let orig_link_name =
                &typed.functions[plan.extern_funcs[ext_id.index()].orig_func.index()].link_name;
            functions.push(MirFunction {
                id: wrap_id,
                pkg: PkgId::ROOT,
                is_mono_instance: true,
                name: format!("__mink_extern_wrap_{orig_link_name}"),
                span: ext.span,
                is_closure: false,
                captures: Vec::new(),
                params: wrap_params,
                locals: wrap_locals,
                return_ty: ext.ret,
                blocks: vec![bb0, bb1],
                panic_unwind_bb: None,
            });
        }
    }

    // Exhaustive end-of-lower_package closure sweep: every `TyId` and `InterfaceId`
    // reachable from any lowered vtable, global, or function (return_ty, locals, statements,
    // rvalues, terminators, operands) is validated through Tarjan-SCC `NominalValidator`
    // so downstream `mink-codegen` layout queries can never encounter an unchecked overflow.
    for v in &vtables {
        let vspan = typed.interfaces[v.interface.index()].name_span;
        validator.validate(
            &mut types,
            typed,
            v.concrete_ty,
            vspan,
            &mut assoc_overflows,
        );
        let iface_ty = types.interface_ty(v.interface);
        validator.validate(&mut types, typed, iface_ty, vspan, &mut assoc_overflows);
    }
    for g in &globals {
        validator.validate(&mut types, typed, g.ty, g.span, &mut assoc_overflows);
    }
    for func in &functions {
        let fspan = if Some(func.id) == pkg_init || func.id.index() >= plan.functions.len() {
            let span = func.span;
            validator.validate(
                &mut types,
                typed,
                func.return_ty,
                span,
                &mut assoc_overflows,
            );
            for l in &func.locals {
                validator.validate(&mut types, typed, l.ty, span, &mut assoc_overflows);
            }
            span
        } else {
            let orig_func = plan.functions[func.id.index()].orig_func;
            let orig_sig = &typed.functions[orig_func.index()];
            let orig_locals = &typed.func_locals[orig_func.index()];
            let fspan = orig_sig.name_span;
            validator.validate(
                &mut types,
                typed,
                func.return_ty,
                orig_sig.return_span,
                &mut assoc_overflows,
            );
            for l in &func.locals {
                let lspan = orig_locals
                    .get(l.id.index())
                    .map(|ol| ol.span)
                    .unwrap_or(fspan);
                validator.validate(&mut types, typed, l.ty, lspan, &mut assoc_overflows);
            }
            fspan
        };
        let mut sweep_ctx = SweepCtx {
            func_locals: &func.locals,
            globals: &globals,
            validator: &mut validator,
            types: &mut types,
            typed,
            span: fspan,
            assoc_overflows: &mut assoc_overflows,
        };
        for bb in &func.blocks {
            for stmt in &bb.stmts {
                sweep_stmt(&mut sweep_ctx, stmt);
            }
            sweep_terminator(&mut sweep_ctx, &bb.term);
        }
    }

    types.precompute_newtype_peels(&typed.newtypes, &typed.impls);

    let mut array_size_overflows: Vec<ArraySizeOverflow> = Vec::new();
    if assoc_overflows.is_empty() {
        validate_seen_layouts(
            &validator.seen_compounds,
            &validator.seen_go_packs,
            &mut types,
            typed,
            interner,
            &mut assoc_overflows,
            &mut array_size_overflows,
        );
    }

    types.precompute_newtype_peels(&typed.newtypes, &typed.impls);
    for &(ty, _) in &validator.seen_compounds {
        types.ensure_newtype_peels_deep(ty, &typed.newtypes, &typed.impls);
    }

    // Finalize concrete global layouts and prune `RegisterGlobal` for non-pointer globals.
    if assoc_overflows.is_empty() && array_size_overflows.is_empty() && !globals.is_empty() {
        let mut layout_cache = LayoutCache::new();
        for g in &mut globals {
            g.layout = layout_of_cached(
                g.ty,
                &mut types,
                &typed.structs,
                &typed.enums,
                &typed.newtypes,
                &typed.impls,
                &mut layout_cache,
            );
        }
        if let Some(init_id) = pkg_init
            && let Some(bb0) = functions[init_id.index()].blocks.first_mut()
        {
            bb0.retain_stmts(|stmt| {
                if let MirStmt::RegisterGlobal { global, .. } = stmt {
                    globals[global.index()].layout.has_pointers()
                } else {
                    true
                }
            });
        }
    }

    let pkg = MirPackage {
        pkg_import_paths: ast.packages.iter().map(|p| p.import_path.clone()).collect(),
        types,
        structs: typed.structs.clone(),
        enums: typed.enums.clone(),
        newtypes: typed.newtypes.clone(),
        interfaces: typed.interfaces.clone(),
        impls: typed.impls.clone(),
        vtables,
        globals,
        extern_funcs,
        link_libs,
        pkg_init,
        functions,
        assoc_overflows,
        array_size_overflows,
    };
    #[cfg(debug_assertions)]
    assert_package_spans_valid(&pkg);
    pkg
}

fn mir_ty_is_concrete_cached(
    types: &TypeArena,
    root: TyId,
    memo: &mut HashMap<TyId, bool>,
) -> bool {
    if let Some(&res) = memo.get(&root) {
        return res;
    }
    let mut stack: Vec<(TyId, bool)> = vec![(root, false)];
    let mut in_stack: HashSet<TyId> = HashSet::new();
    while let Some((ty, expanded)) = stack.pop() {
        if memo.contains_key(&ty) {
            continue;
        }
        if !expanded {
            if !in_stack.insert(ty) {
                continue;
            }
            match types.kind(ty) {
                TyKind::Param(_, _)
                | TyKind::Assoc { .. }
                | TyKind::TypeVar(_)
                | TyKind::IntVar(_)
                | TyKind::FloatVar(_)
                | TyKind::Error => {
                    in_stack.remove(&ty);
                    memo.insert(ty, false);
                }
                TyKind::Ptr(e)
                | TyKind::Slice(e)
                | TyKind::Array(e, _)
                | TyKind::Chan(e)
                | TyKind::Option(e) => {
                    stack.push((ty, true));
                    if !memo.contains_key(e) && !in_stack.contains(e) {
                        stack.push((*e, false));
                    }
                }
                TyKind::Map(k, v) | TyKind::Result(k, v) => {
                    stack.push((ty, true));
                    if !memo.contains_key(k) && !in_stack.contains(k) {
                        stack.push((*k, false));
                    }
                    if !memo.contains_key(v) && !in_stack.contains(v) {
                        stack.push((*v, false));
                    }
                }
                TyKind::Struct(_, args)
                | TyKind::Enum(_, args)
                | TyKind::Newtype(_, args)
                | TyKind::Tuple(args) => {
                    if args.is_empty() {
                        in_stack.remove(&ty);
                        memo.insert(ty, true);
                    } else {
                        stack.push((ty, true));
                        for &a in args {
                            if !memo.contains_key(&a) && !in_stack.contains(&a) {
                                stack.push((a, false));
                            }
                        }
                    }
                }
                TyKind::Func { params, ret, .. } => {
                    stack.push((ty, true));
                    if !memo.contains_key(ret) && !in_stack.contains(ret) {
                        stack.push((*ret, false));
                    }
                    for &p in params {
                        if !memo.contains_key(&p) && !in_stack.contains(&p) {
                            stack.push((p, false));
                        }
                    }
                }
                TyKind::Unit
                | TyKind::Bool
                | TyKind::Int
                | TyKind::Uint
                | TyKind::I8
                | TyKind::I16
                | TyKind::I32
                | TyKind::I64
                | TyKind::U8
                | TyKind::U16
                | TyKind::U32
                | TyKind::U64
                | TyKind::F32
                | TyKind::F64
                | TyKind::String
                | TyKind::Ast
                | TyKind::Interface(_) => {
                    in_stack.remove(&ty);
                    memo.insert(ty, true);
                }
            }
        } else {
            in_stack.remove(&ty);
            let concrete = match types.kind(ty) {
                TyKind::Ptr(e)
                | TyKind::Slice(e)
                | TyKind::Array(e, _)
                | TyKind::Chan(e)
                | TyKind::Option(e) => memo.get(e).copied().unwrap_or(true),
                TyKind::Map(k, v) | TyKind::Result(k, v) => {
                    memo.get(k).copied().unwrap_or(true) && memo.get(v).copied().unwrap_or(true)
                }
                TyKind::Struct(_, args)
                | TyKind::Enum(_, args)
                | TyKind::Newtype(_, args)
                | TyKind::Tuple(args) => args.iter().all(|a| memo.get(a).copied().unwrap_or(true)),
                TyKind::Func { params, ret, .. } => {
                    params.iter().all(|p| memo.get(p).copied().unwrap_or(true))
                        && memo.get(ret).copied().unwrap_or(true)
                }
                _ => true,
            };
            memo.insert(ty, concrete);
        }
    }
    memo.get(&root).copied().unwrap_or(true)
}

#[allow(clippy::too_many_arguments)]
fn validate_seen_layouts(
    seen_compounds: &[(TyId, Span)],
    seen_go_packs: &[(Vec<TyId>, Span)],
    types: &mut TypeArena,
    typed: &TypedPackage,
    interner: &Interner,
    assoc_overflows: &mut Vec<Span>,
    out: &mut Vec<ArraySizeOverflow>,
) {
    let mut layout_cache = LayoutCache::new();
    let mut concrete_memo: HashMap<TyId, bool> = HashMap::new();
    let mut bad_tys: HashSet<TyId> = HashSet::new();

    for &(ty, span) in seen_compounds {
        if !mir_ty_is_concrete_cached(types, ty, &mut concrete_memo) {
            continue;
        }
        let layout = layout_of_cached(
            ty,
            types,
            &typed.structs,
            &typed.enums,
            &typed.newtypes,
            &typed.impls,
            &mut layout_cache,
        );
        if layout.size_overflowed || layout.gc_bitmap_truncated || layout.layout_aborted {
            bad_tys.insert(ty);
            if !layout.size_overflowed && !layout.gc_bitmap_truncated && layout.assoc_overflowed {
                assoc_overflows.push(span);
                continue;
            }
            let kind = if matches!(types.kind(ty), TyKind::Array(_, _)) {
                LayoutOverflowKind::Array
            } else {
                LayoutOverflowKind::Type
            };
            let ty_name = types.display(
                ty,
                &typed.structs,
                &typed.enums,
                &typed.newtypes,
                &typed.interfaces,
                interner,
            );
            out.push(ArraySizeOverflow {
                ty_name,
                span,
                gc_limit: !layout.size_overflowed && layout.gc_bitmap_truncated,
                layout_aborted: !layout.size_overflowed
                    && !layout.gc_bitmap_truncated
                    && layout.layout_aborted,
                kind,
            });
        }
    }

    let mut seen_bad_packs: HashSet<(Vec<TyId>, Span)> = HashSet::new();
    for (full_tys, span) in seen_go_packs {
        if full_tys.iter().any(|&t| {
            bad_tys.contains(&t) || !mir_ty_is_concrete_cached(types, t, &mut concrete_memo)
        }) {
            continue;
        }
        let pack_layout = layout_fields_cached(
            full_tys,
            types,
            &typed.structs,
            &typed.enums,
            &typed.newtypes,
            &typed.impls,
            &mut layout_cache,
        );
        if (pack_layout.size_overflowed
            || pack_layout.gc_bitmap_truncated
            || pack_layout.layout_aborted)
            && seen_bad_packs.insert((full_tys.clone(), *span))
        {
            if !pack_layout.size_overflowed
                && !pack_layout.gc_bitmap_truncated
                && pack_layout.assoc_overflowed
            {
                assoc_overflows.push(*span);
                continue;
            }
            let ty_name = format!(
                "({})",
                full_tys
                    .iter()
                    .map(|&t| {
                        types.display(
                            t,
                            &typed.structs,
                            &typed.enums,
                            &typed.newtypes,
                            &typed.interfaces,
                            interner,
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            out.push(ArraySizeOverflow {
                ty_name,
                span: *span,
                gc_limit: !pack_layout.size_overflowed && pack_layout.gc_bitmap_truncated,
                layout_aborted: !pack_layout.size_overflowed
                    && !pack_layout.gc_bitmap_truncated
                    && pack_layout.layout_aborted,
                kind: LayoutOverflowKind::GoPack,
            });
        }
    }
}

const MAX_BY_VALUE_ASSOC_DEPTH: usize = 64;
const MAX_BY_VALUE_ASSOC_STEPS: usize = 1024;
const MAX_BY_VALUE_NON_SHRINKING_DEPTH: usize = 64;

/// Exact set of active `owner_stack_depth` indices on which a Phase-2 DFS subtree truncated.
/// Inline `u64` fast path handles depths `0..64` with zero heap allocation; `extra` handles `>= 64`.
#[derive(Clone, Default, PartialEq, Eq)]
struct TruncSet {
    inline: u64,
    extra: Vec<u64>,
}

impl TruncSet {
    #[inline]
    fn singleton(depth: usize) -> Self {
        let mut s = Self::default();
        s.insert(depth);
        s
    }

    #[inline]
    fn insert(&mut self, depth: usize) {
        if depth < 64 {
            self.inline |= 1u64 << depth;
        } else {
            let word = (depth / 64) - 1;
            let bit = depth % 64;
            if word >= self.extra.len() {
                self.extra.resize(word + 1, 0);
            }
            self.extra[word] |= 1u64 << bit;
        }
    }

    #[inline]
    fn union_with(&mut self, other: &Self) {
        self.inline |= other.inline;
        if !other.extra.is_empty() {
            if other.extra.len() > self.extra.len() {
                self.extra.resize(other.extra.len(), 0);
            }
            for (dst, &src) in self.extra.iter_mut().zip(&other.extra) {
                *dst |= src;
            }
        }
    }

    #[inline]
    fn clear_at_or_above(&mut self, depth: usize) {
        if depth == 0 {
            self.inline = 0;
            self.extra.clear();
        } else if depth < 64 {
            self.inline &= (1u64 << depth) - 1;
            self.extra.clear();
        } else {
            let word = (depth / 64) - 1;
            let bit = depth % 64;
            if word < self.extra.len() {
                if bit == 0 {
                    self.extra.truncate(word);
                } else {
                    self.extra[word] &= (1u64 << bit) - 1;
                    self.extra.truncate(word + 1);
                }
            }
            while self.extra.last() == Some(&0) {
                self.extra.pop();
            }
        }
    }

    #[inline]
    fn highest_bit(&self) -> Option<usize> {
        for (idx, &w) in self.extra.iter().enumerate().rev() {
            if w != 0 {
                let bit = 63 - (w.leading_zeros() as usize);
                return Some((idx + 1) * 64 + bit);
            }
        }
        if self.inline != 0 {
            Some(63 - (self.inline.leading_zeros() as usize))
        } else {
            None
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.inline == 0 && self.extra.iter().all(|&w| w == 0)
    }

    #[inline]
    fn clear(&mut self) {
        self.inline = 0;
        self.extra.clear();
    }
}

#[derive(Clone, Copy)]
enum ByValMemo {
    /// Context-independently overflows (local `substitute_ty_checked` overflow,
    /// 0-indirection by-value cycle, or root-level depth/step cap).
    Overflow,
    /// Clean finite 0-indirection DAG with exact maximum count of `TyKind::Assoc`-containing
    /// field/variant crossings along any 0-indirection path starting at `ty`.
    Clean { max_assoc_depth: usize },
}

#[derive(Clone, Copy)]
struct ByValRes {
    ov: bool,
    hit_cap: bool,
    max_assoc_depth: usize,
}

#[derive(Clone)]
struct ValidatorDfsRes {
    low: u32,
    ov: bool,
    /// True iff any truncation occurred inside this subtree (even on an already-popped
    /// internal owner); preserves root-only `done` finalization at enclosing SCC roots.
    had_trunc: bool,
    /// Exact set of still-active enclosing owner depths `< owner_stack_depth` on which
    /// this subtree truncated.
    trunc_bits: TruncSet,
}

impl ValidatorDfsRes {
    #[inline]
    fn clean(low: u32) -> Self {
        Self {
            low,
            ov: false,
            had_trunc: false,
            trunc_bits: TruncSet::default(),
        }
    }

    #[inline]
    fn merge(&mut self, child: Self) {
        self.low = self.low.min(child.low);
        self.ov |= child.ov;
        self.had_trunc |= child.had_trunc;
        self.trunc_bits.union_with(&child.trunc_bits);
    }
}

#[derive(Default)]
struct NominalValidator {
    // --- Static nominal value-dependency cycle classification ---
    guards: NominalGuardSet,

    // --- Phase 1: Dedicated 0-indirection by-value layout validation ---
    by_val_done: HashMap<TyId, ByValMemo>,
    raw_has_assoc: HashMap<TyId, bool>,
    ty_height_cache: HashMap<TyId, usize>,
    bv_active: HashSet<TyId>,
    bv_active_owners: HashMap<OwnerType, (usize, usize)>,
    bv_steps: usize,

    // --- Phase 2: Behind-indirection Tarjan SCC reachability ---
    /// Finalized per-SCC reachability: `true` iff any overflowing nominal is reachable from `ty`.
    done: HashMap<TyId, bool>,
    /// Strictly active DFS call-stack ancestors (`ty -> my_idx`).
    active_dfs: HashMap<TyId, u32>,
    /// Finished non-root SCC members (`acc.low < my_idx && !acc.ov`) currently on `stack`.
    scc_memo: HashMap<TyId, ValidatorDfsRes>,
    /// Eviction buckets for `scc_memo`, indexed by `trunc_bits.highest_bit()`.
    scc_buckets: Vec<Vec<TyId>>,
    next_index: u32,
    stack: Vec<TyId>,
    /// Current number of active generic owner frames on the Phase-2 DFS call stack (`0, 1, ...`).
    owner_stack_depth: usize,
    /// Active generic owners (`StructId` / `EnumId`) mapped to their unique `owner_stack_depth`.
    active_owners: HashMap<OwnerType, usize>,
    /// Transient scoped memo for SCC roots that completed with `!ov` while truncated on some
    /// still-active ancestor owner `< owner_stack_depth`.
    trunc_memo: HashMap<TyId, TruncSet>,
    /// Eviction buckets for `trunc_memo`, indexed by `trunc_bits.highest_bit()`.
    trunc_buckets: Vec<Vec<TyId>>,

    // --- Concrete compound type & goroutine pack tracking for post-mono layout validation ---
    cur_span: Option<Span>,
    seen_compound_set: HashSet<TyId>,
    seen_compounds: Vec<(TyId, Span)>,
    seen_go_packs: Vec<(Vec<TyId>, Span)>,
}

impl NominalValidator {
    #[inline]
    fn record_compound(&mut self, ty: TyId) {
        if self.seen_compound_set.insert(ty) {
            self.seen_compounds
                .push((ty, self.cur_span.unwrap_or(Span::DUMMY)));
        }
    }
    #[inline]
    fn is_leaf(types: &TypeArena, ty: TyId) -> bool {
        matches!(
            types.kind(ty),
            TyKind::Unit
                | TyKind::Bool
                | TyKind::Int
                | TyKind::Uint
                | TyKind::I8
                | TyKind::I16
                | TyKind::I32
                | TyKind::I64
                | TyKind::U8
                | TyKind::U16
                | TyKind::U32
                | TyKind::U64
                | TyKind::F32
                | TyKind::F64
                | TyKind::String
                | TyKind::Ast
                | TyKind::Param(_, _)
                | TyKind::IntVar(_)
                | TyKind::FloatVar(_)
                | TyKind::TypeVar(_)
                | TyKind::Error
        )
    }

    #[inline]
    fn is_by_val_compound(types: &TypeArena, ty: TyId) -> bool {
        matches!(
            types.kind(ty),
            TyKind::Struct(..)
                | TyKind::Enum(..)
                | TyKind::Newtype(..)
                | TyKind::Array(_, _)
                | TyKind::Option(_)
                | TyKind::Result(_, _)
                | TyKind::Tuple(_)
        )
    }

    fn raw_ty_contains_assoc(&mut self, types: &TypeArena, ty: TyId) -> bool {
        if let Some(&cached) = self.raw_has_assoc.get(&ty) {
            return cached;
        }
        let has = match types.kind(ty).clone() {
            TyKind::Assoc { .. } => true,
            TyKind::Ptr(e)
            | TyKind::Slice(e)
            | TyKind::Array(e, _)
            | TyKind::Chan(e)
            | TyKind::Option(e) => self.raw_ty_contains_assoc(types, e),
            TyKind::Map(a, b) | TyKind::Result(a, b) => {
                self.raw_ty_contains_assoc(types, a) || self.raw_ty_contains_assoc(types, b)
            }
            TyKind::Struct(_, args)
            | TyKind::Enum(_, args)
            | TyKind::Newtype(_, args)
            | TyKind::Tuple(args) => args
                .into_iter()
                .any(|a| self.raw_ty_contains_assoc(types, a)),
            TyKind::Func { params, ret, .. } => {
                params
                    .into_iter()
                    .any(|p| self.raw_ty_contains_assoc(types, p))
                    || self.raw_ty_contains_assoc(types, ret)
            }
            _ => false,
        };
        self.raw_has_assoc.insert(ty, has);
        has
    }

    fn ty_height(&mut self, types: &TypeArena, ty: TyId) -> usize {
        if let Some(&h) = self.ty_height_cache.get(&ty) {
            return h;
        }
        let h = match types.kind(ty).clone() {
            TyKind::Ptr(e)
            | TyKind::Slice(e)
            | TyKind::Array(e, _)
            | TyKind::Chan(e)
            | TyKind::Option(e) => 1 + self.ty_height(types, e),
            TyKind::Map(a, b) | TyKind::Result(a, b) => {
                1 + self.ty_height(types, a).max(self.ty_height(types, b))
            }
            TyKind::Struct(_, args) | TyKind::Enum(_, args) | TyKind::Newtype(_, args) => {
                let max_arg = args
                    .into_iter()
                    .map(|a| self.ty_height(types, a))
                    .max()
                    .unwrap_or(0);
                1 + max_arg
            }
            TyKind::Tuple(elems) => {
                let max_e = elems
                    .into_iter()
                    .map(|e| self.ty_height(types, e))
                    .max()
                    .unwrap_or(0);
                1 + max_e
            }
            TyKind::Func { params, ret, .. } => {
                let mut m = self.ty_height(types, ret);
                for p in params {
                    m = m.max(self.ty_height(types, p));
                }
                1 + m
            }
            TyKind::Assoc { base, .. } => 1 + self.ty_height(types, base),
            _ => 0,
        };
        self.ty_height_cache.insert(ty, h);
        h
    }

    fn validate_by_value(
        &mut self,
        types: &mut TypeArena,
        typed: &TypedPackage,
        root: TyId,
    ) -> bool {
        if let Some(&memo) = self.by_val_done.get(&root) {
            return matches!(memo, ByValMemo::Overflow);
        }
        self.bv_steps = 0;
        let res = self.by_val_dfs(types, typed, root, 0, false);
        debug_assert!(self.bv_active.is_empty() && self.bv_active_owners.is_empty());
        if res.ov {
            self.by_val_done.insert(root, ByValMemo::Overflow);
        }
        res.ov
    }

    fn by_val_dfs(
        &mut self,
        types: &mut TypeArena,
        typed: &TypedPackage,
        ty: TyId,
        assoc_depth: usize,
        from_assoc: bool,
    ) -> ByValRes {
        if !Self::is_by_val_compound(types, ty) {
            return ByValRes {
                ov: false,
                hit_cap: false,
                max_assoc_depth: 0,
            };
        }
        self.record_compound(ty);
        if let Some(&memo) = self.by_val_done.get(&ty) {
            return match memo {
                ByValMemo::Overflow => ByValRes {
                    ov: true,
                    hit_cap: false,
                    max_assoc_depth: 0,
                },
                ByValMemo::Clean { max_assoc_depth } => {
                    if assoc_depth + max_assoc_depth > MAX_BY_VALUE_ASSOC_DEPTH {
                        ByValRes {
                            ov: true,
                            hit_cap: true,
                            max_assoc_depth: 0,
                        }
                    } else {
                        ByValRes {
                            ov: false,
                            hit_cap: false,
                            max_assoc_depth,
                        }
                    }
                }
            };
        }

        if !self.bv_active.insert(ty) {
            return ByValRes {
                ov: true,
                hit_cap: false,
                max_assoc_depth: 0,
            };
        }

        let owner_opt = match types.kind(ty) {
            TyKind::Struct(sid, args)
                if !args.is_empty() && self.guards.is_on_static_cycle(OwnerType::Struct(*sid)) =>
            {
                Some(OwnerType::Struct(*sid))
            }
            TyKind::Enum(eid, args)
                if !args.is_empty() && self.guards.is_on_static_cycle(OwnerType::Enum(*eid)) =>
            {
                Some(OwnerType::Enum(*eid))
            }
            TyKind::Newtype(nid, args)
                if !args.is_empty() && self.guards.is_on_static_cycle(OwnerType::Newtype(*nid)) =>
            {
                Some(OwnerType::Newtype(*nid))
            }
            _ => None,
        };
        let mut prev_owner = None;
        if let Some(owner) = owner_opt {
            let cur_height = self.ty_height(types, ty);
            let next_ns = if let Some(&(prev_height, prev_ns)) = self.bv_active_owners.get(&owner) {
                if cur_height >= prev_height {
                    let ns = prev_ns + 1;
                    if !from_assoc {
                        self.bv_steps += 1;
                    }
                    if ns > MAX_BY_VALUE_NON_SHRINKING_DEPTH
                        || self.bv_steps > MAX_BY_VALUE_ASSOC_STEPS
                    {
                        self.bv_active.remove(&ty);
                        return ByValRes {
                            ov: true,
                            hit_cap: true,
                            max_assoc_depth: 0,
                        };
                    }
                    ns
                } else {
                    prev_ns
                }
            } else {
                0
            };
            prev_owner = self.bv_active_owners.insert(owner, (cur_height, next_ns));
        }

        let mut res = ByValRes {
            ov: false,
            hit_cap: false,
            max_assoc_depth: 0,
        };

        match types.kind(ty).clone() {
            TyKind::Option(e) => {
                res = self.by_val_dfs(types, typed, e, assoc_depth, from_assoc);
            }
            TyKind::Array(e, _) => {
                res = self.by_val_dfs(types, typed, e, assoc_depth, from_assoc);
            }
            TyKind::Result(ok, err) => {
                let c1 = self.by_val_dfs(types, typed, ok, assoc_depth, from_assoc);
                if c1.ov {
                    res = c1;
                } else {
                    let c2 = self.by_val_dfs(types, typed, err, assoc_depth, from_assoc);
                    if c2.ov {
                        res = c2;
                    } else {
                        res.max_assoc_depth = c1.max_assoc_depth.max(c2.max_assoc_depth);
                    }
                }
            }
            TyKind::Tuple(elems) => {
                for e in elems {
                    let child = self.by_val_dfs(types, typed, e, assoc_depth, from_assoc);
                    if child.ov {
                        res = child;
                        break;
                    }
                    res.max_assoc_depth = res.max_assoc_depth.max(child.max_assoc_depth);
                }
            }
            TyKind::Struct(sid, args) => {
                if args.is_empty() {
                    let fields: Vec<TyId> = typed.structs[sid.index()]
                        .fields
                        .iter()
                        .map(|f| f.ty)
                        .collect();
                    for f in fields {
                        if !Self::is_by_val_compound(types, f) {
                            continue;
                        }
                        let child = self.by_val_dfs(types, typed, f, assoc_depth, false);
                        if child.ov {
                            res = child;
                            break;
                        }
                        res.max_assoc_depth = res.max_assoc_depth.max(child.max_assoc_depth);
                    }
                } else if let Some((fields, local_ov)) =
                    types.struct_field_types_checked(ty, &typed.structs, &typed.impls)
                {
                    if local_ov {
                        res = ByValRes {
                            ov: true,
                            hit_cap: false,
                            max_assoc_depth: 0,
                        };
                    } else {
                        for (i, f) in fields.into_iter().enumerate() {
                            if !Self::is_by_val_compound(types, f) {
                                continue;
                            }
                            let raw_f = typed.structs[sid.index()].fields[i].ty;
                            let has_assoc = self.raw_ty_contains_assoc(types, raw_f);
                            if has_assoc {
                                let next_depth = assoc_depth + 1;
                                self.bv_steps += 1;
                                if next_depth > MAX_BY_VALUE_ASSOC_DEPTH
                                    || self.bv_steps > MAX_BY_VALUE_ASSOC_STEPS
                                {
                                    res = ByValRes {
                                        ov: true,
                                        hit_cap: true,
                                        max_assoc_depth: 0,
                                    };
                                    break;
                                }
                                let child = self.by_val_dfs(types, typed, f, next_depth, true);
                                if child.ov {
                                    res = child;
                                    break;
                                }
                                res.max_assoc_depth =
                                    res.max_assoc_depth.max(child.max_assoc_depth + 1);
                            } else {
                                let child = self.by_val_dfs(types, typed, f, assoc_depth, false);
                                if child.ov {
                                    res = child;
                                    break;
                                }
                                res.max_assoc_depth =
                                    res.max_assoc_depth.max(child.max_assoc_depth);
                            }
                        }
                    }
                }
            }
            TyKind::Enum(eid, args) => {
                if args.is_empty() {
                    let fields: Vec<TyId> = typed.enums[eid.index()]
                        .variants
                        .iter()
                        .flat_map(|v| v.fields.iter().copied())
                        .collect();
                    for f in fields {
                        if !Self::is_by_val_compound(types, f) {
                            continue;
                        }
                        let child = self.by_val_dfs(types, typed, f, assoc_depth, false);
                        if child.ov {
                            res = child;
                            break;
                        }
                        res.max_assoc_depth = res.max_assoc_depth.max(child.max_assoc_depth);
                    }
                } else if let Some((variants, local_ov)) =
                    types.variant_payloads_checked(ty, &typed.enums, &typed.impls)
                {
                    if local_ov {
                        res = ByValRes {
                            ov: true,
                            hit_cap: false,
                            max_assoc_depth: 0,
                        };
                    } else {
                        'variants: for (v_idx, fields) in variants.into_iter().enumerate() {
                            for (f_idx, f) in fields.into_iter().enumerate() {
                                if !Self::is_by_val_compound(types, f) {
                                    continue;
                                }
                                let raw_f = typed.enums[eid.index()].variants[v_idx].fields[f_idx];
                                let has_assoc = self.raw_ty_contains_assoc(types, raw_f);
                                if has_assoc {
                                    let next_depth = assoc_depth + 1;
                                    self.bv_steps += 1;
                                    if next_depth > MAX_BY_VALUE_ASSOC_DEPTH
                                        || self.bv_steps > MAX_BY_VALUE_ASSOC_STEPS
                                    {
                                        res = ByValRes {
                                            ov: true,
                                            hit_cap: true,
                                            max_assoc_depth: 0,
                                        };
                                        break 'variants;
                                    }
                                    let child = self.by_val_dfs(types, typed, f, next_depth, true);
                                    if child.ov {
                                        res = child;
                                        break 'variants;
                                    }
                                    res.max_assoc_depth =
                                        res.max_assoc_depth.max(child.max_assoc_depth + 1);
                                } else {
                                    let child =
                                        self.by_val_dfs(types, typed, f, assoc_depth, false);
                                    if child.ov {
                                        res = child;
                                        break 'variants;
                                    }
                                    res.max_assoc_depth =
                                        res.max_assoc_depth.max(child.max_assoc_depth);
                                }
                            }
                        }
                    }
                }
            }
            TyKind::Newtype(nid, args) => {
                let raw_u = typed.newtypes[nid.index()].underlying;
                if args.is_empty() {
                    if Self::is_by_val_compound(types, raw_u) {
                        res = self.by_val_dfs(types, typed, raw_u, assoc_depth, false);
                    }
                } else if let Some((u, ov)) =
                    types.newtype_underlying_once_checked(ty, &typed.newtypes, &typed.impls)
                {
                    if ov {
                        res = ByValRes {
                            ov: true,
                            hit_cap: false,
                            max_assoc_depth: 0,
                        };
                    } else if Self::is_by_val_compound(types, u) {
                        let has_assoc = self.raw_ty_contains_assoc(types, raw_u);
                        if has_assoc {
                            let next_depth = assoc_depth + 1;
                            self.bv_steps += 1;
                            if next_depth > MAX_BY_VALUE_ASSOC_DEPTH
                                || self.bv_steps > MAX_BY_VALUE_ASSOC_STEPS
                            {
                                res = ByValRes {
                                    ov: true,
                                    hit_cap: true,
                                    max_assoc_depth: 0,
                                };
                            } else {
                                let child = self.by_val_dfs(types, typed, u, next_depth, true);
                                if child.ov {
                                    res = child;
                                } else {
                                    res.max_assoc_depth =
                                        res.max_assoc_depth.max(child.max_assoc_depth + 1);
                                }
                            }
                        } else {
                            let child = self.by_val_dfs(types, typed, u, assoc_depth, false);
                            if child.ov {
                                res = child;
                            } else {
                                res.max_assoc_depth =
                                    res.max_assoc_depth.max(child.max_assoc_depth);
                            }
                        }
                    }
                }
            }
            _ => {}
        }

        if let Some(owner) = owner_opt {
            if let Some(prev) = prev_owner {
                self.bv_active_owners.insert(owner, prev);
            } else {
                self.bv_active_owners.remove(&owner);
            }
        }
        self.bv_active.remove(&ty);

        if res.ov {
            if !res.hit_cap {
                self.by_val_done.insert(ty, ByValMemo::Overflow);
            }
        } else {
            self.by_val_done.insert(
                ty,
                ByValMemo::Clean {
                    max_assoc_depth: res.max_assoc_depth,
                },
            );
        }
        res
    }

    fn collect_by_val_reentry_escapes(
        &self,
        types: &mut TypeArena,
        typed: &TypedPackage,
        ty: TyId,
        seen: &mut HashSet<TyId>,
        out: &mut Vec<TyId>,
    ) {
        if !Self::is_by_val_compound(types, ty) || !seen.insert(ty) {
            return;
        }
        match types.kind(ty).clone() {
            TyKind::Option(e) | TyKind::Array(e, _) => {
                self.collect_by_val_reentry_escapes(types, typed, e, seen, out);
            }
            TyKind::Result(ok, err) => {
                self.collect_by_val_reentry_escapes(types, typed, ok, seen, out);
                self.collect_by_val_reentry_escapes(types, typed, err, seen, out);
            }
            TyKind::Tuple(elems) => {
                for e in elems {
                    self.collect_by_val_reentry_escapes(types, typed, e, seen, out);
                }
            }
            TyKind::Struct(sid, args) => {
                let is_truncated =
                    !args.is_empty() && self.active_owners.contains_key(&OwnerType::Struct(sid));
                if is_truncated {
                    out.extend(args);
                }
                if let Some((fields, false)) =
                    types.struct_field_types_checked(ty, &typed.structs, &typed.impls)
                {
                    for f in fields {
                        if is_truncated {
                            out.push(f);
                        }
                        self.collect_by_val_reentry_escapes(types, typed, f, seen, out);
                    }
                }
            }
            TyKind::Enum(eid, args) => {
                let is_truncated =
                    !args.is_empty() && self.active_owners.contains_key(&OwnerType::Enum(eid));
                if is_truncated {
                    out.extend(args);
                }
                if let Some((variants, false)) =
                    types.variant_payloads_checked(ty, &typed.enums, &typed.impls)
                {
                    for fields in variants {
                        for f in fields {
                            if is_truncated {
                                out.push(f);
                            }
                            self.collect_by_val_reentry_escapes(types, typed, f, seen, out);
                        }
                    }
                }
            }
            TyKind::Newtype(nid, args) => {
                let is_truncated =
                    !args.is_empty() && self.active_owners.contains_key(&OwnerType::Newtype(nid));
                if is_truncated {
                    out.extend(args);
                }
                if let Some((u, false)) =
                    types.newtype_underlying_once_checked(ty, &typed.newtypes, &typed.impls)
                {
                    if is_truncated {
                        out.push(u);
                    }
                    self.collect_by_val_reentry_escapes(types, typed, u, seen, out);
                }
            }
            _ => {}
        }
    }

    fn cache_trunc_memo(&mut self, ty: TyId, bits: TruncSet) {
        let bucket = bits.highest_bit().expect("non-empty TruncSet");
        if bucket >= self.trunc_buckets.len() {
            self.trunc_buckets.resize_with(bucket + 1, Vec::new);
        }
        self.trunc_memo.insert(ty, bits);
        self.trunc_buckets[bucket].push(ty);
    }

    fn cache_scc_memo(&mut self, ty: TyId, res: ValidatorDfsRes) {
        if let Some(bucket) = res.trunc_bits.highest_bit() {
            if bucket >= self.scc_buckets.len() {
                self.scc_buckets.resize_with(bucket + 1, Vec::new);
            }
            self.scc_buckets[bucket].push(ty);
        }
        self.scc_memo.insert(ty, res);
    }

    fn evict_owner_buckets(&mut self, depth: usize) {
        if let Some(bucket) = self.trunc_buckets.get_mut(depth) {
            for ty in bucket.drain(..) {
                if self.trunc_memo.get(&ty).and_then(TruncSet::highest_bit) == Some(depth) {
                    self.trunc_memo.remove(&ty);
                }
            }
        }
        if let Some(bucket) = self.scc_buckets.get_mut(depth) {
            for ty in bucket.drain(..) {
                if self
                    .scc_memo
                    .get(&ty)
                    .and_then(|r| r.trunc_bits.highest_bit())
                    == Some(depth)
                {
                    self.scc_memo.remove(&ty);
                }
            }
        }
    }

    /// Recursively validates all instantiated struct fields, enum variant payloads, and
    /// interface method signatures reachable from `ty`, recording `span` into
    /// `assoc_overflows` if any associated-type substitution or by-value layout overflows.
    ///
    /// Decoupled into Phase 1 (0-indirection by-value layout DAG validation matching
    /// `layout_of_inner`) and Phase 2 (behind-indirection Tarjan SCC reachability with
    /// exact active-owner `TruncSet` and bucket-evicted `scc_memo`/`trunc_memo`).
    fn validate(
        &mut self,
        types: &mut TypeArena,
        typed: &TypedPackage,
        ty: TyId,
        span: Span,
        assoc_overflows: &mut Vec<Span>,
    ) -> bool {
        if Self::is_leaf(types, ty) {
            return false;
        }
        if let Some(&ov) = self.done.get(&ty) {
            return ov;
        }
        self.cur_span = Some(span);
        let res = self.dfs(types, typed, ty);
        debug_assert!(
            self.stack.is_empty()
                && self.active_dfs.is_empty()
                && self.scc_memo.is_empty()
                && self.active_owners.is_empty()
                && self.owner_stack_depth == 0
                && self.trunc_memo.is_empty()
                && self.trunc_buckets.iter().all(Vec::is_empty)
                && self.scc_buckets.iter().all(Vec::is_empty)
                && self.bv_active.is_empty()
                && self.bv_active_owners.is_empty()
        );
        self.next_index = 0;
        if res.ov && !assoc_overflows.contains(&span) {
            assoc_overflows.push(span);
        }
        res.ov
    }

    fn dfs(&mut self, types: &mut TypeArena, typed: &TypedPackage, ty: TyId) -> ValidatorDfsRes {
        if Self::is_leaf(types, ty) {
            return ValidatorDfsRes::clean(u32::MAX);
        }
        if let Some(&ov) = self.done.get(&ty) {
            return ValidatorDfsRes {
                low: u32::MAX,
                ov,
                had_trunc: false,
                trunc_bits: TruncSet::default(),
            };
        }
        if let Some(&idx) = self.active_dfs.get(&ty) {
            return ValidatorDfsRes::clean(idx);
        }
        if let Some(cached) = self.scc_memo.get(&ty) {
            return cached.clone();
        }
        if let Some(c_bits) = self.trunc_memo.get(&ty) {
            return ValidatorDfsRes {
                low: u32::MAX,
                ov: false,
                had_trunc: true,
                trunc_bits: c_bits.clone(),
            };
        }

        let active_entry = match types.kind(ty) {
            TyKind::Struct(sid, args) if !args.is_empty() => {
                self.active_owners.get(&OwnerType::Struct(*sid)).copied()
            }
            TyKind::Enum(eid, args) if !args.is_empty() => {
                self.active_owners.get(&OwnerType::Enum(*eid)).copied()
            }
            TyKind::Newtype(nid, args) if !args.is_empty() => {
                self.active_owners.get(&OwnerType::Newtype(*nid)).copied()
            }
            _ => None,
        };
        if let Some(entry_depth) = active_entry {
            self.record_compound(ty);
            let args = match types.kind(ty) {
                TyKind::Struct(_, args) | TyKind::Enum(_, args) | TyKind::Newtype(_, args) => {
                    args.clone()
                }
                _ => Vec::new(),
            };
            let mut acc = ValidatorDfsRes {
                low: u32::MAX,
                ov: false,
                had_trunc: true,
                trunc_bits: TruncSet::singleton(entry_depth),
            };
            for a in args {
                let child = self.dfs(types, typed, a);
                acc.merge(child);
                if acc.ov {
                    break;
                }
            }
            return acc;
        }

        let my_idx = self.next_index;
        self.next_index += 1;
        let stack_pos = self.stack.len();
        self.active_dfs.insert(ty, my_idx);
        self.stack.push(ty);

        let mut acc = ValidatorDfsRes::clean(my_idx);

        match types.kind(ty).clone() {
            TyKind::Struct(sid, args) => {
                self.record_compound(ty);
                for a in &args {
                    let child = self.dfs(types, typed, *a);
                    acc.merge(child);
                    if acc.ov {
                        break;
                    }
                }
                if !acc.ov && self.validate_by_value(types, typed, ty) {
                    acc.ov = true;
                }
                if !acc.ov {
                    let pushed_depth = if !args.is_empty() {
                        let owner = OwnerType::Struct(sid);
                        let depth = self.owner_stack_depth;
                        let prev = self.active_owners.insert(owner, depth);
                        debug_assert!(prev.is_none());
                        self.owner_stack_depth += 1;
                        Some((owner, depth))
                    } else {
                        None
                    };

                    if let Some((fields, local_ov)) =
                        types.struct_field_types_checked(ty, &typed.structs, &typed.impls)
                    {
                        acc.ov |= local_ov;
                        if !acc.ov {
                            for &f in &fields {
                                let child = self.dfs(types, typed, f);
                                acc.merge(child);
                                if acc.ov {
                                    break;
                                }
                            }
                        }
                        if !acc.ov && !args.is_empty() {
                            let mut seen = HashSet::new();
                            let mut extra = Vec::new();
                            for (i, &f) in fields.iter().enumerate() {
                                if Self::is_by_val_compound(types, f)
                                    && self.raw_ty_contains_assoc(
                                        types,
                                        typed.structs[sid.index()].fields[i].ty,
                                    )
                                {
                                    self.collect_by_val_reentry_escapes(
                                        types, typed, f, &mut seen, &mut extra,
                                    );
                                }
                            }
                            for e in extra {
                                let child = self.dfs(types, typed, e);
                                acc.merge(child);
                                if acc.ov {
                                    break;
                                }
                            }
                        }
                    }

                    if let Some((owner, depth)) = pushed_depth {
                        self.owner_stack_depth -= 1;
                        self.active_owners.remove(&owner);
                        self.evict_owner_buckets(depth);
                        acc.trunc_bits.clear_at_or_above(depth);
                    }
                }
            }
            TyKind::Enum(eid, args) => {
                self.record_compound(ty);
                for a in &args {
                    let child = self.dfs(types, typed, *a);
                    acc.merge(child);
                    if acc.ov {
                        break;
                    }
                }
                if !acc.ov && self.validate_by_value(types, typed, ty) {
                    acc.ov = true;
                }
                if !acc.ov {
                    let pushed_depth = if !args.is_empty() {
                        let owner = OwnerType::Enum(eid);
                        let depth = self.owner_stack_depth;
                        let prev = self.active_owners.insert(owner, depth);
                        debug_assert!(prev.is_none());
                        self.owner_stack_depth += 1;
                        Some((owner, depth))
                    } else {
                        None
                    };

                    if let Some((variants, local_ov)) =
                        types.variant_payloads_checked(ty, &typed.enums, &typed.impls)
                    {
                        acc.ov |= local_ov;
                        if !acc.ov {
                            'variants: for fields in &variants {
                                for &f in fields {
                                    let child = self.dfs(types, typed, f);
                                    acc.merge(child);
                                    if acc.ov {
                                        break 'variants;
                                    }
                                }
                            }
                        }
                        if !acc.ov && !args.is_empty() {
                            let mut seen = HashSet::new();
                            let mut extra = Vec::new();
                            for (v_idx, fields) in variants.iter().enumerate() {
                                for (f_idx, &f) in fields.iter().enumerate() {
                                    if Self::is_by_val_compound(types, f)
                                        && self.raw_ty_contains_assoc(
                                            types,
                                            typed.enums[eid.index()].variants[v_idx].fields[f_idx],
                                        )
                                    {
                                        self.collect_by_val_reentry_escapes(
                                            types, typed, f, &mut seen, &mut extra,
                                        );
                                    }
                                }
                            }
                            for e in extra {
                                let child = self.dfs(types, typed, e);
                                acc.merge(child);
                                if acc.ov {
                                    break;
                                }
                            }
                        }
                    }

                    if let Some((owner, depth)) = pushed_depth {
                        self.owner_stack_depth -= 1;
                        self.active_owners.remove(&owner);
                        self.evict_owner_buckets(depth);
                        acc.trunc_bits.clear_at_or_above(depth);
                    }
                }
            }
            TyKind::Newtype(nid, args) => {
                self.record_compound(ty);
                for a in &args {
                    let child = self.dfs(types, typed, *a);
                    acc.merge(child);
                    if acc.ov {
                        break;
                    }
                }
                if !acc.ov && self.validate_by_value(types, typed, ty) {
                    acc.ov = true;
                }
                if !acc.ov {
                    let pushed_depth = if !args.is_empty() {
                        let owner = OwnerType::Newtype(nid);
                        let depth = self.owner_stack_depth;
                        let prev = self.active_owners.insert(owner, depth);
                        debug_assert!(prev.is_none());
                        self.owner_stack_depth += 1;
                        Some((owner, depth))
                    } else {
                        None
                    };

                    if let Some((u, local_ov)) =
                        types.newtype_underlying_once_checked(ty, &typed.newtypes, &typed.impls)
                    {
                        acc.ov |= local_ov;
                        if !acc.ov {
                            let child = self.dfs(types, typed, u);
                            acc.merge(child);
                        }
                        if !acc.ov
                            && !args.is_empty()
                            && Self::is_by_val_compound(types, u)
                            && self.raw_ty_contains_assoc(
                                types,
                                typed.newtypes[nid.index()].underlying,
                            )
                        {
                            let mut seen = HashSet::new();
                            let mut extra = Vec::new();
                            self.collect_by_val_reentry_escapes(
                                types, typed, u, &mut seen, &mut extra,
                            );
                            for e in extra {
                                let child = self.dfs(types, typed, e);
                                acc.merge(child);
                                if acc.ov {
                                    break;
                                }
                            }
                        }
                    }

                    if let Some((owner, depth)) = pushed_depth {
                        self.owner_stack_depth -= 1;
                        self.active_owners.remove(&owner);
                        self.evict_owner_buckets(depth);
                        acc.trunc_bits.clear_at_or_above(depth);
                    }
                }
            }
            TyKind::Interface(iid) => {
                'methods: for m in &typed.interfaces[iid.index()].methods {
                    for &(_, pty, _) in &m.params {
                        let child = self.dfs(types, typed, pty);
                        acc.merge(child);
                        if acc.ov {
                            break 'methods;
                        }
                    }
                    let child = self.dfs(types, typed, m.return_ty);
                    acc.merge(child);
                    if acc.ov {
                        break 'methods;
                    }
                }
            }
            TyKind::Array(e, _) => {
                self.record_compound(ty);
                let child = self.dfs(types, typed, e);
                acc.merge(child);
            }
            TyKind::Option(e) => {
                self.record_compound(ty);
                let child = self.dfs(types, typed, e);
                acc.merge(child);
            }
            TyKind::Result(a, b) => {
                self.record_compound(ty);
                let ca = self.dfs(types, typed, a);
                acc.merge(ca);
                if !acc.ov {
                    let cb = self.dfs(types, typed, b);
                    acc.merge(cb);
                }
            }
            TyKind::Slice(e) | TyKind::Ptr(e) | TyKind::Chan(e) => {
                let child = self.dfs(types, typed, e);
                acc.merge(child);
            }
            TyKind::Map(a, b) => {
                let ca = self.dfs(types, typed, a);
                acc.merge(ca);
                if !acc.ov {
                    let cb = self.dfs(types, typed, b);
                    acc.merge(cb);
                }
            }
            TyKind::Func { params, ret, .. } => {
                for p in params {
                    let child = self.dfs(types, typed, p);
                    acc.merge(child);
                    if acc.ov {
                        break;
                    }
                }
                if !acc.ov {
                    let child = self.dfs(types, typed, ret);
                    acc.merge(child);
                }
            }
            TyKind::Tuple(elems) => {
                self.record_compound(ty);
                for e in elems {
                    let child = self.dfs(types, typed, e);
                    acc.merge(child);
                    if acc.ov {
                        break;
                    }
                }
            }
            TyKind::Assoc { base, .. } => {
                let child = self.dfs(types, typed, base);
                acc.merge(child);
            }
            TyKind::Unit
            | TyKind::Bool
            | TyKind::Int
            | TyKind::Uint
            | TyKind::I8
            | TyKind::I16
            | TyKind::I32
            | TyKind::I64
            | TyKind::U8
            | TyKind::U16
            | TyKind::U32
            | TyKind::U64
            | TyKind::F32
            | TyKind::F64
            | TyKind::String
            | TyKind::Ast
            | TyKind::Param(_, _)
            | TyKind::IntVar(_)
            | TyKind::FloatVar(_)
            | TyKind::TypeVar(_)
            | TyKind::Error => {}
        }

        self.active_dfs.remove(&ty);

        if acc.low == my_idx {
            if acc.ov {
                for member in self.stack.drain(stack_pos..) {
                    self.scc_memo.remove(&member);
                    self.done.insert(member, true);
                }
                acc.had_trunc = false;
                acc.trunc_bits.clear();
            } else if !acc.had_trunc {
                for member in self.stack.drain(stack_pos..) {
                    self.scc_memo.remove(&member);
                    self.done.insert(member, false);
                }
            } else {
                acc.trunc_bits.clear_at_or_above(self.owner_stack_depth);
                for member in self.stack.drain(stack_pos..) {
                    self.scc_memo.remove(&member);
                }
                if acc.trunc_bits.is_empty() {
                    // All truncations inside this SCC targeted owners strictly inside this SCC
                    // (already popped). Finalize ONLY the SCC root `ty` into `done` and clear
                    // `had_trunc` so outer DAGs stay strictly O(|V| + |E|).
                    self.done.insert(ty, false);
                    acc.had_trunc = false;
                } else {
                    debug_assert!(
                        acc.trunc_bits
                            .highest_bit()
                            .is_some_and(|b| b < self.owner_stack_depth)
                    );
                    self.cache_trunc_memo(ty, acc.trunc_bits.clone());
                }
            }
            acc.low = u32::MAX;
        } else if !acc.ov {
            acc.trunc_bits.clear_at_or_above(self.owner_stack_depth);
            debug_assert!(
                acc.trunc_bits
                    .highest_bit()
                    .is_none_or(|b| b < self.owner_stack_depth)
            );
            self.cache_scc_memo(ty, acc.clone());
        }
        acc
    }
}

struct SweepCtx<'a> {
    func_locals: &'a [MirLocal],
    globals: &'a [MirGlobal],
    validator: &'a mut NominalValidator,
    types: &'a mut TypeArena,
    typed: &'a TypedPackage,
    span: Span,
    assoc_overflows: &'a mut Vec<Span>,
}

impl SweepCtx<'_> {
    #[inline]
    fn validate(&mut self, ty: TyId) {
        self.validator
            .validate(self.types, self.typed, ty, self.span, self.assoc_overflows);
        self.types
            .ensure_newtype_peels_deep(ty, &self.typed.newtypes, &self.typed.impls);
    }

    #[inline]
    fn record_overflow(&mut self) {
        if !self.assoc_overflows.contains(&self.span) {
            self.assoc_overflows.push(self.span);
        }
    }
}

/// Validates every intermediate type along a MIR `Place`'s finite projection chain,
/// matching `mink-codegen`'s `place_ty` / `lower_place_addr` 1-to-1 so chained
/// projections through polymorphically recursive types (e.g. `p.Next.Tag` on
/// `PolyBad[W^63[Leaf]]` stepping into `PolyBad[W^64[Leaf]]`) are always validated
/// at top level with an empty `active_owners` set. Returns the final projected `TyId`.
fn sweep_place(ctx: &mut SweepCtx<'_>, place: &Place) -> TyId {
    let mut cur = match place.base {
        PlaceBase::Local(lid) => ctx.func_locals[lid.index()].ty,
        PlaceBase::Global(gid) => ctx.globals[gid.index()].ty,
    };
    ctx.types
        .ensure_newtype_peels_deep(cur, &ctx.typed.newtypes, &ctx.typed.impls);
    for &proj in &place.projections {
        let cur_p = ctx
            .types
            .peel_newtypes(cur, &ctx.typed.newtypes, &ctx.typed.impls);
        match proj {
            Projection::Deref => {
                cur = ctx.types.pointee(cur_p).unwrap_or(TyId::ERROR);
            }
            Projection::Field(idx) => {
                cur = match ctx.types.kind(cur_p).clone() {
                    TyKind::Struct(_, _) => {
                        if let Some((fields, ov)) = ctx.types.struct_field_types_checked(
                            cur_p,
                            &ctx.typed.structs,
                            &ctx.typed.impls,
                        ) {
                            if ov {
                                ctx.record_overflow();
                            }
                            fields.get(idx as usize).copied().unwrap_or(TyId::ERROR)
                        } else {
                            TyId::ERROR
                        }
                    }
                    TyKind::Tuple(elems) => elems.get(idx as usize).copied().unwrap_or(TyId::ERROR),
                    _ => TyId::ERROR,
                };
            }
            Projection::VariantField {
                variant_idx,
                field_idx,
            } => {
                cur = if let Some((variants, ov)) =
                    ctx.types
                        .variant_payloads_checked(cur_p, &ctx.typed.enums, &ctx.typed.impls)
                {
                    if ov {
                        ctx.record_overflow();
                    }
                    variants
                        .get(variant_idx as usize)
                        .and_then(|fields| fields.get(field_idx as usize))
                        .copied()
                        .unwrap_or(TyId::ERROR)
                } else {
                    TyId::ERROR
                };
            }
            Projection::Index(idx_local) => {
                let _ = idx_local;
                cur = match *ctx.types.kind(cur_p) {
                    TyKind::Slice(elem) | TyKind::Array(elem, _) => elem,
                    _ => TyId::ERROR,
                };
            }
        }
        ctx.validate(cur);
    }
    cur
}

fn sweep_operand(ctx: &mut SweepCtx<'_>, op: &Operand) {
    match op {
        Operand::Place(place) => {
            let _ = sweep_place(ctx, place);
        }
        Operand::ConstBool(_) => {}
        Operand::ConstInt(_, ty) | Operand::ConstFloat(_, ty) => {
            ctx.validate(*ty);
        }
    }
}

fn sweep_rvalue(ctx: &mut SweepCtx<'_>, rvalue: &Rvalue) {
    match rvalue {
        Rvalue::Use(op) | Rvalue::Unary { op: _, operand: op } | Rvalue::EnumTag(op) => {
            sweep_operand(ctx, op);
        }
        Rvalue::AddrOf(place) => {
            let _ = sweep_place(ctx, place);
        }
        Rvalue::ZeroInit
        | Rvalue::Recover
        | Rvalue::StrLit(_)
        | Rvalue::MakeFnValue { func: _ } => {}
        Rvalue::Binary { op: _, lhs, rhs }
        | Rvalue::StrConcat { lhs, rhs }
        | Rvalue::StrEq {
            lhs,
            rhs,
            invert: _,
        } => {
            sweep_operand(ctx, lhs);
            sweep_operand(ctx, rhs);
        }
        Rvalue::StrIndex { base, index } => {
            sweep_operand(ctx, base);
            sweep_operand(ctx, index);
        }
        Rvalue::StrDecodeRune { base, offset } => {
            sweep_operand(ctx, base);
            sweep_operand(ctx, offset);
        }
        Rvalue::StrFromRune { rune, src_ty } => {
            sweep_operand(ctx, rune);
            ctx.validate(*src_ty);
        }
        Rvalue::StrToBytes(op)
        | Rvalue::BytesToStr(op)
        | Rvalue::StrToRunes(op)
        | Rvalue::RunesToStr(op) => {
            sweep_operand(ctx, op);
        }
        Rvalue::Cast {
            operand,
            src_ty,
            dst_ty,
        } => {
            sweep_operand(ctx, operand);
            ctx.validate(*src_ty);
            ctx.validate(*dst_ty);
        }
        Rvalue::Aggregate(ops)
        | Rvalue::EnumInit {
            variant_idx: _,
            fields: ops,
        }
        | Rvalue::MakeClosure {
            func: _,
            captures: ops,
        }
        | Rvalue::MacroIntrinsic { kind: _, args: ops }
        | Rvalue::StdIntrinsic { kind: _, args: ops } => {
            for op in ops {
                sweep_operand(ctx, op);
            }
        }
        Rvalue::ArrayRepeat {
            elem,
            elem_ty,
            len: _,
        } => {
            sweep_operand(ctx, elem);
            ctx.validate(*elem_ty);
        }
        Rvalue::MakeInterface {
            vtable: _,
            value,
            value_ty,
            via_ptr: _,
        } => {
            sweep_operand(ctx, value);
            ctx.validate(*value_ty);
        }
        Rvalue::UpcastInterface {
            src,
            src_interface,
            target_interface,
            super_slot: _,
        } => {
            sweep_operand(ctx, src);
            let src_ty = ctx.types.interface_ty(*src_interface);
            let target_ty = ctx.types.interface_ty(*target_interface);
            ctx.validate(src_ty);
            ctx.validate(target_ty);
        }
        Rvalue::SliceAlloc { elem_ty, cap } | Rvalue::ChanNew { elem_ty, cap } => {
            ctx.validate(*elem_ty);
            sweep_operand(ctx, cap);
        }
        Rvalue::SliceAppend {
            slice,
            elem,
            elem_ty,
        } => {
            sweep_operand(ctx, slice);
            sweep_operand(ctx, elem);
            ctx.validate(*elem_ty);
        }
        Rvalue::SliceSub {
            base,
            base_ty,
            low,
            high,
        } => {
            sweep_operand(ctx, base);
            ctx.validate(*base_ty);
            if let Some(op) = low {
                sweep_operand(ctx, op);
            }
            if let Some(op) = high {
                sweep_operand(ctx, op);
            }
        }
        Rvalue::Len { target, target_ty } | Rvalue::Cap { target, target_ty } => {
            sweep_operand(ctx, target);
            ctx.validate(*target_ty);
        }
        Rvalue::MapNew { key_ty, val_ty } => {
            ctx.validate(*key_ty);
            ctx.validate(*val_ty);
        }
        Rvalue::MapGet {
            map,
            key,
            key_ty,
            val_ty,
        } => {
            sweep_operand(ctx, map);
            sweep_operand(ctx, key);
            ctx.validate(*key_ty);
            ctx.validate(*val_ty);
        }
        Rvalue::ChanRecv { chan, elem_ty } => {
            sweep_operand(ctx, chan);
            ctx.validate(*elem_ty);
        }
        Rvalue::Select {
            cases,
            has_default: _,
        } => {
            for case in cases {
                match case {
                    MirSelectCase::Recv {
                        chan,
                        elem_ty,
                        dst: _,
                    } => {
                        sweep_operand(ctx, chan);
                        ctx.validate(*elem_ty);
                    }
                    MirSelectCase::Send {
                        chan,
                        value,
                        elem_ty,
                    } => {
                        sweep_operand(ctx, chan);
                        sweep_operand(ctx, value);
                        ctx.validate(*elem_ty);
                    }
                }
            }
        }
    }
}

fn sweep_stmt(ctx: &mut SweepCtx<'_>, stmt: &MirStmt) {
    match stmt {
        MirStmt::HeapAlloc { dst: _, layout: _ }
        | MirStmt::GcCollect
        | MirStmt::PanicLeave
        | MirStmt::PanicRethrow => {}
        MirStmt::RegisterGlobal { global, owner_tag } => {
            ctx.validate(ctx.globals[global.index()].ty);
            sweep_operand(ctx, owner_tag);
        }
        MirStmt::Assign { dst, rvalue } => {
            let dst_ty = sweep_place(ctx, dst);
            match rvalue {
                Rvalue::Aggregate(_) => {
                    let dst_p =
                        ctx.types
                            .peel_newtypes(dst_ty, &ctx.typed.newtypes, &ctx.typed.impls);
                    if let Some((fields, _)) = ctx.types.struct_field_types_checked(
                        dst_p,
                        &ctx.typed.structs,
                        &ctx.typed.impls,
                    ) {
                        for fty in fields {
                            ctx.types.ensure_newtype_peels_deep(
                                fty,
                                &ctx.typed.newtypes,
                                &ctx.typed.impls,
                            );
                        }
                    }
                }
                Rvalue::EnumInit { variant_idx, .. } => {
                    let dst_p =
                        ctx.types
                            .peel_newtypes(dst_ty, &ctx.typed.newtypes, &ctx.typed.impls);
                    if let Some((variants, _)) = ctx.types.variant_payloads_checked(
                        dst_p,
                        &ctx.typed.enums,
                        &ctx.typed.impls,
                    ) && let Some(fields) = variants.get(*variant_idx as usize)
                    {
                        for &fty in fields {
                            ctx.types.ensure_newtype_peels_deep(
                                fty,
                                &ctx.typed.newtypes,
                                &ctx.typed.impls,
                            );
                        }
                    }
                }
                _ => {}
            }
            sweep_rvalue(ctx, rvalue);
        }
        MirStmt::MapSet {
            map,
            key,
            key_ty,
            val,
            val_ty,
        } => {
            sweep_operand(ctx, map);
            sweep_operand(ctx, key);
            ctx.validate(*key_ty);
            sweep_operand(ctx, val);
            ctx.validate(*val_ty);
        }
        MirStmt::MapDelete { map, key, key_ty } => {
            sweep_operand(ctx, map);
            sweep_operand(ctx, key);
            ctx.validate(*key_ty);
        }
        MirStmt::MapSnapshot { map, .. } => {
            sweep_operand(ctx, map);
        }
        MirStmt::GoSpawn {
            target,
            args,
            arg_tys,
        } => {
            let mut full_tys = match target {
                GoTarget::Direct(_) => Vec::new(),
                GoTarget::Dynamic {
                    receiver,
                    interface,
                    method_idx: _,
                } => {
                    sweep_operand(ctx, receiver);
                    let iface_ty = ctx.types.interface_ty(*interface);
                    ctx.validate(iface_ty);
                    vec![iface_ty]
                }
                GoTarget::Indirect { callee, ret_ty } => {
                    sweep_operand(ctx, callee);
                    ctx.validate(*ret_ty);
                    let fn_ty = ctx.types.func_ty(arg_tys.clone(), *ret_ty);
                    vec![fn_ty]
                }
            };
            for a in args {
                sweep_operand(ctx, a);
            }
            for &t in arg_tys {
                ctx.validate(t);
            }
            full_tys.extend_from_slice(arg_tys);
            ctx.validator.seen_go_packs.push((full_tys, ctx.span));
        }
        MirStmt::ChanSend {
            chan,
            value,
            elem_ty,
        } => {
            sweep_operand(ctx, chan);
            sweep_operand(ctx, value);
            ctx.validate(*elem_ty);
        }
        MirStmt::ChanClose { chan } => {
            sweep_operand(ctx, chan);
        }
        MirStmt::MacroIntrinsicVoid { kind: _, args }
        | MirStmt::StdIntrinsicVoid { kind: _, args } => {
            for a in args {
                sweep_operand(ctx, a);
            }
        }
    }
}

fn sweep_terminator(ctx: &mut SweepCtx<'_>, term: &Terminator) {
    match term {
        Terminator::Goto(_) | Terminator::Unreachable => {}
        Terminator::Branch {
            cond,
            then_bb: _,
            else_bb: _,
        } => {
            sweep_operand(ctx, cond);
        }
        Terminator::Call {
            callee: _,
            args,
            dst: _,
            next: _,
        }
        | Terminator::CallExtern {
            callee: _,
            args,
            dst: _,
            next: _,
        } => {
            for a in args {
                sweep_operand(ctx, a);
            }
        }
        Terminator::CallIndirect {
            callee,
            args,
            param_tys,
            ret_ty,
            dst: _,
            next: _,
        } => {
            sweep_operand(ctx, callee);
            for a in args {
                sweep_operand(ctx, a);
            }
            for &t in param_tys {
                ctx.validate(t);
            }
            ctx.validate(*ret_ty);
        }
        Terminator::VtableCall {
            receiver,
            interface,
            method_idx: _,
            args,
            dst: _,
            next: _,
        } => {
            sweep_operand(ctx, receiver);
            let iface_ty = ctx.types.interface_ty(*interface);
            ctx.validate(iface_ty);
            for a in args {
                sweep_operand(ctx, a);
            }
        }
        Terminator::PanicRaise { msg } => {
            sweep_operand(ctx, msg);
        }
        Terminator::Return(opt) => {
            if let Some(op) = opt {
                sweep_operand(ctx, op);
            }
        }
    }
}

fn collect_defer_stmts(ast: &Ast, stmt: StmtId, out: &mut Vec<StmtId>) {
    match ast.stmt_kind(stmt) {
        StmtKind::Defer { .. } => out.push(stmt),
        StmtKind::Block(range) => {
            for &s in ast.stmt_slice(range) {
                collect_defer_stmts(ast, s, out);
            }
        }
        StmtKind::If {
            then_block,
            else_branch,
            ..
        } => {
            collect_defer_stmts(ast, then_block, out);
            if let Some(eb) = else_branch {
                collect_defer_stmts(ast, eb, out);
            }
        }
        StmtKind::Match { arms, .. } => {
            for &aid in ast.match_arm_slice(arms) {
                let body = ast.match_arms.body()[aid.index()];
                collect_defer_stmts(ast, body, out);
            }
        }
        StmtKind::Select { arms } => {
            for &aid in ast.select_arm_slice(arms) {
                let body = ast.select_arms.body()[aid.index()];
                collect_defer_stmts(ast, body, out);
            }
        }
        StmtKind::For { body, .. }
        | StmtKind::ForRange { body, .. }
        | StmtKind::Labeled { body, .. } => {
            collect_defer_stmts(ast, body, out);
        }
        _ => {}
    }
}

struct LoopTargets {
    label: Option<(Symbol, SyntaxContext)>,
    continue_bb: BlockId,
    break_bb: BlockId,
}

enum PreparedLhs {
    Discard,
    MapIndex {
        map_tmp: LocalId,
        key_tmp: LocalId,
        key_ty: TyId,
        val_ty: TyId,
    },
    Place {
        place: Place,
    },
}

#[derive(Clone)]
struct PatObligation {
    place: Place,
    ty: TyId,
    pat: PatternId,
}

struct FnBuilder<'a> {
    ast: &'a Ast,
    typed: &'a TypedPackage,
    plan: &'a MonoPlan,
    extern_wrapper_ids: &'a [Option<MonoFuncId>],
    interner: &'a Interner,
    orig_func: Option<mink_sema::FuncId>,
    mono_id: MonoFuncId,
    type_args: &'a [TyId],
    types: &'a mut TypeArena,
    return_ty: TyId,
    locals: &'a mut Vec<MirLocal>,
    blocks: Vec<BasicBlock>,
    current: BlockId,
    current_span: Span,
    loop_stack: Vec<LoopTargets>,
    defers: Vec<DeferSlot>,
    defer_stmt_to_slot: HashMap<StmtId, usize>,
    assoc_overflows: &'a mut Vec<Span>,
    validator: &'a mut NominalValidator,
}

impl<'a> FnBuilder<'a> {
    #[inline]
    fn resolve_global(&self, orig_gid: GlobalId) -> GlobalId {
        self.plan.global_id_map[&orig_gid]
    }

    fn record_assoc_overflow(&mut self, span: Span) {
        if !self.assoc_overflows.contains(&span) {
            self.assoc_overflows.push(span);
        }
    }

    fn validate_ty(&mut self, ty: TyId, span: Span) {
        self.validator
            .validate(self.types, self.typed, ty, span, self.assoc_overflows);
    }

    fn sub_ty_with_args(&mut self, ty: TyId, args: &[TyId], span: Span) -> TyId {
        let res = if args.is_empty() {
            ty
        } else {
            let (res, overflowed) = substitute_ty_checked(self.types, ty, args, &self.typed.impls);
            if overflowed {
                self.record_assoc_overflow(span);
                return TyId::ERROR;
            }
            res
        };
        self.validate_ty(res, span);
        self.types
            .precompute_newtype_peels(&self.typed.newtypes, &self.typed.impls);
        self.types
            .ensure_newtype_peels_deep(res, &self.typed.newtypes, &self.typed.impls);
        res
    }

    fn sub_ty(&mut self, ty: TyId, span: Span) -> TyId {
        self.sub_ty_with_args(ty, self.type_args, span)
    }

    fn expr_ty(&mut self, id: ExprId) -> TyId {
        self.sub_ty(self.typed.expr_types[id.index()], self.ast.expr_span(id))
    }

    fn new_block(&mut self) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(BasicBlock {
            stmts: Vec::new(),
            stmt_spans: Vec::new(),
            term: Terminator::Unreachable,
            term_span: Span::DUMMY,
        });
        id
    }

    fn new_temp(&mut self, ty: TyId) -> LocalId {
        self.types
            .precompute_newtype_peels(&self.typed.newtypes, &self.typed.impls);
        self.types
            .ensure_newtype_peels_deep(ty, &self.typed.newtypes, &self.typed.impls);
        let storage = if self.types.is_aggregate(ty) {
            Storage::Stack
        } else {
            Storage::Register
        };
        let id = LocalId(self.locals.len() as u32);
        self.locals.push(MirLocal {
            id,
            name: format!("_t{}", id.0),
            ty,
            storage,
        });
        id
    }

    fn new_heap_temp(&mut self, ty: TyId) -> LocalId {
        self.types
            .precompute_newtype_peels(&self.typed.newtypes, &self.typed.impls);
        self.types
            .ensure_newtype_peels_deep(ty, &self.typed.newtypes, &self.typed.impls);
        let id = LocalId(self.locals.len() as u32);
        self.locals.push(MirLocal {
            id,
            name: format!("_t{}", id.0),
            ty,
            storage: Storage::Heap,
        });
        let layout = layout_of(
            ty,
            self.types,
            &self.typed.structs,
            &self.typed.enums,
            &self.typed.newtypes,
            &self.typed.impls,
        );
        self.push_stmt(MirStmt::HeapAlloc { dst: id, layout });
        id
    }

    fn register_defer_slot(&mut self, stmt_id: StmtId) {
        let StmtKind::Defer { expr } = self.ast.stmt_kind(stmt_id) else {
            return;
        };

        let stmt_span = self.ast.stmt_span(stmt_id);
        let (target, param_tys): (DeferTarget, Vec<TyId>) = match self.ast.expr_kind(expr) {
            ExprKind::Call { callee, .. } => {
                if let Some(&ext_id) = self.plan.extern_call_targets.get(&(self.mono_id, expr)) {
                    let tys = self.plan.extern_funcs[ext_id.index()].params.clone();
                    (DeferTarget::Extern(ext_id), tys)
                } else if let Some(&callee_mono) = self.plan.call_targets.get(&(self.mono_id, expr))
                {
                    let mono = &self.plan.functions[callee_mono.index()];
                    let sig = &self.typed.functions[mono.orig_func.index()];
                    let param_count = sig.total_param_count();
                    let raw_tys: Vec<TyId> = self.typed.func_locals[sig.id.index()]
                        .iter()
                        .take(param_count)
                        .map(|p| p.ty)
                        .collect();
                    let tys = raw_tys
                        .into_iter()
                        .map(|ty| self.sub_ty_with_args(ty, &mono.type_args, stmt_span))
                        .collect();
                    (DeferTarget::Direct(callee_mono), tys)
                } else {
                    let callee_ty = self.expr_ty(callee);
                    let TyKind::Func { params, ret, .. } =
                        self.types.underlying_kind(callee_ty).clone()
                    else {
                        return;
                    };
                    let callee_local = self.new_temp(callee_ty);
                    (
                        DeferTarget::Indirect {
                            callee_local,
                            param_tys: params.clone(),
                            ret_ty: ret,
                        },
                        params,
                    )
                }
            }
            ExprKind::MethodCall { .. } => {
                if let Some(fic) = self.typed.expr_field_index_calls[expr.index()].clone() {
                    let elem_ty = self.sub_ty(fic.elem_ty, stmt_span);
                    self.types.ensure_newtype_peels_deep(
                        elem_ty,
                        &self.typed.newtypes,
                        &self.typed.impls,
                    );
                    let TyKind::Func { params, ret, .. } =
                        self.types.underlying_kind(elem_ty).clone()
                    else {
                        return;
                    };
                    let callee_local = self.new_temp(elem_ty);
                    (
                        DeferTarget::Indirect {
                            callee_local,
                            param_tys: params.clone(),
                            ret_ty: ret,
                        },
                        params,
                    )
                } else if let Some(Resolution::Global(orig_gid)) =
                    self.typed.expr_resolutions[expr.index()]
                {
                    let mono_gid = self.resolve_global(orig_gid);
                    let global_ty = self.plan.globals[mono_gid.index()].ty;
                    self.types.ensure_newtype_peels_deep(
                        global_ty,
                        &self.typed.newtypes,
                        &self.typed.impls,
                    );
                    let callee_ty = if self.typed.expr_index_insts[expr.index()].is_some() {
                        match *self.types.underlying_kind(global_ty) {
                            TyKind::Slice(elem_ty) | TyKind::Array(elem_ty, _) => elem_ty,
                            _ => return,
                        }
                    } else {
                        global_ty
                    };
                    self.types.ensure_newtype_peels_deep(
                        callee_ty,
                        &self.typed.newtypes,
                        &self.typed.impls,
                    );
                    let TyKind::Func { params, ret, .. } =
                        self.types.underlying_kind(callee_ty).clone()
                    else {
                        return;
                    };
                    let callee_local = self.new_temp(callee_ty);
                    (
                        DeferTarget::Indirect {
                            callee_local,
                            param_tys: params.clone(),
                            ret_ty: ret,
                        },
                        params,
                    )
                } else {
                    let Some(mc) = self.typed.expr_method_calls[expr.index()] else {
                        return;
                    };
                    match mc.dispatch {
                        MethodDispatch::Direct(_) | MethodDispatch::InterfaceBound { .. } => {
                            if let Some(&ext_id) =
                                self.plan.extern_call_targets.get(&(self.mono_id, expr))
                            {
                                let tys = self.plan.extern_funcs[ext_id.index()].params.clone();
                                (DeferTarget::Extern(ext_id), tys)
                            } else {
                                let Some(&callee_mono) =
                                    self.plan.call_targets.get(&(self.mono_id, expr))
                                else {
                                    return;
                                };
                                let mono = &self.plan.functions[callee_mono.index()];
                                let sig = &self.typed.functions[mono.orig_func.index()];
                                let param_count = sig.total_param_count();
                                let raw_tys: Vec<TyId> = self.typed.func_locals[sig.id.index()]
                                    .iter()
                                    .take(param_count)
                                    .map(|p| p.ty)
                                    .collect();
                                let tys = raw_tys
                                    .into_iter()
                                    .map(|ty| self.sub_ty_with_args(ty, &mono.type_args, stmt_span))
                                    .collect();
                                (DeferTarget::Direct(callee_mono), tys)
                            }
                        }
                        MethodDispatch::Dynamic {
                            interface,
                            method_idx,
                            ..
                        } => {
                            let iface_ty = self.types.interface_ty(interface);
                            let im = &self.typed.interfaces[interface.index()].methods
                                [method_idx as usize];
                            let ret_ty = im.return_ty;
                            let mut tys = Vec::with_capacity(1 + im.params.len());
                            tys.push(iface_ty);
                            for &(_, pty, _) in &im.params {
                                tys.push(pty);
                            }
                            self.validate_ty(iface_ty, stmt_span);
                            for &pty in &tys[1..] {
                                self.validate_ty(pty, stmt_span);
                            }
                            self.validate_ty(ret_ty, stmt_span);
                            (
                                DeferTarget::Dynamic {
                                    interface,
                                    method_idx,
                                },
                                tys,
                            )
                        }
                    }
                }
            }
            _ => return,
        };

        let active_flag = self.new_temp(TyId::BOOL);
        self.push_stmt(MirStmt::Assign {
            dst: Place::local(active_flag),
            rvalue: Rvalue::Use(Operand::ConstBool(false)),
        });

        let mut arg_locals = Vec::with_capacity(param_tys.len());
        for pty in param_tys {
            arg_locals.push(self.new_temp(pty));
        }

        let slot_idx = self.defers.len();
        self.defers.push(DeferSlot {
            active_flag,
            target,
            arg_locals,
            span: stmt_span,
        });
        self.defer_stmt_to_slot.insert(stmt_id, slot_idx);
    }

    fn is_terminated(&self, bb: BlockId) -> bool {
        !matches!(self.blocks[bb.index()].term, Terminator::Unreachable)
    }

    #[inline]
    fn with_span<T>(&mut self, span: Span, f: impl FnOnce(&mut Self) -> T) -> T {
        let prev = self.current_span;
        if !span.is_dummy() {
            self.current_span = span;
        }
        let out = f(self);
        self.current_span = prev;
        out
    }

    fn push_stmt(&mut self, stmt: MirStmt) {
        self.push_stmt_spanned(stmt, self.current_span);
    }

    fn push_stmt_spanned(&mut self, stmt: MirStmt, span: Span) {
        if !self.is_terminated(self.current) {
            let bb = &mut self.blocks[self.current.index()];
            bb.stmts.push(stmt);
            bb.stmt_spans.push(span);
        }
    }

    fn terminate(&mut self, term: Terminator) {
        self.terminate_spanned(term, self.current_span);
    }

    fn terminate_spanned(&mut self, term: Terminator, span: Span) {
        if !self.is_terminated(self.current) {
            let bb = &mut self.blocks[self.current.index()];
            bb.term = term;
            bb.term_span = span;
        }
    }

    fn emit_defer_chain(&mut self) {
        for idx in (0..self.defers.len()).rev() {
            let flag = self.defers[idx].active_flag;
            let defer_span = self.defers[idx].span;
            let args: Vec<Operand> = self.defers[idx]
                .arg_locals
                .iter()
                .map(|&l| Operand::Place(Place::local(l)))
                .collect();
            let target = self.defers[idx].target.clone();

            let run_bb = self.new_block();
            let next_bb = self.new_block();

            self.with_span(defer_span, |this| {
                this.terminate(Terminator::Branch {
                    cond: Operand::Place(Place::local(flag)),
                    then_bb: run_bb,
                    else_bb: next_bb,
                });

                this.current = run_bb;
                match target {
                    DeferTarget::Direct(callee) => {
                        this.terminate(Terminator::Call {
                            callee,
                            args,
                            dst: None,
                            next: next_bb,
                        });
                    }
                    DeferTarget::Extern(callee) => {
                        this.terminate(Terminator::CallExtern {
                            callee,
                            args,
                            dst: None,
                            next: next_bb,
                        });
                    }
                    DeferTarget::Dynamic {
                        interface,
                        method_idx,
                    } => {
                        let mut it = args.into_iter();
                        let receiver = it.next().expect("dynamic defer missing receiver");
                        let rest: Vec<Operand> = it.collect();
                        this.terminate(Terminator::VtableCall {
                            receiver,
                            interface,
                            method_idx,
                            args: rest,
                            dst: None,
                            next: next_bb,
                        });
                    }
                    DeferTarget::Indirect {
                        callee_local,
                        param_tys,
                        ret_ty,
                    } => {
                        this.terminate(Terminator::CallIndirect {
                            callee: Operand::Place(Place::local(callee_local)),
                            args,
                            param_tys,
                            ret_ty,
                            dst: None,
                            next: next_bb,
                        });
                    }
                }
            });

            self.current = next_bb;
        }
    }

    fn emit_return(&mut self, val: Option<Operand>) {
        if self.defers.is_empty() {
            self.terminate(Terminator::Return(val));
            return;
        }

        let saved_ret = val.map(|op| {
            let tmp = self.new_temp(self.return_ty);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(tmp),
                rvalue: Rvalue::Use(op),
            });
            Operand::Place(Place::local(tmp))
        });

        self.push_stmt(MirStmt::PanicLeave);
        self.emit_defer_chain();
        self.terminate(Terminator::Return(saved_ret));
    }

    fn lower_stmt(&mut self, id: StmtId) {
        let span = self.ast.stmt_span(id);
        self.with_span(span, |this| this.lower_stmt_inner(id));
    }

    fn lower_stmt_inner(&mut self, id: StmtId) {
        if self.is_terminated(self.current) {
            return;
        }
        match self.ast.stmt_kind(id) {
            StmtKind::Block(range) => {
                for &sid in self.ast.stmt_slice(range) {
                    if self.is_terminated(self.current) {
                        break;
                    }
                    self.lower_stmt(sid);
                }
            }
            StmtKind::ShortVarDecl { init, .. } => {
                if let Some(dst) = self.typed.stmt_locals[id.index()] {
                    self.emit_heap_alloc_if_needed(dst);
                    self.lower_expr_into(init, Place::local(dst));
                }
            }
            StmtKind::MultiShortVarDecl { values, .. } => {
                self.lower_multi_short_var_decl(id, values);
            }
            StmtKind::VarDecl { init, .. } => {
                if let (Some(init), Some(dst)) = (init, self.typed.stmt_locals[id.index()]) {
                    self.emit_heap_alloc_if_needed(dst);
                    self.lower_expr_into(init, Place::local(dst));
                }
            }
            StmtKind::Const { .. } => {}
            StmtKind::Assign { target, value } => {
                if self.is_blank_target(target) {
                    let tmp_ty = self.coerced_expr_ty(value);
                    let tmp = self.new_temp(tmp_ty);
                    self.lower_expr_into(value, Place::local(tmp));
                    return;
                }
                if let ExprKind::Index { base, index } = self.ast.expr_kind(target) {
                    let base_ty = self.expr_ty(base);
                    if let TyKind::Map(key_ty, val_ty) = *self.types.underlying_kind(base_ty) {
                        let mut map_op = self.lower_expr(base);
                        if self.expr_may_mutate(index) || self.expr_may_mutate(value) {
                            map_op = self.snapshot_if_aliased_place(map_op, base_ty);
                        }
                        let mut key_op = self.lower_expr(index);
                        if self.expr_may_mutate(value) {
                            key_op = self.snapshot_if_aliased_place(key_op, key_ty);
                        }
                        let val_op = self.lower_expr(value);
                        self.push_stmt(MirStmt::MapSet {
                            map: map_op,
                            key: key_op,
                            key_ty,
                            val: val_op,
                            val_ty,
                        });
                        return;
                    }
                }
                if let ExprKind::GenericInst { base, .. } = self.ast.expr_kind(target)
                    && let Some(idx_inst) = self.typed.expr_index_insts[target.index()].clone()
                {
                    let base_ty = self.expr_ty(base);
                    if let TyKind::Map(key_ty, val_ty) = *self.types.underlying_kind(base_ty) {
                        let target_span = self.ast.expr_span(target);
                        let mut map_op = self.lower_expr(base);
                        if self.expr_may_mutate(value) {
                            map_op = self.snapshot_if_aliased_place(map_op, base_ty);
                        }
                        let mut key_op = self
                            .lower_index_inst_operand(&idx_inst, target_span)
                            .unwrap_or(Operand::ConstInt(0, key_ty));
                        if self.expr_may_mutate(value) {
                            key_op = self.snapshot_if_aliased_place(key_op, key_ty);
                        }
                        let val_op = self.lower_expr(value);
                        self.push_stmt(MirStmt::MapSet {
                            map: map_op,
                            key: key_op,
                            key_ty,
                            val: val_op,
                            val_ty,
                        });
                        return;
                    }
                }
                let dst = if self.expr_may_mutate(value) && self.target_needs_freeze(target) {
                    self.lower_frozen_place(target)
                } else {
                    self.lower_place(target)
                };
                self.lower_expr_into(value, dst);
            }
            StmtKind::MultiAssign { targets, values } => {
                self.lower_multi_assign(targets, values);
            }
            StmtKind::CompoundAssign { op, target, value } => {
                let target_ty = self.expr_ty(target);
                let value_may_mutate = self.expr_may_mutate(value);
                let dst = if value_may_mutate && self.target_needs_freeze(target) {
                    self.lower_frozen_place(target)
                } else {
                    self.lower_place(target)
                };
                let lhs = if value_may_mutate {
                    self.snapshot_if_aliased_place(Operand::Place(dst.clone()), target_ty)
                } else {
                    Operand::Place(dst.clone())
                };
                let rhs = self.lower_expr(value);
                let tmp = self.new_temp(target_ty);
                let rvalue =
                    if self.types.peel_newtype(target_ty) == TyId::STRING && op == BinaryOp::Add {
                        Rvalue::StrConcat { lhs, rhs }
                    } else {
                        Rvalue::Binary { op, lhs, rhs }
                    };
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(tmp),
                    rvalue,
                });
                self.push_stmt(MirStmt::Assign {
                    dst,
                    rvalue: Rvalue::Use(Operand::Place(Place::local(tmp))),
                });
            }
            StmtKind::Expr(expr) => {
                let _ = self.lower_expr(expr);
            }
            StmtKind::Go { expr } => {
                self.lower_go_stmt(expr);
            }
            StmtKind::Send { chan, value } => {
                let chan_ty = self.expr_ty(chan);
                let elem_ty = match *self.types.underlying_kind(chan_ty) {
                    TyKind::Chan(e) => e,
                    _ => TyId::ERROR,
                };
                let mut ch_op = self.lower_expr(chan);
                if self.expr_may_mutate(value) {
                    ch_op = self.snapshot_if_aliased_place(ch_op, chan_ty);
                }
                let val_op = self.lower_expr(value);
                self.push_stmt(MirStmt::ChanSend {
                    chan: ch_op,
                    value: val_op,
                    elem_ty,
                });
            }
            StmtKind::Select { arms } => {
                let arm_ids: Vec<_> = self.ast.select_arm_slice(arms).to_vec();
                let arm_may_mutate: Vec<bool> = arm_ids
                    .iter()
                    .map(|&aid| match self.ast.select_arms.kind()[aid.index()] {
                        mink_ast::SelectArmKind::Recv { chan, .. } => self.expr_may_mutate(chan),
                        mink_ast::SelectArmKind::Send { chan, value } => {
                            self.expr_may_mutate(chan) || self.expr_may_mutate(value)
                        }
                        mink_ast::SelectArmKind::Default => false,
                    })
                    .collect();
                let mut cases = Vec::new();
                let mut case_bodies = Vec::new();
                let mut default_body = None;

                for (arm_idx, aid) in arm_ids.into_iter().enumerate() {
                    let later_mutates = arm_may_mutate[arm_idx + 1..].iter().any(|&m| m);
                    let body = self.ast.select_arms.body()[aid.index()];
                    match self.ast.select_arms.kind()[aid.index()] {
                        mink_ast::SelectArmKind::Recv { chan, .. } => {
                            let chan_ty = self.expr_ty(chan);
                            let elem_ty = match *self.types.underlying_kind(chan_ty) {
                                TyKind::Chan(e) => e,
                                _ => TyId::ERROR,
                            };
                            let mut ch_op = self.lower_expr(chan);
                            if later_mutates {
                                ch_op = self.snapshot_if_aliased_place(ch_op, chan_ty);
                            }
                            let dst = self.typed.select_arm_locals[aid.index()];
                            if let Some(lid) = dst
                                && self.locals[lid.index()].storage == Storage::Heap
                            {
                                let l_ty = self.locals[lid.index()].ty;
                                let layout = layout_of(
                                    l_ty,
                                    self.types,
                                    &self.typed.structs,
                                    &self.typed.enums,
                                    &self.typed.newtypes,
                                    &self.typed.impls,
                                );
                                self.with_span(self.ast.expr_span(chan), |this| {
                                    this.push_stmt(MirStmt::HeapAlloc { dst: lid, layout });
                                });
                            }
                            cases.push(MirSelectCase::Recv {
                                chan: ch_op,
                                elem_ty,
                                dst,
                            });
                            case_bodies.push(body);
                        }
                        mink_ast::SelectArmKind::Send { chan, value } => {
                            let chan_ty = self.expr_ty(chan);
                            let elem_ty = match *self.types.underlying_kind(chan_ty) {
                                TyKind::Chan(e) => e,
                                _ => TyId::ERROR,
                            };
                            let mut ch_op = self.lower_expr(chan);
                            if self.expr_may_mutate(value) || later_mutates {
                                ch_op = self.snapshot_if_aliased_place(ch_op, chan_ty);
                            }
                            let mut val_op = self.lower_expr(value);
                            if later_mutates {
                                val_op = self.snapshot_if_aliased_place(val_op, elem_ty);
                            }
                            cases.push(MirSelectCase::Send {
                                chan: ch_op,
                                value: val_op,
                                elem_ty,
                            });
                            case_bodies.push(body);
                        }
                        mink_ast::SelectArmKind::Default => {
                            default_body = Some(body);
                        }
                    }
                }

                let winner_local = self.new_temp(TyId::INT);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(winner_local),
                    rvalue: Rvalue::Select {
                        cases,
                        has_default: default_body.is_some(),
                    },
                });

                let merge_bb = self.new_block();
                let mut any_reaches_merge = false;

                for (idx, body) in case_bodies.into_iter().enumerate() {
                    let arm_bb = self.new_block();
                    let next_bb = self.new_block();
                    let cmp_tmp = self.new_temp(TyId::BOOL);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(cmp_tmp),
                        rvalue: Rvalue::Binary {
                            op: BinaryOp::Eq,
                            lhs: Operand::Place(Place::local(winner_local)),
                            rhs: Operand::ConstInt(idx as i64, TyId::INT),
                        },
                    });
                    self.terminate(Terminator::Branch {
                        cond: Operand::Place(Place::local(cmp_tmp)),
                        then_bb: arm_bb,
                        else_bb: next_bb,
                    });

                    self.current = arm_bb;
                    self.lower_stmt(body);
                    if !self.is_terminated(self.current) {
                        self.terminate(Terminator::Goto(merge_bb));
                        any_reaches_merge = true;
                    }
                    self.current = next_bb;
                }

                if let Some(def_body) = default_body {
                    self.lower_stmt(def_body);
                    if !self.is_terminated(self.current) {
                        self.terminate(Terminator::Goto(merge_bb));
                        any_reaches_merge = true;
                    }
                } else if !self.is_terminated(self.current) {
                    self.terminate(Terminator::Unreachable);
                }

                self.current = merge_bb;
                if !any_reaches_merge {
                    self.terminate(Terminator::Unreachable);
                }
            }
            StmtKind::Defer { expr } => {
                let Some(&slot_idx) = self.defer_stmt_to_slot.get(&id) else {
                    return;
                };
                if let DeferTarget::Indirect { callee_local, .. } = self.defers[slot_idx].target {
                    match self.ast.expr_kind(expr) {
                        ExprKind::Call { callee, .. } => {
                            let callee_op = self.lower_expr(callee);
                            self.push_stmt(MirStmt::Assign {
                                dst: Place::local(callee_local),
                                rvalue: Rvalue::Use(callee_op),
                            });
                        }
                        ExprKind::MethodCall { receiver, .. } => {
                            if let Some(fic) =
                                self.typed.expr_field_index_calls[expr.index()].clone()
                                && let Some((callee_op, _, _)) =
                                    self.lower_field_index_callee(expr, receiver, &fic)
                            {
                                self.push_stmt(MirStmt::Assign {
                                    dst: Place::local(callee_local),
                                    rvalue: Rvalue::Use(callee_op),
                                });
                            } else if let Some(Resolution::Global(orig_gid)) =
                                self.typed.expr_resolutions[expr.index()]
                            {
                                if let Some(idx_inst) =
                                    self.typed.expr_index_insts[expr.index()].clone()
                                {
                                    let call_span = self.ast.expr_span(expr);
                                    if let Some((callee_op, _, _)) = self
                                        .lower_global_indexed_callee(orig_gid, &idx_inst, call_span)
                                    {
                                        self.push_stmt(MirStmt::Assign {
                                            dst: Place::local(callee_local),
                                            rvalue: Rvalue::Use(callee_op),
                                        });
                                    }
                                } else {
                                    let mono_gid = self.resolve_global(orig_gid);
                                    self.push_stmt(MirStmt::Assign {
                                        dst: Place::local(callee_local),
                                        rvalue: Rvalue::Use(Operand::Place(Place::global(
                                            mono_gid,
                                        ))),
                                    });
                                }
                            }
                        }
                        _ => {}
                    }
                }
                let arg_ops = self.lower_call_args_for_defer(expr);
                let arg_locals = self.defers[slot_idx].arg_locals.clone();
                let flag = self.defers[slot_idx].active_flag;
                for (dst_local, op) in arg_locals.into_iter().zip(arg_ops) {
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(dst_local),
                        rvalue: Rvalue::Use(op),
                    });
                }
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(flag),
                    rvalue: Rvalue::Use(Operand::ConstBool(true)),
                });
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let cond_op = self.lower_expr(cond);
                let then_bb = self.new_block();
                let else_bb = self.new_block();
                let merge_bb = self.new_block();

                self.terminate(Terminator::Branch {
                    cond: cond_op,
                    then_bb,
                    else_bb,
                });

                self.current = then_bb;
                self.lower_stmt(then_block);
                if !self.is_terminated(self.current) {
                    self.terminate(Terminator::Goto(merge_bb));
                }

                self.current = else_bb;
                if let Some(eb) = else_branch {
                    self.lower_stmt(eb);
                }
                if !self.is_terminated(self.current) {
                    self.terminate(Terminator::Goto(merge_bb));
                }

                self.current = merge_bb;
            }
            StmtKind::Match { scrutinee, arms } => {
                let scrutinee_ty = self.expr_ty(scrutinee);
                let scrutinee_local = self.new_temp(scrutinee_ty);
                self.lower_expr_into(scrutinee, Place::local(scrutinee_local));
                let scrutinee_place = Place::local(scrutinee_local);

                let arm_ids: Vec<_> = self.ast.match_arm_slice(arms).to_vec();
                let merge_bb = self.new_block();
                let mut any_reaches_merge = false;

                for aid in arm_ids {
                    let pat = self.ast.match_arms.pattern()[aid.index()];
                    let guard = self.ast.match_arms.guard()[aid.index()];
                    let body = self.ast.match_arms.body()[aid.index()];
                    let arm_bb = self.new_block();
                    let next_bb = self.new_block();

                    let stage_all_bindings =
                        guard.is_some() && self.pattern_has_overlapping_or(pat);
                    let staged_bindings =
                        self.collect_staged_pattern_bindings(pat, stage_all_bindings);
                    let staging: HashMap<LocalId, LocalId> = staged_bindings
                        .iter()
                        .map(|&lid| (lid, self.new_temp(self.locals[lid.index()].ty)))
                        .collect();

                    match guard {
                        None => {
                            if staged_bindings.is_empty() {
                                self.lower_pattern_test(
                                    &scrutinee_place,
                                    scrutinee_ty,
                                    pat,
                                    arm_bb,
                                    next_bb,
                                    &staging,
                                );
                            } else {
                                let box_bb = self.new_block();
                                self.lower_pattern_test(
                                    &scrutinee_place,
                                    scrutinee_ty,
                                    pat,
                                    box_bb,
                                    next_bb,
                                    &staging,
                                );
                                self.current = box_bb;
                                self.emit_staged_pattern_bindings(&staged_bindings, &staging);
                                self.terminate(Terminator::Goto(arm_bb));
                            }
                        }
                        Some(guard_expr) => {
                            self.lower_guarded_arm_pattern(
                                &scrutinee_place,
                                scrutinee_ty,
                                pat,
                                guard_expr,
                                arm_bb,
                                next_bb,
                                &staged_bindings,
                                &staging,
                            );
                        }
                    }

                    self.current = arm_bb;
                    self.lower_stmt(body);
                    if !self.is_terminated(self.current) {
                        self.terminate(Terminator::Goto(merge_bb));
                        any_reaches_merge = true;
                    }

                    self.current = next_bb;
                }

                if !self.is_terminated(self.current) {
                    self.terminate(Terminator::Unreachable);
                }

                self.current = merge_bb;
                if !any_reaches_merge {
                    self.terminate(Terminator::Unreachable);
                }
            }
            StmtKind::For {
                init,
                cond,
                post,
                body,
            } => {
                self.lower_for_stmt(init, cond, post, body, None);
            }
            StmtKind::ForRange { iter, body, .. } => {
                self.lower_for_range_stmt(id, iter, body, None);
            }
            StmtKind::Labeled { label, body, .. } => {
                let label_key = Some((label, self.ast.stmt_context(id)));
                match self.ast.stmt_kind(body) {
                    StmtKind::For {
                        init,
                        cond,
                        post,
                        body: loop_body,
                    } => {
                        self.lower_for_stmt(init, cond, post, loop_body, label_key);
                    }
                    StmtKind::ForRange {
                        iter,
                        body: loop_body,
                        ..
                    } => {
                        self.lower_for_range_stmt(body, iter, loop_body, label_key);
                    }
                    _ => self.lower_stmt(body),
                }
            }
            StmtKind::Return(expr) => {
                let val = expr.map(|e| self.lower_expr(e));
                self.emit_return(val);
            }
            StmtKind::Break(label) => {
                let key = label.map(|(s, _)| (s, self.ast.stmt_context(id)));
                if let Some(targets) = self.resolve_loop_target(key) {
                    self.terminate(Terminator::Goto(targets.break_bb));
                }
            }
            StmtKind::Continue(label) => {
                let key = label.map(|(s, _)| (s, self.ast.stmt_context(id)));
                if let Some(targets) = self.resolve_loop_target(key) {
                    self.terminate(Terminator::Goto(targets.continue_bb));
                }
            }
            StmtKind::MacroCall { .. } | StmtKind::Error => {}
        }
    }

    fn resolve_loop_target(&self, label: Option<(Symbol, SyntaxContext)>) -> Option<&LoopTargets> {
        match label {
            None => self.loop_stack.last(),
            Some(key) => self.loop_stack.iter().rev().find(|t| t.label == Some(key)),
        }
    }

    fn coerced_expr_ty(&mut self, expr: ExprId) -> TyId {
        if let Some(coercion) = self.typed.expr_interface_coercions[expr.index()] {
            let iface_ty = self.types.interface_ty(coercion.target_interface());
            self.validate_ty(iface_ty, self.ast.expr_span(expr));
            iface_ty
        } else {
            self.expr_ty(expr)
        }
    }

    fn emit_heap_alloc_if_needed(&mut self, dst: LocalId) {
        if self.locals[dst.index()].storage == Storage::Heap {
            let ty = self.locals[dst.index()].ty;
            let layout = layout_of(
                ty,
                self.types,
                &self.typed.structs,
                &self.typed.enums,
                &self.typed.newtypes,
                &self.typed.impls,
            );
            self.push_stmt(MirStmt::HeapAlloc { dst, layout });
        }
    }

    fn is_blank_target(&self, expr: ExprId) -> bool {
        matches!(
            self.ast.expr_kind(expr),
            ExprKind::Ident(sym) if self.interner.resolve(sym) == "_"
        ) && self.typed.expr_resolutions[expr.index()].is_none()
    }

    fn lower_for_stmt(
        &mut self,
        init: Option<StmtId>,
        cond: Option<ExprId>,
        post: Option<StmtId>,
        body: StmtId,
        label: Option<(Symbol, SyntaxContext)>,
    ) {
        if let Some(init_stmt) = init {
            self.lower_stmt(init_stmt);
        }
        let head_bb = self.new_block();
        let body_bb = self.new_block();
        let post_bb = if post.is_some() {
            Some(self.new_block())
        } else {
            None
        };
        let exit_bb = self.new_block();

        self.terminate(Terminator::Goto(head_bb));

        self.current = head_bb;
        match cond {
            Some(c) => {
                let cond_span = self.ast.expr_span(c);
                self.with_span(cond_span, |this| {
                    let cond_op = this.lower_expr(c);
                    this.terminate(Terminator::Branch {
                        cond: cond_op,
                        then_bb: body_bb,
                        else_bb: exit_bb,
                    });
                });
            }
            None => {
                self.terminate(Terminator::Goto(body_bb));
            }
        }

        let continue_target = post_bb.unwrap_or(head_bb);
        self.loop_stack.push(LoopTargets {
            label,
            continue_bb: continue_target,
            break_bb: exit_bb,
        });
        self.current = body_bb;
        self.lower_stmt(body);
        if !self.is_terminated(self.current) {
            self.terminate(Terminator::Goto(continue_target));
        }
        self.loop_stack.pop();

        if let (Some(p_bb), Some(post_stmt)) = (post_bb, post) {
            self.current = p_bb;
            self.lower_stmt(post_stmt);
            if !self.is_terminated(self.current) {
                self.terminate(Terminator::Goto(head_bb));
            }
        }

        self.current = exit_bb;
    }

    fn lower_for_range_stmt(
        &mut self,
        id: StmtId,
        iter: ExprId,
        body: StmtId,
        label: Option<(Symbol, SyntaxContext)>,
    ) {
        let span = self.ast.stmt_span(id);
        self.with_span(span, |this| {
            this.lower_for_range_stmt_inner(id, iter, body, label)
        });
    }

    fn lower_for_range_stmt_inner(
        &mut self,
        id: StmtId,
        iter: ExprId,
        body: StmtId,
        label: Option<(Symbol, SyntaxContext)>,
    ) {
        let (index_local, value_local) =
            self.typed.stmt_for_range_locals[id.index()].unwrap_or((None, None));
        let iter_ty = self.expr_ty(iter);
        let iter_tmp = self.new_temp(iter_ty);
        self.lower_expr_into(iter, Place::local(iter_tmp));

        if let TyKind::Chan(elem_ty) = *self.types.underlying_kind(iter_ty) {
            let opt_ty = self.types.option_ty(elem_ty);
            let opt_tmp = self.new_temp(opt_ty);
            let head_bb = self.new_block();
            let body_bb = self.new_block();
            let exit_bb = self.new_block();

            self.terminate(Terminator::Goto(head_bb));

            self.current = head_bb;
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(opt_tmp),
                rvalue: Rvalue::ChanRecv {
                    chan: Operand::Place(Place::local(iter_tmp)),
                    elem_ty,
                },
            });
            let tag_tmp = self.new_temp(TyId::U32);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(tag_tmp),
                rvalue: Rvalue::EnumTag(Operand::Place(Place::local(opt_tmp))),
            });
            let ok_tmp = self.new_temp(TyId::BOOL);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(ok_tmp),
                rvalue: Rvalue::Binary {
                    op: BinaryOp::Eq,
                    lhs: Operand::Place(Place::local(tag_tmp)),
                    rhs: Operand::ConstInt(1, TyId::U32),
                },
            });
            self.terminate(Terminator::Branch {
                cond: Operand::Place(Place::local(ok_tmp)),
                then_bb: body_bb,
                else_bb: exit_bb,
            });

            self.current = body_bb;
            if let Some(val_lid) = index_local {
                self.emit_heap_alloc_if_needed(val_lid);
                let mut p = Place::local(opt_tmp);
                p.projections.push(Projection::VariantField {
                    variant_idx: 1,
                    field_idx: 0,
                });
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(val_lid),
                    rvalue: Rvalue::Use(Operand::Place(p)),
                });
            }
            self.loop_stack.push(LoopTargets {
                label,
                continue_bb: head_bb,
                break_bb: exit_bb,
            });
            self.lower_stmt(body);
            if !self.is_terminated(self.current) {
                self.terminate(Terminator::Goto(head_bb));
            }
            self.loop_stack.pop();

            self.current = exit_bb;
            return;
        }

        if self.types.peel_newtype(iter_ty) == TyId::STRING {
            let len_tmp = self.new_temp(TyId::INT);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(len_tmp),
                rvalue: Rvalue::Len {
                    target: Operand::Place(Place::local(iter_tmp)),
                    target_ty: TyId::STRING,
                },
            });

            let idx_tmp = self.new_temp(TyId::INT);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(idx_tmp),
                rvalue: Rvalue::Use(Operand::ConstInt(0, TyId::INT)),
            });

            let width_tmp = self.new_temp(TyId::INT);
            let decoded_ty = self.types.tuple(vec![TyId::I32, TyId::INT]);
            let decoded_tmp = self.new_temp(decoded_ty);

            let head_bb = self.new_block();
            let body_bb = self.new_block();
            let step_bb = self.new_block();
            let exit_bb = self.new_block();

            self.terminate(Terminator::Goto(head_bb));

            self.current = head_bb;
            let cond_tmp = self.new_temp(TyId::BOOL);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(cond_tmp),
                rvalue: Rvalue::Binary {
                    op: BinaryOp::Lt,
                    lhs: Operand::Place(Place::local(idx_tmp)),
                    rhs: Operand::Place(Place::local(len_tmp)),
                },
            });
            self.terminate(Terminator::Branch {
                cond: Operand::Place(Place::local(cond_tmp)),
                then_bb: body_bb,
                else_bb: exit_bb,
            });

            self.current = body_bb;
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(decoded_tmp),
                rvalue: Rvalue::StrDecodeRune {
                    base: Operand::Place(Place::local(iter_tmp)),
                    offset: Operand::Place(Place::local(idx_tmp)),
                },
            });
            let mut width_place = Place::local(decoded_tmp);
            width_place.projections.push(Projection::Field(1));
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(width_tmp),
                rvalue: Rvalue::Use(Operand::Place(width_place)),
            });

            if let Some(idx_lid) = index_local {
                self.emit_heap_alloc_if_needed(idx_lid);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(idx_lid),
                    rvalue: Rvalue::Use(Operand::Place(Place::local(idx_tmp))),
                });
            }
            if let Some(val_lid) = value_local {
                self.emit_heap_alloc_if_needed(val_lid);
                let mut rune_place = Place::local(decoded_tmp);
                rune_place.projections.push(Projection::Field(0));
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(val_lid),
                    rvalue: Rvalue::Use(Operand::Place(rune_place)),
                });
            }

            self.loop_stack.push(LoopTargets {
                label,
                continue_bb: step_bb,
                break_bb: exit_bb,
            });
            self.lower_stmt(body);
            if !self.is_terminated(self.current) {
                self.terminate(Terminator::Goto(step_bb));
            }
            self.loop_stack.pop();

            self.current = step_bb;
            let next_idx = self.new_temp(TyId::INT);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(next_idx),
                rvalue: Rvalue::Binary {
                    op: BinaryOp::Add,
                    lhs: Operand::Place(Place::local(idx_tmp)),
                    rhs: Operand::Place(Place::local(width_tmp)),
                },
            });
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(idx_tmp),
                rvalue: Rvalue::Use(Operand::Place(Place::local(next_idx))),
            });
            self.terminate(Terminator::Goto(head_bb));

            self.current = exit_bb;
            return;
        }

        if let TyKind::Map(key_ty, val_ty) = *self.types.underlying_kind(iter_ty) {
            let keys_slice_ty = self.types.slice_ty(key_ty);
            let keys_tmp = self.new_temp(keys_slice_ty);
            let vals_tmp = value_local.map(|_| {
                let vals_slice_ty = self.types.slice_ty(val_ty);
                self.new_temp(vals_slice_ty)
            });
            self.push_stmt(MirStmt::MapSnapshot {
                map: Operand::Place(Place::local(iter_tmp)),
                keys_dst: keys_tmp,
                vals_dst: vals_tmp,
            });

            let len_tmp = self.new_temp(TyId::INT);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(len_tmp),
                rvalue: Rvalue::Len {
                    target: Operand::Place(Place::local(keys_tmp)),
                    target_ty: keys_slice_ty,
                },
            });

            let idx_tmp = self.new_temp(TyId::INT);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(idx_tmp),
                rvalue: Rvalue::Use(Operand::ConstInt(0, TyId::INT)),
            });

            let head_bb = self.new_block();
            let body_bb = self.new_block();
            let step_bb = self.new_block();
            let exit_bb = self.new_block();

            self.terminate(Terminator::Goto(head_bb));

            self.current = head_bb;
            let cond_tmp = self.new_temp(TyId::BOOL);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(cond_tmp),
                rvalue: Rvalue::Binary {
                    op: BinaryOp::Lt,
                    lhs: Operand::Place(Place::local(idx_tmp)),
                    rhs: Operand::Place(Place::local(len_tmp)),
                },
            });
            self.terminate(Terminator::Branch {
                cond: Operand::Place(Place::local(cond_tmp)),
                then_bb: body_bb,
                else_bb: exit_bb,
            });

            self.current = body_bb;
            if let Some(k_lid) = index_local {
                self.emit_heap_alloc_if_needed(k_lid);
                let mut kp = Place::local(keys_tmp);
                kp.projections.push(Projection::Index(idx_tmp));
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(k_lid),
                    rvalue: Rvalue::Use(Operand::Place(kp)),
                });
            }
            if let (Some(v_lid), Some(vt)) = (value_local, vals_tmp) {
                self.emit_heap_alloc_if_needed(v_lid);
                let mut vp = Place::local(vt);
                vp.projections.push(Projection::Index(idx_tmp));
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(v_lid),
                    rvalue: Rvalue::Use(Operand::Place(vp)),
                });
            }

            self.loop_stack.push(LoopTargets {
                label,
                continue_bb: step_bb,
                break_bb: exit_bb,
            });
            self.lower_stmt(body);
            if !self.is_terminated(self.current) {
                self.terminate(Terminator::Goto(step_bb));
            }
            self.loop_stack.pop();

            self.current = step_bb;
            let next_idx = self.new_temp(TyId::INT);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(next_idx),
                rvalue: Rvalue::Binary {
                    op: BinaryOp::Add,
                    lhs: Operand::Place(Place::local(idx_tmp)),
                    rhs: Operand::ConstInt(1, TyId::INT),
                },
            });
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(idx_tmp),
                rvalue: Rvalue::Use(Operand::Place(Place::local(next_idx))),
            });
            self.terminate(Terminator::Goto(head_bb));

            self.current = exit_bb;
            return;
        }

        let len_tmp = self.new_temp(TyId::INT);
        self.push_stmt(MirStmt::Assign {
            dst: Place::local(len_tmp),
            rvalue: Rvalue::Len {
                target: Operand::Place(Place::local(iter_tmp)),
                target_ty: iter_ty,
            },
        });

        let idx_tmp = self.new_temp(TyId::INT);
        self.push_stmt(MirStmt::Assign {
            dst: Place::local(idx_tmp),
            rvalue: Rvalue::Use(Operand::ConstInt(0, TyId::INT)),
        });

        let head_bb = self.new_block();
        let body_bb = self.new_block();
        let step_bb = self.new_block();
        let exit_bb = self.new_block();

        self.terminate(Terminator::Goto(head_bb));

        self.current = head_bb;
        let cond_tmp = self.new_temp(TyId::BOOL);
        self.push_stmt(MirStmt::Assign {
            dst: Place::local(cond_tmp),
            rvalue: Rvalue::Binary {
                op: BinaryOp::Lt,
                lhs: Operand::Place(Place::local(idx_tmp)),
                rhs: Operand::Place(Place::local(len_tmp)),
            },
        });
        self.terminate(Terminator::Branch {
            cond: Operand::Place(Place::local(cond_tmp)),
            then_bb: body_bb,
            else_bb: exit_bb,
        });

        self.current = body_bb;
        if let Some(idx_lid) = index_local {
            self.emit_heap_alloc_if_needed(idx_lid);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(idx_lid),
                rvalue: Rvalue::Use(Operand::Place(Place::local(idx_tmp))),
            });
        }
        if let Some(val_lid) = value_local {
            self.emit_heap_alloc_if_needed(val_lid);
            let mut p = Place::local(iter_tmp);
            p.projections.push(Projection::Index(idx_tmp));
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(val_lid),
                rvalue: Rvalue::Use(Operand::Place(p)),
            });
        }

        self.loop_stack.push(LoopTargets {
            label,
            continue_bb: step_bb,
            break_bb: exit_bb,
        });
        self.lower_stmt(body);
        if !self.is_terminated(self.current) {
            self.terminate(Terminator::Goto(step_bb));
        }
        self.loop_stack.pop();

        self.current = step_bb;
        let next_idx = self.new_temp(TyId::INT);
        self.push_stmt(MirStmt::Assign {
            dst: Place::local(next_idx),
            rvalue: Rvalue::Binary {
                op: BinaryOp::Add,
                lhs: Operand::Place(Place::local(idx_tmp)),
                rhs: Operand::ConstInt(1, TyId::INT),
            },
        });
        self.push_stmt(MirStmt::Assign {
            dst: Place::local(idx_tmp),
            rvalue: Rvalue::Use(Operand::Place(Place::local(next_idx))),
        });
        self.terminate(Terminator::Goto(head_bb));

        self.current = exit_bb;
    }

    fn lower_multi_short_var_decl(&mut self, id: StmtId, values: mink_ast::IdxRange<ExprId>) {
        let Some(bindings) = self.typed.stmt_multi_locals[id.index()].clone() else {
            return;
        };
        let rhs_ids: Vec<ExprId> = self.ast.expr_slice(values).to_vec();

        if rhs_ids.len() == 1 && bindings.len() >= 2 {
            let rhs_expr = rhs_ids[0];
            let tup_ty = self.expr_ty(rhs_expr);
            let tup_tmp = self.new_temp(tup_ty);
            self.lower_expr_into(rhs_expr, Place::local(tup_tmp));
            for (i, binding_opt) in bindings.into_iter().enumerate() {
                if let Some(binding) = binding_opt {
                    if binding.is_new {
                        self.emit_heap_alloc_if_needed(binding.local);
                    }
                    let mut src = Place::local(tup_tmp);
                    src.projections.push(Projection::Field(i as u32));
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(binding.local),
                        rvalue: Rvalue::Use(Operand::Place(src)),
                    });
                }
            }
        } else if rhs_ids.len() == bindings.len() {
            let mut rhs_temps: Vec<Option<LocalId>> = Vec::with_capacity(rhs_ids.len());
            for (&rhs_expr, binding_opt) in rhs_ids.iter().zip(bindings.iter()) {
                let tmp_ty = match binding_opt {
                    Some(b) => self.locals[b.local.index()].ty,
                    None => self.coerced_expr_ty(rhs_expr),
                };
                let tmp = self.new_temp(tmp_ty);
                self.lower_expr_into(rhs_expr, Place::local(tmp));
                rhs_temps.push(binding_opt.map(|_| tmp));
            }
            for (binding_opt, tmp_opt) in bindings.into_iter().zip(rhs_temps) {
                if let (Some(binding), Some(tmp)) = (binding_opt, tmp_opt) {
                    if binding.is_new {
                        self.emit_heap_alloc_if_needed(binding.local);
                    }
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(binding.local),
                        rvalue: Rvalue::Use(Operand::Place(Place::local(tmp))),
                    });
                }
            }
        }
    }

    fn lower_frozen_lhs(&mut self, target: ExprId) -> PreparedLhs {
        let span = self.ast.expr_span(target);
        self.with_span(span, |this| this.lower_frozen_lhs_inner(target))
    }

    fn lower_frozen_lhs_inner(&mut self, target: ExprId) -> PreparedLhs {
        if self.is_blank_target(target) {
            return PreparedLhs::Discard;
        }
        if let ExprKind::Index { base, index } = self.ast.expr_kind(target) {
            let base_ty = self.expr_ty(base);
            if let TyKind::Map(key_ty, val_ty) = *self.types.underlying_kind(base_ty) {
                let map_tmp = self.new_temp(base_ty);
                self.lower_expr_into(base, Place::local(map_tmp));
                let key_tmp = self.new_temp(key_ty);
                self.lower_expr_into(index, Place::local(key_tmp));
                return PreparedLhs::MapIndex {
                    map_tmp,
                    key_tmp,
                    key_ty,
                    val_ty,
                };
            }
        }
        if let ExprKind::GenericInst { base, .. } = self.ast.expr_kind(target)
            && let Some(idx_inst) = self.typed.expr_index_insts[target.index()].clone()
        {
            let base_ty = self.expr_ty(base);
            if let TyKind::Map(key_ty, val_ty) = *self.types.underlying_kind(base_ty) {
                let target_span = self.ast.expr_span(target);
                let map_tmp = self.new_temp(base_ty);
                self.lower_expr_into(base, Place::local(map_tmp));
                let key_op = self
                    .lower_index_inst_operand(&idx_inst, target_span)
                    .unwrap_or(Operand::ConstInt(0, key_ty));
                let key_tmp = self.new_temp(key_ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(key_tmp),
                    rvalue: Rvalue::Use(key_op),
                });
                return PreparedLhs::MapIndex {
                    map_tmp,
                    key_tmp,
                    key_ty,
                    val_ty,
                };
            }
        }
        PreparedLhs::Place {
            place: self.lower_frozen_place(target),
        }
    }

    fn lower_frozen_place(&mut self, id: ExprId) -> Place {
        let span = self.ast.expr_span(id);
        self.with_span(span, |this| this.lower_frozen_place_inner(id))
    }

    fn capture_is_by_val(&self, capture_idx: u32) -> bool {
        self.orig_func
            .and_then(|orig| {
                self.typed.functions[orig.index()]
                    .captures
                    .get(capture_idx as usize)
            })
            .is_some_and(|c| c.by_val)
    }

    fn capture_place(&self, cap_ptr_local: LocalId, capture_idx: u32) -> Place {
        if self.capture_is_by_val(capture_idx) {
            Place::local(cap_ptr_local)
        } else {
            Place {
                base: PlaceBase::Local(cap_ptr_local),
                projections: vec![Projection::Deref],
            }
        }
    }

    fn lower_frozen_place_inner(&mut self, id: ExprId) -> Place {
        match self.ast.expr_kind(id) {
            ExprKind::Ident(_) | ExprKind::SelfValue => {
                match self.typed.expr_resolutions[id.index()] {
                    Some(Resolution::Local(lid)) => Place::local(lid),
                    Some(Resolution::Global(gid)) => Place::global(self.resolve_global(gid)),
                    Some(Resolution::Capture {
                        cap_ptr_local,
                        capture_idx,
                    }) => self.capture_place(cap_ptr_local, capture_idx),
                    _ => Place::local(LocalId(0)),
                }
            }
            ExprKind::Unary {
                op: UnaryOp::Deref,
                operand,
            } => {
                let ptr_ty = self.expr_ty(operand);
                let ptr_tmp = self.new_temp(ptr_ty);
                self.lower_expr_into(operand, Place::local(ptr_tmp));
                Place {
                    base: PlaceBase::Local(ptr_tmp),
                    projections: vec![Projection::Deref],
                }
            }
            ExprKind::Field { base, .. } => {
                if let Some(Resolution::Global(gid)) = self.typed.expr_resolutions[id.index()] {
                    return Place::global(self.resolve_global(gid));
                }
                let info = self.typed.expr_fields[id.index()].expect("field info missing");
                if info.auto_deref_count == 0 {
                    let mut place = self.lower_frozen_place(base);
                    place.projections.push(Projection::Field(info.field_idx));
                    place
                } else {
                    let mut cur_ty = self.expr_ty(base);
                    let mut cur_tmp = self.new_temp(cur_ty);
                    self.lower_expr_into(base, Place::local(cur_tmp));
                    for _ in 1..info.auto_deref_count {
                        let peeled = self.types.peel_newtype(cur_ty);
                        cur_ty = self.types.pointee(peeled).unwrap_or(TyId::ERROR);
                        let next_tmp = self.new_temp(cur_ty);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(next_tmp),
                            rvalue: Rvalue::Use(Operand::Place(Place {
                                base: PlaceBase::Local(cur_tmp),
                                projections: vec![Projection::Deref],
                            })),
                        });
                        cur_tmp = next_tmp;
                    }
                    Place {
                        base: PlaceBase::Local(cur_tmp),
                        projections: vec![Projection::Deref, Projection::Field(info.field_idx)],
                    }
                }
            }
            ExprKind::TupleIndex { base, .. } => {
                let info =
                    self.typed.expr_tuple_indices[id.index()].expect("tuple index info missing");
                if info.auto_deref_count == 0 {
                    let mut place = self.lower_frozen_place(base);
                    place.projections.push(Projection::Field(info.index));
                    place
                } else {
                    let mut cur_ty = self.expr_ty(base);
                    let mut cur_tmp = self.new_temp(cur_ty);
                    self.lower_expr_into(base, Place::local(cur_tmp));
                    for _ in 1..info.auto_deref_count {
                        let peeled = self.types.peel_newtype(cur_ty);
                        cur_ty = self.types.pointee(peeled).unwrap_or(TyId::ERROR);
                        let next_tmp = self.new_temp(cur_ty);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(next_tmp),
                            rvalue: Rvalue::Use(Operand::Place(Place {
                                base: PlaceBase::Local(cur_tmp),
                                projections: vec![Projection::Deref],
                            })),
                        });
                        cur_tmp = next_tmp;
                    }
                    Place {
                        base: PlaceBase::Local(cur_tmp),
                        projections: vec![Projection::Deref, Projection::Field(info.index)],
                    }
                }
            }
            ExprKind::Index { base, index } => {
                let base_ty = self.expr_ty(base);
                match *self.types.underlying_kind(base_ty) {
                    TyKind::Slice(elem_ty) => {
                        let slice_tmp = self.new_temp(base_ty);
                        self.lower_expr_into(base, Place::local(slice_tmp));
                        let idx_op = self.lower_expr(index);
                        let idx_tmp = self.new_temp(TyId::INT);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(idx_tmp),
                            rvalue: Rvalue::Use(idx_op),
                        });
                        let elem_ptr_ty = self.types.ptr(elem_ty);
                        let elem_ptr_tmp = self.new_temp(elem_ptr_ty);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(elem_ptr_tmp),
                            rvalue: Rvalue::AddrOf(Place {
                                base: PlaceBase::Local(slice_tmp),
                                projections: vec![Projection::Index(idx_tmp)],
                            }),
                        });
                        Place {
                            base: PlaceBase::Local(elem_ptr_tmp),
                            projections: vec![Projection::Deref],
                        }
                    }
                    TyKind::Array(elem_ty, _) => {
                        let mut base_place = self.lower_frozen_place(base);
                        let idx_op = self.lower_expr(index);
                        let idx_tmp = self.new_temp(TyId::INT);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(idx_tmp),
                            rvalue: Rvalue::Use(idx_op),
                        });
                        base_place.projections.push(Projection::Index(idx_tmp));
                        let elem_ptr_ty = self.types.ptr(elem_ty);
                        let elem_ptr_tmp = self.new_temp(elem_ptr_ty);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(elem_ptr_tmp),
                            rvalue: Rvalue::AddrOf(base_place),
                        });
                        Place {
                            base: PlaceBase::Local(elem_ptr_tmp),
                            projections: vec![Projection::Deref],
                        }
                    }
                    _ => self.lower_place(id),
                }
            }
            ExprKind::GenericInst { base, .. }
                if self.typed.expr_index_insts[id.index()].is_some() =>
            {
                let idx_inst = self.typed.expr_index_insts[id.index()]
                    .clone()
                    .expect("index inst info");
                let span = self.ast.expr_span(id);
                let base_ty = self.expr_ty(base);
                match *self.types.underlying_kind(base_ty) {
                    TyKind::Slice(elem_ty) => {
                        let slice_tmp = self.new_temp(base_ty);
                        self.lower_expr_into(base, Place::local(slice_tmp));
                        let idx_op = self
                            .lower_index_inst_operand(&idx_inst, span)
                            .unwrap_or(Operand::ConstInt(0, TyId::INT));
                        let idx_tmp = self.new_temp(TyId::INT);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(idx_tmp),
                            rvalue: Rvalue::Use(idx_op),
                        });
                        let elem_ptr_ty = self.types.ptr(elem_ty);
                        let elem_ptr_tmp = self.new_temp(elem_ptr_ty);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(elem_ptr_tmp),
                            rvalue: Rvalue::AddrOf(Place {
                                base: PlaceBase::Local(slice_tmp),
                                projections: vec![Projection::Index(idx_tmp)],
                            }),
                        });
                        Place {
                            base: PlaceBase::Local(elem_ptr_tmp),
                            projections: vec![Projection::Deref],
                        }
                    }
                    TyKind::Array(elem_ty, _) => {
                        let mut base_place = self.lower_frozen_place(base);
                        let idx_op = self
                            .lower_index_inst_operand(&idx_inst, span)
                            .unwrap_or(Operand::ConstInt(0, TyId::INT));
                        let idx_tmp = self.new_temp(TyId::INT);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(idx_tmp),
                            rvalue: Rvalue::Use(idx_op),
                        });
                        base_place.projections.push(Projection::Index(idx_tmp));
                        let elem_ptr_ty = self.types.ptr(elem_ty);
                        let elem_ptr_tmp = self.new_temp(elem_ptr_ty);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(elem_ptr_tmp),
                            rvalue: Rvalue::AddrOf(base_place),
                        });
                        Place {
                            base: PlaceBase::Local(elem_ptr_tmp),
                            projections: vec![Projection::Deref],
                        }
                    }
                    _ => self.lower_place(id),
                }
            }
            _ => self.lower_place(id),
        }
    }

    fn lower_multi_assign(
        &mut self,
        targets: mink_ast::IdxRange<ExprId>,
        values: mink_ast::IdxRange<ExprId>,
    ) {
        let lhs_ids: Vec<ExprId> = self.ast.expr_slice(targets).to_vec();
        let rhs_ids: Vec<ExprId> = self.ast.expr_slice(values).to_vec();

        // Phase 1: evaluate & freeze all LHS addressing operands left-to-right.
        let prepared: Vec<PreparedLhs> =
            lhs_ids.iter().map(|&t| self.lower_frozen_lhs(t)).collect();

        // Phase 2 & 3: evaluate RHS(s) into temps before any stores, then store left-to-right.
        if rhs_ids.len() == 1 && lhs_ids.len() >= 2 {
            let tup_ty = self.expr_ty(rhs_ids[0]);
            let tup_tmp = self.new_temp(tup_ty);
            self.lower_expr_into(rhs_ids[0], Place::local(tup_tmp));
            for (i, lhs) in prepared.into_iter().enumerate() {
                let lhs_span = self.ast.expr_span(lhs_ids[i]);
                self.with_span(lhs_span, |this| match lhs {
                    PreparedLhs::Discard => {}
                    PreparedLhs::Place { place } => {
                        let mut src = Place::local(tup_tmp);
                        src.projections.push(Projection::Field(i as u32));
                        this.push_stmt(MirStmt::Assign {
                            dst: place,
                            rvalue: Rvalue::Use(Operand::Place(src)),
                        });
                    }
                    PreparedLhs::MapIndex {
                        map_tmp,
                        key_tmp,
                        key_ty,
                        val_ty,
                    } => {
                        let mut src = Place::local(tup_tmp);
                        src.projections.push(Projection::Field(i as u32));
                        this.push_stmt(MirStmt::MapSet {
                            map: Operand::Place(Place::local(map_tmp)),
                            key: Operand::Place(Place::local(key_tmp)),
                            key_ty,
                            val: Operand::Place(src),
                            val_ty,
                        });
                    }
                });
            }
        } else if rhs_ids.len() == lhs_ids.len() {
            let mut rhs_temps = Vec::with_capacity(rhs_ids.len());
            for &rhs_expr in &rhs_ids {
                let tmp_ty = self.coerced_expr_ty(rhs_expr);
                let tmp = self.new_temp(tmp_ty);
                self.lower_expr_into(rhs_expr, Place::local(tmp));
                rhs_temps.push(tmp);
            }
            for (i, (lhs, rhs_tmp)) in prepared.into_iter().zip(rhs_temps).enumerate() {
                let lhs_span = self.ast.expr_span(lhs_ids[i]);
                self.with_span(lhs_span, |this| match lhs {
                    PreparedLhs::Discard => {}
                    PreparedLhs::Place { place } => {
                        this.push_stmt(MirStmt::Assign {
                            dst: place,
                            rvalue: Rvalue::Use(Operand::Place(Place::local(rhs_tmp))),
                        });
                    }
                    PreparedLhs::MapIndex {
                        map_tmp,
                        key_tmp,
                        key_ty,
                        val_ty,
                    } => {
                        this.push_stmt(MirStmt::MapSet {
                            map: Operand::Place(Place::local(map_tmp)),
                            key: Operand::Place(Place::local(key_tmp)),
                            key_ty,
                            val: Operand::Place(Place::local(rhs_tmp)),
                            val_ty,
                        });
                    }
                });
            }
        }
    }

    fn lower_call_args(
        &mut self,
        call_id: ExprId,
        raw_args: &[ExprId],
        call_span: Span,
    ) -> (Vec<Operand>, Vec<TyId>) {
        let Some(vinfo) = self.typed.expr_variadic_calls[call_id.index()] else {
            let mut ops = Vec::with_capacity(raw_args.len());
            let mut tys = Vec::with_capacity(raw_args.len());
            for (i, &a) in raw_args.iter().enumerate() {
                let arg_ty = self.coerced_expr_ty(a);
                let mut op = self.lower_expr(a);
                if i + 1 < raw_args.len()
                    && raw_args[i + 1..]
                        .iter()
                        .any(|&later| self.expr_may_mutate(later))
                {
                    op = self.snapshot_if_aliased_place(op, arg_ty);
                }
                tys.push(arg_ty);
                ops.push(op);
            }
            return (ops, tys);
        };

        let elem_ty = self.sub_ty(vinfo.elem_ty, call_span);
        let slice_ty = self.types.slice_ty(elem_ty);
        self.validate_ty(slice_ty, call_span);

        let split = (vinfo.fixed_arg_count as usize).min(raw_args.len());
        let fixed_args = &raw_args[..split];
        let tail_args = &raw_args[split..];

        let mut ops = Vec::with_capacity(fixed_args.len() + 1);
        let mut tys = Vec::with_capacity(fixed_args.len() + 1);

        // 1. Evaluate fixed arguments left-to-right, snapshotting `Place` operands whenever
        //    any subsequent argument (fixed or variadic) remains to be evaluated so side
        //    effects in later args cannot retroactively mutate earlier fixed arguments.
        for (i, &a) in fixed_args.iter().enumerate() {
            let arg_ty = self.coerced_expr_ty(a);
            let val = self.lower_expr(a);
            let op = if i + 1 < fixed_args.len() || !tail_args.is_empty() {
                self.snapshot_if_place(val, arg_ty)
            } else {
                val
            };
            tys.push(arg_ty);
            ops.push(op);
        }

        // 2. Pack trailing variadic arguments into `[]elem_ty`.
        if vinfo.is_spread
            && tail_args.len() == 1
            && let ExprKind::Spread(inner) = self.ast.expr_kind(tail_args[0])
        {
            let spread_op = self.lower_expr(inner);
            ops.push(spread_op);
            tys.push(slice_ty);
        } else if tail_args.is_empty() {
            let empty = self.new_temp(slice_ty);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(empty),
                rvalue: Rvalue::SliceAlloc {
                    elem_ty,
                    cap: Operand::ConstInt(0, TyId::INT),
                },
            });
            ops.push(Operand::Place(Place::local(empty)));
            tys.push(slice_ty);
        } else {
            let mut cur = self.new_temp(slice_ty);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(cur),
                rvalue: Rvalue::SliceAlloc {
                    elem_ty,
                    cap: Operand::ConstInt(tail_args.len() as i64, TyId::INT),
                },
            });
            for &arg_expr in tail_args {
                let elem_op = self.lower_expr(arg_expr);
                let next = self.new_temp(slice_ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(next),
                    rvalue: Rvalue::SliceAppend {
                        slice: Operand::Place(Place::local(cur)),
                        elem: elem_op,
                        elem_ty,
                    },
                });
                cur = next;
            }
            ops.push(Operand::Place(Place::local(cur)));
            tys.push(slice_ty);
        }

        (ops, tys)
    }

    fn ensure_peels_deep(&mut self, ty: TyId) {
        self.types
            .precompute_newtype_peels(&self.typed.newtypes, &self.typed.impls);
        self.types
            .ensure_newtype_peels_deep(ty, &self.typed.newtypes, &self.typed.impls);
    }

    fn collect_staged_pattern_bindings(&self, pat_id: PatternId, stage_all: bool) -> Vec<LocalId> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        self.collect_staged_pattern_bindings_inner(pat_id, stage_all, &mut seen, &mut out);
        out
    }

    fn collect_staged_pattern_bindings_inner(
        &self,
        pat_id: PatternId,
        stage_all: bool,
        seen: &mut HashSet<LocalId>,
        out: &mut Vec<LocalId>,
    ) {
        let Some(res) = self.typed.pattern_resolutions[pat_id.index()].as_ref() else {
            return;
        };
        match res {
            ResolvedPattern::Binding(lid) => {
                if (stage_all || self.locals[lid.index()].storage == Storage::Heap)
                    && seen.insert(*lid)
                {
                    out.push(*lid);
                }
            }
            ResolvedPattern::Variant { sub_patterns, .. }
            | ResolvedPattern::Tuple(sub_patterns) => {
                for &sub in sub_patterns {
                    self.collect_staged_pattern_bindings_inner(sub, stage_all, seen, out);
                }
            }
            ResolvedPattern::Struct { fields, .. } => {
                for &(_, sub) in fields {
                    self.collect_staged_pattern_bindings_inner(sub, stage_all, seen, out);
                }
            }
            ResolvedPattern::Or { alts, .. } => {
                for &alt in alts {
                    self.collect_staged_pattern_bindings_inner(alt, stage_all, seen, out);
                }
            }
            ResolvedPattern::Wildcard
            | ResolvedPattern::IntLit(_)
            | ResolvedPattern::BoolLit(_)
            | ResolvedPattern::StrLit(_)
            | ResolvedPattern::Range { .. } => {}
        }
    }

    fn emit_staged_pattern_bindings(
        &mut self,
        staged_bindings: &[LocalId],
        staging: &HashMap<LocalId, LocalId>,
    ) {
        for &lid in staged_bindings {
            self.emit_heap_alloc_if_needed(lid);
            let tmp = staging[&lid];
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(lid),
                rvalue: Rvalue::Use(Operand::Place(Place::local(tmp))),
            });
        }
    }

    fn alts_are_pairwise_disjoint(&self, alts: &[PatternId]) -> bool {
        mink_sema::patterns::alts_are_pairwise_disjoint(&self.typed.pattern_resolutions, alts)
    }

    fn pattern_has_overlapping_or(&self, pat_id: PatternId) -> bool {
        mink_sema::patterns::pattern_has_overlapping_or(&self.typed.pattern_resolutions, pat_id)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_guarded_arm_pattern(
        &mut self,
        place: &Place,
        ty: TyId,
        pat_id: PatternId,
        guard_expr: ExprId,
        arm_bb: BlockId,
        next_bb: BlockId,
        staged_bindings: &[LocalId],
        staging: &HashMap<LocalId, LocalId>,
    ) {
        if !self.pattern_has_overlapping_or(pat_id) {
            let guard_bb = self.new_block();
            self.lower_pattern_test(place, ty, pat_id, guard_bb, next_bb, staging);
            self.current = guard_bb;
            self.emit_staged_pattern_bindings(staged_bindings, staging);
            let guard_span = self.ast.expr_span(guard_expr);
            self.with_span(guard_span, |this| {
                let cond = this.lower_expr(guard_expr);
                if !this.is_terminated(this.current) {
                    this.terminate(Terminator::Branch {
                        cond,
                        then_bb: arm_bb,
                        else_bb: next_bb,
                    });
                }
            });
            return;
        }

        let initial = [PatObligation {
            place: place.clone(),
            ty,
            pat: pat_id,
        }];
        let mut budget: usize = mink_sema::patterns::MAX_GUARD_OR_BACKTRACK_BUDGET;
        self.lower_obligations_for_guard(
            &initial,
            guard_expr,
            arm_bb,
            next_bb,
            staged_bindings,
            staging,
            &mut budget,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_obligations_for_guard(
        &mut self,
        obligations: &[PatObligation],
        guard_expr: ExprId,
        arm_bb: BlockId,
        on_fail: BlockId,
        staged_bindings: &[LocalId],
        staging: &HashMap<LocalId, LocalId>,
        budget: &mut usize,
    ) {
        let Some((head, rest)) = obligations.split_first() else {
            self.emit_staged_pattern_bindings(staged_bindings, staging);
            let guard_span = self.ast.expr_span(guard_expr);
            self.with_span(guard_span, |this| {
                let cond = this.lower_expr(guard_expr);
                if !this.is_terminated(this.current) {
                    this.terminate(Terminator::Branch {
                        cond,
                        then_bb: arm_bb,
                        else_bb: on_fail,
                    });
                }
            });
            return;
        };

        let head_span = self.ast.pattern_span(head.pat);
        let Some(res) = self.typed.pattern_resolutions[head.pat.index()].clone() else {
            self.with_span(head_span, |this| {
                this.terminate(Terminator::Goto(on_fail));
            });
            return;
        };

        match res {
            ResolvedPattern::Or { alts, .. } => {
                if alts.is_empty() {
                    self.terminate(Terminator::Goto(on_fail));
                    return;
                }
                let disjoint = self.alts_are_pairwise_disjoint(&alts);
                let has_nested_overlap = alts.iter().any(|&a| self.pattern_has_overlapping_or(a));
                if (disjoint && !has_nested_overlap) || *budget == 0 {
                    let cont_bb = self.new_block();
                    self.lower_pattern_test(
                        &head.place,
                        head.ty,
                        head.pat,
                        cont_bb,
                        on_fail,
                        staging,
                    );
                    self.current = cont_bb;
                    self.lower_obligations_for_guard(
                        rest,
                        guard_expr,
                        arm_bb,
                        on_fail,
                        staged_bindings,
                        staging,
                        budget,
                    );
                } else {
                    let cost = alts.len().saturating_sub(1);
                    if cost > *budget {
                        // Sema rejects over-budget guarded arms with E0413; this defensive
                        // guard prevents codegen blowup if MIR lowering runs standalone.
                        *budget = 0;
                        let cont_bb = self.new_block();
                        self.lower_pattern_test(
                            &head.place,
                            head.ty,
                            head.pat,
                            cont_bb,
                            on_fail,
                            staging,
                        );
                        self.current = cont_bb;
                        self.lower_obligations_for_guard(
                            rest,
                            guard_expr,
                            arm_bb,
                            on_fail,
                            staged_bindings,
                            staging,
                            budget,
                        );
                        return;
                    }
                    *budget -= cost;
                    for (i, &alt) in alts.iter().enumerate() {
                        let next_alt = if i + 1 == alts.len() {
                            on_fail
                        } else {
                            self.new_block()
                        };
                        let mut sub_obls = Vec::with_capacity(1 + rest.len());
                        sub_obls.push(PatObligation {
                            place: head.place.clone(),
                            ty: head.ty,
                            pat: alt,
                        });
                        sub_obls.extend(rest.iter().cloned());
                        self.lower_obligations_for_guard(
                            &sub_obls,
                            guard_expr,
                            arm_bb,
                            next_alt,
                            staged_bindings,
                            staging,
                            budget,
                        );
                        if i + 1 < alts.len() {
                            self.current = next_alt;
                        }
                    }
                }
            }
            ResolvedPattern::Tuple(sub_patterns) => {
                if sub_patterns.is_empty() {
                    self.lower_obligations_for_guard(
                        rest,
                        guard_expr,
                        arm_bb,
                        on_fail,
                        staged_bindings,
                        staging,
                        budget,
                    );
                    return;
                }
                let peeled =
                    self.types
                        .peel_newtypes(head.ty, &self.typed.newtypes, &self.typed.impls);
                let elem_tys: Vec<TyId> = match self.types.kind(peeled) {
                    TyKind::Tuple(elems) => elems.clone(),
                    _ => Vec::new(),
                };
                for &ety in &elem_tys {
                    self.ensure_peels_deep(ety);
                }
                let mut sub_obls = Vec::with_capacity(sub_patterns.len() + rest.len());
                for (i, &sub_pat) in sub_patterns.iter().enumerate() {
                    let mut field_place = head.place.clone();
                    field_place.projections.push(Projection::Field(i as u32));
                    let ety = elem_tys.get(i).copied().unwrap_or(TyId::ERROR);
                    sub_obls.push(PatObligation {
                        place: field_place,
                        ty: ety,
                        pat: sub_pat,
                    });
                }
                sub_obls.extend(rest.iter().cloned());
                self.lower_obligations_for_guard(
                    &sub_obls,
                    guard_expr,
                    arm_bb,
                    on_fail,
                    staged_bindings,
                    staging,
                    budget,
                );
            }
            ResolvedPattern::Struct { fields, .. } => {
                if fields.is_empty() {
                    self.lower_obligations_for_guard(
                        rest,
                        guard_expr,
                        arm_bb,
                        on_fail,
                        staged_bindings,
                        staging,
                        budget,
                    );
                    return;
                }
                let peeled =
                    self.types
                        .peel_newtypes(head.ty, &self.typed.newtypes, &self.typed.impls);
                let field_tys: Vec<TyId> = match self.types.struct_field_types_checked(
                    peeled,
                    &self.typed.structs,
                    &self.typed.impls,
                ) {
                    Some((ftys, ov)) => {
                        if ov {
                            self.record_assoc_overflow(self.ast.pattern_span(head.pat));
                        }
                        ftys
                    }
                    None => Vec::new(),
                };
                for &fty in &field_tys {
                    self.ensure_peels_deep(fty);
                }
                let mut sub_obls = Vec::with_capacity(fields.len() + rest.len());
                for &(field_idx, sub_pat) in &fields {
                    let mut field_place = head.place.clone();
                    field_place.projections.push(Projection::Field(field_idx));
                    let fty = field_tys
                        .get(field_idx as usize)
                        .copied()
                        .unwrap_or(TyId::ERROR);
                    sub_obls.push(PatObligation {
                        place: field_place,
                        ty: fty,
                        pat: sub_pat,
                    });
                }
                sub_obls.extend(rest.iter().cloned());
                self.lower_obligations_for_guard(
                    &sub_obls,
                    guard_expr,
                    arm_bb,
                    on_fail,
                    staged_bindings,
                    staging,
                    budget,
                );
            }
            ResolvedPattern::Variant {
                variant_idx,
                sub_patterns,
            } => {
                let tag_ok_bb = self.new_block();
                self.with_span(head_span, |this| {
                    let tag = this.new_temp(TyId::U32);
                    this.push_stmt(MirStmt::Assign {
                        dst: Place::local(tag),
                        rvalue: Rvalue::EnumTag(Operand::Place(head.place.clone())),
                    });
                    let cmp = this.new_temp(TyId::BOOL);
                    this.push_stmt(MirStmt::Assign {
                        dst: Place::local(cmp),
                        rvalue: Rvalue::Binary {
                            op: BinaryOp::Eq,
                            lhs: Operand::Place(Place::local(tag)),
                            rhs: Operand::ConstInt(i64::from(variant_idx), TyId::U32),
                        },
                    });
                    this.terminate(Terminator::Branch {
                        cond: Operand::Place(Place::local(cmp)),
                        then_bb: tag_ok_bb,
                        else_bb: on_fail,
                    });
                });
                self.current = tag_ok_bb;

                if sub_patterns.is_empty() {
                    self.lower_obligations_for_guard(
                        rest,
                        guard_expr,
                        arm_bb,
                        on_fail,
                        staged_bindings,
                        staging,
                        budget,
                    );
                    return;
                }

                let peeled =
                    self.types
                        .peel_newtypes(head.ty, &self.typed.newtypes, &self.typed.impls);
                let field_tys = match self.types.variant_payloads_checked(
                    peeled,
                    &self.typed.enums,
                    &self.typed.impls,
                ) {
                    Some((mut v, ov)) => {
                        if ov {
                            self.record_assoc_overflow(self.ast.pattern_span(head.pat));
                        }
                        if (variant_idx as usize) < v.len() {
                            v.swap_remove(variant_idx as usize)
                        } else {
                            Vec::new()
                        }
                    }
                    None => Vec::new(),
                };
                for &fty in &field_tys {
                    self.ensure_peels_deep(fty);
                }
                let mut sub_obls = Vec::with_capacity(sub_patterns.len() + rest.len());
                for (i, &sub_pat) in sub_patterns.iter().enumerate() {
                    let mut field_place = head.place.clone();
                    field_place.projections.push(Projection::VariantField {
                        variant_idx,
                        field_idx: i as u32,
                    });
                    let fty = field_tys.get(i).copied().unwrap_or(TyId::ERROR);
                    sub_obls.push(PatObligation {
                        place: field_place,
                        ty: fty,
                        pat: sub_pat,
                    });
                }
                sub_obls.extend(rest.iter().cloned());
                self.lower_obligations_for_guard(
                    &sub_obls,
                    guard_expr,
                    arm_bb,
                    on_fail,
                    staged_bindings,
                    staging,
                    budget,
                );
            }
            ResolvedPattern::Wildcard
            | ResolvedPattern::Binding(_)
            | ResolvedPattern::BoolLit(_)
            | ResolvedPattern::IntLit(_)
            | ResolvedPattern::StrLit(_)
            | ResolvedPattern::Range { .. } => {
                let cont_bb = self.new_block();
                self.lower_pattern_test(&head.place, head.ty, head.pat, cont_bb, on_fail, staging);
                self.current = cont_bb;
                self.lower_obligations_for_guard(
                    rest,
                    guard_expr,
                    arm_bb,
                    on_fail,
                    staged_bindings,
                    staging,
                    budget,
                );
            }
        }
    }

    fn lower_pattern_test(
        &mut self,
        place: &Place,
        ty: TyId,
        pat_id: PatternId,
        on_match: BlockId,
        on_fail: BlockId,
        heap_staging: &HashMap<LocalId, LocalId>,
    ) {
        let span = self.ast.pattern_span(pat_id);
        self.with_span(span, |this| {
            this.lower_pattern_test_inner(place, ty, pat_id, on_match, on_fail, heap_staging)
        });
    }

    fn lower_pattern_test_inner(
        &mut self,
        place: &Place,
        ty: TyId,
        pat_id: PatternId,
        on_match: BlockId,
        on_fail: BlockId,
        heap_staging: &HashMap<LocalId, LocalId>,
    ) {
        let Some(res) = self.typed.pattern_resolutions[pat_id.index()].clone() else {
            self.terminate(Terminator::Goto(on_fail));
            return;
        };

        match res {
            ResolvedPattern::Wildcard => {
                self.terminate(Terminator::Goto(on_match));
            }
            ResolvedPattern::Binding(lid) => {
                let dst_local = heap_staging.get(&lid).copied().unwrap_or(lid);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst_local),
                    rvalue: Rvalue::Use(Operand::Place(place.clone())),
                });
                self.terminate(Terminator::Goto(on_match));
            }
            ResolvedPattern::BoolLit(v) => {
                let cmp = self.new_temp(TyId::BOOL);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(cmp),
                    rvalue: Rvalue::Binary {
                        op: BinaryOp::Eq,
                        lhs: Operand::Place(place.clone()),
                        rhs: Operand::ConstBool(v),
                    },
                });
                self.terminate(Terminator::Branch {
                    cond: Operand::Place(Place::local(cmp)),
                    then_bb: on_match,
                    else_bb: on_fail,
                });
            }
            ResolvedPattern::IntLit(v) => {
                self.ensure_peels_deep(ty);
                let cmp = self.new_temp(TyId::BOOL);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(cmp),
                    rvalue: Rvalue::Binary {
                        op: BinaryOp::Eq,
                        lhs: Operand::Place(place.clone()),
                        rhs: Operand::ConstInt(v as i64, ty),
                    },
                });
                self.terminate(Terminator::Branch {
                    cond: Operand::Place(Place::local(cmp)),
                    then_bb: on_match,
                    else_bb: on_fail,
                });
            }
            ResolvedPattern::StrLit(sym) => {
                let text = self.interner.resolve(sym).to_owned();
                let lit_tmp = self.new_temp(TyId::STRING);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(lit_tmp),
                    rvalue: Rvalue::StrLit(text),
                });
                let cmp = self.new_temp(TyId::BOOL);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(cmp),
                    rvalue: Rvalue::StrEq {
                        lhs: Operand::Place(place.clone()),
                        rhs: Operand::Place(Place::local(lit_tmp)),
                        invert: false,
                    },
                });
                self.terminate(Terminator::Branch {
                    cond: Operand::Place(Place::local(cmp)),
                    then_bb: on_match,
                    else_bb: on_fail,
                });
            }
            ResolvedPattern::Variant {
                variant_idx,
                sub_patterns,
            } => {
                let tag = self.new_temp(TyId::U32);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(tag),
                    rvalue: Rvalue::EnumTag(Operand::Place(place.clone())),
                });
                let cmp = self.new_temp(TyId::BOOL);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(cmp),
                    rvalue: Rvalue::Binary {
                        op: BinaryOp::Eq,
                        lhs: Operand::Place(Place::local(tag)),
                        rhs: Operand::ConstInt(i64::from(variant_idx), TyId::U32),
                    },
                });

                if sub_patterns.is_empty() {
                    self.terminate(Terminator::Branch {
                        cond: Operand::Place(Place::local(cmp)),
                        then_bb: on_match,
                        else_bb: on_fail,
                    });
                    return;
                }

                let check_subs_bb = self.new_block();
                self.terminate(Terminator::Branch {
                    cond: Operand::Place(Place::local(cmp)),
                    then_bb: check_subs_bb,
                    else_bb: on_fail,
                });

                let peeled = self
                    .types
                    .peel_newtypes(ty, &self.typed.newtypes, &self.typed.impls);
                let field_tys = match self.types.variant_payloads_checked(
                    peeled,
                    &self.typed.enums,
                    &self.typed.impls,
                ) {
                    Some((mut v, ov)) => {
                        if ov {
                            self.record_assoc_overflow(self.ast.pattern_span(pat_id));
                        }
                        if (variant_idx as usize) < v.len() {
                            v.swap_remove(variant_idx as usize)
                        } else {
                            Vec::new()
                        }
                    }
                    None => Vec::new(),
                };
                for &fty in &field_tys {
                    self.ensure_peels_deep(fty);
                }

                self.current = check_subs_bb;
                for (i, sub_pat) in sub_patterns.iter().enumerate() {
                    let mut field_place = place.clone();
                    field_place.projections.push(Projection::VariantField {
                        variant_idx,
                        field_idx: i as u32,
                    });
                    let fty = field_tys.get(i).copied().unwrap_or(TyId::ERROR);
                    let next_step = if i + 1 == sub_patterns.len() {
                        on_match
                    } else {
                        self.new_block()
                    };
                    self.lower_pattern_test(
                        &field_place,
                        fty,
                        *sub_pat,
                        next_step,
                        on_fail,
                        heap_staging,
                    );
                    if i + 1 < sub_patterns.len() {
                        self.current = next_step;
                    }
                }
            }
            ResolvedPattern::Tuple(sub_patterns) => {
                if sub_patterns.is_empty() {
                    self.terminate(Terminator::Goto(on_match));
                    return;
                }
                let peeled = self
                    .types
                    .peel_newtypes(ty, &self.typed.newtypes, &self.typed.impls);
                let elem_tys: Vec<TyId> = match self.types.kind(peeled) {
                    TyKind::Tuple(elems) => elems.clone(),
                    _ => Vec::new(),
                };
                for &ety in &elem_tys {
                    self.ensure_peels_deep(ety);
                }
                for (i, &sub_pat) in sub_patterns.iter().enumerate() {
                    let mut field_place = place.clone();
                    field_place.projections.push(Projection::Field(i as u32));
                    let ety = elem_tys.get(i).copied().unwrap_or(TyId::ERROR);
                    let next_step = if i + 1 == sub_patterns.len() {
                        on_match
                    } else {
                        self.new_block()
                    };
                    self.lower_pattern_test(
                        &field_place,
                        ety,
                        sub_pat,
                        next_step,
                        on_fail,
                        heap_staging,
                    );
                    if i + 1 < sub_patterns.len() {
                        self.current = next_step;
                    }
                }
            }
            ResolvedPattern::Struct { fields, .. } => {
                if fields.is_empty() {
                    self.terminate(Terminator::Goto(on_match));
                    return;
                }
                let peeled = self
                    .types
                    .peel_newtypes(ty, &self.typed.newtypes, &self.typed.impls);
                let field_tys: Vec<TyId> = match self.types.struct_field_types_checked(
                    peeled,
                    &self.typed.structs,
                    &self.typed.impls,
                ) {
                    Some((ftys, ov)) => {
                        if ov {
                            self.record_assoc_overflow(self.ast.pattern_span(pat_id));
                        }
                        ftys
                    }
                    None => Vec::new(),
                };
                for &fty in &field_tys {
                    self.ensure_peels_deep(fty);
                }
                for (pos, &(field_idx, sub_pat)) in fields.iter().enumerate() {
                    let mut field_place = place.clone();
                    field_place.projections.push(Projection::Field(field_idx));
                    let fty = field_tys
                        .get(field_idx as usize)
                        .copied()
                        .unwrap_or(TyId::ERROR);
                    let next_step = if pos + 1 == fields.len() {
                        on_match
                    } else {
                        self.new_block()
                    };
                    self.lower_pattern_test(
                        &field_place,
                        fty,
                        sub_pat,
                        next_step,
                        on_fail,
                        heap_staging,
                    );
                    if pos + 1 < fields.len() {
                        self.current = next_step;
                    }
                }
            }
            ResolvedPattern::Or { alts, .. } => {
                if alts.is_empty() {
                    self.terminate(Terminator::Goto(on_fail));
                    return;
                }
                for (i, &alt) in alts.iter().enumerate() {
                    let next_alt = if i + 1 == alts.len() {
                        on_fail
                    } else {
                        self.new_block()
                    };
                    self.lower_pattern_test(place, ty, alt, on_match, next_alt, heap_staging);
                    if i + 1 < alts.len() {
                        self.current = next_alt;
                    }
                }
            }
            ResolvedPattern::Range { lo, hi, inclusive } => {
                self.ensure_peels_deep(ty);
                if (inclusive && lo > hi) || (!inclusive && lo >= hi) {
                    self.terminate(Terminator::Goto(on_fail));
                    return;
                }
                if (inclusive && lo == hi) || (!inclusive && lo + 1 == hi) {
                    let cmp = self.new_temp(TyId::BOOL);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(cmp),
                        rvalue: Rvalue::Binary {
                            op: BinaryOp::Eq,
                            lhs: Operand::Place(place.clone()),
                            rhs: Operand::ConstInt(lo as i64, ty),
                        },
                    });
                    self.terminate(Terminator::Branch {
                        cond: Operand::Place(Place::local(cmp)),
                        then_bb: on_match,
                        else_bb: on_fail,
                    });
                    return;
                }
                let cmp_lo = self.new_temp(TyId::BOOL);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(cmp_lo),
                    rvalue: Rvalue::Binary {
                        op: BinaryOp::GtEq,
                        lhs: Operand::Place(place.clone()),
                        rhs: Operand::ConstInt(lo as i64, ty),
                    },
                });
                let check_hi_bb = self.new_block();
                self.terminate(Terminator::Branch {
                    cond: Operand::Place(Place::local(cmp_lo)),
                    then_bb: check_hi_bb,
                    else_bb: on_fail,
                });

                self.current = check_hi_bb;
                let hi_op = if inclusive {
                    BinaryOp::LtEq
                } else {
                    BinaryOp::Lt
                };
                let cmp_hi = self.new_temp(TyId::BOOL);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(cmp_hi),
                    rvalue: Rvalue::Binary {
                        op: hi_op,
                        lhs: Operand::Place(place.clone()),
                        rhs: Operand::ConstInt(hi as i64, ty),
                    },
                });
                self.terminate(Terminator::Branch {
                    cond: Operand::Place(Place::local(cmp_hi)),
                    then_bb: on_match,
                    else_bb: on_fail,
                });
            }
        }
    }

    fn lower_call_args_for_defer(&mut self, expr: ExprId) -> Vec<Operand> {
        let span = self.ast.expr_span(expr);
        match self.ast.expr_kind(expr) {
            ExprKind::Call { args, .. } => {
                let raw_args: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                self.lower_call_args(expr, &raw_args, span).0
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                let raw_args: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                let snapshot_recv =
                    self.typed.expr_variadic_calls[expr.index()].is_some() && !raw_args.is_empty();
                let snapshot_aliased_recv =
                    !raw_args.is_empty() && raw_args.iter().any(|&a| self.expr_may_mutate(a));
                let mut arg_ops = Vec::new();
                if let Some(info) = self.typed.expr_method_calls[expr.index()] {
                    match info.dispatch {
                        MethodDispatch::Direct(_) | MethodDispatch::InterfaceBound { .. } => {
                            if !self
                                .plan
                                .extern_call_targets
                                .contains_key(&(self.mono_id, expr))
                            {
                                let callee = self.plan.call_targets[&(self.mono_id, expr)];
                                self.push_method_receiver(
                                    receiver,
                                    callee,
                                    info.receiver_mode,
                                    snapshot_recv,
                                    snapshot_aliased_recv,
                                    &mut arg_ops,
                                );
                            }
                        }
                        MethodDispatch::Dynamic {
                            interface,
                            upcast_from,
                            super_slot,
                            ..
                        } => {
                            let mut recv_op = self.lower_dynamic_receiver_upcast(
                                receiver,
                                info.receiver_mode,
                                upcast_from,
                                interface,
                                super_slot,
                                span,
                            );
                            if upcast_from.is_none() && (snapshot_recv || snapshot_aliased_recv) {
                                let iface_ty = self.types.interface_ty(interface);
                                self.validate_ty(iface_ty, span);
                                if snapshot_recv {
                                    recv_op = self.snapshot_if_place(recv_op, iface_ty);
                                } else {
                                    recv_op = self.snapshot_if_aliased_place(recv_op, iface_ty);
                                }
                            }
                            arg_ops.push(recv_op);
                        }
                    }
                }
                let (call_ops, _) = self.lower_call_args(expr, &raw_args, span);
                arg_ops.extend(call_ops);
                arg_ops
            }
            _ => Vec::new(),
        }
    }

    fn lower_expr_into(&mut self, expr: ExprId, dst: Place) {
        if let Some(coercion) = self.typed.expr_interface_coercions[expr.index()] {
            match coercion {
                mink_sema::InterfaceCoercion::Box {
                    concrete_ty,
                    via_ptr,
                    ..
                } => {
                    if let Some(&vtable) = self.plan.coercion_vtables.get(&(self.mono_id, expr)) {
                        let raw = self.lower_expr_raw(expr);
                        let value_ty = self.sub_ty(concrete_ty, self.ast.expr_span(expr));
                        self.push_stmt(MirStmt::Assign {
                            dst,
                            rvalue: Rvalue::MakeInterface {
                                vtable,
                                value: raw,
                                value_ty,
                                via_ptr,
                            },
                        });
                        return;
                    }
                }
                mink_sema::InterfaceCoercion::Upcast {
                    from_interface,
                    to_interface,
                    super_slot,
                } => {
                    let raw = self.lower_expr_raw(expr);
                    self.push_stmt(MirStmt::Assign {
                        dst,
                        rvalue: Rvalue::UpcastInterface {
                            src: raw,
                            src_interface: from_interface,
                            target_interface: to_interface,
                            super_slot,
                        },
                    });
                    return;
                }
            }
        }

        if let Some(enum_init) = self.typed.expr_enum_inits[expr.index()] {
            let mut fields = self.lower_enum_init_fields(expr);
            if !fields.is_empty() && fields.iter().any(|op| self.operand_may_alias_dst(&dst, op)) {
                let enum_ty = self.expr_ty(expr);
                let enum_p = self.types.peel_newtype(enum_ty);
                if let Some((variants, _)) = self.types.variant_payloads_checked(
                    enum_p,
                    &self.typed.enums,
                    &self.typed.impls,
                ) && let Some(vtys) = variants.get(enum_init.variant_idx as usize)
                {
                    for (op, &fty) in fields.iter_mut().zip(vtys) {
                        if self.operand_may_alias_dst(&dst, op) {
                            *op = self.snapshot_if_place(op.clone(), fty);
                        }
                    }
                }
            }
            self.push_stmt(MirStmt::Assign {
                dst,
                rvalue: Rvalue::EnumInit {
                    variant_idx: enum_init.variant_idx,
                    fields,
                },
            });
            return;
        }
        match self.ast.expr_kind(expr) {
            ExprKind::StructLit { fields, .. } => {
                let mut ops = self.lower_struct_lit_operands(expr, fields);
                if ops.iter().any(|op| self.operand_may_alias_dst(&dst, op)) {
                    let struct_ty = self.expr_ty(expr);
                    let struct_p = self.types.peel_newtype(struct_ty);
                    if let Some((ftys, _)) = self.types.struct_field_types_checked(
                        struct_p,
                        &self.typed.structs,
                        &self.typed.impls,
                    ) {
                        for (op, fty) in ops.iter_mut().zip(ftys) {
                            if self.operand_may_alias_dst(&dst, op) {
                                *op = self.snapshot_if_place(op.clone(), fty);
                            }
                        }
                    }
                }
                self.push_stmt(MirStmt::Assign {
                    dst,
                    rvalue: Rvalue::Aggregate(ops),
                });
            }
            ExprKind::Tuple(elems) => {
                let mut ops = self.lower_tuple_operands(elems);
                if ops.iter().any(|op| self.operand_may_alias_dst(&dst, op)) {
                    let tup_ty = self.expr_ty(expr);
                    if let TyKind::Tuple(etys) = self.types.underlying_kind(tup_ty).clone() {
                        for (op, ety) in ops.iter_mut().zip(etys) {
                            if self.operand_may_alias_dst(&dst, op) {
                                *op = self.snapshot_if_place(op.clone(), ety);
                            }
                        }
                    }
                }
                self.push_stmt(MirStmt::Assign {
                    dst,
                    rvalue: Rvalue::Aggregate(ops),
                });
            }
            ExprKind::ArrayLit { elems, .. } => {
                let arr_ty = self.expr_ty(expr);
                let elem_ty = match *self.types.underlying_kind(arr_ty) {
                    TyKind::Array(e, _) => e,
                    _ => TyId::ERROR,
                };
                let elem_ids: Vec<ExprId> = self.ast.expr_slice(elems).to_vec();
                let ops: Vec<Operand> = elem_ids
                    .into_iter()
                    .map(|e| {
                        let op = self.lower_expr(e);
                        self.snapshot_if_place(op, elem_ty)
                    })
                    .collect();
                self.push_stmt(MirStmt::Assign {
                    dst,
                    rvalue: Rvalue::Aggregate(ops),
                });
            }
            ExprKind::ArrayRepeat { value, .. } => {
                let arr_ty = self.expr_ty(expr);
                let (elem_ty, len) = match *self.types.underlying_kind(arr_ty) {
                    TyKind::Array(e, n) => (e, n),
                    _ => (TyId::ERROR, 0),
                };
                let val_op = self.lower_expr(value);
                let val_op = self.snapshot_if_place(val_op, elem_ty);
                self.push_stmt(MirStmt::Assign {
                    dst,
                    rvalue: Rvalue::ArrayRepeat {
                        elem: val_op,
                        elem_ty,
                        len,
                    },
                });
            }
            _ => {
                let val = self.lower_expr_raw(expr);
                self.push_stmt(MirStmt::Assign {
                    dst,
                    rvalue: Rvalue::Use(val),
                });
            }
        }
    }

    fn lower_enum_init_fields(&mut self, expr: ExprId) -> Vec<Operand> {
        match self.ast.expr_kind(expr) {
            ExprKind::Call { args, .. } | ExprKind::MethodCall { args, .. } => {
                let arg_ids: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                let mut ops = Vec::with_capacity(arg_ids.len());
                for (i, &a) in arg_ids.iter().enumerate() {
                    let mut op = self.lower_expr(a);
                    if i + 1 < arg_ids.len()
                        && arg_ids[i + 1..]
                            .iter()
                            .any(|&later| self.expr_may_mutate(later))
                    {
                        let aty = self.coerced_expr_ty(a);
                        op = self.snapshot_if_aliased_place(op, aty);
                    }
                    ops.push(op);
                }
                ops
            }
            ExprKind::Ident(_) | ExprKind::Field { .. } => Vec::new(),
            _ => Vec::new(),
        }
    }

    fn lower_tuple_operands(&mut self, elems: mink_ast::IdxRange<ExprId>) -> Vec<Operand> {
        let elem_ids: Vec<ExprId> = self.ast.expr_slice(elems).to_vec();
        let mut ops = Vec::with_capacity(elem_ids.len());
        for (i, &e) in elem_ids.iter().enumerate() {
            let mut op = self.lower_expr(e);
            if i + 1 < elem_ids.len()
                && elem_ids[i + 1..]
                    .iter()
                    .any(|&later| self.expr_may_mutate(later))
            {
                let ety = self.coerced_expr_ty(e);
                op = self.snapshot_if_aliased_place(op, ety);
            }
            ops.push(op);
        }
        ops
    }

    fn lower_struct_lit_operands(
        &mut self,
        expr_id: ExprId,
        fields: mink_ast::IdxRange<mink_ast::FieldInitId>,
    ) -> Vec<Operand> {
        let sid = match self.typed.expr_resolutions[expr_id.index()] {
            Some(Resolution::Struct(sid)) => sid,
            _ => {
                let ty = self.expr_ty(expr_id);
                match *self.types.underlying_kind(ty) {
                    TyKind::Struct(sid, _) => sid,
                    _ => return Vec::new(),
                }
            }
        };
        let def = &self.typed.structs[sid.index()];
        let mut ordered = vec![Operand::ConstInt(0, TyId::INT); def.fields.len()];
        let field_ids: Vec<_> = self.ast.field_init_slice(fields).to_vec();
        for (i, &fid) in field_ids.iter().enumerate() {
            let fname = self.ast.field_inits.name()[fid.index()];
            let val_expr = self.ast.field_inits.value()[fid.index()];
            let mut op = self.lower_expr(val_expr);
            if i + 1 < field_ids.len()
                && field_ids[i + 1..].iter().any(|&later| {
                    let later_expr = self.ast.field_inits.value()[later.index()];
                    self.expr_may_mutate(later_expr)
                })
            {
                let val_ty = self.coerced_expr_ty(val_expr);
                op = self.snapshot_if_aliased_place(op, val_ty);
            }
            if let Some(idx) = def.fields.iter().position(|f| f.name == fname) {
                ordered[idx] = op;
            }
        }
        ordered
    }

    fn is_addressable_expr(&mut self, id: ExprId) -> bool {
        match self.ast.expr_kind(id) {
            ExprKind::Ident(_) | ExprKind::SelfValue => matches!(
                self.typed.expr_resolutions[id.index()],
                Some(Resolution::Local(_) | Resolution::Capture { .. } | Resolution::Global(_))
            ),
            ExprKind::Unary {
                op: UnaryOp::Deref, ..
            } => true,
            ExprKind::Field { base, .. } => {
                matches!(
                    self.typed.expr_resolutions[id.index()],
                    Some(Resolution::Global(_))
                ) || self.typed.expr_fields[id.index()].is_some_and(|f| f.auto_deref_count > 0)
                    || self.is_addressable_expr(base)
            }
            ExprKind::TupleIndex { base, .. } => {
                self.typed.expr_tuple_indices[id.index()].is_some_and(|t| t.auto_deref_count > 0)
                    || self.is_addressable_expr(base)
            }
            ExprKind::Index { base, .. } => {
                let base_ty = self.expr_ty(base);
                match *self.types.underlying_kind(base_ty) {
                    TyKind::Slice(_) => true,
                    TyKind::Array(_, _) => self.is_addressable_expr(base),
                    _ => false,
                }
            }
            ExprKind::GenericInst { base, .. }
                if self.typed.expr_index_insts[id.index()].is_some() =>
            {
                let base_ty = self.expr_ty(base);
                match *self.types.underlying_kind(base_ty) {
                    TyKind::Slice(_) => true,
                    TyKind::Array(_, _) => self.is_addressable_expr(base),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn lower_place(&mut self, id: ExprId) -> Place {
        let span = self.ast.expr_span(id);
        self.with_span(span, |this| this.lower_place_inner(id))
    }

    fn lower_place_inner(&mut self, id: ExprId) -> Place {
        match self.ast.expr_kind(id) {
            ExprKind::Ident(_) | ExprKind::SelfValue => {
                match self.typed.expr_resolutions[id.index()] {
                    Some(Resolution::Local(lid)) => Place::local(lid),
                    Some(Resolution::Global(gid)) => Place::global(self.resolve_global(gid)),
                    Some(Resolution::Capture {
                        cap_ptr_local,
                        capture_idx,
                    }) => self.capture_place(cap_ptr_local, capture_idx),
                    _ => Place::local(LocalId(0)),
                }
            }
            ExprKind::Field { base, .. } => {
                if let Some(Resolution::Global(gid)) = self.typed.expr_resolutions[id.index()] {
                    return Place::global(self.resolve_global(gid));
                }
                let info = self.typed.expr_fields[id.index()].expect("field info missing");
                let _ = self.expr_ty(base);
                let _ = self.expr_ty(id);
                let mut place = self.lower_place_or_temp(base);
                for _ in 0..info.auto_deref_count {
                    place.projections.push(Projection::Deref);
                }
                place.projections.push(Projection::Field(info.field_idx));
                place
            }
            ExprKind::TupleIndex { base, .. } => {
                let info = self.typed.expr_tuple_indices[id.index()].expect("tuple index missing");
                let _ = self.expr_ty(base);
                let _ = self.expr_ty(id);
                let mut place = self.lower_place_or_temp(base);
                for _ in 0..info.auto_deref_count {
                    place.projections.push(Projection::Deref);
                }
                place.projections.push(Projection::Field(info.index));
                place
            }
            ExprKind::Index { base, index } => {
                let base_ty = self.expr_ty(base);
                if matches!(
                    self.types.underlying_kind(base_ty),
                    TyKind::Slice(_) | TyKind::Array(_, _)
                ) {
                    let index_may_mutate = self.expr_may_mutate(index);
                    let mut place =
                        if matches!(self.types.underlying_kind(base_ty), TyKind::Array(_, _))
                            && index_may_mutate
                            && self.is_addressable_expr(base)
                            && self.target_needs_freeze(base)
                        {
                            self.lower_frozen_place(base)
                        } else {
                            self.lower_place_or_temp(base)
                        };
                    if matches!(self.types.underlying_kind(base_ty), TyKind::Slice(_))
                        && index_may_mutate
                        && self.place_or_local_may_alias(&place)
                    {
                        let slice_tmp = self.new_temp(base_ty);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(slice_tmp),
                            rvalue: Rvalue::Use(Operand::Place(place)),
                        });
                        place = Place::local(slice_tmp);
                    }
                    let idx_op = self.lower_expr(index);
                    let idx_tmp = self.new_temp(TyId::INT);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(idx_tmp),
                        rvalue: Rvalue::Use(idx_op),
                    });
                    place.projections.push(Projection::Index(idx_tmp));
                    place
                } else {
                    let ty = self.expr_ty(id);
                    let op = self.lower_expr(id);
                    let tmp = self.new_temp(ty);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(tmp),
                        rvalue: Rvalue::Use(op),
                    });
                    Place::local(tmp)
                }
            }
            ExprKind::GenericInst { base, .. }
                if self.typed.expr_index_insts[id.index()].is_some() =>
            {
                let base_ty = self.expr_ty(base);
                if matches!(
                    self.types.underlying_kind(base_ty),
                    TyKind::Slice(_) | TyKind::Array(_, _)
                ) {
                    let idx_inst = self.typed.expr_index_insts[id.index()]
                        .clone()
                        .expect("index inst info");
                    let span = self.ast.expr_span(id);
                    let mut place = self.lower_place_or_temp(base);
                    let idx_op = self
                        .lower_index_inst_operand(&idx_inst, span)
                        .unwrap_or(Operand::ConstInt(0, TyId::INT));
                    let idx_tmp = self.new_temp(TyId::INT);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(idx_tmp),
                        rvalue: Rvalue::Use(idx_op),
                    });
                    place.projections.push(Projection::Index(idx_tmp));
                    place
                } else {
                    let ty = self.expr_ty(id);
                    let op = self.lower_expr(id);
                    let tmp = self.new_temp(ty);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(tmp),
                        rvalue: Rvalue::Use(op),
                    });
                    Place::local(tmp)
                }
            }
            ExprKind::Unary {
                op: UnaryOp::Deref,
                operand,
            } => {
                let mut place = self.lower_place_or_temp(operand);
                place.projections.push(Projection::Deref);
                place
            }
            _ => {
                let ty = self.expr_ty(id);
                let op = self.lower_expr(id);
                let tmp = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(tmp),
                    rvalue: Rvalue::Use(op),
                });
                Place::local(tmp)
            }
        }
    }

    fn lower_place_or_temp(&mut self, id: ExprId) -> Place {
        let span = self.ast.expr_span(id);
        self.with_span(span, |this| this.lower_place_or_temp_inner(id))
    }

    fn lower_place_or_temp_inner(&mut self, id: ExprId) -> Place {
        match self.ast.expr_kind(id) {
            ExprKind::Ident(_)
            | ExprKind::SelfValue
            | ExprKind::Field { .. }
            | ExprKind::TupleIndex { .. }
            | ExprKind::Unary {
                op: UnaryOp::Deref, ..
            } => self.lower_place(id),
            ExprKind::Index { base, .. } => {
                let base_ty = self.expr_ty(base);
                if matches!(
                    self.types.underlying_kind(base_ty),
                    TyKind::Slice(_) | TyKind::Array(_, _)
                ) {
                    self.lower_place(id)
                } else {
                    let ty = self.expr_ty(id);
                    let op = self.lower_expr(id);
                    let tmp = self.new_temp(ty);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(tmp),
                        rvalue: Rvalue::Use(op),
                    });
                    Place::local(tmp)
                }
            }
            ExprKind::GenericInst { base, .. }
                if self.typed.expr_index_insts[id.index()].is_some() =>
            {
                let base_ty = self.expr_ty(base);
                if matches!(
                    self.types.underlying_kind(base_ty),
                    TyKind::Slice(_) | TyKind::Array(_, _)
                ) {
                    self.lower_place(id)
                } else {
                    let ty = self.expr_ty(id);
                    let op = self.lower_expr(id);
                    let tmp = self.new_temp(ty);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(tmp),
                        rvalue: Rvalue::Use(op),
                    });
                    Place::local(tmp)
                }
            }
            _ => {
                let ty = self.expr_ty(id);
                let op = self.lower_expr(id);
                let tmp = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(tmp),
                    rvalue: Rvalue::Use(op),
                });
                Place::local(tmp)
            }
        }
    }

    fn place_may_alias_or_mutate(p: &Place) -> bool {
        matches!(p.base, PlaceBase::Global(_))
            || p.projections
                .iter()
                .any(|pr| matches!(pr, Projection::Deref | Projection::Index(_)))
    }

    fn is_aliased_user_local(&self, p: &Place) -> bool {
        let PlaceBase::Local(lid) = p.base else {
            return false;
        };
        let Some(orig_func) = self.orig_func else {
            return false;
        };
        let user_locals = &self.typed.func_locals[orig_func.index()];
        if lid.index() >= user_locals.len() {
            return false;
        }
        self.locals
            .get(lid.index())
            .is_some_and(|l| l.storage == Storage::Heap)
            || user_locals[lid.index()].addr_taken
    }

    fn place_or_local_may_alias(&self, p: &Place) -> bool {
        Self::place_may_alias_or_mutate(p) || self.is_aliased_user_local(p)
    }

    fn operand_may_alias_dst(&self, dst: &Place, op: &Operand) -> bool {
        let Operand::Place(p) = op else {
            return false;
        };
        if p.base == dst.base {
            return true;
        }
        let dst_aliased = Self::place_may_alias_or_mutate(dst);
        let op_aliased = Self::place_may_alias_or_mutate(p);
        (dst_aliased && (op_aliased || self.is_aliased_user_local(p)))
            || (op_aliased && self.is_aliased_user_local(dst))
    }

    fn expr_value_may_be_mutated(&mut self, id: ExprId) -> bool {
        match self.ast.expr_kind(id) {
            ExprKind::Ident(_) | ExprKind::SelfValue => {
                match self.typed.expr_resolutions[id.index()] {
                    Some(Resolution::Global(_)) => true,
                    Some(Resolution::Capture { capture_idx, .. }) => {
                        !self.capture_is_by_val(capture_idx)
                    }
                    Some(Resolution::Local(lid)) => self.is_aliased_user_local(&Place::local(lid)),
                    _ => false,
                }
            }
            ExprKind::Field { base, .. } => {
                if matches!(
                    self.typed.expr_resolutions[id.index()],
                    Some(Resolution::Global(_))
                ) {
                    true
                } else {
                    self.typed.expr_fields[id.index()].is_some_and(|f| f.auto_deref_count > 0)
                        || self.expr_value_may_be_mutated(base)
                }
            }
            ExprKind::TupleIndex { base, .. } => {
                self.typed.expr_tuple_indices[id.index()].is_some_and(|t| t.auto_deref_count > 0)
                    || self.expr_value_may_be_mutated(base)
            }
            ExprKind::Unary {
                op: UnaryOp::Deref, ..
            }
            | ExprKind::Index { .. } => true,
            ExprKind::GenericInst { .. } if self.typed.expr_index_insts[id.index()].is_some() => {
                true
            }
            _ => false,
        }
    }

    fn target_needs_freeze(&mut self, id: ExprId) -> bool {
        match self.ast.expr_kind(id) {
            ExprKind::Unary {
                op: UnaryOp::Deref,
                operand,
            } => self.expr_value_may_be_mutated(operand),
            ExprKind::Field { base, .. } => {
                if matches!(
                    self.typed.expr_resolutions[id.index()],
                    Some(Resolution::Global(_))
                ) {
                    false
                } else {
                    let derefs =
                        self.typed.expr_fields[id.index()].map_or(0, |f| f.auto_deref_count);
                    if derefs > 1 {
                        true
                    } else if derefs == 1 {
                        self.expr_value_may_be_mutated(base)
                    } else {
                        self.target_needs_freeze(base)
                    }
                }
            }
            ExprKind::TupleIndex { base, .. } => {
                let derefs =
                    self.typed.expr_tuple_indices[id.index()].map_or(0, |t| t.auto_deref_count);
                if derefs > 1 {
                    true
                } else if derefs == 1 {
                    self.expr_value_may_be_mutated(base)
                } else {
                    self.target_needs_freeze(base)
                }
            }
            ExprKind::Index { base, .. } => {
                let base_ty = self.expr_ty(base);
                if matches!(self.types.underlying_kind(base_ty), TyKind::Slice(_)) {
                    self.expr_value_may_be_mutated(base)
                } else {
                    self.target_needs_freeze(base)
                }
            }
            ExprKind::GenericInst { base, .. }
                if self.typed.expr_index_insts[id.index()].is_some() =>
            {
                let base_ty = self.expr_ty(base);
                if matches!(self.types.underlying_kind(base_ty), TyKind::Slice(_)) {
                    self.expr_value_may_be_mutated(base)
                } else {
                    self.target_needs_freeze(base)
                }
            }
            _ => false,
        }
    }

    fn expr_may_mutate(&self, id: ExprId) -> bool {
        match self.ast.expr_kind(id) {
            ExprKind::Call { .. }
            | ExprKind::MethodCall { .. }
            | ExprKind::Recv(_)
            | ExprKind::MacroCall { .. }
            | ExprKind::Quote { .. } => true,
            ExprKind::IntLit(_)
            | ExprKind::FloatLit(_)
            | ExprKind::BoolLit(_)
            | ExprKind::RuneLit(_)
            | ExprKind::StrLit(_)
            | ExprKind::Ident(_)
            | ExprKind::SelfValue
            | ExprKind::SelfType
            | ExprKind::Closure { .. }
            | ExprKind::Error => false,
            ExprKind::GenericInst { base, .. }
            | ExprKind::Field { base, .. }
            | ExprKind::TupleIndex { base, .. }
            | ExprKind::Unary { operand: base, .. }
            | ExprKind::Try(base)
            | ExprKind::Spread(base)
            | ExprKind::ArrayRepeat { value: base, .. } => self.expr_may_mutate(base),
            ExprKind::Binary { lhs, rhs, .. } => {
                self.expr_may_mutate(lhs) || self.expr_may_mutate(rhs)
            }
            ExprKind::Index { base, index } => {
                self.expr_may_mutate(base) || self.expr_may_mutate(index)
            }
            ExprKind::Slice { base, low, high } => {
                self.expr_may_mutate(base)
                    || low.is_some_and(|e| self.expr_may_mutate(e))
                    || high.is_some_and(|e| self.expr_may_mutate(e))
            }
            ExprKind::Tuple(elems)
            | ExprKind::SliceLit { elems, .. }
            | ExprKind::ArrayLit { elems, .. }
            | ExprKind::TypeConv { args: elems, .. } => self
                .ast
                .expr_slice(elems)
                .iter()
                .any(|&e| self.expr_may_mutate(e)),
            ExprKind::StructLit { fields, .. } => self
                .ast
                .field_init_slice(fields)
                .iter()
                .any(|&fid| self.expr_may_mutate(self.ast.field_inits.value()[fid.index()])),
            ExprKind::MapLit { entries, .. } => {
                self.ast.map_entry_slice(entries).iter().any(|&eid| {
                    self.expr_may_mutate(self.ast.map_entries.key()[eid.index()])
                        || self.expr_may_mutate(self.ast.map_entries.value()[eid.index()])
                })
            }
            ExprKind::Make { cap, .. } => cap.is_some_and(|c| self.expr_may_mutate(c)),
        }
    }

    fn snapshot_if_place(&mut self, op: Operand, ty: TyId) -> Operand {
        if matches!(op, Operand::Place(_)) {
            let tmp = self.new_temp(ty);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(tmp),
                rvalue: Rvalue::Use(op),
            });
            Operand::Place(Place::local(tmp))
        } else {
            op
        }
    }

    fn snapshot_if_aliased_place(&mut self, op: Operand, ty: TyId) -> Operand {
        if let Operand::Place(ref p) = op
            && self.place_or_local_may_alias(p)
        {
            return self.snapshot_if_place(op, ty);
        }
        op
    }

    fn concrete_method_receiver_ty(&mut self, callee: MonoFuncId, span: Span) -> TyId {
        let mono = &self.plan.functions[callee.index()];
        let raw_recv_ty = self.typed.func_locals[mono.orig_func.index()][0].ty;
        self.sub_ty_with_args(raw_recv_ty, &mono.type_args, span)
    }

    fn push_method_receiver(
        &mut self,
        receiver: ExprId,
        callee: MonoFuncId,
        mode: ReceiverMode,
        snapshot_all: bool,
        snapshot_aliased: bool,
        arg_ops: &mut Vec<Operand>,
    ) {
        match mode {
            ReceiverMode::Static => {}
            ReceiverMode::PassDirect => {
                let mut op = self.lower_expr(receiver);
                if snapshot_all || snapshot_aliased {
                    let recv_ty =
                        self.concrete_method_receiver_ty(callee, self.ast.expr_span(receiver));
                    op = if snapshot_all {
                        self.snapshot_if_place(op, recv_ty)
                    } else {
                        self.snapshot_if_aliased_place(op, recv_ty)
                    };
                }
                arg_ops.push(op);
            }
            ReceiverMode::AutoDeref => {
                let mut place = self.lower_place_or_temp(receiver);
                place.projections.push(Projection::Deref);
                let mut op = Operand::Place(place);
                if snapshot_all || snapshot_aliased {
                    let recv_ty =
                        self.concrete_method_receiver_ty(callee, self.ast.expr_span(receiver));
                    op = if snapshot_all {
                        self.snapshot_if_place(op, recv_ty)
                    } else {
                        self.snapshot_if_aliased_place(op, recv_ty)
                    };
                }
                arg_ops.push(op);
            }
            ReceiverMode::AutoAddrOf => {
                let place = self.lower_place(receiver);
                let recv_ty =
                    self.concrete_method_receiver_ty(callee, self.ast.expr_span(receiver));
                let tmp = self.new_temp(recv_ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(tmp),
                    rvalue: Rvalue::AddrOf(place),
                });
                arg_ops.push(Operand::Place(Place::local(tmp)));
            }
        }
    }

    fn lower_dynamic_receiver(&mut self, receiver: ExprId, mode: ReceiverMode) -> Operand {
        match mode {
            ReceiverMode::AutoDeref => {
                let mut place = self.lower_place_or_temp(receiver);
                place.projections.push(Projection::Deref);
                Operand::Place(place)
            }
            _ => self.lower_expr(receiver),
        }
    }

    fn lower_dynamic_receiver_upcast(
        &mut self,
        receiver: ExprId,
        mode: ReceiverMode,
        upcast_from: Option<InterfaceId>,
        target_interface: InterfaceId,
        super_slot: Option<u32>,
        span: Span,
    ) -> Operand {
        let raw = self.lower_dynamic_receiver(receiver, mode);
        if let (Some(src_interface), Some(slot)) = (upcast_from, super_slot)
            && src_interface != target_interface
        {
            let target_ty = self.types.interface_ty(target_interface);
            self.validate_ty(target_ty, span);
            let dst = self.new_temp(target_ty);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(dst),
                rvalue: Rvalue::UpcastInterface {
                    src: raw,
                    src_interface,
                    target_interface,
                    super_slot: slot,
                },
            });
            Operand::Place(Place::local(dst))
        } else {
            raw
        }
    }

    fn lower_expr(&mut self, id: ExprId) -> Operand {
        let span = self.ast.expr_span(id);
        self.with_span(span, |this| this.lower_expr_inner(id))
    }

    fn lower_expr_inner(&mut self, id: ExprId) -> Operand {
        let raw = self.lower_expr_raw(id);
        if let Some(coercion) = self.typed.expr_interface_coercions[id.index()] {
            let expr_span = self.ast.expr_span(id);
            match coercion {
                mink_sema::InterfaceCoercion::Box {
                    interface,
                    concrete_ty,
                    via_ptr,
                } => {
                    if let Some(&vtable) = self.plan.coercion_vtables.get(&(self.mono_id, id)) {
                        let iface_ty = self.types.interface_ty(interface);
                        self.validate_ty(iface_ty, expr_span);
                        let value_ty = self.sub_ty(concrete_ty, expr_span);
                        let dst = self.new_temp(iface_ty);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(dst),
                            rvalue: Rvalue::MakeInterface {
                                vtable,
                                value: raw,
                                value_ty,
                                via_ptr,
                            },
                        });
                        return Operand::Place(Place::local(dst));
                    }
                }
                mink_sema::InterfaceCoercion::Upcast {
                    from_interface,
                    to_interface,
                    super_slot,
                } => {
                    let iface_ty = self.types.interface_ty(to_interface);
                    self.validate_ty(iface_ty, expr_span);
                    let dst = self.new_temp(iface_ty);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(dst),
                        rvalue: Rvalue::UpcastInterface {
                            src: raw,
                            src_interface: from_interface,
                            target_interface: to_interface,
                            super_slot,
                        },
                    });
                    return Operand::Place(Place::local(dst));
                }
            }
        }
        raw
    }

    fn lower_expr_raw(&mut self, id: ExprId) -> Operand {
        let span = self.ast.expr_span(id);
        self.with_span(span, |this| this.lower_expr_raw_inner(id))
    }

    fn lower_expr_raw_inner(&mut self, id: ExprId) -> Operand {
        let ty = self.expr_ty(id);

        if let Some(cv) = self.typed.expr_const_values[id.index()].clone() {
            return match cv {
                ConstValue::Int(v) => Operand::ConstInt(v, ty),
                ConstValue::Uint(v) => Operand::ConstInt(v as i64, ty),
                ConstValue::Float(bits) => Operand::ConstFloat(bits, ty),
                ConstValue::Bool(b) => Operand::ConstBool(b),
                ConstValue::Str(s) => {
                    let dst = self.new_temp(ty);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(dst),
                        rvalue: Rvalue::StrLit(s),
                    });
                    Operand::Place(Place::local(dst))
                }
            };
        }

        if let Some(enum_init) = self.typed.expr_enum_inits[id.index()] {
            let fields = self.lower_enum_init_fields(id);
            let dst = self.new_temp(ty);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(dst),
                rvalue: Rvalue::EnumInit {
                    variant_idx: enum_init.variant_idx,
                    fields,
                },
            });
            return Operand::Place(Place::local(dst));
        }

        match self.ast.expr_kind(id) {
            ExprKind::IntLit(v) => Operand::ConstInt(v as i64, ty),
            ExprKind::RuneLit(cp) => Operand::ConstInt(i64::from(cp), ty),
            ExprKind::FloatLit(bits) => Operand::ConstFloat(bits, ty),
            ExprKind::BoolLit(v) => Operand::ConstBool(v),
            ExprKind::StrLit(sym) => {
                let text = self.interner.resolve(sym).to_owned();
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::StrLit(text),
                });
                Operand::Place(Place::local(dst))
            }
            ExprKind::Ident(_) | ExprKind::SelfValue => {
                match self.typed.expr_resolutions[id.index()] {
                    Some(Resolution::Local(lid)) => Operand::Place(Place::local(lid)),
                    Some(Resolution::Global(gid)) => {
                        Operand::Place(Place::global(self.resolve_global(gid)))
                    }
                    Some(Resolution::Capture {
                        cap_ptr_local,
                        capture_idx,
                    }) => Operand::Place(self.capture_place(cap_ptr_local, capture_idx)),
                    Some(Resolution::Func(_)) => {
                        let callee = if let Some(&ext_id) =
                            self.plan.extern_value_targets.get(&(self.mono_id, id))
                        {
                            self.extern_wrapper_ids[ext_id.index()]
                                .expect("extern wrapper missing for fn value")
                        } else {
                            self.plan.call_targets[&(self.mono_id, id)]
                        };
                        let dst = self.new_temp(ty);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(dst),
                            rvalue: Rvalue::MakeFnValue { func: callee },
                        });
                        Operand::Place(Place::local(dst))
                    }
                    _ => Operand::ConstInt(0, TyId::INT),
                }
            }
            ExprKind::GenericInst { base, .. } => {
                if let Some(idx_inst) = self.typed.expr_index_insts[id.index()].clone() {
                    let base_ty = self.expr_ty(base);
                    let span = self.ast.expr_span(id);
                    match *self.types.underlying_kind(base_ty) {
                        TyKind::Slice(_) | TyKind::Array(_, _) => {
                            Operand::Place(self.lower_place(id))
                        }
                        TyKind::String => {
                            let base_op = self.lower_expr(base);
                            let idx_op = self
                                .lower_index_inst_operand(&idx_inst, span)
                                .unwrap_or(Operand::ConstInt(0, TyId::INT));
                            let dst = self.new_temp(TyId::U8);
                            self.push_stmt(MirStmt::Assign {
                                dst: Place::local(dst),
                                rvalue: Rvalue::StrIndex {
                                    base: base_op,
                                    index: idx_op,
                                },
                            });
                            Operand::Place(Place::local(dst))
                        }
                        TyKind::Map(key_ty, val_ty) => {
                            let map_op = self.lower_expr(base);
                            let key_op = self
                                .lower_index_inst_operand(&idx_inst, span)
                                .unwrap_or(Operand::ConstInt(0, key_ty));
                            let dst = self.new_temp(ty);
                            self.push_stmt(MirStmt::Assign {
                                dst: Place::local(dst),
                                rvalue: Rvalue::MapGet {
                                    map: map_op,
                                    key: key_op,
                                    key_ty,
                                    val_ty,
                                },
                            });
                            Operand::Place(Place::local(dst))
                        }
                        _ => Operand::ConstInt(0, TyId::ERROR),
                    }
                } else if matches!(
                    self.typed.expr_resolutions[id.index()],
                    Some(Resolution::Func(_))
                ) {
                    let callee = self.plan.call_targets[&(self.mono_id, id)];
                    let dst = self.new_temp(ty);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(dst),
                        rvalue: Rvalue::MakeFnValue { func: callee },
                    });
                    Operand::Place(Place::local(dst))
                } else {
                    self.lower_expr_raw(base)
                }
            }
            ExprKind::Tuple(elems) => {
                let ops = self.lower_tuple_operands(elems);
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::Aggregate(ops),
                });
                Operand::Place(Place::local(dst))
            }
            ExprKind::ArrayLit { elems, .. } => {
                let elem_ty = match *self.types.underlying_kind(ty) {
                    TyKind::Array(e, _) => e,
                    _ => TyId::ERROR,
                };
                let elem_ids: Vec<ExprId> = self.ast.expr_slice(elems).to_vec();
                let ops: Vec<Operand> = elem_ids
                    .into_iter()
                    .map(|e| {
                        let op = self.lower_expr(e);
                        self.snapshot_if_place(op, elem_ty)
                    })
                    .collect();
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::Aggregate(ops),
                });
                Operand::Place(Place::local(dst))
            }
            ExprKind::ArrayRepeat { value, .. } => {
                let (elem_ty, len) = match *self.types.underlying_kind(ty) {
                    TyKind::Array(e, n) => (e, n),
                    _ => (TyId::ERROR, 0),
                };
                let val_op = self.lower_expr(value);
                let val_op = self.snapshot_if_place(val_op, elem_ty);
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::ArrayRepeat {
                        elem: val_op,
                        elem_ty,
                        len,
                    },
                });
                Operand::Place(Place::local(dst))
            }
            ExprKind::StructLit { fields, .. } => {
                let ops = self.lower_struct_lit_operands(id, fields);
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::Aggregate(ops),
                });
                Operand::Place(Place::local(dst))
            }
            ExprKind::SliceLit { elems, .. } => {
                let elem_ty = match self.types.underlying_kind(ty) {
                    TyKind::Slice(e) => *e,
                    _ => TyId::ERROR,
                };
                let elem_ids: Vec<ExprId> = self.ast.expr_slice(elems).to_vec();
                let mut elem_ops = Vec::with_capacity(elem_ids.len());
                for (i, &e) in elem_ids.iter().enumerate() {
                    let mut op = self.lower_expr(e);
                    if i + 1 < elem_ids.len()
                        && elem_ids[i + 1..]
                            .iter()
                            .any(|&later| self.expr_may_mutate(later))
                    {
                        op = self.snapshot_if_aliased_place(op, elem_ty);
                    }
                    elem_ops.push(op);
                }
                let mut cur = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(cur),
                    rvalue: Rvalue::SliceAlloc {
                        elem_ty,
                        cap: Operand::ConstInt(elem_ops.len() as i64, TyId::INT),
                    },
                });
                for op in elem_ops {
                    let next = self.new_temp(ty);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(next),
                        rvalue: Rvalue::SliceAppend {
                            slice: Operand::Place(Place::local(cur)),
                            elem: op,
                            elem_ty,
                        },
                    });
                    cur = next;
                }
                Operand::Place(Place::local(cur))
            }
            ExprKind::MapLit { entries, .. } => {
                let (key_ty, val_ty) = match self.types.underlying_kind(ty) {
                    TyKind::Map(k, v) => (*k, *v),
                    _ => (TyId::ERROR, TyId::ERROR),
                };
                self.types.ensure_newtype_peels_deep(
                    key_ty,
                    &self.typed.newtypes,
                    &self.typed.impls,
                );
                self.types.ensure_newtype_peels_deep(
                    val_ty,
                    &self.typed.newtypes,
                    &self.typed.impls,
                );
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::MapNew { key_ty, val_ty },
                });
                let entry_ids: Vec<_> = self.ast.map_entry_slice(entries).to_vec();
                for eid in entry_ids {
                    let k_expr = self.ast.map_entries.key()[eid.index()];
                    let v_expr = self.ast.map_entries.value()[eid.index()];
                    let mut k = self.lower_expr(k_expr);
                    if self.expr_may_mutate(v_expr) {
                        k = self.snapshot_if_aliased_place(k, key_ty);
                    }
                    let v = self.lower_expr(v_expr);
                    self.push_stmt(MirStmt::MapSet {
                        map: Operand::Place(Place::local(dst)),
                        key: k,
                        key_ty,
                        val: v,
                        val_ty,
                    });
                }
                Operand::Place(Place::local(dst))
            }
            ExprKind::Make { cap, .. } => match *self.types.underlying_kind(ty) {
                TyKind::Slice(elem_ty) => {
                    self.types.ensure_newtype_peels_deep(
                        elem_ty,
                        &self.typed.newtypes,
                        &self.typed.impls,
                    );
                    let cap_op = cap
                        .map(|c| self.lower_expr(c))
                        .unwrap_or(Operand::ConstInt(0, TyId::INT));
                    let dst = self.new_temp(ty);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(dst),
                        rvalue: Rvalue::SliceAlloc {
                            elem_ty,
                            cap: cap_op,
                        },
                    });
                    Operand::Place(Place::local(dst))
                }
                TyKind::Map(key_ty, val_ty) => {
                    self.types.ensure_newtype_peels_deep(
                        key_ty,
                        &self.typed.newtypes,
                        &self.typed.impls,
                    );
                    self.types.ensure_newtype_peels_deep(
                        val_ty,
                        &self.typed.newtypes,
                        &self.typed.impls,
                    );
                    let dst = self.new_temp(ty);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(dst),
                        rvalue: Rvalue::MapNew { key_ty, val_ty },
                    });
                    Operand::Place(Place::local(dst))
                }
                TyKind::Chan(elem_ty) => {
                    self.types.ensure_newtype_peels_deep(
                        elem_ty,
                        &self.typed.newtypes,
                        &self.typed.impls,
                    );
                    let cap_op = cap
                        .map(|c| self.lower_expr(c))
                        .unwrap_or(Operand::ConstInt(0, TyId::INT));
                    let dst = self.new_temp(ty);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(dst),
                        rvalue: Rvalue::ChanNew {
                            elem_ty,
                            cap: cap_op,
                        },
                    });
                    Operand::Place(Place::local(dst))
                }
                _ => Operand::ConstInt(0, TyId::ERROR),
            },
            ExprKind::Index { base, index } => {
                let base_ty = self.expr_ty(base);
                match *self.types.underlying_kind(base_ty) {
                    TyKind::Slice(_) | TyKind::Array(_, _) => Operand::Place(self.lower_place(id)),
                    TyKind::String => {
                        let mut base_op = self.lower_expr(base);
                        if self.expr_may_mutate(index) {
                            base_op = self.snapshot_if_aliased_place(base_op, base_ty);
                        }
                        let idx_op = self.lower_expr(index);
                        let dst = self.new_temp(TyId::U8);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(dst),
                            rvalue: Rvalue::StrIndex {
                                base: base_op,
                                index: idx_op,
                            },
                        });
                        Operand::Place(Place::local(dst))
                    }
                    TyKind::Map(key_ty, val_ty) => {
                        let mut map_op = self.lower_expr(base);
                        if self.expr_may_mutate(index) {
                            map_op = self.snapshot_if_aliased_place(map_op, base_ty);
                        }
                        let key_op = self.lower_expr(index);
                        let dst = self.new_temp(ty);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(dst),
                            rvalue: Rvalue::MapGet {
                                map: map_op,
                                key: key_op,
                                key_ty,
                                val_ty,
                            },
                        });
                        Operand::Place(Place::local(dst))
                    }
                    _ => Operand::ConstInt(0, TyId::ERROR),
                }
            }
            ExprKind::Slice { base, low, high } => {
                let base_ty = self.expr_ty(base);
                let low_or_high_mutates = low.is_some_and(|e| self.expr_may_mutate(e))
                    || high.is_some_and(|e| self.expr_may_mutate(e));
                let base_op = if matches!(self.types.underlying_kind(base_ty), TyKind::Array(_, _))
                {
                    if self.is_addressable_expr(base) {
                        let place = if low_or_high_mutates && self.target_needs_freeze(base) {
                            self.lower_frozen_place(base)
                        } else {
                            self.lower_place(base)
                        };
                        Operand::Place(place)
                    } else {
                        let heap_tmp = self.new_heap_temp(base_ty);
                        self.lower_expr_into(base, Place::local(heap_tmp));
                        Operand::Place(Place::local(heap_tmp))
                    }
                } else {
                    let mut op = self.lower_expr(base);
                    if low_or_high_mutates {
                        op = self.snapshot_if_aliased_place(op, base_ty);
                    }
                    op
                };
                let low_op = low.map(|e| {
                    let op = self.lower_expr(e);
                    if high.is_some_and(|h| self.expr_may_mutate(h)) {
                        self.snapshot_if_aliased_place(op, TyId::INT)
                    } else {
                        op
                    }
                });
                let high_op = high.map(|e| self.lower_expr(e));
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::SliceSub {
                        base: base_op,
                        base_ty,
                        low: low_op,
                        high: high_op,
                    },
                });
                Operand::Place(Place::local(dst))
            }
            ExprKind::Field { .. } => {
                if matches!(
                    self.typed.expr_resolutions[id.index()],
                    Some(Resolution::Func(_))
                ) {
                    let callee = if let Some(&ext_id) =
                        self.plan.extern_value_targets.get(&(self.mono_id, id))
                    {
                        self.extern_wrapper_ids[ext_id.index()]
                            .expect("extern wrapper missing for qualified fn value")
                    } else {
                        self.plan.call_targets[&(self.mono_id, id)]
                    };
                    let dst = self.new_temp(ty);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(dst),
                        rvalue: Rvalue::MakeFnValue { func: callee },
                    });
                    Operand::Place(Place::local(dst))
                } else {
                    let place = self.lower_place(id);
                    Operand::Place(place)
                }
            }
            ExprKind::TupleIndex { .. } => {
                let place = self.lower_place(id);
                Operand::Place(place)
            }
            ExprKind::Unary {
                op: UnaryOp::AddrOf,
                operand,
            } => {
                let place = self.lower_place(operand);
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::AddrOf(place),
                });
                Operand::Place(Place::local(dst))
            }
            ExprKind::Unary {
                op: UnaryOp::Deref,
                operand,
            } => {
                let mut place = self.lower_place_or_temp(operand);
                place.projections.push(Projection::Deref);
                Operand::Place(place)
            }
            ExprKind::Unary { op, operand } => {
                let op_val = self.lower_expr(operand);
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::Unary {
                        op,
                        operand: op_val,
                    },
                });
                Operand::Place(Place::local(dst))
            }
            ExprKind::Try(inner) => {
                let info = self.typed.expr_try[id.index()].expect("try info missing");
                let inner_ty = self.expr_ty(inner);
                let tmp = self.new_temp(inner_ty);
                self.lower_expr_into(inner, Place::local(tmp));
                let tmp_place = Place::local(tmp);

                let tag = self.new_temp(TyId::U32);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(tag),
                    rvalue: Rvalue::EnumTag(Operand::Place(tmp_place.clone())),
                });

                let (ok_variant, err_variant) = if info.is_option {
                    (1u32, 0u32)
                } else {
                    (0u32, 1u32)
                };
                let is_ok = self.new_temp(TyId::BOOL);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(is_ok),
                    rvalue: Rvalue::Binary {
                        op: BinaryOp::Eq,
                        lhs: Operand::Place(Place::local(tag)),
                        rhs: Operand::ConstInt(i64::from(ok_variant), TyId::U32),
                    },
                });

                let ok_bb = self.new_block();
                let err_bb = self.new_block();

                self.terminate(Terminator::Branch {
                    cond: Operand::Place(Place::local(is_ok)),
                    then_bb: ok_bb,
                    else_bb: err_bb,
                });

                self.current = err_bb;
                let err_ret = self.new_temp(self.return_ty);
                let err_fields = if info.is_option {
                    Vec::new()
                } else {
                    let mut err_place = tmp_place.clone();
                    err_place.projections.push(Projection::VariantField {
                        variant_idx: err_variant,
                        field_idx: 0,
                    });
                    vec![Operand::Place(err_place)]
                };
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(err_ret),
                    rvalue: Rvalue::EnumInit {
                        variant_idx: err_variant,
                        fields: err_fields,
                    },
                });
                self.emit_return(Some(Operand::Place(Place::local(err_ret))));

                self.current = ok_bb;
                let mut ok_place = tmp_place;
                ok_place.projections.push(Projection::VariantField {
                    variant_idx: ok_variant,
                    field_idx: 0,
                });
                Operand::Place(ok_place)
            }
            ExprKind::Binary {
                op: BinaryOp::And,
                lhs,
                rhs,
            } => {
                let dst = self.new_temp(ty);
                let lval = self.lower_expr(lhs);
                let rhs_bb = self.new_block();
                let short_bb = self.new_block();
                let merge_bb = self.new_block();

                self.terminate(Terminator::Branch {
                    cond: lval,
                    then_bb: rhs_bb,
                    else_bb: short_bb,
                });

                self.current = short_bb;
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::Use(Operand::ConstBool(false)),
                });
                self.terminate(Terminator::Goto(merge_bb));

                self.current = rhs_bb;
                let rval = self.lower_expr(rhs);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::Use(rval),
                });
                self.terminate(Terminator::Goto(merge_bb));

                self.current = merge_bb;
                Operand::Place(Place::local(dst))
            }
            ExprKind::Binary {
                op: BinaryOp::Or,
                lhs,
                rhs,
            } => {
                let dst = self.new_temp(ty);
                let lval = self.lower_expr(lhs);
                let short_bb = self.new_block();
                let rhs_bb = self.new_block();
                let merge_bb = self.new_block();

                self.terminate(Terminator::Branch {
                    cond: lval,
                    then_bb: short_bb,
                    else_bb: rhs_bb,
                });

                self.current = short_bb;
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::Use(Operand::ConstBool(true)),
                });
                self.terminate(Terminator::Goto(merge_bb));

                self.current = rhs_bb;
                let rval = self.lower_expr(rhs);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::Use(rval),
                });
                self.terminate(Terminator::Goto(merge_bb));

                self.current = merge_bb;
                Operand::Place(Place::local(dst))
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let lhs_ty = self.expr_ty(lhs);
                let mut lval = self.lower_expr(lhs);
                if self.expr_may_mutate(rhs) {
                    lval = self.snapshot_if_aliased_place(lval, lhs_ty);
                }
                let rval = self.lower_expr(rhs);
                if matches!(op, BinaryOp::Eq | BinaryOp::NotEq)
                    && matches!(self.types.underlying_kind(lhs_ty), TyKind::Array(_, _))
                {
                    return self.lower_array_eq(lval, rval, lhs_ty, op == BinaryOp::NotEq);
                }
                let dst = self.new_temp(ty);
                let rvalue = if self.types.peel_newtype(lhs_ty) == TyId::STRING {
                    match op {
                        BinaryOp::Add => Rvalue::StrConcat {
                            lhs: lval,
                            rhs: rval,
                        },
                        BinaryOp::Eq => Rvalue::StrEq {
                            lhs: lval,
                            rhs: rval,
                            invert: false,
                        },
                        BinaryOp::NotEq => Rvalue::StrEq {
                            lhs: lval,
                            rhs: rval,
                            invert: true,
                        },
                        _ => Rvalue::Binary {
                            op,
                            lhs: lval,
                            rhs: rval,
                        },
                    }
                } else {
                    Rvalue::Binary {
                        op,
                        lhs: lval,
                        rhs: rval,
                    }
                };
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue,
                });
                Operand::Place(Place::local(dst))
            }
            ExprKind::Call { args, .. } => {
                if let Some(builtin) = self.typed.expr_builtins[id.index()] {
                    let arg_ids: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                    return match builtin {
                        BuiltinCall::Len => {
                            let target_ty = self.expr_ty(arg_ids[0]);
                            let target = self.lower_expr(arg_ids[0]);
                            let dst = self.new_temp(TyId::INT);
                            self.push_stmt(MirStmt::Assign {
                                dst: Place::local(dst),
                                rvalue: Rvalue::Len { target, target_ty },
                            });
                            Operand::Place(Place::local(dst))
                        }
                        BuiltinCall::Cap => {
                            let target_ty = self.expr_ty(arg_ids[0]);
                            let target = self.lower_expr(arg_ids[0]);
                            let dst = self.new_temp(TyId::INT);
                            self.push_stmt(MirStmt::Assign {
                                dst: Place::local(dst),
                                rvalue: Rvalue::Cap { target, target_ty },
                            });
                            Operand::Place(Place::local(dst))
                        }
                        BuiltinCall::Close => {
                            let ch_op = self.lower_expr(arg_ids[0]);
                            self.push_stmt(MirStmt::ChanClose { chan: ch_op });
                            Operand::ConstInt(0, TyId::UNIT)
                        }
                        BuiltinCall::Gc => {
                            self.push_stmt(MirStmt::GcCollect);
                            Operand::ConstInt(0, TyId::UNIT)
                        }
                        BuiltinCall::Append => {
                            let elem_ty = match self.types.underlying_kind(ty) {
                                TyKind::Slice(e) => *e,
                                _ => TyId::ERROR,
                            };
                            let mut cur = self.lower_expr(arg_ids[0]);
                            if arg_ids.len() > 1 && self.expr_may_mutate(arg_ids[1]) {
                                cur = self.snapshot_if_aliased_place(cur, ty);
                            }
                            for &elem_id in &arg_ids[1..] {
                                let elem_op = self.lower_expr(elem_id);
                                let dst = self.new_temp(ty);
                                self.push_stmt(MirStmt::Assign {
                                    dst: Place::local(dst),
                                    rvalue: Rvalue::SliceAppend {
                                        slice: cur,
                                        elem: elem_op,
                                        elem_ty,
                                    },
                                });
                                cur = Operand::Place(Place::local(dst));
                            }
                            cur
                        }
                        BuiltinCall::Delete => {
                            let map_ty = self.expr_ty(arg_ids[0]);
                            let key_ty = match self.types.underlying_kind(map_ty) {
                                TyKind::Map(k, _) => *k,
                                _ => TyId::ERROR,
                            };
                            let mut map_op = self.lower_expr(arg_ids[0]);
                            if self.expr_may_mutate(arg_ids[1]) {
                                map_op = self.snapshot_if_aliased_place(map_op, map_ty);
                            }
                            let key_op = self.lower_expr(arg_ids[1]);
                            self.push_stmt(MirStmt::MapDelete {
                                map: map_op,
                                key: key_op,
                                key_ty,
                            });
                            Operand::ConstInt(0, TyId::UNIT)
                        }
                        BuiltinCall::Panic => {
                            let msg = self.lower_expr(arg_ids[0]);
                            self.terminate(Terminator::PanicRaise { msg });
                            Operand::ConstInt(0, TyId::UNIT)
                        }
                        BuiltinCall::Recover => {
                            let dst = self.new_temp(ty);
                            self.push_stmt(MirStmt::Assign {
                                dst: Place::local(dst),
                                rvalue: Rvalue::Recover,
                            });
                            Operand::Place(Place::local(dst))
                        }
                        BuiltinCall::Cast(raw_dst_ty) => {
                            let dst_ty = self.sub_ty(raw_dst_ty, self.ast.expr_span(id));
                            let src_ty = self.expr_ty(arg_ids[0]);
                            let op = self.lower_expr(arg_ids[0]);
                            let dst = self.new_temp(dst_ty);
                            self.push_stmt(MirStmt::Assign {
                                dst: Place::local(dst),
                                rvalue: Rvalue::Cast {
                                    operand: op,
                                    src_ty,
                                    dst_ty,
                                },
                            });
                            Operand::Place(Place::local(dst))
                        }
                        BuiltinCall::IdentityCast(_)
                        | BuiltinCall::StrToBytes
                        | BuiltinCall::StrToRunes
                        | BuiltinCall::BytesToStr
                        | BuiltinCall::RunesToStr
                        | BuiltinCall::RuneToStr => {
                            self.lower_conversion_builtin(builtin, arg_ids[0], ty)
                        }
                        BuiltinCall::MacroIntrinsic(kind) => {
                            let arg_ops: Vec<Operand> =
                                arg_ids.iter().map(|&a| self.lower_expr(a)).collect();
                            let ret_ty = kind.return_ty();
                            if ret_ty == TyId::UNIT {
                                self.push_stmt(MirStmt::MacroIntrinsicVoid {
                                    kind,
                                    args: arg_ops,
                                });
                                Operand::ConstInt(0, TyId::UNIT)
                            } else {
                                let dst = self.new_temp(ret_ty);
                                self.push_stmt(MirStmt::Assign {
                                    dst: Place::local(dst),
                                    rvalue: Rvalue::MacroIntrinsic {
                                        kind,
                                        args: arg_ops,
                                    },
                                });
                                Operand::Place(Place::local(dst))
                            }
                        }
                        BuiltinCall::StdIntrinsic(kind) => {
                            let mut arg_ops = Vec::with_capacity(arg_ids.len());
                            for (i, &a) in arg_ids.iter().enumerate() {
                                let mut op = self.lower_expr(a);
                                if i + 1 < arg_ids.len()
                                    && arg_ids[i + 1..]
                                        .iter()
                                        .any(|&later| self.expr_may_mutate(later))
                                {
                                    let arg_ty = self.coerced_expr_ty(a);
                                    op = self.snapshot_if_aliased_place(op, arg_ty);
                                }
                                arg_ops.push(op);
                            }
                            let ret_ty = kind.return_ty(self.types);
                            if ret_ty == TyId::UNIT {
                                self.push_stmt(MirStmt::StdIntrinsicVoid {
                                    kind,
                                    args: arg_ops,
                                });
                                Operand::ConstInt(0, TyId::UNIT)
                            } else {
                                let dst = self.new_temp(ret_ty);
                                self.push_stmt(MirStmt::Assign {
                                    dst: Place::local(dst),
                                    rvalue: Rvalue::StdIntrinsic {
                                        kind,
                                        args: arg_ops,
                                    },
                                });
                                Operand::Place(Place::local(dst))
                            }
                        }
                    };
                }
                let call_span = self.ast.expr_span(id);
                let raw_args: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                if let Some(&ext_id) = self.plan.extern_call_targets.get(&(self.mono_id, id)) {
                    let (arg_ops, _) = self.lower_call_args(id, &raw_args, call_span);
                    return self.emit_call_extern(ext_id, arg_ops, ty);
                }
                if let Some(&callee_mono) = self.plan.call_targets.get(&(self.mono_id, id)) {
                    let (arg_ops, _) = self.lower_call_args(id, &raw_args, call_span);
                    return self.emit_call(callee_mono, arg_ops, ty);
                }
                if let ExprKind::Call { callee, .. } = self.ast.expr_kind(id) {
                    let callee_ty = self.expr_ty(callee);
                    if let TyKind::Func { params, ret, .. } =
                        self.types.underlying_kind(callee_ty).clone()
                    {
                        let mut callee_op = self.lower_expr(callee);
                        if !raw_args.is_empty() {
                            if self.typed.expr_variadic_calls[id.index()].is_some() {
                                callee_op = self.snapshot_if_place(callee_op, callee_ty);
                            } else if raw_args.iter().any(|&a| self.expr_may_mutate(a)) {
                                callee_op = self.snapshot_if_aliased_place(callee_op, callee_ty);
                            }
                        }
                        let (arg_ops, _) = self.lower_call_args(id, &raw_args, call_span);
                        return self.emit_call_indirect(callee_op, arg_ops, params, ret);
                    }
                }
                Operand::ConstInt(0, TyId::INT)
            }
            ExprKind::TypeConv { args, .. } => {
                let arg_ids: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                if let Some(builtin) = self.typed.expr_builtins[id.index()]
                    && arg_ids.len() == 1
                {
                    return match builtin {
                        BuiltinCall::IdentityCast(_)
                        | BuiltinCall::StrToBytes
                        | BuiltinCall::StrToRunes
                        | BuiltinCall::BytesToStr
                        | BuiltinCall::RunesToStr
                        | BuiltinCall::RuneToStr => {
                            self.lower_conversion_builtin(builtin, arg_ids[0], ty)
                        }
                        BuiltinCall::Cast(raw_dst_ty) => {
                            let dst_ty = self.sub_ty(raw_dst_ty, self.ast.expr_span(id));
                            let src_ty = self.expr_ty(arg_ids[0]);
                            let op = self.lower_expr(arg_ids[0]);
                            let dst = self.new_temp(dst_ty);
                            self.push_stmt(MirStmt::Assign {
                                dst: Place::local(dst),
                                rvalue: Rvalue::Cast {
                                    operand: op,
                                    src_ty,
                                    dst_ty,
                                },
                            });
                            Operand::Place(Place::local(dst))
                        }
                        _ => Operand::ConstInt(0, ty),
                    };
                }
                Operand::ConstInt(0, ty)
            }
            ExprKind::Closure { .. } => {
                let Some(&callee_mono) = self.plan.call_targets.get(&(self.mono_id, id)) else {
                    return Operand::ConstInt(0, TyId::ERROR);
                };
                let closure_fid = self.typed.expr_closures[id.index()].expect("closure fid");
                let cap_infos = self.typed.functions[closure_fid.index()].captures.clone();
                let mut cap_ops = Vec::with_capacity(cap_infos.len());
                for cap in cap_infos {
                    match cap.source {
                        CaptureSource::Local(outer_lid) => {
                            if cap.by_val {
                                cap_ops.push(Operand::Place(Place::local(outer_lid)));
                            } else {
                                let concrete_cap_ty = self.sub_ty(cap.ty, self.ast.expr_span(id));
                                let ptr_ty = self.types.ptr(concrete_cap_ty);
                                let tmp = self.new_temp(ptr_ty);
                                self.push_stmt(MirStmt::Assign {
                                    dst: Place::local(tmp),
                                    rvalue: Rvalue::AddrOf(Place::local(outer_lid)),
                                });
                                cap_ops.push(Operand::Place(Place::local(tmp)));
                            }
                        }
                        CaptureSource::OuterCapture(outer_idx) => {
                            let orig = self
                                .orig_func
                                .expect("outer capture requires enclosing function");
                            let enclosing_cap_local = self.typed.functions[orig.index()].captures
                                [outer_idx as usize]
                                .local_in_closure;
                            cap_ops.push(Operand::Place(Place::local(enclosing_cap_local)));
                        }
                    }
                }
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::MakeClosure {
                        func: callee_mono,
                        captures: cap_ops,
                    },
                });
                Operand::Place(Place::local(dst))
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                if let Some(builtin) = self.typed.expr_builtins[id.index()] {
                    let arg_ids: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                    if arg_ids.len() == 1 {
                        return match builtin {
                            BuiltinCall::IdentityCast(_)
                            | BuiltinCall::StrToBytes
                            | BuiltinCall::StrToRunes
                            | BuiltinCall::BytesToStr
                            | BuiltinCall::RunesToStr
                            | BuiltinCall::RuneToStr => {
                                self.lower_conversion_builtin(builtin, arg_ids[0], ty)
                            }
                            BuiltinCall::Cast(raw_dst_ty) => {
                                let dst_ty = self.sub_ty(raw_dst_ty, self.ast.expr_span(id));
                                let src_ty = self.expr_ty(arg_ids[0]);
                                let op = self.lower_expr(arg_ids[0]);
                                let dst = self.new_temp(dst_ty);
                                self.push_stmt(MirStmt::Assign {
                                    dst: Place::local(dst),
                                    rvalue: Rvalue::Cast {
                                        operand: op,
                                        src_ty,
                                        dst_ty,
                                    },
                                });
                                Operand::Place(Place::local(dst))
                            }
                            _ => Operand::ConstInt(0, ty),
                        };
                    }
                }
                if let Some(fmt_info) = self.typed.expr_fmt_calls[id.index()].clone() {
                    let arg_ids: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                    return self.lower_fmt_call(id, fmt_info, &arg_ids);
                }
                if let Some(fic) = self.typed.expr_field_index_calls[id.index()].clone() {
                    let raw_args: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                    return self.lower_field_index_call(id, receiver, fic, &raw_args);
                }
                if let Some(Resolution::Global(orig_gid)) = self.typed.expr_resolutions[id.index()]
                {
                    let call_span = self.ast.expr_span(id);
                    let raw_args: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                    if let Some(idx_inst) = self.typed.expr_index_insts[id.index()].clone() {
                        if let Some((callee_op, params, ret)) =
                            self.lower_global_indexed_callee(orig_gid, &idx_inst, call_span)
                        {
                            let (arg_ops, _) = self.lower_call_args(id, &raw_args, call_span);
                            return self.emit_call_indirect(callee_op, arg_ops, params, ret);
                        }
                        return Operand::ConstInt(0, TyId::ERROR);
                    }
                    let mono_gid = self.resolve_global(orig_gid);
                    let callee_ty = self.plan.globals[mono_gid.index()].ty;
                    if let TyKind::Func { params, ret, .. } =
                        self.types.underlying_kind(callee_ty).clone()
                    {
                        let mut callee_op = Operand::Place(Place::global(mono_gid));
                        if !raw_args.is_empty() {
                            callee_op = self.snapshot_if_place(callee_op, callee_ty);
                        }
                        let (arg_ops, _) = self.lower_call_args(id, &raw_args, call_span);
                        return self.emit_call_indirect(callee_op, arg_ops, params, ret);
                    }
                }
                let Some(info) = self.typed.expr_method_calls[id.index()] else {
                    return Operand::ConstInt(0, TyId::INT);
                };
                let call_span = self.ast.expr_span(id);
                let raw_args: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                let snapshot_recv =
                    self.typed.expr_variadic_calls[id.index()].is_some() && !raw_args.is_empty();
                let snapshot_aliased_recv =
                    !raw_args.is_empty() && raw_args.iter().any(|&a| self.expr_may_mutate(a));
                match info.dispatch {
                    MethodDispatch::Direct(_) | MethodDispatch::InterfaceBound { .. } => {
                        if let Some(&ext_id) =
                            self.plan.extern_call_targets.get(&(self.mono_id, id))
                        {
                            let (call_ops, _) = self.lower_call_args(id, &raw_args, call_span);
                            return self.emit_call_extern(ext_id, call_ops, ty);
                        }
                        let callee = self.plan.call_targets[&(self.mono_id, id)];
                        let mut arg_ops = Vec::new();
                        self.push_method_receiver(
                            receiver,
                            callee,
                            info.receiver_mode,
                            snapshot_recv,
                            snapshot_aliased_recv,
                            &mut arg_ops,
                        );
                        let (call_ops, _) = self.lower_call_args(id, &raw_args, call_span);
                        arg_ops.extend(call_ops);
                        self.emit_call(callee, arg_ops, ty)
                    }
                    MethodDispatch::Dynamic {
                        interface,
                        method_idx,
                        upcast_from,
                        super_slot,
                    } => {
                        let mut recv_op = self.lower_dynamic_receiver_upcast(
                            receiver,
                            info.receiver_mode,
                            upcast_from,
                            interface,
                            super_slot,
                            call_span,
                        );
                        if upcast_from.is_none() && (snapshot_recv || snapshot_aliased_recv) {
                            let iface_ty = self.types.interface_ty(interface);
                            self.validate_ty(iface_ty, call_span);
                            if snapshot_recv {
                                recv_op = self.snapshot_if_place(recv_op, iface_ty);
                            } else {
                                recv_op = self.snapshot_if_aliased_place(recv_op, iface_ty);
                            }
                        }
                        let (arg_ops, _) = self.lower_call_args(id, &raw_args, call_span);
                        let dst = if self.types.peel_newtype(ty) == TyId::UNIT {
                            None
                        } else {
                            Some(self.new_temp(ty))
                        };
                        let next = self.new_block();
                        self.terminate(Terminator::VtableCall {
                            receiver: recv_op,
                            interface,
                            method_idx,
                            args: arg_ops,
                            dst,
                            next,
                        });
                        self.current = next;
                        match dst {
                            Some(lid) => Operand::Place(Place::local(lid)),
                            None => Operand::ConstInt(0, TyId::UNIT),
                        }
                    }
                }
            }
            ExprKind::Recv(inner) => {
                let ch_ty = self.expr_ty(inner);
                let elem_ty = match *self.types.underlying_kind(ch_ty) {
                    TyKind::Chan(e) => e,
                    _ => TyId::ERROR,
                };
                let ch_op = self.lower_expr(inner);
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::ChanRecv {
                        chan: ch_op,
                        elem_ty,
                    },
                });
                Operand::Place(Place::local(dst))
            }
            ExprKind::Spread(inner) => self.lower_expr_raw(inner),
            ExprKind::Quote { kind, parts } => self.lower_quote_expr(id, kind, parts),
            ExprKind::SelfType | ExprKind::MacroCall { .. } | ExprKind::Error => {
                Operand::ConstInt(0, TyId::ERROR)
            }
        }
    }

    fn lower_quote_expr(
        &mut self,
        id: ExprId,
        kind: mink_ast::QuoteKind,
        parts: mink_ast::IdxRange<mink_ast::QuotePartId>,
    ) -> Operand {
        use mink_ast::{QuoteKind, QuotePartKind};
        use mink_sema::QuoteSpliceConv;

        let part_ids = self.ast.quote_part_slice(parts);
        let convs = self.typed.expr_quote_splices[id.index()]
            .as_deref()
            .unwrap_or(&[]);

        let mut unquote_exprs: Vec<(usize, ExprId, QuoteSpliceConv)> = Vec::new();
        let mut conv_idx = 0usize;
        for (pi, &pid) in part_ids.iter().enumerate() {
            if let QuotePartKind::Unquote(uexpr) = self.ast.quote_part_kind(pid) {
                let conv = convs
                    .get(conv_idx)
                    .copied()
                    .unwrap_or(QuoteSpliceConv::String);
                unquote_exprs.push((pi, uexpr, conv));
                conv_idx += 1;
            }
        }

        // Precompute whether any later unquote may mutate aliased state.
        let mut later_mut = vec![false; part_ids.len()];
        let mut seen_mut = false;
        for &(pi, uexpr, _) in unquote_exprs.iter().rev() {
            later_mut[pi] = seen_mut;
            if self.expr_may_mutate(uexpr) {
                seen_mut = true;
            }
        }

        let mut pieces: Vec<Operand> = Vec::new();
        let mut last_literal_ends_with_lt = false;
        let mut uq_pos = 0usize;

        for (pi, &pid) in part_ids.iter().enumerate() {
            match self.ast.quote_part_kind(pid) {
                QuotePartKind::Literal(sym) => {
                    let s = self.interner.resolve(sym);
                    last_literal_ends_with_lt = s.as_bytes().last() == Some(&b'<');
                    let tmp = self.new_temp(TyId::STRING);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(tmp),
                        rvalue: Rvalue::StrLit(s.to_string()),
                    });
                    pieces.push(Operand::Place(Place::local(tmp)));
                }
                QuotePartKind::Unquote(uexpr) => {
                    let conv = unquote_exprs
                        .get(uq_pos)
                        .map(|t| t.2)
                        .unwrap_or(QuoteSpliceConv::String);
                    uq_pos += 1;

                    // Prevent `a<$n` with `n = -5` from gluing into channel send `a<-5`.
                    if last_literal_ends_with_lt
                        && matches!(conv, QuoteSpliceConv::SignedInt | QuoteSpliceConv::Float)
                    {
                        let sp_tmp = self.new_temp(TyId::STRING);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(sp_tmp),
                            rvalue: Rvalue::StrLit(" ".to_string()),
                        });
                        pieces.push(Operand::Place(Place::local(sp_tmp)));
                    }
                    last_literal_ends_with_lt = false;

                    let mut piece = self.lower_quote_splice_to_string(uexpr, conv);
                    if later_mut[pi] {
                        piece = self.snapshot_if_aliased_place(piece, TyId::STRING);
                    }
                    pieces.push(piece);
                }
            }
        }

        let final_str = if pieces.is_empty() {
            let empty = self.new_temp(TyId::STRING);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(empty),
                rvalue: Rvalue::StrLit(String::new()),
            });
            Operand::Place(Place::local(empty))
        } else {
            let mut acc = pieces[0].clone();
            for piece in pieces.into_iter().skip(1) {
                let next_acc = self.new_temp(TyId::STRING);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(next_acc),
                    rvalue: Rvalue::StrConcat {
                        lhs: acc,
                        rhs: piece,
                    },
                });
                acc = Operand::Place(Place::local(next_acc));
            }
            acc
        };

        let parse_kind = match kind {
            QuoteKind::Expr => MacroIntrinsic::AstParseExpr,
            QuoteKind::Stmt => MacroIntrinsic::AstParseStmt,
            QuoteKind::Decls => MacroIntrinsic::AstParseDecls,
            QuoteKind::Auto => MacroIntrinsic::QuoteParse,
        };
        let dst = self.new_temp(TyId::AST);
        self.push_stmt(MirStmt::Assign {
            dst: Place::local(dst),
            rvalue: Rvalue::MacroIntrinsic {
                kind: parse_kind,
                args: vec![final_str],
            },
        });
        Operand::Place(Place::local(dst))
    }

    fn lower_quote_splice_to_string(
        &mut self,
        expr: ExprId,
        conv: mink_sema::QuoteSpliceConv,
    ) -> Operand {
        use mink_sema::QuoteSpliceConv;

        match conv {
            QuoteSpliceConv::String => self.lower_expr(expr),
            QuoteSpliceConv::Ast => {
                let val = self.lower_expr(expr);
                let dst = self.new_temp(TyId::STRING);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::MacroIntrinsic {
                        kind: MacroIntrinsic::AstSplice,
                        args: vec![val],
                    },
                });
                Operand::Place(Place::local(dst))
            }
            QuoteSpliceConv::AstSlice => {
                let val = self.lower_expr(expr);
                let dst = self.new_temp(TyId::STRING);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::MacroIntrinsic {
                        kind: MacroIntrinsic::QuoteSpliceSlice,
                        args: vec![val],
                    },
                });
                Operand::Place(Place::local(dst))
            }
            QuoteSpliceConv::Bool => {
                let cond = self.lower_expr(expr);
                let dst = self.new_temp(TyId::STRING);
                let then_bb = self.new_block();
                let else_bb = self.new_block();
                let join_bb = self.new_block();
                self.terminate(Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                });
                self.current = then_bb;
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::StrLit("true".to_string()),
                });
                self.terminate(Terminator::Goto(join_bb));
                self.current = else_bb;
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::StrLit("false".to_string()),
                });
                self.terminate(Terminator::Goto(join_bb));
                self.current = join_bb;
                Operand::Place(Place::local(dst))
            }
            QuoteSpliceConv::SignedInt => {
                let src_ty = self.expr_ty(expr);
                let src_p = self.types.peel_newtype(src_ty);
                let mut val = self.lower_expr(expr);
                if src_p != TyId::INT && src_p != TyId::I64 {
                    let widened = self.new_temp(TyId::INT);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(widened),
                        rvalue: Rvalue::Cast {
                            operand: val,
                            src_ty,
                            dst_ty: TyId::INT,
                        },
                    });
                    val = Operand::Place(Place::local(widened));
                }
                let dst = self.new_temp(TyId::STRING);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::StdIntrinsic {
                        kind: StdIntrinsic::FmtInt,
                        args: vec![val],
                    },
                });
                Operand::Place(Place::local(dst))
            }
            QuoteSpliceConv::UnsignedInt => {
                let src_ty = self.expr_ty(expr);
                let src_p = self.types.peel_newtype(src_ty);
                let mut val = self.lower_expr(expr);
                if src_p != TyId::UINT && src_p != TyId::U64 {
                    let widened = self.new_temp(TyId::UINT);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(widened),
                        rvalue: Rvalue::Cast {
                            operand: val,
                            src_ty,
                            dst_ty: TyId::UINT,
                        },
                    });
                    val = Operand::Place(Place::local(widened));
                }
                let dst = self.new_temp(TyId::STRING);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::StdIntrinsic {
                        kind: StdIntrinsic::FmtUint,
                        args: vec![val],
                    },
                });
                Operand::Place(Place::local(dst))
            }
            QuoteSpliceConv::Float => {
                let src_ty = self.expr_ty(expr);
                let src_p = self.types.peel_newtype(src_ty);
                let mut val = self.lower_expr(expr);
                if src_p == TyId::F32 {
                    let widened = self.new_temp(TyId::F64);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(widened),
                        rvalue: Rvalue::Cast {
                            operand: val,
                            src_ty,
                            dst_ty: TyId::F64,
                        },
                    });
                    val = Operand::Place(Place::local(widened));
                }
                let dst = self.new_temp(TyId::STRING);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::MacroIntrinsic {
                        kind: MacroIntrinsic::QuoteFmtFloat,
                        args: vec![val],
                    },
                });
                Operand::Place(Place::local(dst))
            }
        }
    }

    fn lower_field_index_callee(
        &mut self,
        call_id: ExprId,
        receiver: ExprId,
        fic: &mink_sema::FieldIndexCallInfo,
    ) -> Option<(Operand, Vec<TyId>, TyId)> {
        let call_span = self.ast.expr_span(call_id);
        let field_ty = self.sub_ty(fic.field_ty, call_span);
        let elem_ty = self.sub_ty(fic.elem_ty, call_span);
        self.types
            .ensure_newtype_peels_deep(field_ty, &self.typed.newtypes, &self.typed.impls);
        self.types
            .ensure_newtype_peels_deep(elem_ty, &self.typed.newtypes, &self.typed.impls);

        let mut field_place = self.lower_place_or_temp(receiver);
        for _ in 0..fic.field.auto_deref_count {
            field_place.projections.push(Projection::Deref);
        }
        field_place
            .projections
            .push(Projection::Field(fic.field.field_idx));

        let idx_op = self.lower_value_index_expr(&fic.index_expr, call_span)?;

        let callee_tmp = self.new_temp(elem_ty);
        match *self.types.underlying_kind(field_ty) {
            TyKind::Slice(_) | TyKind::Array(_, _) => {
                let idx_tmp = self.new_temp(TyId::INT);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(idx_tmp),
                    rvalue: Rvalue::Use(idx_op),
                });
                field_place.projections.push(Projection::Index(idx_tmp));
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(callee_tmp),
                    rvalue: Rvalue::Use(Operand::Place(field_place)),
                });
            }
            _ => return None,
        }

        let (param_tys, ret_ty) = match self.types.underlying_kind(elem_ty).clone() {
            TyKind::Func { params, ret, .. } => (params, ret),
            _ => return None,
        };
        Some((Operand::Place(Place::local(callee_tmp)), param_tys, ret_ty))
    }

    fn operand_to_place(&mut self, op: Operand, ty: TyId) -> Place {
        match op {
            Operand::Place(place) => place,
            other => {
                let tmp = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(tmp),
                    rvalue: Rvalue::Use(other),
                });
                Place::local(tmp)
            }
        }
    }

    fn lower_value_index_expr(
        &mut self,
        expr: &mink_sema::ValueIndexExpr,
        span: Span,
    ) -> Option<Operand> {
        match expr {
            mink_sema::ValueIndexExpr::Error => None,
            mink_sema::ValueIndexExpr::Const { value, ty, .. } => {
                let ty = self.sub_ty(*ty, span);
                self.types
                    .ensure_newtype_peels_deep(ty, &self.typed.newtypes, &self.typed.impls);
                Some(match value {
                    ConstValue::Int(v) => Operand::ConstInt(*v, ty),
                    ConstValue::Uint(v) => Operand::ConstInt(*v as i64, ty),
                    ConstValue::Float(bits) => Operand::ConstFloat(*bits, ty),
                    ConstValue::Bool(b) => Operand::ConstBool(*b),
                    ConstValue::Str(s) => {
                        let dst = self.new_temp(ty);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(dst),
                            rvalue: Rvalue::StrLit(s.clone()),
                        });
                        Operand::Place(Place::local(dst))
                    }
                })
            }
            mink_sema::ValueIndexExpr::Var { res, ty } => {
                let ty = self.sub_ty(*ty, span);
                self.types
                    .ensure_newtype_peels_deep(ty, &self.typed.newtypes, &self.typed.impls);
                let place = match *res {
                    Resolution::Local(lid) => Place::local(lid),
                    Resolution::Global(gid) => Place::global(self.resolve_global(gid)),
                    Resolution::Capture {
                        cap_ptr_local,
                        capture_idx,
                    } => self.capture_place(cap_ptr_local, capture_idx),
                    _ => return None,
                };
                let base_ty = match place.base {
                    PlaceBase::Local(lid) => self.locals[lid.index()].ty,
                    PlaceBase::Global(gid) => self.plan.globals[gid.index()].ty,
                };
                self.types.ensure_newtype_peels_deep(
                    base_ty,
                    &self.typed.newtypes,
                    &self.typed.impls,
                );
                Some(Operand::Place(place))
            }
            mink_sema::ValueIndexExpr::Field {
                base,
                base_ty,
                field,
                field_ty,
            } => {
                let base_op = self.lower_value_index_expr(base, span)?;
                let sub_base_ty = self.sub_ty(*base_ty, span);
                let sub_field_ty = self.sub_ty(*field_ty, span);
                self.types.ensure_newtype_peels_deep(
                    sub_base_ty,
                    &self.typed.newtypes,
                    &self.typed.impls,
                );
                self.types.ensure_newtype_peels_deep(
                    sub_field_ty,
                    &self.typed.newtypes,
                    &self.typed.impls,
                );
                let mut place = self.operand_to_place(base_op, sub_base_ty);
                for _ in 0..field.auto_deref_count {
                    place.projections.push(Projection::Deref);
                }
                place.projections.push(Projection::Field(field.field_idx));
                Some(Operand::Place(place))
            }
            mink_sema::ValueIndexExpr::Deref {
                operand,
                operand_ty,
                pointee_ty,
            } => {
                let inner_op = self.lower_value_index_expr(operand, span)?;
                let sub_op_ty = self.sub_ty(*operand_ty, span);
                let sub_pt_ty = self.sub_ty(*pointee_ty, span);
                self.types.ensure_newtype_peels_deep(
                    sub_op_ty,
                    &self.typed.newtypes,
                    &self.typed.impls,
                );
                self.types.ensure_newtype_peels_deep(
                    sub_pt_ty,
                    &self.typed.newtypes,
                    &self.typed.impls,
                );
                let mut place = self.operand_to_place(inner_op, sub_op_ty);
                place.projections.push(Projection::Deref);
                Some(Operand::Place(place))
            }
            mink_sema::ValueIndexExpr::Index {
                base,
                base_ty,
                index,
                index_ty,
                kind,
            } => {
                let base_op = self.lower_value_index_expr(base, span)?;
                let sub_base_ty = self.sub_ty(*base_ty, span);
                self.types.ensure_newtype_peels_deep(
                    sub_base_ty,
                    &self.typed.newtypes,
                    &self.typed.impls,
                );
                let idx_op = self.lower_value_index_expr(index, span)?;
                let sub_idx_ty = self.sub_ty(*index_ty, span);
                self.types.ensure_newtype_peels_deep(
                    sub_idx_ty,
                    &self.typed.newtypes,
                    &self.typed.impls,
                );
                match *kind {
                    mink_sema::ValueIndexOpKind::SliceOrArray { elem_ty } => {
                        let sub_elem_ty = self.sub_ty(elem_ty, span);
                        self.types.ensure_newtype_peels_deep(
                            sub_elem_ty,
                            &self.typed.newtypes,
                            &self.typed.impls,
                        );
                        let idx_tmp = self.new_temp(TyId::INT);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(idx_tmp),
                            rvalue: Rvalue::Use(idx_op),
                        });
                        let mut place = self.operand_to_place(base_op, sub_base_ty);
                        place.projections.push(Projection::Index(idx_tmp));
                        Some(Operand::Place(place))
                    }
                    mink_sema::ValueIndexOpKind::String => {
                        let dst = self.new_temp(TyId::U8);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(dst),
                            rvalue: Rvalue::StrIndex {
                                base: base_op,
                                index: idx_op,
                            },
                        });
                        Some(Operand::Place(Place::local(dst)))
                    }
                    mink_sema::ValueIndexOpKind::Map { key_ty, val_ty } => {
                        let sub_k = self.sub_ty(key_ty, span);
                        let sub_v = self.sub_ty(val_ty, span);
                        self.types.ensure_newtype_peels_deep(
                            sub_k,
                            &self.typed.newtypes,
                            &self.typed.impls,
                        );
                        self.types.ensure_newtype_peels_deep(
                            sub_v,
                            &self.typed.newtypes,
                            &self.typed.impls,
                        );
                        let opt_ty = self.types.option_ty(sub_v);
                        self.validate_ty(opt_ty, span);
                        let dst = self.new_temp(opt_ty);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(dst),
                            rvalue: Rvalue::MapGet {
                                map: base_op,
                                key: idx_op,
                                key_ty: sub_k,
                                val_ty: sub_v,
                            },
                        });
                        Some(Operand::Place(Place::local(dst)))
                    }
                }
            }
        }
    }

    fn lower_index_inst_operand(
        &mut self,
        idx_inst: &mink_sema::IndexInstInfo,
        span: Span,
    ) -> Option<Operand> {
        self.lower_value_index_expr(&idx_inst.index_expr, span)
    }

    fn lower_global_indexed_callee(
        &mut self,
        orig_gid: GlobalId,
        idx_inst: &mink_sema::IndexInstInfo,
        call_span: Span,
    ) -> Option<(Operand, Vec<TyId>, TyId)> {
        let mono_gid = self.resolve_global(orig_gid);
        let global_ty = self.plan.globals[mono_gid.index()].ty;
        self.types
            .ensure_newtype_peels_deep(global_ty, &self.typed.newtypes, &self.typed.impls);
        let elem_ty = match *self.types.underlying_kind(global_ty) {
            TyKind::Slice(e) | TyKind::Array(e, _) => e,
            _ => return None,
        };
        self.types
            .ensure_newtype_peels_deep(elem_ty, &self.typed.newtypes, &self.typed.impls);
        let idx_op = self.lower_index_inst_operand(idx_inst, call_span)?;
        let idx_tmp = self.new_temp(TyId::INT);
        self.push_stmt(MirStmt::Assign {
            dst: Place::local(idx_tmp),
            rvalue: Rvalue::Use(idx_op),
        });
        let mut place = Place::global(mono_gid);
        place.projections.push(Projection::Index(idx_tmp));
        let callee_tmp = self.new_temp(elem_ty);
        self.push_stmt(MirStmt::Assign {
            dst: Place::local(callee_tmp),
            rvalue: Rvalue::Use(Operand::Place(place)),
        });
        let (param_tys, ret_ty) = match self.types.underlying_kind(elem_ty).clone() {
            TyKind::Func { params, ret, .. } => (params, ret),
            _ => return None,
        };
        Some((Operand::Place(Place::local(callee_tmp)), param_tys, ret_ty))
    }

    fn lower_field_index_call(
        &mut self,
        call_id: ExprId,
        receiver: ExprId,
        fic: mink_sema::FieldIndexCallInfo,
        raw_args: &[ExprId],
    ) -> Operand {
        let call_span = self.ast.expr_span(call_id);
        let Some((callee_op, param_tys, ret_ty)) =
            self.lower_field_index_callee(call_id, receiver, &fic)
        else {
            return Operand::ConstInt(0, TyId::ERROR);
        };
        let (arg_ops, _) = self.lower_call_args(call_id, raw_args, call_span);
        self.emit_call_indirect(callee_op, arg_ops, param_tys, ret_ty)
    }

    fn lower_array_eq(
        &mut self,
        lhs_op: Operand,
        rhs_op: Operand,
        arr_ty: TyId,
        invert: bool,
    ) -> Operand {
        self.types
            .ensure_newtype_peels_deep(arr_ty, &self.typed.newtypes, &self.typed.impls);
        let (elem_ty, len) = match *self.types.underlying_kind(arr_ty) {
            TyKind::Array(e, n) => (e, n),
            _ => return Operand::ConstBool(!invert),
        };
        self.types
            .ensure_newtype_peels_deep(elem_ty, &self.typed.newtypes, &self.typed.impls);
        if len == 0 {
            return Operand::ConstBool(!invert);
        }

        let lhs_tmp = self.new_temp(arr_ty);
        self.push_stmt(MirStmt::Assign {
            dst: Place::local(lhs_tmp),
            rvalue: Rvalue::Use(lhs_op),
        });
        let rhs_tmp = self.new_temp(arr_ty);
        self.push_stmt(MirStmt::Assign {
            dst: Place::local(rhs_tmp),
            rvalue: Rvalue::Use(rhs_op),
        });

        let res_tmp = self.new_temp(TyId::BOOL);
        self.push_stmt(MirStmt::Assign {
            dst: Place::local(res_tmp),
            rvalue: Rvalue::Use(Operand::ConstBool(!invert)),
        });
        let idx_tmp = self.new_temp(TyId::INT);
        self.push_stmt(MirStmt::Assign {
            dst: Place::local(idx_tmp),
            rvalue: Rvalue::Use(Operand::ConstInt(0, TyId::INT)),
        });

        let head_bb = self.new_block();
        let body_bb = self.new_block();
        let mismatch_bb = self.new_block();
        let step_bb = self.new_block();
        let exit_bb = self.new_block();

        self.terminate(Terminator::Goto(head_bb));

        self.current = head_bb;
        let cond_tmp = self.new_temp(TyId::BOOL);
        self.push_stmt(MirStmt::Assign {
            dst: Place::local(cond_tmp),
            rvalue: Rvalue::Binary {
                op: BinaryOp::Lt,
                lhs: Operand::Place(Place::local(idx_tmp)),
                rhs: Operand::ConstInt(len as i64, TyId::INT),
            },
        });
        self.terminate(Terminator::Branch {
            cond: Operand::Place(Place::local(cond_tmp)),
            then_bb: body_bb,
            else_bb: exit_bb,
        });

        self.current = body_bb;
        let mut lp = Place::local(lhs_tmp);
        lp.projections.push(Projection::Index(idx_tmp));
        let mut rp = Place::local(rhs_tmp);
        rp.projections.push(Projection::Index(idx_tmp));
        let elem_eq = if self.types.peel_newtype(elem_ty) == TyId::STRING {
            let eq_tmp = self.new_temp(TyId::BOOL);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(eq_tmp),
                rvalue: Rvalue::StrEq {
                    lhs: Operand::Place(lp),
                    rhs: Operand::Place(rp),
                    invert: false,
                },
            });
            Operand::Place(Place::local(eq_tmp))
        } else if matches!(self.types.underlying_kind(elem_ty), TyKind::Array(_, _)) {
            self.lower_array_eq(Operand::Place(lp), Operand::Place(rp), elem_ty, false)
        } else {
            let eq_tmp = self.new_temp(TyId::BOOL);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(eq_tmp),
                rvalue: Rvalue::Binary {
                    op: BinaryOp::Eq,
                    lhs: Operand::Place(lp),
                    rhs: Operand::Place(rp),
                },
            });
            Operand::Place(Place::local(eq_tmp))
        };
        self.terminate(Terminator::Branch {
            cond: elem_eq,
            then_bb: step_bb,
            else_bb: mismatch_bb,
        });

        self.current = mismatch_bb;
        self.push_stmt(MirStmt::Assign {
            dst: Place::local(res_tmp),
            rvalue: Rvalue::Use(Operand::ConstBool(invert)),
        });
        self.terminate(Terminator::Goto(exit_bb));

        self.current = step_bb;
        let next_idx = self.new_temp(TyId::INT);
        self.push_stmt(MirStmt::Assign {
            dst: Place::local(next_idx),
            rvalue: Rvalue::Binary {
                op: BinaryOp::Add,
                lhs: Operand::Place(Place::local(idx_tmp)),
                rhs: Operand::ConstInt(1, TyId::INT),
            },
        });
        self.push_stmt(MirStmt::Assign {
            dst: Place::local(idx_tmp),
            rvalue: Rvalue::Use(Operand::Place(Place::local(next_idx))),
        });
        self.terminate(Terminator::Goto(head_bb));

        self.current = exit_bb;
        Operand::Place(Place::local(res_tmp))
    }

    fn lower_go_stmt(&mut self, expr: ExprId) {
        let go_span = self.ast.expr_span(expr);
        self.with_span(go_span, |this| this.lower_go_stmt_inner(expr, go_span));
    }

    fn lower_go_stmt_inner(&mut self, expr: ExprId, go_span: Span) {
        match self.ast.expr_kind(expr) {
            ExprKind::Call { callee, args } => {
                let arg_ids: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                if let Some(&ext_id) = self.plan.extern_call_targets.get(&(self.mono_id, expr)) {
                    let wrap_id = self.extern_wrapper_ids[ext_id.index()]
                        .expect("extern wrapper missing for go statement");
                    let (arg_ops, _) = self.lower_call_args(expr, &arg_ids, go_span);
                    let arg_tys = self.plan.extern_funcs[ext_id.index()].params.clone();
                    self.push_stmt(MirStmt::GoSpawn {
                        target: GoTarget::Direct(wrap_id),
                        args: arg_ops,
                        arg_tys,
                    });
                } else if let Some(&callee_mono) = self.plan.call_targets.get(&(self.mono_id, expr))
                {
                    let (arg_ops, arg_tys) = self.lower_call_args(expr, &arg_ids, go_span);
                    self.push_stmt(MirStmt::GoSpawn {
                        target: GoTarget::Direct(callee_mono),
                        args: arg_ops,
                        arg_tys,
                    });
                } else {
                    let callee_ty = self.expr_ty(callee);
                    if let TyKind::Func { params, ret, .. } =
                        self.types.underlying_kind(callee_ty).clone()
                    {
                        let mut callee_op = self.lower_expr(callee);
                        if !arg_ids.is_empty() {
                            if self.typed.expr_variadic_calls[expr.index()].is_some() {
                                callee_op = self.snapshot_if_place(callee_op, callee_ty);
                            } else if arg_ids.iter().any(|&a| self.expr_may_mutate(a)) {
                                callee_op = self.snapshot_if_aliased_place(callee_op, callee_ty);
                            }
                        }
                        let (arg_ops, _) = self.lower_call_args(expr, &arg_ids, go_span);
                        self.push_stmt(MirStmt::GoSpawn {
                            target: GoTarget::Indirect {
                                callee: callee_op,
                                ret_ty: ret,
                            },
                            args: arg_ops,
                            arg_tys: params,
                        });
                    }
                }
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                if let Some(fic) = self.typed.expr_field_index_calls[expr.index()].clone() {
                    let arg_ids: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                    let Some((callee_op, param_tys, ret_ty)) =
                        self.lower_field_index_callee(expr, receiver, &fic)
                    else {
                        return;
                    };
                    let (arg_ops, _) = self.lower_call_args(expr, &arg_ids, go_span);
                    self.push_stmt(MirStmt::GoSpawn {
                        target: GoTarget::Indirect {
                            callee: callee_op,
                            ret_ty,
                        },
                        args: arg_ops,
                        arg_tys: param_tys,
                    });
                    return;
                }
                if let Some(Resolution::Global(orig_gid)) =
                    self.typed.expr_resolutions[expr.index()]
                {
                    let arg_ids: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                    if let Some(idx_inst) = self.typed.expr_index_insts[expr.index()].clone() {
                        if let Some((callee_op, params, ret)) =
                            self.lower_global_indexed_callee(orig_gid, &idx_inst, go_span)
                        {
                            let (arg_ops, _) = self.lower_call_args(expr, &arg_ids, go_span);
                            self.push_stmt(MirStmt::GoSpawn {
                                target: GoTarget::Indirect {
                                    callee: callee_op,
                                    ret_ty: ret,
                                },
                                args: arg_ops,
                                arg_tys: params,
                            });
                        }
                        return;
                    }
                    let mono_gid = self.resolve_global(orig_gid);
                    let callee_ty = self.plan.globals[mono_gid.index()].ty;
                    if let TyKind::Func { params, ret, .. } =
                        self.types.underlying_kind(callee_ty).clone()
                    {
                        let mut callee_op = Operand::Place(Place::global(mono_gid));
                        if !arg_ids.is_empty() {
                            callee_op = self.snapshot_if_place(callee_op, callee_ty);
                        }
                        let (arg_ops, _) = self.lower_call_args(expr, &arg_ids, go_span);
                        self.push_stmt(MirStmt::GoSpawn {
                            target: GoTarget::Indirect {
                                callee: callee_op,
                                ret_ty: ret,
                            },
                            args: arg_ops,
                            arg_tys: params,
                        });
                    }
                    return;
                }
                let Some(info) = self.typed.expr_method_calls[expr.index()] else {
                    return;
                };
                let arg_ids: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                let snapshot_recv =
                    self.typed.expr_variadic_calls[expr.index()].is_some() && !arg_ids.is_empty();
                let snapshot_aliased_recv =
                    !arg_ids.is_empty() && arg_ids.iter().any(|&a| self.expr_may_mutate(a));
                match info.dispatch {
                    MethodDispatch::Direct(_) | MethodDispatch::InterfaceBound { .. } => {
                        if let Some(&ext_id) =
                            self.plan.extern_call_targets.get(&(self.mono_id, expr))
                        {
                            let wrap_id = self.extern_wrapper_ids[ext_id.index()]
                                .expect("extern wrapper missing for qualified go statement");
                            let (call_ops, _) = self.lower_call_args(expr, &arg_ids, go_span);
                            let arg_tys = self.plan.extern_funcs[ext_id.index()].params.clone();
                            self.push_stmt(MirStmt::GoSpawn {
                                target: GoTarget::Direct(wrap_id),
                                args: call_ops,
                                arg_tys,
                            });
                            return;
                        }
                        let callee = self.plan.call_targets[&(self.mono_id, expr)];
                        let mut arg_ops = Vec::new();
                        let mut arg_tys = Vec::new();
                        let recv_ty = {
                            let spec = &self.plan.functions[callee.index()];
                            let sig = &self.typed.functions[spec.orig_func.index()];
                            if let Some(raw_t) = sig.receiver_ty(self.types) {
                                self.sub_ty_with_args(
                                    raw_t,
                                    &spec.type_args,
                                    self.ast.expr_span(receiver),
                                )
                            } else {
                                self.expr_ty(receiver)
                            }
                        };
                        let before = arg_ops.len();
                        self.push_method_receiver(
                            receiver,
                            callee,
                            info.receiver_mode,
                            snapshot_recv,
                            snapshot_aliased_recv,
                            &mut arg_ops,
                        );
                        if arg_ops.len() > before {
                            arg_tys.push(recv_ty);
                        }
                        let (call_ops, call_tys) = self.lower_call_args(expr, &arg_ids, go_span);
                        arg_ops.extend(call_ops);
                        arg_tys.extend(call_tys);
                        self.push_stmt(MirStmt::GoSpawn {
                            target: GoTarget::Direct(callee),
                            args: arg_ops,
                            arg_tys,
                        });
                    }
                    MethodDispatch::Dynamic {
                        interface,
                        method_idx,
                        upcast_from,
                        super_slot,
                    } => {
                        let iface_ty = self.types.interface_ty(interface);
                        let im =
                            &self.typed.interfaces[interface.index()].methods[method_idx as usize];
                        let im_param_tys: Vec<TyId> =
                            im.params.iter().map(|&(_, pty, _)| pty).collect();
                        let im_ret_ty = im.return_ty;
                        self.validate_ty(iface_ty, go_span);
                        for pty in im_param_tys {
                            self.validate_ty(pty, go_span);
                        }
                        self.validate_ty(im_ret_ty, go_span);
                        let mut recv_op = self.lower_dynamic_receiver_upcast(
                            receiver,
                            info.receiver_mode,
                            upcast_from,
                            interface,
                            super_slot,
                            go_span,
                        );
                        if upcast_from.is_none() && (snapshot_recv || snapshot_aliased_recv) {
                            if snapshot_recv {
                                recv_op = self.snapshot_if_place(recv_op, iface_ty);
                            } else {
                                recv_op = self.snapshot_if_aliased_place(recv_op, iface_ty);
                            }
                        }
                        let (arg_ops, arg_tys) = self.lower_call_args(expr, &arg_ids, go_span);
                        self.push_stmt(MirStmt::GoSpawn {
                            target: GoTarget::Dynamic {
                                receiver: recv_op,
                                interface,
                                method_idx,
                            },
                            args: arg_ops,
                            arg_tys,
                        });
                    }
                }
            }
            _ => {}
        }
    }

    fn emit_call(&mut self, callee: MonoFuncId, args: Vec<Operand>, ret_ty: TyId) -> Operand {
        let dst = if self.types.peel_newtype(ret_ty) == TyId::UNIT {
            None
        } else {
            Some(self.new_temp(ret_ty))
        };
        let next = self.new_block();
        self.terminate(Terminator::Call {
            callee,
            args,
            dst,
            next,
        });
        self.current = next;
        match dst {
            Some(lid) => Operand::Place(Place::local(lid)),
            None => Operand::ConstInt(0, TyId::UNIT),
        }
    }

    fn emit_call_extern(
        &mut self,
        callee: ExternFuncId,
        args: Vec<Operand>,
        ret_ty: TyId,
    ) -> Operand {
        let dst = if self.types.peel_newtype(ret_ty) == TyId::UNIT {
            None
        } else {
            Some(self.new_temp(ret_ty))
        };
        let next = self.new_block();
        self.terminate(Terminator::CallExtern {
            callee,
            args,
            dst,
            next,
        });
        self.current = next;
        match dst {
            Some(lid) => Operand::Place(Place::local(lid)),
            None => Operand::ConstInt(0, TyId::UNIT),
        }
    }

    fn emit_call_indirect(
        &mut self,
        callee: Operand,
        args: Vec<Operand>,
        param_tys: Vec<TyId>,
        ret_ty: TyId,
    ) -> Operand {
        let dst = if self.types.peel_newtype(ret_ty) == TyId::UNIT {
            None
        } else {
            Some(self.new_temp(ret_ty))
        };
        let next = self.new_block();
        self.terminate(Terminator::CallIndirect {
            callee,
            args,
            param_tys,
            ret_ty,
            dst,
            next,
        });
        self.current = next;
        match dst {
            Some(lid) => Operand::Place(Place::local(lid)),
            None => Operand::ConstInt(0, TyId::UNIT),
        }
    }

    fn fmt_arg_may_mutate(&self, expr: ExprId, conv: &FmtArgConv) -> bool {
        self.expr_may_mutate(expr)
            || matches!(
                conv,
                FmtArgConv::StringerDirect { .. }
                    | FmtArgConv::StringerBound { .. }
                    | FmtArgConv::StringerDynamic { .. }
            )
    }

    fn lower_fmt_call(
        &mut self,
        call_id: ExprId,
        info: FmtCallInfo,
        arg_ids: &[ExprId],
    ) -> Operand {
        match info.kind {
            FmtCallKind::Print | FmtCallKind::Println => {
                let mut joined: Option<Operand> = None;
                let add_space = info.kind == FmtCallKind::Println;
                for (arg_idx, (&arg_expr, conv)) in
                    arg_ids.iter().zip(info.arg_convs.iter()).enumerate()
                {
                    let mut piece = self.lower_fmt_arg_to_string(call_id, arg_idx, arg_expr, conv);
                    if arg_idx + 1 < arg_ids.len()
                        && arg_ids[arg_idx + 1..]
                            .iter()
                            .zip(&info.arg_convs[arg_idx + 1..])
                            .any(|(&later, c)| self.fmt_arg_may_mutate(later, c))
                    {
                        piece = self.snapshot_if_aliased_place(piece, TyId::STRING);
                    }
                    joined = match joined {
                        None => Some(piece),
                        Some(prev) => {
                            let lhs = if add_space {
                                let sp = self.new_temp(TyId::STRING);
                                self.push_stmt(MirStmt::Assign {
                                    dst: Place::local(sp),
                                    rvalue: Rvalue::StrLit(" ".to_string()),
                                });
                                let with_sp = self.new_temp(TyId::STRING);
                                self.push_stmt(MirStmt::Assign {
                                    dst: Place::local(with_sp),
                                    rvalue: Rvalue::StrConcat {
                                        lhs: prev,
                                        rhs: Operand::Place(Place::local(sp)),
                                    },
                                });
                                Operand::Place(Place::local(with_sp))
                            } else {
                                prev
                            };
                            let cat = self.new_temp(TyId::STRING);
                            self.push_stmt(MirStmt::Assign {
                                dst: Place::local(cat),
                                rvalue: Rvalue::StrConcat { lhs, rhs: piece },
                            });
                            Some(Operand::Place(Place::local(cat)))
                        }
                    };
                }
                let final_str = joined.unwrap_or_else(|| {
                    let empty = self.new_temp(TyId::STRING);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(empty),
                        rvalue: Rvalue::StrLit(String::new()),
                    });
                    Operand::Place(Place::local(empty))
                });
                let kind = if info.kind == FmtCallKind::Print {
                    StdIntrinsic::FmtPrint
                } else {
                    StdIntrinsic::FmtPrintln
                };
                self.push_stmt(MirStmt::StdIntrinsicVoid {
                    kind,
                    args: vec![final_str],
                });
                Operand::ConstInt(0, TyId::UNIT)
            }
            FmtCallKind::Sprintf => {
                let mut fmt_op = self.lower_expr(arg_ids[0]);
                if arg_ids[1..]
                    .iter()
                    .zip(&info.arg_convs)
                    .any(|(&a, c)| self.fmt_arg_may_mutate(a, c))
                {
                    fmt_op = self.snapshot_if_aliased_place(fmt_op, TyId::STRING);
                }
                let str_slice_ty = self.types.slice_ty(TyId::STRING);
                let mut slice_lid = self.new_temp(str_slice_ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(slice_lid),
                    rvalue: Rvalue::SliceAlloc {
                        elem_ty: TyId::STRING,
                        cap: Operand::ConstInt(info.arg_convs.len() as i64, TyId::INT),
                    },
                });
                for (arg_idx, (&arg_expr, conv)) in
                    arg_ids[1..].iter().zip(info.arg_convs.iter()).enumerate()
                {
                    let piece = self.lower_fmt_arg_to_string(call_id, arg_idx, arg_expr, conv);
                    let next_lid = self.new_temp(str_slice_ty);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(next_lid),
                        rvalue: Rvalue::SliceAppend {
                            slice: Operand::Place(Place::local(slice_lid)),
                            elem: piece,
                            elem_ty: TyId::STRING,
                        },
                    });
                    slice_lid = next_lid;
                }
                let dst = self.new_temp(TyId::STRING);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::StdIntrinsic {
                        kind: StdIntrinsic::FmtSprintf,
                        args: vec![fmt_op, Operand::Place(Place::local(slice_lid))],
                    },
                });
                Operand::Place(Place::local(dst))
            }
        }
    }

    fn lower_fmt_arg_to_string(
        &mut self,
        call_id: ExprId,
        arg_idx: usize,
        arg_expr: ExprId,
        conv: &FmtArgConv,
    ) -> Operand {
        let arg_span = self.ast.expr_span(arg_expr);
        self.with_span(arg_span, |this| {
            this.lower_fmt_arg_to_string_inner(call_id, arg_idx, arg_expr, conv)
        })
    }

    fn lower_fmt_arg_to_string_inner(
        &mut self,
        call_id: ExprId,
        arg_idx: usize,
        arg_expr: ExprId,
        conv: &FmtArgConv,
    ) -> Operand {
        match conv {
            FmtArgConv::String => self.lower_expr(arg_expr),
            FmtArgConv::Bool => {
                let cond = self.lower_expr(arg_expr);
                let dst = self.new_temp(TyId::STRING);
                let then_bb = self.new_block();
                let else_bb = self.new_block();
                let join_bb = self.new_block();
                self.terminate(Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                });
                self.current = then_bb;
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::StrLit("true".to_string()),
                });
                self.terminate(Terminator::Goto(join_bb));
                self.current = else_bb;
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::StrLit("false".to_string()),
                });
                self.terminate(Terminator::Goto(join_bb));
                self.current = join_bb;
                Operand::Place(Place::local(dst))
            }
            FmtArgConv::SignedInt => {
                let src_ty = self.expr_ty(arg_expr);
                let src_p = self.types.peel_newtype(src_ty);
                let mut val = self.lower_expr(arg_expr);
                if src_p != TyId::INT && src_p != TyId::I64 {
                    let widened = self.new_temp(TyId::INT);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(widened),
                        rvalue: Rvalue::Cast {
                            operand: val,
                            src_ty,
                            dst_ty: TyId::INT,
                        },
                    });
                    val = Operand::Place(Place::local(widened));
                }
                let dst = self.new_temp(TyId::STRING);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::StdIntrinsic {
                        kind: StdIntrinsic::FmtInt,
                        args: vec![val],
                    },
                });
                Operand::Place(Place::local(dst))
            }
            FmtArgConv::UnsignedInt => {
                let src_ty = self.expr_ty(arg_expr);
                let src_p = self.types.peel_newtype(src_ty);
                let mut val = self.lower_expr(arg_expr);
                if src_p != TyId::UINT && src_p != TyId::U64 {
                    let widened = self.new_temp(TyId::UINT);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(widened),
                        rvalue: Rvalue::Cast {
                            operand: val,
                            src_ty,
                            dst_ty: TyId::UINT,
                        },
                    });
                    val = Operand::Place(Place::local(widened));
                }
                let dst = self.new_temp(TyId::STRING);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::StdIntrinsic {
                        kind: StdIntrinsic::FmtUint,
                        args: vec![val],
                    },
                });
                Operand::Place(Place::local(dst))
            }
            FmtArgConv::Float => {
                let src_ty = self.expr_ty(arg_expr);
                let src_p = self.types.peel_newtype(src_ty);
                let mut val = self.lower_expr(arg_expr);
                if src_p == TyId::F32 {
                    let widened = self.new_temp(TyId::F64);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(widened),
                        rvalue: Rvalue::Cast {
                            operand: val,
                            src_ty,
                            dst_ty: TyId::F64,
                        },
                    });
                    val = Operand::Place(Place::local(widened));
                }
                let dst = self.new_temp(TyId::STRING);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::StdIntrinsic {
                        kind: StdIntrinsic::FmtFloat,
                        args: vec![val],
                    },
                });
                Operand::Place(Place::local(dst))
            }
            FmtArgConv::StringerDirect { receiver_mode, .. }
            | FmtArgConv::StringerBound { receiver_mode, .. } => {
                let callee = self.plan.fmt_stringer_targets[&(self.mono_id, call_id, arg_idx)];
                let mut recv_ops = Vec::new();
                self.push_method_receiver(
                    arg_expr,
                    callee,
                    *receiver_mode,
                    false,
                    false,
                    &mut recv_ops,
                );
                self.emit_call(callee, recv_ops, TyId::STRING)
            }
            FmtArgConv::StringerDynamic {
                src_interface,
                interface,
                super_slot,
                receiver_mode,
            } => {
                let span = self.ast.expr_span(arg_expr);
                let upcast_from = (*src_interface != *interface).then_some(*src_interface);
                let recv_op = self.lower_dynamic_receiver_upcast(
                    arg_expr,
                    *receiver_mode,
                    upcast_from,
                    *interface,
                    *super_slot,
                    span,
                );
                let dst = self.new_temp(TyId::STRING);
                let next = self.new_block();
                self.terminate(Terminator::VtableCall {
                    receiver: recv_op,
                    interface: *interface,
                    method_idx: 0,
                    args: Vec::new(),
                    dst: Some(dst),
                    next,
                });
                self.current = next;
                Operand::Place(Place::local(dst))
            }
        }
    }

    fn lower_conversion_builtin(
        &mut self,
        builtin: BuiltinCall,
        arg_expr: ExprId,
        dst_ty: TyId,
    ) -> Operand {
        match builtin {
            BuiltinCall::IdentityCast(_) => self.lower_expr(arg_expr),
            BuiltinCall::StrToBytes => {
                let op = self.lower_expr(arg_expr);
                let dst = self.new_temp(dst_ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::StrToBytes(op),
                });
                Operand::Place(Place::local(dst))
            }
            BuiltinCall::StrToRunes => {
                let op = self.lower_expr(arg_expr);
                let dst = self.new_temp(dst_ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::StrToRunes(op),
                });
                Operand::Place(Place::local(dst))
            }
            BuiltinCall::BytesToStr => {
                let op = self.lower_expr(arg_expr);
                let dst = self.new_temp(dst_ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::BytesToStr(op),
                });
                Operand::Place(Place::local(dst))
            }
            BuiltinCall::RunesToStr => {
                let op = self.lower_expr(arg_expr);
                let dst = self.new_temp(dst_ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::RunesToStr(op),
                });
                Operand::Place(Place::local(dst))
            }
            BuiltinCall::RuneToStr => {
                let src_ty = self.expr_ty(arg_expr);
                let op = self.lower_expr(arg_expr);
                let dst = self.new_temp(dst_ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::StrFromRune { rune: op, src_ty },
                });
                Operand::Place(Place::local(dst))
            }
            _ => unreachable!("not a conversion builtin"),
        }
    }
}

/// Formats a [`MirPackage`] deterministically for debugging and snapshot testing.
pub fn format_package(pkg: &MirPackage) -> String {
    let mut out = String::new();
    for vt in &pkg.vtables {
        let method_names: Vec<&str> = vt
            .methods
            .iter()
            .map(|&m| pkg.functions[m.index()].name.as_str())
            .collect();
        if vt.super_vtables.is_empty() {
            let _ = writeln!(out, "vtable {} = [{}]", vt.name, method_names.join(", "));
        } else {
            let super_names: Vec<&str> = vt
                .super_vtables
                .iter()
                .map(|&sv| pkg.vtables[sv.index()].name.as_str())
                .collect();
            let _ = writeln!(
                out,
                "vtable {} = [{}] supers [{}]",
                vt.name,
                method_names.join(", "),
                super_names.join(", ")
            );
        }
    }
    if !pkg.vtables.is_empty()
        && (!pkg.globals.is_empty() || !pkg.extern_funcs.is_empty() || !pkg.functions.is_empty())
    {
        out.push('\n');
    }
    for g in &pkg.globals {
        if g.layout.ext_ptr_bitmap.is_empty() {
            let _ = writeln!(
                out,
                "global @{} ({}): {} [size={}, align={}, ptr_bits={:#x}]",
                g.id.0,
                g.link_name,
                pkg.format_ty(g.ty),
                g.layout.size,
                g.layout.align,
                g.layout.ptr_bitmap,
            );
        } else {
            let _ = writeln!(
                out,
                "global @{} ({}): {} [size={}, align={}, ptr_bits={:#x}, ext_words={}]",
                g.id.0,
                g.link_name,
                pkg.format_ty(g.ty),
                g.layout.size,
                g.layout.align,
                g.layout.ptr_bitmap,
                g.layout.ext_ptr_bitmap.len(),
            );
        }
    }
    if !pkg.globals.is_empty() && (!pkg.extern_funcs.is_empty() || !pkg.functions.is_empty()) {
        out.push('\n');
    }
    for ef in &pkg.extern_funcs {
        let params: Vec<String> = ef.params.iter().map(|&t| pkg.format_ty(t)).collect();
        if ef.link_libs.is_empty() {
            let _ = writeln!(
                out,
                "extern \"C\" fn {}({}) -> {}",
                ef.c_link_name,
                params.join(", "),
                pkg.format_ty(ef.ret)
            );
        } else {
            let _ = writeln!(
                out,
                "extern \"C\" fn {}({}) -> {} [link={}]",
                ef.c_link_name,
                params.join(", "),
                pkg.format_ty(ef.ret),
                ef.link_libs.join(",")
            );
        }
    }
    if !pkg.extern_funcs.is_empty() && !pkg.functions.is_empty() {
        out.push('\n');
    }

    for (i, func) in pkg.functions.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        let _ = write!(out, "fn {}(", func.name);
        for (p_idx, &pid) in func.params.iter().enumerate() {
            if p_idx > 0 {
                out.push_str(", ");
            }
            let local = &func.locals[pid.index()];
            let _ = write!(
                out,
                "%{} ({}): {}",
                local.id.0,
                local.name,
                pkg.format_ty(local.ty)
            );
        }
        let _ = writeln!(out, ") -> {} {{", pkg.format_ty(func.return_ty));

        for (bb_idx, bb) in func.blocks.iter().enumerate() {
            let _ = writeln!(out, "  bb{bb_idx}:");
            for stmt in &bb.stmts {
                match stmt {
                    MirStmt::HeapAlloc { dst, layout } => {
                        let local = &func.locals[dst.index()];
                        if layout.ext_ptr_bitmap.is_empty() {
                            let _ = writeln!(
                                out,
                                "    %{} ({}) = heap_alloc(size={}, align={}, ptr_bits={:#x})",
                                local.id.0,
                                local.name,
                                layout.size,
                                layout.align,
                                layout.ptr_bitmap
                            );
                        } else {
                            let _ = writeln!(
                                out,
                                "    %{} ({}) = heap_alloc(size={}, align={}, ptr_bits={:#x}, ext_words={})",
                                local.id.0,
                                local.name,
                                layout.size,
                                layout.align,
                                layout.ptr_bitmap,
                                layout.ext_ptr_bitmap.len()
                            );
                        }
                    }
                    MirStmt::Assign { dst, rvalue } => {
                        out.push_str("    ");
                        fmt_place_dst(dst, func, pkg, &mut out);
                        out.push_str(" = ");
                        fmt_rvalue(rvalue, pkg, &mut out);
                        out.push('\n');
                    }
                    MirStmt::MapSet { map, key, val, .. } => {
                        out.push_str("    map_set(");
                        fmt_operand(map, pkg, &mut out);
                        out.push_str(", ");
                        fmt_operand(key, pkg, &mut out);
                        out.push_str(", ");
                        fmt_operand(val, pkg, &mut out);
                        out.push_str(")\n");
                    }
                    MirStmt::MapDelete { map, key, .. } => {
                        out.push_str("    map_delete(");
                        fmt_operand(map, pkg, &mut out);
                        out.push_str(", ");
                        fmt_operand(key, pkg, &mut out);
                        out.push_str(")\n");
                    }
                    MirStmt::MapSnapshot {
                        map,
                        keys_dst,
                        vals_dst,
                    } => {
                        out.push_str("    map_snapshot(");
                        fmt_operand(map, pkg, &mut out);
                        out.push_str(&format!(" -> %{}", keys_dst.index()));
                        if let Some(vd) = vals_dst {
                            out.push_str(&format!(", %{}", vd.index()));
                        }
                        out.push_str(")\n");
                    }
                    MirStmt::GoSpawn { target, args, .. } => {
                        out.push_str("    go ");
                        match target {
                            GoTarget::Direct(callee) => {
                                out.push_str(&pkg.functions[callee.index()].name);
                            }
                            GoTarget::Dynamic {
                                receiver,
                                method_idx,
                                ..
                            } => {
                                fmt_operand(receiver, pkg, &mut out);
                                let _ = write!(out, ".vtable[{method_idx}]");
                            }
                            GoTarget::Indirect { callee, .. } => {
                                fmt_operand(callee, pkg, &mut out);
                            }
                        }
                        out.push('(');
                        for (i, a) in args.iter().enumerate() {
                            if i > 0 {
                                out.push_str(", ");
                            }
                            fmt_operand(a, pkg, &mut out);
                        }
                        out.push_str(")\n");
                    }
                    MirStmt::ChanSend { chan, value, .. } => {
                        out.push_str("    chan_send(");
                        fmt_operand(chan, pkg, &mut out);
                        out.push_str(", ");
                        fmt_operand(value, pkg, &mut out);
                        out.push_str(")\n");
                    }
                    MirStmt::ChanClose { chan } => {
                        out.push_str("    chan_close(");
                        fmt_operand(chan, pkg, &mut out);
                        out.push_str(")\n");
                    }
                    MirStmt::GcCollect => {
                        out.push_str("    gc_collect()\n");
                    }
                    MirStmt::PanicLeave => {
                        out.push_str("    panic_leave()\n");
                    }
                    MirStmt::PanicRethrow => {
                        out.push_str("    panic_rethrow()\n");
                    }
                    MirStmt::MacroIntrinsicVoid { kind, args } => {
                        let _ = write!(out, "    {}(", kind.source_name());
                        for (i, a) in args.iter().enumerate() {
                            if i > 0 {
                                out.push_str(", ");
                            }
                            fmt_operand(a, pkg, &mut out);
                        }
                        out.push_str(")\n");
                    }
                    MirStmt::StdIntrinsicVoid { kind, args } => {
                        let _ = write!(out, "    {}(", kind.source_name());
                        for (i, a) in args.iter().enumerate() {
                            if i > 0 {
                                out.push_str(", ");
                            }
                            fmt_operand(a, pkg, &mut out);
                        }
                        out.push_str(")\n");
                    }
                    MirStmt::RegisterGlobal { global, owner_tag } => {
                        let g = &pkg.globals[global.index()];
                        let _ = write!(out, "    register_global(@{} ({}), ", g.id.0, g.link_name);
                        fmt_operand(owner_tag, pkg, &mut out);
                        out.push_str(")\n");
                    }
                }
            }
            out.push_str("    ");
            fmt_terminator(&bb.term, pkg, &mut out);
            out.push('\n');
        }
        out.push_str("}\n");
    }
    out
}

fn fmt_place_dst(place: &Place, func: &MirFunction, pkg: &MirPackage, out: &mut String) {
    if place.projections.is_empty() {
        match place.base {
            PlaceBase::Local(lid) => {
                let local = &func.locals[lid.index()];
                let _ = write!(out, "%{} ({})", local.id.0, local.name);
            }
            PlaceBase::Global(gid) => {
                let global = &pkg.globals[gid.index()];
                let _ = write!(out, "@{} ({})", global.id.0, global.link_name);
            }
        }
    } else {
        fmt_place(place, out);
    }
}

fn fmt_place(place: &Place, out: &mut String) {
    let mut s = match place.base {
        PlaceBase::Local(lid) => format!("%{}", lid.0),
        PlaceBase::Global(gid) => format!("@{}", gid.0),
    };
    for proj in &place.projections {
        match proj {
            Projection::Deref => s = format!("(*{s})"),
            Projection::Field(idx) => s = format!("{s}.{idx}"),
            Projection::VariantField {
                variant_idx,
                field_idx,
            } => s = format!("({s} as v{variant_idx}).{field_idx}"),
            Projection::Index(idx_local) => s = format!("{s}[%{}]", idx_local.0),
        }
    }
    out.push_str(&s);
}

fn fmt_operand(op: &Operand, pkg: &MirPackage, out: &mut String) {
    match op {
        Operand::Place(place) => fmt_place(place, out),
        Operand::ConstInt(v, ty) => {
            let _ = write!(out, "{v}_{}", pkg.format_ty(*ty));
        }
        Operand::ConstFloat(bits, ty) => {
            let v = f64::from_bits(*bits);
            let _ = write!(out, "{v}_{}", pkg.format_ty(*ty));
        }
        Operand::ConstBool(v) => {
            let _ = write!(out, "{v}");
        }
    }
}

fn fmt_rvalue(rv: &Rvalue, pkg: &MirPackage, out: &mut String) {
    match rv {
        Rvalue::Use(op) => fmt_operand(op, pkg, out),
        Rvalue::ZeroInit => out.push_str("zero_init()"),
        Rvalue::Unary { op, operand } => {
            let _ = write!(out, "{}(", op.as_str());
            fmt_operand(operand, pkg, out);
            out.push(')');
        }
        Rvalue::Binary { op, lhs, rhs } => {
            fmt_operand(lhs, pkg, out);
            let _ = write!(out, " {} ", op.as_str());
            fmt_operand(rhs, pkg, out);
        }
        Rvalue::Cast {
            operand, dst_ty, ..
        } => {
            let _ = write!(out, "cast<{}>(", pkg.format_ty(*dst_ty));
            fmt_operand(operand, pkg, out);
            out.push(')');
        }
        Rvalue::AddrOf(place) => {
            out.push('&');
            fmt_place(place, out);
        }
        Rvalue::Aggregate(ops) => {
            out.push('{');
            for (i, op) in ops.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                fmt_operand(op, pkg, out);
            }
            out.push('}');
        }
        Rvalue::ArrayRepeat { elem, len, .. } => {
            out.push('[');
            fmt_operand(elem, pkg, out);
            let _ = write!(out, "; {len}]");
        }
        Rvalue::EnumInit {
            variant_idx,
            fields,
        } => {
            let _ = write!(out, "enum(tag={variant_idx}");
            for op in fields {
                out.push_str(", ");
                fmt_operand(op, pkg, out);
            }
            out.push(')');
        }
        Rvalue::EnumTag(op) => {
            out.push_str("tag(");
            fmt_operand(op, pkg, out);
            out.push(')');
        }
        Rvalue::MakeInterface {
            vtable,
            value,
            via_ptr,
            ..
        } => {
            let kind = if *via_ptr {
                "make_interface_ptr"
            } else {
                "make_interface"
            };
            let _ = write!(out, "{kind}({}, ", pkg.vtables[vtable.index()].name);
            fmt_operand(value, pkg, out);
            out.push(')');
        }
        Rvalue::UpcastInterface {
            src, super_slot, ..
        } => {
            out.push_str("upcast_interface(");
            fmt_operand(src, pkg, out);
            let _ = write!(out, ", slot={super_slot})");
        }
        Rvalue::MakeClosure { func, captures } => {
            let _ = write!(out, "make_closure({}", pkg.functions[func.index()].name);
            for cap in captures {
                out.push_str(", ");
                fmt_operand(cap, pkg, out);
            }
            out.push(')');
        }
        Rvalue::MakeFnValue { func } => {
            let _ = write!(out, "make_fn({})", pkg.functions[func.index()].name);
        }
        Rvalue::Recover => out.push_str("recover()"),
        Rvalue::StrLit(s) => {
            let _ = write!(out, "str({s:?})");
        }
        Rvalue::StrConcat { lhs, rhs } => {
            out.push_str("str_concat(");
            fmt_operand(lhs, pkg, out);
            out.push_str(", ");
            fmt_operand(rhs, pkg, out);
            out.push(')');
        }
        Rvalue::StrEq { lhs, rhs, invert } => {
            out.push_str(if *invert { "str_ne(" } else { "str_eq(" });
            fmt_operand(lhs, pkg, out);
            out.push_str(", ");
            fmt_operand(rhs, pkg, out);
            out.push(')');
        }
        Rvalue::StrIndex { base, index } => {
            out.push_str("str_index(");
            fmt_operand(base, pkg, out);
            out.push_str(", ");
            fmt_operand(index, pkg, out);
            out.push(')');
        }
        Rvalue::StrDecodeRune { base, offset } => {
            out.push_str("str_decode_rune(");
            fmt_operand(base, pkg, out);
            out.push_str(", ");
            fmt_operand(offset, pkg, out);
            out.push(')');
        }
        Rvalue::StrFromRune { rune, .. } => {
            out.push_str("str_from_rune(");
            fmt_operand(rune, pkg, out);
            out.push(')');
        }
        Rvalue::StrToBytes(op) => {
            out.push_str("str_to_bytes(");
            fmt_operand(op, pkg, out);
            out.push(')');
        }
        Rvalue::BytesToStr(op) => {
            out.push_str("bytes_to_str(");
            fmt_operand(op, pkg, out);
            out.push(')');
        }
        Rvalue::StrToRunes(op) => {
            out.push_str("str_to_runes(");
            fmt_operand(op, pkg, out);
            out.push(')');
        }
        Rvalue::RunesToStr(op) => {
            out.push_str("runes_to_str(");
            fmt_operand(op, pkg, out);
            out.push(')');
        }
        Rvalue::SliceAlloc { elem_ty, cap } => {
            let _ = write!(out, "slice_alloc({}, cap=", pkg.format_ty(*elem_ty));
            fmt_operand(cap, pkg, out);
            out.push(')');
        }
        Rvalue::SliceAppend { slice, elem, .. } => {
            out.push_str("slice_append(");
            fmt_operand(slice, pkg, out);
            out.push_str(", ");
            fmt_operand(elem, pkg, out);
            out.push(')');
        }
        Rvalue::SliceSub {
            base, low, high, ..
        } => {
            out.push_str("slice_sub(");
            fmt_operand(base, pkg, out);
            out.push('[');
            if let Some(lo) = low {
                fmt_operand(lo, pkg, out);
            }
            out.push(':');
            if let Some(hi) = high {
                fmt_operand(hi, pkg, out);
            }
            out.push_str("])");
        }
        Rvalue::Len { target, .. } => {
            out.push_str("len(");
            fmt_operand(target, pkg, out);
            out.push(')');
        }
        Rvalue::Cap { target, .. } => {
            out.push_str("cap(");
            fmt_operand(target, pkg, out);
            out.push(')');
        }
        Rvalue::MapNew { key_ty, val_ty } => {
            let _ = write!(
                out,
                "map_new({}, {})",
                pkg.format_ty(*key_ty),
                pkg.format_ty(*val_ty)
            );
        }
        Rvalue::MapGet { map, key, .. } => {
            out.push_str("map_get(");
            fmt_operand(map, pkg, out);
            out.push_str(", ");
            fmt_operand(key, pkg, out);
            out.push(')');
        }
        Rvalue::ChanNew { elem_ty, cap } => {
            let _ = write!(out, "chan_new({}, cap=", pkg.format_ty(*elem_ty));
            fmt_operand(cap, pkg, out);
            out.push(')');
        }
        Rvalue::ChanRecv { chan, .. } => {
            out.push_str("chan_recv(");
            fmt_operand(chan, pkg, out);
            out.push(')');
        }
        Rvalue::Select { cases, has_default } => {
            out.push_str("select(");
            for (i, c) in cases.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                match c {
                    MirSelectCase::Recv { chan, dst, .. } => {
                        if let Some(lid) = dst {
                            let _ = write!(out, "%{} <- ", lid.0);
                        } else {
                            out.push_str("<- ");
                        }
                        fmt_operand(chan, pkg, out);
                    }
                    MirSelectCase::Send { chan, value, .. } => {
                        fmt_operand(chan, pkg, out);
                        out.push_str(" <- ");
                        fmt_operand(value, pkg, out);
                    }
                }
            }
            if *has_default {
                if !cases.is_empty() {
                    out.push_str(", ");
                }
                out.push_str("default");
            }
            out.push(')');
        }
        Rvalue::MacroIntrinsic { kind, args } => {
            let _ = write!(out, "{}(", kind.source_name());
            for (i, a) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                fmt_operand(a, pkg, out);
            }
            out.push(')');
        }
        Rvalue::StdIntrinsic { kind, args } => {
            let _ = write!(out, "{}(", kind.source_name());
            for (i, a) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                fmt_operand(a, pkg, out);
            }
            out.push(')');
        }
    }
}

fn fmt_terminator(term: &Terminator, pkg: &MirPackage, out: &mut String) {
    match term {
        Terminator::Goto(bb) => {
            let _ = write!(out, "goto bb{}", bb.0);
        }
        Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } => {
            out.push_str("branch ");
            fmt_operand(cond, pkg, out);
            let _ = write!(out, " ? bb{} : bb{}", then_bb.0, else_bb.0);
        }
        Terminator::Call {
            callee,
            args,
            dst,
            next,
        } => {
            if let Some(d) = dst {
                let _ = write!(out, "%{} = ", d.0);
            }
            let _ = write!(out, "call {}(", pkg.functions[callee.index()].name);
            for (i, arg) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                fmt_operand(arg, pkg, out);
            }
            let _ = write!(out, ") -> bb{}", next.0);
        }
        Terminator::CallIndirect {
            callee,
            args,
            dst,
            next,
            ..
        } => {
            if let Some(d) = dst {
                let _ = write!(out, "%{} = ", d.0);
            }
            out.push_str("call_indirect ");
            fmt_operand(callee, pkg, out);
            out.push('(');
            for (i, arg) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                fmt_operand(arg, pkg, out);
            }
            let _ = write!(out, ") -> bb{}", next.0);
        }
        Terminator::VtableCall {
            receiver,
            method_idx,
            args,
            dst,
            next,
            ..
        } => {
            if let Some(d) = dst {
                let _ = write!(out, "%{} = ", d.0);
            }
            out.push_str("vtable_call ");
            fmt_operand(receiver, pkg, out);
            let _ = write!(out, "[{method_idx}](");
            for (i, arg) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                fmt_operand(arg, pkg, out);
            }
            let _ = write!(out, ") -> bb{}", next.0);
        }
        Terminator::CallExtern {
            callee,
            args,
            dst,
            next,
        } => {
            if let Some(d) = dst {
                let _ = write!(out, "%{} = ", d.0);
            }
            let _ = write!(
                out,
                "call_extern {}(",
                pkg.extern_funcs[callee.index()].c_link_name
            );
            for (i, arg) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                fmt_operand(arg, pkg, out);
            }
            let _ = write!(out, ") -> bb{}", next.0);
        }
        Terminator::PanicRaise { msg } => {
            out.push_str("panic(");
            fmt_operand(msg, pkg, out);
            out.push(')');
        }
        Terminator::Return(None) => out.push_str("return"),
        Terminator::Return(Some(op)) => {
            out.push_str("return ");
            fmt_operand(op, pkg, out);
        }
        Terminator::Unreachable => out.push_str("unreachable"),
    }
}
