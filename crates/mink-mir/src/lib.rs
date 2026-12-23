pub mod opt;

use std::collections::HashMap;
use std::fmt::Write;

pub use opt::{OptStats, optimize_package};

use mink_ast::{
    Ast, BinaryOp, ExprId, ExprKind, PatternId, ReceiverKind, StmtId, StmtKind, UnaryOp,
};
use mink_mono::{MonoFuncId, MonoPlan, VtableId};
use mink_sema::{
    BuiltinCall, CaptureSource, ConstValue, FmtArgConv, FmtCallInfo, FmtCallKind, MethodDispatch,
    ReceiverMode, Resolution, ResolvedPattern, TypedPackage,
};
use mink_span::Interner;
use mink_types::{
    EnumDef, EnumLayout, InterfaceDef, InterfaceId, LocalId, MacroIntrinsic, StdIntrinsic, Storage,
    StructDef, TyId, TyKind, TypeArena, TypeLayout, enum_layout_of, layout_of,
    subst::substitute_ty,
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
}

#[derive(Debug, Clone)]
pub struct MirPackage {
    pub types: TypeArena,
    pub structs: Vec<StructDef>,
    pub enums: Vec<EnumDef>,
    pub interfaces: Vec<InterfaceDef>,
    pub vtables: Vec<MirVtable>,
    pub functions: Vec<MirFunction>,
}

impl MirPackage {
    pub fn layout_of(&mut self, ty: TyId) -> TypeLayout {
        layout_of(ty, &mut self.types, &self.structs, &self.enums)
    }

    pub fn enum_layout_of(&mut self, ty: TyId) -> EnumLayout {
        enum_layout_of(ty, &mut self.types, &self.structs, &self.enums)
    }

    pub fn format_ty(&self, ty: TyId) -> String {
        match self.types.kind(ty) {
            TyKind::Unit => "()".to_owned(),
            TyKind::Bool => "bool".to_owned(),
            TyKind::Int => "int".to_owned(),
            TyKind::Uint => "uint".to_owned(),
            TyKind::I8 => "i8".to_owned(),
            TyKind::I16 => "i16".to_owned(),
            TyKind::I32 => "i32".to_owned(),
            TyKind::I64 => "i64".to_owned(),
            TyKind::U8 => "u8".to_owned(),
            TyKind::U16 => "u16".to_owned(),
            TyKind::U32 => "u32".to_owned(),
            TyKind::U64 => "u64".to_owned(),
            TyKind::F32 => "f32".to_owned(),
            TyKind::F64 => "f64".to_owned(),
            TyKind::String => "string".to_owned(),
            TyKind::Ast => "Ast".to_owned(),
            TyKind::Ptr(inner) => format!("*{}", self.format_ty(*inner)),
            TyKind::Slice(elem) => format!("[]{}", self.format_ty(*elem)),
            TyKind::Map(k, v) => format!("map[{}]{}", self.format_ty(*k), self.format_ty(*v)),
            TyKind::Chan(elem) => format!("chan {}", self.format_ty(*elem)),
            TyKind::Struct(sid, args) => {
                if args.is_empty() {
                    format!("struct#{}", sid.0)
                } else {
                    let parts: Vec<String> = args.iter().map(|&a| self.format_ty(a)).collect();
                    format!("struct#{}[{}]", sid.0, parts.join(", "))
                }
            }
            TyKind::Enum(eid, args) => {
                if args.is_empty() {
                    format!("enum#{}", eid.0)
                } else {
                    let parts: Vec<String> = args.iter().map(|&a| self.format_ty(a)).collect();
                    format!("enum#{}[{}]", eid.0, parts.join(", "))
                }
            }
            TyKind::Interface(iid) => format!("interface#{}", iid.0),
            TyKind::Option(inner) => format!("Option[{}]", self.format_ty(*inner)),
            TyKind::Result(ok, err) => {
                format!("Result[{}, {}]", self.format_ty(*ok), self.format_ty(*err))
            }
            TyKind::Tuple(elems) => {
                let parts: Vec<String> = elems.iter().map(|&e| self.format_ty(e)).collect();
                format!("({})", parts.join(", "))
            }
            TyKind::Func { params, ret } => {
                let parts: Vec<String> = params.iter().map(|&p| self.format_ty(p)).collect();
                if *ret == TyId::UNIT {
                    format!("fn({})", parts.join(", "))
                } else {
                    format!("fn({}) {}", parts.join(", "), self.format_ty(*ret))
                }
            }
            TyKind::Param(idx, _) => format!("P{idx}"),
            TyKind::Assoc { base, .. } => format!("{}.Assoc", self.format_ty(*base)),
            TyKind::IntVar(_) => "{integer}".to_owned(),
            TyKind::FloatVar(_) => "{float}".to_owned(),
            TyKind::TypeVar(_) => "_".to_owned(),
            TyKind::Error => "<error>".to_owned(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct MirFunction {
    pub id: MonoFuncId,
    pub name: String,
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Place {
    pub base: LocalId,
    pub projections: Vec<Projection>,
}

impl Place {
    pub fn local(id: LocalId) -> Self {
        Self {
            base: id,
            projections: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub stmts: Vec<MirStmt>,
    pub term: Terminator,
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
    PanicRaise {
        msg: Operand,
    },
    Return(Option<Operand>),
    Unreachable,
}

#[derive(Clone)]
enum DeferTarget {
    Direct(MonoFuncId),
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
}

/// Lowers a monomorphized Mink package into a fully concrete, typed CFG mid-level IR.
pub fn lower_package(
    ast: &Ast,
    typed: &TypedPackage,
    plan: &MonoPlan,
    interner: &Interner,
) -> MirPackage {
    let mut types = typed.types.clone();

    let vtables: Vec<MirVtable> = plan
        .vtables
        .iter()
        .map(|v| MirVtable {
            id: v.id,
            name: v.name.clone(),
            interface: v.interface,
            concrete_ty: v.concrete_ty,
            methods: v.methods.clone(),
        })
        .collect();

    let mut functions = Vec::with_capacity(plan.functions.len());
    for mono in &plan.functions {
        let sig = &typed.functions[mono.orig_func.index()];
        let has_recv = !matches!(sig.receiver, ReceiverKind::None);
        let concrete_return_ty =
            substitute_ty(&mut types, sig.return_ty, &mono.type_args, &typed.impls);

        let mut locals: Vec<MirLocal> = typed.func_locals[sig.id.index()]
            .iter()
            .enumerate()
            .map(|(idx, l)| {
                let name = if has_recv && idx == 0 {
                    "self".to_owned()
                } else {
                    interner.resolve(l.name).to_owned()
                };
                let concrete_ty = substitute_ty(&mut types, l.ty, &mono.type_args, &typed.impls);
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
                MirLocal {
                    id: l.id,
                    name,
                    ty: concrete_ty,
                    storage,
                }
            })
            .collect();
        let param_count = sig.total_param_count();
        let params: Vec<LocalId> = (0..param_count).map(|i| LocalId(i as u32)).collect();
        let captures: Vec<LocalId> = sig.captures.iter().map(|c| c.local_in_closure).collect();

        let mut defer_stmts = Vec::new();
        collect_defer_stmts(ast, sig.body, &mut defer_stmts);

        let mut builder = FnBuilder {
            ast,
            typed,
            plan,
            interner,
            orig_func: mono.orig_func,
            mono_id: mono.id,
            type_args: &mono.type_args,
            types: &mut types,
            return_ty: concrete_return_ty,
            locals: &mut locals,
            blocks: Vec::new(),
            current: BlockId(0),
            loop_stack: Vec::new(),
            defers: Vec::new(),
            defer_stmt_to_slot: HashMap::new(),
        };
        builder.new_block(); // entry bb0

        for stmt_id in defer_stmts {
            builder.register_defer_slot(stmt_id);
        }

        builder.lower_stmt(sig.body);

        if !builder.is_terminated(builder.current) {
            if concrete_return_ty == TyId::UNIT {
                builder.emit_return(None);
            } else {
                builder.terminate(Terminator::Unreachable);
            }
        }

        let panic_unwind_bb = if builder.defers.is_empty() {
            None
        } else {
            let unwind_bb = builder.new_block();
            builder.current = unwind_bb;
            builder.emit_defer_chain();
            builder.push_stmt(MirStmt::PanicRethrow);
            if concrete_return_ty == TyId::UNIT {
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
            Some(unwind_bb)
        };

        let blocks = builder.blocks;
        functions.push(MirFunction {
            id: mono.id,
            name: mono.link_name.clone(),
            is_closure: sig.is_closure,
            captures,
            params,
            locals,
            return_ty: concrete_return_ty,
            blocks,
            panic_unwind_bb,
        });
    }

    MirPackage {
        types,
        structs: typed.structs.clone(),
        enums: typed.enums.clone(),
        interfaces: typed.interfaces.clone(),
        vtables,
        functions,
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
        StmtKind::For { body, .. } | StmtKind::ForRange { body, .. } => {
            collect_defer_stmts(ast, body, out);
        }
        _ => {}
    }
}

struct LoopTargets {
    continue_bb: BlockId,
    break_bb: BlockId,
}

struct FnBuilder<'a> {
    ast: &'a Ast,
    typed: &'a TypedPackage,
    plan: &'a MonoPlan,
    interner: &'a Interner,
    orig_func: mink_sema::FuncId,
    mono_id: MonoFuncId,
    type_args: &'a [TyId],
    types: &'a mut TypeArena,
    return_ty: TyId,
    locals: &'a mut Vec<MirLocal>,
    blocks: Vec<BasicBlock>,
    current: BlockId,
    loop_stack: Vec<LoopTargets>,
    defers: Vec<DeferSlot>,
    defer_stmt_to_slot: HashMap<StmtId, usize>,
}

impl<'a> FnBuilder<'a> {
    fn sub_ty(&mut self, ty: TyId) -> TyId {
        if self.type_args.is_empty() {
            ty
        } else {
            substitute_ty(self.types, ty, self.type_args, &self.typed.impls)
        }
    }

    fn expr_ty(&mut self, id: ExprId) -> TyId {
        self.sub_ty(self.typed.expr_types[id.index()])
    }

    fn new_block(&mut self) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(BasicBlock {
            stmts: Vec::new(),
            term: Terminator::Unreachable,
        });
        id
    }

    fn new_temp(&mut self, ty: TyId) -> LocalId {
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

    fn register_defer_slot(&mut self, stmt_id: StmtId) {
        let StmtKind::Defer { expr } = self.ast.stmt_kind(stmt_id) else {
            return;
        };

        let (target, param_tys): (DeferTarget, Vec<TyId>) = match self.ast.expr_kind(expr) {
            ExprKind::Call { callee, .. } => {
                if let Some(&callee_mono) = self.plan.call_targets.get(&(self.mono_id, expr)) {
                    let mono = &self.plan.functions[callee_mono.index()];
                    let sig = &self.typed.functions[mono.orig_func.index()];
                    let param_count = sig.total_param_count();
                    let tys = self.typed.func_locals[sig.id.index()]
                        .iter()
                        .take(param_count)
                        .map(|p| {
                            substitute_ty(self.types, p.ty, &mono.type_args, &self.typed.impls)
                        })
                        .collect();
                    (DeferTarget::Direct(callee_mono), tys)
                } else {
                    let callee_ty = self.expr_ty(callee);
                    let TyKind::Func { params, ret } = self.types.kind(callee_ty).clone() else {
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
                let Some(mc) = self.typed.expr_method_calls[expr.index()] else {
                    return;
                };
                match mc.dispatch {
                    MethodDispatch::Direct(_) | MethodDispatch::InterfaceBound { .. } => {
                        let Some(&callee_mono) = self.plan.call_targets.get(&(self.mono_id, expr))
                        else {
                            return;
                        };
                        let mono = &self.plan.functions[callee_mono.index()];
                        let sig = &self.typed.functions[mono.orig_func.index()];
                        let param_count = sig.total_param_count();
                        let tys = self.typed.func_locals[sig.id.index()]
                            .iter()
                            .take(param_count)
                            .map(|p| {
                                substitute_ty(self.types, p.ty, &mono.type_args, &self.typed.impls)
                            })
                            .collect();
                        (DeferTarget::Direct(callee_mono), tys)
                    }
                    MethodDispatch::Dynamic {
                        interface,
                        method_idx,
                    } => {
                        let iface_ty = self.types.interface_ty(interface);
                        let im =
                            &self.typed.interfaces[interface.index()].methods[method_idx as usize];
                        let mut tys = Vec::with_capacity(1 + im.params.len());
                        tys.push(iface_ty);
                        for &(_, pty, _) in &im.params {
                            tys.push(pty);
                        }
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
        });
        self.defer_stmt_to_slot.insert(stmt_id, slot_idx);
    }

    fn is_terminated(&self, bb: BlockId) -> bool {
        !matches!(self.blocks[bb.index()].term, Terminator::Unreachable)
    }

    fn push_stmt(&mut self, stmt: MirStmt) {
        if !self.is_terminated(self.current) {
            self.blocks[self.current.index()].stmts.push(stmt);
        }
    }

    fn terminate(&mut self, term: Terminator) {
        if !self.is_terminated(self.current) {
            self.blocks[self.current.index()].term = term;
        }
    }

    fn emit_defer_chain(&mut self) {
        for idx in (0..self.defers.len()).rev() {
            let flag = self.defers[idx].active_flag;
            let args: Vec<Operand> = self.defers[idx]
                .arg_locals
                .iter()
                .map(|&l| Operand::Place(Place::local(l)))
                .collect();
            let target = self.defers[idx].target.clone();

            let run_bb = self.new_block();
            let next_bb = self.new_block();

            self.terminate(Terminator::Branch {
                cond: Operand::Place(Place::local(flag)),
                then_bb: run_bb,
                else_bb: next_bb,
            });

            self.current = run_bb;
            match target {
                DeferTarget::Direct(callee) => {
                    self.terminate(Terminator::Call {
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
                    self.terminate(Terminator::VtableCall {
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
                    self.terminate(Terminator::CallIndirect {
                        callee: Operand::Place(Place::local(callee_local)),
                        args,
                        param_tys,
                        ret_ty,
                        dst: None,
                        next: next_bb,
                    });
                }
            }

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
                    if self.locals[dst.index()].storage == Storage::Heap {
                        let ty = self.locals[dst.index()].ty;
                        let layout =
                            layout_of(ty, self.types, &self.typed.structs, &self.typed.enums);
                        self.push_stmt(MirStmt::HeapAlloc { dst, layout });
                    }
                    self.lower_expr_into(init, Place::local(dst));
                }
            }
            StmtKind::VarDecl { init, .. } => {
                if let (Some(init), Some(dst)) = (init, self.typed.stmt_locals[id.index()]) {
                    if self.locals[dst.index()].storage == Storage::Heap {
                        let ty = self.locals[dst.index()].ty;
                        let layout =
                            layout_of(ty, self.types, &self.typed.structs, &self.typed.enums);
                        self.push_stmt(MirStmt::HeapAlloc { dst, layout });
                    }
                    self.lower_expr_into(init, Place::local(dst));
                }
            }
            StmtKind::Const { .. } => {}
            StmtKind::Assign { target, value } => {
                if let ExprKind::Index { base, index } = self.ast.expr_kind(target) {
                    let base_ty = self.expr_ty(base);
                    if let TyKind::Map(key_ty, val_ty) = *self.types.kind(base_ty) {
                        let map_op = self.lower_expr(base);
                        let key_op = self.lower_expr(index);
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
                let dst = self.lower_place(target);
                self.lower_expr_into(value, dst);
            }
            StmtKind::CompoundAssign { op, target, value } => {
                let target_ty = self.expr_ty(target);
                let dst = self.lower_place(target);
                let rhs = self.lower_expr(value);
                let tmp = self.new_temp(target_ty);
                let rvalue = if target_ty == TyId::STRING && op == BinaryOp::Add {
                    Rvalue::StrConcat {
                        lhs: Operand::Place(dst.clone()),
                        rhs,
                    }
                } else {
                    Rvalue::Binary {
                        op,
                        lhs: Operand::Place(dst.clone()),
                        rhs,
                    }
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
                let elem_ty = match *self.types.kind(chan_ty) {
                    TyKind::Chan(e) => e,
                    _ => TyId::ERROR,
                };
                let ch_op = self.lower_expr(chan);
                let val_op = self.lower_expr(value);
                self.push_stmt(MirStmt::ChanSend {
                    chan: ch_op,
                    value: val_op,
                    elem_ty,
                });
            }
            StmtKind::Select { arms } => {
                let arm_ids: Vec<_> = self.ast.select_arm_slice(arms).to_vec();
                let mut cases = Vec::new();
                let mut case_bodies = Vec::new();
                let mut default_body = None;

                for aid in arm_ids {
                    let body = self.ast.select_arms.body()[aid.index()];
                    match self.ast.select_arms.kind()[aid.index()] {
                        mink_ast::SelectArmKind::Recv { chan, .. } => {
                            let chan_ty = self.expr_ty(chan);
                            let elem_ty = match *self.types.kind(chan_ty) {
                                TyKind::Chan(e) => e,
                                _ => TyId::ERROR,
                            };
                            let ch_op = self.lower_expr(chan);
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
                                );
                                self.push_stmt(MirStmt::HeapAlloc { dst: lid, layout });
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
                            let elem_ty = match *self.types.kind(chan_ty) {
                                TyKind::Chan(e) => e,
                                _ => TyId::ERROR,
                            };
                            let ch_op = self.lower_expr(chan);
                            let val_op = self.lower_expr(value);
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
                if let DeferTarget::Indirect { callee_local, .. } = self.defers[slot_idx].target
                    && let ExprKind::Call { callee, .. } = self.ast.expr_kind(expr)
                {
                    let callee_op = self.lower_expr(callee);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(callee_local),
                        rvalue: Rvalue::Use(callee_op),
                    });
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
                    let body = self.ast.match_arms.body()[aid.index()];
                    let arm_bb = self.new_block();
                    let next_bb = self.new_block();

                    self.lower_pattern_test(&scrutinee_place, scrutinee_ty, pat, arm_bb, next_bb);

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
                        let cond_op = self.lower_expr(c);
                        self.terminate(Terminator::Branch {
                            cond: cond_op,
                            then_bb: body_bb,
                            else_bb: exit_bb,
                        });
                    }
                    None => {
                        self.terminate(Terminator::Goto(body_bb));
                    }
                }

                let continue_target = post_bb.unwrap_or(head_bb);
                self.loop_stack.push(LoopTargets {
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
            StmtKind::ForRange { iter, body, .. } => {
                let (index_local, value_local) =
                    self.typed.stmt_for_range_locals[id.index()].unwrap_or((None, None));
                let iter_ty = self.expr_ty(iter);
                let iter_tmp = self.new_temp(iter_ty);
                self.lower_expr_into(iter, Place::local(iter_tmp));

                if let TyKind::Chan(elem_ty) = *self.types.kind(iter_ty) {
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
                        if self.locals[val_lid.index()].storage == Storage::Heap {
                            let ty = self.locals[val_lid.index()].ty;
                            let layout =
                                layout_of(ty, self.types, &self.typed.structs, &self.typed.enums);
                            self.push_stmt(MirStmt::HeapAlloc {
                                dst: val_lid,
                                layout,
                            });
                        }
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
                    if self.locals[idx_lid.index()].storage == Storage::Heap {
                        let ty = self.locals[idx_lid.index()].ty;
                        let layout =
                            layout_of(ty, self.types, &self.typed.structs, &self.typed.enums);
                        self.push_stmt(MirStmt::HeapAlloc {
                            dst: idx_lid,
                            layout,
                        });
                    }
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(idx_lid),
                        rvalue: Rvalue::Use(Operand::Place(Place::local(idx_tmp))),
                    });
                }
                if let Some(val_lid) = value_local {
                    if self.locals[val_lid.index()].storage == Storage::Heap {
                        let ty = self.locals[val_lid.index()].ty;
                        let layout =
                            layout_of(ty, self.types, &self.typed.structs, &self.typed.enums);
                        self.push_stmt(MirStmt::HeapAlloc {
                            dst: val_lid,
                            layout,
                        });
                    }
                    let elem_rvalue = if iter_ty == TyId::STRING {
                        Rvalue::StrIndex {
                            base: Operand::Place(Place::local(iter_tmp)),
                            index: Operand::Place(Place::local(idx_tmp)),
                        }
                    } else {
                        let mut p = Place::local(iter_tmp);
                        p.projections.push(Projection::Index(idx_tmp));
                        Rvalue::Use(Operand::Place(p))
                    };
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(val_lid),
                        rvalue: elem_rvalue,
                    });
                }

                self.loop_stack.push(LoopTargets {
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
            StmtKind::Return(expr) => {
                let val = expr.map(|e| self.lower_expr(e));
                self.emit_return(val);
            }
            StmtKind::Break => {
                if let Some(targets) = self.loop_stack.last() {
                    self.terminate(Terminator::Goto(targets.break_bb));
                }
            }
            StmtKind::Continue => {
                if let Some(targets) = self.loop_stack.last() {
                    self.terminate(Terminator::Goto(targets.continue_bb));
                }
            }
            StmtKind::MacroCall { .. } | StmtKind::Error => {}
        }
    }

    fn lower_pattern_test(
        &mut self,
        place: &Place,
        ty: TyId,
        pat_id: PatternId,
        on_match: BlockId,
        on_fail: BlockId,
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
                if self.locals[lid.index()].storage == Storage::Heap {
                    let layout = layout_of(ty, self.types, &self.typed.structs, &self.typed.enums);
                    self.push_stmt(MirStmt::HeapAlloc { dst: lid, layout });
                }
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(lid),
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
                let cmp = self.new_temp(TyId::BOOL);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(cmp),
                    rvalue: Rvalue::Binary {
                        op: BinaryOp::Eq,
                        lhs: Operand::Place(place.clone()),
                        rhs: Operand::ConstInt(v, ty),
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

                let field_tys = self
                    .types
                    .variant_payloads(ty, &self.typed.enums)
                    .and_then(|mut v| {
                        if (variant_idx as usize) < v.len() {
                            Some(v.swap_remove(variant_idx as usize))
                        } else {
                            None
                        }
                    })
                    .unwrap_or_default();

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
                    self.lower_pattern_test(&field_place, fty, *sub_pat, next_step, on_fail);
                    if i + 1 < sub_patterns.len() {
                        self.current = next_step;
                    }
                }
            }
        }
    }

    fn lower_call_args_for_defer(&mut self, expr: ExprId) -> Vec<Operand> {
        match self.ast.expr_kind(expr) {
            ExprKind::Call { args, .. } => self
                .ast
                .expr_slice(args)
                .iter()
                .map(|&a| self.lower_expr(a))
                .collect(),
            ExprKind::MethodCall { receiver, args, .. } => {
                let mut arg_ops = Vec::new();
                if let Some(info) = self.typed.expr_method_calls[expr.index()] {
                    match info.dispatch {
                        MethodDispatch::Direct(_) | MethodDispatch::InterfaceBound { .. } => {
                            let callee = self.plan.call_targets[&(self.mono_id, expr)];
                            self.push_method_receiver(
                                receiver,
                                callee,
                                info.receiver_mode,
                                &mut arg_ops,
                            );
                        }
                        MethodDispatch::Dynamic { .. } => {
                            let recv_op = self.lower_dynamic_receiver(receiver, info.receiver_mode);
                            arg_ops.push(recv_op);
                        }
                    }
                }
                for &a in self.ast.expr_slice(args) {
                    arg_ops.push(self.lower_expr(a));
                }
                arg_ops
            }
            _ => Vec::new(),
        }
    }

    fn lower_expr_into(&mut self, expr: ExprId, dst: Place) {
        if let Some(&vtable) = self.plan.coercion_vtables.get(&(self.mono_id, expr))
            && let Some(coercion) = self.typed.expr_interface_coercions[expr.index()]
        {
            let raw = self.lower_expr_raw(expr);
            let value_ty = self.sub_ty(coercion.concrete_ty);
            self.push_stmt(MirStmt::Assign {
                dst,
                rvalue: Rvalue::MakeInterface {
                    vtable,
                    value: raw,
                    value_ty,
                    via_ptr: coercion.via_ptr,
                },
            });
            return;
        }

        if let Some(enum_init) = self.typed.expr_enum_inits[expr.index()] {
            let fields = self.lower_enum_init_fields(expr);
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
                let ops = self.lower_struct_lit_operands(expr, fields);
                self.push_stmt(MirStmt::Assign {
                    dst,
                    rvalue: Rvalue::Aggregate(ops),
                });
            }
            ExprKind::Tuple(elems) => {
                let ops: Vec<Operand> = self
                    .ast
                    .expr_slice(elems)
                    .iter()
                    .map(|&e| self.lower_expr(e))
                    .collect();
                self.push_stmt(MirStmt::Assign {
                    dst,
                    rvalue: Rvalue::Aggregate(ops),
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
            ExprKind::Call { args, .. } | ExprKind::MethodCall { args, .. } => self
                .ast
                .expr_slice(args)
                .iter()
                .map(|&a| self.lower_expr(a))
                .collect(),
            ExprKind::Ident(_) | ExprKind::Field { .. } => Vec::new(),
            _ => Vec::new(),
        }
    }

    fn lower_struct_lit_operands(
        &mut self,
        expr_id: ExprId,
        fields: mink_ast::IdxRange<mink_ast::FieldInitId>,
    ) -> Vec<Operand> {
        let Some(Resolution::Struct(sid)) = self.typed.expr_resolutions[expr_id.index()] else {
            return Vec::new();
        };
        let def = &self.typed.structs[sid.index()];
        let mut ordered = vec![Operand::ConstInt(0, TyId::INT); def.fields.len()];
        for &fid in self.ast.field_init_slice(fields) {
            let fname = self.ast.field_inits.name()[fid.index()];
            let val_expr = self.ast.field_inits.value()[fid.index()];
            let op = self.lower_expr(val_expr);
            if let Some(idx) = def.fields.iter().position(|f| f.name == fname) {
                ordered[idx] = op;
            }
        }
        ordered
    }

    fn lower_place(&mut self, id: ExprId) -> Place {
        match self.ast.expr_kind(id) {
            ExprKind::Ident(_) | ExprKind::SelfValue => {
                match self.typed.expr_resolutions[id.index()] {
                    Some(Resolution::Local(lid)) => Place::local(lid),
                    Some(Resolution::Capture { cap_ptr_local, .. }) => Place {
                        base: cap_ptr_local,
                        projections: vec![Projection::Deref],
                    },
                    _ => Place::local(LocalId(0)),
                }
            }
            ExprKind::Field { base, .. } => {
                let info = self.typed.expr_fields[id.index()].expect("field info missing");
                let mut place = self.lower_place_or_temp(base);
                for _ in 0..info.auto_deref_count {
                    place.projections.push(Projection::Deref);
                }
                place.projections.push(Projection::Field(info.field_idx));
                place
            }
            ExprKind::TupleIndex { base, .. } => {
                let info = self.typed.expr_tuple_indices[id.index()].expect("tuple index missing");
                let mut place = self.lower_place_or_temp(base);
                for _ in 0..info.auto_deref_count {
                    place.projections.push(Projection::Deref);
                }
                place.projections.push(Projection::Field(info.index));
                place
            }
            ExprKind::Index { base, index } => {
                let base_ty = self.expr_ty(base);
                if matches!(self.types.kind(base_ty), TyKind::Slice(_)) {
                    let mut place = self.lower_place_or_temp(base);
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
                if matches!(self.types.kind(base_ty), TyKind::Slice(_)) {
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

    fn push_method_receiver(
        &mut self,
        receiver: ExprId,
        callee: MonoFuncId,
        mode: ReceiverMode,
        arg_ops: &mut Vec<Operand>,
    ) {
        match mode {
            ReceiverMode::Static => {}
            ReceiverMode::PassDirect => {
                arg_ops.push(self.lower_expr(receiver));
            }
            ReceiverMode::AutoDeref => {
                let mut place = self.lower_place_or_temp(receiver);
                place.projections.push(Projection::Deref);
                arg_ops.push(Operand::Place(place));
            }
            ReceiverMode::AutoAddrOf => {
                let place = self.lower_place(receiver);
                let mono = &self.plan.functions[callee.index()];
                let raw_recv_ty = self.typed.func_locals[mono.orig_func.index()][0].ty;
                let recv_ty =
                    substitute_ty(self.types, raw_recv_ty, &mono.type_args, &self.typed.impls);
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

    fn lower_expr(&mut self, id: ExprId) -> Operand {
        let raw = self.lower_expr_raw(id);
        if let Some(&vtable) = self.plan.coercion_vtables.get(&(self.mono_id, id))
            && let Some(coercion) = self.typed.expr_interface_coercions[id.index()]
        {
            let iface_ty = self.types.interface_ty(coercion.interface);
            let value_ty = self.sub_ty(coercion.concrete_ty);
            let dst = self.new_temp(iface_ty);
            self.push_stmt(MirStmt::Assign {
                dst: Place::local(dst),
                rvalue: Rvalue::MakeInterface {
                    vtable,
                    value: raw,
                    value_ty,
                    via_ptr: coercion.via_ptr,
                },
            });
            return Operand::Place(Place::local(dst));
        }
        raw
    }

    fn lower_expr_raw(&mut self, id: ExprId) -> Operand {
        let ty = self.expr_ty(id);

        if let Some(cv) = self.typed.expr_const_values[id.index()].clone() {
            return match cv {
                ConstValue::Int(v) => Operand::ConstInt(v, ty),
                ConstValue::Uint(v) => Operand::ConstInt(v as i64, ty),
                ConstValue::Float(bits) => Operand::ConstFloat(bits, ty),
                ConstValue::Bool(b) => Operand::ConstBool(b),
                ConstValue::Str(s) => {
                    let dst = self.new_temp(TyId::STRING);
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
            ExprKind::FloatLit(bits) => Operand::ConstFloat(bits, ty),
            ExprKind::BoolLit(v) => Operand::ConstBool(v),
            ExprKind::StrLit(sym) => {
                let text = self.interner.resolve(sym).to_owned();
                let dst = self.new_temp(TyId::STRING);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::StrLit(text),
                });
                Operand::Place(Place::local(dst))
            }
            ExprKind::Ident(_) | ExprKind::SelfValue => {
                match self.typed.expr_resolutions[id.index()] {
                    Some(Resolution::Local(lid)) => Operand::Place(Place::local(lid)),
                    Some(Resolution::Capture { cap_ptr_local, .. }) => Operand::Place(Place {
                        base: cap_ptr_local,
                        projections: vec![Projection::Deref],
                    }),
                    Some(Resolution::Func(_)) => {
                        let callee = self.plan.call_targets[&(self.mono_id, id)];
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
                if matches!(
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
                let ops: Vec<Operand> = self
                    .ast
                    .expr_slice(elems)
                    .iter()
                    .map(|&e| self.lower_expr(e))
                    .collect();
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::Aggregate(ops),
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
                let elem_ty = match self.types.kind(ty) {
                    TyKind::Slice(e) => *e,
                    _ => TyId::ERROR,
                };
                let elem_ops: Vec<Operand> = self
                    .ast
                    .expr_slice(elems)
                    .iter()
                    .map(|&e| self.lower_expr(e))
                    .collect();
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
                let (key_ty, val_ty) = match self.types.kind(ty) {
                    TyKind::Map(k, v) => (*k, *v),
                    _ => (TyId::ERROR, TyId::ERROR),
                };
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::MapNew { key_ty, val_ty },
                });
                let entry_ids: Vec<_> = self.ast.map_entry_slice(entries).to_vec();
                for eid in entry_ids {
                    let k = self.lower_expr(self.ast.map_entries.key()[eid.index()]);
                    let v = self.lower_expr(self.ast.map_entries.value()[eid.index()]);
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
            ExprKind::Make { cap, .. } => match *self.types.kind(ty) {
                TyKind::Slice(elem_ty) => {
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
                    let dst = self.new_temp(ty);
                    self.push_stmt(MirStmt::Assign {
                        dst: Place::local(dst),
                        rvalue: Rvalue::MapNew { key_ty, val_ty },
                    });
                    Operand::Place(Place::local(dst))
                }
                TyKind::Chan(elem_ty) => {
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
                match *self.types.kind(base_ty) {
                    TyKind::Slice(_) => Operand::Place(self.lower_place(id)),
                    TyKind::String => {
                        let base_op = self.lower_expr(base);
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
                        let map_op = self.lower_expr(base);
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
                let base_op = self.lower_expr(base);
                let low_op = low.map(|e| self.lower_expr(e));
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
                    let callee = self.plan.call_targets[&(self.mono_id, id)];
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
                let dst = self.new_temp(TyId::BOOL);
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
                let dst = self.new_temp(TyId::BOOL);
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
                let lval = self.lower_expr(lhs);
                let rval = self.lower_expr(rhs);
                let dst = self.new_temp(ty);
                let rvalue = if lhs_ty == TyId::STRING {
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
                            let elem_ty = match self.types.kind(ty) {
                                TyKind::Slice(e) => *e,
                                _ => TyId::ERROR,
                            };
                            let mut cur = self.lower_expr(arg_ids[0]);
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
                            let key_ty = match self.types.kind(map_ty) {
                                TyKind::Map(k, _) => *k,
                                _ => TyId::ERROR,
                            };
                            let map_op = self.lower_expr(arg_ids[0]);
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
                            let dst_ty = self.sub_ty(raw_dst_ty);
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
                            let arg_ops: Vec<Operand> =
                                arg_ids.iter().map(|&a| self.lower_expr(a)).collect();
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
                if let Some(&callee_mono) = self.plan.call_targets.get(&(self.mono_id, id)) {
                    let arg_ops: Vec<Operand> = self
                        .ast
                        .expr_slice(args)
                        .iter()
                        .map(|&a| self.lower_expr(a))
                        .collect();
                    return self.emit_call(callee_mono, arg_ops, ty);
                }
                if let ExprKind::Call { callee, .. } = self.ast.expr_kind(id) {
                    let callee_ty = self.expr_ty(callee);
                    if let TyKind::Func { params, ret } = self.types.kind(callee_ty).clone() {
                        let callee_op = self.lower_expr(callee);
                        let arg_ops: Vec<Operand> = self
                            .ast
                            .expr_slice(args)
                            .iter()
                            .map(|&a| self.lower_expr(a))
                            .collect();
                        return self.emit_call_indirect(callee_op, arg_ops, params, ret);
                    }
                }
                Operand::ConstInt(0, TyId::INT)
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
                            let concrete_cap_ty = self.sub_ty(cap.ty);
                            let ptr_ty = self.types.ptr(concrete_cap_ty);
                            let tmp = self.new_temp(ptr_ty);
                            self.push_stmt(MirStmt::Assign {
                                dst: Place::local(tmp),
                                rvalue: Rvalue::AddrOf(Place::local(outer_lid)),
                            });
                            cap_ops.push(Operand::Place(Place::local(tmp)));
                        }
                        CaptureSource::OuterCapture(outer_idx) => {
                            let enclosing_cap_local = self.typed.functions[self.orig_func.index()]
                                .captures[outer_idx as usize]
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
                if let Some(fmt_info) = self.typed.expr_fmt_calls[id.index()].clone() {
                    let arg_ids: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                    return self.lower_fmt_call(id, fmt_info, &arg_ids);
                }
                let Some(info) = self.typed.expr_method_calls[id.index()] else {
                    return Operand::ConstInt(0, TyId::INT);
                };
                match info.dispatch {
                    MethodDispatch::Direct(_) | MethodDispatch::InterfaceBound { .. } => {
                        let callee = self.plan.call_targets[&(self.mono_id, id)];
                        let mut arg_ops = Vec::new();
                        self.push_method_receiver(
                            receiver,
                            callee,
                            info.receiver_mode,
                            &mut arg_ops,
                        );
                        for &a in self.ast.expr_slice(args) {
                            arg_ops.push(self.lower_expr(a));
                        }
                        self.emit_call(callee, arg_ops, ty)
                    }
                    MethodDispatch::Dynamic {
                        interface,
                        method_idx,
                    } => {
                        let recv_op = self.lower_dynamic_receiver(receiver, info.receiver_mode);
                        let arg_ops: Vec<Operand> = self
                            .ast
                            .expr_slice(args)
                            .iter()
                            .map(|&a| self.lower_expr(a))
                            .collect();
                        let dst = if ty == TyId::UNIT {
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
                let elem_ty = match *self.types.kind(ch_ty) {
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
            ExprKind::MacroCall { .. } | ExprKind::Error => Operand::ConstInt(0, TyId::ERROR),
        }
    }

    fn lower_go_stmt(&mut self, expr: ExprId) {
        match self.ast.expr_kind(expr) {
            ExprKind::Call { callee, args } => {
                let arg_ids: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                if let Some(&callee_mono) = self.plan.call_targets.get(&(self.mono_id, expr)) {
                    let mut arg_ops = Vec::with_capacity(arg_ids.len());
                    let mut arg_tys = Vec::with_capacity(arg_ids.len());
                    for a in arg_ids {
                        arg_tys.push(self.expr_ty(a));
                        arg_ops.push(self.lower_expr(a));
                    }
                    self.push_stmt(MirStmt::GoSpawn {
                        target: GoTarget::Direct(callee_mono),
                        args: arg_ops,
                        arg_tys,
                    });
                } else {
                    let callee_ty = self.expr_ty(callee);
                    if let TyKind::Func { params, ret } = self.types.kind(callee_ty).clone() {
                        let callee_op = self.lower_expr(callee);
                        let mut arg_ops = Vec::with_capacity(arg_ids.len());
                        for a in arg_ids {
                            arg_ops.push(self.lower_expr(a));
                        }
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
                let Some(info) = self.typed.expr_method_calls[expr.index()] else {
                    return;
                };
                let arg_ids: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                match info.dispatch {
                    MethodDispatch::Direct(_) | MethodDispatch::InterfaceBound { .. } => {
                        let callee = self.plan.call_targets[&(self.mono_id, expr)];
                        let mut arg_ops = Vec::new();
                        let mut arg_tys = Vec::new();
                        let recv_ty = {
                            let spec = &self.plan.functions[callee.index()];
                            let sig = &self.typed.functions[spec.orig_func.index()];
                            sig.receiver_ty(self.types)
                                .map(|t| {
                                    substitute_ty(self.types, t, &spec.type_args, &self.typed.impls)
                                })
                                .unwrap_or_else(|| self.expr_ty(receiver))
                        };
                        let before = arg_ops.len();
                        self.push_method_receiver(
                            receiver,
                            callee,
                            info.receiver_mode,
                            &mut arg_ops,
                        );
                        if arg_ops.len() > before {
                            arg_tys.push(recv_ty);
                        }
                        for a in arg_ids {
                            arg_tys.push(self.expr_ty(a));
                            arg_ops.push(self.lower_expr(a));
                        }
                        self.push_stmt(MirStmt::GoSpawn {
                            target: GoTarget::Direct(callee),
                            args: arg_ops,
                            arg_tys,
                        });
                    }
                    MethodDispatch::Dynamic {
                        interface,
                        method_idx,
                    } => {
                        let recv_op = self.lower_dynamic_receiver(receiver, info.receiver_mode);
                        let mut arg_ops = Vec::with_capacity(arg_ids.len());
                        let mut arg_tys = Vec::with_capacity(arg_ids.len());
                        for a in arg_ids {
                            arg_tys.push(self.expr_ty(a));
                            arg_ops.push(self.lower_expr(a));
                        }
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
        let dst = if ret_ty == TyId::UNIT {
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

    fn emit_call_indirect(
        &mut self,
        callee: Operand,
        args: Vec<Operand>,
        param_tys: Vec<TyId>,
        ret_ty: TyId,
    ) -> Operand {
        let dst = if ret_ty == TyId::UNIT {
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
                    let piece = self.lower_fmt_arg_to_string(call_id, arg_idx, arg_expr, conv);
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
                let fmt_op = self.lower_expr(arg_ids[0]);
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
                let mut val = self.lower_expr(arg_expr);
                if src_ty != TyId::INT && src_ty != TyId::I64 {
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
                let mut val = self.lower_expr(arg_expr);
                if src_ty != TyId::UINT && src_ty != TyId::U64 {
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
                let mut val = self.lower_expr(arg_expr);
                if src_ty == TyId::F32 {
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
                self.push_method_receiver(arg_expr, callee, *receiver_mode, &mut recv_ops);
                self.emit_call(callee, recv_ops, TyId::STRING)
            }
            FmtArgConv::StringerDynamic {
                interface,
                receiver_mode,
            } => {
                let recv_op = self.lower_dynamic_receiver(arg_expr, *receiver_mode);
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
        let _ = writeln!(out, "vtable {} = [{}]", vt.name, method_names.join(", "));
    }
    if !pkg.vtables.is_empty() && !pkg.functions.is_empty() {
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
                        let _ = writeln!(
                            out,
                            "    %{} ({}) = heap_alloc(size={}, align={}, ptr_bits={:#x})",
                            local.id.0, local.name, layout.size, layout.align, layout.ptr_bitmap
                        );
                    }
                    MirStmt::Assign { dst, rvalue } => {
                        out.push_str("    ");
                        fmt_place_dst(dst, func, &mut out);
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

fn fmt_place_dst(place: &Place, func: &MirFunction, out: &mut String) {
    let local = &func.locals[place.base.index()];
    if place.projections.is_empty() {
        let _ = write!(out, "%{} ({})", local.id.0, local.name);
    } else {
        fmt_place(place, out);
    }
}

fn fmt_place(place: &Place, out: &mut String) {
    let mut s = format!("%{}", place.base.0);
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
