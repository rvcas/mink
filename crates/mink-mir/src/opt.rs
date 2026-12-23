//! MIR optimization passes:
//! - Small function inlining (non-recursive, panic-free leaf/helper functions)
//! - Constant folding, algebraic simplification, and constant branch folding
//! - Global single-def and intra-block copy/constant propagation
//! - Dead code elimination (dead pure assignments, empty jump threading, unreachable blocks)

use std::collections::{HashMap, HashSet, VecDeque};

use mink_ast::{BinaryOp, UnaryOp};
use mink_types::{LocalId, Storage, TyId, TyKind, TypeArena};

use crate::{
    BasicBlock, BlockId, GoTarget, MirFunction, MirLocal, MirPackage, MirSelectCase, MirStmt,
    Operand, Place, Projection, Rvalue, Terminator,
};

/// Summary counters collected across a full [`optimize_package`] run.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct OptStats {
    pub inlined_calls: usize,
    pub constants_folded: usize,
    pub copies_propagated: usize,
    pub dead_stmts_removed: usize,
    pub blocks_removed: usize,
}

impl OptStats {
    fn total_changes(self) -> usize {
        self.inlined_calls
            + self.constants_folded
            + self.copies_propagated
            + self.dead_stmts_removed
            + self.blocks_removed
    }
}

/// Runs Mink's MIR optimization pipeline over every function in `pkg`.
pub fn optimize_package(pkg: &mut MirPackage) -> OptStats {
    let mut stats = OptStats::default();

    // Pre-simplify functions before measuring inline eligibility so trivial helpers shrink first.
    for func in &mut pkg.functions {
        optimize_function(func, &pkg.types, &mut stats);
    }

    // Inline small non-recursive helpers (up to 2 rounds for shallow wrapper chains).
    for _ in 0..2 {
        let before = stats.inlined_calls;
        inline_small_functions(pkg, &mut stats);
        if stats.inlined_calls == before {
            break;
        }
        for func in &mut pkg.functions {
            optimize_function(func, &pkg.types, &mut stats);
        }
    }

    stats
}

fn optimize_function(func: &mut MirFunction, types: &TypeArena, stats: &mut OptStats) {
    for _ in 0..4 {
        let before = stats.total_changes();
        fold_constants(func, types, stats);
        propagate_copies(func, stats);
        eliminate_dead_code(func, stats);
        if stats.total_changes() == before {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Small Function Inlining
// ---------------------------------------------------------------------------

const MAX_INLINE_BLOCKS: usize = 4;
const MAX_INLINE_STMTS: usize = 16;
const MAX_CALLER_BLOCKS: usize = 128;
const MAX_INLINES_PER_CALLER: usize = 6;

fn inline_small_functions(pkg: &mut MirPackage, stats: &mut OptStats) {
    let n = pkg.functions.len();
    let in_cycle = find_recursive_functions(&pkg.functions);
    let eligible: Vec<bool> = (0..n)
        .map(|i| !in_cycle[i] && is_inline_candidate(&pkg.functions[i]))
        .collect();

    for caller_idx in 0..n {
        let mut inlined_here = 0usize;
        let mut bb_cursor = 0usize;
        while bb_cursor < pkg.functions[caller_idx].blocks.len()
            && inlined_here < MAX_INLINES_PER_CALLER
            && pkg.functions[caller_idx].blocks.len() < MAX_CALLER_BLOCKS
        {
            let call_info = match &pkg.functions[caller_idx].blocks[bb_cursor].term {
                Terminator::Call {
                    callee,
                    args,
                    dst,
                    next,
                } => {
                    let cidx = callee.index();
                    if cidx != caller_idx && eligible[cidx] {
                        Some((cidx, args.clone(), *dst, *next))
                    } else {
                        None
                    }
                }
                _ => None,
            };

            let Some((callee_idx, args, dst, next)) = call_info else {
                bb_cursor += 1;
                continue;
            };

            let callee_clone = pkg.functions[callee_idx].clone();
            inline_call_site(
                &mut pkg.functions[caller_idx],
                bb_cursor,
                &callee_clone,
                args,
                dst,
                next,
            );
            inlined_here += 1;
            stats.inlined_calls += 1;
            bb_cursor += 1;
        }
    }
}

fn find_recursive_functions(functions: &[MirFunction]) -> Vec<bool> {
    let n = functions.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, func) in functions.iter().enumerate() {
        for bb in &func.blocks {
            for stmt in &bb.stmts {
                if let MirStmt::GoSpawn {
                    target: GoTarget::Direct(c),
                    ..
                } = stmt
                {
                    adj[i].push(c.index());
                }
            }
            if let Terminator::Call { callee, .. } = &bb.term {
                adj[i].push(callee.index());
            }
        }
    }

    let mut recursive = vec![false; n];
    let mut visited = vec![false; n];
    let mut stack = Vec::new();
    for start in 0..n {
        visited.fill(false);
        stack.clear();
        for &next in &adj[start] {
            stack.push(next);
        }
        while let Some(u) = stack.pop() {
            if u == start {
                recursive[start] = true;
                break;
            }
            if visited[u] {
                continue;
            }
            visited[u] = true;
            for &next in &adj[u] {
                if !visited[next] {
                    stack.push(next);
                }
            }
        }
    }
    recursive
}

fn is_inline_candidate(func: &MirFunction) -> bool {
    if func.name == "main" || func.is_closure || func.panic_unwind_bb.is_some() {
        return false;
    }
    if func.locals.iter().any(|l| l.storage == Storage::Heap) {
        return false;
    }
    if func.blocks.is_empty() || func.blocks.len() > MAX_INLINE_BLOCKS {
        return false;
    }
    let mut stmt_count = 0usize;
    for bb in &func.blocks {
        stmt_count += bb.stmts.len();
        if stmt_count > MAX_INLINE_STMTS {
            return false;
        }
        for stmt in &bb.stmts {
            match stmt {
                MirStmt::HeapAlloc { .. }
                | MirStmt::PanicLeave
                | MirStmt::PanicRethrow
                | MirStmt::GoSpawn { .. } => return false,
                MirStmt::Assign {
                    rvalue: Rvalue::Recover,
                    ..
                } => return false,
                _ => {}
            }
        }
        if matches!(bb.term, Terminator::PanicRaise { .. }) {
            return false;
        }
    }
    true
}

fn inline_call_site(
    caller: &mut MirFunction,
    call_bb: usize,
    callee: &MirFunction,
    args: Vec<Operand>,
    dst: Option<LocalId>,
    next: BlockId,
) {
    let local_base = caller.locals.len() as u32;
    let block_base = caller.blocks.len() as u32;

    let remap_local = |lid: LocalId| LocalId(local_base + lid.0);
    let remap_block = |bb: BlockId| BlockId(block_base + bb.0);

    for local in &callee.locals {
        caller.locals.push(MirLocal {
            id: remap_local(local.id),
            name: format!("inl_{}_{}", callee.name, local.name),
            ty: local.ty,
            storage: local.storage,
        });
    }

    // Bind callee parameters in the caller's call block before jumping to cloned `bb0`.
    for (&param_lid, arg_op) in callee.params.iter().zip(args) {
        caller.blocks[call_bb].stmts.push(MirStmt::Assign {
            dst: Place::local(remap_local(param_lid)),
            rvalue: Rvalue::Use(arg_op),
        });
    }

    for bb in &callee.blocks {
        let mut new_stmts: Vec<MirStmt> = bb
            .stmts
            .iter()
            .map(|s| remap_stmt(s, remap_local))
            .collect();
        let new_term = match &bb.term {
            Terminator::Return(ret_opt) => {
                if let (Some(dst_lid), Some(ret_op)) = (dst, ret_opt) {
                    new_stmts.push(MirStmt::Assign {
                        dst: Place::local(dst_lid),
                        rvalue: Rvalue::Use(remap_operand(ret_op, remap_local)),
                    });
                }
                Terminator::Goto(next)
            }
            other => remap_terminator(other, remap_local, remap_block),
        };
        caller.blocks.push(BasicBlock {
            stmts: new_stmts,
            term: new_term,
        });
    }

    caller.blocks[call_bb].term = Terminator::Goto(BlockId(block_base));
}

fn remap_place(p: &Place, rl: impl Fn(LocalId) -> LocalId + Copy) -> Place {
    Place {
        base: rl(p.base),
        projections: p
            .projections
            .iter()
            .map(|proj| match *proj {
                Projection::Index(idx) => Projection::Index(rl(idx)),
                other => other,
            })
            .collect(),
    }
}

fn remap_operand(op: &Operand, rl: impl Fn(LocalId) -> LocalId + Copy) -> Operand {
    match op {
        Operand::Place(p) => Operand::Place(remap_place(p, rl)),
        Operand::ConstInt(v, t) => Operand::ConstInt(*v, *t),
        Operand::ConstFloat(v, t) => Operand::ConstFloat(*v, *t),
        Operand::ConstBool(b) => Operand::ConstBool(*b),
    }
}

fn remap_rvalue(rv: &Rvalue, rl: impl Fn(LocalId) -> LocalId + Copy) -> Rvalue {
    match rv {
        Rvalue::Use(op) => Rvalue::Use(remap_operand(op, rl)),
        Rvalue::ZeroInit => Rvalue::ZeroInit,
        Rvalue::Unary { op, operand } => Rvalue::Unary {
            op: *op,
            operand: remap_operand(operand, rl),
        },
        Rvalue::Binary { op, lhs, rhs } => Rvalue::Binary {
            op: *op,
            lhs: remap_operand(lhs, rl),
            rhs: remap_operand(rhs, rl),
        },
        Rvalue::Cast {
            operand,
            src_ty,
            dst_ty,
        } => Rvalue::Cast {
            operand: remap_operand(operand, rl),
            src_ty: *src_ty,
            dst_ty: *dst_ty,
        },
        Rvalue::AddrOf(p) => Rvalue::AddrOf(remap_place(p, rl)),
        Rvalue::Aggregate(ops) => {
            Rvalue::Aggregate(ops.iter().map(|o| remap_operand(o, rl)).collect())
        }
        Rvalue::EnumInit {
            variant_idx,
            fields,
        } => Rvalue::EnumInit {
            variant_idx: *variant_idx,
            fields: fields.iter().map(|o| remap_operand(o, rl)).collect(),
        },
        Rvalue::EnumTag(op) => Rvalue::EnumTag(remap_operand(op, rl)),
        Rvalue::MakeInterface {
            vtable,
            value,
            value_ty,
            via_ptr,
        } => Rvalue::MakeInterface {
            vtable: *vtable,
            value: remap_operand(value, rl),
            value_ty: *value_ty,
            via_ptr: *via_ptr,
        },
        Rvalue::MakeClosure { func, captures } => Rvalue::MakeClosure {
            func: *func,
            captures: captures.iter().map(|o| remap_operand(o, rl)).collect(),
        },
        Rvalue::MakeFnValue { func } => Rvalue::MakeFnValue { func: *func },
        Rvalue::Recover => Rvalue::Recover,
        Rvalue::StrLit(s) => Rvalue::StrLit(s.clone()),
        Rvalue::StrConcat { lhs, rhs } => Rvalue::StrConcat {
            lhs: remap_operand(lhs, rl),
            rhs: remap_operand(rhs, rl),
        },
        Rvalue::StrEq { lhs, rhs, invert } => Rvalue::StrEq {
            lhs: remap_operand(lhs, rl),
            rhs: remap_operand(rhs, rl),
            invert: *invert,
        },
        Rvalue::StrIndex { base, index } => Rvalue::StrIndex {
            base: remap_operand(base, rl),
            index: remap_operand(index, rl),
        },
        Rvalue::SliceAlloc { elem_ty, cap } => Rvalue::SliceAlloc {
            elem_ty: *elem_ty,
            cap: remap_operand(cap, rl),
        },
        Rvalue::SliceAppend {
            slice,
            elem,
            elem_ty,
        } => Rvalue::SliceAppend {
            slice: remap_operand(slice, rl),
            elem: remap_operand(elem, rl),
            elem_ty: *elem_ty,
        },
        Rvalue::SliceSub {
            base,
            base_ty,
            low,
            high,
        } => Rvalue::SliceSub {
            base: remap_operand(base, rl),
            base_ty: *base_ty,
            low: low.as_ref().map(|o| remap_operand(o, rl)),
            high: high.as_ref().map(|o| remap_operand(o, rl)),
        },
        Rvalue::Len { target, target_ty } => Rvalue::Len {
            target: remap_operand(target, rl),
            target_ty: *target_ty,
        },
        Rvalue::Cap { target, target_ty } => Rvalue::Cap {
            target: remap_operand(target, rl),
            target_ty: *target_ty,
        },
        Rvalue::MapNew { key_ty, val_ty } => Rvalue::MapNew {
            key_ty: *key_ty,
            val_ty: *val_ty,
        },
        Rvalue::MapGet {
            map,
            key,
            key_ty,
            val_ty,
        } => Rvalue::MapGet {
            map: remap_operand(map, rl),
            key: remap_operand(key, rl),
            key_ty: *key_ty,
            val_ty: *val_ty,
        },
        Rvalue::ChanNew { elem_ty, cap } => Rvalue::ChanNew {
            elem_ty: *elem_ty,
            cap: remap_operand(cap, rl),
        },
        Rvalue::ChanRecv { chan, elem_ty } => Rvalue::ChanRecv {
            chan: remap_operand(chan, rl),
            elem_ty: *elem_ty,
        },
        Rvalue::Select { cases, has_default } => Rvalue::Select {
            cases: cases
                .iter()
                .map(|c| match c {
                    MirSelectCase::Recv { chan, elem_ty, dst } => MirSelectCase::Recv {
                        chan: remap_operand(chan, rl),
                        elem_ty: *elem_ty,
                        dst: dst.map(rl),
                    },
                    MirSelectCase::Send {
                        chan,
                        value,
                        elem_ty,
                    } => MirSelectCase::Send {
                        chan: remap_operand(chan, rl),
                        value: remap_operand(value, rl),
                        elem_ty: *elem_ty,
                    },
                })
                .collect(),
            has_default: *has_default,
        },
        Rvalue::MacroIntrinsic { kind, args } => Rvalue::MacroIntrinsic {
            kind: *kind,
            args: args.iter().map(|o| remap_operand(o, rl)).collect(),
        },
        Rvalue::StdIntrinsic { kind, args } => Rvalue::StdIntrinsic {
            kind: *kind,
            args: args.iter().map(|o| remap_operand(o, rl)).collect(),
        },
    }
}

fn remap_stmt(stmt: &MirStmt, rl: impl Fn(LocalId) -> LocalId + Copy) -> MirStmt {
    match stmt {
        MirStmt::HeapAlloc { dst, layout } => MirStmt::HeapAlloc {
            dst: rl(*dst),
            layout: layout.clone(),
        },
        MirStmt::Assign { dst, rvalue } => MirStmt::Assign {
            dst: remap_place(dst, rl),
            rvalue: remap_rvalue(rvalue, rl),
        },
        MirStmt::MapSet {
            map,
            key,
            key_ty,
            val,
            val_ty,
        } => MirStmt::MapSet {
            map: remap_operand(map, rl),
            key: remap_operand(key, rl),
            key_ty: *key_ty,
            val: remap_operand(val, rl),
            val_ty: *val_ty,
        },
        MirStmt::MapDelete { map, key, key_ty } => MirStmt::MapDelete {
            map: remap_operand(map, rl),
            key: remap_operand(key, rl),
            key_ty: *key_ty,
        },
        MirStmt::GoSpawn {
            target,
            args,
            arg_tys,
        } => MirStmt::GoSpawn {
            target: match target {
                GoTarget::Direct(f) => GoTarget::Direct(*f),
                GoTarget::Dynamic {
                    receiver,
                    interface,
                    method_idx,
                } => GoTarget::Dynamic {
                    receiver: remap_operand(receiver, rl),
                    interface: *interface,
                    method_idx: *method_idx,
                },
                GoTarget::Indirect { callee, ret_ty } => GoTarget::Indirect {
                    callee: remap_operand(callee, rl),
                    ret_ty: *ret_ty,
                },
            },
            args: args.iter().map(|o| remap_operand(o, rl)).collect(),
            arg_tys: arg_tys.clone(),
        },
        MirStmt::ChanSend {
            chan,
            value,
            elem_ty,
        } => MirStmt::ChanSend {
            chan: remap_operand(chan, rl),
            value: remap_operand(value, rl),
            elem_ty: *elem_ty,
        },
        MirStmt::ChanClose { chan } => MirStmt::ChanClose {
            chan: remap_operand(chan, rl),
        },
        MirStmt::GcCollect => MirStmt::GcCollect,
        MirStmt::PanicLeave => MirStmt::PanicLeave,
        MirStmt::PanicRethrow => MirStmt::PanicRethrow,
        MirStmt::MacroIntrinsicVoid { kind, args } => MirStmt::MacroIntrinsicVoid {
            kind: *kind,
            args: args.iter().map(|o| remap_operand(o, rl)).collect(),
        },
        MirStmt::StdIntrinsicVoid { kind, args } => MirStmt::StdIntrinsicVoid {
            kind: *kind,
            args: args.iter().map(|o| remap_operand(o, rl)).collect(),
        },
    }
}

fn remap_terminator(
    term: &Terminator,
    rl: impl Fn(LocalId) -> LocalId + Copy,
    rb: impl Fn(BlockId) -> BlockId + Copy,
) -> Terminator {
    match term {
        Terminator::Goto(bb) => Terminator::Goto(rb(*bb)),
        Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } => Terminator::Branch {
            cond: remap_operand(cond, rl),
            then_bb: rb(*then_bb),
            else_bb: rb(*else_bb),
        },
        Terminator::Call {
            callee,
            args,
            dst,
            next,
        } => Terminator::Call {
            callee: *callee,
            args: args.iter().map(|o| remap_operand(o, rl)).collect(),
            dst: dst.map(rl),
            next: rb(*next),
        },
        Terminator::CallIndirect {
            callee,
            args,
            param_tys,
            ret_ty,
            dst,
            next,
        } => Terminator::CallIndirect {
            callee: remap_operand(callee, rl),
            args: args.iter().map(|o| remap_operand(o, rl)).collect(),
            param_tys: param_tys.clone(),
            ret_ty: *ret_ty,
            dst: dst.map(rl),
            next: rb(*next),
        },
        Terminator::VtableCall {
            receiver,
            interface,
            method_idx,
            args,
            dst,
            next,
        } => Terminator::VtableCall {
            receiver: remap_operand(receiver, rl),
            interface: *interface,
            method_idx: *method_idx,
            args: args.iter().map(|o| remap_operand(o, rl)).collect(),
            dst: dst.map(rl),
            next: rb(*next),
        },
        Terminator::PanicRaise { msg } => Terminator::PanicRaise {
            msg: remap_operand(msg, rl),
        },
        Terminator::Return(opt) => Terminator::Return(opt.as_ref().map(|o| remap_operand(o, rl))),
        Terminator::Unreachable => Terminator::Unreachable,
    }
}

// ---------------------------------------------------------------------------
// 2. Constant Folding & Algebraic Simplification
// ---------------------------------------------------------------------------

fn fold_constants(func: &mut MirFunction, types: &TypeArena, stats: &mut OptStats) {
    for bb in &mut func.blocks {
        for stmt in &mut bb.stmts {
            if let MirStmt::Assign { rvalue, .. } = stmt
                && let Some(folded) = try_fold_rvalue(rvalue, types)
            {
                *rvalue = folded;
                stats.constants_folded += 1;
            }
        }
        if let Terminator::Branch {
            cond: Operand::ConstBool(b),
            then_bb,
            else_bb,
        } = bb.term
        {
            bb.term = Terminator::Goto(if b { then_bb } else { else_bb });
            stats.constants_folded += 1;
        }
    }
}

fn int_bit_width(kind: &TyKind) -> Option<(u32, bool)> {
    match kind {
        TyKind::I8 => Some((8, false)),
        TyKind::I16 => Some((16, false)),
        TyKind::I32 => Some((32, false)),
        TyKind::I64 | TyKind::Int => Some((64, false)),
        TyKind::U8 => Some((8, true)),
        TyKind::U16 => Some((16, true)),
        TyKind::U32 => Some((32, true)),
        TyKind::U64 | TyKind::Uint => Some((64, true)),
        _ => None,
    }
}

fn mask_int(v: i64, ty: TyId, types: &TypeArena) -> i64 {
    match types.kind(ty) {
        TyKind::I8 => (v as i8) as i64,
        TyKind::I16 => (v as i16) as i64,
        TyKind::I32 => (v as i32) as i64,
        TyKind::U8 => (v as u8) as i64,
        TyKind::U16 => (v as u16) as i64,
        TyKind::U32 => (v as u32) as i64,
        _ => v,
    }
}

fn try_fold_rvalue(rvalue: &Rvalue, types: &TypeArena) -> Option<Rvalue> {
    match rvalue {
        Rvalue::Unary { op, operand } => match (op, operand) {
            (UnaryOp::Not, Operand::ConstBool(b)) => Some(Rvalue::Use(Operand::ConstBool(!b))),
            (UnaryOp::Neg, Operand::ConstInt(v, ty)) => {
                let res = mask_int(v.wrapping_neg(), *ty, types);
                Some(Rvalue::Use(Operand::ConstInt(res, *ty)))
            }
            (UnaryOp::BitNot, Operand::ConstInt(v, ty)) => {
                let res = mask_int(!v, *ty, types);
                Some(Rvalue::Use(Operand::ConstInt(res, *ty)))
            }
            (UnaryOp::Neg, Operand::ConstFloat(bits, ty)) => {
                let f = -f64::from_bits(*bits);
                Some(Rvalue::Use(Operand::ConstFloat(f.to_bits(), *ty)))
            }
            _ => None,
        },
        Rvalue::Binary { op, lhs, rhs } => match (lhs, rhs) {
            (Operand::ConstInt(a, ty), Operand::ConstInt(b, _)) => {
                let (width, unsigned) = int_bit_width(types.kind(*ty))?;
                let av = mask_int(*a, *ty, types);
                let bv = mask_int(*b, *ty, types);
                let au = av as u64;
                let bu = bv as u64;
                let out = match op {
                    BinaryOp::Add => {
                        Operand::ConstInt(mask_int(av.wrapping_add(bv), *ty, types), *ty)
                    }
                    BinaryOp::Sub => {
                        Operand::ConstInt(mask_int(av.wrapping_sub(bv), *ty, types), *ty)
                    }
                    BinaryOp::Mul => {
                        Operand::ConstInt(mask_int(av.wrapping_mul(bv), *ty, types), *ty)
                    }
                    BinaryOp::Div => {
                        if bv == 0 {
                            return None;
                        }
                        if unsigned {
                            Operand::ConstInt(mask_int((au / bu) as i64, *ty, types), *ty)
                        } else if av == i64::MIN && bv == -1 {
                            return None;
                        } else {
                            Operand::ConstInt(mask_int(av.wrapping_div(bv), *ty, types), *ty)
                        }
                    }
                    BinaryOp::Mod => {
                        if bv == 0 {
                            return None;
                        }
                        if unsigned {
                            Operand::ConstInt(mask_int((au % bu) as i64, *ty, types), *ty)
                        } else if av == i64::MIN && bv == -1 {
                            return None;
                        } else {
                            Operand::ConstInt(mask_int(av.wrapping_rem(bv), *ty, types), *ty)
                        }
                    }
                    BinaryOp::BitAnd => Operand::ConstInt(mask_int(av & bv, *ty, types), *ty),
                    BinaryOp::BitOr => Operand::ConstInt(mask_int(av | bv, *ty, types), *ty),
                    BinaryOp::BitXor => Operand::ConstInt(mask_int(av ^ bv, *ty, types), *ty),
                    BinaryOp::Shl => {
                        if bv < 0 || (bv as u32) >= width {
                            return None;
                        }
                        Operand::ConstInt(mask_int(av.wrapping_shl(bv as u32), *ty, types), *ty)
                    }
                    BinaryOp::Shr => {
                        if bv < 0 || (bv as u32) >= width {
                            return None;
                        }
                        let shifted = if unsigned {
                            (au.wrapping_shr(bv as u32)) as i64
                        } else {
                            av.wrapping_shr(bv as u32)
                        };
                        Operand::ConstInt(mask_int(shifted, *ty, types), *ty)
                    }
                    BinaryOp::Eq => Operand::ConstBool(av == bv),
                    BinaryOp::NotEq => Operand::ConstBool(av != bv),
                    BinaryOp::Lt => Operand::ConstBool(if unsigned { au < bu } else { av < bv }),
                    BinaryOp::LtEq => {
                        Operand::ConstBool(if unsigned { au <= bu } else { av <= bv })
                    }
                    BinaryOp::Gt => Operand::ConstBool(if unsigned { au > bu } else { av > bv }),
                    BinaryOp::GtEq => {
                        Operand::ConstBool(if unsigned { au >= bu } else { av >= bv })
                    }
                    BinaryOp::And | BinaryOp::Or => return None,
                };
                Some(Rvalue::Use(out))
            }
            (Operand::ConstFloat(a_bits, ty), Operand::ConstFloat(b_bits, _)) => {
                let a = f64::from_bits(*a_bits);
                let b = f64::from_bits(*b_bits);
                let out = match op {
                    BinaryOp::Add => Operand::ConstFloat((a + b).to_bits(), *ty),
                    BinaryOp::Sub => Operand::ConstFloat((a - b).to_bits(), *ty),
                    BinaryOp::Mul => Operand::ConstFloat((a * b).to_bits(), *ty),
                    BinaryOp::Div => Operand::ConstFloat((a / b).to_bits(), *ty),
                    BinaryOp::Eq => Operand::ConstBool(a == b),
                    BinaryOp::NotEq => Operand::ConstBool(a != b),
                    BinaryOp::Lt => Operand::ConstBool(a < b),
                    BinaryOp::LtEq => Operand::ConstBool(a <= b),
                    BinaryOp::Gt => Operand::ConstBool(a > b),
                    BinaryOp::GtEq => Operand::ConstBool(a >= b),
                    _ => return None,
                };
                Some(Rvalue::Use(out))
            }
            (Operand::ConstBool(a), Operand::ConstBool(b)) => {
                let out = match op {
                    BinaryOp::And => *a && *b,
                    BinaryOp::Or => *a || *b,
                    BinaryOp::Eq => a == b,
                    BinaryOp::NotEq => a != b,
                    _ => return None,
                };
                Some(Rvalue::Use(Operand::ConstBool(out)))
            }
            // Algebraic identities with a single constant operand (integers & bools only;
            // skip floats to preserve IEEE-754 signed-zero / NaN semantics).
            (x, Operand::ConstInt(0, _))
                if matches!(
                    op,
                    BinaryOp::Add
                        | BinaryOp::Sub
                        | BinaryOp::BitOr
                        | BinaryOp::BitXor
                        | BinaryOp::Shl
                        | BinaryOp::Shr
                ) =>
            {
                Some(Rvalue::Use(x.clone()))
            }
            (Operand::ConstInt(0, _), x)
                if matches!(op, BinaryOp::Add | BinaryOp::BitOr | BinaryOp::BitXor) =>
            {
                Some(Rvalue::Use(x.clone()))
            }
            (x, Operand::ConstInt(1, _)) if matches!(op, BinaryOp::Mul | BinaryOp::Div) => {
                Some(Rvalue::Use(x.clone()))
            }
            (Operand::ConstInt(1, _), x) if matches!(op, BinaryOp::Mul) => {
                Some(Rvalue::Use(x.clone()))
            }
            (x, Operand::ConstBool(true)) if matches!(op, BinaryOp::And) => {
                Some(Rvalue::Use(x.clone()))
            }
            (Operand::ConstBool(true), x) if matches!(op, BinaryOp::And) => {
                Some(Rvalue::Use(x.clone()))
            }
            (x, Operand::ConstBool(false)) if matches!(op, BinaryOp::Or) => {
                Some(Rvalue::Use(x.clone()))
            }
            (Operand::ConstBool(false), x) if matches!(op, BinaryOp::Or) => {
                Some(Rvalue::Use(x.clone()))
            }
            _ => None,
        },
        Rvalue::Cast {
            operand,
            src_ty,
            dst_ty,
        } => {
            if src_ty == dst_ty {
                return Some(Rvalue::Use(operand.clone()));
            }
            match operand {
                Operand::ConstInt(v, _) => {
                    let (_, src_unsigned) = int_bit_width(types.kind(*src_ty))?;
                    let src_val = mask_int(*v, *src_ty, types);
                    if int_bit_width(types.kind(*dst_ty)).is_some() {
                        Some(Rvalue::Use(Operand::ConstInt(
                            mask_int(src_val, *dst_ty, types),
                            *dst_ty,
                        )))
                    } else if matches!(types.kind(*dst_ty), TyKind::F32 | TyKind::F64) {
                        let f = if src_unsigned {
                            (src_val as u64) as f64
                        } else {
                            src_val as f64
                        };
                        let f = if matches!(types.kind(*dst_ty), TyKind::F32) {
                            (f as f32) as f64
                        } else {
                            f
                        };
                        Some(Rvalue::Use(Operand::ConstFloat(f.to_bits(), *dst_ty)))
                    } else {
                        None
                    }
                }
                Operand::ConstFloat(bits, _) => {
                    let f = f64::from_bits(*bits);
                    if !f.is_finite() {
                        return None;
                    }
                    if matches!(types.kind(*dst_ty), TyKind::F32) {
                        Some(Rvalue::Use(Operand::ConstFloat(
                            ((f as f32) as f64).to_bits(),
                            *dst_ty,
                        )))
                    } else if matches!(types.kind(*dst_ty), TyKind::F64) {
                        Some(Rvalue::Use(Operand::ConstFloat(f.to_bits(), *dst_ty)))
                    } else if let Some((_, dst_unsigned)) = int_bit_width(types.kind(*dst_ty)) {
                        let iv = if dst_unsigned {
                            (f as u64) as i64
                        } else {
                            f as i64
                        };
                        Some(Rvalue::Use(Operand::ConstInt(
                            mask_int(iv, *dst_ty, types),
                            *dst_ty,
                        )))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// 3. Copy & Constant Propagation (Global single-def + Intra-block)
// ---------------------------------------------------------------------------

fn propagate_copies(func: &mut MirFunction, stats: &mut OptStats) {
    let n = func.locals.len();
    let mut addr_taken = vec![false; n];
    let mut def_count = vec![0u32; n];

    for &pid in &func.params {
        def_count[pid.index()] += 1;
    }
    for &cid in &func.captures {
        def_count[cid.index()] += 1;
    }
    for (idx, local) in func.locals.iter().enumerate() {
        if local.storage != Storage::Register {
            addr_taken[idx] = true;
        }
    }

    for bb in &func.blocks {
        for stmt in &bb.stmts {
            match stmt {
                MirStmt::HeapAlloc { dst, .. } => {
                    addr_taken[dst.index()] = true;
                    def_count[dst.index()] += 1;
                }
                MirStmt::Assign { dst, rvalue } => {
                    def_count[dst.base.index()] += 1;
                    if let Rvalue::AddrOf(p) = rvalue {
                        addr_taken[p.base.index()] = true;
                    }
                    if let Rvalue::Select { cases, .. } = rvalue {
                        for c in cases {
                            if let MirSelectCase::Recv { dst: Some(lid), .. } = c {
                                def_count[lid.index()] += 1;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        match &bb.term {
            Terminator::Call { dst: Some(d), .. }
            | Terminator::CallIndirect { dst: Some(d), .. }
            | Terminator::VtableCall { dst: Some(d), .. } => {
                def_count[d.index()] += 1;
            }
            _ => {}
        }
    }

    // Phase A: Global single-def constant & immutable-register copy propagation.
    let mut global_repl: HashMap<LocalId, Operand> = HashMap::new();
    for bb in &func.blocks {
        for stmt in &bb.stmts {
            if let MirStmt::Assign {
                dst: Place { base, projections },
                rvalue: Rvalue::Use(src_op),
            } = stmt
                && projections.is_empty()
                && !addr_taken[base.index()]
                && def_count[base.index()] == 1
            {
                match src_op {
                    Operand::ConstInt(_, _) | Operand::ConstFloat(_, _) | Operand::ConstBool(_) => {
                        global_repl.insert(*base, src_op.clone());
                    }
                    Operand::Place(Place {
                        base: src_lid,
                        projections: src_proj,
                    }) if src_proj.is_empty()
                        && *src_lid != *base
                        && !addr_taken[src_lid.index()]
                        && def_count[src_lid.index()] == 1
                        && func.panic_unwind_bb.is_none() =>
                    {
                        global_repl.insert(*base, src_op.clone());
                    }
                    _ => {}
                }
            }
        }
    }

    // Resolve chains in `global_repl` (`a -> b -> c` => `a -> c`).
    let keys: Vec<LocalId> = global_repl.keys().copied().collect();
    for k in keys {
        let mut cur = global_repl[&k].clone();
        for _ in 0..8 {
            if let Operand::Place(Place { base, projections }) = &cur
                && projections.is_empty()
                && let Some(next) = global_repl.get(base)
            {
                cur = next.clone();
            } else {
                break;
            }
        }
        global_repl.insert(k, cur);
    }

    if !global_repl.is_empty() {
        for bb in &mut func.blocks {
            for stmt in &mut bb.stmts {
                stats.copies_propagated += rewrite_stmt_reads(stmt, &global_repl);
            }
            stats.copies_propagated += rewrite_term_reads(&mut bb.term, &global_repl);
        }
    }

    // Phase B: Intra-block copy/constant propagation (skip in panic-unwind functions for
    // strict safety around `setjmp`/`longjmp` defer state flags).
    if func.panic_unwind_bb.is_some() {
        return;
    }

    for bb in &mut func.blocks {
        let mut avail: HashMap<LocalId, Operand> = HashMap::new();
        for stmt in &mut bb.stmts {
            if !avail.is_empty() {
                stats.copies_propagated += rewrite_stmt_reads(stmt, &avail);
            }
            match stmt {
                MirStmt::Assign { dst, rvalue } => {
                    let target_lid = dst.base;
                    if dst.projections.is_empty() {
                        invalidate_local(&mut avail, target_lid);
                        if !addr_taken[target_lid.index()]
                            && let Rvalue::Use(src_op) = rvalue
                        {
                            match src_op {
                                Operand::ConstInt(_, _)
                                | Operand::ConstFloat(_, _)
                                | Operand::ConstBool(_) => {
                                    avail.insert(target_lid, src_op.clone());
                                }
                                Operand::Place(Place {
                                    base: src_lid,
                                    projections,
                                }) if projections.is_empty()
                                    && *src_lid != target_lid
                                    && !addr_taken[src_lid.index()] =>
                                {
                                    avail.insert(target_lid, src_op.clone());
                                }
                                _ => {}
                            }
                        }
                    } else {
                        invalidate_local(&mut avail, target_lid);
                    }
                    if let Rvalue::Select { cases, .. } = rvalue {
                        for c in cases {
                            if let MirSelectCase::Recv { dst: Some(lid), .. } = c {
                                invalidate_local(&mut avail, *lid);
                            }
                        }
                    }
                }
                MirStmt::HeapAlloc { dst, .. } => {
                    invalidate_local(&mut avail, *dst);
                }
                _ => {}
            }
        }
        if !avail.is_empty() {
            stats.copies_propagated += rewrite_term_reads(&mut bb.term, &avail);
        }
    }
}

fn invalidate_local(avail: &mut HashMap<LocalId, Operand>, lid: LocalId) {
    avail.remove(&lid);
    avail.retain(|_, v| !matches!(v, Operand::Place(p) if p.base == lid));
}

fn rewrite_place_indices(p: &mut Place, repl: &HashMap<LocalId, Operand>) -> usize {
    let mut changed = 0;
    for proj in &mut p.projections {
        if let Projection::Index(idx) = proj
            && let Some(Operand::Place(Place { base, projections })) = repl.get(idx)
            && projections.is_empty()
            && *base != *idx
        {
            *idx = *base;
            changed += 1;
        }
    }
    changed
}

fn rewrite_operand(op: &mut Operand, repl: &HashMap<LocalId, Operand>) -> usize {
    match op {
        Operand::Place(p) => {
            if p.projections.is_empty() {
                if let Some(replacement) = repl.get(&p.base) {
                    *op = replacement.clone();
                    return 1;
                }
                0
            } else {
                let mut changed = rewrite_place_indices(p, repl);
                if let Some(Operand::Place(Place { base, projections })) = repl.get(&p.base)
                    && projections.is_empty()
                    && *base != p.base
                {
                    p.base = *base;
                    changed += 1;
                }
                changed
            }
        }
        Operand::ConstInt(_, _) | Operand::ConstFloat(_, _) | Operand::ConstBool(_) => 0,
    }
}

fn rewrite_rvalue(rv: &mut Rvalue, repl: &HashMap<LocalId, Operand>) -> usize {
    match rv {
        Rvalue::Use(op) | Rvalue::EnumTag(op) => rewrite_operand(op, repl),
        Rvalue::ZeroInit
        | Rvalue::MakeFnValue { .. }
        | Rvalue::Recover
        | Rvalue::StrLit(_)
        | Rvalue::MapNew { .. } => 0,
        Rvalue::Unary { operand, .. } | Rvalue::Cast { operand, .. } => {
            rewrite_operand(operand, repl)
        }
        Rvalue::Binary { lhs, rhs, .. }
        | Rvalue::StrConcat { lhs, rhs }
        | Rvalue::StrEq { lhs, rhs, .. } => rewrite_operand(lhs, repl) + rewrite_operand(rhs, repl),
        Rvalue::AddrOf(p) => rewrite_place_indices(p, repl),
        Rvalue::Aggregate(ops)
        | Rvalue::EnumInit { fields: ops, .. }
        | Rvalue::MakeClosure { captures: ops, .. }
        | Rvalue::MacroIntrinsic { args: ops, .. }
        | Rvalue::StdIntrinsic { args: ops, .. } => {
            ops.iter_mut().map(|o| rewrite_operand(o, repl)).sum()
        }
        Rvalue::MakeInterface { value, .. } => rewrite_operand(value, repl),
        Rvalue::StrIndex { base, index } => {
            rewrite_operand(base, repl) + rewrite_operand(index, repl)
        }
        Rvalue::SliceAlloc { cap, .. } | Rvalue::ChanNew { cap, .. } => rewrite_operand(cap, repl),
        Rvalue::SliceAppend { slice, elem, .. } => {
            rewrite_operand(slice, repl) + rewrite_operand(elem, repl)
        }
        Rvalue::SliceSub {
            base, low, high, ..
        } => {
            let mut n = rewrite_operand(base, repl);
            if let Some(lo) = low {
                n += rewrite_operand(lo, repl);
            }
            if let Some(hi) = high {
                n += rewrite_operand(hi, repl);
            }
            n
        }
        Rvalue::Len { target, .. } | Rvalue::Cap { target, .. } => rewrite_operand(target, repl),
        Rvalue::MapGet { map, key, .. } => rewrite_operand(map, repl) + rewrite_operand(key, repl),
        Rvalue::ChanRecv { chan, .. } => rewrite_operand(chan, repl),
        Rvalue::Select { cases, .. } => cases
            .iter_mut()
            .map(|c| match c {
                MirSelectCase::Recv { chan, .. } => rewrite_operand(chan, repl),
                MirSelectCase::Send { chan, value, .. } => {
                    rewrite_operand(chan, repl) + rewrite_operand(value, repl)
                }
            })
            .sum(),
    }
}

fn rewrite_stmt_reads(stmt: &mut MirStmt, repl: &HashMap<LocalId, Operand>) -> usize {
    match stmt {
        MirStmt::Assign { dst, rvalue } => {
            let mut n = rewrite_place_indices(dst, repl);
            if !dst.projections.is_empty()
                && let Some(Operand::Place(Place { base, projections })) = repl.get(&dst.base)
                && projections.is_empty()
                && *base != dst.base
            {
                dst.base = *base;
                n += 1;
            }
            n + rewrite_rvalue(rvalue, repl)
        }
        MirStmt::MapSet { map, key, val, .. } => {
            rewrite_operand(map, repl) + rewrite_operand(key, repl) + rewrite_operand(val, repl)
        }
        MirStmt::MapDelete { map, key, .. } => {
            rewrite_operand(map, repl) + rewrite_operand(key, repl)
        }
        MirStmt::GoSpawn { target, args, .. } => {
            let mut n = match target {
                GoTarget::Direct(_) => 0,
                GoTarget::Dynamic { receiver, .. } => rewrite_operand(receiver, repl),
                GoTarget::Indirect { callee, .. } => rewrite_operand(callee, repl),
            };
            for a in args {
                n += rewrite_operand(a, repl);
            }
            n
        }
        MirStmt::ChanSend { chan, value, .. } => {
            rewrite_operand(chan, repl) + rewrite_operand(value, repl)
        }
        MirStmt::ChanClose { chan } => rewrite_operand(chan, repl),
        MirStmt::MacroIntrinsicVoid { args, .. } | MirStmt::StdIntrinsicVoid { args, .. } => {
            args.iter_mut().map(|a| rewrite_operand(a, repl)).sum()
        }
        MirStmt::HeapAlloc { .. }
        | MirStmt::GcCollect
        | MirStmt::PanicLeave
        | MirStmt::PanicRethrow => 0,
    }
}

fn rewrite_term_reads(term: &mut Terminator, repl: &HashMap<LocalId, Operand>) -> usize {
    match term {
        Terminator::Branch { cond, .. } => rewrite_operand(cond, repl),
        Terminator::Call { args, .. } => args.iter_mut().map(|a| rewrite_operand(a, repl)).sum(),
        Terminator::CallIndirect { callee, args, .. } => {
            rewrite_operand(callee, repl)
                + args
                    .iter_mut()
                    .map(|a| rewrite_operand(a, repl))
                    .sum::<usize>()
        }
        Terminator::VtableCall { receiver, args, .. } => {
            rewrite_operand(receiver, repl)
                + args
                    .iter_mut()
                    .map(|a| rewrite_operand(a, repl))
                    .sum::<usize>()
        }
        Terminator::PanicRaise { msg } => rewrite_operand(msg, repl),
        Terminator::Return(Some(op)) => rewrite_operand(op, repl),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => 0,
    }
}

// ---------------------------------------------------------------------------
// 4. Dead Code Elimination & CFG Simplification
// ---------------------------------------------------------------------------

fn eliminate_dead_code(func: &mut MirFunction, stats: &mut OptStats) {
    // Pass 4a: Thread empty jump-only blocks, prune unreachable blocks, and merge linear chains.
    thread_empty_jumps(func);
    prune_unreachable_blocks(func, stats);
    if merge_linear_blocks(func) {
        prune_unreachable_blocks(func, stats);
    }

    // Pass 4b: Remove dead pure assignments to unread locals (iterated until fixed point).
    loop {
        let used = collect_used_locals(func);
        let mut removed = 0usize;
        for bb in &mut func.blocks {
            bb.stmts.retain(|stmt| {
                let MirStmt::Assign { dst, rvalue } = stmt else {
                    return true;
                };
                if !dst.projections.is_empty() {
                    return true;
                }
                // Drop trivial self-copies `%x = %x`.
                if let Rvalue::Use(Operand::Place(Place { base, projections })) = rvalue
                    && projections.is_empty()
                    && *base == dst.base
                {
                    removed += 1;
                    return false;
                }
                if !used[dst.base.index()]
                    && func.locals[dst.base.index()].storage != Storage::Heap
                    && is_pure_rvalue(rvalue)
                {
                    removed += 1;
                    return false;
                }
                true
            });
        }
        stats.dead_stmts_removed += removed;
        if removed == 0 {
            break;
        }
    }
}

fn merge_linear_blocks(func: &mut MirFunction) -> bool {
    let mut merged_any = false;
    loop {
        let n = func.blocks.len();
        let mut preds = vec![0usize; n];
        preds[0] = 1; // Entry block is never merged away.
        if let Some(u) = func.panic_unwind_bb {
            preds[u.index()] += 1;
        }
        for bb in &func.blocks {
            match bb.term {
                Terminator::Goto(t) => preds[t.index()] += 1,
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    preds[then_bb.index()] += 1;
                    preds[else_bb.index()] += 1;
                }
                Terminator::Call { next, .. }
                | Terminator::CallIndirect { next, .. }
                | Terminator::VtableCall { next, .. } => preds[next.index()] += 1,
                Terminator::PanicRaise { .. } | Terminator::Return(_) | Terminator::Unreachable => {
                }
            }
        }

        let mut merged_round = false;
        for u in 0..n {
            if let Terminator::Goto(v) = func.blocks[u].term {
                let vi = v.index();
                if vi != u && preds[vi] == 1 && func.panic_unwind_bb != Some(v) {
                    let mut v_stmts = std::mem::take(&mut func.blocks[vi].stmts);
                    let v_term =
                        std::mem::replace(&mut func.blocks[vi].term, Terminator::Unreachable);
                    func.blocks[u].stmts.append(&mut v_stmts);
                    func.blocks[u].term = v_term;
                    merged_round = true;
                    merged_any = true;
                    break;
                }
            }
        }
        if !merged_round {
            break;
        }
    }
    merged_any
}

fn thread_empty_jumps(func: &mut MirFunction) {
    let n = func.blocks.len();
    let mut redirect: Vec<BlockId> = (0..n).map(|i| BlockId(i as u32)).collect();
    for (i, bb) in func.blocks.iter().enumerate() {
        if i == 0 || func.panic_unwind_bb == Some(BlockId(i as u32)) {
            continue;
        }
        if bb.stmts.is_empty()
            && let Terminator::Goto(target) = bb.term
            && target.index() != i
        {
            redirect[i] = target;
        }
    }

    let resolve = |mut b: BlockId| -> BlockId {
        for _ in 0..n {
            let next = redirect[b.index()];
            if next == b {
                break;
            }
            b = next;
        }
        b
    };

    for bb in &mut func.blocks {
        match &mut bb.term {
            Terminator::Goto(t) => *t = resolve(*t),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                *then_bb = resolve(*then_bb);
                *else_bb = resolve(*else_bb);
                if then_bb == else_bb {
                    bb.term = Terminator::Goto(*then_bb);
                }
            }
            Terminator::Call { next, .. }
            | Terminator::CallIndirect { next, .. }
            | Terminator::VtableCall { next, .. } => {
                *next = resolve(*next);
            }
            Terminator::PanicRaise { .. } | Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }
}

fn prune_unreachable_blocks(func: &mut MirFunction, stats: &mut OptStats) {
    let n = func.blocks.len();
    if n <= 1 {
        return;
    }
    let mut reachable = vec![false; n];
    let mut queue = VecDeque::new();
    reachable[0] = true;
    queue.push_back(0usize);
    if let Some(unwind_bb) = func.panic_unwind_bb
        && !reachable[unwind_bb.index()]
    {
        reachable[unwind_bb.index()] = true;
        queue.push_back(unwind_bb.index());
    }

    while let Some(u) = queue.pop_front() {
        let mut visit = |target: BlockId| {
            let idx = target.index();
            if idx < n && !reachable[idx] {
                reachable[idx] = true;
                queue.push_back(idx);
            }
        };
        match func.blocks[u].term {
            Terminator::Goto(t) => visit(t),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                visit(then_bb);
                visit(else_bb);
            }
            Terminator::Call { next, .. }
            | Terminator::CallIndirect { next, .. }
            | Terminator::VtableCall { next, .. } => visit(next),
            Terminator::PanicRaise { .. } | Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }

    let kept_count = reachable.iter().filter(|&&r| r).count();
    if kept_count == n {
        return;
    }

    let mut remap = vec![BlockId(0); n];
    let mut new_blocks = Vec::with_capacity(kept_count);
    for (old_idx, bb) in func.blocks.drain(..).enumerate() {
        if reachable[old_idx] {
            let new_idx = new_blocks.len() as u32;
            remap[old_idx] = BlockId(new_idx);
            new_blocks.push(bb);
        }
    }
    stats.blocks_removed += n - new_blocks.len();

    for bb in &mut new_blocks {
        match &mut bb.term {
            Terminator::Goto(t) => *t = remap[t.index()],
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                *then_bb = remap[then_bb.index()];
                *else_bb = remap[else_bb.index()];
            }
            Terminator::Call { next, .. }
            | Terminator::CallIndirect { next, .. }
            | Terminator::VtableCall { next, .. } => *next = remap[next.index()],
            Terminator::PanicRaise { .. } | Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }
    if let Some(u) = func.panic_unwind_bb {
        func.panic_unwind_bb = Some(remap[u.index()]);
    }
    func.blocks = new_blocks;
}

fn collect_used_locals(func: &MirFunction) -> Vec<bool> {
    let mut used = vec![false; func.locals.len()];
    let mark_place = |p: &Place, mark_base: bool, used: &mut [bool]| {
        if mark_base {
            used[p.base.index()] = true;
        }
        for proj in &p.projections {
            if let Projection::Index(idx) = proj {
                used[idx.index()] = true;
            }
        }
    };
    let mark_op = |op: &Operand, used: &mut [bool]| {
        if let Operand::Place(p) = op {
            used[p.base.index()] = true;
            for proj in &p.projections {
                if let Projection::Index(idx) = proj {
                    used[idx.index()] = true;
                }
            }
        }
    };

    for bb in &func.blocks {
        for stmt in &bb.stmts {
            match stmt {
                MirStmt::HeapAlloc { .. }
                | MirStmt::GcCollect
                | MirStmt::PanicLeave
                | MirStmt::PanicRethrow => {}
                MirStmt::Assign { dst, rvalue } => {
                    // Writing through projections (`x.f = v`, `*x = v`, `x[i] = v`) reads `x` and `i`.
                    mark_place(dst, !dst.projections.is_empty(), &mut used);
                    mark_rvalue_reads(rvalue, &mut used);
                }
                MirStmt::MapSet { map, key, val, .. } => {
                    mark_op(map, &mut used);
                    mark_op(key, &mut used);
                    mark_op(val, &mut used);
                }
                MirStmt::MapDelete { map, key, .. } => {
                    mark_op(map, &mut used);
                    mark_op(key, &mut used);
                }
                MirStmt::GoSpawn { target, args, .. } => {
                    match target {
                        GoTarget::Direct(_) => {}
                        GoTarget::Dynamic { receiver, .. } => mark_op(receiver, &mut used),
                        GoTarget::Indirect { callee, .. } => mark_op(callee, &mut used),
                    }
                    for a in args {
                        mark_op(a, &mut used);
                    }
                }
                MirStmt::ChanSend { chan, value, .. } => {
                    mark_op(chan, &mut used);
                    mark_op(value, &mut used);
                }
                MirStmt::ChanClose { chan } => mark_op(chan, &mut used),
                MirStmt::MacroIntrinsicVoid { args, .. }
                | MirStmt::StdIntrinsicVoid { args, .. } => {
                    for a in args {
                        mark_op(a, &mut used);
                    }
                }
            }
        }
        match &bb.term {
            Terminator::Branch { cond, .. } => mark_op(cond, &mut used),
            Terminator::Call { args, .. } => {
                for a in args {
                    mark_op(a, &mut used);
                }
            }
            Terminator::CallIndirect { callee, args, .. } => {
                mark_op(callee, &mut used);
                for a in args {
                    mark_op(a, &mut used);
                }
            }
            Terminator::VtableCall { receiver, args, .. } => {
                mark_op(receiver, &mut used);
                for a in args {
                    mark_op(a, &mut used);
                }
            }
            Terminator::PanicRaise { msg } => mark_op(msg, &mut used),
            Terminator::Return(Some(op)) => mark_op(op, &mut used),
            Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
        }
    }

    // Keep any address-taken local considered used so its initial value is never dropped.
    let mut addr_taken = HashSet::new();
    for bb in &func.blocks {
        for stmt in &bb.stmts {
            if let MirStmt::Assign {
                rvalue: Rvalue::AddrOf(p),
                ..
            } = stmt
            {
                addr_taken.insert(p.base);
            }
        }
    }
    for lid in addr_taken {
        used[lid.index()] = true;
    }
    used
}

fn mark_rvalue_reads(rv: &Rvalue, used: &mut [bool]) {
    let mut mark_op = |op: &Operand| {
        if let Operand::Place(p) = op {
            used[p.base.index()] = true;
            for proj in &p.projections {
                if let Projection::Index(idx) = proj {
                    used[idx.index()] = true;
                }
            }
        }
    };
    match rv {
        Rvalue::Use(op) | Rvalue::EnumTag(op) => mark_op(op),
        Rvalue::ZeroInit
        | Rvalue::MakeFnValue { .. }
        | Rvalue::Recover
        | Rvalue::StrLit(_)
        | Rvalue::MapNew { .. } => {}
        Rvalue::Unary { operand, .. } | Rvalue::Cast { operand, .. } => mark_op(operand),
        Rvalue::Binary { lhs, rhs, .. }
        | Rvalue::StrConcat { lhs, rhs }
        | Rvalue::StrEq { lhs, rhs, .. } => {
            mark_op(lhs);
            mark_op(rhs);
        }
        Rvalue::AddrOf(p) => {
            used[p.base.index()] = true;
            for proj in &p.projections {
                if let Projection::Index(idx) = proj {
                    used[idx.index()] = true;
                }
            }
        }
        Rvalue::Aggregate(ops)
        | Rvalue::EnumInit { fields: ops, .. }
        | Rvalue::MakeClosure { captures: ops, .. }
        | Rvalue::MacroIntrinsic { args: ops, .. }
        | Rvalue::StdIntrinsic { args: ops, .. } => {
            for o in ops {
                mark_op(o);
            }
        }
        Rvalue::MakeInterface { value, .. } => mark_op(value),
        Rvalue::StrIndex { base, index } => {
            mark_op(base);
            mark_op(index);
        }
        Rvalue::SliceAlloc { cap, .. } | Rvalue::ChanNew { cap, .. } => mark_op(cap),
        Rvalue::SliceAppend { slice, elem, .. } => {
            mark_op(slice);
            mark_op(elem);
        }
        Rvalue::SliceSub {
            base, low, high, ..
        } => {
            mark_op(base);
            if let Some(lo) = low {
                mark_op(lo);
            }
            if let Some(hi) = high {
                mark_op(hi);
            }
        }
        Rvalue::Len { target, .. } | Rvalue::Cap { target, .. } => mark_op(target),
        Rvalue::MapGet { map, key, .. } => {
            mark_op(map);
            mark_op(key);
        }
        Rvalue::ChanRecv { chan, .. } => mark_op(chan),
        Rvalue::Select { cases, .. } => {
            for c in cases {
                match c {
                    MirSelectCase::Recv { chan, .. } => mark_op(chan),
                    MirSelectCase::Send { chan, value, .. } => {
                        mark_op(chan);
                        mark_op(value);
                    }
                }
            }
        }
    }
}

fn is_pure_operand(op: &Operand) -> bool {
    match op {
        Operand::Place(p) => !p
            .projections
            .iter()
            .any(|proj| matches!(proj, Projection::Deref | Projection::Index(_))),
        Operand::ConstInt(_, _) | Operand::ConstFloat(_, _) | Operand::ConstBool(_) => true,
    }
}

fn is_pure_rvalue(rv: &Rvalue) -> bool {
    match rv {
        Rvalue::Use(op) | Rvalue::EnumTag(op) => is_pure_operand(op),
        Rvalue::ZeroInit | Rvalue::MakeFnValue { .. } | Rvalue::StrLit(_) => true,
        Rvalue::Unary { operand, .. } | Rvalue::Cast { operand, .. } => is_pure_operand(operand),
        Rvalue::Binary { op, lhs, rhs } => {
            if matches!(op, BinaryOp::Div | BinaryOp::Mod)
                && !matches!(rhs, Operand::ConstInt(v, _) if *v != 0)
            {
                return false;
            }
            is_pure_operand(lhs) && is_pure_operand(rhs)
        }
        Rvalue::AddrOf(p) => !p
            .projections
            .iter()
            .any(|proj| matches!(proj, Projection::Deref | Projection::Index(_))),
        Rvalue::Aggregate(ops) | Rvalue::EnumInit { fields: ops, .. } => {
            ops.iter().all(is_pure_operand)
        }
        Rvalue::Len { target, .. } | Rvalue::Cap { target, .. } => is_pure_operand(target),
        _ => false,
    }
}
