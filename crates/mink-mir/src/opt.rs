//! MIR optimization passes:
//! - Small function inlining (non-recursive, panic-free leaf/helper functions)
//! - Constant folding, algebraic simplification, and constant branch folding
//! - Global single-def and intra-block copy/constant propagation
//! - Dead code elimination (dead pure assignments, empty jump threading, unreachable blocks)

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::str::FromStr;

use mink_ast::{BinaryOp, UnaryOp};
use mink_mono::MonoFuncId;
use mink_span::Span;
use mink_types::{LocalId, Storage, TyId, TyKind, TypeArena};

use crate::{
    BasicBlock, BlockId, GoTarget, MirFunction, MirLocal, MirPackage, MirSelectCase, MirStmt,
    Operand, Place, PlaceBase, Projection, Rvalue, Terminator,
};
#[cfg(debug_assertions)]
use crate::{assert_func_spans_valid, assert_package_spans_valid};

/// Compiler optimization level controlling both MIR and Cranelift pipelines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum OptLevel {
    /// No MIR optimizations and Cranelift `opt_level = "none"` (dev default).
    #[default]
    O0,
    /// Per-function MIR cleanup (const-fold, copy-prop, DCE; no inlining)
    /// and Cranelift `"speed"` without LICM / alias analysis.
    O1,
    /// Full speed optimization (`--release` / `-O2`): 2 rounds of intra-package
    /// small-function inlining + fold/prop/DCE and Cranelift `"speed"` with LICM & alias analysis.
    O2,
    /// Size-oriented optimization (`-Os`): 1 round of tiny 1-block / <=4-stmt
    /// intra-package wrapper inlining + fold/prop/DCE and Cranelift `"speed_and_size"`.
    Os,
}

impl OptLevel {
    /// Canonical short CLI flag string (`"0"`, `"1"`, `"2"`, `"s"`).
    pub const fn as_flag_str(self) -> &'static str {
        match self {
            Self::O0 => "0",
            Self::O1 => "1",
            Self::O2 => "2",
            Self::Os => "s",
        }
    }

    /// Corresponding Cranelift `opt_level` setting value (`"none"`, `"speed"`, `"speed_and_size"`).
    pub const fn cranelift_opt_level(self) -> &'static str {
        match self {
            Self::O0 => "none",
            Self::O1 | Self::O2 => "speed",
            Self::Os => "speed_and_size",
        }
    }

    /// Default CLI debug-info policy: enabled for `O0`/`O1`, disabled for `--release`/`O2`/`Os`.
    pub const fn default_debug_info(self) -> bool {
        matches!(self, Self::O0 | Self::O1)
    }
}

impl fmt::Display for OptLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::O0 => "O0",
            Self::O1 => "O1",
            Self::O2 => "O2",
            Self::Os => "Os",
        })
    }
}

impl FromStr for OptLevel {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "0" | "O0" | "o0" | "none" => Ok(Self::O0),
            "1" | "O1" | "o1" => Ok(Self::O1),
            "2" | "O2" | "o2" | "speed" => Ok(Self::O2),
            "s" | "S" | "Os" | "os" | "size" => Ok(Self::Os),
            other => Err(format!(
                "invalid optimization level `{other}` (expected `0`, `1`, `2`, or `s`)"
            )),
        }
    }
}

/// Summary counters collected across an optimization pass over a [`MirPackage`].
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

/// Runs Mink's full (`OptLevel::O2`) MIR optimization pipeline over every function in `pkg`.
pub fn optimize_package(pkg: &mut MirPackage) -> OptStats {
    optimize_package_with_level(pkg, OptLevel::O2)
}

/// Runs Mink's MIR optimization pipeline over `pkg` at the specified [`OptLevel`].
pub fn optimize_package_with_level(pkg: &mut MirPackage, level: OptLevel) -> OptStats {
    if level == OptLevel::O0 {
        #[cfg(debug_assertions)]
        assert_package_spans_valid(pkg);
        return OptStats::default();
    }

    let mut stats = OptStats::default();

    // Pre-simplify functions before measuring inline eligibility so trivial helpers shrink first.
    for func in &mut pkg.functions {
        optimize_function(func, &pkg.types, &mut stats);
    }
    #[cfg(debug_assertions)]
    assert_package_spans_valid(pkg);

    let (inline_rounds, max_blocks, max_stmts) = match level {
        OptLevel::O0 => unreachable!(),
        OptLevel::O1 => (0, 0, 0),
        OptLevel::O2 => (2, MAX_INLINE_BLOCKS, MAX_INLINE_STMTS),
        OptLevel::Os => (1, MAX_SIZE_INLINE_BLOCKS, MAX_SIZE_INLINE_STMTS),
    };

    for _ in 0..inline_rounds {
        let before = stats.inlined_calls;
        inline_small_functions_with_limits(pkg, &mut stats, max_blocks, max_stmts);
        if stats.inlined_calls == before {
            break;
        }
        for func in &mut pkg.functions {
            optimize_function(func, &pkg.types, &mut stats);
        }
        #[cfg(debug_assertions)]
        assert_package_spans_valid(pkg);
    }

    stats
}

fn optimize_function(func: &mut MirFunction, types: &TypeArena, stats: &mut OptStats) {
    for _ in 0..4 {
        let before = stats.total_changes();
        fold_constants(func, types, stats);
        propagate_copies(func, stats);
        eliminate_dead_code(func, stats);
        #[cfg(debug_assertions)]
        assert_func_spans_valid(func);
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
const MAX_SIZE_INLINE_BLOCKS: usize = 1;
const MAX_SIZE_INLINE_STMTS: usize = 4;
const MAX_CALLER_BLOCKS: usize = 128;
const MAX_INLINES_PER_CALLER: usize = 6;

fn inline_small_functions_with_limits(
    pkg: &mut MirPackage,
    stats: &mut OptStats,
    max_blocks: usize,
    max_stmts: usize,
) {
    let n = pkg.functions.len();
    let in_cycle = find_recursive_functions(&pkg.functions);
    let panics = find_panicking_functions(&pkg.functions);
    let eligible: Vec<bool> = (0..n)
        .map(|i| {
            !in_cycle[i]
                && !panics[i]
                && is_inline_candidate(&pkg.functions[i], pkg.pkg_init, max_blocks, max_stmts)
        })
        .collect();

    for caller_idx in 0..n {
        // Never inline cross-package helpers into synthetic `__mink_pkg_init` (lives in `entry` CGU).
        if pkg.pkg_init == Some(pkg.functions[caller_idx].id) {
            continue;
        }
        let caller_pkg = pkg.functions[caller_idx].pkg;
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
                    let callee_pkg = pkg.functions[cidx].pkg;
                    let callee_is_std = pkg
                        .pkg_import_paths
                        .get(callee_pkg.index())
                        .is_some_and(|p| p.starts_with("std/"));
                    // Allow intra-package and immutable `std/*` wrapper inlining while keeping
                    // cross-user-package calls out-of-line so editing a small helper in one
                    // user package keeps caller CGUs as cache hits.
                    if cidx != caller_idx
                        && eligible[cidx]
                        && (callee_pkg == caller_pkg || callee_is_std)
                    {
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

/// Identifies functions that directly or transitively (via direct `Terminator::Call`)
/// may trigger a Mink panic, so inlining never erases call stack frames leading to a panic.
fn find_panicking_functions(functions: &[MirFunction]) -> Vec<bool> {
    let n = functions.len();
    let mut panics = vec![false; n];
    let mut callers: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut worklist = VecDeque::new();

    for (i, func) in functions.iter().enumerate() {
        let mut direct_panic = false;
        for bb in &func.blocks {
            for stmt in &bb.stmts {
                match stmt {
                    MirStmt::ChanSend { .. } | MirStmt::ChanClose { .. } => {
                        direct_panic = true;
                    }
                    MirStmt::Assign {
                        rvalue: Rvalue::SliceSub { .. } | Rvalue::StrIndex { .. },
                        ..
                    } => {
                        direct_panic = true;
                    }
                    MirStmt::Assign {
                        rvalue: Rvalue::Select { cases, .. },
                        ..
                    } if cases
                        .iter()
                        .any(|c| matches!(c, MirSelectCase::Send { .. })) =>
                    {
                        direct_panic = true;
                    }
                    MirStmt::Assign {
                        rvalue: Rvalue::ChanNew { cap, .. } | Rvalue::SliceAlloc { cap, .. },
                        ..
                    } if !matches!(cap, Operand::ConstInt(v, _) if *v >= 0) => {
                        direct_panic = true;
                    }
                    _ => {}
                }
            }
            match &bb.term {
                Terminator::PanicRaise { .. } => {
                    direct_panic = true;
                }
                Terminator::Call { callee, .. } => {
                    callers[callee.index()].push(i);
                }
                _ => {}
            }
        }
        if direct_panic {
            panics[i] = true;
            worklist.push_back(i);
        }
    }

    while let Some(callee_idx) = worklist.pop_front() {
        for &caller_idx in &callers[callee_idx] {
            if !panics[caller_idx] {
                panics[caller_idx] = true;
                worklist.push_back(caller_idx);
            }
        }
    }

    panics
}

fn is_inline_candidate(
    func: &MirFunction,
    pkg_init: Option<MonoFuncId>,
    max_blocks: usize,
    max_stmts: usize,
) -> bool {
    if func.name == "main"
        || pkg_init == Some(func.id)
        || func.is_closure
        || func.panic_unwind_bb.is_some()
    {
        return false;
    }
    if func.locals.iter().any(|l| l.storage == Storage::Heap) {
        return false;
    }
    if func.blocks.is_empty() || func.blocks.len() > max_blocks {
        return false;
    }
    let mut stmt_count = 0usize;
    for bb in &func.blocks {
        stmt_count += bb.stmts.len();
        if stmt_count > max_stmts {
            return false;
        }
        for stmt in &bb.stmts {
            match stmt {
                MirStmt::HeapAlloc { .. }
                | MirStmt::PanicLeave
                | MirStmt::PanicRethrow
                | MirStmt::GoSpawn { .. }
                | MirStmt::RegisterGlobal { .. } => return false,
                MirStmt::Assign {
                    rvalue: Rvalue::Recover,
                    ..
                } => return false,
                _ => {}
            }
        }
        if matches!(
            bb.term,
            Terminator::PanicRaise { .. } | Terminator::CallExtern { .. }
        ) {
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

    let call_span = caller.blocks[call_bb].term_span;

    // Bind callee parameters in the caller's call block before jumping to cloned `bb0`.
    for (&param_lid, arg_op) in callee.params.iter().zip(args) {
        caller.blocks[call_bb].stmts.push(MirStmt::Assign {
            dst: Place::local(remap_local(param_lid)),
            rvalue: Rvalue::Use(arg_op),
        });
        caller.blocks[call_bb].stmt_spans.push(call_span);
    }

    for bb in &callee.blocks {
        let mut new_stmts: Vec<MirStmt> = bb
            .stmts
            .iter()
            .map(|s| remap_stmt(s, remap_local))
            .collect();
        let mut new_stmt_spans: Vec<Span> =
            bb.stmt_spans.iter().map(|&s| call_span.or(s)).collect();
        let new_term_span = call_span.or(bb.term_span);
        let new_term = match &bb.term {
            Terminator::Return(ret_opt) => {
                if let (Some(dst_lid), Some(ret_op)) = (dst, ret_opt) {
                    new_stmts.push(MirStmt::Assign {
                        dst: Place::local(dst_lid),
                        rvalue: Rvalue::Use(remap_operand(ret_op, remap_local)),
                    });
                    new_stmt_spans.push(new_term_span);
                }
                Terminator::Goto(next)
            }
            other => remap_terminator(other, remap_local, remap_block),
        };
        caller.blocks.push(BasicBlock {
            stmts: new_stmts,
            stmt_spans: new_stmt_spans,
            term: new_term,
            term_span: new_term_span,
        });
    }

    caller.blocks[call_bb].term = Terminator::Goto(BlockId(block_base));
}

fn remap_place(p: &Place, rl: impl Fn(LocalId) -> LocalId + Copy) -> Place {
    Place {
        base: match p.base {
            PlaceBase::Local(lid) => PlaceBase::Local(rl(lid)),
            PlaceBase::Global(gid) => PlaceBase::Global(gid),
        },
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
        Rvalue::ArrayRepeat { elem, elem_ty, len } => Rvalue::ArrayRepeat {
            elem: remap_operand(elem, rl),
            elem_ty: *elem_ty,
            len: *len,
        },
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
        Rvalue::UpcastInterface {
            src,
            src_interface,
            target_interface,
            super_slot,
        } => Rvalue::UpcastInterface {
            src: remap_operand(src, rl),
            src_interface: *src_interface,
            target_interface: *target_interface,
            super_slot: *super_slot,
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
        Rvalue::StrDecodeRune { base, offset } => Rvalue::StrDecodeRune {
            base: remap_operand(base, rl),
            offset: remap_operand(offset, rl),
        },
        Rvalue::StrFromRune { rune, src_ty } => Rvalue::StrFromRune {
            rune: remap_operand(rune, rl),
            src_ty: *src_ty,
        },
        Rvalue::StrToBytes(op) => Rvalue::StrToBytes(remap_operand(op, rl)),
        Rvalue::BytesToStr(op) => Rvalue::BytesToStr(remap_operand(op, rl)),
        Rvalue::StrToRunes(op) => Rvalue::StrToRunes(remap_operand(op, rl)),
        Rvalue::RunesToStr(op) => Rvalue::RunesToStr(remap_operand(op, rl)),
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
        MirStmt::MapSnapshot {
            map,
            keys_dst,
            vals_dst,
        } => MirStmt::MapSnapshot {
            map: remap_operand(map, rl),
            keys_dst: rl(*keys_dst),
            vals_dst: vals_dst.map(rl),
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
        MirStmt::RegisterGlobal { global, owner_tag } => MirStmt::RegisterGlobal {
            global: *global,
            owner_tag: remap_operand(owner_tag, rl),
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
        Terminator::CallExtern {
            callee,
            args,
            dst,
            next,
        } => Terminator::CallExtern {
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
    match types.underlying_kind(ty) {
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
                let (width, unsigned) = int_bit_width(types.underlying_kind(*ty))?;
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
                    let (_, src_unsigned) = int_bit_width(types.underlying_kind(*src_ty))?;
                    let src_val = mask_int(*v, *src_ty, types);
                    if int_bit_width(types.underlying_kind(*dst_ty)).is_some() {
                        Some(Rvalue::Use(Operand::ConstInt(
                            mask_int(src_val, *dst_ty, types),
                            *dst_ty,
                        )))
                    } else if matches!(types.underlying_kind(*dst_ty), TyKind::F32 | TyKind::F64) {
                        let f = if src_unsigned {
                            (src_val as u64) as f64
                        } else {
                            src_val as f64
                        };
                        let f = if matches!(types.underlying_kind(*dst_ty), TyKind::F32) {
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
                    if matches!(types.underlying_kind(*dst_ty), TyKind::F32) {
                        Some(Rvalue::Use(Operand::ConstFloat(
                            ((f as f32) as f64).to_bits(),
                            *dst_ty,
                        )))
                    } else if matches!(types.underlying_kind(*dst_ty), TyKind::F64) {
                        Some(Rvalue::Use(Operand::ConstFloat(f.to_bits(), *dst_ty)))
                    } else if let Some((_, dst_unsigned)) =
                        int_bit_width(types.underlying_kind(*dst_ty))
                    {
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
        Rvalue::Len { target, target_ty } | Rvalue::Cap { target, target_ty } => {
            if is_pure_operand(target)
                && let TyKind::Array(_, n) = *types.underlying_kind(*target_ty)
            {
                Some(Rvalue::Use(Operand::ConstInt(n as i64, TyId::INT)))
            } else {
                None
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
                MirStmt::MapSnapshot {
                    keys_dst, vals_dst, ..
                } => {
                    addr_taken[keys_dst.index()] = true;
                    def_count[keys_dst.index()] += 1;
                    if let Some(vd) = vals_dst {
                        addr_taken[vd.index()] = true;
                        def_count[vd.index()] += 1;
                    }
                }
                MirStmt::Assign { dst, rvalue } => {
                    if let PlaceBase::Local(lid) = dst.base {
                        def_count[lid.index()] += 1;
                    }
                    if let Rvalue::AddrOf(p) = rvalue
                        && let PlaceBase::Local(lid) = p.base
                    {
                        addr_taken[lid.index()] = true;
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
            | Terminator::VtableCall { dst: Some(d), .. }
            | Terminator::CallExtern { dst: Some(d), .. } => {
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
                dst:
                    Place {
                        base: PlaceBase::Local(base),
                        projections,
                    },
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
                        base: PlaceBase::Local(src_lid),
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
            if let Operand::Place(Place {
                base: PlaceBase::Local(base),
                projections,
            }) = &cur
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
                    if let PlaceBase::Local(target_lid) = dst.base {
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
                                        base: PlaceBase::Local(src_lid),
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
                MirStmt::MapSnapshot {
                    keys_dst, vals_dst, ..
                } => {
                    invalidate_local(&mut avail, *keys_dst);
                    if let Some(vd) = vals_dst {
                        invalidate_local(&mut avail, *vd);
                    }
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
    avail.retain(|_, v| !matches!(v, Operand::Place(p) if p.base == PlaceBase::Local(lid)));
}

fn rewrite_place_indices(p: &mut Place, repl: &HashMap<LocalId, Operand>) -> usize {
    let mut changed = 0;
    for proj in &mut p.projections {
        if let Projection::Index(idx) = proj
            && let Some(Operand::Place(Place {
                base: PlaceBase::Local(base),
                projections,
            })) = repl.get(idx)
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
                if let PlaceBase::Local(lid) = p.base
                    && let Some(replacement) = repl.get(&lid)
                {
                    *op = replacement.clone();
                    return 1;
                }
                0
            } else {
                let mut changed = rewrite_place_indices(p, repl);
                if let PlaceBase::Local(lid) = p.base
                    && let Some(Operand::Place(Place {
                        base: PlaceBase::Local(base),
                        projections,
                    })) = repl.get(&lid)
                    && projections.is_empty()
                    && *base != lid
                {
                    p.base = PlaceBase::Local(*base);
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
        Rvalue::ArrayRepeat { elem, .. } => rewrite_operand(elem, repl),
        Rvalue::MakeInterface { value, .. } => rewrite_operand(value, repl),
        Rvalue::UpcastInterface { src, .. } => rewrite_operand(src, repl),
        Rvalue::StrIndex { base, index } => {
            rewrite_operand(base, repl) + rewrite_operand(index, repl)
        }
        Rvalue::StrDecodeRune { base, offset } => {
            rewrite_operand(base, repl) + rewrite_operand(offset, repl)
        }
        Rvalue::StrFromRune { rune, .. } => rewrite_operand(rune, repl),
        Rvalue::StrToBytes(op)
        | Rvalue::BytesToStr(op)
        | Rvalue::StrToRunes(op)
        | Rvalue::RunesToStr(op) => rewrite_operand(op, repl),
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
                && let PlaceBase::Local(lid) = dst.base
                && let Some(Operand::Place(Place {
                    base: PlaceBase::Local(base),
                    projections,
                })) = repl.get(&lid)
                && projections.is_empty()
                && *base != lid
            {
                dst.base = PlaceBase::Local(*base);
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
        MirStmt::MapSnapshot { map, .. } => rewrite_operand(map, repl),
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
        MirStmt::RegisterGlobal { owner_tag, .. } => rewrite_operand(owner_tag, repl),
        MirStmt::HeapAlloc { .. }
        | MirStmt::GcCollect
        | MirStmt::PanicLeave
        | MirStmt::PanicRethrow => 0,
    }
}

fn rewrite_term_reads(term: &mut Terminator, repl: &HashMap<LocalId, Operand>) -> usize {
    match term {
        Terminator::Branch { cond, .. } => rewrite_operand(cond, repl),
        Terminator::Call { args, .. } | Terminator::CallExtern { args, .. } => {
            args.iter_mut().map(|a| rewrite_operand(a, repl)).sum()
        }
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
            bb.retain_stmts(|stmt| {
                let MirStmt::Assign { dst, rvalue } = stmt else {
                    return true;
                };
                // Never eliminate any write to a package global variable.
                let PlaceBase::Local(dst_lid) = dst.base else {
                    return true;
                };
                if !dst.projections.is_empty() {
                    return true;
                }
                // Drop trivial self-copies `%x = %x`.
                if let Rvalue::Use(Operand::Place(Place { base, projections })) = rvalue
                    && projections.is_empty()
                    && *base == PlaceBase::Local(dst_lid)
                {
                    removed += 1;
                    return false;
                }
                if !used[dst_lid.index()]
                    && func.locals[dst_lid.index()].storage != Storage::Heap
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
                | Terminator::VtableCall { next, .. }
                | Terminator::CallExtern { next, .. } => preds[next.index()] += 1,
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
                    let mut v_stmt_spans = std::mem::take(&mut func.blocks[vi].stmt_spans);
                    let v_term =
                        std::mem::replace(&mut func.blocks[vi].term, Terminator::Unreachable);
                    let v_term_span =
                        std::mem::replace(&mut func.blocks[vi].term_span, Span::DUMMY);
                    func.blocks[u].stmts.append(&mut v_stmts);
                    func.blocks[u].stmt_spans.append(&mut v_stmt_spans);
                    func.blocks[u].term = v_term;
                    func.blocks[u].term_span = v_term_span;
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
            | Terminator::VtableCall { next, .. }
            | Terminator::CallExtern { next, .. } => {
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
            | Terminator::VtableCall { next, .. }
            | Terminator::CallExtern { next, .. } => visit(next),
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
            | Terminator::VtableCall { next, .. }
            | Terminator::CallExtern { next, .. } => *next = remap[next.index()],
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
        if mark_base && let PlaceBase::Local(lid) = p.base {
            used[lid.index()] = true;
        }
        for proj in &p.projections {
            if let Projection::Index(idx) = proj {
                used[idx.index()] = true;
            }
        }
    };
    let mark_op = |op: &Operand, used: &mut [bool]| {
        if let Operand::Place(p) = op {
            if let PlaceBase::Local(lid) = p.base {
                used[lid.index()] = true;
            }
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
                MirStmt::RegisterGlobal { owner_tag, .. } => {
                    mark_op(owner_tag, &mut used);
                }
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
                MirStmt::MapSnapshot { map, .. } => {
                    mark_op(map, &mut used);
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
            Terminator::Call { args, .. } | Terminator::CallExtern { args, .. } => {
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
                && let PlaceBase::Local(lid) = p.base
            {
                addr_taken.insert(lid);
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
            if let PlaceBase::Local(lid) = p.base {
                used[lid.index()] = true;
            }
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
            if let PlaceBase::Local(lid) = p.base {
                used[lid.index()] = true;
            }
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
        Rvalue::ArrayRepeat { elem, .. } => mark_op(elem),
        Rvalue::MakeInterface { value, .. } => mark_op(value),
        Rvalue::UpcastInterface { src, .. } => mark_op(src),
        Rvalue::StrIndex { base, index } => {
            mark_op(base);
            mark_op(index);
        }
        Rvalue::StrDecodeRune { base, offset } => {
            mark_op(base);
            mark_op(offset);
        }
        Rvalue::StrFromRune { rune, .. } => mark_op(rune),
        Rvalue::StrToBytes(op)
        | Rvalue::BytesToStr(op)
        | Rvalue::StrToRunes(op)
        | Rvalue::RunesToStr(op) => mark_op(op),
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
        Rvalue::ArrayRepeat { elem, .. } => is_pure_operand(elem),
        Rvalue::Len { target, .. } | Rvalue::Cap { target, .. } => is_pure_operand(target),
        Rvalue::UpcastInterface { src, .. } => is_pure_operand(src),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use mink_span::PkgId;

    use super::*;

    fn make_test_pkg() -> MirPackage {
        let mut types = TypeArena::new();
        let _ = &mut types;

        // fn tiny(x: int) -> int { t = x + 1; return t }  (1 block, 1 stmt)
        let tiny = MirFunction {
            id: MonoFuncId(0),
            pkg: PkgId::ROOT,
            is_mono_instance: false,
            name: "tiny".to_owned(),
            span: Span::DUMMY,
            is_closure: false,
            captures: Vec::new(),
            params: vec![LocalId(0)],
            locals: vec![
                MirLocal {
                    id: LocalId(0),
                    name: "x".to_owned(),
                    ty: TyId::INT,
                    storage: Storage::Register,
                },
                MirLocal {
                    id: LocalId(1),
                    name: "t".to_owned(),
                    ty: TyId::INT,
                    storage: Storage::Register,
                },
            ],
            return_ty: TyId::INT,
            blocks: vec![BasicBlock {
                stmts: vec![MirStmt::Assign {
                    dst: Place::local(LocalId(1)),
                    rvalue: Rvalue::Binary {
                        op: BinaryOp::Add,
                        lhs: Operand::Place(Place::local(LocalId(0))),
                        rhs: Operand::ConstInt(1, TyId::INT),
                    },
                }],
                stmt_spans: vec![Span::DUMMY],
                term: Terminator::Return(Some(Operand::Place(Place::local(LocalId(1))))),
                term_span: Span::DUMMY,
            }],
            panic_unwind_bb: None,
        };

        // fn branchy(x: int) -> int { if x > 0 { return x } else { return 0 } }  (3 blocks, <= 4)
        let branchy = MirFunction {
            id: MonoFuncId(1),
            pkg: PkgId::ROOT,
            is_mono_instance: false,
            name: "branchy".to_owned(),
            span: Span::DUMMY,
            is_closure: false,
            captures: Vec::new(),
            params: vec![LocalId(0)],
            locals: vec![
                MirLocal {
                    id: LocalId(0),
                    name: "x".to_owned(),
                    ty: TyId::INT,
                    storage: Storage::Register,
                },
                MirLocal {
                    id: LocalId(1),
                    name: "cond".to_owned(),
                    ty: TyId::BOOL,
                    storage: Storage::Register,
                },
            ],
            return_ty: TyId::INT,
            blocks: vec![
                BasicBlock {
                    stmts: vec![MirStmt::Assign {
                        dst: Place::local(LocalId(1)),
                        rvalue: Rvalue::Binary {
                            op: BinaryOp::Gt,
                            lhs: Operand::Place(Place::local(LocalId(0))),
                            rhs: Operand::ConstInt(0, TyId::INT),
                        },
                    }],
                    stmt_spans: vec![Span::DUMMY],
                    term: Terminator::Branch {
                        cond: Operand::Place(Place::local(LocalId(1))),
                        then_bb: BlockId(1),
                        else_bb: BlockId(2),
                    },
                    term_span: Span::DUMMY,
                },
                BasicBlock {
                    stmts: Vec::new(),
                    stmt_spans: Vec::new(),
                    term: Terminator::Return(Some(Operand::Place(Place::local(LocalId(0))))),
                    term_span: Span::DUMMY,
                },
                BasicBlock {
                    stmts: Vec::new(),
                    stmt_spans: Vec::new(),
                    term: Terminator::Return(Some(Operand::ConstInt(0, TyId::INT))),
                    term_span: Span::DUMMY,
                },
            ],
            panic_unwind_bb: None,
        };

        // fn cross_pkg_tiny(x: int) -> int (in PkgId(1), MUST NOT be inlined into PkgId::ROOT)
        let cross_pkg_tiny = MirFunction {
            id: MonoFuncId(2),
            pkg: PkgId(1),
            is_mono_instance: false,
            name: "__pkg_util__Inc".to_owned(),
            span: Span::DUMMY,
            is_closure: false,
            captures: Vec::new(),
            params: vec![LocalId(0)],
            locals: vec![MirLocal {
                id: LocalId(0),
                name: "x".to_owned(),
                ty: TyId::INT,
                storage: Storage::Register,
            }],
            return_ty: TyId::INT,
            blocks: vec![BasicBlock {
                stmts: Vec::new(),
                stmt_spans: Vec::new(),
                term: Terminator::Return(Some(Operand::Place(Place::local(LocalId(0))))),
                term_span: Span::DUMMY,
            }],
            panic_unwind_bb: None,
        };

        // fn main() -> int: dead stmt, const fold 2 + 3, calls tiny(5), branchy(a), cross_pkg_tiny(b)
        let main_fn = MirFunction {
            id: MonoFuncId(3),
            pkg: PkgId::ROOT,
            is_mono_instance: false,
            name: "main".to_owned(),
            span: Span::DUMMY,
            is_closure: false,
            captures: Vec::new(),
            params: Vec::new(),
            locals: vec![
                MirLocal {
                    id: LocalId(0),
                    name: "dead".to_owned(),
                    ty: TyId::INT,
                    storage: Storage::Register,
                },
                MirLocal {
                    id: LocalId(1),
                    name: "c".to_owned(),
                    ty: TyId::INT,
                    storage: Storage::Register,
                },
                MirLocal {
                    id: LocalId(2),
                    name: "a".to_owned(),
                    ty: TyId::INT,
                    storage: Storage::Register,
                },
                MirLocal {
                    id: LocalId(3),
                    name: "b".to_owned(),
                    ty: TyId::INT,
                    storage: Storage::Register,
                },
                MirLocal {
                    id: LocalId(4),
                    name: "out".to_owned(),
                    ty: TyId::INT,
                    storage: Storage::Register,
                },
            ],
            return_ty: TyId::INT,
            blocks: vec![
                BasicBlock {
                    stmts: vec![
                        MirStmt::Assign {
                            dst: Place::local(LocalId(0)),
                            rvalue: Rvalue::Binary {
                                op: BinaryOp::Mul,
                                lhs: Operand::ConstInt(99, TyId::INT),
                                rhs: Operand::ConstInt(77, TyId::INT),
                            },
                        },
                        MirStmt::Assign {
                            dst: Place::local(LocalId(1)),
                            rvalue: Rvalue::Binary {
                                op: BinaryOp::Add,
                                lhs: Operand::ConstInt(2, TyId::INT),
                                rhs: Operand::ConstInt(3, TyId::INT),
                            },
                        },
                    ],
                    stmt_spans: vec![Span::DUMMY, Span::DUMMY],
                    term: Terminator::Call {
                        callee: MonoFuncId(0),
                        args: vec![Operand::Place(Place::local(LocalId(1)))],
                        dst: Some(LocalId(2)),
                        next: BlockId(1),
                    },
                    term_span: Span::DUMMY,
                },
                BasicBlock {
                    stmts: Vec::new(),
                    stmt_spans: Vec::new(),
                    term: Terminator::Call {
                        callee: MonoFuncId(1),
                        args: vec![Operand::Place(Place::local(LocalId(2)))],
                        dst: Some(LocalId(3)),
                        next: BlockId(2),
                    },
                    term_span: Span::DUMMY,
                },
                BasicBlock {
                    stmts: Vec::new(),
                    stmt_spans: Vec::new(),
                    term: Terminator::Call {
                        callee: MonoFuncId(2),
                        args: vec![Operand::Place(Place::local(LocalId(3)))],
                        dst: Some(LocalId(4)),
                        next: BlockId(3),
                    },
                    term_span: Span::DUMMY,
                },
                BasicBlock {
                    stmts: Vec::new(),
                    stmt_spans: Vec::new(),
                    term: Terminator::Return(Some(Operand::Place(Place::local(LocalId(4))))),
                    term_span: Span::DUMMY,
                },
            ],
            panic_unwind_bb: None,
        };

        MirPackage {
            pkg_import_paths: vec![String::new(), "util".to_owned()],
            types,
            structs: Vec::new(),
            enums: Vec::new(),
            newtypes: Vec::new(),
            interfaces: Vec::new(),
            impls: Vec::new(),
            vtables: Vec::new(),
            globals: Vec::new(),
            extern_funcs: Vec::new(),
            link_libs: Vec::new(),
            pkg_init: None,
            functions: vec![tiny, branchy, cross_pkg_tiny, main_fn],
            assoc_overflows: Vec::new(),
            array_size_overflows: Vec::new(),
        }
    }

    fn main_callees(pkg: &MirPackage) -> Vec<MonoFuncId> {
        pkg.functions[3]
            .blocks
            .iter()
            .filter_map(|bb| match bb.term {
                Terminator::Call { callee, .. } => Some(callee),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn opt_level_parsing_display_and_defaults() {
        assert_eq!(OptLevel::default(), OptLevel::O0);
        for (raw, expected) in [
            ("0", OptLevel::O0),
            ("O0", OptLevel::O0),
            ("o0", OptLevel::O0),
            ("none", OptLevel::O0),
            ("1", OptLevel::O1),
            ("O1", OptLevel::O1),
            ("o1", OptLevel::O1),
            ("2", OptLevel::O2),
            ("O2", OptLevel::O2),
            ("o2", OptLevel::O2),
            ("speed", OptLevel::O2),
            ("s", OptLevel::Os),
            ("S", OptLevel::Os),
            ("Os", OptLevel::Os),
            ("os", OptLevel::Os),
            ("size", OptLevel::Os),
        ] {
            assert_eq!(OptLevel::from_str(raw).unwrap(), expected);
        }
        assert!(OptLevel::from_str("3").is_err());
        assert!(OptLevel::from_str("fast").is_err());

        assert_eq!(OptLevel::O0.as_flag_str(), "0");
        assert_eq!(OptLevel::O1.as_flag_str(), "1");
        assert_eq!(OptLevel::O2.as_flag_str(), "2");
        assert_eq!(OptLevel::Os.as_flag_str(), "s");

        assert_eq!(OptLevel::O0.to_string(), "O0");
        assert_eq!(OptLevel::O1.to_string(), "O1");
        assert_eq!(OptLevel::O2.to_string(), "O2");
        assert_eq!(OptLevel::Os.to_string(), "Os");

        assert_eq!(OptLevel::O0.cranelift_opt_level(), "none");
        assert_eq!(OptLevel::O1.cranelift_opt_level(), "speed");
        assert_eq!(OptLevel::O2.cranelift_opt_level(), "speed");
        assert_eq!(OptLevel::Os.cranelift_opt_level(), "speed_and_size");

        assert!(OptLevel::O0.default_debug_info());
        assert!(OptLevel::O1.default_debug_info());
        assert!(!OptLevel::O2.default_debug_info());
        assert!(!OptLevel::Os.default_debug_info());
    }

    #[test]
    fn optimize_package_with_level_differentiates_all_four_levels_and_respects_pkg_boundary() {
        let base = make_test_pkg();

        // O0: zero MIR changes, dead stmt + all 3 calls remain.
        let mut p0 = base.clone();
        let s0 = optimize_package_with_level(&mut p0, OptLevel::O0);
        assert_eq!(s0, OptStats::default());
        assert_eq!(p0.functions[3].blocks[0].stmts.len(), 2);
        assert_eq!(
            main_callees(&p0),
            vec![MonoFuncId(0), MonoFuncId(1), MonoFuncId(2)]
        );

        // O1: folds constants & removes dead stmts, zero inlining.
        let mut p1 = base.clone();
        let s1 = optimize_package_with_level(&mut p1, OptLevel::O1);
        assert_eq!(s1.inlined_calls, 0);
        assert!(s1.constants_folded > 0);
        assert!(s1.dead_stmts_removed > 0);
        assert_eq!(
            main_callees(&p1),
            vec![MonoFuncId(0), MonoFuncId(1), MonoFuncId(2)]
        );

        // O2: inlines both intra-package `tiny` (1 block) and `branchy` (3 blocks),
        // while keeping cross-package `cross_pkg_tiny` out-of-line.
        let mut p2 = base.clone();
        let s2 = optimize_package_with_level(&mut p2, OptLevel::O2);
        assert_eq!(s2.inlined_calls, 2);
        assert_eq!(main_callees(&p2), vec![MonoFuncId(2)]);

        // Os: inlines ONLY 1-block `tiny`, keeps 3-block `branchy` and cross-pkg helper out-of-line.
        let mut ps = base.clone();
        let ss = optimize_package_with_level(&mut ps, OptLevel::Os);
        assert_eq!(ss.inlined_calls, 1);
        assert_eq!(main_callees(&ps), vec![MonoFuncId(1), MonoFuncId(2)]);
    }
}
