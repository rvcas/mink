use std::collections::{HashMap, HashSet, VecDeque};

use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_span::{Interner, Span};

use crate::{
    EnumDef, EnumId, InterfaceImpl, NewtypeDef, NewtypeId, OwnerType, StructDef, StructId, TyId,
    TyKind, TypeArena,
};

/// Upper bound on overflow GC bitmap words beyond byte 512 (~8 MiB of exact pointer coverage).
/// Keeps layout computation O(1)-bounded even for pathological exponential DAG types.
pub const MAX_EXT_BITMAP_WORDS: usize = 16_384;

/// Maximum byte size of a pointer-bearing value whose pointer words are completely covered by
/// `MinkTypeDesc` (`ptr_bitmap` + `MAX_EXT_BITMAP_WORDS` overflow words = 8,389,120 bytes).
pub const MAX_GC_TRACEABLE_BYTES: usize = (1 + MAX_EXT_BITMAP_WORDS) * 512;

/// Concrete memory layout and GC pointer bitmap for a Mink type.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TypeLayout {
    pub size: u32,
    pub align: u32,
    /// Byte offsets for each field (struct) or element (tuple). Empty for arrays (stride = elem.size).
    pub field_offsets: Vec<u32>,
    /// Bit `i` (0..64) is set when the 8-byte word at byte offset `i * 8` holds a GC pointer
    /// (covering bytes `0..512`).
    pub ptr_bitmap: u64,
    /// Overflow bitmap for words `>= 64` (bytes `>= 512`): `ext_ptr_bitmap[k]` covers words
    /// `(k + 1) * 64 .. (k + 2) * 64`. Always canonicalized with trailing zero words trimmed.
    pub ext_ptr_bitmap: Vec<u64>,
    /// `true` when the exact total byte size exceeds `i32::MAX` or any non-zero-count child
    /// overflowed `i32::MAX`.
    pub size_overflowed: bool,
    /// `true` when any pointer word falls at or beyond `MAX_GC_TRACEABLE_BYTES` (and could not be
    /// represented in `ptr_bitmap` / `ext_ptr_bitmap`), or any non-zero-count child truncated.
    pub gc_bitmap_truncated: bool,
    /// `true` when layout computation aborted due to a type cycle, unresolved concrete
    /// associated type, or excessive generic-owner re-entry depth.
    pub layout_aborted: bool,
    /// `true` when `layout_aborted` was triggered by an associated-type substitution overflow (`E0257`).
    pub assoc_overflowed: bool,
}

impl TypeLayout {
    #[inline]
    pub fn has_pointers(&self) -> bool {
        self.ptr_bitmap != 0 || !self.ext_ptr_bitmap.is_empty()
    }

    #[inline]
    pub fn has_ext_bitmap(&self) -> bool {
        !self.ext_ptr_bitmap.is_empty()
    }

    #[inline]
    pub fn bitmap_word(&self, w: usize) -> u64 {
        if w == 0 {
            self.ptr_bitmap
        } else {
            self.ext_ptr_bitmap.get(w - 1).copied().unwrap_or(0)
        }
    }
}

/// Memory layout for a tagged union (`enum`, `Option[T]`, `Result[T, E]`).
/// Tag (`u32`) is stored at byte offset `0`; variant payloads begin at `payload_offset`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EnumLayout {
    pub size: u32,
    pub align: u32,
    pub payload_offset: u32,
    /// Absolute byte offsets (from enum base) for each variant's payload fields.
    pub variant_field_offsets: Vec<Vec<u32>>,
    pub ptr_bitmap: u64,
    pub ext_ptr_bitmap: Vec<u64>,
    /// True when `Option[*T]` uses null-pointer niche optimization (`size = 8`, `0 == None`,
    /// non-null pointer at offset `0` == `Some(*T)`).
    pub is_null_ptr_niche: bool,
    pub size_overflowed: bool,
    pub gc_bitmap_truncated: bool,
    pub layout_aborted: bool,
    pub assoc_overflowed: bool,
}

/// Shifts a child layout's pointer bitmap (`child_lo`, `child_ext`) by `byte_offset` bytes
/// and ORs it into (`dst_lo`, `dst_ext`), capped at `1 + MAX_EXT_BITMAP_WORDS` 64-bit chunks.
/// Returns `true` whenever any non-zero bit of `(child_lo, child_ext)` would land at or beyond
/// `total_chunks` (`MAX_GC_TRACEABLE_BYTES`) and therefore could not be recorded.
pub fn merge_ptr_bitmap(
    dst_lo: &mut u64,
    dst_ext: &mut Vec<u64>,
    byte_offset: u32,
    child_lo: u64,
    child_ext: &[u64],
) -> bool {
    let has_any = child_lo != 0
        || child_ext.last().is_some_and(|&w| w != 0)
        || child_ext.iter().any(|&w| w != 0);
    if !has_any {
        return false;
    }
    debug_assert_eq!(
        byte_offset % 8,
        0,
        "pointer-bearing field must be 8-byte aligned"
    );
    let word_shift = (byte_offset / 8) as usize;
    let total_chunks = 1 + MAX_EXT_BITMAP_WORDS;
    if word_shift >= total_chunks * 64 {
        return true;
    }
    let chunk_shift = word_shift / 64;
    let bit_shift = word_shift % 64;

    let mut truncated = false;
    let mut or_chunk = |chunk_idx: usize, bits: u64| {
        if bits == 0 {
            return;
        }
        if chunk_idx >= total_chunks {
            truncated = true;
            return;
        }
        if chunk_idx == 0 {
            *dst_lo |= bits;
        } else {
            let ext_idx = chunk_idx - 1;
            if ext_idx >= dst_ext.len() {
                dst_ext.resize(ext_idx + 1, 0);
            }
            dst_ext[ext_idx] |= bits;
        }
    };

    let child_chunks = if child_ext.is_empty() {
        1
    } else {
        1 + child_ext.len()
    };
    for i in 0..child_chunks {
        let w = if i == 0 { child_lo } else { child_ext[i - 1] };
        if w == 0 {
            continue;
        }
        let target = chunk_shift + i;
        if target >= total_chunks {
            truncated = true;
            break;
        }
        if bit_shift == 0 {
            or_chunk(target, w);
        } else {
            or_chunk(target, w << bit_shift);
            or_chunk(target + 1, w >> (64 - bit_shift));
        }
    }
    truncated
}

/// Removes trailing zero words from an extended pointer bitmap so `is_empty()` accurately
/// reports whether any pointers live at byte offset `>= 512`.
pub fn trim_ext_bitmap(ext: &mut Vec<u64>) {
    while ext.last() == Some(&0) {
        ext.pop();
    }
}

/// Returns the highest set 8-byte word index in `(ptr_bitmap, ext_ptr_bitmap)`, if any.
#[inline]
fn highest_ptr_word(ptr_bitmap: u64, ext_ptr_bitmap: &[u64]) -> Option<u64> {
    for (idx, &w) in ext_ptr_bitmap.iter().enumerate().rev() {
        if w != 0 {
            let bit = 63 - u64::from(w.leading_zeros());
            return Some(((idx + 1) as u64) * 64 + bit);
        }
    }
    if ptr_bitmap != 0 {
        Some(63 - u64::from(ptr_bitmap.leading_zeros()))
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VisitState {
    Unvisited,
    Visiting,
    Done,
}

/// Verifies that no struct, enum, or newtype contains itself directly by value (infinite size).
pub fn check_type_cycles(
    types: &TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    newtypes: &[NewtypeDef],
    interner: &Interner,
    diagnostics: &mut DiagnosticBag,
) {
    let mut struct_state = vec![VisitState::Unvisited; structs.len()];
    let mut enum_state = vec![VisitState::Unvisited; enums.len()];
    let mut newtype_state = vec![VisitState::Unvisited; newtypes.len()];

    for idx in 0..structs.len() {
        if struct_state[idx] == VisitState::Unvisited {
            visit_owner(
                OwnerType::Struct(StructId(idx as u32)),
                types,
                structs,
                enums,
                newtypes,
                interner,
                &mut struct_state,
                &mut enum_state,
                &mut newtype_state,
                diagnostics,
            );
        }
    }
    for idx in 0..enums.len() {
        if enum_state[idx] == VisitState::Unvisited {
            visit_owner(
                OwnerType::Enum(EnumId(idx as u32)),
                types,
                structs,
                enums,
                newtypes,
                interner,
                &mut struct_state,
                &mut enum_state,
                &mut newtype_state,
                diagnostics,
            );
        }
    }
    for idx in 0..newtypes.len() {
        if newtype_state[idx] == VisitState::Unvisited {
            visit_owner(
                OwnerType::Newtype(NewtypeId(idx as u32)),
                types,
                structs,
                enums,
                newtypes,
                interner,
                &mut struct_state,
                &mut enum_state,
                &mut newtype_state,
                diagnostics,
            );
        }
    }
}

/// Verifies that no demanded struct, enum, or newtype (nor any type transitively contained
/// by value inside them) contains itself directly by value (infinite size).
#[allow(clippy::too_many_arguments)]
pub fn check_type_cycles_filtered(
    types: &TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    newtypes: &[NewtypeDef],
    demanded_structs: &[bool],
    demanded_enums: &[bool],
    demanded_newtypes: &[bool],
    interner: &Interner,
    diagnostics: &mut DiagnosticBag,
) {
    let mut struct_state = vec![VisitState::Unvisited; structs.len()];
    let mut enum_state = vec![VisitState::Unvisited; enums.len()];
    let mut newtype_state = vec![VisitState::Unvisited; newtypes.len()];

    for idx in 0..structs.len() {
        if demanded_structs.get(idx).copied().unwrap_or(false)
            && struct_state[idx] == VisitState::Unvisited
        {
            visit_owner(
                OwnerType::Struct(StructId(idx as u32)),
                types,
                structs,
                enums,
                newtypes,
                interner,
                &mut struct_state,
                &mut enum_state,
                &mut newtype_state,
                diagnostics,
            );
        }
    }
    for idx in 0..enums.len() {
        if demanded_enums.get(idx).copied().unwrap_or(false)
            && enum_state[idx] == VisitState::Unvisited
        {
            visit_owner(
                OwnerType::Enum(EnumId(idx as u32)),
                types,
                structs,
                enums,
                newtypes,
                interner,
                &mut struct_state,
                &mut enum_state,
                &mut newtype_state,
                diagnostics,
            );
        }
    }
    for idx in 0..newtypes.len() {
        if demanded_newtypes.get(idx).copied().unwrap_or(false)
            && newtype_state[idx] == VisitState::Unvisited
        {
            visit_owner(
                OwnerType::Newtype(NewtypeId(idx as u32)),
                types,
                structs,
                enums,
                newtypes,
                interner,
                &mut struct_state,
                &mut enum_state,
                &mut newtype_state,
                diagnostics,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn visit_owner(
    owner: OwnerType,
    types: &TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    newtypes: &[NewtypeDef],
    interner: &Interner,
    struct_state: &mut [VisitState],
    enum_state: &mut [VisitState],
    newtype_state: &mut [VisitState],
    diagnostics: &mut DiagnosticBag,
) {
    match owner {
        OwnerType::Struct(sid) => {
            struct_state[sid.index()] = VisitState::Visiting;
            let def = &structs[sid.index()];
            for field in &def.fields {
                visit_value_ty(
                    field.ty,
                    owner,
                    field.name_span,
                    types,
                    structs,
                    enums,
                    newtypes,
                    interner,
                    struct_state,
                    enum_state,
                    newtype_state,
                    diagnostics,
                );
            }
            struct_state[sid.index()] = VisitState::Done;
        }
        OwnerType::Enum(eid) => {
            enum_state[eid.index()] = VisitState::Visiting;
            let def = &enums[eid.index()];
            for variant in &def.variants {
                for &fty in &variant.fields {
                    visit_value_ty(
                        fty,
                        owner,
                        variant.name_span,
                        types,
                        structs,
                        enums,
                        newtypes,
                        interner,
                        struct_state,
                        enum_state,
                        newtype_state,
                        diagnostics,
                    );
                }
            }
            enum_state[eid.index()] = VisitState::Done;
        }
        OwnerType::Newtype(nid) => {
            newtype_state[nid.index()] = VisitState::Visiting;
            let def = &newtypes[nid.index()];
            visit_value_ty(
                def.underlying,
                owner,
                def.underlying_span,
                types,
                structs,
                enums,
                newtypes,
                interner,
                struct_state,
                enum_state,
                newtype_state,
                diagnostics,
            );
            newtype_state[nid.index()] = VisitState::Done;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn visit_value_ty(
    ty: TyId,
    owner: OwnerType,
    member_span: Span,
    types: &TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    newtypes: &[NewtypeDef],
    interner: &Interner,
    struct_state: &mut [VisitState],
    enum_state: &mut [VisitState],
    newtype_state: &mut [VisitState],
    diagnostics: &mut DiagnosticBag,
) {
    match types.kind(ty) {
        TyKind::Struct(target, _) => match struct_state[target.index()] {
            VisitState::Visiting => {
                report_cycle(
                    owner,
                    interner.resolve(structs[target.index()].name),
                    member_span,
                    structs,
                    enums,
                    newtypes,
                    interner,
                    diagnostics,
                );
            }
            VisitState::Unvisited => {
                visit_owner(
                    OwnerType::Struct(*target),
                    types,
                    structs,
                    enums,
                    newtypes,
                    interner,
                    struct_state,
                    enum_state,
                    newtype_state,
                    diagnostics,
                );
            }
            VisitState::Done => {}
        },
        TyKind::Enum(target, _) => match enum_state[target.index()] {
            VisitState::Visiting => {
                report_cycle(
                    owner,
                    interner.resolve(enums[target.index()].name),
                    member_span,
                    structs,
                    enums,
                    newtypes,
                    interner,
                    diagnostics,
                );
            }
            VisitState::Unvisited => {
                visit_owner(
                    OwnerType::Enum(*target),
                    types,
                    structs,
                    enums,
                    newtypes,
                    interner,
                    struct_state,
                    enum_state,
                    newtype_state,
                    diagnostics,
                );
            }
            VisitState::Done => {}
        },
        TyKind::Newtype(target, _) => match newtype_state[target.index()] {
            VisitState::Visiting => {
                report_cycle(
                    owner,
                    interner.resolve(newtypes[target.index()].name),
                    member_span,
                    structs,
                    enums,
                    newtypes,
                    interner,
                    diagnostics,
                );
            }
            VisitState::Unvisited => {
                visit_owner(
                    OwnerType::Newtype(*target),
                    types,
                    structs,
                    enums,
                    newtypes,
                    interner,
                    struct_state,
                    enum_state,
                    newtype_state,
                    diagnostics,
                );
            }
            VisitState::Done => {}
        },
        // Unconditionally traverse `[N]T` (even when `N == 0`, matching Go and Rust).
        TyKind::Array(elem, _) => {
            visit_value_ty(
                *elem,
                owner,
                member_span,
                types,
                structs,
                enums,
                newtypes,
                interner,
                struct_state,
                enum_state,
                newtype_state,
                diagnostics,
            );
        }
        TyKind::Option(inner) => {
            visit_value_ty(
                *inner,
                owner,
                member_span,
                types,
                structs,
                enums,
                newtypes,
                interner,
                struct_state,
                enum_state,
                newtype_state,
                diagnostics,
            );
        }
        TyKind::Result(ok, err) => {
            visit_value_ty(
                *ok,
                owner,
                member_span,
                types,
                structs,
                enums,
                newtypes,
                interner,
                struct_state,
                enum_state,
                newtype_state,
                diagnostics,
            );
            visit_value_ty(
                *err,
                owner,
                member_span,
                types,
                structs,
                enums,
                newtypes,
                interner,
                struct_state,
                enum_state,
                newtype_state,
                diagnostics,
            );
        }
        TyKind::Tuple(elems) => {
            for &elem in elems {
                visit_value_ty(
                    elem,
                    owner,
                    member_span,
                    types,
                    structs,
                    enums,
                    newtypes,
                    interner,
                    struct_state,
                    enum_state,
                    newtype_state,
                    diagnostics,
                );
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn report_cycle(
    owner: OwnerType,
    target_name: &str,
    member_span: Span,
    structs: &[StructDef],
    enums: &[EnumDef],
    newtypes: &[NewtypeDef],
    interner: &Interner,
    diagnostics: &mut DiagnosticBag,
) {
    match owner {
        OwnerType::Struct(sid) => {
            let name = interner.resolve(structs[sid.index()].name);
            diagnostics.push(
                Diagnostic::error(format!("recursive struct `{name}` has infinite size"))
                    .with_code("E0220")
                    .with_label(member_span, "recursive field without indirection")
                    .with_help(format!("use a pointer `*{target_name}` to break the cycle")),
            );
        }
        OwnerType::Enum(eid) => {
            let name = interner.resolve(enums[eid.index()].name);
            diagnostics.push(
                Diagnostic::error(format!("recursive enum `{name}` has infinite size"))
                    .with_code("E0240")
                    .with_label(member_span, "recursive variant without indirection")
                    .with_help(format!("use a pointer `*{target_name}` to break the cycle")),
            );
        }
        OwnerType::Newtype(nid) => {
            let name = interner.resolve(newtypes[nid.index()].name);
            diagnostics.push(
                Diagnostic::error(format!("recursive type `{name}` has infinite size"))
                    .with_code("E0401")
                    .with_label(member_span, "recursive underlying type without indirection")
                    .with_help(format!("use a pointer `*{target_name}` to break the cycle")),
            );
        }
    }
}

pub(crate) const MAX_OWNER_REENTRY_DEPTH: usize = 128;
pub(crate) const MAX_LAYOUT_ASSOC_DEPTH: usize = 128;

/// Static newtype-spine guard classification computed in O(V+E) over `newtypes`.
#[derive(Debug, Clone, Default)]
pub struct NewtypeGuardSet {
    on_static_cycle: Vec<bool>,
    has_assoc: Vec<bool>,
}

impl NewtypeGuardSet {
    #[inline]
    pub fn is_on_static_cycle(&self, nid: NewtypeId) -> bool {
        self.on_static_cycle
            .get(nid.index())
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    pub fn has_assoc(&self, nid: NewtypeId) -> bool {
        self.has_assoc.get(nid.index()).copied().unwrap_or(false)
    }

    #[inline]
    pub fn is_guarded(&self, nid: NewtypeId) -> bool {
        self.is_on_static_cycle(nid) || self.has_assoc(nid)
    }
}

/// Static nominal value-dependency guard classification computed in O(V+E) via iterative Tarjan SCC.
///
/// An owner `U` is on a static cycle iff `U` can reach itself in `>= 1` directed value-dependency
/// edges (descending iteratively through `Tuple`, `Array`, `Option`, `Result`, `Struct`, `Enum`,
/// `Newtype` — inspecting BOTH head nominals and their type arguments — while NOT descending
/// through `Ptr`, `Slice`, `Map`, `Chan`, `Func`, `Interface`).
#[derive(Debug, Clone, Default)]
pub struct NominalGuardSet {
    struct_on_cycle: Vec<bool>,
    enum_on_cycle: Vec<bool>,
    newtype_on_cycle: Vec<bool>,
    struct_reaches_assoc: Vec<bool>,
    enum_reaches_assoc: Vec<bool>,
    newtype_reaches_assoc: Vec<bool>,
    pub(crate) newtype_guards: NewtypeGuardSet,
}

impl NominalGuardSet {
    #[inline]
    pub fn is_on_static_cycle(&self, owner: OwnerType) -> bool {
        match owner {
            OwnerType::Struct(sid) => self
                .struct_on_cycle
                .get(sid.index())
                .copied()
                .unwrap_or(false),
            OwnerType::Enum(eid) => self
                .enum_on_cycle
                .get(eid.index())
                .copied()
                .unwrap_or(false),
            OwnerType::Newtype(nid) => self
                .newtype_on_cycle
                .get(nid.index())
                .copied()
                .unwrap_or(false),
        }
    }

    #[inline]
    pub fn reaches_assoc(&self, owner: OwnerType) -> bool {
        match owner {
            OwnerType::Struct(sid) => self
                .struct_reaches_assoc
                .get(sid.index())
                .copied()
                .unwrap_or(false),
            OwnerType::Enum(eid) => self
                .enum_reaches_assoc
                .get(eid.index())
                .copied()
                .unwrap_or(false),
            OwnerType::Newtype(nid) => self
                .newtype_reaches_assoc
                .get(nid.index())
                .copied()
                .unwrap_or(false),
        }
    }

    #[inline]
    pub fn is_guarded(&self, owner: OwnerType) -> bool {
        self.is_on_static_cycle(owner) || self.reaches_assoc(owner)
    }
}

/// Reusable per-package layout memoization cache plus cached static [`NominalGuardSet`].
#[derive(Debug, Clone, Default)]
pub struct LayoutCache {
    layouts: HashMap<TyId, Option<TypeLayout>>,
    guards: Option<NominalGuardSet>,
    guard_counts: (usize, usize, usize),
    raw_assoc_memo: HashMap<TyId, bool>,
}

impl LayoutCache {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn get(&self, ty: TyId) -> Option<&TypeLayout> {
        self.layouts.get(&ty).and_then(|v| v.as_ref())
    }

    pub fn clear(&mut self) {
        self.layouts.clear();
        self.guards = None;
        self.guard_counts = (0, 0, 0);
        self.raw_assoc_memo.clear();
    }

    fn ensure_guards(
        &mut self,
        types: &TypeArena,
        structs: &[StructDef],
        enums: &[EnumDef],
        newtypes: &[NewtypeDef],
    ) {
        let counts = (structs.len(), enums.len(), newtypes.len());
        if self.guards.is_none() || self.guard_counts != counts {
            self.guards = Some(compute_guarded_owners(types, structs, enums, newtypes));
            self.guard_counts = counts;
        }
    }
}

/// Iterative Tarjan SCC over an adjacency list `adj` (`0..n`).
/// Returns `(scc_id, scc_nodes)` where SCC indices are in reverse topological order
/// (sinks first: any cross-SCC edge `u -> v` satisfies `scc_id[v] < scc_id[u]`).
fn tarjan_scc_iterative(adj: &[Vec<usize>]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let n = adj.len();
    let mut index = vec![u32::MAX; n];
    let mut low = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut scc_id = vec![0usize; n];
    let mut scc_nodes: Vec<Vec<usize>> = Vec::new();
    let mut next_index = 0u32;
    let mut dfs_stack: Vec<(usize, usize)> = Vec::new();

    for start in 0..n {
        if index[start] != u32::MAX {
            continue;
        }
        index[start] = next_index;
        low[start] = next_index;
        next_index += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;
        dfs_stack.push((start, 0));

        while let Some((u, edge_idx)) = dfs_stack.last_mut() {
            let u = *u;
            if *edge_idx < adj[u].len() {
                let v = adj[u][*edge_idx];
                *edge_idx += 1;
                if index[v] == u32::MAX {
                    index[v] = next_index;
                    low[v] = next_index;
                    next_index += 1;
                    tarjan_stack.push(v);
                    on_stack[v] = true;
                    dfs_stack.push((v, 0));
                } else if on_stack[v] {
                    low[u] = low[u].min(index[v]);
                }
            } else {
                dfs_stack.pop();
                if let Some(&(parent, _)) = dfs_stack.last() {
                    low[parent] = low[parent].min(low[u]);
                }
                if low[u] == index[u] {
                    let cid = scc_nodes.len();
                    let mut members = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        scc_id[w] = cid;
                        members.push(w);
                        if w == u {
                            break;
                        }
                    }
                    scc_nodes.push(members);
                }
            }
        }
    }
    (scc_id, scc_nodes)
}

/// Computes static newtype-spine cycle and by-value `TyKind::Assoc` classification in O(V+E).
pub fn compute_guarded_newtypes(types: &TypeArena, newtypes: &[NewtypeDef]) -> NewtypeGuardSet {
    let n = newtypes.len();
    if n == 0 {
        return NewtypeGuardSet::default();
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut has_self_loop = vec![false; n];
    let mut has_assoc = vec![false; n];
    let mut stack: Vec<TyId> = Vec::new();
    let mut seen_tys: HashSet<TyId> = HashSet::new();
    let mut raw_assoc_memo: HashMap<TyId, bool> = HashMap::new();

    for (u, def) in newtypes.iter().enumerate() {
        // Detect any by-value `TyKind::Assoc` inside `def.underlying` (descending through
        // `Newtype`, `Array`, `Option`, `Result`, `Tuple`, `Struct` args, `Enum` args, while
        // staying `false` behind `Ptr`/`Slice`/`Map`/`Chan`/`Func`/`Interface`).
        has_assoc[u] = raw_ty_contains_by_val_assoc(types, def.underlying, &mut raw_assoc_memo);

        // Keep `adj` / `has_self_loop` strictly on the newtype peel spine (`TyKind::Newtype`).
        stack.clear();
        seen_tys.clear();
        stack.push(def.underlying);
        while let Some(ty) = stack.pop() {
            if !seen_tys.insert(ty) {
                continue;
            }
            match types.kind(ty) {
                TyKind::Newtype(target, args) => {
                    let v = target.index();
                    if v < n {
                        if v == u {
                            has_self_loop[u] = true;
                        }
                        adj[u].push(v);
                    }
                    stack.extend(args.iter().copied());
                }
                TyKind::Assoc { base, .. } => {
                    stack.push(*base);
                }
                _ => {}
            }
        }
    }

    let (_, scc_nodes) = tarjan_scc_iterative(&adj);
    let mut on_static_cycle = vec![false; n];
    for members in &scc_nodes {
        let cyclic = members.len() > 1 || members.iter().any(|&u| has_self_loop[u]);
        if cyclic {
            for &u in members {
                on_static_cycle[u] = true;
            }
        }
    }
    NewtypeGuardSet {
        on_static_cycle,
        has_assoc,
    }
}

/// Computes exact per-owner by-value type-parameter usage (`param_by_val[owner][k]`) via an
/// O(V+E) worklist fixed point over raw definitions.
///
/// `param_by_val[owner][k]` is `true` iff `Param(k)` appears in a by-value position of `owner`:
/// - directly in a by-value field/variant/underlying type (through `Array`, `Option`, `Result`,
///   `Tuple`), OR
/// - anywhere inside a by-value `TyKind::Assoc { base, .. }` base (conservatively traversing
///   all children of `base`, since an `impl` for `*T` or `Handle[T]` can project `type Item = T`),
/// - OR inside `args[j]` of a by-value `Struct`/`Enum`/`Newtype` `V` where `param_by_val[V][j]`
///   is `true` — and NOT behind `Ptr`/`Slice`/`Map`/`Chan`/`Func`/`Interface`.
fn compute_owner_param_by_val(
    types: &TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    newtypes: &[NewtypeDef],
) -> Vec<Vec<bool>> {
    let ns = structs.len();
    let ne = enums.len();
    let nn = newtypes.len();
    let total = ns + ne + nn;
    let mut param_by_val: Vec<Vec<bool>> = Vec::with_capacity(total);
    for s in structs {
        param_by_val.push(vec![false; s.type_params.len()]);
    }
    for e in enums {
        param_by_val.push(vec![false; e.type_params.len()]);
    }
    for nt in newtypes {
        param_by_val.push(vec![false; nt.type_params.len()]);
    }

    let mut worklist: VecDeque<usize> = (0..total).collect();
    let mut in_worklist = vec![true; total];
    let mut waiters: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    let mut stack: Vec<(TyId, bool)> = Vec::new();
    let mut seen: HashSet<(TyId, bool)> = HashSet::new();
    let mut changed_params: Vec<usize> = Vec::new();

    while let Some(u) = worklist.pop_front() {
        in_worklist[u] = false;
        stack.clear();
        seen.clear();
        changed_params.clear();

        if u < ns {
            for f in &structs[u].fields {
                stack.push((f.ty, false));
            }
        } else if u < ns + ne {
            for v in &enums[u - ns].variants {
                for &f in &v.fields {
                    stack.push((f, false));
                }
            }
        } else {
            stack.push((newtypes[u - ns - ne].underlying, false));
        }

        while let Some((ty, in_assoc_base)) = stack.pop() {
            if !seen.insert((ty, in_assoc_base)) {
                continue;
            }
            if in_assoc_base {
                match types.kind(ty) {
                    TyKind::Param(k, _) => {
                        let k = *k as usize;
                        if k >= param_by_val[u].len() {
                            param_by_val[u].resize(k + 1, false);
                        }
                        if !param_by_val[u][k] {
                            param_by_val[u][k] = true;
                            changed_params.push(k);
                        }
                    }
                    TyKind::Ptr(e)
                    | TyKind::Slice(e)
                    | TyKind::Array(e, _)
                    | TyKind::Chan(e)
                    | TyKind::Option(e) => stack.push((*e, true)),
                    TyKind::Map(a, b) | TyKind::Result(a, b) => {
                        stack.push((*a, true));
                        stack.push((*b, true));
                    }
                    TyKind::Struct(_, args)
                    | TyKind::Enum(_, args)
                    | TyKind::Newtype(_, args)
                    | TyKind::Tuple(args) => {
                        for &a in args {
                            stack.push((a, true));
                        }
                    }
                    TyKind::Func { params, ret, .. } => {
                        for &p in params {
                            stack.push((p, true));
                        }
                        stack.push((*ret, true));
                    }
                    TyKind::Assoc { base, .. } => stack.push((*base, true)),
                    _ => {}
                }
            } else {
                match types.kind(ty) {
                    TyKind::Param(k, _) => {
                        let k = *k as usize;
                        if k >= param_by_val[u].len() {
                            param_by_val[u].resize(k + 1, false);
                        }
                        if !param_by_val[u][k] {
                            param_by_val[u][k] = true;
                            changed_params.push(k);
                        }
                    }
                    TyKind::Array(e, _) | TyKind::Option(e) => stack.push((*e, false)),
                    TyKind::Result(a, b) => {
                        stack.push((*a, false));
                        stack.push((*b, false));
                    }
                    TyKind::Tuple(elems) => {
                        for &e in elems {
                            stack.push((e, false));
                        }
                    }
                    TyKind::Assoc { base, .. } => stack.push((*base, true)),
                    TyKind::Struct(sid, args) => {
                        let v = sid.index();
                        if v < ns {
                            for (j, &arg) in args.iter().enumerate() {
                                if param_by_val[v].get(j).copied().unwrap_or(false) {
                                    stack.push((arg, false));
                                } else {
                                    let list = waiters.entry((v, j)).or_default();
                                    if list.last() != Some(&u) {
                                        list.push(u);
                                    }
                                }
                            }
                        } else {
                            for &arg in args {
                                stack.push((arg, false));
                            }
                        }
                    }
                    TyKind::Enum(eid, args) => {
                        if eid.index() < ne {
                            let v = ns + eid.index();
                            for (j, &arg) in args.iter().enumerate() {
                                if param_by_val[v].get(j).copied().unwrap_or(false) {
                                    stack.push((arg, false));
                                } else {
                                    let list = waiters.entry((v, j)).or_default();
                                    if list.last() != Some(&u) {
                                        list.push(u);
                                    }
                                }
                            }
                        } else {
                            for &arg in args {
                                stack.push((arg, false));
                            }
                        }
                    }
                    TyKind::Newtype(nid, args) => {
                        if nid.index() < nn {
                            let v = ns + ne + nid.index();
                            for (j, &arg) in args.iter().enumerate() {
                                if param_by_val[v].get(j).copied().unwrap_or(false) {
                                    stack.push((arg, false));
                                } else {
                                    let list = waiters.entry((v, j)).or_default();
                                    if list.last() != Some(&u) {
                                        list.push(u);
                                    }
                                }
                            }
                        } else {
                            for &arg in args {
                                stack.push((arg, false));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        for k in changed_params.iter().copied() {
            if let Some(ws) = waiters.remove(&(u, k)) {
                for w in ws {
                    if !in_worklist[w] {
                        in_worklist[w] = true;
                        worklist.push_back(w);
                    }
                }
            }
        }
    }

    param_by_val
}

/// Computes static nominal value-dependency cycle & associated-type reachability across all
/// `structs`, `enums`, and `newtypes` in O(V+E).
pub fn compute_guarded_owners(
    types: &TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    newtypes: &[NewtypeDef],
) -> NominalGuardSet {
    let ns = structs.len();
    let ne = enums.len();
    let nn = newtypes.len();
    let total = ns + ne + nn;
    if total == 0 {
        return NominalGuardSet::default();
    }

    let param_by_val = compute_owner_param_by_val(types, structs, enums, newtypes);

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); total];
    let mut has_self_loop = vec![false; total];
    let mut has_assoc = vec![false; total];
    let mut stack: Vec<TyId> = Vec::new();
    let mut seen_tys: HashSet<TyId> = HashSet::new();

    let scan_roots = |u: usize,
                      roots: &[TyId],
                      adj: &mut [Vec<usize>],
                      has_self_loop: &mut [bool],
                      has_assoc: &mut [bool],
                      stack: &mut Vec<TyId>,
                      seen_tys: &mut HashSet<TyId>| {
        stack.clear();
        seen_tys.clear();
        stack.extend_from_slice(roots);
        while let Some(ty) = stack.pop() {
            if !seen_tys.insert(ty) {
                continue;
            }
            match types.kind(ty) {
                TyKind::Struct(sid, args) => {
                    let v = sid.index();
                    if v < ns {
                        if v == u {
                            has_self_loop[u] = true;
                        }
                        adj[u].push(v);
                        for (j, &arg) in args.iter().enumerate() {
                            if param_by_val[v].get(j).copied().unwrap_or(false) {
                                stack.push(arg);
                            }
                        }
                    } else {
                        stack.extend(args.iter().copied());
                    }
                }
                TyKind::Enum(eid, args) => {
                    if eid.index() < ne {
                        let v = ns + eid.index();
                        if v == u {
                            has_self_loop[u] = true;
                        }
                        adj[u].push(v);
                        for (j, &arg) in args.iter().enumerate() {
                            if param_by_val[v].get(j).copied().unwrap_or(false) {
                                stack.push(arg);
                            }
                        }
                    } else {
                        stack.extend(args.iter().copied());
                    }
                }
                TyKind::Newtype(nid, args) => {
                    if nid.index() < nn {
                        let v = ns + ne + nid.index();
                        if v == u {
                            has_self_loop[u] = true;
                        }
                        adj[u].push(v);
                        for (j, &arg) in args.iter().enumerate() {
                            if param_by_val[v].get(j).copied().unwrap_or(false) {
                                stack.push(arg);
                            }
                        }
                    } else {
                        stack.extend(args.iter().copied());
                    }
                }
                TyKind::Array(e, _) | TyKind::Option(e) => stack.push(*e),
                TyKind::Result(a, b) => {
                    stack.push(*a);
                    stack.push(*b);
                }
                TyKind::Tuple(elems) => stack.extend(elems.iter().copied()),
                TyKind::Assoc { base, .. } => {
                    has_assoc[u] = true;
                    stack.push(*base);
                }
                _ => {}
            }
        }
    };

    let mut roots: Vec<TyId> = Vec::new();
    for (i, s) in structs.iter().enumerate() {
        roots.clear();
        roots.extend(s.fields.iter().map(|f| f.ty));
        scan_roots(
            i,
            &roots,
            &mut adj,
            &mut has_self_loop,
            &mut has_assoc,
            &mut stack,
            &mut seen_tys,
        );
    }
    for (i, e) in enums.iter().enumerate() {
        roots.clear();
        for v in &e.variants {
            roots.extend_from_slice(&v.fields);
        }
        scan_roots(
            ns + i,
            &roots,
            &mut adj,
            &mut has_self_loop,
            &mut has_assoc,
            &mut stack,
            &mut seen_tys,
        );
    }
    for (i, nt) in newtypes.iter().enumerate() {
        roots.clear();
        roots.push(nt.underlying);
        scan_roots(
            ns + ne + i,
            &roots,
            &mut adj,
            &mut has_self_loop,
            &mut has_assoc,
            &mut stack,
            &mut seen_tys,
        );
    }

    let (scc_id, scc_nodes) = tarjan_scc_iterative(&adj);
    let mut on_cycle = vec![false; total];
    let mut scc_reaches_assoc = vec![false; scc_nodes.len()];
    let mut reaches_assoc = vec![false; total];

    // `scc_nodes` is in reverse topological order (sinks first), so a single pass propagates
    // `reaches_assoc` cleanly in O(V + E).
    for (cid, members) in scc_nodes.iter().enumerate() {
        let cyclic = members.len() > 1 || members.iter().any(|&u| has_self_loop[u]);
        let mut assoc = members.iter().any(|&u| has_assoc[u]);
        if !assoc {
            'edge: for &u in members {
                for &v in &adj[u] {
                    let vc = scc_id[v];
                    if vc != cid && scc_reaches_assoc[vc] {
                        assoc = true;
                        break 'edge;
                    }
                }
            }
        }
        scc_reaches_assoc[cid] = assoc;
        for &u in members {
            on_cycle[u] = cyclic;
            reaches_assoc[u] = assoc;
        }
    }

    let newtype_guards = compute_guarded_newtypes(types, newtypes);
    NominalGuardSet {
        struct_on_cycle: on_cycle[..ns].to_vec(),
        enum_on_cycle: on_cycle[ns..ns + ne].to_vec(),
        newtype_on_cycle: on_cycle[ns + ne..].to_vec(),
        struct_reaches_assoc: reaches_assoc[..ns].to_vec(),
        enum_reaches_assoc: reaches_assoc[ns..ns + ne].to_vec(),
        newtype_reaches_assoc: reaches_assoc[ns + ne..].to_vec(),
        newtype_guards,
    }
}

/// Returns `true` iff `root` reaches a `TyKind::Assoc` by value (descending iteratively through
/// `Array`, `Option`, `Result`, `Tuple`, `Struct` args, `Enum` args, `Newtype` args, and NOT
/// descending through `Ptr`, `Slice`, `Map`, `Chan`, `Func`, `Interface`). Memoized in O(V+E).
fn raw_ty_contains_by_val_assoc(
    types: &TypeArena,
    root: TyId,
    memo: &mut HashMap<TyId, bool>,
) -> bool {
    if let Some(&res) = memo.get(&root) {
        return res;
    }
    let mut stack: Vec<(TyId, bool)> = vec![(root, false)];
    while let Some((ty, expanded)) = stack.pop() {
        if memo.contains_key(&ty) {
            continue;
        }
        if !expanded {
            match types.kind(ty) {
                TyKind::Assoc { .. } => {
                    memo.insert(ty, true);
                }
                TyKind::Array(e, _) | TyKind::Option(e) => {
                    stack.push((ty, true));
                    if !memo.contains_key(e) {
                        stack.push((*e, false));
                    }
                }
                TyKind::Result(a, b) => {
                    stack.push((ty, true));
                    if !memo.contains_key(a) {
                        stack.push((*a, false));
                    }
                    if !memo.contains_key(b) {
                        stack.push((*b, false));
                    }
                }
                TyKind::Struct(_, args)
                | TyKind::Enum(_, args)
                | TyKind::Newtype(_, args)
                | TyKind::Tuple(args) => {
                    if args.is_empty() {
                        memo.insert(ty, false);
                    } else {
                        stack.push((ty, true));
                        for &a in args {
                            if !memo.contains_key(&a) {
                                stack.push((a, false));
                            }
                        }
                    }
                }
                _ => {
                    memo.insert(ty, false);
                }
            }
        } else {
            let has = match types.kind(ty) {
                TyKind::Array(e, _) | TyKind::Option(e) => memo.get(e).copied().unwrap_or(false),
                TyKind::Result(a, b) => {
                    memo.get(a).copied().unwrap_or(false) || memo.get(b).copied().unwrap_or(false)
                }
                TyKind::Struct(_, args)
                | TyKind::Enum(_, args)
                | TyKind::Newtype(_, args)
                | TyKind::Tuple(args) => args.iter().any(|a| memo.get(a).copied().unwrap_or(false)),
                _ => false,
            };
            memo.insert(ty, has);
        }
    }
    memo.get(&root).copied().unwrap_or(false)
}

#[inline]
const fn align_up(offset: u32, align: u32) -> u32 {
    if align <= 1 {
        offset
    } else {
        let mask = align - 1;
        match offset.checked_add(mask) {
            Some(v) => v & !mask,
            None => !mask,
        }
    }
}

#[inline]
const fn align_up_u64(offset: u64, align: u32) -> Option<u64> {
    if align <= 1 {
        Some(offset)
    } else {
        let mask = (align - 1) as u64;
        match offset.checked_add(mask) {
            Some(v) => Some(v & !mask),
            None => None,
        }
    }
}

#[inline]
fn empty_layout() -> TypeLayout {
    TypeLayout {
        size: 0,
        align: 1,
        field_offsets: Vec::new(),
        ptr_bitmap: 0,
        ext_ptr_bitmap: Vec::new(),
        size_overflowed: false,
        gc_bitmap_truncated: false,
        layout_aborted: false,
        assoc_overflowed: false,
    }
}

#[inline]
fn aborted_layout() -> TypeLayout {
    TypeLayout {
        size: 0,
        align: 1,
        field_offsets: Vec::new(),
        ptr_bitmap: 0,
        ext_ptr_bitmap: Vec::new(),
        size_overflowed: false,
        gc_bitmap_truncated: false,
        layout_aborted: true,
        assoc_overflowed: false,
    }
}

#[inline]
fn assoc_aborted_layout() -> TypeLayout {
    TypeLayout {
        size: 0,
        align: 1,
        field_offsets: Vec::new(),
        ptr_bitmap: 0,
        ext_ptr_bitmap: Vec::new(),
        size_overflowed: false,
        gc_bitmap_truncated: false,
        layout_aborted: true,
        assoc_overflowed: true,
    }
}

#[inline]
fn aborted_enum_layout(assoc_overflowed: bool) -> EnumLayout {
    EnumLayout {
        size: 0,
        align: 1,
        payload_offset: 0,
        variant_field_offsets: Vec::new(),
        ptr_bitmap: 0,
        ext_ptr_bitmap: Vec::new(),
        is_null_ptr_niche: false,
        size_overflowed: false,
        gc_bitmap_truncated: false,
        layout_aborted: true,
        assoc_overflowed,
    }
}

/// Returns `true` if `ty` contains any non-concrete type parameter, inference variable, or error
/// (treating `TyKind::Assoc` by inspecting its `base`). Iterative so deep types use O(1) stack.
fn assoc_base_is_non_concrete(types: &TypeArena, root: TyId) -> bool {
    let mut stack = vec![root];
    let mut seen: Option<HashSet<TyId>> = None;
    let mut steps = 0usize;
    while let Some(ty) = stack.pop() {
        steps += 1;
        if steps > 16 {
            let set = seen.get_or_insert_with(HashSet::new);
            if !set.insert(ty) {
                continue;
            }
        }
        match types.kind(ty) {
            TyKind::Param(_, _)
            | TyKind::TypeVar(_)
            | TyKind::IntVar(_)
            | TyKind::FloatVar(_)
            | TyKind::Error => return true,
            TyKind::Ptr(e)
            | TyKind::Slice(e)
            | TyKind::Array(e, _)
            | TyKind::Chan(e)
            | TyKind::Option(e)
            | TyKind::Assoc { base: e, .. } => stack.push(*e),
            TyKind::Map(a, b) | TyKind::Result(a, b) => {
                stack.push(*a);
                stack.push(*b);
            }
            TyKind::Struct(_, args)
            | TyKind::Enum(_, args)
            | TyKind::Newtype(_, args)
            | TyKind::Tuple(args) => stack.extend(args.iter().copied()),
            TyKind::Func { params, ret, .. } => {
                stack.extend(params.iter().copied());
                stack.push(*ret);
            }
            _ => {}
        }
    }
    false
}

/// Computes the structural term height of `root` iteratively in O(V+E) with memoization.
pub(crate) fn ty_height_iterative(
    types: &TypeArena,
    root: TyId,
    memo: &mut HashMap<TyId, usize>,
) -> usize {
    if let Some(&h) = memo.get(&root) {
        return h;
    }
    let mut stack: Vec<(TyId, bool)> = vec![(root, false)];
    while let Some((ty, expanded)) = stack.pop() {
        if memo.contains_key(&ty) {
            continue;
        }
        if !expanded {
            match types.kind(ty) {
                TyKind::Ptr(e)
                | TyKind::Slice(e)
                | TyKind::Array(e, _)
                | TyKind::Chan(e)
                | TyKind::Option(e)
                | TyKind::Assoc { base: e, .. } => {
                    stack.push((ty, true));
                    if !memo.contains_key(e) {
                        stack.push((*e, false));
                    }
                }
                TyKind::Map(a, b) | TyKind::Result(a, b) => {
                    stack.push((ty, true));
                    if !memo.contains_key(a) {
                        stack.push((*a, false));
                    }
                    if !memo.contains_key(b) {
                        stack.push((*b, false));
                    }
                }
                TyKind::Struct(_, args)
                | TyKind::Enum(_, args)
                | TyKind::Newtype(_, args)
                | TyKind::Tuple(args) => {
                    if args.is_empty() {
                        memo.insert(ty, 0);
                    } else {
                        stack.push((ty, true));
                        for &a in args {
                            if !memo.contains_key(&a) {
                                stack.push((a, false));
                            }
                        }
                    }
                }
                TyKind::Func { params, ret, .. } => {
                    stack.push((ty, true));
                    if !memo.contains_key(ret) {
                        stack.push((*ret, false));
                    }
                    for &p in params {
                        if !memo.contains_key(&p) {
                            stack.push((p, false));
                        }
                    }
                }
                _ => {
                    memo.insert(ty, 0);
                }
            }
        } else {
            let h = match types.kind(ty) {
                TyKind::Ptr(e)
                | TyKind::Slice(e)
                | TyKind::Array(e, _)
                | TyKind::Chan(e)
                | TyKind::Option(e)
                | TyKind::Assoc { base: e, .. } => 1 + memo.get(e).copied().unwrap_or(0),
                TyKind::Map(a, b) | TyKind::Result(a, b) => {
                    1 + memo
                        .get(a)
                        .copied()
                        .unwrap_or(0)
                        .max(memo.get(b).copied().unwrap_or(0))
                }
                TyKind::Struct(_, args)
                | TyKind::Enum(_, args)
                | TyKind::Newtype(_, args)
                | TyKind::Tuple(args) => {
                    let m = args
                        .iter()
                        .map(|a| memo.get(a).copied().unwrap_or(0))
                        .max()
                        .unwrap_or(0);
                    1 + m
                }
                TyKind::Func { params, ret, .. } => {
                    let mut m = memo.get(ret).copied().unwrap_or(0);
                    for p in params {
                        m = m.max(memo.get(p).copied().unwrap_or(0));
                    }
                    1 + m
                }
                _ => 0,
            };
            memo.insert(ty, h);
        }
    }
    memo.get(&root).copied().unwrap_or(0)
}

/// Tracks active statically-cyclic generic owners strictly along the current DFS path.
/// Only owners with `NominalGuardSet::is_on_static_cycle(owner) == true` ever enter this tracker;
/// acyclic non-assoc owners cannot recurse infinitely and are never capped.
/// Tracks `(prev_h, non_shrinking)` — updating `prev_h` to `h` on every push so strictly-shrinking
/// tails after an upward jump never false-abort — and aborts at `next_ns > MAX_OWNER_REENTRY_DEPTH`.
struct ActiveOwners {
    stacks: HashMap<OwnerType, Vec<(usize, usize)>>,
    height_memo: HashMap<TyId, usize>,
}

impl ActiveOwners {
    fn new() -> Self {
        Self {
            stacks: HashMap::new(),
            height_memo: HashMap::new(),
        }
    }

    fn enter(&mut self, owner: OwnerType, ty: TyId, types: &TypeArena) -> bool {
        let h = ty_height_iterative(types, ty, &mut self.height_memo);
        let stack = self.stacks.entry(owner).or_default();
        if let Some(&(prev_h, prev_non_shrinking)) = stack.last() {
            if h < prev_h {
                stack.push((h, prev_non_shrinking));
            } else {
                let next_ns = prev_non_shrinking + 1;
                if next_ns > MAX_OWNER_REENTRY_DEPTH {
                    return false;
                }
                stack.push((h, next_ns));
            }
        } else {
            stack.push((h, 0));
        }
        true
    }

    fn leave(&mut self, owner: OwnerType) {
        if let Some(stack) = self.stacks.get_mut(&owner) {
            stack.pop();
            if stack.is_empty() {
                self.stacks.remove(&owner);
            }
        }
    }
}

struct AggAcc {
    offset_u64: u64,
    size_overflowed: bool,
    gc_bitmap_truncated: bool,
    max_align: u32,
    field_offsets: Vec<u32>,
    ptr_bitmap: u64,
    ext_ptr_bitmap: Vec<u64>,
}

impl AggAcc {
    fn new(cap: usize) -> Self {
        Self {
            offset_u64: 0,
            size_overflowed: false,
            gc_bitmap_truncated: false,
            max_align: 1,
            field_offsets: Vec::with_capacity(cap),
            ptr_bitmap: 0,
            ext_ptr_bitmap: Vec::new(),
        }
    }

    fn push_field(&mut self, fl: &TypeLayout) {
        self.size_overflowed |= fl.size_overflowed;
        self.gc_bitmap_truncated |= fl.gc_bitmap_truncated;

        match align_up_u64(self.offset_u64, fl.align) {
            Some(aligned) => self.offset_u64 = aligned,
            None => {
                self.offset_u64 = u64::MAX;
                self.size_overflowed = true;
            }
        }
        let field_off_u32 = if self.offset_u64 <= u32::MAX as u64 {
            self.offset_u64 as u32
        } else {
            align_up(u32::MAX, fl.align)
        };
        self.field_offsets.push(field_off_u32);

        if fl.has_pointers() {
            if self.offset_u64 >= MAX_GC_TRACEABLE_BYTES as u64 {
                self.gc_bitmap_truncated = true;
            } else {
                self.gc_bitmap_truncated |= merge_ptr_bitmap(
                    &mut self.ptr_bitmap,
                    &mut self.ext_ptr_bitmap,
                    self.offset_u64 as u32,
                    fl.ptr_bitmap,
                    &fl.ext_ptr_bitmap,
                );
            }
        }
        match self.offset_u64.checked_add(fl.size as u64) {
            Some(next) => self.offset_u64 = next,
            None => {
                self.offset_u64 = u64::MAX;
                self.size_overflowed = true;
            }
        }
        self.max_align = self.max_align.max(fl.align);
    }

    fn finish(mut self) -> TypeLayout {
        trim_ext_bitmap(&mut self.ext_ptr_bitmap);
        let exact_size = align_up_u64(self.offset_u64, self.max_align);
        if exact_size.is_none_or(|s| s > i32::MAX as u64) {
            self.size_overflowed = true;
        }
        let size = exact_size
            .filter(|&s| s <= u32::MAX as u64)
            .map_or_else(|| align_up(u32::MAX, self.max_align), |s| s as u32);
        TypeLayout {
            size,
            align: self.max_align,
            field_offsets: self.field_offsets,
            ptr_bitmap: self.ptr_bitmap,
            ext_ptr_bitmap: self.ext_ptr_bitmap,
            size_overflowed: self.size_overflowed,
            gc_bitmap_truncated: self.gc_bitmap_truncated,
            layout_aborted: false,
            assoc_overflowed: false,
        }
    }
}

fn finish_array_layout(el: &TypeLayout, len: u64) -> TypeLayout {
    if el.layout_aborted {
        return if el.assoc_overflowed {
            assoc_aborted_layout()
        } else {
            aborted_layout()
        };
    }
    let exact_total = (el.size as u64)
        .checked_mul(len)
        .and_then(|t| align_up_u64(t, el.align));
    let size_overflowed =
        (len > 0 && el.size_overflowed) || exact_total.is_none_or(|t| t > i32::MAX as u64);
    let size = exact_total
        .filter(|&t| t <= u32::MAX as u64)
        .map_or_else(|| align_up(u32::MAX, el.align), |t| t as u32);

    let mut ptr_bitmap = 0u64;
    let mut ext_ptr_bitmap = Vec::new();
    let mut gc_bitmap_truncated = len > 0 && el.gc_bitmap_truncated;
    if len > 0 && !gc_bitmap_truncated && el.has_pointers() && el.size > 0 {
        debug_assert_eq!(
            el.size % 8,
            0,
            "pointer-bearing array element must be 8-byte aligned"
        );
        let total_words = ((1 + MAX_EXT_BITMAP_WORDS) * 64) as u64;
        let last_ptr_word = highest_ptr_word(el.ptr_bitmap, &el.ext_ptr_bitmap)
            .expect("has_pointers() implies at least one set bit");
        let stride_words = (el.size as u64) / 8;
        let max_word = (len - 1)
            .checked_mul(stride_words)
            .and_then(|base| base.checked_add(last_ptr_word));
        if max_word.is_none_or(|w| w >= total_words) {
            gc_bitmap_truncated = true;
        } else {
            for i in 0..len {
                let byte_off = (i * el.size as u64) as u32;
                let trunc = merge_ptr_bitmap(
                    &mut ptr_bitmap,
                    &mut ext_ptr_bitmap,
                    byte_off,
                    el.ptr_bitmap,
                    &el.ext_ptr_bitmap,
                );
                debug_assert!(!trunc);
            }
            trim_ext_bitmap(&mut ext_ptr_bitmap);
        }
    }
    TypeLayout {
        size,
        align: el.align,
        field_offsets: Vec::new(),
        ptr_bitmap,
        ext_ptr_bitmap,
        size_overflowed,
        gc_bitmap_truncated,
        layout_aborted: false,
        assoc_overflowed: false,
    }
}

fn finish_enum_layout(variant_layouts: &[TypeLayout]) -> EnumLayout {
    let max_payload_align = variant_layouts.iter().map(|l| l.align).max().unwrap_or(1);
    let max_payload_size = variant_layouts.iter().map(|l| l.size).max().unwrap_or(0);
    let mut size_overflowed = variant_layouts.iter().any(|l| l.size_overflowed);
    let mut gc_bitmap_truncated = variant_layouts.iter().any(|l| l.gc_bitmap_truncated);

    let total_align = max_payload_align.max(4);
    let payload_offset = if max_payload_size == 0 {
        4
    } else {
        align_up(4, max_payload_align)
    };
    let exact_size = if max_payload_size == 0 {
        Some(4u64)
    } else {
        (payload_offset as u64)
            .checked_add(max_payload_size as u64)
            .and_then(|s| align_up_u64(s, total_align))
    };
    if exact_size.is_none_or(|s| s > i32::MAX as u64) {
        size_overflowed = true;
    }
    let size = exact_size
        .filter(|&s| s <= u32::MAX as u64)
        .map_or_else(|| align_up(u32::MAX, total_align), |s| s as u32);

    let mut variant_field_offsets = Vec::with_capacity(variant_layouts.len());
    let mut ptr_bitmap = 0u64;
    let mut ext_ptr_bitmap = Vec::new();
    for vl in variant_layouts {
        let abs_offsets: Vec<u32> = vl
            .field_offsets
            .iter()
            .map(|&off| payload_offset.saturating_add(off))
            .collect();
        variant_field_offsets.push(abs_offsets);
        if vl.has_pointers() {
            gc_bitmap_truncated |= merge_ptr_bitmap(
                &mut ptr_bitmap,
                &mut ext_ptr_bitmap,
                payload_offset,
                vl.ptr_bitmap,
                &vl.ext_ptr_bitmap,
            );
        }
    }
    trim_ext_bitmap(&mut ext_ptr_bitmap);

    EnumLayout {
        size,
        align: total_align,
        payload_offset,
        variant_field_offsets,
        ptr_bitmap,
        ext_ptr_bitmap,
        is_null_ptr_niche: false,
        size_overflowed,
        gc_bitmap_truncated,
        layout_aborted: false,
        assoc_overflowed: false,
    }
}

enum LayoutFrame {
    Wrapper {
        ty: TyId,
        generic_owner: Option<OwnerType>,
        child: Option<(TyId, usize)>,
    },
    Array {
        ty: TyId,
        len: u64,
        elem: Option<(TyId, usize)>,
    },
    Aggregate {
        ty: TyId,
        generic_owner: Option<OwnerType>,
        raw_struct: Option<StructId>,
        fields: Vec<TyId>,
        next_idx: usize,
        assoc_depth: usize,
        acc: AggAcc,
    },
    Enum {
        ty: TyId,
        generic_owner: Option<OwnerType>,
        raw_enum: Option<EnumId>,
        variants: Vec<Vec<TyId>>,
        var_idx: usize,
        field_idx: usize,
        assoc_depth: usize,
        cur_acc: AggAcc,
        variant_layouts: Vec<TypeLayout>,
    },
}

impl LayoutFrame {
    fn ty(&self) -> TyId {
        match *self {
            LayoutFrame::Wrapper { ty, .. }
            | LayoutFrame::Array { ty, .. }
            | LayoutFrame::Aggregate { ty, .. }
            | LayoutFrame::Enum { ty, .. } => ty,
        }
    }

    fn generic_owner(&self) -> Option<OwnerType> {
        match *self {
            LayoutFrame::Wrapper { generic_owner, .. }
            | LayoutFrame::Aggregate { generic_owner, .. }
            | LayoutFrame::Enum { generic_owner, .. } => generic_owner,
            LayoutFrame::Array { .. } => None,
        }
    }
}

enum StartResult {
    Ready(TypeLayout),
    Pushed,
}

#[allow(clippy::too_many_arguments)]
fn try_start_ty(
    ty: TyId,
    assoc_depth: usize,
    types: &mut TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    newtypes: &[NewtypeDef],
    impls: &[InterfaceImpl],
    guards: &NominalGuardSet,
    cache: &HashMap<TyId, Option<TypeLayout>>,
    visiting: &mut HashSet<TyId>,
    active_owners: &mut ActiveOwners,
    stack: &mut Vec<LayoutFrame>,
) -> StartResult {
    match types.kind(ty).clone() {
        TyKind::Unit | TyKind::Error | TyKind::TypeVar(_) | TyKind::Param(_, _) => {
            StartResult::Ready(empty_layout())
        }
        TyKind::Bool | TyKind::I8 | TyKind::U8 => StartResult::Ready(TypeLayout {
            size: 1,
            align: 1,
            field_offsets: Vec::new(),
            ptr_bitmap: 0,
            ext_ptr_bitmap: Vec::new(),
            size_overflowed: false,
            gc_bitmap_truncated: false,
            layout_aborted: false,
            assoc_overflowed: false,
        }),
        TyKind::I16 | TyKind::U16 => StartResult::Ready(TypeLayout {
            size: 2,
            align: 2,
            field_offsets: Vec::new(),
            ptr_bitmap: 0,
            ext_ptr_bitmap: Vec::new(),
            size_overflowed: false,
            gc_bitmap_truncated: false,
            layout_aborted: false,
            assoc_overflowed: false,
        }),
        TyKind::I32 | TyKind::U32 | TyKind::F32 => StartResult::Ready(TypeLayout {
            size: 4,
            align: 4,
            field_offsets: Vec::new(),
            ptr_bitmap: 0,
            ext_ptr_bitmap: Vec::new(),
            size_overflowed: false,
            gc_bitmap_truncated: false,
            layout_aborted: false,
            assoc_overflowed: false,
        }),
        TyKind::Int
        | TyKind::Uint
        | TyKind::I64
        | TyKind::U64
        | TyKind::F64
        | TyKind::IntVar(_)
        | TyKind::FloatVar(_)
        | TyKind::Ast => StartResult::Ready(TypeLayout {
            size: 8,
            align: 8,
            field_offsets: Vec::new(),
            ptr_bitmap: 0,
            ext_ptr_bitmap: Vec::new(),
            size_overflowed: false,
            gc_bitmap_truncated: false,
            layout_aborted: false,
            assoc_overflowed: false,
        }),
        TyKind::Ptr(_) | TyKind::Map(_, _) | TyKind::Chan(_) => StartResult::Ready(TypeLayout {
            size: 8,
            align: 8,
            field_offsets: Vec::new(),
            ptr_bitmap: 1,
            ext_ptr_bitmap: Vec::new(),
            size_overflowed: false,
            gc_bitmap_truncated: false,
            layout_aborted: false,
            assoc_overflowed: false,
        }),
        // First-class function / closure fat pointer: (fn_ptr: *const () @ 0, env_ptr: *mut u8 @ 8).
        TyKind::Func { .. } => StartResult::Ready(TypeLayout {
            size: 16,
            align: 8,
            field_offsets: vec![0, 8],
            ptr_bitmap: 0b10,
            ext_ptr_bitmap: Vec::new(),
            size_overflowed: false,
            gc_bitmap_truncated: false,
            layout_aborted: false,
            assoc_overflowed: false,
        }),
        // Immutable string fat value: (ptr: *u8 @ 0, len: int @ 8).
        TyKind::String => StartResult::Ready(TypeLayout {
            size: 16,
            align: 8,
            field_offsets: vec![0, 8],
            ptr_bitmap: 1,
            ext_ptr_bitmap: Vec::new(),
            size_overflowed: false,
            gc_bitmap_truncated: false,
            layout_aborted: false,
            assoc_overflowed: false,
        }),
        // Dynamic slice header: (ptr: *T @ 0, len: int @ 8, cap: int @ 16).
        TyKind::Slice(_) => StartResult::Ready(TypeLayout {
            size: 24,
            align: 8,
            field_offsets: vec![0, 8, 16],
            ptr_bitmap: 1,
            ext_ptr_bitmap: Vec::new(),
            size_overflowed: false,
            gc_bitmap_truncated: false,
            layout_aborted: false,
            assoc_overflowed: false,
        }),
        // Fat pointer: (data_ptr: *u8 @ 0, vtable_ptr: *Vtable @ 8). Word 0 is a GC pointer.
        TyKind::Interface(_) => StartResult::Ready(TypeLayout {
            size: 16,
            align: 8,
            field_offsets: vec![0, 8],
            ptr_bitmap: 1,
            ext_ptr_bitmap: Vec::new(),
            size_overflowed: false,
            gc_bitmap_truncated: false,
            layout_aborted: false,
            assoc_overflowed: false,
        }),
        TyKind::Assoc { base, .. } => {
            if assoc_base_is_non_concrete(types, base) {
                return StartResult::Ready(empty_layout());
            }
            if let Some(Some(cached)) = cache.get(&ty) {
                return StartResult::Ready(cached.clone());
            }
            if visiting.contains(&ty) || assoc_depth + 1 > MAX_LAYOUT_ASSOC_DEPTH {
                return StartResult::Ready(assoc_aborted_layout());
            }
            let (resolved, ov) = crate::subst::substitute_ty_checked(types, ty, &[], impls);
            if ov
                || resolved == ty
                || resolved == TyId::ERROR
                || matches!(types.kind(resolved), TyKind::Assoc { .. })
            {
                return StartResult::Ready(if ov {
                    assoc_aborted_layout()
                } else {
                    aborted_layout()
                });
            }
            visiting.insert(ty);
            stack.push(LayoutFrame::Wrapper {
                ty,
                generic_owner: None,
                child: Some((resolved, assoc_depth + 1)),
            });
            StartResult::Pushed
        }
        TyKind::Newtype(nid, args) => {
            if let Some(Some(cached)) = cache.get(&ty) {
                return StartResult::Ready(cached.clone());
            }
            if visiting.contains(&ty) {
                return StartResult::Ready(aborted_layout());
            }
            let owner = OwnerType::Newtype(nid);
            let generic_owner =
                (!args.is_empty() && guards.is_on_static_cycle(owner)).then_some(owner);
            if let Some(owner) = generic_owner
                && !active_owners.enter(owner, ty, types)
            {
                return StartResult::Ready(aborted_layout());
            }
            let (underlying, status, assoc_hops) = types.peel_newtypes_detailed_with_guard(
                ty,
                newtypes,
                impls,
                &guards.newtype_guards,
            );
            match status {
                crate::PeelStatus::Ok => {}
                crate::PeelStatus::CycleOrDepthAborted => {
                    if let Some(owner) = generic_owner {
                        active_owners.leave(owner);
                    }
                    return StartResult::Ready(aborted_layout());
                }
                crate::PeelStatus::AssocOverflowed => {
                    if let Some(owner) = generic_owner {
                        active_owners.leave(owner);
                    }
                    return StartResult::Ready(assoc_aborted_layout());
                }
            }
            let next_assoc_depth = assoc_depth + assoc_hops;
            if next_assoc_depth > MAX_LAYOUT_ASSOC_DEPTH {
                if let Some(owner) = generic_owner {
                    active_owners.leave(owner);
                }
                return StartResult::Ready(assoc_aborted_layout());
            }
            visiting.insert(ty);
            stack.push(LayoutFrame::Wrapper {
                ty,
                generic_owner,
                child: Some((underlying, next_assoc_depth)),
            });
            StartResult::Pushed
        }
        TyKind::Array(elem, len) => {
            if let Some(Some(cached)) = cache.get(&ty) {
                return StartResult::Ready(cached.clone());
            }
            if visiting.contains(&ty) {
                return StartResult::Ready(aborted_layout());
            }
            visiting.insert(ty);
            stack.push(LayoutFrame::Array {
                ty,
                len,
                elem: Some((elem, assoc_depth)),
            });
            StartResult::Pushed
        }
        TyKind::Struct(sid, args) => {
            if let Some(Some(cached)) = cache.get(&ty) {
                return StartResult::Ready(cached.clone());
            }
            if visiting.contains(&ty) {
                return StartResult::Ready(aborted_layout());
            }
            let owner = OwnerType::Struct(sid);
            let is_generic = !args.is_empty();
            let generic_owner = (is_generic && guards.is_on_static_cycle(owner)).then_some(owner);
            if let Some(owner) = generic_owner
                && !active_owners.enter(owner, ty, types)
            {
                return StartResult::Ready(aborted_layout());
            }
            let (fields, local_ov) = types
                .struct_field_types_checked(ty, structs, impls)
                .unwrap_or_default();
            if local_ov {
                if let Some(owner) = generic_owner {
                    active_owners.leave(owner);
                }
                return StartResult::Ready(assoc_aborted_layout());
            }
            let cap = fields.len();
            visiting.insert(ty);
            stack.push(LayoutFrame::Aggregate {
                ty,
                generic_owner,
                raw_struct: is_generic.then_some(sid),
                fields,
                next_idx: 0,
                assoc_depth,
                acc: AggAcc::new(cap),
            });
            StartResult::Pushed
        }
        TyKind::Tuple(elems) => {
            if let Some(Some(cached)) = cache.get(&ty) {
                return StartResult::Ready(cached.clone());
            }
            if visiting.contains(&ty) {
                return StartResult::Ready(aborted_layout());
            }
            let cap = elems.len();
            visiting.insert(ty);
            stack.push(LayoutFrame::Aggregate {
                ty,
                generic_owner: None,
                raw_struct: None,
                fields: elems,
                next_idx: 0,
                assoc_depth,
                acc: AggAcc::new(cap),
            });
            StartResult::Pushed
        }
        TyKind::Enum(eid, args) => {
            if let Some(Some(cached)) = cache.get(&ty) {
                return StartResult::Ready(cached.clone());
            }
            if visiting.contains(&ty) {
                return StartResult::Ready(aborted_layout());
            }
            let owner = OwnerType::Enum(eid);
            let is_generic = !args.is_empty();
            let generic_owner = (is_generic && guards.is_on_static_cycle(owner)).then_some(owner);
            if let Some(owner) = generic_owner
                && !active_owners.enter(owner, ty, types)
            {
                return StartResult::Ready(aborted_layout());
            }
            let (variants, var_ov) = types
                .variant_payloads_checked(ty, enums, impls)
                .unwrap_or_default();
            if var_ov {
                if let Some(owner) = generic_owner {
                    active_owners.leave(owner);
                }
                return StartResult::Ready(assoc_aborted_layout());
            }
            let first_cap = variants.first().map_or(0, Vec::len);
            let var_cap = variants.len();
            visiting.insert(ty);
            stack.push(LayoutFrame::Enum {
                ty,
                generic_owner,
                raw_enum: is_generic.then_some(eid),
                variants,
                var_idx: 0,
                field_idx: 0,
                assoc_depth,
                cur_acc: AggAcc::new(first_cap),
                variant_layouts: Vec::with_capacity(var_cap),
            });
            StartResult::Pushed
        }
        TyKind::Option(inner) if matches!(types.kind(inner), TyKind::Ptr(_)) => {
            StartResult::Ready(TypeLayout {
                size: 8,
                align: 8,
                field_offsets: Vec::new(),
                ptr_bitmap: 1,
                ext_ptr_bitmap: Vec::new(),
                size_overflowed: false,
                gc_bitmap_truncated: false,
                layout_aborted: false,
                assoc_overflowed: false,
            })
        }
        TyKind::Option(_) | TyKind::Result(_, _) => {
            if let Some(Some(cached)) = cache.get(&ty) {
                return StartResult::Ready(cached.clone());
            }
            if visiting.contains(&ty) {
                return StartResult::Ready(aborted_layout());
            }
            let (variants, var_ov) = types
                .variant_payloads_checked(ty, enums, impls)
                .unwrap_or_default();
            if var_ov {
                return StartResult::Ready(assoc_aborted_layout());
            }
            let first_cap = variants.first().map_or(0, Vec::len);
            let var_cap = variants.len();
            visiting.insert(ty);
            stack.push(LayoutFrame::Enum {
                ty,
                generic_owner: None,
                raw_enum: None,
                variants,
                var_idx: 0,
                field_idx: 0,
                assoc_depth,
                cur_acc: AggAcc::new(first_cap),
                variant_layouts: Vec::with_capacity(var_cap),
            });
            StartResult::Pushed
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_ty_iterative(
    root_ty: TyId,
    initial_assoc_depth: usize,
    types: &mut TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    newtypes: &[NewtypeDef],
    impls: &[InterfaceImpl],
    guards: &NominalGuardSet,
    cache: &mut HashMap<TyId, Option<TypeLayout>>,
    raw_assoc_memo: &mut HashMap<TyId, bool>,
    visiting: &mut HashSet<TyId>,
    active_owners: &mut ActiveOwners,
) -> TypeLayout {
    if initial_assoc_depth > MAX_LAYOUT_ASSOC_DEPTH {
        return assoc_aborted_layout();
    }
    let mut stack: Vec<LayoutFrame> = Vec::new();
    let mut completed: Option<TypeLayout> = match try_start_ty(
        root_ty,
        initial_assoc_depth,
        types,
        structs,
        enums,
        newtypes,
        impls,
        guards,
        cache,
        visiting,
        active_owners,
        &mut stack,
    ) {
        StartResult::Ready(layout) => return layout,
        StartResult::Pushed => None,
    };

    while !stack.is_empty() {
        if let Some(child_layout) = completed.take() {
            if child_layout.layout_aborted {
                let frame = stack.pop().expect("non-empty stack");
                visiting.remove(&frame.ty());
                if let Some(owner) = frame.generic_owner() {
                    active_owners.leave(owner);
                }
                completed = Some(if child_layout.assoc_overflowed {
                    assoc_aborted_layout()
                } else {
                    aborted_layout()
                });
                continue;
            }
            match stack.last_mut().expect("non-empty stack") {
                LayoutFrame::Wrapper { .. } => {
                    let frame = stack.pop().expect("non-empty stack");
                    let ty = frame.ty();
                    visiting.remove(&ty);
                    if let Some(owner) = frame.generic_owner() {
                        active_owners.leave(owner);
                    }
                    cache.insert(ty, Some(child_layout.clone()));
                    completed = Some(child_layout);
                }
                LayoutFrame::Array { .. } => {
                    let LayoutFrame::Array { ty, len, .. } = stack.pop().expect("non-empty stack")
                    else {
                        unreachable!()
                    };
                    visiting.remove(&ty);
                    let layout = finish_array_layout(&child_layout, len);
                    if !layout.layout_aborted {
                        cache.insert(ty, Some(layout.clone()));
                    }
                    completed = Some(layout);
                }
                LayoutFrame::Aggregate { acc, .. } => {
                    acc.push_field(&child_layout);
                }
                LayoutFrame::Enum { cur_acc, .. } => {
                    cur_acc.push_field(&child_layout);
                }
            }
            continue;
        }

        let next_child: Option<(TyId, usize)> = match stack.last_mut().expect("non-empty stack") {
            LayoutFrame::Wrapper { child, .. } => child.take(),
            LayoutFrame::Array { elem, .. } => elem.take(),
            LayoutFrame::Aggregate {
                raw_struct,
                fields,
                next_idx,
                assoc_depth,
                ..
            } => {
                if *next_idx < fields.len() {
                    let idx = *next_idx;
                    let fty = fields[idx];
                    *next_idx += 1;
                    let child_depth = if let Some(sid) = *raw_struct {
                        let raw_f = structs[sid.index()].fields[idx].ty;
                        if raw_ty_contains_by_val_assoc(types, raw_f, raw_assoc_memo) {
                            *assoc_depth + 1
                        } else {
                            *assoc_depth
                        }
                    } else {
                        *assoc_depth
                    };
                    Some((fty, child_depth))
                } else {
                    None
                }
            }
            LayoutFrame::Enum {
                raw_enum,
                variants,
                var_idx,
                field_idx,
                assoc_depth,
                cur_acc,
                variant_layouts,
                ..
            } => {
                while *var_idx < variants.len() && *field_idx == variants[*var_idx].len() {
                    let next_cap = variants.get(*var_idx + 1).map_or(0, Vec::len);
                    let finished = std::mem::replace(cur_acc, AggAcc::new(next_cap)).finish();
                    variant_layouts.push(finished);
                    *var_idx += 1;
                    *field_idx = 0;
                }
                if *var_idx < variants.len() {
                    let v_i = *var_idx;
                    let f_i = *field_idx;
                    let fty = variants[v_i][f_i];
                    *field_idx += 1;
                    let child_depth = if let Some(eid) = *raw_enum {
                        let raw_f = enums[eid.index()].variants[v_i].fields[f_i];
                        if raw_ty_contains_by_val_assoc(types, raw_f, raw_assoc_memo) {
                            *assoc_depth + 1
                        } else {
                            *assoc_depth
                        }
                    } else {
                        *assoc_depth
                    };
                    Some((fty, child_depth))
                } else {
                    None
                }
            }
        };

        if let Some((child_ty, child_assoc_depth)) = next_child {
            if child_assoc_depth > MAX_LAYOUT_ASSOC_DEPTH {
                completed = Some(assoc_aborted_layout());
            } else if let StartResult::Ready(layout) = try_start_ty(
                child_ty,
                child_assoc_depth,
                types,
                structs,
                enums,
                newtypes,
                impls,
                guards,
                cache,
                visiting,
                active_owners,
                &mut stack,
            ) {
                completed = Some(layout);
            }
        } else {
            let frame = stack.pop().expect("non-empty stack");
            match frame {
                LayoutFrame::Aggregate {
                    ty,
                    generic_owner,
                    acc,
                    ..
                } => {
                    visiting.remove(&ty);
                    if let Some(owner) = generic_owner {
                        active_owners.leave(owner);
                    }
                    let layout = acc.finish();
                    cache.insert(ty, Some(layout.clone()));
                    completed = Some(layout);
                }
                LayoutFrame::Enum {
                    ty,
                    generic_owner,
                    variant_layouts,
                    ..
                } => {
                    visiting.remove(&ty);
                    if let Some(owner) = generic_owner {
                        active_owners.leave(owner);
                    }
                    let el = finish_enum_layout(&variant_layouts);
                    let layout = TypeLayout {
                        size: el.size,
                        align: el.align,
                        field_offsets: Vec::new(),
                        ptr_bitmap: el.ptr_bitmap,
                        ext_ptr_bitmap: el.ext_ptr_bitmap,
                        size_overflowed: el.size_overflowed,
                        gc_bitmap_truncated: el.gc_bitmap_truncated,
                        layout_aborted: false,
                        assoc_overflowed: false,
                    };
                    cache.insert(ty, Some(layout.clone()));
                    completed = Some(layout);
                }
                LayoutFrame::Wrapper { .. } | LayoutFrame::Array { .. } => {
                    unreachable!("wrapper/array frames always complete via child_layout")
                }
            }
        }
    }

    completed.expect("iterative layout must produce a result")
}

/// Computes the deterministic C/Go-aligned [`TypeLayout`] for any concrete `ty`.
pub fn layout_of(
    ty: TyId,
    types: &mut TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    newtypes: &[NewtypeDef],
    impls: &[InterfaceImpl],
) -> TypeLayout {
    let mut cache = LayoutCache::new();
    layout_of_cached(ty, types, structs, enums, newtypes, impls, &mut cache)
}

/// Computes [`TypeLayout`] for `ty` while reusing a caller-owned memoization `cache`
/// across multiple queries so validating an entire package stays strictly `O(V + E)`.
pub fn layout_of_cached(
    ty: TyId,
    types: &mut TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    newtypes: &[NewtypeDef],
    impls: &[InterfaceImpl],
    cache: &mut LayoutCache,
) -> TypeLayout {
    cache.ensure_guards(types, structs, enums, newtypes);
    let guards = cache.guards.as_ref().expect("ensured above");
    let mut visiting = HashSet::new();
    let mut active_owners = ActiveOwners::new();
    eval_ty_iterative(
        ty,
        0,
        types,
        structs,
        enums,
        newtypes,
        impls,
        guards,
        &mut cache.layouts,
        &mut cache.raw_assoc_memo,
        &mut visiting,
        &mut active_owners,
    )
}

/// Computes the C/Go-aligned layout for an arbitrary sequence of fields (used for tuples,
/// struct bodies, variant payloads, and goroutine argument packs).
pub fn layout_fields(
    fields: &[TyId],
    types: &mut TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    newtypes: &[NewtypeDef],
    impls: &[InterfaceImpl],
) -> TypeLayout {
    let mut cache = LayoutCache::new();
    layout_fields_cached(fields, types, structs, enums, newtypes, impls, &mut cache)
}

/// Computes [`TypeLayout`] for an arbitrary sequence of fields while reusing a caller-owned
/// memoization `cache`.
pub fn layout_fields_cached(
    fields: &[TyId],
    types: &mut TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    newtypes: &[NewtypeDef],
    impls: &[InterfaceImpl],
    cache: &mut LayoutCache,
) -> TypeLayout {
    cache.ensure_guards(types, structs, enums, newtypes);
    let guards = cache.guards.as_ref().expect("ensured above");
    let mut visiting = HashSet::new();
    let mut active_owners = ActiveOwners::new();
    let mut acc = AggAcc::new(fields.len());
    for &fty in fields {
        let fl = eval_ty_iterative(
            fty,
            0,
            types,
            structs,
            enums,
            newtypes,
            impls,
            guards,
            &mut cache.layouts,
            &mut cache.raw_assoc_memo,
            &mut visiting,
            &mut active_owners,
        );
        if fl.layout_aborted {
            return if fl.assoc_overflowed {
                assoc_aborted_layout()
            } else {
                aborted_layout()
            };
        }
        acc.push_field(&fl);
    }
    acc.finish()
}

/// Computes the tagged-union [`EnumLayout`] for `Enum`, `Option[T]`, `Result[T, E]`,
/// or a newtype wrapping one of them.
pub fn enum_layout_of(
    ty: TyId,
    types: &mut TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    newtypes: &[NewtypeDef],
    impls: &[InterfaceImpl],
) -> EnumLayout {
    let mut cache = LayoutCache::new();
    enum_layout_of_cached(ty, types, structs, enums, newtypes, impls, &mut cache)
}

/// Computes [`EnumLayout`] for `Enum`, `Option[T]`, `Result[T, E]`, or a newtype wrapping one
/// of them while reusing a caller-owned memoization `cache`.
pub fn enum_layout_of_cached(
    ty: TyId,
    types: &mut TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    newtypes: &[NewtypeDef],
    impls: &[InterfaceImpl],
    cache: &mut LayoutCache,
) -> EnumLayout {
    cache.ensure_guards(types, structs, enums, newtypes);
    let guards = cache.guards.as_ref().expect("ensured above");
    let mut peeled = ty;
    let mut peel_seen = HashSet::new();
    let mut assoc_depth = 0usize;
    loop {
        if !peel_seen.insert(peeled) {
            return aborted_enum_layout(false);
        }
        match types.kind(peeled).clone() {
            TyKind::Newtype(_, _) => {
                let (next, status, hops) = types.peel_newtypes_detailed_with_guard(
                    peeled,
                    newtypes,
                    impls,
                    &guards.newtype_guards,
                );
                match status {
                    crate::PeelStatus::Ok => {}
                    crate::PeelStatus::CycleOrDepthAborted => return aborted_enum_layout(false),
                    crate::PeelStatus::AssocOverflowed => return aborted_enum_layout(true),
                }
                assoc_depth += hops;
                if assoc_depth > MAX_LAYOUT_ASSOC_DEPTH {
                    return aborted_enum_layout(true);
                }
                peeled = next;
            }
            TyKind::Assoc { base, .. } => {
                if assoc_base_is_non_concrete(types, base) {
                    return EnumLayout::default();
                }
                assoc_depth += 1;
                if assoc_depth > MAX_LAYOUT_ASSOC_DEPTH {
                    return aborted_enum_layout(true);
                }
                let (next, ov) = crate::subst::substitute_ty_checked(types, peeled, &[], impls);
                if ov
                    || next == peeled
                    || next == TyId::ERROR
                    || matches!(types.kind(next), TyKind::Assoc { .. })
                {
                    return aborted_enum_layout(ov);
                }
                peeled = next;
            }
            _ => break,
        }
    }

    if let TyKind::Option(inner) = *types.kind(peeled)
        && matches!(types.kind(inner), TyKind::Ptr(_))
    {
        let el = EnumLayout {
            size: 8,
            align: 8,
            payload_offset: 0,
            variant_field_offsets: vec![vec![], vec![0]],
            ptr_bitmap: 1,
            ext_ptr_bitmap: Vec::new(),
            is_null_ptr_niche: true,
            size_overflowed: false,
            gc_bitmap_truncated: false,
            layout_aborted: false,
            assoc_overflowed: false,
        };
        cache.layouts.entry(peeled).or_insert_with(|| {
            Some(TypeLayout {
                size: 8,
                align: 8,
                field_offsets: Vec::new(),
                ptr_bitmap: 1,
                ext_ptr_bitmap: Vec::new(),
                size_overflowed: false,
                gc_bitmap_truncated: false,
                layout_aborted: false,
                assoc_overflowed: false,
            })
        });
        return el;
    }

    let (variants, var_ov) = types
        .variant_payloads_checked(peeled, enums, impls)
        .unwrap_or_default();
    if var_ov {
        return aborted_enum_layout(true);
    }

    let mut visiting = peel_seen;
    let mut active_owners = ActiveOwners::new();
    let (raw_enum, generic_owner) = match types.kind(peeled) {
        TyKind::Enum(eid, args) if !args.is_empty() => {
            let owner = OwnerType::Enum(*eid);
            (
                Some(*eid),
                guards.is_on_static_cycle(owner).then_some(owner),
            )
        }
        _ => (None, None),
    };
    if let Some(owner) = generic_owner
        && !active_owners.enter(owner, peeled, types)
    {
        return aborted_enum_layout(false);
    }

    let mut variant_layouts = Vec::with_capacity(variants.len());
    for (v_idx, fields) in variants.iter().enumerate() {
        let mut acc = AggAcc::new(fields.len());
        for (f_idx, &fty) in fields.iter().enumerate() {
            let field_assoc_depth = if let Some(eid) = raw_enum {
                let raw_f = enums[eid.index()].variants[v_idx].fields[f_idx];
                if raw_ty_contains_by_val_assoc(types, raw_f, &mut cache.raw_assoc_memo) {
                    assoc_depth + 1
                } else {
                    assoc_depth
                }
            } else {
                assoc_depth
            };
            let fl = eval_ty_iterative(
                fty,
                field_assoc_depth,
                types,
                structs,
                enums,
                newtypes,
                impls,
                guards,
                &mut cache.layouts,
                &mut cache.raw_assoc_memo,
                &mut visiting,
                &mut active_owners,
            );
            if fl.layout_aborted {
                return aborted_enum_layout(fl.assoc_overflowed);
            }
            acc.push_field(&fl);
        }
        variant_layouts.push(acc.finish());
    }

    let el = finish_enum_layout(&variant_layouts);
    cache.layouts.entry(peeled).or_insert_with(|| {
        Some(TypeLayout {
            size: el.size,
            align: el.align,
            field_offsets: Vec::new(),
            ptr_bitmap: el.ptr_bitmap,
            ext_ptr_bitmap: el.ext_ptr_bitmap.clone(),
            size_overflowed: el.size_overflowed,
            gc_bitmap_truncated: el.gc_bitmap_truncated,
            layout_aborted: false,
            assoc_overflowed: false,
        })
    });
    el
}
