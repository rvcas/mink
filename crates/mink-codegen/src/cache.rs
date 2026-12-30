//! Per-package CGU partitioning, deterministic 256-bit content hashing, and atomic
//! on-disk `.o` incremental object caching.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use cranelift_codegen::isa::CallConv;
use cranelift_frontend::FunctionBuilderContext;
use cranelift_module::{DataId, Linkage, Module};
use mink_ast::{BinaryOp, UnaryOp};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_mir::{
    GoTarget, MirFunction, MirPackage, MirSelectCase, MirStmt, Operand, Place, PlaceBase,
    Projection, Rvalue, Terminator,
};
use mink_span::{PkgId, SourceMap, Span};
use mink_types::{
    EnumLayout, Storage, TyId, TyKind, TypeLayout, enum_layout_of_cached, layout_of_cached,
    mangle_import_path,
};
use target_lexicon::{BinaryFormat as TripleBinaryFormat, Triple};

use crate::aot::{emit_c_main_wrapper, make_object_module_with_options};
use crate::dwarf::{
    CompiledFuncDebug, SourceLocTable, emit_aot_debug_table_with_symbol, emit_dwarf,
    extract_compiled_func_debug_with_name,
};
use crate::lower::{
    LayoutCache, compute_cgu_func_may_safepoint, compute_pack_layout, declare_cgu_extern_funcs,
    declare_cgu_fn_wrappers, declare_cgu_functions, declare_cgu_globals, declare_cgu_go_thunks,
    declare_cgu_vtables, declare_runtime_helpers, define_all_fn_wrappers, define_all_go_thunks,
    define_cgu_globals, define_cgu_vtables, lower_function, panic_frame_layout,
    validate_extern_funcs,
};
use crate::options::{CodegenOptions, OptLevel, validate_target_triple};

const CACHE_FORMAT_VERSION: u32 = 5;
const CRANELIFT_CACHE_TAG: &str = "cranelift-0.139.1";
const MAX_CGU_PREFIX_LEN: usize = 48;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Metadata for a single compiled or reused per-package CGU `.o` artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CguArtifact {
    pub name: String,
    pub hash: String,
    pub hit: bool,
    pub path: PathBuf,
}

/// Summary statistics and `.o` file paths returned by [`compile_cached_objects`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: usize,
    pub misses: usize,
    pub cgu_count: usize,
    pub object_paths: Vec<PathBuf>,
    pub cgus: Vec<CguArtifact>,
}

// ---------------------------------------------------------------------------
// Self-contained FIPS-180-4 SHA-256 (zero external crate dependencies)
// ---------------------------------------------------------------------------

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

impl Sha256 {
    fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().expect("64-byte slice");
            Self::compress(&mut self.state, &block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);

        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn finalize_hex(self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let digest = self.finalize();
        let mut s = String::with_capacity(64);
        for b in digest {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        s
    }

    fn update_tag(&mut self, tag: u8) {
        self.update(&[tag]);
    }

    fn update_bool(&mut self, v: bool) {
        self.update(&[u8::from(v)]);
    }

    fn update_u32(&mut self, v: u32) {
        self.update(&v.to_le_bytes());
    }

    fn update_u64(&mut self, v: u64) {
        self.update(&v.to_le_bytes());
    }

    fn update_i64(&mut self, v: i64) {
        self.update(&v.to_le_bytes());
    }

    fn update_str(&mut self, s: &str) {
        self.update_u64(s.len() as u64);
        self.update(s.as_bytes());
    }
}

// ---------------------------------------------------------------------------
// Deterministic Canonical Closure Symbol Renumbering (CGU Mode Only)
// ---------------------------------------------------------------------------

struct ClosureEntry<'a> {
    func_idx: usize,
    canonical_prefix: String,
    raw_ids: Vec<u32>,
    tail: &'a str,
}

fn parse_one_closure_segment(s: &str) -> Option<(u32, &str)> {
    let rest = s.strip_prefix("__closure_")?;
    let end = rest.find("__").unwrap_or(rest.len());
    let digits = &rest[..end];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let id = digits.parse::<u32>().ok()?;
    Some((id, &rest[end..]))
}

fn parse_closure_name<'a>(
    name: &'a str,
    known_owners: &HashSet<&str>,
) -> Option<(&'a str, Vec<u32>, &'a str)> {
    let mut best_start: Option<usize> = None;
    let mut search_from = 0usize;
    while let Some(rel) = name[search_from..].find("__closure_") {
        let pos = search_from + rel;
        if parse_one_closure_segment(&name[pos..]).is_some()
            && (known_owners.contains(&name[..pos]) || best_start.is_none())
        {
            best_start = Some(pos);
        }
        search_from = pos + "__closure_".len();
    }
    let start = best_start?;
    let owner = &name[..start];
    let mut rest = &name[start..];
    let mut ids = Vec::new();
    while let Some((id, next_rest)) = parse_one_closure_segment(rest) {
        ids.push(id);
        rest = next_rest;
    }
    if ids.is_empty() {
        return None;
    }
    Some((owner, ids, rest))
}

/// Renumbers every `__closure_<global_id>` segment on closure functions to a deterministic
/// 0-based local ordinal within its enclosing `(canonical_owner, tail)` group (processing
/// outer closure segments before nested ones), guaranteeing strict injectivity across all
/// functions in the package and complete invariance to unrelated packages or functions.
fn canonicalize_func_names_from_entries(
    entries: &[(&str, bool)],
    known_globals: &[&str],
) -> Vec<String> {
    let mut known_owners: HashSet<&str> =
        HashSet::with_capacity(entries.len() + known_globals.len());
    for &(name, is_closure) in entries {
        if !is_closure {
            known_owners.insert(name);
        }
    }
    for &g in known_globals {
        known_owners.insert(g);
    }

    let mut canonical: Vec<String> = entries.iter().map(|&(name, _)| name.to_owned()).collect();
    let mut used_names: HashSet<String> = HashSet::with_capacity(entries.len());
    let mut closures: Vec<ClosureEntry<'_>> = Vec::new();

    for (idx, &(name, is_closure)) in entries.iter().enumerate() {
        if is_closure && let Some((owner, raw_ids, tail)) = parse_closure_name(name, &known_owners)
        {
            closures.push(ClosureEntry {
                func_idx: idx,
                canonical_prefix: owner.to_owned(),
                raw_ids,
                tail,
            });
        } else {
            used_names.insert(name.to_owned());
        }
    }

    let max_depth = closures.iter().map(|c| c.raw_ids.len()).max().unwrap_or(0);
    for depth in 0..max_depth {
        let mut groups: BTreeMap<(String, &str), BTreeSet<u32>> = BTreeMap::new();
        for c in &closures {
            if c.raw_ids.len() > depth {
                groups
                    .entry((c.canonical_prefix.clone(), c.tail))
                    .or_default()
                    .insert(c.raw_ids[depth]);
            }
        }
        let mut ord_map: HashMap<(String, &str, u32), usize> = HashMap::new();
        for ((prefix, tail), ids) in groups {
            for (ord, raw_id) in ids.into_iter().enumerate() {
                ord_map.insert((prefix.clone(), tail, raw_id), ord);
            }
        }
        for c in &mut closures {
            if c.raw_ids.len() > depth {
                let raw_id = c.raw_ids[depth];
                let ord = ord_map[&(c.canonical_prefix.clone(), c.tail, raw_id)];
                let _ = write!(c.canonical_prefix, "__closure_{ord}");
            }
        }
    }

    let mut finalized: Vec<(String, Vec<u32>, usize)> = closures
        .into_iter()
        .map(|c| {
            let candidate = format!("{}{}", c.canonical_prefix, c.tail);
            (candidate, c.raw_ids, c.func_idx)
        })
        .collect();
    finalized.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.len().cmp(&b.1.len()))
            .then_with(|| a.1.cmp(&b.1))
    });

    for (candidate, _raw_ids, func_idx) in finalized {
        if used_names.insert(candidate.clone()) {
            canonical[func_idx] = candidate;
        } else {
            let mut k = 1u32;
            loop {
                let alt = format!("{candidate}__c{k}");
                if used_names.insert(alt.clone()) {
                    canonical[func_idx] = alt;
                    break;
                }
                k += 1;
            }
        }
    }

    debug_assert_eq!(
        used_names.len(),
        entries.len(),
        "canonical CGU function name mapping must be strictly injective"
    );
    canonical
}

fn build_canonical_func_names(pkg: &MirPackage) -> Vec<String> {
    let entries: Vec<(&str, bool)> = pkg
        .functions
        .iter()
        .map(|f| (f.name.as_str(), f.is_closure))
        .collect();
    let known_globals: Vec<&str> = pkg.globals.iter().map(|g| g.link_name.as_str()).collect();
    canonicalize_func_names_from_entries(&entries, &known_globals)
}

// ---------------------------------------------------------------------------
// Per-Package CGU Partitioning & Exhaustive Cross-CGU Reference Collection
// ---------------------------------------------------------------------------

struct CguPlan {
    cgu_id: String,
    is_entry: bool,
    /// Indices into `pkg.functions`, sorted ascending by canonical function name.
    owned_funcs: Vec<usize>,
    /// Indices into `pkg.globals`, sorted ascending by `g.link_name`.
    owned_globals: Vec<usize>,
    /// Entry CGU only: all `pkg.vtables` indices, sorted ascending by `vt.name`.
    owned_vtables: Vec<usize>,
    /// Entry CGU only: eligible 0-arg non-aggregate-return `main` function index.
    c_main_idx: Option<usize>,
    /// Entry CGU only: sorted `__mink_debug_table_<cgu_id>` names of non-entry CGUs with >=1 fn.
    imported_debug_tables: Vec<String>,
}

struct CguRefs {
    imported_funcs: Vec<usize>,
    imported_globals: Vec<usize>,
    imported_vtables: Vec<usize>,
    imported_externs: Vec<usize>,
}

fn stable_pkg_cgu_id(pkg: &MirPackage, pkg_id: PkgId) -> String {
    let import_path = pkg
        .pkg_import_paths
        .get(pkg_id.index())
        .map(String::as_str)
        .unwrap_or("");
    if pkg_id == PkgId::ROOT || import_path.is_empty() {
        "root".to_owned()
    } else {
        format!("pkg_{}", mangle_import_path(import_path))
    }
}

fn find_eligible_c_main(pkg: &MirPackage) -> Option<usize> {
    pkg.functions
        .iter()
        .enumerate()
        .find(|(_, f)| {
            f.name == "main"
                && Some(f.id) != pkg.pkg_init
                && f.params.is_empty()
                && !pkg.types.is_aggregate(f.return_ty)
        })
        .map(|(idx, _)| idx)
}

fn partition_cgus(pkg: &MirPackage, canonical_names: &[String]) -> Vec<CguPlan> {
    let mut pkg_funcs: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut pkg_globals: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut entry_funcs: Vec<usize> = Vec::new();

    for (idx, func) in pkg.functions.iter().enumerate() {
        if func.is_mono_instance || pkg.pkg_init == Some(func.id) {
            entry_funcs.push(idx);
        } else {
            let cid = stable_pkg_cgu_id(pkg, func.pkg);
            pkg_funcs.entry(cid).or_default().push(idx);
        }
    }

    for (idx, g) in pkg.globals.iter().enumerate() {
        let cid = stable_pkg_cgu_id(pkg, g.pkg);
        pkg_globals.entry(cid).or_default().push(idx);
    }

    let mut all_pkg_cgu_ids: BTreeSet<String> = BTreeSet::new();
    all_pkg_cgu_ids.extend(pkg_funcs.keys().cloned());
    all_pkg_cgu_ids.extend(pkg_globals.keys().cloned());

    // Deterministic order: non-root package CGUs sorted ascending by `cgu_id`, then `root`.
    let mut ordered_pkg_ids: Vec<String> = Vec::with_capacity(all_pkg_cgu_ids.len());
    let mut has_root = false;
    for cid in all_pkg_cgu_ids {
        if cid == "root" {
            has_root = true;
        } else {
            ordered_pkg_ids.push(cid);
        }
    }
    if has_root {
        ordered_pkg_ids.push("root".to_owned());
    }

    let mut plans: Vec<CguPlan> = Vec::with_capacity(ordered_pkg_ids.len() + 1);
    let mut imported_debug_tables: Vec<String> = Vec::new();

    for cid in ordered_pkg_ids {
        let mut owned_funcs = pkg_funcs.remove(&cid).unwrap_or_default();
        owned_funcs.sort_by(|&a, &b| canonical_names[a].cmp(&canonical_names[b]));
        let mut owned_globals = pkg_globals.remove(&cid).unwrap_or_default();
        owned_globals.sort_by(|&a, &b| pkg.globals[a].link_name.cmp(&pkg.globals[b].link_name));
        if !owned_funcs.is_empty() {
            imported_debug_tables.push(format!("__mink_debug_table_{cid}"));
        }
        plans.push(CguPlan {
            cgu_id: cid,
            is_entry: false,
            owned_funcs,
            owned_globals,
            owned_vtables: Vec::new(),
            c_main_idx: None,
            imported_debug_tables: Vec::new(),
        });
    }
    imported_debug_tables.sort();

    entry_funcs.sort_by(|&a, &b| canonical_names[a].cmp(&canonical_names[b]));
    let mut entry_vtables: Vec<usize> = (0..pkg.vtables.len()).collect();
    entry_vtables.sort_by(|&a, &b| pkg.vtables[a].name.cmp(&pkg.vtables[b].name));
    let c_main_idx = find_eligible_c_main(pkg);

    if !entry_funcs.is_empty() || !entry_vtables.is_empty() || c_main_idx.is_some() {
        plans.push(CguPlan {
            cgu_id: "entry".to_owned(),
            is_entry: true,
            owned_funcs: entry_funcs,
            owned_globals: Vec::new(),
            owned_vtables: entry_vtables,
            c_main_idx,
            imported_debug_tables,
        });
    }

    if plans.is_empty() {
        plans.push(CguPlan {
            cgu_id: "root".to_owned(),
            is_entry: false,
            owned_funcs: Vec::new(),
            owned_globals: Vec::new(),
            owned_vtables: Vec::new(),
            c_main_idx: None,
            imported_debug_tables: Vec::new(),
        });
    }

    plans
}

fn collect_place_refs(
    place: &Place,
    owned_globals: &[bool],
    imported_globals: &mut BTreeSet<usize>,
) {
    match place.base {
        PlaceBase::Local(_) => {}
        PlaceBase::Global(gid) => {
            if !owned_globals[gid.index()] {
                imported_globals.insert(gid.index());
            }
        }
    }
    for proj in &place.projections {
        match proj {
            Projection::Deref
            | Projection::Field(_)
            | Projection::VariantField { .. }
            | Projection::Index(_) => {}
        }
    }
}

fn collect_operand_refs(
    op: &Operand,
    owned_globals: &[bool],
    imported_globals: &mut BTreeSet<usize>,
) {
    match op {
        Operand::Place(place) => collect_place_refs(place, owned_globals, imported_globals),
        Operand::ConstInt(_, _) | Operand::ConstFloat(_, _) | Operand::ConstBool(_) => {}
    }
}

/// Exhaustively collects cross-CGU references (ZERO wildcard `_ =>` arms on MIR enums!)
/// so each CGU declares `Linkage::Import` strictly for symbols it actually references.
fn collect_cgu_refs(
    pkg: &MirPackage,
    canonical_names: &[String],
    plan: &CguPlan,
    owned_func_mask: &[bool],
    owned_global_mask: &[bool],
) -> CguRefs {
    let mut ref_funcs: BTreeSet<usize> = BTreeSet::new();
    let mut ref_globals: BTreeSet<usize> = BTreeSet::new();
    let mut ref_vtables: BTreeSet<usize> = BTreeSet::new();
    let mut ref_externs: BTreeSet<usize> = BTreeSet::new();

    if plan.is_entry {
        for &vt_idx in &plan.owned_vtables {
            for &target_mono in &pkg.vtables[vt_idx].methods {
                if !owned_func_mask[target_mono.index()] {
                    ref_funcs.insert(target_mono.index());
                }
            }
        }
        if let Some(main_idx) = plan.c_main_idx
            && !owned_func_mask[main_idx]
        {
            ref_funcs.insert(main_idx);
        }
    }

    for &func_idx in &plan.owned_funcs {
        let func = &pkg.functions[func_idx];
        for bb in &func.blocks {
            for stmt in &bb.stmts {
                match stmt {
                    MirStmt::HeapAlloc { .. }
                    | MirStmt::GcCollect
                    | MirStmt::PanicLeave
                    | MirStmt::PanicRethrow => {}
                    MirStmt::Assign { dst, rvalue } => {
                        collect_place_refs(dst, owned_global_mask, &mut ref_globals);
                        match rvalue {
                            Rvalue::Use(op)
                            | Rvalue::Unary { operand: op, .. }
                            | Rvalue::Cast { operand: op, .. }
                            | Rvalue::EnumTag(op)
                            | Rvalue::StrFromRune { rune: op, .. }
                            | Rvalue::StrToBytes(op)
                            | Rvalue::BytesToStr(op)
                            | Rvalue::StrToRunes(op)
                            | Rvalue::RunesToStr(op)
                            | Rvalue::SliceAlloc { cap: op, .. }
                            | Rvalue::Len { target: op, .. }
                            | Rvalue::Cap { target: op, .. }
                            | Rvalue::ChanNew { cap: op, .. }
                            | Rvalue::ChanRecv { chan: op, .. }
                            | Rvalue::ArrayRepeat { elem: op, .. }
                            | Rvalue::UpcastInterface { src: op, .. } => {
                                collect_operand_refs(op, owned_global_mask, &mut ref_globals);
                            }
                            Rvalue::ZeroInit | Rvalue::Recover | Rvalue::StrLit(_) => {}
                            Rvalue::MapNew { .. } => {}
                            Rvalue::Binary { lhs, rhs, .. }
                            | Rvalue::StrConcat { lhs, rhs }
                            | Rvalue::StrEq { lhs, rhs, .. } => {
                                collect_operand_refs(lhs, owned_global_mask, &mut ref_globals);
                                collect_operand_refs(rhs, owned_global_mask, &mut ref_globals);
                            }
                            Rvalue::StrIndex { base, index } => {
                                collect_operand_refs(base, owned_global_mask, &mut ref_globals);
                                collect_operand_refs(index, owned_global_mask, &mut ref_globals);
                            }
                            Rvalue::StrDecodeRune { base, offset } => {
                                collect_operand_refs(base, owned_global_mask, &mut ref_globals);
                                collect_operand_refs(offset, owned_global_mask, &mut ref_globals);
                            }
                            Rvalue::SliceAppend { slice, elem, .. } => {
                                collect_operand_refs(slice, owned_global_mask, &mut ref_globals);
                                collect_operand_refs(elem, owned_global_mask, &mut ref_globals);
                            }
                            Rvalue::SliceSub {
                                base, low, high, ..
                            } => {
                                collect_operand_refs(base, owned_global_mask, &mut ref_globals);
                                if let Some(l) = low {
                                    collect_operand_refs(l, owned_global_mask, &mut ref_globals);
                                }
                                if let Some(h) = high {
                                    collect_operand_refs(h, owned_global_mask, &mut ref_globals);
                                }
                            }
                            Rvalue::MapGet { map, key, .. } => {
                                collect_operand_refs(map, owned_global_mask, &mut ref_globals);
                                collect_operand_refs(key, owned_global_mask, &mut ref_globals);
                            }
                            Rvalue::AddrOf(place) => {
                                collect_place_refs(place, owned_global_mask, &mut ref_globals);
                            }
                            Rvalue::Aggregate(ops)
                            | Rvalue::EnumInit { fields: ops, .. }
                            | Rvalue::MacroIntrinsic { args: ops, .. }
                            | Rvalue::StdIntrinsic { args: ops, .. } => {
                                for op in ops {
                                    collect_operand_refs(op, owned_global_mask, &mut ref_globals);
                                }
                            }
                            Rvalue::MakeInterface { vtable, value, .. } => {
                                if !plan.is_entry {
                                    ref_vtables.insert(vtable.index());
                                }
                                collect_operand_refs(value, owned_global_mask, &mut ref_globals);
                            }
                            Rvalue::MakeClosure {
                                func: target,
                                captures,
                            } => {
                                if !owned_func_mask[target.index()] {
                                    ref_funcs.insert(target.index());
                                }
                                for cap in captures {
                                    collect_operand_refs(cap, owned_global_mask, &mut ref_globals);
                                }
                            }
                            Rvalue::MakeFnValue { func: target } => {
                                if !owned_func_mask[target.index()] {
                                    ref_funcs.insert(target.index());
                                }
                            }
                            Rvalue::Select { cases, .. } => {
                                for case in cases {
                                    match case {
                                        MirSelectCase::Recv { chan, .. } => {
                                            collect_operand_refs(
                                                chan,
                                                owned_global_mask,
                                                &mut ref_globals,
                                            );
                                        }
                                        MirSelectCase::Send { chan, value, .. } => {
                                            collect_operand_refs(
                                                chan,
                                                owned_global_mask,
                                                &mut ref_globals,
                                            );
                                            collect_operand_refs(
                                                value,
                                                owned_global_mask,
                                                &mut ref_globals,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    MirStmt::MapSet { map, key, val, .. } => {
                        collect_operand_refs(map, owned_global_mask, &mut ref_globals);
                        collect_operand_refs(key, owned_global_mask, &mut ref_globals);
                        collect_operand_refs(val, owned_global_mask, &mut ref_globals);
                    }
                    MirStmt::MapDelete { map, key, .. } => {
                        collect_operand_refs(map, owned_global_mask, &mut ref_globals);
                        collect_operand_refs(key, owned_global_mask, &mut ref_globals);
                    }
                    MirStmt::MapSnapshot { map, .. } => {
                        collect_operand_refs(map, owned_global_mask, &mut ref_globals);
                    }
                    MirStmt::GoSpawn { target, args, .. } => {
                        match target {
                            GoTarget::Direct(callee) => {
                                if !owned_func_mask[callee.index()] {
                                    ref_funcs.insert(callee.index());
                                }
                            }
                            GoTarget::Dynamic { receiver, .. } => {
                                collect_operand_refs(receiver, owned_global_mask, &mut ref_globals);
                            }
                            GoTarget::Indirect { callee, .. } => {
                                collect_operand_refs(callee, owned_global_mask, &mut ref_globals);
                            }
                        }
                        for arg in args {
                            collect_operand_refs(arg, owned_global_mask, &mut ref_globals);
                        }
                    }
                    MirStmt::ChanSend { chan, value, .. } => {
                        collect_operand_refs(chan, owned_global_mask, &mut ref_globals);
                        collect_operand_refs(value, owned_global_mask, &mut ref_globals);
                    }
                    MirStmt::ChanClose { chan } => {
                        collect_operand_refs(chan, owned_global_mask, &mut ref_globals);
                    }
                    MirStmt::MacroIntrinsicVoid { args, .. }
                    | MirStmt::StdIntrinsicVoid { args, .. } => {
                        for arg in args {
                            collect_operand_refs(arg, owned_global_mask, &mut ref_globals);
                        }
                    }
                    MirStmt::RegisterGlobal { global, owner_tag } => {
                        if !owned_global_mask[global.index()] {
                            ref_globals.insert(global.index());
                        }
                        collect_operand_refs(owner_tag, owned_global_mask, &mut ref_globals);
                    }
                }
            }

            match &bb.term {
                Terminator::Goto(_) | Terminator::Unreachable => {}
                Terminator::Branch { cond, .. } => {
                    collect_operand_refs(cond, owned_global_mask, &mut ref_globals);
                }
                Terminator::Call { callee, args, .. } => {
                    if !owned_func_mask[callee.index()] {
                        ref_funcs.insert(callee.index());
                    }
                    for arg in args {
                        collect_operand_refs(arg, owned_global_mask, &mut ref_globals);
                    }
                }
                Terminator::CallIndirect { callee, args, .. } => {
                    collect_operand_refs(callee, owned_global_mask, &mut ref_globals);
                    for arg in args {
                        collect_operand_refs(arg, owned_global_mask, &mut ref_globals);
                    }
                }
                Terminator::VtableCall { receiver, args, .. } => {
                    collect_operand_refs(receiver, owned_global_mask, &mut ref_globals);
                    for arg in args {
                        collect_operand_refs(arg, owned_global_mask, &mut ref_globals);
                    }
                }
                Terminator::CallExtern { callee, args, .. } => {
                    ref_externs.insert(callee.index());
                    for arg in args {
                        collect_operand_refs(arg, owned_global_mask, &mut ref_globals);
                    }
                }
                Terminator::PanicRaise { msg } => {
                    collect_operand_refs(msg, owned_global_mask, &mut ref_globals);
                }
                Terminator::Return(val) => {
                    if let Some(op) = val {
                        collect_operand_refs(op, owned_global_mask, &mut ref_globals);
                    }
                }
            }
        }
    }

    let mut imported_funcs: Vec<usize> = ref_funcs.into_iter().collect();
    imported_funcs.sort_by(|&a, &b| canonical_names[a].cmp(&canonical_names[b]));

    let mut imported_globals: Vec<usize> = ref_globals.into_iter().collect();
    imported_globals.sort_by(|&a, &b| pkg.globals[a].link_name.cmp(&pkg.globals[b].link_name));

    let mut imported_vtables: Vec<usize> = ref_vtables.into_iter().collect();
    imported_vtables.sort_by(|&a, &b| pkg.vtables[a].name.cmp(&pkg.vtables[b].name));

    let mut imported_externs: Vec<usize> = ref_externs.into_iter().collect();
    imported_externs.sort_by(|&a, &b| {
        pkg.extern_funcs[a]
            .c_link_name
            .cmp(&pkg.extern_funcs[b].c_link_name)
            .then_with(|| a.cmp(&b))
    });

    CguRefs {
        imported_funcs,
        imported_globals,
        imported_vtables,
        imported_externs,
    }
}

// ---------------------------------------------------------------------------
// Cycle-Safe Structural Type & Canonical CGU Content Hasher
// ---------------------------------------------------------------------------

struct CanonicalTypeHasher<'a> {
    pkg: &'a mut MirPackage,
    layout_cache: &'a mut LayoutCache,
    memo: HashMap<TyId, [u8; 32]>,
    visiting: Vec<TyId>,
}

impl<'a> CanonicalTypeHasher<'a> {
    fn new(pkg: &'a mut MirPackage, layout_cache: &'a mut LayoutCache) -> Self {
        Self {
            pkg,
            layout_cache,
            memo: HashMap::new(),
            visiting: Vec::new(),
        }
    }

    fn hash_layout_into(h: &mut Sha256, layout: &TypeLayout) {
        h.update_u32(layout.size);
        h.update_u32(layout.align);
        h.update_u64(layout.field_offsets.len() as u64);
        for &off in &layout.field_offsets {
            h.update_u32(off);
        }
        h.update_u64(layout.ptr_bitmap);
        h.update_u64(layout.ext_ptr_bitmap.len() as u64);
        for &w in &layout.ext_ptr_bitmap {
            h.update_u64(w);
        }
    }

    fn hash_enum_layout_into(h: &mut Sha256, el: &EnumLayout) {
        h.update_u32(el.size);
        h.update_u32(el.align);
        h.update_u32(el.payload_offset);
        h.update_bool(el.is_null_ptr_niche);
        h.update_u64(el.variant_field_offsets.len() as u64);
        for vf in &el.variant_field_offsets {
            h.update_u64(vf.len() as u64);
            for &off in vf {
                h.update_u32(off);
            }
        }
        h.update_u64(el.ptr_bitmap);
        h.update_u64(el.ext_ptr_bitmap.len() as u64);
        for &w in &el.ext_ptr_bitmap {
            h.update_u64(w);
        }
    }

    fn compute_layout(&mut self, ty: TyId) -> TypeLayout {
        layout_of_cached(
            ty,
            &mut self.pkg.types,
            &self.pkg.structs,
            &self.pkg.enums,
            &self.pkg.newtypes,
            &self.pkg.impls,
            self.layout_cache,
        )
    }

    fn compute_enum_layout(&mut self, ty: TyId) -> EnumLayout {
        enum_layout_of_cached(
            ty,
            &mut self.pkg.types,
            &self.pkg.structs,
            &self.pkg.enums,
            &self.pkg.newtypes,
            &self.pkg.impls,
            self.layout_cache,
        )
    }

    /// Computes a canonical 32-byte structural digest for `ty`, returning `(digest, min_backedge_depth)`.
    /// Never incorporates raw whole-program numeric `TyId`/`StructId`/`EnumId`/`InterfaceId` indices.
    fn digest_ty(&mut self, ty: TyId) -> ([u8; 32], usize) {
        let peeled = self.pkg.types.peel_newtype(ty);
        if let Some(&cached) = self.memo.get(&peeled) {
            return (cached, usize::MAX);
        }
        if let Some(pos) = self.visiting.iter().position(|&v| v == peeled) {
            let rel_depth = (self.visiting.len() - pos) as u32;
            let mut h = Sha256::new();
            h.update_tag(0xff);
            h.update_u32(rel_depth);
            return (h.finalize(), pos);
        }

        let my_depth = self.visiting.len();
        self.visiting.push(peeled);

        let kind = self.pkg.types.kind(peeled).clone();
        let mut h = Sha256::new();
        let mut min_back = usize::MAX;

        match kind {
            TyKind::Unit => h.update_tag(1),
            TyKind::Bool => h.update_tag(2),
            TyKind::Int => h.update_tag(3),
            TyKind::Uint => h.update_tag(4),
            TyKind::I8 => h.update_tag(5),
            TyKind::I16 => h.update_tag(6),
            TyKind::I32 => h.update_tag(7),
            TyKind::I64 => h.update_tag(8),
            TyKind::U8 => h.update_tag(9),
            TyKind::U16 => h.update_tag(10),
            TyKind::U32 => h.update_tag(11),
            TyKind::U64 => h.update_tag(12),
            TyKind::F32 => h.update_tag(13),
            TyKind::F64 => h.update_tag(14),
            TyKind::String => h.update_tag(15),
            TyKind::Ast => h.update_tag(16),
            TyKind::Error => h.update_tag(17),
            TyKind::Slice(elem) => {
                h.update_tag(18);
                let (ed, eb) = self.digest_ty(elem);
                min_back = min_back.min(eb);
                h.update(&ed);
                let layout = self.compute_layout(elem);
                Self::hash_layout_into(&mut h, &layout);
            }
            TyKind::Array(elem, len) => {
                h.update_tag(19);
                h.update_u64(len);
                let (ed, eb) = self.digest_ty(elem);
                min_back = min_back.min(eb);
                h.update(&ed);
                let layout = self.compute_layout(peeled);
                Self::hash_layout_into(&mut h, &layout);
            }
            TyKind::Map(k, v) => {
                h.update_tag(20);
                let (kd, kb) = self.digest_ty(k);
                let (vd, vb) = self.digest_ty(v);
                min_back = min_back.min(kb).min(vb);
                h.update(&kd);
                let kl = self.compute_layout(k);
                Self::hash_layout_into(&mut h, &kl);
                h.update(&vd);
                let vl = self.compute_layout(v);
                Self::hash_layout_into(&mut h, &vl);
            }
            TyKind::Chan(elem) => {
                h.update_tag(21);
                let (ed, eb) = self.digest_ty(elem);
                min_back = min_back.min(eb);
                h.update(&ed);
                let layout = self.compute_layout(elem);
                Self::hash_layout_into(&mut h, &layout);
            }
            TyKind::Ptr(inner) => {
                h.update_tag(22);
                let (id, ib) = self.digest_ty(inner);
                min_back = min_back.min(ib);
                h.update(&id);
            }
            TyKind::Struct(_, _) => {
                h.update_tag(23);
                let layout = self.compute_layout(peeled);
                Self::hash_layout_into(&mut h, &layout);
                let fields = self
                    .pkg
                    .types
                    .struct_field_types(peeled, &self.pkg.structs, &self.pkg.impls)
                    .unwrap_or_default();
                h.update_u64(fields.len() as u64);
                for fty in fields {
                    let (fd, fb) = self.digest_ty(fty);
                    min_back = min_back.min(fb);
                    h.update(&fd);
                }
            }
            TyKind::Enum(_, _) => {
                h.update_tag(24);
                let el = self.compute_enum_layout(peeled);
                Self::hash_enum_layout_into(&mut h, &el);
                let variants = self
                    .pkg
                    .types
                    .variant_payloads(peeled, &self.pkg.enums, &self.pkg.impls)
                    .unwrap_or_default();
                h.update_u64(variants.len() as u64);
                for fields in variants {
                    h.update_u64(fields.len() as u64);
                    for fty in fields {
                        let (fd, fb) = self.digest_ty(fty);
                        min_back = min_back.min(fb);
                        h.update(&fd);
                    }
                }
            }
            TyKind::Option(inner) => {
                h.update_tag(25);
                let el = self.compute_enum_layout(peeled);
                Self::hash_enum_layout_into(&mut h, &el);
                let (id, ib) = self.digest_ty(inner);
                min_back = min_back.min(ib);
                h.update(&id);
            }
            TyKind::Result(ok, err) => {
                h.update_tag(26);
                let el = self.compute_enum_layout(peeled);
                Self::hash_enum_layout_into(&mut h, &el);
                let (od, ob) = self.digest_ty(ok);
                let (ed, eb) = self.digest_ty(err);
                min_back = min_back.min(ob).min(eb);
                h.update(&od);
                h.update(&ed);
            }
            TyKind::Tuple(elems) => {
                h.update_tag(27);
                let layout = self.compute_layout(peeled);
                Self::hash_layout_into(&mut h, &layout);
                h.update_u64(elems.len() as u64);
                for elem in elems {
                    let (ed, eb) = self.digest_ty(elem);
                    min_back = min_back.min(eb);
                    h.update(&ed);
                }
            }
            TyKind::Func {
                params,
                ret,
                variadic,
            } => {
                h.update_tag(28);
                h.update_bool(variadic);
                h.update_u64(params.len() as u64);
                for p in params {
                    let (pd, pb) = self.digest_ty(p);
                    min_back = min_back.min(pb);
                    h.update(&pd);
                }
                let (rd, rb) = self.digest_ty(ret);
                min_back = min_back.min(rb);
                h.update(&rd);
            }
            TyKind::Interface(iid) => {
                h.update_tag(29);
                let method_sigs: Vec<(Vec<TyId>, TyId)> = self.pkg.interfaces[iid.index()]
                    .methods
                    .iter()
                    .map(|m| (m.params.iter().map(|&(_, ty, _)| ty).collect(), m.return_ty))
                    .collect();
                h.update_u64(method_sigs.len() as u64);
                for (params, ret) in method_sigs {
                    h.update_u64(params.len() as u64);
                    for p in params {
                        let (pd, pb) = self.digest_ty(p);
                        min_back = min_back.min(pb);
                        h.update(&pd);
                    }
                    let (rd, rb) = self.digest_ty(ret);
                    min_back = min_back.min(rb);
                    h.update(&rd);
                }
            }
            TyKind::Newtype(_, _) => {
                h.update_tag(30);
                let layout = self.compute_layout(peeled);
                Self::hash_layout_into(&mut h, &layout);
            }
            TyKind::Param(idx, _) => {
                h.update_tag(31);
                h.update_u32(idx);
            }
            TyKind::Assoc { base, .. } => {
                h.update_tag(32);
                let (bd, bb) = self.digest_ty(base);
                min_back = min_back.min(bb);
                h.update(&bd);
            }
            TyKind::IntVar(id) => {
                h.update_tag(33);
                h.update_u32(id);
            }
            TyKind::FloatVar(id) => {
                h.update_tag(34);
                h.update_u32(id);
            }
            TyKind::TypeVar(id) => {
                h.update_tag(35);
                h.update_u32(id);
            }
        }

        self.visiting.pop();
        let digest = h.finalize();
        if min_back >= my_depth {
            self.memo.insert(peeled, digest);
        }
        (digest, min_back)
    }

    fn hash_ty(&mut self, h: &mut Sha256, ty: TyId) {
        let (digest, _) = self.digest_ty(ty);
        h.update(&digest);
    }
}

fn unary_op_tag(op: UnaryOp) -> u8 {
    match op {
        UnaryOp::Neg => 1,
        UnaryOp::Not => 2,
        UnaryOp::BitNot => 3,
        UnaryOp::AddrOf => 4,
        UnaryOp::Deref => 5,
    }
}

fn binary_op_tag(op: BinaryOp) -> u8 {
    match op {
        BinaryOp::Add => 1,
        BinaryOp::Sub => 2,
        BinaryOp::Mul => 3,
        BinaryOp::Div => 4,
        BinaryOp::Mod => 5,
        BinaryOp::BitAnd => 6,
        BinaryOp::BitOr => 7,
        BinaryOp::BitXor => 8,
        BinaryOp::Shl => 9,
        BinaryOp::Shr => 10,
        BinaryOp::Eq => 11,
        BinaryOp::NotEq => 12,
        BinaryOp::Lt => 13,
        BinaryOp::LtEq => 14,
        BinaryOp::Gt => 15,
        BinaryOp::GtEq => 16,
        BinaryOp::And => 17,
        BinaryOp::Or => 18,
    }
}

fn storage_tag(s: Storage) -> u8 {
    match s {
        Storage::Register => 1,
        Storage::Stack => 2,
        Storage::Heap => 3,
    }
}

fn opt_level_tag(level: OptLevel) -> u8 {
    match level {
        OptLevel::O0 => 0,
        OptLevel::O1 => 1,
        OptLevel::O2 => 2,
        OptLevel::Os => 3,
    }
}

fn hash_span_if_debug(h: &mut Sha256, span: Span, sources: Option<&SourceMap>, debug_info: bool) {
    if !debug_info {
        return;
    }
    match sources.and_then(|sm| sm.resolve_span(span)) {
        Some((_, file_name, line, col)) => {
            h.update_bool(true);
            h.update_str(file_name);
            h.update_u32(line);
            h.update_u32(col);
        }
        None => h.update_bool(false),
    }
}

fn hash_place(h: &mut Sha256, place: &Place, th: &mut CanonicalTypeHasher<'_>) {
    match place.base {
        PlaceBase::Local(lid) => {
            h.update_tag(1);
            h.update_u32(lid.0);
        }
        PlaceBase::Global(gid) => {
            h.update_tag(2);
            let (link_name, gty, glayout) = {
                let g = &th.pkg.globals[gid.index()];
                (g.link_name.clone(), g.ty, g.layout.clone())
            };
            h.update_str(&link_name);
            th.hash_ty(h, gty);
            CanonicalTypeHasher::hash_layout_into(h, &glayout);
        }
    }
    h.update_u64(place.projections.len() as u64);
    for proj in &place.projections {
        match *proj {
            Projection::Deref => h.update_tag(1),
            Projection::Field(f) => {
                h.update_tag(2);
                h.update_u32(f);
            }
            Projection::VariantField {
                variant_idx,
                field_idx,
            } => {
                h.update_tag(3);
                h.update_u32(variant_idx);
                h.update_u32(field_idx);
            }
            Projection::Index(idx_local) => {
                h.update_tag(4);
                h.update_u32(idx_local.0);
            }
        }
    }
}

fn hash_operand(h: &mut Sha256, op: &Operand, th: &mut CanonicalTypeHasher<'_>) {
    match op {
        Operand::Place(place) => {
            h.update_tag(1);
            hash_place(h, place, th);
        }
        Operand::ConstInt(val, ty) => {
            h.update_tag(2);
            h.update_i64(*val);
            th.hash_ty(h, *ty);
        }
        Operand::ConstFloat(bits, ty) => {
            h.update_tag(3);
            h.update_u64(*bits);
            th.hash_ty(h, *ty);
        }
        Operand::ConstBool(b) => {
            h.update_tag(4);
            h.update_bool(*b);
        }
    }
}

fn hash_func_sig_by_idx(
    h: &mut Sha256,
    func_idx: usize,
    canonical_names: &[String],
    th: &mut CanonicalTypeHasher<'_>,
) {
    let (is_closure, param_tys, ret_ty) = {
        let f = &th.pkg.functions[func_idx];
        let ptys: Vec<TyId> = f.params.iter().map(|&p| f.locals[p.index()].ty).collect();
        (f.is_closure, ptys, f.return_ty)
    };
    h.update_str(&canonical_names[func_idx]);
    h.update_bool(is_closure);
    h.update_u64(param_tys.len() as u64);
    for pty in param_tys {
        th.hash_ty(h, pty);
    }
    th.hash_ty(h, ret_ty);
}

#[allow(clippy::too_many_arguments)]
fn hash_cgu(
    pkg: &mut MirPackage,
    canonical_names: &[String],
    plan: &CguPlan,
    cgu_may_safepoint: &[bool],
    sources: Option<&SourceMap>,
    triple: &Triple,
    opts: &CodegenOptions,
    layout_cache: &mut LayoutCache,
) -> String {
    let mut h = Sha256::new();

    // 1. Schema & compiler header.
    h.update_u32(CACHE_FORMAT_VERSION);
    h.update_str(env!("CARGO_PKG_VERSION"));
    h.update_str(CRANELIFT_CACHE_TAG);

    // 2. CGU identity.
    h.update_bool(plan.is_entry);
    h.update_str(&plan.cgu_id);

    // 3. Target & effective Cranelift codegen configuration.
    h.update_str(&triple.to_string());
    h.update_tag(opt_level_tag(opts.opt_level));
    h.update_bool(opts.debug_info);
    let (licm, alias) = match opts.opt_level {
        OptLevel::O0 => (false, false),
        OptLevel::O1 => (false, false),
        OptLevel::O2 | OptLevel::Os => (true, true),
    };
    h.update_bool(licm);
    h.update_bool(alias);
    // Effective Cranelift flags in `make_object_module_with_options`:
    h.update_bool(true); // is_pic
    h.update_bool(false); // use_colocated_libcalls
    h.update_bool(true); // enable_probestack
    h.update_str("inline"); // probestack_strategy
    h.update_tag(12); // probestack_size_log2
    h.update_bool(true); // preserve_frame_pointers
    let emit_unwind = opts.debug_info && triple.binary_format != TripleBinaryFormat::Macho;
    h.update_bool(emit_unwind);
    let (pf_size, pf_align_shift) = panic_frame_layout(triple);
    h.update_u32(pf_size);
    h.update_tag(pf_align_shift);

    // 4. Owned globals (already sorted by `g.link_name`).
    h.update_u64(plan.owned_globals.len() as u64);
    for &g_idx in &plan.owned_globals {
        let g = &pkg.globals[g_idx];
        h.update_str(&g.link_name);
        CanonicalTypeHasher::hash_layout_into(&mut h, &g.layout);
    }

    let mut th = CanonicalTypeHasher::new(pkg, layout_cache);

    // 5. Owned functions (already sorted by canonical function name).
    h.update_u64(plan.owned_funcs.len() as u64);
    for &func_idx in &plan.owned_funcs {
        let func: MirFunction = th.pkg.functions[func_idx].clone();
        let is_pkg_init = th.pkg.pkg_init == Some(func.id);
        h.update_bool(is_pkg_init);
        h.update_str(&canonical_names[func_idx]);
        h.update_bool(func.is_closure);
        h.update_bool(cgu_may_safepoint[func_idx]);
        hash_span_if_debug(&mut h, func.span, sources, opts.debug_info);

        h.update_u64(func.captures.len() as u64);
        for cap in &func.captures {
            h.update_u32(cap.0);
        }
        h.update_u64(func.params.len() as u64);
        for p in &func.params {
            h.update_u32(p.0);
        }
        th.hash_ty(&mut h, func.return_ty);
        match func.panic_unwind_bb {
            Some(bb) => {
                h.update_bool(true);
                h.update_u32(bb.0);
            }
            None => h.update_bool(false),
        }

        h.update_u64(func.locals.len() as u64);
        for local in &func.locals {
            h.update_u32(local.id.0);
            h.update_tag(storage_tag(local.storage));
            th.hash_ty(&mut h, local.ty);
        }

        h.update_u64(func.blocks.len() as u64);
        for bb in &func.blocks {
            h.update_u64(bb.stmts.len() as u64);
            for (stmt_idx, stmt) in bb.stmts.iter().enumerate() {
                if let Some(&sp) = bb.stmt_spans.get(stmt_idx) {
                    hash_span_if_debug(&mut h, sp, sources, opts.debug_info);
                }
                match stmt {
                    MirStmt::HeapAlloc { dst, layout } => {
                        h.update_tag(1);
                        h.update_u32(dst.0);
                        CanonicalTypeHasher::hash_layout_into(&mut h, layout);
                    }
                    MirStmt::Assign { dst, rvalue } => {
                        h.update_tag(2);
                        hash_place(&mut h, dst, &mut th);
                        match rvalue {
                            Rvalue::Use(op) => {
                                h.update_tag(1);
                                hash_operand(&mut h, op, &mut th);
                            }
                            Rvalue::ZeroInit => h.update_tag(2),
                            Rvalue::Unary { op, operand } => {
                                h.update_tag(3);
                                h.update_tag(unary_op_tag(*op));
                                hash_operand(&mut h, operand, &mut th);
                            }
                            Rvalue::Binary { op, lhs, rhs } => {
                                h.update_tag(4);
                                h.update_tag(binary_op_tag(*op));
                                hash_operand(&mut h, lhs, &mut th);
                                hash_operand(&mut h, rhs, &mut th);
                            }
                            Rvalue::Cast {
                                operand,
                                src_ty,
                                dst_ty,
                            } => {
                                h.update_tag(5);
                                hash_operand(&mut h, operand, &mut th);
                                th.hash_ty(&mut h, *src_ty);
                                th.hash_ty(&mut h, *dst_ty);
                            }
                            Rvalue::AddrOf(place) => {
                                h.update_tag(6);
                                hash_place(&mut h, place, &mut th);
                            }
                            Rvalue::Aggregate(ops) => {
                                h.update_tag(7);
                                h.update_u64(ops.len() as u64);
                                for op in ops {
                                    hash_operand(&mut h, op, &mut th);
                                }
                            }
                            Rvalue::ArrayRepeat { elem, elem_ty, len } => {
                                h.update_tag(8);
                                hash_operand(&mut h, elem, &mut th);
                                th.hash_ty(&mut h, *elem_ty);
                                h.update_u64(*len);
                            }
                            Rvalue::EnumInit {
                                variant_idx,
                                fields,
                            } => {
                                h.update_tag(9);
                                h.update_u32(*variant_idx);
                                h.update_u64(fields.len() as u64);
                                for f in fields {
                                    hash_operand(&mut h, f, &mut th);
                                }
                            }
                            Rvalue::EnumTag(op) => {
                                h.update_tag(10);
                                hash_operand(&mut h, op, &mut th);
                            }
                            Rvalue::MakeInterface {
                                vtable,
                                value,
                                value_ty,
                                via_ptr,
                            } => {
                                h.update_tag(11);
                                let vt_name = th.pkg.vtables[vtable.index()].name.clone();
                                h.update_str(&vt_name);
                                hash_operand(&mut h, value, &mut th);
                                th.hash_ty(&mut h, *value_ty);
                                h.update_bool(*via_ptr);
                            }
                            Rvalue::UpcastInterface {
                                src,
                                src_interface,
                                target_interface: _,
                                super_slot,
                            } => {
                                h.update_tag(12);
                                hash_operand(&mut h, src, &mut th);
                                let own_methods =
                                    th.pkg.interfaces[src_interface.index()].methods.len() as u64;
                                h.update_u64(own_methods);
                                h.update_u32(*super_slot);
                            }
                            Rvalue::MakeClosure {
                                func: target,
                                captures,
                            } => {
                                h.update_tag(13);
                                hash_func_sig_by_idx(
                                    &mut h,
                                    target.index(),
                                    canonical_names,
                                    &mut th,
                                );
                                h.update_u64(captures.len() as u64);
                                for cap in captures {
                                    hash_operand(&mut h, cap, &mut th);
                                }
                            }
                            Rvalue::MakeFnValue { func: target } => {
                                h.update_tag(14);
                                hash_func_sig_by_idx(
                                    &mut h,
                                    target.index(),
                                    canonical_names,
                                    &mut th,
                                );
                            }
                            Rvalue::Recover => h.update_tag(15),
                            Rvalue::StrLit(s) => {
                                h.update_tag(16);
                                h.update_str(s);
                            }
                            Rvalue::StrConcat { lhs, rhs } => {
                                h.update_tag(17);
                                hash_operand(&mut h, lhs, &mut th);
                                hash_operand(&mut h, rhs, &mut th);
                            }
                            Rvalue::StrEq { lhs, rhs, invert } => {
                                h.update_tag(18);
                                hash_operand(&mut h, lhs, &mut th);
                                hash_operand(&mut h, rhs, &mut th);
                                h.update_bool(*invert);
                            }
                            Rvalue::StrIndex { base, index } => {
                                h.update_tag(19);
                                hash_operand(&mut h, base, &mut th);
                                hash_operand(&mut h, index, &mut th);
                            }
                            Rvalue::StrDecodeRune { base, offset } => {
                                h.update_tag(20);
                                hash_operand(&mut h, base, &mut th);
                                hash_operand(&mut h, offset, &mut th);
                            }
                            Rvalue::StrFromRune { rune, src_ty } => {
                                h.update_tag(21);
                                hash_operand(&mut h, rune, &mut th);
                                th.hash_ty(&mut h, *src_ty);
                            }
                            Rvalue::StrToBytes(op) => {
                                h.update_tag(22);
                                hash_operand(&mut h, op, &mut th);
                            }
                            Rvalue::BytesToStr(op) => {
                                h.update_tag(23);
                                hash_operand(&mut h, op, &mut th);
                            }
                            Rvalue::StrToRunes(op) => {
                                h.update_tag(24);
                                hash_operand(&mut h, op, &mut th);
                            }
                            Rvalue::RunesToStr(op) => {
                                h.update_tag(25);
                                hash_operand(&mut h, op, &mut th);
                            }
                            Rvalue::SliceAlloc { elem_ty, cap } => {
                                h.update_tag(26);
                                th.hash_ty(&mut h, *elem_ty);
                                hash_operand(&mut h, cap, &mut th);
                            }
                            Rvalue::SliceAppend {
                                slice,
                                elem,
                                elem_ty,
                            } => {
                                h.update_tag(27);
                                hash_operand(&mut h, slice, &mut th);
                                hash_operand(&mut h, elem, &mut th);
                                th.hash_ty(&mut h, *elem_ty);
                            }
                            Rvalue::SliceSub {
                                base,
                                base_ty,
                                low,
                                high,
                            } => {
                                h.update_tag(28);
                                hash_operand(&mut h, base, &mut th);
                                th.hash_ty(&mut h, *base_ty);
                                match low {
                                    Some(l) => {
                                        h.update_bool(true);
                                        hash_operand(&mut h, l, &mut th);
                                    }
                                    None => h.update_bool(false),
                                }
                                match high {
                                    Some(hi) => {
                                        h.update_bool(true);
                                        hash_operand(&mut h, hi, &mut th);
                                    }
                                    None => h.update_bool(false),
                                }
                            }
                            Rvalue::Len { target, target_ty } => {
                                h.update_tag(29);
                                hash_operand(&mut h, target, &mut th);
                                th.hash_ty(&mut h, *target_ty);
                            }
                            Rvalue::Cap { target, target_ty } => {
                                h.update_tag(30);
                                hash_operand(&mut h, target, &mut th);
                                th.hash_ty(&mut h, *target_ty);
                            }
                            Rvalue::MapNew { key_ty, val_ty } => {
                                h.update_tag(31);
                                th.hash_ty(&mut h, *key_ty);
                                th.hash_ty(&mut h, *val_ty);
                            }
                            Rvalue::MapGet {
                                map,
                                key,
                                key_ty,
                                val_ty,
                            } => {
                                h.update_tag(32);
                                hash_operand(&mut h, map, &mut th);
                                hash_operand(&mut h, key, &mut th);
                                th.hash_ty(&mut h, *key_ty);
                                th.hash_ty(&mut h, *val_ty);
                            }
                            Rvalue::ChanNew { elem_ty, cap } => {
                                h.update_tag(33);
                                th.hash_ty(&mut h, *elem_ty);
                                hash_operand(&mut h, cap, &mut th);
                            }
                            Rvalue::ChanRecv { chan, elem_ty } => {
                                h.update_tag(34);
                                hash_operand(&mut h, chan, &mut th);
                                th.hash_ty(&mut h, *elem_ty);
                            }
                            Rvalue::Select { cases, has_default } => {
                                h.update_tag(35);
                                h.update_bool(*has_default);
                                h.update_u64(cases.len() as u64);
                                for case in cases {
                                    match case {
                                        MirSelectCase::Recv { chan, elem_ty, dst } => {
                                            h.update_tag(1);
                                            hash_operand(&mut h, chan, &mut th);
                                            th.hash_ty(&mut h, *elem_ty);
                                            match dst {
                                                Some(d) => {
                                                    h.update_bool(true);
                                                    h.update_u32(d.0);
                                                }
                                                None => h.update_bool(false),
                                            }
                                        }
                                        MirSelectCase::Send {
                                            chan,
                                            value,
                                            elem_ty,
                                        } => {
                                            h.update_tag(2);
                                            hash_operand(&mut h, chan, &mut th);
                                            hash_operand(&mut h, value, &mut th);
                                            th.hash_ty(&mut h, *elem_ty);
                                        }
                                    }
                                }
                            }
                            Rvalue::MacroIntrinsic { kind, args } => {
                                h.update_tag(36);
                                h.update_str(kind.symbol_name());
                                h.update_u64(args.len() as u64);
                                for arg in args {
                                    hash_operand(&mut h, arg, &mut th);
                                }
                            }
                            Rvalue::StdIntrinsic { kind, args } => {
                                h.update_tag(37);
                                h.update_str(kind.symbol_name());
                                h.update_u64(args.len() as u64);
                                for arg in args {
                                    hash_operand(&mut h, arg, &mut th);
                                }
                            }
                        }
                    }
                    MirStmt::MapSet {
                        map,
                        key,
                        key_ty,
                        val,
                        val_ty,
                    } => {
                        h.update_tag(3);
                        hash_operand(&mut h, map, &mut th);
                        hash_operand(&mut h, key, &mut th);
                        th.hash_ty(&mut h, *key_ty);
                        hash_operand(&mut h, val, &mut th);
                        th.hash_ty(&mut h, *val_ty);
                    }
                    MirStmt::MapDelete { map, key, key_ty } => {
                        h.update_tag(4);
                        hash_operand(&mut h, map, &mut th);
                        hash_operand(&mut h, key, &mut th);
                        th.hash_ty(&mut h, *key_ty);
                    }
                    MirStmt::MapSnapshot {
                        map,
                        keys_dst,
                        vals_dst,
                    } => {
                        h.update_tag(16);
                        hash_operand(&mut h, map, &mut th);
                        h.update_u32(keys_dst.0);
                        match vals_dst {
                            Some(vd) => {
                                h.update_tag(1);
                                h.update_u32(vd.0);
                            }
                            None => h.update_tag(0),
                        }
                    }
                    MirStmt::GoSpawn {
                        target,
                        args,
                        arg_tys,
                    } => {
                        h.update_tag(5);
                        let mut full_tys: Vec<TyId> = Vec::with_capacity(arg_tys.len() + 1);
                        match target {
                            GoTarget::Direct(callee) => {
                                h.update_tag(1);
                                hash_func_sig_by_idx(
                                    &mut h,
                                    callee.index(),
                                    canonical_names,
                                    &mut th,
                                );
                                h.update_bool(cgu_may_safepoint[callee.index()]);
                            }
                            GoTarget::Dynamic {
                                receiver,
                                interface,
                                method_idx,
                            } => {
                                h.update_tag(2);
                                hash_operand(&mut h, receiver, &mut th);
                                h.update_u32(*method_idx);
                                let (m_params, m_ret): (Vec<TyId>, TyId) = {
                                    let im = &th.pkg.interfaces[interface.index()].methods
                                        [*method_idx as usize];
                                    (
                                        im.params.iter().map(|&(_, ty, _)| ty).collect(),
                                        im.return_ty,
                                    )
                                };
                                h.update_u64(m_params.len() as u64);
                                for mp in m_params {
                                    th.hash_ty(&mut h, mp);
                                }
                                th.hash_ty(&mut h, m_ret);
                                let iface_ty = th.pkg.types.interface_ty(*interface);
                                full_tys.push(iface_ty);
                            }
                            GoTarget::Indirect { callee, ret_ty } => {
                                h.update_tag(3);
                                hash_operand(&mut h, callee, &mut th);
                                th.hash_ty(&mut h, *ret_ty);
                                let fn_ty = th.pkg.types.func_ty(arg_tys.clone(), *ret_ty);
                                full_tys.push(fn_ty);
                            }
                        }
                        full_tys.extend_from_slice(arg_tys);
                        let pack_layout = compute_pack_layout(
                            &full_tys,
                            &mut th.pkg.types,
                            &th.pkg.structs,
                            &th.pkg.enums,
                            &th.pkg.newtypes,
                            &th.pkg.impls,
                            th.layout_cache,
                        );
                        CanonicalTypeHasher::hash_layout_into(&mut h, &pack_layout);
                        h.update_u64(args.len() as u64);
                        for arg in args {
                            hash_operand(&mut h, arg, &mut th);
                        }
                        h.update_u64(arg_tys.len() as u64);
                        for &aty in arg_tys {
                            th.hash_ty(&mut h, aty);
                        }
                    }
                    MirStmt::ChanSend {
                        chan,
                        value,
                        elem_ty,
                    } => {
                        h.update_tag(6);
                        hash_operand(&mut h, chan, &mut th);
                        hash_operand(&mut h, value, &mut th);
                        th.hash_ty(&mut h, *elem_ty);
                    }
                    MirStmt::ChanClose { chan } => {
                        h.update_tag(7);
                        hash_operand(&mut h, chan, &mut th);
                    }
                    MirStmt::GcCollect => h.update_tag(8),
                    MirStmt::PanicLeave => h.update_tag(9),
                    MirStmt::PanicRethrow => h.update_tag(10),
                    MirStmt::MacroIntrinsicVoid { kind, args } => {
                        h.update_tag(11);
                        h.update_str(kind.symbol_name());
                        h.update_u64(args.len() as u64);
                        for arg in args {
                            hash_operand(&mut h, arg, &mut th);
                        }
                    }
                    MirStmt::StdIntrinsicVoid { kind, args } => {
                        h.update_tag(12);
                        h.update_str(kind.symbol_name());
                        h.update_u64(args.len() as u64);
                        for arg in args {
                            hash_operand(&mut h, arg, &mut th);
                        }
                    }
                    MirStmt::RegisterGlobal { global, owner_tag } => {
                        h.update_tag(13);
                        let (link_name, glayout) = {
                            let g = &th.pkg.globals[global.index()];
                            (g.link_name.clone(), g.layout.clone())
                        };
                        h.update_str(&link_name);
                        CanonicalTypeHasher::hash_layout_into(&mut h, &glayout);
                        hash_operand(&mut h, owner_tag, &mut th);
                    }
                }
            }

            hash_span_if_debug(&mut h, bb.term_span, sources, opts.debug_info);
            match &bb.term {
                Terminator::Goto(target) => {
                    h.update_tag(1);
                    h.update_u32(target.0);
                }
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    h.update_tag(2);
                    hash_operand(&mut h, cond, &mut th);
                    h.update_u32(then_bb.0);
                    h.update_u32(else_bb.0);
                }
                Terminator::Call {
                    callee,
                    args,
                    dst,
                    next,
                } => {
                    h.update_tag(3);
                    hash_func_sig_by_idx(&mut h, callee.index(), canonical_names, &mut th);
                    h.update_bool(cgu_may_safepoint[callee.index()]);
                    h.update_u64(args.len() as u64);
                    for arg in args {
                        hash_operand(&mut h, arg, &mut th);
                    }
                    match dst {
                        Some(d) => {
                            h.update_bool(true);
                            h.update_u32(d.0);
                        }
                        None => h.update_bool(false),
                    }
                    h.update_u32(next.0);
                }
                Terminator::CallIndirect {
                    callee,
                    args,
                    param_tys,
                    ret_ty,
                    dst,
                    next,
                } => {
                    h.update_tag(4);
                    hash_operand(&mut h, callee, &mut th);
                    h.update_u64(args.len() as u64);
                    for arg in args {
                        hash_operand(&mut h, arg, &mut th);
                    }
                    h.update_u64(param_tys.len() as u64);
                    for &pty in param_tys {
                        th.hash_ty(&mut h, pty);
                    }
                    th.hash_ty(&mut h, *ret_ty);
                    match dst {
                        Some(d) => {
                            h.update_bool(true);
                            h.update_u32(d.0);
                        }
                        None => h.update_bool(false),
                    }
                    h.update_u32(next.0);
                }
                Terminator::VtableCall {
                    receiver,
                    interface,
                    method_idx,
                    args,
                    dst,
                    next,
                } => {
                    h.update_tag(5);
                    hash_operand(&mut h, receiver, &mut th);
                    h.update_u32(*method_idx);
                    let (m_params, m_ret): (Vec<TyId>, TyId) = {
                        let im =
                            &th.pkg.interfaces[interface.index()].methods[*method_idx as usize];
                        (
                            im.params.iter().map(|&(_, ty, _)| ty).collect(),
                            im.return_ty,
                        )
                    };
                    h.update_u64(m_params.len() as u64);
                    for mp in m_params {
                        th.hash_ty(&mut h, mp);
                    }
                    th.hash_ty(&mut h, m_ret);
                    h.update_u64(args.len() as u64);
                    for arg in args {
                        hash_operand(&mut h, arg, &mut th);
                    }
                    match dst {
                        Some(d) => {
                            h.update_bool(true);
                            h.update_u32(d.0);
                        }
                        None => h.update_bool(false),
                    }
                    h.update_u32(next.0);
                }
                Terminator::CallExtern {
                    callee,
                    args,
                    dst,
                    next,
                } => {
                    h.update_tag(6);
                    let (c_name, ef_params, ef_ret) = {
                        let ef = &th.pkg.extern_funcs[callee.index()];
                        (ef.c_link_name.clone(), ef.params.clone(), ef.ret)
                    };
                    h.update_str(&c_name);
                    h.update_u64(ef_params.len() as u64);
                    for p in ef_params {
                        th.hash_ty(&mut h, p);
                    }
                    th.hash_ty(&mut h, ef_ret);
                    h.update_u64(args.len() as u64);
                    for arg in args {
                        hash_operand(&mut h, arg, &mut th);
                    }
                    match dst {
                        Some(d) => {
                            h.update_bool(true);
                            h.update_u32(d.0);
                        }
                        None => h.update_bool(false),
                    }
                    h.update_u32(next.0);
                }
                Terminator::PanicRaise { msg } => {
                    h.update_tag(7);
                    hash_operand(&mut h, msg, &mut th);
                }
                Terminator::Return(val) => {
                    h.update_tag(8);
                    match val {
                        Some(op) => {
                            h.update_bool(true);
                            hash_operand(&mut h, op, &mut th);
                        }
                        None => h.update_bool(false),
                    }
                }
                Terminator::Unreachable => h.update_tag(9),
            }
        }
    }

    // 6. Entry CGU extras (vtables + C `main` wrapper).
    if plan.is_entry {
        h.update_u64(plan.owned_vtables.len() as u64);
        for &vt_idx in &plan.owned_vtables {
            let vt = th.pkg.vtables[vt_idx].clone();
            h.update_str(&vt.name);
            th.hash_ty(&mut h, vt.concrete_ty);
            let concrete_layout = th.compute_layout(vt.concrete_ty);
            CanonicalTypeHasher::hash_layout_into(&mut h, &concrete_layout);

            h.update_u64(vt.super_vtables.len() as u64);
            for &sv_id in &vt.super_vtables {
                let sv_name = th.pkg.vtables[sv_id.index()].name.clone();
                h.update_str(&sv_name);
            }

            h.update_u64(vt.methods.len() as u64);
            for (m_idx, &target_mono) in vt.methods.iter().enumerate() {
                let (m_params, m_ret): (Vec<TyId>, TyId) = {
                    let im = &th.pkg.interfaces[vt.interface.index()].methods[m_idx];
                    (
                        im.params.iter().map(|&(_, ty, _)| ty).collect(),
                        im.return_ty,
                    )
                };
                h.update_u64(m_params.len() as u64);
                for mp in m_params {
                    th.hash_ty(&mut h, mp);
                }
                th.hash_ty(&mut h, m_ret);
                hash_func_sig_by_idx(&mut h, target_mono.index(), canonical_names, &mut th);
                h.update_bool(cgu_may_safepoint[target_mono.index()]);
            }
        }

        match plan.c_main_idx {
            Some(main_idx) => {
                h.update_bool(true);
                let main_ret_ty = th.pkg.functions[main_idx].return_ty;
                h.update_str(&canonical_names[main_idx]);
                th.hash_ty(&mut h, main_ret_ty);
                h.update_bool(th.pkg.pkg_init.is_some());
                if opts.debug_info {
                    h.update_u64(plan.imported_debug_tables.len() as u64);
                    for sym in &plan.imported_debug_tables {
                        h.update_str(sym);
                    }
                    h.update_bool(!plan.owned_funcs.is_empty());
                }
            }
            None => h.update_bool(false),
        }
    }

    h.finalize_hex()
}

// ---------------------------------------------------------------------------
// Single-CGU Compilation & Atomic Cache Publish
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn compile_single_cgu(
    pkg: &mut MirPackage,
    canonical_names: &[String],
    plan: &CguPlan,
    refs: &CguRefs,
    cgu_may_safepoint: &[bool],
    sources: Option<&SourceMap>,
    triple: &Triple,
    opts: &CodegenOptions,
    layout_cache: &mut LayoutCache,
    diagnostics: &mut DiagnosticBag,
) -> Option<Vec<u8>> {
    let debug_info = opts.debug_info;
    let has_debug_funcs = debug_info && !plan.owned_funcs.is_empty();
    let mut module = make_object_module_with_options(
        triple,
        opts.opt_level,
        has_debug_funcs || (debug_info && plan.c_main_idx.is_some()),
        diagnostics,
    )?;

    let func_ids = declare_cgu_functions(
        pkg,
        canonical_names,
        &plan.owned_funcs,
        &refs.imported_funcs,
        &mut module,
        diagnostics,
    )?;
    let global_ids = declare_cgu_globals(
        pkg,
        &plan.owned_globals,
        &refs.imported_globals,
        &mut module,
        diagnostics,
    )?;
    let vtable_ids = if plan.is_entry {
        declare_cgu_vtables(pkg, true, &plan.owned_vtables, &mut module, diagnostics)?
    } else {
        declare_cgu_vtables(pkg, false, &refs.imported_vtables, &mut module, diagnostics)?
    };
    let fn_wrappers = declare_cgu_fn_wrappers(
        pkg,
        canonical_names,
        &plan.owned_funcs,
        &plan.cgu_id,
        &mut module,
        diagnostics,
    )?;
    let go_thunks = declare_cgu_go_thunks(
        pkg,
        &plan.owned_funcs,
        &plan.cgu_id,
        &mut module,
        layout_cache,
        diagnostics,
    )?;
    let rt = declare_runtime_helpers(&mut module, diagnostics)?;
    let extern_ids =
        declare_cgu_extern_funcs(pkg, &refs.imported_externs, &mut module, diagnostics)?;

    let mut ctx = module.make_context();
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut srcloc_table = SourceLocTable::new_local();
    let mut compiled_funcs: Vec<CompiledFuncDebug> = Vec::with_capacity(plan.owned_funcs.len());

    for &func_idx in &plan.owned_funcs {
        ctx.clear();
        let srclocs = if debug_info {
            sources.map(|sm| (sm, &mut srcloc_table))
        } else {
            None
        };
        lower_function(
            func_idx,
            pkg,
            cgu_may_safepoint,
            &mut module,
            &func_ids,
            &global_ids,
            &vtable_ids,
            &fn_wrappers,
            &go_thunks,
            &rt,
            &extern_ids,
            layout_cache,
            &mut ctx,
            &mut fb_ctx,
            srclocs,
        );
        let clif_id = func_ids[func_idx].expect("owned CGU function must be declared");
        crate::aot::mark_aot_colocated_calls(&module, &mut ctx.func);
        if let Err(err) = module.define_function(clif_id, &mut ctx) {
            diagnostics.push(
                Diagnostic::error(format!(
                    "Cranelift AOT failed on `{}` in CGU `{}`: {err}",
                    canonical_names[func_idx], plan.cgu_id
                ))
                .with_code("E0302"),
            );
            return None;
        }
        if debug_info {
            let is_pkg_init = pkg.pkg_init == Some(pkg.functions[func_idx].id);
            compiled_funcs.push(extract_compiled_func_debug_with_name(
                clif_id,
                &pkg.functions[func_idx],
                &canonical_names[func_idx],
                is_pkg_init,
                sources,
                &mut srcloc_table,
                &ctx,
            ));
        }
    }

    define_cgu_globals(
        pkg,
        &plan.owned_globals,
        &mut module,
        &global_ids,
        diagnostics,
    )?;
    if plan.is_entry {
        define_cgu_vtables(
            pkg,
            &plan.owned_vtables,
            cgu_may_safepoint,
            &mut module,
            &func_ids,
            &vtable_ids,
            &rt,
            layout_cache,
            &mut ctx,
            &mut fb_ctx,
            diagnostics,
        )?;
    }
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
        cgu_may_safepoint,
        &mut module,
        &func_ids,
        &go_thunks,
        &rt,
        layout_cache,
        &mut ctx,
        &mut fb_ctx,
        diagnostics,
    )?;

    let local_files = srcloc_table.local_files().to_vec();

    if plan.is_entry {
        let entry_debug_table_id = if debug_info && !compiled_funcs.is_empty() {
            Some(emit_aot_debug_table_with_symbol(
                &mut module,
                "__mink_debug_table_entry",
                Linkage::Local,
                &local_files,
                &compiled_funcs,
                diagnostics,
            )?)
        } else {
            None
        };

        if let Some(main_idx) = plan.c_main_idx {
            let mut debug_table_ids: Vec<DataId> = Vec::new();
            if debug_info {
                for sym in &plan.imported_debug_tables {
                    match module.declare_data(sym, Linkage::Import, false, false) {
                        Ok(id) => debug_table_ids.push(id),
                        Err(err) => {
                            diagnostics.push(
                                Diagnostic::error(format!(
                                    "failed to import debug table `{sym}` in entry CGU: {err}"
                                ))
                                .with_code("E0305"),
                            );
                            return None;
                        }
                    }
                }
                if let Some(eid) = entry_debug_table_id {
                    debug_table_ids.push(eid);
                }
            }
            let pkg_init_id = pkg.pkg_init.and_then(|id| func_ids[id.index()]);
            let user_main_id = func_ids[main_idx].expect("user main must be declared in entry CGU");
            let user_ret_ty = pkg.functions[main_idx].return_ty;
            emit_c_main_wrapper(
                &mut module,
                &debug_table_ids,
                pkg_init_id,
                user_main_id,
                user_ret_ty,
                &pkg.types,
                &mut ctx,
                &mut fb_ctx,
                diagnostics,
            )?;
        }
    } else if debug_info && !compiled_funcs.is_empty() {
        let table_sym = format!("__mink_debug_table_{}", plan.cgu_id);
        let _ = emit_aot_debug_table_with_symbol(
            &mut module,
            &table_sym,
            Linkage::Export,
            &local_files,
            &compiled_funcs,
            diagnostics,
        )?;
    }

    let mut product = module.finish();
    if debug_info
        && !compiled_funcs.is_empty()
        && let Err(err) = emit_dwarf(&mut product, &compiled_funcs, &local_files, triple)
    {
        diagnostics.push(
            Diagnostic::error(format!(
                "failed to emit DWARF debug info for CGU `{}`: {err}",
                plan.cgu_id
            ))
            .with_code("E0303"),
        );
        return None;
    }

    match product.emit() {
        Ok(bytes) => Some(bytes),
        Err(err) => {
            diagnostics.push(
                Diagnostic::error(format!(
                    "failed to emit native object file for CGU `{}`: {err}",
                    plan.cgu_id
                ))
                .with_code("E0303"),
            );
            None
        }
    }
}

fn cgu_filename_prefix(cgu_id: &str) -> &str {
    let end = cgu_id.len().min(MAX_CGU_PREFIX_LEN);
    &cgu_id[..end]
}

fn atomic_publish_object(
    bucket_dir: &Path,
    final_path: &Path,
    cgu_prefix: &str,
    hash: &str,
    bytes: &[u8],
    diagnostics: &mut DiagnosticBag,
) -> Option<()> {
    if let Err(err) = fs::create_dir_all(bucket_dir) {
        diagnostics.push(
            Diagnostic::error(format!(
                "failed to create incremental object cache directory `{}`: {err}",
                bucket_dir.display()
            ))
            .with_code("E0320"),
        );
        return None;
    }
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!("{cgu_prefix}_{hash}.o.tmp.{}.{seq}", std::process::id());
    let tmp_path = bucket_dir.join(tmp_name);

    if let Err(err) = fs::write(&tmp_path, bytes) {
        let _ = fs::remove_file(&tmp_path);
        diagnostics.push(
            Diagnostic::error(format!(
                "failed to write temporary cached object `{}`: {err}",
                tmp_path.display()
            ))
            .with_code("E0320"),
        );
        return None;
    }

    if let Err(err) = fs::rename(&tmp_path, final_path) {
        let _ = fs::remove_file(&tmp_path);
        // On platforms where rename does not overwrite an existing file (e.g. Windows),
        // another concurrent compilation may have published the identical content-addressed file.
        if fs::metadata(final_path).is_ok_and(|m| m.is_file() && m.len() > 0) {
            return Some(());
        }
        diagnostics.push(
            Diagnostic::error(format!(
                "failed to publish cached object `{}`: {err}",
                final_path.display()
            ))
            .with_code("E0320"),
        );
        return None;
    }

    Some(())
}

/// Compiles `pkg` incrementally as per-package CGUs (+ shared `entry` CGU for generics/vtables/`main`)
/// into content-hashed `.o` files under `opts.cache_dir`.
///
/// Emits:
/// - `E0318`: unsupported target triple
/// - `E0313`/`E0316`: invalid/reserved/conflicting `extern "C"` declarations (checked before cache hits!)
/// - `E0320`: missing `opts.cache_dir` or cache directory/temp-write/rename I/O error
pub fn compile_cached_objects(
    pkg: &mut MirPackage,
    sources: Option<&SourceMap>,
    opts: &CodegenOptions,
    diagnostics: &mut DiagnosticBag,
) -> Option<CacheStats> {
    let Some(cache_dir) = opts.cache_dir.as_deref() else {
        diagnostics.push(
            Diagnostic::error("incremental object cache requires a cache directory")
                .with_code("E0320")
                .with_help(
                    "set `CodegenOptions::cache_dir` or pass `--cache-dir <dir>` (or use single-object compilation with `--no-cache`)",
                ),
        );
        return None;
    };

    let triple = opts.effective_triple();
    validate_target_triple(&triple, diagnostics)?;

    // Validate all `extern "C"` declarations up front so cached `.o` hits can never bypass
    // reserved-symbol (`E0313`/`E0316`) or cross-package signature-conflict checks!
    let call_conv = CallConv::triple_default(&triple);
    if !validate_extern_funcs(pkg, call_conv, diagnostics) {
        return None;
    }

    let canonical_names = build_canonical_func_names(pkg);
    let plans = partition_cgus(pkg, &canonical_names);
    let bucket_dir = cache_dir
        .join(triple.to_string())
        .join(opts.opt_level.to_string());

    let mut layout_cache = LayoutCache::new();
    let mut stats = CacheStats {
        hits: 0,
        misses: 0,
        cgu_count: plans.len(),
        object_paths: Vec::with_capacity(plans.len()),
        cgus: Vec::with_capacity(plans.len()),
    };

    for plan in &plans {
        let mut owned_func_mask = vec![false; pkg.functions.len()];
        for &idx in &plan.owned_funcs {
            owned_func_mask[idx] = true;
        }
        let mut owned_global_mask = vec![false; pkg.globals.len()];
        for &idx in &plan.owned_globals {
            owned_global_mask[idx] = true;
        }

        let cgu_may_safepoint = compute_cgu_func_may_safepoint(pkg, &owned_func_mask);
        let hash = hash_cgu(
            pkg,
            &canonical_names,
            plan,
            &cgu_may_safepoint,
            sources,
            &triple,
            opts,
            &mut layout_cache,
        );
        let prefix = cgu_filename_prefix(&plan.cgu_id);
        let final_path = bucket_dir.join(format!("{prefix}_{hash}.o"));

        let is_hit = fs::metadata(&final_path).is_ok_and(|m| m.is_file() && m.len() > 0);
        if is_hit {
            stats.hits += 1;
        } else {
            let refs = collect_cgu_refs(
                pkg,
                &canonical_names,
                plan,
                &owned_func_mask,
                &owned_global_mask,
            );
            let bytes = compile_single_cgu(
                pkg,
                &canonical_names,
                plan,
                &refs,
                &cgu_may_safepoint,
                sources,
                &triple,
                opts,
                &mut layout_cache,
                diagnostics,
            )?;
            atomic_publish_object(&bucket_dir, &final_path, prefix, &hash, &bytes, diagnostics)?;
            stats.misses += 1;
        }

        stats.object_paths.push(final_path.clone());
        stats.cgus.push(CguArtifact {
            name: plan.cgu_id.clone(),
            hash,
            hit: is_hit,
            path: final_path,
        });
    }

    Some(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha256_hex(input: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(input);
        h.finalize_hex()
    }

    #[test]
    fn sha256_matches_fips_180_4_nist_vectors() {
        // Empty string
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        // Single-block "abc"
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // Two-block 56-byte message
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Streaming update equivalence across chunk boundaries
        let msg = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        let mut h = Sha256::new();
        for chunk in msg.chunks(7) {
            h.update(chunk);
        }
        assert_eq!(
            h.finalize_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn atomic_publish_leaves_no_tmp_files() {
        let dir = std::env::temp_dir().join(format!(
            "mink_cache_unit_{}_{}",
            std::process::id(),
            TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let final_path = dir.join("root_abcd.o");
        let mut diags = DiagnosticBag::new();
        atomic_publish_object(
            &dir,
            &final_path,
            "root",
            "abcd",
            b"\x7fELFtest",
            &mut diags,
        )
        .expect("atomic publish must succeed");
        assert!(diags.is_empty());
        assert_eq!(fs::read(&final_path).unwrap(), b"\x7fELFtest");

        let entries: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["root_abcd.o"]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn canonical_closure_names_renumber_nested_generic_global_and_collisions() {
        let globals = ["__global_pkg_pkg_Ub__Inc"];
        // Run 1: raw whole-program IDs 2, 5, 6, 8, 9, 10, 12
        let run1 = canonicalize_func_names_from_entries(
            &[
                ("__pkg_pkg_Ub__MakeAdder", false),
                ("__pkg_pkg_Ub__MakeAdder__closure_2", true),
                ("__pkg_pkg_Ub__MakeAdder__closure_5", true),
                ("Owner", false),
                ("Owner__closure_5", true),
                ("Owner__closure_5__closure_6", true),
                ("Owner__closure_5__closure_9", true),
                ("Owner__closure_8", true),
                ("Owner__closure_8__closure_10", true),
                ("Foo__closure_5__int", true),
                ("Foo__closure_9__int", true),
                ("Foo__closure_5__string", true),
                ("__global_pkg_pkg_Ub__Inc__closure_12", true),
                // Collision with a user function literally named `Collide__closure_0`
                ("Collide", false),
                ("Collide__closure_0", false),
                ("Collide__closure_15", true),
                // Closure inside a user function literally named `User__closure_7`
                ("User__closure_7", false),
                ("User__closure_7__closure_20", true),
            ],
            &globals,
        );
        // Run 2: shift every global closure ID by +100 and add unrelated functions!
        let run2 = canonicalize_func_names_from_entries(
            &[
                ("UnrelatedMainHelper", false),
                ("__pkg_pkg_Ub__MakeAdder", false),
                ("__pkg_pkg_Ub__MakeAdder__closure_102", true),
                ("__pkg_pkg_Ub__MakeAdder__closure_105", true),
                ("Owner", false),
                ("Owner__closure_105", true),
                ("Owner__closure_105__closure_106", true),
                ("Owner__closure_105__closure_109", true),
                ("Owner__closure_108", true),
                ("Owner__closure_108__closure_110", true),
                ("Foo__closure_105__int", true),
                ("Foo__closure_109__int", true),
                ("Foo__closure_105__string", true),
                ("__global_pkg_pkg_Ub__Inc__closure_112", true),
                ("Collide", false),
                ("Collide__closure_0", false),
                ("Collide__closure_115", true),
                ("User__closure_7", false),
                ("User__closure_7__closure_120", true),
            ],
            &globals,
        );

        assert_eq!(run1, run2[1..]);
        assert_eq!(
            run1,
            vec![
                "__pkg_pkg_Ub__MakeAdder",
                "__pkg_pkg_Ub__MakeAdder__closure_0",
                "__pkg_pkg_Ub__MakeAdder__closure_1",
                "Owner",
                "Owner__closure_0",
                "Owner__closure_0__closure_0",
                "Owner__closure_0__closure_1",
                "Owner__closure_1",
                "Owner__closure_1__closure_0",
                "Foo__closure_0__int",
                "Foo__closure_1__int",
                "Foo__closure_0__string",
                "__global_pkg_pkg_Ub__Inc__closure_0",
                "Collide",
                "Collide__closure_0",
                "Collide__closure_0__c1",
                "User__closure_7",
                "User__closure_7__closure_0",
            ]
        );
    }
}
