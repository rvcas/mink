//! Pure, bounded, zero-panic graph primitives shared across Phase 2 & Phase 3B
//! of the compile-time candidate solver (`ct_solver`).

use std::collections::{HashMap, HashSet, VecDeque};

use crate::clone_ast::bit;

pub(crate) fn add_undir_edge(adj: &mut [Vec<usize>], a: usize, b: usize) {
    for (x, y) in [(a, b), (b, a)] {
        if let Some(r) = adj.get_mut(x) {
            r.push(y);
        }
    }
}

pub(crate) fn bfs_from(adjs: &[&[Vec<usize>]], n: usize, start: usize) -> Vec<bool> {
    let (mut vis, mut q) = (vec![false; n], VecDeque::new());
    if let Some(s) = vis.get_mut(start) {
        (*s, _) = (true, q.push_back(start));
    }
    while let Some(cur) = q.pop_front() {
        for adj in adjs {
            for &nxt in adj.get(cur).into_iter().flatten() {
                if let Some(s) = vis.get_mut(nxt)
                    && !*s
                {
                    (*s, _) = (true, q.push_back(nxt));
                }
            }
        }
    }
    vis
}

pub(crate) fn transitive_closure_bfs(adj: &[Vec<usize>]) -> Vec<Vec<bool>> {
    (0..adj.len())
        .map(|s| bfs_from(&[adj], adj.len(), s))
        .collect()
}

pub(crate) fn induced_components(adj: &[Vec<usize>], keep: Option<&[bool]>) -> Vec<Vec<usize>> {
    let ok = |i: usize| keep.is_none_or(|k| k.get(i).copied().unwrap_or(false));
    let (mut vis, mut comps) = (vec![false; adj.len()], Vec::new());
    for start in 0..adj.len() {
        if !ok(start) || vis.get(start).copied().unwrap_or(true) {
            continue;
        }
        let (mut comp, mut q) = (Vec::new(), VecDeque::new());
        if let Some(s) = vis.get_mut(start) {
            (*s, _) = (true, q.push_back(start));
        }
        while let Some(cur) = q.pop_front() {
            comp.push(cur);
            for &nxt in adj.get(cur).into_iter().flatten() {
                if ok(nxt)
                    && let Some(s) = vis.get_mut(nxt)
                    && !*s
                {
                    (*s, _) = (true, q.push_back(nxt));
                }
            }
        }
        comps.push(comp);
    }
    comps
}

/// Builds the symmetric `k x k` induced adjacency matrix on `nodes` and returns `(mat, is_clique)`.
pub(crate) fn induced_adj_mat(adj: &[Vec<usize>], nodes: &[usize]) -> (Vec<Vec<bool>>, bool) {
    let k = nodes.len();
    let (mut mat, mut clq) = (vec![vec![false; k]; k], true);
    for a in 0..k {
        let Some(&la) = nodes.get(a) else { continue };
        for b in (a + 1)..k {
            let Some(&lb) = nodes.get(b) else { continue };
            if adj.get(la).is_some_and(|r| r.contains(&lb)) {
                for (x, y) in [(a, b), (b, a)] {
                    if let Some(f) = mat.get_mut(x).and_then(|r| r.get_mut(y)) {
                        *f = true;
                    }
                }
            } else {
                clq = false;
            }
        }
    }
    (mat, clq)
}

/// Tomita-pivoted branching set for Maximal Independent Sets of `adj` (= cliques of complement).
fn bk_branch(adj: &[Vec<bool>], p: &[usize], x: &[usize]) -> Vec<usize> {
    let (mut best_u, mut best_cnt) = (None, usize::MAX);
    for (in_x, &u) in p
        .iter()
        .map(|u| (false, u))
        .chain(x.iter().map(|u| (true, u)))
    {
        let cnt = p
            .iter()
            .filter(|&&w| (!in_x && w == u) || bit(adj, u, w))
            .count();
        if in_x && cnt == 0 {
            return Vec::new();
        }
        if cnt < best_cnt {
            (best_u, best_cnt) = (Some(u), cnt);
        }
    }
    best_u.map_or_else(Vec::new, |u| {
        p.iter()
            .copied()
            .filter(|&w| w == u || bit(adj, u, w))
            .collect()
    })
}

/// Iterative, bounded Bron-Kerbosch MIS enumerator on symmetric adjacency matrix `adj` (`0..k`).
pub(crate) fn enumerate_maximal_independent_sets(adj: &[Vec<bool>], cap: usize) -> Vec<Vec<usize>> {
    let k = adj.len();
    let p0: Vec<usize> = (0..k).collect();
    let b0 = if cap > 0 {
        bk_branch(adj, &p0, &[])
    } else {
        Vec::new()
    };
    if b0.is_empty() {
        return Vec::new();
    }
    let mut stack = vec![(Vec::new(), p0, Vec::new(), b0, 0usize)];
    let (mut out, mut steps) = (Vec::new(), 0usize);
    let max_steps = cap.saturating_mul(32).max(k.saturating_mul(4));
    while out.len() < cap && steps < max_steps {
        steps += 1;
        let Some((r, p, x, br, next)) = stack.last_mut() else {
            break;
        };
        let Some(&v) = br.get(*next) else {
            stack.pop();
            continue;
        };
        *next += 1;
        let mut r2 = r.clone();
        r2.push(v);
        let p2: Vec<_> = p
            .iter()
            .copied()
            .filter(|&w| w != v && !bit(adj, v, w))
            .collect();
        let x2: Vec<_> = x.iter().copied().filter(|&w| !bit(adj, v, w)).collect();
        p.retain(|&w| w != v);
        x.push(v);
        if p2.is_empty() {
            if x2.is_empty() {
                r2.sort_unstable();
                out.push(r2);
            }
            continue;
        }
        let b2 = bk_branch(adj, &p2, &x2);
        if !b2.is_empty() {
            stack.push((r2, p2, x2, b2, 0));
        }
    }
    out
}

/// Bounded bidirectional BFS over Cartesian index tuples `0..lens[0] x ... x 0..lens[cc-1]`.
pub(crate) fn cartesian_bfs_tuples(
    lens: &[usize],
    non_clique: &[bool],
    cap: usize,
) -> Vec<Vec<usize>> {
    let cc = lens.len();
    if cc == 0 || cap == 0 || lens.contains(&0) {
        return Vec::new();
    }
    let (mut out, mut q, mut seen) = (Vec::new(), VecDeque::new(), HashSet::new());
    let mut seeds = vec![(vec![0; cc], false)];
    if cc >= 2 {
        seeds.push((lens.iter().map(|&n| n.saturating_sub(1)).collect(), true));
        let s2 = lens
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                if non_clique.get(i).copied().unwrap_or(false) {
                    0
                } else {
                    n.saturating_sub(1)
                }
            })
            .collect();
        seeds.push((s2, false));
    }
    for (s, top) in seeds {
        if seen.insert(s.clone()) {
            q.push_back((s, top));
        }
    }
    while let Some((tuple, top)) = q.pop_front() {
        if out.len() >= cap {
            break;
        }
        out.push(tuple.clone());
        for pos in 0..cc {
            if seen.len() >= cap {
                break;
            }
            let cur = tuple.get(pos).copied().unwrap_or(0);
            let lim = lens.get(pos).copied().unwrap_or(0);
            let nv = if top {
                cur.checked_sub(1)
            } else {
                (cur + 1 < lim).then_some(cur + 1)
            };
            if let Some(nv) = nv {
                let mut next = tuple.clone();
                if let Some(slot) = next.get_mut(pos) {
                    *slot = nv;
                }
                if seen.insert(next.clone()) {
                    q.push_back((next, top));
                }
            }
        }
    }
    out
}

pub(crate) type MisChoices = (Vec<Vec<usize>>, bool);
pub(crate) type BridgePairs = (Vec<usize>, Vec<usize>);

/// Returns `(choices, is_clique)`: singletons if `comp` is a clique, else up to `cap` exact MISes.
pub(crate) fn mis_or_singletons(adj: &[Vec<usize>], comp: &[usize], cap: usize) -> MisChoices {
    let (mat, clq) = induced_adj_mat(adj, comp);
    let chs = if clq {
        (0..comp.len()).map(|i| vec![i]).collect()
    } else {
        enumerate_maximal_independent_sets(&mat, cap)
    };
    (chs, clq)
}

/// Returns all vertices in `i`'s strongly connected component from a reachability matrix.
pub(crate) fn scc_indices(reach: &[Vec<bool>], i: usize) -> Vec<usize> {
    (0..reach.len())
        .filter(|&j| bit(reach, i, j) && bit(reach, j, i))
        .collect()
}

/// Exact 2-subcomponent-bridging SCC finder (NEVER returns leaf SCCs touching <= 1 subcomponent).
pub(crate) fn multi_bridge_sccs(adj: &[Vec<usize>], hits: &[Vec<usize>]) -> BridgePairs {
    let (n, mut nt_out, mut any_out) = (adj.len(), Vec::new(), Vec::new());
    for comp in induced_components(adj, None) {
        let in_c: HashSet<usize> = comp.iter().copied().collect();
        let cs: Vec<usize> = hits
            .iter()
            .enumerate()
            .filter_map(|(i, hs)| hs.iter().any(|l| in_c.contains(l)).then_some(i))
            .collect();
        if cs.is_empty() {
            continue;
        }
        let has_l = |si: usize, l: usize| hits.get(si).is_some_and(|hs| hs.contains(&l));
        let mask: Vec<bool> = (0..n)
            .map(|l| in_c.contains(&l) && cs.iter().all(|&si| !has_l(si, l)))
            .collect();
        let subs = induced_components(adj, Some(&mask));
        if subs.len() < 2 {
            continue;
        }
        let sub_id: HashMap<usize, usize> = subs
            .iter()
            .enumerate()
            .flat_map(|(cid, sc)| sc.iter().map(move |&l| (l, cid)))
            .collect();
        for &si in &cs {
            let (mut t_all, mut t_nt) = (HashSet::new(), HashSet::new());
            for &l in hits
                .get(si)
                .into_iter()
                .flatten()
                .filter(|l| in_c.contains(l))
            {
                for &nbr in adj.get(l).into_iter().flatten() {
                    if let Some(&cid) = sub_id.get(&nbr) {
                        t_all.insert(cid);
                        if subs.get(cid).is_some_and(|c| c.len() >= 2) {
                            t_nt.insert(cid);
                        }
                    }
                }
            }
            nt_out.extend((t_nt.len() >= 2).then_some(si));
            any_out.extend((t_all.len() >= 2).then_some(si));
        }
    }
    (nt_out, any_out)
}
