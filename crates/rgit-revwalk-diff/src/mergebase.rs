//! Merge-base computation, including virtual merge bases for criss-cross histories.
//!
//! Implements upstream Git's commit-graph reachability and LCA algorithms (`commit-reach.c`):
//! - `paint_down_to_common` priority-queue marking (`PARENT1`, `PARENT2`, `STALE`) with
//!   bounded early termination once all remaining queued commits are `STALE`.
//! - `remove_redundant` post-filter removing any candidate reachable from another candidate
//!   (handling timestamp skew and complex criss-cross DAGs).
//! - [`merge_base_all`], [`merge_base`], [`merge_bases_many`], [`merge_base_octopus`],
//!   [`is_ancestor`], [`independent`], [`fork_point`].
//! - Criss-cross virtual merge base tree synthesis ([`virtual_merge_base_tree`]) that
//!   recursively combines root trees of multiple independent merge bases (handling clean 3-way
//!   tree/blob/mode merges and deterministic conflict markers, writing canonical tree/blob
//!   objects to [`Odb`]) without depending on `rgit-index-worktree`.

use crate::error::{Error, Result};
use crate::revparse::peel;
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tree, TreeEntry};
use rgit_odb_pack::Odb;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// Bit flags used during `paint_down_to_common` and `remove_redundant` walks.
const PARENT1: u8 = 1 << 0;
const PARENT2: u8 = 1 << 1;
const STALE: u8 = 1 << 2;
const RESULT: u8 = 1 << 3;

/// Maximum recursion depth when synthesizing nested criss-cross virtual merge base trees.
const MAX_VIRTUAL_BASE_DEPTH: usize = 32;

/// Cached minimal commit metadata loaded lazily from [`Odb`].
#[derive(Clone, Debug)]
struct CommitMeta {
    tree: ObjectId,
    parents: Vec<ObjectId>,
    commit_time: i64,
}

/// Priority-queue entry ordered by commit timestamp descending, with deterministic
/// tie-breaking by insertion sequence (earlier insertion first) and OID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct QueueEntry {
    commit_time: i64,
    seq: u64,
    id: ObjectId,
}

impl Ord for QueueEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.commit_time
            .cmp(&other.commit_time)
            .then_with(|| other.seq.cmp(&self.seq))
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for QueueEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Lazy commit metadata cache shared across phases of a merge-base computation so each
/// visited commit is read from [`Odb`] at most once.
struct CommitCache<'a> {
    odb: &'a Odb,
    commits: HashMap<ObjectId, CommitMeta>,
    loaded: usize,
}

impl<'a> CommitCache<'a> {
    fn new(odb: &'a Odb) -> Self {
        CommitCache {
            odb,
            commits: HashMap::new(),
            loaded: 0,
        }
    }

    /// Peels `id` (through annotated tags) to a commit OID and ensures its metadata is cached.
    fn peel_commit(&mut self, id: &ObjectId) -> Result<ObjectId> {
        if self.commits.contains_key(id) {
            return Ok(*id);
        }
        let commit_id = peel(self.odb, id, ObjectKind::Commit)?.ok_or_else(|| {
            Error::BadRevision(format!("object {} is not a commit", id))
        })?;
        self.load(&commit_id)?;
        Ok(commit_id)
    }

    /// Loads commit metadata from `Odb` on demand.
    fn load(&mut self, id: &ObjectId) -> Result<&CommitMeta> {
        if !self.commits.contains_key(id) {
            let obj = self
                .odb
                .read(id)?
                .ok_or_else(|| Error::BadRevision(format!("commit {} not found", id)))?;
            if obj.kind() != ObjectKind::Commit {
                return Err(Error::BadRevision(format!(
                    "object {} is {}, expected commit",
                    id,
                    obj.kind()
                )));
            }
            let commit = Commit::parse(obj.data())?;
            let meta = CommitMeta {
                tree: *commit.tree(),
                parents: commit.parents().to_vec(),
                commit_time: commit.committer().when().seconds(),
            };
            self.loaded += 1;
            self.commits.insert(*id, meta);
        }
        Ok(self.commits.get(id).expect("just inserted"))
    }

    fn commit_time(&self, id: &ObjectId) -> i64 {
        self.commits.get(id).map(|m| m.commit_time).unwrap_or(0)
    }

    fn tree_of(&mut self, id: &ObjectId) -> Result<ObjectId> {
        let meta = self.load(id)?;
        Ok(meta.tree)
    }

    fn loaded_count(&self) -> usize {
        self.loaded
    }
}

/// Best common ancestor of `a` and `b` (first result of [`merge_base_all`]).
pub fn merge_base(odb: &Odb, a: &ObjectId, b: &ObjectId) -> Result<Option<ObjectId>> {
    let mut all = merge_base_all(odb, a, b)?;
    if all.is_empty() {
        Ok(None)
    } else {
        Ok(Some(all.swap_remove(0)))
    }
}

/// All best common ancestors of `a` and `b`, sorted by commit date (newest first, with
/// deterministic OID tie-breaking).
pub fn merge_base_all(odb: &Odb, a: &ObjectId, b: &ObjectId) -> Result<Vec<ObjectId>> {
    let mut cache = CommitCache::new(odb);
    merge_bases_many_cached(&mut cache, a, &[*b])
}

/// All best common ancestors between `one` and the union of `twos`
/// (`git merge-base --all <one> <two1> <two2> ...` semantics).
///
/// Finds commits reachable from `one` and from at least one commit in `twos` that are not
/// ancestors of any other such common commit, sorted by commit date descending.
pub fn merge_bases_many(odb: &Odb, one: &ObjectId, twos: &[ObjectId]) -> Result<Vec<ObjectId>> {
    let mut cache = CommitCache::new(odb);
    merge_bases_many_cached(&mut cache, one, twos)
}

/// Best common ancestor(s) of an arbitrary number of commits (`git merge-base --octopus`).
///
/// Iteratively folds merge bases across all tips:
/// - Empty `tips` -> `Ok(vec![])`.
/// - Single tip `[a]` -> `Ok(vec![peeled(a)])`.
/// - Multiple tips `[t0, t1, t2, ...]` -> starts with `acc = [t0]` and for each subsequent
///   `ti` computes `merge_bases_many(ti, &acc)`; returns `[]` immediately if `acc` becomes empty.
pub fn merge_base_octopus(odb: &Odb, tips: &[ObjectId]) -> Result<Vec<ObjectId>> {
    if tips.is_empty() {
        return Ok(Vec::new());
    }
    let mut cache = CommitCache::new(odb);
    let first = cache.peel_commit(&tips[0])?;
    if tips.len() == 1 {
        return Ok(vec![first]);
    }

    let mut result = vec![first];
    for tip in &tips[1..] {
        let tip_id = cache.peel_commit(tip)?;
        result = merge_bases_many_cached(&mut cache, &tip_id, &result)?;
        if result.is_empty() {
            return Ok(Vec::new());
        }
    }
    Ok(result)
}

/// Returns `true` if `ancestor` is an ancestor of (or equal to) `descendant`
/// (`git merge-base --is-ancestor <ancestor> <descendant>`).
///
/// Uses a lazy commit-date priority queue with early exit: if `ancestor == descendant` it
/// returns immediately, and if `ancestor` is reached during `paint_down_to_common` it stops
/// without walking the rest of the graph.
pub fn is_ancestor(odb: &Odb, ancestor: &ObjectId, descendant: &ObjectId) -> Result<bool> {
    let mut cache = CommitCache::new(odb);
    is_ancestor_cached(&mut cache, ancestor, descendant)
}

/// Returns the maximal subset of `commits` such that no returned commit is an ancestor of
/// any other commit in `commits` (`git merge-base --independent`).
///
/// Deduplicates input commits while preserving deterministic commit-date-descending order
/// (with OID tie-break, matching upstream behavior after peeling).
pub fn independent(odb: &Odb, commits: &[ObjectId]) -> Result<Vec<ObjectId>> {
    if commits.is_empty() {
        return Ok(Vec::new());
    }
    let mut cache = CommitCache::new(odb);
    let mut unique: Vec<ObjectId> = Vec::with_capacity(commits.len());
    let mut seen: HashSet<ObjectId> = HashSet::with_capacity(commits.len());
    for id in commits {
        let cid = cache.peel_commit(id)?;
        if seen.insert(cid) {
            unique.push(cid);
        }
    }
    if unique.len() <= 1 {
        return Ok(unique);
    }
    remove_redundant_cached(&mut cache, &unique)
}

/// Finds the point at which `commit` forked from a branch whose reflog history is given by
/// `reflog_oids` (`git merge-base --fork-point`).
///
/// Matches upstream Git's `handle_fork_point` (`builtin/merge-base.c`):
/// 1. Collects all valid commit OIDs from `reflog_oids` (skipping null/unreadable entries,
///    peeling annotated tags to commits; callers with an empty reflog pass the current branch
///    tip OID just as Git falls back to the branch's current tip).
/// 2. Computes `bases = merge_bases_many(commit, &revs)`.
/// 3. Returns `Some(bases[0])` if and only if there is a unique best common ancestor
///    (`bases.len() == 1`) AND that ancestor is a member of `revs`; otherwise returns `None`.
pub fn fork_point(
    odb: &Odb,
    reflog_oids: &[ObjectId],
    commit: &ObjectId,
) -> Result<Option<ObjectId>> {
    if reflog_oids.is_empty() {
        return Ok(None);
    }

    let mut cache = CommitCache::new(odb);
    let derived = cache.peel_commit(commit)?;

    let mut revs: Vec<ObjectId> = Vec::with_capacity(reflog_oids.len());
    let mut rev_set: HashSet<ObjectId> = HashSet::with_capacity(reflog_oids.len());
    for raw in reflog_oids {
        if raw.is_null() {
            continue;
        }
        // Reflog entries may point to pruned/missing commits or non-commits; skip missing
        // entries cleanly just as Git skips unreadable reflog entries.
        match peel(odb, raw, ObjectKind::Commit) {
            Ok(Some(cid)) => {
                cache.load(&cid)?;
                if rev_set.insert(cid) {
                    revs.push(cid);
                }
            }
            Ok(None) | Err(Error::BadRevision(_)) => continue,
            Err(e) => return Err(e),
        }
    }

    if revs.is_empty() {
        return Ok(None);
    }

    let bases = merge_bases_many_cached(&mut cache, &derived, &revs)?;
    if bases.len() != 1 {
        return Ok(None);
    }
    if rev_set.contains(&bases[0]) {
        Ok(Some(bases[0]))
    } else {
        Ok(None)
    }
}

/// Core cached implementation of `merge_bases_many`.
fn merge_bases_many_cached(
    cache: &mut CommitCache<'_>,
    one: &ObjectId,
    twos: &[ObjectId],
) -> Result<Vec<ObjectId>> {
    if twos.is_empty() {
        return Ok(Vec::new());
    }

    let one_id = cache.peel_commit(one)?;
    let mut two_ids: Vec<ObjectId> = Vec::with_capacity(twos.len());
    let mut seen_twos: HashSet<ObjectId> = HashSet::with_capacity(twos.len());
    for two in twos {
        let tid = cache.peel_commit(two)?;
        if tid == one_id {
            // `one` itself is in `twos`, so `one` is the unique best common ancestor.
            return Ok(vec![one_id]);
        }
        if seen_twos.insert(tid) {
            two_ids.push(tid);
        }
    }

    let candidates = paint_down_to_common(cache, one_id, &two_ids)?;
    if candidates.len() <= 1 {
        return Ok(candidates);
    }

    remove_redundant_cached(cache, &candidates)
}

/// Upstream Git's `paint_down_to_common` algorithm (`commit-reach.c`).
///
/// Walks backwards from `one` (marked `PARENT1`) and `twos` (marked `PARENT2`) using a
/// commit-date max-heap. Whenever a commit has both `PARENT1` and `PARENT2`, it is recorded
/// as a candidate (`RESULT`) and its parents are painted `STALE | PARENT1 | PARENT2`.
/// Walking terminates immediately as soon as no non-`STALE` commit remains in the queue,
/// ensuring bounded/lazy traversal that never walks down to the root commit once all active
/// branches have converged.
fn paint_down_to_common(
    cache: &mut CommitCache<'_>,
    one: ObjectId,
    twos: &[ObjectId],
) -> Result<Vec<ObjectId>> {
    let mut flags: HashMap<ObjectId, u8> = HashMap::new();
    let mut heap: BinaryHeap<QueueEntry> = BinaryHeap::new();
    let mut seq: u64 = 0;

    // Count of commits currently in the heap that do NOT have the STALE bit set.
    // Because a commit can be inserted more than once if its flags change (or we track
    // active non-stale commits via a map/set), tracking non-stale queued commit IDs in a
    // HashSet guarantees O(1) exact `queue_has_nonstale` without scanning the heap.
    let mut nonstale_in_queue: HashSet<ObjectId> = HashSet::new();
    let mut in_queue: HashSet<ObjectId> = HashSet::new();

    let one_time = cache.load(&one)?.commit_time;
    flags.insert(one, PARENT1);
    heap.push(QueueEntry {
        commit_time: one_time,
        seq,
        id: one,
    });
    seq += 1;
    in_queue.insert(one);
    nonstale_in_queue.insert(one);

    for &two in twos {
        let two_time = cache.load(&two)?.commit_time;
        let entry_flags = flags.entry(two).or_insert(0);
        *entry_flags |= PARENT2;
        if in_queue.insert(two) {
            heap.push(QueueEntry {
                commit_time: two_time,
                seq,
                id: two,
            });
            seq += 1;
        }
        if (*entry_flags & STALE) == 0 {
            nonstale_in_queue.insert(two);
        }
    }

    let mut result: Vec<ObjectId> = Vec::new();

    while !nonstale_in_queue.is_empty() {
        let Some(entry) = heap.pop() else {
            break;
        };
        let id = entry.id;
        in_queue.remove(&id);
        nonstale_in_queue.remove(&id);

        let cur_flags = *flags.get(&id).unwrap_or(&0);
        let mut mark = cur_flags & (PARENT1 | PARENT2 | STALE);

        if mark == (PARENT1 | PARENT2) {
            if (cur_flags & RESULT) == 0 {
                flags.insert(id, cur_flags | RESULT);
                result.push(id);
            }
            // Mark parents of a common ancestor STALE so we stop chasing deeper history
            // once all non-stale paths have converged.
            mark |= STALE;
        }

        let parents = cache.load(&id)?.parents.clone();
        for parent in parents {
            let p_flags = *flags.get(&parent).unwrap_or(&0);
            if (p_flags & mark) == mark {
                continue;
            }
            let new_flags = p_flags | mark;
            flags.insert(parent, new_flags);

            let p_time = cache.load(&parent)?.commit_time;
            if in_queue.insert(parent) {
                heap.push(QueueEntry {
                    commit_time: p_time,
                    seq,
                    id: parent,
                });
                seq += 1;
            }
            if (new_flags & STALE) == 0 {
                nonstale_in_queue.insert(parent);
            } else {
                nonstale_in_queue.remove(&parent);
            }
        }
    }

    // Filter out any candidate that was later marked STALE (e.g., due to commit timestamp skew
    // where a descendant common ancestor was popped after an ancestor common ancestor).
    let mut filtered: Vec<ObjectId> = result
        .into_iter()
        .filter(|id| (*flags.get(id).unwrap_or(&0) & STALE) == 0)
        .collect();

    sort_by_commit_date_desc(cache, &mut filtered);
    Ok(filtered)
}

/// Removes commits from `candidates` that are reachable from (i.e. ancestors of) any other
/// commit in `candidates`, matching upstream Git's `remove_redundant_no_gen` (`commit-reach.c`).
///
/// The returned list is sorted by commit date descending with deterministic OID tie-breaking.
fn remove_redundant_cached(
    cache: &mut CommitCache<'_>,
    candidates: &[ObjectId],
) -> Result<Vec<ObjectId>> {
    if candidates.len() <= 1 {
        return Ok(candidates.to_vec());
    }

    // Deduplicate candidates and sort newest-first so we test from descendants to ancestors.
    let mut unique: Vec<ObjectId> = Vec::with_capacity(candidates.len());
    let mut seen: HashSet<ObjectId> = HashSet::with_capacity(candidates.len());
    for &id in candidates {
        if seen.insert(id) {
            cache.load(&id)?;
            unique.push(id);
        }
    }
    if unique.len() <= 1 {
        return Ok(unique);
    }

    sort_by_commit_date_desc(cache, &mut unique);

    // Check each candidate `unique[i]` against all other non-redundant candidates via
    // bounded `paint_down_to_common` reachability (`PARENT1` on `unique[i]`, `PARENT2` on
    // `others`). Because `PARENT1` only propagates downward from `unique[i]`, every node
    // strictly between an ancestor `unique[i]` and its descendant in `others` only ever
    // receives `PARENT2`, making this both 100% immune to arbitrary multi-hop clock skew
    // and strictly bounded (stops at the LCA, never walking to the root commit).

    let mut redundant = vec![false; unique.len()];
    let mut others: Vec<ObjectId> = Vec::with_capacity(unique.len());

    for i in 0..unique.len() {
        if redundant[i] {
            continue;
        }
        others.clear();
        for (j, &id) in unique.iter().enumerate() {
            if i != j && !redundant[j] {
                others.push(id);
            }
        }
        if others.is_empty() {
            break;
        }
        if is_reachable_from_any_cached(cache, unique[i], &others)? {
            redundant[i] = true;
        }
    }

    let mut kept: Vec<ObjectId> = unique
        .into_iter()
        .enumerate()
        .filter_map(|(i, id)| if !redundant[i] { Some(id) } else { None })
        .collect();
    sort_by_commit_date_desc(cache, &mut kept);
    Ok(kept)
}

/// Returns `true` if `target` is an ancestor of (or equal to) at least one commit in `tips`.
///
/// Uses `paint_down_to_common` with early exit: if `target` ever receives `PARENT2`, it
/// immediately returns `Ok(true)`. Otherwise terminates as soon as all queued commits are
/// `STALE`, so it never walks past the LCA of `target` and `tips`.
fn is_reachable_from_any_cached(
    cache: &mut CommitCache<'_>,
    target: ObjectId,
    tips: &[ObjectId],
) -> Result<bool> {
    if tips.is_empty() {
        return Ok(false);
    }
    if tips.contains(&target) {
        return Ok(true);
    }

    let mut flags: HashMap<ObjectId, u8> = HashMap::new();
    let mut heap: BinaryHeap<QueueEntry> = BinaryHeap::new();
    let mut seq: u64 = 0;
    let mut in_queue: HashSet<ObjectId> = HashSet::new();
    let mut nonstale_in_queue: HashSet<ObjectId> = HashSet::new();

    let target_time = cache.load(&target)?.commit_time;
    flags.insert(target, PARENT1);
    heap.push(QueueEntry {
        commit_time: target_time,
        seq,
        id: target,
    });
    seq += 1;
    in_queue.insert(target);
    nonstale_in_queue.insert(target);

    for &tip in tips {
        let tip_time = cache.load(&tip)?.commit_time;
        let entry_flags = flags.entry(tip).or_insert(0);
        *entry_flags |= PARENT2;
        if in_queue.insert(tip) {
            heap.push(QueueEntry {
                commit_time: tip_time,
                seq,
                id: tip,
            });
            seq += 1;
        }
        if (*entry_flags & STALE) == 0 {
            nonstale_in_queue.insert(tip);
        }
    }

    while !nonstale_in_queue.is_empty() {
        let Some(entry) = heap.pop() else {
            break;
        };
        let id = entry.id;
        in_queue.remove(&id);
        nonstale_in_queue.remove(&id);

        let cur_flags = *flags.get(&id).unwrap_or(&0);
        let mut mark = cur_flags & (PARENT1 | PARENT2 | STALE);

        if mark == (PARENT1 | PARENT2) {
            if id == target {
                return Ok(true);
            }
            mark |= STALE;
        }

        let parents = cache.load(&id)?.parents.clone();
        for parent in parents {
            let p_flags = *flags.get(&parent).unwrap_or(&0);
            if (p_flags & mark) == mark {
                continue;
            }
            let new_flags = p_flags | mark;
            if parent == target && (new_flags & PARENT2) != 0 {
                return Ok(true);
            }
            flags.insert(parent, new_flags);

            let p_time = cache.load(&parent)?.commit_time;
            if in_queue.insert(parent) {
                heap.push(QueueEntry {
                    commit_time: p_time,
                    seq,
                    id: parent,
                });
                seq += 1;
            }
            if (new_flags & STALE) == 0 {
                nonstale_in_queue.insert(parent);
            } else {
                nonstale_in_queue.remove(&parent);
            }
        }
    }

    Ok((*flags.get(&target).unwrap_or(&0) & PARENT2) != 0)
}

fn is_ancestor_cached(
    cache: &mut CommitCache<'_>,
    ancestor: &ObjectId,
    descendant: &ObjectId,
) -> Result<bool> {
    let anc = cache.peel_commit(ancestor)?;
    let desc = cache.peel_commit(descendant)?;
    if anc == desc {
        return Ok(true);
    }
    is_reachable_from_any_cached(cache, anc, &[desc])
}

/// Sorts commit OIDs by commit timestamp descending, with deterministic OID tie-break.
fn sort_by_commit_date_desc(cache: &CommitCache<'_>, commits: &mut [ObjectId]) {
    commits.sort_by(|a, b| {
        cache
            .commit_time(b)
            .cmp(&cache.commit_time(a))
            .then_with(|| a.cmp(b))
    });
}

// ============================================================================
// Criss-cross virtual merge base tree synthesis
// ============================================================================

/// Result of synthesizing a merge base tree for two commits `a` and `b`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VirtualMergeBase {
    /// Root tree OID of the synthesized merge base (written to `Odb` when virtual).
    pub tree: ObjectId,
    /// The independent merge base commits found between `a` and `b` (newest first).
    pub bases: Vec<ObjectId>,
    /// True when >= 2 independent merge bases existed and a virtual tree was constructed.
    pub is_virtual: bool,
    /// True when synthesizing the virtual base encountered at least one content/mode/D-F
    /// conflict that was resolved deterministically (with conflict markers for text files).
    pub had_conflicts: bool,
}

/// Synthesizes a single canonical merge-base root tree for commits `a` and `b`, handling
/// criss-cross histories by recursively merging multiple independent merge bases.
///
/// - If `a` and `b` have **0** common ancestors (unrelated histories): writes and returns the
///   canonical empty tree (`4b825dc642cb6eb9a060e54bf8d69288fbee4904`) with `is_virtual = false`.
/// - If `a` and `b` have **1** merge base `B`: returns `B`'s root tree with `is_virtual = false`.
/// - If `a` and `b` have **>= 2** independent merge bases `[B1, B2, ...]` (criss-cross merge):
///   recursively computes the virtual base tree of `B1` and `B2` (and folds any additional
///   bases `B3, ...`), performing a 3-way recursive tree + blob merge without touching the
///   worktree or index, writing newly synthesized blobs and trees into `odb`, and returning
///   the resulting canonical root tree OID with `is_virtual = true`.
pub fn virtual_merge_base_tree(
    odb: &Odb,
    a: &ObjectId,
    b: &ObjectId,
) -> Result<VirtualMergeBase> {
    let mut cache = CommitCache::new(odb);
    let a_id = cache.peel_commit(a)?;
    let b_id = cache.peel_commit(b)?;
    let bases = merge_bases_many_cached(&mut cache, &a_id, &[b_id])?;
    synthesize_virtual_base_from_list(odb, &mut cache, bases, 0)
}

/// Synthesizes a canonical virtual merge-base root tree directly from an already-computed
/// list of independent merge-base commits (e.g. from [`merge_base_all`]).
pub fn synthesize_virtual_base_tree(
    odb: &Odb,
    bases: &[ObjectId],
) -> Result<VirtualMergeBase> {
    let mut cache = CommitCache::new(odb);
    let mut peeled = Vec::with_capacity(bases.len());
    for id in bases {
        peeled.push(cache.peel_commit(id)?);
    }
    synthesize_virtual_base_from_list(odb, &mut cache, peeled, 0)
}

fn synthesize_virtual_base_from_list(
    odb: &Odb,
    cache: &mut CommitCache<'_>,
    bases: Vec<ObjectId>,
    depth: usize,
) -> Result<VirtualMergeBase> {
    if bases.is_empty() {
        let empty_tree = write_tree(odb, &Tree::new())?;
        return Ok(VirtualMergeBase {
            tree: empty_tree,
            bases,
            is_virtual: false,
            had_conflicts: false,
        });
    }

    if bases.len() == 1 {
        let tree = cache.tree_of(&bases[0])?;
        return Ok(VirtualMergeBase {
            tree,
            bases,
            is_virtual: false,
            had_conflicts: false,
        });
    }

    if depth >= MAX_VIRTUAL_BASE_DEPTH {
        // Fallback cap to prevent pathological recursion on corrupted graphs.
        let tree = cache.tree_of(&bases[0])?;
        return Ok(VirtualMergeBase {
            tree,
            bases,
            is_virtual: true,
            had_conflicts: true,
        });
    }

    // Fold bases left-to-right (oldest-to-newest or newest-to-oldest deterministically:
    // upstream merge-recursive/ort merges bases[0] with bases[1], then folds bases[2], ...).
    // For each fold step between accumulated `acc_commit` (with root tree `acc_tree`) and
    // `next_commit` (with root tree `next_tree`), compute their common base tree recursively!
    let first = bases[0];
    let mut acc_tree = cache.tree_of(&first)?;
    let mut had_conflicts = false;

    // Track the set of commits already merged into `acc_tree` so subsequent folds compute
    // common ancestors against all commits merged so far (mirroring Git's virtual commit
    // whose parents are the folded merge-base commits).
    let mut acc_parents = vec![first];

    for &next_commit in &bases[1..] {
        let next_tree = cache.tree_of(&next_commit)?;

        // Common ancestors between `next_commit` and the commits already folded into `acc`.
        let inner_bases = merge_bases_many_cached(cache, &next_commit, &acc_parents)?;
        let inner_base = synthesize_virtual_base_from_list(odb, cache, inner_bases, depth + 1)?;
        if inner_base.had_conflicts {
            had_conflicts = true;
        }

        let (merged_tree, step_conflict) =
            merge_trees_3way(odb, Some(inner_base.tree), Some(acc_tree), Some(next_tree))?;
        if step_conflict {
            had_conflicts = true;
        }

        acc_tree = merged_tree;
        acc_parents.push(next_commit);
    }

    Ok(VirtualMergeBase {
        tree: acc_tree,
        bases,
        is_virtual: true,
        had_conflicts,
    })
}

/// Reads a `Tree` object from `odb`, or returns an empty tree if `tree_id` is `None`.
fn load_tree_or_empty(odb: &Odb, tree_id: Option<ObjectId>) -> Result<Tree> {
    let Some(id) = tree_id else {
        return Ok(Tree::new());
    };
    let obj = odb
        .read(&id)?
        .ok_or_else(|| Error::BadRevision(format!("tree {} not found", id)))?;
    if obj.kind() != ObjectKind::Tree {
        return Err(Error::BadRevision(format!(
            "object {} is {}, expected tree",
            id,
            obj.kind()
        )));
    }
    Ok(Tree::parse(obj.data())?)
}

fn write_tree(odb: &Odb, tree: &Tree) -> Result<ObjectId> {
    let bytes = tree.serialize();
    Ok(odb.write(ObjectKind::Tree, &bytes)?)
}

/// Pure 3-way recursive tree merge for virtual merge base construction.
///
/// Never touches the index or working tree. Returns `(merged_tree_oid, had_conflict)`.
///
/// Rules for each entry name present in `base`, `ours`, or `theirs`:
/// - Identical `ours == theirs`: keep as-is (handles both-added identical, both-modified
///   identical, both-deleted, and unchanged).
/// - `ours == base`: take `theirs` (only `theirs` changed/added/deleted).
/// - `theirs == base`: take `ours` (only `ours` changed/added/deleted).
/// - Both sides are subtrees (`FileMode::Tree`): recurse with `(base_tree, ours_tree, theirs_tree)`.
/// - Both sides are regular/executable files: perform 3-way line-based merge on blobs
///   (clean merge if changes are disjoint; deterministic conflict markers `<<<<<<<` / `=======`
///   / `>>>>>>>` if overlapping, matching Git's virtual-base nested conflict representation).
/// - Directory/file conflict or incompatible modes (symlink/gitlink conflict): deterministic
///   fallback preferring `ours` (since bases are sorted deterministically by commit date + OID)
///   and recording `had_conflict = true`.
fn merge_trees_3way(
    odb: &Odb,
    base_id: Option<ObjectId>,
    ours_id: Option<ObjectId>,
    theirs_id: Option<ObjectId>,
) -> Result<(ObjectId, bool)> {
    // Fast-path identical OIDs without loading trees from ODB.
    if ours_id == theirs_id {
        return match ours_id {
            Some(id) => Ok((id, false)),
            None => Ok((write_tree(odb, &Tree::new())?, false)),
        };
    }
    if ours_id == base_id {
        return match theirs_id {
            Some(id) => Ok((id, false)),
            None => Ok((write_tree(odb, &Tree::new())?, false)),
        };
    }
    if theirs_id == base_id {
        return match ours_id {
            Some(id) => Ok((id, false)),
            None => Ok((write_tree(odb, &Tree::new())?, false)),
        };
    }

    let base_tree = load_tree_or_empty(odb, base_id)?;
    let ours_tree = load_tree_or_empty(odb, ours_id)?;
    let theirs_tree = load_tree_or_empty(odb, theirs_id)?;

    // Collect all distinct entry names across the three trees (preserving deterministic order).
    let mut names: Vec<Vec<u8>> = Vec::new();
    let mut name_set: HashSet<Vec<u8>> = HashSet::new();
    for entry in base_tree
        .entries()
        .iter()
        .chain(ours_tree.entries().iter())
        .chain(theirs_tree.entries().iter())
    {
        if name_set.insert(entry.name().to_vec()) {
            names.push(entry.name().to_vec());
        }
    }
    names.sort();

    let mut out_tree = Tree::new();
    let mut had_conflict = false;

    for name in &names {
        let b = base_tree.get(name);
        let o = ours_tree.get(name);
        let t = theirs_tree.get(name);

        let (merged_entry, entry_conflict) = merge_entry_3way(odb, name, b, o, t)?;
        if entry_conflict {
            had_conflict = true;
        }
        if let Some(entry) = merged_entry {
            out_tree.insert(entry);
        }
    }

    let out_id = write_tree(odb, &out_tree)?;
    Ok((out_id, had_conflict))
}

fn entry_eq(a: Option<&TreeEntry>, b: Option<&TreeEntry>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => x.mode() == y.mode() && x.id() == y.id(),
        _ => false,
    }
}

fn merge_entry_3way(
    odb: &Odb,
    name: &[u8],
    base: Option<&TreeEntry>,
    ours: Option<&TreeEntry>,
    theirs: Option<&TreeEntry>,
) -> Result<(Option<TreeEntry>, bool)> {
    // Case 1: Both sides agree (including both deleted).
    if entry_eq(ours, theirs) {
        return Ok((ours.cloned(), false));
    }
    // Case 2: Only `theirs` changed from `base`.
    if entry_eq(ours, base) {
        return Ok((theirs.cloned(), false));
    }
    // Case 3: Only `ours` changed from `base`.
    if entry_eq(theirs, base) {
        return Ok((ours.cloned(), false));
    }

    match (ours, theirs) {
        // Both sides are subtrees -> recurse.
        (Some(o), Some(t)) if o.mode().is_tree() && t.mode().is_tree() => {
            let b_tree = base.and_then(|e| if e.mode().is_tree() { Some(*e.id()) } else { None });
            let (sub_id, conflict) = merge_trees_3way(odb, b_tree, Some(*o.id()), Some(*t.id()))?;
            let sub_tree = load_tree_or_empty(odb, Some(sub_id))?;
            if sub_tree.is_empty() {
                Ok((None, conflict))
            } else {
                Ok((Some(TreeEntry::new(FileMode::Tree, name.to_vec(), sub_id)), conflict))
            }
        }

        // Both sides are regular/executable blobs -> 3-way blob content + mode merge.
        (Some(o), Some(t))
            if is_file_mode(o.mode()) && is_file_mode(t.mode()) =>
        {
            let b_mode = base.and_then(|e| if is_file_mode(e.mode()) { Some(e.mode()) } else { None });
            let (mode, mode_conflict) = merge_file_mode(b_mode, o.mode(), t.mode());

            let (blob_id, content_conflict) = if o.id() == t.id() {
                (*o.id(), false)
            } else {
                let b_blob = base
                    .and_then(|e| if is_file_mode(e.mode()) { Some(*e.id()) } else { None });
                merge_blobs_3way(odb, b_blob, *o.id(), *t.id())?
            };

            Ok((
                Some(TreeEntry::new(mode, name.to_vec(), blob_id)),
                mode_conflict || content_conflict,
            ))
        }

        // Modify/delete conflict: one side modified, the other deleted.
        // Deterministic virtual-base fallback: keep the surviving side and flag conflict.
        (Some(o), None) => Ok((Some(o.clone()), true)),
        (None, Some(t)) => Ok((Some(t.clone()), true)),

        // Directory/file conflict, symlink conflict, or gitlink conflict:
        // Deterministic fallback: prefer `ours` and flag conflict.
        (Some(o), Some(_t)) => Ok((Some(o.clone()), true)),

        (None, None) => Ok((None, false)),
    }
}

fn is_file_mode(mode: FileMode) -> bool {
    matches!(mode, FileMode::Regular | FileMode::Executable)
}

fn merge_file_mode(
    base: Option<FileMode>,
    ours: FileMode,
    theirs: FileMode,
) -> (FileMode, bool) {
    if ours == theirs {
        return (ours, false);
    }
    if Some(ours) == base {
        return (theirs, false);
    }
    if Some(theirs) == base {
        return (ours, false);
    }
    // Both added with different modes (e.g. 100644 vs 100755): prefer executable deterministically.
    (FileMode::Executable, true)
}

/// Reads raw blob bytes from `odb`.
fn read_blob(odb: &Odb, id: &ObjectId) -> Result<Vec<u8>> {
    let obj = odb
        .read(id)?
        .ok_or_else(|| Error::BadRevision(format!("blob {} not found", id)))?;
    if obj.kind() != ObjectKind::Blob {
        return Err(Error::BadRevision(format!(
            "object {} is {}, expected blob",
            id,
            obj.kind()
        )));
    }
    Ok(obj.into_data())
}

/// Checks if a blob looks binary (contains a NUL byte in the first 8000 bytes, matching Git).
fn is_binary_blob(data: &[u8]) -> bool {
    let check_len = data.len().min(8000);
    data[..check_len].contains(&0)
}

/// 3-way content merge for two blobs against an optional base blob, writing the merged blob
/// to `odb` and returning `(merged_blob_oid, had_conflict)`.
fn merge_blobs_3way(
    odb: &Odb,
    base_id: Option<ObjectId>,
    ours_id: ObjectId,
    theirs_id: ObjectId,
) -> Result<(ObjectId, bool)> {
    if ours_id == theirs_id {
        return Ok((ours_id, false));
    }
    if Some(ours_id) == base_id {
        return Ok((theirs_id, false));
    }
    if Some(theirs_id) == base_id {
        return Ok((ours_id, false));
    }

    let base_bytes = match base_id {
        Some(id) => read_blob(odb, &id)?,
        None => Vec::new(),
    };
    let ours_bytes = read_blob(odb, &ours_id)?;
    let theirs_bytes = read_blob(odb, &theirs_id)?;

    if is_binary_blob(&base_bytes) || is_binary_blob(&ours_bytes) || is_binary_blob(&theirs_bytes) {
        // Binary conflict: deterministic fallback to `ours` with conflict flag.
        return Ok((ours_id, true));
    }

    let (merged, conflict) = merge_lines_3way(&base_bytes, &ours_bytes, &theirs_bytes);
    let out_id = odb.write(ObjectKind::Blob, &merged)?;
    Ok((out_id, conflict))
}

/// Splits byte slice into line slices preserving each line's trailing `\n` (if any).
fn split_lines_keep_eol(data: &[u8]) -> Vec<&[u8]> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut start = 0;
    for (i, &b) in data.iter().enumerate() {
        if b == b'\n' {
            lines.push(&data[start..=i]);
            start = i + 1;
        }
    }
    if start < data.len() {
        lines.push(&data[start..]);
    }
    lines
}

/// Computes an LCS-based matching between `a` and `b` returning pairs `(i, j)` of matched line
/// indices in strictly increasing order.
///
/// Uses prefix/suffix trimming plus a standard DP LCS for moderate sizes and a greedy
/// hash-anchored fallback for very large files so virtual-base synthesis stays bounded in
/// memory and time.
fn lcs_matches<'a>(a: &[&'a [u8]], b: &[&'a [u8]]) -> Vec<(usize, usize)> {
    let mut prefix = 0;
    while prefix < a.len() && prefix < b.len() && a[prefix] == b[prefix] {
        prefix += 1;
    }

    let mut suffix = 0;
    while suffix < (a.len() - prefix)
        && suffix < (b.len() - prefix)
        && a[a.len() - 1 - suffix] == b[b.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let mut matches = Vec::with_capacity(prefix + suffix);
    for i in 0..prefix {
        matches.push((i, i));
    }

    let a_mid = &a[prefix..a.len() - suffix];
    let b_mid = &b[prefix..b.len() - suffix];

    if !a_mid.is_empty() && !b_mid.is_empty() {
        // Bound DP table to ~4M cells (~16 MiB) to stay strictly bounded on huge blobs.
        let cells = a_mid.len().saturating_mul(b_mid.len());
        if cells <= 4_000_000 {
            let m = a_mid.len();
            let n = b_mid.len();
            let stride = n + 1;
            let mut dp = vec![0u32; (m + 1) * stride];
            for i in (0..m).rev() {
                for j in (0..n).rev() {
                    dp[i * stride + j] = if a_mid[i] == b_mid[j] {
                        dp[(i + 1) * stride + (j + 1)] + 1
                    } else {
                        dp[(i + 1) * stride + j].max(dp[i * stride + (j + 1)])
                    };
                }
            }
            let mut i = 0;
            let mut j = 0;
            while i < m && j < n {
                if a_mid[i] == b_mid[j] {
                    matches.push((prefix + i, prefix + j));
                    i += 1;
                    j += 1;
                } else if dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)] {
                    i += 1;
                } else {
                    j += 1;
                }
            }
        } else {
            // Bounded patience-style unique-line anchor matching for very large files.
            let mut a_pos: HashMap<&[u8], Option<usize>> = HashMap::new();
            for (i, &line) in a_mid.iter().enumerate() {
                a_pos
                    .entry(line)
                    .and_modify(|v| *v = None)
                    .or_insert(Some(i));
            }
            let mut b_pos: HashMap<&[u8], Option<usize>> = HashMap::new();
            for (j, &line) in b_mid.iter().enumerate() {
                b_pos
                    .entry(line)
                    .and_modify(|v| *v = None)
                    .or_insert(Some(j));
            }
            let mut pairs: Vec<(usize, usize)> = Vec::new();
            for (i, &line) in a_mid.iter().enumerate() {
                if let (Some(Some(_)), Some(Some(j))) = (a_pos.get(line), b_pos.get(line)) {
                    pairs.push((i, *j));
                }
            }
            // Longest increasing subsequence on `j`.
            let lis = lis_by_second(&pairs);
            for (i, j) in lis {
                matches.push((prefix + i, prefix + j));
            }
        }
    }

    for k in 0..suffix {
        let ai = a.len() - suffix + k;
        let bi = b.len() - suffix + k;
        matches.push((ai, bi));
    }

    matches
}

fn lis_by_second(pairs: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if pairs.is_empty() {
        return Vec::new();
    }
    let mut tails: Vec<usize> = Vec::new();
    let mut prev: Vec<Option<usize>> = vec![None; pairs.len()];
    for idx in 0..pairs.len() {
        let val = pairs[idx].1;
        let pos = tails.partition_point(|&t| pairs[t].1 < val);
        if pos > 0 {
            prev[idx] = Some(tails[pos - 1]);
        }
        if pos == tails.len() {
            tails.push(idx);
        } else {
            tails[pos] = idx;
        }
    }
    let mut res = Vec::with_capacity(tails.len());
    let mut cur = tails.last().copied();
    while let Some(idx) = cur {
        res.push(pairs[idx]);
        cur = prev[idx];
    }
    res.reverse();
    res
}

/// An edit hunk relative to `base`: replaces `base[b_start..b_end]` with `side[s_start..s_end]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DiffHunk {
    b_start: usize,
    b_end: usize,
    s_start: usize,
    s_end: usize,
}

fn diff_hunks<'a>(base: &[&'a [u8]], side: &[&'a [u8]]) -> Vec<DiffHunk> {
    let matches = lcs_matches(base, side);
    let mut hunks = Vec::new();
    let mut bi = 0;
    let mut si = 0;
    for (mb, ms) in matches {
        if bi < mb || si < ms {
            hunks.push(DiffHunk {
                b_start: bi,
                b_end: mb,
                s_start: si,
                s_end: ms,
            });
        }
        bi = mb + 1;
        si = ms + 1;
    }
    if bi < base.len() || si < side.len() {
        hunks.push(DiffHunk {
            b_start: bi,
            b_end: base.len(),
            s_start: si,
            s_end: side.len(),
        });
    }
    hunks
}

/// Standard 3-way line merge with clean non-overlapping hunks and deterministic conflict markers.
fn merge_lines_3way(base_bytes: &[u8], ours_bytes: &[u8], theirs_bytes: &[u8]) -> (Vec<u8>, bool) {
    let base = split_lines_keep_eol(base_bytes);
    let ours = split_lines_keep_eol(ours_bytes);
    let theirs = split_lines_keep_eol(theirs_bytes);

    let o_hunks = diff_hunks(&base, &ours);
    let t_hunks = diff_hunks(&base, &theirs);

    let mut out = Vec::with_capacity(ours_bytes.len().max(theirs_bytes.len()) + 64);
    let mut had_conflict = false;

    let mut oi = 0;
    let mut ti = 0;
    let mut base_pos = 0;

    while oi < o_hunks.len() || ti < t_hunks.len() {
        match (o_hunks.get(oi), t_hunks.get(ti)) {
            (Some(&oh), None) => {
                emit_lines(&mut out, &base[base_pos..oh.b_start]);
                emit_lines(&mut out, &ours[oh.s_start..oh.s_end]);
                base_pos = oh.b_end;
                oi += 1;
            }
            (None, Some(&th)) => {
                emit_lines(&mut out, &base[base_pos..th.b_start]);
                emit_lines(&mut out, &theirs[th.s_start..th.s_end]);
                base_pos = th.b_end;
                ti += 1;
            }
            (Some(&oh), Some(&th)) => {
                // Strictly non-overlapping: `oh` finishes before `th` starts.
                if oh.b_end < th.b_start || (oh.b_end == th.b_start && oh.b_start < th.b_start) {
                    emit_lines(&mut out, &base[base_pos..oh.b_start]);
                    emit_lines(&mut out, &ours[oh.s_start..oh.s_end]);
                    base_pos = oh.b_end;
                    oi += 1;
                } else if th.b_end < oh.b_start
                    || (th.b_end == oh.b_start && th.b_start < oh.b_start)
                {
                    emit_lines(&mut out, &base[base_pos..th.b_start]);
                    emit_lines(&mut out, &theirs[th.s_start..th.s_end]);
                    base_pos = th.b_end;
                    ti += 1;
                } else {
                    // Overlapping (or both inserting at the exact same base offset): coalesce
                    // all transitively overlapping hunks from both sides into a single region.
                    let region_b_start = oh.b_start.min(th.b_start);
                    let mut region_b_end = oh.b_end.max(th.b_end);
                    let mut o_end_idx = oi + 1;
                    let mut t_end_idx = ti + 1;

                    loop {
                        let mut grew = false;
                        while o_end_idx < o_hunks.len()
                            && o_hunks[o_end_idx].b_start <= region_b_end
                        {
                            region_b_end = region_b_end.max(o_hunks[o_end_idx].b_end);
                            o_end_idx += 1;
                            grew = true;
                        }
                        while t_end_idx < t_hunks.len()
                            && t_hunks[t_end_idx].b_start <= region_b_end
                        {
                            region_b_end = region_b_end.max(t_hunks[t_end_idx].b_end);
                            t_end_idx += 1;
                            grew = true;
                        }
                        if !grew {
                            break;
                        }
                    }

                    emit_lines(&mut out, &base[base_pos..region_b_start]);

                    // Reconstruct the exact `ours` and `theirs` text over
                    // `base[region_b_start..region_b_end]`.
                    let ours_region = reconstruct_region(
                        &base,
                        &ours,
                        &o_hunks[oi..o_end_idx],
                        region_b_start,
                        region_b_end,
                    );
                    let theirs_region = reconstruct_region(
                        &base,
                        &theirs,
                        &t_hunks[ti..t_end_idx],
                        region_b_start,
                        region_b_end,
                    );

                    if ours_region == theirs_region {
                        // Coincident identical edit on both sides -> clean merge.
                        out.extend_from_slice(&ours_region);
                    } else {
                        had_conflict = true;
                        out.extend_from_slice(b"<<<<<<< Temporary merge branch 1\n");
                        out.extend_from_slice(&ours_region);
                        if !ours_region.is_empty() && !ours_region.ends_with(b"\n") {
                            out.push(b'\n');
                        }
                        out.extend_from_slice(b"=======\n");
                        out.extend_from_slice(&theirs_region);
                        if !theirs_region.is_empty() && !theirs_region.ends_with(b"\n") {
                            out.push(b'\n');
                        }
                        out.extend_from_slice(b">>>>>>> Temporary merge branch 2\n");
                    }

                    base_pos = region_b_end;
                    oi = o_end_idx;
                    ti = t_end_idx;
                }
            }
            (None, None) => break,
        }
    }

    emit_lines(&mut out, &base[base_pos..]);
    (out, had_conflict)
}

fn emit_lines(out: &mut Vec<u8>, lines: &[&[u8]]) {
    for line in lines {
        out.extend_from_slice(line);
    }
}

fn reconstruct_region(
    base: &[&[u8]],
    side: &[&[u8]],
    hunks: &[DiffHunk],
    b_start: usize,
    b_end: usize,
) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cur = b_start;
    for h in hunks {
        if cur < h.b_start {
            emit_lines(&mut out, &base[cur..h.b_start]);
        }
        emit_lines(&mut out, &side[h.s_start..h.s_end]);
        cur = h.b_end;
    }
    if cur < b_end {
        emit_lines(&mut out, &base[cur..b_end]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{Signature, Tag, Timestamp};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestRepo {
        dir: PathBuf,
        odb: Odb,
    }

    impl TestRepo {
        fn new(label: &str) -> Self {
            let n = TEST_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "rgit_mergebase_test_{}_{}_{}",
                label,
                std::process::id(),
                n
            ));
            let _ = std::fs::remove_dir_all(&dir);
            let objects_dir = dir.join("objects");
            std::fs::create_dir_all(&objects_dir).expect("create objects dir");
            let odb = Odb::open(&objects_dir).expect("open odb");
            TestRepo { dir, odb }
        }

        fn blob(&self, content: &[u8]) -> ObjectId {
            self.odb.write(ObjectKind::Blob, content).expect("write blob")
        }

        fn tree(&self, entries: &[(&str, FileMode, ObjectId)]) -> ObjectId {
            let mut t = Tree::new();
            for &(name, mode, id) in entries {
                t.insert(TreeEntry::new(mode, name.as_bytes().to_vec(), id));
            }
            self.odb
                .write(ObjectKind::Tree, &t.serialize())
                .expect("write tree")
        }

        fn empty_tree(&self) -> ObjectId {
            self.tree(&[])
        }

        fn commit(
            &self,
            tree: ObjectId,
            parents: &[ObjectId],
            time: i64,
            msg: &str,
        ) -> ObjectId {
            let sig = Signature::new("Test", "test@example.com", Timestamp::new(time, 0));
            let c = Commit::new(tree, parents.to_vec(), sig.clone(), sig, Vec::new(), msg);
            self.odb
                .write(ObjectKind::Commit, &c.serialize())
                .expect("write commit")
        }

        fn tag_commit(&self, target: ObjectId, name: &str, time: i64) -> ObjectId {
            let sig = Signature::new("Tagger", "tag@example.com", Timestamp::new(time, 0));
            let t = Tag::new(
                target,
                ObjectKind::Commit,
                name.to_string(),
                Some(sig),
                format!("tag {}\n", name),
            );
            self.odb
                .write(ObjectKind::Tag, &t.serialize())
                .expect("write tag")
        }
    }

    impl Drop for TestRepo {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn linear_simple_fork_same_and_unrelated() {
        let repo = TestRepo::new("basic");
        let empty = repo.empty_tree();

        // Linear chain: c1 -> c2 -> c3
        let c1 = repo.commit(empty, &[], 1000, "c1\n");
        let c2 = repo.commit(empty, &[c1], 1010, "c2\n");
        let c3 = repo.commit(empty, &[c2], 1020, "c3\n");

        // Same commit
        assert_eq!(merge_base(&repo.odb, &c2, &c2).unwrap(), Some(c2));
        assert_eq!(merge_base_all(&repo.odb, &c2, &c2).unwrap(), vec![c2]);

        // Linear ancestry
        assert_eq!(merge_base(&repo.odb, &c1, &c3).unwrap(), Some(c1));
        assert_eq!(merge_base(&repo.odb, &c3, &c1).unwrap(), Some(c1));
        assert_eq!(merge_base_all(&repo.odb, &c3, &c2).unwrap(), vec![c2]);

        // Annotated tag peeling works seamlessly
        let t3 = repo.tag_commit(c3, "v3", 1025);
        assert_eq!(merge_base(&repo.odb, &t3, &c2).unwrap(), Some(c2));

        // Simple fork from c2: a1, b1
        let a1 = repo.commit(empty, &[c2], 1030, "a1\n");
        let a2 = repo.commit(empty, &[a1], 1040, "a2\n");
        let b1 = repo.commit(empty, &[c2], 1035, "b1\n");
        assert_eq!(merge_base(&repo.odb, &a2, &b1).unwrap(), Some(c2));
        assert_eq!(merge_base_all(&repo.odb, &a2, &b1).unwrap(), vec![c2]);

        // Multiple merges: merge b1 into a2 -> m1, then advance both
        let m1 = repo.commit(empty, &[a2, b1], 1050, "m1\n");
        let a3 = repo.commit(empty, &[m1], 1060, "a3\n");
        let b2 = repo.commit(empty, &[b1], 1055, "b2\n");
        assert_eq!(merge_base(&repo.odb, &a3, &b2).unwrap(), Some(b1));
        assert_eq!(merge_base_all(&repo.odb, &a3, &b2).unwrap(), vec![b1]);

        // Unrelated history
        let u1 = repo.commit(empty, &[], 2000, "u1\n");
        let u2 = repo.commit(empty, &[u1], 2010, "u2\n");
        assert_eq!(merge_base(&repo.odb, &a3, &u2).unwrap(), None);
        assert!(merge_base_all(&repo.odb, &a3, &u2).unwrap().is_empty());
    }

    #[test]
    fn classic_criss_cross_and_virtual_base() {
        let repo = TestRepo::new("crisscross");

        // Base tree: a.txt, b.txt, shared.txt
        let a_base = repo.blob(b"line1\nline2\nline3\n");
        let b_base = repo.blob(b"alpha\nbeta\n");
        let s_base = repo.blob(b"shared-0\n");
        let t_root = repo.tree(&[
            ("a.txt", FileMode::Regular, a_base),
            ("b.txt", FileMode::Regular, b_base),
            ("shared.txt", FileMode::Regular, s_base),
        ]);
        let r0 = repo.commit(t_root, &[], 1000, "root\n");
        let r1 = repo.commit(t_root, &[r0], 1010, "r1\n");

        // B1 modifies a.txt (top) and b.txt
        let a_b1 = repo.blob(b"LINE1-B1\nline2\nline3\n");
        let b_b1 = repo.blob(b"alpha-B1\nbeta\n");
        let s_b1 = repo.blob(b"shared-B1\n");
        let t_b1 = repo.tree(&[
            ("a.txt", FileMode::Regular, a_b1),
            ("b.txt", FileMode::Regular, b_b1),
            ("shared.txt", FileMode::Regular, s_b1),
        ]);
        let b1 = repo.commit(t_b1, &[r1], 1020, "B1\n");

        // B2 modifies a.txt (bottom) and adds c.txt, and modifies shared.txt differently
        let a_b2 = repo.blob(b"line1\nline2\nLINE3-B2\n");
        let c_b2 = repo.blob(b"new-in-B2\n");
        let s_b2 = repo.blob(b"shared-B2\n");
        let t_b2 = repo.tree(&[
            ("a.txt", FileMode::Regular, a_b2),
            ("b.txt", FileMode::Regular, b_base),
            ("c.txt", FileMode::Regular, c_b2),
            ("shared.txt", FileMode::Regular, s_b2),
        ]);
        let b2 = repo.commit(t_b2, &[r1], 1030, "B2\n");

        // Criss-cross merges: C1 merges (B1, B2) and C2 merges (B2, B1)
        let c1 = repo.commit(t_b1, &[b1, b2], 1040, "C1\n");
        let c2 = repo.commit(t_b2, &[b2, b1], 1050, "C2\n");

        // merge_base_all(C1, C2) must return [B2, B1] (newest commit date first) and exclude r1/r0!
        let bases = merge_base_all(&repo.odb, &c1, &c2).unwrap();
        assert_eq!(bases, vec![b2, b1]);
        assert_eq!(merge_base(&repo.odb, &c1, &c2).unwrap(), Some(b2));

        // Virtual merge base synthesis combines B2 and B1 against their common ancestor r1
        let vmb = virtual_merge_base_tree(&repo.odb, &c1, &c2).unwrap();
        assert!(vmb.is_virtual);
        assert_eq!(vmb.bases, vec![b2, b1]);
        assert!(vmb.had_conflicts); // shared.txt conflicted between B2 and B1

        let vtree = Tree::parse(repo.odb.read(&vmb.tree).unwrap().unwrap().data()).unwrap();
        // a.txt cleanly merged both non-overlapping edits!
        let a_entry = vtree.get(b"a.txt").expect("a.txt present");
        let a_data = repo.odb.read(a_entry.id()).unwrap().unwrap().into_data();
        assert_eq!(a_data, b"LINE1-B1\nline2\nLINE3-B2\n");

        // b.txt took B1's change cleanly (B2 left it at r1)
        let b_entry = vtree.get(b"b.txt").expect("b.txt present");
        assert_eq!(*b_entry.id(), b_b1);

        // c.txt added by B2 is present
        let c_entry = vtree.get(b"c.txt").expect("c.txt present");
        assert_eq!(*c_entry.id(), c_b2);

        // shared.txt has deterministic conflict markers with B2 (ours) and B1 (theirs)
        let s_entry = vtree.get(b"shared.txt").expect("shared.txt present");
        let s_data = repo.odb.read(s_entry.id()).unwrap().unwrap().into_data();
        let s_text = String::from_utf8(s_data).unwrap();
        assert!(s_text.contains("<<<<<<<"));
        assert!(s_text.contains("shared-B2\n"));
        assert!(s_text.contains("shared-B1\n"));
        assert!(s_text.contains(">>>>>>>"));
    }

    #[test]
    fn nested_multi_level_criss_cross() {
        let repo = TestRepo::new("nested_cc");
        let f_root = repo.blob(b"0\n1\n2\n3\n4\n");
        let t_root = repo.tree(&[("f.txt", FileMode::Regular, f_root)]);
        let root = repo.commit(t_root, &[], 1000, "root\n");

        // Level 1 criss-cross: A1, B1 atop root
        let f_a1 = repo.blob(b"0-A1\n1\n2\n3\n4\n");
        let f_b1 = repo.blob(b"0\n1\n2\n3\n4-B1\n");
        let t_a1 = repo.tree(&[("f.txt", FileMode::Regular, f_a1)]);
        let t_b1 = repo.tree(&[("f.txt", FileMode::Regular, f_b1)]);
        let a1 = repo.commit(t_a1, &[root], 1010, "A1\n");
        let b1 = repo.commit(t_b1, &[root], 1020, "B1\n");

        // Level 2 criss-cross: A2 merges (A1, B1) and edits line 1; B2 merges (B1, A1) and edits line 3
        let f_a2 = repo.blob(b"0-A1\n1-A2\n2\n3\n4-B1\n");
        let f_b2 = repo.blob(b"0-A1\n1\n2\n3-B2\n4-B1\n");
        let t_a2 = repo.tree(&[("f.txt", FileMode::Regular, f_a2)]);
        let t_b2 = repo.tree(&[("f.txt", FileMode::Regular, f_b2)]);
        let a2 = repo.commit(t_a2, &[a1, b1], 1030, "A2\n");
        let b2 = repo.commit(t_b2, &[b1, a1], 1040, "B2\n");

        // Level 3 tips: A3 merges (A2, B2) and B3 merges (B2, A2)
        let a3 = repo.commit(t_a2, &[a2, b2], 1050, "A3\n");
        let b3 = repo.commit(t_b2, &[b2, a2], 1060, "B3\n");

        // Merge bases of (A3, B3) are exactly [B2, A2] (NOT A1, B1, or root)
        let bases = merge_base_all(&repo.odb, &a3, &b3).unwrap();
        assert_eq!(bases, vec![b2, a2]);

        // Virtual merge base recursively synthesizes base of (B2, A2) which itself has
        // criss-cross bases [B1, A1], and merges f.txt cleanly with zero conflicts!
        let vmb = virtual_merge_base_tree(&repo.odb, &a3, &b3).unwrap();
        assert!(vmb.is_virtual);
        assert!(!vmb.had_conflicts);

        let vtree = Tree::parse(repo.odb.read(&vmb.tree).unwrap().unwrap().data()).unwrap();
        let f_entry = vtree.get(b"f.txt").expect("f.txt present");
        let f_data = repo.odb.read(f_entry.id()).unwrap().unwrap().into_data();
        assert_eq!(f_data, b"0-A1\n1-A2\n2\n3-B2\n4-B1\n");
    }

    #[test]
    fn octopus_merge_base_cases() {
        let repo = TestRepo::new("octopus");
        let empty = repo.empty_tree();

        // Empty and single tip edge cases
        assert!(merge_base_octopus(&repo.odb, &[]).unwrap().is_empty());

        let r0 = repo.commit(empty, &[], 1000, "r0\n");
        assert_eq!(merge_base_octopus(&repo.odb, &[r0]).unwrap(), vec![r0]);

        // Tree of branches:
        //      r0
        //     /  \
        //    c1   d1
        //   /  \    \
        //  a1  b1    d2
        let c1 = repo.commit(empty, &[r0], 1010, "c1\n");
        let a1 = repo.commit(empty, &[c1], 1020, "a1\n");
        let b1 = repo.commit(empty, &[c1], 1030, "b1\n");
        let d1 = repo.commit(empty, &[r0], 1015, "d1\n");
        let d2 = repo.commit(empty, &[d1], 1040, "d2\n");

        // Octopus across (a1, b1, d2) -> r0
        assert_eq!(
            merge_base_octopus(&repo.odb, &[a1, b1, d2]).unwrap(),
            vec![r0]
        );
        // Octopus across (a1, b1, c1) -> c1
        assert_eq!(
            merge_base_octopus(&repo.odb, &[a1, b1, c1]).unwrap(),
            vec![c1]
        );

        // Including an unrelated branch yields empty
        let u0 = repo.commit(empty, &[], 2000, "u0\n");
        assert!(merge_base_octopus(&repo.odb, &[a1, b1, u0]).unwrap().is_empty());
    }

    #[test]
    fn is_ancestor_independent_and_fork_point() {
        let repo = TestRepo::new("helpers");
        let empty = repo.empty_tree();

        // Main history: m1 -> m2 -> m3 -> m4
        let m1 = repo.commit(empty, &[], 1000, "m1\n");
        let m2 = repo.commit(empty, &[m1], 1010, "m2\n");
        let m3 = repo.commit(empty, &[m2], 1020, "m3\n");
        let m4 = repo.commit(empty, &[m3], 1030, "m4\n");

        // Topic forked from m2, then upstream rebased/rewound to m2' -> m3'
        let f1 = repo.commit(empty, &[m2], 1025, "f1\n");
        let f2 = repo.commit(empty, &[f1], 1035, "f2\n");
        let m2_rewritten = repo.commit(empty, &[m1], 1040, "m2'\n");
        let m3_rewritten = repo.commit(empty, &[m2_rewritten], 1050, "m3'\n");

        // is_ancestor checks
        assert!(is_ancestor(&repo.odb, &m1, &m4).unwrap());
        assert!(is_ancestor(&repo.odb, &m2, &f2).unwrap());
        assert!(is_ancestor(&repo.odb, &f2, &f2).unwrap());
        assert!(!is_ancestor(&repo.odb, &m3, &f2).unwrap());
        assert!(!is_ancestor(&repo.odb, &f1, &m4).unwrap());

        // independent checks: among [m1, m2, m4, f1, f2, m3_rewritten], maximal tips are
        // [m3_rewritten, f2, m4] (newest commit date first)
        let indep = independent(&repo.odb, &[m1, m2, m4, f1, f2, m3_rewritten, f2]).unwrap();
        assert_eq!(indep, vec![m3_rewritten, f2, m4]);

        // merge_bases_many: between f2 and [m3_rewritten, m4] -> m2 (m1 is redundant!)
        let mb_many = merge_bases_many(&repo.odb, &f2, &[m3_rewritten, m4]).unwrap();
        assert_eq!(mb_many, vec![m2]);

        // fork_point: upstream reflog recorded [m3_rewritten, m2_rewritten, m3, m2, m1].
        // Although current upstream tip is m3_rewritten (whose merge base with f2 is m1),
        // the fork-point using the reflog MUST identify m2!
        let reflog = vec![m3_rewritten, m2_rewritten, m3, m2, m1];
        assert_eq!(fork_point(&repo.odb, &reflog, &f2).unwrap(), Some(m2));

        // If m2 was NOT in the reflog (e.g. only [m3_rewritten, m2_rewritten, m1]),
        // merge_bases_many(f2, reflog) = [m1] which IS in reflog -> Some(m1).
        assert_eq!(
            fork_point(&repo.odb, &[m3_rewritten, m2_rewritten, m1], &f2).unwrap(),
            Some(m1)
        );

        // If reflog only contains [m4, m3] (m2 is NOT in reflog!), merge_bases_many yields
        // [m2] which is NOT a member of reflog -> None (matches upstream git merge-base --fork-point).
        assert_eq!(fork_point(&repo.odb, &[m4, m3], &f2).unwrap(), None);

        // Empty reflog -> None
        assert_eq!(fork_point(&repo.odb, &[], &f2).unwrap(), None);
    }

    #[test]
    fn clock_skew_does_not_corrupt_merge_base_or_redundant() {
        let repo = TestRepo::new("skew");
        let empty = repo.empty_tree();

        // Deliberately inverted timestamps: parent newer than child!
        let r0 = repo.commit(empty, &[], 5000, "r0\n");
        let b1 = repo.commit(empty, &[r0], 2000, "b1\n");
        let b2 = repo.commit(empty, &[b1], 4000, "b2\n"); // descendant of b1, newer
        let c1 = repo.commit(empty, &[b2], 1000, "c1\n"); // child older than parent!
        let c2 = repo.commit(empty, &[b2, b1], 1500, "c2\n"); // merges both b2 and b1

        // Only b2 is the best common ancestor; b1 is redundant even under timestamp skew.
        assert_eq!(merge_base_all(&repo.odb, &c1, &c2).unwrap(), vec![b2]);
        assert!(is_ancestor(&repo.odb, &b1, &c1).unwrap());
        assert_eq!(independent(&repo.odb, &[r0, b1, b2, c1]).unwrap(), vec![c1]);
    }

    #[test]
    fn lazy_merge_base_stops_after_lca_on_deep_history() {
        let repo = TestRepo::new("lazy_deep");
        let empty = repo.empty_tree();

        // Build a 500-commit linear trunk
        let mut tip = repo.commit(empty, &[], 10_000, "c0\n");
        for i in 1..500 {
            tip = repo.commit(empty, &[tip], 10_000 + i * 10, &format!("c{}\n", i));
        }
        let lca = tip;

        // Fork two short branches (3 commits each) atop `lca`
        let mut a = lca;
        for i in 0..3 {
            a = repo.commit(empty, &[a], 20_000 + i * 10, &format!("a{}\n", i));
        }
        let mut b = lca;
        for i in 0..3 {
            b = repo.commit(empty, &[b], 20_005 + i * 10, &format!("b{}\n", i));
        }

        // Verify exact LCA AND verify CommitCache loaded far fewer than 500 commits!
        let mut cache = CommitCache::new(&repo.odb);
        let bases = merge_bases_many_cached(&mut cache, &a, &[b]).unwrap();
        assert_eq!(bases, vec![lca]);
        assert!(
            cache.loaded_count() < 25,
            "merge_base walked too deep into 500-commit trunk: loaded {} commits",
            cache.loaded_count()
        );

        // Also verify `is_ancestor` is similarly lazy on recent commits
        let mut cache2 = CommitCache::new(&repo.odb);
        assert!(is_ancestor_cached(&mut cache2, &lca, &a).unwrap());
        assert!(
            cache2.loaded_count() < 15,
            "is_ancestor walked too deep: loaded {} commits",
            cache2.loaded_count()
        );
    }

    #[test]
    fn t6010_unsynchronized_clocks_and_complex_octopus() {
        let repo = TestRepo::new("t6010");
        let empty = repo.empty_tree();
        let base_t = 1_130_000_000i64;

        // Upstream t6010: unsynchronized clocks
        //   PL  PR        +4  +4
        //  /  \/  \      /  \/  \
        // L2  C2  R2    +3  -1  +3
        // |   |   |     |   |   |
        // L1  C1  R1    +2  -2  +2
        // |   |   |     |   |   |
        // L0  C0  R0    +1  -3  +1
        //   \ |  /        \ |  /
        //     S             0
        let s = repo.commit(empty, &[], base_t, "S\n");
        let c0 = repo.commit(empty, &[s], base_t - 3, "C0\n");
        let c1 = repo.commit(empty, &[c0], base_t - 2, "C1\n");
        let c2 = repo.commit(empty, &[c1], base_t - 1, "C2\n");
        let l0 = repo.commit(empty, &[s], base_t + 1, "L0\n");
        let l1 = repo.commit(empty, &[l0], base_t + 2, "L1\n");
        let l2 = repo.commit(empty, &[l1], base_t + 3, "L2\n");
        let r0 = repo.commit(empty, &[s], base_t + 1, "R0\n");
        let r1 = repo.commit(empty, &[r0], base_t + 2, "R1\n");
        let r2 = repo.commit(empty, &[r1], base_t + 3, "R2\n");
        let pl = repo.commit(empty, &[l2, c2], base_t + 4, "PL\n");
        let pr = repo.commit(empty, &[c2, r2], base_t + 4, "PR\n");

        assert_eq!(merge_base(&repo.odb, &pl, &pr).unwrap(), Some(c2));
        assert_eq!(merge_base_all(&repo.odb, &pl, &pr).unwrap(), vec![c2]);

        // Upstream t6010: --independent with unsynchronized clocks
        let ib = repo.commit(empty, &[], base_t, "IB\n");
        let mut cur = ib;
        for off in -10..=-2 {
            cur = repo.commit(empty, &[cur], base_t + off, &format!("I{}\n", off));
        }
        let ih = cur;
        assert_eq!(independent(&repo.odb, &[ib, ih]).unwrap(), vec![ih]);

        // Upstream t6010: complex octopus DAG (JAA, JDD, JE -> JC)
        let j = repo.commit(empty, &[], base_t + 100, "J\n");
        let jb = repo.commit(empty, &[j], base_t + 110, "JB\n");
        let jc = repo.commit(empty, &[j], base_t + 120, "JC\n");
        let jt1 = repo.commit(empty, &[j], base_t + 130, "JTEMP1\n");
        let ja = repo.commit(empty, &[jt1, jb], base_t + 140, "JA\n");
        let jaa = repo.commit(empty, &[ja, jc], base_t + 150, "JAA\n");
        let jt2 = repo.commit(empty, &[j], base_t + 160, "JTEMP2\n");
        let jd = repo.commit(empty, &[jt2, jb], base_t + 170, "JD\n");
        let jdd = repo.commit(empty, &[jd, jc], base_t + 180, "JDD\n");
        let jt3 = repo.commit(empty, &[j], base_t + 190, "JTEMP3\n");
        let je = repo.commit(empty, &[jt3, jc], base_t + 200, "JE\n");

        assert_eq!(
            merge_base_octopus(&repo.odb, &[jaa, jdd, je]).unwrap(),
            vec![jc]
        );
    }

    #[test]
    fn virtual_base_handles_subtrees_modes_binary_and_df_conflicts() {
        let repo = TestRepo::new("vmb_edges");

        let b_base = repo.blob(b"base\n");
        let b_dir_a = repo.blob(b"sub-a\n");
        let b_dir_b = repo.blob(b"sub-b\n");
        let b_bin1 = repo.blob(b"\x00bin1");
        let b_bin2 = repo.blob(b"\x00bin2");

        let sub_base = repo.tree(&[("keep.txt", FileMode::Regular, b_base)]);
        let t_root = repo.tree(&[
            ("dir", FileMode::Tree, sub_base),
            ("exec.sh", FileMode::Regular, b_base),
            ("bin.dat", FileMode::Regular, b_base),
            ("df", FileMode::Regular, b_base),
        ]);
        let r0 = repo.commit(t_root, &[], 1000, "r0\n");

        // B1 (older): adds dir/a.txt, chmod +x exec.sh, replaces bin.dat with bin1, replaces df with dir
        let sub_b1 = repo.tree(&[
            ("a.txt", FileMode::Regular, b_dir_a),
            ("keep.txt", FileMode::Regular, b_base),
        ]);
        let df_sub = repo.tree(&[("child.txt", FileMode::Regular, b_dir_a)]);
        let t_b1 = repo.tree(&[
            ("dir", FileMode::Tree, sub_b1),
            ("exec.sh", FileMode::Executable, b_base),
            ("bin.dat", FileMode::Regular, b_bin1),
            ("df", FileMode::Tree, df_sub),
        ]);
        let b1 = repo.commit(t_b1, &[r0], 1010, "B1\n");

        // B2 (newer): adds dir/b.txt, keeps exec.sh 100644, replaces bin.dat with bin2, edits df file
        let sub_b2 = repo.tree(&[
            ("b.txt", FileMode::Regular, b_dir_b),
            ("keep.txt", FileMode::Regular, b_base),
        ]);
        let t_b2 = repo.tree(&[
            ("dir", FileMode::Tree, sub_b2),
            ("exec.sh", FileMode::Regular, b_base),
            ("bin.dat", FileMode::Regular, b_bin2),
            ("df", FileMode::Regular, b_dir_b),
        ]);
        let b2 = repo.commit(t_b2, &[r0], 1020, "B2\n");

        let c1 = repo.commit(t_b1, &[b1, b2], 1030, "C1\n");
        let c2 = repo.commit(t_b2, &[b2, b1], 1040, "C2\n");

        let vmb = virtual_merge_base_tree(&repo.odb, &c1, &c2).unwrap();
        assert!(vmb.is_virtual);
        assert!(vmb.had_conflicts); // bin.dat and df conflicted

        let vtree = Tree::parse(repo.odb.read(&vmb.tree).unwrap().unwrap().data()).unwrap();

        // Subtree `dir` cleanly merged both dir/a.txt and dir/b.txt alongside keep.txt
        let dir_entry = vtree.get(b"dir").expect("dir present");
        assert!(dir_entry.mode().is_tree());
        let dir_tree = Tree::parse(repo.odb.read(dir_entry.id()).unwrap().unwrap().data()).unwrap();
        assert_eq!(*dir_tree.get(b"a.txt").unwrap().id(), b_dir_a);
        assert_eq!(*dir_tree.get(b"b.txt").unwrap().id(), b_dir_b);
        assert_eq!(*dir_tree.get(b"keep.txt").unwrap().id(), b_base);

        // exec.sh cleanly picked up Executable mode from B1
        assert_eq!(vtree.get(b"exec.sh").unwrap().mode(), FileMode::Executable);

        // bin.dat deterministically picked B2 (first/newest base = ours)
        assert_eq!(*vtree.get(b"bin.dat").unwrap().id(), b_bin2);

        // df deterministically picked B2 (ours)
        assert_eq!(*vtree.get(b"df").unwrap().id(), b_dir_b);

        // Unrelated histories yield empty tree with is_virtual = false
        let u0 = repo.commit(t_root, &[], 5000, "u0\n");
        let vmb_unrel = virtual_merge_base_tree(&repo.odb, &c1, &u0).unwrap();
        assert!(!vmb_unrel.is_virtual);
        assert!(vmb_unrel.bases.is_empty());
        let empty_parsed = Tree::parse(repo.odb.read(&vmb_unrel.tree).unwrap().unwrap().data()).unwrap();
        assert!(empty_parsed.is_empty());
    }
}
