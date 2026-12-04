//! Lazy commit-graph walking.
//!
//! Hidden invariants:
//! - Commits are loaded lazily from [`Odb`] on demand through a bounded priority queue and
//!   an on-demand metadata cache (`HashMap<ObjectId, CommitMeta>`). Yielding `N` commits from
//!   a long linear history reads only `O(N)` commits from `Odb` and never materializes the
//!   full history.
//! - Negative tips (`hide`) propagate `UNINTERESTING` lazily with Git's `SLOP` guard so
//!   skewed/out-of-order commit timestamps do not prematurely halt exclusion.
//! - Pathspec history simplification implements Git's `TREESAME` rule using
//!   [`Pathspec::matches_prefix`] subtree pruning with zero worktree I/O.

use crate::error::{Error, Result};
use crate::revparse::{peel, RevSpec};
use rgit_object::{Commit, ObjectId, ObjectKind, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::Pathspec;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// Number of consecutive `UNINTERESTING`-only priority-queue pops allowed before concluding
/// that no remaining interesting commit can be reached (matches Git's `SLOP` = 5).
const UNINTERESTING_SLOP: usize = 5;

/// Output ordering for a revision walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// Committer date, newest first (default).
    CommitDate,
    /// Author date, newest first.
    AuthorDate,
    /// Topological order (children before parents).
    Topo,
    /// Reverse of the selected order.
    Reverse,
}

/// Cached minimal commit metadata loaded on demand from `Odb`.
#[derive(Clone, Debug)]
struct CommitMeta {
    tree: ObjectId,
    parents: Vec<ObjectId>,
    commit_time: i64,
    author_time: i64,
}

/// Flags tracked per visited commit during walking.
#[derive(Clone, Copy, Debug, Default)]
struct CommitFlags {
    /// Queued into the priority queue at least once.
    seen: bool,
    /// Reached from a negative (`hide`) tip or common ancestor of symmetric range.
    uninteresting: bool,
    /// Parents have already been expanded for the positive walk.
    parents_added: bool,
    /// Parents have already been expanded for `UNINTERESTING` propagation.
    uninteresting_expanded: bool,
    /// Already yielded to the caller.
    yielded: bool,
    /// Recorded as a boundary commit.
    boundary: bool,
    /// Appeared as a parent of a yielded interesting commit (for lazy boundary discovery).
    parent_of_yielded: bool,
    /// Reached through a clock-skewed edge (`parent.timestamp > child.timestamp`).
    skewed: bool,
    /// Simplified parent list (when pathspec simplification is active).
    simplified: bool,
}

/// Priority-queue entry ordered by timestamp descending, with deterministic insertion-order
/// tie-breaking (earlier insertion popped first for equal timestamps).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct QueueEntry {
    timestamp: i64,
    seq: u64,
    id: ObjectId,
}

impl Ord for QueueEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.timestamp
            .cmp(&other.timestamp)
            .then_with(|| other.seq.cmp(&self.seq))
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for QueueEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// A bounded, lazy commit walker.
///
/// Commits are pulled from the object database on demand through a priority queue; the walker
/// never materializes the full history and never reads more pack data than the commits it
/// actually yields (plus their parent headers).
#[derive(Debug)]
pub struct RevWalk<'a> {
    odb: &'a Odb,
    order: Order,
    /// Underlying sort order when `order == Order::Reverse` or `reverse` is enabled.
    base_order: Order,
    reverse: bool,
    max_count: Option<usize>,
    first_parent: bool,
    pathspec: Option<Pathspec>,
    track_boundary: bool,
    symmetric: bool,
    include: Vec<ObjectId>,
    exclude: Vec<ObjectId>,

    // Lazy traversal state (populated on first `next()` call).
    initialized: bool,
    exhausted: bool,
    yielded_count: usize,
    seq_counter: u64,
    cache: HashMap<ObjectId, CommitMeta>,
    flags: HashMap<ObjectId, CommitFlags>,
    simplified_parents: HashMap<ObjectId, Vec<ObjectId>>,
    treesame_cache: HashMap<ObjectId, bool>,
    heap: BinaryHeap<QueueEntry>,
    /// Precomputed buffer for `Order::Topo`, `Order::AuthorDate`, or `Order::Reverse`
    /// (which inherently require topological/full-subgraph ordering before emitting).
    buffered: Vec<ObjectId>,
    buffered_pos: usize,
    boundaries: Vec<ObjectId>,
    /// Number of commits actually inflated from `Odb` during this walk.
    commits_loaded: usize,
}

impl<'a> RevWalk<'a> {
    /// Creates a walker over `odb`.
    pub fn new(odb: &'a Odb) -> Self {
        RevWalk {
            odb,
            order: Order::CommitDate,
            base_order: Order::CommitDate,
            reverse: false,
            max_count: None,
            first_parent: false,
            pathspec: None,
            track_boundary: false,
            symmetric: false,
            include: Vec::new(),
            exclude: Vec::new(),
            initialized: false,
            exhausted: false,
            yielded_count: 0,
            seq_counter: 0,
            cache: HashMap::new(),
            flags: HashMap::new(),
            simplified_parents: HashMap::new(),
            treesame_cache: HashMap::new(),
            heap: BinaryHeap::new(),
            buffered: Vec::new(),
            buffered_pos: 0,
            boundaries: Vec::new(),
            commits_loaded: 0,
        }
    }

    /// Object database the walker reads from.
    pub fn odb(&self) -> &Odb {
        self.odb
    }

    /// Adds a positive tip.
    pub fn push(&mut self, id: ObjectId) -> &mut Self {
        self.invalidate_walk_state();
        self.include.push(id);
        self
    }

    /// Adds a negative tip (boundary).
    pub fn hide(&mut self, id: ObjectId) -> &mut Self {
        self.invalidate_walk_state();
        self.exclude.push(id);
        self
    }

    /// Applies all tips and range settings from a parsed [`RevSpec`].
    pub fn push_spec(&mut self, spec: &RevSpec) -> &mut Self {
        self.invalidate_walk_state();
        for &id in &spec.include {
            self.include.push(id);
        }
        for &id in &spec.exclude {
            self.exclude.push(id);
        }
        if spec.symmetric {
            self.symmetric = true;
        }
        self
    }

    /// Selects the output order.
    pub fn set_order(&mut self, order: Order) -> &mut Self {
        self.invalidate_walk_state();
        self.order = order;
        match order {
            Order::Reverse => {
                self.reverse = true;
            }
            other => {
                self.base_order = other;
                self.reverse = false;
            }
        }
        self
    }

    /// Current order.
    pub fn order(&self) -> Order {
        self.order
    }

    /// Enables or disables reversing output on top of the selected sort order
    /// (e.g. `Topo` + `reverse` for `--topo-order --reverse`).
    pub fn set_reverse(&mut self, reverse: bool) -> &mut Self {
        self.invalidate_walk_state();
        self.reverse = reverse;
        self
    }

    /// Limits the number of yielded commits (`-n`).
    pub fn set_max_count(&mut self, max: Option<usize>) -> &mut Self {
        if self.uses_buffered_mode() {
            self.invalidate_walk_state();
        }
        self.max_count = max;
        self
    }

    /// Follow only first parents (`--first-parent`).
    pub fn set_first_parent(&mut self, on: bool) -> &mut Self {
        self.invalidate_walk_state();
        self.first_parent = on;
        self
    }

    /// Restricts and simplifies history by pathspec (`-- <path>`).
    pub fn set_pathspec(&mut self, pathspec: Option<Pathspec>) -> &mut Self {
        self.invalidate_walk_state();
        self.pathspec = pathspec;
        self
    }

    /// Enables or disables boundary commit tracking (`--boundary`).
    pub fn set_boundary(&mut self, on: bool) -> &mut Self {
        self.invalidate_walk_state();
        self.track_boundary = on;
        self
    }

    /// Enables symmetric difference mode (`A...B`), automatically excluding commits reachable
    /// from all positive tips.
    pub fn set_symmetric(&mut self, on: bool) -> &mut Self {
        self.invalidate_walk_state();
        self.symmetric = on;
        self
    }

    /// Returns the boundary commits observed during the walk (parents of yielded commits that
    /// were excluded as `UNINTERESTING`), deduplicated in discovery order.
    pub fn boundary_commits(&self) -> &[ObjectId] {
        &self.boundaries
    }

    /// Returns how many commit objects have been loaded from `Odb` so far.
    pub fn commits_loaded(&self) -> usize {
        self.commits_loaded
    }

    /// Resets all tips and options to the initial state.
    pub fn reset(&mut self) {
        self.include.clear();
        self.exclude.clear();
        self.max_count = None;
        self.first_parent = false;
        self.pathspec = None;
        self.order = Order::CommitDate;
        self.base_order = Order::CommitDate;
        self.reverse = false;
        self.track_boundary = false;
        self.symmetric = false;
        self.invalidate_walk_state();
    }

    fn invalidate_walk_state(&mut self) {
        self.initialized = false;
        self.exhausted = false;
        self.yielded_count = 0;
        self.seq_counter = 0;
        self.cache.clear();
        self.flags.clear();
        self.simplified_parents.clear();
        self.treesame_cache.clear();
        self.heap.clear();
        self.buffered.clear();
        self.buffered_pos = 0;
        self.boundaries.clear();
        self.commits_loaded = 0;
    }

    /// Collects every commit reachable from the tips, honouring boundaries.
    ///
    /// Streams via [`RevWalk::next`] internally; this is a convenience for callers that
    /// genuinely need the whole set (e.g. `rev-list --count`).
    pub fn collect_all(&mut self) -> Result<Vec<ObjectId>> {
        let mut out = Vec::new();
        while let Some(id) = self.next()? {
            out.push(id);
        }
        Ok(out)
    }

    /// Yields the next commit, or `None` when the walk is exhausted.
    pub fn next(&mut self) -> Result<Option<ObjectId>> {
        if self.exhausted {
            return Ok(None);
        }
        if let Some(max) = self.max_count {
            if self.yielded_count >= max {
                self.exhausted = true;
                return Ok(None);
            }
        }

        if !self.initialized {
            self.initialize()?;
        }

        if self.uses_buffered_mode() {
            if self.buffered_pos < self.buffered.len() {
                let id = self.buffered[self.buffered_pos];
                self.buffered_pos += 1;
                self.yielded_count += 1;
                return Ok(Some(id));
            }
            self.exhausted = true;
            return Ok(None);
        }

        self.next_lazy()
    }

    fn uses_buffered_mode(&self) -> bool {
        self.base_order == Order::Topo
            || self.base_order == Order::AuthorDate
            || self.reverse
            || self.order == Order::Reverse
    }

    fn initialize(&mut self) -> Result<()> {
        self.initialized = true;
        if self.include.is_empty() {
            self.exhausted = true;
            return Ok(());
        }

        // Peel tips (annotated tags -> commit; skip non-commit objects like blobs/trees if pushed).
        let mut pos_tips: Vec<ObjectId> = Vec::with_capacity(self.include.len());
        for &raw in &self.include {
            if let Some(cid) = peel(self.odb, &raw, ObjectKind::Commit)? {
                pos_tips.push(cid);
            }
        }
        let mut neg_tips: Vec<ObjectId> = Vec::with_capacity(self.exclude.len());
        for &raw in &self.exclude {
            if let Some(cid) = peel(self.odb, &raw, ObjectKind::Commit)? {
                neg_tips.push(cid);
            }
        }

        if pos_tips.is_empty() {
            self.exhausted = true;
            return Ok(());
        }

        // Handle symmetric difference `A...B`: hide commits reachable from BOTH sides (their
        // merge bases / common ancestors).
        if self.symmetric && pos_tips.len() >= 2 {
            let common = self.find_symmetric_exclusions(&pos_tips)?;
            neg_tips.extend(common);
        }

        // Seed negative tips first so that any tip appearing in both include and exclude is
        // immediately marked UNINTERESTING.
        for &neg in &neg_tips {
            self.load_commit(neg)?;
            let ts = self.commit_timestamp(&neg);
            let entry = self.flags.entry(neg).or_default();
            entry.uninteresting = true;
            if !entry.seen {
                entry.seen = true;
                let seq = self.next_seq();
                self.heap.push(QueueEntry {
                    timestamp: ts,
                    seq,
                    id: neg,
                });
            }
        }

        // Seed positive tips.
        for &pos in &pos_tips {
            self.load_commit(pos)?;
            let ts = self.commit_timestamp(&pos);
            let entry = self.flags.entry(pos).or_default();
            if !entry.seen {
                entry.seen = true;
                let seq = self.next_seq();
                self.heap.push(QueueEntry {
                    timestamp: ts,
                    seq,
                    id: pos,
                });
            }
        }

        if self.uses_buffered_mode() {
            self.build_buffered()?;
        }

        Ok(())
    }

    /// Computes common ancestors for symmetric range `A...B` (commits reachable from at least
    /// two distinct positive tips, or for 2 tips, their common ancestors).
    fn find_symmetric_exclusions(&mut self, tips: &[ObjectId]) -> Result<Vec<ObjectId>> {
        // Paint down from the first two tips (or all distinct tips using bitmasks up to 64).
        // For general N >= 2 tips, mark commits reachable from tip 0 vs any other tip, matching
        // `git rev-list A...B` (for 2 tips: commits reachable from both A and B).
        // Use a priority queue painting with PARENT1 (bit 0) and PARENT2 (bit 1) + STALE (bit 2).
        const BIT_A: u8 = 1;
        const BIT_B: u8 = 2;
        const BIT_STALE: u8 = 4;

        let mut marks: HashMap<ObjectId, u8> = HashMap::new();
        let mut pq: BinaryHeap<QueueEntry> = BinaryHeap::new();
        let mut seq = 0u64;

        let a = tips[0];
        self.load_commit(a)?;
        marks.insert(a, BIT_A);
        pq.push(QueueEntry {
            timestamp: self.cache[&a].commit_time,
            seq,
            id: a,
        });
        seq += 1;

        for &b in &tips[1..] {
            self.load_commit(b)?;
            let m = marks.entry(b).or_insert(0);
            let was_zero = *m == 0;
            *m |= BIT_B;
            if was_zero {
                pq.push(QueueEntry {
                    timestamp: self.cache[&b].commit_time,
                    seq,
                    id: b,
                });
                seq += 1;
            }
        }

        let mut common = Vec::new();
        while !pq.is_empty() {
            // Stop once every queued commit is already STALE.
            let any_non_stale = pq.iter().any(|e| {
                let m = marks.get(&e.id).copied().unwrap_or(0);
                (m & BIT_STALE) == 0
            });
            if !any_non_stale {
                break;
            }

            let cur = pq.pop().unwrap();
            let mut m = marks.get(&cur.id).copied().unwrap_or(0);
            if (m & (BIT_A | BIT_B)) == (BIT_A | BIT_B) && (m & BIT_STALE) == 0 {
                common.push(cur.id);
                m |= BIT_STALE;
                marks.insert(cur.id, m);
            }

            let parents = self.load_commit(cur.id)?.parents.clone();
            let propagate = if (m & BIT_STALE) != 0 {
                m
            } else {
                m & (BIT_A | BIT_B)
            };

            for p in parents {
                let pm = marks.get(&p).copied().unwrap_or(0);
                if (pm & propagate) == propagate && pm != 0 {
                    continue;
                }
                let new_pm = pm | propagate;
                marks.insert(p, new_pm);
                let p_time = self.load_commit(p)?.commit_time;
                pq.push(QueueEntry {
                    timestamp: p_time,
                    seq,
                    id: p,
                });
                seq += 1;
            }
        }

        Ok(common)
    }

    /// Lazy streaming step for `Order::CommitDate` and `Order::AuthorDate` (without reverse).
    fn next_lazy(&mut self) -> Result<Option<ObjectId>> {
        let mut slop = UNINTERESTING_SLOP;

        while let Some(entry) = self.heap.pop() {
            let id = entry.id;
            let fl = self.flags.get(&id).copied().unwrap_or_default();

            if fl.uninteresting {
                // Propagate UNINTERESTING to all parents (always follow all parents for
                // negative tips even under --first-parent, matching upstream git).
                self.expand_uninteresting(id)?;

                // Check whether any interesting commit remains in the queue.
                if !self.queue_has_interesting() {
                    if slop == 0 {
                        self.heap.clear();
                        self.exhausted = true;
                        return Ok(None);
                    }
                    slop -= 1;
                } else {
                    slop = UNINTERESTING_SLOP;
                }
                continue;
            }

            // Reset slop whenever we encounter an interesting commit.
            slop = UNINTERESTING_SLOP;

            if fl.yielded {
                continue;
            }

            // Before yielding, check if clock skew occurred on this interesting commit or
            // on any queued negative frontier.
            if !self.exclude.is_empty() || self.symmetric {
                self.drain_skewed_uninteresting(id, entry.timestamp)?;
                if self.flags.get(&id).is_some_and(|f| f.uninteresting) {
                    self.expand_uninteresting(id)?;
                    continue;
                }
            }

            // Expand parents of this interesting commit (respecting `--first-parent` and
            // pathspec TREESAME simplification).
            let (should_emit, next_parents) = self.process_interesting_commit(id)?;

            let child_ts = self.commit_timestamp(&id);
            for p in next_parents {
                self.enqueue_parent_from(p, false, Some(child_ts))?;
            }

            if should_emit {
                self.flags.entry(id).or_default().yielded = true;
                self.yielded_count += 1;
                if self.track_boundary {
                    self.record_boundaries_for(id)?;
                }
                return Ok(Some(id));
            }
        }

        self.exhausted = true;
        Ok(None)
    }

    /// Handles the clock-skew corner case while remaining strictly lazy on normal histories.
    ///
    /// When `target_id` is popped with timestamp `target_ts`, every `UNINTERESTING` commit
    /// with timestamp >= `target_ts` has already been popped and expanded. The ONLY way an
    /// unexpanded `UNINTERESTING` commit `u` still in the heap (`u.ts <= target_ts`) can be
    /// a descendant of `target_id` is via a clock skew (`parent.ts >= child.ts`).
    ///
    /// - If `target_id` was reached through a skewed positive edge (`CommitFlags::skewed`),
    ///   allow up to `UNINTERESTING_SLOP` normal hops per unexpanded uninteresting frontier
    ///   commit so backdated negative chains catch up across the timestamp inversion.
    /// - Otherwise, only follow actual clock-skewed edges (`parent.ts >= child.ts`) on the
    ///   negative frontier, doing O(1) work per frontier commit on monotonic histories.
    fn drain_skewed_uninteresting(&mut self, target_id: ObjectId, _target_ts: i64) -> Result<()> {
        let target_skewed = self.flags.get(&target_id).is_some_and(|f| f.skewed);

        let frontier: Vec<ObjectId> = self
            .heap
            .iter()
            .filter(|e| {
                self.flags
                    .get(&e.id)
                    .is_some_and(|f| f.uninteresting && !f.uninteresting_expanded)
            })
            .map(|e| e.id)
            .collect();

        if frontier.is_empty() {
            return Ok(());
        }

        let mut stack: Vec<(ObjectId, usize)> = frontier
            .into_iter()
            .map(|id| (id, if target_skewed { UNINTERESTING_SLOP } else { 0 }))
            .collect();
        let mut visited: HashSet<ObjectId> = HashSet::new();

        while let Some((u, budget)) = stack.pop() {
            if !visited.insert(u) {
                continue;
            }
            let u_ts = self.commit_timestamp(&u);
            let parents = self.load_commit(u)?.parents.clone();
            for p in parents {
                let p_commit_ts = self.load_commit(p)?.commit_time;
                let p_key_ts = self.commit_timestamp(&p);
                let is_skew_edge = p_key_ts >= u_ts || p_commit_ts >= self.cache[&u].commit_time;
                if !is_skew_edge && budget == 0 {
                    continue;
                }
                let next_budget = if is_skew_edge { budget } else { budget - 1 };

                let was_uninteresting =
                    self.flags.get(&p).is_some_and(|f| f.uninteresting);
                self.mark_uninteresting_flag(p);
                let pf = self.flags.entry(p).or_default();
                if !pf.seen {
                    pf.seen = true;
                    let seq = self.next_seq();
                    self.heap.push(QueueEntry {
                        timestamp: p_key_ts,
                        seq,
                        id: p,
                    });
                }
                if p == target_id {
                    return Ok(());
                }
                if !was_uninteresting {
                    stack.push((p, next_budget));
                }
            }
        }
        Ok(())
    }

    fn queue_has_interesting(&self) -> bool {
        self.heap
            .iter()
            .any(|e| !self.flags.get(&e.id).is_some_and(|f| f.uninteresting))
    }

    fn expand_uninteresting(&mut self, id: ObjectId) -> Result<()> {
        if self
            .flags
            .get(&id)
            .is_some_and(|f| f.uninteresting_expanded)
        {
            return Ok(());
        }
        self.flags.entry(id).or_default().uninteresting_expanded = true;

        let parents = self.load_commit(id)?.parents.clone();
        for p in parents {
            self.enqueue_parent(p, true)?;
        }
        Ok(())
    }

    fn enqueue_parent(&mut self, parent: ObjectId, uninteresting: bool) -> Result<()> {
        self.enqueue_parent_from(parent, uninteresting, None)
    }

    fn enqueue_parent_from(
        &mut self,
        parent: ObjectId,
        uninteresting: bool,
        child_ts: Option<i64>,
    ) -> Result<()> {
        self.load_commit(parent)?;
        let ts = self.commit_timestamp(&parent);
        let skewed = child_ts.is_some_and(|cts| ts > cts);

        let already_uninteresting = self.flags.get(&parent).is_some_and(|f| f.uninteresting);
        let already_seen = self.flags.get(&parent).is_some_and(|f| f.seen);

        if uninteresting {
            if already_uninteresting {
                return Ok(());
            }
            self.mark_uninteresting_flag(parent);
            let entry = self.flags.entry(parent).or_default();
            entry.seen = true;
            let seq = self.next_seq();
            self.heap.push(QueueEntry {
                timestamp: ts,
                seq,
                id: parent,
            });
        } else {
            if skewed {
                self.flags.entry(parent).or_default().skewed = true;
            }
            if !already_seen {
                let entry = self.flags.entry(parent).or_default();
                entry.seen = true;
                let seq = self.next_seq();
                self.heap.push(QueueEntry {
                    timestamp: ts,
                    seq,
                    id: parent,
                });
            }
        }
        Ok(())
    }

    /// Evaluates pathspec simplification (if enabled) and `--first-parent` for an interesting
    /// commit, returning `(should_emit, parents_to_follow)`.
    fn process_interesting_commit(&mut self, id: ObjectId) -> Result<(bool, Vec<ObjectId>)> {
        let meta = self.load_commit(id)?.clone();
        let all_parents = meta.parents;

        let raw_parents = if self.first_parent {
            all_parents.into_iter().take(1).collect::<Vec<_>>()
        } else {
            all_parents
        };

        let Some(ps) = self.pathspec.clone() else {
            return Ok((true, raw_parents));
        };

        if ps.is_empty() {
            return Ok((true, raw_parents));
        }

        // Git's default history simplification (TREESAME rule):
        // - Root commit (0 parents): TREESAME iff its tree has no files matching `ps`.
        //   Emit iff !TREESAME (i.e. it introduces at least one matching path).
        // - Single-parent commit: compare commit's tree to parent's tree under `ps`.
        //   If TREESAME, do not emit and follow the parent.
        //   If !TREESAME, emit and follow the parent.
        // - Merge commit (>= 2 parents):
        //   Compare commit's tree against each parent under `ps`.
        //   If the commit is TREESAME to ANY parent `p`, Git's default simplification prunes
        //   all other side branches: do NOT emit the merge commit, and follow ONLY the first
        //   TREESAME parent `p`!
        //   If the commit is NOT TREESAME to any parent (an "evil merge" or conflict resolution
        //   that differs from every parent on the pathspec), emit the merge commit and follow
        //   all parents.
        if raw_parents.is_empty() {
            let has_match = self.tree_has_any_match(&meta.tree, &ps)?;
            self.simplified_parents.insert(id, Vec::new());
            self.treesame_cache.insert(id, !has_match);
            return Ok((has_match, Vec::new()));
        }

        if raw_parents.len() == 1 {
            let p = raw_parents[0];
            let p_tree = self.load_commit(p)?.tree;
            let same = self.trees_equal_under_pathspec(&meta.tree, &p_tree, &ps)?;
            self.simplified_parents.insert(id, vec![p]);
            self.treesame_cache.insert(id, same);
            return Ok((!same, vec![p]));
        }

        // Merge commit: check each parent for TREESAME.
        let mut first_treesame: Option<ObjectId> = None;
        for &p in &raw_parents {
            let p_tree = self.load_commit(p)?.tree;
            if self.trees_equal_under_pathspec(&meta.tree, &p_tree, &ps)? {
                first_treesame = Some(p);
                break;
            }
        }

        if let Some(ts_parent) = first_treesame {
            // Prune side branches: omit this TREESAME merge and follow only the TREESAME parent.
            self.simplified_parents.insert(id, vec![ts_parent]);
            self.treesame_cache.insert(id, true);
            Ok((false, vec![ts_parent]))
        } else {
            self.simplified_parents.insert(id, raw_parents.clone());
            self.treesame_cache.insert(id, false);
            Ok((true, raw_parents))
        }
    }

    /// Records boundary commits lazily when a yielded commit has an `UNINTERESTING` parent,
    /// OR when an already-seen parent of a yielded commit is later discovered to be
    /// `UNINTERESTING`.
    fn record_boundaries_for(&mut self, id: ObjectId) -> Result<()> {
        let parents = self.effective_parents_for(id)?;
        for p in parents {
            self.flags.entry(p).or_default().parent_of_yielded = true;
            if self
                .flags
                .get(&p)
                .is_some_and(|f| f.uninteresting && !f.boundary)
            {
                self.flags.entry(p).or_default().boundary = true;
                self.boundaries.push(p);
            }
        }
        Ok(())
    }

    fn effective_parents_for(&mut self, id: ObjectId) -> Result<Vec<ObjectId>> {
        if let Some(sp) = self.simplified_parents.get(&id) {
            Ok(sp.clone())
        } else {
            let all = self.load_commit(id)?.parents.clone();
            if self.first_parent {
                Ok(all.into_iter().take(1).collect())
            } else {
                Ok(all)
            }
        }
    }

    fn mark_uninteresting_flag(&mut self, id: ObjectId) {
        let f = self.flags.entry(id).or_default();
        f.uninteresting = true;
        if self.track_boundary && f.parent_of_yielded && !f.boundary {
            f.boundary = true;
            self.boundaries.push(id);
        }
    }

    /// Materializes the interesting commit subgraph for `Order::Topo` and/or `Order::Reverse`,
    /// applying topological sort (Kahn's algorithm matching upstream `rev-list --topo-order`)
    /// and optional reversal.
    fn build_buffered(&mut self) -> Result<()> {
        // First collect all interesting commits (and simplified parent edges) using the lazy
        // commit-date/author-date walker logic, without prematurely applying `max_count` if
        // we are reversing or topo-sorting (in Git, `-n` applies to the final sorted output).
        let mut interesting_order: Vec<ObjectId> = Vec::new();
        let mut interesting_set: HashSet<ObjectId> = HashSet::new();
        let mut followed_parents: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();
        let mut emitted_set: HashSet<ObjectId> = HashSet::new();

        let mut slop = UNINTERESTING_SLOP;
        while let Some(entry) = self.heap.pop() {
            let id = entry.id;
            let fl = self.flags.get(&id).copied().unwrap_or_default();

            if fl.uninteresting {
                self.expand_uninteresting(id)?;
                if !self.queue_has_interesting() {
                    if slop == 0 {
                        self.heap.clear();
                        break;
                    }
                    slop -= 1;
                } else {
                    slop = UNINTERESTING_SLOP;
                }
                continue;
            }
            slop = UNINTERESTING_SLOP;

            if !self.exclude.is_empty() || self.symmetric {
                self.drain_skewed_uninteresting(id, entry.timestamp)?;
                if self.flags.get(&id).is_some_and(|f| f.uninteresting) {
                    self.expand_uninteresting(id)?;
                    continue;
                }
            }

            if !interesting_set.insert(id) {
                continue;
            }

            let (should_emit, next_parents) = self.process_interesting_commit(id)?;
            followed_parents.insert(id, next_parents.clone());
            if should_emit {
                emitted_set.insert(id);
            }
            interesting_order.push(id);

            let child_ts = self.commit_timestamp(&id);
            for p in next_parents {
                self.enqueue_parent_from(p, false, Some(child_ts))?;
            }
        }

        // Remove any commit that was later discovered to be UNINTERESTING (possible under
        // extreme timestamp skew if an uninteresting branch was expanded after a commit was
        // initially visited).
        let final_interesting: Vec<ObjectId> = interesting_order
            .into_iter()
            .filter(|id| !self.flags.get(id).is_some_and(|f| f.uninteresting))
            .collect();
        let final_set: HashSet<ObjectId> = final_interesting.iter().copied().collect();

        // Compute ordered list.
        let mut ordered = match self.base_order {
            Order::Topo => self.topo_sort(&final_interesting, &final_set, &followed_parents),
            Order::AuthorDate => {
                self.author_date_topo_sort(&final_interesting, &final_set, &followed_parents)
            }
            _ => final_interesting,
        };

        // Filter to commits that passed pathspec simplification.
        ordered.retain(|id| emitted_set.contains(id));

        if self.track_boundary {
            for &id in &ordered {
                self.record_boundaries_for(id)?;
            }
        }

        // Apply `max_count` BEFORE reversing, matching upstream `git rev-list --reverse -n N`
        // (which reverses the newest N commits rather than returning the oldest N commits).
        if let Some(max) = self.max_count {
            ordered.truncate(max);
        }

        if self.reverse || self.order == Order::Reverse {
            ordered.reverse();
        }

        self.buffered = ordered;
        self.buffered_pos = 0;
        Ok(())
    }

    /// Kahn's topological sort matching upstream Git's `sort_in_topological_order`
    /// (`--topo-order`):
    /// - Every child appears before all of its parents.
    /// - Branches are kept grouped (LIFO stack of zero-indegree commits, pushing parents in
    ///   forward declaration order so the last parent is popped first, matching upstream Git).
    /// - Initial tips with zero in-degree are ordered by commit date ascending on the LIFO stack
    ///   so the newest tip is popped first.
    fn topo_sort(
        &self,
        commits: &[ObjectId],
        interesting: &HashSet<ObjectId>,
        followed_parents: &HashMap<ObjectId, Vec<ObjectId>>,
    ) -> Vec<ObjectId> {
        let mut indegree: HashMap<ObjectId, usize> = HashMap::with_capacity(commits.len());
        for &c in commits {
            indegree.entry(c).or_insert(0);
        }

        for &c in commits {
            if let Some(parents) = followed_parents.get(&c) {
                let mut seen_p = HashSet::new();
                for &p in parents {
                    if interesting.contains(&p) && seen_p.insert(p) {
                        *indegree.entry(p).or_insert(0) += 1;
                    }
                }
            }
        }

        // Collect initial zero-indegree roots, sorted oldest-first so LIFO pop yields newest-first.
        let mut initial_ready: Vec<(i64, usize, ObjectId)> = commits
            .iter()
            .enumerate()
            .filter(|(_, &c)| indegree.get(&c).copied().unwrap_or(0) == 0)
            .map(|(idx, &c)| (self.commit_timestamp(&c), idx, c))
            .collect();
        initial_ready.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));

        let mut stack: Vec<ObjectId> = initial_ready.into_iter().map(|(_, _, id)| id).collect();
        let mut result: Vec<ObjectId> = Vec::with_capacity(commits.len());

        while let Some(c) = stack.pop() {
            result.push(c);
            if let Some(parents) = followed_parents.get(&c) {
                // Collect parents whose indegree hits 0. Push in forward declaration order
                // onto the LIFO stack so the last parent is popped first (matching upstream
                // Git's `sort_in_topological_order` / `t6003-rev-list-topo-order.sh`).
                let mut seen_p = HashSet::new();
                for &p in parents {
                    if !interesting.contains(&p) || !seen_p.insert(p) {
                        continue;
                    }
                    if let Some(deg) = indegree.get_mut(&p) {
                        *deg -= 1;
                        if *deg == 0 {
                            stack.push(p);
                        }
                    }
                }
            }
        }

        result
    }

    /// Topological sort ordered by author date (`--author-date-order` in upstream Git):
    /// Kahn's algorithm where zero-indegree commits are popped from a max-heap ordered by
    /// `author_time` descending so children always precede their parents while respecting
    /// author timestamps.
    fn author_date_topo_sort(
        &self,
        commits: &[ObjectId],
        interesting: &HashSet<ObjectId>,
        followed_parents: &HashMap<ObjectId, Vec<ObjectId>>,
    ) -> Vec<ObjectId> {
        let mut indegree: HashMap<ObjectId, usize> = HashMap::with_capacity(commits.len());
        for &c in commits {
            indegree.entry(c).or_insert(0);
        }

        for &c in commits {
            if let Some(parents) = followed_parents.get(&c) {
                let mut seen_p = HashSet::new();
                for &p in parents {
                    if interesting.contains(&p) && seen_p.insert(p) {
                        *indegree.entry(p).or_insert(0) += 1;
                    }
                }
            }
        }

        let mut pq: BinaryHeap<QueueEntry> = BinaryHeap::new();
        let mut seq = 0u64;
        for &c in commits {
            if indegree.get(&c).copied().unwrap_or(0) == 0 {
                let author_ts = self.cache.get(&c).map(|m| m.author_time).unwrap_or(0);
                pq.push(QueueEntry {
                    timestamp: author_ts,
                    seq,
                    id: c,
                });
                seq += 1;
            }
        }

        let mut result: Vec<ObjectId> = Vec::with_capacity(commits.len());
        while let Some(entry) = pq.pop() {
            let c = entry.id;
            result.push(c);
            if let Some(parents) = followed_parents.get(&c) {
                let mut seen_p = HashSet::new();
                for &p in parents {
                    if !interesting.contains(&p) || !seen_p.insert(p) {
                        continue;
                    }
                    if let Some(deg) = indegree.get_mut(&p) {
                        *deg -= 1;
                        if *deg == 0 {
                            let author_ts =
                                self.cache.get(&p).map(|m| m.author_time).unwrap_or(0);
                            pq.push(QueueEntry {
                                timestamp: author_ts,
                                seq,
                                id: p,
                            });
                            seq += 1;
                        }
                    }
                }
            }
        }

        result
    }

    fn next_seq(&mut self) -> u64 {
        let s = self.seq_counter;
        self.seq_counter += 1;
        s
    }

    fn commit_timestamp(&self, id: &ObjectId) -> i64 {
        let Some(meta) = self.cache.get(id) else {
            return 0;
        };
        meta.commit_time
    }

    fn load_commit(&mut self, id: ObjectId) -> Result<&CommitMeta> {
        if !self.cache.contains_key(&id) {
            let obj = self
                .odb
                .read(&id)?
                .ok_or_else(|| Error::BadRevision(format!("missing commit {}", id)))?;
            if obj.kind() != ObjectKind::Commit {
                return Err(Error::BadRevision(format!(
                    "expected commit {}, got {}",
                    id,
                    obj.kind()
                )));
            }
            let commit = Commit::parse(obj.data())?;
            let meta = CommitMeta {
                tree: *commit.tree(),
                parents: commit.parents().to_vec(),
                commit_time: commit.committer().when().seconds(),
                author_time: commit.author().when().seconds(),
            };
            self.commits_loaded += 1;
            self.cache.insert(id, meta);
        }
        Ok(&self.cache[&id])
    }

    /// Returns true if `tree_id` contains at least one entry matching `ps`.
    fn tree_has_any_match(&self, tree_id: &ObjectId, ps: &Pathspec) -> Result<bool> {
        self.tree_has_any_match_at(tree_id, b"", ps)
    }

    fn tree_has_any_match_at(
        &self,
        tree_id: &ObjectId,
        prefix: &[u8],
        ps: &Pathspec,
    ) -> Result<bool> {
        let tree = read_tree(self.odb, tree_id)?;
        let mut path_buf = Vec::new();
        for entry in tree.entries() {
            build_child_path(prefix, entry.name(), &mut path_buf);
            if entry.mode().is_tree() {
                if !ps.matches_prefix(&path_buf) {
                    continue;
                }
                if self.tree_has_any_match_at(entry.id(), &path_buf, ps)? {
                    return Ok(true);
                }
            } else if ps.matches(&path_buf, false) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Returns true if two trees are identical for all paths matching `ps` (TREESAME).
    /// Skips identical subtree OIDs in O(1) and prunes non-matching subtrees via
    /// `Pathspec::matches_prefix`, never touching the worktree.
    fn trees_equal_under_pathspec(
        &self,
        tree_a: &ObjectId,
        tree_b: &ObjectId,
        ps: &Pathspec,
    ) -> Result<bool> {
        if tree_a == tree_b {
            return Ok(true);
        }
        self.trees_equal_at(tree_a, tree_b, b"", ps)
    }

    fn trees_equal_at(
        &self,
        tree_a: &ObjectId,
        tree_b: &ObjectId,
        prefix: &[u8],
        ps: &Pathspec,
    ) -> Result<bool> {
        if tree_a == tree_b {
            return Ok(true);
        }
        let ta = read_tree(self.odb, tree_a)?;
        let tb = read_tree(self.odb, tree_b)?;

        let ea = ta.entries();
        let eb = tb.entries();
        let mut i = 0usize;
        let mut j = 0usize;
        let mut path_buf = Vec::new();

        while i < ea.len() || j < eb.len() {
            let ord = match (ea.get(i), eb.get(j)) {
                (Some(a), Some(b)) => rgit_object::compare_tree_names(
                    a.name(),
                    a.mode().is_tree(),
                    b.name(),
                    b.mode().is_tree(),
                ),
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (None, None) => break,
            };

            match ord {
                Ordering::Equal => {
                    let a = &ea[i];
                    let b = &eb[j];
                    i += 1;
                    j += 1;
                    if a.mode() == b.mode() && a.id() == b.id() {
                        continue;
                    }
                    build_child_path(prefix, a.name(), &mut path_buf);
                    if a.mode().is_tree() && b.mode().is_tree() {
                        if !ps.matches_prefix(&path_buf) {
                            continue;
                        }
                        if !self.trees_equal_at(a.id(), b.id(), &path_buf, ps)? {
                            return Ok(false);
                        }
                    } else {
                        // One is a tree and one is a file, or both are files with diff mode/id.
                        if a.mode().is_tree() {
                            if ps.matches_prefix(&path_buf)
                                && self.tree_has_any_match_at(a.id(), &path_buf, ps)?
                            {
                                return Ok(false);
                            }
                            if ps.matches(&path_buf, false) {
                                return Ok(false);
                            }
                        } else if b.mode().is_tree() {
                            if ps.matches_prefix(&path_buf)
                                && self.tree_has_any_match_at(b.id(), &path_buf, ps)?
                            {
                                return Ok(false);
                            }
                            if ps.matches(&path_buf, false) {
                                return Ok(false);
                            }
                        } else if ps.matches(&path_buf, false) {
                            return Ok(false);
                        }
                    }
                }
                Ordering::Less => {
                    let a = &ea[i];
                    i += 1;
                    build_child_path(prefix, a.name(), &mut path_buf);
                    if a.mode().is_tree() {
                        if ps.matches_prefix(&path_buf)
                            && self.tree_has_any_match_at(a.id(), &path_buf, ps)?
                        {
                            return Ok(false);
                        }
                    } else if ps.matches(&path_buf, false) {
                        return Ok(false);
                    }
                }
                Ordering::Greater => {
                    let b = &eb[j];
                    j += 1;
                    build_child_path(prefix, b.name(), &mut path_buf);
                    if b.mode().is_tree() {
                        if ps.matches_prefix(&path_buf)
                            && self.tree_has_any_match_at(b.id(), &path_buf, ps)?
                        {
                            return Ok(false);
                        }
                    } else if ps.matches(&path_buf, false) {
                        return Ok(false);
                    }
                }
            }
        }

        Ok(true)
    }
}

fn read_tree(odb: &Odb, id: &ObjectId) -> Result<Tree> {
    let obj = odb
        .read(id)?
        .ok_or_else(|| Error::BadRevision(format!("missing tree {}", id)))?;
    if obj.kind() != ObjectKind::Tree {
        return Err(Error::BadRevision(format!(
            "expected tree {}, got {}",
            id,
            obj.kind()
        )));
    }
    Ok(Tree::parse(obj.data())?)
}

fn build_child_path(prefix: &[u8], name: &[u8], out: &mut Vec<u8>) {
    out.clear();
    if !prefix.is_empty() {
        out.extend_from_slice(prefix);
        out.push(b'/');
    }
    out.extend_from_slice(name);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{FileMode, Signature, Timestamp, TreeEntry};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TestOdb {
        dir: PathBuf,
        odb: Odb,
    }

    impl TestOdb {
        fn new() -> Self {
            let n = COUNTER.fetch_add(1, AtomicOrdering::SeqCst);
            let dir = std::env::temp_dir().join(format!(
                "rgit_walk_test_{}_{}",
                std::process::id(),
                n
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let odb = Odb::open(&dir).unwrap();
            TestOdb { dir, odb }
        }

        fn write_blob(&self, data: &[u8]) -> ObjectId {
            self.odb.write(ObjectKind::Blob, data).unwrap()
        }

        fn write_tree(&self, entries: Vec<TreeEntry>) -> ObjectId {
            let mut tree = Tree::new();
            for e in entries {
                tree.insert(e);
            }
            self.odb.write(ObjectKind::Tree, &tree.serialize()).unwrap()
        }

        fn write_commit(
            &self,
            tree: ObjectId,
            parents: Vec<ObjectId>,
            author_time: i64,
            commit_time: i64,
            msg: &str,
        ) -> ObjectId {
            let author = Signature::new("Author", "a@example.com", Timestamp::new(author_time, 0));
            let committer =
                Signature::new("Committer", "c@example.com", Timestamp::new(commit_time, 0));
            let commit = Commit::new(tree, parents, author, committer, Vec::new(), msg);
            self.odb
                .write(ObjectKind::Commit, &commit.serialize())
                .unwrap()
        }
    }

    impl Drop for TestOdb {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn commit_date_author_date_and_reverse_orders() {
        let t = TestOdb::new();
        let empty = t.write_tree(vec![]);
        // Linear chain where author timestamps differ from commit timestamps.
        let c1 = t.write_commit(empty, vec![], 300, 100, "c1\n");
        let c2 = t.write_commit(empty, vec![c1], 100, 200, "c2\n");
        let c3 = t.write_commit(empty, vec![c2], 200, 300, "c3\n");

        let mut w = RevWalk::new(&t.odb);
        w.push(c3).set_order(Order::CommitDate);
        assert_eq!(w.collect_all().unwrap(), vec![c3, c2, c1]);

        let mut w = RevWalk::new(&t.odb);
        w.push(c3).set_order(Order::Reverse);
        assert_eq!(w.collect_all().unwrap(), vec![c1, c2, c3]);

        // Diamond where branch A has newer author_time than branch B, but older commit_time.
        let a = t.write_commit(empty, vec![c1], 900, 400, "a\n");
        let b = t.write_commit(empty, vec![c1], 500, 600, "b\n");
        let m = t.write_commit(empty, vec![a, b], 1000, 1000, "merge\n");

        let mut w = RevWalk::new(&t.odb);
        w.push(m).set_order(Order::CommitDate);
        assert_eq!(w.collect_all().unwrap(), vec![m, b, a, c1]);

        let mut w = RevWalk::new(&t.odb);
        w.push(m).set_order(Order::AuthorDate);
        assert_eq!(w.collect_all().unwrap(), vec![m, a, b, c1]);
    }

    #[test]
    fn topo_order_respects_children_before_parents_even_with_skewed_dates() {
        let t = TestOdb::new();
        let empty = t.write_tree(vec![]);
        // Parent c1 has a NEWER timestamp than child c2!
        // Plus diamond merge with interleaved timestamps.
        let c1 = t.write_commit(empty, vec![], 500, 500, "c1\n");
        let a1 = t.write_commit(empty, vec![c1], 100, 100, "a1\n");
        let a2 = t.write_commit(empty, vec![a1], 300, 300, "a2\n");
        let b1 = t.write_commit(empty, vec![c1], 200, 200, "b1\n");
        let m = t.write_commit(empty, vec![a2, b1], 400, 400, "m\n");

        let mut w = RevWalk::new(&t.odb);
        w.push(m).set_order(Order::Topo);
        let out = w.collect_all().unwrap();
        assert_eq!(out.len(), 5);
        let pos = |id| out.iter().position(|x| x == &id).unwrap();
        assert!(pos(m) < pos(a2));
        assert!(pos(m) < pos(b1));
        assert!(pos(a2) < pos(a1));
        assert!(pos(a1) < pos(c1));
        assert!(pos(b1) < pos(c1));
        // Upstream Git `--topo-order` pushes parents in declaration order onto a LIFO stack,
        // so the last parent (`b1`) is popped first, followed by the first-parent chain (`a2`, `a1`).
        assert_eq!(out, vec![m, b1, a2, a1, c1]);
    }

    #[test]
    fn topo_order_two_diamonds_matches_t6003() {
        let t = TestOdb::new();
        let empty = t.write_tree(vec![]);
        // Exact two-diamond graph from upstream `t6003-rev-list-topo-order.sh`:
        // g4 parents [g3, h2], g2 parents [g1, h1].
        let g0 = t.write_commit(empty, vec![], 100, 100, "g0\n");
        let g1 = t.write_commit(empty, vec![g0], 200, 200, "g1\n");
        let h1 = t.write_commit(empty, vec![g0], 300, 300, "h1\n");
        let g2 = t.write_commit(empty, vec![g1, h1], 400, 400, "g2\n");
        let h2 = t.write_commit(empty, vec![g2], 500, 500, "h2\n");
        let g3 = t.write_commit(empty, vec![g2], 600, 600, "g3\n");
        let g4 = t.write_commit(empty, vec![g3, h2], 700, 700, "g4\n");

        let mut w = RevWalk::new(&t.odb);
        w.push(g4).set_order(Order::Topo);
        assert_eq!(w.collect_all().unwrap(), vec![g4, h2, g3, g2, h1, g1, g0]);
    }

    #[test]
    fn author_date_order_is_topological_with_skewed_author_dates() {
        let t = TestOdb::new();
        let empty = t.write_tree(vec![]);
        // Skewed author-date diamond:
        // a0 (author_ts=500) <- a1 (100) <- a2 (200)
        // a0 <- b1 (300)
        // m (1000) merges [a2, b1]
        // Upstream `git rev-list --author-date-order` MUST never emit a0 before a1/a2/b1:
        // expected: [m, b1, a2, a1, a0].
        let a0 = t.write_commit(empty, vec![], 500, 100, "a0\n");
        let a1 = t.write_commit(empty, vec![a0], 100, 200, "a1\n");
        let a2 = t.write_commit(empty, vec![a1], 200, 300, "a2\n");
        let b1 = t.write_commit(empty, vec![a0], 300, 250, "b1\n");
        let m = t.write_commit(empty, vec![a2, b1], 1000, 400, "m\n");

        let mut w = RevWalk::new(&t.odb);
        w.push(m).set_order(Order::AuthorDate);
        assert_eq!(w.collect_all().unwrap(), vec![m, b1, a2, a1, a0]);
    }

    #[test]
    fn reverse_with_max_count_reverses_newest_n_commits() {
        let t = TestOdb::new();
        let empty = t.write_tree(vec![]);
        let c1 = t.write_commit(empty, vec![], 100, 100, "c1\n");
        let c2 = t.write_commit(empty, vec![c1], 200, 200, "c2\n");
        let c3 = t.write_commit(empty, vec![c2], 300, 300, "c3\n");
        let c4 = t.write_commit(empty, vec![c3], 400, 400, "c4\n");

        // `git rev-list --reverse -n 2 HEAD` reverses the newest 2 commits -> [c3, c4].
        let mut w = RevWalk::new(&t.odb);
        w.push(c4).set_order(Order::Reverse).set_max_count(Some(2));
        assert_eq!(w.collect_all().unwrap(), vec![c3, c4]);

        // Also test `Order::Topo` + `set_reverse(true)` + `set_max_count(Some(3))` on a diamond.
        let a = t.write_commit(empty, vec![c1], 150, 150, "a\n");
        let b = t.write_commit(empty, vec![c1], 250, 250, "b\n");
        let m = t.write_commit(empty, vec![a, b], 500, 500, "m\n");
        // Topo order for m: [m, b, a, c1]. Top 3: [m, b, a]. Reversed: [a, b, m].
        let mut w = RevWalk::new(&t.odb);
        w.push(m)
            .set_order(Order::Topo)
            .set_reverse(true)
            .set_max_count(Some(3));
        assert_eq!(w.collect_all().unwrap(), vec![a, b, m]);
    }

    #[test]
    fn hide_exclusion_diamond_and_skewed_timestamps() {
        let t = TestOdb::new();
        let empty = t.write_tree(vec![]);
        // c1 (ts 1000 - skewed!) <- a (ts 200) <- b (ts 300)
        // c1 <- x (ts 400) <- y (ts 500)
        // Hide b (which has older timestamp 300 than its ancestor c1 with ts 1000!).
        let c1 = t.write_commit(empty, vec![], 1000, 1000, "c1\n");
        let a = t.write_commit(empty, vec![c1], 200, 200, "a\n");
        let b = t.write_commit(empty, vec![a], 300, 300, "b\n");
        let x = t.write_commit(empty, vec![c1], 400, 400, "x\n");
        let y = t.write_commit(empty, vec![x], 500, 500, "y\n");

        let mut w = RevWalk::new(&t.odb);
        w.push(y).hide(b).set_boundary(true);
        let out = w.collect_all().unwrap();
        assert_eq!(out, vec![y, x]);
        assert_eq!(w.boundary_commits(), &[c1]);
    }

    #[test]
    fn symmetric_difference_excludes_common_ancestors() {
        let t = TestOdb::new();
        let empty = t.write_tree(vec![]);
        let base = t.write_commit(empty, vec![], 100, 100, "base\n");
        let a1 = t.write_commit(empty, vec![base], 200, 200, "a1\n");
        let a2 = t.write_commit(empty, vec![a1], 400, 400, "a2\n");
        let b1 = t.write_commit(empty, vec![base], 300, 300, "b1\n");

        let mut w = RevWalk::new(&t.odb);
        w.push(a2).push(b1).set_symmetric(true);
        assert_eq!(w.collect_all().unwrap(), vec![a2, b1, a1]);
    }

    #[test]
    fn first_parent_and_max_count() {
        let t = TestOdb::new();
        let empty = t.write_tree(vec![]);
        let c1 = t.write_commit(empty, vec![], 100, 100, "c1\n");
        let side = t.write_commit(empty, vec![c1], 250, 250, "side\n");
        let main1 = t.write_commit(empty, vec![c1], 200, 200, "main1\n");
        let merge = t.write_commit(empty, vec![main1, side], 300, 300, "merge\n");
        let main2 = t.write_commit(empty, vec![merge], 400, 400, "main2\n");

        let mut w = RevWalk::new(&t.odb);
        w.push(main2).set_first_parent(true);
        assert_eq!(w.collect_all().unwrap(), vec![main2, merge, main1, c1]);

        let mut w = RevWalk::new(&t.odb);
        w.push(main2).set_first_parent(true).set_max_count(Some(2));
        assert_eq!(w.collect_all().unwrap(), vec![main2, merge]);
    }

    #[test]
    fn pathspec_history_simplification_and_treesame_merge() {
        let t = TestOdb::new();
        let b_a1 = t.write_blob(b"a1\n");
        let b_a2 = t.write_blob(b"a2\n");
        let b_b1 = t.write_blob(b"b1\n");
        let b_b2 = t.write_blob(b"b2\n");

        let t1 = t.write_tree(vec![
            TreeEntry::new(FileMode::Regular, b"a.txt".to_vec(), b_a1),
            TreeEntry::new(FileMode::Regular, b"b.txt".to_vec(), b_b1),
        ]);
        let t_a_changed = t.write_tree(vec![
            TreeEntry::new(FileMode::Regular, b"a.txt".to_vec(), b_a2),
            TreeEntry::new(FileMode::Regular, b"b.txt".to_vec(), b_b1),
        ]);
        let t_b_changed = t.write_tree(vec![
            TreeEntry::new(FileMode::Regular, b"a.txt".to_vec(), b_a1),
            TreeEntry::new(FileMode::Regular, b"b.txt".to_vec(), b_b2),
        ]);
        let t_both = t.write_tree(vec![
            TreeEntry::new(FileMode::Regular, b"a.txt".to_vec(), b_a2),
            TreeEntry::new(FileMode::Regular, b"b.txt".to_vec(), b_b2),
        ]);

        // Root creates a.txt & b.txt.
        let c1 = t.write_commit(t1, vec![], 100, 100, "init\n");
        // Branch 1 modifies a.txt.
        let ca = t.write_commit(t_a_changed, vec![c1], 200, 200, "touch a\n");
        // Branch 2 modifies b.txt (a.txt unchanged).
        let cb = t.write_commit(t_b_changed, vec![c1], 250, 250, "touch b\n");
        // Clean merge: has a2 & b2 -> TREESAME to `ca` on `a.txt`, TREESAME to `cb` on `b.txt`.
        let cm = t.write_commit(t_both, vec![ca, cb], 300, 300, "merge\n");

        // History for `a.txt`: merge is TREESAME to `ca`, so side branch `cb` is pruned and
        // `cm` is omitted, yielding only `[ca, c1]`.
        let ps_a = Pathspec::from_patterns(&["a.txt".to_string()]).unwrap();
        let mut w = RevWalk::new(&t.odb);
        w.push(cm).set_pathspec(Some(ps_a));
        assert_eq!(w.collect_all().unwrap(), vec![ca, c1]);

        // History for `b.txt`: merge is TREESAME to `cb`, yielding `[cb, c1]`.
        let ps_b = Pathspec::from_patterns(&["b.txt".to_string()]).unwrap();
        let mut w = RevWalk::new(&t.odb);
        w.push(cm).set_pathspec(Some(ps_b));
        assert_eq!(w.collect_all().unwrap(), vec![cb, c1]);

        // Evil merge that changes `a.txt` to a third value `a3`: NOT TREESAME to either parent,
        // so the merge commit IS emitted.
        let b_a3 = t.write_blob(b"a3\n");
        let t_evil = t.write_tree(vec![
            TreeEntry::new(FileMode::Regular, b"a.txt".to_vec(), b_a3),
            TreeEntry::new(FileMode::Regular, b"b.txt".to_vec(), b_b2),
        ]);
        let evil = t.write_commit(t_evil, vec![ca, cb], 350, 350, "evil merge\n");
        let ps_a2 = Pathspec::from_patterns(&["a.txt".to_string()]).unwrap();
        let mut w = RevWalk::new(&t.odb);
        w.push(evil).set_pathspec(Some(ps_a2));
        assert_eq!(w.collect_all().unwrap(), vec![evil, ca, c1]);
    }

    #[test]
    fn laziness_proof_on_long_chain() {
        let t = TestOdb::new();
        let empty = t.write_tree(vec![]);

        // Build a 600-commit chain.
        let mut chain = Vec::with_capacity(600);
        let mut prev: Option<ObjectId> = None;
        for i in 0..600i64 {
            let parents = prev.into_iter().collect();
            let id = t.write_commit(empty, parents, 1000 + i, 1000 + i, &format!("c{}\n", i));
            chain.push(id);
            prev = Some(id);
        }

        let tip = *chain.last().unwrap();
        let mut w = RevWalk::new(&t.odb);
        w.push(tip).set_max_count(Some(10));
        let got = w.collect_all().unwrap();

        let expected: Vec<ObjectId> = chain.iter().rev().take(10).copied().collect();
        assert_eq!(got, expected);

        // Strictly O(N): yielding 10 commits reads at most 11 commits (10 yielded + 1 next parent),
        // nowhere near the 600 commits in the chain!
        assert!(
            w.commits_loaded() <= 12,
            "expected lazy walk to load <= 12 commits for N=10, but loaded {}",
            w.commits_loaded()
        );
    }

    #[test]
    fn laziness_proof_with_hide_and_long_history() {
        let t = TestOdb::new();
        let empty = t.write_tree(vec![]);

        // Build a 550-commit chain; hide commit #100 while asking for top 10 from #549.
        let mut chain = Vec::with_capacity(550);
        let mut prev: Option<ObjectId> = None;
        for i in 0..550i64 {
            let parents = prev.into_iter().collect();
            let id = t.write_commit(empty, parents, 1000 + i, 1000 + i, &format!("c{}\n", i));
            chain.push(id);
            prev = Some(id);
        }

        let mut w = RevWalk::new(&t.odb);
        w.push(chain[549]).hide(chain[100]).set_max_count(Some(10));
        let got = w.collect_all().unwrap();
        let expected: Vec<ObjectId> = chain[540..550].iter().rev().copied().collect();
        assert_eq!(got, expected);
        // Must stay strictly O(N) and never walk the hidden 100 commits or the 440 intermediate ones.
        assert!(
            w.commits_loaded() <= 20,
            "expected lazy walk with hide to load <= 20 commits for N=10, loaded {}",
            w.commits_loaded()
        );
    }

    #[test]
    fn topo_with_reverse_and_pathspec_subtree_pruning() {
        let t = TestOdb::new();
        let b1 = t.write_blob(b"one\n");
        let b2 = t.write_blob(b"two\n");
        let u1 = t.write_blob(b"unrelated1\n");
        let u2 = t.write_blob(b"unrelated2\n");

        let dir_a1 = t.write_tree(vec![TreeEntry::new(
            FileMode::Regular,
            b"file.rs".to_vec(),
            b1,
        )]);
        let dir_a2 = t.write_tree(vec![TreeEntry::new(
            FileMode::Regular,
            b"file.rs".to_vec(),
            b2,
        )]);
        let dir_u1 = t.write_tree(vec![TreeEntry::new(
            FileMode::Regular,
            b"other.txt".to_vec(),
            u1,
        )]);
        let dir_u2 = t.write_tree(vec![TreeEntry::new(
            FileMode::Regular,
            b"other.txt".to_vec(),
            u2,
        )]);

        let root1 = t.write_tree(vec![
            TreeEntry::new(FileMode::Tree, b"src".to_vec(), dir_a1),
            TreeEntry::new(FileMode::Tree, b"docs".to_vec(), dir_u1),
        ]);
        let root2 = t.write_tree(vec![
            TreeEntry::new(FileMode::Tree, b"src".to_vec(), dir_a1),
            TreeEntry::new(FileMode::Tree, b"docs".to_vec(), dir_u2),
        ]);
        let root3 = t.write_tree(vec![
            TreeEntry::new(FileMode::Tree, b"src".to_vec(), dir_a2),
            TreeEntry::new(FileMode::Tree, b"docs".to_vec(), dir_u2),
        ]);

        let c1 = t.write_commit(root1, vec![], 100, 100, "c1\n");
        let c2 = t.write_commit(root2, vec![c1], 200, 200, "c2 docs only\n");
        let c3 = t.write_commit(root3, vec![c2], 300, 300, "c3 src\n");

        let ps = Pathspec::from_patterns(&["src".to_string()]).unwrap();
        let mut w = RevWalk::new(&t.odb);
        w.push(c3)
            .set_order(Order::Topo)
            .set_reverse(true)
            .set_pathspec(Some(ps));
        // Only c1 and c3 touched `src/`, reversed oldest-first: [c1, c3].
        assert_eq!(w.collect_all().unwrap(), vec![c1, c3]);

        // Also test reset() clears everything cleanly.
        w.reset();
        assert_eq!(w.order(), Order::CommitDate);
        assert_eq!(w.collect_all().unwrap(), Vec::<ObjectId>::new());
    }
}
