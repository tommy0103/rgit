//! Exact Git 2.39.5 `revision.c` treesame history simplification, parent rewriting,
//! `--ancestry-path[=<commit>]`, `--exclude-first-parent-only`, `--simplify-merges`,
//! `--show-pulls`, and Kahn topological / date / author-date commit ordering.
//!
//! This module is intentionally invoked ONLY when simplification, ancestry-path,
//! explicit topological/date ordering, `--exclude-first-parent-only`, or `--graph`
//! is active, leaving the lazy bounded-I/O `RevWalk` path untouched for unfiltered
//! `log -n 200` and `rev-list --count`.

use crate::cli_util::{empty_tree_oid, peel_to_commit, CliError};
use crate::cmd::rev_list::WalkOpts;
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::Pathspec;
use rgit_revwalk_diff::{is_ancestor, merge_base_all};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

/// Effective topological / date sort mode for the simplification engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SortMode {
    /// Default commit-date priority queue order (not Kahn topological).
    DefaultCommitDate,
    /// Kahn LIFO topological order (`--topo-order`, also implied by `--simplify-merges`/`--graph`).
    Topo,
    /// Kahn topological order with committer-timestamp priority queue (`--date-order`).
    Date,
    /// Kahn topological order with author-timestamp priority queue (`--author-date-order`).
    AuthorDate,
}

/// Result of running the history-simplification engine.
pub(crate) struct SimplifiedWalk {
    /// Emitted commits in final output order (already reversed if `w.reverse`).
    pub(crate) commits: Vec<ObjectId>,
    /// Rewritten parent lists keyed by commit OID (populated when parent rewriting is active).
    pub(crate) rewritten_parents: HashMap<ObjectId, Vec<ObjectId>>,
    /// Mapping from every walked commit to its nearest non-omitted ancestor (or `None` if all
    /// ancestors were omitted), populated when parent rewriting with pathspecs is active.
    pub(crate) simplified_to: HashMap<ObjectId, Option<ObjectId>>,
    /// Boundary commits (populated when `w.boundary` is set).
    pub(crate) boundaries: Vec<ObjectId>,
}

/// Returns `true` when the exact history-simplification / topological-order engine should run
/// instead of the fast lazy `RevWalk` streaming path.
pub(crate) fn needs_history_simplification(w: &WalkOpts, pathspec: Option<&Pathspec>) -> bool {
    if w.no_walk.is_some() {
        return false;
    }
    pathspec.is_some()
        || w.full_history
        || w.simplify_merges
        || w.show_pulls
        || w.ancestry_path
        || w.exclude_first_parent_only
        || w.order_explicit
        || w.graph
}

struct CommitNode {
    tree: ObjectId,
    orig_parents: Vec<ObjectId>,
    parents: Vec<ObjectId>,
    parent_treesame: Vec<bool>,
    commit_time: i64,
    author_time: i64,
    uninteresting: bool,
    bottom: bool,
    treesame: bool,
    pull_merge: bool,
    omitted: bool,
}

/// Cached ODB loader & pathspec tree-equality comparator (reads ZERO blobs).
struct SimplifyCtx<'a> {
    odb: &'a Odb,
    nodes: HashMap<ObjectId, CommitNode>,
    tree_cache: HashMap<ObjectId, Tree>,
    same_cache: HashMap<(Option<ObjectId>, Option<ObjectId>), bool>,
}

impl<'a> SimplifyCtx<'a> {
    fn new(odb: &'a Odb) -> Self {
        SimplifyCtx {
            odb,
            nodes: HashMap::new(),
            tree_cache: HashMap::new(),
            same_cache: HashMap::new(),
        }
    }

    fn ensure_commit(&mut self, oid: ObjectId) -> Result<bool, CliError> {
        if self.nodes.contains_key(&oid) {
            return Ok(true);
        }
        let Some(obj) = self.odb.read(&oid)? else {
            return Ok(false);
        };
        if obj.kind() != ObjectKind::Commit {
            return Ok(false);
        }
        let commit = Commit::parse(obj.data())?;
        let parents = commit.parents().to_vec();
        let node = CommitNode {
            tree: *commit.tree(),
            orig_parents: parents.clone(),
            parents,
            parent_treesame: Vec::new(),
            commit_time: commit.committer().when().seconds(),
            author_time: commit.author().when().seconds(),
            uninteresting: false,
            bottom: false,
            treesame: false,
            pull_merge: false,
            omitted: false,
        };
        self.nodes.insert(oid, node);
        Ok(true)
    }

    fn load_tree(&mut self, tree_id: &ObjectId) -> Result<Option<Tree>, CliError> {
        if let Some(t) = self.tree_cache.get(tree_id) {
            return Ok(Some(t.clone()));
        }
        let Some(obj) = self.odb.read(tree_id)? else {
            return Ok(None);
        };
        if obj.kind() != ObjectKind::Tree {
            return Ok(None);
        }
        let tree = Tree::parse(obj.data())?;
        self.tree_cache.insert(*tree_id, tree.clone());
        Ok(Some(tree))
    }

    /// Returns `true` iff `tree_a` and `tree_b` are identical for all paths matching `pathspec`.
    /// Never reads blob objects and skips equal subtrees and non-matching directory prefixes.
    fn trees_same_under_pathspec(
        &mut self,
        tree_a: Option<ObjectId>,
        tree_b: Option<ObjectId>,
        pathspec: &Pathspec,
    ) -> Result<bool, CliError> {
        if tree_a == tree_b {
            return Ok(true);
        }
        let key = if tree_a <= tree_b {
            (tree_a, tree_b)
        } else {
            (tree_b, tree_a)
        };
        if let Some(&cached) = self.same_cache.get(&key) {
            return Ok(cached);
        }
        let same = self.trees_same_rec(tree_a, tree_b, &[], pathspec)?;
        self.same_cache.insert(key, same);
        Ok(same)
    }

    fn trees_same_rec(
        &mut self,
        old_id: Option<ObjectId>,
        new_id: Option<ObjectId>,
        prefix: &[u8],
        pathspec: &Pathspec,
    ) -> Result<bool, CliError> {
        if old_id == new_id {
            return Ok(true);
        }
        let old_tree = match old_id {
            Some(id) => self.load_tree(&id)?,
            None => None,
        };
        let new_tree = match new_id {
            Some(id) => self.load_tree(&id)?,
            None => None,
        };
        let old_entries = old_tree.as_ref().map(|t| t.entries()).unwrap_or(&[]);
        let new_entries = new_tree.as_ref().map(|t| t.entries()).unwrap_or(&[]);

        let (mut oi, mut ni) = (0usize, 0usize);
        while oi < old_entries.len() || ni < new_entries.len() {
            let ord = match (old_entries.get(oi), new_entries.get(ni)) {
                (Some(o), Some(n)) => cmp_tree_entries(
                    o.name(),
                    o.mode() == FileMode::Tree,
                    n.name(),
                    n.mode() == FileMode::Tree,
                ),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => break,
            };

            match ord {
                std::cmp::Ordering::Less => {
                    let o = &old_entries[oi];
                    oi += 1;
                    let child = join_path_bytes(prefix, o.name());
                    if o.mode() == FileMode::Tree {
                        if pathspec.matches_prefix(&child) || pathspec.matches(&child, true) {
                            if !self.trees_same_rec(Some(*o.id()), None, &child, pathspec)? {
                                return Ok(false);
                            }
                        }
                    } else if pathspec.matches(&child, false) {
                        return Ok(false);
                    }
                }
                std::cmp::Ordering::Greater => {
                    let n = &new_entries[ni];
                    ni += 1;
                    let child = join_path_bytes(prefix, n.name());
                    if n.mode() == FileMode::Tree {
                        if pathspec.matches_prefix(&child) || pathspec.matches(&child, true) {
                            if !self.trees_same_rec(None, Some(*n.id()), &child, pathspec)? {
                                return Ok(false);
                            }
                        }
                    } else if pathspec.matches(&child, false) {
                        return Ok(false);
                    }
                }
                std::cmp::Ordering::Equal => {
                    let o = &old_entries[oi];
                    let n = &new_entries[ni];
                    oi += 1;
                    ni += 1;
                    if o.mode() == n.mode() && o.id() == n.id() {
                        continue;
                    }
                    let child = join_path_bytes(prefix, o.name());
                    if o.mode() == FileMode::Tree && n.mode() == FileMode::Tree {
                        if pathspec.matches_prefix(&child) || pathspec.matches(&child, true) {
                            if !self.trees_same_rec(
                                Some(*o.id()),
                                Some(*n.id()),
                                &child,
                                pathspec,
                            )? {
                                return Ok(false);
                            }
                        }
                    } else if pathspec.matches(&child, false) {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    /// Marks immediate parents of `start` as `UNINTERESTING` (following only first parent when
    /// `exclude_first_parent_only` is set) and pushes them onto `pq`. Only cascades eagerly into
    /// commits already in `visited_interesting` (to handle skewed commit timestamps without
    /// walking deep uninteresting history).
    fn propagate_uninteresting(
        &mut self,
        start: ObjectId,
        exclude_first_parent_only: bool,
        visited_interesting: &HashSet<ObjectId>,
        pq: &mut BinaryHeap<(i64, Reverse<usize>, ObjectId)>,
        in_pq: &mut HashSet<ObjectId>,
        seq: &mut usize,
    ) -> Result<(), CliError> {
        let mut queue = VecDeque::new();
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            if !self.ensure_commit(u)? {
                continue;
            }
            let parents: Vec<ObjectId> = {
                let n = self.nodes.get(&u).unwrap();
                if exclude_first_parent_only {
                    n.orig_parents.first().copied().into_iter().collect()
                } else {
                    n.orig_parents.clone()
                }
            };
            for p in parents {
                if !self.ensure_commit(p)? {
                    continue;
                }
                let p_node = self.nodes.get_mut(&p).unwrap();
                if !p_node.uninteresting {
                    p_node.uninteresting = true;
                    let p_time = p_node.commit_time;
                    if in_pq.insert(p) {
                        *seq += 1;
                        pq.push((p_time, Reverse(*seq), p));
                    }
                    if visited_interesting.contains(&p) {
                        queue.push_back(p);
                    }
                }
            }
        }
        Ok(())
    }

    /// Evaluates `TREESAME` for `cid` in DEFAULT (non-`--full-history`) mode.
    /// For merges that are `TREESAME` to any parent, prunes `parents` to `[first_treesame_parent]`.
    fn simplify_commit_default(
        &mut self,
        cid: ObjectId,
        pathspec: &Pathspec,
        first_parent: bool,
        show_pulls: bool,
    ) -> Result<(), CliError> {
        let (c_tree, mut parents) = {
            let n = self.nodes.get(&cid).unwrap();
            let mut ps = n.orig_parents.clone();
            if first_parent && ps.len() > 1 {
                ps.truncate(1);
            }
            (n.tree, ps)
        };

        if parents.is_empty() {
            let same = self.trees_same_under_pathspec(Some(c_tree), None, pathspec)?;
            let n = self.nodes.get_mut(&cid).unwrap();
            n.parents.clear();
            n.parent_treesame.clear();
            n.treesame = same;
            return Ok(());
        }

        if parents.len() == 1 {
            let p0 = parents[0];
            let p_tree = if self.ensure_commit(p0)? {
                Some(self.nodes[&p0].tree)
            } else {
                None
            };
            let same = self.trees_same_under_pathspec(Some(c_tree), p_tree, pathspec)?;
            let n = self.nodes.get_mut(&cid).unwrap();
            n.parents = parents;
            n.parent_treesame = vec![same];
            n.treesame = same;
            return Ok(());
        }

        // Merge commit (>= 2 parents) in default mode:
        let mut p_same_list = Vec::with_capacity(parents.len());
        let mut first_same_idx: Option<usize> = None;
        for (idx, &p) in parents.iter().enumerate() {
            let p_tree = if self.ensure_commit(p)? {
                Some(self.nodes[&p].tree)
            } else {
                None
            };
            let same = self.trees_same_under_pathspec(Some(c_tree), p_tree, pathspec)?;
            p_same_list.push(same);
            if same && first_same_idx.is_none() {
                first_same_idx = Some(idx);
                break;
            }
        }

        if let Some(same_idx) = first_same_idx {
            let chosen = parents[same_idx];
            let is_pull = show_pulls && same_idx > 0;
            let n = self.nodes.get_mut(&cid).unwrap();
            n.parents = vec![chosen];
            n.parent_treesame = vec![true];
            n.treesame = !is_pull;
            n.pull_merge = is_pull;
        } else {
            let n = self.nodes.get_mut(&cid).unwrap();
            n.parents = std::mem::take(&mut parents);
            n.parent_treesame = p_same_list;
            n.treesame = false;
            n.pull_merge = false;
        }
        Ok(())
    }

    /// Evaluates per-parent `TREESAME` for `cid` in `--full-history` / `--simplify-merges` /
    /// `--ancestry-path` mode, after `UNINTERESTING` and `BOTTOM` flags are finalized.
    fn simplify_commit_full(
        &mut self,
        cid: ObjectId,
        pathspec: &Pathspec,
        first_parent: bool,
        show_pulls: bool,
    ) -> Result<(), CliError> {
        let (c_tree, parents) = {
            let n = self.nodes.get(&cid).unwrap();
            let mut ps = n.orig_parents.clone();
            if first_parent && ps.len() > 1 {
                ps.truncate(1);
            }
            (n.tree, ps)
        };

        if parents.is_empty() {
            let same = self.trees_same_under_pathspec(Some(c_tree), None, pathspec)?;
            let n = self.nodes.get_mut(&cid).unwrap();
            n.parents.clear();
            n.parent_treesame.clear();
            n.treesame = same;
            n.pull_merge = false;
            return Ok(());
        }

        if parents.len() == 1 {
            let p0 = parents[0];
            let p_tree = if self.ensure_commit(p0)? {
                Some(self.nodes[&p0].tree)
            } else {
                None
            };
            let same = self.trees_same_under_pathspec(Some(c_tree), p_tree, pathspec)?;
            let n = self.nodes.get_mut(&cid).unwrap();
            n.parents = parents;
            n.parent_treesame = vec![same];
            n.treesame = same;
            n.pull_merge = false;
            return Ok(());
        }

        // Merge commit (>= 2 parents): evaluate TREESAME against every parent.
        let mut p_same_list = Vec::with_capacity(parents.len());
        let mut relevant_parents = 0usize;
        let mut relevant_change = false;
        let mut single_relevant: Option<ObjectId> = None;
        let mut any_change = false;

        for &p in &parents {
            let p_tree = if self.ensure_commit(p)? {
                Some(self.nodes[&p].tree)
            } else {
                None
            };
            let same = self.trees_same_under_pathspec(Some(c_tree), p_tree, pathspec)?;
            p_same_list.push(same);
            if !same {
                any_change = true;
            }
            let is_rel = self
                .nodes
                .get(&p)
                .map_or(true, |pn| !pn.uninteresting || pn.bottom);
            if is_rel {
                relevant_parents += 1;
                single_relevant = Some(p);
                if !same {
                    relevant_change = true;
                }
            }
        }

        let is_pull =
            show_pulls && !p_same_list[0] && p_same_list.iter().skip(1).any(|&s| s);

        let n = self.nodes.get_mut(&cid).unwrap();
        n.pull_merge = is_pull;
        if relevant_change {
            n.parents = parents;
            n.parent_treesame = p_same_list;
            n.treesame = false;
        } else if relevant_parents == 1 {
            // Merge has only ONE relevant parent and is TREESAME to it:
            // prune irrelevant parents so parent rewriting treats it as single-parent TREESAME.
            let rel_p = single_relevant.unwrap();
            n.parents = vec![rel_p];
            n.parent_treesame = vec![true];
            n.treesame = true;
            // If it was pruned to a single relevant parent and is TREESAME to it, it is not a pull.
            if parents.first() == Some(&rel_p) {
                n.pull_merge = false;
            }
        } else if relevant_parents >= 2 {
            // TREESAME to all >= 2 relevant parents.
            n.parents = parents;
            n.parent_treesame = p_same_list;
            n.treesame = true;
        } else {
            // Zero relevant parents (all parents are non-bottom UNINTERESTING).
            n.parents = parents;
            n.parent_treesame = p_same_list;
            n.treesame = !any_change;
        }
        Ok(())
    }
}

fn cmp_tree_entries(a_name: &[u8], a_dir: bool, b_name: &[u8], b_dir: bool) -> std::cmp::Ordering {
    let min_len = a_name.len().min(b_name.len());
    match a_name[..min_len].cmp(&b_name[..min_len]) {
        std::cmp::Ordering::Equal => {
            let a_next = a_name
                .get(min_len)
                .copied()
                .or(if a_dir { Some(b'/') } else { None });
            let b_next = b_name
                .get(min_len)
                .copied()
                .or(if b_dir { Some(b'/') } else { None });
            a_next.cmp(&b_next)
        }
        ord => ord,
    }
}

fn join_path_bytes(prefix: &[u8], name: &[u8]) -> Vec<u8> {
    if prefix.is_empty() {
        name.to_vec()
    } else {
        let mut out = Vec::with_capacity(prefix.len() + 1 + name.len());
        out.extend_from_slice(prefix);
        out.push(b'/');
        out.extend_from_slice(name);
        out
    }
}

/// Executes the full Git 2.39.5 history-simplification, ancestry-path, topological/date sorting,
/// and parent-rewriting pipeline.
pub(crate) fn run_simplified_walk(
    odb: &Odb,
    w: &WalkOpts,
    pathspec: Option<&Pathspec>,
) -> Result<SimplifiedWalk, CliError> {
    let empty_tree = empty_tree_oid();
    let has_pathspec = pathspec.is_some();
    let full_history = w.full_history || w.simplify_merges || (w.ancestry_path && has_pathspec);
    let rewrite_parents = w.parents || w.children || w.simplify_merges || w.graph;

    let sort_mode = if w.order_explicit {
        w.sort_mode
    } else if w.simplify_merges || w.graph {
        SortMode::Topo
    } else {
        SortMode::DefaultCommitDate
    };

    // Phase 0: Resolve positive tips and negative/bottom tips (including symmetric merge bases).
    let mut pos_tips: Vec<ObjectId> = Vec::new();
    let mut seen_pos: HashSet<ObjectId> = HashSet::new();
    for &id in &w.include {
        if id == empty_tree {
            continue;
        }
        if let Ok(cid) = peel_to_commit(odb, &id) {
            if seen_pos.insert(cid) {
                pos_tips.push(cid);
            }
        }
    }

    let mut neg_tips: Vec<ObjectId> = Vec::new();
    let mut seen_neg: HashSet<ObjectId> = HashSet::new();
    for &id in &w.exclude {
        if id == empty_tree {
            continue;
        }
        if let Ok(cid) = peel_to_commit(odb, &id) {
            if seen_neg.insert(cid) {
                neg_tips.push(cid);
            }
        }
    }
    if w.symmetric && !w.left_tips.is_empty() && !w.right_tips.is_empty() {
        let mut left_commits = Vec::new();
        for &l in &w.left_tips {
            if let Ok(lc) = peel_to_commit(odb, &l) {
                left_commits.push(lc);
            }
        }
        let mut right_commits = Vec::new();
        for &r in &w.right_tips {
            if let Ok(rc) = peel_to_commit(odb, &r) {
                right_commits.push(rc);
            }
        }
        for lc in &left_commits {
            for rc in &right_commits {
                for mb in merge_base_all(odb, lc, rc)? {
                    if seen_neg.insert(mb) {
                        neg_tips.push(mb);
                    }
                }
            }
        }
    }

    if pos_tips.is_empty() {
        return Ok(SimplifiedWalk {
            commits: Vec::new(),
            rewritten_parents: HashMap::new(),
            simplified_to: HashMap::new(),
            boundaries: Vec::new(),
        });
    }

    let mut ctx = SimplifyCtx::new(odb);

    // Phase 1: Walk commit graph with priority queue & UNINTERESTING propagation.
    let mut pq: BinaryHeap<(i64, Reverse<usize>, ObjectId)> = BinaryHeap::new();
    let mut in_pq: HashSet<ObjectId> = HashSet::new();
    let mut seq = 0usize;

    for &neg in &neg_tips {
        if ctx.ensure_commit(neg)? {
            let n = ctx.nodes.get_mut(&neg).unwrap();
            n.uninteresting = true;
            n.bottom = true;
            let ct = n.commit_time;
            if in_pq.insert(neg) {
                seq += 1;
                pq.push((ct, Reverse(seq), neg));
            }
        }
    }

    for &pos in &pos_tips {
        if ctx.ensure_commit(pos)? {
            let ct = ctx.nodes[&pos].commit_time;
            if in_pq.insert(pos) {
                seq += 1;
                pq.push((ct, Reverse(seq), pos));
            }
        }
    }

    let mut discovered: Vec<ObjectId> = Vec::new();
    let mut visited_interesting: HashSet<ObjectId> = HashSet::new();
    let mut min_interesting_time = i64::MAX;
    let mut slop = 5usize;

    while let Some((_, _, cid)) = pq.pop() {
        let is_unint = ctx.nodes[&cid].uninteresting;
        if is_unint {
            ctx.propagate_uninteresting(
                cid,
                w.exclude_first_parent_only,
                &visited_interesting,
                &mut pq,
                &mut in_pq,
                &mut seq,
            )?;
            let any_interesting_left = pq.iter().any(|(_, _, id)| !ctx.nodes[id].uninteresting);
            if !any_interesting_left {
                if ctx.nodes[&cid].commit_time < min_interesting_time {
                    if slop == 0 {
                        break;
                    }
                    slop -= 1;
                }
            } else {
                slop = 5;
            }
            continue;
        }

        if !visited_interesting.insert(cid) {
            continue;
        }
        slop = 5;
        let ct = ctx.nodes[&cid].commit_time;
        if ct < min_interesting_time {
            min_interesting_time = ct;
        }
        discovered.push(cid);

        // In default mode (pathspec present, !full_history), simplify merge parents NOW so
        // pruned side branches are never walked.
        if let Some(ps) = pathspec {
            if !full_history {
                ctx.simplify_commit_default(cid, ps, w.first_parent, w.show_pulls)?;
            } else if w.first_parent {
                let n = ctx.nodes.get_mut(&cid).unwrap();
                if n.parents.len() > 1 {
                    n.parents.truncate(1);
                }
            }
        } else if w.first_parent {
            let n = ctx.nodes.get_mut(&cid).unwrap();
            if n.parents.len() > 1 {
                n.parents.truncate(1);
            }
        }

        let next_parents = ctx.nodes[&cid].parents.clone();
        for p in next_parents {
            if !ctx.ensure_commit(p)? {
                continue;
            }
            let p_time = ctx.nodes[&p].commit_time;
            if in_pq.insert(p) {
                seq += 1;
                pq.push((p_time, Reverse(seq), p));
            }
        }
    }

    // Remove any commit that became UNINTERESTING after being discovered (due to skewed timestamps
    // or --exclude-first-parent-only late marking).
    discovered.retain(|cid| !ctx.nodes[cid].uninteresting);

    // Phase 2: `--ancestry-path[=<commit>]` filtering (BEFORE full-history TREESAME evaluation!).
    if w.ancestry_path {
        let mut anchors: Vec<ObjectId> = w.ancestry_path_commits.clone();
        if w.ancestry_path_implicit_bottoms || anchors.is_empty() {
            for &b in &neg_tips {
                if !anchors.contains(&b) {
                    anchors.push(b);
                }
            }
        }
        if !anchors.is_empty() {
            let interesting_set: HashSet<ObjectId> = discovered.iter().copied().collect();
            // Compute topological order (parents before children) over `discovered` using `orig_parents`.
            let topo_desc = kahn_sort(&discovered, &ctx.nodes, SortMode::Topo, true);
            let mut kept_ancestry: HashSet<ObjectId> = HashSet::new();

            for &anchor in &anchors {
                // 1) Ancestors of `anchor` within `interesting_set` (plus `anchor` itself if interesting).
                if interesting_set.contains(&anchor) {
                    let mut q = VecDeque::new();
                    let mut seen_a = HashSet::new();
                    q.push_back(anchor);
                    seen_a.insert(anchor);
                    while let Some(cur) = q.pop_front() {
                        kept_ancestry.insert(cur);
                        if let Some(n) = ctx.nodes.get(&cur) {
                            for &p in &n.orig_parents {
                                if interesting_set.contains(&p) && seen_a.insert(p) {
                                    q.push_back(p);
                                }
                            }
                        }
                    }
                } else if !ctx.nodes.get(&anchor).map_or(false, |n| n.uninteresting) {
                    // Anchor outside walked subgraph: walk backward from anchor stopping below range.
                    let mut q = VecDeque::new();
                    let mut seen_a = HashSet::new();
                    if ctx.ensure_commit(anchor)? {
                        q.push_back(anchor);
                        seen_a.insert(anchor);
                        while let Some(cur) = q.pop_front() {
                            if interesting_set.contains(&cur) {
                                kept_ancestry.insert(cur);
                            }
                            if ctx.nodes.get(&cur).map_or(false, |n| n.uninteresting) {
                                continue;
                            }
                            if ctx.nodes[&cur].commit_time < min_interesting_time {
                                continue;
                            }
                            let ps = ctx.nodes[&cur].orig_parents.clone();
                            for p in ps {
                                if seen_a.insert(p) && ctx.ensure_commit(p)? {
                                    q.push_back(p);
                                }
                            }
                        }
                    }
                }

                // 2) Descendants of `anchor` within `interesting_set` (bottom-up propagation).
                let mut desc: HashSet<ObjectId> = HashSet::new();
                desc.insert(anchor);
                // If anchor is strictly below BOTTOM commits, seed any BOTTOM commit descending from anchor.
                if !interesting_set.contains(&anchor) && !neg_tips.contains(&anchor) {
                    for &b in &neg_tips {
                        if is_ancestor(odb, &anchor, &b)? {
                            desc.insert(b);
                        }
                    }
                }
                for &c in topo_desc.iter().rev() {
                    if desc.contains(&c)
                        || ctx.nodes[&c]
                            .orig_parents
                            .iter()
                            .any(|p| desc.contains(p))
                    {
                        desc.insert(c);
                        kept_ancestry.insert(c);
                    }
                }
            }

            // Mark commits outside the ancestry path as UNINTERESTING (and NOT BOTTOM).
            for &cid in &discovered {
                if !kept_ancestry.contains(&cid) {
                    let n = ctx.nodes.get_mut(&cid).unwrap();
                    n.uninteresting = true;
                    n.bottom = false;
                    n.omitted = true;
                }
            }
            discovered.retain(|cid| kept_ancestry.contains(cid));
        }
    }

    // Phase 3: Full-history `TREESAME` evaluation (now that `UNINTERESTING`/`BOTTOM` are final).
    if let Some(ps) = pathspec {
        if full_history {
            let ids = discovered.clone();
            for cid in ids {
                ctx.simplify_commit_full(cid, ps, w.first_parent, w.show_pulls)?;
            }
        }
    }

    // Phase 4: Topological / Date / Author-Date sort BEFORE dropping simplified commits!
    if sort_mode != SortMode::DefaultCommitDate {
        discovered = kahn_sort(&discovered, &ctx.nodes, sort_mode, false);
    }

    // Phase 5: Simplification & parent rewriting (bottom-up over `discovered`).
    let mut simplified_to: HashMap<ObjectId, Option<ObjectId>> = HashMap::new();
    if w.simplify_merges && has_pathspec {
        simplify_merges_pass(odb, &discovered, &mut ctx.nodes, w.sparse)?;
    } else {
        // Mark omitted commits for default or `--full-history` modes.
        for &cid in &discovered {
            let n = ctx.nodes.get_mut(&cid).unwrap();
            if !has_pathspec || w.sparse {
                n.omitted = false;
            } else if full_history {
                if rewrite_parents {
                    // Under `--full-history --parents`, merges (>= 2 parents) are kept;
                    // single-parent or root TREESAME commits are omitted.
                    n.omitted = n.parents.len() <= 1 && n.treesame && !n.pull_merge;
                } else {
                    n.omitted = n.treesame && !n.pull_merge;
                }
            } else {
                // Default mode (`!full_history`)
                n.omitted = n.treesame && !n.pull_merge;
            }
        }

        if rewrite_parents && has_pathspec {
            simplified_to = rewrite_parents_pass(&discovered, &mut ctx.nodes);
        }
    }

    // Phase 6: Collect final commits, rewritten parents, and boundary commits.
    let mut commits: Vec<ObjectId> = Vec::with_capacity(discovered.len());
    let mut rewritten_parents: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();
    for &cid in &discovered {
        let n = &ctx.nodes[&cid];
        if !n.omitted {
            commits.push(cid);
            if rewrite_parents {
                rewritten_parents.insert(cid, n.parents.clone());
            }
        }
    }

    let mut boundaries: Vec<ObjectId> = Vec::new();
    if w.boundary {
        let mut seen_b: HashSet<ObjectId> = HashSet::new();
        for &cid in &commits {
            let ps = rewritten_parents
                .get(&cid)
                .unwrap_or(&ctx.nodes[&cid].parents);
            for &p in ps {
                if ctx.nodes.get(&p).map_or(false, |pn| pn.uninteresting) && seen_b.insert(p) {
                    boundaries.push(p);
                }
            }
        }
    }

    if w.reverse {
        commits.reverse();
    }

    Ok(SimplifiedWalk {
        commits,
        rewritten_parents,
        simplified_to,
        boundaries,
    })
}

/// Kahn in-degree topological sort matching Git `sort_in_topological_order`.
/// When `use_orig_parents` is true, traverses `orig_parents`; otherwise traverses `parents`.
fn kahn_sort(
    commits: &[ObjectId],
    nodes: &HashMap<ObjectId, CommitNode>,
    mode: SortMode,
    use_orig_parents: bool,
) -> Vec<ObjectId> {
    let mut in_degree: HashMap<ObjectId, usize> = HashMap::with_capacity(commits.len());
    for &c in commits {
        in_degree.insert(c, 0);
    }
    for &c in commits {
        let ps = if use_orig_parents {
            &nodes[&c].orig_parents
        } else {
            &nodes[&c].parents
        };
        for p in ps {
            if let Some(deg) = in_degree.get_mut(p) {
                *deg += 1;
            }
        }
    }

    let mut sorted = Vec::with_capacity(commits.len());
    match mode {
        SortMode::Topo => {
            // Seed LIFO stack so the newest zero-indegree commit is popped first.
            let mut stack: Vec<ObjectId> = commits
                .iter()
                .copied()
                .filter(|c| in_degree[c] == 0)
                .collect();
            stack.reverse();
            while let Some(c) = stack.pop() {
                sorted.push(c);
                let ps = if use_orig_parents {
                    &nodes[&c].orig_parents
                } else {
                    &nodes[&c].parents
                };
                // Push newly ready parents in forward parent order (`parents[0]`, `parents[1]`, ...)
                // so later parents sit on top of the LIFO stack (matching Git `sort_in_topological_order`).
                for &p in ps {
                    if let Some(deg) = in_degree.get_mut(&p) {
                        *deg -= 1;
                        if *deg == 0 {
                            stack.push(p);
                        }
                    }
                }
            }
        }
        SortMode::Date | SortMode::AuthorDate | SortMode::DefaultCommitDate => {
            let mut heap: BinaryHeap<(i64, Reverse<usize>, ObjectId)> = BinaryHeap::new();
            let mut seq = 0usize;
            for &c in commits {
                if in_degree[&c] == 0 {
                    seq += 1;
                    let ts = if mode == SortMode::AuthorDate {
                        nodes[&c].author_time
                    } else {
                        nodes[&c].commit_time
                    };
                    heap.push((ts, Reverse(seq), c));
                }
            }
            while let Some((_, _, c)) = heap.pop() {
                sorted.push(c);
                let ps = if use_orig_parents {
                    &nodes[&c].orig_parents
                } else {
                    &nodes[&c].parents
                };
                for &p in ps {
                    if let Some(deg) = in_degree.get_mut(&p) {
                        *deg -= 1;
                        if *deg == 0 {
                            seq += 1;
                            let ts = if mode == SortMode::AuthorDate {
                                nodes[&p].author_time
                            } else {
                                nodes[&p].commit_time
                            };
                            heap.push((ts, Reverse(seq), p));
                        }
                    }
                }
            }
        }
    }

    // Defensive fallback in case of corrupted cyclic commit graph: append any unvisited nodes.
    if sorted.len() < commits.len() {
        let seen: HashSet<ObjectId> = sorted.iter().copied().collect();
        for &c in commits {
            if !seen.contains(&c) {
                sorted.push(c);
            }
        }
    }
    sorted
}

/// Bottom-up parent rewriting for `--parents` / `--children` / `--graph` (without `--simplify-merges`).
fn rewrite_parents_pass(
    discovered: &[ObjectId],
    nodes: &mut HashMap<ObjectId, CommitNode>,
) -> HashMap<ObjectId, Option<ObjectId>> {
    // Ensure bottom-up order (parents before children) even if `discovered` was in CommitDate order.
    let topo = kahn_sort(discovered, nodes, SortMode::Topo, false);
    let mut simplified_to: HashMap<ObjectId, Option<ObjectId>> = HashMap::new();

    for &cid in topo.iter().rev() {
        let (orig_cur_parents, omitted) = {
            let n = &nodes[&cid];
            (n.parents.clone(), n.omitted)
        };

        let mut new_parents: Vec<ObjectId> = Vec::with_capacity(orig_cur_parents.len());
        for p in &orig_cur_parents {
            match simplified_to.get(p).copied().unwrap_or(Some(*p)) {
                Some(rp) => new_parents.push(rp),
                None => {} // Parent was a TREESAME root commit -> dropped.
            }
        }

        nodes.get_mut(&cid).unwrap().parents = new_parents.clone();

        if omitted {
            if let Some(&only_p) = new_parents.first() {
                simplified_to.insert(cid, Some(only_p));
            } else {
                simplified_to.insert(cid, None);
            }
        } else {
            simplified_to.insert(cid, Some(cid));
        }
    }
    simplified_to
}

/// Bottom-up `--simplify-merges` pass matching Git `simplify_merges` + `remove_redundant_parents`.
fn simplify_merges_pass(
    odb: &Odb,
    discovered: &[ObjectId],
    nodes: &mut HashMap<ObjectId, CommitNode>,
    sparse: bool,
) -> Result<(), CliError> {
    // Process strictly bottom-up (parents before children).
    let topo = kahn_sort(discovered, nodes, SortMode::Topo, false);
    let mut simplified_to: HashMap<ObjectId, Option<ObjectId>> = HashMap::new();

    for &cid in topo.iter().rev() {
        let (cur_parents, cur_ts, orig_is_root, node_treesame, pull_merge) = {
            let n = &nodes[&cid];
            (
                n.parents.clone(),
                n.parent_treesame.clone(),
                n.orig_parents.is_empty(),
                n.treesame,
                n.pull_merge,
            )
        };

        // 1. Rewrite each parent to its simplification, drop TREESAME roots (`None`), deduplicate.
        let mut new_parents: Vec<(ObjectId, bool)> = Vec::with_capacity(cur_parents.len());
        let mut dropped_treesame_root = false;
        for (idx, p) in cur_parents.iter().enumerate() {
            let ts = cur_ts.get(idx).copied().unwrap_or(false);
            match simplified_to.get(p).copied().unwrap_or(Some(*p)) {
                None => {
                    if ts {
                        dropped_treesame_root = true;
                    }
                }
                Some(rp) => {
                    if let Some(existing) = new_parents.iter_mut().find(|(id, _)| *id == rp) {
                        existing.1 |= ts;
                    } else {
                        new_parents.push((rp, ts));
                    }
                }
            }
        }

        // 2. Remove redundant parents: drop `p_i` if `p_i` is an ancestor of another parent `p_j`,
        //    NEVER letting a `!TREESAME` parent eliminate a `TREESAME` parent!
        if new_parents.len() >= 2 {
            let mut redundant = vec![false; new_parents.len()];
            for i in 0..new_parents.len() {
                let (p_i, ts_i) = new_parents[i];
                for j in 0..new_parents.len() {
                    if i == j {
                        continue;
                    }
                    let (p_j, ts_j) = new_parents[j];
                    if p_i == p_j {
                        continue;
                    }
                    // A `!TREESAME` parent cannot eliminate a `TREESAME` parent (`t6111.9` `(FB)G`).
                    if ts_i && !ts_j {
                        continue;
                    }
                    if is_ancestor(odb, &p_i, &p_j)? {
                        redundant[i] = true;
                        break;
                    }
                }
            }
            let mut filtered = Vec::with_capacity(new_parents.len());
            for (idx, item) in new_parents.into_iter().enumerate() {
                if !redundant[idx] {
                    filtered.push(item);
                }
            }
            new_parents = filtered;
        }

        // Update node's simplified parents.
        {
            let n = nodes.get_mut(&cid).unwrap();
            n.parents = new_parents.iter().map(|(p, _)| *p).collect();
            n.parent_treesame = new_parents.iter().map(|(_, ts)| *ts).collect();
        }

        // 3. Decide whether `cid` stays or collapses to its single remaining parent (or `None`).
        let (omit, replacement) = if sparse || pull_merge || new_parents.len() >= 2 {
            (false, Some(cid))
        } else if new_parents.len() == 1 {
            let (only_p, only_ts) = new_parents[0];
            if only_ts {
                (true, Some(only_p))
            } else {
                (false, Some(cid))
            }
        } else {
            // 0 parents left
            if orig_is_root {
                if node_treesame {
                    (true, None)
                } else {
                    (false, Some(cid))
                }
            } else if dropped_treesame_root {
                (true, None)
            } else {
                (false, Some(cid))
            }
        };

        nodes.get_mut(&cid).unwrap().omitted = omit;
        simplified_to.insert(cid, replacement);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::rev_list::CommitGraph;
    use rgit_object::{Signature, Timestamp, TreeEntry};
    use rgit_refs_config::{Pathspec, PathspecOptions};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SIMPLIFY_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempOdb {
        dir: PathBuf,
        odb: Odb,
    }

    impl TempOdb {
        fn new() -> Self {
            let n = SIMPLIFY_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "rgit_rev_simplify_{}_{}",
                std::process::id(),
                n
            ));
            let _ = fs::remove_dir_all(&dir);
            let obj_dir = dir.join("objects");
            fs::create_dir_all(&obj_dir).unwrap();
            let odb = Odb::open(&obj_dir).unwrap();
            TempOdb { dir, odb }
        }

        fn write_tree(&self, files: &[(&str, &[u8])]) -> ObjectId {
            let mut tree = Tree::new();
            for &(name, data) in files {
                let blob = self.odb.write(ObjectKind::Blob, data).unwrap();
                tree.insert(TreeEntry::new(
                    FileMode::Regular,
                    name.as_bytes().to_vec(),
                    blob,
                ));
            }
            self.odb.write(ObjectKind::Tree, &tree.serialize()).unwrap()
        }

        fn write_commit(
            &self,
            tree: ObjectId,
            parents: Vec<ObjectId>,
            msg: &str,
            author_ts: i64,
            commit_ts: i64,
        ) -> ObjectId {
            let author = Signature::new("A", "a@example.com", Timestamp::new(author_ts, 0));
            let committer = Signature::new("C", "c@example.com", Timestamp::new(commit_ts, 0));
            let commit = Commit::new(tree, parents, author, committer, Vec::new(), msg.to_string());
            self.odb
                .write(ObjectKind::Commit, &commit.serialize())
                .unwrap()
        }
    }

    impl Drop for TempOdb {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn simplify_default_full_merges_and_show_pulls_with_parent_rewriting() {
        let tmp = TempOdb::new();
        let t_a = tmp.write_tree(&[("file", b"v1\n"), ("other", b"o1\n")]);
        let t_b = tmp.write_tree(&[("file", b"v2\n"), ("other", b"o1\n")]);
        let t_other = tmp.write_tree(&[("file", b"v1\n"), ("other", b"o2\n")]);
        let t_pull = tmp.write_tree(&[("file", b"v2\n"), ("other", b"o2\n")]);

        // Root A modifies `file` -> v1.
        let a = tmp.write_commit(t_a, vec![], "A\n", 100, 100);
        // Side branch B modifies `file` -> v2.
        let b = tmp.write_commit(t_b, vec![a], "B\n", 200, 200);
        // Mainline C only modifies `other` (TREESAME to A on `file`).
        let c = tmp.write_commit(t_other, vec![a], "C\n", 300, 300);
        // Pull merge M merges B into C; `file` == v2 (TREESAME to second parent B, !TREESAME to C).
        let m = tmp.write_commit(t_pull, vec![c, b], "M\n", 400, 400);
        // G merges B (first parent, !TREESAME? no, v2 -> v1 revert vs A):
        // Create G with parents [B, A] and tree `t_a` (TREESAME to A, !TREESAME to B).
        // Under `--simplify-merges`, B is a descendant of A, yet `!TREESAME` parent B must NOT
        // eliminate `TREESAME` parent A (t6111.9 invariant)!
        let g = tmp.write_commit(t_a, vec![b, a], "G\n", 500, 500);

        let ps = Pathspec::parse(&["file".to_string()], &PathspecOptions::default(), Path::new(""))
            .unwrap();

        // 1. Default simplification from M: follows TREESAME parent B -> A.
        let mut w = WalkOpts::default();
        w.include.push(m);
        let res = run_simplified_walk(&tmp.odb, &w, Some(&ps)).unwrap();
        assert_eq!(res.commits, vec![b, a]);

        // 2. `--show-pulls` from M: retains pull merge M (TREESAME to 2nd parent B, not 1st C).
        let mut w_pull = WalkOpts::default();
        w_pull.include.push(m);
        w_pull.show_pulls = true;
        w_pull.parents = true;
        let res_pull = run_simplified_walk(&tmp.odb, &w_pull, Some(&ps)).unwrap();
        assert_eq!(res_pull.commits, vec![m, b, a]);
        assert_eq!(res_pull.rewritten_parents.get(&m), Some(&vec![b]));

        // 3. `--simplify-merges --parents` from G: keeps both B and A on G!
        let mut w_sm = WalkOpts::default();
        w_sm.include.push(g);
        w_sm.simplify_merges = true;
        w_sm.parents = true;
        let res_sm = run_simplified_walk(&tmp.odb, &w_sm, Some(&ps)).unwrap();
        assert_eq!(res_sm.commits, vec![g, b, a]);
        assert_eq!(res_sm.rewritten_parents.get(&g), Some(&vec![b, a]));
    }

    #[test]
    fn simplify_ancestry_path_bottom_and_explicit_anchors() {
        let tmp = TempOdb::new();
        let t = tmp.write_tree(&[("f", b"1\n")]);
        //   A -- B -- D -- M
        //     \            /
        //      -- C ------
        let a = tmp.write_commit(t, vec![], "A\n", 100, 100);
        let b = tmp.write_commit(t, vec![a], "B\n", 200, 200);
        let c = tmp.write_commit(t, vec![a], "C\n", 250, 250);
        let d = tmp.write_commit(t, vec![b], "D\n", 300, 300);
        let m = tmp.write_commit(t, vec![d, c], "M\n", 400, 400);

        // `^B M --ancestry-path`: only commits descending from B (D and M), excluding C.
        let mut w = WalkOpts::default();
        w.include.push(m);
        w.exclude.push(b);
        w.ancestry_path = true;
        w.ancestry_path_implicit_bottoms = true;
        let res = run_simplified_walk(&tmp.odb, &w, None).unwrap();
        assert_eq!(res.commits, vec![m, d]);

        // `^A M --ancestry-path=C`: only commits on ancestry path through explicit anchor C (M and C).
        let mut w2 = WalkOpts::default();
        w2.include.push(m);
        w2.exclude.push(a);
        w2.ancestry_path = true;
        w2.ancestry_path_commits.push(c);
        let res2 = run_simplified_walk(&tmp.odb, &w2, None).unwrap();
        assert_eq!(res2.commits, vec![m, c]);
    }

    #[test]
    fn simplify_kahn_topo_date_and_author_date_orders() {
        let tmp = TempOdb::new();
        let t = tmp.write_tree(&[("f", b"1\n")]);
        // Diamond where branch 1 has older commit_ts but newer author_ts than branch 2.
        let root = tmp.write_commit(t, vec![], "root\n", 100, 100);
        let b1 = tmp.write_commit(t, vec![root], "b1\n", 500, 200);
        let b2 = tmp.write_commit(t, vec![root], "b2\n", 150, 300);
        let merge = tmp.write_commit(t, vec![b1, b2], "merge\n", 600, 400);

        // `--date-order`: commit_ts picks b2 (300) before b1 (200).
        let mut w_date = WalkOpts::default();
        w_date.include.push(merge);
        w_date.order_explicit = true;
        w_date.sort_mode = SortMode::Date;
        let res_date = run_simplified_walk(&tmp.odb, &w_date, None).unwrap();
        assert_eq!(res_date.commits, vec![merge, b2, b1, root]);

        // `--author-date-order`: author_ts picks b1 (500) before b2 (150).
        let mut w_adate = WalkOpts::default();
        w_adate.include.push(merge);
        w_adate.order_explicit = true;
        w_adate.sort_mode = SortMode::AuthorDate;
        let res_adate = run_simplified_walk(&tmp.odb, &w_adate, None).unwrap();
        assert_eq!(res_adate.commits, vec![merge, b1, b2, root]);

        // `--topo-order`: LIFO pushes parents [b1, b2] in order so b2 pops before b1.
        let mut w_topo = WalkOpts::default();
        w_topo.include.push(merge);
        w_topo.order_explicit = true;
        w_topo.sort_mode = SortMode::Topo;
        let res_topo = run_simplified_walk(&tmp.odb, &w_topo, None).unwrap();
        assert_eq!(res_topo.commits, vec![merge, b2, b1, root]);
    }

    #[test]
    fn simplify_exclude_first_parent_only() {
        let tmp = TempOdb::new();
        let t = tmp.write_tree(&[("f", b"1\n")]);
        //   A -- B -- M
        //     \      /
        //      -- S -
        let a = tmp.write_commit(t, vec![], "A\n", 100, 100);
        let b = tmp.write_commit(t, vec![a], "B\n", 200, 200);
        let s = tmp.write_commit(t, vec![a], "S\n", 250, 250);
        let m = tmp.write_commit(t, vec![b, s], "M\n", 300, 300);

        // `S ^M --exclude-first-parent-only`: ^M only excludes M -> B -> A, leaving S visible!
        let mut w = WalkOpts::default();
        w.include.push(s);
        w.exclude.push(m);
        w.exclude_first_parent_only = true;
        let res = run_simplified_walk(&tmp.odb, &w, None).unwrap();
        assert_eq!(res.commits, vec![s]);
    }

    #[test]
    fn commit_graph_diagonal_collapse_and_padding() {
        let a = ObjectId::from_bytes([1u8; 20]);
        let b = ObjectId::from_bytes([2u8; 20]);
        let c = ObjectId::from_bytes([3u8; 20]);
        let m = ObjectId::from_bytes([4u8; 20]);

        let mut g = CommitGraph::new();
        let (f1, _, p1) = g.advance(&m, &[b, c]);
        assert_eq!(f1, "*   ");
        assert_eq!(p1, vec!["|\\  "]);

        let (f2, _, p2) = g.advance(&c, &[a]);
        assert_eq!(f2, "| * ");
        assert!(p2.is_empty());

        let (f3, _, p3) = g.advance(&b, &[a]);
        assert_eq!(f3, "* | ");
        assert_eq!(p3, vec!["|/  "]);

        let (f4, _, p4) = g.advance(&a, &[]);
        assert_eq!(f4, "* ");
        assert!(p4.is_empty());
    }
}
