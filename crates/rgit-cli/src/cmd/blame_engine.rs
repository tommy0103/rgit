//! CLI blame execution engine for `git blame` and `git annotate`.
//!
//! Hidden invariants:
//! - Standard forward/reverse blame (default indent heuristic, no `--first-parent`, no grafts,
//!   at most one boundary commit, no `-M`/`-C` copy/move flags, no CRLF/contents worktree
//!   override, no `--ignore-rev`/`--ignore-revs-file`, and tracked in `HEAD` without `MERGE_HEAD`)
//!   delegates directly to `rgit_revwalk_diff::blame_range_detailed`, preserving the bounded-I/O
//!   real-repo fast path (`fftools/ffmpeg.c`, `Objects/dictobject.c`).
//! - When `--first-parent`, `--no-indent-heuristic` / `diff.indentHeuristic=false`, `.git/info/grafts`
//!   (`$GIT_GRAFT_FILE`), multiple boundary commits, `-M[<num>]` / `-C[<num>]` (levels 1/2/3),
//!   CRLF-normalized / `--contents` worktree overrides, newly staged/renamed index files,
//!   `MERGE_HEAD`, or ignored revisions (`--ignore-rev` / `--ignore-revs-file`) are active, this
//!   module runs the CLI forward or reverse blame engine directly using
//!   `cmd::diff_algo::compute_blob_hunks` and `cmd::blame_fuzzy::fuzzy_find_matching_lines`.
//! - Commit summaries follow Git's `get_commit_info` rule: the first non-blank line (skipping
//!   lines containing only whitespace, preserving leading spaces on the chosen line, stripping
//!   only trailing `\r`), with `(<40-hex-oid>)` fallback.

use crate::cli_util::{peel_to_commit, CliError};
use crate::cmd::blame_fuzzy::fuzzy_find_matching_lines;
use crate::cmd::diff_algo::compute_blob_hunks;
use crate::cmd::diff_opts::DiffCliOpts;
use rgit_index_worktree::Index;
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Signature, Timestamp, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{RefStore, RepoPaths};
use rgit_revwalk_diff::{
    blame_range_detailed, diff_trees, similarity_score, BlameCommitMeta, BlameLine, BlameOptions,
    BlameResult, DetailedBlameResult, DiffAlgorithm, DiffOptions, DiffStatus, Hunk,
};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// Inputs for a single CLI blame execution.
pub(crate) struct BlameEngineRequest<'a> {
    pub(crate) odb: &'a Odb,
    pub(crate) paths: &'a RepoPaths,
    pub(crate) rel_path: &'a [u8],
    pub(crate) start_rev: Option<&'a ObjectId>,
    /// Optional explicit parent commit for synthetic `--contents` blame (overrides `HEAD`).
    pub(crate) fake_parent: Option<&'a ObjectId>,
    pub(crate) boundary_revs: &'a [ObjectId],
    /// Sorted, disjoint, non-adjacent 1-based inclusive line ranges. Empty slice means full file.
    pub(crate) line_ranges: &'a [(usize, usize)],
    pub(crate) blame_opts: &'a BlameOptions,
    pub(crate) first_parent: bool,
    pub(crate) indent_heuristic: bool,
    pub(crate) grafts: &'a HashMap<ObjectId, Vec<ObjectId>>,
    /// Whether intra-file line movement detection (`-M`) is enabled.
    pub(crate) detect_moves: bool,
    /// Minimum alphanumeric character score for `-M[<num>]` (default 20).
    pub(crate) move_score: usize,
    /// Copy detection aggressiveness: `0` = off, `1` = `-C`, `2` = `-C -C`, `3` = `-C -C -C`.
    pub(crate) copy_level: u8,
    /// Minimum alphanumeric character score for `-C[<num>]` (default 40).
    pub(crate) copy_score: usize,
    /// Optional pre-loaded / CRLF-cleaned worktree or `--contents` bytes.
    pub(crate) worktree_override: Option<&'a [u8]>,
    /// True when blaming a worktree file absent from `HEAD` (e.g. newly staged or renamed in index).
    pub(crate) worktree_not_in_head: bool,
    /// True when `.git/MERGE_HEAD` exists during worktree blame.
    pub(crate) has_merge_head: bool,
}

/// Per-line ignored-revision metadata tracked by the CLI blame engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CliBlameLineFlags {
    /// True if blame for this line passed through an ignored commit (`blame.markIgnoredLines`).
    pub(crate) ignored: bool,
    /// True if this line remained unblamable on an ignored commit (`blame.markUnblamableLines`).
    pub(crate) unblamable: bool,
}

/// Output of `run_blame_engine`, pairing `DetailedBlameResult` with parallel per-line flags.
#[derive(Default)]
pub(crate) struct CliBlameResult {
    pub(crate) detailed: DetailedBlameResult,
    pub(crate) line_flags: Vec<CliBlameLineFlags>,
}

/// Runs blame using either the bounded-I/O library fast path or the full CLI engine.
pub(crate) fn run_blame_engine(req: &BlameEngineRequest<'_>) -> Result<CliBlameResult, CliError> {
    let use_fast_path = req.indent_heuristic
        && !req.first_parent
        && req.grafts.is_empty()
        && req.boundary_revs.len() <= 1
        && !req.detect_moves
        && req.copy_level == 0
        && req.worktree_override.is_none()
        && !req.worktree_not_in_head
        && !req.has_merge_head
        && req.fake_parent.is_none()
        && req.blame_opts.ignore_revs.is_empty();

    if use_fast_path {
        let end_rev = req.boundary_revs.first();
        let ranges: Vec<Option<(usize, usize)>> = if req.line_ranges.is_empty() {
            vec![None]
        } else {
            req.line_ranges.iter().copied().map(Some).collect()
        };

        let mut combined = DetailedBlameResult::default();
        let rel_str = String::from_utf8_lossy(req.rel_path);
        for range in ranges {
            let mut opts = req.blame_opts.clone();
            opts.line_range = range;
            let part = blame_range_detailed(
                req.odb,
                req.paths,
                Path::new(rel_str.as_ref()),
                req.start_rev,
                end_rev,
                &opts,
            )?;
            combined.result.lines.extend(part.result.lines);
            combined.commit_meta.extend(part.commit_meta);
            combined.origin_previous.extend(part.origin_previous);
            combined.commits_loaded += part.commits_loaded;
            combined.blobs_loaded += part.blobs_loaded;
        }
        fixup_blank_summaries(req.odb, &mut combined);
        let line_flags = vec![CliBlameLineFlags::default(); combined.result.lines.len()];
        return Ok(CliBlameResult {
            detailed: combined,
            line_flags,
        });
    }

    if req.blame_opts.reverse {
        blame_cli_reverse(req)
    } else {
        blame_cli_forward(req)
    }
}

/// Formats commit summary matching Git's `get_commit_info` (`blame.c`):
/// skips leading blank (whitespace-only) lines, takes the first non-blank line preserving its
/// leading whitespace and stripping trailing `\r`, or falls back to `(<40-hex-oid>)`.
pub(crate) fn format_blame_summary_first_non_blank(oid: &ObjectId, message: &str) -> String {
    for line in message.split('\n') {
        let trimmed_cr = line.strip_suffix('\r').unwrap_or(line);
        if !trimmed_cr.trim().is_empty() {
            return trimmed_cr.to_string();
        }
    }
    format!("({})", oid)
}

/// Fixes up any blamed lines whose cached summary is whitespace-only (e.g. a commit whose message
/// begins with spaces-only lines before the subject) without doing any extra ODB I/O in the
/// common case.
fn fixup_blank_summaries(odb: &Odb, detailed: &mut DetailedBlameResult) {
    let mut cache: HashMap<ObjectId, String> = HashMap::new();
    for line in &mut detailed.result.lines {
        if !line.commit.is_null() && line.summary.trim().is_empty() {
            let fixed = cache.entry(line.commit).or_insert_with(|| {
                if let Ok(Some(obj)) = odb.read(&line.commit) {
                    if obj.kind() == ObjectKind::Commit {
                        if let Ok(c) = Commit::parse(obj.data()) {
                            return format_blame_summary_first_non_blank(&line.commit, c.message());
                        }
                    }
                }
                line.summary.clone()
            });
            line.summary = fixed.clone();
        }
    }
}

/// Looks up a single blob path inside `tree_id` without reading unrelated subtrees.
pub(crate) fn lookup_blob_in_tree_path(
    odb: &Odb,
    tree_id: &ObjectId,
    rel_path: &[u8],
) -> Result<Option<ObjectId>, CliError> {
    let mut cur = *tree_id;
    let parts: Vec<&[u8]> = rel_path.split(|&b| b == b'/').collect();
    for (idx, part) in parts.iter().enumerate() {
        let Some(obj) = odb.read(&cur)? else {
            return Ok(None);
        };
        if obj.kind() != ObjectKind::Tree {
            return Ok(None);
        }
        let tree = Tree::parse(obj.data())?;
        let Some(entry) = tree.get(part) else {
            return Ok(None);
        };
        if idx + 1 == parts.len() {
            if entry.mode().is_tree() || entry.mode().is_gitlink() {
                return Ok(None);
            }
            return Ok(Some(*entry.id()));
        } else {
            if !entry.mode().is_tree() {
                return Ok(None);
            }
            cur = *entry.id();
        }
    }
    Ok(None)
}

/// Splits raw file bytes into lines without trailing `\n` (preserving `\r` and incomplete last line).
pub(crate) fn split_lines_no_nl(raw: &[u8]) -> Vec<Vec<u8>> {
    if raw.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut start = 0usize;
    for (i, &b) in raw.iter().enumerate() {
        if b == b'\n' {
            lines.push(raw[start..i].to_vec());
            start = i + 1;
        }
    }
    if start < raw.len() {
        lines.push(raw[start..].to_vec());
    }
    lines
}

// ===========================================================================
// Internal CLI Blame Data Structures
// ===========================================================================

#[derive(Clone, Debug)]
struct CliBlameEntry {
    /// 0-based start line in the final blamed file.
    lno: usize,
    /// Number of lines in this contiguous span.
    num_lines: usize,
    /// 0-based start line in the suspect commit's file.
    s_lno: usize,
    /// True if this span passed through at least one ignored commit.
    ignored: bool,
    /// True if this span remained unblamable on an ignored commit.
    unblamable: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CliOriginKey {
    commit: ObjectId,
    path: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CliQueueItem {
    priority_time: i64,
    seq: u64,
    key: CliOriginKey,
}

impl Ord for CliQueueItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority_time
            .cmp(&other.priority_time)
            .then_with(|| other.seq.cmp(&self.seq))
            .then_with(|| self.key.commit.cmp(&other.key.commit))
            .then_with(|| self.key.path.cmp(&other.key.path))
    }
}

impl PartialOrd for CliQueueItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct CliCommitInfo {
    tree: ObjectId,
    parents: Vec<ObjectId>,
    commit_time: i64,
    author: Signature,
    committer: Signature,
    summary: String,
}

struct CliBlamedSpan {
    lno: usize,
    num_lines: usize,
    s_lno: usize,
    commit: ObjectId,
    path: Vec<u8>,
    ignored: bool,
    unblamable: bool,
}

struct CliLoadedBlob {
    raw: Vec<u8>,
    lines: Vec<Vec<u8>>,
}

struct CliBlameCaches<'a> {
    odb: &'a Odb,
    grafts: &'a HashMap<ObjectId, Vec<ObjectId>>,
    commits: HashMap<ObjectId, CliCommitInfo>,
    blobs: HashMap<ObjectId, CliLoadedBlob>,
    trees: HashMap<ObjectId, Tree>,
    commits_loaded: usize,
    blobs_loaded: usize,
}

impl<'a> CliBlameCaches<'a> {
    fn new(odb: &'a Odb, grafts: &'a HashMap<ObjectId, Vec<ObjectId>>) -> Self {
        Self {
            odb,
            grafts,
            commits: HashMap::new(),
            blobs: HashMap::new(),
            trees: HashMap::new(),
            commits_loaded: 0,
            blobs_loaded: 0,
        }
    }

    fn load_commit(&mut self, oid: &ObjectId) -> Result<&CliCommitInfo, CliError> {
        if !self.commits.contains_key(oid) {
            let obj = self
                .odb
                .read(oid)?
                .ok_or_else(|| CliError::fatal(format!("commit {} not found", oid)))?;
            if obj.kind() != ObjectKind::Commit {
                return Err(CliError::fatal(format!("object {} is not a commit", oid)));
            }
            let c = Commit::parse(obj.data())?;
            let parents = match self.grafts.get(oid) {
                Some(grafted) => grafted.clone(),
                None => c.parents().to_vec(),
            };
            let info = CliCommitInfo {
                tree: *c.tree(),
                parents,
                commit_time: c.committer().when().seconds(),
                author: c.author().clone(),
                committer: c.committer().clone(),
                summary: format_blame_summary_first_non_blank(oid, c.message()),
            };
            self.commits.insert(*oid, info);
            self.commits_loaded += 1;
        }
        Ok(&self.commits[oid])
    }

    fn load_blob(&mut self, oid: &ObjectId) -> Result<&CliLoadedBlob, CliError> {
        if !self.blobs.contains_key(oid) {
            let obj = self
                .odb
                .read(oid)?
                .ok_or_else(|| CliError::fatal(format!("blob {} not found", oid)))?;
            let raw = obj.into_data();
            let lines = split_lines_no_nl(&raw);
            self.blobs.insert(*oid, CliLoadedBlob { raw, lines });
            self.blobs_loaded += 1;
        }
        Ok(&self.blobs[oid])
    }

    fn load_tree(&mut self, oid: &ObjectId) -> Result<&Tree, CliError> {
        if !self.trees.contains_key(oid) {
            let obj = self
                .odb
                .read(oid)?
                .ok_or_else(|| CliError::fatal(format!("tree {} not found", oid)))?;
            if obj.kind() != ObjectKind::Tree {
                return Err(CliError::fatal(format!("object {} is not a tree", oid)));
            }
            let tree = Tree::parse(obj.data())?;
            self.trees.insert(*oid, tree);
        }
        Ok(&self.trees[oid])
    }

    /// Recursively collects all non-tree, non-gitlink `(path, blob_oid)` entries in `tree_id`.
    fn collect_tree_blobs(&mut self, tree_id: &ObjectId) -> Result<Vec<(Vec<u8>, ObjectId)>, CliError> {
        let mut out = Vec::new();
        let mut stack: Vec<(ObjectId, Vec<u8>)> = vec![(*tree_id, Vec::new())];
        while let Some((tid, prefix)) = stack.pop() {
            let entries: Vec<(FileMode, Vec<u8>, ObjectId)> = {
                let tree = self.load_tree(&tid)?;
                tree.entries()
                    .iter()
                    .map(|e| (e.mode(), e.name().to_vec(), *e.id()))
                    .collect()
            };
            for (mode, name, oid) in entries {
                let mut full = prefix.clone();
                if !full.is_empty() {
                    full.push(b'/');
                }
                full.extend_from_slice(&name);
                if mode.is_tree() {
                    stack.push((oid, full));
                } else if !mode.is_gitlink() {
                    out.push((full, oid));
                }
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(out)
    }
}

fn path_basename(path: &[u8]) -> &[u8] {
    match path.iter().rposition(|&b| b == b'/') {
        Some(pos) => &path[pos + 1..],
        None => path,
    }
}

fn normalize_line_for_blame(line: &[u8], ignore_whitespace: bool) -> Vec<u8> {
    if !ignore_whitespace {
        return line.to_vec();
    }
    line.iter()
        .copied()
        .filter(|b| !b.is_ascii_whitespace())
        .collect()
}

fn alnum_score(line: &[u8]) -> usize {
    line.iter().filter(|b| b.is_ascii_alphanumeric()).count()
}

/// Finds contiguous moved/copied line blocks from `remaining` (in `target_lines`) inside
/// `src_lines`, requiring each matched block's alphanumeric character count to be `>= min_score`.
///
/// Returns `(passed_entries, still_remaining, total_matched_score, total_matched_lines)`.
fn find_moved_or_copied_lines(
    remaining: &[CliBlameEntry],
    target_lines: &[Vec<u8>],
    src_lines: &[Vec<u8>],
    ignore_whitespace: bool,
    min_score: usize,
) -> (Vec<CliBlameEntry>, Vec<CliBlameEntry>, usize, usize) {
    let min_alnum = min_score.max(1);
    if remaining.is_empty() || src_lines.is_empty() {
        return (Vec::new(), remaining.to_vec(), 0, 0);
    }

    let norm_src: Vec<Vec<u8>> = src_lines
        .iter()
        .map(|l| normalize_line_for_blame(l, ignore_whitespace))
        .collect();
    let mut src_index: HashMap<&[u8], Vec<usize>> = HashMap::new();
    for (idx, line) in norm_src.iter().enumerate() {
        src_index.entry(line.as_slice()).or_default().push(idx);
    }

    let mut passed = Vec::new();
    let mut still_remaining = Vec::new();
    let mut total_score = 0usize;
    let mut total_lines = 0usize;

    for entry in remaining {
        let mut work = vec![entry.clone()];
        while let Some(cur) = work.pop() {
            let mut best_match: Option<(usize, usize, usize, usize)> = None; // (t_off, s_pos, len, score)
            let start = cur.s_lno;
            let end = cur.s_lno + cur.num_lines;

            let mut t_pos = start;
            while t_pos < end {
                let norm_t = normalize_line_for_blame(&target_lines[t_pos], ignore_whitespace);
                if let Some(candidates) = src_index.get(norm_t.as_slice()) {
                    for &s_pos in candidates {
                        let mut run_len = 1usize;
                        let mut score = alnum_score(&target_lines[t_pos]);
                        while t_pos + run_len < end && s_pos + run_len < src_lines.len() {
                            let nt = normalize_line_for_blame(
                                &target_lines[t_pos + run_len],
                                ignore_whitespace,
                            );
                            if nt == norm_src[s_pos + run_len] {
                                score += alnum_score(&target_lines[t_pos + run_len]);
                                run_len += 1;
                            } else {
                                break;
                            }
                        }
                        if score >= min_alnum {
                            let better = match best_match {
                                None => true,
                                Some((_, _, best_len, best_score)) => {
                                    score > best_score || (score == best_score && run_len > best_len)
                                }
                            };
                            if better {
                                best_match = Some((t_pos - start, s_pos, run_len, score));
                            }
                        }
                    }
                }
                t_pos += 1;
            }

            if let Some((t_off, s_pos, run_len, score)) = best_match {
                let prefix_len = t_off;
                let suffix_start = t_off + run_len;
                let suffix_len = cur.num_lines - suffix_start;

                total_score += score;
                total_lines += run_len;
                passed.push(CliBlameEntry {
                    lno: cur.lno + t_off,
                    num_lines: run_len,
                    s_lno: s_pos,
                    ignored: cur.ignored,
                    unblamable: cur.unblamable,
                });

                if suffix_len > 0 {
                    work.push(CliBlameEntry {
                        lno: cur.lno + suffix_start,
                        num_lines: suffix_len,
                        s_lno: cur.s_lno + suffix_start,
                        ignored: cur.ignored,
                        unblamable: cur.unblamable,
                    });
                }
                if prefix_len > 0 {
                    work.push(CliBlameEntry {
                        lno: cur.lno,
                        num_lines: prefix_len,
                        s_lno: cur.s_lno,
                        ignored: cur.ignored,
                        unblamable: cur.unblamable,
                    });
                }
            } else {
                still_remaining.push(cur);
            }
        }
    }

    still_remaining.sort_by_key(|e| (e.s_lno, e.lno));
    (passed, still_remaining, total_score, total_lines)
}

/// Reads `.git/index` into a map of `path -> Option<ObjectId>`:
/// - `Some(oid)` for a clean stage-0 non-ITA blob entry,
/// - `None` for conflicted (stage 1/2/3) or intent-to-add entries (present in index, modified).
fn load_index_blob_map(paths: &RepoPaths) -> HashMap<Vec<u8>, Option<ObjectId>> {
    let mut map: HashMap<Vec<u8>, Option<ObjectId>> = HashMap::new();
    let idx_path = paths.index_path();
    let Ok(index) = Index::read(&idx_path) else {
        return map;
    };
    for e in index.entries() {
        let p = e.path().to_vec();
        if e.stage() != 0 || e.flags().intent_to_add() {
            map.insert(p, None);
        } else {
            map.entry(p).or_insert_with(|| Some(*e.id()));
        }
    }
    map
}

/// Finds a whole-file rename predecessor in `parent_tree` for a newly-introduced `target_path`.
///
/// Works for both real commits (diffing `parent_tree -> commit_tree`) and the synthetic worktree
/// commit (`commit_id.is_null()`, diffing `parent_tree` against `.git/index`).
fn find_rename_in_parent(
    caches: &mut CliBlameCaches<'_>,
    parent_tree: &ObjectId,
    commit_tree: &ObjectId,
    is_worktree: bool,
    worktree_index_map: Option<&HashMap<Vec<u8>, Option<ObjectId>>>,
    target_path: &[u8],
    target_blob_id: &ObjectId,
    target_raw: &[u8],
) -> Result<Option<(Vec<u8>, ObjectId)>, CliError> {
    let deleted: Vec<(Vec<u8>, ObjectId)> = if is_worktree {
        let all_parent = caches.collect_tree_blobs(parent_tree)?;
        match worktree_index_map {
            Some(imap) => all_parent
                .into_iter()
                .filter(|(p, _)| p.as_slice() != target_path && !imap.contains_key(p))
                .collect(),
            None => Vec::new(),
        }
    } else {
        let raw_diff_opts = DiffOptions {
            context: 0,
            detect_renames: false,
            detect_copies: false,
            ..Default::default()
        };
        let diffs = diff_trees(caches.odb, Some(parent_tree), Some(commit_tree), &raw_diff_opts)?;
        diffs
            .into_iter()
            .filter(|d| {
                d.status == DiffStatus::Deleted
                    && !d
                        .old_mode
                        .is_some_and(|m| matches!(m & 0o170000, 0o160000 | 0o040000))
            })
            .filter_map(|d| Some((d.old_path?, d.old_id?)))
            .collect()
    };

    if deleted.is_empty() {
        return Ok(None);
    }

    let target_base = path_basename(target_path);

    // Pass 1: exact OID (or exact content for synthetic worktree commit) match.
    let mut exact_matches: Vec<(Vec<u8>, ObjectId)> = Vec::new();
    for &(ref old_path, old_oid) in &deleted {
        let exact = if is_worktree {
            caches.load_blob(&old_oid)?.raw == target_raw
        } else {
            &old_oid == target_blob_id
        };
        if exact {
            exact_matches.push((old_path.clone(), old_oid));
        }
    }
    if !exact_matches.is_empty() {
        exact_matches.sort_by(|a, b| {
            let a_base = path_basename(&a.0) == target_base;
            let b_base = path_basename(&b.0) == target_base;
            b_base.cmp(&a_base).then_with(|| a.0.cmp(&b.0))
        });
        return Ok(Some(exact_matches.into_iter().next().unwrap()));
    }

    // Pass 2: inexact `diffcore-delta` similarity scoring (`>= 50%`).
    let mut best: Option<(u8, bool, Vec<u8>, ObjectId)> = None;
    for (old_path, old_oid) in deleted {
        let old_raw = caches.load_blob(&old_oid)?.raw.clone();
        let score = similarity_score(&old_raw, target_raw);
        if score >= 50 {
            let same_base = path_basename(&old_path) == target_base;
            let better = match &best {
                None => true,
                Some((best_score, best_same, best_path, _)) => {
                    score > *best_score
                        || (score == *best_score && same_base && !*best_same)
                        || (score == *best_score
                            && same_base == *best_same
                            && old_path < *best_path)
                }
            };
            if better {
                best = Some((score, same_base, old_path, old_oid));
            }
        }
    }

    Ok(best.map(|(_, _, p, oid)| (p, oid)))
}

/// Collects candidate copy sources in `parent_tree` according to Git's `-C` level:
/// - Level 1 (`-C`): files modified or deleted between `parent_tree` and `commit_tree` (or index).
/// - Level 2 (`-C -C`): level 1 + all files in `parent_tree` when `target_path` was created here.
/// - Level 3 (`-C -C -C`): all files in `parent_tree` at every commit.
fn find_copy_candidates_in_parent(
    caches: &mut CliBlameCaches<'_>,
    parent_tree: &ObjectId,
    commit_tree: &ObjectId,
    is_worktree: bool,
    worktree_index_map: Option<&HashMap<Vec<u8>, Option<ObjectId>>>,
    target_path: &[u8],
    path_existed_in_parent: bool,
    copy_level: u8,
) -> Result<Vec<(Vec<u8>, ObjectId)>, CliError> {
    let include_unmodified = copy_level >= 3 || (copy_level == 2 && !path_existed_in_parent);

    if is_worktree {
        let all_parent = caches.collect_tree_blobs(parent_tree)?;
        if include_unmodified {
            return Ok(all_parent
                .into_iter()
                .filter(|(p, _)| p.as_slice() != target_path)
                .collect());
        }
        return Ok(match worktree_index_map {
            Some(imap) => all_parent
                .into_iter()
                .filter(|(p, oid)| {
                    p.as_slice() != target_path && imap.get(p) != Some(&Some(*oid))
                })
                .collect(),
            None => Vec::new(),
        });
    }

    if include_unmodified {
        let all_parent = caches.collect_tree_blobs(parent_tree)?;
        return Ok(all_parent
            .into_iter()
            .filter(|(p, _)| p.as_slice() != target_path)
            .collect());
    }

    let raw_diff_opts = DiffOptions {
        context: 0,
        detect_renames: false,
        detect_copies: false,
        ..Default::default()
    };
    let diffs = diff_trees(caches.odb, Some(parent_tree), Some(commit_tree), &raw_diff_opts)?;
    let mut candidates: Vec<(Vec<u8>, ObjectId)> = Vec::new();
    let mut seen: HashSet<Vec<u8>> = HashSet::new();
    for d in diffs {
        if d.old_mode
            .is_some_and(|m| matches!(m & 0o170000, 0o160000 | 0o040000))
        {
            continue;
        }
        if let (Some(old_path), Some(old_oid)) = (d.old_path, d.old_id) {
            if old_path.as_slice() != target_path && seen.insert(old_path.clone()) {
                candidates.push((old_path, old_oid));
            }
        }
    }
    candidates.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(candidates)
}

/// Reads commit OIDs from `.git/MERGE_HEAD` when present during worktree blame.
fn read_merge_head_commits(odb: &Odb, paths: &RepoPaths) -> Vec<ObjectId> {
    let merge_head = paths.git_dir().join("MERGE_HEAD");
    let Ok(text) = fs::read_to_string(&merge_head) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in text.lines() {
        let tok = line.trim();
        if tok.len() >= 40 {
            if let Ok(oid) = ObjectId::from_hex(&tok[..40]) {
                if let Ok(cid) = peel_to_commit(odb, &oid) {
                    if !out.contains(&cid) {
                        out.push(cid);
                    }
                }
            }
        }
    }
    out
}

fn merge_entries(slot: &mut Vec<CliBlameEntry>, incoming: Vec<CliBlameEntry>) {
    slot.extend(incoming);
    slot.sort_by_key(|e| (e.s_lno, e.lno));
    let mut merged: Vec<CliBlameEntry> = Vec::with_capacity(slot.len());
    for e in slot.drain(..) {
        if let Some(last) = merged.last_mut() {
            if last.lno + last.num_lines == e.lno
                && last.s_lno + last.num_lines == e.s_lno
                && last.ignored == e.ignored
                && last.unblamable == e.unblamable
            {
                last.num_lines += e.num_lines;
                continue;
            }
        }
        merged.push(e);
    }
    *slot = merged;
}

/// Splits suspect `entries` (sorted by `s_lno`) against exact unchanged regions between `-U0` diff
/// `hunks` from `parent` to `target`, returning `(passed_to_parent, remaining_on_target)`.
fn split_entries_by_hunks(
    entries: Vec<CliBlameEntry>,
    target_line_count: usize,
    parent_line_count: usize,
    hunks: &[Hunk],
) -> (Vec<CliBlameEntry>, Vec<CliBlameEntry>) {
    let mut pass_segments: Vec<(usize, usize, usize)> = Vec::new();
    let mut cur_old = 0usize;
    let mut cur_new = 0usize;

    for h in hunks {
        let old_start = if h.old_count == 0 {
            h.old_start
        } else {
            h.old_start - 1
        };
        let new_start = if h.new_count == 0 {
            h.new_start
        } else {
            h.new_start - 1
        };
        if new_start > cur_new {
            let len = new_start - cur_new;
            pass_segments.push((cur_new, cur_new + len, cur_old));
        }
        cur_old = old_start + h.old_count;
        cur_new = new_start + h.new_count;
    }

    if cur_new < target_line_count {
        let len = (target_line_count - cur_new).min(parent_line_count.saturating_sub(cur_old));
        if len > 0 {
            pass_segments.push((cur_new, cur_new + len, cur_old));
        }
    }

    let mut passed = Vec::new();
    let mut remaining = Vec::new();
    let mut seg_idx = 0usize;

    for entry in entries {
        let mut cur_s = entry.s_lno;
        let mut cur_l = entry.lno;
        let end_s = entry.s_lno + entry.num_lines;

        while cur_s < end_s {
            while seg_idx < pass_segments.len() && pass_segments[seg_idx].1 <= cur_s {
                seg_idx += 1;
            }
            if seg_idx >= pass_segments.len() || pass_segments[seg_idx].0 >= end_s {
                remaining.push(CliBlameEntry {
                    lno: cur_l,
                    num_lines: end_s - cur_s,
                    s_lno: cur_s,
                    ignored: entry.ignored,
                    unblamable: entry.unblamable,
                });
                break;
            }

            let (seg_start, seg_end, parent_start) = pass_segments[seg_idx];
            if cur_s < seg_start {
                let len = seg_start - cur_s;
                remaining.push(CliBlameEntry {
                    lno: cur_l,
                    num_lines: len,
                    s_lno: cur_s,
                    ignored: entry.ignored,
                    unblamable: entry.unblamable,
                });
                cur_s += len;
                cur_l += len;
            }

            let ov_end = end_s.min(seg_end);
            let ov_len = ov_end - cur_s;
            if ov_len > 0 {
                passed.push(CliBlameEntry {
                    lno: cur_l,
                    num_lines: ov_len,
                    s_lno: parent_start + (cur_s - seg_start),
                    ignored: entry.ignored,
                    unblamable: entry.unblamable,
                });
                cur_s += ov_len;
                cur_l += ov_len;
            }
        }
    }

    (passed, remaining)
}

/// Applies Git's fuzzy parent-line matching (`cmd::blame_fuzzy::fuzzy_find_matching_lines`) per
/// diff hunk to remaining suspect `entries` on an ignored commit.
///
/// Each diff hunk `(old_start..old_end, new_start..new_end)` with `old_count > 0`, `new_count > 0`,
/// and at least one overlapping suspect entry is matched in full (never sliced per entry, so
/// position matching and relative line order across split blame entries are preserved).
/// Matched lines are passed to the parent with `ignored = true`; unmatched lines stay in
/// `remaining`.
fn split_entries_by_fuzzy_hunks(
    entries: Vec<CliBlameEntry>,
    parent_lines: &[Vec<u8>],
    target_lines: &[Vec<u8>],
    hunks: &[Hunk],
) -> (Vec<CliBlameEntry>, Vec<CliBlameEntry>) {
    if entries.is_empty() || hunks.is_empty() {
        return (Vec::new(), entries);
    }

    // Compute fuzzy mappings once per active diff hunk (sorted by `new_start`).
    let mut mapped_hunks: Vec<(usize, usize, Vec<Option<usize>>)> = Vec::new();
    for h in hunks {
        if h.old_count == 0 || h.new_count == 0 {
            continue;
        }
        let old_start = h.old_start - 1;
        let old_end = old_start + h.old_count;
        let new_start = h.new_start - 1;
        let new_end = new_start + h.new_count;
        let has_suspect = entries
            .iter()
            .any(|e| e.s_lno < new_end && e.s_lno + e.num_lines > new_start);
        if !has_suspect {
            continue;
        }
        let mapping = fuzzy_find_matching_lines(
            parent_lines,
            target_lines,
            old_start,
            old_end,
            new_start,
            new_end,
        );
        mapped_hunks.push((new_start, new_end, mapping));
    }

    if mapped_hunks.is_empty() {
        return (Vec::new(), entries);
    }

    let mut passed: Vec<CliBlameEntry> = Vec::new();
    let mut remaining: Vec<CliBlameEntry> = Vec::new();
    let mut h_idx = 0usize;

    let push_coalesced = |vec: &mut Vec<CliBlameEntry>, entry: CliBlameEntry| {
        if let Some(last) = vec.last_mut() {
            if last.lno + last.num_lines == entry.lno
                && last.s_lno + last.num_lines == entry.s_lno
                && last.ignored == entry.ignored
                && last.unblamable == entry.unblamable
            {
                last.num_lines += entry.num_lines;
                return;
            }
        }
        vec.push(entry);
    };

    for entry in entries {
        for offset in 0..entry.num_lines {
            let cur_s = entry.s_lno + offset;
            let cur_l = entry.lno + offset;

            while h_idx < mapped_hunks.len() && mapped_hunks[h_idx].1 <= cur_s {
                h_idx += 1;
            }

            let matched_parent = if h_idx < mapped_hunks.len()
                && cur_s >= mapped_hunks[h_idx].0
                && cur_s < mapped_hunks[h_idx].1
            {
                mapped_hunks[h_idx].2[cur_s - mapped_hunks[h_idx].0]
            } else {
                None
            };

            if let Some(p_lno) = matched_parent {
                push_coalesced(
                    &mut passed,
                    CliBlameEntry {
                        lno: cur_l,
                        num_lines: 1,
                        s_lno: p_lno,
                        ignored: true,
                        unblamable: false,
                    },
                );
            } else {
                push_coalesced(
                    &mut remaining,
                    CliBlameEntry {
                        lno: cur_l,
                        num_lines: 1,
                        s_lno: cur_s,
                        ignored: entry.ignored,
                        unblamable: entry.unblamable,
                    },
                );
            }
        }
    }

    (passed, remaining)
}

fn build_initial_entries(
    total_lines: usize,
    line_ranges: &[(usize, usize)],
) -> Result<(Vec<CliBlameEntry>, usize), CliError> {
    if line_ranges.is_empty() {
        if total_lines == 0 {
            return Ok((Vec::new(), 0));
        }
        return Ok((
            vec![CliBlameEntry {
                lno: 0,
                num_lines: total_lines,
                s_lno: 0,
                ignored: false,
                unblamable: false,
            }],
            total_lines,
        ));
    }

    let mut entries = Vec::with_capacity(line_ranges.len());
    let mut count = 0usize;
    for &(s1, e1) in line_ranges {
        if total_lines == 0 {
            return Err(CliError::fatal(format!(
                "file has only 0 lines (requested -L {},{})",
                s1, e1
            )));
        }
        if s1 == 0 || e1 == 0 || s1 > e1 || s1 > total_lines {
            return Err(CliError::fatal(format!("invalid -L range {},{}", s1, e1)));
        }
        let lo = s1 - 1;
        let hi = e1.min(total_lines);
        let len = hi - lo;
        if len > 0 {
            entries.push(CliBlameEntry {
                lno: lo,
                num_lines: len,
                s_lno: lo,
                ignored: false,
                unblamable: false,
            });
            count += len;
        }
    }
    Ok((entries, count))
}

fn make_diff_configs(indent_heuristic: bool, ignore_whitespace: bool) -> (DiffCliOpts, DiffOptions) {
    let mut diff_cli = DiffCliOpts::default();
    diff_cli.indent_heuristic = indent_heuristic;
    let diff_opts = DiffOptions {
        algorithm: DiffAlgorithm::Myers,
        context: 0,
        inter_hunk_context: 0,
        function_context: false,
        text: true,
        ignore_all_space: ignore_whitespace,
        ..Default::default()
    };
    (diff_cli, diff_opts)
}

// ===========================================================================
// Forward CLI Blame Engine (`--first-parent`, `--no-indent-heuristic`, grafts,
// `-M`/`-C` copy & move detection, CRLF/worktree overrides, rename conflicts)
// ===========================================================================

fn blame_cli_forward(req: &BlameEngineRequest<'_>) -> Result<CliBlameResult, CliError> {
    let mut caches = CliBlameCaches::new(req.odb, req.grafts);
    let mut worktree_index_map: Option<HashMap<Vec<u8>, Option<ObjectId>>> = None;

    let (start_commit, target_lines) = match req.start_rev {
        Some(oid) => {
            let cid = peel_to_commit(req.odb, oid)?;
            let tree_id = caches.load_commit(&cid)?.tree;
            let blob_id =
                lookup_blob_in_tree_path(req.odb, &tree_id, req.rel_path)?.ok_or_else(|| {
                    CliError::fatal(format!(
                        "no such path '{}' in {}",
                        String::from_utf8_lossy(req.rel_path),
                        cid
                    ))
                })?;
            let lines = caches.load_blob(&blob_id)?.lines.clone();
            (cid, lines)
        }
        None => {
            let raw = if let Some(override_bytes) = req.worktree_override {
                override_bytes.to_vec()
            } else {
                let wt = req.paths.work_tree().ok_or_else(|| {
                    CliError::fatal("cannot blame working tree file in a bare repository")
                })?;
                let fs_path = wt.join(String::from_utf8_lossy(req.rel_path).as_ref());
                fs::read(&fs_path)?
            };
            let lines = split_lines_no_nl(&raw);
            let primary_parent = match req.fake_parent {
                Some(fp) => Some(peel_to_commit(req.odb, fp)?),
                None => RefStore::open(req.paths)?
                    .resolve("HEAD")?
                    .map(|id| peel_to_commit(req.odb, &id))
                    .transpose()?,
            };
            let mut parents: Vec<ObjectId> = primary_parent.into_iter().collect();
            if req.fake_parent.is_none() && req.has_merge_head {
                for mh in read_merge_head_commits(req.odb, req.paths) {
                    if !parents.contains(&mh) {
                        parents.push(mh);
                    }
                }
            }
            let secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            let sig = Signature::new(
                "Not Committed Yet",
                "not.committed.yet",
                Timestamp::new(secs, 0),
            );
            let rel_lossy = String::from_utf8_lossy(req.rel_path);
            let summary = format!("Version of {} from {}", rel_lossy, rel_lossy);
            caches.commits.insert(
                ObjectId::null(),
                CliCommitInfo {
                    tree: ObjectId::null(),
                    parents,
                    commit_time: i64::MAX,
                    author: sig.clone(),
                    committer: sig,
                    summary,
                },
            );
            caches.blobs.insert(
                ObjectId::null(),
                CliLoadedBlob {
                    raw,
                    lines: lines.clone(),
                },
            );
            (ObjectId::null(), lines)
        }
    };

    let (initial_entries, mut unblamed_lines) =
        build_initial_entries(target_lines.len(), req.line_ranges)?;
    if unblamed_lines == 0 {
        return Ok(CliBlameResult {
            detailed: DetailedBlameResult {
                result: BlameResult { lines: Vec::new() },
                commit_meta: HashMap::new(),
                origin_previous: HashMap::new(),
                commits_loaded: caches.commits_loaded,
                blobs_loaded: caches.blobs_loaded,
            },
            line_flags: Vec::new(),
        });
    }

    let mut boundary_set: HashSet<ObjectId> = HashSet::with_capacity(req.boundary_revs.len());
    for b in req.boundary_revs {
        boundary_set.insert(peel_to_commit(req.odb, b)?);
    }
    let ignore_set: HashSet<ObjectId> = req.blame_opts.ignore_revs.iter().copied().collect();
    let (diff_cli, diff_opts) =
        make_diff_configs(req.indent_heuristic, req.blame_opts.ignore_whitespace);

    let mut suspects: HashMap<CliOriginKey, Vec<CliBlameEntry>> = HashMap::new();
    let mut heap: BinaryHeap<CliQueueItem> = BinaryHeap::new();
    let mut seq = 0u64;

    let start_key = CliOriginKey {
        commit: start_commit,
        path: req.rel_path.to_vec(),
    };
    let start_time = caches.commits[&start_commit].commit_time;
    suspects.insert(start_key.clone(), initial_entries);
    heap.push(CliQueueItem {
        priority_time: start_time,
        seq,
        key: start_key,
    });
    seq += 1;

    let mut blamed_spans: Vec<CliBlamedSpan> = Vec::new();
    let mut commit_meta: HashMap<ObjectId, BlameCommitMeta> = HashMap::new();
    let mut origin_previous: HashMap<(ObjectId, Vec<u8>), (ObjectId, Vec<u8>)> = HashMap::new();

    let enqueue_parent = |heap: &mut BinaryHeap<CliQueueItem>,
                          suspects: &mut HashMap<CliOriginKey, Vec<CliBlameEntry>>,
                          seq: &mut u64,
                          pkey: CliOriginKey,
                          p_time: i64,
                          passed: Vec<CliBlameEntry>| {
        if passed.is_empty() {
            return;
        }
        let already = suspects.contains_key(&pkey);
        merge_entries(suspects.entry(pkey.clone()).or_default(), passed);
        if !already {
            heap.push(CliQueueItem {
                priority_time: p_time,
                seq: *seq,
                key: pkey,
            });
            *seq += 1;
        }
    };

    while unblamed_lines > 0 {
        let Some(item) = heap.pop() else {
            break;
        };
        let Some(mut entries) = suspects.remove(&item.key) else {
            continue;
        };
        if entries.is_empty() {
            continue;
        }

        let commit_id = item.key.commit;
        let path = item.key.path;
        let is_worktree = commit_id.is_null();

        if boundary_set.contains(&commit_id) {
            if !is_worktree {
                caches.load_commit(&commit_id)?;
            }
            commit_meta.entry(commit_id).or_insert(BlameCommitMeta {
                is_boundary: true,
                previous: None,
            });
            for e in entries {
                unblamed_lines -= e.num_lines;
                blamed_spans.push(CliBlamedSpan {
                    lno: e.lno,
                    num_lines: e.num_lines,
                    s_lno: e.s_lno,
                    commit: commit_id,
                    path: path.clone(),
                    ignored: e.ignored,
                    unblamable: e.unblamable,
                });
            }
            continue;
        }

        let (commit_tree, all_parents) = {
            if !is_worktree {
                let info = caches.load_commit(&commit_id)?;
                (info.tree, info.parents.clone())
            } else {
                let info = &caches.commits[&commit_id];
                (info.tree, info.parents.clone())
            }
        };
        let parents: Vec<ObjectId> = if req.first_parent && !all_parents.is_empty() {
            vec![all_parents[0]]
        } else {
            all_parents
        };

        if parents.is_empty() {
            commit_meta.entry(commit_id).or_insert(BlameCommitMeta {
                is_boundary: true,
                previous: None,
            });
            for e in entries {
                unblamed_lines -= e.num_lines;
                blamed_spans.push(CliBlamedSpan {
                    lno: e.lno,
                    num_lines: e.num_lines,
                    s_lno: e.s_lno,
                    commit: commit_id,
                    path: path.clone(),
                    ignored: e.ignored,
                    unblamable: e.unblamable,
                });
            }
            continue;
        }

        let target_blob_id = if is_worktree {
            ObjectId::null()
        } else {
            match lookup_blob_in_tree_path(req.odb, &commit_tree, &path)? {
                Some(bid) => bid,
                None => {
                    for e in entries {
                        unblamed_lines -= e.num_lines;
                        blamed_spans.push(CliBlamedSpan {
                            lno: e.lno,
                            num_lines: e.num_lines,
                            s_lno: e.s_lno,
                            commit: commit_id,
                            path: path.clone(),
                            ignored: e.ignored,
                            unblamable: e.unblamable,
                        });
                    }
                    continue;
                }
            }
        };

        let is_ignored = ignore_set.contains(&commit_id);
        let mut first_parent_prev: Option<(ObjectId, Vec<u8>)> = None;
        let mut exact_same_parent: Option<(ObjectId, i64)> = None;
        let mut parent_blobs: Vec<(ObjectId, ObjectId, i64, Option<ObjectId>)> =
            Vec::with_capacity(parents.len());

        for &pid in &parents {
            let (p_tree, p_time) = {
                let p_info = caches.load_commit(&pid)?;
                (p_info.tree, p_info.commit_time)
            };
            if p_tree == commit_tree && !is_worktree {
                exact_same_parent = Some((pid, p_time));
                break;
            }
            let p_blob = lookup_blob_in_tree_path(req.odb, &p_tree, &path)?;
            if p_blob == Some(target_blob_id) && !is_worktree {
                exact_same_parent = Some((pid, p_time));
                break;
            }
            parent_blobs.push((pid, p_tree, p_time, p_blob));
        }

        if let Some((pid, p_time)) = exact_same_parent {
            enqueue_parent(
                &mut heap,
                &mut suspects,
                &mut seq,
                CliOriginKey { commit: pid, path },
                p_time,
                entries,
            );
            continue;
        }

        let (target_raw, target_file_lines) = {
            let loaded = caches.load_blob(&target_blob_id)?;
            (loaded.raw.clone(), loaded.lines.clone())
        };
        let target_line_count = target_file_lines.len();

        // Lazily read `.git/index` once when worktree blame needs rename or copy candidates.
        if is_worktree
            && worktree_index_map.is_none()
            && (req.copy_level >= 1 || parent_blobs.iter().any(|(_, _, _, b)| b.is_none()))
        {
            worktree_index_map = Some(load_index_blob_map(req.paths));
        }

        // Remember same-path / renamed parent sources and their `-U0` hunks per parent for
        // Pass 2 (`-M`) and Pass 4 (fuzzy matching on ignored commits).
        let mut pass1_parent_sources: Vec<(ObjectId, i64, Vec<u8>, ObjectId, Vec<Hunk>)> =
            Vec::new();

        // Pass 1: Same-path comparison + whole-file rename detection against each parent.
        // Only exact unchanged lines are passed here so merge commits pass unchanged lines across
        // ALL parents before `-M`/`-C` or ignored-commit fuzzy matching runs.
        for (idx, &(pid, p_tree, p_time, p_blob)) in parent_blobs.iter().enumerate() {
            if entries.is_empty() {
                break;
            }
            if let Some(p_bid) = p_blob {
                if idx == 0 && first_parent_prev.is_none() {
                    first_parent_prev = Some((pid, path.clone()));
                }
                let (parent_raw, parent_line_count) = {
                    let pf = caches.load_blob(&p_bid)?;
                    (pf.raw.clone(), pf.lines.len())
                };
                if parent_raw == target_raw {
                    enqueue_parent(
                        &mut heap,
                        &mut suspects,
                        &mut seq,
                        CliOriginKey {
                            commit: pid,
                            path: path.clone(),
                        },
                        p_time,
                        entries,
                    );
                    entries = Vec::new();
                    break;
                }
                let hunks = compute_blob_hunks(&parent_raw, &target_raw, &diff_cli, &diff_opts)?;
                let (passed, remaining) = split_entries_by_hunks(
                    entries,
                    target_line_count,
                    parent_line_count,
                    &hunks,
                );
                pass1_parent_sources.push((pid, p_time, path.clone(), p_bid, hunks));
                entries = remaining;
                enqueue_parent(
                    &mut heap,
                    &mut suspects,
                    &mut seq,
                    CliOriginKey {
                        commit: pid,
                        path: path.clone(),
                    },
                    p_time,
                    passed,
                );
            } else if let Some((old_path, old_bid)) = find_rename_in_parent(
                &mut caches,
                &p_tree,
                &commit_tree,
                is_worktree,
                worktree_index_map.as_ref(),
                &path,
                &target_blob_id,
                &target_raw,
            )? {
                if idx == 0 && first_parent_prev.is_none() {
                    first_parent_prev = Some((pid, old_path.clone()));
                }
                let (parent_raw, parent_line_count) = {
                    let pf = caches.load_blob(&old_bid)?;
                    (pf.raw.clone(), pf.lines.len())
                };
                if parent_raw == target_raw {
                    enqueue_parent(
                        &mut heap,
                        &mut suspects,
                        &mut seq,
                        CliOriginKey {
                            commit: pid,
                            path: old_path,
                        },
                        p_time,
                        entries,
                    );
                    entries = Vec::new();
                    break;
                }
                let hunks = compute_blob_hunks(&parent_raw, &target_raw, &diff_cli, &diff_opts)?;
                let (passed, remaining) = split_entries_by_hunks(
                    entries,
                    target_line_count,
                    parent_line_count,
                    &hunks,
                );
                pass1_parent_sources.push((pid, p_time, old_path.clone(), old_bid, hunks));
                entries = remaining;
                enqueue_parent(
                    &mut heap,
                    &mut suspects,
                    &mut seq,
                    CliOriginKey {
                        commit: pid,
                        path: old_path,
                    },
                    p_time,
                    passed,
                );
            }
        }

        // Pass 2 (`-M[<num>]`): intra-file moved/copied lines within the same (or renamed) file.
        if req.detect_moves && !entries.is_empty() {
            for (pid, p_time, src_path, src_bid, _) in &pass1_parent_sources {
                if entries.is_empty() {
                    break;
                }
                let src_lines = caches.load_blob(src_bid)?.lines.clone();
                let (mut passed, remaining, _, _) = find_moved_or_copied_lines(
                    &entries,
                    &target_file_lines,
                    &src_lines,
                    req.blame_opts.ignore_whitespace,
                    req.move_score,
                );
                if is_ignored {
                    for e in &mut passed {
                        e.ignored = true;
                    }
                }
                entries = remaining;
                enqueue_parent(
                    &mut heap,
                    &mut suspects,
                    &mut seq,
                    CliOriginKey {
                        commit: *pid,
                        path: src_path.clone(),
                    },
                    *p_time,
                    passed,
                );
            }
        }

        // Pass 3 (`-C[<num>]` / `-C -C` / `-C -C -C`): cross-file copy detection, iteratively
        // selecting the highest-scoring candidate file in each parent.
        if req.copy_level >= 1 && !entries.is_empty() {
            for &(pid, p_tree, p_time, p_blob) in &parent_blobs {
                if entries.is_empty() {
                    break;
                }
                let mut candidates = find_copy_candidates_in_parent(
                    &mut caches,
                    &p_tree,
                    &commit_tree,
                    is_worktree,
                    worktree_index_map.as_ref(),
                    &path,
                    p_blob.is_some(),
                    req.copy_level,
                )?;

                while !entries.is_empty() && !candidates.is_empty() {
                    let mut best_idx: Option<usize> = None;
                    let mut best_score = 0usize;
                    let mut best_lines = 0usize;
                    let mut best_passed: Vec<CliBlameEntry> = Vec::new();
                    let mut best_rem: Vec<CliBlameEntry> = Vec::new();

                    for (ci, (_, cand_oid)) in candidates.iter().enumerate() {
                        let cand_lines = caches.load_blob(cand_oid)?.lines.clone();
                        let (passed, rem, score, mlines) = find_moved_or_copied_lines(
                            &entries,
                            &target_file_lines,
                            &cand_lines,
                            req.blame_opts.ignore_whitespace,
                            req.copy_score,
                        );
                        if score > 0
                            && (score > best_score
                                || (score == best_score && mlines > best_lines))
                        {
                            best_idx = Some(ci);
                            best_score = score;
                            best_lines = mlines;
                            best_passed = passed;
                            best_rem = rem;
                        }
                    }

                    let Some(win_idx) = best_idx else {
                        break;
                    };
                    let (win_path, _) = candidates.remove(win_idx);
                    if is_ignored {
                        for e in &mut best_passed {
                            e.ignored = true;
                        }
                    }
                    entries = best_rem;
                    enqueue_parent(
                        &mut heap,
                        &mut suspects,
                        &mut seq,
                        CliOriginKey {
                            commit: pid,
                            path: win_path,
                        },
                        p_time,
                        best_passed,
                    );
                }
            }
        }

        // Pass 4 (ignored revisions): fuzzy hunk-level matching against each parent that had the
        // file (or a rename predecessor). Lines matched fuzzily pass to the parent with
        // `ignored = true`; lines that still cannot be attributed on an ignored commit with a
        // parent file are marked `unblamable = true`.
        let had_parent_diff = !pass1_parent_sources.is_empty();
        if is_ignored && !entries.is_empty() {
            for (pid, p_time, src_path, src_bid, hunks) in &pass1_parent_sources {
                if entries.is_empty() {
                    break;
                }
                let parent_lines = caches.load_blob(src_bid)?.lines.clone();
                let (passed, remaining) = split_entries_by_fuzzy_hunks(
                    entries,
                    &parent_lines,
                    &target_file_lines,
                    hunks,
                );
                entries = remaining;
                enqueue_parent(
                    &mut heap,
                    &mut suspects,
                    &mut seq,
                    CliOriginKey {
                        commit: *pid,
                        path: src_path.clone(),
                    },
                    *p_time,
                    passed,
                );
            }
        }

        if !entries.is_empty() {
            if is_ignored && had_parent_diff {
                for e in &mut entries {
                    e.unblamable = true;
                }
            }
            if let Some(prev) = first_parent_prev.clone() {
                origin_previous
                    .entry((commit_id, path.clone()))
                    .or_insert(prev);
            }
            commit_meta.entry(commit_id).or_insert(BlameCommitMeta {
                is_boundary: false,
                previous: first_parent_prev,
            });
            for e in entries {
                unblamed_lines -= e.num_lines;
                blamed_spans.push(CliBlamedSpan {
                    lno: e.lno,
                    num_lines: e.num_lines,
                    s_lno: e.s_lno,
                    commit: commit_id,
                    path: path.clone(),
                    ignored: e.ignored,
                    unblamable: e.unblamable,
                });
            }
        }
    }

    finalize_cli_blame(
        &caches,
        &target_lines,
        blamed_spans,
        commit_meta,
        origin_previous,
    )
}

// ===========================================================================
// Reverse CLI Blame Engine (`--reverse` with `--first-parent`, grafts, etc.)
// ===========================================================================

fn blame_cli_reverse(req: &BlameEngineRequest<'_>) -> Result<CliBlameResult, CliError> {
    let mut caches = CliBlameCaches::new(req.odb, req.grafts);

    let head_commit = RefStore::open(req.paths)?
        .resolve("HEAD")?
        .map(|id| peel_to_commit(req.odb, &id))
        .transpose()?;

    let start_id = match req.start_rev {
        Some(oid) => peel_to_commit(req.odb, oid)?,
        None => head_commit
            .ok_or_else(|| CliError::fatal("HEAD does not point to a commit"))?,
    };
    let end_id = match req.boundary_revs.first() {
        Some(oid) => peel_to_commit(req.odb, oid)?,
        None => head_commit.unwrap_or(start_id),
    };

    let start_tree = caches.load_commit(&start_id)?.tree;
    let start_blob_id =
        lookup_blob_in_tree_path(req.odb, &start_tree, req.rel_path)?.ok_or_else(|| {
            CliError::fatal(format!(
                "no such path '{}' in {}",
                String::from_utf8_lossy(req.rel_path),
                start_id
            ))
        })?;
    let start_lines = caches.load_blob(&start_blob_id)?.lines.clone();

    let (initial_entries, mut unblamed_lines) =
        build_initial_entries(start_lines.len(), req.line_ranges)?;
    if unblamed_lines == 0 {
        return Ok(CliBlameResult {
            detailed: DetailedBlameResult {
                result: BlameResult { lines: Vec::new() },
                commit_meta: HashMap::new(),
                origin_previous: HashMap::new(),
                commits_loaded: caches.commits_loaded,
                blobs_loaded: caches.blobs_loaded,
            },
            line_flags: Vec::new(),
        });
    }

    // Build reverse adjacency `parent -> Vec<child>` by walking backward from `end_id` to
    // `start_id`, honoring `--first-parent` and grafts on every step.
    let mut children_map: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();
    let mut visited: HashSet<ObjectId> = HashSet::new();
    let mut dfs_stack: Vec<ObjectId> = vec![end_id];
    visited.insert(end_id);

    while let Some(cid) = dfs_stack.pop() {
        if cid == start_id {
            continue;
        }
        let all_parents = caches.load_commit(&cid)?.parents.clone();
        let parents: Vec<ObjectId> = if req.first_parent && !all_parents.is_empty() {
            vec![all_parents[0]]
        } else {
            all_parents
        };
        for p in parents {
            children_map.entry(p).or_default().push(cid);
            if visited.insert(p) {
                dfs_stack.push(p);
            }
        }
    }

    // Prune `children_map` to commits reachable forward from `start_id`.
    let mut forward_reachable: HashSet<ObjectId> = HashSet::new();
    let mut q: Vec<ObjectId> = vec![start_id];
    forward_reachable.insert(start_id);
    while let Some(cid) = q.pop() {
        if let Some(kids) = children_map.get(&cid) {
            for &k in kids {
                if forward_reachable.insert(k) {
                    q.push(k);
                }
            }
        }
    }
    for kids in children_map.values_mut() {
        kids.retain(|k| forward_reachable.contains(k));
    }

    let ignore_set: HashSet<ObjectId> = req.blame_opts.ignore_revs.iter().copied().collect();
    let (diff_cli, diff_opts) =
        make_diff_configs(req.indent_heuristic, req.blame_opts.ignore_whitespace);

    let mut suspects: HashMap<CliOriginKey, Vec<CliBlameEntry>> = HashMap::new();
    let mut heap: BinaryHeap<CliQueueItem> = BinaryHeap::new();
    let mut seq = 0u64;

    let start_key = CliOriginKey {
        commit: start_id,
        path: req.rel_path.to_vec(),
    };
    let start_time = caches.load_commit(&start_id)?.commit_time;
    suspects.insert(start_key.clone(), initial_entries);
    heap.push(CliQueueItem {
        priority_time: start_time.saturating_neg(),
        seq,
        key: start_key,
    });
    seq += 1;

    let mut blamed_spans: Vec<CliBlamedSpan> = Vec::new();
    let mut commit_meta: HashMap<ObjectId, BlameCommitMeta> = HashMap::new();
    let mut origin_previous: HashMap<(ObjectId, Vec<u8>), (ObjectId, Vec<u8>)> = HashMap::new();

    while unblamed_lines > 0 {
        let Some(item) = heap.pop() else {
            break;
        };
        let Some(mut entries) = suspects.remove(&item.key) else {
            continue;
        };
        if entries.is_empty() {
            continue;
        }

        let commit_id = item.key.commit;
        let path = item.key.path;
        let kids = children_map.get(&commit_id).cloned().unwrap_or_default();

        if kids.is_empty() || commit_id == end_id {
            let is_boundary = commit_id == start_id;
            commit_meta.entry(commit_id).or_insert(BlameCommitMeta {
                is_boundary,
                previous: None,
            });
            for e in entries {
                unblamed_lines -= e.num_lines;
                blamed_spans.push(CliBlamedSpan {
                    lno: e.lno,
                    num_lines: e.num_lines,
                    s_lno: e.s_lno,
                    commit: commit_id,
                    path: path.clone(),
                    ignored: e.ignored,
                    unblamable: e.unblamable,
                });
            }
            continue;
        }

        let commit_tree = caches.load_commit(&commit_id)?.tree;
        let Some(cur_blob_id) = lookup_blob_in_tree_path(req.odb, &commit_tree, &path)? else {
            for e in entries {
                unblamed_lines -= e.num_lines;
                blamed_spans.push(CliBlamedSpan {
                    lno: e.lno,
                    num_lines: e.num_lines,
                    s_lno: e.s_lno,
                    commit: commit_id,
                    path: path.clone(),
                    ignored: e.ignored,
                    unblamable: e.unblamable,
                });
            }
            continue;
        };

        let is_ignored = ignore_set.contains(&commit_id);
        let mut first_child_prev: Option<(ObjectId, Vec<u8>)> = None;
        let mut exact_child: Option<(ObjectId, i64)> = None;
        let mut child_blobs: Vec<(ObjectId, i64, Option<ObjectId>)> =
            Vec::with_capacity(kids.len());

        for &kid in &kids {
            let (k_tree, k_time) = {
                let kc = caches.load_commit(&kid)?;
                (kc.tree, kc.commit_time)
            };
            if k_tree == commit_tree {
                exact_child = Some((kid, k_time));
                break;
            }
            let k_blob = lookup_blob_in_tree_path(req.odb, &k_tree, &path)?;
            if k_blob == Some(cur_blob_id) {
                exact_child = Some((kid, k_time));
                break;
            }
            child_blobs.push((kid, k_time, k_blob));
        }

        if let Some((kid, k_time)) = exact_child {
            let ckey = CliOriginKey {
                commit: kid,
                path: path.clone(),
            };
            let already = suspects.contains_key(&ckey);
            merge_entries(suspects.entry(ckey.clone()).or_default(), entries);
            if !already {
                heap.push(CliQueueItem {
                    priority_time: k_time.saturating_neg(),
                    seq,
                    key: ckey,
                });
                seq += 1;
            }
            continue;
        }

        let (cur_raw, cur_lines) = {
            let f = caches.load_blob(&cur_blob_id)?;
            (f.raw.clone(), f.lines.clone())
        };
        let cur_line_count = cur_lines.len();
        let mut child_hunks: Vec<(ObjectId, i64, ObjectId, Vec<Hunk>)> = Vec::new();

        for (c_idx, (kid, k_time, k_blob_opt)) in child_blobs.into_iter().enumerate() {
            if entries.is_empty() {
                break;
            }
            let Some(k_bid) = k_blob_opt else {
                continue;
            };
            if c_idx == 0 {
                first_child_prev = Some((kid, path.clone()));
            }
            let (k_raw, k_line_count) = {
                let kf = caches.load_blob(&k_bid)?;
                (kf.raw.clone(), kf.lines.len())
            };
            // Reversed diff direction: child acts as parent in the reversed graph.
            let hunks = compute_blob_hunks(&k_raw, &cur_raw, &diff_cli, &diff_opts)?;
            let (passed, remaining) = split_entries_by_hunks(
                entries,
                cur_line_count,
                k_line_count,
                &hunks,
            );
            child_hunks.push((kid, k_time, k_bid, hunks));
            entries = remaining;
            if !passed.is_empty() {
                let ckey = CliOriginKey {
                    commit: kid,
                    path: path.clone(),
                };
                let already = suspects.contains_key(&ckey);
                merge_entries(suspects.entry(ckey.clone()).or_default(), passed);
                if !already {
                    heap.push(CliQueueItem {
                        priority_time: k_time.saturating_neg(),
                        seq,
                        key: ckey,
                    });
                    seq += 1;
                }
            }
        }

        let had_child_diff = !child_hunks.is_empty();
        if is_ignored && !entries.is_empty() {
            for (kid, k_time, k_bid, hunks) in &child_hunks {
                if entries.is_empty() {
                    break;
                }
                let k_lines = caches.load_blob(k_bid)?.lines.clone();
                let (passed, remaining) =
                    split_entries_by_fuzzy_hunks(entries, &k_lines, &cur_lines, hunks);
                entries = remaining;
                if !passed.is_empty() {
                    let ckey = CliOriginKey {
                        commit: *kid,
                        path: path.clone(),
                    };
                    let already = suspects.contains_key(&ckey);
                    merge_entries(suspects.entry(ckey.clone()).or_default(), passed);
                    if !already {
                        heap.push(CliQueueItem {
                            priority_time: k_time.saturating_neg(),
                            seq,
                            key: ckey,
                        });
                        seq += 1;
                    }
                }
            }
        }

        if !entries.is_empty() {
            if is_ignored && had_child_diff {
                for e in &mut entries {
                    e.unblamable = true;
                }
            }
            let is_boundary = commit_id == start_id;
            if let Some(prev) = first_child_prev.clone() {
                origin_previous
                    .entry((commit_id, path.clone()))
                    .or_insert(prev);
            }
            commit_meta.entry(commit_id).or_insert(BlameCommitMeta {
                is_boundary,
                previous: first_child_prev,
            });
            for e in entries {
                unblamed_lines -= e.num_lines;
                blamed_spans.push(CliBlamedSpan {
                    lno: e.lno,
                    num_lines: e.num_lines,
                    s_lno: e.s_lno,
                    commit: commit_id,
                    path: path.clone(),
                    ignored: e.ignored,
                    unblamable: e.unblamable,
                });
            }
        }
    }

    finalize_cli_blame(
        &caches,
        &start_lines,
        blamed_spans,
        commit_meta,
        origin_previous,
    )
}

fn finalize_cli_blame(
    caches: &CliBlameCaches<'_>,
    target_lines: &[Vec<u8>],
    mut blamed_spans: Vec<CliBlamedSpan>,
    commit_meta: HashMap<ObjectId, BlameCommitMeta>,
    origin_previous: HashMap<(ObjectId, Vec<u8>), (ObjectId, Vec<u8>)>,
) -> Result<CliBlameResult, CliError> {
    blamed_spans.sort_by_key(|s| s.lno);
    let mut lines = Vec::new();
    let mut line_flags = Vec::new();
    for span in blamed_spans {
        let info = &caches.commits[&span.commit];
        for offset in 0..span.num_lines {
            let lno = span.lno + offset;
            lines.push(BlameLine {
                commit: span.commit,
                line_number: lno + 1,
                original_line_number: span.s_lno + offset + 1,
                original_path: span.path.clone(),
                author: info.author.clone(),
                committer: info.committer.clone(),
                summary: info.summary.clone(),
                content: target_lines[lno].clone(),
            });
            line_flags.push(CliBlameLineFlags {
                ignored: span.ignored,
                unblamable: span.unblamable,
            });
        }
    }

    Ok(CliBlameResult {
        detailed: DetailedBlameResult {
            result: BlameResult { lines },
            commit_meta,
            origin_previous,
            commits_loaded: caches.commits_loaded,
            blobs_loaded: caches.blobs_loaded,
        },
        line_flags,
    })
}
