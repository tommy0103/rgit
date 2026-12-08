//! CLI blame execution engine for `git blame` and `git annotate`.
//!
//! Hidden invariants:
//! - Standard forward/reverse blame (default indent heuristic, no `--first-parent`, no grafts,
//!   at most one boundary commit) delegates directly to `rgit_revwalk_diff::blame_range_detailed`,
//!   preserving the bounded-I/O real-repo fast path (`fftools/ffmpeg.c`, `Objects/dictobject.c`).
//! - When `--first-parent`, `--no-indent-heuristic` / `diff.indentHeuristic=false`, `.git/info/grafts`
//!   (`$GIT_GRAFT_FILE`), or multiple boundary commits are active, this module runs the CLI
//!   forward or reverse blame engine directly using `cmd::diff_algo::compute_blob_hunks`.
//! - Commit summaries follow Git's `get_commit_info` rule: the first non-blank line (skipping
//!   lines containing only whitespace, preserving leading spaces on the chosen line, stripping
//!   only trailing `\r`), with `(<40-hex-oid>)` fallback.

use crate::cli_util::{peel_to_commit, CliError};
use crate::cmd::diff_algo::compute_blob_hunks;
use crate::cmd::diff_opts::DiffCliOpts;
use rgit_object::{Commit, ObjectId, ObjectKind, Signature, Timestamp, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{RefStore, RepoPaths};
use rgit_revwalk_diff::{
    blame_range_detailed, BlameCommitMeta, BlameLine, BlameOptions, BlameResult,
    DetailedBlameResult, DiffAlgorithm, DiffOptions, Hunk,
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
    pub(crate) boundary_revs: &'a [ObjectId],
    /// Sorted, disjoint, non-adjacent 1-based inclusive line ranges. Empty slice means full file.
    pub(crate) line_ranges: &'a [(usize, usize)],
    pub(crate) blame_opts: &'a BlameOptions,
    pub(crate) first_parent: bool,
    pub(crate) indent_heuristic: bool,
    pub(crate) grafts: &'a HashMap<ObjectId, Vec<ObjectId>>,
}

/// Runs blame using either the bounded-I/O library fast path or the full CLI engine.
pub(crate) fn run_blame_engine(req: &BlameEngineRequest<'_>) -> Result<DetailedBlameResult, CliError> {
    let use_fast_path = req.indent_heuristic
        && !req.first_parent
        && req.grafts.is_empty()
        && req.boundary_revs.len() <= 1;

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
        return Ok(combined);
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
}

struct CliBlameCaches<'a> {
    odb: &'a Odb,
    grafts: &'a HashMap<ObjectId, Vec<ObjectId>>,
    commits: HashMap<ObjectId, CliCommitInfo>,
    blobs: HashMap<ObjectId, (Vec<u8>, usize)>,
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

    fn load_blob(&mut self, oid: &ObjectId) -> Result<&(Vec<u8>, usize), CliError> {
        if !self.blobs.contains_key(oid) {
            let obj = self
                .odb
                .read(oid)?
                .ok_or_else(|| CliError::fatal(format!("blob {} not found", oid)))?;
            let raw = obj.into_data();
            let line_count = split_lines_no_nl(&raw).len();
            self.blobs.insert(*oid, (raw, line_count));
            self.blobs_loaded += 1;
        }
        Ok(&self.blobs[oid])
    }
}

fn merge_entries(slot: &mut Vec<CliBlameEntry>, incoming: Vec<CliBlameEntry>) {
    slot.extend(incoming);
    slot.sort_by_key(|e| (e.s_lno, e.lno));
    let mut merged: Vec<CliBlameEntry> = Vec::with_capacity(slot.len());
    for e in slot.drain(..) {
        if let Some(last) = merged.last_mut() {
            if last.lno + last.num_lines == e.lno && last.s_lno + last.num_lines == e.s_lno {
                last.num_lines += e.num_lines;
                continue;
            }
        }
        merged.push(e);
    }
    *slot = merged;
}

/// Splits suspect `entries` (sorted by `s_lno`) against `-U0` diff `hunks` from `parent` to `target`,
/// returning `(passed_to_parent, remaining_on_target)`.
fn split_entries_by_hunks(
    entries: Vec<CliBlameEntry>,
    target_line_count: usize,
    parent_line_count: usize,
    hunks: &[Hunk],
    is_ignored: bool,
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
        if is_ignored && h.old_count > 0 && h.new_count > 0 {
            let mapped = h.old_count.min(h.new_count);
            pass_segments.push((new_start, new_start + mapped, old_start));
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
                });
                cur_s += ov_len;
                cur_l += ov_len;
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
// Forward CLI Blame Engine (`--first-parent`, `--no-indent-heuristic`, grafts)
// ===========================================================================

fn blame_cli_forward(req: &BlameEngineRequest<'_>) -> Result<DetailedBlameResult, CliError> {
    let mut caches = CliBlameCaches::new(req.odb, req.grafts);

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
            let raw = caches.load_blob(&blob_id)?.0.clone();
            let lines = split_lines_no_nl(&raw);
            (cid, lines)
        }
        None => {
            let wt = req.paths.work_tree().ok_or_else(|| {
                CliError::fatal("cannot blame working tree file in a bare repository")
            })?;
            let fs_path = wt.join(String::from_utf8_lossy(req.rel_path).as_ref());
            let raw = fs::read(&fs_path)?;
            let lines = split_lines_no_nl(&raw);
            let head_commit = RefStore::open(req.paths)?
                .resolve("HEAD")?
                .map(|id| peel_to_commit(req.odb, &id))
                .transpose()?;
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
                    parents: head_commit.into_iter().collect(),
                    commit_time: i64::MAX,
                    author: sig.clone(),
                    committer: sig,
                    summary,
                },
            );
            caches.blobs.insert(ObjectId::null(), (raw, lines.len()));
            (ObjectId::null(), lines)
        }
    };

    let (initial_entries, mut unblamed_lines) =
        build_initial_entries(target_lines.len(), req.line_ranges)?;
    if unblamed_lines == 0 {
        return Ok(DetailedBlameResult {
            result: BlameResult { lines: Vec::new() },
            commit_meta: HashMap::new(),
            origin_previous: HashMap::new(),
            commits_loaded: caches.commits_loaded,
            blobs_loaded: caches.blobs_loaded,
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

        if boundary_set.contains(&commit_id) {
            if !commit_id.is_null() {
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
                });
            }
            continue;
        }

        let (commit_tree, all_parents) = {
            if !commit_id.is_null() {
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
                });
            }
            continue;
        }

        let target_blob_id = if commit_id.is_null() {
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
                        });
                    }
                    continue;
                }
            }
        };

        let is_ignored = ignore_set.contains(&commit_id);
        let mut first_parent_prev: Option<(ObjectId, Vec<u8>)> = None;
        let mut exact_same_parent: Option<(ObjectId, i64)> = None;
        let mut parent_blobs: Vec<(ObjectId, i64, Option<ObjectId>)> =
            Vec::with_capacity(parents.len());

        for &pid in &parents {
            let (p_tree, p_time) = {
                let p_info = caches.load_commit(&pid)?;
                (p_info.tree, p_info.commit_time)
            };
            if p_tree == commit_tree && !commit_id.is_null() {
                exact_same_parent = Some((pid, p_time));
                break;
            }
            let p_blob = lookup_blob_in_tree_path(req.odb, &p_tree, &path)?;
            if p_blob == Some(target_blob_id) && !commit_id.is_null() {
                exact_same_parent = Some((pid, p_time));
                break;
            }
            parent_blobs.push((pid, p_time, p_blob));
        }

        if let Some((pid, p_time)) = exact_same_parent {
            let pkey = CliOriginKey {
                commit: pid,
                path: path.clone(),
            };
            let already = suspects.contains_key(&pkey);
            merge_entries(suspects.entry(pkey.clone()).or_default(), entries);
            if !already {
                heap.push(CliQueueItem {
                    priority_time: p_time,
                    seq,
                    key: pkey,
                });
                seq += 1;
            }
            continue;
        }

        let (target_raw, target_line_count) = caches.load_blob(&target_blob_id)?.clone();

        for (idx, (pid, p_time, p_blob)) in parent_blobs.into_iter().enumerate() {
            if entries.is_empty() {
                break;
            }
            let Some(p_bid) = p_blob else {
                continue;
            };
            if idx == 0 {
                first_parent_prev = Some((pid, path.clone()));
            }
            let (parent_raw, parent_line_count) = caches.load_blob(&p_bid)?.clone();
            let hunks = compute_blob_hunks(&parent_raw, &target_raw, &diff_cli, &diff_opts)?;
            let (passed, remaining) = split_entries_by_hunks(
                entries,
                target_line_count,
                parent_line_count,
                &hunks,
                is_ignored,
            );
            entries = remaining;
            if !passed.is_empty() {
                let pkey = CliOriginKey {
                    commit: pid,
                    path: path.clone(),
                };
                let already = suspects.contains_key(&pkey);
                merge_entries(suspects.entry(pkey.clone()).or_default(), passed);
                if !already {
                    heap.push(CliQueueItem {
                        priority_time: p_time,
                        seq,
                        key: pkey,
                    });
                    seq += 1;
                }
            }
        }

        if !entries.is_empty() {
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

fn blame_cli_reverse(req: &BlameEngineRequest<'_>) -> Result<DetailedBlameResult, CliError> {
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
    let start_raw = caches.load_blob(&start_blob_id)?.0.clone();
    let start_lines = split_lines_no_nl(&start_raw);

    let (initial_entries, mut unblamed_lines) =
        build_initial_entries(start_lines.len(), req.line_ranges)?;
    if unblamed_lines == 0 {
        return Ok(DetailedBlameResult {
            result: BlameResult { lines: Vec::new() },
            commit_meta: HashMap::new(),
            origin_previous: HashMap::new(),
            commits_loaded: caches.commits_loaded,
            blobs_loaded: caches.blobs_loaded,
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

        let (cur_raw, cur_line_count) = caches.load_blob(&cur_blob_id)?.clone();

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
            let (k_raw, k_line_count) = caches.load_blob(&k_bid)?.clone();
            // Reversed diff direction: child acts as parent in the reversed graph.
            let hunks = compute_blob_hunks(&k_raw, &cur_raw, &diff_cli, &diff_opts)?;
            let (passed, remaining) = split_entries_by_hunks(
                entries,
                cur_line_count,
                k_line_count,
                &hunks,
                is_ignored,
            );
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

        if !entries.is_empty() {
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
) -> Result<DetailedBlameResult, CliError> {
    blamed_spans.sort_by_key(|s| s.lno);
    let mut lines = Vec::new();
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
        }
    }

    Ok(DetailedBlameResult {
        result: BlameResult { lines },
        commit_meta,
        origin_previous,
        commits_loaded: caches.commits_loaded,
        blobs_loaded: caches.blobs_loaded,
    })
}
