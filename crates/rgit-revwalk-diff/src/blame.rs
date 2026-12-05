//! `blame` / `annotate` with incremental line-interval tracking and bounded history walking.
//!
//! Hidden invariants:
//! - Blame maintains a sorted, non-overlapping list of active line intervals (`BlameEntry`) per
//!   suspect `(commit, path)` queued in a commit-date max-heap.
//! - Processing stops immediately as soon as every line in the target range (`options.line_range`
//!   or the whole file) has been attributed, keeping commit and pack reads bounded for `-L`.
//! - Tree lookup follows only the path components needed for a suspect path (never walks the
//!   full tree unless rename/copy detection needs to compare changed trees against a parent).
//! - `--ignore-rev` passes line responsibility through ignored commits onto their parent(s),
//!   matching upstream Git's hunk-based mapping (matching lines map directly; replaced lines map
//!   onto corresponding parent lines; pure insertions remain blamed on the ignored commit).
//! - `--porcelain` formatting matches Git 2.39.5 byte-for-byte including commit header caching,
//!   `previous <oid> <path>`, `boundary`, C-quoting for special filenames, and group counts.

use crate::diff::{diff_blobs, diff_trees, DiffAlgorithm, DiffOptions, DiffStatus, Hunk};
use crate::error::{Error, Result};
use crate::rename::similarity_score;
use crate::revparse::peel;
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Signature, Timestamp, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{RefStore, RepoPaths};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// Blame configuration.
#[derive(Clone, Debug, Default)]
pub struct BlameOptions {
    /// Restrict to a 1-based inclusive line range (`-L`).
    pub line_range: Option<(usize, usize)>,
    /// Follow renames across history (`-M`).
    pub follow_renames: bool,
    /// Detect copies (`-C`).
    pub detect_copies: bool,
    /// Commits whose changes must be ignored (`--ignore-rev`).
    pub ignore_revs: Vec<ObjectId>,
    /// Ignore whitespace-only changes (`-w`).
    pub ignore_whitespace: bool,
    /// Reverse blame direction (`--reverse`).
    pub reverse: bool,
}

/// One blamed line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlameLine {
    /// Commit that introduced the line (`ObjectId::ZERO` for uncommitted worktree lines).
    pub commit: ObjectId,
    /// 1-based line number in the blamed file.
    pub line_number: usize,
    /// 1-based line number in the originating commit's file.
    pub original_line_number: usize,
    /// Path the line came from in the originating commit.
    pub original_path: Vec<u8>,
    /// Author of the originating commit.
    pub author: Signature,
    /// Committer of the originating commit.
    pub committer: Signature,
    /// Commit summary.
    pub summary: String,
    /// Line content without the trailing newline.
    pub content: Vec<u8>,
}

/// Result of a blame run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BlameResult {
    /// Blamed lines in file order.
    pub lines: Vec<BlameLine>,
}

/// Additional per-commit metadata used by `--porcelain` formatting (`previous`, `boundary`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlameCommitMeta {
    /// Whether this commit is a boundary commit (root commit or range boundary).
    pub is_boundary: bool,
    /// First-parent previous `(commit_id, path)` when the blamed path existed in that parent.
    pub previous: Option<(ObjectId, Vec<u8>)>,
}

/// Extended blame result that carries both [`BlameResult`] and per-commit metadata/diagnostics
/// (for `--porcelain` `previous`/`boundary` lines and bounded-read verification).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DetailedBlameResult {
    /// Standard blame lines.
    pub result: BlameResult,
    /// Per-commit metadata keyed by originating commit OID.
    pub commit_meta: HashMap<ObjectId, BlameCommitMeta>,
    /// Per-`(commit, original_path)` previous `(parent_oid, parent_path)` overrides for commits
    /// blamed across multiple distinct paths (e.g. `-C` copying from two files modified in the
    /// same commit).
    pub origin_previous: HashMap<(ObjectId, Vec<u8>), (ObjectId, Vec<u8>)>,
    /// Number of commits loaded from `Odb` during this blame run.
    pub commits_loaded: usize,
    /// Number of blobs loaded from `Odb` during this blame run.
    pub blobs_loaded: usize,
}

/// Blames `path` (repository-relative) as of `rev` (or the worktree file when `rev` is `None`).
pub fn blame(
    odb: &Odb,
    repo: &RepoPaths,
    path: &Path,
    rev: Option<&ObjectId>,
    options: &BlameOptions,
) -> Result<BlameResult> {
    Ok(blame_detailed(odb, repo, path, rev, options)?.result)
}

/// Blames `path` as of `rev` (or the worktree when `rev` is `None`), returning [`DetailedBlameResult`]
/// with `previous`/`boundary` commit metadata for exact `--porcelain` output and read counters.
pub fn blame_detailed(
    odb: &Odb,
    repo: &RepoPaths,
    path: &Path,
    rev: Option<&ObjectId>,
    options: &BlameOptions,
) -> Result<DetailedBlameResult> {
    blame_range_detailed(odb, repo, path, rev, None, options)
}

/// Blames `path` with optional reverse-target or bottom boundary `end_rev`.
///
/// - When `options.reverse` is `false`: `rev` is the top commit (or `None` for worktree over
///   `HEAD`), and `end_rev` (if `Some`) acts as an exclusive bottom boundary (`end_rev..rev`).
/// - When `options.reverse` is `true`: `rev` is the starting (older) commit and `end_rev` is
///   the ending (newer) commit (defaulting to `HEAD` when `None`). Each line in `rev:path` is
///   attributed to the last commit along the path to `end_rev` where that line still existed.
pub fn blame_range_detailed(
    odb: &Odb,
    repo: &RepoPaths,
    path: &Path,
    rev: Option<&ObjectId>,
    end_rev: Option<&ObjectId>,
    options: &BlameOptions,
) -> Result<DetailedBlameResult> {
    let rel_path = normalize_rel_path(path)?;
    if options.reverse {
        blame_reverse(odb, repo, &rel_path, rev, end_rev, options)
    } else {
        blame_forward(odb, repo, &rel_path, rev, end_rev, options)
    }
}

/// Formats a [`DetailedBlameResult`] in Git's `--porcelain` format (`git blame --porcelain`),
/// matching upstream Git 2.39.5 byte-for-byte.
pub fn format_porcelain(detailed: &DetailedBlameResult) -> Vec<u8> {
    format_porcelain_impl(
        &detailed.result,
        Some(&detailed.commit_meta),
        Some(&detailed.origin_previous),
        false,
    )
}

/// Formats a [`DetailedBlameResult`] in Git's `--line-porcelain` format (emitting full commit
/// headers for every line).
pub fn format_line_porcelain(detailed: &DetailedBlameResult) -> Vec<u8> {
    format_porcelain_impl(
        &detailed.result,
        Some(&detailed.commit_meta),
        Some(&detailed.origin_previous),
        true,
    )
}

/// Formats a [`BlameResult`] in Git's `--porcelain` format.
///
/// When `odb` is provided, also populates `boundary` and `previous <oid> <path>` header lines
/// by inspecting each originating commit's parent(s); pass `None` to emit headers without
/// consulting `Odb`.
pub fn format_blame_porcelain(result: &BlameResult, odb: Option<&Odb>) -> Vec<u8> {
    let derived = odb.map(|db| derive_commit_meta(db, result));
    let commit_meta = derived.as_ref().map(|(cm, _)| cm);
    let origin_previous = derived.as_ref().map(|(_, op)| op);
    format_porcelain_impl(result, commit_meta, origin_previous, false)
}

type DerivedMeta = (
    HashMap<ObjectId, BlameCommitMeta>,
    HashMap<(ObjectId, Vec<u8>), (ObjectId, Vec<u8>)>,
);

fn derive_commit_meta(odb: &Odb, result: &BlameResult) -> DerivedMeta {
    let mut map = HashMap::new();
    let mut origin_prev = HashMap::new();
    let mut seen_origins: HashSet<(ObjectId, Vec<u8>)> = HashSet::new();

    for line in &result.lines {
        let origin_key = (line.commit, line.original_path.clone());
        if !seen_origins.insert(origin_key.clone()) {
            continue;
        }
        if line.commit.is_null() {
            map.entry(line.commit).or_insert(BlameCommitMeta {
                is_boundary: false,
                previous: None,
            });
            continue;
        }
        let Ok(Some(obj)) = odb.read(&line.commit) else {
            continue;
        };
        if obj.kind() != ObjectKind::Commit {
            continue;
        }
        let Ok(commit) = Commit::parse(obj.data()) else {
            continue;
        };
        let is_boundary = commit.parents().is_empty();
        let previous = commit.parents().first().and_then(|parent_id| {
            let parent_obj = odb.read(parent_id).ok()??;
            let parent_commit = Commit::parse(parent_obj.data()).ok()?;
            if lookup_blob_in_tree_uncached(odb, parent_commit.tree(), &line.original_path)
                .ok()
                .flatten()
                .is_some()
            {
                Some((*parent_id, line.original_path.clone()))
            } else {
                None
            }
        });
        if let Some(prev) = &previous {
            origin_prev.insert(origin_key, prev.clone());
        }
        map.entry(line.commit).or_insert(BlameCommitMeta {
            is_boundary,
            previous,
        });
    }
    (map, origin_prev)
}

fn format_porcelain_impl(
    result: &BlameResult,
    commit_meta: Option<&HashMap<ObjectId, BlameCommitMeta>>,
    origin_previous: Option<&HashMap<(ObjectId, Vec<u8>), (ObjectId, Vec<u8>)>>,
    line_porcelain: bool,
) -> Vec<u8> {
    let lines = &result.lines;
    let mut out = Vec::new();
    // Track whether a commit's full metadata header has already been emitted, AND whether a
    // commit appears with more than one distinct `original_path` across the blamed result
    // (matching upstream Git's `emit_one_suspect_detail` + `found_guilty_entry` behavior where
    // `filename` (and `previous` if present) is re-emitted on every group whenever a commit has
    // multiple distinct originating paths, e.g. `-C` copying from two files in the same commit).
    let mut seen_commits: HashSet<ObjectId> = HashSet::new();
    let mut commit_paths: HashMap<ObjectId, HashSet<&[u8]>> = HashMap::new();
    for line in lines {
        commit_paths
            .entry(line.commit)
            .or_default()
            .insert(line.original_path.as_slice());
    }

    let mut i = 0usize;
    while i < lines.len() {
        // Compute contiguous group length: lines from the same commit, same original_path,
        // and consecutive original_line_number and line_number.
        let mut group_len = 1usize;
        while i + group_len < lines.len() {
            let prev = &lines[i + group_len - 1];
            let cur = &lines[i + group_len];
            if cur.commit == prev.commit
                && cur.original_path == prev.original_path
                && cur.original_line_number == prev.original_line_number + 1
                && cur.line_number == prev.line_number + 1
            {
                group_len += 1;
            } else {
                break;
            }
        }

        for k in 0..group_len {
            let entry = &lines[i + k];
            let header_line = if k == 0 {
                format!(
                    "{} {} {} {}\n",
                    entry.commit, entry.original_line_number, entry.line_number, group_len
                )
            } else {
                format!(
                    "{} {} {}\n",
                    entry.commit, entry.original_line_number, entry.line_number
                )
            };
            out.extend_from_slice(header_line.as_bytes());

            let prev_for_entry = origin_previous
                .and_then(|m| m.get(&(entry.commit, entry.original_path.clone())))
                .or_else(|| {
                    commit_meta
                        .and_then(|m| m.get(&entry.commit))
                        .and_then(|meta| meta.previous.as_ref())
                });

            let first_time_for_commit = k == 0 && seen_commits.insert(entry.commit);
            let emit_full_header = line_porcelain || first_time_for_commit;
            let commit_has_multiple_paths = commit_paths
                .get(&entry.commit)
                .is_some_and(|paths| paths.len() > 1);

            if emit_full_header {
                out.extend_from_slice(b"author ");
                out.extend_from_slice(entry.author.name().as_bytes());
                out.push(b'\n');

                out.extend_from_slice(b"author-mail <");
                out.extend_from_slice(entry.author.email().as_bytes());
                out.extend_from_slice(b">\n");

                out.extend_from_slice(
                    format!("author-time {}\n", entry.author.when().seconds()).as_bytes(),
                );
                out.extend_from_slice(
                    format!("author-tz {}\n", entry.author.when().format_tz()).as_bytes(),
                );

                out.extend_from_slice(b"committer ");
                out.extend_from_slice(entry.committer.name().as_bytes());
                out.push(b'\n');

                out.extend_from_slice(b"committer-mail <");
                out.extend_from_slice(entry.committer.email().as_bytes());
                out.extend_from_slice(b">\n");

                out.extend_from_slice(
                    format!("committer-time {}\n", entry.committer.when().seconds()).as_bytes(),
                );
                out.extend_from_slice(
                    format!("committer-tz {}\n", entry.committer.when().format_tz()).as_bytes(),
                );

                out.extend_from_slice(b"summary ");
                out.extend_from_slice(entry.summary.as_bytes());
                out.push(b'\n');

                if let Some(meta) = commit_meta.and_then(|m| m.get(&entry.commit)) {
                    if meta.is_boundary {
                        out.extend_from_slice(b"boundary\n");
                    }
                }
                if let Some((prev_oid, prev_path)) = prev_for_entry {
                    out.extend_from_slice(b"previous ");
                    out.extend_from_slice(prev_oid.to_hex().as_bytes());
                    out.push(b' ');
                    write_porcelain_filename(&mut out, prev_path);
                    out.push(b'\n');
                }

                out.extend_from_slice(b"filename ");
                write_porcelain_filename(&mut out, &entry.original_path);
                out.push(b'\n');
            } else if k == 0 && commit_has_multiple_paths {
                // Subsequent group for a commit that originates lines from multiple distinct paths:
                // emit `previous` (if any) and `filename <path>` just like Git 2.39.5.
                if let Some((prev_oid, prev_path)) = prev_for_entry {
                    out.extend_from_slice(b"previous ");
                    out.extend_from_slice(prev_oid.to_hex().as_bytes());
                    out.push(b' ');
                    write_porcelain_filename(&mut out, prev_path);
                    out.push(b'\n');
                }
                out.extend_from_slice(b"filename ");
                write_porcelain_filename(&mut out, &entry.original_path);
                out.push(b'\n');
            }

            out.push(b'\t');
            out.extend_from_slice(&entry.content);
            out.push(b'\n');
        }

        i += group_len;
    }

    out
}

/// Formats a path the way Git's `write_name_quoted` does in `blame --porcelain`:
/// quotes only if the path contains control chars, `"`, `\`, or non-ASCII bytes (`>= 0x80`).
/// Spaces are NOT quoted!
fn write_porcelain_filename(out: &mut Vec<u8>, path: &[u8]) {
    let needs_quote = path
        .iter()
        .any(|&b| b < 0x20 || b == 0x7F || b == b'"' || b == b'\\' || b >= 0x80);
    if !needs_quote {
        out.extend_from_slice(path);
        return;
    }
    out.push(b'"');
    for &b in path {
        match b {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'\x07' => out.extend_from_slice(b"\\a"),
            b'\x08' => out.extend_from_slice(b"\\b"),
            b'\t' => out.extend_from_slice(b"\\t"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\x0b' => out.extend_from_slice(b"\\v"),
            b'\x0c' => out.extend_from_slice(b"\\f"),
            b'\r' => out.extend_from_slice(b"\\r"),
            0x20..=0x7E => out.push(b),
            other => {
                out.push(b'\\');
                out.push(b'0' + ((other >> 6) & 7));
                out.push(b'0' + ((other >> 3) & 7));
                out.push(b'0' + (other & 7));
            }
        }
    }
    out.push(b'"');
}

// ---------------------------------------------------------------------------
// Internal Data Structures & Helpers
// ---------------------------------------------------------------------------

/// A contiguous block of lines in the final target file currently suspected of originating from
/// `(commit, path)` starting at 0-based `s_lno` in that suspect's file.
#[derive(Clone, Debug)]
struct BlameEntry {
    /// 0-based start line in the final blamed file.
    lno: usize,
    /// Number of lines in this interval.
    num_lines: usize,
    /// 0-based start line in the suspect commit's file.
    s_lno: usize,
    /// Whether this entry has been finalized (attributed) — used during commit-level splitting.
    guilty: bool,
}

/// Key uniquely identifying a suspect origin `(commit, path)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct OriginKey {
    commit: ObjectId,
    path: Vec<u8>,
}

/// Priority queue item: highest commit timestamp popped first (FIFO tie-break via `seq`).
#[derive(Clone, Debug, PartialEq, Eq)]
struct SuspectQueueItem {
    commit_time: i64,
    seq: u64,
    key: OriginKey,
}

impl Ord for SuspectQueueItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.commit_time
            .cmp(&other.commit_time)
            .then_with(|| other.seq.cmp(&self.seq))
            .then_with(|| self.key.commit.cmp(&other.key.commit))
            .then_with(|| self.key.path.cmp(&other.key.path))
    }
}

impl PartialOrd for SuspectQueueItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Full author/committer/summary details loaded only for commits that actually own at least
/// one finalized blamed line (or the synthetic worktree commit).
#[derive(Clone, Debug)]
struct CommitDetails {
    author: Signature,
    committer: Signature,
    summary: String,
}

/// Cached commit data loaded lazily from `Odb`.
#[derive(Clone, Debug)]
struct LoadedCommit {
    tree: ObjectId,
    parents: Vec<ObjectId>,
    commit_time: i64,
    full: Option<CommitDetails>,
}

/// Cached file blob split into line bytes (without trailing `\n`) plus raw bytes for diffing.
#[derive(Clone, Debug)]
struct LoadedFile {
    blob_id: ObjectId,
    raw: Vec<u8>,
    lines: Vec<Vec<u8>>,
}

/// Finalized attribution for a single interval of the target file.
#[derive(Clone, Debug)]
struct BlamedSpan {
    lno: usize,
    num_lines: usize,
    s_lno: usize,
    commit: ObjectId,
    path: Vec<u8>,
}

/// Diff hunk mapping between parent (old) and child (new) files in 0-based line indices.
#[derive(Clone, Copy, Debug)]
struct DiffChunk {
    old_start: usize,
    old_count: usize,
    new_start: usize,
    new_count: usize,
}

/// Cached tree entries loaded lazily from `Odb`.
/// Storing only a lookup helper or keeping the `trees` map bounded prevents unbounded memory
/// growth on 100k-commit walks.
const MAX_CACHED_TREES: usize = 8192;
const MAX_CACHED_BLOBS: usize = 128;
const MAX_CACHED_LOOKUPS: usize = 16384;

/// Lazy ODB cache with bounded memory and object read counters.
struct BlameContext<'a> {
    odb: &'a Odb,
    commits: HashMap<ObjectId, LoadedCommit>,
    trees: HashMap<ObjectId, Tree>,
    /// Memoizes `(tree_id, component_name) -> Option<(FileMode, ObjectId)>` so repeated
    /// unchanged subtrees across thousands of commits resolve in O(1) without re-inflating!
    tree_entry_cache: HashMap<(ObjectId, Vec<u8>), Option<(FileMode, ObjectId)>>,
    blobs: HashMap<ObjectId, LoadedFile>,
    commits_loaded: usize,
    blobs_loaded: usize,
}

impl<'a> BlameContext<'a> {
    fn new(odb: &'a Odb) -> Self {
        BlameContext {
            odb,
            commits: HashMap::new(),
            trees: HashMap::new(),
            tree_entry_cache: HashMap::new(),
            blobs: HashMap::new(),
            commits_loaded: 0,
            blobs_loaded: 0,
        }
    }

    fn load_commit(&mut self, id: &ObjectId) -> Result<&LoadedCommit> {
        if !self.commits.contains_key(id) {
            let obj = self
                .odb
                .read(id)?
                .ok_or_else(|| Error::BadRevision(format!("commit {} not found", id)))?;
            if obj.kind() != ObjectKind::Commit {
                return Err(Error::BadRevision(format!(
                    "object {} is not a commit",
                    id
                )));
            }
            let (tree, parents, commit_time) = parse_commit_header_fast(obj.data())?;
            let loaded = LoadedCommit {
                tree,
                parents,
                commit_time,
                full: None,
            };
            self.commits.insert(*id, loaded);
            self.commits_loaded += 1;
        }
        Ok(self.commits.get(id).unwrap())
    }

    fn load_commit_details(&mut self, id: &ObjectId) -> Result<CommitDetails> {
        if let Some(full) = self.commits.get(id).and_then(|c| c.full.clone()) {
            return Ok(full);
        }
        let obj = self
            .odb
            .read(id)?
            .ok_or_else(|| Error::BadRevision(format!("commit {} not found", id)))?;
        let commit = Commit::parse(obj.data())?;
        let details = CommitDetails {
            author: commit.author().clone(),
            committer: commit.committer().clone(),
            summary: format_blame_summary(id, commit.message()),
        };
        if let Some(slot) = self.commits.get_mut(id) {
            slot.full = Some(details.clone());
        }
        Ok(details)
    }

    fn load_tree(&mut self, id: &ObjectId) -> Result<&Tree> {
        if !self.trees.contains_key(id) {
            if self.trees.len() >= MAX_CACHED_TREES {
                self.trees.clear();
            }
            let obj = self
                .odb
                .read(id)?
                .ok_or_else(|| Error::Other(format!("tree {} not found", id)))?;
            if obj.kind() != ObjectKind::Tree {
                return Err(Error::Other(format!("object {} is not a tree", id)));
            }
            let tree = Tree::parse(obj.data())?;
            self.trees.insert(*id, tree);
        }
        Ok(self.trees.get(id).unwrap())
    }

    /// Looks up `path` (slash-separated repo-relative bytes) inside `tree_id`, reading only the
    /// tree objects along `path`'s directory components.
    ///
    /// Uses direct raw tree-entry scanning without materializing a `Tree` object when the tree
    /// is not yet cached, avoiding allocating `Vec<TreeEntry>` across tens of thousands of
    /// commits on large real repositories.
    fn lookup_blob_in_tree(
        &mut self,
        tree_id: &ObjectId,
        path: &[u8],
    ) -> Result<Option<(FileMode, ObjectId)>> {
        if path.is_empty() {
            return Ok(None);
        }
        let mut cur_tree = *tree_id;
        let parts: Vec<&[u8]> = path.split(|&b| b == b'/').collect();
        for (idx, part) in parts.iter().enumerate() {
            let cache_key = (cur_tree, part.to_vec());
            let found = if let Some(&cached) = self.tree_entry_cache.get(&cache_key) {
                cached
            } else if let Some(cached) = self.trees.get(&cur_tree) {
                let res = cached.get(part).map(|e| (e.mode(), *e.id()));
                if self.tree_entry_cache.len() >= MAX_CACHED_LOOKUPS {
                    self.tree_entry_cache.clear();
                }
                self.tree_entry_cache.insert(cache_key, res);
                res
            } else {
                let obj = self
                    .odb
                    .read(&cur_tree)?
                    .ok_or_else(|| Error::Other(format!("tree {} not found", cur_tree)))?;
                if obj.kind() != ObjectKind::Tree {
                    return Err(Error::Other(format!("object {} is not a tree", cur_tree)));
                }
                let res = find_entry_in_raw_tree(obj.data(), part)?;
                if self.tree_entry_cache.len() >= MAX_CACHED_LOOKUPS {
                    self.tree_entry_cache.clear();
                }
                self.tree_entry_cache.insert(cache_key, res);
                res
            };
            let Some((mode, oid)) = found else {
                return Ok(None);
            };
            let is_last = idx + 1 == parts.len();
            if is_last {
                if mode.is_tree() || mode.is_gitlink() {
                    return Ok(None);
                }
                return Ok(Some((mode, oid)));
            } else {
                if !mode.is_tree() {
                    return Ok(None);
                }
                cur_tree = oid;
            }
        }
        Ok(None)
    }

    fn load_blob(&mut self, blob_id: &ObjectId) -> Result<&LoadedFile> {
        if !self.blobs.contains_key(blob_id) {
            if self.blobs.len() >= MAX_CACHED_BLOBS {
                // Keep the synthetic worktree blob (ObjectId::null()) if present.
                let wt = self.blobs.remove(&ObjectId::null());
                self.blobs.clear();
                if let Some(wt_file) = wt {
                    self.blobs.insert(ObjectId::null(), wt_file);
                }
            }
            let obj = self
                .odb
                .read(blob_id)?
                .ok_or_else(|| Error::Other(format!("blob {} not found", blob_id)))?;
            if obj.kind() != ObjectKind::Blob {
                return Err(Error::Other(format!("object {} is not a blob", blob_id)));
            }
            let raw = obj.into_data();
            let lines = split_file_lines(&raw);
            self.blobs.insert(
                *blob_id,
                LoadedFile {
                    blob_id: *blob_id,
                    raw,
                    lines,
                },
            );
            self.blobs_loaded += 1;
        }
        Ok(self.blobs.get(blob_id).unwrap())
    }

    /// Collects all regular/executable/symlink files in `tree_id` (used only when `-C` copy
    /// detection needs unmodified tree files).
    fn collect_tree_blobs(&mut self, tree_id: &ObjectId) -> Result<Vec<(Vec<u8>, ObjectId)>> {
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
        Ok(out)
    }
}

/// Fast commit header parser that extracts only `tree`, `parent` OIDs, and `committer` Unix
/// timestamp without allocating author/committer `Signature` strings or copying commit bodies.
fn parse_commit_header_fast(payload: &[u8]) -> Result<(ObjectId, Vec<ObjectId>, i64)> {
    let mut tree: Option<ObjectId> = None;
    let mut parents: Vec<ObjectId> = Vec::new();
    let mut commit_time: Option<i64> = None;

    let mut pos = 0usize;
    while pos < payload.len() {
        if payload[pos] == b'\n' {
            break;
        }
        let line_end = payload[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|rel| pos + rel)
            .unwrap_or(payload.len());
        let line = &payload[pos..line_end];
        pos = (line_end + 1).min(payload.len());

        if let Some(rest) = line.strip_prefix(b"tree ") {
            if rest.len() == 40 {
                let s = std::str::from_utf8(rest)
                    .map_err(|_| Error::Other("non-UTF-8 tree oid".into()))?;
                tree = Some(ObjectId::from_hex(s)?);
            }
        } else if let Some(rest) = line.strip_prefix(b"parent ") {
            if rest.len() == 40 {
                let s = std::str::from_utf8(rest)
                    .map_err(|_| Error::Other("non-UTF-8 parent oid".into()))?;
                parents.push(ObjectId::from_hex(s)?);
            }
        } else if let Some(rest) = line.strip_prefix(b"committer ") {
            if let Some(gt) = rest.iter().rposition(|&b| b == b'>') {
                let tail = &rest[gt + 1..];
                if let Ok(tail_str) = std::str::from_utf8(tail) {
                    if let Some(secs_str) = tail_str.split_whitespace().next() {
                        if let Ok(secs) = secs_str.parse::<i64>() {
                            commit_time = Some(secs);
                        }
                    }
                }
            }
            break;
        }
    }

    match (tree, commit_time) {
        (Some(t), Some(ct)) => Ok((t, parents, ct)),
        _ => {
            // Fall back to full canonical parser on unusual header ordering.
            let c = Commit::parse(payload)?;
            Ok((
                *c.tree(),
                c.parents().to_vec(),
                c.committer().when().seconds(),
            ))
        }
    }
}

/// Zero-allocation scan over raw Git tree payload bytes (`<octal-mode> <name>\0<20-byte-oid>`)
/// to locate `target_name` without allocating a `Vec<TreeEntry>`.
fn find_entry_in_raw_tree(data: &[u8], target_name: &[u8]) -> Result<Option<(FileMode, ObjectId)>> {
    let mut i = 0usize;
    let len = data.len();
    while i < len {
        // Parse octal mode up to space.
        let mode_start = i;
        let mut mode_val: u32 = 0;
        while i < len && data[i] != b' ' {
            let d = data[i];
            if !(b'0'..=b'7').contains(&d) {
                return Err(Error::Other("corrupt tree entry mode".into()));
            }
            mode_val = (mode_val << 3) | ((d - b'0') as u32);
            i += 1;
        }
        if i == mode_start || i >= len {
            return Err(Error::Other("corrupt tree entry".into()));
        }
        i += 1; // skip ' '

        let name_start = i;
        while i < len && data[i] != 0 {
            i += 1;
        }
        if i >= len || i + 1 + 20 > len {
            return Err(Error::Other("truncated tree entry".into()));
        }
        let name = &data[name_start..i];
        i += 1; // skip '\0'
        let oid_bytes = &data[i..i + 20];
        i += 20;

        if name == target_name {
            let mode = FileMode::from_tree_octal(mode_val)
                .ok_or_else(|| Error::Other(format!("unknown tree mode {:o}", mode_val)))?;
            let oid = ObjectId::from_slice(oid_bytes)?;
            return Ok(Some((mode, oid)));
        }
    }
    Ok(None)
}

fn lookup_blob_in_tree_uncached(
    odb: &Odb,
    tree_id: &ObjectId,
    path: &[u8],
) -> Result<Option<ObjectId>> {
    if path.is_empty() {
        return Ok(None);
    }
    let mut cur_tree = *tree_id;
    let parts: Vec<&[u8]> = path.split(|&b| b == b'/').collect();
    for (idx, part) in parts.iter().enumerate() {
        let Some(obj) = odb.read(&cur_tree)? else {
            return Ok(None);
        };
        if obj.kind() != ObjectKind::Tree {
            return Ok(None);
        }
        let tree = Tree::parse(obj.data())?;
        let Some(entry) = tree.entries().iter().find(|e| e.name() == *part) else {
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
            cur_tree = *entry.id();
        }
    }
    Ok(None)
}

/// Formats commit summary matching Git's `get_commit_info` (`blame.c`):
/// takes the first non-empty line of the message (skipping leading blank lines), stripping
/// trailing `\r`; falls back to `(<40-hex-oid>)` when the message has no non-empty line.
fn format_blame_summary(oid: &ObjectId, message: &str) -> String {
    for line in message.split('\n') {
        let trimmed_cr = line.strip_suffix('\r').unwrap_or(line);
        if !trimmed_cr.is_empty() {
            return trimmed_cr.to_string();
        }
    }
    format!("({})", oid)
}

/// Normalizes a repo-relative path into forward-slash separated bytes without leading `./` or `/`.
fn normalize_rel_path(path: &Path) -> Result<Vec<u8>> {
    let s = path.to_string_lossy();
    let replaced = s.replace('\\', "/");
    let trimmed = replaced
        .trim_start_matches("./")
        .trim_start_matches('/')
        .trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(Error::BadInput("empty path for blame".into()));
    }
    Ok(trimmed.as_bytes().to_vec())
}

/// Splits raw file bytes into lines (stripping trailing `\n` only, preserving `\r` and arbitrary bytes).
fn split_file_lines(data: &[u8]) -> Vec<Vec<u8>> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut start = 0usize;
    for (i, &b) in data.iter().enumerate() {
        if b == b'\n' {
            lines.push(data[start..i].to_vec());
            start = i + 1;
        }
    }
    if start < data.len() {
        lines.push(data[start..].to_vec());
    }
    lines
}

/// Resolves `HEAD` to a peeled commit OID when `rev` is `None`.
fn resolve_head_commit(odb: &Odb, repo: &RepoPaths) -> Result<Option<ObjectId>> {
    let refs = RefStore::open(repo)?;
    let Some(oid) = refs.resolve("HEAD")? else {
        return Ok(None);
    };
    peel(odb, &oid, ObjectKind::Commit)
}

/// Builds a synthetic worktree commit signature matching Git's `fake_working_tree_commit`.
fn worktree_signature() -> Signature {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    Signature::new(
        "Not Committed Yet",
        "not.committed.yet",
        Timestamp::new(secs, 0),
    )
}

/// Computes diff chunks (`-U0`) between `parent_raw` (old) and `target_raw` (new).
fn compute_diff_chunks(
    parent_raw: &[u8],
    target_raw: &[u8],
    ignore_whitespace: bool,
) -> Result<Vec<DiffChunk>> {
    let opts = DiffOptions {
        algorithm: DiffAlgorithm::Myers,
        context: 0,
        inter_hunk_context: 0,
        function_context: false,
        text: true,
        ignore_all_space: ignore_whitespace,
        ..Default::default()
    };
    let hunks = diff_blobs(parent_raw, target_raw, &opts)?;
    Ok(hunks.iter().map(hunk_to_chunk).collect())
}

/// Converts a `-U0` [`Hunk`] into 0-based `(old_start, old_count, new_start, new_count)`.
///
/// Note Git's `-U0` zero-count convention:
/// - Pure insertion after 1-based line `k`: `old_start = k, old_count = 0` -> 0-based `old_start = k`.
/// - Pure insertion at top (`k = 0`): `old_start = 0, old_count = 0` -> 0-based `old_start = 0`.
/// - Non-empty old span starting at 1-based `k`: `old_start = k, old_count > 0` -> 0-based `old_start = k - 1`.
fn hunk_to_chunk(h: &Hunk) -> DiffChunk {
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
    DiffChunk {
        old_start,
        old_count: h.old_count,
        new_start,
        new_count: h.new_count,
    }
}

/// Computes the 0-based line range `[start, end)` from 1-based inclusive `options.line_range`.
fn resolve_line_range(total_lines: usize, range: Option<(usize, usize)>) -> Result<(usize, usize)> {
    match range {
        None => Ok((0, total_lines)),
        Some((start_1, end_1)) => {
            if total_lines == 0 {
                if start_1 == 0 && end_1 == 0 {
                    return Ok((0, 0));
                }
                return Err(Error::BadInput(format!(
                    "file has only 0 lines (requested -L {},{})",
                    start_1, end_1
                )));
            }
            if start_1 == 0 || end_1 == 0 || start_1 > end_1 {
                return Err(Error::BadInput(format!(
                    "invalid -L range {},{}",
                    start_1, end_1
                )));
            }
            if start_1 > total_lines {
                return Err(Error::BadInput(format!(
                    "file has only {} lines (requested -L {},{})",
                    total_lines, start_1, end_1
                )));
            }
            let clamped_end = end_1.min(total_lines);
            Ok((start_1 - 1, clamped_end))
        }
    }
}

// ---------------------------------------------------------------------------
// Interval Splitting & Passing Logic (Core Incremental Blame Algorithm)
// ---------------------------------------------------------------------------

/// Passes unchanged intervals in `suspect_entries` (in target file) to `parent` using `chunks`
/// (0-based diff hunks from `parent` -> `target`).
///
/// - If `is_ignored` is `false`: only lines strictly OUTSIDE every diff chunk (`unchanged`
///   regions between hunks) are passed to `parent`. Lines inside diff chunks stay in `remaining`.
/// - If `is_ignored` is `true` (`--ignore-rev`): unchanged lines pass through as usual AND lines
///   inside a hunk with `old_count > 0` also pass through to the corresponding parent lines
///   (clamped/mapped proportionally as in Git's `blame_chunk_cb` for ignored commits); lines
///   added in a pure-insertion hunk (`old_count == 0`) or beyond `old_count` stay in `remaining`
///   and will remain attributed to the ignored commit unless another parent claims them.
fn pass_blame_with_chunks(
    suspect_entries: Vec<BlameEntry>,
    target_line_count: usize,
    parent_line_count: usize,
    chunks: &[DiffChunk],
    is_ignored: bool,
) -> (Vec<BlameEntry>, Vec<BlameEntry>) {
    // Build sorted list of passable `(target_start, target_end, parent_start)` segments.
    // For unchanged segments, target line `t` maps 1:1 to `parent_start + (t - target_start)`.
    let mut pass_segments: Vec<(usize, usize, usize)> = Vec::new();
    let mut cur_old = 0usize;
    let mut cur_new = 0usize;

    for chunk in chunks {
        if chunk.new_start > cur_new {
            let len = chunk.new_start - cur_new;
            pass_segments.push((cur_new, cur_new + len, cur_old));
        }
        if is_ignored && chunk.old_count > 0 && chunk.new_count > 0 {
            // Map the first `min(old_count, new_count)` lines of the replacement hunk onto
            // `chunk.old_start .. chunk.old_start + mapped` in parent (matches Git 2.39.5
            // `guess_line_blames` / `blame_chunk` behavior where a 1->3 replacement maps line 1
            // to the replaced parent line and leaves lines 2..3 blamed on the ignored commit).
            let mapped = chunk.old_count.min(chunk.new_count);
            pass_segments.push((chunk.new_start, chunk.new_start + mapped, chunk.old_start));
        }
        cur_old = chunk.old_start + chunk.old_count;
        cur_new = chunk.new_start + chunk.new_count;
    }

    if cur_new < target_line_count {
        let len = (target_line_count - cur_new).min(parent_line_count.saturating_sub(cur_old));
        if len > 0 {
            pass_segments.push((cur_new, cur_new + len, cur_old));
        }
    }

    split_entries_by_segments(suspect_entries, &pass_segments)
}

/// Splits `entries` against sorted, non-overlapping `segments` of `(target_start, target_end, parent_start)`.
/// Returns `(passed_to_parent, remaining_on_target)`.
fn split_entries_by_segments(
    entries: Vec<BlameEntry>,
    segments: &[(usize, usize, usize)],
) -> (Vec<BlameEntry>, Vec<BlameEntry>) {
    let mut passed = Vec::new();
    let mut remaining = Vec::new();
    let mut seg_idx = 0usize;

    for entry in entries {
        let mut cur_s = entry.s_lno;
        let mut cur_l = entry.lno;
        let end_s = entry.s_lno + entry.num_lines;

        while cur_s < end_s {
            // Advance seg_idx past segments that end at or before cur_s.
            while seg_idx < segments.len() && segments[seg_idx].1 <= cur_s {
                seg_idx += 1;
            }
            if seg_idx >= segments.len() || segments[seg_idx].0 >= end_s {
                // Rest of entry does not overlap any pass segment.
                remaining.push(BlameEntry {
                    lno: cur_l,
                    num_lines: end_s - cur_s,
                    s_lno: cur_s,
                    guilty: false,
                });
                break;
            }

            let (seg_start, seg_end, parent_start) = segments[seg_idx];

            // Prefix before segment starts stays on target.
            if cur_s < seg_start {
                let len = seg_start - cur_s;
                remaining.push(BlameEntry {
                    lno: cur_l,
                    num_lines: len,
                    s_lno: cur_s,
                    guilty: false,
                });
                cur_s += len;
                cur_l += len;
            }

            // Overlap passes to parent.
            let ov_end = end_s.min(seg_end);
            let ov_len = ov_end - cur_s;
            if ov_len > 0 {
                let mapped_parent_s = parent_start + (cur_s - seg_start);
                passed.push(BlameEntry {
                    lno: cur_l,
                    num_lines: ov_len,
                    s_lno: mapped_parent_s,
                    guilty: false,
                });
                cur_s += ov_len;
                cur_l += ov_len;
            }
        }
    }

    (passed, remaining)
}

/// Inserts `new_entries` into `dst`, keeping entries sorted by `s_lno` (then `lno`) and
/// coalescing adjacent entries that are contiguous in both `lno` and `s_lno`.
fn merge_entries(dst: &mut Vec<BlameEntry>, new_entries: Vec<BlameEntry>) {
    if new_entries.is_empty() {
        return;
    }
    dst.extend(new_entries);
    dst.sort_by_key(|e| (e.s_lno, e.lno));
    let mut compacted: Vec<BlameEntry> = Vec::with_capacity(dst.len());
    for e in dst.drain(..) {
        if let Some(last) = compacted.last_mut() {
            if last.lno + last.num_lines == e.lno && last.s_lno + last.num_lines == e.s_lno {
                last.num_lines += e.num_lines;
                continue;
            }
        }
        compacted.push(e);
    }
    *dst = compacted;
}

/// Line-movement / copy block matcher (for `-M` intra-file moves and `-C` cross-file copies).
///
/// Finds matching contiguous runs of lines from `remaining` (in `target_lines`) inside
/// `src_lines`, requiring a minimum alphanumeric character score (`MIN_SCORE = 20`, matching Git's
/// `BLAME_DEFAULT_MOVE_SCORE` / `BLAME_DEFAULT_COPY_SCORE`), and splits `remaining` into
/// `(matched_in_src, still_remaining)`.
fn find_moved_or_copied_lines(
    remaining: Vec<BlameEntry>,
    target_lines: &[Vec<u8>],
    src_lines: &[Vec<u8>],
    ignore_whitespace: bool,
    min_alnum_score: usize,
) -> (Vec<BlameEntry>, Vec<BlameEntry>) {
    if remaining.is_empty() || src_lines.is_empty() {
        return (Vec::new(), remaining);
    }

    // Index normalized source lines -> list of 0-based source line indices.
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

    for entry in remaining {
        // Iteratively extract longest matching blocks within this entry until none meets `min_alnum_score`.
        let mut work = vec![entry];
        while let Some(cur) = work.pop() {
            let mut best_match: Option<(usize, usize, usize, usize)> = None; // (t_off, s_idx, len, score)
            let start = cur.s_lno;
            let end = cur.s_lno + cur.num_lines;

            let mut t_pos = start;
            while t_pos < end {
                let norm_t = normalize_line_for_blame(&target_lines[t_pos], ignore_whitespace);
                if let Some(candidates) = src_index.get(norm_t.as_slice()) {
                    for &s_pos in candidates {
                        // Extend run forward while lines match.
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
                        if score >= min_alnum_score {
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

            if let Some((t_off, s_pos, run_len, _)) = best_match {
                // Split `cur` into optional prefix, matched middle, optional suffix.
                let prefix_len = t_off;
                let suffix_start = t_off + run_len;
                let suffix_len = cur.num_lines - suffix_start;

                passed.push(BlameEntry {
                    lno: cur.lno + t_off,
                    num_lines: run_len,
                    s_lno: s_pos,
                    guilty: false,
                });

                if suffix_len > 0 {
                    work.push(BlameEntry {
                        lno: cur.lno + suffix_start,
                        num_lines: suffix_len,
                        s_lno: cur.s_lno + suffix_start,
                        guilty: false,
                    });
                }
                if prefix_len > 0 {
                    work.push(BlameEntry {
                        lno: cur.lno,
                        num_lines: prefix_len,
                        s_lno: cur.s_lno,
                        guilty: false,
                    });
                }
            } else {
                still_remaining.push(cur);
            }
        }
    }

    still_remaining.sort_by_key(|e| (e.s_lno, e.lno));
    (passed, still_remaining)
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

// ---------------------------------------------------------------------------
// Rename & Copy Candidate Discovery Between Commit and Parent
// ---------------------------------------------------------------------------

/// Finds the predecessor path in `parent_tree` when `target_path` was newly introduced in
/// `commit_tree` (did not exist at the same path in `parent_tree`).
///
/// Checks exact blob OID match among deleted paths first (with basename tie-breaking), then
/// falls back to Git's `diffcore-delta` similarity score (`>= 50%`) among deleted paths.
fn find_rename_in_parent(
    ctx: &mut BlameContext<'_>,
    parent_tree: &ObjectId,
    commit_tree: &ObjectId,
    target_path: &[u8],
    target_blob_id: &ObjectId,
    target_raw: &[u8],
) -> Result<Option<(Vec<u8>, ObjectId)>> {
    let diff_opts = DiffOptions {
        context: 0,
        detect_renames: false,
        detect_copies: false,
        ..Default::default()
    };
    let diffs = diff_trees(ctx.odb, Some(parent_tree), Some(commit_tree), &diff_opts)?;
    let deleted: Vec<(Vec<u8>, ObjectId)> = diffs
        .into_iter()
        .filter(|d| d.status == DiffStatus::Deleted)
        .filter_map(|d| Some((d.old_path?, d.old_id?)))
        .collect();

    if deleted.is_empty() {
        return Ok(None);
    }

    let target_base = path_basename(target_path);

    // Pass 1: exact OID match (preferring same basename, then lexicographically smallest path).
    let mut exact_matches: Vec<(Vec<u8>, ObjectId)> = deleted
        .iter()
        .filter(|(_, oid)| oid == target_blob_id)
        .cloned()
        .collect();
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
        let old_raw = ctx.load_blob(&old_oid)?.raw.clone();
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

/// Finds copy source candidates in `parent_tree` for `-C` (`detect_copies`).
///
/// Inspects files modified or deleted in `parent_tree -> commit_tree`, and if `target_path`
/// was newly created in `commit_tree`, also checks unmodified files in `parent_tree` (matching
/// Git's `-C` / `-C -C` copy discovery for newly created files).
fn find_copy_candidates_in_parent(
    ctx: &mut BlameContext<'_>,
    parent_tree: &ObjectId,
    commit_tree: &ObjectId,
    target_path: &[u8],
    path_existed_in_parent: bool,
) -> Result<Vec<(Vec<u8>, ObjectId)>> {
    let diff_opts = DiffOptions {
        context: 0,
        detect_renames: false,
        detect_copies: false,
        ..Default::default()
    };
    let diffs = diff_trees(ctx.odb, Some(parent_tree), Some(commit_tree), &diff_opts)?;
    let mut candidates: Vec<(Vec<u8>, ObjectId)> = Vec::new();
    let mut seen_paths: HashSet<Vec<u8>> = HashSet::new();

    for d in diffs {
        if let (Some(old_path), Some(old_oid)) = (d.old_path, d.old_id) {
            if old_path != target_path && seen_paths.insert(old_path.clone()) {
                candidates.push((old_path, old_oid));
            }
        }
    }

    // For a file newly created in this commit, also consider unmodified files in `parent_tree`
    // so `cp existing.txt new.txt` is traced back to `existing.txt` under `detect_copies`.
    if !path_existed_in_parent {
        let all_parent_files = ctx.collect_tree_blobs(parent_tree)?;
        for (p, oid) in all_parent_files {
            if p != target_path && seen_paths.insert(p.clone()) {
                candidates.push((p, oid));
            }
        }
    }

    candidates.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(candidates)
}

fn path_basename(path: &[u8]) -> &[u8] {
    match path.iter().rposition(|&b| b == b'/') {
        Some(pos) => &path[pos + 1..],
        None => path,
    }
}

// ---------------------------------------------------------------------------
// Forward Blame Engine
// ---------------------------------------------------------------------------

fn blame_forward(
    odb: &Odb,
    repo: &RepoPaths,
    rel_path: &[u8],
    rev: Option<&ObjectId>,
    bottom_boundary: Option<&ObjectId>,
    options: &BlameOptions,
) -> Result<DetailedBlameResult> {
    let mut ctx = BlameContext::new(odb);
    let ignore_set: HashSet<ObjectId> = options.ignore_revs.iter().copied().collect();

    // Determine starting commit (or synthetic worktree commit `ObjectId::ZERO`) and target blob.
    let (start_commit, target_raw, target_lines, worktree_meta) = match rev {
        Some(oid) => {
            let commit_id = peel(odb, oid, ObjectKind::Commit)?
                .ok_or_else(|| Error::BadRevision(format!("{} is not a commit", oid)))?;
            let tree_id = ctx.load_commit(&commit_id)?.tree;
            let Some((_, blob_id)) = ctx.lookup_blob_in_tree(&tree_id, rel_path)? else {
                return Err(Error::BadInput(format!(
                    "no such path '{}' in {}",
                    String::from_utf8_lossy(rel_path),
                    commit_id
                )));
            };
            let loaded = ctx.load_blob(&blob_id)?;
            (commit_id, loaded.raw.clone(), loaded.lines.clone(), None)
        }
        None => {
            let work_tree = repo.work_tree().ok_or_else(|| {
                Error::BadInput("cannot blame working tree file in a bare repository".into())
            })?;
            let fs_path = work_tree.join(String::from_utf8_lossy(rel_path).as_ref());
            let raw = fs::read(&fs_path)?;
            let lines = split_file_lines(&raw);
            let head_commit = resolve_head_commit(odb, repo)?;
            let wt_sig = worktree_signature();
            let wt_summary = format!(
                "Version of {} from {}",
                String::from_utf8_lossy(rel_path),
                String::from_utf8_lossy(rel_path)
            );
            let parents = head_commit.into_iter().collect::<Vec<_>>();
            let wt_loaded = LoadedCommit {
                tree: ObjectId::null(),
                parents,
                commit_time: i64::MAX,
                full: Some(CommitDetails {
                    author: wt_sig.clone(),
                    committer: wt_sig,
                    summary: wt_summary,
                }),
            };
            ctx.commits.insert(ObjectId::null(), wt_loaded);
            (
                ObjectId::null(),
                raw.clone(),
                lines.clone(),
                Some(LoadedFile {
                    blob_id: ObjectId::null(),
                    raw,
                    lines,
                }),
            )
        }
    };

    if let Some(wt_file) = worktree_meta {
        ctx.blobs.insert(ObjectId::null(), wt_file);
    }

    let total_lines = target_lines.len();
    let (range_start, range_end) = resolve_line_range(total_lines, options.line_range)?;
    if range_start == range_end {
        return Ok(DetailedBlameResult {
            result: BlameResult { lines: Vec::new() },
            commit_meta: HashMap::new(),
            origin_previous: HashMap::new(),
            commits_loaded: ctx.commits_loaded,
            blobs_loaded: ctx.blobs_loaded,
        });
    }

    // Active suspect map: OriginKey -> Vec<BlameEntry>
    let mut suspects: HashMap<OriginKey, Vec<BlameEntry>> = HashMap::new();
    let mut heap: BinaryHeap<SuspectQueueItem> = BinaryHeap::new();
    let mut seq: u64 = 0;

    let start_key = OriginKey {
        commit: start_commit,
        path: rel_path.to_vec(),
    };
    let start_time = ctx.load_commit(&start_commit)?.commit_time;
    suspects.insert(
        start_key.clone(),
        vec![BlameEntry {
            lno: range_start,
            num_lines: range_end - range_start,
            s_lno: range_start,
            guilty: false,
        }],
    );
    heap.push(SuspectQueueItem {
        commit_time: start_time,
        seq,
        key: start_key,
    });
    seq += 1;

    let mut blamed_spans: Vec<BlamedSpan> = Vec::new();
    let mut commit_meta: HashMap<ObjectId, BlameCommitMeta> = HashMap::new();
    let mut origin_previous: HashMap<(ObjectId, Vec<u8>), (ObjectId, Vec<u8>)> = HashMap::new();
    let mut unblamed_lines = range_end - range_start;

    // Resolve bottom boundary commit if provided.
    let boundary_commit = match bottom_boundary {
        Some(b) => peel(odb, b, ObjectKind::Commit)?,
        None => None,
    };

    // Helper closure-style macro/function to enqueue entries onto a parent suspect.
    let enqueue_parent = |heap: &mut BinaryHeap<SuspectQueueItem>,
                          suspects: &mut HashMap<OriginKey, Vec<BlameEntry>>,
                          seq: &mut u64,
                          parent_key: OriginKey,
                          parent_time: i64,
                          entries: Vec<BlameEntry>| {
        if entries.is_empty() {
            return;
        }
        let already_queued = suspects.contains_key(&parent_key);
        let slot = suspects.entry(parent_key.clone()).or_default();
        merge_entries(slot, entries);
        if !already_queued {
            heap.push(SuspectQueueItem {
                commit_time: parent_time,
                seq: *seq,
                key: parent_key,
            });
            *seq += 1;
        }
    };

    // Main incremental priority-queue loop.
    // Terminates immediately once `unblamed_lines == 0` or heap is drained.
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

        // If we reached an explicit bottom boundary commit, blame all remaining lines here and
        // mark it as a boundary commit without loading its parents.
        if boundary_commit == Some(commit_id) {
            commit_meta.entry(commit_id).or_insert(BlameCommitMeta {
                is_boundary: true,
                previous: None,
            });
            for e in entries {
                unblamed_lines -= e.num_lines;
                blamed_spans.push(BlamedSpan {
                    lno: e.lno,
                    num_lines: e.num_lines,
                    s_lno: e.s_lno,
                    commit: commit_id,
                    path: path.clone(),
                });
            }
            continue;
        }

        let (commit_tree, parents) = {
            let c = ctx.load_commit(&commit_id)?;
            (c.tree, c.parents.clone())
        };

        // Root commit (no parents): attribute everything here as a boundary commit.
        if parents.is_empty() {
            commit_meta.entry(commit_id).or_insert(BlameCommitMeta {
                is_boundary: true,
                previous: None,
            });
            for e in entries {
                unblamed_lines -= e.num_lines;
                blamed_spans.push(BlamedSpan {
                    lno: e.lno,
                    num_lines: e.num_lines,
                    s_lno: e.s_lno,
                    commit: commit_id,
                    path: path.clone(),
                });
            }
            continue;
        }

        // Resolve target blob id for `(commit_id, path)`.
        let target_blob_id = if commit_id.is_null() {
            ObjectId::null()
        } else {
            match ctx.lookup_blob_in_tree(&commit_tree, &path)? {
                Some((_, bid)) => bid,
                None => {
                    // Should not happen for a queued suspect, but guard cleanly.
                    for e in entries {
                        unblamed_lines -= e.num_lines;
                        blamed_spans.push(BlamedSpan {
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

        // Fast-path TREESAME check: if ANY parent has the EXACT same root tree OID or the EXACT
        // same blob OID at `path`, pass ALL entries straight through to the first such parent
        // WITHOUT inflating the blob (or even loading intermediate trees when root trees match)!
        // This is crucial for bounded pack/object reads on huge histories like cpython/ffmpeg.
        let mut exact_same_parent: Option<(ObjectId, i64)> = None;
        let mut parent_info: Vec<(ObjectId, ObjectId, i64, Option<ObjectId>)> =
            Vec::with_capacity(parents.len());

        for &pid in &parents {
            let (p_tree, p_time) = {
                let pc = ctx.load_commit(&pid)?;
                (pc.tree, pc.commit_time)
            };
            if p_tree == commit_tree && !commit_id.is_null() {
                exact_same_parent = Some((pid, p_time));
                break;
            }
            let p_blob = ctx.lookup_blob_in_tree(&p_tree, &path)?.map(|(_, b)| b);
            if p_blob == Some(target_blob_id) && !commit_id.is_null() && exact_same_parent.is_none()
            {
                exact_same_parent = Some((pid, p_time));
                break;
            }
            parent_info.push((pid, p_tree, p_time, p_blob));
        }

        if let Some((pid, p_time)) = exact_same_parent {
            // Release commit metadata for this pass-through commit so `ctx.commits` stays bounded
            // in memory across 100k-commit histories (it won't be blamed for any lines).
            ctx.commits.remove(&commit_id);
            enqueue_parent(
                &mut heap,
                &mut suspects,
                &mut seq,
                OriginKey {
                    commit: pid,
                    path,
                },
                p_time,
                entries,
            );
            continue;
        }

        // Need actual blob contents for diffing against parent(s).
        let (target_file_raw, target_file_lines) = {
            let f = ctx.load_blob(&target_blob_id)?;
            (f.raw.clone(), f.lines.clone())
        };

        // Pass 1: Same-path comparison against each parent in declaration order.
        for (p_idx, &(pid, p_tree, p_time, p_blob_opt)) in parent_info.iter().enumerate() {
            if entries.is_empty() {
                break;
            }
            if let Some(p_blob_id) = p_blob_opt {
                if p_idx == 0 && first_parent_prev.is_none() {
                    first_parent_prev = Some((pid, path.clone()));
                }
                let (p_raw, p_line_count) = {
                    let pf = ctx.load_blob(&p_blob_id)?;
                    (pf.raw.clone(), pf.lines.len())
                };
                if p_raw == target_file_raw {
                    enqueue_parent(
                        &mut heap,
                        &mut suspects,
                        &mut seq,
                        OriginKey {
                            commit: pid,
                            path: path.clone(),
                        },
                        p_time,
                        entries,
                    );
                    entries = Vec::new();
                    break;
                }
                let chunks =
                    compute_diff_chunks(&p_raw, &target_file_raw, options.ignore_whitespace)?;
                let (passed, rem) = pass_blame_with_chunks(
                    entries,
                    target_file_lines.len(),
                    p_line_count,
                    &chunks,
                    is_ignored,
                );
                entries = rem;
                enqueue_parent(
                    &mut heap,
                    &mut suspects,
                    &mut seq,
                    OriginKey {
                        commit: pid,
                        path: path.clone(),
                    },
                    p_time,
                    passed,
                );
            } else if !commit_id.is_null() {
                // Path did not exist in this parent: Git ALWAYS follows whole-file renames
                // (even without `-M`) when a file is newly introduced in `commit_id`!
                // We also respect rename detection whenever `p_blob_opt` is None.
                if let Some((old_path, old_blob_id)) = find_rename_in_parent(
                    &mut ctx,
                    &p_tree,
                    &commit_tree,
                    &path,
                    &target_blob_id,
                    &target_file_raw,
                )? {
                    if p_idx == 0 && first_parent_prev.is_none() {
                        first_parent_prev = Some((pid, old_path.clone()));
                    }
                    if old_blob_id == target_blob_id {
                        enqueue_parent(
                            &mut heap,
                            &mut suspects,
                            &mut seq,
                            OriginKey {
                                commit: pid,
                                path: old_path,
                            },
                            p_time,
                            entries,
                        );
                        entries = Vec::new();
                        break;
                    }
                    let (p_raw, p_line_count) = {
                        let pf = ctx.load_blob(&old_blob_id)?;
                        (pf.raw.clone(), pf.lines.len())
                    };
                    let chunks =
                        compute_diff_chunks(&p_raw, &target_file_raw, options.ignore_whitespace)?;
                    let (passed, rem) = pass_blame_with_chunks(
                        entries,
                        target_file_lines.len(),
                        p_line_count,
                        &chunks,
                        is_ignored,
                    );
                    entries = rem;
                    enqueue_parent(
                        &mut heap,
                        &mut suspects,
                        &mut seq,
                        OriginKey {
                            commit: pid,
                            path: old_path,
                        },
                        p_time,
                        passed,
                    );
                }
            }
        }

        // Pass 2 (`-M` / `follow_renames`): intra-file moved/copied lines within the same file
        // in each parent.
        if options.follow_renames && !entries.is_empty() {
            for &(pid, _, p_time, p_blob_opt) in &parent_info {
                if entries.is_empty() {
                    break;
                }
                if let Some(p_blob_id) = p_blob_opt {
                    let p_lines = ctx.load_blob(&p_blob_id)?.lines.clone();
                    let (passed, rem) = find_moved_or_copied_lines(
                        entries,
                        &target_file_lines,
                        &p_lines,
                        options.ignore_whitespace,
                        20,
                    );
                    entries = rem;
                    enqueue_parent(
                        &mut heap,
                        &mut suspects,
                        &mut seq,
                        OriginKey {
                            commit: pid,
                            path: path.clone(),
                        },
                        p_time,
                        passed,
                    );
                }
            }
        }

        // Pass 3 (`-C` / `detect_copies`): lines copied from other files in parent(s).
        if options.detect_copies && !entries.is_empty() && !commit_id.is_null() {
            for &(pid, p_tree, p_time, p_blob_opt) in &parent_info {
                if entries.is_empty() {
                    break;
                }
                let candidates = find_copy_candidates_in_parent(
                    &mut ctx,
                    &p_tree,
                    &commit_tree,
                    &path,
                    p_blob_opt.is_some(),
                )?;
                for (cand_path, cand_oid) in candidates {
                    if entries.is_empty() {
                        break;
                    }
                    let cand_lines = ctx.load_blob(&cand_oid)?.lines.clone();
                    let (passed, rem) = find_moved_or_copied_lines(
                        entries,
                        &target_file_lines,
                        &cand_lines,
                        options.ignore_whitespace,
                        40,
                    );
                    entries = rem;
                    enqueue_parent(
                        &mut heap,
                        &mut suspects,
                        &mut seq,
                        OriginKey {
                            commit: pid,
                            path: cand_path,
                        },
                        p_time,
                        passed,
                    );
                }
            }
        }

        // Anything still left in `entries` was genuinely introduced by `commit_id`!
        if !entries.is_empty() {
            if let Some(prev) = &first_parent_prev {
                origin_previous
                    .entry((commit_id, path.clone()))
                    .or_insert_with(|| prev.clone());
            }
            commit_meta.entry(commit_id).or_insert(BlameCommitMeta {
                is_boundary: false,
                previous: first_parent_prev,
            });
            for e in entries {
                unblamed_lines -= e.num_lines;
                blamed_spans.push(BlamedSpan {
                    lno: e.lno,
                    num_lines: e.num_lines,
                    s_lno: e.s_lno,
                    commit: commit_id,
                    path: path.clone(),
                });
            }
        }
    }

    let _ = target_raw;
    let result = assemble_blame_result(&mut ctx, &target_lines, blamed_spans)?;
    Ok(DetailedBlameResult {
        result,
        commit_meta,
        origin_previous,
        commits_loaded: ctx.commits_loaded,
        blobs_loaded: ctx.blobs_loaded,
    })
}

// ---------------------------------------------------------------------------
// Reverse Blame Engine (`--reverse`)
// ---------------------------------------------------------------------------

/// Runs `--reverse` blame: starting from `start_rev:path` (or `HEAD` if `rev` is `None`),
/// walks forward along the DAG toward `end_rev` (defaulting to `HEAD`) and blames each line on
/// the **last** commit in which that line still survived unchanged.
fn blame_reverse(
    odb: &Odb,
    repo: &RepoPaths,
    rel_path: &[u8],
    rev: Option<&ObjectId>,
    end_rev: Option<&ObjectId>,
    options: &BlameOptions,
) -> Result<DetailedBlameResult> {
    let mut ctx = BlameContext::new(odb);

    let head_commit = resolve_head_commit(odb, repo)?;
    let start_id = match rev {
        Some(oid) => peel(odb, oid, ObjectKind::Commit)?
            .ok_or_else(|| Error::BadRevision(format!("{} is not a commit", oid)))?,
        None => head_commit
            .ok_or_else(|| Error::BadRevision("HEAD does not point to a commit".into()))?,
    };
    let end_id = match end_rev {
        Some(oid) => peel(odb, oid, ObjectKind::Commit)?
            .ok_or_else(|| Error::BadRevision(format!("{} is not a commit", oid)))?,
        None => head_commit.unwrap_or(start_id),
    };

    // Load starting file at `start_id:rel_path`.
    let start_tree = ctx.load_commit(&start_id)?.tree;
    let Some((_, start_blob_id)) = ctx.lookup_blob_in_tree(&start_tree, rel_path)? else {
        return Err(Error::BadInput(format!(
            "no such path '{}' in {}",
            String::from_utf8_lossy(rel_path),
            start_id
        )));
    };
    let start_lines = ctx.load_blob(&start_blob_id)?.lines.clone();
    let total_lines = start_lines.len();
    let (range_start, range_end) = resolve_line_range(total_lines, options.line_range)?;
    if range_start == range_end {
        return Ok(DetailedBlameResult {
            result: BlameResult { lines: Vec::new() },
            commit_meta: HashMap::new(),
            origin_previous: HashMap::new(),
            commits_loaded: ctx.commits_loaded,
            blobs_loaded: ctx.blobs_loaded,
        });
    }

    // Build reverse adjacency (`parent -> Vec<child>`) for the reachable subgraph between
    // `start_id` and `end_id` by walking backwards from `end_id` until `start_id`.
    let mut children_map: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();
    let mut visited: HashSet<ObjectId> = HashSet::new();
    let mut dfs_stack: Vec<ObjectId> = vec![end_id];
    visited.insert(end_id);

    while let Some(cid) = dfs_stack.pop() {
        if cid == start_id {
            continue;
        }
        let parents = ctx.load_commit(&cid)?.parents.clone();
        for p in parents {
            children_map.entry(p).or_default().push(cid);
            if visited.insert(p) {
                dfs_stack.push(p);
            }
        }
    }

    // Prune `children_map` to only commits reachable forward from `start_id` AND able to reach
    // `end_id` (already guaranteed by the backward walk from `end_id`).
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

    // Run incremental blame forward along `children_map` using a MIN-timestamp priority queue
    // (oldest commits processed first, passing surviving lines forward to their children!).
    // We negate `commit_time` so `BinaryHeap` pops the oldest commit first.
    let ignore_set: HashSet<ObjectId> = options.ignore_revs.iter().copied().collect();
    let mut suspects: HashMap<OriginKey, Vec<BlameEntry>> = HashMap::new();
    let mut heap: BinaryHeap<SuspectQueueItem> = BinaryHeap::new();
    let mut seq: u64 = 0;

    let start_key = OriginKey {
        commit: start_id,
        path: rel_path.to_vec(),
    };
    let start_time = ctx.load_commit(&start_id)?.commit_time;
    suspects.insert(
        start_key.clone(),
        vec![BlameEntry {
            lno: range_start,
            num_lines: range_end - range_start,
            s_lno: range_start,
            guilty: false,
        }],
    );
    heap.push(SuspectQueueItem {
        commit_time: start_time.saturating_neg(),
        seq,
        key: start_key,
    });
    seq += 1;

    let mut blamed_spans: Vec<BlamedSpan> = Vec::new();
    let mut commit_meta: HashMap<ObjectId, BlameCommitMeta> = HashMap::new();
    let mut origin_previous: HashMap<(ObjectId, Vec<u8>), (ObjectId, Vec<u8>)> = HashMap::new();
    let mut unblamed_lines = range_end - range_start;

    let enqueue_child = |heap: &mut BinaryHeap<SuspectQueueItem>,
                         suspects: &mut HashMap<OriginKey, Vec<BlameEntry>>,
                         seq: &mut u64,
                         child_key: OriginKey,
                         child_time: i64,
                         entries: Vec<BlameEntry>| {
        if entries.is_empty() {
            return;
        }
        let already_queued = suspects.contains_key(&child_key);
        let slot = suspects.entry(child_key.clone()).or_default();
        merge_entries(slot, entries);
        if !already_queued {
            heap.push(SuspectQueueItem {
                commit_time: child_time.saturating_neg(),
                seq: *seq,
                key: child_key,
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
        let kids = children_map.get(&commit_id).cloned().unwrap_or_default();

        // Terminal commit in the reverse range (e.g. `end_id`): surviving lines end here.
        if kids.is_empty() || commit_id == end_id {
            let is_boundary = commit_id == start_id;
            commit_meta.entry(commit_id).or_insert(BlameCommitMeta {
                is_boundary,
                previous: None,
            });
            for e in entries {
                unblamed_lines -= e.num_lines;
                blamed_spans.push(BlamedSpan {
                    lno: e.lno,
                    num_lines: e.num_lines,
                    s_lno: e.s_lno,
                    commit: commit_id,
                    path: path.clone(),
                });
            }
            continue;
        }

        let commit_tree = ctx.load_commit(&commit_id)?.tree;
        let Some((_, cur_blob_id)) = ctx.lookup_blob_in_tree(&commit_tree, &path)? else {
            for e in entries {
                unblamed_lines -= e.num_lines;
                blamed_spans.push(BlamedSpan {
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

        // Fast-path exact blob match against any child.
        let mut exact_child: Option<(ObjectId, i64)> = None;
        let mut child_info: Vec<(ObjectId, ObjectId, i64, Option<ObjectId>)> =
            Vec::with_capacity(kids.len());
        for &kid in &kids {
            let (k_tree, k_time) = {
                let kc = ctx.load_commit(&kid)?;
                (kc.tree, kc.commit_time)
            };
            let k_blob = ctx.lookup_blob_in_tree(&k_tree, &path)?.map(|(_, b)| b);
            if k_blob == Some(cur_blob_id) && exact_child.is_none() {
                exact_child = Some((kid, k_time));
                break;
            }
            child_info.push((kid, k_tree, k_time, k_blob));
        }

        if let Some((kid, k_time)) = exact_child {
            enqueue_child(
                &mut heap,
                &mut suspects,
                &mut seq,
                OriginKey {
                    commit: kid,
                    path,
                },
                k_time,
                entries,
            );
            continue;
        }

        let (cur_raw, cur_lines) = {
            let f = ctx.load_blob(&cur_blob_id)?;
            (f.raw.clone(), f.lines.clone())
        };

        for (c_idx, &(kid, k_tree, k_time, k_blob_opt)) in child_info.iter().enumerate() {
            if entries.is_empty() {
                break;
            }
            if let Some(k_blob_id) = k_blob_opt {
                if c_idx == 0 && first_child_prev.is_none() {
                    first_child_prev = Some((kid, path.clone()));
                }
                let (k_raw, k_line_count) = {
                    let kf = ctx.load_blob(&k_blob_id)?;
                    (kf.raw.clone(), kf.lines.len())
                };
                // Notice reversed diff direction: child is the "parent" in the reverse graph!
                let chunks =
                    compute_diff_chunks(&k_raw, &cur_raw, options.ignore_whitespace)?;
                let (passed, rem) = pass_blame_with_chunks(
                    entries,
                    cur_lines.len(),
                    k_line_count,
                    &chunks,
                    is_ignored,
                );
                entries = rem;
                enqueue_child(
                    &mut heap,
                    &mut suspects,
                    &mut seq,
                    OriginKey {
                        commit: kid,
                        path: path.clone(),
                    },
                    k_time,
                    passed,
                );
            } else {
                // Check if file was renamed forward from `commit_tree:path` -> `k_tree:new_path`.
                if let Some((new_path, new_blob_id)) = find_rename_in_parent(
                    &mut ctx,
                    &k_tree,
                    &commit_tree,
                    &path,
                    &cur_blob_id,
                    &cur_raw,
                )? {
                    if c_idx == 0 && first_child_prev.is_none() {
                        first_child_prev = Some((kid, new_path.clone()));
                    }
                    let (k_raw, k_line_count) = {
                        let kf = ctx.load_blob(&new_blob_id)?;
                        (kf.raw.clone(), kf.lines.len())
                    };
                    let chunks =
                        compute_diff_chunks(&k_raw, &cur_raw, options.ignore_whitespace)?;
                    let (passed, rem) = pass_blame_with_chunks(
                        entries,
                        cur_lines.len(),
                        k_line_count,
                        &chunks,
                        is_ignored,
                    );
                    entries = rem;
                    enqueue_child(
                        &mut heap,
                        &mut suspects,
                        &mut seq,
                        OriginKey {
                            commit: kid,
                            path: new_path,
                        },
                        k_time,
                        passed,
                    );
                }
            }
        }

        if !entries.is_empty() {
            let is_boundary = commit_id == start_id;
            if let Some(prev) = &first_child_prev {
                origin_previous
                    .entry((commit_id, path.clone()))
                    .or_insert_with(|| prev.clone());
            }
            commit_meta.entry(commit_id).or_insert(BlameCommitMeta {
                is_boundary,
                previous: first_child_prev,
            });
            for e in entries {
                unblamed_lines -= e.num_lines;
                blamed_spans.push(BlamedSpan {
                    lno: e.lno,
                    num_lines: e.num_lines,
                    s_lno: e.s_lno,
                    commit: commit_id,
                    path: path.clone(),
                });
            }
        }
    }

    let result = assemble_blame_result(&mut ctx, &start_lines, blamed_spans)?;
    Ok(DetailedBlameResult {
        result,
        commit_meta,
        origin_previous,
        commits_loaded: ctx.commits_loaded,
        blobs_loaded: ctx.blobs_loaded,
    })
}

/// Sorts finalized spans by target line order and materializes [`BlameResult`].
fn assemble_blame_result(
    ctx: &mut BlameContext<'_>,
    target_lines: &[Vec<u8>],
    mut spans: Vec<BlamedSpan>,
) -> Result<BlameResult> {
    spans.sort_by_key(|s| s.lno);
    let mut lines = Vec::new();

    for span in spans {
        let details = ctx.load_commit_details(&span.commit)?;
        for offset in 0..span.num_lines {
            let final_idx = span.lno + offset;
            let orig_idx = span.s_lno + offset;
            lines.push(BlameLine {
                commit: span.commit,
                line_number: final_idx + 1,
                original_line_number: orig_idx + 1,
                original_path: span.path.clone(),
                author: details.author.clone(),
                committer: details.committer.clone(),
                summary: details.summary.clone(),
                content: target_lines[final_idx].clone(),
            });
        }
    }

    Ok(BlameResult { lines })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{ObjectKind, Signature, Timestamp, TreeEntry};
    use rgit_refs_config::RefStore;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TestRepo {
        dir: PathBuf,
        repo: RepoPaths,
        odb: Odb,
        refs: RefStore,
    }

    impl TestRepo {
        fn new(label: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "rgit_blame_test_{}_{}_{}",
                label,
                std::process::id(),
                nanos
            ));
            let git_dir = dir.join(".git");
            fs::create_dir_all(git_dir.join("objects")).unwrap();
            fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
            fs::write(git_dir.join("HEAD"), "ref: refs/heads/main\n").unwrap();
            let repo = RepoPaths::from_parts(&git_dir, &git_dir, Some(dir.clone()), false);
            let odb = Odb::open_repo(&repo).unwrap();
            let refs = RefStore::open(&repo).unwrap();
            TestRepo {
                dir,
                repo,
                odb,
                refs,
            }
        }

        fn write_blob(&self, data: &[u8]) -> ObjectId {
            self.odb.write(ObjectKind::Blob, data).unwrap()
        }

        fn write_tree(&self, entries: &[(&str, ObjectId)]) -> ObjectId {
            // Supports flat and 1-level nested paths (e.g. "dir/file.txt").
            let mut root_files: Vec<TreeEntry> = Vec::new();
            let mut subdirs: HashMap<String, Vec<(&str, ObjectId)>> = HashMap::new();
            for &(path, oid) in entries {
                if let Some((dir, rest)) = path.split_once('/') {
                    subdirs.entry(dir.to_string()).or_default().push((rest, oid));
                } else {
                    root_files.push(TreeEntry::new(
                        FileMode::Regular,
                        path.as_bytes().to_vec(),
                        oid,
                    ));
                }
            }
            for (dir, sub_entries) in subdirs {
                let sub_id = self.write_tree(&sub_entries);
                root_files.push(TreeEntry::new(FileMode::Tree, dir.into_bytes(), sub_id));
            }
            let mut tree = Tree::new();
            for entry in root_files {
                tree.insert(entry);
            }
            self.odb.write(ObjectKind::Tree, &tree.serialize()).unwrap()
        }

        fn commit(
            &self,
            files: &[(&str, &[u8])],
            parents: &[ObjectId],
            author_name: &str,
            author_email: &str,
            timestamp: i64,
            tz_minutes: i16,
            message: &str,
        ) -> ObjectId {
            let entries: Vec<(&str, ObjectId)> = files
                .iter()
                .map(|&(p, data)| (p, self.write_blob(data)))
                .collect();
            let tree_id = self.write_tree(&entries);
            let sig = Signature::new(
                author_name,
                author_email,
                Timestamp::new(timestamp, tz_minutes),
            );
            let c = Commit::new(tree_id, parents.to_vec(), sig.clone(), sig, vec![], message);
            let cid = self.odb.write(ObjectKind::Commit, &c.serialize()).unwrap();
            let main_ref = rgit_refs_config::RefName::new("refs/heads/main").unwrap();
            self.refs.update(&main_ref, &cid, None, None).unwrap();
            cid
        }
    }

    impl Drop for TestRepo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn blame_linear_and_merge_attribution_and_porcelain_format() {
        let tr = TestRepo::new("linear_merge");
        // c1: base 7 lines
        let c1 = tr.commit(
            &[("a.txt", b"one\ntwo\nthree\nfour\nfive\nsix\nseven\n")],
            &[],
            "Alice",
            "alice@example.com",
            1_700_000_000,
            0,
            "c1\n",
        );
        // c2 (branch): edits line 2
        let c2 = tr.commit(
            &[("a.txt", b"one\nTWO\nthree\nfour\nfive\nsix\nseven\n")],
            &[c1],
            "Alice",
            "alice@example.com",
            1_700_000_100,
            0,
            "c2 branch\n",
        );
        // c3 (main): edits line 6
        let c3 = tr.commit(
            &[("a.txt", b"one\ntwo\nthree\nfour\nfive\nSIX\nseven\n")],
            &[c1],
            "Alice",
            "alice@example.com",
            1_700_000_200,
            0,
            "c3 main\n",
        );
        // c4 (clean merge of c3 and c2)
        let c4 = tr.commit(
            &[("a.txt", b"one\nTWO\nthree\nfour\nfive\nSIX\nseven\n")],
            &[c3, c2],
            "Alice",
            "alice@example.com",
            1_700_000_300,
            0,
            "c4 merge\n",
        );

        let detailed =
            blame_detailed(&tr.odb, &tr.repo, Path::new("a.txt"), Some(&c4), &BlameOptions::default())
                .unwrap();
        let commits: Vec<ObjectId> = detailed.result.lines.iter().map(|l| l.commit).collect();
        assert_eq!(commits, vec![c1, c2, c1, c1, c1, c3, c1]);

        // Verify byte-exact Git 2.39.5 --porcelain output!
        let porcelain = String::from_utf8(format_porcelain(&detailed)).unwrap();
        let expected = format!(
            "{c1} 1 1 1\n\
author Alice\n\
author-mail <alice@example.com>\n\
author-time 1700000000\n\
author-tz +0000\n\
committer Alice\n\
committer-mail <alice@example.com>\n\
committer-time 1700000000\n\
committer-tz +0000\n\
summary c1\n\
boundary\n\
filename a.txt\n\
\tone\n\
{c2} 2 2 1\n\
author Alice\n\
author-mail <alice@example.com>\n\
author-time 1700000100\n\
author-tz +0000\n\
committer Alice\n\
committer-mail <alice@example.com>\n\
committer-time 1700000100\n\
committer-tz +0000\n\
summary c2 branch\n\
previous {c1} a.txt\n\
filename a.txt\n\
\tTWO\n\
{c1} 3 3 3\n\
\tthree\n\
{c1} 4 4\n\
\tfour\n\
{c1} 5 5\n\
\tfive\n\
{c3} 6 6 1\n\
author Alice\n\
author-mail <alice@example.com>\n\
author-time 1700000200\n\
author-tz +0000\n\
committer Alice\n\
committer-mail <alice@example.com>\n\
committer-time 1700000200\n\
committer-tz +0000\n\
summary c3 main\n\
previous {c1} a.txt\n\
filename a.txt\n\
\tSIX\n\
{c1} 7 7 1\n\
\tseven\n",
            c1 = c1,
            c2 = c2,
            c3 = c3,
        );
        assert_eq!(porcelain, expected);

        // Also test evil merge where merge commit itself edits line 4.
        let c5 = tr.commit(
            &[("a.txt", b"one\nTWO\nthree\nEVIL\nfive\nSIX\nseven\n")],
            &[c4, c2],
            "Alice",
            "alice@example.com",
            1_700_000_400,
            0,
            "c5 evil merge\n",
        );
        let res = blame(&tr.odb, &tr.repo, Path::new("a.txt"), Some(&c5), &BlameOptions::default())
            .unwrap();
        let commits: Vec<ObjectId> = res.lines.iter().map(|l| l.commit).collect();
        assert_eq!(commits, vec![c1, c2, c1, c5, c1, c3, c1]);
    }

    #[test]
    fn blame_line_range_early_termination_bounds_commits_and_blobs() {
        let tr = TestRepo::new("early_stop");
        // Build a 120-commit linear chain where commits 1..=118 modify line 1,
        // and commit 120 (HEAD) modifies line 2!
        let mut parent: Option<ObjectId> = None;
        let mut head = ObjectId::null();
        for i in 0..120 {
            let content = if i == 119 {
                format!("line1_v118\nline2_changed_at_head\nline3\n")
            } else {
                format!("line1_v{}\nline2_orig\nline3\n", i)
            };
            let parents: Vec<ObjectId> = parent.into_iter().collect();
            head = tr.commit(
                &[("f.txt", content.as_bytes())],
                &parents,
                "Alice",
                "alice@example.com",
                1_700_000_000 + i as i64 * 10,
                0,
                &format!("commit {}\n", i),
            );
            parent = Some(head);
        }

        // Blaming `-L 2,2` MUST stop immediately after inspecting HEAD and HEAD~1!
        let opts = BlameOptions {
            line_range: Some((2, 2)),
            ..Default::default()
        };
        let detailed = blame_detailed(&tr.odb, &tr.repo, Path::new("f.txt"), Some(&head), &opts)
            .unwrap();
        assert_eq!(detailed.result.lines.len(), 1);
        assert_eq!(detailed.result.lines[0].commit, head);
        assert_eq!(detailed.result.lines[0].line_number, 2);
        assert_eq!(detailed.result.lines[0].content, b"line2_changed_at_head");
        // Bounded read assertion: only HEAD and HEAD~1 loaded (2 commits, 2 blobs — NOT 120!).
        assert!(
            detailed.commits_loaded <= 2,
            "expected early termination <= 2 commits, loaded {}",
            detailed.commits_loaded
        );
        assert!(
            detailed.blobs_loaded <= 2,
            "expected early termination <= 2 blobs, loaded {}",
            detailed.blobs_loaded
        );
    }

    #[test]
    fn blame_rename_following_and_intra_file_move_and_copy_detection() {
        let tr = TestRepo::new("rename_copy");
        let base_content = b"alpha line long enough\nbeta line long enough\ngamma line long enough\ndelta line long enough\nepsilon line long enough\nzeta line long enough\n";
        let c1 = tr.commit(
            &[("orig.txt", base_content)],
            &[],
            "Alice",
            "alice@example.com",
            1_700_000_000,
            0,
            "c1 add orig\n",
        );

        // c2: rename orig.txt -> renamed.txt AND edit line 3
        let renamed_content = b"alpha line long enough\nbeta line long enough\nGAMMA EDITED LINE\ndelta line long enough\nepsilon line long enough\nzeta line long enough\n";
        let c2 = tr.commit(
            &[("renamed.txt", renamed_content)],
            &[c1],
            "Alice",
            "alice@example.com",
            1_700_000_100,
            0,
            "c2 rename+edit\n",
        );

        let opts = BlameOptions {
            follow_renames: true,
            ..Default::default()
        };
        let res = blame(&tr.odb, &tr.repo, Path::new("renamed.txt"), Some(&c2), &opts).unwrap();
        assert_eq!(res.lines.len(), 6);
        assert_eq!(res.lines[0].commit, c1);
        assert_eq!(res.lines[0].original_path, b"orig.txt");
        assert_eq!(res.lines[2].commit, c2);
        assert_eq!(res.lines[2].original_path, b"renamed.txt");
        assert_eq!(res.lines[5].commit, c1);
        assert_eq!(res.lines[5].original_path, b"orig.txt");

        // c3: intra-file move of last 3 lines to top (`-M` / `follow_renames`)
        let moved_content = b"delta line long enough\nepsilon line long enough\nzeta line long enough\nalpha line long enough\nbeta line long enough\nGAMMA EDITED LINE\n";
        let c3 = tr.commit(
            &[("renamed.txt", moved_content)],
            &[c2],
            "Alice",
            "alice@example.com",
            1_700_000_200,
            0,
            "c3 move lines\n",
        );
        let res_move =
            blame(&tr.odb, &tr.repo, Path::new("renamed.txt"), Some(&c3), &opts).unwrap();
        // All 6 lines trace back past c3!
        assert_eq!(res_move.lines[0].commit, c1);
        assert_eq!(res_move.lines[0].original_line_number, 4);
        assert_eq!(res_move.lines[1].commit, c1);
        assert_eq!(res_move.lines[2].commit, c1);
        assert_eq!(res_move.lines[3].commit, c1);
        assert_eq!(res_move.lines[4].commit, c1);
        assert_eq!(res_move.lines[5].commit, c2);

        // c4: copy renamed.txt -> copy.txt + append extra line (`-C` / `detect_copies`)
        let copy_content = b"delta line long enough\nepsilon line long enough\nzeta line long enough\nalpha line long enough\nbeta line long enough\nGAMMA EDITED LINE\nextra new line\n";
        let c4 = tr.commit(
            &[("renamed.txt", moved_content), ("copy.txt", copy_content)],
            &[c3],
            "Alice",
            "alice@example.com",
            1_700_000_300,
            0,
            "c4 copy file\n",
        );

        // Without -C: copy.txt is all blamed on c4.
        let res_no_c = blame(
            &tr.odb,
            &tr.repo,
            Path::new("copy.txt"),
            Some(&c4),
            &BlameOptions::default(),
        )
        .unwrap();
        assert!(res_no_c.lines.iter().all(|l| l.commit == c4));

        // With -C: first 6 lines trace back to c1/c2 via orig.txt/renamed.txt, line 7 stays c4.
        let opts_c = BlameOptions {
            follow_renames: true,
            detect_copies: true,
            ..Default::default()
        };
        let res_c = blame(&tr.odb, &tr.repo, Path::new("copy.txt"), Some(&c4), &opts_c).unwrap();
        assert_eq!(res_c.lines[0].commit, c1);
        assert_eq!(res_c.lines[0].original_path, b"orig.txt");
        assert_eq!(res_c.lines[5].commit, c2);
        assert_eq!(res_c.lines[5].original_path, b"renamed.txt");
        assert_eq!(res_c.lines[6].commit, c4);
        assert_eq!(res_c.lines[6].original_path, b"copy.txt");
    }

    #[test]
    fn blame_ignore_rev_and_ignore_whitespace() {
        let tr = TestRepo::new("ignore_ws");
        let c1 = tr.commit(
            &[("f.txt", b"a\nb\nc\nd\n")],
            &[],
            "Alice",
            "alice@example.com",
            1_700_000_000,
            0,
            "c1\n",
        );
        // c2: changes b -> B (and will be ignored in first check)
        let c2 = tr.commit(
            &[("f.txt", b"a\nB\nc\nd\n")],
            &[c1],
            "Alice",
            "alice@example.com",
            1_700_000_100,
            0,
            "c2 reformat\n",
        );
        // c3: changes c -> C and adds whitespace around B
        let c3 = tr.commit(
            &[("f.txt", b"a\n  B  \nC\nd\n")],
            &[c2],
            "Alice",
            "alice@example.com",
            1_700_000_200,
            0,
            "c3 edit c and ws on B\n",
        );

        // Normal blame: line 2 is blamed on c3 (because of whitespace edit).
        let normal =
            blame(&tr.odb, &tr.repo, Path::new("f.txt"), Some(&c3), &BlameOptions::default())
                .unwrap();
        assert_eq!(
            normal.lines.iter().map(|l| l.commit).collect::<Vec<_>>(),
            vec![c1, c3, c3, c1]
        );

        // `-w` ignores whitespace-only change in c3 -> line 2 blamed on c2!
        let ws_opts = BlameOptions {
            ignore_whitespace: true,
            ..Default::default()
        };
        let ws_res = blame(&tr.odb, &tr.repo, Path::new("f.txt"), Some(&c3), &ws_opts).unwrap();
        assert_eq!(
            ws_res.lines.iter().map(|l| l.commit).collect::<Vec<_>>(),
            vec![c1, c2, c3, c1]
        );
        assert_eq!(ws_res.lines[1].content, b"  B  ");

        // `-w` + `--ignore-rev c2`: line 2 passes through c3 (ws) AND c2 (ignored) -> c1!
        let ig_opts = BlameOptions {
            ignore_whitespace: true,
            ignore_revs: vec![c2],
            ..Default::default()
        };
        let ig_res = blame(&tr.odb, &tr.repo, Path::new("f.txt"), Some(&c3), &ig_opts).unwrap();
        assert_eq!(
            ig_res.lines.iter().map(|l| l.commit).collect::<Vec<_>>(),
            vec![c1, c1, c3, c1]
        );
    }

    #[test]
    fn blame_worktree_uncommitted_lines() {
        let tr = TestRepo::new("worktree");
        let c1 = tr.commit(
            &[("a.txt", b"line1\nline2\nline3\nline4\n")],
            &[],
            "Alice",
            "alice@example.com",
            1_700_000_000,
            0,
            "initial\n",
        );
        let c2 = tr.commit(
            &[("a.txt", b"line1\nline2-mod\nline3\nline4\n")],
            &[c1],
            "Alice",
            "alice@example.com",
            1_700_000_100,
            120,
            "modify line2\n",
        );

        // Write modified file to worktree (line 3 edited locally).
        fs::write(tr.dir.join("a.txt"), b"line1\nline2-mod\nline3-wt\nline4\n").unwrap();

        let detailed =
            blame_detailed(&tr.odb, &tr.repo, Path::new("a.txt"), None, &BlameOptions::default())
                .unwrap();
        assert_eq!(detailed.result.lines.len(), 4);
        assert_eq!(detailed.result.lines[0].commit, c1);
        assert_eq!(detailed.result.lines[1].commit, c2);
        assert_eq!(detailed.result.lines[2].commit, ObjectId::null());
        assert_eq!(detailed.result.lines[2].author.name(), "Not Committed Yet");
        assert_eq!(detailed.result.lines[2].author.email(), "not.committed.yet");
        assert_eq!(detailed.result.lines[2].content, b"line3-wt");
        assert_eq!(detailed.result.lines[3].commit, c1);

        // Porcelain header includes `previous <c2> a.txt` for the uncommitted line.
        let porcelain = String::from_utf8(format_porcelain(&detailed)).unwrap();
        assert!(porcelain.contains(&format!("previous {} a.txt\n", c2)));
        assert!(porcelain.contains("0000000000000000000000000000000000000000 3 3 1\n"));
    }

    #[test]
    fn blame_reverse_mode() {
        let tr = TestRepo::new("reverse");
        let c1 = tr.commit(
            &[("f.txt", b"a\nb\nc\nd\n")],
            &[],
            "Alice",
            "alice@example.com",
            1_700_000_000,
            0,
            "c1\n",
        );
        let c2 = tr.commit(
            &[("f.txt", b"a\nb-mod\nc\nd\n")],
            &[c1],
            "Alice",
            "alice@example.com",
            1_700_000_100,
            0,
            "c2\n",
        );
        let c3 = tr.commit(
            &[("f.txt", b"a\nb-mod\nc-mod\nd\n")],
            &[c2],
            "Alice",
            "alice@example.com",
            1_700_000_200,
            0,
            "c3\n",
        );

        let opts = BlameOptions {
            reverse: true,
            ..Default::default()
        };
        let detailed = blame_range_detailed(
            &tr.odb,
            &tr.repo,
            Path::new("f.txt"),
            Some(&c1),
            Some(&c3),
            &opts,
        )
        .unwrap();
        // Matches Git 2.39.5 `git blame --reverse c1..c3 -- f.txt`:
        // line 1 ('a') survives to c3
        // line 2 ('b') last seen in c1 (deleted/modified in c2)
        // line 3 ('c') last seen in c2 (deleted/modified in c3)
        // line 4 ('d') survives to c3
        assert_eq!(
            detailed
                .result
                .lines
                .iter()
                .map(|l| l.commit)
                .collect::<Vec<_>>(),
            vec![c3, c1, c2, c3]
        );
        assert_eq!(detailed.result.lines[0].content, b"a");
        assert_eq!(detailed.result.lines[1].content, b"b");
        assert_eq!(detailed.result.lines[2].content, b"c");
        assert_eq!(detailed.result.lines[3].content, b"d");

        // Verify byte-exact porcelain output against Git 2.39.5!
        let porcelain = String::from_utf8(format_porcelain(&detailed)).unwrap();
        let expected = format!(
            "{c3} 1 1 1\n\
author Alice\n\
author-mail <alice@example.com>\n\
author-time 1700000200\n\
author-tz +0000\n\
committer Alice\n\
committer-mail <alice@example.com>\n\
committer-time 1700000200\n\
committer-tz +0000\n\
summary c3\n\
filename f.txt\n\
\ta\n\
{c1} 2 2 1\n\
author Alice\n\
author-mail <alice@example.com>\n\
author-time 1700000000\n\
author-tz +0000\n\
committer Alice\n\
committer-mail <alice@example.com>\n\
committer-time 1700000000\n\
committer-tz +0000\n\
summary c1\n\
boundary\n\
previous {c2} f.txt\n\
filename f.txt\n\
\tb\n\
{c2} 3 3 1\n\
author Alice\n\
author-mail <alice@example.com>\n\
author-time 1700000100\n\
author-tz +0000\n\
committer Alice\n\
committer-mail <alice@example.com>\n\
committer-time 1700000100\n\
committer-tz +0000\n\
summary c2\n\
previous {c3} f.txt\n\
filename f.txt\n\
\tc\n\
{c3} 4 4 1\n\
\td\n",
            c1 = c1,
            c2 = c2,
            c3 = c3,
        );
        assert_eq!(porcelain, expected);
    }

    #[test]
    fn blame_porcelain_same_commit_multi_file_copy() {
        // Test both root commit and non-root commit originating lines from multiple distinct paths
        // in the same commit via `-C`, verifying byte-exact Git 2.39.5 `--porcelain` output.
        let tr = TestRepo::new("multi_file_copy_porcelain");
        let c0 = tr.commit(
            &[
                ("f1.txt", b"base1\nbase2\nbase3\n"),
                ("f2.txt", b"base2_1\nbase2_2\n"),
            ],
            &[],
            "Alice",
            "alice@example.com",
            1_700_000_000,
            0,
            "c0\n",
        );
        let f1_v2 = concat!(
            "alpha1 from file one long enough to score over forty\n",
            "alpha2 from file one long enough to score over forty\n",
            "beta1 from file one long enough to score over forty\n",
        );
        let f2_v2 = concat!(
            "gamma1 from file two long enough to score over forty\n",
            "gamma2 from file two long enough to score over forty\n",
        );
        let c1 = tr.commit(
            &[("f1.txt", f1_v2.as_bytes()), ("f2.txt", f2_v2.as_bytes())],
            &[c0],
            "Alice",
            "alice@example.com",
            1_700_000_100,
            0,
            "c1 update f1 and f2\n",
        );
        let combined = concat!(
            "alpha1 from file one long enough to score over forty\n",
            "alpha2 from file one long enough to score over forty\n",
            "gamma1 from file two long enough to score over forty\n",
            "gamma2 from file two long enough to score over forty\n",
            "beta1 from file one long enough to score over forty\n",
        );
        let c2 = tr.commit(
            &[
                ("f1.txt", f1_v2.as_bytes()),
                ("f2.txt", f2_v2.as_bytes()),
                ("combined.txt", combined.as_bytes()),
            ],
            &[c1],
            "Alice",
            "alice@example.com",
            1_700_000_200,
            0,
            "c2 copy from f1 and f2\n",
        );

        let opts = BlameOptions {
            follow_renames: true,
            detect_copies: true,
            ..Default::default()
        };
        let detailed =
            blame_detailed(&tr.odb, &tr.repo, Path::new("combined.txt"), Some(&c2), &opts)
                .unwrap();

        // All 5 lines originate in c1, from f1.txt (1-2), f2.txt (3-4), f1.txt (5).
        assert_eq!(detailed.result.lines.len(), 5);
        assert!(detailed.result.lines.iter().all(|l| l.commit == c1));
        assert_eq!(detailed.result.lines[0].original_path, b"f1.txt");
        assert_eq!(detailed.result.lines[2].original_path, b"f2.txt");
        assert_eq!(detailed.result.lines[4].original_path, b"f1.txt");

        let porcelain = String::from_utf8(format_porcelain(&detailed)).unwrap();
        let expected = format!(
            "{c1} 1 1 2\n\
author Alice\n\
author-mail <alice@example.com>\n\
author-time 1700000100\n\
author-tz +0000\n\
committer Alice\n\
committer-mail <alice@example.com>\n\
committer-time 1700000100\n\
committer-tz +0000\n\
summary c1 update f1 and f2\n\
previous {c0} f1.txt\n\
filename f1.txt\n\
\talpha1 from file one long enough to score over forty\n\
{c1} 2 2\n\
\talpha2 from file one long enough to score over forty\n\
{c1} 1 3 2\n\
previous {c0} f2.txt\n\
filename f2.txt\n\
\tgamma1 from file two long enough to score over forty\n\
{c1} 2 4\n\
\tgamma2 from file two long enough to score over forty\n\
{c1} 3 5 1\n\
previous {c0} f1.txt\n\
filename f1.txt\n\
\tbeta1 from file one long enough to score over forty\n",
            c0 = c0,
            c1 = c1,
        );
        assert_eq!(porcelain, expected);

        // Also verify `format_blame_porcelain(&detailed.result, Some(&tr.odb))` produces the same output.
        let porcelain_derived =
            String::from_utf8(format_blame_porcelain(&detailed.result, Some(&tr.odb))).unwrap();
        assert_eq!(porcelain_derived, expected);
    }

    #[test]
    fn blame_reverse_non_root_start_emits_boundary() {
        let tr = TestRepo::new("reverse_non_root");
        let c1 = tr.commit(
            &[("f.txt", b"a\nb\nc\nd\n")],
            &[],
            "Alice",
            "alice@example.com",
            1_700_000_000,
            0,
            "c1\n",
        );
        let c2 = tr.commit(
            &[("f.txt", b"a\nb-mod\nc\nd\n")],
            &[c1],
            "Alice",
            "alice@example.com",
            1_700_000_100,
            0,
            "c2\n",
        );
        let c3 = tr.commit(
            &[("f.txt", b"a\nb-mod\nc-mod\nd\n")],
            &[c2],
            "Alice",
            "alice@example.com",
            1_700_000_200,
            0,
            "c3\n",
        );
        let c4 = tr.commit(
            &[("f.txt", b"a\nb-mod\nc-mod\nd-mod\n")],
            &[c3],
            "Alice",
            "alice@example.com",
            1_700_000_300,
            0,
            "c4\n",
        );

        let opts = BlameOptions {
            reverse: true,
            ..Default::default()
        };
        let detailed = blame_range_detailed(
            &tr.odb,
            &tr.repo,
            Path::new("f.txt"),
            Some(&c2),
            Some(&c4),
            &opts,
        )
        .unwrap();

        assert_eq!(
            detailed
                .result
                .lines
                .iter()
                .map(|l| l.commit)
                .collect::<Vec<_>>(),
            vec![c4, c4, c2, c3]
        );
        assert!(detailed.commit_meta.get(&c2).unwrap().is_boundary);
        assert!(!detailed.commit_meta.get(&c3).unwrap().is_boundary);
        assert!(!detailed.commit_meta.get(&c4).unwrap().is_boundary);

        let porcelain = String::from_utf8(format_porcelain(&detailed)).unwrap();
        let expected = format!(
            "{c4} 1 1 2\n\
author Alice\n\
author-mail <alice@example.com>\n\
author-time 1700000300\n\
author-tz +0000\n\
committer Alice\n\
committer-mail <alice@example.com>\n\
committer-time 1700000300\n\
committer-tz +0000\n\
summary c4\n\
filename f.txt\n\
\ta\n\
{c4} 2 2\n\
\tb-mod\n\
{c2} 3 3 1\n\
author Alice\n\
author-mail <alice@example.com>\n\
author-time 1700000100\n\
author-tz +0000\n\
committer Alice\n\
committer-mail <alice@example.com>\n\
committer-time 1700000100\n\
committer-tz +0000\n\
summary c2\n\
boundary\n\
previous {c3} f.txt\n\
filename f.txt\n\
\tc\n\
{c3} 4 4 1\n\
author Alice\n\
author-mail <alice@example.com>\n\
author-time 1700000200\n\
author-tz +0000\n\
committer Alice\n\
committer-mail <alice@example.com>\n\
committer-time 1700000200\n\
committer-tz +0000\n\
summary c3\n\
previous {c4} f.txt\n\
filename f.txt\n\
\td\n",
            c2 = c2,
            c3 = c3,
            c4 = c4,
        );
        assert_eq!(porcelain, expected);
    }

    #[test]
    fn blame_porcelain_quotes_special_filenames_not_spaces() {
        let mut out = Vec::new();
        write_porcelain_filename(&mut out, b"a b.txt");
        assert_eq!(out, b"a b.txt");

        out.clear();
        write_porcelain_filename(&mut out, b"a\"b.txt");
        assert_eq!(out, b"\"a\\\"b.txt\"");
    }
}
