//! Working-tree status computation (`status`, `status --porcelain`, `wt-status`) with
//! zero-redundant-read and O(N) guarantees.
//!
//! Hidden invariants:
//! - On a stat-clean index, `status()` reads **0** worktree file bytes and **0** loose blobs.
//! - Uses `CacheTree` O(1) subtree skipping when comparing `HEAD` tree against the index so
//!   matching subtrees are not even inflated from `Odb`.
//! - Never writes `.git/index` when `options.may_write_index == false` or when no cached stat
//!   entry actually changed.
//! - Strictly O(N) across `HEAD` tree, index entries, and worktree walk (sorted merge walks and
//!   prefix-indexed lookups; no O(N^2) scans).

use crate::cache_tree::CacheTreeEntry;
use crate::entry::IndexEntry;
use crate::error::{Error, Result};
use crate::index::{Index, IndexWriteOptions, WorktreeEntryChange};
use rgit_object::{compare_tree_names, Commit, FileMode, ObjectId, ObjectKind, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, Head, IgnoreStack, MatchResult, Pathspec, RefStore, RepoPaths};
use rgit_revwalk_diff::{
    detect_renames_with_odb, DiffFile, DiffOptions, DiffStatus, RenameOptions, RevWalk,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};
use std::fs;
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// State of one path in one column of the status output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatusState {
    /// Unmodified.
    Unmodified,
    /// Content or mode modified.
    Modified,
    /// Added to the index.
    Added,
    /// Removed from the index.
    Deleted,
    /// Renamed in the index.
    Renamed,
    /// Copied in the index.
    Copied,
    /// Type changed (file/symlink/gitlink).
    TypeChanged,
    /// Unmerged (conflict stages present).
    Unmerged,
    /// Present in the worktree but not in the index.
    Untracked,
    /// Ignored by an ignore rule.
    Ignored,
}

impl StatusState {
    /// Single-character porcelain v1 / short-status code for this state.
    pub fn code(self) -> char {
        match self {
            StatusState::Unmodified => ' ',
            StatusState::Modified => 'M',
            StatusState::Added => 'A',
            StatusState::Deleted => 'D',
            StatusState::Renamed => 'R',
            StatusState::Copied => 'C',
            StatusState::TypeChanged => 'T',
            StatusState::Unmerged => 'U',
            StatusState::Untracked => '?',
            StatusState::Ignored => '!',
        }
    }
}

/// One status row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StatusEntry {
    /// Repository-relative path.
    pub path: Vec<u8>,
    /// Original path for renames/copies.
    pub orig_path: Option<Vec<u8>>,
    /// Index column state.
    pub index_state: StatusState,
    /// Worktree column state.
    pub worktree_state: StatusState,
    /// True when the path is a directory in the worktree (untracked directories).
    pub is_dir: bool,
}

impl StatusEntry {
    /// Two-character XY porcelain v1 status code.
    pub fn xy(&self) -> (char, char) {
        (self.index_state.code(), self.worktree_state.code())
    }

    /// True when this row represents an unmerged conflict pair (`DD`, `AU`, `UD`, `UA`, `DU`,
    /// `AA`, or `UU`).
    pub fn is_unmerged(&self) -> bool {
        matches!(
            (self.index_state, self.worktree_state),
            (StatusState::Deleted, StatusState::Deleted)
                | (StatusState::Added, StatusState::Unmerged)
                | (StatusState::Unmerged, StatusState::Deleted)
                | (StatusState::Unmerged, StatusState::Added)
                | (StatusState::Deleted, StatusState::Unmerged)
                | (StatusState::Added, StatusState::Added)
                | (StatusState::Unmerged, StatusState::Unmerged)
        )
    }
}

/// Status configuration.
#[derive(Clone, Debug, Default)]
pub struct StatusOptions {
    /// Include untracked files (`-u`): `None` = no, `Some(0)` = normal, `Some(1)` = all.
    pub untracked: Option<u8>,
    /// Include ignored files (`--ignored`).
    pub show_ignored: bool,
    /// Detect renames in the index (`--find-renames`).
    pub detect_renames: bool,
    /// Rename similarity threshold.
    pub rename_threshold: u8,
    /// Restrict to a pathspec.
    pub pathspec: Option<Pathspec>,
    /// Refresh the index stat cache when allowed (disabled by `--no-optional-locks`).
    pub may_write_index: bool,
    /// Compute ahead/behind counts against the upstream branch.
    pub show_branch: bool,
    /// Report submodule gitlinks as modified when their HEAD differs.
    pub submodule_summary: bool,
}

/// Full status report.
#[derive(Clone, Debug, Default)]
pub struct StatusReport {
    /// Rows in output order.
    pub entries: Vec<StatusEntry>,
    /// Current branch name (or `None` when detached).
    pub branch: Option<String>,
    /// Upstream branch name, when configured.
    pub upstream: Option<String>,
    /// Ahead/behind counts when requested.
    pub ahead_behind: Option<(usize, usize)>,
    /// HEAD commit when resolvable.
    pub head: Option<ObjectId>,
}

impl StatusReport {
    /// True when nothing is modified, staged, unmerged or untracked.
    pub fn is_clean(&self) -> bool {
        self.entries.is_empty()
    }

    /// Formats the `## ...` branch header line for `--porcelain -b` / `--short -b`.
    ///
    /// Matches upstream Git's `wt_shortstatus_print_tracking`:
    /// - Detached HEAD: `## HEAD (no branch)`
    /// - Unborn branch: `## No commits yet on <branch>`
    /// - Attached branch without upstream: `## <branch>`
    /// - Attached branch with upstream:
    ///   - equal: `## <branch>...<upstream>`
    ///   - gone (upstream ref missing): `## <branch>...<upstream> [gone]`
    ///   - ahead only: `## <branch>...<upstream> [ahead N]`
    ///   - behind only: `## <branch>...<upstream> [behind M]`
    ///   - diverged: `## <branch>...<upstream> [ahead N, behind M]`
    pub fn format_branch_header(&self) -> String {
        match &self.branch {
            None => "## HEAD (no branch)".to_string(),
            Some(branch) => {
                if self.head.is_none() {
                    return format!("## No commits yet on {}", branch);
                }
                match &self.upstream {
                    None => format!("## {}", branch),
                    Some(up) => match self.ahead_behind {
                        None => format!("## {}...{} [gone]", branch, up),
                        Some((0, 0)) => format!("## {}...{}", branch, up),
                        Some((ahead, 0)) => format!("## {}...{} [ahead {}]", branch, up, ahead),
                        Some((0, behind)) => format!("## {}...{} [behind {}]", branch, up, behind),
                        Some((ahead, behind)) => {
                            format!("## {}...{} [ahead {}, behind {}]", branch, up, ahead, behind)
                        }
                    },
                }
            }
        }
    }

    /// Formats the status report in upstream-compatible porcelain v1 / short format.
    ///
    /// - `show_branch`: prepend `## ...` branch header line.
    /// - `nul_terminated` (`-z`): NUL-terminate entries, omit C-quoting, and for renames/copies
    ///   emit `XY <new>\0<orig>\0` (matching `git status --porcelain -z`).
    /// - Otherwise (`-z` false): LF-terminate lines, C-quote special paths, and for
    ///   renames/copies emit `XY <orig> -> <new>\n` (matching `git status --porcelain`).
    pub fn format_porcelain(&self, show_branch: bool, nul_terminated: bool) -> Vec<u8> {
        let mut out = Vec::new();
        if show_branch {
            let header = self.format_branch_header();
            out.extend_from_slice(header.as_bytes());
            out.push(if nul_terminated { 0 } else { b'\n' });
        }

        for entry in &self.entries {
            let (x, y) = entry.xy();
            out.push(x as u8);
            out.push(y as u8);
            out.push(b' ');

            let display_path = |p: &[u8], is_dir: bool| -> Vec<u8> {
                let mut full = p.to_vec();
                if is_dir && !full.ends_with(b"/") {
                    full.push(b'/');
                }
                if nul_terminated {
                    full
                } else {
                    quote_porcelain_path(&full).into_bytes()
                }
            };

            if let Some(ref orig) = entry.orig_path {
                if nul_terminated {
                    // git status --porcelain -z: `XY new_path\0orig_path\0`
                    out.extend_from_slice(&display_path(&entry.path, entry.is_dir));
                    out.push(0);
                    out.extend_from_slice(&display_path(orig, false));
                    out.push(0);
                } else {
                    // git status --porcelain: `XY orig_path -> new_path\n`
                    out.extend_from_slice(&display_path(orig, false));
                    out.extend_from_slice(b" -> ");
                    out.extend_from_slice(&display_path(&entry.path, entry.is_dir));
                    out.push(b'\n');
                }
            } else {
                out.extend_from_slice(&display_path(&entry.path, entry.is_dir));
                out.push(if nul_terminated { 0 } else { b'\n' });
            }
        }
        out
    }

    /// Formats the status report as a UTF-8 string in standard LF-terminated porcelain v1 format.
    pub fn format_short(&self, show_branch: bool) -> String {
        String::from_utf8_lossy(&self.format_porcelain(show_branch, false)).into_owned()
    }
}

/// Computes the status of `repo`.
///
/// When the index stat cache matches the worktree this performs **zero** worktree file reads
/// and **zero** loose-object reads, and never writes `.git/index` unless
/// `options.may_write_index` is set and at least one stat cache entry actually changed.
pub fn status(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    ignore: &IgnoreStack,
    options: &StatusOptions,
) -> Result<StatusReport> {
    let work_tree = repo
        .work_tree()
        .ok_or_else(|| Error::Other("this operation must be run in a work tree".into()))?;

    let mut report = StatusReport::default();

    // -----------------------------------------------------------------------
    // 1. Resolve HEAD (attached, detached, or unborn) and optional branch/upstream info.
    // -----------------------------------------------------------------------
    let head_state = match refs.read_head() {
        Ok(h) => Some(h),
        Err(rgit_refs_config::Error::RefNotFound(_)) => None,
        Err(e) => return Err(Error::from(e)),
    };

    let head_tree_id: Option<ObjectId> = match &head_state {
        Some(Head::Attached { refname, id }) => {
            report.branch = Some(
                refname
                    .strip_prefix("refs/heads/")
                    .unwrap_or(refname)
                    .to_string(),
            );
            report.head = Some(*id);
            Some(commit_tree_id(odb, id)?)
        }
        Some(Head::Detached { id }) => {
            report.branch = None;
            report.head = Some(*id);
            Some(commit_tree_id(odb, id)?)
        }
        Some(Head::Unborn { refname }) => {
            report.branch = Some(
                refname
                    .strip_prefix("refs/heads/")
                    .unwrap_or(refname)
                    .to_string(),
            );
            report.head = None;
            None
        }
        None => None,
    };

    if options.show_branch {
        populate_branch_tracking(repo, odb, refs, &head_state, &mut report)?;
    }

    // -----------------------------------------------------------------------
    // 2. Collect unmerged conflict stage bitmasks and stage-0 entries.
    // -----------------------------------------------------------------------
    // Map path -> stage presence bitmask (bit 0 = stage 1, bit 1 = stage 2, bit 2 = stage 3).
    let mut unmerged_masks: BTreeMap<Vec<u8>, u8> = BTreeMap::new();
    for entry in index.entries() {
        let stage = entry.stage();
        if stage > 0 && stage <= 3 {
            if matches_pathspec(&options.pathspec, entry.path(), false) {
                let mask = unmerged_masks.entry(entry.path().to_vec()).or_insert(0);
                *mask |= 1u8 << (stage - 1);
            }
        }
    }

    // -----------------------------------------------------------------------
    // 3. HEAD tree vs Index comparison (O(N), with CacheTree O(1) subtree skip!).
    // -----------------------------------------------------------------------
    let mut staged_changes: BTreeMap<Vec<u8>, StagedChange> = BTreeMap::new();
    let mut head_vs_index_raw: Vec<DiffFile> = Vec::new();
    compare_head_to_index(
        odb,
        head_tree_id.as_ref(),
        index,
        &options.pathspec,
        &unmerged_masks,
        &mut head_vs_index_raw,
    )?;

    // Optional rename detection ONLY on staged Added / Deleted pairs (never touches clean blobs).
    if options.detect_renames && !head_vs_index_raw.is_empty() {
        let has_add = head_vs_index_raw
            .iter()
            .any(|f| f.status == DiffStatus::Added);
        let has_del = head_vs_index_raw
            .iter()
            .any(|f| f.status == DiffStatus::Deleted);
        if has_add && has_del {
            let threshold = if options.rename_threshold == 0 {
                50
            } else {
                options.rename_threshold.min(100)
            };
            let rename_opts = RenameOptions {
                rename_threshold: threshold,
                copy_threshold: threshold,
                find_copies_harder: false,
                max_candidates: 1000,
            };
            let mut diff_opts = DiffOptions::default();
            diff_opts.detect_renames = true;
            diff_opts.rename_threshold = threshold;
            detect_renames_with_odb(
                odb,
                &mut head_vs_index_raw,
                &[],
                &rename_opts,
                false,
                &diff_opts,
            )?;
        }
    }

    for df in head_vs_index_raw {
        match df.status {
            DiffStatus::Added => {
                if let Some(p) = df.new_path {
                    staged_changes.insert(
                        p,
                        StagedChange {
                            state: StatusState::Added,
                            orig_path: None,
                        },
                    );
                }
            }
            DiffStatus::Deleted => {
                if let Some(p) = df.old_path {
                    staged_changes.insert(
                        p,
                        StagedChange {
                            state: StatusState::Deleted,
                            orig_path: None,
                        },
                    );
                }
            }
            DiffStatus::Modified => {
                if let Some(p) = df.new_path.or(df.old_path) {
                    staged_changes.insert(
                        p,
                        StagedChange {
                            state: StatusState::Modified,
                            orig_path: None,
                        },
                    );
                }
            }
            DiffStatus::TypeChanged => {
                if let Some(p) = df.new_path.or(df.old_path) {
                    staged_changes.insert(
                        p,
                        StagedChange {
                            state: StatusState::TypeChanged,
                            orig_path: None,
                        },
                    );
                }
            }
            DiffStatus::Renamed => {
                if let Some(p) = df.new_path {
                    staged_changes.insert(
                        p,
                        StagedChange {
                            state: StatusState::Renamed,
                            orig_path: df.old_path,
                        },
                    );
                }
            }
            DiffStatus::Copied => {
                if let Some(p) = df.new_path {
                    staged_changes.insert(
                        p,
                        StagedChange {
                            state: StatusState::Copied,
                            orig_path: df.old_path,
                        },
                    );
                }
            }
            DiffStatus::Unmerged => {}
        }
    }

    // -----------------------------------------------------------------------
    // 4. Index vs Worktree comparison (single O(N) pass, 0 worktree reads on stat-clean).
    // -----------------------------------------------------------------------
    let idx_mtime_secs = index.mtime_secs();
    let idx_mtime_nsecs = index.mtime_nsecs();
    let mut stat_cache_dirty = false;
    let mut worktree_changes: BTreeMap<Vec<u8>, StatusState> = BTreeMap::new();

    for entry in index.entries_mut().iter_mut() {
        if entry.stage() != 0 {
            continue;
        }
        if !matches_pathspec(&options.pathspec, entry.path(), false) {
            continue;
        }
        if unmerged_masks.contains_key(entry.path()) {
            continue;
        }

        let (wt_change, updated) = Index::check_entry_worktree(
            entry,
            work_tree,
            idx_mtime_secs,
            idx_mtime_nsecs,
            options.may_write_index,
            options.submodule_summary,
        )?;
        if updated {
            stat_cache_dirty = true;
        }

        match wt_change {
            WorktreeEntryChange::Clean => {}
            WorktreeEntryChange::Modified => {
                worktree_changes.insert(entry.path().to_vec(), StatusState::Modified);
            }
            WorktreeEntryChange::Deleted => {
                worktree_changes.insert(entry.path().to_vec(), StatusState::Deleted);
            }
            WorktreeEntryChange::TypeChanged => {
                worktree_changes.insert(entry.path().to_vec(), StatusState::TypeChanged);
            }
            WorktreeEntryChange::IntentToAddPresent => {
                worktree_changes.insert(entry.path().to_vec(), StatusState::Added);
            }
        }
    }

    // Write back updated stat cache ONLY if permitted AND at least one stat entry changed.
    if options.may_write_index && stat_cache_dirty {
        let idx_path = repo.index_path();
        if idx_path.exists() {
            // Silently ignore lock contention during optional index refresh (matches Git's
            // opportunistic refresh in `wt-status`), while surfacing real I/O failures only
            // if needed — wait: if lock exists, Git skips optional refresh.
            let _ = index.write_and_update_mtime(&idx_path, &IndexWriteOptions::default());
        }
    }

    // -----------------------------------------------------------------------
    // 5. Merge unmerged, staged, and worktree rows in sorted path order.
    // -----------------------------------------------------------------------
    let mut tracked_rows: BTreeMap<Vec<u8>, StatusEntry> = BTreeMap::new();

    for (path, mask) in &unmerged_masks {
        let (x, y) = classify_unmerged_xy(*mask);
        tracked_rows.insert(
            path.clone(),
            StatusEntry {
                path: path.clone(),
                orig_path: None,
                index_state: x,
                worktree_state: y,
                is_dir: false,
            },
        );
    }

    for (path, staged) in staged_changes {
        if tracked_rows.contains_key(&path) {
            continue;
        }
        let wt_state = worktree_changes
            .remove(&path)
            .unwrap_or(StatusState::Unmodified);
        tracked_rows.insert(
            path.clone(),
            StatusEntry {
                path,
                orig_path: staged.orig_path,
                index_state: staged.state,
                worktree_state: wt_state,
                is_dir: false,
            },
        );
    }

    for (path, wt_state) in worktree_changes {
        if tracked_rows.contains_key(&path) {
            continue;
        }
        tracked_rows.insert(
            path.clone(),
            StatusEntry {
                path,
                orig_path: None,
                index_state: StatusState::Unmodified,
                worktree_state: wt_state,
                is_dir: false,
            },
        );
    }

    report.entries.extend(tracked_rows.into_values());

    // -----------------------------------------------------------------------
    // 6. Untracked and ignored working-tree walk (single pass, O(N)).
    // -----------------------------------------------------------------------
    // Note: matching Git's `git status -uno --ignored` (when untracked == None, neither
    // untracked nor ignored entries are collected; when untracked == Some(0) = normal or
    // Some(1) = all, untracked and optionally ignored entries are collected).
    if let Some(untracked_mode) = options.untracked {
        let show_all = untracked_mode >= 1;
        let tracked_index = TrackedPathIndex::from_index(index);
        let mut lazy_ignore = LazyIgnoreStack::new(ignore.clone());
        let mut untracked_rows: Vec<StatusEntry> = Vec::new();
        let mut ignored_rows: Vec<StatusEntry> = Vec::new();

        walk_worktree_untracked(
            work_tree,
            work_tree,
            b"",
            &tracked_index,
            &mut lazy_ignore,
            &options.pathspec,
            show_all,
            options.show_ignored,
            false,
            &mut untracked_rows,
            &mut ignored_rows,
        )?;

        untracked_rows.sort_by(|a, b| a.path.cmp(&b.path));
        ignored_rows.sort_by(|a, b| a.path.cmp(&b.path));

        // Porcelain v1 order: tracked/unmerged changes first (sorted by path), then untracked
        // (`??`, sorted by path), then ignored (`!!`, sorted by path).
        report.entries.extend(untracked_rows);
        report.entries.extend(ignored_rows);
    }

    Ok(report)
}

// ---------------------------------------------------------------------------
// Unmerged XY classification
// ---------------------------------------------------------------------------

/// Maps conflict stage presence bitmask (`bit0 = stage1`, `bit1 = stage2`, `bit2 = stage3`)
/// to upstream Git's exact porcelain XY pair (`wt-status.c` `unmerged_mask` / `wt_status_unmerged_status_string`):
/// - stage 1 only (`0b001`): `DD` (both deleted)
/// - stage 2 only (`0b010`): `AU` (added by us)
/// - stages 1+2 (`0b011`):   `UD` (deleted by them)
/// - stage 3 only (`0b100`): `UA` (added by them)
/// - stages 1+3 (`0b101`):   `DU` (deleted by us)
/// - stages 2+3 (`0b110`):   `AA` (both added)
/// - stages 1+2+3 (`0b111`): `UU` (both modified)
fn classify_unmerged_xy(mask: u8) -> (StatusState, StatusState) {
    match mask & 0b111 {
        0b001 => (StatusState::Deleted, StatusState::Deleted),
        0b010 => (StatusState::Added, StatusState::Unmerged),
        0b011 => (StatusState::Unmerged, StatusState::Deleted),
        0b100 => (StatusState::Unmerged, StatusState::Added),
        0b101 => (StatusState::Deleted, StatusState::Unmerged),
        0b110 => (StatusState::Added, StatusState::Added),
        _ => (StatusState::Unmerged, StatusState::Unmerged),
    }
}

// ---------------------------------------------------------------------------
// HEAD tree vs Index O(N) comparison with CacheTree O(1) subtree skip
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct StagedChange {
    state: StatusState,
    orig_path: Option<Vec<u8>>,
}

/// Resolves a commit OID to its root tree OID.
fn commit_tree_id(odb: &Odb, commit_id: &ObjectId) -> Result<ObjectId> {
    let obj = odb
        .read(commit_id)?
        .ok_or_else(|| Error::Other(format!("HEAD commit object not found: {}", commit_id)))?;
    match obj.kind() {
        ObjectKind::Commit => {
            let commit = Commit::parse(obj.data())?;
            Ok(*commit.tree())
        }
        ObjectKind::Tree => Ok(*commit_id),
        other => Err(Error::Other(format!(
            "HEAD object {} is {:?}, expected commit",
            commit_id, other
        ))),
    }
}

fn read_tree(odb: &Odb, id: &ObjectId) -> Result<Tree> {
    let obj = odb
        .read(id)?
        .ok_or_else(|| Error::Other(format!("tree object not found: {}", id)))?;
    if obj.kind() != ObjectKind::Tree {
        return Err(Error::Other(format!(
            "expected tree object {}, got {:?}",
            id,
            obj.kind()
        )));
    }
    Ok(Tree::parse(obj.data())?)
}

/// Compares `head_tree_id` against stage-0 non-intent-to-add entries in `index` in O(N),
/// skipping entire subtrees in O(1) whenever `CacheTree` holds a valid tree OID matching
/// `HEAD`'s subtree OID (and no unmerged entries live under that subtree).
fn compare_head_to_index(
    odb: &Odb,
    head_tree_id: Option<&ObjectId>,
    index: &Index,
    pathspec: &Option<Pathspec>,
    unmerged_masks: &BTreeMap<Vec<u8>, u8>,
    out: &mut Vec<DiffFile>,
) -> Result<()> {
    // Filter stage-0 non-intent-to-add index entries once (already in canonical path order).
    // Note: intent-to-add entries are NOT considered staged additions vs HEAD in Git (` A path`,
    // not `A  path`), so they are excluded from the HEAD-vs-index comparison.
    let stage0: Vec<&IndexEntry> = index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0 && !e.flags().intent_to_add())
        .collect();

    let has_any_unmerged = !unmerged_masks.is_empty();
    let has_any_ita = index
        .entries()
        .iter()
        .any(|e| e.stage() == 0 && e.flags().intent_to_add());

    // Fast path: empty HEAD (unborn branch) -> every stage-0 non-ITA entry is Added.
    let Some(root_tree_id) = head_tree_id else {
        for e in stage0 {
            if !unmerged_masks.contains_key(e.path())
                && matches_pathspec(pathspec, e.path(), false)
            {
                out.push(make_added_diff(e.path().to_vec(), e.mode(), *e.id()));
            }
        }
        return Ok(());
    };

    // Root CacheTree O(1) short-circuit: if there are no unmerged or intent-to-add entries
    // and the root CacheTree is valid with `entry_count == stage0.len()` and OID == HEAD tree,
    // then HEAD and the index are 100% identical — zero tree objects need to be read from ODB!
    let cache_root = if !has_any_unmerged && !has_any_ita {
        index.cache_tree().and_then(|ct| ct.root())
    } else {
        None
    };

    compare_tree_to_index_slice(
        odb,
        root_tree_id,
        b"",
        &stage0,
        cache_root,
        pathspec,
        unmerged_masks,
        out,
    )
}

/// Recursive O(N) sorted merge between one `HEAD` tree object and the contiguous slice
/// `idx_slice` of stage-0 index entries sharing `prefix` (empty for root, `"dir/"` for subdirs).
///
/// Key ordering subtlety:
/// - `Tree::entries()` is sorted by Git's directory-trailing-`/` order (`compare_tree_names`),
///   whereas `Index::entries()` is sorted by raw byte order of full paths (`"a-b"` < `"a/c"`
///   in raw bytes, whereas in Git tree order directory `"a"` compares as `"a/"`, and `'/'` (47)
///   > `'-'` (45), so `"a-b"` < `"a/"` too; EXCEPT `'/'` (47) < `'.'` (46)? Wait: `'.'` is 46,
///   `'/'` is 47, `'0'` is 48! So `"a.txt"` ('.'=46) < `"a/b"` ('/'=47) in BOTH orders, while
///   `"a0"` ('0'=48) > `"a/b"` ('/'=47) in BOTH orders because `'/'` is literally in the path!
/// - Wait: what about `"a"` (file) vs `"a/b"` (dir)? `"a"` < `"a/b"` in raw bytes AND `"a"` <
///   `"a/"` in tree order! What about `"a"` (dir, sort key `"a/"`) vs `"a-b"` (file)?
///   `'-'` (45) < `'/'` (47), so in BOTH raw full-path bytes (`"a-b"` vs `"a/x"`) AND tree
///   order (`"a-b"` vs `"a/"`), `"a-b"` comes BEFORE `"a"`!
/// - Therefore, grouping `idx_slice` into top-level components under `prefix` (each either a
///   direct file `name` or a contiguous directory run `name/...`) yields components in EXACT
///   Git `compare_tree_names` order! Let's verify:
///   Suppose dir `a` has child `a/x` and file `a.txt` and file `a0`.
///   Raw byte order of index paths: `"a-b"`, `"a.txt"`, `"a/x"`, `"a0"`.
///   Tree sort key order: `"a-b"`, `"a.txt"`, `"a/"`, `"a0"`. IDENTICAL!
///   What if a file `a` AND a file `a/x` both existed? Impossible in a valid stage-0 index
///   (D/F collision), and even if both somehow appeared we handle both cleanly.
#[allow(clippy::too_many_arguments)]
fn compare_tree_to_index_slice(
    odb: &Odb,
    tree_id: &ObjectId,
    prefix: &[u8],
    idx_slice: &[&IndexEntry],
    cache_node: Option<&CacheTreeEntry>,
    pathspec: &Option<Pathspec>,
    unmerged_masks: &BTreeMap<Vec<u8>, u8>,
    out: &mut Vec<DiffFile>,
) -> Result<()> {
    // O(1) CacheTree subtree skip!
    if let Some(cn) = cache_node {
        if cn.is_valid()
            && cn.entry_count() as usize == idx_slice.len()
            && cn.id() == Some(tree_id)
        {
            return Ok(());
        }
    }

    // Pathspec prefix pruning: if this directory cannot match any positive pathspec item,
    // skip inflating the tree object and scanning `idx_slice` altogether.
    if !prefix.is_empty() {
        let dir_no_slash = &prefix[..prefix.len() - 1];
        if !matches_pathspec_prefix(pathspec, dir_no_slash) {
            return Ok(());
        }
    }

    let tree = read_tree(odb, tree_id)?;
    let tree_entries = tree.entries();

    // Build top-level component spans over `idx_slice` in a single linear O(k) scan.
    enum IdxSpan<'a> {
        File {
            name: &'a [u8],
            entry: &'a IndexEntry,
        },
        Dir {
            name: &'a [u8],
            slice: &'a [&'a IndexEntry],
        },
    }

    impl<'a> IdxSpan<'a> {
        fn name(&self) -> &'a [u8] {
            match self {
                IdxSpan::File { name, .. } | IdxSpan::Dir { name, .. } => name,
            }
        }
        fn is_dir(&self) -> bool {
            matches!(self, IdxSpan::Dir { .. })
        }
    }

    let mut spans: Vec<IdxSpan<'_>> = Vec::new();
    let mut i = 0;
    while i < idx_slice.len() {
        let full = idx_slice[i].path();
        let rel = &full[prefix.len()..];
        if let Some(slash) = rel.iter().position(|&b| b == b'/') {
            let dir_name = &rel[..slash];
            let sub_prefix_len = prefix.len() + slash + 1;
            let sub_prefix = &full[..sub_prefix_len];
            let start = i;
            i += 1;
            while i < idx_slice.len() && idx_slice[i].path().starts_with(sub_prefix) {
                i += 1;
            }
            spans.push(IdxSpan::Dir {
                name: dir_name,
                slice: &idx_slice[start..i],
            });
        } else {
            spans.push(IdxSpan::File {
                name: rel,
                entry: idx_slice[i],
            });
            i += 1;
        }
    }

    // Ensure spans are sorted in exact `compare_tree_names` order (almost always already sorted;
    // linear check takes O(m)).
    let spans_sorted = spans
        .windows(2)
        .all(|w| compare_tree_names(w[0].name(), w[0].is_dir(), w[1].name(), w[1].is_dir()).is_le());
    if !spans_sorted {
        spans.sort_by(|a, b| compare_tree_names(a.name(), a.is_dir(), b.name(), b.is_dir()));
    }

    // Parallel sorted merge walk over `tree_entries` and `spans`.
    let mut ti = 0usize;
    let mut si = 0usize;

    while ti < tree_entries.len() || si < spans.len() {
        let ord = match (tree_entries.get(ti), spans.get(si)) {
            (Some(te), Some(sp)) => {
                let te_is_dir = te.mode() == FileMode::Tree;
                compare_tree_names(te.name(), te_is_dir, sp.name(), sp.is_dir())
            }
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => break,
        };

        match ord {
            Ordering::Less => {
                // Present in HEAD tree, absent in index -> Deleted (file or entire subtree).
                let te = &tree_entries[ti];
                ti += 1;
                let mut full_path = Vec::with_capacity(prefix.len() + te.name().len() + 1);
                full_path.extend_from_slice(prefix);
                full_path.extend_from_slice(te.name());
                if te.mode() == FileMode::Tree {
                    if matches_pathspec_prefix(pathspec, &full_path) {
                        full_path.push(b'/');
                        emit_deleted_tree(odb, te.id(), &full_path, pathspec, unmerged_masks, out)?;
                    }
                } else if !unmerged_masks.contains_key(&full_path)
                    && matches_pathspec(pathspec, &full_path, false)
                {
                    out.push(make_deleted_diff(full_path, te.mode().to_octal(), *te.id()));
                }
            }
            Ordering::Greater => {
                // Absent in HEAD tree, present in index -> Added (file or entire subdir slice).
                let sp = &spans[si];
                si += 1;
                match sp {
                    IdxSpan::File { entry, .. } => {
                        if !unmerged_masks.contains_key(entry.path())
                            && matches_pathspec(pathspec, entry.path(), false)
                        {
                            out.push(make_added_diff(
                                entry.path().to_vec(),
                                entry.mode(),
                                *entry.id(),
                            ));
                        }
                    }
                    IdxSpan::Dir { slice, .. } => {
                        for entry in *slice {
                            if !unmerged_masks.contains_key(entry.path())
                                && matches_pathspec(pathspec, entry.path(), false)
                            {
                                out.push(make_added_diff(
                                    entry.path().to_vec(),
                                    entry.mode(),
                                    *entry.id(),
                                ));
                            }
                        }
                    }
                }
            }
            Ordering::Equal => {
                // Same name and same dir-ness in both HEAD tree and index!
                let te = &tree_entries[ti];
                let sp = &spans[si];
                ti += 1;
                si += 1;

                match (te.mode() == FileMode::Tree, sp) {
                    (true, IdxSpan::Dir { name, slice }) => {
                        let mut sub_prefix = Vec::with_capacity(prefix.len() + name.len() + 1);
                        sub_prefix.extend_from_slice(prefix);
                        sub_prefix.extend_from_slice(name);
                        sub_prefix.push(b'/');
                        let child_cache = cache_node.and_then(|cn| cn.child(name));
                        compare_tree_to_index_slice(
                            odb,
                            te.id(),
                            &sub_prefix,
                            slice,
                            child_cache,
                            pathspec,
                            unmerged_masks,
                            out,
                        )?;
                    }
                    (false, IdxSpan::File { entry, .. }) => {
                        let old_mode = te.mode().to_octal();
                        let new_mode = entry.mode();
                        let old_id = *te.id();
                        let new_id = *entry.id();
                        if old_mode != new_mode || old_id != new_id {
                            if !unmerged_masks.contains_key(entry.path())
                                && matches_pathspec(pathspec, entry.path(), false)
                            {
                                let status = if (old_mode & 0o170000) != (new_mode & 0o170000) {
                                    DiffStatus::TypeChanged
                                } else {
                                    DiffStatus::Modified
                                };
                                out.push(DiffFile {
                                    old_path: Some(entry.path().to_vec()),
                                    new_path: Some(entry.path().to_vec()),
                                    old_mode: Some(old_mode),
                                    new_mode: Some(new_mode),
                                    old_id: Some(old_id),
                                    new_id: Some(new_id),
                                    status,
                                    similarity: None,
                                    hunks: Vec::new(),
                                    binary: false,
                                });
                            }
                        }
                    }
                    // Impossible because `compare_tree_names` only returns Equal when `is_dir` matches.
                    _ => unreachable!("compare_tree_names equal requires identical dir-ness"),
                }
            }
        }
    }

    Ok(())
}

/// Emits `Deleted` diffs for every leaf entry inside a tree absent from the index.
fn emit_deleted_tree(
    odb: &Odb,
    tree_id: &ObjectId,
    prefix: &[u8],
    pathspec: &Option<Pathspec>,
    unmerged_masks: &BTreeMap<Vec<u8>, u8>,
    out: &mut Vec<DiffFile>,
) -> Result<()> {
    let tree = read_tree(odb, tree_id)?;
    for te in tree.entries() {
        let mut full_path = Vec::with_capacity(prefix.len() + te.name().len() + 1);
        full_path.extend_from_slice(prefix);
        full_path.extend_from_slice(te.name());
        if te.mode() == FileMode::Tree {
            if matches_pathspec_prefix(pathspec, &full_path) {
                full_path.push(b'/');
                emit_deleted_tree(odb, te.id(), &full_path, pathspec, unmerged_masks, out)?;
            }
        } else if !unmerged_masks.contains_key(&full_path)
            && matches_pathspec(pathspec, &full_path, false)
        {
            out.push(make_deleted_diff(full_path, te.mode().to_octal(), *te.id()));
        }
    }
    Ok(())
}

fn make_added_diff(path: Vec<u8>, mode: u32, id: ObjectId) -> DiffFile {
    DiffFile {
        old_path: None,
        new_path: Some(path),
        old_mode: None,
        new_mode: Some(mode),
        old_id: None,
        new_id: Some(id),
        status: DiffStatus::Added,
        similarity: None,
        hunks: Vec::new(),
        binary: false,
    }
}

fn make_deleted_diff(path: Vec<u8>, mode: u32, id: ObjectId) -> DiffFile {
    DiffFile {
        old_path: Some(path),
        new_path: None,
        old_mode: Some(mode),
        new_mode: None,
        old_id: Some(id),
        new_id: None,
        status: DiffStatus::Deleted,
        similarity: None,
        hunks: Vec::new(),
        binary: false,
    }
}

// ---------------------------------------------------------------------------
// Untracked / Ignored directory traversal (single-pass O(N) with scoped IgnoreStack)
// ---------------------------------------------------------------------------

/// O(1) lookup index of tracked file paths, tracked gitlink paths, and tracked ancestor directories.
struct TrackedPathIndex {
    files: HashSet<Vec<u8>>,
    gitlinks: HashSet<Vec<u8>>,
    dirs: HashSet<Vec<u8>>,
}

impl TrackedPathIndex {
    fn from_index(index: &Index) -> Self {
        let mut files = HashSet::with_capacity(index.entries().len());
        let mut gitlinks = HashSet::new();
        let mut dirs = HashSet::new();

        for entry in index.entries() {
            let p = entry.path();
            if entry.is_gitlink() {
                gitlinks.insert(p.to_vec());
            }
            if files.insert(p.to_vec()) {
                // Insert every ancestor directory prefix of `p`.
                let mut pos = 0;
                while let Some(rel) = p[pos..].iter().position(|&b| b == b'/') {
                    let slash = pos + rel;
                    let anc = &p[..slash];
                    if !dirs.contains(anc) {
                        dirs.insert(anc.to_vec());
                    }
                    pos = slash + 1;
                }
            }
        }

        TrackedPathIndex {
            files,
            gitlinks,
            dirs,
        }
    }

    #[inline]
    fn contains_file(&self, rel_path: &[u8]) -> bool {
        self.files.contains(rel_path)
    }

    #[inline]
    fn is_gitlink(&self, rel_path: &[u8]) -> bool {
        self.gitlinks.contains(rel_path)
    }

    #[inline]
    fn contains_dir(&self, rel_dir: &[u8]) -> bool {
        self.dirs.contains(rel_dir)
    }
}

/// Lazily-loaded per-directory `.gitignore` stack (modeled after upstream Git's `dir.c`
/// `prep_exclude`).
///
/// While walking tracked directories, `.gitignore` paths discovered in `read_dir` are recorded
/// on `frames` WITHOUT calling `fs::read` (or extra `stat` calls when absent). Only when an
/// untracked file or untracked directory actually needs to be tested against `IgnoreStack`
/// are the pending ancestor `.gitignore` layers materialized in top-down order. This guarantees
/// **0** worktree `.gitignore` reads on a clean repository with 0 untracked files.
struct LazyIgnoreFrame {
    rel_dir: Vec<u8>,
    gi_path: std::path::PathBuf,
    /// Number of loaded layers pushed onto `stack` by this frame (0 if pending or unreadable,
    /// 1 if materialized).
    loaded: bool,
    /// True once loading was attempted (prevents retrying unreadable files).
    attempted: bool,
}

struct LazyIgnoreStack {
    stack: IgnoreStack,
    frames: Vec<LazyIgnoreFrame>,
}

impl LazyIgnoreStack {
    fn new(stack: IgnoreStack) -> Self {
        LazyIgnoreStack {
            stack,
            frames: Vec::new(),
        }
    }

    fn push_pending(&mut self, rel_dir: &[u8], gi_path: std::path::PathBuf) {
        self.frames.push(LazyIgnoreFrame {
            rel_dir: rel_dir.to_vec(),
            gi_path,
            loaded: false,
            attempted: false,
        });
    }

    fn pop(&mut self) {
        if let Some(frame) = self.frames.pop() {
            if frame.loaded {
                self.stack.pop_layer();
            }
        }
    }

    fn materialize(&mut self) {
        for frame in &mut self.frames {
            if !frame.attempted {
                frame.attempted = true;
                let base_rel = Path::new(std::str::from_utf8(&frame.rel_dir).unwrap_or(""));
                if self.stack.add_file(base_rel, &frame.gi_path).is_ok() {
                    frame.loaded = true;
                }
            }
        }
    }

    fn check(&mut self, rel_path: &[u8], is_dir: bool) -> MatchResult {
        self.materialize();
        self.stack.check(rel_path, is_dir)
    }
}

/// Classification of what a directory traversal discovered underneath an untracked directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DirWalkSummary {
    has_untracked: bool,
    has_ignored: bool,
}

/// Recursively walks `dir_fs` (whose repo-relative path without trailing slash is `rel_dir`)
/// in a single pass, lazily deferring per-directory `.gitignore` reads onto `lazy_ignore`.
///
/// Key semantics (matching upstream Git's `dir.c` `read_directory`):
/// - Always skips `.git` entries.
/// - Detects nested Git repositories (valid `.git` directory with `HEAD` + `objects` + `refs`,
///   or `.git` file with `gitdir:` pointing to a valid gitdir): never recurses inside a nested
///   repository; reports it as an untracked (or ignored) dir entry with `is_dir = true` (unless
///   tracked as a `160000` gitlink in the index).
/// - In `-u normal` (`show_all == false`): collapses completely-untracked non-empty directories
///   into a single `StatusEntry { path: dir, is_dir: true, Untracked }` row (and skips empty
///   untracked directories). Similarly collapses directories containing only ignored files (or
///   an explicitly ignored directory) into a single `Ignored` `is_dir = true` row when
///   `show_ignored == true`.
/// - In `-u all` (`show_all == true`): expands untracked directories down to individual files
///   (still collapsing nested Git repos as `repo/`, and when `show_ignored` is true expanding
///   ignored directories to individual files as well).
/// - Prunes directories early via `Pathspec::matches_prefix` and forwards `pathspec` into
///   untracked-directory probes so exclude pathspecs (`:!...` / `:(exclude)`) are respected.
#[allow(clippy::too_many_arguments)]
fn walk_worktree_untracked(
    work_tree: &Path,
    dir_fs: &Path,
    rel_dir: &[u8],
    tracked: &TrackedPathIndex,
    lazy_ignore: &mut LazyIgnoreStack,
    pathspec: &Option<Pathspec>,
    show_all: bool,
    show_ignored: bool,
    parent_ignored: bool,
    untracked_out: &mut Vec<StatusEntry>,
    ignored_out: &mut Vec<StatusEntry>,
) -> Result<DirWalkSummary> {
    let mut summary = DirWalkSummary {
        has_untracked: false,
        has_ignored: false,
    };

    let read_dir = match fs::read_dir(dir_fs) {
        Ok(rd) => rd,
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied
            ) =>
        {
            return Ok(summary);
        }
        Err(e) => {
            return Err(Error::Io(e));
        }
    };

    // Collect and sort directory entries deterministically by raw name bytes, noting whether
    // a `.gitignore` file/symlink is present without opening or stat-ing it eagerly.
    let mut dir_entries: Vec<(Vec<u8>, std::path::PathBuf, fs::FileType)> = Vec::new();
    let mut pending_gitignore: Option<std::path::PathBuf> = None;
    for entry_res in read_dir {
        let entry = match entry_res {
            Ok(e) => e,
            Err(_) => continue,
        };
        let name_os = entry.file_name();
        let name_bytes = os_str_to_bytes(&name_os);
        if name_bytes == b".git" || name_bytes == b"." || name_bytes == b".." {
            continue;
        }
        let ft = match entry.file_type() {
            Ok(ft) => ft,
            Err(_) => continue,
        };
        let path = entry.path();
        if !parent_ignored
            && name_bytes == b".gitignore"
            && (ft.is_file() || (ft.is_symlink() && path.is_file()))
        {
            pending_gitignore = Some(path.clone());
        }
        dir_entries.push((name_bytes, path, ft));
    }
    dir_entries.sort_by(|a, b| a.0.cmp(&b.0));

    let pushed_gitignore = if let Some(gi_path) = pending_gitignore {
        lazy_ignore.push_pending(rel_dir, gi_path);
        true
    } else {
        false
    };

    let walk_res = (|| -> Result<DirWalkSummary> {
        for (name_bytes, child_fs, ft) in dir_entries {
            let mut child_rel = Vec::with_capacity(rel_dir.len() + 1 + name_bytes.len());
            if !rel_dir.is_empty() {
                child_rel.extend_from_slice(rel_dir);
                child_rel.push(b'/');
            }
            child_rel.extend_from_slice(&name_bytes);

            if ft.is_dir() {
                // Passive 160000 gitlink directory: never report as untracked and never descend.
                if tracked.is_gitlink(&child_rel) {
                    continue;
                }
                // If tracked as a regular file/symlink that was replaced by a directory on disk:
                // in `-u normal` Git reports only ` D <file>`; in `-u all` Git recurses into it.
                if tracked.contains_file(&child_rel) && !show_all {
                    continue;
                }

                if !matches_pathspec_prefix(pathspec, &child_rel) {
                    continue;
                }

                let is_tracked_dir = tracked.contains_dir(&child_rel);

                // For directories that contain tracked files, we ALWAYS descend into them without
                // checking `.gitignore` up front (zero `.gitignore` reads on clean repositories!).
                // If an untracked file is later encountered inside this tracked directory,
                // `lazy_ignore.check` will materialize ancestor `.gitignore` files on demand and
                // we also check whether an ancestor directory itself was ignored (note: in Git,
                // when `sub/` is ignored AND contains a tracked file, `sub/untracked.txt` is
                // still ignored because `sub/` is ignored!).
                if is_tracked_dir {
                    let sub = walk_worktree_untracked(
                        work_tree,
                        &child_fs,
                        &child_rel,
                        tracked,
                        lazy_ignore,
                        pathspec,
                        show_all,
                        show_ignored,
                        parent_ignored,
                        untracked_out,
                        ignored_out,
                    )?;
                    summary.has_untracked |= sub.has_untracked;
                    summary.has_ignored |= sub.has_ignored;
                    continue;
                }

                // Untracked directory (contains no tracked files in index):
                // Only now do we check whether it is ignored or a nested Git repository.
                let is_nested_repo = is_nested_git_dir(&child_fs);
                let is_dir_ignored = parent_ignored
                    || check_path_or_ancestors_ignored(lazy_ignore, &child_rel, true);

                // Nested Git repository (e.g., an untracked sub-repo containing a valid `.git`):
                // never descend into it; report it directly as an untracked (or ignored) directory.
                if is_nested_repo {
                    if is_dir_ignored {
                        summary.has_ignored = true;
                        if show_ignored && matches_pathspec(pathspec, &child_rel, true) {
                            ignored_out.push(StatusEntry {
                                path: child_rel,
                                orig_path: None,
                                index_state: StatusState::Ignored,
                                worktree_state: StatusState::Ignored,
                                is_dir: true,
                            });
                        }
                    } else {
                        summary.has_untracked = true;
                        if matches_pathspec(pathspec, &child_rel, true) {
                            untracked_out.push(StatusEntry {
                                path: child_rel,
                                orig_path: None,
                                index_state: StatusState::Untracked,
                                worktree_state: StatusState::Untracked,
                                is_dir: true,
                            });
                        }
                    }
                    continue;
                }

                // Explicitly ignored directory with NO tracked files inside:
                if is_dir_ignored {
                    if !show_ignored {
                        // Nothing to emit; prune entire ignored subtree without descending!
                        summary.has_ignored = true;
                        continue;
                    }
                    if !show_all {
                        // `-u normal --ignored`: collapse non-empty ignored directory to `!! dir/`
                        // when at least one non-`.git` entry inside matches `pathspec`
                        // (completely empty or pathspec-excluded ignored dirs are omitted).
                        if dir_has_any_matching_entry(&child_fs, &child_rel, pathspec) {
                            summary.has_ignored = true;
                            ignored_out.push(StatusEntry {
                                path: child_rel,
                                orig_path: None,
                                index_state: StatusState::Ignored,
                                worktree_state: StatusState::Ignored,
                                is_dir: true,
                            });
                        }
                        continue;
                    }
                    // `-u all --ignored`: descend with `parent_ignored = true` to list all ignored files.
                    let sub = walk_worktree_untracked(
                        work_tree,
                        &child_fs,
                        &child_rel,
                        tracked,
                        lazy_ignore,
                        pathspec,
                        show_all,
                        show_ignored,
                        true,
                        untracked_out,
                        ignored_out,
                    )?;
                    summary.has_ignored |= sub.has_ignored;
                    continue;
                }

                // `-u all`: expand untracked directory directly to individual files.
                if show_all {
                    let sub = walk_worktree_untracked(
                        work_tree,
                        &child_fs,
                        &child_rel,
                        tracked,
                        lazy_ignore,
                        pathspec,
                        show_all,
                        show_ignored,
                        false,
                        untracked_out,
                        ignored_out,
                    )?;
                    summary.has_untracked |= sub.has_untracked;
                    summary.has_ignored |= sub.has_ignored;
                    continue;
                }

                // Untracked, non-ignored directory under `-u normal` (`show_all == false`):
                // Determine whether it contains any untracked files (and/or ignored files) matching
                // `pathspec`. Forwarding `pathspec` ensures exclude pathspecs (`:!...`) are
                // respected inside collapsed directories instead of falsely emitting `?? dir/`.
                let dir_fully_matches_pathspec = matches_pathspec(pathspec, &child_rel, true);
                if dir_fully_matches_pathspec {
                    let mut sub_untracked = Vec::new();
                    let mut sub_ignored = Vec::new();
                    let sub = walk_worktree_untracked(
                        work_tree,
                        &child_fs,
                        &child_rel,
                        tracked,
                        lazy_ignore,
                        pathspec,
                        false,
                        show_ignored,
                        false,
                        &mut sub_untracked,
                        &mut sub_ignored,
                    )?;
                    if sub.has_untracked {
                        summary.has_untracked = true;
                        untracked_out.push(StatusEntry {
                            path: child_rel,
                            orig_path: None,
                            index_state: StatusState::Untracked,
                            worktree_state: StatusState::Untracked,
                            is_dir: true,
                        });
                        // Under `-u normal --ignored`, Git still reports ignored files/subdirs inside
                        // an untracked directory (e.g. `?? sub/` + `!! sub/i.log`).
                        if show_ignored && !sub_ignored.is_empty() {
                            summary.has_ignored = true;
                            ignored_out.extend(sub_ignored);
                        }
                    } else if sub.has_ignored {
                        summary.has_ignored = true;
                        if show_ignored {
                            ignored_out.push(StatusEntry {
                                path: child_rel,
                                orig_path: None,
                                index_state: StatusState::Ignored,
                                worktree_state: StatusState::Ignored,
                                is_dir: true,
                            });
                        }
                    }
                    // Empty (or fully pathspec-excluded) untracked directory: emits nothing.
                } else {
                    // Pathspec targets paths deeper inside `child_rel`: descend with pathspec.
                    let sub = walk_worktree_untracked(
                        work_tree,
                        &child_fs,
                        &child_rel,
                        tracked,
                        lazy_ignore,
                        pathspec,
                        show_all,
                        show_ignored,
                        false,
                        untracked_out,
                        ignored_out,
                    )?;
                    summary.has_untracked |= sub.has_untracked;
                    summary.has_ignored |= sub.has_ignored;
                }
            } else {
                // Regular file, symlink, etc.
                if tracked.contains_file(&child_rel) {
                    continue;
                }
                if !matches_pathspec(pathspec, &child_rel, false) {
                    continue;
                }

                let is_file_ignored = parent_ignored
                    || check_path_or_ancestors_ignored(lazy_ignore, &child_rel, false);

                if is_file_ignored {
                    summary.has_ignored = true;
                    if show_ignored {
                        ignored_out.push(StatusEntry {
                            path: child_rel,
                            orig_path: None,
                            index_state: StatusState::Ignored,
                            worktree_state: StatusState::Ignored,
                            is_dir: false,
                        });
                    }
                } else {
                    summary.has_untracked = true;
                    untracked_out.push(StatusEntry {
                        path: child_rel,
                        orig_path: None,
                        index_state: StatusState::Untracked,
                        worktree_state: StatusState::Untracked,
                        is_dir: false,
                    });
                }
            }
        }
        Ok(summary)
    })();

    if pushed_gitignore {
        lazy_ignore.pop();
    }
    walk_res
}

/// Checks whether `rel_path` or any of its ancestor directories is ignored.
///
/// Checking ancestors handles the case where a tracked directory itself matches a `.gitignore`
/// rule (e.g. `sub/` is ignored while `sub/tracked.txt` is tracked): we skipped checking
/// `sub/` when descending into it (so clean repos read 0 `.gitignore` bytes), and if an
/// untracked file `sub/untracked.txt` is later encountered, we materialize the lazy `.gitignore`
/// stack and check ancestor directories top-down, matching Git's rule that files inside an
/// ignored parent directory cannot be re-included by `!pattern`.
fn check_path_or_ancestors_ignored(
    lazy_ignore: &mut LazyIgnoreStack,
    rel_path: &[u8],
    is_dir: bool,
) -> bool {
    lazy_ignore.materialize();
    lazy_ignore.stack.check_with_parents(rel_path, is_dir) == MatchResult::Ignored
}

/// Validates whether `dir` is a nested Git repository, matching upstream Git's
/// `resolve_gitdir_gently` / `is_git_directory` checks:
/// - `<dir>/.git` is a directory containing a valid `HEAD` plus `objects` and `refs` directories, OR
/// - `<dir>/.git` is a regular file starting with `gitdir:` pointing to a valid Git directory
///   (relative paths resolved against `dir`).
fn is_nested_git_dir(dir: &Path) -> bool {
    let dot_git = dir.join(".git");
    let Ok(meta) = fs::metadata(&dot_git) else {
        return false;
    };
    if meta.is_dir() {
        return is_valid_git_directory(&dot_git);
    }
    if meta.is_file() {
        let Ok(bytes) = fs::read(&dot_git) else {
            return false;
        };
        let Ok(text) = std::str::from_utf8(&bytes) else {
            return false;
        };
        let first_line = text.lines().next().unwrap_or("");
        let Some(rest) = first_line.strip_prefix("gitdir:") else {
            return false;
        };
        let target_str = rest.trim();
        if target_str.is_empty() {
            return false;
        }
        let target_path = Path::new(target_str);
        let resolved = if target_path.is_absolute() {
            target_path.to_path_buf()
        } else {
            dir.join(target_path)
        };
        return is_valid_git_directory(&resolved);
    }
    false
}

/// Matches upstream Git's `is_git_directory()` / `validate_headref()`:
/// requires `objects` dir, `refs` dir, and a `HEAD` file containing either `ref: ...` or a
/// 40-hex-char (SHA-1) / 64-hex-char (SHA-256) object ID.
fn is_valid_git_directory(git_dir: &Path) -> bool {
    let head_path = git_dir.join("HEAD");
    let Ok(head_bytes) = fs::read(&head_path) else {
        return false;
    };
    if !is_valid_head_contents(&head_bytes) {
        return false;
    }
    if !git_dir.join("objects").is_dir() {
        return false;
    }
    if !git_dir.join("refs").is_dir() {
        // Also allow linked worktrees whose `commondir` points to a directory with `objects`/`refs`.
        if let Ok(common_raw) = fs::read_to_string(git_dir.join("commondir")) {
            let trimmed = common_raw.trim();
            if !trimmed.is_empty() {
                let cp = Path::new(trimmed);
                let resolved = if cp.is_absolute() {
                    cp.to_path_buf()
                } else {
                    git_dir.join(cp)
                };
                return resolved.join("objects").is_dir() && resolved.join("refs").is_dir();
            }
        }
        return false;
    }
    true
}

fn is_valid_head_contents(bytes: &[u8]) -> bool {
    let s = match std::str::from_utf8(bytes) {
        Ok(s) => s.trim(),
        Err(_) => return false,
    };
    if let Some(target) = s.strip_prefix("ref:") {
        let t = target.trim();
        return !t.is_empty();
    }
    (s.len() == 40 || s.len() == 64) && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Returns true when `dir` contains at least one non-`.git` entry (recursively) matching
/// `pathspec`. Used to match Git's rule that completely empty or fully pathspec-excluded
/// ignored directories are not emitted by `status --ignored`.
fn dir_has_any_matching_entry(
    dir: &Path,
    rel_dir: &[u8],
    pathspec: &Option<Pathspec>,
) -> bool {
    if !matches_pathspec_prefix(pathspec, rel_dir) {
        return false;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    for ent in rd.flatten() {
        let name = ent.file_name();
        let name_bytes = os_str_to_bytes(&name);
        if name_bytes == b".git" || name_bytes == b"." || name_bytes == b".." {
            continue;
        }
        let Ok(ft) = ent.file_type() else {
            continue;
        };
        let mut child_rel = Vec::with_capacity(rel_dir.len() + 1 + name_bytes.len());
        if !rel_dir.is_empty() {
            child_rel.extend_from_slice(rel_dir);
            child_rel.push(b'/');
        }
        child_rel.extend_from_slice(&name_bytes);
        if !ft.is_dir() {
            if matches_pathspec(pathspec, &child_rel, false) {
                return true;
            }
            continue;
        }
        if is_nested_git_dir(&ent.path()) {
            if matches_pathspec(pathspec, &child_rel, true) {
                return true;
            }
        } else if dir_has_any_matching_entry(&ent.path(), &child_rel, pathspec) {
            return true;
        }
    }
    false
}

fn os_str_to_bytes(s: &std::ffi::OsStr) -> Vec<u8> {
    #[cfg(unix)]
    {
        s.as_bytes().to_vec()
    }
    #[cfg(not(unix))]
    {
        s.to_string_lossy().as_bytes().to_vec()
    }
}

// ---------------------------------------------------------------------------
// Branch tracking & ahead/behind computation
// ---------------------------------------------------------------------------

fn populate_branch_tracking(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    head_state: &Option<Head>,
    report: &mut StatusReport,
) -> Result<()> {
    let Some(Head::Attached { refname, id: local_id }) = head_state else {
        return Ok(());
    };
    let Some(branch_name) = refname.strip_prefix("refs/heads/") else {
        return Ok(());
    };

    let config = match Config::load(repo.git_dir()) {
        Ok(c) => c,
        Err(_) => return Ok(()),
    };

    let remote_key = format!("branch.{}.remote", branch_name);
    let merge_key = format!("branch.{}.merge", branch_name);
    let (Some(remote), Some(merge_ref)) = (config.get(&remote_key), config.get(&merge_key)) else {
        return Ok(());
    };

    let (upstream_full_ref, upstream_display) = resolve_upstream_ref(&config, &remote, &merge_ref);

    let Some(upstream_id) = refs.resolve(&upstream_full_ref)? else {
        // Upstream configured, but ref is gone.
        report.upstream = Some(upstream_display);
        return Ok(());
    };

    report.upstream = Some(upstream_display);

    if *local_id == upstream_id {
        report.ahead_behind = Some((0, 0));
        return Ok(());
    }

    let mut ahead = 0usize;
    let mut walk_ahead = RevWalk::new(odb);
    walk_ahead.push(*local_id).hide(upstream_id);
    while walk_ahead.next()?.is_some() {
        ahead += 1;
    }

    let mut behind = 0usize;
    let mut walk_behind = RevWalk::new(odb);
    walk_behind.push(upstream_id).hide(*local_id);
    while walk_behind.next()?.is_some() {
        behind += 1;
    }

    report.ahead_behind = Some((ahead, behind));
    Ok(())
}

/// Maps `(branch.<name>.remote, branch.<name>.merge)` to `(full_ref_name, short_display_name)`
/// matching upstream Git's `branch_get_upstream` / `shorten_unambiguous_ref`.
fn resolve_upstream_ref(config: &Config, remote: &str, merge_ref: &str) -> (String, String) {
    if remote == "." {
        // Local branch tracking another local branch.
        let full = if merge_ref.starts_with("refs/") {
            merge_ref.to_string()
        } else {
            format!("refs/heads/{}", merge_ref)
        };
        let short = full
            .strip_prefix("refs/heads/")
            .or_else(|| full.strip_prefix("refs/remotes/"))
            .unwrap_or(&full)
            .to_string();
        return (full, short);
    }

    // Remote tracking branch: check `remote.<remote>.fetch` refspecs, else default
    // `refs/heads/<x>` -> `refs/remotes/<remote>/<x>`.
    let fetch_key = format!("remote.{}.fetch", remote);
    let fetch_specs = config.get_all(&fetch_key);
    let src_full = if merge_ref.starts_with("refs/") {
        merge_ref.to_string()
    } else {
        format!("refs/heads/{}", merge_ref)
    };

    for spec in &fetch_specs {
        let spec_no_plus = spec.strip_prefix('+').unwrap_or(spec);
        if let Some((lhs, rhs)) = spec_no_plus.split_once(':') {
            if let Some(mapped) = map_refspec(lhs, rhs, &src_full) {
                let short = mapped
                    .strip_prefix("refs/remotes/")
                    .or_else(|| mapped.strip_prefix("refs/heads/"))
                    .unwrap_or(&mapped)
                    .to_string();
                return (mapped, short);
            }
        }
    }

    let branch_tail = src_full.strip_prefix("refs/heads/").unwrap_or(&src_full);
    let full = format!("refs/remotes/{}/{}", remote, branch_tail);
    let short = format!("{}/{}", remote, branch_tail);
    (full, short)
}

fn map_refspec(lhs: &str, rhs: &str, refname: &str) -> Option<String> {
    if let Some((lhs_pre, lhs_suf)) = lhs.split_once('*') {
        if let Some((rhs_pre, rhs_suf)) = rhs.split_once('*') {
            if refname.starts_with(lhs_pre) && refname.ends_with(lhs_suf) {
                let mid_end = refname.len().checked_sub(lhs_suf.len())?;
                if mid_end >= lhs_pre.len() {
                    let mid = &refname[lhs_pre.len()..mid_end];
                    return Some(format!("{}{}{}", rhs_pre, mid, rhs_suf));
                }
            }
        }
    } else if lhs == refname {
        return Some(rhs.to_string());
    }
    None
}

// ---------------------------------------------------------------------------
// Pathspec and quoting helpers
// ---------------------------------------------------------------------------

#[inline]
fn matches_pathspec(pathspec: &Option<Pathspec>, rel_path: &[u8], is_dir: bool) -> bool {
    match pathspec {
        None => true,
        Some(ps) => ps.matches(rel_path, is_dir),
    }
}

#[inline]
fn matches_pathspec_prefix(pathspec: &Option<Pathspec>, rel_dir: &[u8]) -> bool {
    match pathspec {
        None => true,
        Some(ps) => ps.matches_prefix(rel_dir),
    }
}

/// Formats a path with Git C-style quoting (`quote_c_style`) when it contains control
/// characters, double quotes, backslashes, or non-ASCII bytes (`>= 0x7f`).
pub fn quote_porcelain_path(path: &[u8]) -> String {
    let needs_quote = path
        .iter()
        .any(|&b| b < 0x20 || b == b'"' || b == b'\\' || b >= 0x7f);
    if !needs_quote {
        return String::from_utf8_lossy(path).into_owned();
    }
    let mut out = String::with_capacity(path.len() + 2);
    out.push('"');
    for &b in path {
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x07 => out.push_str("\\a"),
            0x08 => out.push_str("\\b"),
            0x0c => out.push_str("\\f"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x0b => out.push_str("\\v"),
            c if c < 0x20 || c >= 0x7f => {
                out.push_str(&format!("\\{:03o}", c));
            }
            c => out.push(c as char),
        }
    }
    out.push('"');
    out
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entry::{canonical_mode_from_metadata, EntryFlags, StatData};
    use crate::index::RefreshOptions;
    use rgit_object::{hash_object, Signature, Timestamp};
    use rgit_refs_config::RefName;
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestRepo {
        root: PathBuf,
        paths: RepoPaths,
        odb: Odb,
        refs: RefStore,
    }

    impl TestRepo {
        fn new(tag: &str) -> Self {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "rgit-status-test-{}-{}-{}",
                std::process::id(),
                tag,
                n
            ));
            let _ = fs::remove_dir_all(&root);
            let gd = root.join(".git");
            fs::create_dir_all(gd.join("objects")).unwrap();
            fs::create_dir_all(gd.join("refs/heads")).unwrap();
            fs::create_dir_all(gd.join("refs/remotes")).unwrap();
            fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
            fs::write(
                gd.join("config"),
                "[core]\n\trepositoryformatversion = 0\n\tbare = false\n",
            )
            .unwrap();
            let paths = RepoPaths::from_parts(&gd, &gd, Some(root.clone()), false);
            let odb = Odb::open(paths.object_dir()).unwrap();
            let refs = RefStore::open(&paths).unwrap();
            TestRepo {
                root,
                paths,
                odb,
                refs,
            }
        }

        fn write_worktree_file(&self, rel: &str, data: &[u8]) -> (ObjectId, StatData, u32) {
            let full = self.root.join(rel);
            if let Some(p) = full.parent() {
                fs::create_dir_all(p).unwrap();
            }
            fs::write(&full, data).unwrap();
            let meta = fs::symlink_metadata(&full).unwrap();
            let stat = StatData::from_metadata(&meta);
            let mode = canonical_mode_from_metadata(&meta).unwrap();
            let oid = self.odb.write(ObjectKind::Blob, data).unwrap();
            (oid, stat, mode)
        }

        fn stage_file(&self, index: &mut Index, rel: &str, data: &[u8]) -> ObjectId {
            let (oid, stat, mode) = self.write_worktree_file(rel, data);
            index.insert(IndexEntry::new(
                stat,
                mode,
                oid,
                0,
                rel.as_bytes().to_vec(),
                EntryFlags::new(),
            ));
            oid
        }

        fn commit_index(&self, index: &mut Index, msg: &str, parents: Vec<ObjectId>) -> ObjectId {
            let tree_id = index.write_tree_and_cache(&self.odb).unwrap();
            let sig = Signature::new("Test", "test@example.com", Timestamp::new(1_700_000_000, 0));
            let commit = Commit::new(tree_id, parents, sig.clone(), sig, Vec::new(), msg.to_string());
            let cid = self.odb.write(ObjectKind::Commit, &commit.serialize()).unwrap();
            let head_ref = self.refs.resolve_symbolic("HEAD").unwrap().unwrap();
            self.refs.update(&head_ref, &cid, None, None).unwrap();
            cid
        }

        /// Writes index and sets its tracked mtime strictly in the future of all staged files
        /// (so files are guaranteed non-racy without needing `sleep(1)`).
        fn write_non_racy_index(&self, index: &mut Index) {
            index
                .write_and_update_mtime(&self.paths.index_path(), &IndexWriteOptions::default())
                .unwrap();
            let future_secs = index
                .entries()
                .iter()
                .map(|e| e.stat().mtime_secs())
                .max()
                .unwrap_or(1_700_000_000)
                + 10;
            index.set_mtime(future_secs, 0);
        }
    }

    impl Drop for TestRepo {
        fn drop(&mut self) {
            // Restore permissions before cleanup in case a test used chmod 000.
            restore_permissions_recursive(&self.root);
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[cfg(unix)]
    fn chmod_mode(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    }

    #[cfg(unix)]
    fn restore_permissions_recursive(dir: &Path) {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(rd) = fs::read_dir(dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if let Ok(meta) = fs::symlink_metadata(&p) {
                    if meta.is_dir() {
                        let _ = fs::set_permissions(&p, fs::Permissions::from_mode(0o755));
                        restore_permissions_recursive(&p);
                    } else if meta.is_file() {
                        let _ = fs::set_permissions(&p, fs::Permissions::from_mode(0o644));
                    }
                }
            }
        }
    }

    #[cfg(not(unix))]
    fn restore_permissions_recursive(_dir: &Path) {}

    fn loose_object_path(repo: &TestRepo, oid: &ObjectId) -> PathBuf {
        let hex = oid.to_hex();
        repo.paths.object_dir().join(&hex[..2]).join(&hex[2..])
    }

    // -----------------------------------------------------------------------
    // 1. Zero-redundant-read canary proof (`chmod 000` worktree + `chmod 000` loose blobs)
    // -----------------------------------------------------------------------
    #[cfg(unix)]
    #[test]
    fn clean_status_reads_zero_worktree_bytes_and_zero_loose_blobs() {
        let repo = TestRepo::new("zero-read-canary");
        let mut index = Index::new();
        let oid_a = repo.stage_file(&mut index, "a.txt", b"secret worktree content A\n");
        let oid_b = repo.stage_file(&mut index, "sub/b.txt", b"secret worktree content B\n");
        repo.commit_index(&mut index, "initial", vec![]);
        repo.write_non_racy_index(&mut index);

        // Now chmod 000 BOTH worktree files AND BOTH loose blob objects in ODB!
        // Note: on Unix chmod 000 changes ctime, so restore the entry's cached StatData
        // from the post-chmod lstat (preserving canonical mode 100644 since user-exec is still 0).
        for (rel, oid) in [("a.txt", oid_a), ("sub/b.txt", oid_b)] {
            let wt_path = repo.root.join(rel);
            chmod_mode(&wt_path, 0o000);
            let meta = fs::symlink_metadata(&wt_path).unwrap();
            let new_stat = StatData::from_metadata(&meta);
            index.get_mut(rel.as_bytes(), 0).unwrap().set_stat(new_stat);

            let blob_path = loose_object_path(&repo, &oid);
            assert!(blob_path.exists());
            chmod_mode(&blob_path, 0o000);
        }
        // Keep index mtime strictly ahead of the updated stat mtimes so entries are non-racy.
        let future_secs = index
            .entries()
            .iter()
            .map(|e| e.stat().mtime_secs())
            .max()
            .unwrap()
            + 10;
        index.set_mtime(future_secs, 0);

        let opts = StatusOptions {
            untracked: Some(0),
            detect_renames: true,
            may_write_index: false,
            ..Default::default()
        };
        let report = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &opts,
        )
        .expect("status MUST succeed without reading chmod 000 worktree files or loose blobs");

        assert!(
            report.is_clean(),
            "expected clean status, got {:?}",
            report.entries
        );

        // Also test Index::refresh with chmod 000 files: must read 0 bytes and report clean.
        let refresh_rep = index
            .refresh(&repo.root, &RefreshOptions::default())
            .expect("refresh MUST succeed without reading chmod 000 files");
        assert!(refresh_rep.updated.is_empty());
        assert!(refresh_rep.needs_content_check.is_empty());
        assert!(refresh_rep.missing.is_empty());
    }

    // -----------------------------------------------------------------------
    // 2. Strict `--no-optional-locks` (may_write_index == false) & no-op write avoidance
    // -----------------------------------------------------------------------
    #[cfg(unix)]
    #[test]
    fn never_writes_index_when_disallowed_or_unchanged() {
        use std::os::unix::fs::MetadataExt;
        let repo = TestRepo::new("no-optional-locks");
        let mut index = Index::new();
        repo.stage_file(&mut index, "file.txt", b"hello world\n");
        repo.commit_index(&mut index, "init", vec![]);
        repo.write_non_racy_index(&mut index);

        let idx_path = repo.paths.index_path();
        let meta_before = fs::metadata(&idx_path).unwrap();
        let ino_before = meta_before.ino();
        let mtime_before = (meta_before.mtime(), meta_before.mtime_nsec());

        // Case A: clean index with may_write_index == true -> nothing changed, must NOT rewrite.
        let opts_write_allowed = StatusOptions {
            untracked: Some(0),
            may_write_index: true,
            ..Default::default()
        };
        let rep = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &opts_write_allowed,
        )
        .unwrap();
        assert!(rep.is_clean());
        let meta_after_clean = fs::metadata(&idx_path).unwrap();
        assert_eq!(meta_after_clean.ino(), ino_before);
        assert_eq!(
            (meta_after_clean.mtime(), meta_after_clean.mtime_nsec()),
            mtime_before
        );
        assert!(!idx_path.with_extension("lock").exists());

        // Case B: smudged entry (stat differs, content identical) with may_write_index == false
        // -> must validate content cleanly AND must NOT rewrite `.git/index`!
        index
            .get_mut(b"file.txt", 0)
            .unwrap()
            .set_stat(StatData::default());
        let opts_no_lock = StatusOptions {
            untracked: Some(0),
            may_write_index: false,
            ..Default::default()
        };
        let rep2 = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &opts_no_lock,
        )
        .unwrap();
        assert!(rep2.is_clean());
        // Cached stat stays untouched because may_write_index == false.
        assert!(index.get(b"file.txt", 0).unwrap().stat().is_zero());
        let meta_after_nolock = fs::metadata(&idx_path).unwrap();
        assert_eq!(meta_after_nolock.ino(), ino_before);
        assert_eq!(
            (meta_after_nolock.mtime(), meta_after_nolock.mtime_nsec()),
            mtime_before
        );

        // Case C: smudged entry with may_write_index == true -> DOES update stat cache & rewrite.
        let rep3 = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &opts_write_allowed,
        )
        .unwrap();
        assert!(rep3.is_clean());
        assert!(!index.get(b"file.txt", 0).unwrap().stat().is_zero());
    }

    // -----------------------------------------------------------------------
    // 3. Only racy or stat-mismatched entries trigger content validation
    // -----------------------------------------------------------------------
    #[cfg(unix)]
    #[test]
    fn only_racy_or_stat_mismatched_entries_are_read() {
        let repo = TestRepo::new("racy-selective-read");
        let mut index = Index::new();
        let oid_clean = repo.stage_file(&mut index, "clean_sibling.txt", b"do not touch me\n");
        repo.stage_file(&mut index, "racy_file.txt", b"original\n");
        let oid_smudged = repo.stage_file(&mut index, "smudged_file.txt", b"same content\n");
        repo.commit_index(&mut index, "init", vec![]);
        repo.write_non_racy_index(&mut index);

        // Make `clean_sibling.txt` unreadable (chmod 000) and non-racy (mtime < index_mtime).
        let clean_path = repo.root.join("clean_sibling.txt");
        chmod_mode(&clean_path, 0o000);
        let clean_meta = fs::symlink_metadata(&clean_path).unwrap();
        let clean_stat = StatData::from_metadata(&clean_meta);
        index
            .get_mut(b"clean_sibling.txt", 0)
            .unwrap()
            .set_stat(clean_stat);
        // Also chmod 000 loose blobs for both clean and smudged files to prove ODB isn't opened!
        chmod_mode(&loose_object_path(&repo, &oid_clean), 0o000);
        chmod_mode(&loose_object_path(&repo, &oid_smudged), 0o000);

        // Set `index.mtime` equal to `racy_file.txt`'s mtime (so `racy_file.txt` is racy),
        // while `clean_sibling.txt` has mtime strictly older than `index.mtime`.
        let racy_entry_stat = *index.get(b"racy_file.txt", 0).unwrap().stat();
        let old_clean_stat = StatData::new(
            racy_entry_stat.mtime_secs() - 5,
            clean_stat.mtime_nsecs(),
            clean_stat.ctime_secs(),
            clean_stat.ctime_nsecs(),
            clean_stat.dev(),
            clean_stat.ino(),
            clean_stat.uid(),
            clean_stat.gid(),
            clean_stat.size(),
        );
        // Wait: `clean_stat` on disk has `clean_meta.mtime()`, so instead set `racy_file` cached
        // mtime to `clean_stat.mtime_secs() + 1`? No, stat_matches checks disk mtime == cached mtime!
        // Instead, set `index.mtime_secs` to `clean_stat.mtime_secs()` with `mtime_nsecs` strictly
        // AFTER `clean_stat.mtime_nsecs()`, and modify `racy_file.txt` in place (same size,
        // different content) and copy its new disk stat into the index so stat matches disk,
        // while `index.mtime` equals `racy_file`'s mtime!
        fs::write(repo.root.join("racy_file.txt"), b"MODIFIED\n").unwrap();
        let racy_disk_meta = fs::symlink_metadata(repo.root.join("racy_file.txt")).unwrap();
        let racy_disk_stat = StatData::from_metadata(&racy_disk_meta);
        assert_eq!(racy_disk_stat.size(), 9);
        index
            .get_mut(b"racy_file.txt", 0)
            .unwrap()
            .set_stat(racy_disk_stat);

        // Set index mtime so `clean_sibling` is strictly older and `racy_file` is >= index mtime.
        // Because `racy_file` was written AFTER `clean_sibling` was chmodded, `racy_disk_stat`
        // has mtime >= `clean_stat`. Using nanosecond precision:
        if racy_disk_stat.mtime_secs() > clean_stat.mtime_secs() {
            index.set_mtime(racy_disk_stat.mtime_secs(), 0);
        } else {
            // Same second: set index mtime_nsecs to racy_disk_stat.mtime_nsecs()
            // (which is strictly > clean_stat.mtime_nsecs() because racy_file was written later).
            assert!(racy_disk_stat.mtime_nsecs() > clean_stat.mtime_nsecs());
            index.set_mtime(racy_disk_stat.mtime_secs(), racy_disk_stat.mtime_nsecs());
        }
        let _ = old_clean_stat; // silence unused

        // Also smudge `smudged_file.txt` (content unchanged, stat zeroed).
        index
            .get_mut(b"smudged_file.txt", 0)
            .unwrap()
            .set_stat(StatData::default());

        let opts = StatusOptions {
            untracked: Some(0),
            may_write_index: false,
            ..Default::default()
        };
        let rep = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &opts,
        )
        .expect("status must not read clean_sibling.txt (chmod 000) or loose blobs");

        // `racy_file.txt` MUST be detected as worktree-modified despite matching stat!
        // `smudged_file.txt` MUST be validated as clean via direct hash_object (0 loose blob reads)!
        // `clean_sibling.txt` MUST remain unread and clean!
        assert_eq!(rep.entries.len(), 1, "entries: {:?}", rep.entries);
        assert_eq!(rep.entries[0].path, b"racy_file.txt");
        assert_eq!(rep.entries[0].index_state, StatusState::Unmodified);
        assert_eq!(rep.entries[0].worktree_state, StatusState::Modified);

        // Now test Index::refresh with fix_racy = true:
        let rrep = index
            .refresh(
                &repo.root,
                &RefreshOptions {
                    dry_run: false,
                    fix_racy: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(rrep.updated, vec![b"smudged_file.txt".to_vec()]);
        assert_eq!(rrep.needs_content_check, vec![b"racy_file.txt".to_vec()]);
        assert!(rrep.missing.is_empty());
    }

    // -----------------------------------------------------------------------
    // 4. Staged A/M/D/T/R, worktree M/D/T, unmerged XY, untracked, ignored, pathspecs,
    //    assume-unchanged, skip-worktree, passive 160000 gitlinks, branch tracking
    // -----------------------------------------------------------------------
    #[cfg(unix)]
    #[test]
    fn comprehensive_status_states_and_porcelain_formatting() {
        use std::os::unix::fs::symlink;
        let repo = TestRepo::new("comprehensive");
        let mut index = Index::new();

        // Base commit with files for every transition.
        let keep_data = b"line1\nline2\nline3\nline4\nline5\n";
        repo.stage_file(&mut index, "staged_mod.txt", b"v1\n");
        repo.stage_file(&mut index, "staged_del.txt", b"bye\n");
        repo.stage_file(&mut index, "staged_type.txt", b"regular\n");
        repo.stage_file(&mut index, "rename_src.txt", keep_data);
        repo.stage_file(&mut index, "wt_mod.txt", b"wt v1\n");
        repo.stage_file(&mut index, "wt_del.txt", b"wt gone\n");
        repo.stage_file(&mut index, "wt_type.txt", b"wt file\n");
        repo.stage_file(&mut index, "assume.txt", b"assume v1\n");
        repo.stage_file(&mut index, "skip.txt", b"skip v1\n");

        // Add passive 160000 gitlink.
        fs::create_dir_all(repo.root.join("submod")).unwrap();
        index.insert(IndexEntry::new(
            StatData::default(),
            0o160000,
            ObjectId::from_bytes([0x42; 20]),
            0,
            b"submod".to_vec(),
            EntryFlags::new(),
        ));

        let c1 = repo.commit_index(&mut index, "base", vec![]);
        repo.write_non_racy_index(&mut index);

        // 1. Staged modify + worktree modify (`MM`).
        repo.stage_file(&mut index, "staged_mod.txt", b"v2 staged\n");
        fs::write(repo.root.join("staged_mod.txt"), b"v3 worktree\n").unwrap();

        // 2. Staged delete (`D `).
        index.remove(b"staged_del.txt", None);
        fs::remove_file(repo.root.join("staged_del.txt")).unwrap();

        // 3. Staged add (`A `).
        repo.stage_file(&mut index, "staged_add.txt", b"brand new\n");

        // 4. Staged typechange file -> symlink (`T `).
        fs::remove_file(repo.root.join("staged_type.txt")).unwrap();
        symlink("target_link", repo.root.join("staged_type.txt")).unwrap();
        let sym_meta = fs::symlink_metadata(repo.root.join("staged_type.txt")).unwrap();
        let sym_oid = repo.odb.write(ObjectKind::Blob, b"target_link").unwrap();
        index.insert(IndexEntry::new(
            StatData::from_metadata(&sym_meta),
            0o120000,
            sym_oid,
            0,
            b"staged_type.txt".to_vec(),
            EntryFlags::new(),
        ));

        // 5. Staged rename (`R `).
        index.remove(b"rename_src.txt", None);
        fs::remove_file(repo.root.join("rename_src.txt")).unwrap();
        repo.stage_file(&mut index, "rename_dst.txt", keep_data);

        // 6. Worktree modify (` M`).
        fs::write(repo.root.join("wt_mod.txt"), b"wt v2 changed\n").unwrap();

        // 7. Worktree delete (` D`).
        fs::remove_file(repo.root.join("wt_del.txt")).unwrap();

        // 8. Worktree typechange file -> symlink (` T`).
        fs::remove_file(repo.root.join("wt_type.txt")).unwrap();
        symlink("somewhere", repo.root.join("wt_type.txt")).unwrap();

        // 9. assume-unchanged (modified on disk, MUST NOT report dirty).
        index
            .get_mut(b"assume.txt", 0)
            .unwrap()
            .flags_mut()
            .set_assume_unchanged(true);
        fs::write(repo.root.join("assume.txt"), b"changed but assumed unchanged\n").unwrap();

        // 10. skip-worktree (deleted on disk, MUST NOT report dirty).
        index
            .get_mut(b"skip.txt", 0)
            .unwrap()
            .flags_mut()
            .set_skip_worktree(true);
        fs::remove_file(repo.root.join("skip.txt")).unwrap();

        // 11. All 7 unmerged conflict XY pairs.
        let dummy_oid = hash_object(ObjectKind::Blob, b"conflict");
        let conflict_specs: &[(&str, &[u8])] = &[
            ("c_dd", &[1]),
            ("c_au", &[2]),
            ("c_ud", &[1, 2]),
            ("c_ua", &[3]),
            ("c_du", &[1, 3]),
            ("c_aa", &[2, 3]),
            ("c_uu", &[1, 2, 3]),
        ];
        for (name, stages) in conflict_specs {
            for &st in *stages {
                index.insert(IndexEntry::new(
                    StatData::default(),
                    0o100644,
                    dummy_oid,
                    st,
                    name.as_bytes().to_vec(),
                    EntryFlags::new(),
                ));
            }
        }

        // Update index mtime strictly ahead so staged files are non-racy.
        let max_m = index
            .entries()
            .iter()
            .map(|e| e.stat().mtime_secs())
            .max()
            .unwrap()
            + 10;
        index.set_mtime(max_m, 0);

        let opts = StatusOptions {
            untracked: Some(0),
            detect_renames: true,
            rename_threshold: 50,
            may_write_index: false,
            ..Default::default()
        };
        let rep = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &opts,
        )
        .unwrap();

        assert_eq!(rep.head, Some(c1));
        assert_eq!(rep.branch.as_deref(), Some("main"));

        let by_path: HashMap<String, &StatusEntry> = rep
            .entries
            .iter()
            .map(|e| (String::from_utf8_lossy(&e.path).into_owned(), e))
            .collect();

        // Must NOT report assume-unchanged, skip-worktree, or clean passive gitlink.
        assert!(!by_path.contains_key("assume.txt"));
        assert!(!by_path.contains_key("skip.txt"));
        assert!(!by_path.contains_key("submod"));

        assert_eq!(by_path["staged_mod.txt"].xy(), ('M', 'M'));
        assert_eq!(by_path["staged_del.txt"].xy(), ('D', ' '));
        assert_eq!(by_path["staged_add.txt"].xy(), ('A', ' '));
        assert_eq!(by_path["staged_type.txt"].xy(), ('T', ' '));
        assert_eq!(by_path["rename_dst.txt"].xy(), ('R', ' '));
        assert_eq!(
            by_path["rename_dst.txt"].orig_path.as_deref(),
            Some(b"rename_src.txt".as_slice())
        );
        assert_eq!(by_path["wt_mod.txt"].xy(), (' ', 'M'));
        assert_eq!(by_path["wt_del.txt"].xy(), (' ', 'D'));
        assert_eq!(by_path["wt_type.txt"].xy(), (' ', 'T'));

        // All 7 unmerged XY pairs:
        assert_eq!(by_path["c_dd"].xy(), ('D', 'D'));
        assert_eq!(by_path["c_au"].xy(), ('A', 'U'));
        assert_eq!(by_path["c_ud"].xy(), ('U', 'D'));
        assert_eq!(by_path["c_ua"].xy(), ('U', 'A'));
        assert_eq!(by_path["c_du"].xy(), ('D', 'U'));
        assert_eq!(by_path["c_aa"].xy(), ('A', 'A'));
        assert_eq!(by_path["c_uu"].xy(), ('U', 'U'));
        assert!(by_path["c_uu"].is_unmerged());

        // Check porcelain formatting (both LF and -z NUL formats).
        let short = rep.format_short(true);
        assert!(short.starts_with("## main\n"));
        assert!(short.contains("R  rename_src.txt -> rename_dst.txt\n"));
        assert!(short.contains("MM staged_mod.txt\n"));
        assert!(short.contains("UU c_uu\n"));

        let nul_fmt = rep.format_porcelain(false, true);
        let expected_ren = b"R  rename_dst.txt\0rename_src.txt\0";
        assert!(
            nul_fmt
                .windows(expected_ren.len())
                .any(|w| w == expected_ren),
            "expected NUL rename entry in {:?}",
            String::from_utf8_lossy(&nul_fmt)
        );
    }

    #[test]
    fn untracked_ignored_nested_gitignore_negation_and_pathspecs() {
        let repo = TestRepo::new("untracked-ignored");
        let mut index = Index::new();
        repo.stage_file(&mut index, "tracked/keep.txt", b"ok\n");
        repo.commit_index(&mut index, "init", vec![]);
        repo.write_non_racy_index(&mut index);

        // Root .gitignore ignores *.log and build/
        fs::write(repo.root.join(".gitignore"), "*.log\nbuild/\n").unwrap();
        // Nested .gitignore inside `sub/` negates `!important.log`
        fs::create_dir_all(repo.root.join("sub")).unwrap();
        fs::write(repo.root.join("sub/.gitignore"), "!important.log\n").unwrap();
        fs::write(repo.root.join("sub/debug.log"), b"ign").unwrap();
        fs::write(repo.root.join("sub/important.log"), b"keep").unwrap();

        // Untracked dir `u_dir/deep/file.txt`
        fs::create_dir_all(repo.root.join("u_dir/deep")).unwrap();
        fs::write(repo.root.join("u_dir/deep/file.txt"), b"u").unwrap();

        // Empty untracked dir (must NOT show up)
        fs::create_dir_all(repo.root.join("empty_dir")).unwrap();

        // Ignored dir `build/out.o`
        fs::create_dir_all(repo.root.join("build")).unwrap();
        fs::write(repo.root.join("build/out.o"), b"obj").unwrap();

        // Nested git repo `nested_repo/` (valid .git dir with HEAD + objects + refs: must NOT descend)
        fs::create_dir_all(repo.root.join("nested_repo/.git/objects")).unwrap();
        fs::create_dir_all(repo.root.join("nested_repo/.git/refs")).unwrap();
        fs::write(
            repo.root.join("nested_repo/.git/HEAD"),
            "ref: refs/heads/main\n",
        )
        .unwrap();
        fs::write(repo.root.join("nested_repo/inside.txt"), b"x").unwrap();

        // Fake nested `.git` directory (empty `.git/` is NOT a valid Git repo: `-u all` MUST descend)
        fs::create_dir_all(repo.root.join("fake_repo/.git")).unwrap();
        fs::write(repo.root.join("fake_repo/file.txt"), b"y").unwrap();

        // 1. `-u no` (`untracked: None`): empty report (all tracked files are clean).
        let rep_no = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &StatusOptions {
                untracked: None,
                show_ignored: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(rep_no.is_clean());

        // 2. `-u normal` + `--ignored`:
        let rep_normal = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &StatusOptions {
                untracked: Some(0),
                show_ignored: true,
                ..Default::default()
            },
        )
        .unwrap();
        let short_normal = rep_normal.format_short(false);
        assert!(short_normal.contains("?? .gitignore\n"), "{}", short_normal);
        assert!(short_normal.contains("?? nested_repo/\n"), "{}", short_normal);
        assert!(short_normal.contains("?? sub/\n"), "{}", short_normal);
        assert!(short_normal.contains("?? u_dir/\n"), "{}", short_normal);
        assert!(short_normal.contains("!! build/\n"), "{}", short_normal);
        assert!(short_normal.contains("!! sub/debug.log\n"), "{}", short_normal);
        assert!(!short_normal.contains("empty_dir"), "{}", short_normal);
        assert!(!short_normal.contains("inside.txt"), "{}", short_normal);

        // 3. `-u all` + `--ignored`: verifies nested `.gitignore` negation `!important.log`!
        let rep_all = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &StatusOptions {
                untracked: Some(1),
                show_ignored: true,
                ..Default::default()
            },
        )
        .unwrap();
        let short_all = rep_all.format_short(false);
        assert!(
            short_all.contains("?? sub/important.log\n"),
            "negated file must be untracked, not ignored:\n{}",
            short_all
        );
        assert!(
            short_all.contains("!! sub/debug.log\n"),
            "non-negated log must be ignored:\n{}",
            short_all
        );
        assert!(
            short_all.contains("?? u_dir/deep/file.txt\n"),
            "{}",
            short_all
        );
        assert!(short_all.contains("!! build/out.o\n"), "{}", short_all);
        assert!(
            short_all.contains("?? nested_repo/\n"),
            "nested repo stays collapsed even in -uall:\n{}",
            short_all
        );
        assert!(!short_all.contains("nested_repo/inside.txt"), "{}", short_all);
        assert!(
            short_all.contains("?? fake_repo/file.txt\n"),
            "empty/non-repo .git dir must be descended into under -uall:\n{}",
            short_all
        );

        // 4. Pathspec filtering (`sub`): only `sub/` items appear.
        let ps = Pathspec::from_patterns(&["sub".to_string()]).unwrap();
        let rep_ps = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &StatusOptions {
                untracked: Some(1),
                show_ignored: true,
                pathspec: Some(ps),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(rep_ps.entries.iter().all(|e| e.path.starts_with(b"sub/")));
        assert!(rep_ps
            .entries
            .iter()
            .any(|e| e.path == b"sub/important.log" && e.index_state == StatusState::Untracked));
        assert!(rep_ps
            .entries
            .iter()
            .any(|e| e.path == b"sub/debug.log" && e.index_state == StatusState::Ignored));
    }

    #[test]
    fn branch_ahead_behind_and_detached_unborn_headers() {
        let repo = TestRepo::new("branch-tracking");
        let mut index = Index::new();

        // Unborn branch header:
        let rep_unborn = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &StatusOptions {
                show_branch: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep_unborn.format_branch_header(), "## No commits yet on main");

        // Commit c1 (shared base), c2 (ahead on main), u1 (behind on upstream):
        repo.stage_file(&mut index, "a.txt", b"1\n");
        let c1 = repo.commit_index(&mut index, "c1", vec![]);

        // Create upstream commit u1 branching from c1 on refs/remotes/origin/main
        let sig = Signature::new("Test", "t@e.com", Timestamp::new(1_700_000_100, 0));
        let tree_c1 = index.write_tree(&repo.odb).unwrap();
        let u1_commit = Commit::new(tree_c1, vec![c1], sig.clone(), sig.clone(), Vec::new(), "u1");
        let u1 = repo
            .odb
            .write(ObjectKind::Commit, &u1_commit.serialize())
            .unwrap();
        repo.refs
            .update(&RefName::new("refs/remotes/origin/main").unwrap(), &u1, None, None)
            .unwrap();

        // Advance local main by 2 commits (c2, c3)
        repo.stage_file(&mut index, "a.txt", b"2\n");
        let c2 = repo.commit_index(&mut index, "c2", vec![c1]);
        repo.stage_file(&mut index, "a.txt", b"3\n");
        let _c3 = repo.commit_index(&mut index, "c3", vec![c2]);
        repo.write_non_racy_index(&mut index);

        // Configure branch.main.remote = origin and branch.main.merge = refs/heads/main
        let cfg_path = repo.paths.config_path();
        Config::set_in_file(&cfg_path, "branch.main.remote", "origin", true).unwrap();
        Config::set_in_file(&cfg_path, "branch.main.merge", "refs/heads/main", true).unwrap();

        let rep = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &StatusOptions {
                show_branch: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep.branch.as_deref(), Some("main"));
        assert_eq!(rep.upstream.as_deref(), Some("origin/main"));
        assert_eq!(rep.ahead_behind, Some((2, 1)));
        assert_eq!(
            rep.format_branch_header(),
            "## main...origin/main [ahead 2, behind 1]"
        );

        // Detach HEAD and verify header.
        repo.refs
            .update_no_deref(&RefName::new("HEAD").unwrap(), &c2, None, None)
            .unwrap();
        let rep_det = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &StatusOptions {
                show_branch: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep_det.branch, None);
        assert_eq!(rep_det.format_branch_header(), "## HEAD (no branch)");
    }

    // -----------------------------------------------------------------------
    // 6. Regression tests for lazy .gitignore reads, exclude pathspecs on
    //    collapsed untracked dirs, and strict nested gitdir validation
    // -----------------------------------------------------------------------
    #[cfg(unix)]
    #[test]
    fn clean_status_does_not_read_tracked_gitignore_files() {
        let repo = TestRepo::new("lazy-gitignore-zero-read");
        let mut index = Index::new();
        let oid_gi_root = repo.stage_file(&mut index, ".gitignore", b"*.log\n");
        let oid_gi_sub = repo.stage_file(&mut index, "sub/.gitignore", b"*.tmp\n");
        let oid_file = repo.stage_file(&mut index, "sub/tracked.txt", b"hello\n");
        repo.commit_index(&mut index, "init with gitignore", vec![]);
        repo.write_non_racy_index(&mut index);

        // chmod 000 BOTH `.gitignore` files AND `sub/tracked.txt` AND their loose blobs!
        // Because the repo has 0 untracked files, lazy `.gitignore` loading must never open
        // `.gitignore` at all.
        for (rel, oid) in [
            (".gitignore", oid_gi_root),
            ("sub/.gitignore", oid_gi_sub),
            ("sub/tracked.txt", oid_file),
        ] {
            let wt_path = repo.root.join(rel);
            chmod_mode(&wt_path, 0o000);
            let meta = fs::symlink_metadata(&wt_path).unwrap();
            index
                .get_mut(rel.as_bytes(), 0)
                .unwrap()
                .set_stat(StatData::from_metadata(&meta));
            chmod_mode(&loose_object_path(&repo, &oid), 0o000);
        }
        let future_secs = index
            .entries()
            .iter()
            .map(|e| e.stat().mtime_secs())
            .max()
            .unwrap()
            + 10;
        index.set_mtime(future_secs, 0);

        // Even with `untracked: Some(0)` (normal), clean status MUST NOT read `.gitignore`!
        let rep = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &StatusOptions {
                untracked: Some(0),
                show_ignored: false,
                may_write_index: false,
                ..Default::default()
            },
        )
        .expect("clean status must succeed with 0 reads even when .gitignore is chmod 000");
        assert!(rep.is_clean(), "expected clean status, got {:?}", rep.entries);
    }

    #[test]
    fn exclude_pathspec_respected_during_untracked_dir_collapsing() {
        let repo = TestRepo::new("exclude-pathspec-untracked-dir");
        let mut index = Index::new();
        repo.stage_file(&mut index, ".gitignore", b"*.log\n");
        repo.commit_index(&mut index, "init", vec![]);
        repo.write_non_racy_index(&mut index);

        fs::create_dir_all(repo.root.join("sub")).unwrap();
        fs::write(repo.root.join("sub/a.log"), b"ignored\n").unwrap();
        fs::write(repo.root.join("sub/b.txt"), b"excluded\n").unwrap();

        // `:!sub/b.txt` excludes the only non-ignored file in `sub/`:
        // `-unormal` MUST emit nothing for `sub/` (NOT `?? sub/`).
        let ps = Pathspec::from_patterns(&[":!sub/b.txt".to_string()]).unwrap();
        let rep = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &StatusOptions {
                untracked: Some(0),
                show_ignored: false,
                pathspec: Some(ps.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            rep.is_clean(),
            "expected empty status when only untracked file in sub/ is excluded, got {:?}",
            rep.entries
        );

        // With `--ignored` and `:!sub/b.txt`, `sub/` only has ignored `sub/a.log` left -> `!! sub/`.
        let rep_ign = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &StatusOptions {
                untracked: Some(0),
                show_ignored: true,
                pathspec: Some(ps.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep_ign.format_short(false), "!! sub/\n");

        // Adding another untracked file `sub/c.txt` makes `sub/` report `?? sub/` again.
        fs::write(repo.root.join("sub/c.txt"), b"included\n").unwrap();
        let rep_c = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &StatusOptions {
                untracked: Some(0),
                show_ignored: false,
                pathspec: Some(ps),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep_c.format_short(false), "?? sub/\n");
    }

    #[test]
    fn nested_git_dir_validation_handles_valid_and_invalid_dot_git() {
        let repo = TestRepo::new("nested-gitdir-validation");
        let mut index = Index::new();
        repo.stage_file(&mut index, "root.txt", b"ok\n");
        repo.commit_index(&mut index, "init", vec![]);
        repo.write_non_racy_index(&mut index);

        // 1. Valid `.git` directory (HEAD + objects + refs) -> collapsed as `?? valid_dir/`
        fs::create_dir_all(repo.root.join("valid_dir/.git/objects")).unwrap();
        fs::create_dir_all(repo.root.join("valid_dir/.git/refs")).unwrap();
        fs::write(repo.root.join("valid_dir/.git/HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(repo.root.join("valid_dir/a.txt"), b"1").unwrap();

        // 2. Valid `.git` file pointing via `gitdir:` to a valid gitdir -> collapsed as `?? valid_file/`
        let target_gd = repo.root.join(".git/modules/valid_file");
        fs::create_dir_all(target_gd.join("objects")).unwrap();
        fs::create_dir_all(target_gd.join("refs")).unwrap();
        fs::write(target_gd.join("HEAD"), format!("{}\n", "0".repeat(40))).unwrap();
        fs::create_dir_all(repo.root.join("valid_file")).unwrap();
        fs::write(
            repo.root.join("valid_file/.git"),
            format!("gitdir: {}\n", target_gd.display()),
        )
        .unwrap();
        fs::write(repo.root.join("valid_file/b.txt"), b"2").unwrap();

        // 3. Invalid `.git` cases -> `-u all` MUST descend into all of them:
        //    (a) empty `.git/` directory
        fs::create_dir_all(repo.root.join("empty_dotgit/.git")).unwrap();
        fs::write(repo.root.join("empty_dotgit/f.txt"), b"3").unwrap();
        //    (b) `.git` file without `gitdir:` prefix
        fs::create_dir_all(repo.root.join("bad_dotgit_file")).unwrap();
        fs::write(repo.root.join("bad_dotgit_file/.git"), "not a gitdir\n").unwrap();
        fs::write(repo.root.join("bad_dotgit_file/f.txt"), b"4").unwrap();
        //    (c) `.git` file pointing to nonexistent gitdir
        fs::create_dir_all(repo.root.join("dangling_dotgit_file")).unwrap();
        fs::write(
            repo.root.join("dangling_dotgit_file/.git"),
            "gitdir: /nonexistent/rgit/path\n",
        )
        .unwrap();
        fs::write(repo.root.join("dangling_dotgit_file/f.txt"), b"5").unwrap();
        //    (d) `.git` dir missing `refs/`
        fs::create_dir_all(repo.root.join("norefs_dotgit/.git/objects")).unwrap();
        fs::write(repo.root.join("norefs_dotgit/.git/HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(repo.root.join("norefs_dotgit/f.txt"), b"6").unwrap();

        let rep = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &StatusOptions {
                untracked: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        let short = rep.format_short(false);
        assert!(short.contains("?? valid_dir/\n"), "{}", short);
        assert!(!short.contains("valid_dir/a.txt"), "{}", short);
        assert!(short.contains("?? valid_file/\n"), "{}", short);
        assert!(!short.contains("valid_file/b.txt"), "{}", short);

        assert!(short.contains("?? empty_dotgit/f.txt\n"), "{}", short);
        assert!(short.contains("?? bad_dotgit_file/f.txt\n"), "{}", short);
        assert!(short.contains("?? dangling_dotgit_file/f.txt\n"), "{}", short);
        assert!(short.contains("?? norefs_dotgit/f.txt\n"), "{}", short);
    }

    // -----------------------------------------------------------------------
    // 5. O(N) scaling sanity test on thousands of tracked files
    // -----------------------------------------------------------------------
    #[test]
    fn scaling_sanity_on_3000_tracked_files() {
        let repo = TestRepo::new("scaling-3k");
        let mut index = Index::new();

        let n_files = 3_000usize;
        let payload = b"tracked scaling payload\n";
        let blob_oid = repo.odb.write(ObjectKind::Blob, payload).unwrap();

        // Create 30 subdirectories x 100 files = 3,000 files.
        for dir_i in 0..30 {
            let sub = repo.root.join(format!("dir_{:02}", dir_i));
            fs::create_dir_all(&sub).unwrap();
            for file_i in 0..100 {
                let rel = format!("dir_{:02}/file_{:03}.txt", dir_i, file_i);
                let full = repo.root.join(&rel);
                fs::write(&full, payload).unwrap();
                let meta = fs::symlink_metadata(&full).unwrap();
                index.entries_mut().push(IndexEntry::new(
                    StatData::from_metadata(&meta),
                    0o100644,
                    blob_oid,
                    0,
                    rel.into_bytes(),
                    EntryFlags::new(),
                ));
            }
        }
        assert_eq!(index.entries().len(), n_files);
        index.sort();
        repo.commit_index(&mut index, "3k files", vec![]);
        repo.write_non_racy_index(&mut index);

        let start = std::time::Instant::now();
        let rep = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &StatusOptions {
                untracked: Some(0),
                detect_renames: true,
                may_write_index: false,
                ..Default::default()
            },
        )
        .unwrap();
        let elapsed = start.elapsed();

        assert!(rep.is_clean(), "expected clean 3k repo, got {:?}", rep.entries.len());
        assert!(
            elapsed.as_secs() < 5,
            "3,000-file clean status took too long: {:?}",
            elapsed
        );
    }

    #[cfg(unix)]
    #[test]
    fn racy_clean_status_rewrites_index_and_detects_smudged_zero_truncation() {
        use std::os::unix::fs::MetadataExt;

        let repo = TestRepo::new("racy-status-rewrite");
        let mut index = Index::new();
        repo.stage_file(&mut index, "f.txt", b"hello");
        repo.stage_file(&mut index, "empty.txt", b"");
        repo.commit_index(&mut index, "init", vec![]);
        let idx_path = repo.paths.index_path();
        index
            .write_and_update_mtime(&idx_path, &IndexWriteOptions::default())
            .unwrap();

        // 1. Clean racy entry (`cached_stat == disk_stat`, `mtime == index_mtime`):
        //    - `may_write_index: false` -> clean, MUST NOT rewrite `.git/index`.
        //    - `may_write_index: true`  -> clean, MUST rewrite `.git/index` (advancing inode/mtime)
        //      and keep real `size == 5` (NOT smudged).
        let f_stat = *index.get(b"f.txt", 0).unwrap().stat();
        index.set_mtime(f_stat.mtime_secs(), f_stat.mtime_nsecs());
        let ino_before = fs::metadata(&idx_path).unwrap().ino();

        let rep_ro = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &StatusOptions {
                untracked: Some(0),
                may_write_index: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(rep_ro.is_clean());
        assert_eq!(fs::metadata(&idx_path).unwrap().ino(), ino_before);

        let rep_rw = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &StatusOptions {
                untracked: Some(0),
                may_write_index: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(rep_rw.is_clean());
        let ino_after = fs::metadata(&idx_path).unwrap().ino();
        assert_ne!(
            ino_after, ino_before,
            "status with may_write_index=true must rewrite index for clean racy entries"
        );
        let reloaded = Index::read(&idx_path).unwrap();
        assert_eq!(reloaded.get(b"f.txt", 0).unwrap().stat().size(), 5);

        // 2. Genuine empty file (`empty.txt`, `size == 0`, `id == EMPTY_BLOB_OID`) with
        //    `mtime < index_mtime` stays on the 0-read fast path even when chmod 000!
        let empty_path = repo.root.join("empty.txt");
        chmod_mode(&empty_path, 0o000);
        let empty_stat = StatData::from_metadata(&fs::symlink_metadata(&empty_path).unwrap());
        assert_eq!(empty_stat.size(), 0);
        index.get_mut(b"empty.txt", 0).unwrap().set_stat(empty_stat);
        index.set_mtime(empty_stat.mtime_secs() + 100, 0);

        // 3. Smudged `size == 0` non-empty blob truncated to 0 bytes on disk with identical
        //    `StatData` (`size == 0`, `mtime < index_mtime`) MUST be detected as Modified!
        fs::write(repo.root.join("f.txt"), b"").unwrap();
        let trunc_stat = StatData::from_metadata(&fs::symlink_metadata(repo.root.join("f.txt")).unwrap());
        assert_eq!(trunc_stat.size(), 0);
        index.get_mut(b"f.txt", 0).unwrap().set_stat(trunc_stat);
        index.set_mtime(trunc_stat.mtime_secs() + 100, 0);

        let rep_smudged = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut index,
            &IgnoreStack::new(),
            &StatusOptions {
                untracked: Some(0),
                may_write_index: false,
                ..Default::default()
            },
        )
        .expect("status must not read chmod 000 genuine empty file");
        assert_eq!(rep_smudged.entries.len(), 1);
        assert_eq!(rep_smudged.entries[0].path, b"f.txt");
        assert_eq!(rep_smudged.entries[0].worktree_state, StatusState::Modified);

        // 4. `t0010` Part B end-to-end: same-tick same-size edit survives adding another file
        //    and advancing `.git/index` mtime because the unverified racy entry is smudged to 0.
        chmod_mode(&empty_path, 0o644);
        fs::write(repo.root.join("f.txt"), b"hello").unwrap();
        let f_orig_stat = StatData::from_metadata(&fs::symlink_metadata(repo.root.join("f.txt")).unwrap());
        index.get_mut(b"f.txt", 0).unwrap().set_stat(f_orig_stat);
        index
            .write_and_update_mtime(&idx_path, &IndexWriteOptions::default())
            .unwrap();

        // Reload from disk and simulate same-tick same-size edit ("world" == 5 bytes) with
        // index mtime equal to `f.txt`'s mtime.
        let mut idx2 = Index::read(&idx_path).unwrap();
        fs::write(repo.root.join("f.txt"), b"world").unwrap();
        let f_edited_stat =
            StatData::from_metadata(&fs::symlink_metadata(repo.root.join("f.txt")).unwrap());
        assert_eq!(f_edited_stat.size(), 5);
        idx2.get_mut(b"f.txt", 0).unwrap().set_stat(f_edited_stat);
        idx2.set_mtime(f_edited_stat.mtime_secs(), f_edited_stat.mtime_nsecs());

        // Stage a separate file `g.txt` and rewrite `.git/index` without verifying `f.txt`.
        fs::write(repo.root.join("g.txt"), b"new\n").unwrap();
        crate::ops::add_paths(
            &repo.paths,
            &repo.odb,
            &mut idx2,
            &IgnoreStack::new(),
            &[std::path::PathBuf::from("g.txt")],
            &crate::ops::AddOptions::default(),
        )
        .unwrap();
        idx2.write_and_update_mtime(&idx_path, &IndexWriteOptions::default())
            .unwrap();

        // Advance index mtime strictly past `f.txt` and reload: `f.txt` MUST have size == 0
        // and MUST still be reported Modified by `status`.
        let mut idx3 = Index::read(&idx_path).unwrap();
        assert_eq!(idx3.get(b"f.txt", 0).unwrap().stat().size(), 0);
        assert_eq!(idx3.get(b"g.txt", 0).unwrap().stat().size(), 4);
        idx3.set_mtime(f_edited_stat.mtime_secs() + 100, 0);

        let rep_t0010 = status(
            &repo.paths,
            &repo.odb,
            &repo.refs,
            &mut idx3,
            &IgnoreStack::new(),
            &StatusOptions {
                untracked: Some(0),
                may_write_index: false,
                ..Default::default()
            },
        )
        .unwrap();
        let f_row = rep_t0010
            .entries
            .iter()
            .find(|e| e.path == b"f.txt")
            .expect("f.txt must be reported modified after t0010 Part B rewrite");
        assert_eq!(f_row.worktree_state, StatusState::Modified);
    }
}
