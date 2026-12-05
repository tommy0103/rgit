//! `git reset` (soft/mixed/hard/merge/keep, plus pathspec form).
//!
//! Hidden invariants:
//! - Pathspec form (`options.pathspec.is_some()`) is strictly index-only: it refuses non-`Mixed`
//!   modes, never moves `HEAD` or `ORIG_HEAD`, and never clears in-progress merge/sequencer state.
//! - Full `Soft` resets refuse when `.git/MERGE_HEAD` exists (upstream Git 2.39.5).
//! - Full `Keep` resets refuse when the index has unmerged entries, when `.git/MERGE_HEAD` exists,
//!   or when `HEAD` is unborn and no explicit target is supplied.
//! - `Merge` and `Keep` validate every dirty-worktree / staged-conflict / obstructing-untracked /
//!   D-F safety invariant BEFORE mutating any file on disk, the index, or `HEAD`.
//! - Non-pathspec resets persist `ORIG_HEAD` atomically via `LockFile` (when `record_orig_head`
//!   is true and `HEAD` was born), move `HEAD` (or its attached branch) with a
//!   `reset: moving to <target>` reflog entry, and clear merge/cherry-pick/revert state files.

use crate::error::{Error, Result};
use crate::merge::{clear_merge_state, is_merge_in_progress};
use rgit_index_worktree::entry::canonical_mode_from_metadata;
use rgit_index_worktree::{EntryFlags, Index, IndexEntry, IndexWriteOptions, StatData};
use rgit_object::{hash_object, Commit, FileMode, ObjectId, ObjectKind, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, Head, IgnoreStack, LockFile, Pathspec, RefName, RefStore, RepoPaths};
use rgit_revwalk_diff::peel;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

/// Sequencer/operation pseudorefs cleared alongside merge state on full reset (preserving
/// `ORIG_HEAD`, `BISECT_LOG`, and `.git/sequencer/`).
const RESET_EXTRA_STATE_FILES: &[&str] = &["CHERRY_PICK_HEAD", "REVERT_HEAD"];

/// Which reset mode to apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetKind {
    /// Move `HEAD` only.
    Soft,
    /// Move `HEAD` and reset the index.
    Mixed,
    /// Move `HEAD`, reset the index and the worktree.
    Hard,
    /// Like `hard` but keeps unmerged entries that still match the target.
    Merge,
    /// Like `merge` but refuses to lose local worktree changes.
    Keep,
}

/// Reset configuration.
#[derive(Clone, Debug)]
pub struct ResetOptions {
    /// Mode.
    pub kind: ResetKind,
    /// Target commit (defaults to `HEAD`).
    pub target: Option<ObjectId>,
    /// Pathspec form: only reset these paths in the index.
    pub pathspec: Option<Pathspec>,
    /// Record the previous `HEAD` in `ORIG_HEAD`.
    pub record_orig_head: bool,
}

impl Default for ResetOptions {
    fn default() -> Self {
        ResetOptions {
            kind: ResetKind::Mixed,
            target: None,
            pathspec: None,
            record_orig_head: true,
        }
    }
}

/// Applies a reset.
pub fn reset(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    options: &ResetOptions,
) -> Result<()> {
    reset_with_reflog_label(repo, odb, refs, index, options, None)
}

/// Applies a reset, using `target_label` (if provided) for the `reset: moving to <label>` reflog
/// message instead of the raw target OID hex.
pub fn reset_with_reflog_label(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    options: &ResetOptions,
    target_label: Option<&str>,
) -> Result<()> {
    // Pathspec form: index-only partial reset (does not move HEAD, ORIG_HEAD, or merge state).
    if let Some(ref pathspec) = options.pathspec {
        return reset_pathspec(repo, odb, refs, index, options, pathspec);
    }

    let head = refs.read_head()?;
    let head_oid = head.id();
    let target_oid = match options.target {
        Some(id) => Some(peel_to_commit_id(odb, &id)?),
        None => head_oid,
    };

    // Mode-specific pre-flight guards.
    match options.kind {
        ResetKind::Soft => {
            if is_merge_in_progress(repo) {
                return Err(Error::Refused(
                    "Cannot do a soft reset in the middle of a merge.".to_string(),
                ));
            }
        }
        ResetKind::Keep => {
            if is_merge_in_progress(repo) || index.has_conflicts() {
                return Err(Error::Refused(
                    "Cannot do a keep reset in the middle of a merge.".to_string(),
                ));
            }
            if target_oid.is_none() {
                return Err(Error::Refused("You do not have a valid HEAD.".to_string()));
            }
        }
        ResetKind::Mixed => {
            if repo.is_bare() && repo.work_tree().is_none() {
                return Err(Error::Refused(
                    "mixed reset is not allowed in a bare repository".to_string(),
                ));
            }
        }
        ResetKind::Hard | ResetKind::Merge => {}
    }

    // Hard, Merge, and Keep require a working tree.
    let work_tree = match options.kind {
        ResetKind::Hard | ResetKind::Merge | ResetKind::Keep => Some(require_work_tree(repo)?),
        ResetKind::Soft | ResetKind::Mixed => repo.work_tree(),
    };

    // Resolve target tree leaves (empty tree when unborn HEAD and no explicit target).
    let target_leaves: BTreeMap<Vec<u8>, TreeLeaf> = match target_oid {
        Some(oid) => {
            let tree_id = commit_tree_id(odb, &oid)?;
            flatten_tree(odb, &tree_id)?
        }
        None => BTreeMap::new(),
    };

    // Compute and apply index/worktree updates BEFORE moving HEAD so any safety failure in
    // `Merge` / `Keep` leaves HEAD, ORIG_HEAD, index, and worktree completely untouched.
    match options.kind {
        ResetKind::Soft => {
            // Index and worktree are untouched.
        }
        ResetKind::Mixed => {
            let next_index = build_mixed_index(index, &target_leaves);
            persist_index(repo, &next_index, index)?;
        }
        ResetKind::Hard => {
            let wt = work_tree.expect("validated above");
            apply_hard_reset(repo, wt, odb, index, &target_leaves)?;
        }
        ResetKind::Merge => {
            let wt = work_tree.expect("validated above");
            let head_leaves = load_optional_commit_leaves(odb, head_oid)?;
            apply_merge_or_keep_reset(
                repo,
                wt,
                odb,
                index,
                &head_leaves,
                &target_leaves,
                false,
            )?;
        }
        ResetKind::Keep => {
            let wt = work_tree.expect("validated above");
            let head_leaves = load_optional_commit_leaves(odb, head_oid)?;
            apply_merge_or_keep_reset(
                repo,
                wt,
                odb,
                index,
                &head_leaves,
                &target_leaves,
                true,
            )?;
        }
    }

    // Move HEAD (if a concrete target commit exists) and record ORIG_HEAD + reflog.
    if let Some(new_oid) = target_oid {
        if options.record_orig_head {
            if let Some(old_oid) = head_oid {
                write_orig_head(repo, &old_oid)?;
            }
        }

        let label = match target_label {
            Some(l) if !l.is_empty() => l.to_string(),
            _ => new_oid.to_hex(),
        };
        let log_msg = format!("reset: moving to {}", label);
        move_head(refs, &head, &new_oid, &log_msg)?;
    }

    // Clear in-progress merge / cherry-pick / revert state files (preserving ORIG_HEAD).
    clear_reset_state(repo)?;

    Ok(())
}

// ===========================================================================
// Pathspec partial reset (`git reset [<tree-ish>] -- <paths>`)
// ===========================================================================

fn reset_pathspec(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    options: &ResetOptions,
    pathspec: &Pathspec,
) -> Result<()> {
    if options.kind != ResetKind::Mixed {
        return Err(Error::Refused(
            "Cannot do partial --soft/--hard/--merge/--keep reset with paths.".to_string(),
        ));
    }
    if repo.is_bare() && repo.work_tree().is_none() {
        return Err(Error::Refused(
            "mixed reset is not allowed in a bare repository".to_string(),
        ));
    }

    // Target tree: explicit `options.target` (commit, tag, or tree) or HEAD (empty if unborn).
    let target_leaves = match options.target {
        Some(ref id) => {
            let tree_id = peel_to_tree_id(odb, id)?;
            flatten_tree(odb, &tree_id)?
        }
        None => match refs.resolve("HEAD")? {
            Some(head_id) => {
                let tree_id = peel_to_tree_id(odb, &head_id)?;
                flatten_tree(odb, &tree_id)?
            }
            None => BTreeMap::new(),
        },
    };

    // Snapshot existing stage-0 entries for stat-cache preservation when unchanged.
    let old_stage0: BTreeMap<Vec<u8>, IndexEntry> = index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| (e.path().to_vec(), e.clone()))
        .collect();

    // Remove all existing entries (including conflict stages 1..3) matching pathspec.
    let to_remove: Vec<Vec<u8>> = index
        .entries()
        .iter()
        .map(|e| e.path().to_vec())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .filter(|p| pathspec.matches(p, false))
        .collect();

    let mut next_index = index.clone();
    for path in to_remove {
        next_index.remove(&path, None);
    }

    // Insert stage-0 entries from target tree matching pathspec (preserving stat cache and
    // index flags matching upstream Git 2.39.5).
    for (path, leaf) in &target_leaves {
        if !pathspec.matches(path, false) {
            continue;
        }
        let mode = leaf.mode.to_octal();
        let old_entry = old_stage0.get(path);
        let same_as_old = old_entry.is_some_and(|oe| oe.mode() == mode && *oe.id() == leaf.oid);
        let stat = if same_as_old {
            *old_entry.unwrap().stat()
        } else {
            StatData::default()
        };
        let flags = preserved_reset_flags(old_entry, same_as_old);
        next_index.insert(IndexEntry::new(
            stat,
            mode,
            leaf.oid,
            0,
            path.clone(),
            flags,
        ));
    }

    persist_index(repo, &next_index, index)?;
    Ok(())
}

// ===========================================================================
// Mixed / Hard / Merge / Keep execution
// ===========================================================================

/// Builds the reset index for `ResetKind::Mixed`: replaces index with `target_leaves` at stage 0,
/// preserving `StatData` and flags matching upstream Git 2.39.5.
fn build_mixed_index(old_index: &Index, target_leaves: &BTreeMap<Vec<u8>, TreeLeaf>) -> Index {
    let old_stage0: BTreeMap<&[u8], &IndexEntry> = old_index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| (e.path(), e))
        .collect();

    let mut next = Index::new();
    for (path, leaf) in target_leaves {
        let mode = leaf.mode.to_octal();
        let old_entry = old_stage0.get(path.as_slice()).copied();
        let same_as_old = old_entry.is_some_and(|oe| oe.mode() == mode && *oe.id() == leaf.oid);
        let stat = if same_as_old {
            *old_entry.unwrap().stat()
        } else {
            StatData::default()
        };
        let flags = preserved_reset_flags(old_entry, same_as_old);
        next.insert(IndexEntry::new(
            stat,
            mode,
            leaf.oid,
            0,
            path.clone(),
            flags,
        ));
    }
    next
}

/// Applies `ResetKind::Hard`: validates flagged (`skip-worktree`/`assume-unchanged`) dirty
/// transitions, removes obsolete tracked paths, handles D/F transitions (including forceful
/// removal of obstructing untracked files/directories at target paths), writes changed or dirty
/// target files (keeping `skip-worktree` files untouched when unchanged in target), preserves
/// stat cache and flags matching upstream Git 2.39.5, and persists `.git/index`.
fn apply_hard_reset(
    repo: &RepoPaths,
    work_tree: &Path,
    odb: &Odb,
    index: &mut Index,
    target_leaves: &BTreeMap<Vec<u8>, TreeLeaf>,
) -> Result<()> {
    let old_stage0: BTreeMap<Vec<u8>, IndexEntry> = index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| (e.path().to_vec(), e.clone()))
        .collect();
    let old_all_paths: BTreeSet<Vec<u8>> = index
        .entries()
        .iter()
        .map(|e| e.path().to_vec())
        .collect();

    // Step 0: Upstream Git 2.39.5's `oneway_merge` refuses `reset --hard` when an entry marked
    // `assume-unchanged` or `skip-worktree` is modified/removed in `target_leaves` AND has local
    // modifications on disk. Validate before mutating anything on disk.
    for (rel, oe) in &old_stage0 {
        if !(oe.flags().assume_unchanged() || oe.flags().skip_worktree()) {
            continue;
        }
        let same_as_target = target_leaves
            .get(rel)
            .is_some_and(|leaf| leaf.mode.to_octal() == oe.mode() && leaf.oid == *oe.id());
        if !same_as_target {
            match worktree_entry_state(work_tree, index, oe)? {
                WorktreeEntryState::Modified | WorktreeEntryState::TypeChanged => {
                    return Err(Error::Refused(format!(
                        "Entry '{}' not uptodate. Cannot merge.",
                        String::from_utf8_lossy(rel)
                    )));
                }
                WorktreeEntryState::Clean
                | WorktreeEntryState::Missing
                | WorktreeEntryState::ReplacedByDir => {}
            }
        }
    }

    // Step 1: Remove previously tracked paths absent from `target_leaves`, deepest first.
    let mut to_remove: Vec<Vec<u8>> = old_all_paths
        .into_iter()
        .filter(|p| !target_leaves.contains_key(p))
        .collect();
    sort_deepest_first(&mut to_remove);

    for rel in &to_remove {
        let fs_path = join_repo_path(work_tree, rel)?;
        match fs::symlink_metadata(&fs_path) {
            Ok(meta) => {
                if meta.is_dir() {
                    let _ = fs::remove_dir(&fs_path);
                } else {
                    fs::remove_file(&fs_path)?;
                }
                prune_empty_parent_dirs(work_tree, &fs_path);
            }
            Err(e) if is_missing_error(&e) => {}
            Err(e) => return Err(Error::Io(e)),
        }
    }

    // Step 2: Materialize target entries (skipping `skip-worktree` unchanged files and clean
    // unchanged files, while overwriting modified `assume-unchanged` files) and build next index.
    let mut next_index = Index::new();
    for (rel, leaf) in target_leaves {
        let mode = leaf.mode.to_octal();
        let fs_path = join_repo_path(work_tree, rel)?;
        let old_entry = old_stage0.get(rel);
        let same_as_old = old_entry.is_some_and(|oe| oe.mode() == mode && *oe.id() == leaf.oid);

        let skip_untouched = same_as_old && old_entry.unwrap().flags().skip_worktree();
        let keep_existing = if skip_untouched {
            true
        } else if same_as_old {
            let oe = old_entry.unwrap();
            worktree_entry_state(work_tree, index, oe)? == WorktreeEntryState::Clean
        } else {
            false
        };

        let stat = if skip_untouched {
            *old_entry.unwrap().stat()
        } else if keep_existing {
            if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                StatData::from_metadata(&meta)
            } else {
                *old_entry.unwrap().stat()
            }
        } else {
            clear_obstructing_ancestors_force(work_tree, rel)?;
            materialize_leaf_force(odb, &fs_path, *leaf)?;
            match fs::symlink_metadata(&fs_path) {
                Ok(meta) => StatData::from_metadata(&meta),
                Err(_) => StatData::default(),
            }
        };

        let flags = preserved_reset_flags(old_entry, same_as_old);
        next_index.insert(IndexEntry::new(
            stat,
            mode,
            leaf.oid,
            0,
            rel.clone(),
            flags,
        ));
    }

    persist_index(repo, &next_index, index)?;
    Ok(())
}

/// Applies `ResetKind::Merge` (`is_keep == false`) or `ResetKind::Keep` (`is_keep == true`).
///
/// Exact upstream `unpack-trees` semantics (`reset --merge` vs `reset --keep`):
/// - `ResetKind::Merge` (`is_keep == false`):
///   - Unmerged index entries are always reset to `target` (updated/removed in worktree).
///   - Stage-0 entry matching `target` (`I == T`): preserved untouched in index and worktree (keeps
///     any unstaged local edits on paths unchanged across the reset).
///   - Stage-0 entry differing from `target` (`I != T`):
///     - If worktree is dirty relative to `I` (`Modified`, `TypeChanged`, or obstructing dir with
///       unignored files), REFUSE (`Entry '<path>' not uptodate. Cannot merge.`).
///     - Otherwise update/remove in worktree and reset index to `T` (note: staged changes with a
///       clean worktree ARE discarded in `--merge`).
///   - Path only in `target` (absent from index):
///     - Refuse if an unignored untracked file or non-empty unignored directory exists at `path`
///       (or an unignored file obstructs an ancestor directory).
///     - Otherwise materialize from `target`.
/// - `ResetKind::Keep` (`is_keep == true`):
///   - Unmerged index is already rejected before reaching here.
///   - For each path in `H ∪ I ∪ T`:
///     - If `H == T` (target did not change this path relative to `HEAD`):
///       - Keep the worktree untouched!
///       - Reset index entry to `T` (so staged changes become unstaged local edits, staged new
///         files become untracked files, staged deletions remain deleted on disk if deleted).
///     - If `H != T` (target changed, added, or removed this path relative to `HEAD`):
///       - If `I == T`: index already matches target; preserve worktree (including local edits)
///         and keep index entry at `T`.
///       - Else if `I != H` (staged change on a path that target also changes):
///         REFUSE (`Entry '<path>' would be overwritten by merge. Cannot merge.`).
///       - Else (`I == H` and `H != T`):
///         - If `I` exists and worktree is dirty relative to `I` (`Modified`, `TypeChanged`, or
///           obstructing dir with unignored files), REFUSE (`Entry '<path>' not uptodate. Cannot merge.`).
///         - If `I` is absent and `T` is present, refuse if an unignored untracked file/directory
///           obstructs `path` or any ancestor component.
///         - Otherwise update (if `T` present) or remove (if `T` absent) in worktree, and set
///           index to `T`.
fn apply_merge_or_keep_reset(
    repo: &RepoPaths,
    work_tree: &Path,
    odb: &Odb,
    index: &mut Index,
    head_leaves: &BTreeMap<Vec<u8>, TreeLeaf>,
    target_leaves: &BTreeMap<Vec<u8>, TreeLeaf>,
    is_keep: bool,
) -> Result<()> {
    let mut old_stage0: BTreeMap<Vec<u8>, IndexEntry> = BTreeMap::new();
    let mut unmerged_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut all_paths: BTreeSet<Vec<u8>> = BTreeSet::new();

    for entry in index.entries() {
        all_paths.insert(entry.path().to_vec());
        if entry.stage() == 0 {
            old_stage0.insert(entry.path().to_vec(), entry.clone());
        } else {
            unmerged_paths.insert(entry.path().to_vec());
        }
    }
    for p in head_leaves.keys() {
        all_paths.insert(p.clone());
    }
    for p in target_leaves.keys() {
        all_paths.insert(p.clone());
    }

    let mut to_remove: Vec<Vec<u8>> = Vec::new();
    let mut to_write: Vec<(Vec<u8>, TreeLeaf)> = Vec::new();
    let mut preserve_stat: BTreeMap<Vec<u8>, StatData> = BTreeMap::new();

    // Phase 1: Classify every path and perform worktree/staged safety checks.
    for path in &all_paths {
        let h = head_leaves.get(path).copied();
        let t = target_leaves.get(path).copied();
        let i_entry = old_stage0.get(path);
        let i_leaf = i_entry.and_then(entry_as_leaf);
        let is_unmerged = unmerged_paths.contains(path);

        if is_keep {
            // `reset --keep`
            if h == t {
                // Path unchanged between HEAD and target: preserve worktree untouched!
                // If index already matched T, preserve its stat cache too.
                if let (Some(ie), Some(tl)) = (i_entry, t) {
                    if i_leaf == Some(tl) {
                        preserve_stat.insert(path.clone(), *ie.stat());
                    }
                }
                continue;
            }

            // H != T: target modifies, adds, or deletes this path.
            if i_leaf == t {
                // Index already matches target (e.g. both absent, or staged identical to T):
                // leave worktree untouched (even if locally edited).
                if let (Some(ie), Some(_)) = (i_entry, t) {
                    preserve_stat.insert(path.clone(), *ie.stat());
                }
                continue;
            }

            if i_leaf != h {
                // Staged change (including staged add/delete/modify) on a path that H->T changes.
                return Err(Error::Refused(format!(
                    "Entry '{}' would be overwritten by merge. Cannot merge.",
                    String::from_utf8_lossy(path)
                )));
            }

            // Here: I == H and H != T.
            if let Some(ie) = i_entry {
                match worktree_entry_state(work_tree, index, ie)? {
                    WorktreeEntryState::Modified | WorktreeEntryState::TypeChanged => {
                        return Err(Error::Refused(format!(
                            "Entry '{}' not uptodate. Cannot merge.",
                            String::from_utf8_lossy(path)
                        )));
                    }
                    WorktreeEntryState::Clean
                    | WorktreeEntryState::Missing
                    | WorktreeEntryState::ReplacedByDir => {}
                }
            }

            match t {
                Some(tl) => to_write.push((path.clone(), tl)),
                None => to_remove.push(path.clone()),
            }
        } else {
            // `reset --merge`
            if is_unmerged {
                // Unmerged entries are always cleared and reset to target in worktree.
                match t {
                    Some(tl) => to_write.push((path.clone(), tl)),
                    None => to_remove.push(path.clone()),
                }
                continue;
            }

            if i_leaf == t {
                // Index matches target (or both absent): preserve worktree untouched (including
                // any local unstaged edits).
                if let (Some(ie), Some(_)) = (i_entry, t) {
                    preserve_stat.insert(path.clone(), *ie.stat());
                }
                continue;
            }

            // I != T (note: includes staged changes even if H == T, staged adds, staged deletes,
            // and normal H != T transitions).
            if let Some(ie) = i_entry {
                match worktree_entry_state(work_tree, index, ie)? {
                    WorktreeEntryState::Modified | WorktreeEntryState::TypeChanged => {
                        return Err(Error::Refused(format!(
                            "Entry '{}' not uptodate. Cannot merge.",
                            String::from_utf8_lossy(path)
                        )));
                    }
                    WorktreeEntryState::Clean
                    | WorktreeEntryState::Missing
                    | WorktreeEntryState::ReplacedByDir => {}
                }
            }

            match t {
                Some(tl) => to_write.push((path.clone(), tl)),
                None => {
                    if i_entry.is_some() {
                        to_remove.push(path.clone());
                    }
                }
            }
        }
    }

    // Phase 2: Check obstructing untracked files/directories and D/F collisions before mutating
    // anything on disk.
    let removed_set: HashSet<&[u8]> = to_remove.iter().map(|p| p.as_slice()).collect();
    let mut base_ignore: Option<IgnoreStack> = None;

    // 2a. Check tracked files being removed that were replaced by directories containing
    //     unremoved unignored files.
    for path in &to_remove {
        if let Some(ie) = old_stage0.get(path) {
            if !ie.is_gitlink() {
                let fs_path = join_repo_path(work_tree, path)?;
                if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                    if meta.is_dir() {
                        let ignore = get_or_load_base_ignore(repo, &mut base_ignore);
                        if dir_has_unremoved_unignored_files(work_tree, path, &removed_set, ignore)
                        {
                            return Err(Error::Refused(format!(
                                "Updating directory '{}' would lose untracked files in it.",
                                String::from_utf8_lossy(path)
                            )));
                        }
                    }
                }
            }
        }
    }

    // 2b. Check target files being materialized for untracked/obstructing files or dirs and
    //     obstructing ancestor files.
    for (path, leaf) in &to_write {
        let fs_path = join_repo_path(work_tree, path)?;
        let was_tracked = old_stage0.contains_key(path) || unmerged_paths.contains(path);

        if !was_tracked {
            if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                let ignore = get_or_load_base_ignore(repo, &mut base_ignore);
                if !meta.is_dir() {
                    if !is_path_ignored(work_tree, path, false, ignore) {
                        return Err(Error::Refused(format!(
                            "Untracked working tree file '{}' would be overwritten by merge.",
                            String::from_utf8_lossy(path)
                        )));
                    }
                } else if leaf.mode != FileMode::Gitlink
                    && dir_has_unremoved_unignored_files(work_tree, path, &removed_set, ignore)
                {
                    return Err(Error::Refused(format!(
                        "Untracked working tree directory '{}' would be overwritten by merge.",
                        String::from_utf8_lossy(path)
                    )));
                }
            }
        } else if leaf.mode != FileMode::Gitlink {
            if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                if meta.is_dir() {
                    let ignore = get_or_load_base_ignore(repo, &mut base_ignore);
                    if dir_has_unremoved_unignored_files(work_tree, path, &removed_set, ignore) {
                        return Err(Error::Refused(format!(
                            "Untracked working tree directory '{}' would be overwritten by merge.",
                            String::from_utf8_lossy(path)
                        )));
                    }
                }
            }
        }

        // Check ancestor directory components for obstructing files (D/F transition).
        for (idx, &b) in path.iter().enumerate() {
            if b == b'/' {
                let anc = &path[..idx];
                if removed_set.contains(anc) {
                    continue;
                }
                let anc_fs = join_repo_path(work_tree, anc)?;
                if let Ok(meta) = fs::symlink_metadata(&anc_fs) {
                    if !meta.is_dir() {
                        let is_ignored_untracked =
                            if old_stage0.contains_key(anc) || unmerged_paths.contains(anc) {
                                false
                            } else {
                                let ignore = get_or_load_base_ignore(repo, &mut base_ignore);
                                is_path_ignored(work_tree, anc, false, ignore)
                            };
                        if !is_ignored_untracked {
                            return Err(Error::Refused(format!(
                                "Untracked or modified file '{}' blocks directory creation for '{}'.",
                                String::from_utf8_lossy(anc),
                                String::from_utf8_lossy(path)
                            )));
                        }
                    }
                }
            }
        }
    }

    // Phase 3: Apply worktree removals deepest-first, then write target files, then write index.
    sort_deepest_first(&mut to_remove);
    for rel in &to_remove {
        let fs_path = join_repo_path(work_tree, rel)?;
        match fs::symlink_metadata(&fs_path) {
            Ok(meta) => {
                if meta.is_dir() {
                    let _ = fs::remove_dir(&fs_path);
                } else {
                    fs::remove_file(&fs_path)?;
                }
                prune_empty_parent_dirs(work_tree, &fs_path);
            }
            Err(e) if is_missing_error(&e) => {}
            Err(e) => return Err(Error::Io(e)),
        }
    }

    let mut fresh_stats: BTreeMap<Vec<u8>, StatData> = BTreeMap::new();
    for (rel, leaf) in &to_write {
        let fs_path = join_repo_path(work_tree, rel)?;
        clear_obstructing_ancestors_force(work_tree, rel)?;
        materialize_leaf_force(odb, &fs_path, *leaf)?;
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            fresh_stats.insert(rel.clone(), StatData::from_metadata(&meta));
        }
    }

    let mut next_index = Index::new();
    for (path, leaf) in target_leaves {
        let mode = leaf.mode.to_octal();
        let old_entry = old_stage0.get(path);
        let same_as_old = old_entry.is_some_and(|oe| oe.mode() == mode && *oe.id() == leaf.oid);
        let stat = fresh_stats
            .get(path)
            .or_else(|| preserve_stat.get(path))
            .copied()
            .unwrap_or_default();
        let flags = preserved_reset_flags(old_entry, same_as_old);
        next_index.insert(IndexEntry::new(
            stat,
            mode,
            leaf.oid,
            0,
            path.clone(),
            flags,
        ));
    }

    persist_index(repo, &next_index, index)?;
    Ok(())
}

// ===========================================================================
// HEAD, ORIG_HEAD, state files, and index persistence helpers
// ===========================================================================

fn move_head(refs: &RefStore, head: &Head, new_oid: &ObjectId, log_msg: &str) -> Result<()> {
    match head {
        Head::Attached { .. } | Head::Unborn { .. } => {
            // `refs.update("HEAD", ...)` dereferences symbolic `HEAD` -> `refs/heads/<branch>`
            // and appends the reflog entry to BOTH the branch and `HEAD` atomically.
            let head_ref = RefName::new("HEAD")?;
            refs.update(&head_ref, new_oid, None, Some(log_msg))?;
        }
        Head::Detached { .. } => {
            let head_ref = RefName::new("HEAD")?;
            refs.update_no_deref(&head_ref, new_oid, None, Some(log_msg))?;
        }
    }
    Ok(())
}

fn write_orig_head(repo: &RepoPaths, orig_head: &ObjectId) -> Result<()> {
    let path = repo.git_dir().join("ORIG_HEAD");
    let mut buf = orig_head.to_hex();
    buf.push('\n');
    let mut lock = LockFile::acquire(&path)?;
    lock.write_all(buf.as_bytes())?;
    lock.commit()?;
    Ok(())
}

fn clear_reset_state(repo: &RepoPaths) -> Result<()> {
    clear_merge_state(repo)?;
    let git_dir = repo.git_dir();
    for name in RESET_EXTRA_STATE_FILES {
        let p = git_dir.join(name);
        match fs::remove_file(&p) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(Error::Io(e)),
        }
    }
    Ok(())
}

fn persist_index(repo: &RepoPaths, next_index: &Index, out_index: &mut Index) -> Result<()> {
    let mut written = next_index.clone();
    written.write_and_update_mtime(&repo.index_path(), &IndexWriteOptions::default())?;
    *out_index = written;
    Ok(())
}

// ===========================================================================
// Object / Tree / Worktree helpers
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TreeLeaf {
    mode: FileMode,
    oid: ObjectId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorktreeEntryState {
    Clean,
    Missing,
    Modified,
    TypeChanged,
    ReplacedByDir,
}

fn entry_as_leaf(entry: &IndexEntry) -> Option<TreeLeaf> {
    let mode = FileMode::from_octal(entry.mode())?;
    Some(TreeLeaf {
        mode,
        oid: *entry.id(),
    })
}

fn peel_to_commit_id(odb: &Odb, id: &ObjectId) -> Result<ObjectId> {
    peel(odb, id, ObjectKind::Commit)?
        .ok_or_else(|| Error::Refused(format!("object {} is not a commit", id.to_hex())))
}

fn peel_to_tree_id(odb: &Odb, id: &ObjectId) -> Result<ObjectId> {
    peel(odb, id, ObjectKind::Tree)?
        .ok_or_else(|| Error::Refused(format!("object {} is not a tree-ish", id.to_hex())))
}

fn commit_tree_id(odb: &Odb, commit_id: &ObjectId) -> Result<ObjectId> {
    let obj = odb
        .read(commit_id)?
        .ok_or_else(|| Error::Other(format!("missing commit {}", commit_id.to_hex())))?;
    if obj.kind() != ObjectKind::Commit {
        return Err(Error::Refused(format!(
            "object {} is not a commit",
            commit_id.to_hex()
        )));
    }
    let commit = Commit::parse(obj.data())?;
    Ok(*commit.tree())
}

fn load_optional_commit_leaves(
    odb: &Odb,
    oid: Option<ObjectId>,
) -> Result<BTreeMap<Vec<u8>, TreeLeaf>> {
    match oid {
        Some(id) => {
            let tree_id = commit_tree_id(odb, &id)?;
            flatten_tree(odb, &tree_id)
        }
        None => Ok(BTreeMap::new()),
    }
}

fn flatten_tree(odb: &Odb, tree_id: &ObjectId) -> Result<BTreeMap<Vec<u8>, TreeLeaf>> {
    let mut out = BTreeMap::new();
    let mut prefix = Vec::new();
    flatten_tree_rec(odb, tree_id, &mut prefix, &mut out)?;
    Ok(out)
}

fn flatten_tree_rec(
    odb: &Odb,
    tree_id: &ObjectId,
    prefix: &mut Vec<u8>,
    out: &mut BTreeMap<Vec<u8>, TreeLeaf>,
) -> Result<()> {
    let obj = odb
        .read(tree_id)?
        .ok_or_else(|| Error::Other(format!("missing tree {}", tree_id.to_hex())))?;
    if obj.kind() != ObjectKind::Tree {
        return Err(Error::Other(format!(
            "expected tree object, got {} for {}",
            obj.kind().as_str(),
            tree_id.to_hex()
        )));
    }
    let tree = Tree::parse(obj.data())?;
    let base_len = prefix.len();
    for entry in tree.entries() {
        prefix.truncate(base_len);
        if base_len > 0 {
            prefix.push(b'/');
        }
        prefix.extend_from_slice(entry.name());
        if entry.mode() == FileMode::Tree {
            flatten_tree_rec(odb, entry.id(), prefix, out)?;
        } else {
            out.insert(
                prefix.clone(),
                TreeLeaf {
                    mode: entry.mode(),
                    oid: *entry.id(),
                },
            );
        }
    }
    prefix.truncate(base_len);
    Ok(())
}

/// Preserves index flags across a reset transition matching upstream Git 2.39.5:
/// - `skip_worktree` is always preserved when the path remains present in the target tree.
/// - `assume_unchanged` is preserved only when `(mode, oid)` did not change across the reset.
fn preserved_reset_flags(old_entry: Option<&IndexEntry>, same_as_old: bool) -> EntryFlags {
    let mut flags = EntryFlags::new();
    if let Some(oe) = old_entry {
        if oe.flags().skip_worktree() {
            flags.set_skip_worktree(true);
        }
        if same_as_old && oe.flags().assume_unchanged() {
            flags.set_assume_unchanged(true);
        }
    }
    flags
}

fn worktree_entry_state(
    work_tree: &Path,
    index: &Index,
    entry: &IndexEntry,
) -> Result<WorktreeEntryState> {
    let fs_path = join_repo_path(work_tree, entry.path())?;
    let meta = match fs::symlink_metadata(&fs_path) {
        Ok(m) => m,
        Err(e) if is_missing_error(&e) => return Ok(WorktreeEntryState::Missing),
        Err(e) => return Err(Error::Io(e)),
    };

    let entry_mode = entry.mode();
    if entry_mode == 0o160000 {
        return if meta.is_dir() {
            Ok(WorktreeEntryState::Clean)
        } else {
            Ok(WorktreeEntryState::TypeChanged)
        };
    }

    if meta.is_dir() {
        return Ok(WorktreeEntryState::ReplacedByDir);
    }

    let Some(disk_mode) = canonical_mode_from_metadata(&meta) else {
        return Ok(WorktreeEntryState::TypeChanged);
    };

    if (disk_mode & 0o170000) != (entry_mode & 0o170000) {
        return Ok(WorktreeEntryState::TypeChanged);
    }

    if disk_mode != entry_mode {
        return Ok(WorktreeEntryState::Modified);
    }

    let disk_stat = StatData::from_metadata(&meta);
    if !entry.stat().is_zero() && !index.is_entry_racy(entry) && entry.stat().matches(&disk_stat) {
        return Ok(WorktreeEntryState::Clean);
    }

    let content = if entry_mode == 0o120000 {
        let target = fs::read_link(&fs_path)?;
        path_to_bytes(&target)
    } else {
        fs::read(&fs_path)?
    };
    let blob_id = hash_object(ObjectKind::Blob, &content);
    if blob_id == *entry.id() {
        Ok(WorktreeEntryState::Clean)
    } else {
        Ok(WorktreeEntryState::Modified)
    }
}

fn require_work_tree(repo: &RepoPaths) -> Result<&Path> {
    repo.work_tree()
        .ok_or_else(|| Error::Refused("this operation must be run in a work tree".to_string()))
}

fn read_blob_bytes(odb: &Odb, oid: &ObjectId) -> Result<Vec<u8>> {
    let obj = odb
        .read(oid)?
        .ok_or_else(|| Error::Other(format!("missing blob {}", oid.to_hex())))?;
    if obj.kind() != ObjectKind::Blob {
        return Err(Error::Other(format!(
            "expected blob {}, got {}",
            oid.to_hex(),
            obj.kind().as_str()
        )));
    }
    Ok(obj.into_data())
}

fn clear_obstructing_ancestors_force(work_tree: &Path, rel: &[u8]) -> Result<()> {
    for (idx, &b) in rel.iter().enumerate() {
        if b == b'/' {
            let anc = &rel[..idx];
            let anc_fs = join_repo_path(work_tree, anc)?;
            match fs::symlink_metadata(&anc_fs) {
                Ok(meta) if !meta.is_dir() => {
                    fs::remove_file(&anc_fs)?;
                }
                Ok(_) => {}
                Err(e) if is_missing_error(&e) => {}
                Err(e) => return Err(Error::Io(e)),
            }
        }
    }
    Ok(())
}

fn materialize_leaf_force(odb: &Odb, fs_path: &Path, leaf: TreeLeaf) -> Result<()> {
    if let Some(parent) = fs_path.parent() {
        fs::create_dir_all(parent)?;
    }

    match leaf.mode {
        FileMode::Gitlink => {
            match fs::symlink_metadata(fs_path) {
                Ok(meta) if meta.is_dir() => {}
                Ok(_) => {
                    fs::remove_file(fs_path)?;
                    fs::create_dir_all(fs_path)?;
                }
                Err(e) if is_missing_error(&e) => {
                    fs::create_dir_all(fs_path)?;
                }
                Err(e) => return Err(Error::Io(e)),
            }
            Ok(())
        }
        FileMode::Symlink => {
            remove_target_force(fs_path)?;
            let target_bytes = read_blob_bytes(odb, &leaf.oid)?;
            create_symlink(&target_bytes, fs_path)?;
            Ok(())
        }
        FileMode::Regular | FileMode::Executable => {
            remove_target_force(fs_path)?;
            let data = read_blob_bytes(odb, &leaf.oid)?;
            fs::write(fs_path, &data)?;
            set_file_mode(fs_path, leaf.mode == FileMode::Executable)?;
            Ok(())
        }
        FileMode::Tree => Err(Error::Other(
            "unexpected tree entry during reset materialization".to_string(),
        )),
    }
}

fn remove_target_force(fs_path: &Path) -> Result<()> {
    match fs::symlink_metadata(fs_path) {
        Ok(meta) => {
            if meta.is_dir() {
                fs::remove_dir_all(fs_path)?;
            } else {
                fs::remove_file(fs_path)?;
            }
            Ok(())
        }
        Err(e) if is_missing_error(&e) => Ok(()),
        Err(e) => Err(Error::Io(e)),
    }
}

fn prune_empty_parent_dirs(work_tree: &Path, fs_path: &Path) {
    let mut cur = fs_path.parent();
    while let Some(dir) = cur {
        if dir == work_tree || !dir.starts_with(work_tree) {
            break;
        }
        if fs::remove_dir(dir).is_err() {
            break;
        }
        cur = dir.parent();
    }
}

fn sort_deepest_first(paths: &mut [Vec<u8>]) {
    paths.sort_by(|a, b| {
        let da = a.iter().filter(|&&c| c == b'/').count();
        let db = b.iter().filter(|&&c| c == b'/').count();
        db.cmp(&da).then_with(|| a.cmp(b))
    });
}

fn get_or_load_base_ignore<'a>(
    repo: &RepoPaths,
    slot: &'a mut Option<IgnoreStack>,
) -> &'a IgnoreStack {
    slot.get_or_insert_with(|| {
        if let Ok(cfg) = Config::load(repo.git_dir()) {
            if let Ok(stack) = IgnoreStack::load_repo_defaults(repo, &cfg) {
                return stack;
            }
        }
        let mut stack = IgnoreStack::new();
        let info_exclude = repo.common_dir().join("info/exclude");
        let _ = stack.add_file(Path::new(""), &info_exclude);
        stack
    })
}

fn is_path_ignored(work_tree: &Path, rel: &[u8], is_dir: bool, base: &IgnoreStack) -> bool {
    let mut stack = base.clone();
    let root_ignore = work_tree.join(".gitignore");
    if root_ignore.is_file() {
        let _ = stack.add_file(Path::new(""), &root_ignore);
    }
    let mut prefix = Vec::new();
    for (idx, &b) in rel.iter().enumerate() {
        if b == b'/' {
            prefix.clear();
            prefix.extend_from_slice(&rel[..idx]);
            let dir_path = bytes_to_path(&prefix);
            let gi = work_tree.join(&dir_path).join(".gitignore");
            if gi.is_file() {
                let _ = stack.add_file(&dir_path, &gi);
            }
        }
    }
    stack.is_ignored(rel, is_dir)
}

fn dir_has_unremoved_unignored_files(
    work_tree: &Path,
    dir_rel: &[u8],
    removed_set: &HashSet<&[u8]>,
    base_ignore: &IgnoreStack,
) -> bool {
    let Ok(fs_dir) = join_repo_path(work_tree, dir_rel) else {
        return true;
    };
    let Ok(rd) = fs::read_dir(&fs_dir) else {
        return false;
    };
    for ent in rd.flatten() {
        let name = ent.file_name();
        if name == ".git" {
            return true;
        }
        let mut child_rel = dir_rel.to_vec();
        if !child_rel.is_empty() {
            child_rel.push(b'/');
        }
        child_rel.extend_from_slice(&os_str_to_bytes(&name));
        let Ok(meta) = fs::symlink_metadata(ent.path()) else {
            continue;
        };
        if meta.is_dir() {
            if dir_has_unremoved_unignored_files(work_tree, &child_rel, removed_set, base_ignore) {
                return true;
            }
        } else {
            if removed_set.contains(child_rel.as_slice()) {
                continue;
            }
            if !is_path_ignored(work_tree, &child_rel, false, base_ignore) {
                return true;
            }
        }
    }
    false
}

fn join_repo_path(work_tree: &Path, rel: &[u8]) -> Result<PathBuf> {
    let rel_path = bytes_to_path(rel);
    if rel_path.is_absolute() {
        return Err(Error::Refused(format!(
            "refusing to touch absolute path '{}'",
            String::from_utf8_lossy(rel)
        )));
    }
    for comp in rel_path.components() {
        match comp {
            Component::Normal(name) => {
                if name == ".git" {
                    return Err(Error::Refused(format!(
                        "refusing to touch path inside '.git': '{}'",
                        String::from_utf8_lossy(rel)
                    )));
                }
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(Error::Refused(format!(
                    "refusing to touch invalid path '{}'",
                    String::from_utf8_lossy(rel)
                )));
            }
            Component::CurDir => {}
        }
    }
    Ok(work_tree.join(rel_path))
}

fn is_missing_error(e: &io::Error) -> bool {
    e.kind() == io::ErrorKind::NotFound || e.kind() == io::ErrorKind::NotADirectory
}

#[cfg(unix)]
fn bytes_to_path(bytes: &[u8]) -> PathBuf {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    PathBuf::from(OsStr::from_bytes(bytes))
}

#[cfg(not(unix))]
fn bytes_to_path(bytes: &[u8]) -> PathBuf {
    PathBuf::from(String::from_utf8_lossy(bytes).into_owned())
}

#[cfg(unix)]
fn path_to_bytes(path: &Path) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt;
    path.as_os_str().as_bytes().to_vec()
}

#[cfg(not(unix))]
fn path_to_bytes(path: &Path) -> Vec<u8> {
    path.to_string_lossy().into_owned().into_bytes()
}

#[cfg(unix)]
fn os_str_to_bytes(s: &std::ffi::OsStr) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt;
    s.as_bytes().to_vec()
}

#[cfg(not(unix))]
fn os_str_to_bytes(s: &std::ffi::OsStr) -> Vec<u8> {
    s.to_string_lossy().into_owned().into_bytes()
}

#[cfg(unix)]
fn create_symlink(target_bytes: &[u8], link_path: &Path) -> Result<()> {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::symlink;
    symlink(OsStr::from_bytes(target_bytes), link_path)?;
    Ok(())
}

#[cfg(not(unix))]
fn create_symlink(target_bytes: &[u8], link_path: &Path) -> Result<()> {
    fs::write(link_path, target_bytes)?;
    Ok(())
}

#[cfg(unix)]
fn set_file_mode(path: &Path, executable: bool) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let mode = if executable { 0o755 } else { 0o644 };
    fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
    Ok(())
}

#[cfg(not(unix))]
fn set_file_mode(_path: &Path, _executable: bool) -> Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{Signature, Timestamp, TreeEntry};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestRepo {
        root: PathBuf,
        repo: RepoPaths,
        odb: Odb,
        refs: RefStore,
    }

    impl Drop for TestRepo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    impl TestRepo {
        fn new(label: &str) -> Self {
            let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "rgit-reset-test-{}-{}-{}",
                label,
                std::process::id(),
                id
            ));
            let _ = fs::remove_dir_all(&root);
            let git_dir = root.join(".git");
            fs::create_dir_all(git_dir.join("objects/info")).unwrap();
            fs::create_dir_all(git_dir.join("objects/pack")).unwrap();
            fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
            fs::create_dir_all(git_dir.join("refs/tags")).unwrap();
            fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();

            let repo = RepoPaths::from_git_dir(&git_dir, Some(root.clone())).unwrap();
            let odb = Odb::open_repo(&repo).unwrap();
            let refs = RefStore::open(&repo).unwrap();
            TestRepo {
                root,
                repo,
                odb,
                refs,
            }
        }

        fn write_blob(&self, data: &[u8]) -> ObjectId {
            self.odb.write(ObjectKind::Blob, data).unwrap()
        }

        fn write_tree_from_files(&self, files: &[(&str, &[u8], FileMode)]) -> ObjectId {
            // Build recursive tree map.
            #[derive(Default)]
            struct Dir {
                files: BTreeMap<String, (FileMode, ObjectId)>,
                dirs: BTreeMap<String, Dir>,
            }
            impl Dir {
                fn insert(&mut self, parts: &[&str], mode: FileMode, oid: ObjectId) {
                    if parts.len() == 1 {
                        self.files.insert(parts[0].to_string(), (mode, oid));
                    } else {
                        self.dirs
                            .entry(parts[0].to_string())
                            .or_default()
                            .insert(&parts[1..], mode, oid);
                    }
                }
                fn write(&self, odb: &Odb) -> ObjectId {
                    let mut tree = Tree::new();
                    for (name, (mode, oid)) in &self.files {
                        tree.insert(TreeEntry::new(*mode, name.as_bytes().to_vec(), *oid));
                    }
                    for (name, sub) in &self.dirs {
                        let sub_id = sub.write(odb);
                        tree.insert(TreeEntry::new(
                            FileMode::Tree,
                            name.as_bytes().to_vec(),
                            sub_id,
                        ));
                    }
                    odb.write(ObjectKind::Tree, &tree.serialize()).unwrap()
                }
            }

            let mut root = Dir::default();
            for &(path, data, mode) in files {
                let oid = self.write_blob(data);
                let parts: Vec<&str> = path.split('/').collect();
                root.insert(&parts, mode, oid);
            }
            root.write(&self.odb)
        }

        fn commit_files(
            &self,
            files: &[(&str, &[u8], FileMode)],
            parents: Vec<ObjectId>,
            msg: &str,
        ) -> (ObjectId, Index) {
            let tree_id = self.write_tree_from_files(files);
            let sig = Signature::new("Tester", "t@example.com", Timestamp::new(1_700_000_000, 0));
            let commit = Commit::new(tree_id, parents, sig.clone(), sig, Vec::new(), msg);
            let cid = self
                .odb
                .write(ObjectKind::Commit, &commit.serialize())
                .unwrap();

            // Update HEAD / branch and materialize worktree + index.
            let head_ref = RefName::new("HEAD").unwrap();
            self.refs.update(&head_ref, &cid, None, Some(msg)).unwrap();

            let leaves = flatten_tree(&self.odb, &tree_id).unwrap();
            let mut idx = if self.repo.index_path().exists() {
                Index::read(&self.repo.index_path()).unwrap()
            } else {
                Index::new()
            };
            apply_hard_reset(&self.repo, &self.root, &self.odb, &mut idx, &leaves).unwrap();
            (cid, idx)
        }
    }

    #[test]
    fn default_is_mixed() {
        let o = ResetOptions::default();
        assert_eq!(o.kind, ResetKind::Mixed);
        assert!(o.record_orig_head);
        assert!(o.target.is_none());
    }

    #[test]
    fn soft_reset_moves_head_preserves_index_and_worktree_and_refuses_during_merge() {
        let tr = TestRepo::new("soft");
        let (c1, _) = tr.commit_files(&[("a", b"v1\n", FileMode::Regular)], vec![], "c1");
        let (c2, mut idx) =
            tr.commit_files(&[("a", b"v2\n", FileMode::Regular)], vec![c1], "c2");

        // Refuse during active MERGE_HEAD.
        fs::write(tr.repo.git_dir().join("MERGE_HEAD"), format!("{}\n", c2.to_hex())).unwrap();
        let err = reset(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Soft,
                target: Some(c1),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(matches!(err, Error::Refused(_)));
        assert_eq!(tr.refs.resolve("HEAD").unwrap(), Some(c2));

        // Remove MERGE_HEAD, add CHERRY_PICK_HEAD; soft reset succeeds and clears CHERRY_PICK_HEAD.
        fs::remove_file(tr.repo.git_dir().join("MERGE_HEAD")).unwrap();
        fs::write(
            tr.repo.git_dir().join("CHERRY_PICK_HEAD"),
            format!("{}\n", c2.to_hex()),
        )
        .unwrap();

        let expected_v2_oid = *idx.get(b"a", 0).unwrap().id();
        reset_with_reflog_label(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Soft,
                target: Some(c1),
                ..Default::default()
            },
            Some("HEAD~1"),
        )
        .unwrap();

        assert_eq!(tr.refs.resolve("HEAD").unwrap(), Some(c1));
        assert_eq!(tr.refs.resolve("ORIG_HEAD").unwrap(), Some(c2));
        assert_eq!(*idx.get(b"a", 0).unwrap().id(), expected_v2_oid);
        assert_eq!(fs::read(tr.root.join("a")).unwrap(), b"v2\n");
        assert!(!tr.repo.git_dir().join("CHERRY_PICK_HEAD").exists());

        let head_log = tr.refs.reflog("HEAD").unwrap();
        assert_eq!(head_log.last().unwrap().message(), "reset: moving to HEAD~1");
        let branch_log = tr.refs.reflog("refs/heads/main").unwrap();
        assert_eq!(
            branch_log.last().unwrap().message(),
            "reset: moving to HEAD~1"
        );
    }

    #[test]
    fn mixed_reset_preserves_stat_cache_for_unchanged_and_clears_merge_state() {
        let tr = TestRepo::new("mixed");
        let (c1, _) = tr.commit_files(
            &[
                ("keep", b"same\n", FileMode::Regular),
                ("changed", b"v1\n", FileMode::Regular),
            ],
            vec![],
            "c1",
        );
        let (c2, mut idx) = tr.commit_files(
            &[
                ("keep", b"same\n", FileMode::Regular),
                ("changed", b"v2\n", FileMode::Regular),
            ],
            vec![c1],
            "c2",
        );

        let keep_stat_before = *idx.get(b"keep", 0).unwrap().stat();
        assert!(!keep_stat_before.is_zero());

        fs::write(tr.repo.git_dir().join("MERGE_HEAD"), format!("{}\n", c2.to_hex())).unwrap();
        fs::write(tr.repo.git_dir().join("MERGE_MSG"), b"merge msg\n").unwrap();

        reset(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Mixed,
                target: Some(c1),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(tr.refs.resolve("HEAD").unwrap(), Some(c1));
        assert_eq!(tr.refs.resolve("ORIG_HEAD").unwrap(), Some(c2));
        // `keep` stat preserved; `changed` reset to v1 in index while worktree keeps v2.
        assert_eq!(*idx.get(b"keep", 0).unwrap().stat(), keep_stat_before);
        assert_eq!(
            *idx.get(b"changed", 0).unwrap().id(),
            hash_object(ObjectKind::Blob, b"v1\n")
        );
        assert_eq!(fs::read(tr.root.join("changed")).unwrap(), b"v2\n");
        assert!(!tr.repo.git_dir().join("MERGE_HEAD").exists());
        assert!(!tr.repo.git_dir().join("MERGE_MSG").exists());
    }

    #[test]
    fn hard_reset_handles_df_transitions_and_unborn_head() {
        let tr = TestRepo::new("hard-df");
        // Unborn HEAD with staged entry: reset --hard clears index and removes tracked file.
        fs::write(tr.root.join("staged"), b"hello\n").unwrap();
        let mut unborn_idx = Index::new();
        unborn_idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            tr.write_blob(b"hello\n"),
            0,
            b"staged".to_vec(),
            EntryFlags::new(),
        ));
        unborn_idx
            .write(&tr.repo.index_path(), &IndexWriteOptions::default())
            .unwrap();
        reset(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut unborn_idx,
            &ResetOptions {
                kind: ResetKind::Hard,
                target: None,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(unborn_idx.entries().is_empty());
        assert!(!tr.root.join("staged").exists());

        // D/F transition: `foo` as file in c1 <-> `foo/bar` as dir+file in c2.
        let (c1, _) = tr.commit_files(&[("foo", b"file\n", FileMode::Regular)], vec![], "c1");
        let (c2, mut idx) =
            tr.commit_files(&[("foo/bar", b"nested\n", FileMode::Regular)], vec![c1], "c2");

        assert!(tr.root.join("foo/bar").is_file());
        reset(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Hard,
                target: Some(c1),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(tr.root.join("foo").is_file());
        assert_eq!(fs::read(tr.root.join("foo")).unwrap(), b"file\n");

        // Transition back to c2 (file -> dir).
        reset(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Hard,
                target: Some(c2),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(tr.root.join("foo/bar").is_file());
        assert_eq!(fs::read(tr.root.join("foo/bar")).unwrap(), b"nested\n");
    }

    #[test]
    fn merge_reset_preserves_untouched_edits_clears_unmerged_and_refuses_dirty_target_file() {
        let tr = TestRepo::new("merge-mode");
        let (c1, _) = tr.commit_files(
            &[
                ("a", b"v1\n", FileMode::Regular),
                ("b", b"same\n", FileMode::Regular),
            ],
            vec![],
            "c1",
        );
        let (c2, mut idx) = tr.commit_files(
            &[
                ("a", b"v2\n", FileMode::Regular),
                ("b", b"same\n", FileMode::Regular),
            ],
            vec![c1],
            "c2",
        );

        // Local edit on `b` (unchanged between c2 and c1) AND dirty `a` (changed): MUST REFUSE.
        fs::write(tr.root.join("b"), b"local_b\n").unwrap();
        fs::write(tr.root.join("a"), b"dirty_a\n").unwrap();
        let err = reset(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Merge,
                target: Some(c1),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(matches!(err, Error::Refused(_)));
        assert_eq!(tr.refs.resolve("HEAD").unwrap(), Some(c2));
        assert_eq!(fs::read(tr.root.join("a")).unwrap(), b"dirty_a\n");

        // Clean `a`, keep local edit on `b`: MUST SUCCEED and preserve `b`!
        fs::write(tr.root.join("a"), b"v2\n").unwrap();
        reset(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Merge,
                target: Some(c1),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(tr.refs.resolve("HEAD").unwrap(), Some(c1));
        assert_eq!(fs::read(tr.root.join("a")).unwrap(), b"v1\n");
        assert_eq!(fs::read(tr.root.join("b")).unwrap(), b"local_b\n");

        // Unmerged conflict entries on `a` are cleared by `reset --merge` while `b`'s local edit
        // is preserved.
        idx.remove(b"a", None);
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            tr.write_blob(b"base\n"),
            1,
            b"a".to_vec(),
            EntryFlags::new(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            tr.write_blob(b"ours\n"),
            2,
            b"a".to_vec(),
            EntryFlags::new(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            tr.write_blob(b"theirs\n"),
            3,
            b"a".to_vec(),
            EntryFlags::new(),
        ));
        fs::write(tr.root.join("a"), b"<<<< conflict\n").unwrap();
        fs::write(tr.repo.git_dir().join("MERGE_HEAD"), format!("{}\n", c2.to_hex())).unwrap();

        reset(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Merge,
                target: Some(c1),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!idx.has_conflicts());
        assert_eq!(fs::read(tr.root.join("a")).unwrap(), b"v1\n");
        assert_eq!(fs::read(tr.root.join("b")).unwrap(), b"local_b\n");
        assert!(!tr.repo.git_dir().join("MERGE_HEAD").exists());
    }

    #[test]
    fn keep_reset_guards_staged_dirty_and_unmerged_and_preserves_unchanged_edits() {
        let tr = TestRepo::new("keep-mode");
        let (c1, _) = tr.commit_files(
            &[
                ("a", b"v1\n", FileMode::Regular),
                ("b", b"same\n", FileMode::Regular),
            ],
            vec![],
            "c1",
        );
        let (c2, mut idx) = tr.commit_files(
            &[
                ("a", b"v2\n", FileMode::Regular),
                ("b", b"same\n", FileMode::Regular),
            ],
            vec![c1],
            "c2",
        );

        // 1. Refuse staged change on target-changed file `a`.
        let staged_oid = tr.write_blob(b"v3\n");
        fs::write(tr.root.join("a"), b"v3\n").unwrap();
        idx.insert(IndexEntry::new(
            StatData::from_metadata(&fs::symlink_metadata(tr.root.join("a")).unwrap()),
            0o100644,
            staged_oid,
            0,
            b"a".to_vec(),
            EntryFlags::new(),
        ));
        let err = reset(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Keep,
                target: Some(c1),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(matches!(err, Error::Refused(_)));
        assert_eq!(tr.refs.resolve("HEAD").unwrap(), Some(c2));

        // 2. Refuse unmerged index.
        idx.remove(b"a", None);
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            tr.write_blob(b"v2\n"),
            2,
            b"a".to_vec(),
            EntryFlags::new(),
        ));
        let err = reset(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Keep,
                target: Some(c1),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(matches!(err, Error::Refused(_)));

        // 3. Restore `a` to clean c2, stage a change on unchanged `b`, and reset --keep to c1:
        //    `a` updates to v1, `b` stays at worktree content `b_staged` while index resets `b` to `same`.
        fs::write(tr.root.join("a"), b"v2\n").unwrap();
        idx.remove(b"a", None);
        idx.insert(IndexEntry::new(
            StatData::from_metadata(&fs::symlink_metadata(tr.root.join("a")).unwrap()),
            0o100644,
            tr.write_blob(b"v2\n"),
            0,
            b"a".to_vec(),
            EntryFlags::new(),
        ));
        fs::write(tr.root.join("b"), b"b_staged\n").unwrap();
        idx.insert(IndexEntry::new(
            StatData::from_metadata(&fs::symlink_metadata(tr.root.join("b")).unwrap()),
            0o100644,
            tr.write_blob(b"b_staged\n"),
            0,
            b"b".to_vec(),
            EntryFlags::new(),
        ));

        reset(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Keep,
                target: Some(c1),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(tr.refs.resolve("HEAD").unwrap(), Some(c1));
        assert_eq!(fs::read(tr.root.join("a")).unwrap(), b"v1\n");
        assert_eq!(fs::read(tr.root.join("b")).unwrap(), b"b_staged\n");
        assert_eq!(
            *idx.get(b"b", 0).unwrap().id(),
            hash_object(ObjectKind::Blob, b"same\n")
        );
    }

    #[test]
    fn pathspec_partial_reset_updates_only_matched_index_entries_without_moving_head() {
        let tr = TestRepo::new("pathspec");
        let (c1, _) = tr.commit_files(
            &[
                ("a", b"a1\n", FileMode::Regular),
                ("b", b"b1\n", FileMode::Regular),
            ],
            vec![],
            "c1",
        );
        let (c2, mut idx) = tr.commit_files(
            &[
                ("a", b"a2\n", FileMode::Regular),
                ("b", b"b2\n", FileMode::Regular),
                ("c", b"c2\n", FileMode::Regular),
            ],
            vec![c1],
            "c2",
        );

        let ps = Pathspec::from_patterns(&["a".to_string(), "c".to_string()]).unwrap();
        reset(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Mixed,
                target: Some(c1),
                pathspec: Some(ps),
                record_orig_head: true,
            },
        )
        .unwrap();

        // HEAD and ORIG_HEAD untouched.
        assert_eq!(tr.refs.resolve("HEAD").unwrap(), Some(c2));
        assert_eq!(tr.refs.resolve("ORIG_HEAD").unwrap(), None);
        // `a` reverted to c1 in index, `c` removed from index (absent in c1), `b` stayed at c2.
        assert_eq!(
            *idx.get(b"a", 0).unwrap().id(),
            hash_object(ObjectKind::Blob, b"a1\n")
        );
        assert_eq!(
            *idx.get(b"b", 0).unwrap().id(),
            hash_object(ObjectKind::Blob, b"b2\n")
        );
        assert!(idx.get(b"c", 0).is_none());
        // Worktree completely untouched.
        assert_eq!(fs::read(tr.root.join("a")).unwrap(), b"a2\n");
        assert_eq!(fs::read(tr.root.join("c")).unwrap(), b"c2\n");
    }

    #[test]
    fn detached_head_symlinks_exec_bits_and_untracked_obstruction_guards() {
        let tr = TestRepo::new("extra-edge");
        let (c1, _) = tr.commit_files(
            &[
                ("run.sh", b"#!/bin/sh\necho 1\n", FileMode::Executable),
                ("link", b"run.sh", FileMode::Symlink),
                ("removed_later", b"hello\n", FileMode::Regular),
            ],
            vec![],
            "c1",
        );
        let (c2, mut idx) = tr.commit_files(
            &[
                ("run.sh", b"#!/bin/sh\necho 2\n", FileMode::Regular),
                ("link", b"other", FileMode::Symlink),
            ],
            vec![c1],
            "c2",
        );

        // Detach HEAD at c2 and reset --hard back to c1.
        let head_ref = RefName::new("HEAD").unwrap();
        tr.refs
            .update_no_deref(&head_ref, &c2, None, Some("detach"))
            .unwrap();
        assert!(matches!(tr.refs.read_head().unwrap(), Head::Detached { id } if id == c2));

        // Put an unignored untracked file at `removed_later`; --merge and --keep MUST refuse.
        fs::write(tr.root.join("removed_later"), b"untracked!\n").unwrap();
        assert!(matches!(
            reset(
                &tr.repo,
                &tr.odb,
                &tr.refs,
                &mut idx,
                &ResetOptions {
                    kind: ResetKind::Merge,
                    target: Some(c1),
                    ..Default::default()
                },
            ),
            Err(Error::Refused(_))
        ));
        assert!(matches!(
            reset(
                &tr.repo,
                &tr.odb,
                &tr.refs,
                &mut idx,
                &ResetOptions {
                    kind: ResetKind::Keep,
                    target: Some(c1),
                    ..Default::default()
                },
            ),
            Err(Error::Refused(_))
        ));
        assert_eq!(fs::read(tr.root.join("removed_later")).unwrap(), b"untracked!\n");

        // --hard overwrites the untracked file, restores executable bit & symlink, and updates detached HEAD.
        reset(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Hard,
                target: Some(c1),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(tr.refs.read_head().unwrap(), Head::Detached { id: c1 });
        assert_eq!(tr.refs.resolve("ORIG_HEAD").unwrap(), Some(c2));
        assert_eq!(fs::read(tr.root.join("removed_later")).unwrap(), b"hello\n");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = fs::symlink_metadata(tr.root.join("run.sh"))
                .unwrap()
                .permissions()
                .mode();
            assert_ne!(perms & 0o100, 0);
            assert_eq!(
                fs::read_link(tr.root.join("link")).unwrap(),
                PathBuf::from("run.sh")
            );
        }
        // Main branch stayed at c2 because HEAD was detached.
        assert_eq!(tr.refs.resolve("refs/heads/main").unwrap(), Some(c2));
    }

    #[test]
    fn keep_refuses_on_unborn_head_and_mixed_refuses_in_bare_repo() {
        let tr = TestRepo::new("unborn-bare");
        let mut idx = Index::new();
        // Keep on unborn HEAD with no explicit target refuses.
        assert!(matches!(
            reset(
                &tr.repo,
                &tr.odb,
                &tr.refs,
                &mut idx,
                &ResetOptions {
                    kind: ResetKind::Keep,
                    target: None,
                    ..Default::default()
                },
            ),
            Err(Error::Refused(_))
        ));

        // Bare repo refuses mixed reset (both full and pathspec form).
        let bare_repo = RepoPaths::from_parts(tr.repo.git_dir(), tr.repo.common_dir(), None, true);
        assert!(matches!(
            reset(
                &bare_repo,
                &tr.odb,
                &tr.refs,
                &mut idx,
                &ResetOptions {
                    kind: ResetKind::Mixed,
                    target: None,
                    ..Default::default()
                },
            ),
            Err(Error::Refused(_))
        ));
        let ps = Pathspec::from_patterns(&["a.txt".to_string()]).unwrap();
        assert!(matches!(
            reset(
                &bare_repo,
                &tr.odb,
                &tr.refs,
                &mut idx,
                &ResetOptions {
                    kind: ResetKind::Mixed,
                    target: None,
                    pathspec: Some(ps),
                    ..Default::default()
                },
            ),
            Err(Error::Refused(_))
        ));
    }

    #[test]
    fn full_resets_preserve_bisect_log_across_all_modes() {
        for kind in [
            ResetKind::Soft,
            ResetKind::Mixed,
            ResetKind::Hard,
            ResetKind::Merge,
            ResetKind::Keep,
        ] {
            let tr = TestRepo::new(&format!("bisect-log-{:?}", kind));
            let (c1, _) = tr.commit_files(&[("a.txt", b"v1\n", FileMode::Regular)], vec![], "c1");
            let (c2, mut idx) =
                tr.commit_files(&[("a.txt", b"v2\n", FileMode::Regular)], vec![c1], "c2");

            let bisect_log = tr.repo.git_dir().join("BISECT_LOG");
            let cherry_pick = tr.repo.git_dir().join("CHERRY_PICK_HEAD");
            let revert_head = tr.repo.git_dir().join("REVERT_HEAD");
            fs::write(&bisect_log, b"# bisect log\n").unwrap();
            fs::write(&cherry_pick, format!("{}\n", c2.to_hex())).unwrap();
            fs::write(&revert_head, format!("{}\n", c2.to_hex())).unwrap();

            reset(
                &tr.repo,
                &tr.odb,
                &tr.refs,
                &mut idx,
                &ResetOptions {
                    kind,
                    target: Some(c1),
                    ..Default::default()
                },
            )
            .unwrap();

            assert!(
                bisect_log.exists(),
                "BISECT_LOG must be preserved across reset {:?}",
                kind
            );
            assert!(
                !cherry_pick.exists(),
                "CHERRY_PICK_HEAD must be cleared across reset {:?}",
                kind
            );
            assert!(
                !revert_head.exists(),
                "REVERT_HEAD must be cleared across reset {:?}",
                kind
            );
        }
    }

    #[test]
    fn hard_and_mixed_reset_assume_unchanged_and_skip_worktree_semantics() {
        // 1. `assume-unchanged` modified locally + `reset --hard HEAD`:
        //    must overwrite the worktree file back to HEAD and preserve `assume-unchanged`.
        let tr = TestRepo::new("hard-assume-unchanged");
        let (c1, _) = tr.commit_files(&[("a.txt", b"v1\n", FileMode::Regular)], vec![], "c1");
        let (c2, mut idx) =
            tr.commit_files(&[("a.txt", b"v2\n", FileMode::Regular)], vec![c1], "c2");

        idx.get_mut(b"a.txt", 0)
            .unwrap()
            .flags_mut()
            .set_assume_unchanged(true);
        idx.write_and_update_mtime(&tr.repo.index_path(), &IndexWriteOptions::default())
            .unwrap();
        fs::write(tr.root.join("a.txt"), b"dirty-local\n").unwrap();

        // Target changes `a.txt` (c2 -> c1) while dirty on disk -> refuses atomically.
        assert!(matches!(
            reset(
                &tr.repo,
                &tr.odb,
                &tr.refs,
                &mut idx,
                &ResetOptions {
                    kind: ResetKind::Hard,
                    target: Some(c1),
                    ..Default::default()
                },
            ),
            Err(Error::Refused(_))
        ));
        assert_eq!(fs::read(tr.root.join("a.txt")).unwrap(), b"dirty-local\n");
        assert_eq!(tr.refs.resolve("HEAD").unwrap(), Some(c2));

        // Same target (`HEAD` == c2) -> overwrites modified `assume-unchanged` file back to `v2\n`
        // and preserves the `assume-unchanged` flag.
        reset(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Hard,
                target: Some(c2),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fs::read(tr.root.join("a.txt")).unwrap(), b"v2\n");
        assert!(idx.get(b"a.txt", 0).unwrap().flags().assume_unchanged());

        // Now clean on disk + target c1 -> updates worktree to `v1\n` and clears `assume-unchanged`.
        reset(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Hard,
                target: Some(c1),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fs::read(tr.root.join("a.txt")).unwrap(), b"v1\n");
        assert!(!idx.get(b"a.txt", 0).unwrap().flags().assume_unchanged());

        // 2. `skip-worktree` modified locally + `reset --hard HEAD`:
        //    must keep local modifications untouched AND preserve `skip_worktree` in the index.
        let tr2 = TestRepo::new("hard-skip-worktree");
        let (s1, _) = tr2.commit_files(&[("a.txt", b"v1\n", FileMode::Regular)], vec![], "s1");
        let (s2, mut idx2) =
            tr2.commit_files(&[("a.txt", b"v2\n", FileMode::Regular)], vec![s1], "s2");

        idx2.get_mut(b"a.txt", 0)
            .unwrap()
            .flags_mut()
            .set_skip_worktree(true);
        idx2.write_and_update_mtime(&tr2.repo.index_path(), &IndexWriteOptions::default())
            .unwrap();
        fs::write(tr2.root.join("a.txt"), b"skip-dirty\n").unwrap();

        // Same target (s2): worktree untouched, `skip_worktree` preserved in persisted index.
        reset(
            &tr2.repo,
            &tr2.odb,
            &tr2.refs,
            &mut idx2,
            &ResetOptions {
                kind: ResetKind::Hard,
                target: Some(s2),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fs::read(tr2.root.join("a.txt")).unwrap(), b"skip-dirty\n");
        assert!(idx2.get(b"a.txt", 0).unwrap().flags().skip_worktree());
        let reloaded = Index::read(&tr2.repo.index_path()).unwrap();
        assert!(reloaded.get(b"a.txt", 0).unwrap().flags().skip_worktree());

        // Mixed reset to s1 also preserves `skip_worktree` flag.
        reset(
            &tr2.repo,
            &tr2.odb,
            &tr2.refs,
            &mut idx2,
            &ResetOptions {
                kind: ResetKind::Mixed,
                target: Some(s1),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(idx2.get(b"a.txt", 0).unwrap().flags().skip_worktree());
        assert_eq!(fs::read(tr2.root.join("a.txt")).unwrap(), b"skip-dirty\n");
    }
}
