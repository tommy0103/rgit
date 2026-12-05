//! Checkout/switch/restore worktree materialization primitives and linked worktree management
//! (`git checkout-index`, `git checkout`/`switch`, `git restore`, `git worktree add/list/prune/repair/lock/unlock/remove`).

use crate::entry::{EntryFlags, IndexEntry, StatData};
use crate::error::{Error, Result};
use crate::index::{
    is_missing_io_error, join_repo_path, Index, IndexWriteOptions, ReadTreeOptions,
    WorktreeEntryChange,
};
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::repo::parse_gitfile;
use rgit_refs_config::{
    Config, Head, IgnoreStack, MatchResult, Pathspec, RefName, RefStore, RepoPaths,
};
use rgit_revwalk_diff::peel;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

// ===========================================================================
// 1. Checkout / Switch / Restore primitives
// ===========================================================================

/// Options for [`checkout_index`] (`git checkout-index`).
#[derive(Clone, Debug, Default)]
pub struct CheckoutIndexOptions {
    /// Overwrite existing files in the worktree (`-f` / `--force`).
    pub force: bool,
    /// Check out all stage-0 entries in the index (`-a` / `--all`).
    pub all: bool,
    /// Specific conflict stage to materialize (`1`, `2`, `3`), or `None` for stage `0`.
    pub stage: Option<u8>,
    /// Optional prefix prepended to written destination paths (`--prefix=<dir>`).
    pub prefix: Option<String>,
    /// Do not fail if a requested path is not in the index (`-q` / `--no-create` style ignore).
    pub ignore_missing: bool,
    /// Refresh stat cache on the index entries checked out (when writing into the worktree root
    /// without a custom prefix and checking out stage 0).
    pub update_stat: bool,
}

/// Options for [`checkout_tree`] (2-way safe tree switch for `git checkout` / `git switch`).
#[derive(Clone, Debug, Default)]
pub struct CheckoutTreeOptions {
    /// Force overwrite of local modifications, staged changes, and obstructing untracked files (`-f`).
    pub force: bool,
    /// When `force` is false, refuse switching if the index contains unmerged conflict stages
    /// (true by default when using `CheckoutTreeOptions::safe()`).
    pub reject_unmerged: bool,
}

impl CheckoutTreeOptions {
    /// Safe 2-way checkout options (`force = false`, `reject_unmerged = true`).
    pub fn safe() -> Self {
        CheckoutTreeOptions {
            force: false,
            reject_unmerged: true,
        }
    }

    /// Forced checkout options (`force = true`, `reject_unmerged = false`).
    pub fn forced() -> Self {
        CheckoutTreeOptions {
            force: true,
            reject_unmerged: false,
        }
    }
}

/// Summary of worktree/index mutations performed by [`checkout_tree`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckoutTreeReport {
    /// Paths materialized or updated in the worktree.
    pub updated: Vec<Vec<u8>>,
    /// Paths removed from the worktree.
    pub removed: Vec<Vec<u8>>,
    /// Paths with local modifications that were preserved across the switch.
    pub preserved_local_changes: Vec<Vec<u8>>,
}

/// Conflict-side preference for [`restore_paths`] (`--ours` / `--theirs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConflictSide {
    /// Stage 2 (ours).
    Ours,
    /// Stage 3 (theirs).
    Theirs,
}

/// Options for [`restore_paths`] (`git restore` / `git checkout <tree-ish> -- <paths>`).
#[derive(Clone, Debug, Default)]
pub struct RestoreOptions {
    /// Restore the index (`-S` / `--staged`).
    pub staged: bool,
    /// Restore the working tree (`-W` / `--worktree`).
    /// When both `staged` and `worktree` are `false`, defaults to restoring the worktree.
    pub worktree: bool,
    /// Source tree or commit-ish object id (`-s` / `--source`).
    /// When `None`:
    /// - If `staged` is set: resolves `HEAD`'s tree (or empty tree on unborn `HEAD`).
    /// - If only `worktree` is set: restores from the current index.
    pub source: Option<ObjectId>,
    /// Resolve unmerged paths using `--ours` (stage 2) or `--theirs` (stage 3) when restoring
    /// from the index.
    pub conflict_side: Option<ConflictSide>,
    /// Optional pathspec filter (combined with explicit `paths`).
    pub pathspec: Option<Pathspec>,
}

/// Summary of [`restore_paths`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RestoreReport {
    /// Paths updated/added/removed in the index.
    pub staged_paths: Vec<Vec<u8>>,
    /// Paths written or removed in the working tree.
    pub worktree_paths: Vec<Vec<u8>>,
}

/// Target for [`update_head`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HeadTarget {
    /// Attach `HEAD` symbolically to an existing branch (full refname `refs/heads/<name>` or short `<name>`).
    Branch(String),
    /// Create a new branch (or reset an existing one when `force == true`) pointing at `commit`
    /// and attach `HEAD` to it.
    CreateBranch {
        name: String,
        commit: ObjectId,
        force: bool,
    },
    /// Attach `HEAD` to an unborn orphan branch (`git checkout --orphan` / `git switch --orphan`).
    Orphan(String),
    /// Detach `HEAD` directly to `commit`.
    Detach(ObjectId),
}

/// Materializes index entries into the working tree (`git checkout-index`).
///
/// - When `options.all` is true, checks out all entries matching the selected stage (`0` by
///   default, or `options.stage`).
/// - Otherwise checks out only entries matching `paths`.
/// - Without `options.force`, existing files at target paths are skipped (not overwritten).
/// - Handles regular files (`100644`), executables (`100755`), symlinks (`120000`), and
///   passive gitlinks (`160000`, creating the mount directory).
/// - Returns the sorted list of repo-relative paths written.
pub fn checkout_index(
    repo: &RepoPaths,
    odb: &Odb,
    index: &mut Index,
    paths: &[PathBuf],
    options: &CheckoutIndexOptions,
) -> Result<Vec<Vec<u8>>> {
    let work_tree = require_work_tree(repo)?;
    let target_stage = options.stage.unwrap_or(0);
    if target_stage > 3 {
        return Err(Error::Other(format!("invalid index stage {}", target_stage)));
    }

    let selected: Vec<Vec<u8>> = if options.all {
        index
            .entries()
            .iter()
            .filter(|e| e.stage() == target_stage)
            .map(|e| e.path().to_vec())
            .collect()
    } else {
        let rels = normalize_input_paths(work_tree, paths)?;
        let mut matched = Vec::new();
        for rel in rels {
            if rel.is_empty() {
                for e in index.entries() {
                    if e.stage() == target_stage {
                        matched.push(e.path().to_vec());
                    }
                }
                continue;
            }
            if index.get(&rel, target_stage).is_some() {
                matched.push(rel);
            } else {
                // Directory prefix match?
                let mut found_under = false;
                for e in index.entries() {
                    if e.stage() == target_stage && is_strict_descendant(e.path(), &rel) {
                        matched.push(e.path().to_vec());
                        found_under = true;
                    }
                }
                if !found_under && !options.ignore_missing {
                    return Err(Error::PathNotFound(
                        String::from_utf8_lossy(&rel).into_owned(),
                    ));
                }
            }
        }
        matched.sort();
        matched.dedup();
        matched
    };

    let prefix_bytes: Vec<u8> = options
        .prefix
        .as_deref()
        .map(|p| p.as_bytes().to_vec())
        .unwrap_or_default();

    let mut written = Vec::new();
    for rel in selected {
        let Some(entry) = index.get(&rel, target_stage).cloned() else {
            continue;
        };

        let dest_fs = if prefix_bytes.is_empty() {
            join_repo_path(work_tree, &rel)
        } else {
            let mut full = Vec::with_capacity(prefix_bytes.len() + rel.len());
            full.extend_from_slice(&prefix_bytes);
            full.extend_from_slice(&rel);
            join_repo_path(work_tree, &full)
        };

        if !options.force && fs::symlink_metadata(&dest_fs).is_ok() {
            // Without `--force`, `checkout-index` skips already-existing files (except gitlink dir).
            if !entry.is_gitlink() {
                continue;
            }
        }

        if options.force && prefix_bytes.is_empty() {
            clear_obstructing_ancestors(work_tree, &rel)?;
        }

        materialize_entry_to_path(odb, &dest_fs, &entry, options.force)?;
        if options.update_stat && target_stage == 0 && prefix_bytes.is_empty() {
            if let Ok(meta) = fs::symlink_metadata(&dest_fs) {
                if let Some(e) = index.get_mut(&rel, 0) {
                    e.set_stat(StatData::from_metadata(&meta));
                    e.mark_up_to_date();
                }
            }
        }
        written.push(rel);
    }

    Ok(written)
}

/// Performs a 2-way tree checkout from `old_tree` (e.g. current `HEAD` tree, or `None` for an
/// unborn/empty baseline) to `target_tree` (a tree or commit/tag peelable to a tree), updating
/// both `index` and the working tree atomically with respect to safety checks.
///
/// Guarantees:
/// - Preserves untouched local edits (both staged and unstaged) on paths unchanged between
///   `old_tree` and `target_tree` (when `!options.force`).
/// - Rejects switching before touching disk if any changed/removed path has dirty staged or
///   unstaged local changes, or if an untracked file/directory obstructs a new path or D/F
///   transition (unless `options.force` is true).
/// - Handles directory <-> file transitions cleanly (removing old entries and pruning empty
///   parent directories before creating new files/directories).
/// - Materializes regular files (`100644`), executables (`100755`), symlinks (`120000`), and
///   passive gitlinks (`160000`) and updates `StatData` in `index`.
pub fn checkout_tree(
    repo: &RepoPaths,
    odb: &Odb,
    index: &mut Index,
    old_tree: Option<&ObjectId>,
    target_tree: &ObjectId,
    options: &CheckoutTreeOptions,
) -> Result<CheckoutTreeReport> {
    let work_tree = require_work_tree(repo)?;

    if !options.force && options.reject_unmerged && index.has_conflicts() {
        return Err(Error::ProtectedPath(
            "cannot switch trees with unmerged index entries".into(),
        ));
    }

    let target_tree_id = peel_to_tree_id(odb, target_tree)?;
    let old_tree_id = match old_tree {
        Some(id) => Some(peel_to_tree_id(odb, id)?),
        None => None,
    };

    // Snapshot pre-switch index stage-0 entries (plus any unmerged paths for forced cleanup)
    // and mtime for dirty checks.
    let old_idx: BTreeMap<Vec<u8>, IndexEntry> = index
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
    let old_mtime = index.mtime_secs();
    let old_nsecs = index.mtime_nsecs();

    let target_map = flatten_tree_map(odb, &target_tree_id)?;
    let old_map = match old_tree_id {
        Some(ref id) => flatten_tree_map(odb, id)?,
        None => BTreeMap::new(),
    };

    // Compute the candidate next index via 2-way (or 1-way reset) read_tree.
    let mut next_index = index.clone();
    if options.force {
        let rt = ReadTreeOptions {
            merge: false,
            reset: true,
            aggressive: false,
            prefix: None,
            update_worktree: false,
            trees: vec![target_tree_id],
        };
        next_index.read_tree(odb, &rt)?;
    } else if let Some(old_id) = old_tree_id {
        let rt = ReadTreeOptions {
            merge: true,
            reset: false,
            aggressive: false,
            prefix: None,
            update_worktree: false,
            trees: vec![old_id, target_tree_id],
        };
        next_index.read_tree(odb, &rt)?;
    } else {
        // Unborn HEAD (no old_tree): preserve staged/local additions unless they collide with target_tree.
        let empty_tree_id = write_or_compute_empty_tree_id(odb)?;
        let rt = ReadTreeOptions {
            merge: true,
            reset: false,
            aggressive: false,
            prefix: None,
            update_worktree: false,
            trees: vec![empty_tree_id, target_tree_id],
        };
        next_index.read_tree(odb, &rt)?;
    }

    let new_idx: BTreeMap<Vec<u8>, IndexEntry> = next_index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| (e.path().to_vec(), e.clone()))
        .collect();

    // Determine worktree deletions and checkouts.
    let mut to_remove: Vec<Vec<u8>> = Vec::new();
    let removal_candidates: Vec<&Vec<u8>> = if options.force {
        old_all_paths.iter().collect()
    } else {
        old_idx.keys().collect()
    };
    for path in removal_candidates {
        if !new_idx.contains_key(path) {
            to_remove.push(path.clone());
        }
    }

    let mut to_checkout: Vec<Vec<u8>> = Vec::new();
    let mut preserved: Vec<Vec<u8>> = Vec::new();

    for (path, new_e) in &new_idx {
        let old_e = old_idx.get(path);
        let unchanged_in_index =
            old_e.map_or(false, |oe| oe.id() == new_e.id() && oe.mode() == new_e.mode());

        if options.force {
            // Under --force: always checkout paths that changed, are missing, or have local edits.
            if !unchanged_in_index {
                to_checkout.push(path.clone());
            } else if let Some(oe) = old_e {
                let mut probe = oe.clone();
                let (wt_change, _) = Index::check_entry_worktree(
                    &mut probe,
                    work_tree,
                    old_mtime,
                    old_nsecs,
                    false,
                    false,
                )?;
                if wt_change != WorktreeEntryChange::Clean {
                    to_checkout.push(path.clone());
                } else {
                    // Carry over the cached stat data from the old index so clean files stay stat-clean.
                    if let Some(ne) = next_index.get_mut(path, 0) {
                        ne.set_stat(*oe.stat());
                    }
                }
            } else {
                to_checkout.push(path.clone());
            }
        } else if !unchanged_in_index {
            to_checkout.push(path.clone());
        } else if let Some(oe) = old_e {
            // Unchanged in index (either old == target, or index already matched target).
            // Check whether user has local staged or unstaged edits we are preserving.
            let old_tree_entry = old_map.get(path);
            let target_tree_entry = target_map.get(path);
            let staged_diff = old_tree_entry
                .map_or(true, |te| te.id != *oe.id() || te.mode.to_octal() != oe.mode())
                || target_tree_entry
                    .map_or(true, |te| te.id != *oe.id() || te.mode.to_octal() != oe.mode());
            let mut probe = oe.clone();
            let (wt_change, _) = Index::check_entry_worktree(
                &mut probe,
                work_tree,
                old_mtime,
                old_nsecs,
                false,
                false,
            )?;
            if staged_diff || wt_change != WorktreeEntryChange::Clean {
                preserved.push(path.clone());
            }
        }
    }

    // Safety validation before modifying the working tree (when `!options.force`).
    if !options.force {
        let removed_set: HashSet<&[u8]> = to_remove.iter().map(|p| p.as_slice()).collect();
        let mut base_ignore: Option<IgnoreStack> = None;

        // 1. Refuse removing a tracked file with local worktree modifications, or a non-gitlink
        //    tracked file replaced on disk by a directory containing unignored untracked files.
        for path in &to_remove {
            if let Some(oe) = old_idx.get(path) {
                let mut probe = oe.clone();
                let (wt_change, _) = Index::check_entry_worktree(
                    &mut probe,
                    work_tree,
                    old_mtime,
                    old_nsecs,
                    false,
                    false,
                )?;
                if matches!(
                    wt_change,
                    WorktreeEntryChange::Modified | WorktreeEntryChange::TypeChanged
                ) {
                    return Err(Error::ProtectedPath(format!(
                        "local changes to '{}' would be overwritten by checkout",
                        String::from_utf8_lossy(path)
                    )));
                }
                if !oe.is_gitlink() {
                    let fs_path = join_repo_path(work_tree, path);
                    if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                        if meta.is_dir() {
                            let ignore = get_or_load_base_ignore(repo, &mut base_ignore);
                            if dir_has_unremoved_unignored_files(
                                work_tree,
                                path,
                                &removed_set,
                                ignore,
                            ) {
                                return Err(Error::ProtectedPath(format!(
                                    "updating directory '{}' would lose untracked files in it",
                                    String::from_utf8_lossy(path)
                                )));
                            }
                        }
                    }
                }
            }
        }

        // 2. Refuse overwriting dirty tracked files, obstructing directories (even if the path
        //    was previously tracked as a file), or unignored untracked files at checkout targets.
        for path in &to_checkout {
            let target_e = &new_idx[path];
            let fs_path = join_repo_path(work_tree, path);

            if let Some(oe) = old_idx.get(path) {
                let mut probe = oe.clone();
                let (wt_change, _) = Index::check_entry_worktree(
                    &mut probe,
                    work_tree,
                    old_mtime,
                    old_nsecs,
                    false,
                    false,
                )?;
                if matches!(
                    wt_change,
                    WorktreeEntryChange::Modified | WorktreeEntryChange::TypeChanged
                ) {
                    return Err(Error::ProtectedPath(format!(
                        "local changes to '{}' would be overwritten by checkout",
                        String::from_utf8_lossy(path)
                    )));
                }
                // `check_entry_worktree` reports `Deleted` when a tracked file was replaced by a
                // directory on disk; reject if that directory contains unremoved unignored files.
                if !target_e.is_gitlink() {
                    if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                        if meta.is_dir() {
                            let ignore = get_or_load_base_ignore(repo, &mut base_ignore);
                            if dir_has_unremoved_unignored_files(
                                work_tree,
                                path,
                                &removed_set,
                                ignore,
                            ) {
                                return Err(Error::ProtectedPath(format!(
                                    "untracked working tree directory '{}' would be overwritten by checkout",
                                    String::from_utf8_lossy(path)
                                )));
                            }
                        }
                    }
                }
            } else if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                let ignore = get_or_load_base_ignore(repo, &mut base_ignore);
                if !meta.is_dir() {
                    // Reject any unignored untracked file regardless of content equality
                    // (matching Git 2.39.5; only ignored files may be overwritten).
                    if !is_path_ignored(work_tree, path, false, ignore) {
                        return Err(Error::ProtectedPath(format!(
                            "untracked working tree file '{}' would be overwritten by checkout",
                            String::from_utf8_lossy(path)
                        )));
                    }
                } else if !target_e.is_gitlink() {
                    if dir_has_unremoved_unignored_files(work_tree, path, &removed_set, ignore) {
                        return Err(Error::ProtectedPath(format!(
                            "untracked working tree directory '{}' would be overwritten by checkout",
                            String::from_utf8_lossy(path)
                        )));
                    }
                }
            }

            // 3. Check ancestor components for obstructing files (D/F transition).
            for (i, &b) in path.iter().enumerate() {
                if b == b'/' {
                    let anc = &path[..i];
                    if removed_set.contains(anc) {
                        // Tracked file at `anc` is being removed cleanly as part of this switch.
                        continue;
                    }
                    let anc_fs = join_repo_path(work_tree, anc);
                    if let Ok(meta) = fs::symlink_metadata(&anc_fs) {
                        if !meta.is_dir() {
                            let is_ignored_untracked = if old_idx.contains_key(anc) {
                                false
                            } else {
                                let ignore = get_or_load_base_ignore(repo, &mut base_ignore);
                                is_path_ignored(work_tree, anc, false, ignore)
                            };
                            if !is_ignored_untracked {
                                return Err(Error::ProtectedPath(format!(
                                    "untracked or modified file '{}' blocks directory creation for '{}'",
                                    String::from_utf8_lossy(anc),
                                    String::from_utf8_lossy(path)
                                )));
                            }
                        }
                    }
                }
            }
        }
    }

    // Apply worktree removals first (frees paths for D/F transitions) and prune empty parent dirs.
    // Sort deepest paths first so child files are deleted before directories.
    to_remove.sort_by(|a, b| {
        let da = a.iter().filter(|&&x| x == b'/').count();
        let db = b.iter().filter(|&&x| x == b'/').count();
        db.cmp(&da).then_with(|| a.cmp(b))
    });

    for path in &to_remove {
        let fs_path = join_repo_path(work_tree, path);
        match fs::symlink_metadata(&fs_path) {
            Ok(meta) => {
                if meta.is_dir() {
                    // Remove only if empty (never wipe a nested repo's or ignored files here).
                    let _ = fs::remove_dir(&fs_path);
                } else {
                    fs::remove_file(&fs_path)?;
                }
                prune_empty_parent_dirs(work_tree, &fs_path);
            }
            Err(e) if is_missing_io_error(&e) => {}
            Err(e) => return Err(Error::Io(e)),
        }
    }

    // Materialize added/updated stage-0 entries.
    // Pre-flight validation has already guaranteed that any remaining obstructing ancestor file
    // or obstructing directory contains only ignored/removable entries (or `options.force` is set).
    to_checkout.sort();
    for path in &to_checkout {
        let entry = new_idx[path].clone();
        let fs_path = join_repo_path(work_tree, path);

        clear_obstructing_ancestors(work_tree, path)?;

        materialize_entry_to_path(odb, &fs_path, &entry, true)?;
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if let Some(e) = next_index.get_mut(path, 0) {
                e.set_stat(StatData::from_metadata(&meta));
                e.mark_up_to_date();
            }
        }
    }

    // Ensure removed list is sorted in canonical path order for the report.
    to_remove.sort();
    preserved.sort();

    *index = next_index;
    Ok(CheckoutTreeReport {
        updated: to_checkout,
        removed: to_remove,
        preserved_local_changes: preserved,
    })
}

/// Restores index and/or working tree paths (`git restore`).
///
/// Semantics match upstream `git restore`:
/// - When both `options.staged` and `options.worktree` are `false`, defaults to restoring the
///   working tree (`worktree = true`).
/// - Source resolution:
///   - If `options.source` is `Some(id)`: peels `id` to a tree and restores matching paths from it
///     (into the index when `staged`, into the worktree when `worktree`). Paths present in the
///     index that match the pathspec but are absent in the source tree are removed from the index
///     when `staged` is set.
///   - If `options.source` is `None`:
///     - When `staged` is set: uses `HEAD`'s tree (or empty tree when `HEAD` is unborn) to restore
///       matching index entries. If `worktree` is also set without explicit `source`, worktree is
///       restored from the updated index.
///     - When only `worktree` is set: restores matching paths from the current index (supporting
///       `options.conflict_side` `--ours` / `--theirs` for unmerged entries; refusing unmerged
///       entries when `conflict_side` is `None`).
pub fn restore_paths(
    repo: &RepoPaths,
    odb: &Odb,
    index: &mut Index,
    paths: &[PathBuf],
    options: &RestoreOptions,
) -> Result<RestoreReport> {
    let work_tree = require_work_tree(repo)?;
    let restore_staged = options.staged;
    let restore_worktree = options.worktree || !options.staged;

    if paths.is_empty() && options.pathspec.is_none() {
        return Err(Error::Other(
            "you must specify path(s) to restore".into(),
        ));
    }

    if options.conflict_side.is_some() && options.source.is_some() {
        return Err(Error::Other(
            "--ours/--theirs cannot be used with --source".into(),
        ));
    }
    if options.conflict_side.is_some() && restore_staged && !restore_worktree {
        return Err(Error::Other(
            "--ours/--theirs is only valid when restoring the working tree".into(),
        ));
    }

    let filter_ps = build_effective_pathspec(work_tree, paths, &options.pathspec)?;
    let mut report = RestoreReport::default();

    if let Some(side) = options.conflict_side {
        // `--ours` / `--theirs` conflict resolution from index stages 2/3.
        // When `restore_staged` is also true (`--staged --worktree --ours/--theirs`), resolve the
        // chosen stage into BOTH stage 0 in the index and the working tree without overwriting
        // stages from `HEAD`.
        let mut unique_paths: Vec<Vec<u8>> = index
            .entries()
            .iter()
            .map(|e| e.path().to_vec())
            .filter(|p| matches_pathspec(&filter_ps, p, false))
            .collect();
        unique_paths.sort();
        unique_paths.dedup();

        if unique_paths.is_empty() {
            return Err(Error::PathNotFound(format_missing_paths(paths)));
        }

        let wanted_stage = match side {
            ConflictSide::Ours => 2,
            ConflictSide::Theirs => 3,
        };

        let mut to_write: Vec<(Vec<u8>, IndexEntry, bool)> = Vec::new();
        let mut to_delete: Vec<(Vec<u8>, bool)> = Vec::new();

        for path in unique_paths {
            if let Some(e0) = index.get(&path, 0) {
                to_write.push((path, e0.clone(), false));
            } else if let Some(es) = index.get(&path, wanted_stage) {
                to_write.push((path, es.clone(), true));
            } else {
                // Chosen side deleted the path in a modify/delete conflict.
                to_delete.push((path, true));
            }
        }

        // Delete paths deepest-first before writing (handles D/F transitions).
        to_delete.sort_by(|a, b| {
            let da = a.0.iter().filter(|&&x| x == b'/').count();
            let db = b.0.iter().filter(|&&x| x == b'/').count();
            db.cmp(&da).then_with(|| a.0.cmp(&b.0))
        });

        for (path, is_conflict) in to_delete {
            let fs_path = join_repo_path(work_tree, &path);
            match fs::symlink_metadata(&fs_path) {
                Ok(meta) => {
                    if meta.is_dir() {
                        let _ = fs::remove_dir(&fs_path);
                    } else {
                        fs::remove_file(&fs_path)?;
                    }
                    prune_empty_parent_dirs(work_tree, &fs_path);
                }
                Err(e) if is_missing_io_error(&e) => {}
                Err(e) => return Err(Error::Io(e)),
            }
            report.worktree_paths.push(path.clone());
            if restore_staged && is_conflict {
                if index.remove(&path, None) > 0 {
                    report.staged_paths.push(path);
                }
            }
        }

        to_write.sort_by(|a, b| a.0.cmp(&b.0));
        for (path, entry, is_conflict) in to_write {
            let fs_path = join_repo_path(work_tree, &path);
            clear_obstructing_ancestors(work_tree, &path)?;
            materialize_entry_to_path(odb, &fs_path, &entry, true)?;
            report.worktree_paths.push(path.clone());

            let disk_stat = fs::symlink_metadata(&fs_path)
                .map(|m| StatData::from_metadata(&m))
                .unwrap_or_default();
            if restore_staged && is_conflict {
                index.remove(&path, None);
                remove_df_index_conflicts(index, &path);
                let mut resolved = IndexEntry::new(
                    disk_stat,
                    entry.mode(),
                    *entry.id(),
                    0,
                    path.clone(),
                    EntryFlags::new(),
                );
                resolved.mark_up_to_date();
                index.insert(resolved);
                report.staged_paths.push(path);
            } else if !is_conflict {
                if let Some(e) = index.get_mut(&path, 0) {
                    e.set_stat(disk_stat);
                    e.mark_up_to_date();
                }
            }
        }
    } else if options.source.is_some() || restore_staged {
        // Tree-source restore (`--source <tree-ish>` or default `HEAD` when `--staged` is set)
        // with Git 2.39.5 default `--no-overlay` semantics: tracked paths matching the pathspec
        // that are absent in the source tree are removed from the index (when `--staged`) and/or
        // from the working tree (when `--worktree`).
        let source_map: BTreeMap<Vec<u8>, FlatEntry> = match options.source {
            Some(ref id) => {
                let tree_id = peel_to_tree_id(odb, id)?;
                flatten_tree_map(odb, &tree_id)?
            }
            None => {
                let refs = RefStore::open(repo)?;
                match refs.read_head()? {
                    Head::Attached { id, .. } | Head::Detached { id } => {
                        let tree_id = peel_to_tree_id(odb, &id)?;
                        flatten_tree_map(odb, &tree_id)?
                    }
                    Head::Unborn { .. } => BTreeMap::new(),
                }
            }
        };

        // Snapshot matching candidate paths from both the source tree and the pre-restore index
        // before mutating either index or worktree.
        let mut candidate_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
        for p in source_map.keys() {
            if matches_pathspec(&filter_ps, p, false) {
                candidate_paths.insert(p.clone());
            }
        }
        for e in index.entries() {
            if matches_pathspec(&filter_ps, e.path(), false) {
                candidate_paths.insert(e.path().to_vec());
            }
        }

        if candidate_paths.is_empty() {
            return Err(Error::PathNotFound(format_missing_paths(paths)));
        }

        let mut present: Vec<(Vec<u8>, FlatEntry)> = Vec::new();
        let mut absent: Vec<Vec<u8>> = Vec::new();
        for path in candidate_paths {
            match source_map.get(&path) {
                Some(fe) => present.push((path, fe.clone())),
                None => absent.push(path),
            }
        }

        // Update working tree (`--worktree`): delete absent tracked paths deepest-first, then
        // materialize present paths from the source tree.
        if restore_worktree {
            absent.sort_by(|a, b| {
                let da = a.iter().filter(|&&x| x == b'/').count();
                let db = b.iter().filter(|&&x| x == b'/').count();
                db.cmp(&da).then_with(|| a.cmp(b))
            });
            for path in &absent {
                let fs_path = join_repo_path(work_tree, path);
                match fs::symlink_metadata(&fs_path) {
                    Ok(meta) => {
                        if meta.is_dir() {
                            let _ = fs::remove_dir(&fs_path);
                        } else {
                            fs::remove_file(&fs_path)?;
                        }
                        prune_empty_parent_dirs(work_tree, &fs_path);
                    }
                    Err(e) if is_missing_io_error(&e) => {}
                    Err(e) => return Err(Error::Io(e)),
                }
                report.worktree_paths.push(path.clone());
            }

            present.sort_by(|a, b| a.0.cmp(&b.0));
            for (path, fe) in &present {
                let entry = IndexEntry::new(
                    StatData::default(),
                    fe.mode.to_octal(),
                    fe.id,
                    0,
                    path.clone(),
                    EntryFlags::new(),
                );
                let fs_path = join_repo_path(work_tree, path);
                clear_obstructing_ancestors(work_tree, path)?;
                materialize_entry_to_path(odb, &fs_path, &entry, true)?;
                report.worktree_paths.push(path.clone());
            }
        }

        // Update index (`--staged`): remove absent paths and insert/update present paths.
        if restore_staged {
            for path in &absent {
                if index.remove(path, None) > 0 {
                    report.staged_paths.push(path.clone());
                }
            }
            for (path, fe) in &present {
                let stat = if restore_worktree {
                    fs::symlink_metadata(&join_repo_path(work_tree, path))
                        .map(|m| StatData::from_metadata(&m))
                        .unwrap_or_default()
                } else {
                    index
                        .get(path, 0)
                        .filter(|cur| *cur.id() == fe.id && cur.mode() == fe.mode.to_octal())
                        .map(|cur| *cur.stat())
                        .unwrap_or_default()
                };
                index.remove(path, None);
                remove_df_index_conflicts(index, path);
                let mut restored_entry = IndexEntry::new(
                    stat,
                    fe.mode.to_octal(),
                    fe.id,
                    0,
                    path.clone(),
                    EntryFlags::new(),
                );
                if restore_worktree {
                    restored_entry.mark_up_to_date();
                }
                index.insert(restored_entry);
                report.staged_paths.push(path.clone());
            }
        }
    } else {
        // Restore working tree only from the current index (no `--source`, no `--staged`,
        // no `--ours`/`--theirs`).
        let mut unique_paths: Vec<Vec<u8>> = index
            .entries()
            .iter()
            .map(|e| e.path().to_vec())
            .filter(|p| matches_pathspec(&filter_ps, p, false))
            .collect();
        unique_paths.sort();
        unique_paths.dedup();

        if unique_paths.is_empty() {
            return Err(Error::PathNotFound(format_missing_paths(paths)));
        }

        // Pre-validate before touching disk: unmerged entries require `--ours` or `--theirs`.
        let mut to_write: Vec<(Vec<u8>, IndexEntry)> = Vec::with_capacity(unique_paths.len());
        for path in unique_paths {
            if let Some(e0) = index.get(&path, 0) {
                to_write.push((path, e0.clone()));
            } else {
                return Err(Error::ProtectedPath(format!(
                    "path '{}' is unmerged; specify --ours or --theirs",
                    String::from_utf8_lossy(&path)
                )));
            }
        }

        for (path, entry) in to_write {
            let fs_path = join_repo_path(work_tree, &path);
            clear_obstructing_ancestors(work_tree, &path)?;
            materialize_entry_to_path(odb, &fs_path, &entry, true)?;
            if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                if let Some(e) = index.get_mut(&path, 0) {
                    e.set_stat(StatData::from_metadata(&meta));
                    e.mark_up_to_date();
                }
            }
            report.worktree_paths.push(path);
        }
    }

    report.staged_paths.sort();
    report.staged_paths.dedup();
    report.worktree_paths.sort();
    report.worktree_paths.dedup();
    Ok(report)
}

/// Updates `HEAD` to attach to a branch, create and attach a branch, start an orphan branch,
/// or detach to a commit id, recording an optional reflog message.
///
/// Returns the resulting [`Head`] state.
pub fn update_head(
    repo: &RepoPaths,
    target: &HeadTarget,
    log_message: Option<&str>,
) -> Result<Head> {
    let refs = RefStore::open(repo)?;
    let head_ref = RefName::new("HEAD")?;

    match target {
        HeadTarget::Branch(name) => {
            let full = normalize_branch_refname(name)?;
            // Verify target branch exists.
            if refs.resolve(full.as_str())?.is_none() {
                return Err(Error::PathNotFound(format!(
                    "branch '{}' does not exist",
                    full.as_str()
                )));
            }
            refs.set_symbolic(&head_ref, full.as_str(), log_message)?;
        }
        HeadTarget::CreateBranch {
            name,
            commit,
            force,
        } => {
            let full = normalize_branch_refname(name)?;
            let existing = refs.resolve(full.as_str())?;
            if existing.is_some() && !force {
                return Err(Error::ProtectedPath(format!(
                    "a branch named '{}' already exists",
                    full.as_str()
                        .strip_prefix("refs/heads/")
                        .unwrap_or(full.as_str())
                )));
            }
            let expected = if *force { None } else { Some(ObjectId::null()) };
            refs.update(&full, commit, expected.as_ref(), log_message)?;
            refs.set_symbolic(&head_ref, full.as_str(), log_message)?;
        }
        HeadTarget::Orphan(name) => {
            let full = normalize_branch_refname(name)?;
            if refs.resolve(full.as_str())?.is_some() {
                return Err(Error::ProtectedPath(format!(
                    "a branch named '{}' already exists",
                    full.as_str()
                        .strip_prefix("refs/heads/")
                        .unwrap_or(full.as_str())
                )));
            }
            refs.set_symbolic(&head_ref, full.as_str(), log_message)?;
        }
        HeadTarget::Detach(commit) => {
            refs.update_no_deref(&head_ref, commit, None, log_message)?;
        }
    }

    Ok(refs.read_head()?)
}

// ===========================================================================
// 2. Linked Worktree Management (`git worktree`)
// ===========================================================================

/// One entry of `git worktree list`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorktreeInfo {
    /// Path of the worktree (or of the administrative dir for a bare main repository).
    pub path: PathBuf,
    /// `HEAD` commit, when resolvable.
    pub head: Option<rgit_object::ObjectId>,
    /// Branch name (e.g. `refs/heads/main`), or `None` when detached.
    pub branch: Option<String>,
    /// True for the main worktree.
    pub is_main: bool,
    /// True when the worktree is locked.
    pub locked: bool,
    /// True when the worktree directory is missing or its administrative link is broken.
    pub prunable: bool,
}

/// Result of listing worktrees.
#[derive(Clone, Debug, Default)]
pub struct WorktreeList {
    /// Worktrees in output order (main worktree first).
    pub worktrees: Vec<WorktreeInfo>,
}

/// Options for removing a linked worktree via [`WorktreeOps::remove`].
#[derive(Clone, Debug, Default)]
pub struct WorktreeRemoveOptions {
    /// Force removal even if dirty or locked (`-f`; set `force_locked` for `-f -f`).
    pub force: bool,
    /// Allow removing a locked worktree (`-f -f`).
    pub force_locked: bool,
}

/// Extended options for adding a linked worktree via [`WorktreeOps::add_with_options`].
#[derive(Clone, Debug, Default)]
pub struct WorktreeAddOptions {
    /// Branch name to check out or create.
    pub branch: Option<String>,
    /// Create a new branch (`-b`).
    pub create_branch: bool,
    /// Force-reset the branch if it already exists (`-B`).
    pub force_create_branch: bool,
    /// Detach `HEAD` in the new worktree (`--detach`).
    pub detach: bool,
    /// Commit-ish to start the new worktree at (defaults to current `HEAD`).
    pub commit_ish: Option<ObjectId>,
    /// Allow checking out a branch already checked out in another worktree (`-f`).
    pub force: bool,
    /// Lock the new worktree immediately upon creation (`--lock`).
    pub lock: bool,
    /// Optional lock reason when `lock` is true.
    pub lock_reason: Option<String>,
    /// Do not populate the working tree files (`--no-checkout`).
    pub no_checkout: bool,
}

/// Operations on linked worktrees.
#[derive(Debug)]
pub struct WorktreeOps<'a> {
    repo: &'a RepoPaths,
}

impl<'a> WorktreeOps<'a> {
    /// Binds the operations to a repository.
    pub fn new(repo: &'a RepoPaths) -> Self {
        WorktreeOps { repo }
    }

    /// Lists the main worktree (first) followed by all linked worktrees under
    /// `<common_dir>/worktrees/*` sorted by administrative name.
    pub fn list(&self) -> Result<WorktreeList> {
        let mut worktrees = Vec::new();

        // 1. Main worktree.
        let main_info = self.inspect_main_worktree()?;
        worktrees.push(main_info);

        // 2. Linked worktrees under `<common_dir>/worktrees/`.
        let wt_admin_root = self.repo.common_dir().join("worktrees");
        if wt_admin_root.is_dir() {
            let mut admin_dirs: Vec<PathBuf> = Vec::new();
            for ent in fs::read_dir(&wt_admin_root)? {
                let ent = ent?;
                let p = ent.path();
                if p.is_dir() {
                    admin_dirs.push(p);
                }
            }
            admin_dirs.sort();

            for admin_dir in admin_dirs {
                worktrees.push(self.inspect_linked_worktree(&admin_dir)?);
            }
        }

        Ok(WorktreeList { worktrees })
    }

    /// Creates a linked worktree at `path` for `branch` (creating the branch when `create`).
    ///
    /// - When `detach` is true, detaches `HEAD` at `branch` (if resolved) or current `HEAD`.
    /// - When `create` is true, creates a new branch at current `HEAD`.
    /// - When `branch` is `Some(name)` and `!create && !detach`, checks out existing branch `name`,
    ///   refusing if `name` is already checked out in another worktree.
    /// - When `branch` is `None` and `!detach`, derives a new branch name from `path`'s basename
    ///   at current `HEAD` (matching `git worktree add <path>`).
    pub fn add(
        &self,
        path: &Path,
        branch: Option<&str>,
        create: bool,
        detach: bool,
    ) -> Result<()> {
        let opts = WorktreeAddOptions {
            branch: branch.map(|s| s.to_string()),
            create_branch: create,
            force_create_branch: false,
            detach,
            commit_ish: None,
            force: false,
            lock: false,
            lock_reason: None,
            no_checkout: false,
        };
        self.add_with_options(path, &opts)
    }

    /// Full-featured linked worktree creation supporting start commits, `-B`, `--force`,
    /// `--lock`, and `--no-checkout`.
    pub fn add_with_options(&self, path: &Path, options: &WorktreeAddOptions) -> Result<()> {
        let common_dir = canonicalize_best_effort(&absolutize_path(self.repo.common_dir())?);
        let target_wt = canonicalize_best_effort(&absolutize_path(path)?);

        // Reject non-empty existing target directory or existing file.
        if let Ok(meta) = fs::symlink_metadata(&target_wt) {
            if !meta.is_dir() {
                return Err(Error::ProtectedPath(format!(
                    "'{}' already exists and is not a directory",
                    target_wt.display()
                )));
            }
            if fs::read_dir(&target_wt)?.next().is_some() {
                return Err(Error::ProtectedPath(format!(
                    "'{}' already exists and is not empty",
                    target_wt.display()
                )));
            }
        }

        let refs = RefStore::open(self.repo)?;
        let odb = Odb::open(self.repo.object_dir())?;

        // Determine the target branch refname and commit id to check out.
        let (target_branch_ref, target_commit_opt): (Option<RefName>, Option<ObjectId>) =
            if options.detach {
                let cid = match options.commit_ish {
                    Some(id) => Some(peel_to_commit_id(&odb, &id)?),
                    None => match options.branch.as_deref() {
                        Some(rev) => Some(resolve_branch_or_oid(&refs, &odb, rev)?),
                        None => refs.read_head()?.id(),
                    },
                };
                if cid.is_none() {
                    return Err(Error::Other(
                        "cannot create detached worktree from unborn HEAD".into(),
                    ));
                }
                (None, cid)
            } else if options.create_branch || options.force_create_branch {
                let raw_name = options
                    .branch
                    .as_deref()
                    .ok_or_else(|| Error::Other("branch name required when creating branch".into()))?;
                let full_ref = normalize_branch_refname(raw_name)?;
                let base_cid = match options.commit_ish {
                    Some(id) => Some(peel_to_commit_id(&odb, &id)?),
                    None => refs.read_head()?.id(),
                };
                if !options.force_create_branch && refs.resolve(full_ref.as_str())?.is_some() {
                    return Err(Error::ProtectedPath(format!(
                        "a branch named '{}' already exists",
                        raw_name
                    )));
                }
                if !options.force {
                    self.ensure_branch_not_checked_out(full_ref.as_str())?;
                }
                if let Some(cid) = base_cid {
                    let expected = if options.force_create_branch {
                        None
                    } else {
                        Some(ObjectId::null())
                    };
                    refs.update(&full_ref, &cid, expected.as_ref(), Some("worktree add"))?;
                }
                (Some(full_ref), base_cid)
            } else if let Some(raw_name) = options.branch.as_deref() {
                let full_ref = normalize_branch_refname(raw_name)?;
                let Some(cid) = refs.resolve(full_ref.as_str())? else {
                    return Err(Error::PathNotFound(format!(
                        "invalid reference: {}",
                        raw_name
                    )));
                };
                if !options.force {
                    self.ensure_branch_not_checked_out(full_ref.as_str())?;
                }
                (Some(full_ref), Some(cid))
            } else {
                // Default `git worktree add <path>`: create branch named after basename of `path`.
                let base_name = target_wt
                    .file_name()
                    .and_then(|n| n.to_str())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        Error::Other(format!(
                            "cannot derive branch name from '{}'",
                            target_wt.display()
                        ))
                    })?;
                let full_ref = normalize_branch_refname(base_name)?;
                if !options.force {
                    self.ensure_branch_not_checked_out(full_ref.as_str())?;
                }
                if let Some(existing_cid) = refs.resolve(full_ref.as_str())? {
                    // If a branch with that name already exists, check it out (matching git).
                    (Some(full_ref), Some(existing_cid))
                } else {
                    let base_cid = match options.commit_ish {
                        Some(id) => Some(peel_to_commit_id(&odb, &id)?),
                        None => refs.read_head()?.id(),
                    };
                    if let Some(cid) = base_cid {
                        refs.update(
                            &full_ref,
                            &cid,
                            Some(&ObjectId::null()),
                            Some("worktree add"),
                        )?;
                    }
                    (Some(full_ref), base_cid)
                }
            };

        // Pick a unique administrative directory name under `<common_dir>/worktrees/<name>`.
        let wt_admin_root = common_dir.join("worktrees");
        fs::create_dir_all(&wt_admin_root)?;
        let admin_name = allocate_worktree_admin_name(&wt_admin_root, &target_wt);
        let admin_dir = wt_admin_root.join(&admin_name);

        // Create worktree directory and administrative files; roll back on error.
        let setup_res = (|| -> Result<()> {
            fs::create_dir_all(&admin_dir)?;
            fs::create_dir_all(&target_wt)?;

            let dot_git_file = target_wt.join(".git");

            // Write `<admin_dir>/gitdir` pointing to `<target_wt>/.git`.
            fs::write(
                admin_dir.join("gitdir"),
                format!("{}\n", dot_git_file.display()),
            )?;

            // Write `<admin_dir>/commondir` as `../..` (relative to `<common_dir>/worktrees/<name>`).
            fs::write(admin_dir.join("commondir"), "../..\n")?;

            // Write `<admin_dir>/HEAD`.
            let head_payload = match (&target_branch_ref, target_commit_opt) {
                (Some(refname), _) => format!("ref: {}\n", refname.as_str()),
                (None, Some(cid)) => format!("{}\n", cid.to_hex()),
                (None, None) => {
                    return Err(Error::Other(
                        "cannot determine HEAD for linked worktree".into(),
                    ));
                }
            };
            fs::write(admin_dir.join("HEAD"), head_payload)?;

            // Optional lock file (`<admin_dir>/locked`).
            if options.lock {
                let reason = options.lock_reason.as_deref().unwrap_or("");
                let content = if reason.is_empty() {
                    String::new()
                } else {
                    format!("{}\n", reason.trim_end_matches('\n'))
                };
                fs::write(admin_dir.join("locked"), content)?;
            }

            // Write `<target_wt>/.git` file pointing to `<admin_dir>`.
            fs::write(&dot_git_file, format!("gitdir: {}\n", admin_dir.display()))?;

            // Initialize index & materialize worktree files unless `--no-checkout`.
            let wt_repo = RepoPaths::from_parts(
                admin_dir.clone(),
                common_dir.clone(),
                Some(target_wt.clone()),
                false,
            );
            let mut wt_index = Index::new();
            if !options.no_checkout {
                if let Some(cid) = target_commit_opt {
                    let tree_id = peel_to_tree_id(&odb, &cid)?;
                    checkout_tree(
                        &wt_repo,
                        &odb,
                        &mut wt_index,
                        None,
                        &tree_id,
                        &CheckoutTreeOptions::forced(),
                    )?;
                }
            }
            wt_index.write_and_update_mtime(&wt_repo.index_path(), &IndexWriteOptions::default())?;
            Ok(())
        })();

        if let Err(err) = setup_res {
            let _ = fs::remove_dir_all(&admin_dir);
            let _ = fs::remove_file(target_wt.join(".git"));
            return Err(err);
        }

        Ok(())
    }

    /// Removes administrative data under `<common_dir>/worktrees/<name>` for linked worktrees
    /// whose working directory is missing or broken.
    ///
    /// - Locked worktrees are always skipped.
    /// - When `expire` is `Some(epoch_secs)`, entries whose `gitdir` file mtime is newer than
    ///   `expire` are skipped (matching `git worktree prune --expire=<timestamp>`).
    /// - When `dry_run` is true, returns the list of administrative directories that *would* be
    ///   pruned without deleting anything.
    pub fn prune(&self, dry_run: bool, expire: Option<u64>) -> Result<Vec<PathBuf>> {
        let wt_admin_root = self.repo.common_dir().join("worktrees");
        if !wt_admin_root.is_dir() {
            return Ok(Vec::new());
        }

        let mut admin_dirs: Vec<PathBuf> = Vec::new();
        for ent in fs::read_dir(&wt_admin_root)? {
            let ent = ent?;
            let p = ent.path();
            if p.is_dir() {
                admin_dirs.push(p);
            }
        }
        admin_dirs.sort();

        let mut pruned = Vec::new();
        for admin_dir in admin_dirs {
            if admin_dir.join("locked").exists() {
                continue;
            }
            if !self.is_admin_prunable(&admin_dir) {
                continue;
            }
            if let Some(cutoff_secs) = expire {
                let probe_path = if admin_dir.join("gitdir").exists() {
                    admin_dir.join("gitdir")
                } else {
                    admin_dir.clone()
                };
                if let Ok(meta) = fs::metadata(&probe_path) {
                    if let Ok(mtime) = meta.modified() {
                        if let Ok(dur) = mtime.duration_since(UNIX_EPOCH) {
                            if dur.as_secs() > cutoff_secs {
                                continue;
                            }
                        }
                    }
                }
            }

            pruned.push(admin_dir.clone());
            if !dry_run {
                fs::remove_dir_all(&admin_dir)?;
            }
        }

        // Remove `<common_dir>/worktrees` if now completely empty.
        if !dry_run && wt_admin_root.is_dir() {
            if fs::read_dir(&wt_admin_root)?.next().is_none() {
                let _ = fs::remove_dir(&wt_admin_root);
            }
        }

        Ok(pruned)
    }

    /// Repairs bidirectional `.git` <-> `<common_dir>/worktrees/<name>/gitdir` links after the
    /// main repository or one or more linked worktrees were moved.
    ///
    /// - For each path in `paths`: inspects `<path>/.git` (or `<path>` if it points directly to a
    ///   `.git` file), locates the matching administrative directory under
    ///   `<common_dir>/worktrees/<name>`, and updates both `<admin_dir>/gitdir` and `<path>/.git`
    ///   to point cleanly to each other.
    /// - Also scans all linked worktrees under `<common_dir>/worktrees/*` and repairs their
    ///   `<wt>/.git` file to point to `<admin_dir>` when `<admin_dir>/gitdir` resolves to an
    ///   existing directory whose `.git` file points elsewhere (e.g. after the main repository
    ///   itself moved).
    pub fn repair(&self, paths: &[PathBuf]) -> Result<()> {
        let common_dir = absolutize_path(self.repo.common_dir())?;
        let wt_admin_root = common_dir.join("worktrees");

        // 1. Repair incoming worktree paths (when linked worktree(s) were moved).
        for raw_path in paths {
            let abs = absolutize_path(raw_path)?;
            let dot_git = if abs.file_name().and_then(|n| n.to_str()) == Some(".git") && abs.is_file()
            {
                abs.clone()
            } else {
                abs.join(".git")
            };

            if !dot_git.is_file() {
                return Err(Error::PathNotFound(format!(
                    "not a linked worktree (missing .git file): '{}'",
                    raw_path.display()
                )));
            }

            let old_admin = parse_gitfile(&dot_git)?;
            let admin_name = old_admin
                .file_name()
                .ok_or_else(|| {
                    Error::Corrupt(format!(
                        "cannot determine worktree name from '{}'",
                        old_admin.display()
                    ))
                })?;

            // Resolve the matching admin dir under the current repository's `<common_dir>/worktrees/`.
            let admin_dir = if old_admin.is_dir() && is_same_dir_prefix(&old_admin, &wt_admin_root) {
                old_admin
            } else {
                let candidate = wt_admin_root.join(admin_name);
                if candidate.is_dir() {
                    candidate
                } else {
                    return Err(Error::PathNotFound(format!(
                        "worktree administrative directory not found for '{}'",
                        raw_path.display()
                    )));
                }
            };

            // Update both `<admin_dir>/gitdir` -> `<dot_git>` and `<dot_git>` -> `<admin_dir>`.
            let canonical_dot_git = canonicalize_parent_plus_name(&dot_git);
            let canonical_admin = fs::canonicalize(&admin_dir).unwrap_or(admin_dir);

            fs::write(
                canonical_admin.join("gitdir"),
                format!("{}\n", canonical_dot_git.display()),
            )?;
            fs::write(
                &canonical_dot_git,
                format!("gitdir: {}\n", canonical_admin.display()),
            )?;
        }

        // 2. Outgoing repair: scan `<common_dir>/worktrees/*` and repair `<wt>/.git` files
        //    whose `gitdir:` target became stale (e.g. main repository was moved).
        if wt_admin_root.is_dir() {
            for ent in fs::read_dir(&wt_admin_root)? {
                let ent = ent?;
                let admin_dir = ent.path();
                if !admin_dir.is_dir() {
                    continue;
                }
                let gitdir_file = admin_dir.join("gitdir");
                let Ok(raw_target) = fs::read_to_string(&gitdir_file) else {
                    continue;
                };
                let target_str = raw_target.trim();
                if target_str.is_empty() {
                    continue;
                }
                let dot_git = PathBuf::from(target_str);
                let Some(wt_root) = dot_git.parent() else {
                    continue;
                };
                if !wt_root.is_dir() {
                    continue;
                }
                let canonical_admin = fs::canonicalize(&admin_dir).unwrap_or(admin_dir.clone());
                let needs_rewrite = match parse_gitfile(&dot_git) {
                    Ok(cur) => {
                        let c_cur = fs::canonicalize(&cur).unwrap_or(cur);
                        c_cur != canonical_admin
                    }
                    Err(_) => true,
                };
                if needs_rewrite && dot_git.is_file() {
                    fs::write(&dot_git, format!("gitdir: {}\n", canonical_admin.display()))?;
                }
            }
        }

        Ok(())
    }

    /// Locks a linked worktree at `path` with an optional human-readable `reason`.
    ///
    /// Refuses locking the main worktree or locking an already-locked worktree.
    pub fn lock(&self, path: &Path, reason: Option<&str>) -> Result<()> {
        let admin_dir = self.find_linked_admin_dir(path)?;
        let lock_file = admin_dir.join("locked");
        if lock_file.exists() {
            return Err(Error::ProtectedPath(format!(
                "worktree '{}' is already locked",
                path.display()
            )));
        }
        let payload = match reason {
            Some(r) if !r.is_empty() => format!("{}\n", r.trim_end_matches('\n')),
            _ => String::new(),
        };
        fs::write(&lock_file, payload)?;
        Ok(())
    }

    /// Unlocks a previously locked linked worktree at `path`.
    pub fn unlock(&self, path: &Path) -> Result<()> {
        let admin_dir = self.find_linked_admin_dir(path)?;
        let lock_file = admin_dir.join("locked");
        if !lock_file.exists() {
            return Err(Error::Other(format!(
                "worktree '{}' is not locked",
                path.display()
            )));
        }
        fs::remove_file(&lock_file)?;
        Ok(())
    }

    /// Removes a linked worktree at `path` (both its working directory and its administrative
    /// directory under `<common_dir>/worktrees/<name>`).
    ///
    /// - Refuses removing the main worktree.
    /// - Refuses removing a locked worktree unless `options.force_locked` is true.
    /// - Refuses removing a worktree with modified or untracked files unless `options.force` is true.
    pub fn remove(&self, path: &Path, options: &WorktreeRemoveOptions) -> Result<()> {
        let admin_dir = self.find_linked_admin_dir(path)?;

        // Check lock state.
        if admin_dir.join("locked").exists() && !options.force_locked {
            return Err(Error::ProtectedPath(format!(
                "cannot remove a locked working tree '{}'",
                path.display()
            )));
        }

        let wt_path = self
            .read_admin_worktree_root(&admin_dir)
            .unwrap_or_else(|| path.to_path_buf());

        // Refuse removing the currently active worktree (matching `git worktree remove`).
        if let Some(cur_wt) = self.repo.work_tree() {
            if canonicalize_best_effort(&absolutize_path(cur_wt)?)
                == canonicalize_best_effort(&absolutize_path(&wt_path)?)
            {
                return Err(Error::ProtectedPath(format!(
                    "cannot remove the current working tree '{}'",
                    wt_path.display()
                )));
            }
        }

        // Check cleanliness before deleting unless forced.
        if !options.force && wt_path.is_dir() {
            let wt_repo = RepoPaths::from_parts(
                admin_dir.clone(),
                self.repo.common_dir().to_path_buf(),
                Some(wt_path.clone()),
                false,
            );
            let idx_path = wt_repo.index_path();
            if idx_path.is_file() {
                let mut idx = Index::read(&idx_path)?;
                let odb = Odb::open(self.repo.object_dir())?;
                let wt_refs = RefStore::open(&wt_repo)?;
                let config = Config::load(wt_repo.git_dir()).unwrap_or_default();
                let ignore = IgnoreStack::load_repo_defaults(&wt_repo, &config)
                    .unwrap_or_else(|_| IgnoreStack::new());
                let mut status_opts = crate::status::StatusOptions::default();
                status_opts.untracked = Some(0);
                status_opts.may_write_index = false;
                let report =
                    crate::status::status(&wt_repo, &odb, &wt_refs, &mut idx, &ignore, &status_opts)?;
                if !report.entries.is_empty() {
                    return Err(Error::ProtectedPath(format!(
                        "'{}' contains modified or untracked files; use force to delete it",
                        wt_path.display()
                    )));
                }
            }
        }

        // Remove working tree directory if present.
        if wt_path.exists() {
            fs::remove_dir_all(&wt_path)?;
        }

        // Remove administrative directory.
        if admin_dir.exists() {
            fs::remove_dir_all(&admin_dir)?;
        }

        // Clean up `<common_dir>/worktrees` if empty.
        let wt_admin_root = self.repo.common_dir().join("worktrees");
        if wt_admin_root.is_dir() && fs::read_dir(&wt_admin_root)?.next().is_none() {
            let _ = fs::remove_dir(&wt_admin_root);
        }

        Ok(())
    }

    // -----------------------------------------------------------------------
    // Internal helpers for WorktreeOps
    // -----------------------------------------------------------------------

    fn is_main_repo_bare(&self, common_dir: &Path) -> bool {
        if self.repo.is_bare() {
            return true;
        }
        // When invoked at the main repository (`git_dir == common_dir`), `repo.work_tree().is_none()`
        // accurately indicates a bare repository.
        if let Ok(abs_git) = absolutize_path(self.repo.git_dir()) {
            if canonicalize_best_effort(&abs_git) == *common_dir {
                return self.repo.work_tree().is_none();
            }
        }
        // When invoked from a linked worktree (`git_dir != common_dir`), inspect `<common_dir>/config`
        // for `core.bare` (and fall back to whether `<common_dir>` is named `.git`).
        if let Ok(cfg) = Config::load(common_dir) {
            if let Some(Ok(bare)) = cfg.get_bool("core.bare") {
                return bare;
            }
            if cfg.get("core.worktree").is_some() {
                return false;
            }
        }
        common_dir.file_name().and_then(|n| n.to_str()) != Some(".git")
    }

    fn inspect_main_worktree(&self) -> Result<WorktreeInfo> {
        let common_dir = canonicalize_best_effort(&absolutize_path(self.repo.common_dir())?);
        let main_is_bare = self.is_main_repo_bare(&common_dir);

        if main_is_bare {
            // A bare main repository has no checked-out branch (`head: None`, `branch: None`),
            // matching `git worktree list` and allowing its `HEAD` branch to be checked out
            // in a linked worktree.
            return Ok(WorktreeInfo {
                path: common_dir,
                head: None,
                branch: None,
                is_main: true,
                locked: false,
                prunable: false,
            });
        }

        let main_path = if self.repo.git_dir() == self.repo.common_dir() {
            self.repo
                .work_tree()
                .map(|p| absolutize_path(p).map(|a| canonicalize_best_effort(&a)))
                .transpose()?
                .unwrap_or_else(|| common_dir.clone())
        } else {
            // Invoked from a linked worktree: derive main worktree from `<common_dir>/..` if `.git`.
            if common_dir.file_name().and_then(|n| n.to_str()) == Some(".git") {
                common_dir
                    .parent()
                    .map(|p| p.to_path_buf())
                    .unwrap_or_else(|| common_dir.clone())
            } else {
                common_dir.clone()
            }
        };

        let main_repo = RepoPaths::from_parts(
            common_dir.clone(),
            common_dir,
            Some(main_path.clone()),
            false,
        );
        let refs = RefStore::open(&main_repo)?;
        let head = refs.read_head()?;
        let (head_oid, branch) = match head {
            Head::Attached { refname, id } => (Some(id), Some(refname)),
            Head::Unborn { refname } => (None, Some(refname)),
            Head::Detached { id } => (Some(id), None),
        };

        Ok(WorktreeInfo {
            path: main_path,
            head: head_oid,
            branch,
            is_main: true,
            locked: false,
            prunable: false,
        })
    }

    fn inspect_linked_worktree(&self, admin_dir: &Path) -> Result<WorktreeInfo> {
        let locked = admin_dir.join("locked").exists();
        let prunable = self.is_admin_prunable(admin_dir);
        let wt_path = self
            .read_admin_worktree_root(admin_dir)
            .unwrap_or_else(|| admin_dir.to_path_buf());

        let wt_repo = RepoPaths::from_parts(
            admin_dir.to_path_buf(),
            self.repo.common_dir().to_path_buf(),
            Some(wt_path.clone()),
            false,
        );
        let (head_oid, branch) = match RefStore::open(&wt_repo).and_then(|r| r.read_head()) {
            Ok(Head::Attached { refname, id }) => (Some(id), Some(refname)),
            Ok(Head::Unborn { refname }) => (None, Some(refname)),
            Ok(Head::Detached { id }) => (Some(id), None),
            Err(_) => (None, None),
        };

        Ok(WorktreeInfo {
            path: wt_path,
            head: head_oid,
            branch,
            is_main: false,
            locked,
            prunable,
        })
    }

    fn read_admin_worktree_root(&self, admin_dir: &Path) -> Option<PathBuf> {
        let raw = fs::read_to_string(admin_dir.join("gitdir")).ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let dot_git = PathBuf::from(trimmed);
        if dot_git.file_name().and_then(|n| n.to_str()) == Some(".git") {
            dot_git.parent().map(|p| p.to_path_buf())
        } else {
            Some(dot_git)
        }
    }

    fn is_admin_prunable(&self, admin_dir: &Path) -> bool {
        let gitdir_file = admin_dir.join("gitdir");
        let Ok(raw) = fs::read_to_string(&gitdir_file) else {
            return true;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return true;
        }
        let dot_git = PathBuf::from(trimmed);
        let Some(wt_root) = dot_git.parent() else {
            return true;
        };
        if !wt_root.is_dir() {
            return true;
        }
        if !dot_git.is_file() {
            return true;
        }
        false
    }

    fn ensure_branch_not_checked_out(&self, full_refname: &str) -> Result<()> {
        let list = self.list()?;
        for wt in &list.worktrees {
            if wt.prunable {
                continue;
            }
            if wt.branch.as_deref() == Some(full_refname) {
                return Err(Error::ProtectedPath(format!(
                    "'{}' is already checked out at '{}'",
                    full_refname,
                    wt.path.display()
                )));
            }
        }
        Ok(())
    }

    fn find_linked_admin_dir(&self, path: &Path) -> Result<PathBuf> {
        let target = canonicalize_best_effort(&absolutize_path(path)?);

        // Reject main worktree explicitly.
        let main = self.inspect_main_worktree()?;
        if canonicalize_best_effort(&main.path) == target {
            return Err(Error::ProtectedPath(format!(
                "'{}' is the main working tree",
                path.display()
            )));
        }

        let wt_admin_root = self.repo.common_dir().join("worktrees");
        if wt_admin_root.is_dir() {
            for ent in fs::read_dir(&wt_admin_root)? {
                let ent = ent?;
                let admin_dir = ent.path();
                if !admin_dir.is_dir() {
                    continue;
                }
                if let Some(wt_root) = self.read_admin_worktree_root(&admin_dir) {
                    if canonicalize_best_effort(&wt_root) == target {
                        return Ok(admin_dir);
                    }
                }
            }
        }

        Err(Error::PathNotFound(format!(
            "'{}' is not a linked working tree",
            path.display()
        )))
    }
}

// ===========================================================================
// Shared internal helpers
// ===========================================================================

#[derive(Clone, Debug)]
struct FlatEntry {
    mode: FileMode,
    id: ObjectId,
}

fn require_work_tree(repo: &RepoPaths) -> Result<&Path> {
    repo.work_tree()
        .ok_or_else(|| Error::Other("this operation must be run in a work tree".into()))
}

fn peel_to_tree_id(odb: &Odb, id: &ObjectId) -> Result<ObjectId> {
    peel(odb, id, ObjectKind::Tree)?
        .ok_or_else(|| Error::Other(format!("object {} does not peel to a tree", id)))
}

fn peel_to_commit_id(odb: &Odb, id: &ObjectId) -> Result<ObjectId> {
    peel(odb, id, ObjectKind::Commit)?
        .ok_or_else(|| Error::Other(format!("object {} does not peel to a commit", id)))
}

fn resolve_branch_or_oid(refs: &RefStore, odb: &Odb, spec: &str) -> Result<ObjectId> {
    if let Some(id) = refs.resolve(spec)? {
        return peel_to_commit_id(odb, &id);
    }
    let head_ref = format!("refs/heads/{}", spec);
    if let Some(id) = refs.resolve(&head_ref)? {
        return peel_to_commit_id(odb, &id);
    }
    let tag_ref = format!("refs/tags/{}", spec);
    if let Some(id) = refs.resolve(&tag_ref)? {
        return peel_to_commit_id(odb, &id);
    }
    if let Ok(oid) = ObjectId::from_hex(spec) {
        return peel_to_commit_id(odb, &oid);
    }
    Err(Error::PathNotFound(format!("invalid reference: {}", spec)))
}

fn normalize_branch_refname(name: &str) -> Result<RefName> {
    if name.starts_with("refs/heads/") {
        Ok(RefName::new(name)?)
    } else if name.starts_with("refs/") {
        Ok(RefName::new(name)?)
    } else {
        Ok(RefName::new(&format!("refs/heads/{}", name))?)
    }
}

fn write_or_compute_empty_tree_id(odb: &Odb) -> Result<ObjectId> {
    let empty_tree = Tree::new();
    let serialized = empty_tree.serialize();
    let id = odb.write(ObjectKind::Tree, &serialized)?;
    Ok(id)
}

fn flatten_tree_map(odb: &Odb, tree_id: &ObjectId) -> Result<BTreeMap<Vec<u8>, FlatEntry>> {
    let mut out = BTreeMap::new();
    flatten_tree_rec(odb, tree_id, &[], &mut out)?;
    Ok(out)
}

fn flatten_tree_rec(
    odb: &Odb,
    tree_id: &ObjectId,
    prefix: &[u8],
    out: &mut BTreeMap<Vec<u8>, FlatEntry>,
) -> Result<()> {
    let obj = odb
        .read(tree_id)?
        .ok_or_else(|| Error::Other(format!("missing tree object {}", tree_id)))?;
    let tree_obj = if obj.kind() == ObjectKind::Commit {
        let commit = Commit::parse(obj.data())?;
        odb.read(commit.tree())?
            .ok_or_else(|| Error::Other(format!("missing root tree {}", commit.tree())))?
    } else {
        obj
    };
    if tree_obj.kind() != ObjectKind::Tree {
        return Err(Error::Other(format!(
            "expected tree object {}, got {:?}",
            tree_id,
            tree_obj.kind()
        )));
    }
    let tree = Tree::parse(tree_obj.data())?;
    for entry in tree.entries() {
        let mut path = Vec::with_capacity(prefix.len() + entry.name().len() + 1);
        path.extend_from_slice(prefix);
        path.extend_from_slice(entry.name());
        if entry.mode() == FileMode::Tree {
            path.push(b'/');
            flatten_tree_rec(odb, entry.id(), &path, out)?;
        } else {
            out.insert(
                path,
                FlatEntry {
                    mode: entry.mode(),
                    id: *entry.id(),
                },
            );
        }
    }
    Ok(())
}

fn materialize_entry_to_path(
    odb: &Odb,
    fs_path: &Path,
    entry: &IndexEntry,
    force: bool,
) -> Result<()> {
    if entry.is_gitlink() {
        if let Ok(meta) = fs::symlink_metadata(fs_path) {
            if !meta.is_dir() {
                if force {
                    fs::remove_file(fs_path)?;
                } else {
                    return Err(Error::ProtectedPath(format!(
                        "cannot create gitlink directory over existing file '{}'",
                        fs_path.display()
                    )));
                }
            }
        }
        fs::create_dir_all(fs_path)?;
        return Ok(());
    }

    let obj = odb
        .read(entry.id())?
        .ok_or_else(|| Error::Other(format!("missing blob {}", entry.id())))?;
    if obj.kind() != ObjectKind::Blob {
        return Err(Error::Other(format!(
            "expected blob for '{}', got {:?}",
            entry.path_lossy(),
            obj.kind()
        )));
    }

    if let Some(parent) = fs_path.parent() {
        fs::create_dir_all(parent)?;
    }

    if let Ok(meta) = fs::symlink_metadata(fs_path) {
        if meta.is_dir() {
            if force {
                fs::remove_dir_all(fs_path)?;
            } else {
                remove_empty_dir_tree(fs_path)?;
            }
        } else {
            fs::remove_file(fs_path)?;
        }
    }

    write_worktree_entry_from_blob(fs_path, entry.mode(), obj.data())
}

fn write_worktree_entry_from_blob(fs_path: &Path, mode: u32, data: &[u8]) -> Result<()> {
    if mode == 0o120000 {
        #[cfg(unix)]
        {
            let target = std::ffi::OsStr::from_bytes(data);
            symlink(target, fs_path)?;
            return Ok(());
        }
        #[cfg(not(unix))]
        {
            fs::write(fs_path, data)?;
            return Ok(());
        }
    }

    fs::write(fs_path, data)?;
    #[cfg(unix)]
    {
        let perm_mode = if mode == 0o100755 { 0o755 } else { 0o644 };
        fs::set_permissions(fs_path, fs::Permissions::from_mode(perm_mode))?;
    }
    Ok(())
}

fn clear_obstructing_ancestors(wt: &Path, rel_path: &[u8]) -> Result<()> {
    for (i, &b) in rel_path.iter().enumerate() {
        if b == b'/' {
            let anc_fs = join_repo_path(wt, &rel_path[..i]);
            if let Ok(meta) = fs::symlink_metadata(&anc_fs) {
                if !meta.is_dir() {
                    fs::remove_file(&anc_fs)?;
                }
            }
        }
    }
    Ok(())
}

fn remove_empty_dir_tree(dir: &Path) -> Result<()> {
    for ent in fs::read_dir(dir)? {
        let ent = ent?;
        let ft = ent.file_type()?;
        if ft.is_dir() {
            remove_empty_dir_tree(&ent.path())?;
        } else {
            return Err(Error::ProtectedPath(format!(
                "cannot replace non-empty directory '{}'",
                dir.display()
            )));
        }
    }
    fs::remove_dir(dir)?;
    Ok(())
}

fn prune_empty_parent_dirs(work_tree: &Path, removed_path: &Path) {
    let mut cur = removed_path.parent();
    while let Some(dir) = cur {
        if dir == work_tree || !dir.starts_with(work_tree) {
            break;
        }
        match fs::remove_dir(dir) {
            Ok(()) => cur = dir.parent(),
            Err(_) => break,
        }
    }
}

fn get_or_load_base_ignore<'a>(
    repo: &RepoPaths,
    slot: &'a mut Option<IgnoreStack>,
) -> &'a IgnoreStack {
    slot.get_or_insert_with(|| {
        let cfg = Config::load(repo.git_dir()).unwrap_or_default();
        IgnoreStack::load_repo_defaults(repo, &cfg).unwrap_or_else(|_| IgnoreStack::new())
    })
}

fn is_path_ignored(work_tree: &Path, rel_path: &[u8], is_dir: bool, base: &IgnoreStack) -> bool {
    let mut stack = base.clone();
    let root_gi = work_tree.join(".gitignore");
    if root_gi.is_file() {
        let _ = stack.add_file(Path::new(""), &root_gi);
    }
    for (i, &b) in rel_path.iter().enumerate() {
        if b == b'/' {
            let anc = &rel_path[..i];
            let gi = join_repo_path(work_tree, anc).join(".gitignore");
            if gi.is_file() {
                let _ = stack.add_file(
                    Path::new(&String::from_utf8_lossy(anc).into_owned()),
                    &gi,
                );
            }
        }
    }
    stack.check_with_parents(rel_path, is_dir) == MatchResult::Ignored
}

fn dir_has_unremoved_unignored_files(
    wt: &Path,
    rel_dir: &[u8],
    to_remove: &HashSet<&[u8]>,
    base_ignore: &IgnoreStack,
) -> bool {
    let dir_fs = join_repo_path(wt, rel_dir);
    let Ok(rd) = fs::read_dir(&dir_fs) else {
        return false;
    };
    for ent in rd.flatten() {
        let name = os_str_to_bytes(&ent.file_name());
        if name == b"." || name == b".." {
            continue;
        }
        // Never treat an embedded `.git` inside a subdirectory as removable.
        if name == b".git" {
            return true;
        }
        let child_rel = join_rel(rel_dir, &name);
        if let Ok(ft) = ent.file_type() {
            if ft.is_dir() {
                if is_path_ignored(wt, &child_rel, true, base_ignore) {
                    continue;
                }
                if dir_has_unremoved_unignored_files(wt, &child_rel, to_remove, base_ignore) {
                    return true;
                }
            } else if !to_remove.contains(child_rel.as_slice())
                && !is_path_ignored(wt, &child_rel, false, base_ignore)
            {
                return true;
            }
        }
    }
    false
}

fn remove_df_index_conflicts(index: &mut Index, path: &[u8]) {
    // Remove ancestor file entries (e.g. `a` when inserting `a/b`) and descendant entries
    // (e.g. `a/b` when inserting `a`).
    let mut to_drop: Vec<Vec<u8>> = Vec::new();
    for e in index.entries() {
        let ep = e.path();
        if is_strict_descendant(ep, path) || is_strict_descendant(path, ep) {
            to_drop.push(ep.to_vec());
        }
    }
    to_drop.sort();
    to_drop.dedup();
    for p in to_drop {
        index.remove(&p, None);
    }
}

fn is_strict_descendant(path: &[u8], dir: &[u8]) -> bool {
    path.len() > dir.len() && path.starts_with(dir) && path[dir.len()] == b'/'
}

fn join_rel(dir: &[u8], name: &[u8]) -> Vec<u8> {
    if dir.is_empty() {
        return name.to_vec();
    }
    let mut out = Vec::with_capacity(dir.len() + 1 + name.len());
    out.extend_from_slice(dir);
    out.push(b'/');
    out.extend_from_slice(name);
    out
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

fn normalize_input_paths(work_tree: &Path, paths: &[PathBuf]) -> Result<Vec<Vec<u8>>> {
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        out.push(normalize_single_path(work_tree, p)?);
    }
    Ok(out)
}

fn normalize_single_path(work_tree: &Path, path: &Path) -> Result<Vec<u8>> {
    if path.is_absolute() {
        if let Ok(stripped) = path.strip_prefix(work_tree) {
            return normalize_rel_path_raw(stripped);
        }
        if let (Ok(canon_wt), Ok(canon_p)) = (
            fs::canonicalize(work_tree),
            canonicalize_allow_missing(path),
        ) {
            if let Ok(stripped) = canon_p.strip_prefix(&canon_wt) {
                return normalize_rel_path_raw(stripped);
            }
        }
        return Err(Error::ProtectedPath(format!(
            "'{}' is outside repository at '{}'",
            path.display(),
            work_tree.display()
        )));
    }
    normalize_rel_path_raw(path)
}

fn normalize_rel_path_raw(path: &Path) -> Result<Vec<u8>> {
    let mut parts: Vec<Vec<u8>> = Vec::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => {
                let bytes = os_str_to_bytes(seg);
                if !bytes.is_empty() {
                    parts.push(bytes);
                }
            }
            Component::ParentDir => {
                if parts.pop().is_none() {
                    return Err(Error::ProtectedPath(format!(
                        "'{}' escapes repository root",
                        path.display()
                    )));
                }
            }
            Component::RootDir | Component::Prefix(_) => {}
        }
    }
    let mut out = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            out.push(b'/');
        }
        out.extend_from_slice(part);
    }
    Ok(out)
}

fn build_effective_pathspec(
    work_tree: &Path,
    paths: &[PathBuf],
    extra: &Option<Pathspec>,
) -> Result<Option<Pathspec>> {
    if paths.is_empty() {
        return Ok(extra.clone());
    }
    let rels = normalize_input_paths(work_tree, paths)?;
    if rels.iter().any(|r| r.is_empty()) {
        return Ok(extra.clone());
    }
    let mut patterns: Vec<String> = rels
        .into_iter()
        .map(|r| String::from_utf8_lossy(&r).into_owned())
        .collect();
    if let Some(ps) = extra {
        patterns.extend(ps.patterns().iter().cloned());
    }
    Ok(Some(Pathspec::from_patterns(&patterns)?))
}

fn matches_pathspec(ps: &Option<Pathspec>, rel: &[u8], is_dir: bool) -> bool {
    match ps {
        Some(spec) => spec.matches(rel, is_dir),
        None => true,
    }
}

fn format_missing_paths(paths: &[PathBuf]) -> String {
    if paths.is_empty() {
        return "pathspec did not match any file(s)".into();
    }
    let joined: Vec<String> = paths.iter().map(|p| p.display().to_string()).collect();
    format!("pathspec '{}' did not match any file(s)", joined.join(", "))
}

fn absolutize_path(path: &Path) -> Result<PathBuf> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    Ok(normalize_lexical(&abs))
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn canonicalize_allow_missing(path: &Path) -> std::io::Result<PathBuf> {
    if let Ok(c) = fs::canonicalize(path) {
        return Ok(c);
    }
    let mut tail = Vec::new();
    let mut cur = path;
    while let Some(name) = cur.file_name() {
        tail.push(name.to_os_string());
        cur = match cur.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => break,
        };
        if let Ok(mut base) = fs::canonicalize(cur) {
            for seg in tail.into_iter().rev() {
                base.push(seg);
            }
            return Ok(base);
        }
    }
    Ok(normalize_lexical(path))
}

fn canonicalize_best_effort(path: &Path) -> PathBuf {
    canonicalize_allow_missing(path).unwrap_or_else(|_| normalize_lexical(path))
}

fn canonicalize_parent_plus_name(path: &Path) -> PathBuf {
    if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        if let Ok(canon_parent) = fs::canonicalize(parent) {
            return canon_parent.join(name);
        }
    }
    normalize_lexical(path)
}

fn is_same_dir_prefix(path: &Path, prefix: &Path) -> bool {
    let c_path = canonicalize_best_effort(path);
    let c_prefix = canonicalize_best_effort(prefix);
    c_path.starts_with(&c_prefix)
}

fn allocate_worktree_admin_name(wt_admin_root: &Path, target_wt: &Path) -> String {
    let base = target_wt
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty() && !s.starts_with('.'))
        .unwrap_or("worktree")
        .to_string();

    if !wt_admin_root.join(&base).exists() {
        return base;
    }
    for n in 1u32.. {
        let candidate = format!("{}{}", base, n);
        if !wt_admin_root.join(&candidate).exists() {
            return candidate;
        }
    }
    unreachable!()
}

/// Returns the current Unix epoch seconds (used by callers constructing `expire` cutoffs).
#[allow(dead_code)]
fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{
        add_paths, clean_paths, ls_files, move_paths, read_tree_into_worktree, remove_paths,
        update_index_entries, AddOptions, CleanOptions, LsFilesOptions, MoveOptions,
        RemoveOptions, UpdateIndexOptions,
    };
    use crate::status::{status, StatusOptions, StatusState};
    use rgit_object::{Commit, Signature, Timestamp};
    use rgit_refs_config::RepoOverrides;
    use rgit_revwalk_diff::IndexView;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit_wt_test_{}_{}_{}",
            label,
            std::process::id(),
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn init_repo(dir: &Path) -> (RepoPaths, Odb, RefStore) {
        let git_dir = dir.join(".git");
        fs::create_dir_all(git_dir.join("objects/info")).unwrap();
        fs::create_dir_all(git_dir.join("objects/pack")).unwrap();
        fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
        fs::create_dir_all(git_dir.join("refs/tags")).unwrap();
        fs::write(git_dir.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            git_dir.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n",
        )
        .unwrap();
        let repo = RepoPaths::from_parts(git_dir.clone(), git_dir, Some(dir.to_path_buf()), false);
        let odb = Odb::open(repo.object_dir()).unwrap();
        let refs = RefStore::open(&repo).unwrap();
        (repo, odb, refs)
    }

    fn make_commit(
        odb: &Odb,
        refs: &RefStore,
        branch: &str,
        tree_id: ObjectId,
        parents: Vec<ObjectId>,
        msg: &str,
    ) -> ObjectId {
        let sig = Signature::new("Test User", "test@example.com", Timestamp::new(1700000000, 0));
        let commit = Commit::new(tree_id, parents, sig.clone(), sig, Vec::new(), msg.to_string());
        let cid = odb.write(ObjectKind::Commit, &commit.serialize()).unwrap();
        let refname = RefName::new(branch).unwrap();
        refs.update(&refname, &cid, None, Some(msg)).unwrap();
        cid
    }

    fn stage_and_commit(
        repo: &RepoPaths,
        odb: &Odb,
        refs: &RefStore,
        index: &mut Index,
        branch: &str,
        parents: Vec<ObjectId>,
        msg: &str,
    ) -> (ObjectId, ObjectId) {
        let ignore = IgnoreStack::new();
        let mut opts = AddOptions::default();
        opts.all = true;
        add_paths(repo, odb, index, &ignore, &[], &opts).unwrap();
        let tree_id = index.write_tree_and_cache(odb).unwrap();
        index
            .write_and_update_mtime(&repo.index_path(), &IndexWriteOptions::default())
            .unwrap();
        let cid = make_commit(odb, refs, branch, tree_id, parents, msg);
        (cid, tree_id)
    }

    // -----------------------------------------------------------------------
    // 1. checkout_index tests
    // -----------------------------------------------------------------------

    #[test]
    fn checkout_index_all_selective_force_prefix_stages_and_special_modes() {
        let dir = temp_dir("checkout_index");
        let (repo, odb, _refs) = init_repo(&dir);
        let mut index = Index::new();

        let b_plain = odb.write(ObjectKind::Blob, b"hello\n").unwrap();
        let b_exec = odb.write(ObjectKind::Blob, b"#!/bin/sh\necho hi\n").unwrap();
        let b_link = odb.write(ObjectKind::Blob, b"plain.txt").unwrap();
        let b_sub = odb.write(ObjectKind::Blob, b"nested\n").unwrap();
        let gitlink_oid = ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap();

        index.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            b_plain,
            0,
            b"plain.txt".to_vec(),
            EntryFlags::new(),
        ));
        index.insert(IndexEntry::new(
            StatData::default(),
            0o100755,
            b_exec,
            0,
            b"run.sh".to_vec(),
            EntryFlags::new(),
        ));
        index.insert(IndexEntry::new(
            StatData::default(),
            0o120000,
            b_link,
            0,
            b"link.txt".to_vec(),
            EntryFlags::new(),
        ));
        index.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            b_sub,
            0,
            b"sub/inner.txt".to_vec(),
            EntryFlags::new(),
        ));
        index.insert(IndexEntry::new(
            StatData::default(),
            0o160000,
            gitlink_oid,
            0,
            b"ext/submod".to_vec(),
            EntryFlags::new(),
        ));

        // Checkout all stage-0 entries.
        let mut opts = CheckoutIndexOptions::default();
        opts.all = true;
        opts.update_stat = true;
        let written = checkout_index(&repo, &odb, &mut index, &[], &opts).unwrap();
        assert_eq!(written.len(), 5);
        assert_eq!(fs::read(dir.join("plain.txt")).unwrap(), b"hello\n");
        assert_eq!(fs::read(dir.join("sub/inner.txt")).unwrap(), b"nested\n");
        assert!(dir.join("ext/submod").is_dir());

        #[cfg(unix)]
        {
            let exec_mode = fs::symlink_metadata(dir.join("run.sh")).unwrap().permissions().mode();
            assert_eq!(exec_mode & 0o111, 0o111);
            let link_meta = fs::symlink_metadata(dir.join("link.txt")).unwrap();
            assert!(link_meta.file_type().is_symlink());
            assert_eq!(fs::read_link(dir.join("link.txt")).unwrap(), PathBuf::from("plain.txt"));
        }

        // Stat cache updated for stage-0 entries.
        assert!(!index.get(b"plain.txt", 0).unwrap().stat().is_zero());

        // Without force, existing modified file is NOT overwritten.
        fs::write(dir.join("plain.txt"), b"local edit\n").unwrap();
        let no_force = CheckoutIndexOptions {
            force: false,
            all: false,
            stage: None,
            prefix: None,
            ignore_missing: false,
            update_stat: false,
        };
        let written2 =
            checkout_index(&repo, &odb, &mut index, &[PathBuf::from("plain.txt")], &no_force)
                .unwrap();
        assert!(written2.is_empty());
        assert_eq!(fs::read(dir.join("plain.txt")).unwrap(), b"local edit\n");

        // With force, it IS overwritten.
        let with_force = CheckoutIndexOptions {
            force: true,
            ..no_force.clone()
        };
        let written3 =
            checkout_index(&repo, &odb, &mut index, &[PathBuf::from("plain.txt")], &with_force)
                .unwrap();
        assert_eq!(written3, vec![b"plain.txt".to_vec()]);
        assert_eq!(fs::read(dir.join("plain.txt")).unwrap(), b"hello\n");

        // `--prefix` export writes under prefix without overwriting repo files.
        let prefix_opts = CheckoutIndexOptions {
            force: true,
            all: true,
            stage: None,
            prefix: Some("export/".to_string()),
            ignore_missing: false,
            update_stat: false,
        };
        checkout_index(&repo, &odb, &mut index, &[], &prefix_opts).unwrap();
        assert_eq!(fs::read(dir.join("export/plain.txt")).unwrap(), b"hello\n");
        assert_eq!(fs::read(dir.join("export/sub/inner.txt")).unwrap(), b"nested\n");

        // Stage-specific checkout (conflict stages 2 and 3).
        let b_ours = odb.write(ObjectKind::Blob, b"ours\n").unwrap();
        let b_theirs = odb.write(ObjectKind::Blob, b"theirs\n").unwrap();
        index.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            b_ours,
            2,
            b"conflict.txt".to_vec(),
            EntryFlags::new(),
        ));
        index.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            b_theirs,
            3,
            b"conflict.txt".to_vec(),
            EntryFlags::new(),
        ));
        let stage3_opts = CheckoutIndexOptions {
            force: true,
            all: false,
            stage: Some(3),
            prefix: None,
            ignore_missing: false,
            update_stat: false,
        };
        checkout_index(
            &repo,
            &odb,
            &mut index,
            &[PathBuf::from("conflict.txt")],
            &stage3_opts,
        )
        .unwrap();
        assert_eq!(fs::read(dir.join("conflict.txt")).unwrap(), b"theirs\n");

        // Missing path fails unless `ignore_missing`.
        assert!(checkout_index(
            &repo,
            &odb,
            &mut index,
            &[PathBuf::from("does-not-exist.txt")],
            &no_force,
        )
        .is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // 2. checkout_tree tests (safe switch, dirty protection, force, D/F, modes, gitlinks)
    // -----------------------------------------------------------------------

    #[test]
    fn checkout_tree_safe_switch_preserves_untouched_edits_and_protects_dirty_and_untracked() {
        let dir = temp_dir("checkout_tree_safe");
        let (repo, odb, refs) = init_repo(&dir);
        let mut index = Index::new();

        // Commit A on main: keep.txt, shared.txt (v1), only_a.txt, df_path (file), deep/gone.txt.
        fs::write(dir.join("keep.txt"), b"keep\n").unwrap();
        fs::write(dir.join("shared.txt"), b"v1\n").unwrap();
        fs::write(dir.join("only_a.txt"), b"a\n").unwrap();
        fs::write(dir.join("df_path"), b"i am a file\n").unwrap();
        fs::create_dir_all(dir.join("deep/nested")).unwrap();
        fs::write(dir.join("deep/nested/gone.txt"), b"gone\n").unwrap();
        let (cid_a, tree_a) = stage_and_commit(
            &repo,
            &odb,
            &refs,
            &mut index,
            "refs/heads/main",
            vec![],
            "commit A",
        );

        // Commit B on feature: keep.txt (same), shared.txt (v2), only_b.txt (exec + symlink + gitlink),
        // df_path/child.txt (directory replaces file!).
        fs::write(dir.join("shared.txt"), b"v2\n").unwrap();
        fs::remove_file(dir.join("only_a.txt")).unwrap();
        fs::remove_file(dir.join("df_path")).unwrap();
        fs::create_dir_all(dir.join("df_path")).unwrap();
        fs::write(dir.join("df_path/child.txt"), b"now inside dir\n").unwrap();
        fs::remove_file(dir.join("deep/nested/gone.txt")).unwrap();
        fs::write(dir.join("run.sh"), b"#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        {
            fs::set_permissions(dir.join("run.sh"), fs::Permissions::from_mode(0o755)).unwrap();
            symlink("shared.txt", dir.join("sym.txt")).unwrap();
        }
        let ignore = IgnoreStack::new();
        let mut add_opts = AddOptions::default();
        add_opts.all = true;
        add_paths(&repo, &odb, &mut index, &ignore, &[], &add_opts).unwrap();
        // Add a passive gitlink entry into commit B's index.
        let sub_oid = ObjectId::from_hex("2222222222222222222222222222222222222222").unwrap();
        index.insert(IndexEntry::new(
            StatData::default(),
            0o160000,
            sub_oid,
            0,
            b"submod".to_vec(),
            EntryFlags::new(),
        ));
        let tree_b = index.write_tree_and_cache(&odb).unwrap();
        let cid_b = make_commit(
            &odb,
            &refs,
            "refs/heads/feature",
            tree_b,
            vec![cid_a],
            "commit B",
        );

        // Reset worktree/index back to commit A cleanly.
        checkout_tree(
            &repo,
            &odb,
            &mut index,
            Some(&tree_b),
            &tree_a,
            &CheckoutTreeOptions::forced(),
        )
        .unwrap();
        assert!(dir.join("df_path").is_file());
        assert!(dir.join("only_a.txt").is_file());
        assert!(!dir.join("run.sh").exists());
        assert!(!dir.join("sym.txt").exists());

        // 1. Dirty protection: modify `shared.txt` (which changes in B) -> safe switch MUST fail
        //    without mutating disk or index.
        fs::write(dir.join("shared.txt"), b"dirty edit\n").unwrap();
        let err = checkout_tree(
            &repo,
            &odb,
            &mut index,
            Some(&cid_a),
            &cid_b,
            &CheckoutTreeOptions::safe(),
        );
        assert!(err.is_err());
        assert_eq!(fs::read(dir.join("shared.txt")).unwrap(), b"dirty edit\n");
        assert!(dir.join("only_a.txt").is_file());

        // Restore `shared.txt` cleanly.
        fs::write(dir.join("shared.txt"), b"v1\n").unwrap();

        // 2. Untracked file protection: create untracked `run.sh` with different content -> safe switch MUST fail.
        fs::write(dir.join("run.sh"), b"untracked colliding file\n").unwrap();
        let err = checkout_tree(
            &repo,
            &odb,
            &mut index,
            Some(&cid_a),
            &cid_b,
            &CheckoutTreeOptions::safe(),
        );
        assert!(err.is_err());
        assert_eq!(
            fs::read(dir.join("run.sh")).unwrap(),
            b"untracked colliding file\n"
        );
        fs::remove_file(dir.join("run.sh")).unwrap();

        // 3. Safe switch preserving untouched local edit on `keep.txt` + D/F transition + empty dir cleanup.
        fs::write(dir.join("keep.txt"), b"my local untouched edit\n").unwrap();
        let report = checkout_tree(
            &repo,
            &odb,
            &mut index,
            Some(&cid_a),
            &cid_b,
            &CheckoutTreeOptions::safe(),
        )
        .unwrap();
        assert_eq!(
            fs::read(dir.join("keep.txt")).unwrap(),
            b"my local untouched edit\n"
        );
        assert!(report.preserved_local_changes.contains(&b"keep.txt".to_vec()));
        assert_eq!(fs::read(dir.join("shared.txt")).unwrap(), b"v2\n");
        assert!(!dir.join("only_a.txt").exists());
        assert!(!dir.join("deep").exists(), "empty parent dirs should be pruned");
        assert!(dir.join("df_path").is_dir());
        assert_eq!(
            fs::read(dir.join("df_path/child.txt")).unwrap(),
            b"now inside dir\n"
        );
        assert!(dir.join("submod").is_dir());
        #[cfg(unix)]
        {
            let m = fs::symlink_metadata(dir.join("run.sh")).unwrap().permissions().mode();
            assert_eq!(m & 0o111, 0o111);
            assert!(fs::symlink_metadata(dir.join("sym.txt")).unwrap().file_type().is_symlink());
            assert_eq!(fs::read_link(dir.join("sym.txt")).unwrap(), PathBuf::from("shared.txt"));
        }

        // 4. Reverse D/F switch (dir -> file) under force, wiping local edit on `keep.txt`.
        let report_back = checkout_tree(
            &repo,
            &odb,
            &mut index,
            Some(&cid_b),
            &cid_a,
            &CheckoutTreeOptions::forced(),
        )
        .unwrap();
        assert!(!report_back.updated.is_empty());
        assert_eq!(fs::read(dir.join("keep.txt")).unwrap(), b"keep\n");
        assert!(dir.join("df_path").is_file());
        assert_eq!(fs::read(dir.join("df_path")).unwrap(), b"i am a file\n");

        // 5. update_head helper: Branch, CreateBranch, Detach, Orphan.
        let h_feat = update_head(&repo, &HeadTarget::Branch("feature".into()), Some("switch")).unwrap();
        assert_eq!(
            h_feat,
            Head::Attached {
                refname: "refs/heads/feature".into(),
                id: cid_b
            }
        );
        let h_new = update_head(
            &repo,
            &HeadTarget::CreateBranch {
                name: "topic".into(),
                commit: cid_a,
                force: false,
            },
            Some("checkout -b topic"),
        )
        .unwrap();
        assert_eq!(
            h_new,
            Head::Attached {
                refname: "refs/heads/topic".into(),
                id: cid_a
            }
        );
        // Duplicate create without force fails.
        assert!(update_head(
            &repo,
            &HeadTarget::CreateBranch {
                name: "topic".into(),
                commit: cid_b,
                force: false,
            },
            None,
        )
        .is_err());
        let h_det = update_head(&repo, &HeadTarget::Detach(cid_b), Some("detach")).unwrap();
        assert_eq!(h_det, Head::Detached { id: cid_b });
        let h_orph = update_head(&repo, &HeadTarget::Orphan("docs".into()), None).unwrap();
        assert_eq!(
            h_orph,
            Head::Unborn {
                refname: "refs/heads/docs".into()
            }
        );

        let _ = fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // 3. restore_paths tests (--staged, --worktree, --source, --ours/--theirs)
    // -----------------------------------------------------------------------

    #[test]
    fn restore_paths_staged_worktree_source_and_conflict_sides() {
        let dir = temp_dir("restore_paths");
        let (repo, odb, refs) = init_repo(&dir);
        let mut index = Index::new();

        fs::write(dir.join("a.txt"), b"v1\n").unwrap();
        fs::write(dir.join("b.txt"), b"b1\n").unwrap();
        let (cid1, _t1) = stage_and_commit(
            &repo,
            &odb,
            &refs,
            &mut index,
            "refs/heads/main",
            vec![],
            "c1",
        );

        fs::write(dir.join("a.txt"), b"v2\n").unwrap();
        fs::write(dir.join("b.txt"), b"b2\n").unwrap();
        let (_cid2, _t2) = stage_and_commit(
            &repo,
            &odb,
            &refs,
            &mut index,
            "refs/heads/main",
            vec![cid1],
            "c2",
        );

        // 1. Default restore (worktree only from index): discard worktree edit.
        fs::write(dir.join("a.txt"), b"dirty wt\n").unwrap();
        let rep = restore_paths(
            &repo,
            &odb,
            &mut index,
            &[PathBuf::from("a.txt")],
            &RestoreOptions::default(),
        )
        .unwrap();
        assert_eq!(rep.worktree_paths, vec![b"a.txt".to_vec()]);
        assert!(rep.staged_paths.is_empty());
        assert_eq!(fs::read(dir.join("a.txt")).unwrap(), b"v2\n");

        // 2. `--staged`: unstage modified and newly added files back to HEAD without touching worktree.
        fs::write(dir.join("a.txt"), b"v3-staged\n").unwrap();
        fs::write(dir.join("new.txt"), b"brand new\n").unwrap();
        let ignore = IgnoreStack::new();
        let mut add_opts = AddOptions::default();
        add_opts.all = true;
        add_paths(&repo, &odb, &mut index, &ignore, &[], &add_opts).unwrap();
        assert!(index.get(b"new.txt", 0).is_some());

        let rep_staged = restore_paths(
            &repo,
            &odb,
            &mut index,
            &[PathBuf::from("a.txt"), PathBuf::from("new.txt")],
            &RestoreOptions {
                staged: true,
                worktree: false,
                source: None,
                conflict_side: None,
                pathspec: None,
            },
        )
        .unwrap();
        assert_eq!(
            rep_staged.staged_paths,
            vec![b"a.txt".to_vec(), b"new.txt".to_vec()]
        );
        assert!(rep_staged.worktree_paths.is_empty());
        assert!(index.get(b"new.txt", 0).is_none());
        // Worktree still holds v3-staged.
        assert_eq!(fs::read(dir.join("a.txt")).unwrap(), b"v3-staged\n");
        let v2_blob = odb.write(ObjectKind::Blob, b"v2\n").unwrap();
        assert_eq!(*index.get(b"a.txt", 0).unwrap().id(), v2_blob);

        // 3. `--source <cid1> --worktree` (without `--staged`): worktree gets v1, index stays v2.
        let rep_src = restore_paths(
            &repo,
            &odb,
            &mut index,
            &[PathBuf::from("a.txt")],
            &RestoreOptions {
                staged: false,
                worktree: true,
                source: Some(cid1),
                conflict_side: None,
                pathspec: None,
            },
        )
        .unwrap();
        assert_eq!(rep_src.worktree_paths, vec![b"a.txt".to_vec()]);
        assert_eq!(fs::read(dir.join("a.txt")).unwrap(), b"v1\n");
        assert_eq!(*index.get(b"a.txt", 0).unwrap().id(), v2_blob);

        // 4. `--source <cid1> --staged --worktree`: both index and worktree get b1.
        let rep_both = restore_paths(
            &repo,
            &odb,
            &mut index,
            &[PathBuf::from("b.txt")],
            &RestoreOptions {
                staged: true,
                worktree: true,
                source: Some(cid1),
                conflict_side: None,
                pathspec: None,
            },
        )
        .unwrap();
        assert_eq!(rep_both.staged_paths, vec![b"b.txt".to_vec()]);
        assert_eq!(rep_both.worktree_paths, vec![b"b.txt".to_vec()]);
        assert_eq!(fs::read(dir.join("b.txt")).unwrap(), b"b1\n");
        let b1_blob = odb.write(ObjectKind::Blob, b"b1\n").unwrap();
        assert_eq!(*index.get(b"b.txt", 0).unwrap().id(), b1_blob);

        // 5. Conflict stages: unmerged path fails without --ours/--theirs, succeeds with each.
        let base_id = odb.write(ObjectKind::Blob, b"base\n").unwrap();
        let ours_id = odb.write(ObjectKind::Blob, b"ours content\n").unwrap();
        let theirs_id = odb.write(ObjectKind::Blob, b"theirs content\n").unwrap();
        index.remove(b"a.txt", None);
        for (stage, id) in [(1u8, base_id), (2, ours_id), (3, theirs_id)] {
            index.insert(IndexEntry::new(
                StatData::default(),
                0o100644,
                id,
                stage,
                b"a.txt".to_vec(),
                EntryFlags::new(),
            ));
        }

        // Refused without conflict_side.
        assert!(restore_paths(
            &repo,
            &odb,
            &mut index,
            &[PathBuf::from("a.txt")],
            &RestoreOptions::default(),
        )
        .is_err());

        // `--ours` writes stage 2.
        restore_paths(
            &repo,
            &odb,
            &mut index,
            &[PathBuf::from("a.txt")],
            &RestoreOptions {
                staged: false,
                worktree: true,
                source: None,
                conflict_side: Some(ConflictSide::Ours),
                pathspec: None,
            },
        )
        .unwrap();
        assert_eq!(fs::read(dir.join("a.txt")).unwrap(), b"ours content\n");

        // `--theirs` writes stage 3.
        restore_paths(
            &repo,
            &odb,
            &mut index,
            &[PathBuf::from("a.txt")],
            &RestoreOptions {
                staged: false,
                worktree: true,
                source: None,
                conflict_side: Some(ConflictSide::Theirs),
                pathspec: None,
            },
        )
        .unwrap();
        assert_eq!(fs::read(dir.join("a.txt")).unwrap(), b"theirs content\n");

        let _ = fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // 4. WorktreeOps tests (list, add, duplicate guard, lock/unlock, repair, prune, remove)
    // -----------------------------------------------------------------------

    #[test]
    fn worktree_ops_full_lifecycle_add_list_lock_repair_prune_and_remove() {
        let root = temp_dir("worktree_ops");
        let main_dir = root.join("main_repo");
        fs::create_dir_all(&main_dir).unwrap();
        let (repo, odb, refs) = init_repo(&main_dir);
        let mut index = Index::new();

        fs::write(main_dir.join("README.md"), b"main content\n").unwrap();
        fs::create_dir_all(main_dir.join("src")).unwrap();
        fs::write(main_dir.join("src/lib.rs"), b"pub fn x() {}\n").unwrap();
        let (cid1, _t1) = stage_and_commit(
            &repo,
            &odb,
            &refs,
            &mut index,
            "refs/heads/main",
            vec![],
            "initial",
        );

        // Create an extra branch `existing-br` pointing at cid1.
        refs.update(
            &RefName::new("refs/heads/existing-br").unwrap(),
            &cid1,
            Some(&ObjectId::null()),
            Some("create existing-br"),
        )
        .unwrap();

        let wt_ops = WorktreeOps::new(&repo);

        // Initial list: only main worktree.
        let list0 = wt_ops.list().unwrap();
        assert_eq!(list0.worktrees.len(), 1);
        assert!(list0.worktrees[0].is_main);
        assert_eq!(list0.worktrees[0].branch.as_deref(), Some("refs/heads/main"));
        assert_eq!(list0.worktrees[0].head, Some(cid1));

        // Duplicate checkout guard: `main` is already checked out in main worktree.
        let wt_dup = root.join("wt_dup");
        assert!(wt_ops.add(&wt_dup, Some("main"), false, false).is_err());
        assert!(!wt_dup.exists());

        // 1. Add linked worktree with new branch (`-b feat-a`).
        let wt_new = root.join("wt_new");
        wt_ops.add(&wt_new, Some("feat-a"), true, false).unwrap();
        assert!(wt_new.join(".git").is_file());
        assert_eq!(fs::read(wt_new.join("README.md")).unwrap(), b"main content\n");
        assert_eq!(fs::read(wt_new.join("src/lib.rs")).unwrap(), b"pub fn x() {}\n");

        // Verify RepoPaths::discover works inside the linked worktree!
        let discovered = RepoPaths::discover(&wt_new, &RepoOverrides::default()).unwrap();
        assert_eq!(
            fs::canonicalize(discovered.common_dir()).unwrap(),
            fs::canonicalize(repo.common_dir()).unwrap()
        );
        assert_ne!(discovered.git_dir(), discovered.common_dir());
        assert!(discovered.git_dir().join("commondir").is_file());
        assert!(discovered.git_dir().join("gitdir").is_file());
        assert!(discovered.git_dir().join("HEAD").is_file());
        assert!(discovered.index_path().is_file());

        // 2. Add linked worktree checking out existing branch `existing-br`.
        let wt_existing = root.join("wt_existing");
        wt_ops
            .add(&wt_existing, Some("existing-br"), false, false)
            .unwrap();
        // Trying to check out `existing-br` a second time MUST fail.
        let wt_existing_dup = root.join("wt_existing_dup");
        assert!(wt_ops
            .add(&wt_existing_dup, Some("existing-br"), false, false)
            .is_err());

        // 3. Add detached linked worktree.
        let wt_detach = root.join("wt_detach");
        wt_ops.add(&wt_detach, None, false, true).unwrap();

        let list3 = wt_ops.list().unwrap();
        assert_eq!(list3.worktrees.len(), 4);
        assert!(list3.worktrees[0].is_main);
        let det_info = list3
            .worktrees
            .iter()
            .find(|w| fs::canonicalize(&w.path).ok() == fs::canonicalize(&wt_detach).ok())
            .unwrap();
        assert_eq!(det_info.branch, None);
        assert_eq!(det_info.head, Some(cid1));
        assert!(!det_info.locked);
        assert!(!det_info.prunable);

        // 4. Lock & unlock (with reason).
        wt_ops.lock(&wt_new, Some("on removable drive")).unwrap();
        // Locking an already locked worktree fails.
        assert!(wt_ops.lock(&wt_new, None).is_err());
        // Locking main worktree fails.
        assert!(wt_ops.lock(&main_dir, None).is_err());

        let list_locked = wt_ops.list().unwrap();
        let locked_info = list_locked
            .worktrees
            .iter()
            .find(|w| w.branch.as_deref() == Some("refs/heads/feat-a"))
            .unwrap();
        assert!(locked_info.locked);
        // Verify lock reason persisted.
        let lock_file = discovered.git_dir().join("locked");
        assert_eq!(fs::read_to_string(&lock_file).unwrap(), "on removable drive\n");

        // 5. Move a linked worktree directory and run `repair`.
        let wt_moved = root.join("wt_existing_moved");
        fs::rename(&wt_existing, &wt_moved).unwrap();
        // Before repair, `existing-br` worktree appears prunable (old path vanished).
        let list_before_repair = wt_ops.list().unwrap();
        let broken = list_before_repair
            .worktrees
            .iter()
            .find(|w| w.branch.as_deref() == Some("refs/heads/existing-br"))
            .unwrap();
        assert!(broken.prunable);

        wt_ops.repair(&[wt_moved.clone()]).unwrap();
        let list_after_repair = wt_ops.list().unwrap();
        let fixed = list_after_repair
            .worktrees
            .iter()
            .find(|w| w.branch.as_deref() == Some("refs/heads/existing-br"))
            .unwrap();
        assert!(!fixed.prunable);
        assert_eq!(
            fs::canonicalize(&fixed.path).unwrap(),
            fs::canonicalize(&wt_moved).unwrap()
        );
        // Discovery from the moved worktree succeeds after repair.
        assert!(RepoPaths::discover(&wt_moved, &RepoOverrides::default()).is_ok());

        // 6. Prune: delete `wt_detach` and `wt_new` directories; `wt_new` is locked so MUST be skipped.
        fs::remove_dir_all(&wt_detach).unwrap();
        fs::remove_dir_all(&wt_new).unwrap();

        // Dry run reports only `wt_detach` admin dir and does not delete it.
        let dry = wt_ops.prune(true, None).unwrap();
        assert_eq!(dry.len(), 1);
        assert!(dry[0].exists());

        // Expire in the distant past (epoch 1) skips recently created entries.
        let exp_skip = wt_ops.prune(false, Some(1)).unwrap();
        assert!(exp_skip.is_empty());
        assert!(dry[0].exists());

        // Real prune removes `wt_detach` admin dir, keeps locked `wt_new` admin dir.
        let pruned = wt_ops.prune(false, None).unwrap();
        assert_eq!(pruned.len(), 1);
        assert!(!pruned[0].exists());
        assert!(discovered.git_dir().exists(), "locked worktree must not be pruned");

        // Unlock `wt_new` and prune again -> now `wt_new` admin dir is cleaned up too.
        wt_ops.unlock(&wt_new).unwrap();
        let pruned2 = wt_ops.prune(false, None).unwrap();
        assert_eq!(pruned2.len(), 1);
        assert!(!discovered.git_dir().exists());

        // 7. Remove: refuses dirty worktree without force, succeeds with force, refuses locked without force_locked.
        fs::write(wt_moved.join("untracked.txt"), b"dirty\n").unwrap();
        assert!(wt_ops
            .remove(&wt_moved, &WorktreeRemoveOptions::default())
            .is_err());
        assert!(wt_moved.exists());

        wt_ops.lock(&wt_moved, Some("keep")).unwrap();
        assert!(wt_ops
            .remove(
                &wt_moved,
                &WorktreeRemoveOptions {
                    force: true,
                    force_locked: false,
                }
            )
            .is_err());

        wt_ops
            .remove(
                &wt_moved,
                &WorktreeRemoveOptions {
                    force: true,
                    force_locked: true,
                },
            )
            .unwrap();
        assert!(!wt_moved.exists());
        let final_list = wt_ops.list().unwrap();
        assert_eq!(final_list.worktrees.len(), 1);
        assert!(final_list.worktrees[0].is_main);

        let _ = fs::remove_dir_all(&root);
    }

    // -----------------------------------------------------------------------
    // 5. Full crate end-to-end integration test (T/7 acceptance criteria)
    // -----------------------------------------------------------------------

    #[test]
    fn full_crate_integration_index_status_ops_checkout_worktree_and_index_view() {
        let root = temp_dir("full_t7_integration");
        let dir = root.join("repo");
        fs::create_dir_all(&dir).unwrap();
        let (repo, odb, refs) = init_repo(&dir);
        let mut index = Index::new();
        let ignore = IgnoreStack::new();

        // 1. Add, write_tree, commit, index round-trip.
        fs::write(dir.join("alpha.txt"), b"alpha\n").unwrap();
        fs::create_dir_all(dir.join("pkg")).unwrap();
        fs::write(dir.join("pkg/mod.rs"), b"pub fn a() {}\n").unwrap();
        fs::write(dir.join("junk.tmp"), b"temp\n").unwrap();
        fs::write(dir.join(".gitignore"), b"*.tmp\n").unwrap();

        let mut add_opts = AddOptions::default();
        add_opts.all = true;
        let added = add_paths(&repo, &odb, &mut index, &ignore, &[], &add_opts).unwrap();
        assert!(added.contains(&b"alpha.txt".to_vec()));
        assert!(added.contains(&b"pkg/mod.rs".to_vec()));
        assert!(!added.contains(&b"junk.tmp".to_vec()));

        let tree1 = index.write_tree_and_cache(&odb).unwrap();
        assert!(index.cache_tree().is_some());
        let cid1 = make_commit(&odb, &refs, "refs/heads/main", tree1, vec![], "init");

        // Persist index and backdate mtime by 10s so entries are non-racy.
        index
            .write_and_update_mtime(&repo.index_path(), &IndexWriteOptions::default())
            .unwrap();
        let mut reloaded = Index::read(&repo.index_path()).unwrap();
        let past_mtime = reloaded.mtime_secs().unwrap_or(1000) + 10;
        reloaded.set_mtime(past_mtime, 0);
        // Verify IndexView trait conformance!
        let view: &dyn IndexView = &reloaded;
        assert_eq!(view.len(), reloaded.entries().len());
        let alpha_view = view.find(b"alpha.txt", 0).unwrap();
        assert_eq!(alpha_view.mode, 0o100644);
        assert_eq!(alpha_view.stage, 0);
        let alpha_oid = *alpha_view.id;
        assert_eq!(
            alpha_oid,
            odb.write(ObjectKind::Blob, b"alpha\n").unwrap()
        );
        assert!(!reloaded.is_entry_racy(reloaded.get(b"alpha.txt", 0).unwrap()));

        // 2. Clean status: zero worktree reads (prove with chmod 000 canary on alpha.txt)
        //    and zero loose blob reads (prove by chmod 000 on alpha.txt's loose blob object)
        //    and zero index writes when `may_write_index == false`.
        //    Note: chmod changes ctime on Unix, so refresh stat cache after chmod 000 (recording
        //    the exact lstat without reading the file), then run status and verify 0 reads.
        #[cfg(unix)]
        {
            fs::set_permissions(dir.join("alpha.txt"), fs::Permissions::from_mode(0o000)).unwrap();
            let meta0 = fs::symlink_metadata(dir.join("alpha.txt")).unwrap();
            let stat0 = StatData::from_metadata(&meta0);
            reloaded
                .get_mut(b"alpha.txt", 0)
                .unwrap()
                .set_stat(stat0);
            reloaded
                .write_and_update_mtime(&repo.index_path(), &IndexWriteOptions::default())
                .unwrap();
            reloaded.set_mtime(stat0.mtime_secs() + 10, 0);
        }
        let alpha_hex = alpha_oid.to_hex();
        let alpha_loose = repo
            .object_dir()
            .join(&alpha_hex[..2])
            .join(&alpha_hex[2..]);
        #[cfg(unix)]
        if alpha_loose.exists() {
            fs::set_permissions(&alpha_loose, fs::Permissions::from_mode(0o000)).unwrap();
        }
        let idx_bytes_before = fs::read(repo.index_path()).unwrap();

        let mut st_opts = StatusOptions::default();
        st_opts.untracked = Some(0);
        st_opts.may_write_index = false;
        let clean_report = status(&repo, &odb, &refs, &mut reloaded, &ignore, &st_opts).unwrap();
        #[cfg(unix)]
        {
            fs::set_permissions(dir.join("alpha.txt"), fs::Permissions::from_mode(0o644)).unwrap();
            if alpha_loose.exists() {
                fs::set_permissions(&alpha_loose, fs::Permissions::from_mode(0o444)).unwrap();
            }
        }

        assert!(clean_report.is_clean(), "expected clean status, got {:?}", clean_report.entries);
        assert_eq!(fs::read(repo.index_path()).unwrap(), idx_bytes_before);

        // 3. mv + rm + ls-files + clean + update-index + read_tree_into_worktree.
        move_paths(
            &repo,
            &mut reloaded,
            &[PathBuf::from("alpha.txt")],
            Path::new("beta.txt"),
            &MoveOptions::default(),
        )
        .unwrap();
        assert!(dir.join("beta.txt").is_file());
        assert!(!dir.join("alpha.txt").exists());
        assert!(reloaded.get(b"beta.txt", 0).is_some());
        assert!(reloaded.get(b"alpha.txt", 0).is_none());

        let ls_cached = ls_files(
            &repo,
            &reloaded,
            &ignore,
            &LsFilesOptions {
                cached: true,
                ..LsFilesOptions::default()
            },
        )
        .unwrap();
        assert!(ls_cached.iter().any(|l| l == "beta.txt"));

        // Create an untracked file and clean it.
        fs::write(dir.join("scratch.untracked"), b"bye\n").unwrap();
        let cleaned = clean_paths(
            &repo,
            &reloaded,
            &ignore,
            &CleanOptions {
                force: true,
                ..CleanOptions::default()
            },
        )
        .unwrap();
        assert!(cleaned.iter().any(|p| p == Path::new("scratch.untracked")));
        assert!(!dir.join("scratch.untracked").exists());

        // update-index assume-unchanged flag round-trip.
        update_index_entries(
            &repo,
            &odb,
            &mut reloaded,
            &[PathBuf::from("beta.txt")],
            &UpdateIndexOptions {
                assume_unchanged: Some(true),
                ..UpdateIndexOptions::default()
            },
        )
        .unwrap();
        assert!(reloaded.get(b"beta.txt", 0).unwrap().flags().assume_unchanged());
        update_index_entries(
            &repo,
            &odb,
            &mut reloaded,
            &[PathBuf::from("beta.txt")],
            &UpdateIndexOptions {
                assume_unchanged: Some(false),
                ..UpdateIndexOptions::default()
            },
        )
        .unwrap();

        // Commit the move on `refs/heads/main`, then rm `beta.txt`, then restore & read-tree back to tree1.
        let tree2 = reloaded.write_tree_and_cache(&odb).unwrap();
        let cid2 = make_commit(&odb, &refs, "refs/heads/main", tree2, vec![cid1], "rename");
        assert_ne!(cid1, cid2);

        remove_paths(
            &repo,
            &mut reloaded,
            &[PathBuf::from("beta.txt")],
            &RemoveOptions::default(),
        )
        .unwrap();
        assert!(!dir.join("beta.txt").exists());
        assert!(reloaded.get(b"beta.txt", 0).is_none());

        // Restore beta.txt from HEAD (staged + worktree).
        restore_paths(
            &repo,
            &odb,
            &mut reloaded,
            &[PathBuf::from("beta.txt")],
            &RestoreOptions {
                staged: true,
                worktree: true,
                source: None,
                conflict_side: None,
                pathspec: None,
            },
        )
        .unwrap();
        assert_eq!(fs::read(dir.join("beta.txt")).unwrap(), b"alpha\n");

        // read_tree_into_worktree back to tree1.
        read_tree_into_worktree(
            &repo,
            &odb,
            &mut reloaded,
            &ReadTreeOptions {
                merge: true,
                reset: false,
                aggressive: false,
                prefix: None,
                update_worktree: true,
                trees: vec![tree2, tree1],
            },
        )
        .unwrap();
        assert_eq!(fs::read(dir.join("alpha.txt")).unwrap(), b"alpha\n");
        assert!(!dir.join("beta.txt").exists());

        // Status detects staged rename/diff against HEAD (cid2 has beta.txt, index has alpha.txt).
        let diff_status = status(&repo, &odb, &refs, &mut reloaded, &ignore, &st_opts).unwrap();
        assert!(!diff_status.is_clean());
        assert!(diff_status
            .entries
            .iter()
            .any(|e| e.index_state != StatusState::Unmodified));

        // 4. Linked worktree round-trip from main repo.
        let linked = root.join("linked_wt");
        let wt_ops = WorktreeOps::new(&repo);
        wt_ops.add(&linked, Some("wt-branch"), true, false).unwrap();
        assert_eq!(fs::read(linked.join("beta.txt")).unwrap(), b"alpha\n");
        let wt_list = wt_ops.list().unwrap();
        assert_eq!(wt_list.worktrees.len(), 2);

        // Clean remove of the linked worktree (no force needed!).
        wt_ops
            .remove(&linked, &WorktreeRemoveOptions::default())
            .unwrap();
        assert!(!linked.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn checkout_tree_edge_cases_unmerged_refusal_staged_dirty_protection_and_unborn_head() {
        let dir = temp_dir("checkout_edge");
        let (repo, odb, refs) = init_repo(&dir);
        let mut index = Index::new();

        // Build two commits on main and side.
        fs::write(dir.join("f.txt"), b"v1\n").unwrap();
        fs::write(dir.join("g.txt"), b"g1\n").unwrap();
        let (c1, t1) = stage_and_commit(
            &repo,
            &odb,
            &refs,
            &mut index,
            "refs/heads/main",
            vec![],
            "c1",
        );

        fs::write(dir.join("f.txt"), b"v2\n").unwrap();
        let (_c2, t2) = stage_and_commit(
            &repo,
            &odb,
            &refs,
            &mut index,
            "refs/heads/side",
            vec![c1],
            "c2",
        );

        // Reset back to c1.
        checkout_tree(
            &repo,
            &odb,
            &mut index,
            Some(&t2),
            &t1,
            &CheckoutTreeOptions::forced(),
        )
        .unwrap();

        // 1. Staged modification on `f.txt` (different from both t1 and t2) must block safe switch.
        fs::write(dir.join("f.txt"), b"v3-staged\n").unwrap();
        let ignore = IgnoreStack::new();
        add_paths(
            &repo,
            &odb,
            &mut index,
            &ignore,
            &[PathBuf::from("f.txt")],
            &AddOptions::default(),
        )
        .unwrap();
        assert!(checkout_tree(
            &repo,
            &odb,
            &mut index,
            Some(&t1),
            &t2,
            &CheckoutTreeOptions::safe(),
        )
        .is_err());

        // 2. Unmerged conflict stages block safe switch, but forced switch clears them.
        let b1 = odb.write(ObjectKind::Blob, b"base\n").unwrap();
        let b2 = odb.write(ObjectKind::Blob, b"ours\n").unwrap();
        let b3 = odb.write(ObjectKind::Blob, b"theirs\n").unwrap();
        index.remove(b"f.txt", None);
        for (stage, id) in [(1u8, b1), (2, b2), (3, b3)] {
            index.insert(IndexEntry::new(
                StatData::default(),
                0o100644,
                id,
                stage,
                b"f.txt".to_vec(),
                EntryFlags::new(),
            ));
        }
        assert!(checkout_tree(
            &repo,
            &odb,
            &mut index,
            Some(&t1),
            &t2,
            &CheckoutTreeOptions::safe(),
        )
        .is_err());

        checkout_tree(
            &repo,
            &odb,
            &mut index,
            Some(&t1),
            &t2,
            &CheckoutTreeOptions::forced(),
        )
        .unwrap();
        assert!(!index.has_conflicts());
        assert_eq!(fs::read(dir.join("f.txt")).unwrap(), b"v2\n");

        // 3. Unborn HEAD (old_tree == None) safe checkout into empty index preserving unrelated staged file.
        let mut empty_idx = Index::new();
        let extra_blob = odb.write(ObjectKind::Blob, b"extra\n").unwrap();
        fs::write(dir.join("extra.txt"), b"extra\n").unwrap();
        empty_idx.insert(IndexEntry::new(
            StatData::from_metadata(&fs::symlink_metadata(dir.join("extra.txt")).unwrap()),
            0o100644,
            extra_blob,
            0,
            b"extra.txt".to_vec(),
            EntryFlags::new(),
        ));
        fs::remove_file(dir.join("f.txt")).unwrap();
        fs::remove_file(dir.join("g.txt")).unwrap();

        let rep = checkout_tree(
            &repo,
            &odb,
            &mut empty_idx,
            None,
            &t2,
            &CheckoutTreeOptions::safe(),
        )
        .unwrap();
        assert!(empty_idx.get(b"extra.txt", 0).is_some());
        assert!(rep.preserved_local_changes.contains(&b"extra.txt".to_vec()));
        assert_eq!(fs::read(dir.join("f.txt")).unwrap(), b"v2\n");
        assert_eq!(fs::read(dir.join("g.txt")).unwrap(), b"g1\n");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn worktree_repair_bidirectional_after_main_repo_move_and_name_collision() {
        let root = temp_dir("wt_repair_bidir");
        let main_a = root.join("main_a");
        fs::create_dir_all(&main_a).unwrap();
        let (repo_a, odb, refs) = init_repo(&main_a);
        let mut index = Index::new();

        fs::write(main_a.join("hello.txt"), b"world\n").unwrap();
        let (_cid, _tid) = stage_and_commit(
            &repo_a,
            &odb,
            &refs,
            &mut index,
            "refs/heads/main",
            vec![],
            "init",
        );

        let ops_a = WorktreeOps::new(&repo_a);
        // Create two linked worktrees with the same basename in different parent folders
        // to exercise unique admin name allocation (`same` and `same1`).
        let wt1 = root.join("dir1/same");
        let wt2 = root.join("dir2/same");
        ops_a.add(&wt1, Some("br1"), true, false).unwrap();
        ops_a.add(&wt2, Some("br2"), true, false).unwrap();
        assert_eq!(ops_a.list().unwrap().worktrees.len(), 3);

        // Move the main repository itself from `main_a` -> `main_b`.
        let main_b = root.join("main_b");
        fs::rename(&main_a, &main_b).unwrap();

        // Before repair, `.git` inside `wt1` still points at the old `main_a/.git/worktrees/same`.
        let stale_target = parse_gitfile(&wt1.join(".git")).unwrap();
        assert!(!stale_target.exists());

        // Open repo at `main_b` and run `repair(&[])` (outgoing repair of linked `.git` files).
        let repo_b = RepoPaths::discover(&main_b, &RepoOverrides::default()).unwrap();
        let ops_b = WorktreeOps::new(&repo_b);
        ops_b.repair(&[]).unwrap();

        // Now `wt1` and `wt2` both discover cleanly and point to `main_b/.git`.
        let d1 = RepoPaths::discover(&wt1, &RepoOverrides::default()).unwrap();
        let d2 = RepoPaths::discover(&wt2, &RepoOverrides::default()).unwrap();
        assert_eq!(
            fs::canonicalize(d1.common_dir()).unwrap(),
            fs::canonicalize(repo_b.common_dir()).unwrap()
        );
        assert_eq!(
            fs::canonicalize(d2.common_dir()).unwrap(),
            fs::canonicalize(repo_b.common_dir()).unwrap()
        );
        assert_ne!(d1.git_dir(), d2.git_dir());

        // Also test invoking `WorktreeOps::list` from inside a linked worktree!
        let ops_from_linked = WorktreeOps::new(&d1);
        let list_from_linked = ops_from_linked.list().unwrap();
        assert_eq!(list_from_linked.worktrees.len(), 3);
        assert!(list_from_linked.worktrees[0].is_main);
        assert_eq!(
            fs::canonicalize(&list_from_linked.worktrees[0].path).unwrap(),
            fs::canonicalize(&main_b).unwrap()
        );
        // Removing current active worktree from itself must be refused.
        assert!(ops_from_linked
            .remove(&wt1, &WorktreeRemoveOptions { force: true, force_locked: true })
            .is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn checkout_tree_atomic_dir_obstruction_and_unignored_vs_ignored_untracked() {
        let dir = temp_dir("checkout_atomic_untracked");
        let (repo, odb, refs) = init_repo(&dir);
        let mut index = Index::new();

        // Commit 1: `.gitignore` (`*.ign`), `f` (v1), `gone.txt` (removed in c2), `keep.txt` (removed in c2).
        fs::write(dir.join(".gitignore"), b"*.ign\n").unwrap();
        fs::write(dir.join("f"), b"v1\n").unwrap();
        fs::write(dir.join("gone.txt"), b"gone\n").unwrap();
        fs::write(dir.join("keep.txt"), b"keep\n").unwrap();
        let (c1, t1) = stage_and_commit(
            &repo,
            &odb,
            &refs,
            &mut index,
            "refs/heads/main",
            vec![],
            "c1",
        );

        // Commit 2: `f` (v2), `same.txt` ("same\n"), `foo.ign` ("from_tree\n"); `gone.txt` & `keep.txt` removed.
        fs::write(dir.join("f"), b"v2\n").unwrap();
        fs::write(dir.join("same.txt"), b"same\n").unwrap();
        fs::write(dir.join("foo.ign"), b"from_tree\n").unwrap();
        fs::remove_file(dir.join("gone.txt")).unwrap();
        fs::remove_file(dir.join("keep.txt")).unwrap();
        let ignore = IgnoreStack::new();
        let mut add_opts = AddOptions::default();
        add_opts.all = true;
        add_opts.force = true;
        add_paths(&repo, &odb, &mut index, &ignore, &[], &add_opts).unwrap();
        let t2 = index.write_tree_and_cache(&odb).unwrap();
        let c2 = make_commit(&odb, &refs, "refs/heads/side", t2, vec![c1], "c2");

        // Reset back to c1.
        checkout_tree(
            &repo,
            &odb,
            &mut index,
            Some(&t2),
            &t1,
            &CheckoutTreeOptions::forced(),
        )
        .unwrap();

        // 1a. Tracked file `f` (in `to_checkout`) replaced by a non-empty directory `f/secret.txt`:
        //     safe checkout MUST fail atomically WITHOUT deleting `keep.txt` or mutating `index`.
        fs::remove_file(dir.join("f")).unwrap();
        fs::create_dir_all(dir.join("f")).unwrap();
        fs::write(dir.join("f/secret.txt"), b"secret\n").unwrap();
        let idx_before = index.clone();
        assert!(checkout_tree(
            &repo,
            &odb,
            &mut index,
            Some(&c1),
            &c2,
            &CheckoutTreeOptions::safe(),
        )
        .is_err());
        assert!(dir.join("keep.txt").is_file(), "keep.txt must not be deleted on pre-flight error");
        assert!(dir.join("f/secret.txt").is_file());
        assert_eq!(index.entries().len(), idx_before.entries().len());

        // Restore `f`.
        fs::remove_dir_all(dir.join("f")).unwrap();
        fs::write(dir.join("f"), b"v1\n").unwrap();

        // 1b. Tracked file `gone.txt` (in `to_remove`) replaced by a non-empty directory `gone.txt/u`:
        //     safe checkout MUST also fail atomically WITHOUT deleting `keep.txt`.
        fs::remove_file(dir.join("gone.txt")).unwrap();
        fs::create_dir_all(dir.join("gone.txt")).unwrap();
        fs::write(dir.join("gone.txt/u"), b"untracked\n").unwrap();
        assert!(checkout_tree(
            &repo,
            &odb,
            &mut index,
            Some(&c1),
            &c2,
            &CheckoutTreeOptions::safe(),
        )
        .is_err());
        assert!(dir.join("keep.txt").is_file(), "keep.txt must not be deleted when to_remove dir is obstructed");
        fs::remove_dir_all(dir.join("gone.txt")).unwrap();
        fs::write(dir.join("gone.txt"), b"gone\n").unwrap();

        // 2. Unignored untracked file `same.txt` with IDENTICAL mode & content to target tree MUST be rejected.
        fs::write(dir.join("same.txt"), b"same\n").unwrap();
        assert!(checkout_tree(
            &repo,
            &odb,
            &mut index,
            Some(&c1),
            &c2,
            &CheckoutTreeOptions::safe(),
        )
        .is_err());
        assert!(dir.join("keep.txt").is_file());
        fs::remove_file(dir.join("same.txt")).unwrap();

        // 3. Ignored untracked file `foo.ign` (and directory containing only ignored files at `f`)
        //    MAY be overwritten cleanly by safe checkout!
        fs::write(dir.join("foo.ign"), b"local ignored\n").unwrap();
        fs::remove_file(dir.join("f")).unwrap();
        fs::create_dir_all(dir.join("f")).unwrap();
        fs::write(dir.join("f/junk.ign"), b"ignored inside dir\n").unwrap();
        checkout_tree(
            &repo,
            &odb,
            &mut index,
            Some(&c1),
            &c2,
            &CheckoutTreeOptions::safe(),
        )
        .unwrap();
        assert_eq!(fs::read(dir.join("foo.ign")).unwrap(), b"from_tree\n");
        assert_eq!(fs::read(dir.join("f")).unwrap(), b"v2\n");
        assert!(!dir.join("keep.txt").exists());
        assert!(!dir.join("gone.txt").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn restore_paths_no_overlay_deletions_and_conflict_staged_worktree() {
        let dir = temp_dir("restore_no_overlay");
        let (repo, odb, refs) = init_repo(&dir);
        let mut index = Index::new();

        // c1: a.txt
        fs::write(dir.join("a.txt"), b"a1\n").unwrap();
        let (c1, _) = stage_and_commit(
            &repo,
            &odb,
            &refs,
            &mut index,
            "refs/heads/main",
            vec![],
            "c1",
        );

        // c2: a.txt (a2), b.txt (b2), sub/c.txt (c2)
        fs::write(dir.join("a.txt"), b"a2\n").unwrap();
        fs::write(dir.join("b.txt"), b"b2\n").unwrap();
        fs::create_dir_all(dir.join("sub")).unwrap();
        fs::write(dir.join("sub/c.txt"), b"c2\n").unwrap();
        let (_c2, _) = stage_and_commit(
            &repo,
            &odb,
            &refs,
            &mut index,
            "refs/heads/main",
            vec![c1],
            "c2",
        );

        // 1. `--source <c1> --worktree .` (no-overlay): removes tracked `b.txt` and `sub/c.txt`
        //    from worktree (pruning empty `sub/`), keeps untracked file untouched, leaves index unchanged!
        fs::write(dir.join("untracked.txt"), b"keep me\n").unwrap();
        restore_paths(
            &repo,
            &odb,
            &mut index,
            &[PathBuf::from(".")],
            &RestoreOptions {
                staged: false,
                worktree: true,
                source: Some(c1),
                conflict_side: None,
                pathspec: None,
            },
        )
        .unwrap();
        assert_eq!(fs::read(dir.join("a.txt")).unwrap(), b"a1\n");
        assert!(!dir.join("b.txt").exists());
        assert!(!dir.join("sub").exists());
        assert!(dir.join("untracked.txt").is_file());
        assert!(index.get(b"b.txt", 0).is_some(), "index must remain unchanged without --staged");

        // Restore worktree back from index before next check.
        restore_paths(
            &repo,
            &odb,
            &mut index,
            &[PathBuf::from(".")],
            &RestoreOptions::default(),
        )
        .unwrap();
        assert!(dir.join("b.txt").is_file());

        // 2. `--source <c1> --staged --worktree b.txt` (absent in c1): removes from BOTH index & worktree.
        let rep = restore_paths(
            &repo,
            &odb,
            &mut index,
            &[PathBuf::from("b.txt")],
            &RestoreOptions {
                staged: true,
                worktree: true,
                source: Some(c1),
                conflict_side: None,
                pathspec: None,
            },
        )
        .unwrap();
        assert_eq!(rep.staged_paths, vec![b"b.txt".to_vec()]);
        assert_eq!(rep.worktree_paths, vec![b"b.txt".to_vec()]);
        assert!(index.get(b"b.txt", 0).is_none());
        assert!(!dir.join("b.txt").exists());

        // 3. `--staged --worktree new.txt` (without `--source`) on newly staged file absent from HEAD:
        //    removes from BOTH index & worktree.
        fs::write(dir.join("new.txt"), b"brand new\n").unwrap();
        let ignore = IgnoreStack::new();
        add_paths(
            &repo,
            &odb,
            &mut index,
            &ignore,
            &[PathBuf::from("new.txt")],
            &AddOptions::default(),
        )
        .unwrap();
        assert!(index.get(b"new.txt", 0).is_some());
        restore_paths(
            &repo,
            &odb,
            &mut index,
            &[PathBuf::from("new.txt")],
            &RestoreOptions {
                staged: true,
                worktree: true,
                source: None,
                conflict_side: None,
                pathspec: None,
            },
        )
        .unwrap();
        assert!(index.get(b"new.txt", 0).is_none());
        assert!(!dir.join("new.txt").exists());

        // 4. `--ours`/`--theirs` with BOTH `staged: true` and `worktree: true`:
        //    resolves stage 2 (`--ours`) or stage 3 (`--theirs`) into BOTH stage 0 in index and worktree
        //    (without clobbering from HEAD).
        let base_id = odb.write(ObjectKind::Blob, b"base\n").unwrap();
        let ours_id = odb.write(ObjectKind::Blob, b"ours-stage2\n").unwrap();
        let theirs_id = odb.write(ObjectKind::Blob, b"theirs-stage3\n").unwrap();
        index.remove(b"a.txt", None);
        for (stage, id) in [(1u8, base_id), (2, ours_id), (3, theirs_id)] {
            index.insert(IndexEntry::new(
                StatData::default(),
                0o100644,
                id,
                stage,
                b"a.txt".to_vec(),
                EntryFlags::new(),
            ));
        }

        let rep_theirs = restore_paths(
            &repo,
            &odb,
            &mut index,
            &[PathBuf::from("a.txt")],
            &RestoreOptions {
                staged: true,
                worktree: true,
                source: None,
                conflict_side: Some(ConflictSide::Theirs),
                pathspec: None,
            },
        )
        .unwrap();
        assert_eq!(rep_theirs.staged_paths, vec![b"a.txt".to_vec()]);
        assert_eq!(rep_theirs.worktree_paths, vec![b"a.txt".to_vec()]);
        assert!(!index.has_conflicts());
        assert_eq!(*index.get(b"a.txt", 0).unwrap().id(), theirs_id);
        assert_eq!(fs::read(dir.join("a.txt")).unwrap(), b"theirs-stage3\n");

        // Also test `--ours --staged --worktree` on modify/delete conflict where ours deleted file.
        index.remove(b"a.txt", None);
        for (stage, id) in [(1u8, base_id), (3, theirs_id)] {
            index.insert(IndexEntry::new(
                StatData::default(),
                0o100644,
                id,
                stage,
                b"a.txt".to_vec(),
                EntryFlags::new(),
            ));
        }
        restore_paths(
            &repo,
            &odb,
            &mut index,
            &[PathBuf::from("a.txt")],
            &RestoreOptions {
                staged: true,
                worktree: true,
                source: None,
                conflict_side: Some(ConflictSide::Ours),
                pathspec: None,
            },
        )
        .unwrap();
        assert!(!index.has_conflicts());
        assert!(index.get(b"a.txt", 0).is_none());
        assert!(!dir.join("a.txt").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn worktree_ops_bare_repo_allows_default_branch_and_guards_second_linked_wt() {
        let root = temp_dir("wt_bare_repo");
        let bare_dir = root.join("origin.git");
        fs::create_dir_all(bare_dir.join("objects/info")).unwrap();
        fs::create_dir_all(bare_dir.join("objects/pack")).unwrap();
        fs::create_dir_all(bare_dir.join("refs/heads")).unwrap();
        fs::create_dir_all(bare_dir.join("refs/tags")).unwrap();
        fs::write(bare_dir.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            bare_dir.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = true\n",
        )
        .unwrap();

        let bare_repo = RepoPaths::from_parts(bare_dir.clone(), bare_dir.clone(), None, true);
        let odb = Odb::open(bare_repo.object_dir()).unwrap();
        let refs = RefStore::open(&bare_repo).unwrap();

        let blob_id = odb.write(ObjectKind::Blob, b"hello bare\n").unwrap();
        let mut idx = Index::new();
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            blob_id,
            0,
            b"hello.txt".to_vec(),
            EntryFlags::new(),
        ));
        let tree_id = idx.write_tree(&odb).unwrap();
        let cid = make_commit(&odb, &refs, "refs/heads/main", tree_id, vec![], "init bare");

        let bare_ops = WorktreeOps::new(&bare_repo);

        // 1. Bare main repository reports `branch: None`, `head: None`.
        let list0 = bare_ops.list().unwrap();
        assert_eq!(list0.worktrees.len(), 1);
        assert!(list0.worktrees[0].is_main);
        assert_eq!(list0.worktrees[0].head, None);
        assert_eq!(list0.worktrees[0].branch, None);

        // 2. Checking out `main` (the bare repo's HEAD branch) in a linked worktree SUCCEEDS!
        let wt1 = root.join("wt_main");
        bare_ops.add(&wt1, Some("main"), false, false).unwrap();
        assert_eq!(fs::read(wt1.join("hello.txt")).unwrap(), b"hello bare\n");

        // 3. Listing from the linked worktree ALSO reports the bare main repo with `branch: None, head: None`.
        let wt1_repo = RepoPaths::discover(&wt1, &RepoOverrides::default()).unwrap();
        let wt1_ops = WorktreeOps::new(&wt1_repo);
        let list1 = wt1_ops.list().unwrap();
        assert_eq!(list1.worktrees.len(), 2);
        assert!(list1.worktrees[0].is_main);
        assert_eq!(list1.worktrees[0].head, None);
        assert_eq!(list1.worktrees[0].branch, None);
        assert_eq!(list1.worktrees[1].head, Some(cid));
        assert_eq!(list1.worktrees[1].branch.as_deref(), Some("refs/heads/main"));

        // 4. A SECOND linked worktree trying to check out `main` MUST be rejected (both from bare and from wt1).
        let wt2 = root.join("wt_main_dup");
        assert!(bare_ops.add(&wt2, Some("main"), false, false).is_err());
        assert!(wt1_ops.add(&wt2, Some("main"), false, false).is_err());
        assert!(!wt2.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn linked_worktree_respects_worktree_config_excludesfile() {
        let root = temp_dir("wt_config_worktree");
        let main_dir = root.join("main");
        let wt1_dir = root.join("wt1");
        fs::create_dir_all(main_dir.join(".git/objects")).unwrap();
        fs::create_dir_all(main_dir.join(".git/refs/heads")).unwrap();
        fs::write(main_dir.join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
        // Enable `extensions.worktreeConfig = true` in the shared repository config.
        fs::write(
            main_dir.join(".git/config"),
            "[core]\n\trepositoryformatversion = 1\n\tfilemode = true\n\tbare = false\n[extensions]\n\tworktreeConfig = true\n",
        )
        .unwrap();

        let main_repo = RepoPaths::discover(&main_dir, &RepoOverrides::default()).unwrap();
        let odb = Odb::open(main_repo.object_dir()).unwrap();
        let refs = RefStore::open(&main_repo).unwrap();

        let b1 = odb.write(ObjectKind::Blob, b"base\n").unwrap();
        let b2 = odb.write(ObjectKind::Blob, b"file replacing ignored dir\n").unwrap();
        let mut idx = Index::new();
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            b1,
            0,
            b"base.txt".to_vec(),
            EntryFlags::new(),
        ));
        let t1 = idx.write_tree(&odb).unwrap();
        let c1 = make_commit(&odb, &refs, "refs/heads/main", t1, vec![], "c1");

        // Second branch `feature` adds a tracked file `slot` where the linked worktree will
        // have a directory containing only a per-worktree-ignored file.
        let mut idx2 = idx.clone();
        idx2.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            b2,
            0,
            b"slot".to_vec(),
            EntryFlags::new(),
        ));
        let t2 = idx2.write_tree(&odb).unwrap();
        let _c2 = make_commit(&odb, &refs, "refs/heads/feature", t2, vec![c1], "c2");
        let _ = make_commit(&odb, &refs, "refs/heads/wtbranch", t1, vec![], "wt");

        // Add linked worktree on `wtbranch`.
        let wt_ops = WorktreeOps::new(&main_repo);
        wt_ops.add(&wt1_dir, Some("wtbranch"), false, false).unwrap();

        // Configure a per-worktree `core.excludesfile` inside `<admin_dir>/config.worktree`.
        let wt_excludes = root.join("wt1_excludes");
        fs::write(&wt_excludes, "*.wtignored\n").unwrap();
        let wt1_repo = RepoPaths::discover(&wt1_dir, &RepoOverrides::default()).unwrap();
        fs::write(
            wt1_repo.git_dir().join("config.worktree"),
            format!("[core]\n\texcludesfile = {}\n", wt_excludes.display()),
        )
        .unwrap();

        // 1. `checkout_tree` inside the linked worktree MUST load `config.worktree` so a directory
        //    `slot/` containing only `scratch.wtignored` is recognized as ignored and replaced cleanly.
        fs::create_dir_all(wt1_dir.join("slot")).unwrap();
        fs::write(wt1_dir.join("slot/scratch.wtignored"), b"ignored\n").unwrap();

        let mut wt1_idx = Index::read(&wt1_repo.index_path()).unwrap();
        let wt1_odb = Odb::open(wt1_repo.object_dir()).unwrap();
        checkout_tree(
            &wt1_repo,
            &wt1_odb,
            &mut wt1_idx,
            Some(&t1),
            &t2,
            &CheckoutTreeOptions::default(),
        )
        .expect("checkout_tree must respect config.worktree core.excludesfile");
        assert!(wt1_dir.join("slot").is_file());
        wt1_idx
            .write_and_update_mtime(&wt1_repo.index_path(), &IndexWriteOptions::default())
            .unwrap();
        update_head(&wt1_repo, &HeadTarget::Branch("feature".into()), None).unwrap();

        // 2. `WorktreeOps::remove` without `--force` MUST also load `config.worktree` so an
        //    untracked file matching the per-worktree `core.excludesfile` does NOT block removal.
        fs::write(wt1_dir.join("only_wt_ignored.wtignored"), b"ignored\n").unwrap();
        wt_ops
            .remove(&wt1_dir, &WorktreeRemoveOptions::default())
            .expect("WorktreeOps::remove must respect config.worktree core.excludesfile");
        assert!(!wt1_dir.exists());

        let _ = fs::remove_dir_all(&root);
    }
}
