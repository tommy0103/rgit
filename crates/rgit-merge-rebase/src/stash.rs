//! `git stash` (push/list/apply/pop/drop/clear/branch/store, including `--include-untracked`,
//! `--all`, `--keep-index`, `--staged`, and pathspec partial stash).
//!
//! Hidden invariants:
//! - Every stash entry is stored as a Git 2.39.5-compatible commit graph:
//!   - 2-parent `[HEAD, index_commit]` for tracked-only stashes, or
//!   - 3-parent `[HEAD, index_commit, untracked_commit]` when `-u`/`--include-untracked` or
//!     `-a`/`--all` is requested (where `untracked_commit` is an orphan root commit with 0 parents,
//!     whose tree is empty `4b825dc6...` if no untracked/ignored files were present).
//! - Pushing or storing a stash ALWAYS records an entry in `<common_dir>/logs/refs/stash` before
//!   updating `refs/stash`, so `stash_list` and `stash_drop` always observe a consistent reflog.
//! - `stash_drop` rewrites `<common_dir>/logs/refs/stash` atomically via `LockFile`, re-linking
//!   every remaining entry's `old_id -> new_id` chain (`0000..0000` on the oldest entry) and
//!   updating `refs/stash` to the new newest entry (or deleting both `refs/stash` and its reflog
//!   when the final entry is dropped).
//! - `stash_apply` performs all pre-flight conflict/dirty-worktree/untracked-collision checks
//!   before mutating the worktree or index, uses 3-way `ort` merge with labels `Updated upstream`
//!   and `Stashed changes`, preserves untouched dirty files, and populates fresh `StatData` ONLY
//!   where the final stage-0 index entry matches the materialized worktree file.
//! - `stash_pop` drops the stash entry ONLY when `stash_apply` succeeds cleanly without conflicts.

use crate::branch::{create_branch, BranchOptions};
use crate::error::{Error, Result};
use crate::merge::{merge_trees, MergeOptions, MergeStatus};
use crate::reset::{reset_with_reflog_label, ResetKind, ResetOptions};
use rgit_index_worktree::entry::canonical_mode_from_metadata;
use rgit_index_worktree::{
    checkout_tree, status, CheckoutTreeOptions, EntryFlags, Index, IndexEntry, IndexWriteOptions,
    StatData, StatusOptions, StatusState,
};
use rgit_object::{
    hash_object, Commit, FileMode, ObjectId, ObjectKind, Signature, Timestamp, Tree,
};
use rgit_odb_pack::Odb;
use rgit_refs_config::{
    Config, Head, IgnoreStack, LockFile, Pathspec, RefName, RefStore, ReflogEntry, RepoPaths,
};
use rgit_revwalk_diff::peel;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Canonical reference name for the stash stack.
const REFS_STASH: &str = "refs/stash";

/// One stash entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StashEntry {
    /// Index in `refs/stash` reflog (0 = most recent).
    pub index: usize,
    /// Commit id of the stash.
    pub id: ObjectId,
    /// Message shown by `stash list`.
    pub message: String,
    /// Branch the stash was created on.
    pub branch: Option<String>,
}

/// Extended options for [`stash_push_with_options`].
#[derive(Clone, Debug, Default)]
pub struct StashPushOptions {
    /// Optional custom stash message (`-m <msg>`). Empty strings fall back to the default `WIP on`
    /// message, matching Git 2.39.5.
    pub message: Option<String>,
    /// Include untracked files (`-u` / `--include-untracked`).
    pub include_untracked: bool,
    /// Include both untracked and ignored files (`-a` / `--all`).
    pub include_all: bool,
    /// Keep staged changes in the index after stashing (`-k` / `--keep-index`).
    pub keep_index: bool,
    /// Stash only staged index changes (`-S` / `--staged`), leaving unstaged edits intact.
    pub staged_only: bool,
    /// Optional pathspec restricting which paths are stashed and reset.
    pub pathspec: Option<Pathspec>,
    /// Optional explicit signature for the stash commits and reflog entry.
    pub signature: Option<Signature>,
}

/// Internal flattened leaf entry representing one tracked or untracked path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StashLeaf {
    mode: FileMode,
    oid: ObjectId,
}

/// Creates a stash entry from the current worktree/index state.
///
/// Returns `Ok(None)` when there are no local changes to save.
pub fn stash_push(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    message: Option<&str>,
    include_untracked: bool,
    pathspec: Option<&Pathspec>,
) -> Result<Option<ObjectId>> {
    let options = StashPushOptions {
        message: message.map(ToOwned::to_owned),
        include_untracked,
        include_all: false,
        keep_index: false,
        staged_only: false,
        pathspec: pathspec.cloned(),
        signature: None,
    };
    stash_push_with_options(repo, odb, refs, index, &options)
}

/// Creates a stash entry with full control over `--keep-index`, `--staged`, `--all`,
/// `--include-untracked`, `--message`, and pathspec filtering.
///
/// Returns `Ok(None)` when there are no matching local changes to save.
pub fn stash_push_with_options(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    options: &StashPushOptions,
) -> Result<Option<ObjectId>> {
    let work_tree = require_work_tree(repo)?;

    if options.staged_only && (options.include_untracked || options.include_all) {
        return Err(Error::Refused(
            "Can't use --staged and --include-untracked or --all at the same time".to_string(),
        ));
    }

    if index.has_conflicts() {
        return Err(Error::Refused(
            "Cannot save the current index state: unmerged files exist".to_string(),
        ));
    }

    // Resolve HEAD commit and branch label.
    let head = refs.read_head()?;
    let head_oid = head.id().ok_or_else(|| {
        Error::Refused("You do not have the initial commit yet".to_string())
    })?;
    let (head_commit_oid, head_commit) = peel_to_commit(odb, &head_oid)?;
    let head_tree_oid = *head_commit.tree();
    let head_leaves = flatten_tree(odb, &head_tree_oid)?;

    let branch_label = match &head {
        Head::Attached { refname, .. } => refname
            .strip_prefix("refs/heads/")
            .unwrap_or(refname)
            .to_string(),
        Head::Detached { .. } | Head::Unborn { .. } => "(no branch)".to_string(),
    };

    // Snapshot current stage-0 index leaves (excluding intent-to-add placeholders from index tree).
    // Snapshot current stage-0 index leaves and detect intent-to-add placeholders.
    let mut index_leaves: BTreeMap<Vec<u8>, StashLeaf> = BTreeMap::new();
    let mut index_trusted_stats: BTreeMap<Vec<u8>, StatData> = BTreeMap::new();
    let mut intent_to_add_paths: Vec<Vec<u8>> = Vec::new();
    for entry in index.entries() {
        if entry.stage() != 0 {
            continue;
        }
        if entry.flags().intent_to_add() {
            intent_to_add_paths.push(entry.path().to_vec());
            continue;
        }
        let mode = file_mode_from_octal(entry.mode())?;
        index_leaves.insert(
            entry.path().to_vec(),
            StashLeaf {
                mode,
                oid: *entry.id(),
            },
        );
        if !is_index_entry_racy(index, entry) {
            index_trusted_stats.insert(entry.path().to_vec(), *entry.stat());
        }
    }

    // Matching Git 2.39.5 (`t3903-stash.sh`): non-`--staged` stash refuses when any
    // `--intent-to-add` entry exists in the index.
    if !options.staged_only && !intent_to_add_paths.is_empty() {
        return Err(Error::Refused(format!(
            "Entry '{}' not uptodate. Cannot merge.\nCannot save the current worktree state",
            String::from_utf8_lossy(&intent_to_add_paths[0])
        )));
    }

    let pathspec = options.pathspec.as_ref();
    let include_untracked =
        !options.staged_only && (options.include_untracked || options.include_all);
    let include_ignored = !options.staged_only && options.include_all;

    // Inspect staged (HEAD vs index) and unstaged (index vs worktree) diffs for matched paths.
    let mut has_staged_changes = false;
    let mut has_worktree_changes = false;

    let all_tracked_paths: BTreeSet<Vec<u8>> = head_leaves
        .keys()
        .chain(index_leaves.keys())
        .cloned()
        .collect();

    // Build worktree snapshot for tracked paths (only hashing files that differ from index stat/mode
    // or match pathspec, and writing blobs lazily only once we know we are creating a stash).
    let mut wt_deltas: BTreeMap<Vec<u8>, Option<WorktreeBlob>> = BTreeMap::new();

    for path in &all_tracked_paths {
        let matched = matches_pathspec(pathspec, path);
        if !matched {
            continue;
        }
        let h_leaf = head_leaves.get(path).copied();
        let i_leaf = index_leaves.get(path).copied();
        if h_leaf != i_leaf {
            has_staged_changes = true;
        }

        if options.staged_only {
            // Still capture worktree state for paths with staged changes so we can cleanly
            // reverse-apply staged changes onto the worktree without clobbering unstaged edits.
            if let Some(i_l) = i_leaf {
                if h_leaf != Some(i_l) {
                    let stat = index_trusted_stats.get(path).copied();
                    if let Some(delta) = inspect_worktree_path(work_tree, path, Some(i_l), stat)? {
                        wt_deltas.insert(path.clone(), delta);
                    }
                }
            }
            continue;
        }

        if let Some(i_l) = i_leaf {
            let stat = index_trusted_stats.get(path).copied();
            if let Some(delta) = inspect_worktree_path(work_tree, path, Some(i_l), stat)? {
                // Git 2.39.5 does not treat a missing worktree file for a newly staged (`AD`,
                // absent from `HEAD`) index entry as a deletion in `w_tree`.
                if delta.is_none() && h_leaf.is_none() {
                    continue;
                }
                has_worktree_changes = true;
                wt_deltas.insert(path.clone(), delta);
            }
        } else if h_leaf.is_some() {
            // Path in `HEAD` staged for deletion (`git rm` / `git rm --cached`): if a regular file
            // or symlink exists at this path in the worktree (e.g. `git rm` then recreate), record
            // its worktree blob in `w_tree` matching Git 2.39.5.
            if let Some(Some(wb)) = inspect_worktree_path(work_tree, path, None, None)? {
                has_worktree_changes = true;
                wt_deltas.insert(path.clone(), Some(wb));
            }
        }
    }

    // Collect untracked (and optionally ignored) files when requested.
    let untracked_paths = if include_untracked {
        collect_untracked_files(repo, odb, refs, index, include_ignored, pathspec)?
    } else {
        Vec::new()
    };

    // Determine whether there is anything to stash.
    let has_changes = if options.staged_only {
        has_staged_changes
    } else {
        has_staged_changes || has_worktree_changes || !untracked_paths.is_empty()
    };

    if !has_changes {
        return Ok(None);
    }

    // Build index tree (`i_tree`) and worktree tree (`w_tree`).
    let (i_tree_oid, w_tree_oid, staged_reset_wt_leaves) = if options.staged_only {
        // Under `--staged`, verify BEFORE writing any refs that reverse-applying `HEAD..index`
        // onto the worktree can succeed (matching Git 2.39.5's `git apply -R` checks):
        // - Staged deletion (`h_leaf.is_some() && i_leaf.is_none()`): path must NOT exist on disk.
        // - Staged addition (`h_leaf.is_none() && i_leaf.is_some()`): worktree must match index.
        // - Staged modification: path must still exist on disk (not deleted in worktree).
        for path in &all_tracked_paths {
            if !matches_pathspec(pathspec, path) {
                continue;
            }
            let h_leaf = head_leaves.get(path).copied();
            let i_leaf = index_leaves.get(path).copied();
            if h_leaf == i_leaf {
                continue;
            }
            match (h_leaf, i_leaf) {
                (Some(_), None) => {
                    let fs_path = join_repo_path(work_tree, path)?;
                    match fs::symlink_metadata(&fs_path) {
                        Ok(_) => {
                            return Err(Error::Refused(
                                "Cannot remove worktree changes".to_string(),
                            ));
                        }
                        Err(e) if is_not_found_or_not_a_dir(&e) => {}
                        Err(e) => return Err(Error::Io(e)),
                    }
                }
                (None, Some(_)) => {
                    if wt_deltas.contains_key(path) {
                        return Err(Error::Refused(
                            "Cannot remove worktree changes".to_string(),
                        ));
                    }
                }
                (Some(_), Some(_)) => {
                    if matches!(wt_deltas.get(path), Some(None)) {
                        return Err(Error::Refused(
                            "Cannot remove worktree changes".to_string(),
                        ));
                    }
                }
                (None, None) => {}
            }
        }

        // Under `--staged`, stash only staged changes (matching pathspec if given).
        let mut staged_leaves = head_leaves.clone();
        for path in &all_tracked_paths {
            if !matches_pathspec(pathspec, path) {
                continue;
            }
            match index_leaves.get(path) {
                Some(&leaf) => {
                    staged_leaves.insert(path.clone(), leaf);
                }
                None => {
                    staged_leaves.remove(path);
                }
            }
        }
        let staged_tree = write_tree_from_leaves(odb, &staged_leaves)?;

        // Compute the post-stash worktree by 3-way merging `(base = staged_leaves, ours = current_wt,
        // theirs = head_leaves)` BEFORE writing any refs, so conflicting unstaged edits on the same
        // lines fail cleanly without creating a half-baked stash.
        let mut current_wt_leaves = staged_leaves.clone();
        for (path, delta) in &wt_deltas {
            match delta {
                Some(wb) => {
                    let oid = odb.write(ObjectKind::Blob, &wb.data)?;
                    current_wt_leaves.insert(
                        path.clone(),
                        StashLeaf {
                            mode: wb.mode,
                            oid,
                        },
                    );
                }
                None => {
                    current_wt_leaves.remove(path);
                }
            }
        }
        let current_wt_tree = write_tree_from_leaves(odb, &current_wt_leaves)?;

        let reverse_merge = merge_trees(
            odb,
            Some(&staged_tree),
            &current_wt_tree,
            &head_tree_oid,
            &MergeOptions {
                detect_renames: false,
                ..MergeOptions::default()
            },
        )?;
        if reverse_merge.status == MergeStatus::Conflicts {
            return Err(Error::Refused(
                "Cannot remove worktree changes".to_string(),
            ));
        }
        let merged_wt_tree = reverse_merge.tree.unwrap_or(head_tree_oid);
        let merged_wt_leaves = flatten_tree(odb, &merged_wt_tree)?;

        (staged_tree, staged_tree, Some((staged_leaves, merged_wt_leaves)))
    } else {
        // Standard push (full or pathspec):
        // - `i_tree` captures the current full index (matching Git 2.39.5).
        // - `w_tree` starts from `i_tree` and applies worktree deltas on matched paths.
        let i_tree = write_tree_from_leaves(odb, &index_leaves)?;
        let mut w_leaves = index_leaves.clone();
        for (path, delta) in &wt_deltas {
            match delta {
                Some(wb) => {
                    let oid = odb.write(ObjectKind::Blob, &wb.data)?;
                    w_leaves.insert(
                        path.clone(),
                        StashLeaf {
                            mode: wb.mode,
                            oid,
                        },
                    );
                }
                None => {
                    w_leaves.remove(path);
                }
            }
        }
        let w_tree = write_tree_from_leaves(odb, &w_leaves)?;
        (i_tree, w_tree, None)
    };

    // Build untracked tree (`u_tree`) when `-u` or `-a` was requested.
    let u_tree_oid = if include_untracked {
        let mut u_leaves: BTreeMap<Vec<u8>, StashLeaf> = BTreeMap::new();
        for rel in &untracked_paths {
            let fs_path = join_repo_path(work_tree, rel)?;
            if let Some(wb) = read_worktree_blob(&fs_path)? {
                let oid = odb.write(ObjectKind::Blob, &wb.data)?;
                u_leaves.insert(
                    rel.clone(),
                    StashLeaf {
                        mode: wb.mode,
                        oid,
                    },
                );
            }
        }
        Some(write_tree_from_leaves(odb, &u_leaves)?)
    } else {
        None
    };

    // Resolve signatures & format Git 2.39.5 commit / reflog messages.
    let cfg = Config::load(repo.git_dir()).ok();
    let committer = options
        .signature
        .clone()
        .unwrap_or_else(|| resolve_committer_signature(cfg.as_ref()));
    let author = options
        .signature
        .clone()
        .unwrap_or_else(|| resolve_author_signature(cfg.as_ref(), &committer));

    let short_head = &head_commit_oid.to_hex()[..7];
    let head_subject = head_commit.subject();
    let base_desc = if head_subject.is_empty() {
        format!("{}: {}", branch_label, short_head)
    } else {
        format!("{}: {} {}", branch_label, short_head, head_subject)
    };

    let i_commit = Commit::new(
        i_tree_oid,
        vec![head_commit_oid],
        author.clone(),
        committer.clone(),
        Vec::new(),
        format!("index on {}\n", base_desc),
    );
    let i_commit_oid = odb.write(ObjectKind::Commit, &i_commit.serialize())?;

    let u_commit_oid = if let Some(u_tree) = u_tree_oid {
        let u_commit = Commit::new(
            u_tree,
            Vec::new(),
            author.clone(),
            committer.clone(),
            Vec::new(),
            format!("untracked files on {}\n", base_desc),
        );
        Some(odb.write(ObjectKind::Commit, &u_commit.serialize())?)
    } else {
        None
    };

    let stash_msg = match options.message.as_deref() {
        Some(custom) if !custom.is_empty() => format!("On {}: {}", branch_label, custom),
        _ => format!("WIP on {}", base_desc),
    };

    let mut w_parents = vec![head_commit_oid, i_commit_oid];
    if let Some(u_oid) = u_commit_oid {
        w_parents.push(u_oid);
    }
    let w_commit = Commit::new(
        w_tree_oid,
        w_parents,
        author,
        committer.clone(),
        Vec::new(),
        stash_msg.clone(),
    );
    let w_commit_oid = odb.write(ObjectKind::Commit, &w_commit.serialize())?;

    // Persist `refs/stash` + `logs/refs/stash` atomically.
    stash_store(repo, refs, &w_commit_oid, Some(&stash_msg), Some(&committer))?;

    // Remove stashed untracked/ignored files deepest-first and prune newly emptied parent dirs
    // BEFORE resetting tracked files (so `file -> dir` replacements such as `b.txt/sub` are
    // cleared before `reset --hard` restores regular file `b.txt`).
    if !untracked_paths.is_empty() {
        remove_worktree_paths_deepest_first(work_tree, &untracked_paths)?;
    }

    // Reset worktree and index according to push mode.
    if let Some((staged_leaves, merged_wt_leaves)) = staged_reset_wt_leaves {
        // `--staged`: apply the reverse-merged worktree changes ONLY for paths that had staged
        // changes, and reset those paths in the index to HEAD (unless `--keep-index`).
        let mut changed_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
        for p in all_tracked_paths.iter().filter(|p| matches_pathspec(pathspec, p)) {
            if head_leaves.get(p) != staged_leaves.get(p) {
                changed_paths.insert(p.clone());
            }
        }
        apply_partial_worktree_reset(
            work_tree,
            odb,
            &changed_paths,
            &merged_wt_leaves,
        )?;
        if !options.keep_index {
            for p in &changed_paths {
                index.remove(p, None);
                if let Some(&h_leaf) = head_leaves.get(p) {
                    let stat = if merged_wt_leaves.get(p) == Some(&h_leaf) {
                        stat_for_path(work_tree, p).unwrap_or_default()
                    } else {
                        StatData::default()
                    };
                    index.insert(make_index_entry(p, h_leaf, 0, stat));
                }
            }
        } else {
            // `--staged --keep-index`: keep staged entries in index, invalidate their stat cache
            // where disk now differs from index.
            for entry in index.entries_mut() {
                if changed_paths.contains(entry.path()) {
                    entry.set_stat(StatData::default());
                }
            }
        }
        index.write_and_update_mtime(&repo.index_path(), &IndexWriteOptions::default())?;
    } else if pathspec.is_some() {
        // Pathspec partial stash: reset ONLY matched tracked paths in worktree (and index unless
        // `--keep-index`), leaving non-matching files untouched in both index and worktree.
        let target_leaves = if options.keep_index {
            &index_leaves
        } else {
            &head_leaves
        };

        let mut matched_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
        for p in &all_tracked_paths {
            if matches_pathspec(pathspec, p) {
                matched_paths.insert(p.clone());
            }
        }

        apply_partial_worktree_reset(work_tree, odb, &matched_paths, target_leaves)?;

        if !options.keep_index {
            for p in &matched_paths {
                index.remove(p, None);
                if let Some(&leaf) = head_leaves.get(p) {
                    let stat = stat_for_path(work_tree, p).unwrap_or_default();
                    index.insert(make_index_entry(p, leaf, 0, stat));
                }
            }
        } else {
            // Keep index entries intact, refresh stat for matched paths we just checked out.
            for entry in index.entries_mut() {
                if entry.stage() == 0 && matched_paths.contains(entry.path()) {
                    if let Some(stat) = stat_for_path(work_tree, entry.path()) {
                        entry.set_stat(stat);
                    }
                }
            }
        }
        index.write_and_update_mtime(&repo.index_path(), &IndexWriteOptions::default())?;
    } else if options.keep_index {
        // Full `--keep-index`: keep current index intact, reset worktree tracked files (including
        // paths staged for deletion in `head_leaves \ index_leaves`) to match the current index.
        let tracked_to_reset: BTreeSet<Vec<u8>> = index_leaves
            .keys()
            .chain(head_leaves.keys())
            .cloned()
            .collect();
        apply_partial_worktree_reset(work_tree, odb, &tracked_to_reset, &index_leaves)?;
        for entry in index.entries_mut() {
            if entry.stage() == 0 {
                if let Some(stat) = stat_for_path(work_tree, entry.path()) {
                    entry.set_stat(stat);
                }
            }
        }
        index.write_and_update_mtime(&repo.index_path(), &IndexWriteOptions::default())?;
    } else {
        // Full standard stash: hard-reset index and worktree to HEAD using `crate::reset::reset`.
        reset_with_reflog_label(
            repo,
            odb,
            refs,
            index,
            &ResetOptions {
                kind: ResetKind::Hard,
                target: Some(head_commit_oid),
                pathspec: None,
                record_orig_head: true,
            },
            Some("HEAD"),
        )?;
    }

    Ok(Some(w_commit_oid))
}

/// Stores an existing stash commit `oid` onto `refs/stash` with a guaranteed `logs/refs/stash`
/// reflog entry.
pub fn stash_store(
    repo: &RepoPaths,
    refs: &RefStore,
    oid: &ObjectId,
    message: Option<&str>,
    signature: Option<&Signature>,
) -> Result<()> {
    let stash_ref = RefName::new(REFS_STASH)?;
    let old_oid = refs.resolve(REFS_STASH)?.unwrap_or_else(ObjectId::null);
    let msg = message
        .filter(|m| !m.is_empty())
        .unwrap_or("autostash");
    let who = match signature {
        Some(sig) => sig.clone(),
        None => {
            let cfg = Config::load(repo.git_dir()).ok();
            resolve_committer_signature(cfg.as_ref())
        }
    };

    // Append reflog before updating `refs/stash` (upstream ordering invariant), and pass
    // `log_message: None` to `update_no_deref` to avoid duplicate reflog lines.
    refs.append_reflog(REFS_STASH, &old_oid, oid, &who, msg)?;
    refs.update_no_deref(&stash_ref, oid, None, None)?;
    Ok(())
}

/// Lists stash entries, most recent first (`stash@{0}` at index 0).
pub fn stash_list(_repo: &RepoPaths, refs: &RefStore) -> Result<Vec<StashEntry>> {
    let entries = refs.reflog(REFS_STASH)?;
    let mut out = Vec::with_capacity(entries.len());
    for (idx, entry) in entries.iter().rev().enumerate() {
        let msg = entry.message().to_string();
        let branch = extract_branch_from_stash_message(&msg);
        out.push(StashEntry {
            index: idx,
            id: *entry.new_id(),
            message: msg,
            branch,
        });
    }
    Ok(out)
}

/// Applies a stash without removing it.
///
/// - Uses 3-way `ort` merge of `stash^1 -> current_index` with `stash`, using conflict marker
///   labels `Updated upstream` and `Stashed changes`.
/// - When `restore_index` is `true` (`--index`), also restores staged changes from `stash^2`.
/// - When the stash has a 3rd parent (`stash^3`), verifies no untracked file collision exists
///   before mutating anything, then restores those untracked files into the worktree.
/// - Returns [`Error::Conflicts`] when the merge produces conflicts (after writing conflict
///   markers to the worktree and stage 1/2/3 entries to `.git/index`).
pub fn stash_apply(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    which: Option<usize>,
    restore_index: bool,
) -> Result<()> {
    let work_tree = require_work_tree(repo)?;

    if index.has_conflicts() {
        return Err(Error::Refused(
            "Cannot apply stash: unmerged index entries exist".to_string(),
        ));
    }

    let (stash_oid, stash_commit) = resolve_stash_commit(odb, refs, which)?;
    let parents = stash_commit.parents();
    if parents.len() < 2 {
        return Err(Error::Refused(format!(
            "'{}' is not a stash-like commit",
            stash_oid.to_hex()
        )));
    }

    let (_, b_commit) = peel_to_commit(odb, &parents[0])?;
    let (_, i_commit) = peel_to_commit(odb, &parents[1])?;
    let b_tree = *b_commit.tree();
    let i_tree = *i_commit.tree();
    let w_tree = *stash_commit.tree();
    let u_tree = if parents.len() >= 3 {
        let (_, u_commit) = peel_to_commit(odb, &parents[2])?;
        Some(*u_commit.tree())
    } else {
        None
    };

    let u_leaves = match u_tree {
        Some(ut) => flatten_tree(odb, &ut)?,
        None => BTreeMap::new(),
    };

    // Snapshot current index (`c_tree` / `c_leaves`) and existing stats.
    let mut c_leaves: BTreeMap<Vec<u8>, StashLeaf> = BTreeMap::new();
    let mut c_stats: BTreeMap<Vec<u8>, StatData> = BTreeMap::new();
    let mut c_trusted_stats: BTreeMap<Vec<u8>, StatData> = BTreeMap::new();
    for entry in index.entries() {
        if entry.stage() == 0 && !entry.flags().intent_to_add() {
            let mode = file_mode_from_octal(entry.mode())?;
            c_leaves.insert(
                entry.path().to_vec(),
                StashLeaf {
                    mode,
                    oid: *entry.id(),
                },
            );
            c_stats.insert(entry.path().to_vec(), *entry.stat());
            if !is_index_entry_racy(index, entry) {
                c_trusted_stats.insert(entry.path().to_vec(), *entry.stat());
            }
        }
    }
    let c_tree = write_tree_from_leaves(odb, &c_leaves)?;

    // Compute 3-way merges IN MEMORY first so pre-flight dirty-worktree and untracked-obstruction
    // checks inspect the exact paths that `ort` will modify, create, rename into, displace, or
    // remove (before touching anything on disk).
    let mut merge_opts = MergeOptions {
        ours_label: "Updated upstream".to_string(),
        theirs_label: "Stashed changes".to_string(),
        ..MergeOptions::default()
    };
    if let Ok(cfg) = Config::load(repo.git_dir()) {
        if let Some(style) = cfg.get("merge.conflictstyle") {
            if style.eq_ignore_ascii_case("diff3") || style.eq_ignore_ascii_case("zdiff3") {
                merge_opts.diff3 = true;
            }
        }
    }

    let w_merge = merge_trees(odb, Some(&b_tree), &c_tree, &w_tree, &merge_opts)?;
    let w_merge_tree = w_merge
        .tree
        .ok_or_else(|| Error::Other("stash merge did not produce a tree".to_string()))?;
    let w_merge_leaves = flatten_tree(odb, &w_merge_tree)?;

    // Pre-flight check 1: if `--index`, verify `stash^1 -> stash^2` applies cleanly onto `c_tree`.
    let restored_index_leaves = if restore_index {
        if i_tree == b_tree {
            Some(c_leaves.clone())
        } else {
            let i_merge = merge_trees(odb, Some(&b_tree), &c_tree, &i_tree, &merge_opts)?;
            if i_merge.status == MergeStatus::Conflicts {
                return Err(Error::Refused(
                    "conflicts in index. Try without --index.".to_string(),
                ));
            }
            let i_merge_tree = i_merge.tree.unwrap_or(c_tree);
            Some(flatten_tree(odb, &i_merge_tree)?)
        }
    } else {
        None
    };

    let has_conflicts = w_merge.status == MergeStatus::Conflicts;
    let conflicted_paths: BTreeSet<Vec<u8>> = w_merge
        .index
        .unmerged_paths()
        .into_iter()
        .chain(w_merge.conflicts.iter().map(|c| c.path.clone()))
        .collect();

    let removed_paths: BTreeSet<Vec<u8>> = c_leaves
        .keys()
        .filter(|p| !w_merge_leaves.contains_key(*p))
        .cloned()
        .collect();

    let written_paths: BTreeSet<Vec<u8>> = w_merge_leaves
        .iter()
        .filter(|(p, leaf)| c_leaves.get(*p) != Some(*leaf) || conflicted_paths.contains(*p))
        .map(|(p, _)| p.clone())
        .collect();

    // Pre-flight check 2: refuse if dirty unstaged worktree changes on any affected tracked path
    // (including rename targets, deleted paths, and `--index` updated paths) would be overwritten.
    let mut dirty_check_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    for path in &removed_paths {
        dirty_check_paths.insert(path.clone());
    }
    for path in &written_paths {
        if c_leaves.contains_key(path) {
            dirty_check_paths.insert(path.clone());
        }
    }
    if let Some(ref i_final) = restored_index_leaves {
        for path in c_leaves.keys() {
            if i_final.get(path) != c_leaves.get(path) {
                dirty_check_paths.insert(path.clone());
            }
        }
    }

    let mut dirty_tracked: Vec<String> = Vec::new();
    for path in &dirty_check_paths {
        if let Some(&c_leaf) = c_leaves.get(path) {
            let trusted_stat = c_trusted_stats.get(path).copied();
            if inspect_worktree_path(work_tree, path, Some(c_leaf), trusted_stat)?.is_some() {
                dirty_tracked.push(String::from_utf8_lossy(path).into_owned());
            }
        }
    }
    if !dirty_tracked.is_empty() {
        return Err(Error::Refused(format!(
            "Your local changes to the following files would be overwritten by merge:\n\t{}",
            dirty_tracked.join("\n\t")
        )));
    }

    // Pre-flight check 3: refuse if any newly written/displaced path in `w_merge_leaves` is
    // obstructed on disk by an untracked file, non-empty untracked directory, or ancestor file.
    let mut obstructing_untracked: BTreeSet<String> = BTreeSet::new();
    for path in &written_paths {
        if !c_leaves.contains_key(path) {
            let fs_path = join_repo_path(work_tree, path)?;
            match fs::symlink_metadata(&fs_path) {
                Ok(meta) => {
                    if meta.is_dir() {
                        if !dir_will_be_emptied_by_removal(&fs_path, path, &removed_paths)? {
                            obstructing_untracked
                                .insert(String::from_utf8_lossy(path).into_owned());
                        }
                    } else {
                        obstructing_untracked.insert(String::from_utf8_lossy(path).into_owned());
                    }
                }
                Err(e) if is_not_found_or_not_a_dir(&e) => {}
                Err(e) => return Err(Error::Io(e)),
            }
        }

        // Check every strict ancestor prefix for an obstructing non-directory (e.g. untracked
        // file `dir` obstructing stash-added `dir/file.txt`).
        let mut prefix = Vec::new();
        for part in path.split(|&b| b == b'/') {
            if !prefix.is_empty() {
                if !removed_paths.contains(&prefix) {
                    let anc_fs = join_repo_path(work_tree, &prefix)?;
                    match fs::symlink_metadata(&anc_fs) {
                        Ok(meta) if !meta.is_dir() => {
                            obstructing_untracked
                                .insert(String::from_utf8_lossy(&prefix).into_owned());
                        }
                        Ok(_) => {}
                        Err(e) if is_not_found_or_not_a_dir(&e) => {}
                        Err(e) => return Err(Error::Io(e)),
                    }
                }
                prefix.push(b'/');
            }
            prefix.extend_from_slice(part);
        }
    }
    if !obstructing_untracked.is_empty() {
        let items: Vec<String> = obstructing_untracked.into_iter().collect();
        return Err(Error::Refused(format!(
            "The following untracked working tree files would be overwritten by merge:\n\t{}",
            items.join("\n\t")
        )));
    }

    // Pre-flight check 4: verify untracked files in `stash^3` will not collide with existing
    // worktree paths or resulting tracked paths BEFORE mutating anything on disk.
    if !u_leaves.is_empty() {
        check_untracked_collisions(work_tree, &u_leaves, &removed_paths, &w_merge_leaves)?;
    }

    // Materialize tracked worktree changes ONLY for paths that changed relative to `c_leaves`
    // (or are conflicted/displaced), so untouched local dirty files remain completely intact.
    let to_remove: Vec<Vec<u8>> = removed_paths.iter().cloned().collect();
    if !to_remove.is_empty() {
        remove_worktree_paths_deepest_first(work_tree, &to_remove)?;
    }

    let mut written_leaves: BTreeMap<Vec<u8>, StashLeaf> = BTreeMap::new();
    for path in &written_paths {
        if let Some(&leaf) = w_merge_leaves.get(path) {
            let fs_path = join_repo_path(work_tree, path)?;
            materialize_leaf(odb, &fs_path, leaf)?;
            written_leaves.insert(path.clone(), leaf);
        }
    }

    // Materialize untracked files from `stash^3` (without adding them to the index).
    for (path, &leaf) in &u_leaves {
        let fs_path = join_repo_path(work_tree, path)?;
        materialize_leaf(odb, &fs_path, leaf)?;
    }

    // Build resulting index according to `--index` and conflict status.
    let mut next_index = Index::new();
    if has_conflicts {
        // On conflict, record exact conflict stages 1/2/3 from `w_merge.index` and stage-0 entries
        // for clean paths (preserving `--index` entries on non-conflicted paths if requested).
        for entry in w_merge.index.entries() {
            if entry.stage() != 0 {
                next_index.insert(entry.clone());
            } else {
                let target_leaf = restored_index_leaves
                    .as_ref()
                    .and_then(|il| il.get(entry.path()).copied())
                    .unwrap_or(StashLeaf {
                        mode: file_mode_from_octal(entry.mode())?,
                        oid: *entry.id(),
                    });
                let stat = compute_stage0_stat(
                    work_tree,
                    entry.path(),
                    target_leaf,
                    &c_leaves,
                    &c_stats,
                    &written_leaves,
                );
                next_index.insert(make_index_entry(entry.path(), target_leaf, 0, stat));
            }
        }
        // If `--index` added any clean path not present in `w_merge.index` stage-0 (e.g. staged
        // add + worktree delete), include it too unless conflicted.
        if let Some(ref i_final) = restored_index_leaves {
            for (path, &leaf) in i_final {
                if !conflicted_paths.contains(path) && next_index.get(path, 0).is_none() {
                    let stat = compute_stage0_stat(
                        work_tree,
                        path,
                        leaf,
                        &c_leaves,
                        &c_stats,
                        &written_leaves,
                    );
                    next_index.insert(make_index_entry(path, leaf, 0, stat));
                }
            }
        }
    } else if let Some(ref i_final) = restored_index_leaves {
        // Clean apply WITH `--index`: index reflects `i_final`.
        for (path, &leaf) in i_final {
            let stat = compute_stage0_stat(
                work_tree,
                path,
                leaf,
                &c_leaves,
                &c_stats,
                &written_leaves,
            );
            next_index.insert(make_index_entry(path, leaf, 0, stat));
        }
    } else {
        // Clean apply WITHOUT `--index`:
        // - Keep all existing `c_leaves` entries in the index (so modifications/deletions appear
        //   unstaged in `status`).
        // - Add newly introduced files (`w_merge_leaves \ c_leaves`) at stage 0 (so added files
        //   appear as `A ` in `status`, matching Git 2.39.5).
        for (path, &leaf) in &c_leaves {
            let stat = if written_leaves.contains_key(path) || !w_merge_leaves.contains_key(path) {
                // Disk file was modified or removed relative to `c_leaves`: clear stat so `status`
                // detects the worktree diff immediately.
                StatData::default()
            } else {
                c_stats.get(path).copied().unwrap_or_default()
            };
            next_index.insert(make_index_entry(path, leaf, 0, stat));
        }
        for (path, &leaf) in &w_merge_leaves {
            if !c_leaves.contains_key(path) {
                let stat = stat_for_path(work_tree, path).unwrap_or_default();
                next_index.insert(make_index_entry(path, leaf, 0, stat));
            }
        }
    }

    next_index.write_and_update_mtime(&repo.index_path(), &IndexWriteOptions::default())?;
    *index = next_index;

    if has_conflicts {
        return Err(Error::from_conflicts(&w_merge.conflicts));
    }

    Ok(())
}

/// Applies a stash and removes it ONLY when the apply succeeds cleanly without conflicts.
pub fn stash_pop(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    which: Option<usize>,
    restore_index: bool,
) -> Result<()> {
    stash_apply(repo, odb, refs, index, which, restore_index)?;
    stash_drop(repo, refs, which)?;
    Ok(())
}

/// Drops a stash entry (defaults to `stash@{0}`), atomically rewriting `logs/refs/stash` via
/// [`LockFile`] while preserving the `old_id -> new_id` reflog chain, and updating or deleting
/// `refs/stash`.
pub fn stash_drop(repo: &RepoPaths, refs: &RefStore, which: Option<usize>) -> Result<()> {
    let idx = which.unwrap_or(0);
    let mut entries = refs.reflog(REFS_STASH)?;
    if entries.is_empty() || idx >= entries.len() {
        return Err(Error::Refused(format!(
            "stash@{{{}}} is not a valid reference",
            idx
        )));
    }

    let remove_pos = entries.len() - 1 - idx;
    entries.remove(remove_pos);

    let stash_ref = RefName::new(REFS_STASH)?;
    if entries.is_empty() {
        match refs.delete(&stash_ref, None) {
            Ok(()) => {}
            Err(rgit_refs_config::Error::RefNotFound(_)) => {}
            Err(e) => return Err(Error::from(e)),
        }
        refs.delete_reflog(REFS_STASH)?;
        return Ok(());
    }

    // Rewrite `<common_dir>/logs/refs/stash` atomically with intact old/new OID linkage.
    let log_path = repo.common_dir().join("logs").join(REFS_STASH);
    if let Some(parent) = log_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut buf = String::new();
    let mut prev_oid = ObjectId::null();
    for entry in &entries {
        let new_oid = *entry.new_id();
        format_reflog_line(&mut buf, &prev_oid, &new_oid, entry);
        prev_oid = new_oid;
    }

    let mut lock = LockFile::acquire(&log_path)?;
    lock.write_all(buf.as_bytes())?;
    lock.commit()?;

    // Update `refs/stash` to point at the newest remaining entry without appending a new log line.
    let new_top = *entries.last().unwrap().new_id();
    refs.update_no_deref(&stash_ref, &new_top, None, None)?;
    Ok(())
}

/// Removes all stash entries (`refs/stash` and `logs/refs/stash`).
pub fn stash_clear(_repo: &RepoPaths, refs: &RefStore) -> Result<()> {
    let stash_ref = RefName::new(REFS_STASH)?;
    match refs.delete(&stash_ref, None) {
        Ok(()) => {}
        Err(rgit_refs_config::Error::RefNotFound(_)) => {}
        Err(e) => return Err(Error::from(e)),
    }
    refs.delete_reflog(REFS_STASH)?;
    Ok(())
}

/// Creates and checks out a new branch named `branch_name` starting from the commit where the
/// specified stash was originally created (`stash^1`), applies the stash with `--index`, and drops
/// the stash if and only if the apply succeeds cleanly.
///
/// Returns the base commit [`ObjectId`] that the new branch starts at.
pub fn stash_branch(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    branch_name: &str,
    which: Option<usize>,
) -> Result<ObjectId> {
    let _work_tree = require_work_tree(repo)?;

    // Pre-validate branch name and non-existence BEFORE checking out or mutating state.
    let short = branch_name
        .strip_prefix("refs/heads/")
        .unwrap_or(branch_name);
    if !RefName::is_valid_branch_name(short) {
        return Err(Error::Refused(format!(
            "'{}' is not a valid branch name",
            branch_name
        )));
    }
    let full_branch = format!("refs/heads/{}", short);
    if refs.read(&full_branch)?.is_some() {
        return Err(Error::Refused(format!(
            "a branch named '{}' already exists",
            short
        )));
    }

    let (stash_oid, stash_commit) = resolve_stash_commit(odb, refs, which)?;
    let parents = stash_commit.parents();
    if parents.len() < 2 {
        return Err(Error::Refused(format!(
            "'{}' is not a stash-like commit",
            stash_oid.to_hex()
        )));
    }
    let (base_oid, base_commit) = peel_to_commit(odb, &parents[0])?;
    let base_tree = *base_commit.tree();

    // Determine current HEAD tree for safe 2-way checkout.
    let head_tree = match refs.resolve("HEAD")? {
        Some(h) => {
            let (_, hc) = peel_to_commit(odb, &h)?;
            Some(*hc.tree())
        }
        None => None,
    };

    // Safely checkout `base_tree` before creating the branch so dirty local files abort cleanly.
    checkout_tree(
        repo,
        odb,
        index,
        head_tree.as_ref(),
        &base_tree,
        &CheckoutTreeOptions::default(),
    )?;

    // Create the new branch at `base_oid` and attach `HEAD` to it.
    create_branch(
        repo,
        refs,
        short,
        Some(base_oid),
        &BranchOptions {
            switch: true,
            ..BranchOptions::default()
        },
    )?;

    // Apply the stash with `--index` and drop only on clean success.
    stash_apply(repo, odb, refs, index, which, true)?;
    stash_drop(repo, refs, which)?;

    Ok(base_oid)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

struct WorktreeBlob {
    mode: FileMode,
    data: Vec<u8>,
}

fn require_work_tree(repo: &RepoPaths) -> Result<&Path> {
    repo.work_tree()
        .ok_or_else(|| Error::Refused("this operation must be run in a work tree".to_string()))
}

fn resolve_stash_commit(
    odb: &Odb,
    refs: &RefStore,
    which: Option<usize>,
) -> Result<(ObjectId, Commit)> {
    let idx = which.unwrap_or(0);
    let entries = refs.reflog(REFS_STASH)?;
    let stash_oid = if !entries.is_empty() {
        if idx >= entries.len() {
            return Err(Error::Refused(format!(
                "stash@{{{}}} is not a valid reference",
                idx
            )));
        }
        *entries[entries.len() - 1 - idx].new_id()
    } else if idx == 0 {
        refs.resolve(REFS_STASH)?.ok_or_else(|| {
            Error::Refused("No stash entries found.".to_string())
        })?
    } else {
        return Err(Error::Refused(format!(
            "stash@{{{}}} is not a valid reference",
            idx
        )));
    };

    peel_to_commit(odb, &stash_oid)
}

fn peel_to_commit(odb: &Odb, oid: &ObjectId) -> Result<(ObjectId, Commit)> {
    let commit_oid = peel(odb, oid, ObjectKind::Commit)?
        .ok_or_else(|| Error::Refused(format!("not a commit: {}", oid.to_hex())))?;
    let obj = odb
        .read(&commit_oid)?
        .ok_or_else(|| Error::Other(format!("missing commit object {}", commit_oid.to_hex())))?;
    let commit = Commit::parse(obj.data())?;
    Ok((commit_oid, commit))
}

fn flatten_tree(odb: &Odb, tree_oid: &ObjectId) -> Result<BTreeMap<Vec<u8>, StashLeaf>> {
    let mut out = BTreeMap::new();
    flatten_tree_rec(odb, tree_oid, &mut Vec::new(), &mut out)?;
    Ok(out)
}

fn flatten_tree_rec(
    odb: &Odb,
    tree_oid: &ObjectId,
    prefix: &mut Vec<u8>,
    out: &mut BTreeMap<Vec<u8>, StashLeaf>,
) -> Result<()> {
    let obj = odb
        .read(tree_oid)?
        .ok_or_else(|| Error::Other(format!("missing tree object {}", tree_oid.to_hex())))?;
    if obj.kind() != ObjectKind::Tree {
        return Err(Error::Other(format!(
            "expected tree {}, found {}",
            tree_oid.to_hex(),
            obj.kind().as_str()
        )));
    }
    let tree = Tree::parse(obj.data())?;
    let orig_len = prefix.len();
    for entry in tree.entries() {
        prefix.truncate(orig_len);
        if !prefix.is_empty() {
            prefix.push(b'/');
        }
        prefix.extend_from_slice(entry.name());
        if entry.mode() == FileMode::Tree {
            flatten_tree_rec(odb, entry.id(), prefix, out)?;
        } else {
            out.insert(
                prefix.clone(),
                StashLeaf {
                    mode: entry.mode(),
                    oid: *entry.id(),
                },
            );
        }
    }
    prefix.truncate(orig_len);
    Ok(())
}

fn write_tree_from_leaves(odb: &Odb, leaves: &BTreeMap<Vec<u8>, StashLeaf>) -> Result<ObjectId> {
    let mut tmp = Index::new();
    for (path, &leaf) in leaves {
        tmp.insert(make_index_entry(path, leaf, 0, StatData::default()));
    }
    Ok(tmp.write_tree(odb)?)
}

fn make_index_entry(path: &[u8], leaf: StashLeaf, stage: u8, stat: StatData) -> IndexEntry {
    IndexEntry::new(
        stat,
        leaf.mode.to_octal(),
        leaf.oid,
        stage,
        path.to_vec(),
        EntryFlags::new(),
    )
}

fn file_mode_from_octal(mode: u32) -> Result<FileMode> {
    match mode {
        0o100644 => Ok(FileMode::Regular),
        0o100755 => Ok(FileMode::Executable),
        0o120000 => Ok(FileMode::Symlink),
        0o160000 => Ok(FileMode::Gitlink),
        0o040000 => Ok(FileMode::Tree),
        other => Err(Error::Other(format!("unsupported file mode {:o}", other))),
    }
}

fn matches_pathspec(pathspec: Option<&Pathspec>, path: &[u8]) -> bool {
    match pathspec {
        None => true,
        Some(ps) => ps.matches(path, false),
    }
}

fn is_index_entry_racy(index: &Index, entry: &IndexEntry) -> bool {
    match index.mtime_secs() {
        Some(secs) => index.is_racy(entry, secs),
        None => true,
    }
}

fn is_not_found_or_not_a_dir(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::NotFound || err.kind() == io::ErrorKind::NotADirectory
}

/// Inspects a worktree path against an expected index leaf.
///
/// `trusted_stat` MUST only be `Some` when the corresponding index entry has already been verified
/// non-racy and non-smudged against `index.mtime_secs()`.
///
/// Returns:
/// - `Ok(None)` when worktree matches `expected` (no unstaged delta).
/// - `Ok(Some(None))` when the file is missing/deleted in the worktree (or replaced by a dir).
/// - `Ok(Some(Some(blob)))` when the file exists with different mode or content.
fn inspect_worktree_path(
    work_tree: &Path,
    rel: &[u8],
    expected: Option<StashLeaf>,
    trusted_stat: Option<StatData>,
) -> Result<Option<Option<WorktreeBlob>>> {
    let fs_path = join_repo_path(work_tree, rel)?;
    let meta = match fs::symlink_metadata(&fs_path) {
        Ok(m) => m,
        Err(e) if is_not_found_or_not_a_dir(&e) => {
            return if expected.is_some() {
                Ok(Some(None))
            } else {
                Ok(None)
            };
        }
        Err(e) => return Err(Error::Io(e)),
    };

    // Gitlink entries: treat existing directory as unchanged passive gitlink.
    if let Some(exp) = expected {
        if exp.mode == FileMode::Gitlink {
            if meta.is_dir() {
                return Ok(None);
            }
        }
    }

    if meta.is_dir() {
        return if expected.is_some() {
            Ok(Some(None))
        } else {
            Ok(None)
        };
    }

    // Fast path: when non-racy cached stat and mode match `expected`, skip reading bytes from disk.
    if let (Some(exp), Some(stat)) = (expected, trusted_stat) {
        if !stat.is_zero() {
            let cur_stat = StatData::from_metadata(&meta);
            if canonical_mode_from_metadata(&meta) == Some(exp.mode.to_octal())
                && stat.matches(&cur_stat)
            {
                return Ok(None);
            }
        }
    }

    let Some(wb) = read_worktree_blob(&fs_path)? else {
        return if expected.is_some() {
            Ok(Some(None))
        } else {
            Ok(None)
        };
    };

    if let Some(exp) = expected {
        let oid = hash_object(ObjectKind::Blob, &wb.data);
        if exp.mode == wb.mode && exp.oid == oid {
            return Ok(None);
        }
    }

    Ok(Some(Some(wb)))
}

fn read_worktree_blob(fs_path: &Path) -> Result<Option<WorktreeBlob>> {
    let meta = match fs::symlink_metadata(fs_path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(Error::Io(e)),
    };
    if meta.is_dir() {
        return Ok(None);
    }
    if meta.file_type().is_symlink() {
        let target = fs::read_link(fs_path)?;
        let data = path_to_bytes(&target);
        return Ok(Some(WorktreeBlob {
            mode: FileMode::Symlink,
            data,
        }));
    }
    let data = fs::read(fs_path)?;
    let mode = if canonical_mode_from_metadata(&meta) == Some(0o100755) {
        FileMode::Executable
    } else {
        FileMode::Regular
    };
    Ok(Some(WorktreeBlob { mode, data }))
}

fn collect_untracked_files(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    include_ignored: bool,
    pathspec: Option<&Pathspec>,
) -> Result<Vec<Vec<u8>>> {
    let cfg = Config::load(repo.git_dir()).unwrap_or_default();
    let ignore = IgnoreStack::load_repo_defaults(repo, &cfg).unwrap_or_else(|_| IgnoreStack::new());
    let report = status(
        repo,
        odb,
        refs,
        index,
        &ignore,
        &StatusOptions {
            untracked: Some(1), // `-uall` expands directories into individual files
            show_ignored: include_ignored,
            detect_renames: false,
            rename_threshold: 50,
            pathspec: pathspec.cloned(),
            may_write_index: false,
            show_branch: false,
            submodule_summary: false,
        },
    )?;

    let mut paths = Vec::new();
    for entry in report.entries {
        if entry.is_dir {
            continue;
        }
        let include = match (entry.index_state, entry.worktree_state) {
            (StatusState::Untracked, StatusState::Untracked) => true,
            (StatusState::Ignored, StatusState::Ignored) => include_ignored,
            _ => false,
        };
        if include {
            paths.push(entry.path);
        }
    }
    paths.sort();
    paths.dedup();
    Ok(paths)
}

fn check_untracked_collisions(
    work_tree: &Path,
    u_leaves: &BTreeMap<Vec<u8>, StashLeaf>,
    removed_paths: &BTreeSet<Vec<u8>>,
    w_merge_leaves: &BTreeMap<Vec<u8>, StashLeaf>,
) -> Result<()> {
    for rel in u_leaves.keys() {
        // Check if path exists in resulting tracked tree (exact file or directory prefix).
        let mut dir_prefix = Vec::with_capacity(rel.len() + 1);
        dir_prefix.extend_from_slice(rel);
        dir_prefix.push(b'/');
        if w_merge_leaves.contains_key(rel)
            || w_merge_leaves.keys().any(|k| k.starts_with(&dir_prefix))
        {
            return Err(Error::Refused(format!(
                "{} already exists, no checkout",
                String::from_utf8_lossy(rel)
            )));
        }

        let fs_path = join_repo_path(work_tree, rel)?;
        match fs::symlink_metadata(&fs_path) {
            Ok(meta) => {
                if meta.is_dir() {
                    // A directory on disk is only cleared if tracked children inside it are being
                    // removed by `removed_paths` and no other files/subdirs remain.
                    let has_removed_descendant =
                        removed_paths.iter().any(|p| p.starts_with(&dir_prefix));
                    if !has_removed_descendant
                        || !dir_will_be_emptied_by_removal(&fs_path, rel, removed_paths)?
                    {
                        return Err(Error::Refused(format!(
                            "{} already exists, no checkout",
                            String::from_utf8_lossy(rel)
                        )));
                    }
                } else if !removed_paths.contains(rel) {
                    return Err(Error::Refused(format!(
                        "{} already exists, no checkout",
                        String::from_utf8_lossy(rel)
                    )));
                }
            }
            Err(e) if is_not_found_or_not_a_dir(&e) => {}
            Err(e) => return Err(Error::Io(e)),
        }

        // Check ancestor directory prefixes for file-vs-directory obstruction (accounting for
        // tracked files at `prefix` that will be removed before `u_leaves` is materialized).
        let mut prefix = Vec::new();
        for part in rel.split(|&b| b == b'/') {
            if !prefix.is_empty() {
                if w_merge_leaves.contains_key(&prefix) {
                    return Err(Error::Refused(format!(
                        "{} already exists, no checkout",
                        String::from_utf8_lossy(&prefix)
                    )));
                }
                if !removed_paths.contains(&prefix) {
                    let anc_fs = join_repo_path(work_tree, &prefix)?;
                    match fs::symlink_metadata(&anc_fs) {
                        Ok(meta) if !meta.is_dir() => {
                            return Err(Error::Refused(format!(
                                "{} already exists, no checkout",
                                String::from_utf8_lossy(&prefix)
                            )));
                        }
                        Ok(_) => {}
                        Err(e) if is_not_found_or_not_a_dir(&e) => {}
                        Err(e) => return Err(Error::Io(e)),
                    }
                }
                prefix.push(b'/');
            }
            prefix.extend_from_slice(part);
        }
    }
    Ok(())
}

/// Returns `true` if every file/subdirectory currently inside `dir_fs` will be removed/pruned
/// when `removed_paths` are deleted deepest-first.
fn dir_will_be_emptied_by_removal(
    dir_fs: &Path,
    dir_rel: &[u8],
    removed_paths: &BTreeSet<Vec<u8>>,
) -> Result<bool> {
    let entries = match fs::read_dir(dir_fs) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(true),
        Err(e) => return Err(Error::Io(e)),
    };
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        if name == ".git" {
            return Ok(false);
        }
        let child_fs = entry.path();
        let name_bytes = path_to_bytes(Path::new(&name));
        let mut child_rel = Vec::with_capacity(dir_rel.len() + 1 + name_bytes.len());
        child_rel.extend_from_slice(dir_rel);
        child_rel.push(b'/');
        child_rel.extend_from_slice(&name_bytes);
        let meta = fs::symlink_metadata(&child_fs)?;
        if meta.is_dir() {
            let mut child_prefix = Vec::with_capacity(child_rel.len() + 1);
            child_prefix.extend_from_slice(&child_rel);
            child_prefix.push(b'/');
            if !removed_paths.iter().any(|p| p.starts_with(&child_prefix))
                || !dir_will_be_emptied_by_removal(&child_fs, &child_rel, removed_paths)?
            {
                return Ok(false);
            }
        } else if !removed_paths.contains(&child_rel) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn apply_partial_worktree_reset(
    work_tree: &Path,
    odb: &Odb,
    paths: &BTreeSet<Vec<u8>>,
    target_leaves: &BTreeMap<Vec<u8>, StashLeaf>,
) -> Result<()> {
    // Step 1: Remove paths absent from `target_leaves` deepest-first.
    let to_remove: Vec<Vec<u8>> = paths
        .iter()
        .filter(|p| !target_leaves.contains_key(*p))
        .cloned()
        .collect();
    if !to_remove.is_empty() {
        remove_worktree_paths_deepest_first(work_tree, &to_remove)?;
    }

    // Step 2: Materialize paths present in `target_leaves`.
    for p in paths {
        if let Some(&leaf) = target_leaves.get(p) {
            let fs_path = join_repo_path(work_tree, p)?;
            materialize_leaf(odb, &fs_path, leaf)?;
        }
    }

    Ok(())
}

fn remove_worktree_paths_deepest_first(work_tree: &Path, paths: &[Vec<u8>]) -> Result<()> {
    let mut sorted = paths.to_vec();
    sorted.sort_by(|a, b| {
        let da = a.iter().filter(|&&c| c == b'/').count();
        let db = b.iter().filter(|&&c| c == b'/').count();
        db.cmp(&da).then_with(|| a.cmp(b))
    });

    for rel in &sorted {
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
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(Error::Io(e)),
        }
    }
    Ok(())
}

fn materialize_leaf(odb: &Odb, fs_path: &Path, leaf: StashLeaf) -> Result<()> {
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
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    fs::create_dir_all(fs_path)?;
                }
                Err(e) => return Err(Error::Io(e)),
            }
            Ok(())
        }
        FileMode::Symlink => {
            remove_existing_target(fs_path)?;
            let target_bytes = read_blob_bytes(odb, &leaf.oid)?;
            create_symlink(&target_bytes, fs_path)?;
            Ok(())
        }
        FileMode::Regular | FileMode::Executable => {
            remove_existing_target(fs_path)?;
            let data = read_blob_bytes(odb, &leaf.oid)?;
            fs::write(fs_path, &data)?;
            set_file_mode(fs_path, leaf.mode == FileMode::Executable)?;
            Ok(())
        }
        FileMode::Tree => Err(Error::Other(
            "unexpected tree entry during stash worktree materialization".to_string(),
        )),
    }
}

fn read_blob_bytes(odb: &Odb, oid: &ObjectId) -> Result<Vec<u8>> {
    let obj = odb
        .read(oid)?
        .ok_or_else(|| Error::Other(format!("missing blob object {}", oid.to_hex())))?;
    if obj.kind() != ObjectKind::Blob {
        return Err(Error::Other(format!(
            "expected blob {}, found {}",
            oid.to_hex(),
            obj.kind().as_str()
        )));
    }
    Ok(obj.data().to_vec())
}

fn remove_existing_target(fs_path: &Path) -> Result<()> {
    match fs::symlink_metadata(fs_path) {
        Ok(meta) => {
            if meta.is_dir() {
                fs::remove_dir(fs_path)?;
            } else {
                fs::remove_file(fs_path)?;
            }
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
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

fn compute_stage0_stat(
    work_tree: &Path,
    path: &[u8],
    index_leaf: StashLeaf,
    c_leaves: &BTreeMap<Vec<u8>, StashLeaf>,
    c_stats: &BTreeMap<Vec<u8>, StatData>,
    written_leaves: &BTreeMap<Vec<u8>, StashLeaf>,
) -> StatData {
    if let Some(&written) = written_leaves.get(path) {
        if written == index_leaf {
            return stat_for_path(work_tree, path).unwrap_or_default();
        }
        return StatData::default();
    }
    if c_leaves.get(path) == Some(&index_leaf) {
        return c_stats.get(path).copied().unwrap_or_default();
    }
    StatData::default()
}

fn stat_for_path(work_tree: &Path, rel: &[u8]) -> Option<StatData> {
    let fs_path = join_repo_path(work_tree, rel).ok()?;
    let meta = fs::symlink_metadata(&fs_path).ok()?;
    Some(StatData::from_metadata(&meta))
}

fn format_reflog_line(
    out: &mut String,
    old_oid: &ObjectId,
    new_oid: &ObjectId,
    entry: &ReflogEntry,
) {
    let clean_msg = entry.message().replace('\r', " ").replace('\n', " ");
    let clean_msg = clean_msg.trim_end();
    if clean_msg.is_empty() {
        out.push_str(&format!(
            "{} {} {}\n",
            old_oid.to_hex(),
            new_oid.to_hex(),
            entry.who().format()
        ));
    } else {
        out.push_str(&format!(
            "{} {} {}\t{}\n",
            old_oid.to_hex(),
            new_oid.to_hex(),
            entry.who().format(),
            clean_msg
        ));
    }
}

fn extract_branch_from_stash_message(msg: &str) -> Option<String> {
    let rest = msg
        .strip_prefix("WIP on ")
        .or_else(|| msg.strip_prefix("On "))?;
    let (branch, _) = rest.split_once(": ")?;
    if branch.is_empty() || branch == "(no branch)" {
        None
    } else {
        Some(branch.to_string())
    }
}

fn resolve_committer_signature(cfg: Option<&Config>) -> Signature {
    let name = env_non_empty("GIT_COMMITTER_NAME")
        .or_else(|| cfg.and_then(|c| c.get("committer.name")))
        .or_else(|| cfg.and_then(|c| c.get("user.name")))
        .or_else(|| env_non_empty("USER"))
        .unwrap_or_else(|| "unknown".to_string());
    let email = env_non_empty("GIT_COMMITTER_EMAIL")
        .or_else(|| cfg.and_then(|c| c.get("committer.email")))
        .or_else(|| cfg.and_then(|c| c.get("user.email")))
        .or_else(|| env_non_empty("EMAIL"))
        .unwrap_or_else(|| "unknown@localhost".to_string());
    let ts = env_non_empty("GIT_COMMITTER_DATE")
        .and_then(|raw| parse_git_env_timestamp(&raw))
        .unwrap_or_else(now_timestamp);
    Signature::new(name, email, ts)
}

fn resolve_author_signature(cfg: Option<&Config>, committer: &Signature) -> Signature {
    let name = env_non_empty("GIT_AUTHOR_NAME")
        .or_else(|| cfg.and_then(|c| c.get("author.name")))
        .or_else(|| cfg.and_then(|c| c.get("user.name")))
        .or_else(|| env_non_empty("USER"))
        .unwrap_or_else(|| committer.name().to_string());
    let email = env_non_empty("GIT_AUTHOR_EMAIL")
        .or_else(|| cfg.and_then(|c| c.get("author.email")))
        .or_else(|| cfg.and_then(|c| c.get("user.email")))
        .or_else(|| env_non_empty("EMAIL"))
        .unwrap_or_else(|| committer.email().to_string());
    let ts = env_non_empty("GIT_AUTHOR_DATE")
        .and_then(|raw| parse_git_env_timestamp(&raw))
        .unwrap_or_else(|| {
            if env_non_empty("GIT_COMMITTER_DATE").is_some() {
                now_timestamp()
            } else {
                *committer.when()
            }
        });
    Signature::new(name, email, ts)
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.is_empty())
}

fn parse_git_env_timestamp(raw: &str) -> Option<Timestamp> {
    let trimmed = raw.trim();
    let normalized = trimmed.strip_prefix('@').unwrap_or(trimmed);
    Timestamp::parse(normalized).ok()
}

fn now_timestamp() -> Timestamp {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    Timestamp::new(secs, 0)
}

fn join_repo_path(work_tree: &Path, rel: &[u8]) -> Result<PathBuf> {
    let rel_path = bytes_to_path(rel);
    if rel_path.is_absolute() {
        return Err(Error::Refused(format!(
            "refusing to access absolute path '{}'",
            String::from_utf8_lossy(rel)
        )));
    }
    for comp in rel_path.components() {
        match comp {
            Component::Normal(name) => {
                if name == ".git" {
                    return Err(Error::Refused(format!(
                        "refusing to access path inside '.git': '{}'",
                        String::from_utf8_lossy(rel)
                    )));
                }
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(Error::Refused(format!(
                    "refusing to access invalid path '{}'",
                    String::from_utf8_lossy(rel)
                )));
            }
            Component::CurDir => {}
        }
    }
    Ok(work_tree.join(rel_path))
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
    path.to_string_lossy().as_bytes().to_vec()
}

#[cfg(unix)]
fn create_symlink(target_bytes: &[u8], link_path: &Path) -> Result<()> {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    std::os::unix::fs::symlink(OsStr::from_bytes(target_bytes), link_path)?;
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

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_index_worktree::{add_paths, remove_paths, AddOptions, RemoveOptions};
    use rgit_refs_config::PathspecOptions;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestRepo {
        root: PathBuf,
        repo: RepoPaths,
        odb: Odb,
        refs: RefStore,
        index: Index,
    }

    impl TestRepo {
        fn new(name: &str) -> Self {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "rgit_stash_test_{}_{}_{}",
                name,
                std::process::id(),
                n
            ));
            let _ = fs::remove_dir_all(&root);
            let git_dir = root.join(".git");
            fs::create_dir_all(git_dir.join("objects/pack")).unwrap();
            fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
            fs::create_dir_all(git_dir.join("refs/tags")).unwrap();
            fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();
            fs::write(
                git_dir.join("config"),
                b"[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n[user]\n\tname = Alice\n\temail = alice@example.com\n",
            )
            .unwrap();

            let repo = RepoPaths::from_git_dir(git_dir, Some(root.clone())).unwrap();
            let odb = Odb::open_repo(&repo).unwrap();
            let refs = RefStore::open(&repo).unwrap();
            let index = Index::new();
            TestRepo {
                root,
                repo,
                odb,
                refs,
                index,
            }
        }

        fn sig(&self) -> Signature {
            Signature::new(
                "Alice".to_string(),
                "alice@example.com".to_string(),
                Timestamp::new(1_700_000_000, 0),
            )
        }

        fn write_file(&self, rel: &str, content: &str) {
            let p = self.root.join(rel);
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(p, content.as_bytes()).unwrap();
        }

        fn read_file(&self, rel: &str) -> String {
            fs::read_to_string(self.root.join(rel)).unwrap()
        }

        fn exists(&self, rel: &str) -> bool {
            self.root.join(rel).exists()
        }

        fn stage(&mut self, paths: &[&str]) {
            let cfg = Config::load(self.repo.git_dir()).unwrap_or_default();
            let ignore = IgnoreStack::load_repo_defaults(&self.repo, &cfg).unwrap();
            let bufs: Vec<PathBuf> = paths.iter().map(PathBuf::from).collect();
            add_paths(
                &self.repo,
                &self.odb,
                &mut self.index,
                &ignore,
                &bufs,
                &AddOptions::default(),
            )
            .unwrap();
        }

        fn commit(&mut self, msg: &str) -> ObjectId {
            let tree = self.index.write_tree(&self.odb).unwrap();
            let head = self.refs.read_head().unwrap();
            let parents = head.id().into_iter().collect();
            let sig = self.sig();
            let c = Commit::new(
                tree,
                parents,
                sig.clone(),
                sig,
                Vec::new(),
                format!("{}\n", msg),
            );
            let oid = self.odb.write(ObjectKind::Commit, &c.serialize()).unwrap();
            let head_ref = RefName::new("HEAD").unwrap();
            self.refs.update(&head_ref, &oid, None, Some(msg)).unwrap();
            oid
        }

        fn blob_in_index(&self, rel: &str) -> Option<String> {
            let e = self.index.get(rel.as_bytes(), 0)?;
            let obj = self.odb.read(e.id()).unwrap()?;
            Some(String::from_utf8_lossy(obj.data()).into_owned())
        }

        fn status_xy(&mut self, rel: &str) -> Option<(char, char)> {
            let cfg = Config::load(self.repo.git_dir()).unwrap_or_default();
            let ignore = IgnoreStack::load_repo_defaults(&self.repo, &cfg).unwrap();
            let rep = status(
                &self.repo,
                &self.odb,
                &self.refs,
                &mut self.index,
                &ignore,
                &StatusOptions {
                    untracked: Some(1),
                    show_ignored: true,
                    ..StatusOptions::default()
                },
            )
            .unwrap();
            rep.entries
                .into_iter()
                .find(|e| e.path == rel.as_bytes())
                .map(|e| e.xy())
        }
    }

    impl Drop for TestRepo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn stash_push_tracked_staged_and_unstaged_plus_clean_noop() {
        let mut r = TestRepo::new("tracked_noop");
        r.write_file("a.txt", "base-a\n");
        r.write_file("b.txt", "base-b\n");
        r.stage(&["a.txt", "b.txt"]);
        let head = r.commit("Initial commit");

        // Clean repo -> no-op returns Ok(None) and creates no refs/stash.
        let none = stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, None, false, None).unwrap();
        assert_eq!(none, None);
        assert!(stash_list(&r.repo, &r.refs).unwrap().is_empty());

        // Create both staged and unstaged changes.
        r.write_file("a.txt", "staged-a\n");
        r.stage(&["a.txt"]);
        r.write_file("a.txt", "worktree-a\n");
        r.write_file("b.txt", "worktree-b\n");

        let sig = r.sig();
        let stash_oid = stash_push_with_options(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &StashPushOptions {
                signature: Some(sig),
                ..StashPushOptions::default()
            },
        )
        .unwrap()
        .expect("should create stash");

        // Verify 2-parent commit graph [HEAD, index_commit].
        let (_, w_commit) = peel_to_commit(&r.odb, &stash_oid).unwrap();
        assert_eq!(w_commit.parents().len(), 2);
        assert_eq!(w_commit.parents()[0], head);
        let (_, i_commit) = peel_to_commit(&r.odb, &w_commit.parents()[1]).unwrap();
        assert_eq!(i_commit.parents(), &[head]);
        assert!(w_commit.message().starts_with("WIP on main: "));
        assert!(i_commit.message().starts_with("index on main: "));

        // Verify trees: stash^2 has staged-a & base-b; stash has worktree-a & worktree-b.
        let i_leaves = flatten_tree(&r.odb, i_commit.tree()).unwrap();
        let w_leaves = flatten_tree(&r.odb, w_commit.tree()).unwrap();
        assert_eq!(
            read_blob_bytes(&r.odb, &i_leaves[b"a.txt".as_slice()].oid).unwrap(),
            b"staged-a\n"
        );
        assert_eq!(
            read_blob_bytes(&r.odb, &w_leaves[b"a.txt".as_slice()].oid).unwrap(),
            b"worktree-a\n"
        );
        assert_eq!(
            read_blob_bytes(&r.odb, &w_leaves[b"b.txt".as_slice()].oid).unwrap(),
            b"worktree-b\n"
        );

        // Worktree & index reset cleanly to HEAD.
        assert_eq!(r.read_file("a.txt"), "base-a\n");
        assert_eq!(r.read_file("b.txt"), "base-b\n");
        assert_eq!(r.blob_in_index("a.txt").as_deref(), Some("base-a\n"));

        // Reflog & stash_list populated.
        let list = stash_list(&r.repo, &r.refs).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].index, 0);
        assert_eq!(list[0].id, stash_oid);
        assert_eq!(list[0].branch.as_deref(), Some("main"));
        assert!(list[0].message.starts_with("WIP on main: "));
    }

    #[test]
    fn stash_push_custom_message_and_detached_head() {
        let mut r = TestRepo::new("msg_detached");
        r.write_file("a.txt", "base\n");
        r.stage(&["a.txt"]);
        let head = r.commit("init");

        r.write_file("a.txt", "edit1\n");
        let s1 = stash_push(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            Some("feature work"),
            false,
            None,
        )
        .unwrap()
        .unwrap();

        // Detach HEAD and create a second stash.
        let head_ref = RefName::new("HEAD").unwrap();
        r.refs.update_no_deref(&head_ref, &head, None, None).unwrap();
        r.write_file("a.txt", "edit2\n");
        let s2 = stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, None, false, None)
            .unwrap()
            .unwrap();

        let list = stash_list(&r.repo, &r.refs).unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].index, 0);
        assert_eq!(list[0].id, s2);
        assert_eq!(list[0].branch, None);
        assert!(list[0].message.starts_with("WIP on (no branch): "));
        assert_eq!(list[1].index, 1);
        assert_eq!(list[1].id, s1);
        assert_eq!(list[1].branch.as_deref(), Some("main"));
        assert_eq!(list[1].message, "On main: feature work");
    }

    #[test]
    fn stash_push_include_untracked_and_all_and_collision_refusal() {
        let mut r = TestRepo::new("untracked_all");
        r.write_file(".gitignore", "*.ignored\n");
        r.write_file("a.txt", "base\n");
        r.stage(&[".gitignore", "a.txt"]);
        let head = r.commit("init");

        // Untracked + ignored files; `-u` stashes only untracked, keeps ignored.
        r.write_file("sub/deep/u.txt", "untracked-content\n");
        r.write_file("skip.ignored", "ignored-content\n");

        let s_u = stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, Some("with u"), true, None)
            .unwrap()
            .unwrap();

        let (_, w_commit) = peel_to_commit(&r.odb, &s_u).unwrap();
        assert_eq!(w_commit.parents().len(), 3);
        assert_eq!(w_commit.parents()[0], head);
        let (_, u_commit) = peel_to_commit(&r.odb, &w_commit.parents()[2]).unwrap();
        assert!(u_commit.parents().is_empty());
        let u_leaves = flatten_tree(&r.odb, u_commit.tree()).unwrap();
        assert!(u_leaves.contains_key(b"sub/deep/u.txt".as_slice()));
        assert!(!u_leaves.contains_key(b"skip.ignored".as_slice()));

        // Untracked file & empty parent dirs removed; ignored file untouched.
        assert!(!r.exists("sub/deep/u.txt"));
        assert!(!r.exists("sub"));
        assert!(r.exists("skip.ignored"));

        // Now test `-a` (`include_all`) stashes the ignored file too.
        let sig = r.sig();
        let s_a = stash_push_with_options(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &StashPushOptions {
                message: Some("with all".to_string()),
                include_all: true,
                signature: Some(sig),
                ..StashPushOptions::default()
            },
        )
        .unwrap()
        .unwrap();
        assert!(!r.exists("skip.ignored"));
        let (_, w_a) = peel_to_commit(&r.odb, &s_a).unwrap();
        assert_eq!(w_a.parents().len(), 3);

        // Pop `-a` stash -> ignored file restored!
        stash_pop(&r.repo, &r.odb, &r.refs, &mut r.index, Some(0), false).unwrap();
        assert_eq!(r.read_file("skip.ignored"), "ignored-content\n");

        // Now create a colliding file for `s_u` (`sub/deep/u.txt`) and verify refusal is atomic.
        r.write_file("sub/deep/u.txt", "local-collision\n");
        let err = stash_apply(&r.repo, &r.odb, &r.refs, &mut r.index, Some(0), false).unwrap_err();
        assert!(err.to_string().contains("already exists"));
        assert_eq!(r.read_file("sub/deep/u.txt"), "local-collision\n");

        // Remove collision and apply cleanly.
        fs::remove_file(r.root.join("sub/deep/u.txt")).unwrap();
        stash_pop(&r.repo, &r.odb, &r.refs, &mut r.index, Some(0), false).unwrap();
        assert_eq!(r.read_file("sub/deep/u.txt"), "untracked-content\n");
        assert!(stash_list(&r.repo, &r.refs).unwrap().is_empty());
    }

    #[test]
    fn stash_push_keep_index_staged_and_pathspec() {
        let mut r = TestRepo::new("modes");
        r.write_file("a.txt", "1\n2\n3\n4\n5\n6\n7\n8\n");
        r.write_file("b.txt", "b0\n");
        r.stage(&["a.txt", "b.txt"]);
        r.commit("init");

        // 1. `--keep-index`: keeps staged edit in index & worktree, stashes & resets unstaged edits.
        r.write_file("a.txt", "staged-a\n");
        r.stage(&["a.txt"]);
        r.write_file("a.txt", "wt-a\n");
        r.write_file("b.txt", "wt-b\n");
        let sig = r.sig();
        stash_push_with_options(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &StashPushOptions {
                keep_index: true,
                signature: Some(sig),
                ..StashPushOptions::default()
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(r.read_file("a.txt"), "staged-a\n");
        assert_eq!(r.blob_in_index("a.txt").as_deref(), Some("staged-a\n"));
        assert_eq!(r.read_file("b.txt"), "b0\n");
        assert_eq!(r.status_xy("a.txt"), Some(('M', ' ')));
        assert_eq!(r.status_xy("b.txt"), None);

        // 2. `--staged`: stashes only staged changes, keeping non-overlapping unstaged edits intact.
        reset_with_reflog_label(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &ResetOptions {
                kind: ResetKind::Hard,
                ..ResetOptions::default()
            },
            None,
        )
        .unwrap();
        r.write_file("a.txt", "1-staged\n2\n3\n4\n5\n6\n7\n8\n");
        r.stage(&["a.txt"]);
        r.write_file("a.txt", "1-staged\n2\n3\n4\n5\n6\n7\n8-wt\n");
        r.write_file("b.txt", "b-unstaged\n");
        let sig = r.sig();
        stash_push_with_options(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &StashPushOptions {
                staged_only: true,
                message: Some("staged only".to_string()),
                signature: Some(sig),
                ..StashPushOptions::default()
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(r.read_file("a.txt"), "1\n2\n3\n4\n5\n6\n7\n8-wt\n");
        assert_eq!(r.read_file("b.txt"), "b-unstaged\n");
        assert_eq!(r.status_xy("a.txt"), Some((' ', 'M')));
        assert_eq!(r.status_xy("b.txt"), Some((' ', 'M')));

        // 3. Pathspec partial stash: only resets matched paths, leaves unmatched paths dirty.
        reset_with_reflog_label(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &ResetOptions {
                kind: ResetKind::Hard,
                ..ResetOptions::default()
            },
            None,
        )
        .unwrap();
        r.write_file("a.txt", "a-partial\n");
        r.write_file("b.txt", "b-untouched\n");
        let ps = Pathspec::parse(
            &["a.txt".to_string()],
            &PathspecOptions::default(),
            Path::new(""),
        )
        .unwrap();
        stash_push(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            Some("partial a"),
            false,
            Some(&ps),
        )
        .unwrap()
        .unwrap();
        assert_eq!(r.read_file("a.txt"), "1\n2\n3\n4\n5\n6\n7\n8\n");
        assert_eq!(r.read_file("b.txt"), "b-untouched\n");
        assert_eq!(r.status_xy("a.txt"), None);
        assert_eq!(r.status_xy("b.txt"), Some((' ', 'M')));
    }

    #[test]
    fn stash_apply_index_and_pop_conflict_preservation() {
        let mut r = TestRepo::new("apply_pop");
        r.write_file("a.txt", "line1\nline2\nline3\n");
        r.write_file("b.txt", "b-base\n");
        r.stage(&["a.txt", "b.txt"]);
        r.commit("init");

        // Stage change on a.txt, edit a.txt further in worktree, stage `rm b.txt`, add `new.txt`.
        r.write_file("a.txt", "line1-staged\nline2\nline3\n");
        r.stage(&["a.txt"]);
        r.write_file("a.txt", "line1-staged\nline2\nline3-wt\n");
        remove_paths(
            &r.repo,
            &mut r.index,
            &[PathBuf::from("b.txt")],
            &RemoveOptions::default(),
        )
        .unwrap();
        r.write_file("new.txt", "brand-new\n");
        r.stage(&["new.txt"]);

        stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, Some("complex"), false, None)
            .unwrap()
            .unwrap();

        // Apply WITH `--index`: exact index & worktree state restored!
        stash_apply(&r.repo, &r.odb, &r.refs, &mut r.index, Some(0), true).unwrap();
        assert_eq!(r.blob_in_index("a.txt").as_deref(), Some("line1-staged\nline2\nline3\n"));
        assert_eq!(r.read_file("a.txt"), "line1-staged\nline2\nline3-wt\n");
        assert_eq!(r.status_xy("a.txt"), Some(('M', 'M')));
        assert_eq!(r.status_xy("b.txt"), Some(('D', ' ')));
        assert_eq!(r.status_xy("new.txt"), Some(('A', ' ')));

        // Reset and create a conflicting commit on `a.txt`, then test `stash_pop` preserves stash!
        reset_with_reflog_label(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &ResetOptions {
                kind: ResetKind::Hard,
                ..ResetOptions::default()
            },
            None,
        )
        .unwrap();
        r.write_file("a.txt", "line1-upstream\nline2\nline3\n");
        r.stage(&["a.txt"]);
        r.commit("upstream conflict");

        let err = stash_pop(&r.repo, &r.odb, &r.refs, &mut r.index, Some(0), false).unwrap_err();
        assert!(err.is_conflicts(), "expected conflict error, got {:?}", err);
        assert!(r.index.has_conflicts());
        assert!(r.index.get(b"a.txt", 1).is_some());
        assert!(r.index.get(b"a.txt", 2).is_some());
        assert!(r.index.get(b"a.txt", 3).is_some());
        let conflicted = r.read_file("a.txt");
        assert!(conflicted.contains("<<<<<<< Updated upstream"));
        assert!(conflicted.contains(">>>>>>> Stashed changes"));
        // Stash MUST still be present after conflicted pop!
        assert_eq!(stash_list(&r.repo, &r.refs).unwrap().len(), 1);
    }

    #[test]
    fn stash_drop_top_middle_last_and_clear() {
        let mut r = TestRepo::new("drop_clear");
        r.write_file("a.txt", "base\n");
        r.stage(&["a.txt"]);
        r.commit("init");

        // Push 3 stashes: s1 (oldest), s2 (middle), s3 (newest).
        r.write_file("a.txt", "v1\n");
        let s1 = stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, Some("s1"), false, None)
            .unwrap()
            .unwrap();
        r.write_file("a.txt", "v2\n");
        let _s2 = stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, Some("s2"), false, None)
            .unwrap()
            .unwrap();
        r.write_file("a.txt", "v3\n");
        let s3 = stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, Some("s3"), false, None)
            .unwrap()
            .unwrap();

        // Drop middle (`stash@{1}` == s2) -> chain must re-link s1 -> s3!
        stash_drop(&r.repo, &r.refs, Some(1)).unwrap();
        let list = stash_list(&r.repo, &r.refs).unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].id, s3);
        assert_eq!(list[1].id, s1);
        let log = r.refs.reflog(REFS_STASH).unwrap();
        assert_eq!(log.len(), 2);
        assert_eq!(*log[0].old(), ObjectId::null());
        assert_eq!(*log[0].new_id(), s1);
        assert_eq!(*log[1].old(), s1);
        assert_eq!(*log[1].new_id(), s3);
        assert_eq!(r.refs.resolve(REFS_STASH).unwrap(), Some(s3));

        // Drop top (`stash@{0}` == s3) -> `refs/stash` moves to s1!
        stash_drop(&r.repo, &r.refs, Some(0)).unwrap();
        let log = r.refs.reflog(REFS_STASH).unwrap();
        assert_eq!(log.len(), 1);
        assert_eq!(*log[0].old(), ObjectId::null());
        assert_eq!(*log[0].new_id(), s1);
        assert_eq!(r.refs.resolve(REFS_STASH).unwrap(), Some(s1));

        // Drop last (`stash@{0}` == s1) -> `refs/stash` and `logs/refs/stash` both deleted!
        stash_drop(&r.repo, &r.refs, None).unwrap();
        assert_eq!(r.refs.resolve(REFS_STASH).unwrap(), None);
        assert!(!r.refs.reflog_exists(REFS_STASH));
        assert!(stash_list(&r.repo, &r.refs).unwrap().is_empty());

        // Drop on empty stack errors cleanly.
        assert!(stash_drop(&r.repo, &r.refs, None).is_err());

        // Push 2 stashes and test `stash_clear`.
        r.write_file("a.txt", "c1\n");
        stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, Some("c1"), false, None).unwrap();
        r.write_file("a.txt", "c2\n");
        stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, Some("c2"), false, None).unwrap();
        assert_eq!(stash_list(&r.repo, &r.refs).unwrap().len(), 2);
        stash_clear(&r.repo, &r.refs).unwrap();
        assert!(stash_list(&r.repo, &r.refs).unwrap().is_empty());
        assert_eq!(r.refs.resolve(REFS_STASH).unwrap(), None);
        assert!(!r.refs.reflog_exists(REFS_STASH));
    }

    #[test]
    fn stash_branch_creates_branch_at_base_restores_index_and_drops() {
        let mut r = TestRepo::new("branch");
        r.write_file("a.txt", "base-a\n");
        r.write_file("b.txt", "base-b\n");
        r.stage(&["a.txt", "b.txt"]);
        let base_commit = r.commit("base");

        // Create stash with staged a.txt and unstaged b.txt.
        r.write_file("a.txt", "staged-a\n");
        r.stage(&["a.txt"]);
        r.write_file("b.txt", "wt-b\n");
        stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, Some("for branch"), false, None)
            .unwrap()
            .unwrap();

        // Advance `main` with a conflicting change on `a.txt`.
        r.write_file("a.txt", "main-diverged\n");
        r.stage(&["a.txt"]);
        r.commit("main diverged");

        // `stash_branch` creates `from-stash` at `base_commit`, restores staged+unstaged cleanly,
        // and drops the stash!
        let created_base = stash_branch(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            "from-stash",
            None,
        )
        .unwrap();
        assert_eq!(created_base, base_commit);
        assert_eq!(
            r.refs.read_head().unwrap(),
            Head::Attached {
                refname: "refs/heads/from-stash".to_string(),
                id: base_commit,
            }
        );
        assert_eq!(r.read_file("a.txt"), "staged-a\n");
        assert_eq!(r.blob_in_index("a.txt").as_deref(), Some("staged-a\n"));
        assert_eq!(r.read_file("b.txt"), "wt-b\n");
        assert_eq!(r.blob_in_index("b.txt").as_deref(), Some("base-b\n"));
        assert_eq!(r.status_xy("a.txt"), Some(('M', ' ')));
        assert_eq!(r.status_xy("b.txt"), Some((' ', 'M')));
        assert!(stash_list(&r.repo, &r.refs).unwrap().is_empty());
    }

    #[test]
    fn stash_edge_cases_unborn_dirty_guards_modes_and_branch_errors() {
        // 1. Unborn HEAD refuses stash_push.
        let mut unborn = TestRepo::new("unborn");
        unborn.write_file("a.txt", "hello\n");
        let err = stash_push(
            &unborn.repo,
            &unborn.odb,
            &unborn.refs,
            &mut unborn.index,
            None,
            false,
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("initial commit"));

        // 2. Mutual exclusion (`--staged` + `-u`) and conflicting `--staged` edit refusal.
        let mut r = TestRepo::new("edges");
        r.write_file("a.txt", "line1\nline2\n");
        r.write_file("c.txt", "c0\n");
        r.stage(&["a.txt", "c.txt"]);
        r.commit("init");

        let err = stash_push_with_options(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &StashPushOptions {
                staged_only: true,
                include_untracked: true,
                ..StashPushOptions::default()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("--staged"));

        // Overlapping staged + unstaged edit on same line -> `--staged` refuses atomically.
        r.write_file("a.txt", "line1-staged\nline2\n");
        r.stage(&["a.txt"]);
        r.write_file("a.txt", "line1-wt\nline2\n");
        let err = stash_push_with_options(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &StashPushOptions {
                staged_only: true,
                ..StashPushOptions::default()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("Cannot remove worktree changes"));
        assert!(stash_list(&r.repo, &r.refs).unwrap().is_empty());

        // 3. Disjoint dirty file preserved on apply; overlapping dirty file refused.
        reset_with_reflog_label(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &ResetOptions {
                kind: ResetKind::Hard,
                ..ResetOptions::default()
            },
            None,
        )
        .unwrap();
        r.write_file("a.txt", "line1-stashed\nline2\n");
        stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, Some("mod a"), false, None)
            .unwrap()
            .unwrap();

        // Overlapping dirty edit on a.txt -> refused before touching anything.
        r.write_file("a.txt", "line1-local\nline2\n");
        let err = stash_apply(&r.repo, &r.odb, &r.refs, &mut r.index, None, false).unwrap_err();
        assert!(err.to_string().contains("overwritten by merge"));
        assert_eq!(r.read_file("a.txt"), "line1-local\nline2\n");

        // Restore a.txt, dirty disjoint c.txt -> apply succeeds and preserves c.txt!
        r.write_file("a.txt", "line1\nline2\n");
        r.write_file("c.txt", "c-dirty\n");
        stash_apply(&r.repo, &r.odb, &r.refs, &mut r.index, None, false).unwrap();
        assert_eq!(r.read_file("a.txt"), "line1-stashed\nline2\n");
        assert_eq!(r.read_file("c.txt"), "c-dirty\n");
        assert_eq!(r.status_xy("a.txt"), Some((' ', 'M')));
        assert_eq!(r.status_xy("c.txt"), Some((' ', 'M')));

        // 4. `stash_branch` refuses existing branch name (`main`) without dropping stash.
        let err = stash_branch(&r.repo, &r.odb, &r.refs, &mut r.index, "main", None).unwrap_err();
        assert!(err.to_string().contains("already exists"));
        assert_eq!(stash_list(&r.repo, &r.refs).unwrap().len(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn stash_preserves_executable_mode_and_symlinks() {
        use std::os::unix::fs::PermissionsExt;

        let mut r = TestRepo::new("modes_symlink");
        r.write_file("run.sh", "#!/bin/sh\necho hi\n");
        r.stage(&["run.sh"]);
        r.commit("init");

        // Make tracked file executable + create untracked symlink.
        fs::set_permissions(r.root.join("run.sh"), fs::Permissions::from_mode(0o755)).unwrap();
        std::os::unix::fs::symlink("run.sh", r.root.join("link.sh")).unwrap();

        stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, Some("exec+link"), true, None)
            .unwrap()
            .unwrap();
        let meta_after_push = fs::symlink_metadata(r.root.join("run.sh")).unwrap();
        assert_eq!(meta_after_push.permissions().mode() & 0o111, 0);
        assert!(!r.root.join("link.sh").exists());

        stash_pop(&r.repo, &r.odb, &r.refs, &mut r.index, None, false).unwrap();
        let meta_after_pop = fs::symlink_metadata(r.root.join("run.sh")).unwrap();
        assert_ne!(meta_after_pop.permissions().mode() & 0o111, 0);
        let link_meta = fs::symlink_metadata(r.root.join("link.sh")).unwrap();
        assert!(link_meta.file_type().is_symlink());
        assert_eq!(
            fs::read_link(r.root.join("link.sh")).unwrap(),
            PathBuf::from("run.sh")
        );
    }

    #[test]
    fn stash_rm_then_recreate_file_and_symlink() {
        let mut r = TestRepo::new("rm_recreate");
        r.write_file("b.txt", "base-b\n");
        r.stage(&["b.txt"]);
        r.commit("init");

        // Stage deletion of b.txt and recreate with different regular content.
        remove_paths(
            &r.repo,
            &mut r.index,
            &[PathBuf::from("b.txt")],
            &RemoveOptions::default(),
        )
        .unwrap();
        r.write_file("b.txt", "recreated\n");

        stash_push(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            Some("rm then recreate"),
            false,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(r.read_file("b.txt"), "base-b\n");

        stash_pop(&r.repo, &r.odb, &r.refs, &mut r.index, None, false).unwrap();
        assert_eq!(r.read_file("b.txt"), "recreated\n");
        assert_eq!(r.status_xy("b.txt"), Some((' ', 'M')));

        // Also verify stage rm + recreate as symlink on Unix.
        #[cfg(unix)]
        {
            reset_with_reflog_label(
                &r.repo,
                &r.odb,
                &r.refs,
                &mut r.index,
                &ResetOptions {
                    kind: ResetKind::Hard,
                    ..ResetOptions::default()
                },
                None,
            )
            .unwrap();
            remove_paths(
                &r.repo,
                &mut r.index,
                &[PathBuf::from("b.txt")],
                &RemoveOptions::default(),
            )
            .unwrap();
            std::os::unix::fs::symlink("target-link", r.root.join("b.txt")).unwrap();
            stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, Some("rm to sym"), false, None)
                .unwrap()
                .unwrap();
            assert_eq!(r.read_file("b.txt"), "base-b\n");
            stash_pop(&r.repo, &r.odb, &r.refs, &mut r.index, None, false).unwrap();
            let meta = fs::symlink_metadata(r.root.join("b.txt")).unwrap();
            assert!(meta.file_type().is_symlink());
            assert_eq!(
                fs::read_link(r.root.join("b.txt")).unwrap(),
                PathBuf::from("target-link")
            );
        }
    }

    #[test]
    fn stash_apply_rename_dirty_target_ancestor_obstruction_and_tracked_df_conflict() {
        // 1. Rename target dirty refusal (C2).
        {
            let mut r = TestRepo::new("rename_dirty");
            r.write_file("a.txt", "1\n2\n3\n4\n5\n6\n7\n8\n");
            r.stage(&["a.txt"]);
            r.commit("init");

            r.write_file("a.txt", "1-stash\n2\n3\n4\n5\n6\n7\n8\n");
            stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, None, false, None)
                .unwrap()
                .unwrap();

            // Rename a.txt -> renamed.txt and commit.
            remove_paths(
                &r.repo,
                &mut r.index,
                &[PathBuf::from("a.txt")],
                &RemoveOptions::default(),
            )
            .unwrap();
            r.write_file("renamed.txt", "1\n2\n3\n4\n5\n6\n7\n8\n");
            r.stage(&["renamed.txt"]);
            r.commit("rename");

            // Local unstaged edit on renamed.txt MUST be refused without clobbering.
            r.write_file("renamed.txt", "1\n2\n3\n4\n5\n6\n7\n8-LOCAL-DIRTY\n");
            let err =
                stash_apply(&r.repo, &r.odb, &r.refs, &mut r.index, None, false).unwrap_err();
            assert!(err.to_string().contains("overwritten by merge"));
            assert_eq!(r.read_file("renamed.txt"), "1\n2\n3\n4\n5\n6\n7\n8-LOCAL-DIRTY\n");
        }

        // 2. Atomic refusal on ancestor file obstructing dir/file.txt (C3).
        {
            let mut r = TestRepo::new("ancestor_obstruct");
            r.write_file("a.txt", "base-a\n");
            r.stage(&["a.txt"]);
            r.commit("init");

            r.write_file("a.txt", "modified-a\n");
            r.write_file("dir/file.txt", "inside\n");
            r.stage(&["dir/file.txt"]);
            stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, None, false, None)
                .unwrap()
                .unwrap();

            r.write_file("dir", "obstructing-file\n");
            let err =
                stash_apply(&r.repo, &r.odb, &r.refs, &mut r.index, None, false).unwrap_err();
            assert!(err.to_string().contains("untracked working tree files"));
            // Atomic: a.txt MUST remain untouched!
            assert_eq!(r.read_file("a.txt"), "base-a\n");
        }

        // 3. Tracked D/F conflict produces displaced `b.txt~Stashed changes` with stages 1 & 3 (C4).
        {
            let mut r = TestRepo::new("tracked_df");
            r.write_file("a.txt", "base-a\n");
            r.write_file("b.txt", "base-b\n");
            r.stage(&["a.txt", "b.txt"]);
            r.commit("init");

            r.write_file("b.txt", "stashed-b\n");
            stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, None, false, None)
                .unwrap()
                .unwrap();

            remove_paths(
                &r.repo,
                &mut r.index,
                &[PathBuf::from("b.txt")],
                &RemoveOptions::default(),
            )
            .unwrap();
            r.write_file("b.txt/sub.txt", "dir-entry\n");
            r.stage(&["b.txt/sub.txt"]);
            r.commit("replace b.txt with dir");

            let err =
                stash_apply(&r.repo, &r.odb, &r.refs, &mut r.index, None, false).unwrap_err();
            assert!(err.is_conflicts(), "expected D/F conflict, got {:?}", err);
            assert!(r.index.get(b"b.txt~Stashed changes", 1).is_some());
            assert!(r.index.get(b"b.txt~Stashed changes", 2).is_none());
            assert!(r.index.get(b"b.txt~Stashed changes", 3).is_some());
            assert_eq!(r.read_file("b.txt~Stashed changes"), "stashed-b\n");
            assert_eq!(r.read_file("b.txt/sub.txt"), "dir-entry\n");
        }
    }

    #[test]
    fn stash_file_dir_transitions_with_include_untracked() {
        // 1. file -> dir with `-u` + `apply --index` (C5).
        {
            let mut r = TestRepo::new("file_to_dir_u");
            r.write_file("b.txt", "base-b\n");
            r.stage(&["b.txt"]);
            r.commit("init");

            remove_paths(
                &r.repo,
                &mut r.index,
                &[PathBuf::from("b.txt")],
                &RemoveOptions::default(),
            )
            .unwrap();
            r.write_file("b.txt/sub", "contents\n");

            stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, None, true, None)
                .unwrap()
                .unwrap();
            assert_eq!(r.read_file("b.txt"), "base-b\n");

            stash_apply(&r.repo, &r.odb, &r.refs, &mut r.index, None, true).unwrap();
            assert_eq!(r.read_file("b.txt/sub"), "contents\n");
        }

        // 2. dir -> file with `-u` + `apply --index` (C6), plus refusal if extra untracked exists.
        {
            let mut r = TestRepo::new("dir_to_file_u");
            r.write_file("filler/f1", "some words\n");
            r.stage(&["filler/f1"]);
            r.commit("init");

            remove_paths(
                &r.repo,
                &mut r.index,
                &[PathBuf::from("filler/f1")],
                &RemoveOptions::default(),
            )
            .unwrap();
            let _ = fs::remove_dir(r.root.join("filler"));
            r.write_file("filler", "contents\n");

            stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, None, true, None)
                .unwrap()
                .unwrap();
            assert_eq!(r.read_file("filler/f1"), "some words\n");

            // Extra untracked file inside `filler/` MUST cause atomic refusal.
            r.write_file("filler/extra", "keep-me\n");
            let err =
                stash_apply(&r.repo, &r.odb, &r.refs, &mut r.index, None, true).unwrap_err();
            assert!(err.to_string().contains("already exists"));
            assert_eq!(r.read_file("filler/f1"), "some words\n");
            assert_eq!(r.read_file("filler/extra"), "keep-me\n");

            // Remove extra untracked file -> apply succeeds cleanly!
            fs::remove_file(r.root.join("filler/extra")).unwrap();
            stash_apply(&r.repo, &r.odb, &r.refs, &mut r.index, None, true).unwrap();
            assert_eq!(r.read_file("filler"), "contents\n");
        }
    }

    #[test]
    fn stash_keep_index_rm_cached_intent_to_add_staged_rm_cached_and_ad() {
        // 1. `--keep-index` with `git rm --cached b.txt` removes `b.txt` from disk (C7).
        {
            let mut r = TestRepo::new("keep_index_rm_cached");
            r.write_file("a.txt", "a\n");
            r.write_file("b.txt", "b\n");
            r.stage(&["a.txt", "b.txt"]);
            r.commit("init");

            remove_paths(
                &r.repo,
                &mut r.index,
                &[PathBuf::from("b.txt")],
                &RemoveOptions {
                    cached: true,
                    ..RemoveOptions::default()
                },
            )
            .unwrap();
            r.write_file("a.txt", "wt-a\n");
            stash_push_with_options(
                &r.repo,
                &r.odb,
                &r.refs,
                &mut r.index,
                &StashPushOptions {
                    keep_index: true,
                    ..StashPushOptions::default()
                },
            )
            .unwrap()
            .unwrap();
            assert!(!r.exists("b.txt"));
            assert_eq!(r.status_xy("b.txt"), Some(('D', ' ')));
            assert_eq!(r.status_xy("a.txt"), None);
        }

        // 2. `--intent-to-add` entry refuses stash_push (C8).
        {
            let mut r = TestRepo::new("intent_to_add");
            r.write_file("a.txt", "a\n");
            r.stage(&["a.txt"]);
            r.commit("init");

            r.write_file("ita.txt", "new\n");
            let cfg = Config::load(r.repo.git_dir()).unwrap_or_default();
            let ignore = IgnoreStack::load_repo_defaults(&r.repo, &cfg).unwrap();
            add_paths(
                &r.repo,
                &r.odb,
                &mut r.index,
                &ignore,
                &[PathBuf::from("ita.txt")],
                &AddOptions {
                    intent_to_add: true,
                    ..AddOptions::default()
                },
            )
            .unwrap();

            let err = stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, None, false, None)
                .unwrap_err();
            assert!(err.to_string().contains("not uptodate"));
            assert!(stash_list(&r.repo, &r.refs).unwrap().is_empty());
        }

        // 3. `git rm --cached a.txt` + `--staged` refuses atomically (C9).
        {
            let mut r = TestRepo::new("staged_rm_cached");
            r.write_file("a.txt", "a\n");
            r.stage(&["a.txt"]);
            r.commit("init");

            remove_paths(
                &r.repo,
                &mut r.index,
                &[PathBuf::from("a.txt")],
                &RemoveOptions {
                    cached: true,
                    ..RemoveOptions::default()
                },
            )
            .unwrap();
            let err = stash_push_with_options(
                &r.repo,
                &r.odb,
                &r.refs,
                &mut r.index,
                &StashPushOptions {
                    staged_only: true,
                    ..StashPushOptions::default()
                },
            )
            .unwrap_err();
            assert!(err.to_string().contains("Cannot remove worktree changes"));
            assert!(stash_list(&r.repo, &r.refs).unwrap().is_empty());
        }

        // 4. `AD` (staged new file deleted in worktree) keeps file in `w_tree` (C10).
        {
            let mut r = TestRepo::new("ad_apply_index");
            r.write_file("a.txt", "a\n");
            r.stage(&["a.txt"]);
            r.commit("init");

            r.write_file("ad.txt", "added\n");
            r.stage(&["ad.txt"]);
            fs::remove_file(r.root.join("ad.txt")).unwrap();

            stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, None, false, None)
                .unwrap()
                .unwrap();
            stash_apply(&r.repo, &r.odb, &r.refs, &mut r.index, None, true).unwrap();
            assert_eq!(r.read_file("ad.txt"), "added\n");
            assert_eq!(r.status_xy("ad.txt"), Some(('A', ' ')));
        }
    }

    #[test]
    fn stash_racy_git_same_tick_same_size_edit_is_detected() {
        let mut r = TestRepo::new("racy_git");
        r.write_file("racy.txt", "aaaa\n");
        r.stage(&["racy.txt"]);
        r.commit("init");

        // Force the entry's mtime to match the index mtime (racy condition) with exact disk stat,
        // then overwrite the file with same length ("bbbb\n") while simulating an identical stat
        // (same size, same mtime >= index mtime).
        r.index
            .write_and_update_mtime(&r.repo.index_path(), &IndexWriteOptions::default())
            .unwrap();
        let disk_path = r.root.join("racy.txt");
        fs::write(&disk_path, b"bbbb\n").unwrap();
        let new_meta = fs::symlink_metadata(&disk_path).unwrap();
        let new_stat = StatData::from_metadata(&new_meta);
        // Set index mtime to the entry's mtime_secs (racy!) and store `new_stat` in the entry
        // while keeping the old blob OID for "aaaa\n".
        let entry = r.index.entries_mut().iter_mut().find(|e| e.path() == b"racy.txt").unwrap();
        entry.set_stat(new_stat);
        r.index.set_mtime(new_stat.mtime_secs(), new_stat.mtime_nsecs());

        // `stash_push` MUST NOT trust the racy stat fast path; it must detect "bbbb\n" != "aaaa\n".
        let oid = stash_push(&r.repo, &r.odb, &r.refs, &mut r.index, Some("racy"), false, None)
            .unwrap()
            .expect("racy same-tick same-size edit must be detected and stashed");
        let (_, w_commit) = peel_to_commit(&r.odb, &oid).unwrap();
        let w_leaves = flatten_tree(&r.odb, w_commit.tree()).unwrap();
        assert_eq!(
            read_blob_bytes(&r.odb, &w_leaves[b"racy.txt".as_slice()].oid).unwrap(),
            b"bbbb\n"
        );
    }
}
