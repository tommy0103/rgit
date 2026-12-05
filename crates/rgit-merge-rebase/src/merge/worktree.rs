//! Worktree materialization and `.git/MERGE_*` / `ORIG_HEAD` / `AUTO_MERGE` state helpers.
//!
//! Hidden invariants:
//! - Every `.git/MERGE_*`, `.git/ORIG_HEAD`, and `.git/AUTO_MERGE` file is written atomically
//!   via `LockFile` (`O_CREAT | O_EXCL` -> flush + fsync -> rename).
//! - `apply_merge_to_worktree` removes obsolete tracked paths deepest-first (pruning newly
//!   emptied parent directories up to `work_tree`) BEFORE writing new/updated files so
//!   directory/file transitions never collide with stale paths, while preserving untracked files
//!   and untouched locally modified worktree files (retaining stale index stats so `status` still
//!   reports them as modified).
//! - Newly materialized stage-0 index entries receive fresh `StatData` matching the worktree
//!   files so a subsequent `rgit status` performs zero redundant blob reads; unmerged stage 1/2/3
//!   entries retain zeroed `StatData`.
//! - `abort_merge` delegates to `crate::reset::reset_with_reflog_label` (`ResetKind::Merge`,
//!   `target: None`, `record_orig_head: false`) to match upstream `git merge --abort`
//!   (`git reset --merge HEAD`) semantics: refusing to clobber user edits to merge-touched files,
//!   preserving local edits on untouched files, cleaning up displaced `AUTO_MERGE` conflict files
//!   not tracked in `HEAD`, preserving `ORIG_HEAD`, and clearing `MERGE_*` / `AUTO_MERGE`.
//! - `clear_merge_state` removes `MERGE_HEAD`, `MERGE_MODE`, `MERGE_MSG`, `AUTO_MERGE`,
//!   `MERGE_RR`, and `SQUASH_MSG` while preserving `ORIG_HEAD` (matching Git 2.39.5).

use super::{flatten_tree, read_blob_bytes, MergeResult, TreeLeaf};
use crate::error::{Error, Result};
use crate::reset::{reset_with_reflog_label, ResetKind, ResetOptions};
use rgit_index_worktree::entry::canonical_mode_from_metadata;
use rgit_index_worktree::{Index, IndexEntry, IndexWriteOptions, StatData};
use rgit_object::{FileMode, ObjectId};
use rgit_odb_pack::Odb;
use rgit_refs_config::{LockFile, RefStore, RepoPaths};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

/// State files removed by [`clear_merge_state`] (note: `ORIG_HEAD` is intentionally preserved).
const MERGE_STATE_FILES: &[&str] = &[
    "MERGE_HEAD",
    "MERGE_MODE",
    "MERGE_MSG",
    "AUTO_MERGE",
    "MERGE_RR",
    "SQUASH_MSG",
];

/// Metadata persisted under `.git/MERGE_*`, `.git/ORIG_HEAD`, and `.git/AUTO_MERGE` when a merge
/// pauses (due to conflicts or `--no-commit`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergeState {
    /// Commit OIDs written to `.git/MERGE_HEAD` (one 40-hex OID per line).
    pub merge_heads: Vec<ObjectId>,
    /// Pre-merge `HEAD` commit OID written to `.git/ORIG_HEAD` (when `HEAD` is born).
    pub orig_head: Option<ObjectId>,
    /// Merge commit message written to `.git/MERGE_MSG` (without `# Conflicts:` footer).
    pub message: String,
    /// When `true`, `.git/MERGE_MODE` contains `no-ff`; otherwise `.git/MERGE_MODE` is empty.
    pub no_ff: bool,
    /// Optional `AUTO_MERGE` tree OID written to `.git/AUTO_MERGE`.
    pub auto_merge: Option<ObjectId>,
    /// Conflicted paths appended as `# Conflicts:\n#\t<path>\n` to `.git/MERGE_MSG`.
    pub conflict_paths: Vec<Vec<u8>>,
}

impl MergeState {
    /// Builds a [`MergeState`] from a two-parent merge's `orig_head`, `merge_head`, commit
    /// message, `--no-ff` flag, and [`MergeResult`].
    ///
    /// Automatically populates `auto_merge` from `result.tree` and `conflict_paths` from
    /// `result.index.unmerged_paths()` (falling back to `result.conflicts` if needed), sorted
    /// and deduplicated.
    pub fn from_merge_result(
        orig_head: Option<ObjectId>,
        merge_head: ObjectId,
        message: impl Into<String>,
        no_ff: bool,
        result: &MergeResult,
    ) -> Self {
        let mut conflict_paths = result.index.unmerged_paths();
        if conflict_paths.is_empty() && !result.conflicts.is_empty() {
            conflict_paths = result.conflicts.iter().map(|c| c.path.clone()).collect();
        }
        conflict_paths.sort();
        conflict_paths.dedup();

        MergeState {
            merge_heads: vec![merge_head],
            orig_head,
            message: message.into(),
            no_ff,
            auto_merge: result.tree,
            conflict_paths,
        }
    }
}

/// Returns `true` when `.git/MERGE_HEAD` exists (a merge is currently in progress).
pub fn is_merge_in_progress(repo: &RepoPaths) -> bool {
    repo.git_dir().join("MERGE_HEAD").is_file()
}

/// Materializes `result` onto the repository's working tree and atomically updates `.git/index`.
///
/// - Writes clean merged files, conflicted blobs with markers, displaced `<path>~<branch>`
///   entries, symlinks (`120000`), executable bits (`0o755` / `0o644`), and gitlink mount
///   directories (`160000`) from `result.tree`.
/// - Removes previously tracked paths absent from `result.tree` and prunes newly emptied parent
///   directories up to `work_tree`, preserving unrelated untracked files.
/// - Populates `StatData` on every stage-0 entry in `result.index` and writes `.git/index`
///   atomically via `Index::write_and_update_mtime`.
pub fn apply_merge_to_worktree(
    repo: &RepoPaths,
    odb: &Odb,
    result: &mut MergeResult,
) -> Result<()> {
    let work_tree = require_work_tree(repo)?;
    let tree_id = result
        .tree
        .ok_or_else(|| Error::Refused("cannot apply merge result without a tree".to_string()))?;

    let target_leaves = flatten_tree(odb, &tree_id)?;
    let index_path = repo.index_path();
    let old_index = if index_path.exists() {
        Index::read(&index_path)?
    } else {
        Index::new()
    };

    apply_leaves_and_index(
        work_tree,
        &index_path,
        odb,
        &old_index,
        &target_leaves,
        &mut result.index,
    )
}

/// Atomically writes `.git/MERGE_HEAD`, `.git/MERGE_MODE`, `.git/MERGE_MSG` (with sorted
/// `# Conflicts:` footer when conflicted), `.git/ORIG_HEAD` (if `orig_head` is `Some`), and
/// `.git/AUTO_MERGE` (if `auto_merge` is `Some`).
pub fn write_merge_state(repo: &RepoPaths, state: &MergeState) -> Result<()> {
    if state.merge_heads.is_empty() {
        return Err(Error::Refused(
            "cannot write merge state without at least one MERGE_HEAD".to_string(),
        ));
    }

    let git_dir = repo.git_dir();

    // 1. .git/MERGE_HEAD
    let mut heads_buf = String::with_capacity(state.merge_heads.len() * 41);
    for id in &state.merge_heads {
        heads_buf.push_str(&id.to_hex());
        heads_buf.push('\n');
    }
    write_atomic(&git_dir.join("MERGE_HEAD"), heads_buf.as_bytes())?;

    // 2. .git/MERGE_MODE (`no-ff` without trailing newline, or empty file; matches Git 2.39.5).
    let mode_bytes: &[u8] = if state.no_ff { b"no-ff" } else { b"" };
    write_atomic(&git_dir.join("MERGE_MODE"), mode_bytes)?;

    // 3. .git/MERGE_MSG (with `# Conflicts:` footer when conflicts exist).
    let msg_bytes = format_merge_msg(&state.message, &state.conflict_paths);
    write_atomic(&git_dir.join("MERGE_MSG"), msg_bytes.as_bytes())?;

    // 4. .git/ORIG_HEAD
    if let Some(orig) = &state.orig_head {
        let mut buf = orig.to_hex();
        buf.push('\n');
        write_atomic(&git_dir.join("ORIG_HEAD"), buf.as_bytes())?;
    }

    // 5. .git/AUTO_MERGE
    let auto_merge_path = git_dir.join("AUTO_MERGE");
    if let Some(tree_id) = &state.auto_merge {
        let mut buf = tree_id.to_hex();
        buf.push('\n');
        write_atomic(&auto_merge_path, buf.as_bytes())?;
    } else {
        remove_if_exists(&auto_merge_path)?;
    }

    Ok(())
}

/// Removes `.git/MERGE_HEAD`, `.git/MERGE_MODE`, `.git/MERGE_MSG`, `.git/AUTO_MERGE`,
/// `.git/MERGE_RR`, and `.git/SQUASH_MSG` if present, preserving `.git/ORIG_HEAD`.
pub fn clear_merge_state(repo: &RepoPaths) -> Result<()> {
    let git_dir = repo.git_dir();
    for name in MERGE_STATE_FILES {
        remove_if_exists(&git_dir.join(name))?;
    }
    Ok(())
}

/// Aborts an in-progress merge (`git merge --abort`), delegating to `ResetKind::Merge` against
/// `HEAD` (matching upstream `git reset --merge HEAD`) and removing `MERGE_*` / `AUTO_MERGE`
/// state files while preserving `ORIG_HEAD`.
///
/// - Refuses when `.git/MERGE_HEAD` is missing or when a merge-touched file has been modified in
///   the worktree after the merge paused.
/// - Preserves local edits on untouched tracked files and unrelated untracked files.
/// - Removes any displaced conflict files recorded in `.git/AUTO_MERGE` (e.g. `<path>~<branch>`)
///   that are not tracked in `HEAD` after the reset succeeds.
///
/// Returns the restored clean [`Index`], or [`Error::Refused`] when `.git/MERGE_HEAD` is missing
/// or the merge reset guard refuses.
pub fn abort_merge(repo: &RepoPaths, odb: &Odb) -> Result<Index> {
    if !is_merge_in_progress(repo) {
        return Err(Error::Refused(
            "There is no merge to abort (MERGE_HEAD missing).".to_string(),
        ));
    }
    let work_tree = require_work_tree(repo)?;

    // Read `.git/AUTO_MERGE` beforehand because `reset` clears `MERGE_*` / `AUTO_MERGE` on
    // success; we use this list afterward to clean up any displaced conflict files (such as
    // `<path>~<branch>`) not tracked in `HEAD`.
    let auto_merge_paths = read_auto_merge_paths(repo, odb);

    let refs = RefStore::open(repo)?;
    let index_path = repo.index_path();
    let mut index = if index_path.exists() {
        Index::read(&index_path)?
    } else {
        Index::new()
    };

    let options = ResetOptions {
        kind: ResetKind::Merge,
        target: None,
        pathspec: None,
        record_orig_head: false,
    };
    reset_with_reflog_label(repo, odb, &refs, &mut index, &options, Some("HEAD"))?;

    // Remove any displaced conflict files recorded in `AUTO_MERGE` that are not tracked in `HEAD`
    // (deepest first, pruning newly emptied parent directories up to `work_tree`).
    let mut displaced: Vec<Vec<u8>> = auto_merge_paths
        .into_iter()
        .filter(|p| index.get(p, 0).is_none())
        .collect();
    displaced.sort_by(|a, b| {
        let da = a.iter().filter(|&&c| c == b'/').count();
        let db = b.iter().filter(|&&c| c == b'/').count();
        db.cmp(&da).then_with(|| a.cmp(b))
    });
    for rel in &displaced {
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

    clear_merge_state(repo)?;
    Ok(index)
}

// ---------------------------------------------------------------------------
// Internal worktree & atomic file helpers
// ---------------------------------------------------------------------------

fn require_work_tree(repo: &RepoPaths) -> Result<&Path> {
    repo.work_tree()
        .ok_or_else(|| Error::Refused("this operation must be run in a work tree".to_string()))
}

fn write_atomic(path: &Path, data: &[u8]) -> Result<()> {
    let mut lock = LockFile::acquire(path)?;
    lock.write_all(data)?;
    lock.commit()?;
    Ok(())
}

fn remove_if_exists(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(Error::Io(e)),
    }
}

fn format_merge_msg(base_message: &str, conflict_paths: &[Vec<u8>]) -> String {
    let mut out = String::with_capacity(base_message.len() + conflict_paths.len() * 32 + 32);
    out.push_str(base_message);
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }

    if !conflict_paths.is_empty() {
        let mut sorted: Vec<&[u8]> = conflict_paths.iter().map(Vec::as_slice).collect();
        sorted.sort_unstable();
        sorted.dedup();

        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str("# Conflicts:\n");
        for p in sorted {
            out.push_str("#\t");
            out.push_str(&String::from_utf8_lossy(p));
            out.push('\n');
        }
    }

    out
}

fn read_auto_merge_paths(repo: &RepoPaths, odb: &Odb) -> Vec<Vec<u8>> {
    let path = repo.git_dir().join("AUTO_MERGE");
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(tree_id) = ObjectId::from_hex(text.trim()) else {
        return Vec::new();
    };
    match flatten_tree(odb, &tree_id) {
        Ok(leaves) => leaves.into_keys().collect(),
        Err(_) => Vec::new(),
    }
}

fn apply_leaves_and_index(
    work_tree: &Path,
    index_path: &Path,
    odb: &Odb,
    old_index: &Index,
    target_leaves: &BTreeMap<Vec<u8>, TreeLeaf>,
    next_index: &mut Index,
) -> Result<()> {
    // Index lookup of existing stage-0 entries for preserving untouched files (including local
    // edits or deletions) without overwriting the worktree.
    let mut old_stage0: BTreeMap<&[u8], &IndexEntry> = BTreeMap::new();
    let mut old_tracked_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    for entry in old_index.entries() {
        old_tracked_paths.insert(entry.path().to_vec());
        if entry.stage() == 0 {
            old_stage0.insert(entry.path(), entry);
        }
    }

    // Step 1: Remove previously tracked paths absent from `target_leaves`, deepest first so
    // child files are removed before parent directories are pruned (frees D/F transitions).
    let mut to_remove: Vec<Vec<u8>> = old_tracked_paths
        .into_iter()
        .filter(|p| !target_leaves.contains_key(p))
        .collect();
    to_remove.sort_by(|a, b| {
        let da = a.iter().filter(|&&c| c == b'/').count();
        let db = b.iter().filter(|&&c| c == b'/').count();
        db.cmp(&da).then_with(|| a.cmp(b))
    });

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

    // Step 2: Materialize every changed/new entry in `target_leaves` and collect `StatData` for
    // stage-0 paths. Untouched stage-0 paths are left alone on disk so locally modified or
    // deleted worktree files unrelated to the merge are preserved.
    let mut updated_stats: BTreeMap<Vec<u8>, StatData> = BTreeMap::new();

    for (rel, &leaf) in target_leaves {
        let fs_path = join_repo_path(work_tree, rel)?;
        let is_stage0_match = next_index
            .get(rel, 0)
            .is_some_and(|e| *e.id() == leaf.oid && e.mode() == leaf.mode.to_octal());

        if is_stage0_match {
            if let Some(&old_entry) = old_stage0.get(rel.as_slice()) {
                if *old_entry.id() == leaf.oid && old_entry.mode() == leaf.mode.to_octal() {
                    let old_stat = old_entry.stat();
                    let retained_stat = if old_stat.is_zero() {
                        StatData::default()
                    } else {
                        match fs::symlink_metadata(&fs_path) {
                            Ok(meta) => {
                                let cur_stat = StatData::from_metadata(&meta);
                                let mode_ok =
                                    canonical_mode_from_metadata(&meta) == Some(old_entry.mode())
                                        || (leaf.mode == FileMode::Gitlink && meta.is_dir());
                                if old_stat.matches(&cur_stat)
                                    && (!mode_ok || old_index.is_entry_racy(old_entry))
                                {
                                    StatData::default()
                                } else {
                                    *old_stat
                                }
                            }
                            Err(_) => *old_stat,
                        }
                    };
                    updated_stats.insert(rel.clone(), retained_stat);
                    continue;
                }
            }
        }

        materialize_leaf(odb, &fs_path, leaf)?;

        if is_stage0_match {
            if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                updated_stats.insert(rel.clone(), StatData::from_metadata(&meta));
            }
        }
    }

    // Step 3: Populate `StatData` on stage-0 entries and write `.git/index` atomically.
    for entry in next_index.entries_mut() {
        if entry.stage() == 0 {
            if let Some(stat) = updated_stats.get(entry.path()) {
                entry.set_stat(*stat);
            }
        }
    }

    next_index.write_and_update_mtime(index_path, &IndexWriteOptions::default())?;
    Ok(())
}

fn is_missing_error(e: &io::Error) -> bool {
    e.kind() == io::ErrorKind::NotFound || e.kind() == io::ErrorKind::NotADirectory
}

fn materialize_leaf(odb: &Odb, fs_path: &Path, leaf: TreeLeaf) -> Result<()> {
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
            "unexpected tree entry during worktree materialization".to_string(),
        )),
    }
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

fn join_repo_path(work_tree: &Path, rel: &[u8]) -> Result<PathBuf> {
    let rel_path = bytes_to_path(rel);
    if rel_path.is_absolute() {
        return Err(Error::Refused(format!(
            "refusing to materialize absolute path '{}'",
            String::from_utf8_lossy(rel)
        )));
    }
    for comp in rel_path.components() {
        match comp {
            Component::Normal(name) => {
                if name == ".git" {
                    return Err(Error::Refused(format!(
                        "refusing to materialize path inside '.git': '{}'",
                        String::from_utf8_lossy(rel)
                    )));
                }
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(Error::Refused(format!(
                    "refusing to materialize invalid path '{}'",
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
