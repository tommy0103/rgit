//! Path-level worktree operations: `add`, `rm`, `mv`, `clean`, `ls-files`, `update-index`,
//! `read-tree`.

use crate::entry::{canonical_mode_from_metadata, EntryFlags, IndexEntry, StatData};
use crate::error::{Error, Result};
use crate::index::{
    is_missing_io_error, join_repo_path, Index, ReadTreeOptions, RefreshOptions,
    WorktreeEntryChange,
};
use rgit_object::{hash_object, FileMode, ObjectId, ObjectKind, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{IgnoreStack, MatchResult, Pathspec, PathspecOptions, RefStore, RepoPaths};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Component, Path, PathBuf};

/// Empty blob SHA-1 (`e69de29bb2d1d6434b8b29ae775ad8c2e48c5391`), used for `git add -N`
/// (intent-to-add) entries.
fn empty_blob_id() -> ObjectId {
    hash_object(ObjectKind::Blob, b"")
}

/// Options for `git add`.
#[derive(Clone, Debug, Default)]
pub struct AddOptions {
    /// Stage additions/updates for all paths (`-A`).
    pub all: bool,
    /// Only update tracked paths (`-u`).
    pub update_only: bool,
    /// Record an intent-to-add entry (`-N`).
    pub intent_to_add: bool,
    /// Ignore removal of paths that vanished (`--ignore-removal`).
    pub ignore_removal: bool,
    /// Force ignored paths to be added (`-f`).
    pub force: bool,
    /// Record only path/mode, leaving content resolution to a later `add` (`--cacheinfo` style).
    pub no_content: bool,
    /// Refresh the stat cache instead of adding content (`--refresh`).
    pub refresh_only: bool,
    /// Pathspec selecting paths.
    pub pathspec: Option<Pathspec>,
}

/// Options for `git rm`.
#[derive(Clone, Debug, Default)]
pub struct RemoveOptions {
    /// Remove from the worktree as well (`-f` semantics inverted; when `true`, allows forced
    /// removal even when staged/worktree-dirty, matching `-f` when paired with `!cached`, OR
    /// see [`RemoveOptions::cached`] to keep worktree files).
    pub keep_worktree: bool,
    /// Recurse into directories (`-r`).
    pub recursive: bool,
    /// Ignore paths that are not in the index (`--ignore-unmatch`).
    pub ignore_unmatch: bool,
    /// Only remove from the index (`--cached`).
    pub cached: bool,
    /// Pathspec selecting paths.
    pub pathspec: Option<Pathspec>,
}

/// Options for `git mv`.
#[derive(Clone, Debug, Default)]
pub struct MoveOptions {
    /// Overwrite an existing destination (`-f`).
    pub force: bool,
    /// Skip errors (`-k`).
    pub skip_errors: bool,
}

/// Options for `git clean`.
#[derive(Clone, Debug, Default)]
pub struct CleanOptions {
    /// Remove directories (`-d`).
    pub directories: bool,
    /// Also remove ignored files (`-x`) / only ignored (`-X`).
    pub remove_ignored: bool,
    pub only_ignored: bool,
    /// Dry run (`-n`).
    pub dry_run: bool,
    /// Force (`-f`), required for actual removal.
    pub force: bool,
    /// Quiet (`-q`).
    pub quiet: bool,
    /// Pathspec selecting paths.
    pub pathspec: Option<Pathspec>,
}

/// Options for `git ls-files`.
#[derive(Clone, Debug, Default)]
pub struct LsFilesOptions {
    /// Show cached (index) entries.
    pub cached: bool,
    /// Show deleted entries.
    pub deleted: bool,
    /// Show modified entries.
    pub modified: bool,
    /// Show other (untracked) files.
    pub others: bool,
    /// Show ignored files (with `--others` or `--cached`).
    pub ignored: bool,
    /// Show entries with mode/oid/stage (`100644 <oid> <stage>\t<path>`).
    pub stage: bool,
    /// Show untracked directories as a single entry (`--directory`).
    pub directory: bool,
    /// Do not show empty untracked directories (`--no-empty-directory`).
    pub no_empty_directory: bool,
    /// Show full paths from the repository root (`--full-name`).
    pub full_name: bool,
    /// Error on pathspec entries that match nothing (`--error-unmatch`).
    pub error_unmatch: bool,
    /// Restrict to a pathspec.
    pub pathspec: Option<Pathspec>,
}

/// Options for `git update-index`.
#[derive(Clone, Debug, Default)]
pub struct UpdateIndexOptions {
    /// Refresh stat information (`--refresh`).
    pub refresh: bool,
    /// Add missing entries (`--add`).
    pub add: bool,
    /// Remove missing entries (`--remove`).
    pub remove: bool,
    /// Replace a path with a specific blob (`--cacheinfo`).
    pub cacheinfo: bool,
    /// Mark entries assume-unchanged (`--assume-unchanged` / `--no-assume-unchanged`).
    pub assume_unchanged: Option<bool>,
    /// Mark entries skip-worktree (`--skip-worktree` / `--no-skip-worktree`).
    pub skip_worktree: Option<bool>,
    /// Report only (`--dry-run`).
    pub dry_run: bool,
    /// Recurse into directories (`-r`).
    pub recursive: bool,
    /// Pathspec selecting paths.
    pub pathspec: Option<Pathspec>,
}

// ===========================================================================
// 1. add_paths (`git add`)
// ===========================================================================

/// Stages worktree paths into the ODB and index.
///
/// Supports:
/// - Normal `add <paths>` (stages new/modified/deleted tracked paths under `<paths>`, enforces
///   `.gitignore` unless `-f`, resolves conflict stages, and handles D/F replacements)
/// - `-A` / `--all`: stage all additions, modifications, and removals across the whole worktree
///   (or scoped to `paths` / `options.pathspec` when given)
/// - `-u` / `--update`: only update or remove already-tracked entries (never adds untracked files)
/// - `-N` / `--intent-to-add`: record an empty-blob entry with `intent_to_add` extended flag
/// - `--ignore-removal`: do not stage deletions of tracked files missing from the worktree
/// - `-f` / `--force`: allow adding ignored files
/// - `--refresh`: refresh stat cache without staging new content
///
/// Returns the sorted, deduplicated list of repo-relative paths affected.
pub fn add_paths(
    repo: &RepoPaths,
    odb: &Odb,
    index: &mut Index,
    ignore: &IgnoreStack,
    paths: &[PathBuf],
    options: &AddOptions,
) -> Result<Vec<Vec<u8>>> {
    let work_tree = require_work_tree(repo)?;

    if options.refresh_only {
        let mut refresh_opts = RefreshOptions::default();
        refresh_opts.fix_racy = true;
        refresh_opts.ignore_missing = true;
        let report = index.refresh(work_tree, &refresh_opts)?;
        let filter = build_effective_pathspec(work_tree, paths, &options.pathspec)?;
        let mut out: Vec<Vec<u8>> = report
            .updated
            .into_iter()
            .filter(|p| matches_pathspec(&filter, p, false))
            .collect();
        out.sort();
        out.dedup();
        return Ok(out);
    }

    if !options.all && !options.update_only && paths.is_empty() && options.pathspec.is_none() {
        return Err(Error::Other("nothing specified, nothing added".into()));
    }

    // Track which paths are already tracked before we start mutating the index.
    let existing_tracked: HashSet<Vec<u8>> =
        index.entries().iter().map(|e| e.path().to_vec()).collect();

    // Normalize explicit `paths` into repo-relative byte paths.
    let explicit_rel_paths = normalize_input_paths(work_tree, paths)?;

    // Build combined pathspec filter (when `options.pathspec` is provided or when walking for `-A`/`-u`).
    let filter_ps = build_effective_pathspec(work_tree, paths, &options.pathspec)?;

    let mut affected: BTreeSet<Vec<u8>> = BTreeSet::new();

    // -----------------------------------------------------------------------
    // Mode A: `-u` (`update_only`) — only touch already-tracked entries.
    // -----------------------------------------------------------------------
    if options.update_only {
        let tracked_paths: Vec<Vec<u8>> = collect_unique_index_paths(index);
        for rel in tracked_paths {
            if !matches_pathspec(&filter_ps, &rel, false) {
                continue;
            }
            let fs_path = join_repo_path(work_tree, &rel);
            match fs::symlink_metadata(&fs_path) {
                Ok(meta) if !meta.is_dir() => {
                    if stage_worktree_entry(odb, index, &rel, &fs_path, &meta, options)? {
                        affected.insert(rel);
                    }
                }
                Ok(_) => {
                    // Tracked regular/symlink replaced by a directory on disk:
                    // if it's a gitlink keep/update, else removal if not ignore_removal.
                    let is_gitlink = index
                        .get(&rel, 0)
                        .map_or(false, |e| e.is_gitlink());
                    if is_gitlink {
                        continue;
                    }
                    if !options.ignore_removal {
                        if index.remove(&rel, None) > 0 {
                            affected.insert(rel);
                        }
                    }
                }
                Err(e) if is_missing_io_error(&e) => {
                    if !options.ignore_removal {
                        if index.remove(&rel, None) > 0 {
                            affected.insert(rel);
                        }
                    }
                }
                Err(e) => return Err(Error::Io(e)),
            }
        }
        return Ok(affected.into_iter().collect());
    }

    // -----------------------------------------------------------------------
    // Mode B: Explicit paths provided (without pure repo-wide `-A`).
    // -----------------------------------------------------------------------
    let walk_whole_repo = options.all && explicit_rel_paths.is_empty();

    if !walk_whole_repo && !explicit_rel_paths.is_empty() {
        // Pre-validate explicit paths before mutating the index so ignored or nonexistent
        // explicit paths fail cleanly (atomically, matching upstream `git add`).
        let mut ignored_explicit: Vec<Vec<u8>> = Vec::new();
        for rel in &explicit_rel_paths {
            if rel.is_empty() {
                continue;
            }
            if is_dot_git_path(rel) {
                return Err(Error::ProtectedPath(
                    String::from_utf8_lossy(rel).into_owned(),
                ));
            }
            let fs_path = join_repo_path(work_tree, rel);
            match fs::symlink_metadata(&fs_path) {
                Ok(meta) => {
                    if meta.is_dir() {
                        if !is_nested_git_dir(&fs_path) && !options.force {
                            let stack = build_ignore_stack_for_dir(work_tree, rel, ignore);
                            if stack.check_with_parents(rel, true) == MatchResult::Ignored
                                && !has_tracked_under_prefix(&existing_tracked, rel)
                            {
                                ignored_explicit.push(rel.clone());
                            }
                        }
                    } else if !existing_tracked.contains(rel) && !options.force {
                        let stack = build_ignore_stack_for_parent(work_tree, rel, ignore);
                        if stack.check_with_parents(rel, false) == MatchResult::Ignored {
                            ignored_explicit.push(rel.clone());
                        }
                    }
                }
                Err(e) if is_missing_io_error(&e) => {
                    if !existing_tracked.contains(rel)
                        && !has_tracked_under_prefix(&existing_tracked, rel)
                    {
                        return Err(Error::PathNotFound(
                            String::from_utf8_lossy(rel).into_owned(),
                        ));
                    }
                }
                Err(e) => return Err(Error::Io(e)),
            }
        }
        if !ignored_explicit.is_empty() {
            let names: Vec<String> = ignored_explicit
                .iter()
                .map(|p| String::from_utf8_lossy(p).into_owned())
                .collect();
            return Err(Error::ProtectedPath(format!(
                "ignored path(s) refused without -f: {}",
                names.join(", ")
            )));
        }

        for rel in &explicit_rel_paths {
            if rel.is_empty() {
                // `.` / repo root: walk entire worktree and stage removals.
                let mut stack = ignore.clone();
                stage_directory_recursive(
                    work_tree,
                    work_tree,
                    b"",
                    odb,
                    index,
                    &mut stack,
                    &options.pathspec,
                    options,
                    &existing_tracked,
                    &mut affected,
                )?;
                if !options.ignore_removal {
                    stage_missing_tracked_under(
                        work_tree,
                        index,
                        b"",
                        &options.pathspec,
                        &mut affected,
                    )?;
                }
                continue;
            }

            let fs_path = join_repo_path(work_tree, rel);
            match fs::symlink_metadata(&fs_path) {
                Ok(meta) => {
                    if meta.is_dir() {
                        // Directory argument: check if it is a nested git repository.
                        if is_nested_git_dir(&fs_path) {
                            if let Some(sub_head) = crate::index::read_gitlink_head(&fs_path) {
                                // Stage as 160000 gitlink if it has a valid HEAD.
                                clear_df_conflicts_for_file(index, rel);
                                index.remove(rel, None);
                                index.insert(IndexEntry::new(
                                    StatData::from_metadata(&meta),
                                    0o160000,
                                    sub_head,
                                    0,
                                    rel.clone(),
                                    EntryFlags::new(),
                                ));
                                affected.insert(rel.clone());
                            }
                            continue;
                        }

                        // Build ignore stack with ancestor `.gitignore` files up to this directory.
                        let mut stack = build_ignore_stack_for_dir(work_tree, rel, ignore);
                        let dir_ignored = !options.force
                            && stack.check_with_parents(rel, true) == MatchResult::Ignored;

                        if dir_ignored {
                            // Update already-tracked files under this ignored directory.
                            update_tracked_under_prefix(
                                work_tree,
                                odb,
                                index,
                                rel,
                                &options.pathspec,
                                options,
                                &mut affected,
                            )?;
                        } else {
                            stage_directory_recursive(
                                work_tree,
                                &fs_path,
                                rel,
                                odb,
                                index,
                                &mut stack,
                                &options.pathspec,
                                options,
                                &existing_tracked,
                                &mut affected,
                            )?;
                        }

                        if !options.ignore_removal {
                            stage_missing_tracked_under(
                                work_tree,
                                index,
                                rel,
                                &options.pathspec,
                                &mut affected,
                            )?;
                        }
                    } else {
                        // Explicit file / symlink path.
                        if matches_pathspec(&options.pathspec, rel, false) {
                            if stage_worktree_entry(odb, index, rel, &fs_path, &meta, options)? {
                                affected.insert(rel.clone());
                            }
                        }
                    }
                }
                Err(e) if is_missing_io_error(&e) => {
                    // Path missing on disk: tracked (or tracked dir prefix), remove unless `--ignore-removal`.
                    let tracked_exact = existing_tracked.contains(rel);
                    let tracked_under = has_tracked_under_prefix(&existing_tracked, rel);
                    if !options.ignore_removal {
                        if tracked_exact && matches_pathspec(&options.pathspec, rel, false) {
                            if index.remove(rel, None) > 0 {
                                affected.insert(rel.clone());
                            }
                        }
                        if tracked_under {
                            stage_missing_tracked_under(
                                work_tree,
                                index,
                                rel,
                                &options.pathspec,
                                &mut affected,
                            )?;
                        }
                    }
                }
                Err(e) => return Err(Error::Io(e)),
            }
        }

        return Ok(affected.into_iter().collect());
    }

    // -----------------------------------------------------------------------
    // Mode C: `-A` (whole repo) or `options.pathspec` without explicit `paths`.
    // -----------------------------------------------------------------------
    let mut stack = ignore.clone();
    stage_directory_recursive(
        work_tree,
        work_tree,
        b"",
        odb,
        index,
        &mut stack,
        &options.pathspec,
        options,
        &existing_tracked,
        &mut affected,
    )?;

    if !options.ignore_removal {
        stage_missing_tracked_under(work_tree, index, b"", &options.pathspec, &mut affected)?;
    }

    Ok(affected.into_iter().collect())
}

#[allow(clippy::too_many_arguments)]
fn stage_directory_recursive(
    work_tree: &Path,
    dir_fs: &Path,
    rel_dir: &[u8],
    odb: &Odb,
    index: &mut Index,
    ignore: &mut IgnoreStack,
    pathspec: &Option<Pathspec>,
    options: &AddOptions,
    existing_tracked: &HashSet<Vec<u8>>,
    affected: &mut BTreeSet<Vec<u8>>,
) -> Result<()> {
    let rd = match fs::read_dir(dir_fs) {
        Ok(r) => r,
        Err(e) if is_missing_io_error(&e) => return Ok(()),
        Err(e) => return Err(Error::Io(e)),
    };

    let mut entries: Vec<(Vec<u8>, PathBuf, fs::FileType)> = Vec::new();
    let mut has_gitignore = false;
    for ent in rd {
        let ent = ent?;
        let name = os_str_to_bytes(&ent.file_name());
        if name == b".git" || name == b"." || name == b".." {
            continue;
        }
        let ft = ent.file_type()?;
        if name == b".gitignore" && (ft.is_file() || (ft.is_symlink() && ent.path().is_file())) {
            has_gitignore = true;
        }
        entries.push((name, ent.path(), ft));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let pushed_gi = if has_gitignore {
        let gi_path = dir_fs.join(".gitignore");
        let base_rel = Path::new(std::str::from_utf8(rel_dir).unwrap_or(""));
        ignore.add_file(base_rel, &gi_path).is_ok()
    } else {
        false
    };

    let walk_res = (|| -> Result<()> {
        for (name, child_fs, ft) in entries {
            let child_rel = join_rel(rel_dir, &name);

            if ft.is_dir() {
                if !matches_pathspec_prefix(pathspec, &child_rel) {
                    continue;
                }
                if is_nested_git_dir(&child_fs) {
                    // Never descend into nested git repositories during `git add`.
                    continue;
                }
                let dir_ignored = !options.force
                    && ignore.check_with_parents(&child_rel, true) == MatchResult::Ignored;
                if dir_ignored {
                    // Still update already-tracked files under an ignored directory.
                    if has_tracked_under_prefix(existing_tracked, &child_rel) {
                        update_tracked_under_prefix(
                            work_tree,
                            odb,
                            index,
                            &child_rel,
                            pathspec,
                            options,
                            affected,
                        )?;
                    }
                    continue;
                }
                stage_directory_recursive(
                    work_tree,
                    &child_fs,
                    &child_rel,
                    odb,
                    index,
                    ignore,
                    pathspec,
                    options,
                    existing_tracked,
                    affected,
                )?;
            } else {
                if !matches_pathspec(pathspec, &child_rel, false) {
                    continue;
                }
                let already_tracked = existing_tracked.contains(&child_rel);
                if !already_tracked && !options.force {
                    if ignore.check_with_parents(&child_rel, false) == MatchResult::Ignored {
                        continue;
                    }
                }
                let meta = match fs::symlink_metadata(&child_fs) {
                    Ok(m) => m,
                    Err(e) if is_missing_io_error(&e) => continue,
                    Err(e) => return Err(Error::Io(e)),
                };
                if stage_worktree_entry(odb, index, &child_rel, &child_fs, &meta, options)? {
                    affected.insert(child_rel);
                }
            }
        }
        Ok(())
    })();

    if pushed_gi {
        ignore.pop_layer();
    }
    walk_res
}

fn update_tracked_under_prefix(
    work_tree: &Path,
    odb: &Odb,
    index: &mut Index,
    prefix: &[u8],
    pathspec: &Option<Pathspec>,
    options: &AddOptions,
    affected: &mut BTreeSet<Vec<u8>>,
) -> Result<()> {
    let tracked: Vec<Vec<u8>> = collect_unique_index_paths(index)
        .into_iter()
        .filter(|p| is_under_prefix(p, prefix) && matches_pathspec(pathspec, p, false))
        .collect();
    for rel in tracked {
        let fs_path = join_repo_path(work_tree, &rel);
        match fs::symlink_metadata(&fs_path) {
            Ok(meta) if !meta.is_dir() => {
                if stage_worktree_entry(odb, index, &rel, &fs_path, &meta, options)? {
                    affected.insert(rel);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn stage_missing_tracked_under(
    work_tree: &Path,
    index: &mut Index,
    prefix: &[u8],
    pathspec: &Option<Pathspec>,
    affected: &mut BTreeSet<Vec<u8>>,
) -> Result<()> {
    let tracked: Vec<Vec<u8>> = collect_unique_index_paths(index);
    for rel in tracked {
        if !prefix.is_empty() && !is_under_prefix(&rel, prefix) {
            continue;
        }
        if !matches_pathspec(pathspec, &rel, false) {
            continue;
        }
        let fs_path = join_repo_path(work_tree, &rel);
        let missing_or_replaced_by_dir = match fs::symlink_metadata(&fs_path) {
            Ok(meta) => {
                if meta.is_dir() {
                    // Only remove if not tracked as a 160000 gitlink.
                    !index.get(&rel, 0).map_or(false, |e| e.is_gitlink())
                } else {
                    false
                }
            }
            Err(e) if is_missing_io_error(&e) => true,
            Err(e) => return Err(Error::Io(e)),
        };
        if missing_or_replaced_by_dir {
            if index.remove(&rel, None) > 0 {
                affected.insert(rel);
            }
        }
    }
    Ok(())
}

/// Stages a single worktree file/symlink into `odb` and `index`.
///
/// Handles:
/// - `-N` (`intent_to_add`): only inserts empty-blob + `intent_to_add` flag when the path is
///   not already in the index (leaves already-tracked paths untouched, matching `git add -N`).
/// - Conflict stage resolution: clears stages 1/2/3 and writes stage 0.
/// - D/F transitions: removes any conflicting ancestor file entry (when adding `dir/file` over
///   tracked file `dir`) or descendant entries under `path/` (when adding file `dir` over tracked
///   `dir/file`).
fn stage_worktree_entry(
    odb: &Odb,
    index: &mut Index,
    rel: &[u8],
    fs_path: &Path,
    meta: &fs::Metadata,
    options: &AddOptions,
) -> Result<bool> {
    let Some(mode) = canonical_mode_from_metadata(meta) else {
        return Err(Error::Other(format!(
            "unsupported file type for '{}'",
            String::from_utf8_lossy(rel)
        )));
    };
    if mode == 0o160000 {
        return Ok(false);
    }

    if options.intent_to_add {
        // `git add -N` only adds entries for paths not already present in the index.
        let already_present = index.entries().iter().any(|e| e.path() == rel);
        if already_present {
            return Ok(false);
        }
        let empty_id = empty_blob_id();
        // Ensure empty blob exists in ODB (optional in Git, safe to write).
        let _ = odb.write(ObjectKind::Blob, b"")?;
        clear_df_conflicts_for_file(index, rel);
        let mut flags = EntryFlags::new();
        flags.set_intent_to_add(true);
        let entry = IndexEntry::new(StatData::default(), mode, empty_id, 0, rel.to_vec(), flags);
        index.insert(entry);
        return Ok(true);
    }

    // Read content bytes (symlink target or file bytes).
    let content = read_worktree_blob_bytes(fs_path, mode)?;
    let oid = if options.no_content {
        hash_object(ObjectKind::Blob, &content)
    } else {
        odb.write(ObjectKind::Blob, &content)?
    };
    let stat = StatData::from_metadata(meta);

    // Check if an identical clean stage-0 entry already exists (avoid spurious mutations).
    let has_conflicts_on_path = index
        .entries()
        .iter()
        .any(|e| e.path() == rel && e.stage() != 0);

    let prev_flags = index
        .get(rel, 0)
        .map(|e| {
            let mut f = *e.flags();
            f.set_intent_to_add(false);
            f
        })
        .unwrap_or_else(EntryFlags::new);

    if !has_conflicts_on_path {
        if let Some(cur) = index.get_mut(rel, 0) {
            if !cur.flags().intent_to_add()
                && *cur.id() == oid
                && cur.mode() == mode
                && cur.stat().matches(&stat)
            {
                cur.mark_up_to_date();
                return Ok(false);
            }
        }
    }

    // Clear D/F conflicts (ancestor file or descendant paths) and any conflict stages 1/2/3.
    clear_df_conflicts_for_file(index, rel);
    index.remove(rel, None);

    let mut entry = IndexEntry::new(stat, mode, oid, 0, rel.to_vec(), prev_flags);
    entry.mark_up_to_date();
    index.insert(entry);
    Ok(true)
}

/// Removes any D/F conflicting entries in `index` when inserting a file/symlink at `rel`:
/// 1. Any ancestor prefix `a` / `a/b` that currently exists as a file entry in `index`.
/// 2. Any descendant entry starting with `<rel>/`.
fn clear_df_conflicts_for_file(index: &mut Index, rel: &[u8]) {
    let mut to_remove: Vec<Vec<u8>> = Vec::new();
    // Ancestor files.
    for (i, &b) in rel.iter().enumerate() {
        if b == b'/' {
            let anc = &rel[..i];
            if index.entries().iter().any(|e| e.path() == anc) {
                to_remove.push(anc.to_vec());
            }
        }
    }
    // Descendant files under `<rel>/`.
    let mut dir_prefix = Vec::with_capacity(rel.len() + 1);
    dir_prefix.extend_from_slice(rel);
    dir_prefix.push(b'/');
    for e in index.entries() {
        if e.path().starts_with(&dir_prefix) {
            to_remove.push(e.path().to_vec());
        }
    }
    to_remove.sort();
    to_remove.dedup();
    for p in to_remove {
        index.remove(&p, None);
    }
}

// ===========================================================================
// 2. remove_paths (`git rm`)
// ===========================================================================

/// Removes paths from the index (and from the worktree unless `options.cached` is set).
///
/// Enforces:
/// - `-r` (`options.recursive`) is required when removing a directory prefix.
/// - `--ignore-unmatch`: silently skips paths matching no index entry instead of failing.
/// - Safety refusal (unless forced via `options.keep_worktree` or removing `--cached` when
///   index matches either HEAD or worktree):
///   - Without `--cached`: refuses if the worktree file differs from the index OR if the index
///     differs from `HEAD` (staged changes would be lost).
///   - With `--cached`: refuses if the index differs from BOTH `HEAD` AND the worktree file
///     (i.e. staged changes that don't match either HEAD or disk would be lost).
/// - Empty parent directory pruning in the worktree (stopping at `work_tree` root).
///
/// Returns the sorted list of removed repo-relative paths.
pub fn remove_paths(
    repo: &RepoPaths,
    index: &mut Index,
    paths: &[PathBuf],
    options: &RemoveOptions,
) -> Result<Vec<Vec<u8>>> {
    let work_tree = repo.work_tree();
    if paths.is_empty() && options.pathspec.is_none() {
        return Err(Error::Other("no pathspec was given".into()));
    }

    let explicit_rel = match work_tree {
        Some(wt) => normalize_input_paths(wt, paths)?,
        None => paths
            .iter()
            .map(|p| normalize_rel_path_raw(p))
            .collect::<Result<Vec<_>>>()?,
    };

    // Resolve HEAD tree entries (best-effort; empty map on unborn HEAD or missing ODB).
    let head_entries = load_head_tree_map(repo);
    let force = options.keep_worktree;
    let unique_index_paths = collect_unique_index_paths(index);

    let mut matched: BTreeSet<Vec<u8>> = BTreeSet::new();

    if !explicit_rel.is_empty() {
        for rel in &explicit_rel {
            if is_dot_git_path(rel) {
                return Err(Error::ProtectedPath(
                    String::from_utf8_lossy(rel).into_owned(),
                ));
            }
            let exact = unique_index_paths.binary_search(rel).is_ok();
            let descendants: Vec<Vec<u8>> = unique_index_paths
                .iter()
                .filter(|p| {
                    if rel.is_empty() {
                        true
                    } else {
                        is_strict_descendant(p, rel)
                    }
                })
                .cloned()
                .collect();

            if !descendants.is_empty() && !exact {
                if !options.recursive {
                    return Err(Error::Other(format!(
                        "not removing '{}' recursively without -r",
                        String::from_utf8_lossy(rel)
                    )));
                }
                for p in descendants {
                    if matches_pathspec(&options.pathspec, &p, false) {
                        matched.insert(p);
                    }
                }
            } else if exact {
                if matches_pathspec(&options.pathspec, rel, false) {
                    matched.insert(rel.clone());
                }
                if !descendants.is_empty() && options.recursive {
                    for p in descendants {
                        if matches_pathspec(&options.pathspec, &p, false) {
                            matched.insert(p);
                        }
                    }
                }
            } else if !options.ignore_unmatch {
                return Err(Error::PathNotFound(
                    String::from_utf8_lossy(rel).into_owned(),
                ));
            }
        }
    } else if let Some(ref ps) = options.pathspec {
        for p in &unique_index_paths {
            if ps.matches(p, false) {
                matched.insert(p.clone());
            }
        }
        if matched.is_empty() && !options.ignore_unmatch {
            return Err(Error::PathNotFound("pathspec did not match any files".into()));
        }
    }

    if matched.is_empty() {
        return Ok(Vec::new());
    }

    // Safety checks before mutating anything (atomic refusal if any file fails check).
    if !force {
        let mut dirty_worktree: Vec<String> = Vec::new();
        let mut staged_diff: Vec<String> = Vec::new();
        let idx_mtime = index.mtime_secs();
        let idx_nsecs = index.mtime_nsecs();

        for rel in &matched {
            let Some(entry) = index.get(rel, 0) else {
                // Unmerged entries can be removed safely.
                continue;
            };
            if entry.flags().intent_to_add() {
                continue;
            }

            let index_differs_from_head = match head_entries.get(rel) {
                Some((h_mode, h_oid)) => *h_mode != entry.mode() || h_oid != entry.id(),
                None => true,
            };

            let worktree_differs_from_index = if let Some(wt) = work_tree {
                let mut probe = entry.clone();
                let (wt_change, _) = Index::check_entry_worktree(
                    &mut probe,
                    wt,
                    idx_mtime,
                    idx_nsecs,
                    false,
                    false,
                )?;
                matches!(
                    wt_change,
                    WorktreeEntryChange::Modified | WorktreeEntryChange::TypeChanged
                )
            } else {
                false
            };

            if options.cached {
                // `git rm --cached`: refuse only when staged content differs from BOTH HEAD and worktree.
                let wt_present = work_tree
                    .map(|wt| fs::symlink_metadata(join_repo_path(wt, rel)).is_ok())
                    .unwrap_or(false);
                if index_differs_from_head && wt_present && worktree_differs_from_index {
                    staged_diff.push(String::from_utf8_lossy(rel).into_owned());
                }
            } else {
                // `git rm` (without `--cached`): refuse if worktree is dirty OR staged differs from HEAD.
                if worktree_differs_from_index {
                    dirty_worktree.push(String::from_utf8_lossy(rel).into_owned());
                } else if index_differs_from_head {
                    staged_diff.push(String::from_utf8_lossy(rel).into_owned());
                }
            }
        }

        if !dirty_worktree.is_empty() {
            return Err(Error::ProtectedPath(format!(
                "local modifications in worktree for: {}",
                dirty_worktree.join(", ")
            )));
        }
        if !staged_diff.is_empty() {
            return Err(Error::ProtectedPath(format!(
                "staged changes different from HEAD for: {}",
                staged_diff.join(", ")
            )));
        }
    }

    // Perform removals from index and (unless `--cached`) worktree + prune empty parent dirs.
    let mut removed: Vec<Vec<u8>> = Vec::with_capacity(matched.len());
    for rel in matched {
        if index.remove(&rel, None) > 0 {
            if !options.cached {
                if let Some(wt) = work_tree {
                    let fs_path = join_repo_path(wt, &rel);
                    match fs::symlink_metadata(&fs_path) {
                        Ok(meta) => {
                            if meta.is_dir() {
                                // Only remove empty dir / skip non-empty gitlink dir safely.
                                let _ = fs::remove_dir(&fs_path);
                            } else {
                                fs::remove_file(&fs_path)?;
                            }
                            prune_empty_parent_dirs(wt, &fs_path);
                        }
                        Err(e) if is_missing_io_error(&e) => {}
                        Err(e) => return Err(Error::Io(e)),
                    }
                }
            }
            removed.push(rel);
        }
    }

    Ok(removed)
}

// ===========================================================================
// 3. move_paths (`git mv`)
// ===========================================================================

/// Renames files or directories in both the worktree and the index.
///
/// Supports:
/// - Single file -> new file path or existing directory
/// - Multiple sources -> existing directory
/// - Directory -> new directory path or into existing directory (moving all tracked entries under it)
/// - `-f` (`options.force`): overwrite existing destination file/index entry
/// - `-k` (`options.skip_errors`): skip invalid/failing sources instead of aborting
///
/// Returns `(old_rel_path, new_rel_path)` pairs for every moved index entry.
pub fn move_paths(
    repo: &RepoPaths,
    index: &mut Index,
    sources: &[PathBuf],
    destination: &Path,
    options: &MoveOptions,
) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
    let work_tree = require_work_tree(repo)?;
    if sources.is_empty() {
        return Err(Error::Other("no source paths specified".into()));
    }

    let src_rels = normalize_input_paths(work_tree, sources)?;
    let dst_rel = normalize_single_path(work_tree, destination)?;

    if is_dot_git_path(&dst_rel) {
        return Err(Error::ProtectedPath(
            String::from_utf8_lossy(&dst_rel).into_owned(),
        ));
    }

    let dst_fs = if dst_rel.is_empty() {
        work_tree.to_path_buf()
    } else {
        join_repo_path(work_tree, &dst_rel)
    };
    let dst_is_dir = dst_rel.is_empty()
        || fs::symlink_metadata(&dst_fs)
            .map(|m| m.is_dir())
            .unwrap_or(false);

    if src_rels.len() > 1 && !dst_is_dir {
        return Err(Error::Other(format!(
            "destination '{}' is not a directory",
            destination.display()
        )));
    }

    // Plan each source move `(src_rel, target_rel, is_dir_move)`.
    let mut plan: Vec<(Vec<u8>, Vec<u8>, bool)> = Vec::new();
    let unique_index_paths = collect_unique_index_paths(index);

    for src_rel in &src_rels {
        if src_rel.is_empty() || is_dot_git_path(src_rel) {
            if options.skip_errors {
                continue;
            }
            return Err(Error::ProtectedPath(
                String::from_utf8_lossy(src_rel).into_owned(),
            ));
        }

        let src_fs = join_repo_path(work_tree, src_rel);
        let src_meta = match fs::symlink_metadata(&src_fs) {
            Ok(m) => m,
            Err(e) if is_missing_io_error(&e) => {
                if options.skip_errors {
                    continue;
                }
                return Err(Error::PathNotFound(
                    String::from_utf8_lossy(src_rel).into_owned(),
                ));
            }
            Err(e) => return Err(Error::Io(e)),
        };

        let src_is_dir = src_meta.is_dir();
        let src_tracked_exact = unique_index_paths.binary_search(src_rel).is_ok();
        let src_tracked_desc = has_tracked_descendant(&unique_index_paths, src_rel);

        if src_is_dir {
            if !src_tracked_desc && !src_tracked_exact {
                if options.skip_errors {
                    continue;
                }
                return Err(Error::PathNotFound(format!(
                    "source directory '{}' is not under version control",
                    String::from_utf8_lossy(src_rel)
                )));
            }
        } else if !src_tracked_exact {
            if options.skip_errors {
                continue;
            }
            return Err(Error::PathNotFound(format!(
                "not under version control: '{}'",
                String::from_utf8_lossy(src_rel)
            )));
        }

        let target_rel = if dst_is_dir {
            let basename = path_basename(src_rel);
            join_rel(&dst_rel, basename)
        } else {
            dst_rel.clone()
        };

        // Cannot move a path onto itself or a directory into itself.
        if target_rel == *src_rel
            || (src_is_dir && is_strict_descendant(&target_rel, src_rel))
        {
            if options.skip_errors {
                continue;
            }
            return Err(Error::Other(format!(
                "cannot move '{}' to '{}'",
                String::from_utf8_lossy(src_rel),
                String::from_utf8_lossy(&target_rel)
            )));
        }

        // Check destination collisions on disk and in index.
        let target_fs = join_repo_path(work_tree, &target_rel);
        let target_exists_disk = fs::symlink_metadata(&target_fs).is_ok();
        let target_in_index = unique_index_paths.binary_search(&target_rel).is_ok()
            || has_tracked_descendant(&unique_index_paths, &target_rel);

        if target_exists_disk || target_in_index {
            if src_is_dir {
                // Moving a directory onto an existing file or existing directory is refused.
                if options.skip_errors {
                    continue;
                }
                return Err(Error::ProtectedPath(format!(
                    "destination exists: '{}'",
                    String::from_utf8_lossy(&target_rel)
                )));
            }
            let target_is_dir_disk = fs::symlink_metadata(&target_fs)
                .map(|m| m.is_dir())
                .unwrap_or(false);
            if target_is_dir_disk || !options.force {
                if options.skip_errors {
                    continue;
                }
                return Err(Error::ProtectedPath(format!(
                    "destination exists: '{}'",
                    String::from_utf8_lossy(&target_rel)
                )));
            }
        }

        // Also ensure parent directory of target does not collide with a regular file on disk.
        if let Some(parent) = target_fs.parent() {
            if parent.is_file() {
                if options.skip_errors {
                    continue;
                }
                return Err(Error::ProtectedPath(format!(
                    "parent of '{}' is not a directory",
                    String::from_utf8_lossy(&target_rel)
                )));
            }
        }

        plan.push((src_rel.clone(), target_rel, src_is_dir));
    }

    // Check duplicate targets within the same multi-source command.
    {
        let mut seen_targets: HashSet<&[u8]> = HashSet::new();
        for (_, tgt, _) in &plan {
            if !seen_targets.insert(tgt.as_slice()) {
                return Err(Error::ProtectedPath(format!(
                    "multiple sources moved to '{}'",
                    String::from_utf8_lossy(tgt)
                )));
            }
        }
    }

    let mut moved_pairs: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();

    for (src_rel, target_rel, src_is_dir) in plan {
        let src_fs = join_repo_path(work_tree, &src_rel);
        let target_fs = join_repo_path(work_tree, &target_rel);

        if let Some(parent) = target_fs.parent() {
            fs::create_dir_all(parent)?;
        }

        if !src_is_dir && options.force && fs::symlink_metadata(&target_fs).is_ok() {
            fs::remove_file(&target_fs)?;
        }

        fs::rename(&src_fs, &target_fs)?;
        prune_empty_parent_dirs(work_tree, &src_fs);

        if src_is_dir {
            // Check if `src_rel` itself is a tracked 160000 gitlink entry.
            let exact_gitlink: Vec<IndexEntry> = index
                .entries()
                .iter()
                .filter(|e| e.path() == src_rel.as_slice() && e.is_gitlink())
                .cloned()
                .collect();
            if !exact_gitlink.is_empty() {
                index.remove(&src_rel, None);
                index.remove(&target_rel, None);
                let new_stat = fs::symlink_metadata(&target_fs)
                    .map(|m| StatData::from_metadata(&m))
                    .unwrap_or_default();
                for old_entry in exact_gitlink {
                    index.insert(IndexEntry::new(
                        new_stat,
                        old_entry.mode(),
                        *old_entry.id(),
                        old_entry.stage(),
                        target_rel.clone(),
                        *old_entry.flags(),
                    ));
                }
                moved_pairs.push((src_rel.clone(), target_rel.clone()));
            }

            // Move every index entry under `<src_rel>/` to `<target_rel>/...`.
            let mut src_prefix = Vec::with_capacity(src_rel.len() + 1);
            src_prefix.extend_from_slice(&src_rel);
            src_prefix.push(b'/');

            let matching: Vec<IndexEntry> = index
                .entries()
                .iter()
                .filter(|e| e.path().starts_with(&src_prefix))
                .cloned()
                .collect();

            let mut moved_paths: BTreeSet<(Vec<u8>, Vec<u8>)> = BTreeSet::new();
            for old_entry in matching {
                let suffix = &old_entry.path()[src_prefix.len()..];
                let new_rel = join_rel(&target_rel, suffix);
                index.remove(old_entry.path(), Some(old_entry.stage()));
                index.remove(&new_rel, Some(old_entry.stage()));
                let new_fs = join_repo_path(work_tree, &new_rel);
                let new_stat = fs::symlink_metadata(&new_fs)
                    .map(|m| StatData::from_metadata(&m))
                    .unwrap_or_else(|_| *old_entry.stat());
                let new_entry = IndexEntry::new(
                    new_stat,
                    old_entry.mode(),
                    *old_entry.id(),
                    old_entry.stage(),
                    new_rel.clone(),
                    *old_entry.flags(),
                );
                index.insert(new_entry);
                moved_paths.insert((old_entry.path().to_vec(), new_rel));
            }
            moved_pairs.extend(moved_paths);
        } else {
            // Move all stages (normally stage 0) for `src_rel` to `target_rel`.
            let matching: Vec<IndexEntry> = index
                .entries()
                .iter()
                .filter(|e| e.path() == src_rel.as_slice())
                .cloned()
                .collect();
            index.remove(&src_rel, None);
            index.remove(&target_rel, None);
            clear_df_conflicts_for_file(index, &target_rel);

            let new_stat = fs::symlink_metadata(&target_fs)
                .map(|m| StatData::from_metadata(&m))
                .unwrap_or_default();
            for old_entry in matching {
                let new_entry = IndexEntry::new(
                    new_stat,
                    old_entry.mode(),
                    *old_entry.id(),
                    old_entry.stage(),
                    target_rel.clone(),
                    *old_entry.flags(),
                );
                index.insert(new_entry);
            }
            moved_pairs.push((src_rel, target_rel));
        }
    }

    Ok(moved_pairs)
}

// ===========================================================================
// 4. clean_paths (`git clean`)
// ===========================================================================

/// Removes untracked files (and optionally untracked directories / ignored files) from the worktree.
///
/// Enforces:
/// - Requires `options.force` OR `options.dry_run` (refuses without either).
/// - `-d` (`options.directories`): also removes untracked directories.
/// - `-x` (`options.remove_ignored`): removes both untracked and ignored files.
/// - `-X` (`options.only_ignored`): removes ONLY ignored files.
/// - `-n` (`options.dry_run`): collects paths that would be removed without deleting anything.
/// - Pathspec filtering via `options.pathspec`.
/// - Nested `.git` repository protection: never removes or descends into a directory containing
///   a valid `.git` directory or gitfile.
///
/// Returns the sorted list of repo-relative `PathBuf`s removed (or that would be removed).
pub fn clean_paths(
    repo: &RepoPaths,
    index: &Index,
    ignore: &IgnoreStack,
    options: &CleanOptions,
) -> Result<Vec<PathBuf>> {
    let work_tree = require_work_tree(repo)?;

    if !options.dry_run && !options.force {
        return Err(Error::ProtectedPath(
            "clean refused without -f (force) or -n (dry-run)".into(),
        ));
    }
    if options.remove_ignored && options.only_ignored {
        return Err(Error::Other(
            "clean: -x and -X cannot be used together".into(),
        ));
    }

    let tracked = TrackedPaths::from_index(index);
    let mut stack = ignore.clone();
    let mut candidates: Vec<(Vec<u8>, bool)> = Vec::new(); // (rel_path, is_dir)

    collect_clean_candidates(
        work_tree,
        b"",
        &tracked,
        &mut stack,
        options,
        false,
        &mut candidates,
    )?;

    candidates.sort_by(|a, b| a.0.cmp(&b.0));

    let mut result = Vec::with_capacity(candidates.len());
    for (rel, is_dir) in candidates {
        let fs_path = join_repo_path(work_tree, &rel);
        if !options.dry_run {
            let is_symlink = fs::symlink_metadata(&fs_path)
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(false);
            if is_dir && !is_symlink {
                fs::remove_dir_all(&fs_path)?;
            } else {
                match fs::remove_file(&fs_path) {
                    Ok(()) => {}
                    Err(e) if is_missing_io_error(&e) => {}
                    Err(e) => return Err(Error::Io(e)),
                }
            }
        }
        result.push(bytes_to_pathbuf(&rel));
    }

    Ok(result)
}

/// Returns `true` if `dir_fs` contains a nested git repository or any protected entry that
/// prevents collapsing and removing the whole directory.
fn collect_clean_candidates(
    dir_fs: &Path,
    rel_dir: &[u8],
    tracked: &TrackedPaths,
    ignore: &mut IgnoreStack,
    options: &CleanOptions,
    parent_ignored: bool,
    out: &mut Vec<(Vec<u8>, bool)>,
) -> Result<()> {
    let rd = match fs::read_dir(dir_fs) {
        Ok(r) => r,
        Err(e) if is_missing_io_error(&e) => return Ok(()),
        Err(e) => return Err(Error::Io(e)),
    };

    let mut entries: Vec<(Vec<u8>, PathBuf, fs::FileType)> = Vec::new();
    let mut has_gitignore = false;
    for ent in rd {
        let ent = ent?;
        let name = os_str_to_bytes(&ent.file_name());
        if name == b".git" || name == b"." || name == b".." {
            continue;
        }
        let ft = ent.file_type()?;
        if !parent_ignored
            && name == b".gitignore"
            && (ft.is_file() || (ft.is_symlink() && ent.path().is_file()))
        {
            has_gitignore = true;
        }
        entries.push((name, ent.path(), ft));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let pushed_gi = if has_gitignore {
        let gi_path = dir_fs.join(".gitignore");
        let base_rel = Path::new(std::str::from_utf8(rel_dir).unwrap_or(""));
        ignore.add_file(base_rel, &gi_path).is_ok()
    } else {
        false
    };

    let walk_res = (|| -> Result<()> {
        for (name, child_fs, ft) in entries {
            let child_rel = join_rel(rel_dir, &name);

            if ft.is_dir() {
                if tracked.is_gitlink(&child_rel) {
                    continue;
                }
                // Protect nested Git repositories unconditionally (never delete or recurse into).
                if is_nested_git_dir(&child_fs) {
                    continue;
                }
                if !matches_pathspec_prefix(&options.pathspec, &child_rel) {
                    continue;
                }

                let is_tracked_dir = tracked.contains_dir(&child_rel);
                let is_dir_ignored = parent_ignored
                    || ignore.check_with_parents(&child_rel, true) == MatchResult::Ignored;

                if is_tracked_dir {
                    // Contains tracked files -> never delete the directory itself, recurse inside.
                    collect_clean_candidates(
                        &child_fs,
                        &child_rel,
                        tracked,
                        ignore,
                        options,
                        parent_ignored,
                        out,
                    )?;
                    continue;
                }

                // Untracked directory (no tracked files inside).
                if !options.directories {
                    // Without `-d`: Git does NOT remove untracked directories or files inside
                    // completely untracked directories UNLESS a pathspec explicitly reaches inside
                    // or `-x`/`-X` with ignored? Wait: in upstream Git, `git clean -f` (without -d)
                    // skips untracked directories completely unless a pathspec targets inside them!
                    if options.pathspec.is_some()
                        && !matches_pathspec(&options.pathspec, &child_rel, true)
                    {
                        collect_clean_candidates(
                            &child_fs,
                            &child_rel,
                            tracked,
                            ignore,
                            options,
                            is_dir_ignored,
                            out,
                        )?;
                    }
                    continue;
                }

                // `-d` is set. Decide whether to remove the whole directory or recurse.
                if options.only_ignored {
                    // `-X -d`: only remove directory as a whole if the directory itself is ignored
                    // (and contains no nested git repo and fully matches pathspec); otherwise
                    // recurse to find ignored items inside.
                    if is_dir_ignored
                        && matches_pathspec(&options.pathspec, &child_rel, true)
                        && !dir_contains_nested_git_repo(&child_fs)
                    {
                        out.push((child_rel, true));
                    } else {
                        collect_clean_candidates(
                            &child_fs,
                            &child_rel,
                            tracked,
                            ignore,
                            options,
                            is_dir_ignored,
                            out,
                        )?;
                    }
                    continue;
                }

                if is_dir_ignored && !options.remove_ignored {
                    // Default `-d` (without `-x`/`-X`): skip ignored directories completely.
                    continue;
                }

                // Can we collapse and remove this entire untracked directory?
                // Only if:
                // 1. No nested git repo inside it.
                // 2. Pathspec matches the directory itself (and has no exclude that could spare a child).
                // 3. If `!remove_ignored`, no ignored files inside that should be spared.
                let has_nested_repo = dir_contains_nested_git_repo(&child_fs);
                let ps_allows_whole = pathspec_allows_whole_dir(&options.pathspec, &child_rel);
                let can_collapse = !has_nested_repo
                    && ps_allows_whole
                    && (options.remove_ignored
                        || !dir_contains_ignored_entry(&child_fs, &child_rel, ignore));

                if can_collapse {
                    out.push((child_rel, true));
                } else {
                    collect_clean_candidates(
                        &child_fs,
                        &child_rel,
                        tracked,
                        ignore,
                        options,
                        is_dir_ignored,
                        out,
                    )?;
                }
            } else {
                // File or symlink.
                if tracked.contains_file(&child_rel) {
                    continue;
                }
                if !matches_pathspec(&options.pathspec, &child_rel, false) {
                    continue;
                }
                let is_file_ignored = parent_ignored
                    || ignore.check_with_parents(&child_rel, false) == MatchResult::Ignored;

                let should_clean = if options.only_ignored {
                    is_file_ignored
                } else if options.remove_ignored {
                    true
                } else {
                    !is_file_ignored
                };

                if should_clean {
                    out.push((child_rel, false));
                }
            }
        }
        Ok(())
    })();

    if pushed_gi {
        ignore.pop_layer();
    }
    walk_res
}

fn dir_contains_nested_git_repo(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    for ent in rd.flatten() {
        let name = os_str_to_bytes(&ent.file_name());
        if name == b".git" || name == b"." || name == b".." {
            continue;
        }
        if let Ok(ft) = ent.file_type() {
            if ft.is_dir() {
                let p = ent.path();
                if is_nested_git_dir(&p) || dir_contains_nested_git_repo(&p) {
                    return true;
                }
            }
        }
    }
    false
}

fn dir_contains_ignored_entry(dir: &Path, rel_dir: &[u8], ignore: &mut IgnoreStack) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    let mut entries = Vec::new();
    let mut has_gi = false;
    for ent in rd.flatten() {
        let name = os_str_to_bytes(&ent.file_name());
        if name == b".git" || name == b"." || name == b".." {
            continue;
        }
        if let Ok(ft) = ent.file_type() {
            if name == b".gitignore" && ft.is_file() {
                has_gi = true;
            }
            entries.push((name, ent.path(), ft));
        }
    }
    let pushed = if has_gi {
        let base_rel = Path::new(std::str::from_utf8(rel_dir).unwrap_or(""));
        ignore.add_file(base_rel, &dir.join(".gitignore")).is_ok()
    } else {
        false
    };
    let mut found = false;
    for (name, p, ft) in entries {
        let child_rel = join_rel(rel_dir, &name);
        if ft.is_dir() {
            if ignore.check_with_parents(&child_rel, true) == MatchResult::Ignored
                || dir_contains_ignored_entry(&p, &child_rel, ignore)
            {
                found = true;
                break;
            }
        } else if ignore.check_with_parents(&child_rel, false) == MatchResult::Ignored {
            found = true;
            break;
        }
    }
    if pushed {
        ignore.pop_layer();
    }
    found
}

fn pathspec_allows_whole_dir(ps: &Option<Pathspec>, rel_dir: &[u8]) -> bool {
    let Some(ps) = ps else {
        return true;
    };
    if ps.is_empty() {
        return true;
    }
    // If any exclude pattern exists, play it safe and descend so excluded children are spared.
    let has_exclude = ps.patterns().iter().any(|p| {
        p.starts_with(":!")
            || p.starts_with(":^")
            || (p.starts_with(":(") && p.contains("exclude"))
    });
    if has_exclude {
        return false;
    }
    ps.matches(rel_dir, true)
}

// ===========================================================================
// 5. ls_files (`git ls-files`)
// ===========================================================================

/// Lists index and/or worktree paths matching `options`.
///
/// Supports:
/// - `--cached` (default when none of `--cached`/`--deleted`/`--modified`/`--others`/`--stage`
///   are explicitly set)
/// - `--deleted`: tracked stage-0 entries missing from the worktree
/// - `--modified`: tracked stage-0 entries modified or deleted in the worktree
/// - `--others`: untracked worktree files (filtering out ignored files unless `--ignored` is set)
/// - `--ignored`: invert ignore matching (with `--others` shows ignored untracked files;
///   with `--cached` shows tracked files matching ignore rules)
/// - `--stage`: emit `<mode:06o> <oid> <stage>\t<path>` for index entries
/// - `--directory`: collapse untracked directories to `<dir>/`
/// - `--no-empty-directory`: omit empty untracked directories when `--directory` is active
/// - `--full-name`: always emit repo-root-relative paths
/// - `--error-unmatch`: return `Error::PathNotFound` if any positive pathspec pattern matched
///   zero emitted rows
pub fn ls_files(
    repo: &RepoPaths,
    index: &Index,
    ignore: &IgnoreStack,
    options: &LsFilesOptions,
) -> Result<Vec<String>> {
    let any_mode = options.cached
        || options.deleted
        || options.modified
        || options.others
        || options.stage;
    // Note: `--stage` is a formatting modifier (like upstream Git), not an independent
    // `--cached` enabler when another selection flag (`--deleted`/`--modified`/`--others`)
    // is explicitly requested. Only show cached entries if `--cached` is set, OR if no
    // explicit mode flag (`--deleted`/`--modified`/`--others`) was given.
    let show_cached = options.cached
        || (!options.deleted && !options.modified && !options.others)
        || !any_mode;

    let mut out: Vec<String> = Vec::new();
    let mut matched_paths: Vec<Vec<u8>> = Vec::new();

    // 1. `--cached` (or default / `--stage`-only)
    if show_cached {
        for entry in index.entries() {
            if !matches_pathspec(&options.pathspec, entry.path(), false) {
                continue;
            }
            if options.ignored && !options.others {
                // `git ls-files --cached --ignored`: show tracked entries matching ignore stack.
                let is_ign = if let Some(wt) = repo.work_tree() {
                    let stack = build_ignore_stack_for_parent(wt, entry.path(), ignore);
                    stack.check_with_parents(entry.path(), false) == MatchResult::Ignored
                } else {
                    ignore.check_with_parents(entry.path(), false) == MatchResult::Ignored
                };
                if !is_ign {
                    continue;
                }
            }
            matched_paths.push(entry.path().to_vec());
            if options.stage {
                out.push(format_ls_files_stage(entry));
            } else {
                out.push(entry.path_lossy());
            }
        }
    }

    // 2. `--deleted` and `--modified`
    if options.deleted || options.modified {
        let work_tree = require_work_tree(repo)?;
        let idx_mtime = index.mtime_secs();
        let idx_nsecs = index.mtime_nsecs();

        for entry in index.entries() {
            if entry.stage() != 0 {
                continue;
            }
            if !matches_pathspec(&options.pathspec, entry.path(), false) {
                continue;
            }
            let mut probe = entry.clone();
            let (change, _) = Index::check_entry_worktree(
                &mut probe,
                work_tree,
                idx_mtime,
                idx_nsecs,
                false,
                false,
            )?;

            let is_deleted = change == WorktreeEntryChange::Deleted;
            let is_modified = matches!(
                change,
                WorktreeEntryChange::Modified
                    | WorktreeEntryChange::TypeChanged
                    | WorktreeEntryChange::Deleted
                    | WorktreeEntryChange::IntentToAddPresent
            );

            if options.deleted && is_deleted {
                matched_paths.push(entry.path().to_vec());
                if options.stage {
                    out.push(format_ls_files_stage(entry));
                } else {
                    out.push(entry.path_lossy());
                }
            }
            if options.modified && is_modified {
                matched_paths.push(entry.path().to_vec());
                if options.stage {
                    out.push(format_ls_files_stage(entry));
                } else {
                    out.push(entry.path_lossy());
                }
            }
        }
    }

    // 3. `--others` (with optional `--ignored`, `--directory`, `--no-empty-directory`)
    if options.others {
        let work_tree = require_work_tree(repo)?;
        let tracked = TrackedPaths::from_index(index);
        let mut stack = ignore.clone();
        let mut other_rows: Vec<(Vec<u8>, bool)> = Vec::new();

        walk_ls_files_others(
            work_tree,
            b"",
            &tracked,
            &mut stack,
            options,
            false,
            &mut other_rows,
        )?;

        other_rows.sort_by(|a, b| a.0.cmp(&b.0));
        for (rel, is_dir) in other_rows {
            matched_paths.push(rel.clone());
            let mut s = String::from_utf8_lossy(&rel).into_owned();
            if is_dir && !s.ends_with('/') {
                s.push('/');
            }
            out.push(s);
        }
    }

    // 4. `--error-unmatch`: verify every positive pathspec pattern matched at least one path.
    if options.error_unmatch {
        if let Some(ref ps) = options.pathspec {
            for pat in ps.patterns() {
                if pat.starts_with(":!")
                    || pat.starts_with(":^")
                    || (pat.starts_with(":(") && pat.contains("exclude"))
                {
                    continue;
                }
                let single = Pathspec::parse(
                    std::slice::from_ref(pat),
                    &PathspecOptions::default(),
                    Path::new(""),
                )?;
                let any_hit = matched_paths
                    .iter()
                    .any(|p| single.matches(p, false) || single.matches(p, true));
                if !any_hit {
                    return Err(Error::PathNotFound(format!(
                        "error: pathspec '{}' did not match any file(s) known to git",
                        pat
                    )));
                }
            }
        }
    }

    Ok(out)
}

fn format_ls_files_stage(entry: &IndexEntry) -> String {
    format!(
        "{:06o} {} {}\t{}",
        entry.mode(),
        entry.id().to_hex(),
        entry.stage(),
        entry.path_lossy()
    )
}

fn walk_ls_files_others(
    dir_fs: &Path,
    rel_dir: &[u8],
    tracked: &TrackedPaths,
    ignore: &mut IgnoreStack,
    options: &LsFilesOptions,
    parent_ignored: bool,
    out: &mut Vec<(Vec<u8>, bool)>,
) -> Result<()> {
    let rd = match fs::read_dir(dir_fs) {
        Ok(r) => r,
        Err(e) if is_missing_io_error(&e) => return Ok(()),
        Err(e) => return Err(Error::Io(e)),
    };

    let mut entries: Vec<(Vec<u8>, PathBuf, fs::FileType)> = Vec::new();
    let mut has_gi = false;
    for ent in rd {
        let ent = ent?;
        let name = os_str_to_bytes(&ent.file_name());
        if name == b".git" || name == b"." || name == b".." {
            continue;
        }
        let ft = ent.file_type()?;
        if !parent_ignored
            && name == b".gitignore"
            && (ft.is_file() || (ft.is_symlink() && ent.path().is_file()))
        {
            has_gi = true;
        }
        entries.push((name, ent.path(), ft));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let pushed_gi = if has_gi {
        let base_rel = Path::new(std::str::from_utf8(rel_dir).unwrap_or(""));
        ignore.add_file(base_rel, &dir_fs.join(".gitignore")).is_ok()
    } else {
        false
    };

    let walk_res = (|| -> Result<()> {
        for (name, child_fs, ft) in entries {
            let child_rel = join_rel(rel_dir, &name);

            if ft.is_dir() {
                if tracked.is_gitlink(&child_rel) {
                    continue;
                }
                if !matches_pathspec_prefix(&options.pathspec, &child_rel) {
                    continue;
                }

                let is_tracked_dir = tracked.contains_dir(&child_rel);
                let is_dir_ignored = parent_ignored
                    || ignore.check_with_parents(&child_rel, true) == MatchResult::Ignored;

                if is_tracked_dir {
                    walk_ls_files_others(
                        &child_fs,
                        &child_rel,
                        tracked,
                        ignore,
                        options,
                        parent_ignored,
                        out,
                    )?;
                    continue;
                }

                // Untracked directory (contains no tracked files).
                if is_nested_git_dir(&child_fs) {
                    let want = if options.ignored {
                        is_dir_ignored
                    } else {
                        !is_dir_ignored
                    };
                    if want && matches_pathspec(&options.pathspec, &child_rel, true) {
                        out.push((child_rel, true));
                    }
                    continue;
                }

                if is_dir_ignored && !options.ignored {
                    // Prune ignored directory completely when not asking for `--ignored`.
                    continue;
                }

                if options.directory && matches_pathspec(&options.pathspec, &child_rel, true) {
                    if options.ignored {
                        if is_dir_ignored {
                            if !options.no_empty_directory || dir_has_any_entry(&child_fs) {
                                out.push((child_rel, true));
                            }
                            continue;
                        }
                        // Not ignored itself: recurse to see if ignored items live inside.
                        walk_ls_files_others(
                            &child_fs,
                            &child_rel,
                            tracked,
                            ignore,
                            options,
                            false,
                            out,
                        )?;
                        continue;
                    } else {
                        // Non-ignored untracked directory under `--directory`:
                        // Check if it has any non-ignored content (or if empty and allowed).
                        let has_any = dir_has_any_entry(&child_fs);
                        if !has_any {
                            if !options.no_empty_directory {
                                out.push((child_rel, true));
                            }
                        } else if dir_has_any_unignored_entry(&child_fs, &child_rel, ignore) {
                            out.push((child_rel, true));
                        }
                        continue;
                    }
                }

                walk_ls_files_others(
                    &child_fs,
                    &child_rel,
                    tracked,
                    ignore,
                    options,
                    is_dir_ignored,
                    out,
                )?;
            } else {
                if tracked.contains_file(&child_rel) {
                    continue;
                }
                if !matches_pathspec(&options.pathspec, &child_rel, false) {
                    continue;
                }
                let is_file_ignored = parent_ignored
                    || ignore.check_with_parents(&child_rel, false) == MatchResult::Ignored;

                let want = if options.ignored {
                    is_file_ignored
                } else {
                    !is_file_ignored
                };
                if want {
                    out.push((child_rel, false));
                }
            }
        }
        Ok(())
    })();

    if pushed_gi {
        ignore.pop_layer();
    }
    walk_res
}

fn dir_has_any_entry(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    for ent in rd.flatten() {
        let name = os_str_to_bytes(&ent.file_name());
        if name == b".git" || name == b"." || name == b".." {
            continue;
        }
        if let Ok(ft) = ent.file_type() {
            if !ft.is_dir() || is_nested_git_dir(&ent.path()) || dir_has_any_entry(&ent.path()) {
                return true;
            }
        }
    }
    false
}

fn dir_has_any_unignored_entry(dir: &Path, rel_dir: &[u8], ignore: &mut IgnoreStack) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    let mut entries = Vec::new();
    let mut has_gi = false;
    for ent in rd.flatten() {
        let name = os_str_to_bytes(&ent.file_name());
        if name == b".git" || name == b"." || name == b".." {
            continue;
        }
        if let Ok(ft) = ent.file_type() {
            if name == b".gitignore" && ft.is_file() {
                has_gi = true;
            }
            entries.push((name, ent.path(), ft));
        }
    }
    let pushed = if has_gi {
        let base_rel = Path::new(std::str::from_utf8(rel_dir).unwrap_or(""));
        ignore.add_file(base_rel, &dir.join(".gitignore")).is_ok()
    } else {
        false
    };
    let mut found = false;
    for (name, p, ft) in entries {
        let child_rel = join_rel(rel_dir, &name);
        if ft.is_dir() {
            if ignore.check_with_parents(&child_rel, true) != MatchResult::Ignored {
                if is_nested_git_dir(&p) || dir_has_any_unignored_entry(&p, &child_rel, ignore) {
                    found = true;
                    break;
                }
            }
        } else if ignore.check_with_parents(&child_rel, false) != MatchResult::Ignored {
            found = true;
            break;
        }
    }
    if pushed {
        ignore.pop_layer();
    }
    found
}

// ===========================================================================
// 6. update_index_entries (`git update-index`)
// ===========================================================================

/// Applies `git update-index` semantics to `index`.
///
/// Supports:
/// - `--refresh`: refresh stat cache (honouring `--dry-run`)
/// - `--cacheinfo`: each path argument is parsed as `<mode>,<sha1>,<path>` (or `<mode> <sha1> <path>`)
///   and inserted directly into the index (requiring `--add` when the path is not yet in the index,
///   unless `options.cacheinfo` explicitly inserts/replaces)
/// - `--assume-unchanged` / `--no-assume-unchanged` (`options.assume_unchanged`)
/// - `--skip-worktree` / `--no-skip-worktree` (`options.skip_worktree`)
/// - Normal worktree path staging with `--add` (allow adding new paths), `--remove` (remove paths
///   missing from worktree), `-r` (`options.recursive` for directory paths), `--dry-run`, and
///   `options.pathspec` filtering.
pub fn update_index_entries(
    repo: &RepoPaths,
    odb: &Odb,
    index: &mut Index,
    paths: &[PathBuf],
    options: &UpdateIndexOptions,
) -> Result<()> {
    // 1. `--refresh`
    if options.refresh {
        let work_tree = require_work_tree(repo)?;
        let refresh_opts = RefreshOptions {
            dry_run: options.dry_run,
            ignore_missing: false,
            ignore_unmerged: false,
            fix_racy: true,
        };
        let _report = index.refresh(work_tree, &refresh_opts)?;
        // If no other operations were requested, return immediately.
        if paths.is_empty()
            && !options.cacheinfo
            && options.assume_unchanged.is_none()
            && options.skip_worktree.is_none()
            && options.pathspec.is_none()
        {
            return Ok(());
        }
    }

    // 2. `--cacheinfo`: each item in `paths` encodes `<mode>,<oid>,<relpath>` (or whitespace-separated).
    if options.cacheinfo {
        for raw in paths {
            let s = raw.to_string_lossy();
            let (mode, oid, rel) = parse_cacheinfo_spec(&s)?;
            if !matches_pathspec(&options.pathspec, &rel, false) {
                continue;
            }
            if !options.dry_run {
                clear_df_conflicts_for_file(index, &rel);
                index.remove(&rel, None);
                let mut flags = EntryFlags::new();
                if let Some(au) = options.assume_unchanged {
                    flags.set_assume_unchanged(au);
                }
                if let Some(sw) = options.skip_worktree {
                    flags.set_skip_worktree(sw);
                }
                index.insert(IndexEntry::new(
                    StatData::default(),
                    mode,
                    oid,
                    0,
                    rel,
                    flags,
                ));
            }
        }
        return Ok(());
    }

    // 3. Flag-only updates (`--assume-unchanged` / `--skip-worktree`) when no `--add`/`--remove`.
    let has_flag_update = options.assume_unchanged.is_some() || options.skip_worktree.is_some();
    if has_flag_update && !options.add && !options.remove {
        let target_rels = resolve_update_index_targets(repo, index, paths, options, true)?;
        for rel in target_rels {
            let mut found = false;
            for entry in index.entries_mut().iter_mut() {
                if entry.path() == rel.as_slice() {
                    found = true;
                    if !options.dry_run {
                        if let Some(au) = options.assume_unchanged {
                            entry.flags_mut().set_assume_unchanged(au);
                        }
                        if let Some(sw) = options.skip_worktree {
                            entry.flags_mut().set_skip_worktree(sw);
                        }
                    }
                }
            }
            if !found {
                return Err(Error::PathNotFound(
                    String::from_utf8_lossy(&rel).into_owned(),
                ));
            }
        }
        return Ok(());
    }

    // 4. Worktree staging / removal for paths (and/or pathspec).
    let work_tree = require_work_tree(repo)?;
    let target_rels = resolve_update_index_targets(repo, index, paths, options, false)?;

    for rel in target_rels {
        if is_dot_git_path(&rel) {
            return Err(Error::ProtectedPath(
                String::from_utf8_lossy(&rel).into_owned(),
            ));
        }
        if !matches_pathspec(&options.pathspec, &rel, false) {
            continue;
        }

        let in_index = index.entries().iter().any(|e| e.path() == rel.as_slice());
        let fs_path = join_repo_path(work_tree, &rel);

        match fs::symlink_metadata(&fs_path) {
            Ok(meta) => {
                if meta.is_dir() {
                    if !options.recursive {
                        return Err(Error::Other(format!(
                            "'{}' is a directory (use -r to recurse)",
                            String::from_utf8_lossy(&rel)
                        )));
                    }
                    // Recursive expansion was already done in `resolve_update_index_targets`,
                    // so a remaining dir here is either empty or a nested git repo.
                    continue;
                }
                if !in_index && !options.add {
                    return Err(Error::PathNotFound(format!(
                        "'{}': cannot add to the index - missing --add option?",
                        String::from_utf8_lossy(&rel)
                    )));
                }
                let Some(mode) = canonical_mode_from_metadata(&meta) else {
                    return Err(Error::Other(format!(
                        "unsupported file type for '{}'",
                        String::from_utf8_lossy(&rel)
                    )));
                };
                if !options.dry_run {
                    let bytes = read_worktree_blob_bytes(&fs_path, mode)?;
                    let oid = odb.write(ObjectKind::Blob, &bytes)?;
                    let stat = StatData::from_metadata(&meta);
                    let mut flags = index
                        .get(&rel, 0)
                        .map(|e| *e.flags())
                        .unwrap_or_else(EntryFlags::new);
                    flags.set_intent_to_add(false);
                    if let Some(au) = options.assume_unchanged {
                        flags.set_assume_unchanged(au);
                    }
                    if let Some(sw) = options.skip_worktree {
                        flags.set_skip_worktree(sw);
                    }
                    clear_df_conflicts_for_file(index, &rel);
                    index.remove(&rel, None);
                    let mut entry = IndexEntry::new(stat, mode, oid, 0, rel, flags);
                    entry.mark_up_to_date();
                    index.insert(entry);
                }
            }
            Err(e) if is_missing_io_error(&e) => {
                if options.remove {
                    if !options.dry_run {
                        index.remove(&rel, None);
                    }
                } else {
                    return Err(Error::PathNotFound(format!(
                        "'{}' does not exist and --remove not passed",
                        String::from_utf8_lossy(&rel)
                    )));
                }
            }
            Err(e) => return Err(Error::Io(e)),
        }
    }

    Ok(())
}

fn parse_cacheinfo_spec(spec: &str) -> Result<(u32, ObjectId, Vec<u8>)> {
    // Accept `<mode>,<sha1>,<path>` or `<mode> <sha1> <path>`.
    // Be careful with paths containing commas: detect comma syntax only when the first
    // delimiter is a comma (i.e. mode followed immediately by `,`).
    let first_comma = spec.find(',');
    let first_ws = spec.find(char::is_whitespace);
    let use_comma = match (first_comma, first_ws) {
        (Some(c), Some(w)) => c < w,
        (Some(_), None) => true,
        _ => false,
    };
    let parts: Vec<&str> = if use_comma {
        spec.splitn(3, ',').collect()
    } else {
        let mut iter = spec.splitn(3, char::is_whitespace);
        let p0 = iter.next().unwrap_or("");
        let rest = iter.next().map(|s| s.trim_start()).unwrap_or("");
        let tail = iter.next();
        if let Some(p2) = tail {
            vec![p0, rest, p2.trim_start()]
        } else {
            vec![p0]
        }
    };
    if parts.len() != 3 {
        return Err(Error::Other(format!(
            "invalid --cacheinfo format '{}': expected <mode>,<sha1>,<path>",
            spec
        )));
    }
    let mode = u32::from_str_radix(parts[0].trim(), 8)
        .map_err(|_| Error::Other(format!("invalid octal mode '{}' in --cacheinfo", parts[0])))?;
    if !matches!(mode, 0o100644 | 0o100755 | 0o120000 | 0o160000) {
        return Err(Error::Other(format!(
            "unsupported file mode {:o} in --cacheinfo",
            mode
        )));
    }
    let oid = ObjectId::from_hex(parts[1].trim())
        .map_err(|e| Error::Other(format!("invalid object id in --cacheinfo: {}", e)))?;
    let rel = normalize_rel_path_raw(Path::new(parts[2]))?;
    if rel.is_empty() || is_dot_git_path(&rel) {
        return Err(Error::ProtectedPath(parts[2].to_string()));
    }
    Ok((mode, oid, rel))
}

fn resolve_update_index_targets(
    repo: &RepoPaths,
    index: &Index,
    paths: &[PathBuf],
    options: &UpdateIndexOptions,
    index_only_for_dirs: bool,
) -> Result<Vec<Vec<u8>>> {
    let mut out: BTreeSet<Vec<u8>> = BTreeSet::new();

    if paths.is_empty() {
        if let Some(ref ps) = options.pathspec {
            for e in index.entries() {
                if ps.matches(e.path(), false) {
                    out.insert(e.path().to_vec());
                }
            }
        }
        return Ok(out.into_iter().collect());
    }

    let rels = match repo.work_tree() {
        Some(wt) => normalize_input_paths(wt, paths)?,
        None => paths
            .iter()
            .map(|p| normalize_rel_path_raw(p))
            .collect::<Result<Vec<_>>>()?,
    };

    for rel in rels {
        if options.recursive {
            // Expand directory from index and (when not index-only) from worktree.
            let mut matched_dir = false;
            if let Some(wt) = repo.work_tree() {
                let fs_path = if rel.is_empty() {
                    wt.to_path_buf()
                } else {
                    join_repo_path(wt, &rel)
                };
                if fs::symlink_metadata(&fs_path)
                    .map(|m| m.is_dir())
                    .unwrap_or(false)
                {
                    matched_dir = true;
                    if !index_only_for_dirs {
                        collect_all_worktree_files(&fs_path, &rel, &options.pathspec, &mut out)?;
                    }
                }
            }
            for e in index.entries() {
                if rel.is_empty() || is_strict_descendant(e.path(), &rel) {
                    if matches_pathspec(&options.pathspec, e.path(), false) {
                        out.insert(e.path().to_vec());
                        matched_dir = true;
                    }
                }
            }
            if !matched_dir && !rel.is_empty() {
                out.insert(rel);
            }
        } else {
            out.insert(rel);
        }
    }

    Ok(out.into_iter().collect())
}

fn collect_all_worktree_files(
    dir_fs: &Path,
    rel_dir: &[u8],
    pathspec: &Option<Pathspec>,
    out: &mut BTreeSet<Vec<u8>>,
) -> Result<()> {
    let rd = match fs::read_dir(dir_fs) {
        Ok(r) => r,
        Err(e) if is_missing_io_error(&e) => return Ok(()),
        Err(e) => return Err(Error::Io(e)),
    };
    for ent in rd {
        let ent = ent?;
        let name = os_str_to_bytes(&ent.file_name());
        if name == b".git" || name == b"." || name == b".." {
            continue;
        }
        let ft = ent.file_type()?;
        let child_rel = join_rel(rel_dir, &name);
        if ft.is_dir() {
            if !is_nested_git_dir(&ent.path()) && matches_pathspec_prefix(pathspec, &child_rel) {
                collect_all_worktree_files(&ent.path(), &child_rel, pathspec, out)?;
            }
        } else if matches_pathspec(pathspec, &child_rel, false) {
            out.insert(child_rel);
        }
    }
    Ok(())
}

// ===========================================================================
// 7. read_tree_into (`git read-tree`, including safe `-u` worktree update)
// ===========================================================================

/// Reads tree(s) into `index` via [`Index::read_tree`].
///
/// When `options.update_worktree` (`-u`) is set, callers with a working tree can invoke
/// [`read_tree_into_worktree`] (or pass a `work_tree` directly) to materialize added/changed
/// stage-0 entries and remove deleted entries safely. `read_tree_into` preserves the exact
/// public 3-argument signature required by the crate interface and derives the worktree when
/// `options.update_worktree` is set from `odb`'s repository parent if available (i.e.
/// `<work_tree>/.git/objects`), failing safely on dirty/untracked collisions unless
/// `options.reset` is set.
pub fn read_tree_into(odb: &Odb, index: &mut Index, options: &ReadTreeOptions) -> Result<()> {
    let work_tree = if options.update_worktree {
        infer_work_tree_from_odb(odb)
    } else {
        None
    };
    read_tree_into_with_worktree(odb, index, work_tree.as_deref(), options)
}

/// Like [`read_tree_into`], accepting an explicit working tree path for `-u` materialization
/// (supporting non-standard `GIT_DIR` / linked worktrees where `odb` is not under `<wt>/.git`).
pub fn read_tree_into_worktree(
    repo: &RepoPaths,
    odb: &Odb,
    index: &mut Index,
    options: &ReadTreeOptions,
) -> Result<()> {
    let wt = if options.update_worktree {
        Some(require_work_tree(repo)?)
    } else {
        None
    };
    read_tree_into_with_worktree(odb, index, wt, options)
}

fn read_tree_into_with_worktree(
    odb: &Odb,
    index: &mut Index,
    work_tree: Option<&Path>,
    options: &ReadTreeOptions,
) -> Result<()> {
    if !options.update_worktree {
        return index.read_tree(odb, options);
    }

    let Some(wt) = work_tree else {
        return Err(Error::Other(
            "read-tree -u requires a working tree".into(),
        ));
    };

    // Snapshot pre-merge stage-0 index entries so we can compute exact worktree deltas
    // and roll back index cleanly if worktree safety checks fail.
    let old_entries: BTreeMap<Vec<u8>, IndexEntry> = index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| (e.path().to_vec(), e.clone()))
        .collect();
    let old_mtime = index.mtime_secs();
    let old_nsecs = index.mtime_nsecs();

    let mut next_index = index.clone();
    next_index.read_tree(odb, options)?;

    let new_stage0: BTreeMap<Vec<u8>, IndexEntry> = next_index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| (e.path().to_vec(), e.clone()))
        .collect();
    let unmerged_set: HashSet<Vec<u8>> = next_index
        .entries()
        .iter()
        .filter(|e| e.stage() != 0)
        .map(|e| e.path().to_vec())
        .collect();

    // Determine deletions (was in old stage-0, no longer present at stage-0 or unmerged)
    // and updates/additions (new stage-0 entry differs from old stage-0 entry, or newly added).
    let mut to_remove: Vec<Vec<u8>> = Vec::new();
    for (path, _) in &old_entries {
        if !new_stage0.contains_key(path) && !unmerged_set.contains(path) {
            to_remove.push(path.clone());
        }
    }

    let is_one_way_reset = options.trees.len() == 1 && options.reset && options.prefix.is_none();

    let mut to_checkout: Vec<Vec<u8>> = Vec::new();
    for (path, new_e) in &new_stage0 {
        let old_e = old_entries.get(path);
        let unchanged =
            old_e.map_or(false, |oe| oe.id() == new_e.id() && oe.mode() == new_e.mode());
        if !unchanged {
            to_checkout.push(path.clone());
        } else if is_one_way_reset {
            // 1-way `read-tree --reset -u <tree>`: overwrite any dirty/missing/type-changed
            // worktree file, and carry over cached `StatData` for clean files so they are neither
            // rewritten nor left smudged.
            if let Some(oe) = old_e {
                let mut probe = oe.clone();
                let (wt_change, _) = Index::check_entry_worktree(
                    &mut probe,
                    wt,
                    old_mtime,
                    old_nsecs,
                    true,
                    false,
                )?;
                if wt_change != WorktreeEntryChange::Clean {
                    to_checkout.push(path.clone());
                } else if let Some(ne) = next_index.get_mut(path, 0) {
                    ne.set_stat(*probe.stat());
                    if probe.is_up_to_date() {
                        ne.mark_up_to_date();
                    }
                }
            } else {
                to_checkout.push(path.clone());
            }
        } else if !fs::symlink_metadata(join_repo_path(wt, path)).is_ok() && options.reset {
            to_checkout.push(path.clone());
        } else if let Some(oe) = old_e {
            // Preserve cached `StatData` when `next_index` created a zero-stat entry for an
            // unchanged path (e.g. `--prefix` with `--reset`).
            if let Some(ne) = next_index.get_mut(path, 0) {
                if ne.stat().is_zero() && !oe.stat().is_zero() {
                    ne.set_stat(*oe.stat());
                }
            }
        }
    }

    // Safety validation before touching disk (unless `options.reset`).
    if !options.reset {
        // 1. Refuse removing a worktree file with local modifications.
        for path in &to_remove {
            if let Some(old_e) = old_entries.get(path) {
                let mut probe = old_e.clone();
                let (wt_change, _) = Index::check_entry_worktree(
                    &mut probe,
                    wt,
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
                        "local changes to '{}' would be overwritten by read-tree -u",
                        String::from_utf8_lossy(path)
                    )));
                }
            }
        }

        // 2. Refuse overwriting a dirty tracked file or untracked file at a checkout target.
        for path in &to_checkout {
            let fs_path = join_repo_path(wt, path);
            if let Some(old_e) = old_entries.get(path) {
                let mut probe = old_e.clone();
                let (wt_change, _) = Index::check_entry_worktree(
                    &mut probe,
                    wt,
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
                        "local changes to '{}' would be overwritten by read-tree -u",
                        String::from_utf8_lossy(path)
                    )));
                }
            } else if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                if !meta.is_dir() {
                    // Untracked file in the way: allow only if its content already matches target blob.
                    let target_e = &new_stage0[path];
                    let matches_target = canonical_mode_from_metadata(&meta)
                        == Some(target_e.mode())
                        && crate::index::worktree_content_matches_oid(
                            &fs_path,
                            target_e.mode(),
                            target_e.id(),
                        )
                        .unwrap_or(false);
                    if !matches_target {
                        return Err(Error::ProtectedPath(format!(
                            "untracked working tree file '{}' would be overwritten",
                            String::from_utf8_lossy(path)
                        )));
                    }
                } else if !new_stage0[path].is_gitlink() {
                    // Non-empty untracked directory obstructing a file target (not being cleared by removals).
                    let removed_set: HashSet<&[u8]> =
                        to_remove.iter().map(|p| p.as_slice()).collect();
                    if dir_has_unremoved_files(wt, path, &removed_set) {
                        return Err(Error::ProtectedPath(format!(
                            "untracked working tree directory '{}' would be overwritten",
                            String::from_utf8_lossy(path)
                        )));
                    }
                }
            }
        }
        // Also check ancestor path components for untracked files obstructing a new directory.
        for path in &to_checkout {
            for (i, &b) in path.iter().enumerate() {
                if b == b'/' {
                    let anc = &path[..i];
                    if !old_entries.contains_key(anc) {
                        let anc_fs = join_repo_path(wt, anc);
                        if let Ok(meta) = fs::symlink_metadata(&anc_fs) {
                            if !meta.is_dir() {
                                return Err(Error::ProtectedPath(format!(
                                    "untracked working tree file '{}' blocks directory creation",
                                    String::from_utf8_lossy(anc)
                                )));
                            }
                        }
                    }
                }
            }
        }
    }

    // Apply removals first (frees paths for D/F transitions).
    for path in &to_remove {
        let fs_path = join_repo_path(wt, path);
        match fs::symlink_metadata(&fs_path) {
            Ok(meta) => {
                if meta.is_dir() {
                    let _ = fs::remove_dir(&fs_path);
                } else {
                    fs::remove_file(&fs_path)?;
                }
                prune_empty_parent_dirs(wt, &fs_path);
            }
            Err(e) if is_missing_io_error(&e) => {}
            Err(e) => return Err(Error::Io(e)),
        }
    }

    // Materialize added/updated stage-0 entries and update their cached StatData in `next_index`.
    for path in &to_checkout {
        let entry = new_stage0[path].clone();
        let fs_path = join_repo_path(wt, path);

        // If `reset` and an obstructing file exists along an ancestor directory, remove it.
        if options.reset {
            clear_obstructing_ancestors(wt, path)?;
            if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                if meta.is_dir() && !entry.is_gitlink() {
                    fs::remove_dir_all(&fs_path)?;
                }
            }
        }

        if entry.is_gitlink() {
            fs::create_dir_all(&fs_path)?;
            if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                if let Some(e) = next_index.get_mut(path, 0) {
                    e.set_stat(StatData::from_metadata(&meta));
                    e.mark_up_to_date();
                }
            }
            continue;
        }

        let obj = odb
            .read(entry.id())?
            .ok_or_else(|| Error::Other(format!("missing blob {}", entry.id())))?;
        if obj.kind() != ObjectKind::Blob {
            return Err(Error::Other(format!(
                "expected blob for {}, got {:?}",
                entry.path_lossy(),
                obj.kind()
            )));
        }

        if let Some(parent) = fs_path.parent() {
            fs::create_dir_all(parent)?;
        }

        // Remove any existing file/symlink or now-empty dir at destination before creating.
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if meta.is_dir() {
                remove_empty_dir_tree(&fs_path)?;
            } else {
                fs::remove_file(&fs_path)?;
            }
        }

        write_worktree_entry_from_blob(&fs_path, entry.mode(), obj.data())?;
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if let Some(e) = next_index.get_mut(path, 0) {
                e.set_stat(StatData::from_metadata(&meta));
                e.mark_up_to_date();
            }
        }
    }

    *index = next_index;
    Ok(())
}

fn infer_work_tree_from_odb(odb: &Odb) -> Option<PathBuf> {
    let obj_dir = odb.objects_dir();
    let git_dir = obj_dir.parent()?;
    if git_dir.file_name().and_then(|n| n.to_str()) == Some(".git") {
        git_dir.parent().map(|p| p.to_path_buf())
    } else {
        None
    }
}

fn dir_has_unremoved_files(wt: &Path, rel_dir: &[u8], to_remove: &HashSet<&[u8]>) -> bool {
    let dir_fs = join_repo_path(wt, rel_dir);
    let Ok(rd) = fs::read_dir(&dir_fs) else {
        return false;
    };
    for ent in rd.flatten() {
        let name = os_str_to_bytes(&ent.file_name());
        if name == b".git" || name == b"." || name == b".." {
            continue;
        }
        let child_rel = join_rel(rel_dir, &name);
        if let Ok(ft) = ent.file_type() {
            if ft.is_dir() {
                if dir_has_unremoved_files(wt, &child_rel, to_remove) {
                    return true;
                }
            } else if !to_remove.contains(child_rel.as_slice()) {
                return true;
            }
        }
    }
    false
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

/// Removes a directory and any nested empty subdirectories (refusing if any non-directory file exists).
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

// ===========================================================================
// Shared helpers
// ===========================================================================

fn require_work_tree(repo: &RepoPaths) -> Result<&Path> {
    repo.work_tree()
        .ok_or_else(|| Error::Other("this operation must be run in a work tree".into()))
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

fn bytes_to_pathbuf(b: &[u8]) -> PathBuf {
    #[cfg(unix)]
    {
        PathBuf::from(std::ffi::OsStr::from_bytes(b))
    }
    #[cfg(not(unix))]
    {
        PathBuf::from(String::from_utf8_lossy(b).into_owned())
    }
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

fn path_basename(rel: &[u8]) -> &[u8] {
    match rel.iter().rposition(|&b| b == b'/') {
        Some(pos) => &rel[pos + 1..],
        None => rel,
    }
}

fn is_under_prefix(path: &[u8], prefix: &[u8]) -> bool {
    if prefix.is_empty() {
        return true;
    }
    path == prefix || is_strict_descendant(path, prefix)
}

fn is_strict_descendant(path: &[u8], dir: &[u8]) -> bool {
    path.len() > dir.len() && path.starts_with(dir) && path[dir.len()] == b'/'
}

fn is_dot_git_path(rel: &[u8]) -> bool {
    rel.split(|&b| b == b'/').any(|comp| comp == b".git")
}

fn read_worktree_blob_bytes(fs_path: &Path, mode: u32) -> Result<Vec<u8>> {
    if mode == 0o120000 {
        let target = fs::read_link(fs_path)?;
        Ok(os_str_to_bytes(target.as_os_str()))
    } else {
        Ok(fs::read(fs_path)?)
    }
}

fn collect_unique_index_paths(index: &Index) -> Vec<Vec<u8>> {
    let mut paths: Vec<Vec<u8>> = index.entries().iter().map(|e| e.path().to_vec()).collect();
    paths.dedup();
    paths
}

fn has_tracked_under_prefix(tracked: &HashSet<Vec<u8>>, prefix: &[u8]) -> bool {
    tracked.iter().any(|p| is_under_prefix(p, prefix))
}

fn has_tracked_descendant(sorted_paths: &[Vec<u8>], dir: &[u8]) -> bool {
    let mut prefix = Vec::with_capacity(dir.len() + 1);
    prefix.extend_from_slice(dir);
    prefix.push(b'/');
    let idx = sorted_paths.partition_point(|p| p.as_slice() < prefix.as_slice());
    sorted_paths
        .get(idx)
        .map_or(false, |p| p.starts_with(&prefix))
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
        // Strip work_tree prefix (try raw first, then canonicalized work_tree for macOS /var -> /private/var).
        if let Ok(stripped) = path.strip_prefix(work_tree) {
            return normalize_rel_path_raw(stripped);
        }
        if let (Ok(canon_wt), Ok(canon_p)) = (fs::canonicalize(work_tree), canonicalize_allow_missing(path)) {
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
    Ok(path.to_path_buf())
}

fn normalize_rel_path_raw(path: &Path) -> Result<Vec<u8>> {
    let mut comps: Vec<Vec<u8>> = Vec::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => {
                comps.push(os_str_to_bytes(seg));
            }
            Component::ParentDir => {
                if comps.pop().is_none() {
                    return Err(Error::ProtectedPath(format!(
                        "'{}' is outside repository",
                        path.display()
                    )));
                }
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(Error::ProtectedPath(format!(
                    "unexpected absolute path '{}'",
                    path.display()
                )));
            }
        }
    }
    let mut out = Vec::new();
    for (i, seg) in comps.iter().enumerate() {
        if i > 0 {
            out.push(b'/');
        }
        out.extend_from_slice(seg);
    }
    Ok(out)
}

fn build_effective_pathspec(
    work_tree: &Path,
    paths: &[PathBuf],
    explicit_ps: &Option<Pathspec>,
) -> Result<Option<Pathspec>> {
    if paths.is_empty() {
        return Ok(explicit_ps.clone());
    }
    let rels = normalize_input_paths(work_tree, paths)?;
    if rels.iter().any(|r| r.is_empty()) {
        return Ok(explicit_ps.clone());
    }
    let mut patterns: Vec<String> = rels
        .into_iter()
        .map(|r| String::from_utf8_lossy(&r).into_owned())
        .collect();
    if let Some(ps) = explicit_ps {
        patterns.extend(ps.patterns().iter().cloned());
    }
    Ok(Some(Pathspec::from_patterns(&patterns)?))
}

fn matches_pathspec(ps: &Option<Pathspec>, rel: &[u8], is_dir: bool) -> bool {
    match ps {
        Some(p) => p.matches(rel, is_dir),
        None => true,
    }
}

fn matches_pathspec_prefix(ps: &Option<Pathspec>, rel_dir: &[u8]) -> bool {
    match ps {
        Some(p) => p.matches_prefix(rel_dir),
        None => true,
    }
}

/// Loads root `.gitignore` and ancestor `.gitignore` files from `work_tree` down to `rel_dir`
/// (inclusive of `rel_dir`'s own `.gitignore` when `include_self == true`).
fn build_ignore_stack_for_dir(work_tree: &Path, rel_dir: &[u8], base: &IgnoreStack) -> IgnoreStack {
    let mut stack = base.clone();
    // Root `.gitignore`
    let root_gi = work_tree.join(".gitignore");
    if root_gi.is_file() {
        let _ = stack.add_file(Path::new(""), &root_gi);
    }
    if !rel_dir.is_empty() {
        for (i, &b) in rel_dir.iter().enumerate() {
            if b == b'/' {
                let anc = &rel_dir[..i];
                let gi = join_repo_path(work_tree, anc).join(".gitignore");
                if gi.is_file() {
                    let _ = stack.add_file(Path::new(&String::from_utf8_lossy(anc).into_owned()), &gi);
                }
            }
        }
        // Ancestor `.gitignore` at `rel_dir` itself is loaded by caller when recursing, so stop at parent here
        // unless checking `rel_dir` itself (for checking `rel_dir` itself, only parent `.gitignore`s apply).
    }
    stack
}

fn build_ignore_stack_for_parent(
    work_tree: &Path,
    rel_file: &[u8],
    base: &IgnoreStack,
) -> IgnoreStack {
    let mut stack = base.clone();
    let root_gi = work_tree.join(".gitignore");
    if root_gi.is_file() {
        let _ = stack.add_file(Path::new(""), &root_gi);
    }
    for (i, &b) in rel_file.iter().enumerate() {
        if b == b'/' {
            let anc = &rel_file[..i];
            let gi = join_repo_path(work_tree, anc).join(".gitignore");
            if gi.is_file() {
                let _ = stack.add_file(
                    Path::new(&String::from_utf8_lossy(anc).into_owned()),
                    &gi,
                );
            }
        }
    }
    stack
}

fn prune_empty_parent_dirs(work_tree: &Path, removed_fs_path: &Path) {
    let mut cur = removed_fs_path.parent();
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

/// Validates whether `dir` is a nested Git repository (valid `.git` dir with `HEAD`/`objects`/`refs`,
/// or `.git` file with `gitdir:` pointing to a valid gitdir).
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

fn is_valid_git_directory(git_dir: &Path) -> bool {
    let Ok(head_bytes) = fs::read(git_dir.join("HEAD")) else {
        return false;
    };
    let Ok(head_str) = std::str::from_utf8(&head_bytes) else {
        return false;
    };
    let s = head_str.trim();
    let head_ok = if let Some(rest) = s.strip_prefix("ref:") {
        !rest.trim().is_empty()
    } else {
        (s.len() == 40 || s.len() == 64) && s.bytes().all(|b| b.is_ascii_hexdigit())
    };
    if !head_ok || !git_dir.join("objects").is_dir() {
        return false;
    }
    if git_dir.join("refs").is_dir() {
        return true;
    }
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
    false
}

/// Fast O(1) lookup set of tracked files, ancestor directories, and 160000 gitlinks.
struct TrackedPaths {
    files: HashSet<Vec<u8>>,
    dirs: HashSet<Vec<u8>>,
    gitlinks: HashSet<Vec<u8>>,
}

impl TrackedPaths {
    fn from_index(index: &Index) -> Self {
        let mut files = HashSet::with_capacity(index.entries().len());
        let mut dirs = HashSet::new();
        let mut gitlinks = HashSet::new();
        for e in index.entries() {
            let p = e.path();
            if e.is_gitlink() {
                gitlinks.insert(p.to_vec());
            } else {
                files.insert(p.to_vec());
            }
            for (i, &b) in p.iter().enumerate() {
                if b == b'/' {
                    dirs.insert(p[..i].to_vec());
                }
            }
        }
        TrackedPaths {
            files,
            dirs,
            gitlinks,
        }
    }

    fn contains_file(&self, rel: &[u8]) -> bool {
        self.files.contains(rel)
    }

    fn contains_dir(&self, rel: &[u8]) -> bool {
        self.dirs.contains(rel)
    }

    fn is_gitlink(&self, rel: &[u8]) -> bool {
        self.gitlinks.contains(rel)
    }
}

/// Best-effort loader of `HEAD`'s tree as a flat map `path -> (octal_mode, oid)`.
/// Used by `remove_paths` to enforce Git's safety rule comparing index vs HEAD.
fn load_head_tree_map(repo: &RepoPaths) -> BTreeMap<Vec<u8>, (u32, ObjectId)> {
    let mut map = BTreeMap::new();
    let Ok(refs) = RefStore::open(repo) else {
        return map;
    };
    let Ok(Some(head_oid)) = refs.resolve("HEAD") else {
        return map;
    };
    let Ok(odb) = Odb::open(&repo.object_dir()) else {
        return map;
    };
    let Ok(Some(commit_obj)) = odb.read(&head_oid) else {
        return map;
    };
    if commit_obj.kind() != ObjectKind::Commit {
        return map;
    }
    let Ok(commit) = rgit_object::Commit::parse(commit_obj.data()) else {
        return map;
    };
    let mut stack: Vec<(ObjectId, Vec<u8>)> = vec![(*commit.tree(), Vec::new())];
    while let Some((tree_id, prefix)) = stack.pop() {
        let Ok(Some(obj)) = odb.read(&tree_id) else {
            continue;
        };
        if obj.kind() != ObjectKind::Tree {
            continue;
        }
        let Ok(tree) = Tree::parse(obj.data()) else {
            continue;
        };
        for entry in tree.entries() {
            let full = join_rel(&prefix, entry.name());
            if entry.mode() == FileMode::Tree {
                stack.push((*entry.id(), full));
            } else {
                map.insert(full, (entry.mode().to_octal(), *entry.id()));
            }
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::IndexWriteOptions;
    use rgit_object::{Commit, Signature, Timestamp};
    use rgit_refs_config::{RefName, RefStore};
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestRepo {
        root: PathBuf,
        repo: RepoPaths,
        odb: Odb,
    }

    impl TestRepo {
        fn new(tag: &str) -> Self {
            let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "rgit-ops-test-{}-{}-{}",
                std::process::id(),
                tag,
                n
            ));
            let _ = fs::remove_dir_all(&root);
            let git_dir = root.join(".git");
            fs::create_dir_all(git_dir.join("objects")).unwrap();
            fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
            fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();
            let repo = RepoPaths::from_parts(&git_dir, &git_dir, Some(root.clone()), false);
            let odb = Odb::open(&repo.object_dir()).unwrap();
            TestRepo { root, repo, odb }
        }

        fn write_file(&self, rel: &str, content: &[u8]) {
            let p = self.root.join(rel);
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(&p, content).unwrap();
        }

        #[cfg(unix)]
        fn set_executable(&self, rel: &str) {
            let p = self.root.join(rel);
            fs::set_permissions(&p, fs::Permissions::from_mode(0o755)).unwrap();
        }

        #[cfg(unix)]
        fn create_symlink(&self, rel: &str, target: &str) {
            let p = self.root.join(rel);
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            symlink(target, &p).unwrap();
        }

        fn create_nested_repo(&self, rel: &str) {
            let sub_git = self.root.join(rel).join(".git");
            fs::create_dir_all(sub_git.join("objects")).unwrap();
            fs::create_dir_all(sub_git.join("refs/heads")).unwrap();
            fs::write(sub_git.join("HEAD"), b"ref: refs/heads/main\n").unwrap();
            self.write_file(&format!("{}/inner.txt", rel), b"inner\n");
        }

        fn commit_index(&self, index: &Index, msg: &str) -> ObjectId {
            let tree_id = index.write_tree(&self.odb).unwrap();
            let refs = RefStore::open(&self.repo).unwrap();
            let parents: Vec<ObjectId> = refs.resolve("HEAD").unwrap().into_iter().collect();
            let sig = Signature::new("Test", "test@example.com", Timestamp::new(1_700_000_000, 0));
            let commit = Commit::new(
                tree_id,
                parents,
                sig.clone(),
                sig,
                Vec::new(),
                msg,
            );
            let commit_id = self.odb.write(ObjectKind::Commit, &commit.serialize()).unwrap();
            let ref_name = RefName::new("refs/heads/main").unwrap();
            refs.update(&ref_name, &commit_id, None, None).unwrap();
            commit_id
        }
    }

    impl Drop for TestRepo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    // -----------------------------------------------------------------------
    // 1. add_paths tests
    // -----------------------------------------------------------------------

    #[test]
    fn add_paths_normal_all_update_intent_to_add_ignore_removal_and_force() {
        let tr = TestRepo::new("add-core");
        tr.write_file(".gitignore", b"*.ign\nignored_dir/\n");
        tr.write_file("a.txt", b"hello a\n");
        tr.write_file("sub/b.txt", b"hello b\n");
        tr.write_file("skip.ign", b"ignored\n");
        tr.write_file("ignored_dir/x.txt", b"inside ignored dir\n");
        #[cfg(unix)]
        {
            tr.write_file("run.sh", b"#!/bin/sh\necho hi\n");
            tr.set_executable("run.sh");
            tr.create_symlink("sym", "a.txt");
        }

        let mut idx = Index::new();
        let ignore = IgnoreStack::new();

        // Adding an ignored file explicitly without -f must fail with ProtectedPath.
        let err = add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[PathBuf::from("skip.ign")],
            &AddOptions::default(),
        )
        .expect_err("ignored file must be refused without -f");
        assert!(matches!(err, Error::ProtectedPath(_)));
        assert!(idx.get(b"skip.ign", 0).is_none());

        // Adding an ignored file with -f succeeds.
        let forced = add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[PathBuf::from("skip.ign")],
            &AddOptions {
                force: true,
                ..Default::default()
            },
        )
        .expect("force add ignored");
        assert_eq!(forced, vec![b"skip.ign".to_vec()]);
        assert!(idx.get(b"skip.ign", 0).is_some());

        // Normal directory add stages non-ignored files, preserves executable bit and symlink,
        // and skips ignored_dir/.
        let staged = add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[PathBuf::from(".")],
            &AddOptions::default(),
        )
        .expect("add .");
        assert!(staged.contains(&b"a.txt".to_vec()));
        assert!(staged.contains(&b"sub/b.txt".to_vec()));
        assert!(idx.get(b"ignored_dir/x.txt", 0).is_none());
        #[cfg(unix)]
        {
            assert_eq!(idx.get(b"run.sh", 0).unwrap().mode(), 0o100755);
            let sym_e = idx.get(b"sym", 0).unwrap();
            assert_eq!(sym_e.mode(), 0o120000);
            assert_eq!(*sym_e.id(), hash_object(ObjectKind::Blob, b"a.txt"));
        }

        // `-N` (intent-to-add) records empty blob + intent_to_add extended flag, leaving tracked files untouched.
        tr.write_file("new_ita.txt", b"future content\n");
        let ita_added = add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[PathBuf::from("new_ita.txt"), PathBuf::from("a.txt")],
            &AddOptions {
                intent_to_add: true,
                ..Default::default()
            },
        )
        .expect("add -N");
        assert_eq!(ita_added, vec![b"new_ita.txt".to_vec()]);
        let ita_e = idx.get(b"new_ita.txt", 0).unwrap();
        assert!(ita_e.flags().intent_to_add());
        assert_eq!(*ita_e.id(), empty_blob_id());

        // Now modify `a.txt`, delete `sub/b.txt`, and create untracked `untracked.txt`.
        tr.write_file("a.txt", b"hello a v2\n");
        fs::remove_file(tr.root.join("sub/b.txt")).unwrap();
        tr.write_file("untracked.txt", b"brand new\n");

        // `-u --ignore-removal`: updates `a.txt` (and stages `new_ita.txt` content), does NOT remove `sub/b.txt`, does NOT add `untracked.txt`.
        let u_no_rm = add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[],
            &AddOptions {
                update_only: true,
                ignore_removal: true,
                ..Default::default()
            },
        )
        .expect("add -u --ignore-removal");
        assert!(u_no_rm.contains(&b"a.txt".to_vec()));
        assert!(idx.get(b"sub/b.txt", 0).is_some());
        assert!(idx.get(b"untracked.txt", 0).is_none());
        assert!(!idx.get(b"new_ita.txt", 0).unwrap().flags().intent_to_add());

        // `-u` (without `--ignore-removal`): removes deleted `sub/b.txt`, still ignores `untracked.txt`.
        let u_rm = add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[],
            &AddOptions {
                update_only: true,
                ..Default::default()
            },
        )
        .expect("add -u");
        assert_eq!(u_rm, vec![b"sub/b.txt".to_vec()]);
        assert!(idx.get(b"sub/b.txt", 0).is_none());
        assert!(idx.get(b"untracked.txt", 0).is_none());

        // `-A`: stages `untracked.txt` and any remaining deletions across whole repo.
        let all_res = add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[],
            &AddOptions {
                all: true,
                ..Default::default()
            },
        )
        .expect("add -A");
        assert!(all_res.contains(&b"untracked.txt".to_vec()));
        assert!(idx.get(b"untracked.txt", 0).is_some());
    }

    #[test]
    fn add_paths_resolves_conflicts_and_handles_df_transitions_and_refresh() {
        let tr = TestRepo::new("add-conflict-df");
        tr.write_file("conflict.txt", b"resolved!\n");

        let mut idx = Index::new();
        let id1 = tr.odb.write(ObjectKind::Blob, b"base\n").unwrap();
        let id2 = tr.odb.write(ObjectKind::Blob, b"ours\n").unwrap();
        let id3 = tr.odb.write(ObjectKind::Blob, b"theirs\n").unwrap();
        idx.insert(IndexEntry::new(StatData::default(), 0o100644, id1, 1, b"conflict.txt".to_vec(), EntryFlags::new()));
        idx.insert(IndexEntry::new(StatData::default(), 0o100644, id2, 2, b"conflict.txt".to_vec(), EntryFlags::new()));
        idx.insert(IndexEntry::new(StatData::default(), 0o100644, id3, 3, b"conflict.txt".to_vec(), EntryFlags::new()));
        assert!(idx.has_conflicts());

        let ignore = IgnoreStack::new();
        add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[PathBuf::from("conflict.txt")],
            &AddOptions::default(),
        )
        .expect("resolve conflict");
        assert!(!idx.has_conflicts());
        assert_eq!(
            *idx.get(b"conflict.txt", 0).unwrap().id(),
            hash_object(ObjectKind::Blob, b"resolved!\n")
        );

        // D/F transition: file `node` -> directory `node/child.txt` -> back to file `node`.
        tr.write_file("node", b"file node\n");
        add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[PathBuf::from("node")],
            &AddOptions::default(),
        )
        .unwrap();
        assert!(idx.get(b"node", 0).is_some());

        fs::remove_file(tr.root.join("node")).unwrap();
        tr.write_file("node/child.txt", b"child\n");
        add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[PathBuf::from("node/child.txt")],
            &AddOptions::default(),
        )
        .unwrap();
        assert!(idx.get(b"node", 0).is_none());
        assert!(idx.get(b"node/child.txt", 0).is_some());

        fs::remove_dir_all(tr.root.join("node")).unwrap();
        tr.write_file("node", b"back to file\n");
        add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[PathBuf::from("node")],
            &AddOptions::default(),
        )
        .unwrap();
        assert!(idx.get(b"node/child.txt", 0).is_none());
        assert!(idx.get(b"node", 0).is_some());

        // `--refresh` updates smudged stat without changing OID.
        idx.get_mut(b"node", 0).unwrap().set_stat(StatData::default());
        let refreshed = add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[],
            &AddOptions {
                refresh_only: true,
                ..Default::default()
            },
        )
        .expect("add --refresh");
        assert_eq!(refreshed, vec![b"node".to_vec()]);
        assert!(!idx.get(b"node", 0).unwrap().stat().is_zero());
    }

    // -----------------------------------------------------------------------
    // 2. remove_paths tests
    // -----------------------------------------------------------------------

    #[test]
    fn remove_paths_cached_recursive_empty_dir_prune_ignore_unmatch_and_dirty_guard() {
        let tr = TestRepo::new("rm");
        tr.write_file("a.txt", b"a\n");
        tr.write_file("dir/sub/b.txt", b"b\n");
        tr.write_file("dirty.txt", b"clean\n");
        tr.write_file("staged.txt", b"v1\n");

        let mut idx = Index::new();
        let ignore = IgnoreStack::new();
        add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[PathBuf::from(".")],
            &AddOptions::default(),
        )
        .unwrap();
        tr.commit_index(&idx, "init");

        // Modify `dirty.txt` in worktree only; stage a change to `staged.txt`.
        tr.write_file("dirty.txt", b"modified in worktree\n");
        tr.write_file("staged.txt", b"v2 staged\n");
        add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[PathBuf::from("staged.txt")],
            &AddOptions::default(),
        )
        .unwrap();

        // Removing unmatched path fails without --ignore-unmatch, succeeds empty with it.
        assert!(matches!(
            remove_paths(
                &tr.repo,
                &mut idx,
                &[PathBuf::from("nope.txt")],
                &RemoveOptions::default(),
            ),
            Err(Error::PathNotFound(_))
        ));
        assert!(remove_paths(
            &tr.repo,
            &mut idx,
            &[PathBuf::from("nope.txt")],
            &RemoveOptions {
                ignore_unmatch: true,
                ..Default::default()
            },
        )
        .unwrap()
        .is_empty());

        // Directory without `-r` must fail.
        assert!(remove_paths(
            &tr.repo,
            &mut idx,
            &[PathBuf::from("dir")],
            &RemoveOptions::default(),
        )
        .is_err());

        // Dirty worktree file refuses removal without force (`keep_worktree` == force flag).
        assert!(matches!(
            remove_paths(
                &tr.repo,
                &mut idx,
                &[PathBuf::from("dirty.txt")],
                &RemoveOptions::default(),
            ),
            Err(Error::ProtectedPath(_))
        ));

        // Staged file differing from HEAD refuses non-cached removal without force.
        assert!(matches!(
            remove_paths(
                &tr.repo,
                &mut idx,
                &[PathBuf::from("staged.txt")],
                &RemoveOptions::default(),
            ),
            Err(Error::ProtectedPath(_))
        ));

        // `--cached` on `staged.txt` (matches worktree even though differs from HEAD) SUCCEEDS and keeps file on disk!
        let rm_cached = remove_paths(
            &tr.repo,
            &mut idx,
            &[PathBuf::from("staged.txt")],
            &RemoveOptions {
                cached: true,
                ..Default::default()
            },
        )
        .expect("rm --cached when index == worktree");
        assert_eq!(rm_cached, vec![b"staged.txt".to_vec()]);
        assert!(idx.get(b"staged.txt", 0).is_none());
        assert!(tr.root.join("staged.txt").exists());

        // Recursive removal of clean `dir` deletes file AND prunes empty `dir/sub` and `dir`.
        let rm_dir = remove_paths(
            &tr.repo,
            &mut idx,
            &[PathBuf::from("dir")],
            &RemoveOptions {
                recursive: true,
                ..Default::default()
            },
        )
        .expect("rm -r dir");
        assert_eq!(rm_dir, vec![b"dir/sub/b.txt".to_vec()]);
        assert!(idx.get(b"dir/sub/b.txt", 0).is_none());
        assert!(!tr.root.join("dir").exists());

        // Forced removal (`keep_worktree: true` = force) removes `dirty.txt` from index and disk.
        let rm_force = remove_paths(
            &tr.repo,
            &mut idx,
            &[PathBuf::from("dirty.txt")],
            &RemoveOptions {
                keep_worktree: true,
                ..Default::default()
            },
        )
        .expect("forced rm");
        assert_eq!(rm_force, vec![b"dirty.txt".to_vec()]);
        assert!(idx.get(b"dirty.txt", 0).is_none());
        assert!(!tr.root.join("dirty.txt").exists());
    }

    // -----------------------------------------------------------------------
    // 3. move_paths tests
    // -----------------------------------------------------------------------

    #[test]
    fn move_paths_file_multi_dir_force_skip_errors_and_collisions() {
        let tr = TestRepo::new("mv");
        tr.write_file("a.txt", b"a\n");
        tr.write_file("b.txt", b"b\n");
        tr.write_file("c.txt", b"c\n");
        tr.write_file("dir/x.txt", b"x\n");
        tr.write_file("dir/sub/y.txt", b"y\n");
        tr.write_file("untracked.txt", b"u\n");
        fs::create_dir_all(tr.root.join("dest_dir")).unwrap();

        let mut idx = Index::new();
        let ignore = IgnoreStack::new();
        add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[
                PathBuf::from("a.txt"),
                PathBuf::from("b.txt"),
                PathBuf::from("c.txt"),
                PathBuf::from("dir"),
            ],
            &AddOptions::default(),
        )
        .unwrap();

        // File-to-file rename.
        let moved = move_paths(
            &tr.repo,
            &mut idx,
            &[PathBuf::from("a.txt")],
            Path::new("a_renamed.txt"),
            &MoveOptions::default(),
        )
        .expect("mv file-to-file");
        assert_eq!(moved, vec![(b"a.txt".to_vec(), b"a_renamed.txt".to_vec())]);
        assert!(!tr.root.join("a.txt").exists());
        assert_eq!(fs::read(tr.root.join("a_renamed.txt")).unwrap(), b"a\n");
        assert!(idx.get(b"a.txt", 0).is_none());
        assert!(idx.get(b"a_renamed.txt", 0).is_some());

        // Collision without `-f` must fail.
        assert!(matches!(
            move_paths(
                &tr.repo,
                &mut idx,
                &[PathBuf::from("a_renamed.txt")],
                Path::new("b.txt"),
                &MoveOptions::default(),
            ),
            Err(Error::ProtectedPath(_))
        ));

        // Collision with `-f` overwrites destination in worktree and index.
        let forced = move_paths(
            &tr.repo,
            &mut idx,
            &[PathBuf::from("a_renamed.txt")],
            Path::new("b.txt"),
            &MoveOptions {
                force: true,
                skip_errors: false,
            },
        )
        .expect("mv -f");
        assert_eq!(forced, vec![(b"a_renamed.txt".to_vec(), b"b.txt".to_vec())]);
        assert_eq!(fs::read(tr.root.join("b.txt")).unwrap(), b"a\n");
        assert_eq!(
            *idx.get(b"b.txt", 0).unwrap().id(),
            hash_object(ObjectKind::Blob, b"a\n")
        );

        // Multi-source to non-directory fails.
        assert!(move_paths(
            &tr.repo,
            &mut idx,
            &[PathBuf::from("b.txt"), PathBuf::from("c.txt")],
            Path::new("not_a_dir.txt"),
            &MoveOptions::default(),
        )
        .is_err());

        // Multi-source to existing directory with `-k` skips untracked source cleanly.
        let multi = move_paths(
            &tr.repo,
            &mut idx,
            &[
                PathBuf::from("b.txt"),
                PathBuf::from("untracked.txt"),
                PathBuf::from("c.txt"),
            ],
            Path::new("dest_dir"),
            &MoveOptions {
                force: false,
                skip_errors: true,
            },
        )
        .expect("mv multi -k");
        assert_eq!(
            multi,
            vec![
                (b"b.txt".to_vec(), b"dest_dir/b.txt".to_vec()),
                (b"c.txt".to_vec(), b"dest_dir/c.txt".to_vec()),
            ]
        );
        assert!(tr.root.join("dest_dir/b.txt").exists());
        assert!(tr.root.join("dest_dir/c.txt").exists());
        assert!(tr.root.join("untracked.txt").exists());

        // Directory-to-directory move updates all nested index entries.
        let dir_moved = move_paths(
            &tr.repo,
            &mut idx,
            &[PathBuf::from("dir")],
            Path::new("moved_dir"),
            &MoveOptions::default(),
        )
        .expect("mv dir");
        assert_eq!(
            dir_moved,
            vec![
                (b"dir/sub/y.txt".to_vec(), b"moved_dir/sub/y.txt".to_vec()),
                (b"dir/x.txt".to_vec(), b"moved_dir/x.txt".to_vec()),
            ]
        );
        assert!(!tr.root.join("dir").exists());
        assert!(tr.root.join("moved_dir/sub/y.txt").exists());
        assert!(idx.get(b"dir/x.txt", 0).is_none());
        assert!(idx.get(b"moved_dir/x.txt", 0).is_some());
        assert!(idx.get(b"moved_dir/sub/y.txt", 0).is_some());
    }

    // -----------------------------------------------------------------------
    // 4. clean_paths tests
    // -----------------------------------------------------------------------

    #[test]
    fn clean_paths_force_guard_dry_run_dirs_ignored_and_nested_git_protection() {
        let tr = TestRepo::new("clean");
        tr.write_file(".gitignore", b"*.ign\nign_dir/\n");
        tr.write_file("tracked.txt", b"keep\n");
        tr.write_file("untracked.txt", b"remove me\n");
        tr.write_file("junk.ign", b"ignored file\n");
        tr.write_file("ut_dir/inner.txt", b"dir file\n");
        tr.write_file("ign_dir/hidden.txt", b"ign dir file\n");
        tr.create_nested_repo("nested_repo");

        let mut idx = Index::new();
        let ignore = IgnoreStack::new();
        add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[PathBuf::from(".gitignore"), PathBuf::from("tracked.txt")],
            &AddOptions::default(),
        )
        .unwrap();

        // Refuses without force or dry-run.
        assert!(matches!(
            clean_paths(&tr.repo, &idx, &ignore, &CleanOptions::default()),
            Err(Error::ProtectedPath(_))
        ));

        // Dry run `-n -d`: lists untracked file and untracked dir, spares ignored and nested_repo, deletes nothing.
        let dry = clean_paths(
            &tr.repo,
            &idx,
            &ignore,
            &CleanOptions {
                directories: true,
                dry_run: true,
                ..Default::default()
            },
        )
        .expect("clean -n -d");
        assert_eq!(dry, vec![PathBuf::from("untracked.txt"), PathBuf::from("ut_dir")]);
        assert!(tr.root.join("untracked.txt").exists());
        assert!(tr.root.join("ut_dir/inner.txt").exists());

        // `-X -f -d`: removes ONLY ignored files/dirs (`ign_dir`, `junk.ign`), spares untracked & nested_repo.
        let only_ign = clean_paths(
            &tr.repo,
            &idx,
            &ignore,
            &CleanOptions {
                directories: true,
                only_ignored: true,
                force: true,
                ..Default::default()
            },
        )
        .expect("clean -X -f -d");
        assert_eq!(only_ign, vec![PathBuf::from("ign_dir"), PathBuf::from("junk.ign")]);
        assert!(!tr.root.join("junk.ign").exists());
        assert!(!tr.root.join("ign_dir").exists());
        assert!(tr.root.join("untracked.txt").exists());
        assert!(tr.root.join("nested_repo/inner.txt").exists());

        // Re-create ignored file and run `-x -f -d`: removes both untracked and ignored, STILL protects nested_repo & tracked.
        tr.write_file("again.ign", b"ign2\n");
        let all_clean = clean_paths(
            &tr.repo,
            &idx,
            &ignore,
            &CleanOptions {
                directories: true,
                remove_ignored: true,
                force: true,
                ..Default::default()
            },
        )
        .expect("clean -x -f -d");
        assert_eq!(
            all_clean,
            vec![
                PathBuf::from("again.ign"),
                PathBuf::from("untracked.txt"),
                PathBuf::from("ut_dir"),
            ]
        );
        assert!(!tr.root.join("again.ign").exists());
        assert!(!tr.root.join("untracked.txt").exists());
        assert!(!tr.root.join("ut_dir").exists());
        assert!(tr.root.join("tracked.txt").exists());
        assert!(tr.root.join("nested_repo/.git/HEAD").exists());
        assert!(tr.root.join("nested_repo/inner.txt").exists());
    }

    // -----------------------------------------------------------------------
    // 5. ls_files tests
    // -----------------------------------------------------------------------

    #[test]
    fn ls_files_all_modes_stage_directory_empty_dir_error_unmatch_and_pathspecs() {
        let tr = TestRepo::new("ls-files");
        tr.write_file(".gitignore", b"*.ign\n");
        tr.write_file("clean.txt", b"clean\n");
        tr.write_file("mod.txt", b"v1\n");
        tr.write_file("del.txt", b"gone\n");
        tr.write_file("sub/deep/u.txt", b"untracked\n");
        tr.write_file("x.ign", b"ignored\n");
        fs::create_dir_all(tr.root.join("empty_dir")).unwrap();

        let mut idx = Index::new();
        let ignore = IgnoreStack::new();
        add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[
                PathBuf::from(".gitignore"),
                PathBuf::from("clean.txt"),
                PathBuf::from("mod.txt"),
                PathBuf::from("del.txt"),
            ],
            &AddOptions::default(),
        )
        .unwrap();

        // Mutate worktree: modify `mod.txt`, delete `del.txt`.
        tr.write_file("mod.txt", b"v2 modified\n");
        fs::remove_file(tr.root.join("del.txt")).unwrap();

        // `--cached` (default)
        let cached = ls_files(&tr.repo, &idx, &ignore, &LsFilesOptions::default()).unwrap();
        assert_eq!(cached, vec![".gitignore", "clean.txt", "del.txt", "mod.txt"]);

        // `--stage`
        let staged = ls_files(
            &tr.repo,
            &idx,
            &ignore,
            &LsFilesOptions {
                stage: true,
                pathspec: Some(Pathspec::from_patterns(&["clean.txt".into()]).unwrap()),
                ..Default::default()
            },
        )
        .unwrap();
        let expected_oid = hash_object(ObjectKind::Blob, b"clean\n").to_hex();
        assert_eq!(staged, vec![format!("100644 {} 0\tclean.txt", expected_oid)]);

        // `--deleted`
        let deleted = ls_files(
            &tr.repo,
            &idx,
            &ignore,
            &LsFilesOptions {
                deleted: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(deleted, vec!["del.txt"]);

        // `--modified` (includes both modified and deleted tracked files, matching git)
        let modified = ls_files(
            &tr.repo,
            &idx,
            &ignore,
            &LsFilesOptions {
                modified: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(modified, vec!["del.txt", "mod.txt"]);

        // `--others` (without `--directory`)
        let others = ls_files(
            &tr.repo,
            &idx,
            &ignore,
            &LsFilesOptions {
                others: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(others, vec!["sub/deep/u.txt"]);

        // `--others --directory` includes `empty_dir/` and collapsed `sub/`
        let others_dir = ls_files(
            &tr.repo,
            &idx,
            &ignore,
            &LsFilesOptions {
                others: true,
                directory: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(others_dir, vec!["empty_dir/", "sub/"]);

        // `--others --directory --no-empty-directory` omits `empty_dir/`
        let others_no_empty = ls_files(
            &tr.repo,
            &idx,
            &ignore,
            &LsFilesOptions {
                others: true,
                directory: true,
                no_empty_directory: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(others_no_empty, vec!["sub/"]);

        // `--others --ignored` lists `x.ign`
        let ignored = ls_files(
            &tr.repo,
            &idx,
            &ignore,
            &LsFilesOptions {
                others: true,
                ignored: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(ignored, vec!["x.ign"]);

        // `--error-unmatch` fails when a pathspec pattern matches nothing.
        assert!(matches!(
            ls_files(
                &tr.repo,
                &idx,
                &ignore,
                &LsFilesOptions {
                    cached: true,
                    error_unmatch: true,
                    pathspec: Some(Pathspec::from_patterns(&["clean.txt".into(), "missing.txt".into()]).unwrap()),
                    ..Default::default()
                },
            ),
            Err(Error::PathNotFound(_))
        ));
    }

    // -----------------------------------------------------------------------
    // 6. update_index_entries tests
    // -----------------------------------------------------------------------

    #[test]
    fn update_index_entries_add_remove_cacheinfo_flags_refresh_recursive_and_dry_run() {
        let tr = TestRepo::new("update-index");
        tr.write_file("a.txt", b"alpha\n");
        tr.write_file("sub/b.txt", b"beta\n");

        let mut idx = Index::new();

        // Adding untracked path without `--add` fails.
        assert!(update_index_entries(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &[PathBuf::from("a.txt")],
            &UpdateIndexOptions::default(),
        )
        .is_err());

        // `--dry-run --add` does not mutate the index.
        update_index_entries(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &[PathBuf::from("a.txt")],
            &UpdateIndexOptions {
                add: true,
                dry_run: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(idx.entries().is_empty());

        // `--add -r` adds directory contents recursively.
        update_index_entries(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &[PathBuf::from("a.txt"), PathBuf::from("sub")],
            &UpdateIndexOptions {
                add: true,
                recursive: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(idx.get(b"a.txt", 0).is_some());
        assert!(idx.get(b"sub/b.txt", 0).is_some());

        // `--cacheinfo` inserts an entry directly by mode,oid,path.
        let blob_id = tr.odb.write(ObjectKind::Blob, b"from cacheinfo\n").unwrap();
        let spec = format!("100755,{},bin/tool.sh", blob_id.to_hex());
        update_index_entries(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &[PathBuf::from(spec)],
            &UpdateIndexOptions {
                cacheinfo: true,
                ..Default::default()
            },
        )
        .unwrap();
        let ci = idx.get(b"bin/tool.sh", 0).unwrap();
        assert_eq!(ci.mode(), 0o100755);
        assert_eq!(*ci.id(), blob_id);

        // `--assume-unchanged` & `--skip-worktree` toggle flags.
        update_index_entries(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &[PathBuf::from("a.txt")],
            &UpdateIndexOptions {
                assume_unchanged: Some(true),
                skip_worktree: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(idx.get(b"a.txt", 0).unwrap().flags().assume_unchanged());
        assert!(idx.get(b"a.txt", 0).unwrap().flags().skip_worktree());

        update_index_entries(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &[PathBuf::from("a.txt")],
            &UpdateIndexOptions {
                assume_unchanged: Some(false),
                skip_worktree: Some(false),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!idx.get(b"a.txt", 0).unwrap().flags().assume_unchanged());
        assert!(!idx.get(b"a.txt", 0).unwrap().flags().skip_worktree());

        // `--refresh` updates smudged stat cache.
        idx.get_mut(b"a.txt", 0).unwrap().set_stat(StatData::default());
        update_index_entries(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &[],
            &UpdateIndexOptions {
                refresh: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!idx.get(b"a.txt", 0).unwrap().stat().is_zero());

        // `--remove` removes a missing worktree file from index.
        fs::remove_file(tr.root.join("sub/b.txt")).unwrap();
        update_index_entries(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &[PathBuf::from("sub/b.txt")],
            &UpdateIndexOptions {
                remove: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(idx.get(b"sub/b.txt", 0).is_none());
    }

    // -----------------------------------------------------------------------
    // 7. read_tree_into (including `-u` safe worktree materialization) tests
    // -----------------------------------------------------------------------

    #[test]
    fn read_tree_into_updates_worktree_safely_and_protects_dirty_and_untracked_files() {
        let tr = TestRepo::new("read-tree-u");

        let b1 = tr.odb.write(ObjectKind::Blob, b"one\n").unwrap();
        let b2 = tr.odb.write(ObjectKind::Blob, b"two\n").unwrap();
        let b3 = tr.odb.write(ObjectKind::Blob, b"three\n").unwrap();
        let b_exec = tr.odb.write(ObjectKind::Blob, b"#!/bin/sh\n").unwrap();

        let build_tree = |items: &[(&str, u32, ObjectId)]| -> ObjectId {
            let mut tmp_idx = Index::new();
            for &(p, mode, id) in items {
                tmp_idx.insert(IndexEntry::new(
                    StatData::default(),
                    mode,
                    id,
                    0,
                    p.as_bytes().to_vec(),
                    EntryFlags::new(),
                ));
            }
            tmp_idx.write_tree(&tr.odb).unwrap()
        };

        let t1 = build_tree(&[
            ("keep.txt", 0o100644, b1),
            ("change.txt", 0o100644, b1),
            ("remove.txt", 0o100644, b1),
        ]);
        let t2 = build_tree(&[
            ("keep.txt", 0o100644, b1),
            ("change.txt", 0o100644, b2),
            ("added/run.sh", 0o100755, b_exec),
            ("new.txt", 0o100644, b3),
        ]);

        // Initial 1-way `read_tree_into` with `-u` materializes t1 into the worktree.
        let mut idx = Index::new();
        read_tree_into(
            &tr.odb,
            &mut idx,
            &ReadTreeOptions {
                merge: true,
                update_worktree: true,
                trees: vec![t1],
                ..Default::default()
            },
        )
        .expect("initial read-tree -u t1");
        assert_eq!(fs::read(tr.root.join("keep.txt")).unwrap(), b"one\n");
        assert_eq!(fs::read(tr.root.join("change.txt")).unwrap(), b"one\n");
        assert_eq!(fs::read(tr.root.join("remove.txt")).unwrap(), b"one\n");
        assert!(!idx.get(b"keep.txt", 0).unwrap().stat().is_zero());

        // Plant an untracked file colliding with `new.txt` -> 2-way `-u` MUST refuse cleanly without mutating index or disk!
        tr.write_file("new.txt", b"precious untracked\n");
        let err = read_tree_into(
            &tr.odb,
            &mut idx,
            &ReadTreeOptions {
                merge: true,
                update_worktree: true,
                trees: vec![t1, t2],
                ..Default::default()
            },
        )
        .expect_err("untracked collision must be refused");
        assert!(matches!(err, Error::ProtectedPath(_)));
        assert_eq!(fs::read(tr.root.join("new.txt")).unwrap(), b"precious untracked\n");
        assert!(tr.root.join("remove.txt").exists());
        assert_eq!(*idx.get(b"change.txt", 0).unwrap().id(), b1);

        // Remove untracked blocker, but dirty `change.txt` locally -> MUST refuse too.
        fs::remove_file(tr.root.join("new.txt")).unwrap();
        tr.write_file("change.txt", b"local dirty edit\n");
        assert!(matches!(
            read_tree_into(
                &tr.odb,
                &mut idx,
                &ReadTreeOptions {
                    merge: true,
                    update_worktree: true,
                    trees: vec![t1, t2],
                    ..Default::default()
                },
            ),
            Err(Error::ProtectedPath(_))
        ));

        // Restore `change.txt`, keep a local edit on `keep.txt` (which is unchanged between t1 and t2):
        // 2-way `-m -u` preserves untouched local edit on `keep.txt`, updates `change.txt`, adds `added/run.sh` + `new.txt`, and deletes `remove.txt`!
        tr.write_file("change.txt", b"one\n");
        tr.write_file("keep.txt", b"local edit preserved\n");
        read_tree_into(
            &tr.odb,
            &mut idx,
            &ReadTreeOptions {
                merge: true,
                update_worktree: true,
                trees: vec![t1, t2],
                ..Default::default()
            },
        )
        .expect("safe 2-way read-tree -m -u");

        assert_eq!(fs::read(tr.root.join("keep.txt")).unwrap(), b"local edit preserved\n");
        assert_eq!(fs::read(tr.root.join("change.txt")).unwrap(), b"two\n");
        assert_eq!(fs::read(tr.root.join("new.txt")).unwrap(), b"three\n");
        assert!(!tr.root.join("remove.txt").exists());
        #[cfg(unix)]
        {
            let mode = fs::symlink_metadata(tr.root.join("added/run.sh")).unwrap().mode();
            assert_eq!(mode & 0o111, 0o111);
        }

        // Write index to disk and confirm round-trip parses cleanly.
        idx.write(&tr.repo.index_path(), &IndexWriteOptions::default()).unwrap();
        let reloaded = Index::read(&tr.repo.index_path()).unwrap();
        assert_eq!(reloaded.entries().len(), 4);
    }

    #[test]
    fn edge_cases_atomic_add_cached_rm_ls_files_combined_clean_pathspec_and_read_tree_df_reset() {
        // 1. Atomic `add_paths`: when an explicit list contains a valid file AND an ignored file,
        //    refusing without `-f` leaves the index untouched.
        let tr = TestRepo::new("edge-cases");
        tr.write_file(".gitignore", b"*.ign\n");
        tr.write_file("ok.txt", b"ok\n");
        tr.write_file("bad.ign", b"ign\n");
        let mut idx = Index::new();
        let ignore = IgnoreStack::new();
        let err = add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[PathBuf::from("ok.txt"), PathBuf::from("bad.ign")],
            &AddOptions::default(),
        )
        .expect_err("mixed explicit valid + ignored must fail atomically");
        assert!(matches!(err, Error::ProtectedPath(_)));
        assert!(idx.get(b"ok.txt", 0).is_none());

        // 2. `remove_paths --cached` refuses when index differs from BOTH HEAD and worktree,
        //    unless forced (`keep_worktree: true`).
        add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[PathBuf::from(".gitignore"), PathBuf::from("ok.txt")],
            &AddOptions::default(),
        )
        .unwrap();
        tr.commit_index(&idx, "base");

        tr.write_file("ok.txt", b"staged v2\n");
        add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[PathBuf::from("ok.txt")],
            &AddOptions::default(),
        )
        .unwrap();
        tr.write_file("ok.txt", b"worktree v3\n");
        assert!(matches!(
            remove_paths(
                &tr.repo,
                &mut idx,
                &[PathBuf::from("ok.txt")],
                &RemoveOptions {
                    cached: true,
                    ..Default::default()
                },
            ),
            Err(Error::ProtectedPath(_))
        ));
        assert!(idx.get(b"ok.txt", 0).is_some());
        let forced_cached = remove_paths(
            &tr.repo,
            &mut idx,
            &[PathBuf::from("ok.txt")],
            &RemoveOptions {
                cached: true,
                keep_worktree: true,
                ..Default::default()
            },
        )
        .expect("rm --cached -f succeeds");
        assert_eq!(forced_cached, vec![b"ok.txt".to_vec()]);
        assert!(tr.root.join("ok.txt").exists());

        // 3. `ls_files`: `--cached --ignored`, `--modified --stage`, `--deleted --modified`, `--full-name`.
        add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &ignore,
            &[PathBuf::from("bad.ign")],
            &AddOptions {
                force: true,
                ..Default::default()
            },
        )
        .unwrap();
        let cached_ign = ls_files(
            &tr.repo,
            &idx,
            &ignore,
            &LsFilesOptions {
                cached: true,
                ignored: true,
                full_name: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(cached_ign, vec!["bad.ign"]);

        tr.write_file("bad.ign", b"changed ign\n");
        let mod_stage = ls_files(
            &tr.repo,
            &idx,
            &ignore,
            &LsFilesOptions {
                modified: true,
                stage: true,
                ..Default::default()
            },
        )
        .unwrap();
        // Only the modified entry should be emitted (NOT clean `.gitignore`).
        assert_eq!(mod_stage.len(), 1);
        assert!(mod_stage[0].ends_with("\tbad.ign"));

        // 4. `clean_paths` with pathspec limits deletion strictly to matched paths.
        tr.write_file("keep_ut.txt", b"spare me\n");
        tr.write_file("sub_clean/rm_me.txt", b"delete me\n");
        tr.write_file("sub_clean/keep_me.txt", b"spare me too\n");
        let cleaned = clean_paths(
            &tr.repo,
            &idx,
            &ignore,
            &CleanOptions {
                directories: true,
                force: true,
                pathspec: Some(Pathspec::from_patterns(&["sub_clean/rm_me.txt".into()]).unwrap()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(cleaned, vec![PathBuf::from("sub_clean/rm_me.txt")]);
        assert!(!tr.root.join("sub_clean/rm_me.txt").exists());
        assert!(tr.root.join("sub_clean/keep_me.txt").exists());
        assert!(tr.root.join("keep_ut.txt").exists());

        // 5. `read_tree_into` D/F transition (`file` -> `file/nested.txt` -> `file`) and `--reset -u`
        //    overwriting dirty/untracked blockers.
        let b_a = tr.odb.write(ObjectKind::Blob, b"alpha\n").unwrap();
        let b_b = tr.odb.write(ObjectKind::Blob, b"beta\n").unwrap();
        let mk_tree = |items: &[(&str, ObjectId)]| -> ObjectId {
            let mut tmp = Index::new();
            for &(p, id) in items {
                tmp.insert(IndexEntry::new(
                    StatData::default(),
                    0o100644,
                    id,
                    0,
                    p.as_bytes().to_vec(),
                    EntryFlags::new(),
                ));
            }
            tmp.write_tree(&tr.odb).unwrap()
        };
        let t_file = mk_tree(&[("node", b_a)]);
        let t_dir = mk_tree(&[("node/deep/leaf.txt", b_b)]);

        let mut rt_idx = Index::new();
        read_tree_into_worktree(
            &tr.repo,
            &tr.odb,
            &mut rt_idx,
            &ReadTreeOptions {
                merge: true,
                update_worktree: true,
                trees: vec![t_file],
                ..Default::default()
            },
        )
        .unwrap();
        assert!(tr.root.join("node").is_file());

        // File -> Directory transition via 2-way `-m -u`.
        read_tree_into_worktree(
            &tr.repo,
            &tr.odb,
            &mut rt_idx,
            &ReadTreeOptions {
                merge: true,
                update_worktree: true,
                trees: vec![t_file, t_dir],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fs::read(tr.root.join("node/deep/leaf.txt")).unwrap(), b"beta\n");

        // Directory -> File transition via 2-way `-m -u`.
        read_tree_into_worktree(
            &tr.repo,
            &tr.odb,
            &mut rt_idx,
            &ReadTreeOptions {
                merge: true,
                update_worktree: true,
                trees: vec![t_dir, t_file],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fs::read(tr.root.join("node")).unwrap(), b"alpha\n");

        // Dirty `node` overwritten when `reset: true`.
        tr.write_file("node", b"dirty blocker\n");
        read_tree_into_worktree(
            &tr.repo,
            &tr.odb,
            &mut rt_idx,
            &ReadTreeOptions {
                reset: true,
                update_worktree: true,
                trees: vec![t_dir],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fs::read(tr.root.join("node/deep/leaf.txt")).unwrap(), b"beta\n");
    }

    #[cfg(unix)]
    #[test]
    fn read_tree_one_way_reset_u_overwrites_dirty_and_preserves_clean_stat_unlike_two_way() {
        use std::os::unix::fs::MetadataExt;

        let tr = TestRepo::new("rt_reset_u_semantics");
        tr.write_file("a.txt", b"clean_a\n");
        tr.write_file("b.txt", b"clean_b\n");
        let mut idx = Index::new();
        add_paths(
            &tr.repo,
            &tr.odb,
            &mut idx,
            &IgnoreStack::new(),
            &[PathBuf::from("a.txt"), PathBuf::from("b.txt")],
            &AddOptions::default(),
        )
        .unwrap();
        let head_tree = idx.write_tree(&tr.odb).unwrap();
        let b_stat_orig = *idx.get(b"b.txt", 0).unwrap().stat();
        assert!(!b_stat_orig.is_zero());
        idx.set_mtime(b_stat_orig.mtime_secs() + 100, 0);
        let b_ino_orig = fs::symlink_metadata(tr.root.join("b.txt")).unwrap().ino();

        // Dirty `a.txt` in the working tree while index == `head_tree`.
        tr.write_file("a.txt", b"dirty_a\n");

        // 1. 1-way `read-tree -m -u HEAD` preserves local dirty edit on `a.txt` and `b.txt`'s stat.
        let mut idx_1m = idx.clone();
        read_tree_into_worktree(
            &tr.repo,
            &tr.odb,
            &mut idx_1m,
            &ReadTreeOptions {
                merge: true,
                reset: false,
                update_worktree: true,
                trees: vec![head_tree],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fs::read(tr.root.join("a.txt")).unwrap(), b"dirty_a\n");
        assert_eq!(*idx_1m.get(b"b.txt", 0).unwrap().stat(), b_stat_orig);

        // 2. 2-way `read-tree --reset -u HEAD HEAD` preserves local dirty edit on `a.txt` and `b.txt`'s stat.
        let mut idx_2r = idx.clone();
        read_tree_into_worktree(
            &tr.repo,
            &tr.odb,
            &mut idx_2r,
            &ReadTreeOptions {
                merge: false,
                reset: true,
                update_worktree: true,
                trees: vec![head_tree, head_tree],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fs::read(tr.root.join("a.txt")).unwrap(), b"dirty_a\n");
        assert_eq!(*idx_2r.get(b"b.txt", 0).unwrap().stat(), b_stat_orig);

        // 3. 1-way `read-tree --reset -u HEAD` MUST overwrite dirty `a.txt` back to `"clean_a\n"`,
        //    MUST NOT rewrite clean `b.txt` (inode unchanged), and MUST preserve `b.txt`'s cached
        //    `StatData` (not left zeroed/smudged).
        let mut idx_1r = idx.clone();
        read_tree_into_worktree(
            &tr.repo,
            &tr.odb,
            &mut idx_1r,
            &ReadTreeOptions {
                merge: false,
                reset: true,
                update_worktree: true,
                trees: vec![head_tree],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fs::read(tr.root.join("a.txt")).unwrap(), b"clean_a\n");
        assert!(!idx_1r.get(b"a.txt", 0).unwrap().stat().is_zero());
        assert_eq!(
            fs::symlink_metadata(tr.root.join("b.txt")).unwrap().ino(),
            b_ino_orig,
            "clean unchanged file must not be rewritten on disk"
        );
        assert_eq!(
            *idx_1r.get(b"b.txt", 0).unwrap().stat(),
            b_stat_orig,
            "clean unchanged file must retain its cached StatData"
        );
    }
}
