//! Path-level worktree operations: `add`, `rm`, `mv`, `clean`, `ls-files`, `update-index`,
//! `read-tree`.

use crate::error::{Error, Result};
use crate::index::{Index, ReadTreeOptions};
use rgit_odb_pack::Odb;
use rgit_refs_config::{IgnoreStack, Pathspec, RepoPaths};
use std::path::Path;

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
    /// Remove from the worktree as well (`-f` semantics inverted).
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
    /// Skip the index update (`-k`).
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
    /// Show ignored files (with `--others`).
    pub ignored: bool,
    /// Show unmerged entries with stages.
    pub stage: bool,
    /// Show untracked directories as a single entry (`--directory`).
    pub directory: bool,
    /// Do not recurse into untracked directories (`--no-empty-directory`).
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
    /// Mark entries assume-unchanged (`--assume-unchanged`).
    pub assume_unchanged: Option<bool>,
    /// Mark entries skip-worktree (`--skip-worktree`).
    pub skip_worktree: Option<bool>,
    /// Report only (`--dry-run`).
    pub dry_run: bool,
    /// Recurse into directories (`-r`).
    pub recursive: bool,
    /// Pathspec selecting paths.
    pub pathspec: Option<Pathspec>,
}

/// Stages worktree paths into the index.
pub fn add_paths(
    _repo: &RepoPaths,
    _odb: &Odb,
    _index: &mut Index,
    _ignore: &IgnoreStack,
    _paths: &[std::path::PathBuf],
    _options: &AddOptions,
) -> Result<Vec<Vec<u8>>> {
    Err(Error::Unimplemented("add_paths"))
}

/// Removes paths from the index (and optionally the worktree).
pub fn remove_paths(
    _repo: &RepoPaths,
    _index: &mut Index,
    _paths: &[std::path::PathBuf],
    _options: &RemoveOptions,
) -> Result<Vec<Vec<u8>>> {
    Err(Error::Unimplemented("remove_paths"))
}

/// Renames paths in the worktree and the index.
pub fn move_paths(
    _repo: &RepoPaths,
    _index: &mut Index,
    _sources: &[std::path::PathBuf],
    _destination: &Path,
    _options: &MoveOptions,
) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
    Err(Error::Unimplemented("move_paths"))
}

/// Removes untracked files from the worktree.
pub fn clean_paths(
    _repo: &RepoPaths,
    _index: &Index,
    _ignore: &IgnoreStack,
    _options: &CleanOptions,
) -> Result<Vec<std::path::PathBuf>> {
    Err(Error::Unimplemented("clean_paths"))
}

/// Lists index/worktree paths for `ls-files`.
pub fn ls_files(
    _repo: &RepoPaths,
    _index: &Index,
    _ignore: &IgnoreStack,
    _options: &LsFilesOptions,
) -> Result<Vec<String>> {
    Err(Error::Unimplemented("ls_files"))
}

/// Applies `update-index` semantics to the index.
pub fn update_index_entries(
    _repo: &RepoPaths,
    _odb: &Odb,
    _index: &mut Index,
    _paths: &[std::path::PathBuf],
    _options: &UpdateIndexOptions,
) -> Result<()> {
    Err(Error::Unimplemented("update_index_entries"))
}

/// Reads trees into the index (`read-tree`).
pub fn read_tree_into(_odb: &Odb, _index: &mut Index, _options: &ReadTreeOptions) -> Result<()> {
    Err(Error::Unimplemented("read_tree_into"))
}
