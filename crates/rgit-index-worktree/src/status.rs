//! Working-tree status computation (`status`, `status --porcelain`, `wt-status`).

use crate::error::{Error, Result};
use crate::index::Index;
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;
use rgit_refs_config::{IgnoreStack, Pathspec, RefStore, RepoPaths};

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
}

/// Computes the status of `repo`.
///
/// When the index stat cache matches the worktree this must perform **zero** worktree file
/// reads and **zero** loose-object reads, and must not write `.git/index` unless
/// `options.may_write_index` is set and something actually changed.
pub fn status(
    _repo: &RepoPaths,
    _odb: &Odb,
    _refs: &RefStore,
    _index: &mut Index,
    _ignore: &IgnoreStack,
    _options: &StatusOptions,
) -> Result<StatusReport> {
    Err(Error::Unimplemented("status"))
}
