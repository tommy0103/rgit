//! Linked worktrees (`git worktree add/list/prune/repair/lock/unlock`) and checkout helpers.

use crate::error::{Error, Result};
use rgit_refs_config::RepoPaths;
use std::path::{Path, PathBuf};

/// One entry of `git worktree list`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorktreeInfo {
    /// Path of the worktree (or of the administrative dir for the main worktree).
    pub path: PathBuf,
    /// `HEAD` commit, when resolvable.
    pub head: Option<rgit_object::ObjectId>,
    /// Branch name, or `None` when detached.
    pub branch: Option<String>,
    /// True for the main worktree.
    pub is_main: bool,
    /// True when the worktree is locked.
    pub locked: bool,
    /// True when the worktree directory is missing.
    pub prunable: bool,
}

/// Result of listing worktrees.
#[derive(Clone, Debug, Default)]
pub struct WorktreeList {
    /// Worktrees in output order (main worktree first).
    pub worktrees: Vec<WorktreeInfo>,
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

    /// Lists all worktrees.
    pub fn list(&self) -> Result<WorktreeList> {
        let _ = self.repo;
        Err(Error::Unimplemented("WorktreeOps::list"))
    }

    /// Creates a linked worktree at `path` for `branch` (creating the branch when `create`).
    pub fn add(&self, _path: &Path, _branch: Option<&str>, _create: bool, _detach: bool) -> Result<()> {
        Err(Error::Unimplemented("WorktreeOps::add"))
    }

    /// Removes administrative data for worktrees whose directories vanished.
    pub fn prune(&self, _dry_run: bool, _expire: Option<u64>) -> Result<Vec<PathBuf>> {
        Err(Error::Unimplemented("WorktreeOps::prune"))
    }

    /// Repairs administrative paths after a move.
    pub fn repair(&self, _paths: &[PathBuf]) -> Result<()> {
        Err(Error::Unimplemented("WorktreeOps::repair"))
    }

    /// Locks a worktree with an optional reason.
    pub fn lock(&self, _path: &Path, _reason: Option<&str>) -> Result<()> {
        Err(Error::Unimplemented("WorktreeOps::lock"))
    }

    /// Unlocks a worktree.
    pub fn unlock(&self, _path: &Path) -> Result<()> {
        Err(Error::Unimplemented("WorktreeOps::unlock"))
    }
}
