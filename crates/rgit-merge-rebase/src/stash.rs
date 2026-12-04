//! `git stash` (push/list/pop/apply/drop/branch, including `--include-untracked`).

use crate::error::{Error, Result};
use rgit_index_worktree::Index;
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;
use rgit_refs_config::{Pathspec, RefStore, RepoPaths};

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

/// Creates a stash entry from the current worktree/index state.
pub fn stash_push(
    _repo: &RepoPaths,
    _odb: &Odb,
    _refs: &RefStore,
    _index: &mut Index,
    _message: Option<&str>,
    _include_untracked: bool,
    _pathspec: Option<&Pathspec>,
) -> Result<Option<ObjectId>> {
    Err(Error::Unimplemented("stash_push"))
}

/// Lists stash entries, most recent first.
pub fn stash_list(_repo: &RepoPaths, _refs: &RefStore) -> Result<Vec<StashEntry>> {
    Err(Error::Unimplemented("stash_list"))
}

/// Applies a stash without removing it.
pub fn stash_apply(
    _repo: &RepoPaths,
    _odb: &Odb,
    _refs: &RefStore,
    _index: &mut Index,
    _which: Option<usize>,
    _restore_index: bool,
) -> Result<()> {
    Err(Error::Unimplemented("stash_apply"))
}

/// Applies a stash and removes it.
pub fn stash_pop(
    _repo: &RepoPaths,
    _odb: &Odb,
    _refs: &RefStore,
    _index: &mut Index,
    _which: Option<usize>,
    _restore_index: bool,
) -> Result<()> {
    Err(Error::Unimplemented("stash_pop"))
}

/// Drops a stash entry.
pub fn stash_drop(_repo: &RepoPaths, _refs: &RefStore, _which: Option<usize>) -> Result<()> {
    Err(Error::Unimplemented("stash_drop"))
}
