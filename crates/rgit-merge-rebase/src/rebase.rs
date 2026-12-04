//! `git rebase` (including `-i`, `--autosquash`, `--onto`, `--root`, `--fork-point`).

use crate::error::{Error, Result};
use rgit_index_worktree::Index;
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;
use rgit_refs_config::{RefStore, RepoPaths};

/// Rebase configuration.
#[derive(Clone, Debug, Default)]
pub struct RebaseOptions {
    /// Interactive mode (`-i`): the caller supplies the edited todo list.
    pub interactive: bool,
    /// Reorder fixup/squash commits automatically (`--autosquash`).
    pub autosquash: bool,
    /// New base (`--onto`); defaults to the upstream.
    pub onto: Option<ObjectId>,
    /// Upstream to rebase onto.
    pub upstream: Option<ObjectId>,
    /// Rebase onto the root commit (`--root`).
    pub root: bool,
    /// Preserve merges (`-r`/`--rebase-merges`).
    pub rebase_merges: bool,
    /// Force a rebase even when the branch is up to date (`--force-rebase`).
    pub force: bool,
    /// Use the fork point of the upstream (`--fork-point`).
    pub fork_point: bool,
    /// Apply whitespace fixes while replaying (`--whitespace`).
    pub whitespace: Option<String>,
    /// Sign-off trailers (`--signoff`).
    pub signoff: bool,
    /// Keep empty commits (`--keep-empty`).
    pub keep_empty: bool,
    /// Update refs that point into the rebased range (`--update-refs`).
    pub update_refs: bool,
}

/// Result of a rebase run.
#[derive(Clone, Debug)]
pub struct RebaseResult {
    /// New `HEAD` when the rebase completed.
    pub head: Option<ObjectId>,
    /// True when the session stopped (conflicts or `edit`).
    pub stopped: bool,
    /// Messages to print, in order.
    pub messages: Vec<String>,
}

/// Rebases the current branch onto `options.upstream`/`options.onto`.
pub fn rebase(
    _repo: &RepoPaths,
    _odb: &Odb,
    _refs: &RefStore,
    _index: &mut Index,
    _options: &RebaseOptions,
) -> Result<RebaseResult> {
    Err(Error::Unimplemented("rebase"))
}
