//! Sequencer subcommands (`cherry-pick`, `revert`, `rebase`, `am`) and the
//! `rebase_after_fetch` composition hook for `pull --rebase`.

use crate::cli_util::CliError;
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_object::ObjectId;

/// Options passed from `cmd::transport`'s `pull --rebase` into [`rebase_after_fetch`].
#[derive(Clone, Debug, Default)]
pub struct PullRebaseOpts {
    /// Preserve/recreate merge topology (`--rebase=merges`).
    pub rebase_merges: bool,
    /// Interactive rebase (`--rebase=interactive`).
    pub interactive: bool,
    /// Automatically stash/unstash dirty worktree (`--autostash`).
    pub autostash: bool,
    /// Optional explicit `--onto` target.
    pub onto: Option<ObjectId>,
    /// Quiet output (`-q`).
    pub quiet: bool,
    /// Verbose output (`-v`).
    pub verbose: bool,
}

/// Rebases the current branch onto `upstream` after a fetch (called by `git pull --rebase`).
pub fn rebase_after_fetch(
    _repo: &mut Repo,
    _upstream: &ObjectId,
    _opts: &PullRebaseOpts,
) -> Result<i32, CliError> {
    Err(CliError::new(
        129,
        "fatal: 'rebase' integration is not implemented yet",
    ))
}

/// Dispatches `cherry-pick`, `revert`, `rebase`, and `am`.
pub fn run(_opts: &GlobalOpts, command: &str, _args: &[String]) -> Result<i32, CliError> {
    Err(CliError::new(
        129,
        format!("fatal: '{}' is not implemented yet", command),
    ))
}
