//! Merge, reset, branch, tag, stash, and rerere subcommands:
//! `merge`, `merge-file`, `merge-tree`, `merge-recursive`, `merge-recursive-ours`,
//! `merge-recursive-theirs`, `reset`, `branch`, `tag`, `stash`, `rerere`, plus the
//! `merge_after_fetch` composition hook for `pull`.

use crate::cli_util::CliError;
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_object::ObjectId;

/// Options passed from `cmd::transport`'s `pull` into [`merge_after_fetch`].
#[derive(Clone, Debug, Default)]
pub struct PullMergeOpts {
    /// Refuse non-fast-forward merges (`--ff-only`).
    pub ff_only: bool,
    /// Always create a merge commit (`--no-ff`).
    pub no_ff: bool,
    /// Squash merged changes without creating a merge commit (`--squash`).
    pub squash: bool,
    /// Perform the merge without committing (`--no-commit`).
    pub no_commit: bool,
    /// Allow merging unrelated histories (`--allow-unrelated-histories`).
    pub allow_unrelated_histories: bool,
    /// Optional explicit strategy name (`-s <strategy>`).
    pub strategy: Option<String>,
    /// Strategy options (`-X <option>`).
    pub strategy_opts: Vec<String>,
    /// Optional custom merge commit message (`-m <msg>`).
    pub message: Option<String>,
    /// Automatically stash/unstash dirty worktree (`--autostash`).
    pub autostash: bool,
    /// Quiet output (`-q`).
    pub quiet: bool,
    /// Verbose output (`-v`).
    pub verbose: bool,
}

/// Integrates a fetched commit into `HEAD` using the merge engine (called by `git pull`).
pub fn merge_after_fetch(
    _repo: &mut Repo,
    _fetch_head: &ObjectId,
    _label: &str,
    _opts: &PullMergeOpts,
) -> Result<i32, CliError> {
    Err(CliError::new(
        129,
        "fatal: 'merge' integration is not implemented yet",
    ))
}

/// Dispatches merge, reset, branch, tag, stash, and rerere subcommands.
pub fn run(_opts: &GlobalOpts, command: &str, _args: &[String]) -> Result<i32, CliError> {
    Err(CliError::new(
        129,
        format!("fatal: '{}' is not implemented yet", command),
    ))
}
