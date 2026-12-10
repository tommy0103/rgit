//! Custom merge-strategy execution (`git merge -s <name>` / `git rebase -s <name>`).
//!
//! Git treats every strategy name outside the built-in set as an external
//! `git-merge-<name>` program found on `PATH`. This module is the single place that
//! resolves that program, builds Git's exact argv contract, exports the strategy
//! environment, adopts the strategy-owned index, and reports the child's exit status:
//!
//! ```text
//! git-merge-<name> [--<strategy-option>]... <merge-base>... -- HEAD <remote>...
//! ```
//!
//! Hidden invariants:
//! - Only `git-merge-<name>` is located/spawned; [`find_program_on_path`] refuses a
//!   program whose basename is `git`, and rgit itself never launches a Git implementation.
//! - The helper runs from the worktree top (or git dir when bare) with `GIT_PREFIX`
//!   exported, plus `GITHEAD_<remote-oid>=<refname>` for every merged head, matching
//!   protocol parity with upstream `builtin/merge.c`.
//! - Strategy options are passed verbatim with a `--` prefix (`-Xopt` -> `--opt`).
//! - A missing helper yields Git's exact `Could not find merge strategy '<name>'.`
//! - The helper owns the worktree/index; callers must not re-run an in-process merge
//!   or overwrite the strategy result after a successful exit.
//! - An external strategy may leave unmerged index stages. Callers must treat that as a
//!   strategy failure instead of trying to build a tree from a conflicted index.

use crate::cli_util::CliError;
use crate::cmd::exec::{extension_env, find_program_on_path, run_executable};
use crate::repo::Repo;
use rgit_merge_rebase::{MergeResult, MergeStatus};
use rgit_object::ObjectId;
use rgit_transport::ProgramIo;
use std::ffi::OsString;
use std::path::PathBuf;

/// Built-in strategy names that must run in-process and never reach this module.
///
/// Delegates to [`rgit_merge_rebase::is_builtin_merge_strategy`], the single source of
/// truth shared with the library rebase engine, so there is never a second literal list.
pub(crate) fn is_builtin_strategy(name: &str) -> bool {
    rgit_merge_rebase::is_builtin_merge_strategy(name)
}

/// Resolves `git-merge-<name>` on `PATH`, returning an absolute launch path when possible.
///
/// A relative `PATH` entry (including `"."`, used by upstream `t7606`/`t3418`) is anchored
/// to the current process directory, exactly like Git's `find_program_in_path`. The helper
/// is always launched with the worktree top as cwd, so a relative argv[0] must not be
/// resolved there.
pub(crate) fn resolve_strategy_program(name: &str) -> Option<PathBuf> {
    let program = format!("git-merge-{}", name);
    let found = find_program_on_path(&program)?;
    if found.is_absolute() {
        Some(found)
    } else {
        std::env::current_dir().ok().map(|cwd| cwd.join(found))
    }
}

/// Fails with Git's exact message when no `git-merge-<name>` helper exists on `PATH`.
pub(crate) fn require_strategy_program(name: &str) -> Result<PathBuf, CliError> {
    resolve_strategy_program(name)
        .ok_or_else(|| CliError::fatal(format!("Could not find merge strategy '{}'.", name)))
}

/// Runs the external `git-merge-<name>` strategy and returns its exact exit code.
///
/// `bases` are the merge-base commits passed before `--`; `remotes` pairs every merged
/// head OID with the refname exported as `GITHEAD_<oid>`. The helper inherits stdin/stdout/
/// stderr so its diagnostics appear exactly where Git would print them.
pub(crate) fn run_custom_strategy(
    repo: &Repo,
    name: &str,
    options: &[String],
    bases: &[ObjectId],
    head_label: &str,
    remotes: &[(ObjectId, String)],
) -> Result<i32, CliError> {
    let program = require_strategy_program(name)?;

    let mut argv: Vec<OsString> =
        Vec::with_capacity(options.len() + bases.len() + remotes.len() + 3);
    for option in options {
        argv.push(OsString::from(format!("--{}", option)));
    }
    for base in bases {
        argv.push(OsString::from(base.to_hex()));
    }
    argv.push(OsString::from("--"));
    argv.push(OsString::from(head_label));
    for (oid, _) in remotes {
        argv.push(OsString::from(oid.to_hex()));
    }

    let githead: Vec<(String, String)> = remotes
        .iter()
        .map(|(oid, refname)| (format!("GITHEAD_{}", oid.to_hex()), refname.clone()))
        .collect();
    let env_pairs: Vec<(&str, String)> = githead
        .iter()
        .map(|(key, value)| (key.as_str(), value.clone()))
        .collect();
    let env = extension_env(repo, &env_pairs);
    let cwd = repo
        .paths()
        .work_tree()
        .unwrap_or_else(|| repo.paths().git_dir())
        .to_path_buf();

    run_executable(&program, &argv, Some(&cwd), &env, ProgramIo::INHERIT)
}

#[cfg(test)]
mod tests {
    use super::is_builtin_strategy;

    #[test]
    fn builtin_predicate_delegates_to_library() {
        for name in ["ort", "recursive", "resolve", "octopus", "ours", "subtree"] {
            assert!(is_builtin_strategy(name), "{name} must be built-in");
            assert!(rgit_merge_rebase::is_builtin_merge_strategy(name));
        }
        for name in ["funny", "test", "merge-recursive", "ORT", ""] {
            assert!(!is_builtin_strategy(name), "{name} must be external");
            assert!(!rgit_merge_rebase::is_builtin_merge_strategy(name));
        }
    }
}

/// Reloads the strategy-owned `.git/index` and adopts its staged tree when it is clean.
///
/// The helper is responsible for the worktree and index (for example via
/// `read-tree --reset -u`). This function deliberately does not touch either: it re-reads
/// the index and returns [`MergeStatus::Clean`] with the staged tree, or
/// [`MergeStatus::Conflicts`] when the strategy left unmerged stages behind. Callers decide
/// whether a conflicted strategy result is a failure or a resumable conflict.
pub(crate) fn adopt_strategy_index(repo: &Repo) -> Result<MergeResult, CliError> {
    let mut index = repo.index()?;
    if index.has_conflicts() {
        return Ok(MergeResult {
            status: MergeStatus::Conflicts,
            tree: None,
            index,
            conflicts: Vec::new(),
            messages: Vec::new(),
        });
    }
    let tree = index.write_tree_and_cache(repo.odb())?;
    Ok(MergeResult {
        status: MergeStatus::Clean,
        tree: Some(tree),
        index,
        conflicts: Vec::new(),
        messages: Vec::new(),
    })
}

/// Runs a custom strategy for one replay step and snapshots the strategy-owned index.
///
/// On success the staged index tree becomes the merge result; on a non-zero exit or a
/// conflicted index the state is reported as [`MergeStatus::Conflicts`] without touching
/// the worktree again.
pub(crate) fn run_replay_strategy(
    repo: &Repo,
    name: &str,
    options: &[String],
    bases: &[ObjectId],
    remotes: &[(ObjectId, String)],
) -> Result<MergeResult, CliError> {
    let code = run_custom_strategy(repo, name, options, bases, "HEAD", remotes)?;
    let mut result = adopt_strategy_index(repo)?;
    if code != 0 {
        result.status = MergeStatus::Conflicts;
        result.tree = None;
    }
    Ok(result)
}
