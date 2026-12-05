//! Worktree porcelain subcommands:
//! `add`, `rm`, `mv`, `clean`, `status`, `checkout`, `switch`, `restore`, `worktree`, `commit`.

use crate::cli_util::CliError;
use crate::global::GlobalOpts;

/// Dispatches worktree porcelain subcommands.
pub fn run(_opts: &GlobalOpts, command: &str, _args: &[String]) -> Result<i32, CliError> {
    Err(CliError::new(
        129,
        format!("fatal: '{}' is not implemented yet", command),
    ))
}
