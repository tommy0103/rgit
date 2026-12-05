//! Object database plumbing subcommands:
//! `hash-object`, `cat-file`, `mktree`, `mktag`, `write-tree`, `commit-tree`, `ls-tree`,
//! `unpack-file`, `count-objects`, `fast-import`, `notes`.

use crate::cli_util::CliError;
use crate::global::GlobalOpts;

/// Dispatches object database plumbing subcommands.
pub fn run(_opts: &GlobalOpts, command: &str, _args: &[String]) -> Result<i32, CliError> {
    Err(CliError::new(
        129,
        format!("fatal: '{}' is not implemented yet", command),
    ))
}
