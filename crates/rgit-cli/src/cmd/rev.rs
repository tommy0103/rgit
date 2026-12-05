//! Revision parsing, graph walking, log, show, and history subcommands:
//! `rev-parse`, `rev-list`, `merge-base`, `log`, `whatchanged`, `show`, `name-rev`,
//! `describe`, `show-branch`, `cherry`, `patch-id`, `format-patch`.

use crate::cli_util::CliError;
use crate::global::GlobalOpts;

/// Dispatches revision and history subcommands.
pub fn run(_opts: &GlobalOpts, command: &str, _args: &[String]) -> Result<i32, CliError> {
    Err(CliError::new(
        129,
        format!("fatal: '{}' is not implemented yet", command),
    ))
}
