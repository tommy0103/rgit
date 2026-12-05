//! Index plumbing subcommands:
//! `update-index`, `read-tree`, `ls-files`, `checkout-index`.

use crate::cli_util::CliError;
use crate::global::GlobalOpts;

/// Dispatches index plumbing subcommands.
pub fn run(_opts: &GlobalOpts, command: &str, _args: &[String]) -> Result<i32, CliError> {
    Err(CliError::new(
        129,
        format!("fatal: '{}' is not implemented yet", command),
    ))
}
