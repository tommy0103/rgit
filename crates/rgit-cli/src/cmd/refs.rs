//! Reference plumbing subcommands:
//! `check-ref-format`, `symbolic-ref`, `update-ref`, `show-ref`, `for-each-ref`, `pack-refs`,
//! `reflog`.

use crate::cli_util::CliError;
use crate::global::GlobalOpts;

/// Dispatches reference plumbing subcommands.
pub fn run(_opts: &GlobalOpts, command: &str, _args: &[String]) -> Result<i32, CliError> {
    Err(CliError::new(
        129,
        format!("fatal: '{}' is not implemented yet", command),
    ))
}
