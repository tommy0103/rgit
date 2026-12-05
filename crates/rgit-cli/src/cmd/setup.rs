//! Repository setup, configuration, variables, ignore/attributes & metadata plumbing:
//! `init`, `config`, `var`, `version`, `help`, `for-each-repo`, `check-ignore`, `check-attr`,
//! `stripspace`.

use crate::cli_util::CliError;
use crate::global::GlobalOpts;

/// Dispatches setup and metadata plumbing subcommands.
pub fn run(_opts: &GlobalOpts, command: &str, _args: &[String]) -> Result<i32, CliError> {
    Err(CliError::new(
        129,
        format!("fatal: '{}' is not implemented yet", command),
    ))
}
