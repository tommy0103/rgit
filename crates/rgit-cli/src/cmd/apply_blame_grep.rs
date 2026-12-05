//! Patch application, blame/annotate, grep, and bisect subcommands:
//! `apply`, `blame`, `annotate`, `grep`, `bisect`.

use crate::cli_util::CliError;
use crate::global::GlobalOpts;

/// Dispatches `apply`, `blame`, `annotate`, `grep`, and `bisect`.
pub fn run(_opts: &GlobalOpts, command: &str, _args: &[String]) -> Result<i32, CliError> {
    Err(CliError::new(
        129,
        format!("fatal: '{}' is not implemented yet", command),
    ))
}
