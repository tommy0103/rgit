//! Packfile plumbing and database maintenance subcommands:
//! `pack-objects`, `index-pack`, `unpack-objects`, `verify-pack`, `show-index`, `repack`,
//! `prune`, `prune-packed`, `gc`, `fsck`, `update-server-info`.

use crate::cli_util::CliError;
use crate::global::GlobalOpts;

/// Dispatches packfile plumbing and maintenance subcommands.
pub fn run(_opts: &GlobalOpts, command: &str, _args: &[String]) -> Result<i32, CliError> {
    Err(CliError::new(
        129,
        format!("fatal: '{}' is not implemented yet", command),
    ))
}
