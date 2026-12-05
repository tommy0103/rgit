//! Remote transport, wire server, archive, pull, and dashed-binary subcommands:
//! `ls-remote`, `remote`, `clone`, `fetch`, `fetch-pack`, `send-pack`, `push`, `pull`,
//! `upload-pack`, `receive-pack`, `upload-archive`, `archive`, `shell`, plus `run_dashed`
//! for `git-{upload-pack,receive-pack,upload-archive,shell}` symlinks.

use crate::cli_util::CliError;
use crate::global::GlobalOpts;

/// Entry point when invoked via dashed `argv[0]` symlinks (`git-upload-pack`,
/// `git-receive-pack`, `git-upload-archive`, `git-shell`).
pub fn run_dashed(service: &str, args: &[String]) -> i32 {
    let opts = GlobalOpts::default();
    match run(&opts, service, args) {
        Ok(code) => code,
        Err(err) => {
            err.print();
            err.code
        }
    }
}

/// Dispatches transport, remote, wire-server, archive, and `pull` subcommands.
pub fn run(_opts: &GlobalOpts, command: &str, _args: &[String]) -> Result<i32, CliError> {
    Err(CliError::new(
        129,
        format!("fatal: '{}' is not implemented yet", command),
    ))
}
