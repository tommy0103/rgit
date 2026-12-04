//! SSH transport.
//!
//! This is the **only** module in the workspace permitted to spawn a child process, and it may
//! spawn only an SSH client: `GIT_SSH_COMMAND` (run through `/bin/sh -c`), `GIT_SSH`, or the
//! default `ssh` binary. Spawning `git` is forbidden; the remote command is always
//! `git-upload-pack` / `git-receive-pack` executed *on the remote host* by the SSH client.

use crate::error::{Error, Result};
use crate::url::Url;
use std::ffi::OsString;

/// The SSH client invocation to run for one connection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SshCommand {
    /// Program to execute (`ssh`, or the `GIT_SSH` / `GIT_SSH_COMMAND` value).
    pub program: OsString,
    /// Arguments preceding the destination, already split from the command string.
    pub leading_args: Vec<OsString>,
}

/// A fully resolved SSH invocation for one remote operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SshInvocation {
    /// Client command.
    pub command: SshCommand,
    /// Destination argument (`user@host`).
    pub destination: String,
    /// Optional `-p <port>` value.
    pub port: Option<u16>,
    /// Remote command line (`git-upload-pack '<path>'`).
    pub remote_command: String,
}

/// Builds the SSH invocation for `url` running `service` (`upload-pack` / `receive-pack`).
///
/// `env_ssh_command` is the value of `GIT_SSH_COMMAND`, `env_ssh` the value of `GIT_SSH`;
/// `default_ssh` is the fallback client path. The resulting invocation must add `-p <port>`
/// for `ssh://` URLs with an explicit port and must pass `user@host` as the destination.
pub fn build_invocation(
    _url: &Url,
    _service: &str,
    _env_ssh_command: Option<&str>,
    _env_ssh: Option<&str>,
    _default_ssh: &str,
) -> Result<SshInvocation> {
    Err(Error::Unimplemented("build_invocation"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invocation_shape_is_constructible() {
        let inv = SshInvocation {
            command: SshCommand {
                program: OsString::from("ssh"),
                leading_args: vec![],
            },
            destination: "git@example.com".to_string(),
            port: Some(2222),
            remote_command: "git-upload-pack '/srv/repo.git'".to_string(),
        };
        assert_eq!(inv.port, Some(2222));
        assert!(inv.destination.contains('@'));
    }
}
