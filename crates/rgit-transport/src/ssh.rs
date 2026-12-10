//! SSH transport and the workspace's **single subprocess boundary**.
//!
//! This is the only module in the workspace permitted to spawn a child process. It hosts:
//! - the inline SSH client transport (`GIT_SSH_COMMAND` through `/bin/sh -c`, `GIT_SSH`, or
//!   the default `ssh` binary), and
//! - the shared [`run_program`] / [`run_shell`] primitives that the CLI uses to execute
//!   *user-configured* Git extension programs: editors (`GIT_EDITOR`, `core.editor`), hooks
//!   (`$GIT_DIR/hooks/*`), `!alias` shell commands, `GIT_EXTERNAL_DIFF`, custom merge
//!   drivers/strategies and `trailer.*.command`.
//!
//! It never spawns a `git` implementation to do Git's own work: Git semantics themselves are
//! implemented in-process across the workspace crates; only the programs a repository owner
//! explicitly configured (or an upstream test installs) are executed. This keeps the
//! zero-dependency, no-delegation guarantees intact while preserving drop-in Git behaviour.
//!
//! Hidden invariants:
//! - A local program whose basename is `git` is rejected by [`run_program`].
//! - Extra arguments passed to [`run_shell`] are bound to `"$@"` by the shell and can never be
//!   re-split, so paths containing spaces or quotes stay a single argv entry.
//! - Numeric exit codes are returned verbatim; death by a signal is an error.
//! - `ENOEXEC` spawn failures surface as [`Error::ExecFormat`] so the CLI can retry through
//!   `/bin/sh`; every other spawn failure is reported as-is.

use crate::error::{Error, Result};
use crate::protocol::ProtocolVersion;
use crate::url::Url;
use std::ffi::{OsStr, OsString};
use std::io::{self, BufReader, Read};
use std::path::Path;
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Default SSH client executable path on macOS / POSIX systems.
pub const DEFAULT_SSH: &str = "/usr/bin/ssh";

/// `ENOEXEC` on Linux and macOS (`<errno.h>` value). Used to detect a file the kernel cannot
/// execute directly so callers can apply Git's `/bin/sh` fallback.
const ENOEXEC: i32 = 8;

/// Maximum number of stderr bytes retained per SSH child for error diagnostics.
/// Additional stderr bytes are still drained to EOF so the child never blocks on a full pipe.
const MAX_STDERR_CAPTURE_BYTES: usize = 64 * 1024;

/// The SSH client invocation to run for one connection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SshCommand {
    /// Program to execute (`ssh`, `GIT_SSH`, or `/bin/sh` when wrapping `GIT_SSH_COMMAND`).
    pub program: OsString,
    /// Arguments preceding the SSH flags/destination (e.g. `["-c", "<cmd> \"$@\"", "_"]`).
    pub leading_args: Vec<OsString>,
}

/// A fully resolved SSH invocation for one remote operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SshInvocation {
    /// Client command.
    pub command: SshCommand,
    /// Destination argument (`[user@]host`).
    pub destination: String,
    /// Optional `-p <port>` value.
    pub port: Option<u16>,
    /// Remote command line (`git-upload-pack '<path>'`).
    pub remote_command: String,
}

impl SshInvocation {
    /// Returns the exact argument vector passed to `self.command.program` (excluding `argv[0]`).
    ///
    /// Order:
    /// 1. `self.command.leading_args`
    /// 2. `["-p", "<port>"]` if `self.port` is `Some(port)`
    /// 3. `self.destination` (`[user@]host`)
    /// 4. `self.remote_command` (`git-upload-pack '<escaped-path>'`)
    pub fn command_line_args(&self) -> Vec<OsString> {
        let extra = if self.port.is_some() { 4 } else { 2 };
        let mut args = Vec::with_capacity(self.command.leading_args.len() + extra);
        args.extend(self.command.leading_args.iter().cloned());
        if let Some(port) = self.port {
            args.push(OsString::from("-p"));
            args.push(OsString::from(port.to_string()));
        }
        args.push(OsString::from(&self.destination));
        args.push(OsString::from(&self.remote_command));
        args
    }

    /// Returns the full argv vector with `self.command.program` at index 0.
    pub fn argv(&self) -> Vec<OsString> {
        let tail = self.command_line_args();
        let mut out = Vec::with_capacity(1 + tail.len());
        out.push(self.command.program.clone());
        out.extend(tail);
        out
    }
}

/// Standard-stream wiring for a spawned user program.
///
/// The default is [`ProgramIo::INHERIT`], which keeps terminal interaction (editors, external
/// diff, hooks that print progress) behaving like Git. Individual bits can be redirected to
/// `/dev/null` for hooks that must not consume stdin or for noisy programs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProgramIo {
    /// Connect stdin to `/dev/null` instead of inheriting it.
    pub null_stdin: bool,
    /// Discard stdout instead of inheriting it.
    pub null_stdout: bool,
    /// Discard stderr instead of inheriting it.
    pub null_stderr: bool,
}

impl ProgramIo {
    /// Inherit all three standard streams from the parent process.
    pub const INHERIT: ProgramIo = ProgramIo {
        null_stdin: false,
        null_stdout: false,
        null_stderr: false,
    };

    /// Inherit stdout/stderr but connect stdin to `/dev/null` (Git hooks use this).
    pub const NULL_STDIN: ProgramIo = ProgramIo {
        null_stdin: true,
        null_stdout: false,
        null_stderr: false,
    };

    /// Discard all three standard streams.
    pub const NULL: ProgramIo = ProgramIo {
        null_stdin: true,
        null_stdout: true,
        null_stderr: true,
    };
}

/// Environment overrides for a spawned user program.
///
/// The child starts from the parent's environment; entries in [`ProgramEnv::set`] override or
/// add variables and entries in [`ProgramEnv::remove`] unset them (Git's `git_env_*`
/// sanitation).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProgramEnv {
    /// Variables to set (overriding inherited values).
    pub set: Vec<(OsString, OsString)>,
    /// Variables to unset in the child.
    pub remove: Vec<OsString>,
}

impl ProgramEnv {
    /// Adds a `(name, value)` pair to set in the child environment.
    pub fn with(&mut self, name: impl Into<OsString>, value: impl Into<OsString>) -> &mut Self {
        self.set.push((name.into(), value.into()));
        self
    }

    /// Adds a variable to remove from the child environment.
    pub fn without(&mut self, name: impl Into<OsString>) -> &mut Self {
        self.remove.push(name.into());
        self
    }

    /// True when no variables are set or removed.
    pub fn is_empty(&self) -> bool {
        self.set.is_empty() && self.remove.is_empty()
    }
}

fn configure_command(cmd: &mut Command, cwd: Option<&Path>, env: &ProgramEnv, io: ProgramIo) {
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    for (name, value) in &env.set {
        cmd.env(name, value);
    }
    for name in &env.remove {
        cmd.env_remove(name);
    }
    cmd.stdin(if io.null_stdin {
        Stdio::null()
    } else {
        Stdio::inherit()
    });
    cmd.stdout(if io.null_stdout {
        Stdio::null()
    } else {
        Stdio::inherit()
    });
    cmd.stderr(if io.null_stderr {
        Stdio::null()
    } else {
        Stdio::inherit()
    });
}

fn wait_status(program: &OsStr, status: ExitStatus) -> Result<i32> {
    match status.code() {
        Some(code) => Ok(code),
        None => Err(Error::Connection(format!(
            "program {:?} terminated by a signal",
            program
        ))),
    }
}

/// Runs a user-configured program directly (no shell), returning its numeric exit code.
///
/// This is the workspace's single direct-spawn primitive. Standard streams follow `io`, `cwd`
/// and `env` are applied to the child, and a local program whose basename is `git` is rejected
/// (Git's own work must stay in-process).
///
/// A killed-by-signal status is reported as [`Error::Connection`]. A kernel `ENOEXEC` failure
/// is reported as [`Error::ExecFormat`] so callers can retry through `/bin/sh` like Git does;
/// other spawn failures are reported as [`Error::Connection`].
pub fn run_program(
    program: &OsStr,
    args: &[OsString],
    cwd: Option<&Path>,
    env: &ProgramEnv,
    io: ProgramIo,
) -> Result<i32> {
    reject_local_git_binary(Path::new(program))?;
    let mut cmd = Command::new(program);
    cmd.args(args);
    configure_command(&mut cmd, cwd, env, io);
    match cmd.status() {
        Ok(status) => wait_status(program, status),
        Err(e) => Err(classify_spawn_error(program, e)),
    }
}

/// Maps a spawn failure to [`Error::ExecFormat`] only for `ENOEXEC`; every other OS error keeps
/// its diagnostic and is reported as a connection failure.
fn classify_spawn_error(program: &OsStr, err: io::Error) -> Error {
    if err.raw_os_error() == Some(ENOEXEC) {
        Error::ExecFormat(program.to_os_string())
    } else {
        Error::Connection(format!(
            "failed to run program {:?}: {}",
            program, err
        ))
    }
}

/// Runs a shell command line as `<command> "$@"` with `extra_args` bound to `$@`.
///
/// This mirrors Git's `prepare_shell_cmd()`: the shell parses the user-configured command line,
/// while `extra_args` (an editor path, an external-diff path, aliased arguments, ...) always
/// reach the program as distinct argv entries and can never be re-split by the shell.
///
/// The command string is also passed as the shell's `$0`, matching Git so error messages from
/// `/bin/sh` name the configured command.
pub fn run_shell(
    command: &str,
    extra_args: &[OsString],
    cwd: Option<&Path>,
    env: &ProgramEnv,
    io: ProgramIo,
) -> Result<i32> {
    let mut cmd = Command::new("/bin/sh");
    cmd.arg("-c")
        .arg(format!("{} \"$@\"", command))
        .arg(command)
        .args(extra_args);
    configure_command(&mut cmd, cwd, env, io);
    let status = cmd.status().map_err(|e| {
        Error::Connection(format!(
            "failed to run shell command '{}': {}",
            command, e
        ))
    })?;
    wait_status(OsStr::new("/bin/sh"), status)
}

/// Captured result of a shell command executed with [`run_shell_capture`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramOutput {
    /// Numeric exit code (signal deaths are reported as an error instead).
    pub code: i32,
    /// Everything the program wrote to standard output.
    pub stdout: Vec<u8>,
}

/// Runs a shell command line like [`run_shell`] but captures standard output.
///
/// This is used by callers that must forward a child's output through their own output sink
/// (for example `GIT_EXTERNAL_DIFF` combined with `--output=<file>`). Standard error and
/// standard input still follow `io`, so diagnostics remain visible to the user.
pub fn run_shell_capture(
    command: &str,
    extra_args: &[OsString],
    cwd: Option<&Path>,
    env: &ProgramEnv,
    io: ProgramIo,
) -> Result<ProgramOutput> {
    let mut cmd = Command::new("/bin/sh");
    cmd.arg("-c")
        .arg(format!("{} \"$@\"", command))
        .arg(command)
        .args(extra_args);
    configure_command(&mut cmd, cwd, env, io);
    cmd.stdout(Stdio::piped());
    let child = cmd.spawn().map_err(|e| {
        Error::Connection(format!(
            "failed to run shell command '{}': {}",
            command, e
        ))
    })?;
    let output = child.wait_with_output().map_err(|e| {
        Error::Connection(format!(
            "failed to wait for shell command '{}': {}",
            command, e
        ))
    })?;
    Ok(ProgramOutput {
        code: wait_status(OsStr::new("/bin/sh"), output.status)?,
        stdout: output.stdout,
    })
}

/// POSIX single-quote escapes `value` for safe interpolation into a remote shell command.
///
/// Wraps `value` in single quotes and replaces each interior `'` with `'\''`.
pub fn posix_single_quote(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('\'');
    for ch in value.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// Builds the SSH invocation for `url` running `service`
/// (`upload-pack` / `git-upload-pack`, `receive-pack` / `git-receive-pack`, or
/// `upload-archive` / `git-upload-archive`).
///
/// Precedence:
/// 1. `env_ssh_command` (`GIT_SSH_COMMAND` or `core.sshCommand`), executed via
///    `/bin/sh -c '<cmd> "$@"' _ <ssh-args...>` so shell quoting and extra flags work while
///    preserving exact argv boundaries for `-p`, destination, and remote command.
/// 2. `env_ssh` (`GIT_SSH`), executed directly with no shell wrapper.
/// 3. `default_ssh`, executed directly as the fallback client path.
///
/// Rejects non-SSH URLs, leading-dash hosts/users (SSH option injection), invalid ports,
/// unsupported services, and local `git` executables.
pub fn build_invocation(
    url: &Url,
    service: &str,
    env_ssh_command: Option<&str>,
    env_ssh: Option<&str>,
    default_ssh: &str,
) -> Result<SshInvocation> {
    let (user, host, port, path) = match url {
        Url::Ssh {
            user,
            host,
            port,
            path,
        } => {
            if *port == Some(0) {
                return Err(Error::BadUrl("SSH port 0 is invalid".into()));
            }
            (user.as_deref(), host.as_str(), *port, path.as_str())
        }
        Url::Scp { user, host, path } => (user.as_deref(), host.as_str(), None, path.as_str()),
        _ => {
            return Err(Error::BadUrl(
                "SSH invocation requires an ssh:// or SCP-style URL".into(),
            ));
        }
    };

    validate_host(host)?;
    if let Some(u) = user {
        validate_user(u)?;
    }
    validate_remote_path(path)?;

    let normalized_service = normalize_service(service)?;
    let command = resolve_ssh_command(env_ssh_command, env_ssh, default_ssh)?;

    let destination = match user {
        Some(u) => format!("{}@{}", u, host),
        None => host.to_string(),
    };
    if destination.starts_with('-') {
        return Err(Error::BadUrl(format!(
            "SSH destination '{}' must not start with '-'",
            destination
        )));
    }

    let remote_command = format!("{} {}", normalized_service, posix_single_quote(path));

    Ok(SshInvocation {
        command,
        destination,
        port,
        remote_command,
    })
}

/// Builds an SSH invocation using `GIT_SSH_COMMAND`, optional `core.sshCommand`, `GIT_SSH`,
/// and [`DEFAULT_SSH`] in Git's standard precedence order.
pub fn build_invocation_from_env(
    url: &Url,
    service: &str,
    config_ssh_command: Option<&str>,
) -> Result<SshInvocation> {
    let env_ssh_command = std::env::var("GIT_SSH_COMMAND").ok();
    let effective_ssh_command = env_ssh_command
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| config_ssh_command.filter(|s| !s.trim().is_empty()));
    let env_ssh = std::env::var("GIT_SSH").ok();
    build_invocation(
        url,
        service,
        effective_ssh_command,
        env_ssh.as_deref(),
        DEFAULT_SSH,
    )
}

/// A live SSH child process bridging the remote Git service's stdin/stdout pipes.
#[derive(Debug)]
pub struct SshChild {
    child: Child,
    stdout: Option<BufReader<ChildStdout>>,
    stdin: Option<ChildStdin>,
    stderr_handle: Option<JoinHandle<Vec<u8>>>,
    reaped: bool,
}

impl SshChild {
    /// Spawns the SSH client described by `invocation` with piped stdin/stdout/stderr.
    ///
    /// When `protocol` is `Some(ProtocolVersion::V2)`, sets `GIT_PROTOCOL=version=2` in the
    /// child environment. When `protocol` is `Some(ProtocolVersion::V1)`, removes `GIT_PROTOCOL`
    /// so classic v0/v1 servers do not inherit a stale `version=2` setting.
    pub fn spawn(invocation: &SshInvocation, protocol: Option<ProtocolVersion>) -> Result<Self> {
        validate_invocation_for_spawn(invocation)?;

        let mut cmd = Command::new(&invocation.command.program);
        cmd.args(invocation.command_line_args())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        match protocol {
            Some(ProtocolVersion::V2) => {
                cmd.env("GIT_PROTOCOL", ProtocolVersion::V2.header_value());
            }
            Some(ProtocolVersion::V1) => {
                cmd.env_remove("GIT_PROTOCOL");
            }
            None => {}
        }

        let mut child = cmd.spawn().map_err(|e| {
            Error::Connection(format!(
                "failed to spawn SSH client {:?}: {}",
                invocation.command.program, e
            ))
        })?;

        let Some(stdin) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(Error::Connection("failed to open SSH child stdin pipe".into()));
        };
        let Some(stdout) = child.stdout.take() else {
            drop(stdin);
            let _ = child.kill();
            let _ = child.wait();
            return Err(Error::Connection("failed to open SSH child stdout pipe".into()));
        };
        let Some(stderr) = child.stderr.take() else {
            drop(stdin);
            drop(stdout);
            let _ = child.kill();
            let _ = child.wait();
            return Err(Error::Connection("failed to open SSH child stderr pipe".into()));
        };

        let stderr_handle = spawn_stderr_drainer(stderr);

        Ok(SshChild {
            child,
            stdout: Some(BufReader::new(stdout)),
            stdin: Some(stdin),
            stderr_handle: Some(stderr_handle),
            reaped: false,
        })
    }

    /// Returns the OS process identifier of the spawned SSH client.
    pub fn id(&self) -> u32 {
        self.child.id()
    }

    /// Mutably borrows the buffered stdout reader, if not already taken.
    pub fn reader_mut(&mut self) -> Option<&mut BufReader<ChildStdout>> {
        self.stdout.as_mut()
    }

    /// Mutably borrows the stdin writer, if not already taken or closed.
    pub fn writer_mut(&mut self) -> Option<&mut ChildStdin> {
        self.stdin.as_mut()
    }

    /// Simultaneously borrows the buffered stdout reader and stdin writer.
    pub fn reader_writer_mut(&mut self) -> Option<(&mut BufReader<ChildStdout>, &mut ChildStdin)> {
        match (self.stdout.as_mut(), self.stdin.as_mut()) {
            (Some(r), Some(w)) => Some((r, w)),
            _ => None,
        }
    }

    /// Takes ownership of the buffered stdout reader.
    pub fn take_reader(&mut self) -> Option<BufReader<ChildStdout>> {
        self.stdout.take()
    }

    /// Takes ownership of the stdin writer.
    pub fn take_writer(&mut self) -> Option<ChildStdin> {
        self.stdin.take()
    }

    /// Takes ownership of both the buffered stdout reader and stdin writer.
    pub fn take_io(&mut self) -> Option<(BufReader<ChildStdout>, ChildStdin)> {
        match (self.stdout.take(), self.stdin.take()) {
            (Some(r), Some(w)) => Some((r, w)),
            (r, w) => {
                self.stdout = r;
                self.stdin = w;
                None
            }
        }
    }

    /// Closes the child's stdin pipe to signal EOF while keeping stdout readable.
    pub fn close_stdin(&mut self) {
        self.stdin.take();
    }

    /// Closes stdin, drains any remaining unread stdout to EOF, waits for the SSH child to exit,
    /// reaps it, and returns `Ok(())` on exit status 0 or `Err(Error::Connection(...))` with
    /// captured stderr on failure.
    pub fn finish(self) -> Result<()> {
        self.finish_with_stderr().map(|_| ())
    }

    /// Like [`SshChild::finish`], returning trimmed captured stderr on exit status 0.
    pub fn finish_with_stderr(mut self) -> Result<String> {
        self.stdin.take();
        if let Some(mut stdout) = self.stdout.take() {
            let _ = io::copy(&mut stdout, &mut io::sink());
        }

        let status = self.child.wait().map_err(|e| {
            self.reaped = true;
            let _ = self.join_stderr();
            Error::Connection(format!("failed waiting for SSH child: {}", e))
        })?;
        self.reaped = true;

        let stderr_bytes = self.join_stderr();
        let stderr_text = String::from_utf8_lossy(&stderr_bytes).trim().to_string();

        if status.success() {
            Ok(stderr_text)
        } else {
            let detail = match status.code() {
                Some(code) => format!("SSH command exited with status {}", code),
                None => "SSH command terminated by signal".to_string(),
            };
            if stderr_text.is_empty() {
                Err(Error::Connection(detail))
            } else {
                Err(Error::Connection(format!("{}: {}", detail, stderr_text)))
            }
        }
    }

    fn join_stderr(&mut self) -> Vec<u8> {
        match self.stderr_handle.take() {
            Some(handle) => handle.join().unwrap_or_default(),
            None => Vec::new(),
        }
    }
}

impl Drop for SshChild {
    fn drop(&mut self) {
        if self.reaped {
            return;
        }
        self.stdin.take();
        self.stdout.take();

        // Give a well-behaved child a short, wall-clock-bounded window to observe stdin EOF
        // and exit on its own, then kill anything still alive. The deadline (rather than a
        // fixed iteration count) keeps Drop bounded even when the test machine is loaded and
        // `sleep(1ms)` overshoots.
        let deadline = Duration::from_millis(250);
        let started = std::time::Instant::now();
        let mut exited = matches!(self.child.try_wait(), Ok(Some(_)));
        while !exited && started.elapsed() < deadline {
            thread::sleep(Duration::from_millis(1));
            exited = matches!(self.child.try_wait(), Ok(Some(_)));
        }
        if !exited {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
        self.reaped = true;
        let _ = self.join_stderr();
    }
}

fn spawn_stderr_drainer(mut stderr: ChildStderr) -> JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let mut captured = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            match stderr.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if captured.len() < MAX_STDERR_CAPTURE_BYTES {
                        let remaining = MAX_STDERR_CAPTURE_BYTES - captured.len();
                        let take = n.min(remaining);
                        captured.extend_from_slice(&buf[..take]);
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        captured
    })
}

fn has_control_or_whitespace(s: &str) -> bool {
    s.bytes()
        .any(|b| b < 0x20 || b == 0x7f || b.is_ascii_whitespace())
}

fn validate_host(host: &str) -> Result<()> {
    if host.is_empty() {
        return Err(Error::BadUrl("empty SSH host".into()));
    }
    if host.starts_with('-') {
        return Err(Error::BadUrl(format!(
            "SSH host '{}' must not start with '-' (option injection rejected)",
            host
        )));
    }
    if host.contains('@') || has_control_or_whitespace(host) {
        return Err(Error::BadUrl(format!("invalid SSH host '{}'", host)));
    }
    Ok(())
}

fn validate_user(user: &str) -> Result<()> {
    if user.is_empty() {
        return Err(Error::BadUrl("empty SSH user".into()));
    }
    if user.starts_with('-') {
        return Err(Error::BadUrl(format!(
            "SSH user '{}' must not start with '-' (option injection rejected)",
            user
        )));
    }
    if has_control_or_whitespace(user) {
        return Err(Error::BadUrl(format!("invalid SSH user '{}'", user)));
    }
    Ok(())
}

fn validate_remote_path(path: &str) -> Result<()> {
    if path.is_empty() {
        return Err(Error::BadUrl("empty remote SSH path".into()));
    }
    if path.starts_with('-') {
        return Err(Error::BadUrl(format!(
            "strange pathname '{}' blocked (remote SSH path must not start with '-')",
            path
        )));
    }
    if path.bytes().any(|b| b == 0) {
        return Err(Error::BadUrl("remote SSH path contains NUL byte".into()));
    }
    Ok(())
}

fn normalize_service(service: &str) -> Result<&'static str> {
    match service {
        "upload-pack" | "git-upload-pack" => Ok("git-upload-pack"),
        "receive-pack" | "git-receive-pack" => Ok("git-receive-pack"),
        "upload-archive" | "git-upload-archive" => Ok("git-upload-archive"),
        _ => Err(Error::Unsupported(format!(
            "unsupported SSH service '{}'",
            service
        ))),
    }
}

fn reject_local_git_binary(program: &Path) -> Result<()> {
    if program.file_name() == Some(OsStr::new("git")) {
        return Err(Error::Unsupported(
            "spawning local 'git' binary is forbidden in SSH transport".into(),
        ));
    }
    Ok(())
}

fn resolve_ssh_command(
    env_ssh_command: Option<&str>,
    env_ssh: Option<&str>,
    default_ssh: &str,
) -> Result<SshCommand> {
    if let Some(cmd) = env_ssh_command.filter(|s| !s.trim().is_empty()) {
        if cmd.bytes().any(|b| b == 0) {
            return Err(Error::BadUrl("GIT_SSH_COMMAND contains NUL byte".into()));
        }
        let trimmed = cmd.trim();
        return Ok(SshCommand {
            program: OsString::from("/bin/sh"),
            leading_args: vec![
                OsString::from("-c"),
                OsString::from(format!("{} \"$@\"", trimmed)),
                OsString::from("_"),
            ],
        });
    }

    if let Some(ssh) = env_ssh.filter(|s| !s.trim().is_empty()) {
        if ssh.bytes().any(|b| b == 0) {
            return Err(Error::BadUrl("GIT_SSH contains NUL byte".into()));
        }
        reject_local_git_binary(Path::new(ssh))?;
        return Ok(SshCommand {
            program: OsString::from(ssh),
            leading_args: Vec::new(),
        });
    }

    if default_ssh.trim().is_empty() || default_ssh.bytes().any(|b| b == 0) {
        return Err(Error::Connection("empty SSH client executable".into()));
    }
    reject_local_git_binary(Path::new(default_ssh))?;
    Ok(SshCommand {
        program: OsString::from(default_ssh),
        leading_args: Vec::new(),
    })
}

fn validate_invocation_for_spawn(inv: &SshInvocation) -> Result<()> {
    if inv.command.program.is_empty() {
        return Err(Error::Connection("empty SSH program".into()));
    }
    reject_local_git_binary(Path::new(&inv.command.program))?;
    if inv.destination.is_empty() || inv.destination.starts_with('-') {
        return Err(Error::BadUrl(format!(
            "invalid SSH destination '{}'",
            inv.destination
        )));
    }
    if inv.port == Some(0) {
        return Err(Error::BadUrl("SSH port 0 is invalid".into()));
    }
    if inv.remote_command.is_empty() {
        return Err(Error::BadUrl("empty SSH remote command".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::url::parse_url;
    use std::fs;
    use std::io::{BufRead, Write};
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_test_dir(label: &str) -> PathBuf {
        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit-ssh-test-{}-{}-{}",
            label,
            std::process::id(),
            n
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    fn write_executable_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        let script_path = dir.join(name);
        fs::write(&script_path, body).expect("write script");
        let mut perms = fs::metadata(&script_path).expect("metadata").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&script_path, perms).expect("chmod");
        script_path
    }

    fn os_vec(items: &[&str]) -> Vec<OsString> {
        items.iter().map(OsString::from).collect()
    }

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

    #[test]
    fn build_invocation_ssh_url_with_port_and_services() {
        let url = parse_url("ssh://git@example.com:2222/srv/repo.git").unwrap();

        let upload = build_invocation(&url, "upload-pack", None, None, "/usr/bin/ssh").unwrap();
        assert_eq!(upload.command.program, OsString::from("/usr/bin/ssh"));
        assert!(upload.command.leading_args.is_empty());
        assert_eq!(upload.destination, "git@example.com");
        assert_eq!(upload.port, Some(2222));
        assert_eq!(upload.remote_command, "git-upload-pack '/srv/repo.git'");
        assert_eq!(
            upload.command_line_args(),
            os_vec(&["-p", "2222", "git@example.com", "git-upload-pack '/srv/repo.git'"])
        );
        assert_eq!(
            upload.argv(),
            os_vec(&[
                "/usr/bin/ssh",
                "-p",
                "2222",
                "git@example.com",
                "git-upload-pack '/srv/repo.git'",
            ])
        );

        // Already-prefixed service names and receive-pack / upload-archive
        let upload2 =
            build_invocation(&url, "git-upload-pack", None, None, "/usr/bin/ssh").unwrap();
        assert_eq!(upload2, upload);

        let push = build_invocation(&url, "receive-pack", None, None, "/usr/bin/ssh").unwrap();
        assert_eq!(push.remote_command, "git-receive-pack '/srv/repo.git'");
        assert_eq!(
            push.command_line_args(),
            os_vec(&["-p", "2222", "git@example.com", "git-receive-pack '/srv/repo.git'"])
        );

        let push2 = build_invocation(&url, "git-receive-pack", None, None, "/usr/bin/ssh").unwrap();
        assert_eq!(push2, push);

        let archive =
            build_invocation(&url, "upload-archive", None, None, "/usr/bin/ssh").unwrap();
        assert_eq!(archive.remote_command, "git-upload-archive '/srv/repo.git'");
        let archive2 =
            build_invocation(&url, "git-upload-archive", None, None, "/usr/bin/ssh").unwrap();
        assert_eq!(archive2, archive);

        // ssh:// without port omits -p flag
        let no_port_url = parse_url("ssh://example.com/srv/repo.git").unwrap();
        let no_port =
            build_invocation(&no_port_url, "upload-pack", None, None, "/usr/bin/ssh").unwrap();
        assert_eq!(no_port.port, None);
        assert_eq!(no_port.destination, "example.com");
        assert_eq!(
            no_port.command_line_args(),
            os_vec(&["example.com", "git-upload-pack '/srv/repo.git'"])
        );

        // Unsupported service is rejected
        assert!(matches!(
            build_invocation(&url, "shell", None, None, "/usr/bin/ssh"),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn build_invocation_scp_urls_and_posix_escaping() {
        let scp_user = parse_url("git@example.com:org/repo.git").unwrap();
        let inv1 = build_invocation(&scp_user, "upload-pack", None, None, "ssh").unwrap();
        assert_eq!(inv1.command.program, OsString::from("ssh"));
        assert_eq!(inv1.destination, "git@example.com");
        assert_eq!(inv1.port, None);
        assert_eq!(inv1.remote_command, "git-upload-pack 'org/repo.git'");
        assert_eq!(
            inv1.command_line_args(),
            os_vec(&["git@example.com", "git-upload-pack 'org/repo.git'"])
        );

        let scp_host_only = parse_url("example.com:repo.git").unwrap();
        let inv2 = build_invocation(&scp_host_only, "receive-pack", None, None, "ssh").unwrap();
        assert_eq!(inv2.destination, "example.com");
        assert_eq!(inv2.port, None);
        assert_eq!(inv2.remote_command, "git-receive-pack 'repo.git'");
        assert_eq!(
            inv2.command_line_args(),
            os_vec(&["example.com", "git-receive-pack 'repo.git'"])
        );

        // Paths with spaces and single quotes (POSIX escaping)
        let tricky = Url::Scp {
            user: Some("git".into()),
            host: "example.com".into(),
            path: "/srv/my org/it's a 'repo'.git".into(),
        };
        let inv3 = build_invocation(&tricky, "upload-pack", None, None, "ssh").unwrap();
        assert_eq!(
            inv3.remote_command,
            "git-upload-pack '/srv/my org/it'\\''s a '\\''repo'\\''.git'"
        );
        assert_eq!(
            inv3.command_line_args(),
            os_vec(&[
                "git@example.com",
                "git-upload-pack '/srv/my org/it'\\''s a '\\''repo'\\''.git'",
            ])
        );

        // IPv6 host without brackets in destination
        let ipv6 = parse_url("ssh://git@[::1]:2200/srv/repo.git").unwrap();
        let inv4 = build_invocation(&ipv6, "upload-pack", None, None, "/usr/bin/ssh").unwrap();
        assert_eq!(inv4.destination, "git@::1");
        assert_eq!(inv4.port, Some(2200));
        assert_eq!(
            inv4.command_line_args(),
            os_vec(&["-p", "2200", "git@::1", "git-upload-pack '/srv/repo.git'"])
        );
    }

    #[test]
    fn precedence_git_ssh_command_over_git_ssh_over_default() {
        let url = parse_url("ssh://git@example.com:2222/srv/repo.git").unwrap();

        // 1. GIT_SSH_COMMAND wins over GIT_SSH and default_ssh
        let inv_cmd = build_invocation(
            &url,
            "upload-pack",
            Some("ssh -o BatchMode=yes -i /tmp/key"),
            Some("/custom/git-ssh"),
            "/usr/bin/ssh",
        )
        .unwrap();
        assert_eq!(inv_cmd.command.program, OsString::from("/bin/sh"));
        assert_eq!(
            inv_cmd.command.leading_args,
            os_vec(&["-c", "ssh -o BatchMode=yes -i /tmp/key \"$@\"", "_"])
        );
        assert_eq!(
            inv_cmd.command_line_args(),
            os_vec(&[
                "-c",
                "ssh -o BatchMode=yes -i /tmp/key \"$@\"",
                "_",
                "-p",
                "2222",
                "git@example.com",
                "git-upload-pack '/srv/repo.git'",
            ])
        );

        // 2. Empty GIT_SSH_COMMAND falls back to GIT_SSH (direct binary, no shell)
        let inv_ssh = build_invocation(
            &url,
            "upload-pack",
            Some("   "),
            Some("/opt/bin/my-ssh"),
            "/usr/bin/ssh",
        )
        .unwrap();
        assert_eq!(inv_ssh.command.program, OsString::from("/opt/bin/my-ssh"));
        assert!(inv_ssh.command.leading_args.is_empty());
        assert_eq!(
            inv_ssh.command_line_args(),
            os_vec(&["-p", "2222", "git@example.com", "git-upload-pack '/srv/repo.git'"])
        );

        // 3. Both unset/empty fall back to default_ssh
        let inv_default =
            build_invocation(&url, "upload-pack", None, Some(""), "/usr/bin/ssh").unwrap();
        assert_eq!(inv_default.command.program, OsString::from("/usr/bin/ssh"));
        assert!(inv_default.command.leading_args.is_empty());
        assert_eq!(
            inv_default.command_line_args(),
            os_vec(&["-p", "2222", "git@example.com", "git-upload-pack '/srv/repo.git'"])
        );
    }

    #[test]
    fn rejects_non_ssh_urls_option_injection_and_local_git() {
        // Non-SSH URLs
        for non_ssh in [
            Url::Local {
                path: "/tmp/repo.git".into(),
            },
            Url::File {
                path: "/tmp/repo.git".into(),
            },
            Url::Http {
                url: "https://example.com/repo.git".into(),
            },
        ] {
            assert!(
                matches!(
                    build_invocation(&non_ssh, "upload-pack", None, None, "/usr/bin/ssh"),
                    Err(Error::BadUrl(_))
                ),
                "expected BadUrl for {:?}",
                non_ssh
            );
        }

        // Leading-dash host injection (CVE-2017-1000117 style)
        for bad_url in [
            Url::Ssh {
                user: None,
                host: "-oProxyCommand=touch /tmp/pwn".into(),
                port: None,
                path: "/repo.git".into(),
            },
            Url::Ssh {
                user: None,
                host: "-oProxyCommand=id".into(),
                port: Some(22),
                path: "/repo.git".into(),
            },
            Url::Scp {
                user: None,
                host: "-oProxyCommand=id".into(),
                path: "repo.git".into(),
            },
            Url::Scp {
                user: Some("-oProxyCommand=id".into()),
                host: "example.com".into(),
                path: "repo.git".into(),
            },
            Url::Ssh {
                user: Some("git".into()),
                host: "-example.com".into(),
                port: None,
                path: "/repo.git".into(),
            },
            Url::Ssh {
                user: None,
                host: "example.com".into(),
                port: Some(0),
                path: "/repo.git".into(),
            },
            Url::Scp {
                user: None,
                host: "example.com".into(),
                path: "".into(),
            },
        ] {
            assert!(
                matches!(
                    build_invocation(&bad_url, "upload-pack", None, None, "/usr/bin/ssh"),
                    Err(Error::BadUrl(_))
                ),
                "expected BadUrl for {:?}",
                bad_url
            );
        }

        // Leading-dash remote paths (remote service option injection) are rejected
        for raw_bad_path in [
            "git@example.com:--upload-pack=evil",
            "git@example.com:-foo",
            "example.com:-oProxyCommand=id",
        ] {
            let parsed = parse_url(raw_bad_path).unwrap();
            assert!(
                matches!(
                    build_invocation(&parsed, "upload-pack", None, None, "/usr/bin/ssh"),
                    Err(Error::BadUrl(_))
                ),
                "expected BadUrl for leading-dash remote path {}",
                raw_bad_path
            );
            assert!(
                matches!(
                    build_invocation(&parsed, "receive-pack", None, None, "/usr/bin/ssh"),
                    Err(Error::BadUrl(_))
                ),
                "expected BadUrl for receive-pack with leading-dash remote path {}",
                raw_bad_path
            );
        }
        let ssh_leading_dash_path = Url::Ssh {
            user: Some("git".into()),
            host: "example.com".into(),
            port: None,
            path: "-foo".into(),
        };
        assert!(matches!(
            build_invocation(
                &ssh_leading_dash_path,
                "upload-pack",
                None,
                None,
                "/usr/bin/ssh"
            ),
            Err(Error::BadUrl(_))
        ));

        // Disambiguated leading-dash paths (`/-foo` and `./-foo`) remain accepted
        let ssh_slash_dash = parse_url("ssh://git@example.com/-foo").unwrap();
        let inv_slash_dash =
            build_invocation(&ssh_slash_dash, "upload-pack", None, None, "/usr/bin/ssh").unwrap();
        assert_eq!(inv_slash_dash.remote_command, "git-upload-pack '/-foo'");

        let scp_dotslash_dash = parse_url("git@example.com:./-foo").unwrap();
        let inv_dotslash_dash =
            build_invocation(&scp_dotslash_dash, "upload-pack", None, None, "/usr/bin/ssh")
                .unwrap();
        assert_eq!(inv_dotslash_dash.remote_command, "git-upload-pack './-foo'");

        // Spawning local `git` binary is rejected
        let valid_url = parse_url("ssh://git@example.com/srv/repo.git").unwrap();
        assert!(matches!(
            build_invocation(&valid_url, "upload-pack", None, Some("/usr/bin/git"), "/usr/bin/ssh"),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            build_invocation(&valid_url, "upload-pack", None, None, "git"),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn ssh_child_spawns_git_ssh_bridges_io_and_propagates_protocol() {
        let dir = temp_test_dir("git-ssh");
        let shim = write_executable_script(
            &dir,
            "fake-ssh.sh",
            r#"#!/bin/sh
printf 'PROTO=%s\n' "${GIT_PROTOCOL:-UNSET}"
printf 'ARGC=%d\n' "$#"
for a in "$@"; do
    printf 'ARG=%s\n' "$a"
done
while IFS= read -r line; do
    printf 'ECHO=%s\n' "$line"
done
"#,
        );

        let url = parse_url("ssh://git@example.com:2222/srv/repo.git").unwrap();
        let inv = build_invocation(
            &url,
            "upload-pack",
            None,
            Some(shim.to_str().unwrap()),
            DEFAULT_SSH,
        )
        .unwrap();

        // Protocol v2 sets GIT_PROTOCOL=version=2
        let mut child = SshChild::spawn(&inv, Some(ProtocolVersion::V2)).unwrap();
        assert!(child.id() > 0);
        {
            let (reader, writer) = child.reader_writer_mut().unwrap();
            writeln!(writer, "hello wire").unwrap();
            writer.flush().unwrap();
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert_eq!(line, "PROTO=version=2\n");
        }
        child.close_stdin();
        let mut rest = String::new();
        child.reader_mut().unwrap().read_to_string(&mut rest).unwrap();
        child.finish().unwrap();

        assert!(rest.contains("ARGC=4\n"));
        assert!(rest.contains("ARG=-p\n"));
        assert!(rest.contains("ARG=2222\n"));
        assert!(rest.contains("ARG=git@example.com\n"));
        assert!(rest.contains("ARG=git-upload-pack '/srv/repo.git'\n"));
        assert!(rest.contains("ECHO=hello wire\n"));

        // Protocol v1 ensures GIT_PROTOCOL is unset
        let mut child_v1 = SshChild::spawn(&inv, Some(ProtocolVersion::V1)).unwrap();
        child_v1.close_stdin();
        let mut first = String::new();
        child_v1.reader_mut().unwrap().read_line(&mut first).unwrap();
        assert_eq!(first, "PROTO=UNSET\n");
        child_v1.finish().unwrap();

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ssh_child_spawns_git_ssh_command_with_quoting_and_flags() {
        let dir = temp_test_dir("git-ssh-cmd");
        let sub = dir.join("dir with spaces");
        fs::create_dir_all(&sub).unwrap();
        let shim = write_executable_script(
            &sub,
            "fake-ssh.sh",
            r#"#!/bin/sh
for a in "$@"; do
    printf '%s\n' "$a"
done
"#,
        );

        let url = Url::Ssh {
            user: Some("git".into()),
            host: "example.com".into(),
            port: Some(2222),
            path: "/srv/my repo/it's.git".into(),
        };
        let cmd_str = format!("\"{}\" -o BatchMode=yes", shim.to_str().unwrap());
        let inv = build_invocation(&url, "receive-pack", Some(&cmd_str), None, DEFAULT_SSH).unwrap();

        let mut child = SshChild::spawn(&inv, None).unwrap();
        child.close_stdin();
        let mut out = String::new();
        child.reader_mut().unwrap().read_to_string(&mut out).unwrap();
        child.finish().unwrap();

        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(
            lines,
            vec![
                "-o",
                "BatchMode=yes",
                "-p",
                "2222",
                "git@example.com",
                "git-receive-pack '/srv/my repo/it'\\''s.git'",
            ]
        );

        // Verify that evaluating the remote command via POSIX /bin/sh recovers the exact path
        // without expanding shell metacharacters (spaces, single quotes, $, backticks, `;`)!
        let bin_dir = dir.join("fake-bin");
        fs::create_dir_all(&bin_dir).unwrap();
        let _fake_receive = write_executable_script(
            &bin_dir,
            "git-receive-pack",
            "#!/bin/sh\nprintf 'PATH=<%s>\\n' \"$1\"\n",
        );
        let checker_body = format!(
            "#!/bin/sh\n\
             while [ $# -gt 0 ]; do\n\
                 case \"$1\" in\n\
                     -p|-o) shift 2 ;;\n\
                     *) shift; break ;;\n\
                 esac\n\
             done\n\
             export PATH=\"{}:/usr/bin:/bin\"\n\
             exec /bin/sh -c \"$*\"\n",
            bin_dir.to_str().unwrap()
        );
        let checker = write_executable_script(&dir, "check-remote.sh", &checker_body);

        for raw_path in [
            "/srv/my repo/it's.git",
            "/srv/$HOME/`id`;echo pwn/\"q\"'s.git",
            "~alice/my repo.git",
        ] {
            let meta_url = Url::Ssh {
                user: Some("git".into()),
                host: "example.com".into(),
                port: Some(2222),
                path: raw_path.into(),
            };
            let inv2 = build_invocation(
                &meta_url,
                "receive-pack",
                None,
                Some(checker.to_str().unwrap()),
                DEFAULT_SSH,
            )
            .unwrap();
            let mut child2 = SshChild::spawn(&inv2, None).unwrap();
            child2.close_stdin();
            let mut out2 = String::new();
            child2.reader_mut().unwrap().read_to_string(&mut out2).unwrap();
            child2.finish().unwrap();
            assert_eq!(out2, format!("PATH=<{}>\n", raw_path));
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ssh_child_validates_manual_invocations_and_missing_binary() {
        let bad_git = SshInvocation {
            command: SshCommand {
                program: OsString::from("/usr/bin/git"),
                leading_args: vec![],
            },
            destination: "example.com".into(),
            port: None,
            remote_command: "git-upload-pack '/repo.git'".into(),
        };
        assert!(matches!(
            SshChild::spawn(&bad_git, None),
            Err(Error::Unsupported(_))
        ));

        let bad_host = SshInvocation {
            command: SshCommand {
                program: OsString::from("/usr/bin/ssh"),
                leading_args: vec![],
            },
            destination: "-oProxyCommand=id".into(),
            port: None,
            remote_command: "git-upload-pack '/repo.git'".into(),
        };
        assert!(matches!(
            SshChild::spawn(&bad_host, None),
            Err(Error::BadUrl(_))
        ));

        let missing = SshInvocation {
            command: SshCommand {
                program: OsString::from("/nonexistent-rgit-ssh-client-binary"),
                leading_args: vec![],
            },
            destination: "example.com".into(),
            port: None,
            remote_command: "git-upload-pack '/repo.git'".into(),
        };
        assert!(matches!(
            SshChild::spawn(&missing, None),
            Err(Error::Connection(_))
        ));
    }

    #[test]
    fn ssh_child_take_io_and_partial_take_preserves_remaining_handle() {
        let dir = temp_test_dir("take-io");
        let shim = write_executable_script(
            &dir,
            "echo-ssh.sh",
            "#!/bin/sh\nwhile IFS= read -r line; do printf 'GOT:%s\\n' \"$line\"; done\n",
        );
        let url = parse_url("git@example.com:org/repo.git").unwrap();
        let inv = build_invocation(
            &url,
            "upload-pack",
            None,
            Some(shim.to_str().unwrap()),
            DEFAULT_SSH,
        )
        .unwrap();

        let mut child = SshChild::spawn(&inv, None).unwrap();
        let (mut reader, mut writer) = child.take_io().unwrap();
        assert!(child.reader_mut().is_none());
        assert!(child.writer_mut().is_none());
        writeln!(writer, "ping").unwrap();
        writer.flush().unwrap();
        drop(writer);
        let mut out = String::new();
        reader.read_to_string(&mut out).unwrap();
        assert_eq!(out, "GOT:ping\n");
        child.finish().unwrap();

        // Taking reader first causes take_io() to return None while keeping writer intact
        let mut child2 = SshChild::spawn(&inv, None).unwrap();
        let mut reader2 = child2.take_reader().unwrap();
        assert!(child2.take_io().is_none());
        let mut writer2 = child2.take_writer().unwrap();
        writeln!(writer2, "pong").unwrap();
        drop(writer2);
        let mut out2 = String::new();
        reader2.read_to_string(&mut out2).unwrap();
        assert_eq!(out2, "GOT:pong\n");
        child2.finish().unwrap();

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ssh_child_captures_stderr_on_failure_and_drains_large_stderr() {
        let dir = temp_test_dir("stderr");
        let fail_shim = write_executable_script(
            &dir,
            "fail-ssh.sh",
            r#"#!/bin/sh
echo "Permission denied (publickey)." >&2
exit 255
"#,
        );
        let url = parse_url("git@example.com:org/repo.git").unwrap();
        let inv = build_invocation(
            &url,
            "upload-pack",
            None,
            Some(fail_shim.to_str().unwrap()),
            DEFAULT_SSH,
        )
        .unwrap();

        let child = SshChild::spawn(&inv, None).unwrap();
        let err = child.finish().unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("255"), "unexpected error: {}", msg);
        assert!(
            msg.contains("Permission denied (publickey)."),
            "missing stderr in error: {}",
            msg
        );

        // Large stderr (>128 KiB) must not deadlock while writing stdout
        let noisy_shim = write_executable_script(
            &dir,
            "noisy-ssh.sh",
            r#"#!/bin/sh
i=0
chunk="0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
while [ "$i" -lt 2500 ]; do
    printf '%s\n' "$chunk" >&2
    i=$((i + 1))
done
printf 'STDOUT_OK\n'
"#,
        );
        let inv_noisy = build_invocation(
            &url,
            "upload-pack",
            None,
            Some(noisy_shim.to_str().unwrap()),
            DEFAULT_SSH,
        )
        .unwrap();
        let mut child_noisy = SshChild::spawn(&inv_noisy, None).unwrap();
        let mut out = String::new();
        child_noisy.reader_mut().unwrap().read_to_string(&mut out).unwrap();
        assert_eq!(out, "STDOUT_OK\n");
        let stderr = child_noisy.finish_with_stderr().unwrap();
        assert!(!stderr.is_empty());
        assert!(stderr.len() <= MAX_STDERR_CAPTURE_BYTES);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ssh_child_finish_drains_large_unread_stdout_without_deadlock() {
        let dir = temp_test_dir("unread-stdout");
        // Emit 1 header line followed by >256 KiB of stdout (well above the ~64 KiB OS pipe
        // buffer) without reading stdin, so `finish()` must drain stdout before waiting.
        let bulk_shim = write_executable_script(
            &dir,
            "bulk-stdout.sh",
            r#"#!/bin/sh
printf 'FIRST_LINE\n'
chunk="0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
line="${chunk}${chunk}${chunk}${chunk}"
i=0
while [ "$i" -lt 1024 ]; do
    printf '%s\n' "$line"
    i=$((i + 1))
done
"#,
        );
        let url = parse_url("git@example.com:org/repo.git").unwrap();
        let inv = build_invocation(
            &url,
            "upload-pack",
            None,
            Some(bulk_shim.to_str().unwrap()),
            DEFAULT_SSH,
        )
        .unwrap();

        let start = std::time::Instant::now();
        let mut child = SshChild::spawn(&inv, None).unwrap();
        let mut first = String::new();
        child.reader_mut().unwrap().read_line(&mut first).unwrap();
        assert_eq!(first, "FIRST_LINE\n");
        // Leave >256 KiB of stdout unread and finish immediately: must not deadlock or SIGPIPE-fail.
        child.finish().unwrap();
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "finish() took too long draining unread stdout: {:?}",
            start.elapsed()
        );

        // Also test finish_with_stderr when both >128 KiB stdout and stderr are unread.
        let bulk_both_shim = write_executable_script(
            &dir,
            "bulk-both.sh",
            r#"#!/bin/sh
printf 'HEADER\n'
printf 'diag-note\n' >&2
chunk="0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
line="${chunk}${chunk}${chunk}${chunk}"
i=0
while [ "$i" -lt 600 ]; do
    printf '%s\n' "$line"
    i=$((i + 1))
done
"#,
        );
        let inv_both = build_invocation(
            &url,
            "upload-pack",
            None,
            Some(bulk_both_shim.to_str().unwrap()),
            DEFAULT_SSH,
        )
        .unwrap();
        let mut child2 = SshChild::spawn(&inv_both, None).unwrap();
        let mut header = String::new();
        child2.reader_mut().unwrap().read_line(&mut header).unwrap();
        assert_eq!(header, "HEADER\n");
        let stderr = child2.finish_with_stderr().unwrap();
        assert_eq!(stderr, "diag-note");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ssh_child_drop_reaps_cleanly_without_finish() {
        let dir = temp_test_dir("drop");
        let wait_shim = write_executable_script(
            &dir,
            "wait-stdin.sh",
            r#"#!/bin/sh
printf 'READY\n'
cat >/dev/null
"#,
        );
        let url = parse_url("git@example.com:org/repo.git").unwrap();
        let inv = build_invocation(
            &url,
            "upload-pack",
            None,
            Some(wait_shim.to_str().unwrap()),
            DEFAULT_SSH,
        )
        .unwrap();

        {
            let mut child = SshChild::spawn(&inv, None).unwrap();
            let mut line = String::new();
            child.reader_mut().unwrap().read_line(&mut line).unwrap();
            assert_eq!(line, "READY\n");
            // Drop without calling finish(): must close stdin and reap cleanly.
        }

        // Child that ignores stdin EOF must still be killed and reaped promptly on Drop.
        let stuck_shim = write_executable_script(
            &dir,
            "stuck-ssh.sh",
            "#!/bin/sh\nprintf 'STUCK\\n'\nexec sleep 30\n",
        );
        let inv_stuck = build_invocation(
            &url,
            "upload-pack",
            None,
            Some(stuck_shim.to_str().unwrap()),
            DEFAULT_SSH,
        )
        .unwrap();
        let mut child = SshChild::spawn(&inv_stuck, None).unwrap();
        let mut line = String::new();
        child.reader_mut().unwrap().read_line(&mut line).unwrap();
        assert_eq!(line, "STUCK\n");
        // Measure only the Drop itself: spawn latency is not part of the reaping contract.
        let start = std::time::Instant::now();
        drop(child);
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "Drop took too long to reap unresponsive child: {:?}",
            start.elapsed()
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_program_returns_verbatim_exit_code() {
        let code = run_program(
            OsStr::new("/bin/sh"),
            &os_vec(&["-c", "exit 0"]),
            None,
            &ProgramEnv::default(),
            ProgramIo::INHERIT,
        )
        .unwrap();
        assert_eq!(code, 0);

        let code = run_program(
            OsStr::new("/bin/sh"),
            &os_vec(&["-c", "exit 7"]),
            None,
            &ProgramEnv::default(),
            ProgramIo::INHERIT,
        )
        .unwrap();
        assert_eq!(code, 7);
    }

    #[test]
    fn run_shell_binds_extra_args_as_distinct_argv() {
        // The extra arguments are appended as `"$@"` to the configured command, exactly like
        // Git's `prepare_shell_cmd()`. A helper script observes them as separate argv entries.
        let dir = temp_test_dir("shell-args");
        let script = write_executable_script(
            &dir,
            "check-args.sh",
            "#!/bin/sh\ntest \"$#\" = 3 && test \"$1\" = 'a b' && test \"$2\" = '' && test \"$3\" = \"it's\"\n",
        );
        let command = posix_single_quote(script.to_str().unwrap());
        let code = run_shell(
            &command,
            &os_vec(&["a b", "", "it's"]),
            None,
            &ProgramEnv::default(),
            ProgramIo::INHERIT,
        )
        .unwrap();
        assert_eq!(code, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_shell_propagates_exit_code() {
        let code = run_shell(
            "exit 42",
            &[],
            None,
            &ProgramEnv::default(),
            ProgramIo::INHERIT,
        )
        .unwrap();
        assert_eq!(code, 42);
    }

    #[test]
    fn run_shell_capture_returns_stdout_and_exit_code() {
        let dir = temp_test_dir("shell-capture");
        let script = write_executable_script(
            &dir,
            "print-args.sh",
            "#!/bin/sh\nprintf '%s:%s' \"$1\" \"$2\"\n",
        );
        let command = posix_single_quote(script.to_str().unwrap());
        let output = run_shell_capture(
            &command,
            &os_vec(&["a b", "c"]),
            None,
            &ProgramEnv::default(),
            ProgramIo::INHERIT,
        )
        .unwrap();
        assert_eq!(output.stdout, b"a b:c");
        assert_eq!(output.code, 0);

        let output = run_shell_capture(
            "printf partial; exit 9",
            &[],
            None,
            &ProgramEnv::default(),
            ProgramIo::INHERIT,
        )
        .unwrap();
        assert_eq!(output.stdout, b"partial");
        assert_eq!(output.code, 9);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn program_env_sets_and_removes_variables() {
        let mut env = ProgramEnv::default();
        env.with("RGIT_PROBE", "a b").without("RGIT_REMOVED");
        assert!(!env.is_empty());
        // The child starts with the parent environment, so make sure RGIT_REMOVED is absent
        // regardless of what the test runner exported.
        let code = run_program(
            OsStr::new("/bin/sh"),
            &os_vec(&[
                "-c",
                "test \"$RGIT_PROBE\" = 'a b' && test -z \"${RGIT_REMOVED+x}\"",
            ]),
            None,
            &env,
            ProgramIo::INHERIT,
        )
        .unwrap();
        assert_eq!(code, 0);
        assert!(ProgramEnv::default().is_empty());
    }

    #[test]
    fn run_program_rejects_local_git_binary() {
        for program in ["git", "/usr/bin/git", "/usr/local/bin/git"] {
            let err = run_program(
                OsStr::new(program),
                &[],
                None,
                &ProgramEnv::default(),
                ProgramIo::INHERIT,
            )
            .unwrap_err();
            assert!(
                matches!(&err, Error::Unsupported(msg) if msg.contains("forbidden")),
                "expected forbidden-git rejection for {program}, got {err:?}"
            );
        }
    }

    #[test]
    fn spawn_error_classifies_enoexec_as_exec_format() {
        let err = classify_spawn_error(
            OsStr::new("/tmp/plain-script"),
            io::Error::from_raw_os_error(ENOEXEC),
        );
        assert!(
            matches!(&err, Error::ExecFormat(p) if p == OsStr::new("/tmp/plain-script")),
            "expected ExecFormat, got {err:?}"
        );

        let err = classify_spawn_error(
            OsStr::new("/tmp/plain-script"),
            io::Error::from_raw_os_error(13),
        );
        assert!(
            matches!(&err, Error::Connection(msg) if msg.contains("Permission denied")),
            "expected Connection for EACCES, got {err:?}"
        );
    }

    #[test]
    fn run_program_runs_shebangless_script_via_kernel_spawn_fallback() {
        let dir = temp_test_dir("enoexec");
        let script = write_executable_script(&dir, "plain-script", "exit 0\n");
        let code = run_program(
            script.as_os_str(),
            &[],
            None,
            &ProgramEnv::default(),
            ProgramIo::NULL,
        )
        .unwrap();
        assert_eq!(code, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_program_signal_death_is_error() {
        let err = run_program(
            OsStr::new("/bin/sh"),
            &os_vec(&["-c", "kill -TERM $$"]),
            None,
            &ProgramEnv::default(),
            ProgramIo::NULL,
        )
        .unwrap_err();
        assert!(
            matches!(&err, Error::Connection(msg) if msg.contains("signal")),
            "expected signal-death error, got {err:?}"
        );
    }
}
