//! User-program execution facade for Git extension points.
//!
//! Git deliberately executes repository-owner-configured programs at a few well-defined
//! extension points: editors, hooks, `!alias` shell commands, `GIT_EXTERNAL_DIFF`, custom
//! merge drivers/strategies and `trailer.*.command`. All of those calls funnel through this
//! module so the workspace keeps a single process boundary
//! ([`rgit_transport::ssh::run_program`] / [`run_shell`]) and never spawns a `git`
//! implementation to do Git's own work.
//!
//! Hidden invariants:
//! - Extension programs run with `GIT_PREFIX` set to the repository-relative prefix of the
//!   caller's cwd (`""` at the top level), matching Git aliases and hooks.
//! - Editor invocation follows `prepare_shell_cmd()`: the configured command line is parsed by
//!   `/bin/sh` and the edited path is appended as `"$@"`, so paths with spaces/quotes are safe.
//! - `GIT_EDITOR` / `core.editor` win; `VISUAL` is consulted only on a non-dumb terminal (both
//!   an unset `TERM` and `TERM=dumb` are dumb); `EDITOR` is the last user value; a dumb terminal
//!   without any of them resolves to `None` and callers must emit
//!   "Terminal is dumb, but EDITOR unset".
//! - Set-but-empty editor values are preserved (they suppress lower-precedence sources); only
//!   an actually unset variable/config key falls through.
//! - `resolve_editor`/`resolve_sequence_editor` are the only editor policy in the workspace;
//!   `git var` and every rebase/sequencer/cherry-pick call site route through them.
//! - `edit_text`/`edit_content_file` run from the worktree top and export `GIT_PREFIX` when
//!   given a [`Repo`], so rebase/sequencer editors behave like Git even from a subdirectory.
//! - Hooks are skipped when missing or not executable, mirroring Git; exec-format failures fall
//!   back to `/bin/sh <program>` so shebang-less scripts still run like Git on POSIX.
//! - Non-zero exits are surfaced to the caller with the program's exact code; signal deaths are
//!   reported as failures rather than pretending success.
//! - `!alias` bodies that are not a pure `git ...` invocation run through `/bin/sh` from the
//!   repository top (or the invocation directory outside a repo), with only `GIT_PREFIX`
//!   injected; repository-discovery variables inherited from the caller are never rewritten.
//! - `GIT_EXTERNAL_DIFF` / `diff.external` run through the same shell boundary with Git's
//!   seven-argument contract and a captured stdout so `--output` still works.
//! - [`find_program_on_path`] is pure PATH probing for external merge strategies; it never
//!   spawns anything and refuses a program whose basename is `git` (Git's own work stays
//!   in-process). Launch still goes through [`run_executable`].
//! - [`run_trailer_command`] binds `trailer.<token>.cmd` values as real argv (`$1`) and only
//!   substitutes the first literal `$ARG` in the deprecated `trailer.<token>.command` form.
//!   A *successful* command may produce an empty value (Git then applies an empty trailer);
//!   only spawn failures and non-zero exits yield `None`.
//! - [`run_filter_command`] feeds bytes through a unique private temp directory (stdin/stdout
//!   redirection) because the process facade exposes no pipe primitive; the directory is
//!   removed on every path, and output bytes are never decoded or line-split.

use crate::cli_util::CliError;
use crate::repo::Repo;
use rgit_refs_config::Config;
use rgit_transport::{
    run_program, run_shell, run_shell_capture, Error as TransportError, ProgramEnv, ProgramIo,
};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Prefixes an execution failure with a stable, user-facing context.
fn to_cli_error(context: &str, err: TransportError) -> CliError {
    CliError::fail(format!("{}: {}", context, err))
}

/// Environment additions for extension programs: `GIT_PREFIX` plus optional explicit values.
///
/// `GIT_PREFIX` is always present (empty at the repository top) so scripts can resolve
/// repository-relative paths exactly like with `git`.
pub(crate) fn extension_env(repo: &Repo, set: &[(&str, String)]) -> ProgramEnv {
    let mut env = ProgramEnv::default();
    env.with("GIT_PREFIX", repo.prefix().to_string());
    for (name, value) in set {
        env.with(*name, value.clone());
    }
    env
}

/// Runs an arbitrary shell command line, appending `args` as `"$@"` (Git alias/external hooks).
pub(crate) fn run_shell_line(
    command: &str,
    args: &[String],
    cwd: Option<&Path>,
    env: &ProgramEnv,
    io: ProgramIo,
) -> Result<i32, CliError> {
    let os_args: Vec<OsString> = args.iter().map(OsString::from).collect();
    run_shell(command, &os_args, cwd, env, io).map_err(|e| to_cli_error("failed to run command", e))
}

/// Runs an arbitrary shell command line and captures stdout (`GIT_EXTERNAL_DIFF`).
pub(crate) fn run_shell_line_capture(
    command: &str,
    args: &[String],
    cwd: Option<&Path>,
    env: &ProgramEnv,
    io: ProgramIo,
) -> Result<(i32, Vec<u8>), CliError> {
    let os_args: Vec<OsString> = args.iter().map(OsString::from).collect();
    let output = run_shell_capture(command, &os_args, cwd, env, io)
        .map_err(|e| to_cli_error("failed to run command", e))?;
    Ok((output.code, output.stdout))
}

/// Runs an extension program directly (`hook`, merge driver) with a shell fallback when the
/// kernel reports `ENOEXEC` (a shebang-less script), matching Git's `run-command` behavior.
///
/// Permission errors and other spawn failures are *not* retried through the shell.
pub(crate) fn run_executable(
    path: &Path,
    args: &[OsString],
    cwd: Option<&Path>,
    env: &ProgramEnv,
    io: ProgramIo,
) -> Result<i32, CliError> {
    match run_program(path.as_os_str(), args, cwd, env, io) {
        Ok(code) => Ok(code),
        Err(TransportError::ExecFormat(_)) => run_shell(&shell_quote(path), args, cwd, env, io)
            .map_err(|e| to_cli_error("failed to run program", e)),
        Err(e) => Err(to_cli_error("failed to run program", e)),
    }
}

/// Single-quotes a path for a POSIX shell command line.
pub(crate) fn shell_quote(path: &Path) -> String {
    rgit_transport::ssh::posix_single_quote(&path.to_string_lossy())
}

/// Cwd for extension programs: the worktree top, or the git directory when bare.
fn extension_cwd(repo: &Repo) -> PathBuf {
    repo.paths()
        .work_tree()
        .unwrap_or_else(|| repo.paths().git_dir())
        .to_path_buf()
}

/// Locates an executable named `name` on `PATH` (Git's `find_program_in_path`).
///
/// This is *pure probing*: it never spawns the candidate and never bypasses
/// [`run_executable`] / [`run_program`], so the workspace keeps one subprocess boundary.
/// A bare name is searched component-by-component; a name containing `/` is treated as a
/// path and checked directly. Non-executable files are ignored. A program whose basename is
/// exactly `git` is never returned, mirroring the spawn-time rejection: custom strategies are
/// `git-merge-<name>` helpers, never a local Git implementation.
pub(crate) fn find_program_on_path(name: &str) -> Option<PathBuf> {
    let candidate = Path::new(name);
    let is_git = candidate.file_name() == Some(std::ffi::OsStr::new("git"));
    if name.contains('/') {
        if is_git {
            return None;
        }
        return is_executable(candidate).then(|| candidate.to_path_buf());
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(name);
        if is_executable(&candidate) {
            return (!is_git).then_some(candidate);
        }
    }
    None
}

/// Runs a configured trailer command and returns its trimmed stdout.
///
/// `trailer.<token>.cmd` receives the trailer value as `$1` (bound as a real argv entry, so
/// shell metacharacters and spaces are safe). The deprecated
/// `trailer.<token>.command` form passes nothing and instead replaces the *first* literal
/// `$ARG` in the command line with the value, exactly like Git. Both run through `/bin/sh`
/// from the worktree top with `GIT_PREFIX` exported. Non-zero exits and spawn failures yield
/// `None`; a successful command whose output trims to an empty string still yields `Some("")`
/// because Git applies an empty trailer value in that case.
pub(crate) fn run_trailer_command(
    repo: &Repo,
    command: &str,
    value: &str,
    pass_argument: bool,
) -> Option<String> {
    let cwd = extension_cwd(repo);
    let env = extension_env(repo, &[]);
    let (cmdline, args) = if pass_argument {
        (command.to_string(), vec![value.to_string()])
    } else {
        let substituted = match command.find("$ARG") {
            Some(pos) => format!("{}{}{}", &command[..pos], value, &command[pos + 4..]),
            None => command.to_string(),
        };
        (substituted, Vec::new())
    };
    let (code, stdout) =
        run_shell_line_capture(&cmdline, &args, Some(&cwd), &env, ProgramIo::NULL_STDIN).ok()?;
    if code != 0 {
        return None;
    }
    Some(String::from_utf8_lossy(&stdout).trim().to_string())
}

/// Creates a unique private (0700) directory under the system temp directory.
///
/// `create_dir` (not `create_dir_all`) makes collisions with a stale directory from an earlier
/// crashed process observable, in which case the next sequence number is tried.
pub(crate) fn private_temp_dir(prefix: &str) -> Option<PathBuf> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
    for _ in 0..64 {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("rgit-{}-{}-{}", prefix, std::process::id(), seq));
        match std::fs::create_dir(&dir) {
            Ok(()) => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
                }
                return Some(dir);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(_) => return None,
        }
    }
    None
}

/// Runs a configured content filter (`filter.<driver>.clean` / `.smudge`) through the shell.
///
/// The input bytes are written to `stdin` inside a unique private temp directory and the shell
/// command's stdin/stdout are redirected to files there; output is read back verbatim, so NUL
/// bytes and invalid UTF-8 survive. Returns `None` for a non-zero exit or spawn failure so the
/// caller can apply Git's filter-error policy. The temp directory is removed on every path.
pub(crate) fn run_filter_command(repo: &Repo, command: &str, input: &[u8]) -> Option<Vec<u8>> {
    let dir = private_temp_dir("filter")?;
    let result = (|| {
        let input_path = dir.join("stdin");
        let output_path = dir.join("stdout");
        std::fs::write(&input_path, input).ok()?;
        // `exec` with only redirections applies them to the shell itself, so every command in
        // the user's command line (not just the last) reads stdin and writes stdout here.
        let cmdline = format!(
            "exec < {} > {}; {}",
            shell_quote(&input_path),
            shell_quote(&output_path),
            command
        );
        let cwd = extension_cwd(repo);
        let env = extension_env(repo, &[]);
        let (code, _stdout) =
            run_shell_line_capture(&cmdline, &[], Some(&cwd), &env, ProgramIo::NULL_STDIN).ok()?;
        if code != 0 {
            return None;
        }
        std::fs::read(&output_path).ok()
    })();
    let _ = std::fs::remove_dir_all(&dir);
    result
}

fn env_value(name: &str) -> Option<String> {
    // `getenv()` distinguishes unset from set-but-empty; an explicitly empty editor is still
    // a user choice and must win over lower-precedence sources (and must not fall back to `vi`).
    std::env::var(name).ok()
}

fn terminal_is_dumb() -> bool {
    // Mirrors Git's `is_terminal_dumb()`: an unset `TERM` is just as dumb as `TERM=dumb`.
    match std::env::var_os("TERM") {
        Some(term) => term == "dumb",
        None => true,
    }
}

/// Resolves the editor exactly like Git's `git_editor()` (see `editor.c` / `var.c`).
///
/// Precedence: `GIT_EDITOR`, `core.editor`, `VISUAL` (only when the terminal is not dumb),
/// `EDITOR`, then `vi`. Returns `None` only when the terminal is dumb and nothing is set, which
/// is Git's "Terminal is dumb, but EDITOR unset" condition. Explicitly empty values are kept:
/// they are set (`getenv` returns `""`), so they suppress every lower-precedence source.
pub(crate) fn resolve_editor_opt(config: &Config) -> Option<String> {
    let dumb = terminal_is_dumb();
    env_value("GIT_EDITOR")
        .or_else(|| config.get("core.editor"))
        .or_else(|| if dumb { None } else { env_value("VISUAL") })
        .or_else(|| env_value("EDITOR"))
        .or_else(|| if dumb { None } else { Some("vi".to_string()) })
}

/// Resolves the editor, surfacing Git's exact dumb-terminal failure when none is configured.
///
/// This is the only editor resolver in the workspace; `git var`, commit/merge editors and the
/// sequencer all go through it (directly or via [`resolve_editor_opt`]).
pub(crate) fn resolve_editor(config: &Config) -> Result<String, CliError> {
    resolve_editor_opt(config)
        .ok_or_else(|| CliError::fatal("Terminal is dumb, but EDITOR unset"))
}

/// Resolves the sequence editor: `GIT_SEQUENCE_EDITOR`, `sequence.editor`, then the normal
/// editor (`git_sequence_editor()` in Git). Explicitly empty values are preserved.
pub(crate) fn resolve_sequence_editor_opt(config: &Config) -> Option<String> {
    env_value("GIT_SEQUENCE_EDITOR")
        .or_else(|| config.get("sequence.editor"))
        .or_else(|| resolve_editor_opt(config))
}

/// Resolves the sequence editor, surfacing Git's exact dumb-terminal failure when none exists.
pub(crate) fn resolve_sequence_editor(config: &Config) -> Result<String, CliError> {
    resolve_sequence_editor_opt(config)
        .ok_or_else(|| CliError::fatal("Terminal is dumb, but EDITOR unset"))
}

/// Owned execution context for editor callbacks that outlive a borrow of [`Repo`].
///
/// Editors run from the worktree top (matching the rebase/sequencer contract) and always see
/// `GIT_PREFIX` set to the invocation prefix, even when the callback itself is `'static`.
#[derive(Clone, Debug, Default)]
pub(crate) struct EditorContext {
    cwd: Option<PathBuf>,
    env: ProgramEnv,
}

impl EditorContext {
    /// Captures the worktree-top cwd and `GIT_PREFIX` for `repo`.
    pub(crate) fn for_repo(repo: &Repo) -> Self {
        let cwd = repo.paths().work_tree().map(Path::to_path_buf);
        let mut env = ProgramEnv::default();
        env.with("GIT_PREFIX", repo.prefix().to_string());
        Self { cwd, env }
    }

    /// Captures the context for an optional repository (defaults to an empty environment).
    pub(crate) fn optional(repo: Option<&Repo>) -> Self {
        repo.map(Self::for_repo).unwrap_or_default()
    }
}

/// Runs `editor` on `path` from `cwd`, exactly like Git's `launch_editor()`.
///
/// The editor command line is parsed by `/bin/sh`; `path` is appended as `"$@"` so filenames
/// with spaces or quotes stay a single argv entry.
pub(crate) fn launch_editor(
    editor: &str,
    path: &Path,
    repo: Option<&Repo>,
    cwd: Option<&Path>,
) -> Result<(), CliError> {
    let env = match repo {
        Some(repo) => extension_env(repo, &[]),
        None => ProgramEnv::default(),
    };
    launch_editor_in(editor, path, cwd, &env)
}

fn launch_editor_in(
    editor: &str,
    path: &Path,
    cwd: Option<&Path>,
    env: &ProgramEnv,
) -> Result<(), CliError> {
    let file = path.to_string_lossy().into_owned();
    let code = run_shell_line(
        editor,
        std::slice::from_ref(&file),
        cwd,
        env,
        ProgramIo::INHERIT,
    )?;
    if code != 0 {
        return Err(CliError::fail(format!(
            "There was a problem with the editor '{}'.",
            editor
        )));
    }
    Ok(())
}

/// Writes `content` to `path`, runs `editor` on it, and returns the edited bytes.
///
/// When `cwd` is omitted but `repo` is present, the editor runs from the worktree top with
/// `GIT_PREFIX` exported, matching Git's rebase/sequencer editor invocations.
pub(crate) fn edit_content_file(
    editor: &str,
    path: &Path,
    content: &[u8],
    repo: Option<&Repo>,
    cwd: Option<&Path>,
) -> Result<Vec<u8>, CliError> {
    let ctx = EditorContext::optional(repo);
    let effective_cwd = cwd.map(Path::to_path_buf).or_else(|| ctx.cwd.clone());
    edit_content_file_in(editor, path, content, effective_cwd.as_deref(), &ctx.env)
}

fn edit_content_file_in(
    editor: &str,
    path: &Path,
    content: &[u8],
    cwd: Option<&Path>,
    env: &ProgramEnv,
) -> Result<Vec<u8>, CliError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(CliError::from)?;
    }
    std::fs::write(path, content).map_err(CliError::from)?;
    launch_editor_in(editor, path, cwd, env)?;
    std::fs::read(path).map_err(CliError::from)
}

/// Writes `content` to `dir/file_name`, runs `editor` on it, and returns the edited text.
///
/// Used by rebase/sequencer for `git-rebase-todo` and `COMMIT_EDITMSG` buffers that the library
/// exposes as strings through its editor callbacks. Invalid UTF-8 is replaced lossily, matching
/// the text-oriented callbacks.
pub(crate) fn edit_text(
    editor: &str,
    content: &str,
    dir: &Path,
    file_name: &str,
    repo: Option<&Repo>,
) -> Result<String, CliError> {
    let ctx = EditorContext::optional(repo);
    edit_text_in_context(editor, content, dir, file_name, &ctx)
}

/// [`edit_text`] using a pre-captured [`EditorContext`] (for `'static` sequencer callbacks).
pub(crate) fn edit_text_in_context(
    editor: &str,
    content: &str,
    dir: &Path,
    file_name: &str,
    ctx: &EditorContext,
) -> Result<String, CliError> {
    let path = dir.join(file_name);
    let edited = edit_content_file_in(
        editor,
        &path,
        content.as_bytes(),
        ctx.cwd.as_deref(),
        &ctx.env,
    )?;
    Ok(String::from_utf8_lossy(&edited).into_owned())
}

/// Returns the hook path Git would run for `name`: `core.hooksPath` (absolute, or relative to
/// the worktree top) when configured, otherwise `<common-dir>/hooks/<name>`.
pub(crate) fn hook_path(repo: &Repo, name: &str) -> PathBuf {
    if let Some(hooks_path) = repo.config().get("core.hooksPath") {
        if !hooks_path.is_empty() {
            let base = Path::new(&hooks_path);
            let root = if base.is_absolute() {
                base.to_path_buf()
            } else {
                repo.paths()
                    .work_tree()
                    .unwrap_or_else(|| repo.paths().git_dir())
                    .join(base)
            };
            return root.join(name);
        }
    }
    repo.paths().common_dir().join("hooks").join(name)
}

/// True when `path` looks runnable: a regular file with at least one execute bit.
fn is_executable(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        match std::fs::metadata(path) {
            Ok(meta) => meta.is_file() && meta.permissions().mode() & 0o111 != 0,
            Err(_) => false,
        }
    }
    #[cfg(not(unix))]
    {
        path.is_file()
    }
}

/// Runs the named hook if present and executable.
///
/// Returns `Ok(())` when the hook is absent (Git silently skips missing hooks) or exits 0;
/// returns a failure carrying the hook's exit code otherwise.
pub(crate) fn run_hook(
    repo: &Repo,
    name: &str,
    args: &[String],
    extra_env: &[(&str, String)],
    io: ProgramIo,
) -> Result<(), CliError> {
    let path = hook_path(repo, name);
    if !is_executable(&path) {
        return Ok(());
    }
    let cwd = repo
        .paths()
        .work_tree()
        .unwrap_or_else(|| repo.paths().git_dir())
        .to_path_buf();
    let env = extension_env(repo, extra_env);
    let os_args: Vec<OsString> = args.iter().map(OsString::from).collect();
    let code = run_executable(&path, &os_args, Some(&cwd), &env, io)?;
    if code != 0 {
        return Err(CliError::new(code, format!("{} hook declined", name)));
    }
    Ok(())
}

/// Environment additions for the commit-hook family.
///
/// Git exports `GIT_AUTHOR_NAME` / `GIT_AUTHOR_EMAIL` for commit hooks (including a
/// command-line `--author`) and uses `GIT_EDITOR=:` to tell hooks that no editor will run.
fn commit_hook_env<'a>(
    editor_used: bool,
    extra_env: &'a [(&'a str, String)],
) -> Vec<(&'a str, String)> {
    let mut env = extra_env.to_vec();
    if !editor_used {
        env.push(("GIT_EDITOR", ":".to_string()));
    }
    env
}

/// Runs `pre-commit` unless `--no-verify` was requested.
pub(crate) fn run_pre_commit_hook(
    repo: &Repo,
    no_verify: bool,
    editor_used: bool,
    extra_env: &[(&str, String)],
) -> Result<(), CliError> {
    if no_verify {
        return Ok(());
    }
    let env = commit_hook_env(editor_used, extra_env);
    run_hook(repo, "pre-commit", &[], &env, ProgramIo::INHERIT)
}

/// Runs `prepare-commit-msg` (never suppressed by `--no-verify`).
///
/// `source` is Git's second argument (`message`, `template`, `merge`, `squash`, or `commit`);
/// `detail` is the optional third argument carrying the original commit for `commit`.
pub(crate) fn run_prepare_commit_msg_hook(
    repo: &Repo,
    message_path: &Path,
    source: Option<&str>,
    detail: Option<&str>,
    editor_used: bool,
    extra_env: &[(&str, String)],
) -> Result<(), CliError> {
    let mut args = vec![message_path.to_string_lossy().into_owned()];
    if let Some(source) = source {
        args.push(source.to_string());
        if let Some(detail) = detail {
            args.push(detail.to_string());
        }
    }
    let env = commit_hook_env(editor_used, extra_env);
    run_hook(repo, "prepare-commit-msg", &args, &env, ProgramIo::INHERIT)
}

/// Runs `commit-msg` unless `--no-verify` was requested. The hook may edit `message_path`.
pub(crate) fn run_commit_msg_hook(
    repo: &Repo,
    message_path: &Path,
    no_verify: bool,
    editor_used: bool,
    extra_env: &[(&str, String)],
) -> Result<(), CliError> {
    if no_verify {
        return Ok(());
    }
    let args = vec![message_path.to_string_lossy().into_owned()];
    let env = commit_hook_env(editor_used, extra_env);
    run_hook(repo, "commit-msg", &args, &env, ProgramIo::INHERIT)
}

/// Runs `post-commit`; failures are ignored because the hook cannot affect the commit.
pub(crate) fn run_post_commit_hook(
    repo: &Repo,
    editor_used: bool,
    extra_env: &[(&str, String)],
) {
    let env = commit_hook_env(editor_used, extra_env);
    let _ = run_hook(repo, "post-commit", &[], &env, ProgramIo::INHERIT);
}

/// Runs `pre-merge-commit` unless `--no-verify` was requested.
pub(crate) fn run_pre_merge_commit_hook(
    repo: &Repo,
    no_verify: bool,
    extra_env: &[(&str, String)],
) -> Result<(), CliError> {
    if no_verify {
        return Ok(());
    }
    let env = commit_hook_env(false, extra_env);
    run_hook(repo, "pre-merge-commit", &[], &env, ProgramIo::INHERIT)
}

/// Runs `post-merge`; failures are ignored because the hook cannot affect the merge.
pub(crate) fn run_post_merge_hook(repo: &Repo, squash: bool) {
    let flag = if squash { "1" } else { "0" };
    let _ = run_hook(repo, "post-merge", &[flag.to_string()], &[], ProgramIo::INHERIT);
}

/// Runs a hook program given its absolute path (used where the hook lives outside a [`Repo`]
/// value, e.g. transport `receive-pack` worktrees).
pub(crate) fn run_hook_file(
    path: &Path,
    args: &[String],
    cwd: Option<&Path>,
    env: &ProgramEnv,
    io: ProgramIo,
) -> Result<(), CliError> {
    if !is_executable(path) {
        return Ok(());
    }
    let os_args: Vec<OsString> = args.iter().map(OsString::from).collect();
    let code = run_executable(path, &os_args, cwd, env, io)?;
    if code != 0 {
        return Err(CliError::new(
            code,
            format!("{} hook declined", path.display()),
        ));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::global::GlobalOpts;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "rgit-exec-test-{}-{}-{}",
                std::process::id(),
                tag,
                n
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            TempDir { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    struct TempRepo {
        dir: TempDir,
    }

    impl TempRepo {
        fn new(tag: &str) -> Self {
            let dir = TempDir::new(tag);
            let gd = dir.join(".git");
            fs::create_dir_all(gd.join("objects/pack")).unwrap();
            fs::create_dir_all(gd.join("refs/heads")).unwrap();
            fs::create_dir_all(gd.join("refs/tags")).unwrap();
            fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
            fs::write(
                gd.join("config"),
                "[core]\n\trepositoryformatversion = 0\n\tbare = false\n\
                 [user]\n\tname = Test User\n\temail = test@example.com\n",
            )
            .unwrap();
            TempRepo { dir }
        }

        fn opts(&self) -> GlobalOpts {
            GlobalOpts {
                git_dir: Some(self.dir.join(".git")),
                work_tree: Some(self.dir.path.clone()),
                ..GlobalOpts::default()
            }
        }

        fn open(&self) -> Repo {
            Repo::open(&self.opts()).unwrap()
        }

        fn write_executable(&self, relative: &str, body: &str) -> PathBuf {
            let path = self.dir.join(relative);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(&path, body).unwrap();
            let mut perms = fs::metadata(&path).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&path, perms).unwrap();
            path
        }
    }

    fn ambient() -> ProgramEnv {
        ProgramEnv::default()
    }

    /// Serialises tests that mutate process-wide editor environment variables and restores the
    /// original values on drop (Rust tests run in parallel in one process).
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    const EDITOR_ENV_VARS: &[&str] = &[
        "TERM",
        "GIT_EDITOR",
        "GIT_SEQUENCE_EDITOR",
        "VISUAL",
        "EDITOR",
    ];

    pub(crate) struct EnvGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        saved: Vec<(&'static str, Option<OsString>)>,
    }

    impl EnvGuard {
        pub(crate) fn new() -> Self {
            let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let saved = EDITOR_ENV_VARS
                .iter()
                .map(|name| (*name, std::env::var_os(name)))
                .collect();
            Self {
                _lock: lock,
                saved,
            }
        }

        pub(crate) fn clear(&self) {
            for name in EDITOR_ENV_VARS {
                std::env::remove_var(name);
            }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (name, value) in self.saved.drain(..) {
                match value {
                    Some(value) => std::env::set_var(name, value),
                    None => std::env::remove_var(name),
                }
            }
        }
    }

    /// Prepends a directory to `PATH` for the duration of a test and restores the original value.
    ///
    /// When several tests prepend entries concurrently, the ambient `PATH` stays at the tail, so
    /// unrelated shell lookups (`cat`, `printf`, ...) keep working. The mutex serialises the
    /// prepend/restore window so entries cannot leak into another test.
    static PATH_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct PathGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        original: Option<OsString>,
    }

    impl PathGuard {
        fn prepend(dir: &Path) -> Self {
            let lock = PATH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let original = std::env::var_os("PATH");
            let mut entries = vec![dir.to_path_buf()];
            if let Some(existing) = &original {
                entries.extend(std::env::split_paths(existing));
            }
            let joined = std::env::join_paths(entries).unwrap();
            std::env::set_var("PATH", joined);
            Self {
                _lock: lock,
                original,
            }
        }
    }

    impl Drop for PathGuard {
        fn drop(&mut self) {
            match self.original.take() {
                Some(value) => std::env::set_var("PATH", value),
                None => std::env::remove_var("PATH"),
            }
        }
    }

    #[test]
    fn shell_line_returns_exit_code() {
        assert_eq!(
            run_shell_line("exit 0", &[], None, &ambient(), ProgramIo::INHERIT).unwrap(),
            0
        );
        assert_eq!(
            run_shell_line("exit 7", &[], None, &ambient(), ProgramIo::INHERIT).unwrap(),
            7
        );
    }

    #[test]
    fn shell_line_binds_extra_args_to_at() {
        // `$@` must see each argument as a separate word, even with embedded spaces. The helper
        // script is the trailing command, so the appended `"$@"` reaches it directly.
        let dir = TempDir::new("shell-args");
        let script = dir.join("check-args.sh");
        fs::write(
            &script,
            "#!/bin/sh\ntest \"$#\" = 2 && test \"$1\" = 'a b' && test \"$2\" = 'c'\n",
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        let code = run_shell_line(
            &shell_quote(&script),
            &["a b".to_string(), "c".to_string()],
            None,
            &ambient(),
            ProgramIo::INHERIT,
        )
        .unwrap();
        assert_eq!(code, 0);
    }

    #[test]
    fn shell_quote_roundtrips_specials() {
        let q = shell_quote(Path::new("/tmp/a b'c"));
        assert_eq!(q, "'/tmp/a b'\\''c'");
    }

    #[test]
    fn find_program_on_path_probes_without_spawning() {
        let dir = TempDir::new("path-probe");
        let bin = dir.join("git-merge-custom");
        fs::write(&bin, "#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
        let non_exec = dir.join("git-merge-non-exec");
        fs::write(&non_exec, "#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(&non_exec, fs::Permissions::from_mode(0o644)).unwrap();

        let _path = PathGuard::prepend(&dir.path);
        assert_eq!(find_program_on_path("git-merge-custom"), Some(bin.clone()));
        assert_eq!(find_program_on_path("git-merge-non-exec"), None);
        assert_eq!(find_program_on_path("git-merge-absent"), None);
        assert_eq!(
            find_program_on_path(bin.to_str().unwrap()),
            Some(bin.clone())
        );
        assert_eq!(find_program_on_path(non_exec.to_str().unwrap()), None);
    }

    #[test]
    fn find_program_on_path_never_yields_local_git() {
        let dir = TempDir::new("path-git");
        let git = dir.join("git");
        fs::write(&git, "#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(&git, fs::Permissions::from_mode(0o755)).unwrap();

        let _path = PathGuard::prepend(&dir.path);
        assert_eq!(find_program_on_path("git"), None);
        assert_eq!(find_program_on_path(git.to_str().unwrap()), None);
    }

    #[test]
    fn trailer_command_substitutes_first_arg_occurrence() {
        let tr = TempRepo::new("trailer-arg");
        let repo = tr.open();
        let out = run_trailer_command(&repo, "printf 'v=%s\\n' \"$ARG\"", "feature/one two", false);
        assert_eq!(out.as_deref(), Some("v=feature/one two"));

        // Only the first occurrence is replaced; a later literal `$ARG` is left for the shell
        // (unset -> empty), matching Git's deprecated `command` contract.
        let out = run_trailer_command(&repo, "printf '%s|%s\\n' \"$ARG\" \"$ARG\"", "V", false);
        assert_eq!(out.as_deref(), Some("V|"));
    }

    #[test]
    fn trailer_cmd_binds_value_as_argv_not_shell_text() {
        let tr = TempRepo::new("trailer-cmd");
        let repo = tr.open();
        // `; :` absorbs the `"$@"` that the shell runner appends (Git's `sh -c` contract), so
        // the value is observed only through `$1`.
        let out = run_trailer_command(
            &repo,
            "test \"$1\" = 'a b; echo injected' && printf 'ok\\n'; :",
            "a b; echo injected",
            true,
        );
        assert_eq!(out.as_deref(), Some("ok"));

        // With `command` form (`pass_argument = false`) the value is substituted, not passed.
        let out = run_trailer_command(&repo, "printf 'count=%s\\n' \"$#\"", "ignored", false);
        assert_eq!(out.as_deref(), Some("count=0"));
    }

    #[test]
    fn trailer_command_failure_yields_none() {
        let tr = TempRepo::new("trailer-fail");
        let repo = tr.open();
        assert_eq!(run_trailer_command(&repo, "exit 7", "x", true), None);
        assert_eq!(run_trailer_command(&repo, "false $ARG", "x", false), None);
    }

    #[test]
    fn trailer_command_success_may_trim_to_empty_value() {
        // Git applies an empty trailer when a *successful* command prints nothing; only a
        // non-zero exit is a failure. Distinguishing `Some("")` from `None` matters to the
        // trailer applicator (`ifexists=replace` keeps the old value on failure).
        let tr = TempRepo::new("trailer-empty");
        let repo = tr.open();
        assert_eq!(
            run_trailer_command(&repo, "true", "x", false),
            Some(String::new())
        );
        assert_eq!(
            run_trailer_command(&repo, "printf '  \\n\\t '", "x", true),
            Some(String::new())
        );
    }

    #[test]
    fn filter_command_is_binary_safe_on_stdin_and_stdout() {
        let tr = TempRepo::new("filter-bin");
        let repo = tr.open();
        let input: Vec<u8> = vec![0, 1, 2, 0x7f, 0x80, 0xfe, 0xff, b'\n', b'a', b'\0', b'b'];

        assert_eq!(
            run_filter_command(&repo, "cat", &input).as_deref(),
            Some(&input[..])
        );

        let out = run_filter_command(&repo, "printf 'P'; cat", &input).unwrap();
        let mut expected = b"P".to_vec();
        expected.extend_from_slice(&input);
        assert_eq!(out, expected);

        assert_eq!(run_filter_command(&repo, ":", &input), Some(Vec::new()));
    }

    #[test]
    fn filter_command_failure_yields_none() {
        let tr = TempRepo::new("filter-fail");
        let repo = tr.open();
        assert_eq!(run_filter_command(&repo, "exit 3", b"payload"), None);
    }

    #[test]
    fn editor_write_read_round_trip() {
        let dir = TempDir::new("editor-roundtrip");
        let file = dir.join("message with space");
        let edited = edit_content_file(
            "printf 'edited\\n' > \"$1\"",
            &file,
            b"original",
            None,
            None,
        )
        .unwrap();
        assert_eq!(edited, b"edited\n");
        assert_eq!(fs::read(&file).unwrap(), b"edited\n");
    }

    #[test]
    fn failing_editor_is_an_error() {
        let dir = TempDir::new("editor-fail");
        let file = dir.join("msg");
        fs::write(&file, b"x").unwrap();
        let err = launch_editor("exit 3", &file, None, None).unwrap_err();
        assert!(err.message.contains("There was a problem with the editor"));
    }

    #[test]
    fn edit_text_round_trips_through_editor() {
        let dir = TempDir::new("edit-text");
        let editor = "printf 'new content\\n' > \"$1\"";
        let edited = edit_text(editor, "old content\n", &dir.path, "COMMIT_EDITMSG", None).unwrap();
        assert_eq!(edited, "new content\n");
        assert!(dir.join("COMMIT_EDITMSG").is_file());
    }

    #[test]
    fn editor_precedence_matches_git() {
        let env = EnvGuard::new();
        env.clear();
        std::env::set_var("TERM", "vt100");
        std::env::set_var("GIT_EDITOR", "env-git-editor");
        std::env::set_var("VISUAL", "env-visual");
        std::env::set_var("EDITOR", "env-editor");

        let mut cfg = Config::new();
        cfg.add_command_override("core.editor", Some("cfg-editor"));
        assert_eq!(resolve_editor(&cfg).unwrap(), "env-git-editor");

        std::env::remove_var("GIT_EDITOR");
        assert_eq!(resolve_editor(&cfg).unwrap(), "cfg-editor");

        let empty_cfg = Config::new();
        assert_eq!(resolve_editor(&empty_cfg).unwrap(), "env-visual");
        std::env::remove_var("VISUAL");
        assert_eq!(resolve_editor(&empty_cfg).unwrap(), "env-editor");
        std::env::remove_var("EDITOR");
        assert_eq!(resolve_editor(&empty_cfg).unwrap(), "vi");
    }

    #[test]
    fn dumb_terminal_ignores_visual_and_vi() {
        let env = EnvGuard::new();
        env.clear();
        let cfg = Config::new();

        // Unset TERM is dumb (`is_terminal_dumb()` in Git).
        assert_eq!(resolve_editor_opt(&cfg), None);
        assert_eq!(
            resolve_editor(&cfg).unwrap_err().message,
            "Terminal is dumb, but EDITOR unset"
        );
        assert_eq!(
            resolve_sequence_editor(&cfg).unwrap_err().message,
            "Terminal is dumb, but EDITOR unset"
        );

        std::env::set_var("TERM", "dumb");
        assert_eq!(resolve_editor_opt(&cfg), None);
        std::env::set_var("VISUAL", "env-visual");
        assert_eq!(resolve_editor_opt(&cfg), None);
        std::env::set_var("EDITOR", "env-editor");
        assert_eq!(resolve_editor(&cfg).unwrap(), "env-editor");
    }

    #[test]
    fn explicitly_empty_editor_values_are_preserved() {
        let env = EnvGuard::new();
        env.clear();
        std::env::set_var("TERM", "dumb");
        std::env::set_var("EDITOR", "env-editor");

        std::env::set_var("GIT_EDITOR", "");
        let cfg = Config::new();
        assert_eq!(resolve_editor(&cfg).unwrap(), "");

        std::env::remove_var("GIT_EDITOR");
        let mut cfg = Config::new();
        cfg.add_command_override("core.editor", Some(""));
        assert_eq!(resolve_editor(&cfg).unwrap(), "");

        let mut seq_cfg = Config::new();
        seq_cfg.add_command_override("sequence.editor", Some(""));
        assert_eq!(resolve_sequence_editor(&seq_cfg).unwrap(), "");

        std::env::set_var("GIT_SEQUENCE_EDITOR", "");
        assert_eq!(resolve_sequence_editor(&seq_cfg).unwrap(), "");
    }

    #[test]
    fn sequence_editor_precedence_matches_git() {
        let env = EnvGuard::new();
        env.clear();
        std::env::set_var("TERM", "vt100");
        std::env::set_var("GIT_EDITOR", "git-editor");
        std::env::set_var("VISUAL", "visual-editor");
        std::env::set_var("EDITOR", "editor");

        let mut cfg = Config::new();
        cfg.add_command_override("sequence.editor", Some("sequence-editor"));
        cfg.add_command_override("core.editor", Some("core-editor"));
        assert_eq!(resolve_sequence_editor(&cfg).unwrap(), "sequence-editor");

        std::env::set_var("GIT_SEQUENCE_EDITOR", "env-sequence-editor");
        assert_eq!(
            resolve_sequence_editor(&cfg).unwrap(),
            "env-sequence-editor"
        );

        std::env::remove_var("GIT_SEQUENCE_EDITOR");
        let plain_cfg = Config::new();
        assert_eq!(resolve_sequence_editor(&plain_cfg).unwrap(), "git-editor");
    }

    #[test]
    fn git_var_editor_matches_exec_policy() {
        let env = EnvGuard::new();
        env.clear();
        std::env::set_var("TERM", "vt100");

        let mut cfg = Config::new();
        cfg.add_command_override("core.editor", Some("cfg-editor"));
        cfg.add_command_override("sequence.editor", Some("cfg-sequence-editor"));
        let resolver = crate::cli_util::IdentResolver::new(&cfg);
        assert_eq!(
            crate::cmd::setup::resolve_git_var(&cfg, &resolver, "GIT_EDITOR").unwrap(),
            "cfg-editor"
        );
        assert_eq!(
            crate::cmd::setup::resolve_git_var(&cfg, &resolver, "GIT_SEQUENCE_EDITOR").unwrap(),
            "cfg-sequence-editor"
        );

        std::env::set_var("GIT_EDITOR", "env-editor");
        assert_eq!(
            crate::cmd::setup::resolve_git_var(&cfg, &resolver, "GIT_EDITOR").unwrap(),
            "env-editor"
        );

        env.clear();
        std::env::set_var("TERM", "dumb");
        let bare_cfg = Config::new();
        let bare_resolver = crate::cli_util::IdentResolver::new(&bare_cfg);
        assert_eq!(
            crate::cmd::setup::resolve_git_var(&bare_cfg, &bare_resolver, "GIT_EDITOR")
                .unwrap_err()
                .message,
            "Terminal is dumb, but EDITOR unset"
        );
        assert_eq!(
            crate::cmd::setup::resolve_git_var(&bare_cfg, &bare_resolver, "GIT_SEQUENCE_EDITOR")
                .unwrap_err()
                .message,
            "Terminal is dumb, but EDITOR unset"
        );
    }

    #[test]
    fn edit_text_runs_from_worktree_top_with_git_prefix() {
        let tr = TempRepo::new("editor-prefix");
        let sub = tr.dir.join("sub/dir");
        fs::create_dir_all(&sub).unwrap();
        let repo = Repo::open_at(&tr.opts(), &sub).unwrap();
        assert_eq!(repo.prefix(), "sub/dir/");

        let editor = "printf '%s\\n%s\\n' \"$PWD\" \"$GIT_PREFIX\" > \"$1\"";
        let edited = edit_text(editor, "ignored", &tr.dir.join(".git"), "MSG", Some(&repo))
            .unwrap();
        let mut lines = edited.lines();
        let cwd = lines.next().unwrap();
        let prefix = lines.next().unwrap();
        assert_eq!(
            fs::canonicalize(cwd).unwrap(),
            fs::canonicalize(&tr.dir.path).unwrap()
        );
        assert_eq!(prefix, "sub/dir/");
    }

    #[test]
    fn extension_env_always_sets_git_prefix() {
        let tr = TempRepo::new("extenv");
        let repo = tr.open();
        let env = extension_env(&repo, &[("RGIT_EXTRA", "1".to_string())]);
        assert!(env
            .set
            .iter()
            .any(|(k, v)| k == "GIT_PREFIX" && v.is_empty()));
        assert!(env
            .set
            .iter()
            .any(|(k, v)| k == "RGIT_EXTRA" && v == "1"));
    }

    #[test]
    fn hook_path_defaults_to_common_dir_hooks() {
        let tr = TempRepo::new("hookpath");
        let repo = tr.open();
        assert_eq!(
            hook_path(&repo, "commit-msg"),
            tr.dir.join(".git/hooks/commit-msg")
        );
    }

    #[test]
    fn hook_path_honours_relative_core_hooks_path() {
        let tr = TempRepo::new("hookpath-cfg");
        fs::write(
            tr.dir.join(".git/config"),
            "[core]\n\trepositoryformatversion = 0\n\tbare = false\n\thooksPath = myhooks\n\
             [user]\n\tname = Test User\n\temail = test@example.com\n",
        )
        .unwrap();
        let repo = tr.open();
        let expected = fs::canonicalize(&tr.dir.path)
            .unwrap()
            .join("myhooks/pre-commit");
        assert_eq!(hook_path(&repo, "pre-commit"), expected);
    }

    #[test]
    fn missing_hook_is_skipped() {
        let tr = TempRepo::new("hook-missing");
        let repo = tr.open();
        run_hook(
            &repo,
            "does-not-exist",
            &[],
            &[],
            ProgramIo::INHERIT,
        )
        .unwrap();
        run_hook_file(
            &tr.dir.join("does-not-exist"),
            &[],
            None,
            &ambient(),
            ProgramIo::INHERIT,
        )
        .unwrap();
    }

    #[test]
    fn non_executable_hook_is_skipped() {
        let tr = TempRepo::new("hook-nonexec");
        let path = tr.dir.join("not-executable");
        fs::write(&path, "#!/bin/sh\nexit 5\n").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        run_hook_file(&path, &[], None, &ambient(), ProgramIo::INHERIT).unwrap();
    }

    #[test]
    fn hook_exit_code_propagates() {
        let tr = TempRepo::new("hook-fail");
        fs::create_dir_all(tr.dir.join(".git/hooks")).unwrap();
        let hook = tr.write_executable(".git/hooks/commit-msg", "#!/bin/sh\nexit 5\n");
        let repo = tr.open();
        let err = run_hook(&repo, "commit-msg", &[], &[], ProgramIo::INHERIT).unwrap_err();
        assert_eq!(err.code, 5);

        let err = run_hook_file(&hook, &[], None, &ambient(), ProgramIo::INHERIT).unwrap_err();
        assert_eq!(err.code, 5);
    }

    #[test]
    fn hook_args_and_git_prefix_reach_the_program() {
        let tr = TempRepo::new("hook-args");
        let hook = tr.write_executable(
            ".git/hooks/commit-msg",
            "#!/bin/sh\ntest \"$#\" = 1 && test \"$1\" = 'msg file' && test \"${GIT_PREFIX+x}\" = x\n",
        );
        let repo = tr.open();
        run_hook(
            &repo,
            "commit-msg",
            &["msg file".to_string()],
            &[],
            ProgramIo::INHERIT,
        )
        .unwrap();
        assert!(hook.is_file());
    }

    #[test]
    fn prepare_commit_msg_hook_receives_source_detail_and_editor_env() {
        let tr = TempRepo::new("prepare-msg-args");
        tr.write_executable(
            ".git/hooks/prepare-commit-msg",
            "#!/bin/sh\n{ echo \"count=$#\"; for a in \"$@\"; do printf 'arg=%s\\n' \"$a\"; done; echo \"editor=${GIT_EDITOR-}\"; } > hook.out\n",
        );
        let repo = tr.open();
        let msg = tr.dir.join(".git/COMMIT_EDITMSG");
        fs::write(&msg, "subject\n").unwrap();
        run_prepare_commit_msg_hook(
            &repo,
            &msg,
            Some("commit"),
            Some("deadbeef"),
            false,
            &[],
        )
        .unwrap();
        let out = fs::read_to_string(tr.dir.join("hook.out")).unwrap();
        assert!(out.contains("count=3"), "{out}");
        assert!(out.contains("arg="), "{out}");
        assert!(out.contains("arg=commit"), "{out}");
        assert!(out.contains("arg=deadbeef"), "{out}");
        assert!(out.contains("editor=:"), "{out}");
    }

    #[test]
    fn no_verify_disables_pre_and_commit_msg_but_not_prepare() {
        let tr = TempRepo::new("hook-no-verify");
        tr.write_executable(".git/hooks/pre-commit", "#!/bin/sh\necho pre >> hook.log\n");
        tr.write_executable(
            ".git/hooks/prepare-commit-msg",
            "#!/bin/sh\necho prepare >> hook.log\n",
        );
        tr.write_executable(".git/hooks/commit-msg", "#!/bin/sh\necho commit >> hook.log\n");
        let repo = tr.open();
        let msg = tr.dir.join(".git/COMMIT_EDITMSG");
        fs::write(&msg, "subject\n").unwrap();

        run_pre_commit_hook(&repo, true, false, &[]).unwrap();
        run_prepare_commit_msg_hook(&repo, &msg, Some("message"), None, false, &[]).unwrap();
        run_commit_msg_hook(&repo, &msg, true, false, &[]).unwrap();
        assert_eq!(
            fs::read_to_string(tr.dir.join("hook.log")).unwrap(),
            "prepare\n"
        );

        run_pre_commit_hook(&repo, false, false, &[]).unwrap();
        run_commit_msg_hook(&repo, &msg, false, false, &[]).unwrap();
        assert_eq!(
            fs::read_to_string(tr.dir.join("hook.log")).unwrap(),
            "prepare\npre\ncommit\n"
        );
    }

    #[test]
    fn run_executable_falls_back_to_shell_for_shebangless_script() {
        let tr = TempRepo::new("enoexec");
        let script = tr.write_executable("plain-hook", "test \"$#\" = 1 && test \"$1\" = 'a b'\n");
        let code = run_executable(
            &script,
            &[OsString::from("a b")],
            Some(&tr.dir.path),
            &ambient(),
            ProgramIo::INHERIT,
        )
        .unwrap();
        assert_eq!(code, 0);
    }

    #[test]
    fn local_git_program_is_rejected_through_facade() {
        let err = run_executable(
            Path::new("/usr/local/bin/git"),
            &[],
            None,
            &ambient(),
            ProgramIo::INHERIT,
        )
        .unwrap_err();
        assert!(err.message.contains("forbidden"), "unexpected error: {}", err.message);
    }
}
