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
//! - `GIT_EDITOR` / `core.editor` win; `VISUAL` is consulted only on a non-dumb terminal;
//!   `EDITOR` is the last user value; a dumb terminal without any of them resolves to `None`.
//! - Hooks are skipped when missing or not executable, mirroring Git; exec-format failures fall
//!   back to `/bin/sh <program>` so shebang-less scripts still run like Git on POSIX.
//! - Non-zero exits are surfaced to the caller with the program's exact code; signal deaths are
//!   reported as failures rather than pretending success.

use crate::cli_util::CliError;
use crate::repo::Repo;
use rgit_refs_config::Config;
use rgit_transport::{run_program, run_shell, Error as TransportError, ProgramEnv, ProgramIo};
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

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn non_empty_config(config: &Config, key: &str) -> Option<String> {
    config.get(key).filter(|v| !v.is_empty())
}

fn terminal_is_dumb() -> bool {
    std::env::var("TERM").map(|t| t == "dumb").unwrap_or(false)
}

/// Resolves the editor command Git would use, following `git_editor()` in `var.c`.
///
/// Precedence: `GIT_EDITOR`, `core.editor`, `VISUAL` (only when the terminal is not dumb),
/// `EDITOR`, then `vi`. Returns `None` only when the terminal is dumb and nothing is set, which
/// is Git's "Terminal is dumb, but EDITOR unset" condition.
pub(crate) fn resolve_editor(config: &Config) -> Option<String> {
    let dumb = terminal_is_dumb();
    non_empty_env("GIT_EDITOR")
        .or_else(|| non_empty_config(config, "core.editor"))
        .or_else(|| {
            if dumb {
                None
            } else {
                non_empty_env("VISUAL")
            }
        })
        .or_else(|| non_empty_env("EDITOR"))
        .or_else(|| {
            if dumb {
                None
            } else {
                Some("vi".to_string())
            }
        })
}

/// Resolves the sequence editor (`GIT_SEQUENCE_EDITOR`, `sequence.editor`, then the normal
/// editor).
pub(crate) fn resolve_sequence_editor(config: &Config) -> Option<String> {
    non_empty_env("GIT_SEQUENCE_EDITOR")
        .or_else(|| non_empty_config(config, "sequence.editor"))
        .or_else(|| resolve_editor(config))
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
    let file = path.to_string_lossy().into_owned();
    let code = run_shell_line(
        editor,
        std::slice::from_ref(&file),
        cwd,
        &env,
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
pub(crate) fn edit_content_file(
    editor: &str,
    path: &Path,
    content: &[u8],
    repo: Option<&Repo>,
    cwd: Option<&Path>,
) -> Result<Vec<u8>, CliError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(CliError::from)?;
    }
    std::fs::write(path, content).map_err(CliError::from)?;
    launch_editor(editor, path, repo, cwd)?;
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
) -> Result<String, CliError> {
    let path = dir.join(file_name);
    let edited = edit_content_file(editor, &path, content.as_bytes(), None, None)?;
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
mod tests {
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
        let edited = edit_text(editor, "old content\n", &dir.path, "COMMIT_EDITMSG").unwrap();
        assert_eq!(edited, "new content\n");
        assert!(dir.join("COMMIT_EDITMSG").is_file());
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
