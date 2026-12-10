//! External `.gitattributes` merge-driver execution.
//!
//! This is the single deep module for the `merge.<name>.driver` extension point. It owns:
//! - turning a resolved [`BlobMergeAttrs`] into a configured driver command (only
//!   `merge.<name>.driver`; `merge.<name>.recursive` applies to virtual-base internals and is
//!   deliberately never consulted for the final merge or `checkout -m`),
//! - `%O` / `%A` / `%B` / `%L` / `%P` substitution (temporary paths are shell-quoted),
//! - the temporary-file lifecycle (`%O` = base, `%A` = ours and writable, `%B` = theirs), and
//! - exit-status mapping: `0` = clean, non-zero = conflict while keeping the driver-written
//!   `%A` bytes.
//!
//! All commands run from the worktree top with `GIT_PREFIX` exported through
//! [`crate::cmd::exec::run_shell_line`] using inherited stdio. Stdout is *not* captured: a
//! driver may background a child (`t6406`) that would otherwise keep a capture pipe open and
//! block `git merge` while the index lock is held. The only result channel is `%A`.
//!
//! Callers are `merge_ort.rs` (post-processing of conflicted and clean 3-way candidates) and
//! `checkout.rs` (`checkout -m` conflict recreation). No other module duplicates placeholder
//! substitution or merge-driver temp files.

use crate::cli_util::CliError;
use crate::cmd::exec;
use crate::repo::Repo;
use rgit_merge_rebase::BlobMergeAttrs;
use rgit_transport::ProgramIo;
use std::ffi::OsStr;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// Result of running a configured external merge driver.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MergeDriverOutcome {
    /// Bytes the driver left in `%A` (the only output channel).
    pub content: Vec<u8>,
    /// `true` when the driver exited `0`; non-zero means an unresolved conflict.
    pub clean: bool,
}

/// Resolves the external driver command configured for a path's raw `merge` attribute.
///
/// Returns `None` for:
/// - paths without a concrete `merge=<name>` attribute (`merge`, `-merge`, `binary` macro),
/// - the built-in `text` driver (always in-process), and
/// - names without a non-empty `merge.<name>.driver` configuration.
///
/// The built-in `union`, `ours`, and `binary` drivers stay in-process unless the repository
/// explicitly configures `merge.union.driver` / `merge.ours.driver` / `merge.binary.driver`.
pub(crate) fn configured_external_driver(
    repo: &Repo,
    attrs: &BlobMergeAttrs,
) -> Option<String> {
    let name = attrs.custom_driver.as_deref()?;
    // `merge=text` always selects the in-process text algorithm; Git never overrides it.
    if name.eq_ignore_ascii_case("text") {
        return None;
    }
    let command = repo.config().get(&format!("merge.{}.driver", name))?;
    (!command.is_empty()).then_some(command)
}

/// True when the repository config defines any non-empty `merge.<name>.driver`.
///
/// Used by `merge_ort` as a cheap hint before walking result trees: it catches custom drivers
/// referenced by nested `.gitattributes` files that the root-only attribute probe cannot see.
pub(crate) fn has_configured_external_driver(repo: &Repo) -> bool {
    repo.config()
        .get_regexp("^merge\\..*\\.driver$")
        .map(|entries| {
            entries
                .iter()
                .any(|(_, value)| value.as_deref().is_some_and(|v| !v.is_empty()))
        })
        .unwrap_or(false)
}

/// Runs `command` as an external merge driver for `path`.
///
/// `%O` receives `base`, `%A` is initialized with `ours` and is the writable result,
/// `%B` receives `theirs`, `%L` is `marker_size`, and `%P` is the repository-relative path.
/// The temporary directory is removed on success, on conflict, and on spawn/read failure.
/// A non-zero driver status is *not* an error: it maps to `clean == false`, matching Git's
/// "keep whatever the driver wrote to `%A` as a conflicted result" contract.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_external_merge_driver(
    repo: &Repo,
    command: &str,
    path: &[u8],
    base: &[u8],
    ours: &[u8],
    theirs: &[u8],
    marker_size: usize,
) -> Result<MergeDriverOutcome, CliError> {
    let dir = exec::private_temp_dir("merge").ok_or_else(|| {
        CliError::fatal("unable to create a temporary directory for the merge driver")
    })?;

    let result: Result<(i32, Vec<u8>), CliError> = (|| {
        let orig_path = dir.join("orig");
        let ours_path = dir.join("ours");
        let theirs_path = dir.join("theirs");
        fs::write(&orig_path, base).map_err(CliError::from)?;
        fs::write(&ours_path, ours).map_err(CliError::from)?;
        fs::write(&theirs_path, theirs).map_err(CliError::from)?;

        let command_line = expand_driver_command(
            command,
            &orig_path,
            &ours_path,
            &theirs_path,
            marker_size,
            path,
        );
        let cwd = repo
            .paths()
            .work_tree()
            .unwrap_or_else(|| repo.paths().git_dir())
            .to_path_buf();
        let env = exec::extension_env(repo, &[]);
        let code = exec::run_shell_line(
            &command_line,
            &[],
            Some(&cwd),
            &env,
            ProgramIo::INHERIT,
        )?;
        let content = fs::read(&ours_path).map_err(CliError::from)?;
        Ok((code, content))
    })();

    let _ = fs::remove_dir_all(&dir);
    let (code, content) = result?;
    Ok(MergeDriverOutcome {
        content,
        clean: code == 0,
    })
}

/// Expands Git's merge-driver placeholders in `command`.
///
/// `%O`, `%A`, `%B`, and `%P` are POSIX-single-quoted so paths with spaces/quotes survive the
/// shell; `%L` is the decimal conflict-marker size. `%%` yields a literal `%`, and an unknown
/// `%X` sequence is preserved verbatim (Git's `strbuf_expand` behavior).
fn expand_driver_command(
    command: &str,
    orig: &Path,
    ours: &Path,
    theirs: &Path,
    marker_size: usize,
    path: &[u8],
) -> String {
    let mut out = String::with_capacity(command.len() + 64);
    let mut rest = command;
    while let Some(pos) = rest.find('%') {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + 1..];
        let Some(ch) = after.chars().next() else {
            out.push('%');
            rest = "";
            break;
        };
        match ch {
            'O' => out.push_str(&exec::shell_quote(orig)),
            'A' => out.push_str(&exec::shell_quote(ours)),
            'B' => out.push_str(&exec::shell_quote(theirs)),
            'L' => out.push_str(&marker_size.to_string()),
            'P' => out.push_str(&exec::shell_quote(Path::new(OsStr::from_bytes(path)))),
            '%' => out.push('%'),
            other => {
                out.push('%');
                out.push(other);
            }
        }
        rest = &after[ch.len_utf8()..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::expand_driver_command;
    use std::path::Path;

    #[test]
    fn expands_all_placeholders_with_shell_quoting() {
        let expanded = expand_driver_command(
            "driver %O %A %B %L %P",
            Path::new("/tmp/a orig"),
            Path::new("/tmp/a ours"),
            Path::new("/tmp/a theirs"),
            12,
            b"dir/a file.txt",
        );
        assert_eq!(
            expanded,
            "driver '/tmp/a orig' '/tmp/a ours' '/tmp/a theirs' 12 'dir/a file.txt'"
        );
    }

    #[test]
    fn preserves_unknown_and_trailing_percent() {
        assert_eq!(
            expand_driver_command("x %Z %", Path::new("o"), Path::new("a"), Path::new("b"), 7, b"p"),
            "x %Z %"
        );
    }

    #[test]
    fn double_percent_is_literal() {
        assert_eq!(
            expand_driver_command("100%% %L", Path::new("o"), Path::new("a"), Path::new("b"), 7, b"p"),
            "100% 7"
        );
    }
}
