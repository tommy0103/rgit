//! Sequencer dispatcher (`cherry-pick`, `revert`, `rebase`, `am`), shared sequencer
//! helpers, and `am` implementation. Rebase execution lives in [`crate::cmd::rebase`].

use crate::cli_util::{
    current_unix_seconds, local_tz_offset_minutes, parse_git_date, CliError, IdentResolver,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{
    EntryFlags, Index, IndexEntry, IndexWriteOptions, StatData,
};
use rgit_merge_rebase::sequencer::state::{
    read_oid_file, read_optional_string, remove_dir_if_exists, remove_file_if_exists,
    write_file_atomic, write_oid_file, AuthorScript, RebaseApplyState, RebaseMergeState,
};
use rgit_merge_rebase::{
    merge_blobs, reset, BlobMergeOptions, ConflictStyle, ResetKind, ResetOptions, SequencerResult,
};
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Signature, Timestamp};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, RefName};
use rgit_revwalk_diff::{
    apply_patch_with_index, parse_patch, ApplyOptions, IndexUpdate, IndexView, ThreeWayHook,
};
use std::cell::RefCell;
use std::collections::HashSet;
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};

/// Empty tree canonical SHA-1 (`tree 0\0`).
const EMPTY_TREE_HEX: &str = "4b825dc642cb6eb9a060e54bf8d69288fbee4904";

/// Dispatches `cherry-pick`, `revert`, `rebase`, and `am`.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "cherry-pick" => crate::cmd::cherry_pick::cmd_cherry_pick_or_revert(opts, args, false),
        "revert" => crate::cmd::cherry_pick::cmd_cherry_pick_or_revert(opts, args, true),
        "rebase" => crate::cmd::rebase::cmd_rebase(opts, args),
        "am" => cmd_am(opts, args),
        _ => Err(CliError::usage(format!(
            "fatal: unknown sequencer command '{}'",
            command
        ))),
    }
}

// ===========================================================================
// Shared helpers
// ===========================================================================

pub(crate) fn config_bool(config: &Config, key: &str, default: bool) -> bool {
    config
        .get_bool(key)
        .and_then(|r| r.ok())
        .unwrap_or(default)
}

pub(crate) fn empty_tree_id() -> ObjectId {
    ObjectId::from_hex(EMPTY_TREE_HEX).expect("valid empty tree sha")
}

pub(crate) fn load_commit_obj(odb: &Odb, oid: &ObjectId) -> Result<Commit, CliError> {
    let raw = odb
        .read(oid)?
        .ok_or_else(|| CliError::fatal(format!("missing object {}", oid.to_hex())))?;
    if raw.kind() != ObjectKind::Commit {
        return Err(CliError::fatal(format!(
            "object {} is not a commit",
            oid.to_hex()
        )));
    }
    Commit::parse(raw.data()).map_err(CliError::from)
}

pub(crate) fn is_rebase_in_progress(git_dir: &Path) -> bool {
    RebaseMergeState::exists(git_dir) || RebaseApplyState::dir(git_dir).join("rebasing").is_file()
}

pub(crate) fn resolve_editor_value(config: &Config, sequence: bool) -> Option<String> {
    if sequence {
        if let Ok(v) = env::var("GIT_SEQUENCE_EDITOR") {
            if !v.is_empty() {
                return Some(v);
            }
        }
        if let Some(v) = config.get("sequence.editor") {
            if !v.is_empty() {
                return Some(v);
            }
        }
    }
    if let Ok(v) = env::var("GIT_EDITOR") {
        if !v.is_empty() {
            return Some(v);
        }
    }
    if let Some(v) = config.get("core.editor") {
        if !v.is_empty() {
            return Some(v);
        }
    }
    if let Ok(v) = env::var("VISUAL") {
        if !v.is_empty() {
            return Some(v);
        }
    }
    if let Ok(v) = env::var("EDITOR") {
        if !v.is_empty() {
            return Some(v);
        }
    }
    None
}

/// Pure-Rust editor invocation policy (no subprocess spawning allowed).
/// Recognizes standard non-interactive editor values (`:`, `true`, `false`, `cat`)
/// and returns the text unchanged for non-failing editors.
pub(crate) fn apply_pure_rust_editor(editor_cmd: Option<&str>, content: &str) -> Result<String, CliError> {
    let Some(raw) = editor_cmd else {
        return Ok(content.to_string());
    };
    let trimmed = raw.trim();
    if trimmed == "false" || trimmed.starts_with("false ") {
        return Err(CliError::fail(format!(
            "There was a problem with the editor '{}'.",
            trimmed
        )));
    }
    // `:` / `true` / `cat` / default keep text as-is without spawning.
    Ok(content.to_string())
}

pub(crate) fn append_signoff_line(message: &str, ident: &Signature) -> String {
    let sob = format!("Signed-off-by: {} <{}>", ident.name(), ident.email());
    let trimmed = message.trim_end_matches(['\r', '\n']);
    if trimmed.lines().rev().take_while(|l| !l.trim().is_empty()).any(|l| l.trim() == sob) {
        let mut out = trimmed.to_string();
        out.push('\n');
        return out;
    }
    let last_line = trimmed.lines().last().unwrap_or("");
    let ends_with_trailer = is_trailer_like_line(last_line);
    let mut out = trimmed.to_string();
    if out.is_empty() {
        out.push_str(&sob);
        out.push('\n');
        return out;
    }
    if ends_with_trailer {
        out.push('\n');
    } else {
        out.push_str("\n\n");
    }
    out.push_str(&sob);
    out.push('\n');
    out
}

fn is_trailer_like_line(line: &str) -> bool {
    let t = line.trim();
    if t.starts_with("(cherry picked from commit ") && t.ends_with(')') {
        return true;
    }
    if let Some(colon) = t.find(':') {
        if colon > 0 {
            let key = &t[..colon];
            let rest = &t[colon + 1..];
            if key
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
                && rest.starts_with(' ')
            {
                return true;
            }
        }
    }
    false
}

pub(crate) fn map_sequencer_error(err: rgit_merge_rebase::Error, action: &str) -> CliError {
    map_sequencer_error_with_dir(err, action, None)
}

pub(crate) fn map_sequencer_error_with_dir(
    err: rgit_merge_rebase::Error,
    action: &str,
    git_dir: Option<&Path>,
) -> CliError {
    match err {
        rgit_merge_rebase::Error::NoSession => {
            CliError::fatal(format!("error: no {} in progress", action))
        }
        rgit_merge_rebase::Error::InProgress(what) => {
            if action == "cherry-pick" || action == "revert" {
                let has_head = git_dir.is_some_and(|gd| {
                    gd.join("CHERRY_PICK_HEAD").is_file() || gd.join("REVERT_HEAD").is_file()
                });
                let hint = if has_head {
                    format!(
                        "hint: try \"git {} (--continue | --skip | --abort | --quit)\"",
                        what
                    )
                } else {
                    format!("hint: try \"git {} (--continue | --abort | --quit)\"", what)
                };
                CliError::new(
                    128,
                    format!(
                        "error: {} is already in progress\n{}\nfatal: {} failed",
                        what, hint, action
                    ),
                )
            } else {
                CliError::fatal(format!(
                    "a {} is already in progress; cannot run {}",
                    what, action
                ))
            }
        }
        rgit_merge_rebase::Error::Conflicts(paths) => {
            let mut msg = format!(
                "error: {} is not possible because you have unmerged files.",
                action
            );
            if !paths.is_empty() {
                msg.push_str(
                    "\nhint: Fix them up in the work tree, and then use 'git add/rm <file>'",
                );
                msg.push_str("\nhint: as appropriate to mark resolution and make a commit.");
            }
            CliError::fatal(msg)
        }
        rgit_merge_rebase::Error::Refused(msg) => {
            if msg.contains("would be overwritten") || msg.contains("not uptodate") {
                CliError::fail(msg)
            } else if msg.starts_with("error:") || msg.starts_with("fatal:") {
                CliError::new(128, msg)
            } else {
                CliError::new(128, format!("error: {}", msg))
            }
        }
        other => CliError::fatal(other.to_string()),
    }
}

/// Runs a sequencer operation (`cherry_pick` / `revert`) and recovers from false untracked
/// working-tree obstruction errors caused when a clean tracked symlink (e.g. `foo -> .`) is
/// replaced by a real directory (`foo/bar`) in the picked commit (`t6430` #25).
///
/// Only unlinks symlinks that are stage-0 tracked symlinks whose on-disk target matches the
/// indexed blob byte-for-byte, and always restores them if the retry fails or if the symlink
/// remains tracked at stage 0 in the resulting index.
pub(crate) fn run_sequencer_with_clean_symlink_retry<F>(
    repo: &Repo,
    index: &mut Index,
    mut op: F,
) -> Result<SequencerResult, rgit_merge_rebase::Error>
where
    F: FnMut(&mut Index) -> Result<SequencerResult, rgit_merge_rebase::Error>,
{
    let first = op(index);
    let Err(rgit_merge_rebase::Error::Refused(ref msg)) = first else {
        return first;
    };
    const MARKER: &str = "The following untracked working tree files would be overwritten by merge:\n";
    let Some(after) = msg.split_once(MARKER).map(|(_, tail)| tail) else {
        return first;
    };
    let Some(wt) = repo.paths().work_tree() else {
        return first;
    };

    let mut obstructed_paths: Vec<Vec<u8>> = Vec::new();
    for line in after.lines() {
        if let Some(p) = line.strip_prefix('\t') {
            obstructed_paths.push(p.as_bytes().to_vec());
        } else {
            break;
        }
    }
    if obstructed_paths.is_empty() {
        return first;
    }

    // Collect every clean tracked symlink ancestor of any reported obstructed path.
    let mut seen_anc: HashSet<Vec<u8>> = HashSet::new();
    let mut saved_symlinks: Vec<(Vec<u8>, PathBuf, OsString)> = Vec::new();
    for rel in &obstructed_paths {
        for (idx_pos, &b) in rel.iter().enumerate() {
            if b != b'/' {
                continue;
            }
            let prefix = &rel[..idx_pos];
            if !seen_anc.insert(prefix.to_vec()) {
                continue;
            }
            let Some(entry) = index.get(prefix, 0) else {
                continue;
            };
            if entry.mode() != FileMode::Symlink.to_octal() {
                continue;
            }
            let fs_path = wt.join(Path::new(OsStr::from_bytes(prefix)));
            let Ok(meta) = fs::symlink_metadata(&fs_path) else {
                continue;
            };
            if !meta.file_type().is_symlink() {
                continue;
            }
            let Ok(target) = fs::read_link(&fs_path) else {
                continue;
            };
            let Ok(Some(obj)) = repo.odb().read(entry.id()) else {
                continue;
            };
            if obj.kind() == ObjectKind::Blob && target.as_os_str().as_bytes() == obj.data() {
                saved_symlinks.push((prefix.to_vec(), fs_path, target.into_os_string()));
            }
        }
    }

    if saved_symlinks.is_empty() {
        return first;
    }

    // Temporarily unlink the clean tracked symlink(s) so `symlink_metadata` on child paths does
    // not follow them into another directory.
    let mut unlinked: Vec<(Vec<u8>, PathBuf, OsString)> = Vec::new();
    for (rel, fs_path, target) in saved_symlinks {
        if fs::remove_file(&fs_path).is_ok() {
            unlinked.push((rel, fs_path, target));
        }
    }
    if unlinked.is_empty() {
        return first;
    }

    let retry = op(index);
    match &retry {
        Err(_) => {
            for (_, fs_path, target) in &unlinked {
                if fs::symlink_metadata(fs_path).is_err() {
                    let _ = symlink(target, fs_path);
                }
            }
        }
        Ok(_) => {
            for (rel, fs_path, target) in &unlinked {
                if index.get(rel, 0).is_some() && fs::symlink_metadata(fs_path).is_err() {
                    let _ = symlink(target, fs_path);
                }
            }
        }
    }
    retry
}

pub(crate) fn expand_dash_rev(spec: &str) -> &str {
    if spec == "-" {
        "@{-1}"
    } else {
        spec
    }
}

pub(crate) fn find_range_dots(expr: &str) -> Option<(&str, &str, bool)> {
    let bytes = expr.as_bytes();
    let mut i = 0;
    let mut brace_depth = 0usize;
    while i + 1 < bytes.len() {
        match bytes[i] {
            b'{' => brace_depth += 1,
            b'}' => brace_depth = brace_depth.saturating_sub(1),
            b'.' if brace_depth == 0 && bytes[i + 1] == b'.' => {
                if i + 2 < bytes.len() && bytes[i + 2] == b'.' {
                    return Some((&expr[..i], &expr[i + 3..], true));
                }
                return Some((&expr[..i], &expr[i + 2..], false));
            }
            _ => {}
        }
        i += 1;
    }
    None
}

// ===========================================================================
// `am` — Pure-Rust mbox / RFC-2822 / `format-patch` applier
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AmControl {
    Continue,
    Abort,
    Skip,
    Quit,
    ShowCurrentPatch(AmShowPatchMode),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AmShowPatchMode {
    Diff,
    Raw,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AmKeepMode {
    Strip,
    Keep,
    KeepNonPatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AmEmptyMode {
    Stop,
    Drop,
    Keep,
}

#[derive(Clone, Debug)]
struct AmSessionOpts {
    three_way: bool,
    signoff: bool,
    keep_mode: AmKeepMode,
    scissors: bool,
    message_id: bool,
    quiet: bool,
    committer_date_is_author_date: bool,
    ignore_date: bool,
    empty_mode: AmEmptyMode,
    strip: usize,
    directory: Option<PathBuf>,
    ignore_whitespace: bool,
    reject: bool,
}

impl Default for AmSessionOpts {
    fn default() -> Self {
        AmSessionOpts {
            three_way: false,
            signoff: false,
            keep_mode: AmKeepMode::Strip,
            scissors: false,
            message_id: false,
            quiet: false,
            committer_date_is_author_date: false,
            ignore_date: false,
            empty_mode: AmEmptyMode::Stop,
            strip: 1,
            directory: None,
            ignore_whitespace: false,
            reject: false,
        }
    }
}

impl AmSessionOpts {
    fn write_to_dir(&self, dir: &Path) -> Result<(), CliError> {
        let write_flag = |name: &str, v: bool| -> Result<(), CliError> {
            write_file_atomic(&dir.join(name), if v { b"t\n" } else { b"f\n" })
                .map_err(|e| CliError::fatal(e.to_string()))
        };
        write_flag("threeway", self.three_way)?;
        write_flag("sign", self.signoff)?;
        write_flag("scissors", self.scissors)?;
        write_flag("messageid", self.message_id)?;
        write_flag("quiet", self.quiet)?;
        write_flag("committer-date-is-author-date", self.committer_date_is_author_date)?;
        write_flag("ignore-date", self.ignore_date)?;
        write_flag("ignore-whitespace", self.ignore_whitespace)?;
        write_flag("reject", self.reject)?;
        let keep_str = match self.keep_mode {
            AmKeepMode::Strip => "f\n",
            AmKeepMode::Keep => "t\n",
            AmKeepMode::KeepNonPatch => "b\n",
        };
        write_file_atomic(&dir.join("keep"), keep_str.as_bytes())
            .map_err(|e| CliError::fatal(e.to_string()))?;
        let empty_str = match self.empty_mode {
            AmEmptyMode::Stop => "stop\n",
            AmEmptyMode::Drop => "drop\n",
            AmEmptyMode::Keep => "keep\n",
        };
        write_file_atomic(&dir.join("empty"), empty_str.as_bytes())
            .map_err(|e| CliError::fatal(e.to_string()))?;
        write_file_atomic(&dir.join("strip"), format!("{}\n", self.strip).as_bytes())
            .map_err(|e| CliError::fatal(e.to_string()))?;
        if let Some(ref d) = self.directory {
            write_file_atomic(&dir.join("directory"), format!("{}\n", d.display()).as_bytes())
                .map_err(|e| CliError::fatal(e.to_string()))?;
        }
        Ok(())
    }

    fn read_from_dir(dir: &Path) -> Result<Self, CliError> {
        let read_flag = |name: &str| -> bool {
            read_optional_string(&dir.join(name))
                .ok()
                .flatten()
                .is_some_and(|s| s.trim() == "t")
        };
        let keep_mode = match read_optional_string(&dir.join("keep"))
            .ok()
            .flatten()
            .as_deref()
            .map(str::trim)
        {
            Some("t") => AmKeepMode::Keep,
            Some("b") => AmKeepMode::KeepNonPatch,
            _ => AmKeepMode::Strip,
        };
        let empty_mode = match read_optional_string(&dir.join("empty"))
            .ok()
            .flatten()
            .as_deref()
            .map(str::trim)
        {
            Some("drop") => AmEmptyMode::Drop,
            Some("keep") => AmEmptyMode::Keep,
            _ => AmEmptyMode::Stop,
        };
        let strip = read_optional_string(&dir.join("strip"))
            .ok()
            .flatten()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(1);
        let directory = read_optional_string(&dir.join("directory"))
            .ok()
            .flatten()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        Ok(AmSessionOpts {
            three_way: read_flag("threeway"),
            signoff: read_flag("sign"),
            keep_mode,
            scissors: read_flag("scissors"),
            message_id: read_flag("messageid"),
            quiet: read_flag("quiet"),
            committer_date_is_author_date: read_flag("committer-date-is-author-date"),
            ignore_date: read_flag("ignore-date"),
            empty_mode,
            strip,
            directory,
            ignore_whitespace: read_flag("ignore-whitespace"),
            reject: read_flag("reject"),
        })
    }
}

#[derive(Clone, Debug)]
struct ParsedMail {
    author_name: String,
    author_email: String,
    author_date: Option<String>,
    subject: String,
    body: String,
    message_id: Option<String>,
    patch_bytes: Vec<u8>,
}

#[derive(Clone, Copy, Debug, Default)]
struct AmResumeOverrides {
    quiet: Option<bool>,
    signoff: Option<bool>,
    three_way: Option<bool>,
    reject: Option<bool>,
}

fn cmd_am(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut control: Option<AmControl> = None;
    let mut three_way: Option<bool> = None;
    let mut signoff: Option<bool> = None;
    let mut keep_mode = AmKeepMode::Strip;
    let mut scissors: Option<bool> = None;
    let mut message_id = false;
    let mut quiet: Option<bool> = None;
    let mut committer_date_is_author_date = false;
    let mut ignore_date = false;
    let mut empty_mode = AmEmptyMode::Stop;
    let mut strip: usize = 1;
    let mut directory: Option<PathBuf> = None;
    let mut ignore_whitespace = false;
    let mut reject: Option<bool> = None;
    let mut mbox_paths: Vec<String> = Vec::new();
    let mut saw_double_dash = false;

    let set_ctrl = |slot: &mut Option<AmControl>, next: AmControl| -> Result<(), CliError> {
        if slot.is_some() {
            return Err(CliError::usage("fatal: cannot combine am control options"));
        }
        *slot = Some(next);
        Ok(())
    };

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if saw_double_dash {
            mbox_paths.push(a.clone());
            i += 1;
            continue;
        }
        if a == "--" {
            saw_double_dash = true;
            i += 1;
            continue;
        }
        match a.as_str() {
            "--continue" | "-r" | "--resolved" => {
                set_ctrl(&mut control, AmControl::Continue)?;
                i += 1;
            }
            "--abort" => {
                set_ctrl(&mut control, AmControl::Abort)?;
                i += 1;
            }
            "--skip" => {
                set_ctrl(&mut control, AmControl::Skip)?;
                i += 1;
            }
            "--quit" => {
                set_ctrl(&mut control, AmControl::Quit)?;
                i += 1;
            }
            "--show-current-patch" => {
                set_ctrl(&mut control, AmControl::ShowCurrentPatch(AmShowPatchMode::Raw))?;
                i += 1;
            }
            "-3" | "--3way" => {
                three_way = Some(true);
                i += 1;
            }
            "--no-3way" => {
                three_way = Some(false);
                i += 1;
            }
            "-s" | "--signoff" => {
                signoff = Some(true);
                i += 1;
            }
            "--no-signoff" => {
                signoff = Some(false);
                i += 1;
            }
            "-k" | "--keep" => {
                keep_mode = AmKeepMode::Keep;
                i += 1;
            }
            "-b" | "--keep-non-patch" => {
                keep_mode = AmKeepMode::KeepNonPatch;
                i += 1;
            }
            "--no-keep" => {
                keep_mode = AmKeepMode::Strip;
                i += 1;
            }
            "-c" | "--scissors" => {
                scissors = Some(true);
                i += 1;
            }
            "--no-scissors" => {
                scissors = Some(false);
                i += 1;
            }
            "-m" | "--message-id" => {
                message_id = true;
                i += 1;
            }
            "--no-message-id" => {
                message_id = false;
                i += 1;
            }
            "-q" | "--quiet" => {
                quiet = Some(true);
                i += 1;
            }
            "--no-quiet" => {
                quiet = Some(false);
                i += 1;
            }
            "--committer-date-is-author-date" => {
                committer_date_is_author_date = true;
                i += 1;
            }
            "--ignore-date" => {
                ignore_date = true;
                i += 1;
            }
            "--empty" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `empty' requires a value"))?;
                empty_mode = parse_am_empty(val)?;
                i += 2;
            }
            "-p" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `-p' requires a value"))?;
                strip = val
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid -p value '{}'", val)))?;
                i += 2;
            }
            "--directory" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `directory' requires a value"))?;
                directory = Some(PathBuf::from(val));
                i += 2;
            }
            "--ignore-space-change" | "--ignore-whitespace" => {
                ignore_whitespace = true;
                i += 1;
            }
            "--reject" => {
                reject = Some(true);
                i += 1;
            }
            "--no-reject" => {
                reject = Some(false);
                i += 1;
            }
            "--keep-cr" | "--no-keep-cr" | "-u" | "--utf8" | "--no-utf8" | "--rerere-autoupdate"
            | "--no-rerere-autoupdate" | "-S" | "--gpg-sign" | "--no-gpg-sign" => {
                i += 1;
            }
            "--whitespace" | "-C" | "--patch-format" | "--include" | "--exclude" => {
                // Accept value cleanly.
                let _ = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage(format!("option `{}` requires a value", a)))?;
                i += 2;
            }
            other if other.starts_with("--show-current-patch=") => {
                let mode = match &other["--show-current-patch=".len()..] {
                    "diff" => AmShowPatchMode::Diff,
                    "raw" => AmShowPatchMode::Raw,
                    bad => {
                        return Err(CliError::usage(format!(
                            "invalid value '{}' for --show-current-patch",
                            bad
                        )));
                    }
                };
                set_ctrl(&mut control, AmControl::ShowCurrentPatch(mode))?;
                i += 1;
            }
            other if other.starts_with("--empty=") => {
                empty_mode = parse_am_empty(&other["--empty=".len()..])?;
                i += 1;
            }
            other if other.starts_with("-p") && other.len() > 2 => {
                let val = &other[2..];
                strip = val
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid -p value '{}'", val)))?;
                i += 1;
            }
            other if other.starts_with("--directory=") => {
                directory = Some(PathBuf::from(&other["--directory=".len()..]));
                i += 1;
            }
            other
                if other.starts_with("--whitespace=")
                    || other.starts_with("-C")
                    || other.starts_with("--patch-format=")
                    || other.starts_with("--include=")
                    || other.starts_with("--exclude=")
                    || other.starts_with("--gpg-sign=")
                    || other.starts_with("-S") =>
            {
                i += 1;
            }
            other if other.starts_with('-') && other.len() > 1 && !other.starts_with("--") => {
                for ch in other[1..].chars() {
                    match ch {
                        '3' => three_way = Some(true),
                        's' => signoff = Some(true),
                        'k' => keep_mode = AmKeepMode::Keep,
                        'b' => keep_mode = AmKeepMode::KeepNonPatch,
                        'c' => scissors = Some(true),
                        'm' => message_id = true,
                        'q' => quiet = Some(true),
                        'u' => {}
                        'r' => set_ctrl(&mut control, AmControl::Continue)?,
                        unknown => {
                            return Err(CliError::usage(format!("unknown switch `{}`", unknown)));
                        }
                    }
                }
                i += 1;
            }
            other if other.starts_with("--") => {
                return Err(CliError::usage(format!("unknown option `{}`", other)));
            }
            _ => {
                mbox_paths.push(a.clone());
                i += 1;
            }
        }
    }

    let repo = Repo::open(opts)?;
    let gd = repo.paths().git_dir().to_path_buf();
    let apply_dir = RebaseApplyState::dir(&gd);

    if let Some(ctrl) = control {
        if !apply_dir.is_dir() || !apply_dir.join("applying").exists() {
            return Err(CliError::fatal(
                "Resolve operation not in progress, we are not resuming.",
            ));
        }
        let overrides = AmResumeOverrides {
            quiet,
            signoff,
            three_way,
            reject,
        };
        return handle_am_control(&repo, &apply_dir, ctrl, &overrides);
    }

    if apply_dir.is_dir() {
        return Err(CliError::fatal(format!(
            "previous rebase directory {} still exists but mbox given.",
            apply_dir.display()
        )));
    }
    if RebaseMergeState::exists(&gd) {
        return Err(CliError::fatal("rebase in progress; cannot run git am"));
    }

    let eff_three_way = three_way.unwrap_or_else(|| config_bool(repo.config(), "am.threeway", false));
    let eff_scissors = scissors.unwrap_or_else(|| config_bool(repo.config(), "mailinfo.scissors", false));

    let session_opts = AmSessionOpts {
        three_way: eff_three_way,
        signoff: signoff.unwrap_or(false),
        keep_mode,
        scissors: eff_scissors,
        message_id,
        quiet: quiet.unwrap_or(false),
        committer_date_is_author_date,
        ignore_date,
        empty_mode,
        strip,
        directory,
        ignore_whitespace,
        reject: reject.unwrap_or(false),
    };

    // Collect raw messages from provided paths or stdin.
    let mut messages: Vec<Vec<u8>> = Vec::new();
    if mbox_paths.is_empty() {
        let mut stdin_bytes = Vec::new();
        io::stdin().read_to_end(&mut stdin_bytes)?;
        messages.extend(split_mbox(&stdin_bytes));
    } else {
        for p_str in &mbox_paths {
            let p = Path::new(p_str);
            if p.is_dir() {
                let mut files: Vec<PathBuf> = Vec::new();
                for sub in ["cur", "new"] {
                    let sub_dir = p.join(sub);
                    if sub_dir.is_dir() {
                        if let Ok(rd) = fs::read_dir(&sub_dir) {
                            for entry in rd.flatten() {
                                if entry.path().is_file() {
                                    files.push(entry.path());
                                }
                            }
                        }
                    }
                }
                if files.is_empty() {
                    if let Ok(rd) = fs::read_dir(p) {
                        for entry in rd.flatten() {
                            if entry.path().is_file() {
                                files.push(entry.path());
                            }
                        }
                    }
                }
                files.sort();
                for f in files {
                    let bytes = fs::read(&f)?;
                    messages.extend(split_mbox(&bytes));
                }
            } else {
                let bytes = fs::read(p)
                    .map_err(|e| CliError::fatal(format!("could not open '{}': {}", p_str, e)))?;
                messages.extend(split_mbox(&bytes));
            }
        }
    }

    if messages.is_empty() {
        return Err(CliError::fatal("Patch format detection failed."));
    }

    // Initialize `.git/rebase-apply/` state directory.
    fs::create_dir_all(&apply_dir)?;
    write_file_atomic(&apply_dir.join("applying"), b"")
        .map_err(|e| CliError::fatal(e.to_string()))?;
    if let Some(orig_head) = repo.refs().read_head()?.id() {
        write_oid_file(&apply_dir.join("orig-head"), &orig_head)
            .map_err(|e| CliError::fatal(e.to_string()))?;
        write_oid_file(&apply_dir.join("abort-safety"), &orig_head)
            .map_err(|e| CliError::fatal(e.to_string()))?;
    }
    write_file_atomic(&apply_dir.join("next"), b"1\n")
        .map_err(|e| CliError::fatal(e.to_string()))?;
    write_file_atomic(
        &apply_dir.join("last"),
        format!("{}\n", messages.len()).as_bytes(),
    )
    .map_err(|e| CliError::fatal(e.to_string()))?;
    session_opts.write_to_dir(&apply_dir)?;

    for (idx, raw_mail) in messages.iter().enumerate() {
        let name = format!("{:04}", idx + 1);
        write_file_atomic(&apply_dir.join(&name), raw_mail)
            .map_err(|e| CliError::fatal(e.to_string()))?;
    }

    run_am_loop(&repo, &apply_dir, &session_opts)
}

fn parse_am_empty(val: &str) -> Result<AmEmptyMode, CliError> {
    match val {
        "stop" => Ok(AmEmptyMode::Stop),
        "drop" => Ok(AmEmptyMode::Drop),
        "keep" => Ok(AmEmptyMode::Keep),
        other => Err(CliError::fatal(format!(
            "invalid value for --empty: '{}'",
            other
        ))),
    }
}

fn handle_am_control(
    repo: &Repo,
    apply_dir: &Path,
    ctrl: AmControl,
    overrides: &AmResumeOverrides,
) -> Result<i32, CliError> {
    let cur_next = read_optional_string(&apply_dir.join("next"))
        .ok()
        .flatten()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(1);

    match ctrl {
        AmControl::ShowCurrentPatch(mode) => {
            let file_path = match mode {
                AmShowPatchMode::Diff => apply_dir.join("patch"),
                AmShowPatchMode::Raw => apply_dir.join(format!("{:04}", cur_next)),
            };
            let bytes = fs::read(&file_path)
                .map_err(|_| CliError::fatal("No current patch available."))?;
            io::stdout().write_all(&bytes)?;
            Ok(0)
        }
        AmControl::Quit => {
            remove_dir_if_exists(apply_dir).map_err(|e| CliError::fatal(e.to_string()))?;
            Ok(0)
        }
        AmControl::Abort => {
            let orig_head = read_oid_file(&apply_dir.join("orig-head")).ok().flatten();
            let safety = read_oid_file(&apply_dir.join("abort-safety")).ok().flatten();
            let cur_head = repo.refs().read_head()?.id();

            let moved = match (safety, cur_head) {
                (Some(s), Some(c)) => s != c,
                _ => false,
            };
            if moved {
                eprintln!(
                    "warning: You seem to have moved HEAD since the last 'am' failure.\n\
                     Not rewinding to ORIG_HEAD"
                );
            } else if let Some(orig) = orig_head {
                let mut index = repo.index()?;
                reset(
                    repo.paths(),
                    repo.odb(),
                    repo.refs(),
                    &mut index,
                    &ResetOptions {
                        kind: ResetKind::Hard,
                        target: Some(orig),
                        pathspec: None,
                        record_orig_head: false,
                    },
                )?;
            }
            remove_dir_if_exists(apply_dir).map_err(|e| CliError::fatal(e.to_string()))?;
            Ok(0)
        }
        AmControl::Skip => {
            if let Some(head_oid) = repo.refs().read_head()?.id() {
                let mut index = repo.index()?;
                reset(
                    repo.paths(),
                    repo.odb(),
                    repo.refs(),
                    &mut index,
                    &ResetOptions {
                        kind: ResetKind::Hard,
                        target: Some(head_oid),
                        pathspec: None,
                        record_orig_head: false,
                    },
                )?;
            }
            write_file_atomic(
                &apply_dir.join("next"),
                format!("{}\n", cur_next + 1).as_bytes(),
            )
            .map_err(|e| CliError::fatal(e.to_string()))?;
            let session_opts = AmSessionOpts::read_from_dir(apply_dir)?;
            run_am_loop(repo, apply_dir, &session_opts)
        }
        AmControl::Continue => {
            let mut index = repo.index()?;
            if index.has_conflicts() {
                return Err(CliError::fail(
                    "You still have unmerged paths in your index.\n\
                     You should 'git add' each file with resolved conflicts to mark them as such.\n\
                     You might run `git rm` on a file to accept \"deleted by them\" for it.",
                ));
            }
            let session_opts = AmSessionOpts::read_from_dir(apply_dir)?;
            let effective_quiet = overrides.quiet.unwrap_or(session_opts.quiet);
            let _ = (overrides.three_way, overrides.reject);
            let mut msg = read_optional_string(&apply_dir.join("final-commit"))
                .ok()
                .flatten()
                .unwrap_or_default();
            if msg.trim().is_empty() {
                return Err(CliError::fail(
                    "Commit message is empty; aborting am --continue.",
                ));
            }

            let author = read_optional_string(&apply_dir.join("author-script"))
                .ok()
                .flatten()
                .and_then(|s| AuthorScript::parse(&s).ok())
                .and_then(|a| a.to_signature().ok())
                .unwrap_or_else(|| {
                    IdentResolver::new(repo.config())
                        .resolve_author(None, None)
                        .unwrap_or_else(|_| {
                            Signature::new("Unknown", "unknown@example.com", Timestamp::new(0, 0))
                        })
                });

            let committer_base = IdentResolver::new(repo.config()).resolve_committer(None)?;
            if overrides.signoff == Some(true) && !session_opts.signoff {
                msg = append_signoff_line(&msg, &committer_base);
            }
            let (final_author, final_committer) = apply_am_date_overrides(
                author,
                committer_base,
                session_opts.committer_date_is_author_date,
                session_opts.ignore_date,
            );

            let tree_id = index.write_tree_and_cache(repo.odb())?;
            let head_oid = repo.refs().read_head()?.id();
            let parents: Vec<ObjectId> = head_oid.into_iter().collect();
            let commit_obj = Commit::new(
                tree_id,
                parents,
                final_author,
                final_committer,
                Vec::new(),
                msg.clone(),
            );
            let new_oid = repo
                .odb()
                .write(ObjectKind::Commit, &commit_obj.serialize())?;
            let subj = commit_obj.subject();
            if !effective_quiet {
                println!("Applying: {}", subj);
            }
            let head_ref = RefName::from_raw("HEAD");
            repo.refs()
                .update(&head_ref, &new_oid, head_oid.as_ref(), Some(&format!("am: {}", subj)))?;
            index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
            write_oid_file(&apply_dir.join("abort-safety"), &new_oid)
                .map_err(|e| CliError::fatal(e.to_string()))?;

            write_file_atomic(
                &apply_dir.join("next"),
                format!("{}\n", cur_next + 1).as_bytes(),
            )
            .map_err(|e| CliError::fatal(e.to_string()))?;

            run_am_loop(repo, apply_dir, &session_opts)
        }
    }
}

fn run_am_loop(
    repo: &Repo,
    apply_dir: &Path,
    session_opts: &AmSessionOpts,
) -> Result<i32, CliError> {
    let work_tree = repo.work_tree()?.to_path_buf();

    let last = read_optional_string(&apply_dir.join("last"))
        .ok()
        .flatten()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0);

    let mut cur = read_optional_string(&apply_dir.join("next"))
        .ok()
        .flatten()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(1);

    let mut index = repo.index()?;

    while cur <= last {
        write_file_atomic(&apply_dir.join("next"), format!("{}\n", cur).as_bytes())
            .map_err(|e| CliError::fatal(e.to_string()))?;

        let mail_path = apply_dir.join(format!("{:04}", cur));
        let raw_mail = fs::read(&mail_path)?;
        let parsed = parse_mailinfo(&raw_mail, session_opts.keep_mode, session_opts.scissors)?;

        let mut commit_msg = build_am_commit_message(
            &parsed,
            session_opts.message_id,
            session_opts.signoff,
            repo.config(),
        )?;

        if !commit_msg.ends_with('\n') && !commit_msg.is_empty() {
            commit_msg.push('\n');
        }

        let author_sig = resolve_am_author(&parsed, repo.config())?;
        let committer_base = IdentResolver::new(repo.config()).resolve_committer(None)?;
        let (final_author, final_committer) = apply_am_date_overrides(
            author_sig,
            committer_base,
            session_opts.committer_date_is_author_date,
            session_opts.ignore_date,
        );

        write_file_atomic(&apply_dir.join("patch"), &parsed.patch_bytes)
            .map_err(|e| CliError::fatal(e.to_string()))?;
        write_file_atomic(&apply_dir.join("final-commit"), commit_msg.as_bytes())
            .map_err(|e| CliError::fatal(e.to_string()))?;
        write_file_atomic(&apply_dir.join("msg-clean"), commit_msg.as_bytes())
            .map_err(|e| CliError::fatal(e.to_string()))?;
        write_file_atomic(
            &apply_dir.join("author-script"),
            AuthorScript::from_signature(&final_author).format().as_bytes(),
        )
        .map_err(|e| CliError::fatal(e.to_string()))?;

        if !session_opts.quiet {
            println!("Applying: {}", parsed.subject);
        }

        let patches = parse_patch(&parsed.patch_bytes)
            .map_err(|e| CliError::fail(format!("error: failed to parse patch: {}", e)))?;

        if patches.is_empty() {
            match session_opts.empty_mode {
                AmEmptyMode::Stop => {
                    eprintln!("Patch is empty.");
                    eprintln!(
                        "hint: When you have resolved this problem, run \"git am --continue\"."
                    );
                    eprintln!("hint: If you prefer to skip this patch, run \"git am --skip\" instead.");
                    eprintln!("hint: To record the empty patch as an empty commit, run \"git commit --allow-empty\".");
                    eprintln!("hint: To restore the original branch and stop patching, run \"git am --abort\".");
                    return Ok(128);
                }
                AmEmptyMode::Drop => {
                    if !session_opts.quiet {
                        eprintln!("Skipping empty patch: {}", parsed.subject);
                    }
                    cur += 1;
                    continue;
                }
                AmEmptyMode::Keep => {
                    let head_oid = repo.refs().read_head()?.id();
                    let tree_id = match head_oid {
                        Some(h) => *load_commit_obj(repo.odb(), &h)?.tree(),
                        None => {
                            let et = empty_tree_id();
                            if !repo.odb().exists(&et)? {
                                repo.odb().write(ObjectKind::Tree, b"")?;
                            }
                            et
                        }
                    };
                    let parents: Vec<ObjectId> = head_oid.into_iter().collect();
                    let commit_obj = Commit::new(
                        tree_id,
                        parents,
                        final_author,
                        final_committer,
                        Vec::new(),
                        commit_msg,
                    );
                    let new_oid = repo
                        .odb()
                        .write(ObjectKind::Commit, &commit_obj.serialize())?;
                    let subj = commit_obj.subject();
                    let head_ref = RefName::from_raw("HEAD");
                    repo.refs().update(
                        &head_ref,
                        &new_oid,
                        head_oid.as_ref(),
                        Some(&format!("am: {}", subj)),
                    )?;
                    write_oid_file(&apply_dir.join("abort-safety"), &new_oid)
                        .map_err(|e| CliError::fatal(e.to_string()))?;
                    cur += 1;
                    continue;
                }
            }
        }

        // Apply patch via `rgit_revwalk_diff::apply_patch_with_index` with optional `--3way` fallback.
        let conflict_style = resolve_conflict_style(repo.config());
        struct AmConflict {
            path: Vec<u8>,
            base: Vec<u8>,
            ours: Vec<u8>,
            theirs: Vec<u8>,
        }
        let recorded_conflicts: RefCell<Vec<AmConflict>> = RefCell::new(Vec::new());

        let hook_fn = |rel_path: &Path,
                       base: &[u8],
                       ours: &[u8],
                       theirs: &[u8]|
         -> rgit_revwalk_diff::Result<(Vec<u8>, bool)> {
            let merge_opts = BlobMergeOptions {
                style: conflict_style,
                ours_label: "ours".to_string(),
                base_label: "base".to_string(),
                theirs_label: "theirs".to_string(),
                ..BlobMergeOptions::default()
            };
            let mres = merge_blobs(base, ours, theirs, &merge_opts)
                .map_err(|e| rgit_revwalk_diff::Error::Other(e.to_string()))?;
            if mres.conflicts > 0 {
                let path_bytes = path_to_slash_bytes(rel_path);
                recorded_conflicts.borrow_mut().push(AmConflict {
                    path: path_bytes,
                    base: base.to_vec(),
                    ours: ours.to_vec(),
                    theirs: theirs.to_vec(),
                });
                Ok((mres.content, true))
            } else {
                Ok((mres.content, false))
            }
        };

        let three_way_hook: Option<ThreeWayHook<'_>> = if session_opts.three_way {
            Some(&hook_fn)
        } else {
            None
        };

        let apply_opts = ApplyOptions {
            check_only: false,
            cached: false,
            index: true,
            fuzz: 0,
            ignore_whitespace: session_opts.ignore_whitespace,
            strip: session_opts.strip,
            directory: session_opts.directory.clone(),
            reverse: false,
            reject: session_opts.reject,
        };

        let idx_view: &dyn IndexView = &index;
        let apply_res = apply_patch_with_index(
            &work_tree,
            &patches,
            &apply_opts,
            Some(idx_view),
            Some(repo.odb()),
            three_way_hook,
        );

        let conflicts = recorded_conflicts.into_inner();
        match apply_res {
            Ok(res) if res.is_clean() && conflicts.is_empty() => {
                apply_am_index_updates(&work_tree, repo.odb(), &mut index, &res.index_updates)?;
                let tree_id = index.write_tree_and_cache(repo.odb())?;
                let head_oid = repo.refs().read_head()?.id();
                let parents: Vec<ObjectId> = head_oid.into_iter().collect();
                let commit_obj = Commit::new(
                    tree_id,
                    parents,
                    final_author,
                    final_committer,
                    Vec::new(),
                    commit_msg,
                );
                let new_oid = repo
                    .odb()
                    .write(ObjectKind::Commit, &commit_obj.serialize())?;
                let subj = commit_obj.subject();
                let head_ref = RefName::from_raw("HEAD");
                repo.refs().update(
                    &head_ref,
                    &new_oid,
                    head_oid.as_ref(),
                    Some(&format!("am: {}", subj)),
                )?;
                index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
                write_oid_file(&apply_dir.join("abort-safety"), &new_oid)
                    .map_err(|e| CliError::fatal(e.to_string()))?;
                cur += 1;
            }
            Ok(res) if !conflicts.is_empty() => {
                // Record non-conflicting updates first, then stage 1/2/3 entries for conflicts.
                apply_am_index_updates(&work_tree, repo.odb(), &mut index, &res.index_updates)?;
                for c in &conflicts {
                    let base_id = repo.odb().write(ObjectKind::Blob, &c.base)?;
                    let ours_id = repo.odb().write(ObjectKind::Blob, &c.ours)?;
                    let theirs_id = repo.odb().write(ObjectKind::Blob, &c.theirs)?;
                    index.remove(&c.path, None);
                    for (stage, oid) in [(1u8, base_id), (2u8, ours_id), (3u8, theirs_id)] {
                        index.insert(IndexEntry::new(
                            StatData::default(),
                            0o100644,
                            oid,
                            stage,
                            c.path.clone(),
                            EntryFlags::default(),
                        ));
                    }
                    eprintln!(
                        "CONFLICT (content): Merge conflict in {}",
                        String::from_utf8_lossy(&c.path)
                    );
                }
                index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
                eprintln!("Patch failed at {:04} {}", cur, parsed.subject);
                eprintln!(
                    "hint: Use 'git am --show-current-patch=diff' to see the failed patch"
                );
                eprintln!(
                    "hint: When you have resolved this problem, run \"git am --continue\"."
                );
                eprintln!("hint: If you prefer to skip this patch, run \"git am --skip\" instead.");
                eprintln!(
                    "hint: To restore the original branch and stop patching, run \"git am --abort\"."
                );
                return Ok(128);
            }
            Ok(res) => {
                for (path, reason) in &res.rejected {
                    eprintln!("error: patch failed: {}: {}", path.display(), reason);
                }
                eprintln!("Patch failed at {:04} {}", cur, parsed.subject);
                eprintln!(
                    "hint: Use 'git am --show-current-patch=diff' to see the failed patch"
                );
                eprintln!(
                    "hint: When you have resolved this problem, run \"git am --continue\"."
                );
                eprintln!("hint: If you prefer to skip this patch, run \"git am --skip\" instead.");
                eprintln!(
                    "hint: To restore the original branch and stop patching, run \"git am --abort\"."
                );
                return Ok(128);
            }
            Err(e) => {
                eprintln!("error: {}", e);
                eprintln!("Patch failed at {:04} {}", cur, parsed.subject);
                eprintln!(
                    "hint: Use 'git am --show-current-patch=diff' to see the failed patch"
                );
                eprintln!(
                    "hint: When you have resolved this problem, run \"git am --continue\"."
                );
                eprintln!("hint: If you prefer to skip this patch, run \"git am --skip\" instead.");
                eprintln!(
                    "hint: To restore the original branch and stop patching, run \"git am --abort\"."
                );
                return Ok(128);
            }
        }
    }

    // All patches applied cleanly: remove `.git/rebase-apply/`.
    remove_dir_if_exists(apply_dir).map_err(|e| CliError::fatal(e.to_string()))?;
    let _ = remove_file_if_exists(&repo.paths().git_dir().join("MERGE_MSG"));
    Ok(0)
}

fn resolve_conflict_style(config: &Config) -> ConflictStyle {
    match config.get("merge.conflictstyle").as_deref() {
        Some("diff3") => ConflictStyle::Diff3,
        Some("zdiff3") => ConflictStyle::ZDiff3,
        _ => ConflictStyle::Merge,
    }
}

fn path_to_slash_bytes(p: &Path) -> Vec<u8> {
    p.to_string_lossy().replace('\\', "/").into_bytes()
}

fn apply_am_index_updates(
    work_tree: &Path,
    odb: &Odb,
    index: &mut Index,
    updates: &[IndexUpdate],
) -> Result<(), CliError> {
    for upd in updates {
        if upd.remove {
            index.remove(&upd.path, None);
        } else {
            let abs = work_tree.join(String::from_utf8_lossy(&upd.path).as_ref());
            let oid = match upd.id {
                Some(id) => id,
                None => {
                    let bytes = fs::read(&abs)?;
                    odb.write(ObjectKind::Blob, &bytes)?
                }
            };
            let mode = upd.mode.unwrap_or(0o100644);
            let stat = fs::symlink_metadata(&abs)
                .map(|m| StatData::from_metadata(&m))
                .unwrap_or_default();
            index.remove(&upd.path, None);
            index.insert(IndexEntry::new(
                stat,
                mode,
                oid,
                0,
                upd.path.clone(),
                EntryFlags::default(),
            ));
        }
    }
    Ok(())
}

fn apply_am_date_overrides(
    mut author: Signature,
    mut committer: Signature,
    committer_date_is_author_date: bool,
    ignore_date: bool,
) -> (Signature, Signature) {
    if ignore_date {
        author = Signature::new(author.name(), author.email(), *committer.when());
    }
    if committer_date_is_author_date {
        committer = Signature::new(committer.name(), committer.email(), *author.when());
    }
    (author, committer)
}

fn resolve_am_author(parsed: &ParsedMail, config: &Config) -> Result<Signature, CliError> {
    let now = current_unix_seconds();
    let tz = local_tz_offset_minutes(now);
    let ts = match parsed.author_date.as_deref() {
        Some(d) if !d.trim().is_empty() => parse_git_date(d.trim(), now, tz)
            .unwrap_or_else(|_| Timestamp::new(now, tz)),
        _ => Timestamp::new(now, tz),
    };
    if !parsed.author_name.is_empty() || !parsed.author_email.is_empty() {
        let name = if parsed.author_name.is_empty() {
            parsed.author_email.clone()
        } else {
            parsed.author_name.clone()
        };
        return Ok(Signature::new(name, parsed.author_email.clone(), ts));
    }
    IdentResolver::new(config).resolve_author(None, None)
}

fn build_am_commit_message(
    parsed: &ParsedMail,
    include_message_id: bool,
    signoff: bool,
    config: &Config,
) -> Result<String, CliError> {
    let mut msg = parsed.subject.trim().to_string();
    let body = parsed.body.trim_matches(['\r', '\n']);
    if !body.is_empty() {
        if !msg.is_empty() {
            msg.push_str("\n\n");
        }
        msg.push_str(body);
    }
    if include_message_id {
        if let Some(ref mid) = parsed.message_id {
            if !msg.is_empty() {
                msg.push_str("\n\n");
            }
            msg.push_str("Message-Id: ");
            msg.push_str(mid.trim());
        }
    }
    if !msg.is_empty() && !msg.ends_with('\n') {
        msg.push('\n');
    }
    if signoff {
        let committer = IdentResolver::new(config).resolve_committer(None)?;
        msg = append_signoff_line(&msg, &committer);
    }
    Ok(msg)
}

/// Splits an mbox stream (or single RFC-2822 / `format-patch` message) into individual mail chunks.
fn split_mbox(raw: &[u8]) -> Vec<Vec<u8>> {
    if raw.iter().all(|b| b.is_ascii_whitespace()) {
        return Vec::new();
    }
    let mut messages: Vec<Vec<u8>> = Vec::new();
    let mut current: Vec<u8> = Vec::new();
    let mut in_message = false;
    let mut prev_blank = true;

    let mut pos = 0;
    while pos < raw.len() {
        let line_end = raw[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|off| pos + off + 1)
            .unwrap_or(raw.len());
        let line = &raw[pos..line_end];
        let trimmed = strip_crlf(line);

        if is_mbox_from_separator(trimmed) && (prev_blank || !in_message) {
            if in_message && !current.is_empty() {
                messages.push(std::mem::take(&mut current));
            }
            in_message = true;
            prev_blank = false;
            pos = line_end;
            continue;
        }

        if !in_message {
            if trimmed.is_empty() {
                pos = line_end;
                continue;
            }
            in_message = true;
        }

        current.extend_from_slice(line);
        prev_blank = trimmed.is_empty();
        pos = line_end;
    }

    if in_message && !current.is_empty() {
        messages.push(current);
    }
    messages
}

fn strip_crlf(line: &[u8]) -> &[u8] {
    let l = line.strip_suffix(b"\n").unwrap_or(line);
    l.strip_suffix(b"\r").unwrap_or(l)
}

fn is_mbox_from_separator(line: &[u8]) -> bool {
    if !line.starts_with(b"From ") {
        return false;
    }
    let rest = match std::str::from_utf8(&line[5..]) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let parts: Vec<&str> = rest.split_whitespace().collect();
    if parts.len() < 3 {
        return false;
    }
    // `git format-patch` always emits `From <40-hex> Mon Sep 17 00:00:00 2001`
    if parts[0].len() == 40 && parts[0].bytes().all(|b| b.is_ascii_hexdigit()) {
        return true;
    }
    // General mbox `From <addr> <Weekday> <Month> ...`
    let weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
    weekdays.contains(&parts[1])
}

/// Parses one RFC-2822 / `format-patch` email into headers, cleaned subject/body, and patch bytes.
fn parse_mailinfo(
    raw: &[u8],
    keep_mode: AmKeepMode,
    scissors: bool,
) -> Result<ParsedMail, CliError> {
    // Split headers from body at first blank line.
    let mut header_lines: Vec<String> = Vec::new();
    let mut pos = 0;
    let mut body_start = raw.len();

    while pos < raw.len() {
        let line_end = raw[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|off| pos + off + 1)
            .unwrap_or(raw.len());
        let trimmed = strip_crlf(&raw[pos..line_end]);
        pos = line_end;
        if trimmed.is_empty() {
            body_start = pos;
            break;
        }
        let s = String::from_utf8_lossy(trimmed).into_owned();
        if (s.starts_with(' ') || s.starts_with('\t')) && !header_lines.is_empty() {
            if let Some(last) = header_lines.last_mut() {
                last.push(' ');
                last.push_str(s.trim());
            }
        } else {
            header_lines.push(s);
        }
    }

    let mut from_raw: Option<String> = None;
    let mut date_raw: Option<String> = None;
    let mut subject_raw: Option<String> = None;
    let mut message_id: Option<String> = None;
    let mut transfer_encoding: Option<String> = None;

    for h in &header_lines {
        if let Some(colon) = h.find(':') {
            let key = h[..colon].trim().to_ascii_lowercase();
            let val = decode_rfc2047(h[colon + 1..].trim());
            match key.as_str() {
                "from" => from_raw = Some(val),
                "date" => date_raw = Some(val),
                "subject" => subject_raw = Some(val),
                "message-id" => message_id = Some(val),
                "content-transfer-encoding" => transfer_encoding = Some(val.to_ascii_lowercase()),
                _ => {}
            }
        }
    }

    // Decode body transfer encoding if quoted-printable or base64.
    let body_raw = &raw[body_start..];
    let decoded_body: Vec<u8> = match transfer_encoding.as_deref().map(str::trim) {
        Some("quoted-printable") => decode_quoted_printable(body_raw),
        Some("base64") => decode_base64_bytes(body_raw),
        _ => body_raw.to_vec(),
    };

    // Split decoded body into lines while preserving byte offsets for exact patch slicing.
    let mut line_slices: Vec<(usize, usize)> = Vec::new();
    let mut p = 0;
    while p < decoded_body.len() {
        let next = decoded_body[p..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|o| p + o + 1)
            .unwrap_or(decoded_body.len());
        line_slices.push((p, next));
        p = next;
    }

    // Handle scissors (`-- >8 --`) if enabled.
    let mut start_line_idx = 0usize;
    if scissors {
        for (idx, &(s, e)) in line_slices.iter().enumerate() {
            let line = String::from_utf8_lossy(strip_crlf(&decoded_body[s..e]));
            if is_scissors_line(&line) {
                start_line_idx = idx + 1;
                break;
            }
        }
    }

    // Skip leading blank lines after headers / scissors.
    while start_line_idx < line_slices.len() {
        let (s, e) = line_slices[start_line_idx];
        if strip_crlf(&decoded_body[s..e]).is_empty() {
            start_line_idx += 1;
        } else {
            break;
        }
    }

    // Parse optional in-body `From:`, `Date:`, `Subject:` overrides.
    while start_line_idx < line_slices.len() {
        let (s, e) = line_slices[start_line_idx];
        let line = String::from_utf8_lossy(strip_crlf(&decoded_body[s..e]));
        if let Some(rest) = strip_header_prefix(&line, "from:") {
            from_raw = Some(decode_rfc2047(rest.trim()));
            start_line_idx += 1;
        } else if let Some(rest) = strip_header_prefix(&line, "date:") {
            date_raw = Some(decode_rfc2047(rest.trim()));
            start_line_idx += 1;
        } else if let Some(rest) = strip_header_prefix(&line, "subject:") {
            subject_raw = Some(decode_rfc2047(rest.trim()));
            start_line_idx += 1;
        } else {
            break;
        }
    }

    // Skip blank lines after in-body headers.
    while start_line_idx < line_slices.len() {
        let (s, e) = line_slices[start_line_idx];
        if strip_crlf(&decoded_body[s..e]).is_empty() {
            start_line_idx += 1;
        } else {
            break;
        }
    }

    // Find split between commit message body and patch content.
    let mut patch_line_idx = line_slices.len();
    for idx in start_line_idx..line_slices.len() {
        let (s, e) = line_slices[idx];
        let trimmed = strip_crlf(&decoded_body[s..e]);
        if is_patch_break_line(trimmed, &decoded_body, &line_slices, idx) {
            patch_line_idx = idx;
            break;
        }
    }

    let mut msg_body = String::new();
    for &(s, e) in &line_slices[start_line_idx..patch_line_idx] {
        let line = String::from_utf8_lossy(strip_crlf(&decoded_body[s..e]));
        msg_body.push_str(&line);
        msg_body.push('\n');
    }

    let patch_bytes = if patch_line_idx < line_slices.len() {
        let patch_start = line_slices[patch_line_idx].0;
        decoded_body[patch_start..].to_vec()
    } else {
        Vec::new()
    };

    let (author_name, author_email) = match from_raw.as_deref() {
        Some(f) => parse_mail_from(f),
        None => (String::new(), String::new()),
    };

    let subject = clean_mail_subject(subject_raw.as_deref().unwrap_or(""), keep_mode);

    Ok(ParsedMail {
        author_name,
        author_email,
        author_date: date_raw,
        subject,
        body: msg_body,
        message_id,
        patch_bytes,
    })
}

fn strip_header_prefix<'a>(line: &'a str, prefix_lower: &str) -> Option<&'a str> {
    if line.len() >= prefix_lower.len()
        && line[..prefix_lower.len()].eq_ignore_ascii_case(prefix_lower)
    {
        Some(&line[prefix_lower.len()..])
    } else {
        None
    }
}

fn is_patch_break_line(
    trimmed: &[u8],
    body: &[u8],
    slices: &[(usize, usize)],
    idx: usize,
) -> bool {
    if trimmed == b"---"
        || (trimmed.starts_with(b"--- ") && trimmed[4..].iter().all(|b| b.is_ascii_whitespace()))
    {
        return true;
    }
    if trimmed.starts_with(b"diff --git ")
        || trimmed.starts_with(b"diff -u ")
        || trimmed.starts_with(b"Index: ")
    {
        return true;
    }
    if trimmed.starts_with(b"--- ") && idx + 1 < slices.len() {
        let (ns, ne) = slices[idx + 1];
        let next_line = strip_crlf(&body[ns..ne]);
        if next_line.starts_with(b"+++ ") {
            return true;
        }
    }
    false
}

fn is_scissors_line(line: &str) -> bool {
    let t = line.trim();
    if t.len() < 8 {
        return false;
    }
    let has_scissor = t.contains(">8")
        || t.contains("8<")
        || t.contains("o<")
        || t.contains(">o")
        || t.contains("%<")
        || t.contains(">%");
    if !has_scissor {
        return false;
    }
    let dashes = t.bytes().filter(|&b| b == b'-' || b == b'=' || b == b'_').count();
    dashes >= 4
}

fn clean_mail_subject(raw: &str, keep_mode: AmKeepMode) -> String {
    let mut s = raw.trim().to_string();
    if keep_mode == AmKeepMode::Keep {
        return s;
    }
    loop {
        let trimmed = s.trim_start();
        // Strip leading `Re:` / `Fwd:` prefixes.
        if trimmed.len() >= 3 && trimmed[..3].eq_ignore_ascii_case("re:") {
            s = trimmed[3..].trim_start().to_string();
            continue;
        }
        if trimmed.len() >= 4 && trimmed[..4].eq_ignore_ascii_case("fwd:") {
            s = trimmed[4..].trim_start().to_string();
            continue;
        }
        // Strip leading `[...]` tag blocks.
        if trimmed.starts_with('[') {
            if let Some(close) = trimmed.find(']') {
                let inside = &trimmed[1..close];
                let should_strip = match keep_mode {
                    AmKeepMode::Strip => true,
                    AmKeepMode::KeepNonPatch => {
                        let up = inside.to_ascii_uppercase();
                        up == "PATCH"
                            || up.starts_with("PATCH ")
                            || up.starts_with("PATCH/")
                            || up.contains(" PATCH")
                    }
                    AmKeepMode::Keep => false,
                };
                if should_strip {
                    s = trimmed[close + 1..].trim_start().to_string();
                    continue;
                }
            }
        }
        break;
    }
    s.trim().to_string()
}

fn parse_mail_from(raw: &str) -> (String, String) {
    let s = raw.trim();
    if let (Some(lt), Some(gt)) = (s.find('<'), s.rfind('>')) {
        if lt < gt {
            let email = s[lt + 1..gt].trim().to_string();
            let mut name = s[..lt].trim().to_string();
            if name.starts_with('"') && name.ends_with('"') && name.len() >= 2 {
                name = name[1..name.len() - 1].replace("\\\"", "\"");
            }
            if name.is_empty() {
                // Check for trailing `(Name)` after `>`.
                let after = s[gt + 1..].trim();
                if after.starts_with('(') && after.ends_with(')') && after.len() >= 2 {
                    name = after[1..after.len() - 1].trim().to_string();
                }
            }
            return (name, email);
        }
    }
    if let (Some(lp), Some(rp)) = (s.find('('), s.rfind(')')) {
        if lp < rp {
            let email = s[..lp].trim().to_string();
            let name = s[lp + 1..rp].trim().to_string();
            return (name, email);
        }
    }
    (s.to_string(), s.to_string())
}

fn decode_rfc2047(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find("=?") {
        out.push_str(&rest[..start]);
        let after_start = &rest[start + 2..];
        let Some(q1) = after_start.find('?') else {
            out.push_str(&rest[start..]);
            return out;
        };
        let after_q1 = &after_start[q1 + 1..];
        let Some(q2) = after_q1.find('?') else {
            out.push_str(&rest[start..]);
            return out;
        };
        let enc = &after_q1[..q2];
        let after_q2 = &after_q1[q2 + 1..];
        let Some(end) = after_q2.find("?=") else {
            out.push_str(&rest[start..]);
            return out;
        };
        let payload = &after_q2[..end];
        let decoded = if enc.eq_ignore_ascii_case("q") {
            let replaced = payload.replace('_', " ");
            String::from_utf8_lossy(&decode_quoted_printable(replaced.as_bytes())).into_owned()
        } else if enc.eq_ignore_ascii_case("b") {
            String::from_utf8_lossy(&decode_base64_bytes(payload.as_bytes())).into_owned()
        } else {
            rest[start..start + 2 + q1 + 1 + q2 + 1 + end + 2].to_string()
        };
        out.push_str(&decoded);
        rest = &after_q2[end + 2..];
        // Collapse whitespace between adjacent encoded words per RFC 2047.
        let trimmed = rest.trim_start_matches([' ', '\t']);
        if trimmed.starts_with("=?") {
            rest = trimmed;
        }
    }
    out.push_str(rest);
    out
}

fn decode_quoted_printable(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        if input[i] == b'=' {
            if i + 1 < input.len() && input[i + 1] == b'\n' {
                i += 2;
                continue;
            }
            if i + 2 < input.len() && input[i + 1] == b'\r' && input[i + 2] == b'\n' {
                i += 3;
                continue;
            }
            if i + 2 < input.len() {
                if let (Some(h), Some(l)) = (hex_val(input[i + 1]), hex_val(input[i + 2])) {
                    out.push((h << 4) | l);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(input[i]);
        i += 1;
    }
    out
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn decode_base64_bytes(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = [0u8; 4];
    let mut count = 0usize;
    let mut pad = 0usize;
    for &b in input {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                pad += 1;
                0
            }
            _ => continue,
        };
        buf[count] = v;
        count += 1;
        if count == 4 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
            if pad < 2 {
                out.push((buf[1] << 4) | (buf[2] >> 2));
            }
            if pad < 1 {
                out.push((buf[2] << 6) | buf[3]);
            }
            count = 0;
            pad = 0;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::rebase::{
        rebase_after_fetch, rebase_will_write_commits, PullRebaseOpts, RebaseEmptyMode,
        RebaseRunContext,
    };
    use rgit_merge_rebase::RebaseOptions;
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn make_test_repo(tag: &str) -> PathBuf {
        let n = TEST_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rgit-cli-seq-test-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&root);
        let gd = root.join(".git");
        fs::create_dir_all(gd.join("objects/pack")).unwrap();
        fs::create_dir_all(gd.join("refs/heads")).unwrap();
        fs::create_dir_all(gd.join("refs/tags")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            gd.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n[user]\n\tname = Test User\n\temail = test@example.com\n",
        )
        .unwrap();
        root
    }

    fn opts_for(root: &Path) -> GlobalOpts {
        GlobalOpts {
            git_dir: Some(root.join(".git")),
            work_tree: Some(root.to_path_buf()),
            ..GlobalOpts::default()
        }
    }

    fn v(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    fn commit_file(opts: &GlobalOpts, root: &Path, path: &str, content: &str, msg: &str) -> ObjectId {
        let full = root.join(path);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&full, content).unwrap();
        assert_eq!(
            crate::cmd::worktree::run(opts, "add", &v(&[path])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(opts, "commit", &v(&["-m", msg])).unwrap(),
            0
        );
        head_oid(opts)
    }

    fn head_oid(opts: &GlobalOpts) -> ObjectId {
        Repo::open(opts)
            .unwrap()
            .refs()
            .resolve("HEAD")
            .unwrap()
            .unwrap()
    }

    fn head_commit(opts: &GlobalOpts) -> Commit {
        let repo = Repo::open(opts).unwrap();
        let oid = repo.refs().resolve("HEAD").unwrap().unwrap();
        load_commit_obj(repo.odb(), &oid).unwrap()
    }

    fn checkout(opts: &GlobalOpts, args: &[&str]) {
        assert_eq!(
            crate::cmd::worktree::run(opts, "checkout", &v(args)).unwrap(),
            0
        );
    }

    #[test]
    fn cherry_pick_single_range_flags_and_mainline() {
        let root = make_test_repo("cp-basic");
        let opts = opts_for(&root);

        let base = commit_file(&opts, &root, "a.txt", "base\n", "base");
        checkout(&opts, &["-b", "side"]);
        let s1 = commit_file(&opts, &root, "s1.txt", "one\n", "side one");
        let s2 = commit_file(&opts, &root, "s2.txt", "two\n", "side two");
        checkout(&opts, &["main"]);
        commit_file(&opts, &root, "m.txt", "main\n", "main commit");

        // Single cherry-pick with -x and -s.
        assert_eq!(
            run(&opts, "cherry-pick", &v(&["-x", "-s", &s1.to_hex()])).unwrap(),
            0
        );
        let c = head_commit(&opts);
        assert!(c.message().contains(&format!("(cherry picked from commit {})", s1.to_hex())));
        assert!(c.message().contains("Signed-off-by: Test User <test@example.com>"));
        assert_eq!(fs::read_to_string(root.join("s1.txt")).unwrap(), "one\n");

        // `-n` stages without creating a commit.
        let before_n = head_oid(&opts);
        assert_eq!(
            run(&opts, "cherry-pick", &v(&["-n", &s2.to_hex()])).unwrap(),
            0
        );
        assert_eq!(head_oid(&opts), before_n);
        assert_eq!(fs::read_to_string(root.join("s2.txt")).unwrap(), "two\n");
        assert_eq!(
            crate::cmd::merge::run(&opts, "reset", &v(&["--hard", "HEAD"])).unwrap(),
            0
        );

        // Revision range `base..side` applied chronologically onto fresh branch.
        checkout(&opts, &["-b", "range-target", &base.to_hex()]);
        commit_file(&opts, &root, "rt.txt", "rt\n", "rt base");
        let range = format!("{}..{}", base.to_hex(), s2.to_hex());
        assert_eq!(run(&opts, "cherry-pick", &v(&[&range])).unwrap(), 0);
        assert_eq!(fs::read_to_string(root.join("s1.txt")).unwrap(), "one\n");
        assert_eq!(fs::read_to_string(root.join("s2.txt")).unwrap(), "two\n");
        let tip = head_commit(&opts);
        assert_eq!(tip.subject(), "side two");

        // `--ff` fast-forwards when picking descendant of HEAD.
        checkout(&opts, &["-b", "ff-branch", &base.to_hex()]);
        assert_eq!(
            run(&opts, "cherry-pick", &v(&["--ff", &s1.to_hex()])).unwrap(),
            0
        );
        assert_eq!(head_oid(&opts), s1);

        // `--empty=drop` drops redundant commit cleanly.
        assert_eq!(
            run(&opts, "cherry-pick", &v(&["--empty=drop", &s1.to_hex()])).unwrap(),
            0
        );
        assert_eq!(head_oid(&opts), s1);

        // Merge commit cherry-pick requires `-m` and succeeds with `-m 1`.
        checkout(&opts, &["main"]);
        assert_eq!(
            crate::cmd::merge::run(&opts, "merge", &v(&["--no-ff", "-m", "merge side", "side"]))
                .unwrap(),
            0
        );
        let merge_oid = head_oid(&opts);
        checkout(&opts, &["-b", "mp-target", &base.to_hex()]);
        assert!(run(&opts, "cherry-pick", &v(&[&merge_oid.to_hex()])).is_err());
        assert_eq!(
            run(&opts, "cherry-pick", &v(&["-m", "1", &merge_oid.to_hex()])).unwrap(),
            0
        );
        assert!(root.join("s2.txt").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cherry_pick_conflict_abort_skip_quit_continue() {
        let root = make_test_repo("cp-conflict");
        let opts = opts_for(&root);

        let base = commit_file(&opts, &root, "f.txt", "line1\norig\nline3\n", "base");
        checkout(&opts, &["-b", "side"]);
        let c1 = commit_file(&opts, &root, "f.txt", "line1\nside1\nline3\n", "side1");
        let c2 = commit_file(&opts, &root, "extra.txt", "extra\n", "side2");
        checkout(&opts, &["main"]);
        let main_tip = commit_file(&opts, &root, "f.txt", "line1\nmain\nline3\n", "main");

        let range = format!("{}..{}", base.to_hex(), c2.to_hex());

        // Conflict stops with exit 1 and CHERRY_PICK_HEAD.
        assert_eq!(run(&opts, "cherry-pick", &v(&[&range])).unwrap(), 1);
        assert!(root.join(".git/CHERRY_PICK_HEAD").is_file());

        // `--abort` restores main_tip and removes sequencer state.
        assert_eq!(run(&opts, "cherry-pick", &v(&["--abort"])).unwrap(), 0);
        assert_eq!(head_oid(&opts), main_tip);
        assert!(!root.join(".git/CHERRY_PICK_HEAD").exists());
        assert!(!root.join(".git/sequencer").exists());

        // Conflict again -> `--skip` skips c1 and applies c2.
        assert_eq!(run(&opts, "cherry-pick", &v(&[&range])).unwrap(), 1);
        assert_eq!(run(&opts, "cherry-pick", &v(&["--skip"])).unwrap(), 0);
        assert_eq!(fs::read_to_string(root.join("f.txt")).unwrap(), "line1\nmain\nline3\n");
        assert_eq!(fs::read_to_string(root.join("extra.txt")).unwrap(), "extra\n");
        assert!(!root.join(".git/sequencer").exists());

        // Reset back, conflict on single commit -> `--quit` cleans metadata without reverting worktree.
        assert_eq!(
            crate::cmd::merge::run(&opts, "reset", &v(&["--hard", &main_tip.to_hex()])).unwrap(),
            0
        );
        assert_eq!(run(&opts, "cherry-pick", &v(&[&c1.to_hex()])).unwrap(), 1);
        assert_eq!(run(&opts, "cherry-pick", &v(&["--quit"])).unwrap(), 0);
        assert!(!root.join(".git/CHERRY_PICK_HEAD").exists());
        assert_eq!(
            crate::cmd::merge::run(&opts, "reset", &v(&["--hard", "HEAD"])).unwrap(),
            0
        );

        // Conflict on range -> resolve, stage, and `--continue` finishes both commits.
        assert_eq!(run(&opts, "cherry-pick", &v(&[&range])).unwrap(), 1);
        fs::write(root.join("f.txt"), "line1\nresolved\nline3\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["f.txt"])).unwrap(),
            0
        );
        assert_eq!(run(&opts, "cherry-pick", &v(&["--continue"])).unwrap(), 0);
        assert_eq!(
            fs::read_to_string(root.join("f.txt")).unwrap(),
            "line1\nresolved\nline3\n"
        );
        assert_eq!(fs::read_to_string(root.join("extra.txt")).unwrap(), "extra\n");
        assert!(!root.join(".git/sequencer").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn revert_single_range_reference_and_conflict() {
        let root = make_test_repo("revert");
        let opts = opts_for(&root);

        let c0 = commit_file(&opts, &root, "f.txt", "v0\n", "initial");
        let c1 = commit_file(&opts, &root, "f.txt", "v1\n", "first change");
        let c2 = commit_file(&opts, &root, "f.txt", "v2\n", "second change");

        // Revert range c0..c2 in reverse-chronological order cleanly back to v0.
        let range = format!("{}..{}", c0.to_hex(), c2.to_hex());
        assert_eq!(run(&opts, "revert", &v(&["--no-edit", &range])).unwrap(), 0);
        assert_eq!(fs::read_to_string(root.join("f.txt")).unwrap(), "v0\n");
        let tip = head_commit(&opts);
        assert!(tip.subject().contains("Revert \"first change\""));

        // Revert with `--reference` and `--signoff`.
        assert_eq!(
            crate::cmd::merge::run(&opts, "reset", &v(&["--hard", &c1.to_hex()])).unwrap(),
            0
        );
        assert_eq!(
            run(
                &opts,
                "revert",
                &v(&["--no-edit", "--reference", "-s", &c1.to_hex()])
            )
            .unwrap(),
            0
        );
        let ref_c = head_commit(&opts);
        assert!(ref_c.message().contains("This reverts commit "));
        assert!(ref_c.message().contains("first change"));
        assert!(ref_c.message().contains("Signed-off-by: Test User <test@example.com>"));

        // Conflict when reverting c1 on top of c2 -> abort, then resolve & continue.
        assert_eq!(
            crate::cmd::merge::run(&opts, "reset", &v(&["--hard", &c2.to_hex()])).unwrap(),
            0
        );
        assert_eq!(
            run(&opts, "revert", &v(&["--no-edit", &c1.to_hex()])).unwrap(),
            1
        );
        assert!(root.join(".git/REVERT_HEAD").is_file());
        assert_eq!(run(&opts, "revert", &v(&["--abort"])).unwrap(), 0);
        assert_eq!(head_oid(&opts), c2);

        assert_eq!(
            run(&opts, "revert", &v(&["--no-edit", &c1.to_hex()])).unwrap(),
            1
        );
        fs::write(root.join("f.txt"), "v2-minus-v1\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["f.txt"])).unwrap(),
            0
        );
        assert_eq!(run(&opts, "revert", &v(&["--continue"])).unwrap(), 0);
        assert!(!root.join(".git/REVERT_HEAD").exists());
        assert_eq!(fs::read_to_string(root.join("f.txt")).unwrap(), "v2-minus-v1\n");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rebase_linear_onto_keep_base_signoff_autostash_and_exec() {
        let root = make_test_repo("rebase-modes");
        let opts = opts_for(&root);

        let base = commit_file(&opts, &root, "base.txt", "base\n", "base");
        checkout(&opts, &["-b", "topic"]);
        commit_file(&opts, &root, "t1.txt", "t1\n", "topic 1");
        commit_file(&opts, &root, "t2.txt", "t2\n", "topic 2");

        checkout(&opts, &["main"]);
        let main_tip = commit_file(&opts, &root, "m1.txt", "m1\n", "main 1");

        // Rebase `topic` onto `main` with `--signoff`, `--autostash`, and `-x` built-in command.
        checkout(&opts, &["topic"]);
        fs::write(root.join("base.txt"), "dirty-local\n").unwrap();
        assert_eq!(
            run(
                &opts,
                "rebase",
                &v(&[
                    "--autostash",
                    "--signoff",
                    "-x",
                    "test -f m1.txt",
                    "main",
                ])
            )
            .unwrap(),
            0
        );
        assert_eq!(
            fs::read_to_string(root.join("base.txt")).unwrap(),
            "dirty-local\n"
        );
        assert!(root.join("m1.txt").exists());
        assert!(root.join("t1.txt").exists());
        assert!(root.join("t2.txt").exists());
        let tip = head_commit(&opts);
        assert!(tip.message().contains("Signed-off-by: Test User <test@example.com>"));
        let p1 = load_commit_obj(Repo::open(&opts).unwrap().odb(), &tip.parents()[0]).unwrap();
        assert_eq!(p1.parents()[0], main_tip);

        // Clean dirty worktree, then test `--onto`: replay only t2 onto `base`.
        fs::write(root.join("base.txt"), "base\n").unwrap();
        assert_eq!(
            run(
                &opts,
                "rebase",
                &v(&["--onto", &base.to_hex(), "HEAD~1", "topic"])
            )
            .unwrap(),
            0
        );
        assert!(!root.join("t1.txt").exists());
        assert!(!root.join("m1.txt").exists());
        assert!(root.join("t2.txt").exists());
        assert_eq!(head_commit(&opts).parents()[0], base);

        // `--keep-base` rebases onto merge-base of upstream and branch.
        checkout(&opts, &["-b", "kb", &main_tip.to_hex()]);
        commit_file(&opts, &root, "kb.txt", "kb\n", "kb commit");
        assert_eq!(
            run(&opts, "rebase", &v(&["--keep-base", "--force-rebase", "main"])).unwrap(),
            0
        );
        assert_eq!(head_commit(&opts).parents()[0], main_tip);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rebase_apply_whitespace_fix_and_conflict_lifecycle() {
        let root = make_test_repo("rebase-apply-conflict");
        let opts = opts_for(&root);

        let _base = commit_file(&opts, &root, "file.txt", "a\nb\nc\n", "base");
        checkout(&opts, &["-b", "ws"]);
        commit_file(&opts, &root, "file.txt", "a\nb\nc\ntrail   \n", "add trailing ws");

        checkout(&opts, &["main"]);
        commit_file(&opts, &root, "other.txt", "o\n", "main other");

        // `--apply --whitespace=fix` strips trailing whitespace via `.git/rebase-apply/`.
        checkout(&opts, &["ws"]);
        assert_eq!(
            run(&opts, "rebase", &v(&["--apply", "--whitespace=fix", "main"])).unwrap(),
            0
        );
        assert_eq!(
            fs::read_to_string(root.join("file.txt")).unwrap(),
            "a\nb\nc\ntrail\n"
        );
        assert!(!root.join(".git/rebase-apply").exists());

        // Conflict lifecycle in merge rebase: `--show-current-patch`, `--abort`, `--skip`, `--continue`.
        checkout(&opts, &["-b", "conf-base", "main"]);
        let cb = head_oid(&opts);
        checkout(&opts, &["-b", "conf-branch", &cb.to_hex()]);
        let orig_conf = commit_file(&opts, &root, "other.txt", "from-branch\n", "branch change");
        commit_file(&opts, &root, "keep.txt", "keep\n", "branch keep");
        let branch_before = head_oid(&opts);

        checkout(&opts, &["main"]);
        commit_file(&opts, &root, "other.txt", "from-main\n", "main change");

        checkout(&opts, &["conf-branch"]);
        assert_eq!(run(&opts, "rebase", &v(&["main"])).unwrap(), 1);
        assert!(root.join(".git/rebase-merge").is_dir());
        assert_eq!(
            run(&opts, "rebase", &v(&["--show-current-patch"])).unwrap(),
            0
        );

        // `--abort` restores branch tip cleanly.
        assert_eq!(run(&opts, "rebase", &v(&["--abort"])).unwrap(), 0);
        assert_eq!(head_oid(&opts), branch_before);
        assert!(!root.join(".git/rebase-merge").exists());

        // Re-trigger conflict -> resolve, commit resolution, & `--continue`.
        let _ = orig_conf;
        assert_eq!(run(&opts, "rebase", &v(&["main"])).unwrap(), 1);
        fs::write(root.join("other.txt"), "merged\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["other.txt"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-m", "branch change"])).unwrap(),
            0
        );
        assert_eq!(run(&opts, "rebase", &v(&["--continue"])).unwrap(), 0);
        assert_eq!(fs::read_to_string(root.join("other.txt")).unwrap(), "merged\n");
        assert_eq!(fs::read_to_string(root.join("keep.txt")).unwrap(), "keep\n");
        assert!(!root.join(".git/rebase-merge").exists());

        // `--skip` and `--quit` on conflicting commits.
        checkout(&opts, &["-b", "skip-branch", &cb.to_hex()]);
        commit_file(&opts, &root, "other.txt", "will-skip\n", "skip me");
        commit_file(&opts, &root, "after.txt", "after\n", "after skip");
        assert_eq!(run(&opts, "rebase", &v(&["main"])).unwrap(), 1);
        assert_eq!(run(&opts, "rebase", &v(&["--quit"])).unwrap(), 0);
        assert!(!root.join(".git/rebase-merge").exists());
        assert_eq!(
            crate::cmd::merge::run(&opts, "reset", &v(&["--hard", "HEAD"])).unwrap(),
            0
        );
        checkout(&opts, &["skip-branch"]);
        assert_eq!(run(&opts, "rebase", &v(&["main"])).unwrap(), 1);
        assert_eq!(run(&opts, "rebase", &v(&["--skip"])).unwrap(), 0);
        assert_eq!(
            fs::read_to_string(root.join("other.txt")).unwrap(),
            "from-main\n"
        );
        assert_eq!(fs::read_to_string(root.join("after.txt")).unwrap(), "after\n");

        // `--apply` backend conflict -> `--continue` works directly after staging.
        checkout(&opts, &["-b", "apply-conf", &cb.to_hex()]);
        commit_file(&opts, &root, "other.txt", "apply-branch\n", "apply conflict commit");
        assert_eq!(run(&opts, "rebase", &v(&["--apply", "main"])).unwrap(), 1);
        assert!(root.join(".git/rebase-apply/rebasing").is_file());
        fs::write(root.join("other.txt"), "apply-resolved\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["other.txt"])).unwrap(),
            0
        );
        assert_eq!(run(&opts, "rebase", &v(&["--continue"])).unwrap(), 0);
        assert!(!root.join(".git/rebase-apply").exists());
        assert_eq!(
            fs::read_to_string(root.join("other.txt")).unwrap(),
            "apply-resolved\n"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn am_mbox_scissors_signoff_threeway_and_control() {
        let root = make_test_repo("am-suite");
        let opts = opts_for(&root);

        commit_file(&opts, &root, "f.txt", "line1\nline2\nline3\n", "initial");

        // 1. Apply formatted mbox with `[PATCH]` stripping, scissors, and `--signoff`.
        let patch1 = root.join("0001.patch");
        fs::write(
            &patch1,
            concat!(
                "From 0000000000000000000000000000000000000000 Mon Sep 17 00:00:00 2001\n",
                "From: Mail Author <mail@example.com>\n",
                "Date: Mon, 1 Jan 2024 12:00:00 +0000\n",
                "Subject: [PATCH 1/1] update f.txt\n",
                "\n",
                "Chatter before scissors that must be dropped.\n",
                "-- >8 --\n",
                "Actual commit body after scissors.\n",
                "---\n",
                " f.txt | 2 +-\n",
                " 1 file changed, 1 insertion(+), 1 deletion(-)\n",
                "\n",
                "diff --git a/f.txt b/f.txt\n",
                "--- a/f.txt\n",
                "+++ b/f.txt\n",
                "@@ -1,3 +1,3 @@\n",
                " line1\n",
                "-line2\n",
                "+line2-patched\n",
                " line3\n",
            ),
        )
        .unwrap();

        assert_eq!(
            run(
                &opts,
                "am",
                &v(&["--scissors", "--signoff", patch1.to_str().unwrap()])
            )
            .unwrap(),
            0
        );
        let c = head_commit(&opts);
        assert_eq!(c.subject(), "update f.txt");
        assert!(c.message().contains("Actual commit body after scissors."));
        assert!(!c.message().contains("Chatter before scissors"));
        assert!(c.message().contains("Signed-off-by: Test User <test@example.com>"));
        assert_eq!(c.author().name(), "Mail Author");
        assert_eq!(
            fs::read_to_string(root.join("f.txt")).unwrap(),
            "line1\nline2-patched\nline3\n"
        );

        // 2. Conflicting patch -> `--show-current-patch`, `--abort`, then resolve & `--continue`
        //    with single-patch `--signoff` override.
        let bad_patch = root.join("0002.patch");
        fs::write(
            &bad_patch,
            concat!(
                "From: Another Author <another@example.com>\n",
                "Date: Tue, 2 Jan 2024 12:00:00 +0000\n",
                "Subject: [PATCH] conflicting change\n",
                "\n",
                "---\n",
                "diff --git a/f.txt b/f.txt\n",
                "--- a/f.txt\n",
                "+++ b/f.txt\n",
                "@@ -1,3 +1,3 @@\n",
                " line1\n",
                "-line2\n",
                "+line2-conflict\n",
                " line3\n",
            ),
        )
        .unwrap();

        let head_before = head_oid(&opts);
        assert_eq!(
            run(&opts, "am", &v(&["--quiet", bad_patch.to_str().unwrap()])).unwrap(),
            128
        );
        assert!(root.join(".git/rebase-apply/applying").is_file());
        assert_eq!(
            run(&opts, "am", &v(&["--show-current-patch=diff"])).unwrap(),
            0
        );
        assert_eq!(run(&opts, "am", &v(&["--abort"])).unwrap(), 0);
        assert_eq!(head_oid(&opts), head_before);
        assert!(!root.join(".git/rebase-apply").exists());

        assert_eq!(
            run(
                &opts,
                "am",
                &v(&["--quiet", "--no-signoff", bad_patch.to_str().unwrap()])
            )
            .unwrap(),
            128
        );
        fs::write(root.join("f.txt"), "line1\nline2-resolved\nline3\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["f.txt"])).unwrap(),
            0
        );
        assert_eq!(
            run(&opts, "am", &v(&["--no-quiet", "--signoff", "--continue"])).unwrap(),
            0
        );
        assert!(!root.join(".git/rebase-apply").exists());
        let c2 = head_commit(&opts);
        assert_eq!(c2.subject(), "conflicting change");
        assert!(c2.message().contains("Signed-off-by: Test User <test@example.com>"));

        // 3. `--skip` and `--quit` on failing patch.
        assert_eq!(
            run(&opts, "am", &v(&["--quiet", bad_patch.to_str().unwrap()])).unwrap(),
            128
        );
        assert_eq!(run(&opts, "am", &v(&["--skip"])).unwrap(), 0);
        assert!(!root.join(".git/rebase-apply").exists());

        assert_eq!(
            run(&opts, "am", &v(&["--quiet", bad_patch.to_str().unwrap()])).unwrap(),
            128
        );
        assert_eq!(run(&opts, "am", &v(&["--quit"])).unwrap(), 0);
        assert!(!root.join(".git/rebase-apply").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn pull_rebase_after_fetch_helper() {
        let root = make_test_repo("pull-rebase");
        let opts = opts_for(&root);

        let base = commit_file(&opts, &root, "a.txt", "base\n", "base");
        // Simulate fetched remote commit on top of `base`.
        checkout(&opts, &["-b", "fetched", &base.to_hex()]);
        let upstream_oid = commit_file(&opts, &root, "remote.txt", "from remote\n", "remote work");

        // Local branch has its own commit and a dirty file.
        checkout(&opts, &["main"]);
        commit_file(&opts, &root, "local.txt", "from local\n", "local work");
        fs::write(root.join("a.txt"), "dirty\n").unwrap();

        let mut repo = Repo::open(&opts).unwrap();
        let pull_opts = PullRebaseOpts {
            rebase_merges: false,
            interactive: false,
            autostash: Some(true),
            onto: None,
            quiet: true,
            verbose: false,
            ..PullRebaseOpts::default()
        };
        assert_eq!(
            rebase_after_fetch(&mut repo, &upstream_oid, &pull_opts).unwrap(),
            0
        );
        assert_eq!(fs::read_to_string(root.join("a.txt")).unwrap(), "dirty\n");
        assert_eq!(
            fs::read_to_string(root.join("remote.txt")).unwrap(),
            "from remote\n"
        );
        assert_eq!(
            fs::read_to_string(root.join("local.txt")).unwrap(),
            "from local\n"
        );
        let tip = head_commit(&opts);
        assert_eq!(tip.subject(), "local work");
        assert_eq!(tip.parents()[0], upstream_oid);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rebase_empty_modes_drop_keep_ask() {
        let root = make_test_repo("rebase-empty");
        let opts = opts_for(&root);

        let base = commit_file(&opts, &root, "a.txt", "base\n", "base");
        checkout(&opts, &["-b", "dup"]);
        let dup_tip = commit_file(&opts, &root, "a.txt", "same-change\n", "dup change");

        checkout(&opts, &["main"]);
        // Change both `a.txt` and `b.txt` in one commit so patch-id differs from `dup`,
        // causing `dup`'s commit to become empty during the merge itself.
        fs::write(root.join("a.txt"), "same-change\n").unwrap();
        fs::write(root.join("b.txt"), "extra\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["a.txt", "b.txt"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-m", "main combined change"])).unwrap(),
            0
        );
        let main_tip = head_oid(&opts);

        // `--empty=drop`: redundant commit is dropped cleanly.
        checkout(&opts, &["-b", "drop-b", &dup_tip.to_hex()]);
        assert_eq!(
            run(&opts, "rebase", &v(&["--empty=drop", "main"])).unwrap(),
            0
        );
        assert_eq!(head_oid(&opts), main_tip);

        // `--empty=keep`: redundant commit is preserved as an empty commit on top of main.
        checkout(&opts, &["-b", "keep-b", &dup_tip.to_hex()]);
        assert_eq!(
            run(&opts, "rebase", &v(&["--empty=keep", "main"])).unwrap(),
            0
        );
        let kept = head_commit(&opts);
        assert_eq!(kept.subject(), "dup change");
        assert_eq!(kept.parents()[0], main_tip);

        // `--empty=ask`: stops when a commit becomes empty; `--skip` completes cleanly.
        let _ = base;
        checkout(&opts, &["-b", "ask-b", &dup_tip.to_hex()]);
        assert_eq!(
            run(&opts, "rebase", &v(&["--empty=ask", "main"])).unwrap(),
            1
        );
        assert!(root.join(".git/rebase-merge").is_dir());
        assert_eq!(run(&opts, "rebase", &v(&["--skip"])).unwrap(), 0);
        assert_eq!(head_oid(&opts), main_tip);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn am_threeway_fallback_merge() {
        let root = make_test_repo("am-3way");
        let opts = opts_for(&root);

        commit_file(&opts, &root, "f.txt", "line1\nline2\nline3\nline4\n", "base");
        // Capture the base blob OID for the `index <old>..<new>` header so `-3` can reconstruct the base.
        let repo = Repo::open(&opts).unwrap();
        let base_blob_oid = repo
            .odb()
            .write(ObjectKind::Blob, b"line1\nline2\nline3\nline4\n")
            .unwrap();
        let new_blob_oid = repo
            .odb()
            .write(ObjectKind::Blob, b"line1\nline2\nline3\nline4-patched\n")
            .unwrap();
        drop(repo);

        // Modify line1 on HEAD so context lines around line1..line4 no longer match the patch directly,
        // forcing `-3` 3-way blob merge using the base blob OID from `index <old>..<new>`.
        commit_file(
            &opts,
            &root,
            "f.txt",
            "LINE1-HEAD\nline2\nline3\nline4\n",
            "head modifies top",
        );

        let patch_path = root.join("3way.eml");
        let patch_text = format!(
            concat!(
                "From: Three Way <3way@example.com>\n",
                "Date: Wed, 3 Jan 2024 12:00:00 +0000\n",
                "Subject: [PATCH] touch line4\n",
                "\n",
                "---\n",
                "diff --git a/f.txt b/f.txt\n",
                "index {}..{} 100644\n",
                "--- a/f.txt\n",
                "+++ b/f.txt\n",
                "@@ -1,4 +1,4 @@\n",
                " line1\n",
                " line2\n",
                " line3\n",
                "-line4\n",
                "+line4-patched\n",
            ),
            base_blob_oid.to_hex(),
            new_blob_oid.to_hex()
        );
        fs::write(&patch_path, patch_text).unwrap();

        assert_eq!(
            run(&opts, "am", &v(&["-3", patch_path.to_str().unwrap()])).unwrap(),
            0
        );
        assert_eq!(
            fs::read_to_string(root.join("f.txt")).unwrap(),
            "LINE1-HEAD\nline2\nline3\nline4-patched\n"
        );
        assert_eq!(head_commit(&opts).subject(), "touch line4");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rebase_will_write_commits_respects_ff_linear_noop_and_diverged() {
        let root = make_test_repo("rebase-ident-check");
        let opts = opts_for(&root);

        let base = commit_file(&opts, &root, "a.txt", "base\n", "base");
        let main_tip = commit_file(&opts, &root, "b.txt", "main\n", "main");
        checkout(&opts, &["-b", "side-without", &base.to_hex()]);
        checkout(&opts, &["-b", "side-with", &base.to_hex()]);
        let side_tip = commit_file(&opts, &root, "c.txt", "side\n", "side");

        let ctx = RebaseRunContext {
            autostash: false,
            quiet: true,
            verbose: false,
            show_stat: false,
            committer_date_is_author_date: false,
            reset_author_date: false,
            exec_cmds: Vec::new(),
            empty_mode: RebaseEmptyMode::Drop,
            reapply_cherry_picks: false,
            drop_orig_empty: false,
            ask_empty: false,
            explicit_interactive: false,
            explicit_force_rebase: false,
            onto_name: String::new(),
            strategy: None,
            strategy_options: Vec::new(),
            range_base: None,
            autosquash: false,
            explicit_no_autosquash: false,
            rerere_autoupdate: None,
            reschedule_failed_exec: false,
        };
        let repo = Repo::open(&opts).unwrap();

        // Fast-forward (`side-without` -> `main`): does not write commits.
        let ff_opts = RebaseOptions {
            upstream: Some(main_tip),
            onto: Some(main_tip),
            ..RebaseOptions::default()
        };
        assert!(!rebase_will_write_commits(&repo, Some(base), &ff_opts, &ctx));

        // Linear up-to-date / noop (`side-with` onto `base`): does not write commits.
        let noop_opts = RebaseOptions {
            interactive: true,
            upstream: Some(base),
            onto: Some(base),
            ..RebaseOptions::default()
        };
        assert!(!rebase_will_write_commits(
            &repo,
            Some(side_tip),
            &noop_opts,
            &ctx
        ));

        // Diverged (`side-with` onto `main`): will write commits (non-interactive & interactive).
        assert!(rebase_will_write_commits(
            &repo,
            Some(side_tip),
            &ff_opts,
            &ctx
        ));
        let diverged_interactive = RebaseOptions {
            interactive: true,
            ..ff_opts
        };
        assert!(rebase_will_write_commits(
            &repo,
            Some(side_tip),
            &diverged_interactive,
            &ctx
        ));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rebase_cli_merge_rename_limit_and_strategy_options() {
        let root = make_test_repo("rebase-rename-limit");
        let opts = opts_for(&root);

        let nums_base = "2\n3\n4\n5\n6\n7\n8\n9\n10\n";
        let vals_base = "12\n13\n14\n15\n16\n17\n18\n19\n20\n";
        fs::write(root.join("numbers"), nums_base).unwrap();
        fs::write(root.join("values"), vals_base).unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["numbers", "values"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-m", "orig"])).unwrap(),
            0
        );

        let base_oid = Repo::open(&opts)
            .unwrap()
            .refs()
            .read_head()
            .unwrap()
            .id()
            .unwrap();

        // `upstream` modifies `numbers` only.
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["-b", "upstream"])).unwrap(),
            0
        );
        fs::write(root.join("numbers"), "1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["numbers"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-m", "upstream tweak"])).unwrap(),
            0
        );

        // `topic` modifies & renames both `numbers -> sequence` and `values -> progression`.
        assert_eq!(
            crate::cmd::worktree::run(
                &opts,
                "checkout",
                &v(&["-b", "topic", &base_oid.to_hex()])
            )
            .unwrap(),
            0
        );
        fs::remove_file(root.join("numbers")).unwrap();
        fs::remove_file(root.join("values")).unwrap();
        fs::write(
            root.join("sequence"),
            "2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12\n",
        )
        .unwrap();
        fs::write(
            root.join("progression"),
            "12\n13\n14\n15\n16\n17\n18\n19\n20\n21\n22\n",
        )
        .unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["-A"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-m", "topic renames"])).unwrap(),
            0
        );

        // With `merge.renameLimit=1`, inexact renames are skipped -> modify/delete conflict
        // on `numbers` with 2 unmerged index entries (stages 1 & 2).
        let mut limited_opts = opts.clone();
        limited_opts
            .config_overrides
            .push(("merge.renameLimit".to_string(), Some("1".to_string())));
        assert_eq!(run(&limited_opts, "rebase", &v(&["upstream"])).unwrap(), 1);
        let idx = Index::read(&root.join(".git/index")).unwrap();
        let unmerged_count = idx.entries().iter().filter(|e| e.stage() != 0).count();
        assert_eq!(
            unmerged_count, 2,
            "expected 2 unmerged entries for modify/delete on `numbers`"
        );
        assert!(root.join(".git/rebase-merge/stopped-sha").is_file());

        // `--abort` restores `topic` cleanly.
        assert_eq!(run(&opts, "rebase", &v(&["--abort"])).unwrap(), 0);
        assert!(!root.join(".git/rebase-merge").exists());

        // With `-Xno-renames`, rebase also hits the modify/delete conflict, and `--skip` completes.
        assert_eq!(
            run(&opts, "rebase", &v(&["-Xno-renames", "upstream"])).unwrap(),
            1
        );
        assert_eq!(run(&opts, "rebase", &v(&["--skip"])).unwrap(), 0);
        assert!(!root.join(".git/rebase-merge").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rebase_directory_renames_relocates_across_multiple_picks() {
        let root = make_test_repo("rebase-dir-rename-12f");
        let opts = opts_for(&root);

        // Commit O: dir/subdir/{a,b,c,d,e,Makefile}, dir/subdir/tweaked/{f,g,h,Makefile}.
        fs::create_dir_all(root.join("dir/subdir/tweaked")).unwrap();
        for name in ["a", "b", "c", "d"] {
            fs::write(root.join(format!("dir/subdir/{}", name)), format!("{}\n", name)).unwrap();
        }
        let seq_str = |lo: usize, hi: usize| -> String {
            (lo..=hi).map(|n| format!("{}\n", n)).collect()
        };
        fs::write(root.join("dir/subdir/e"), seq_str(1, 10)).unwrap();
        fs::write(root.join("dir/subdir/Makefile"), seq_str(10, 20)).unwrap();
        for name in ["f", "g", "h"] {
            fs::write(
                root.join(format!("dir/subdir/tweaked/{}", name)),
                format!("{}\n", name),
            )
            .unwrap();
        }
        fs::write(root.join("dir/subdir/tweaked/Makefile"), seq_str(20, 30)).unwrap();
        assert_eq!(crate::cmd::worktree::run(&opts, "add", &v(&["-A"])).unwrap(), 0);
        assert_eq!(crate::cmd::worktree::run(&opts, "commit", &v(&["-m", "O"])).unwrap(), 0);
        let o_oid = Repo::open(&opts).unwrap().refs().read_head().unwrap().id().unwrap();

        // Branch A: remove f & g, move e into newsubdir, rename dir -> folder, modify e & Makefiles.
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["-b", "A"])).unwrap(),
            0
        );
        fs::remove_file(root.join("dir/subdir/tweaked/f")).unwrap();
        fs::remove_file(root.join("dir/subdir/tweaked/g")).unwrap();
        fs::write(root.join("dir/subdir/e"), seq_str(2, 10)).unwrap();
        fs::write(root.join("dir/subdir/Makefile"), seq_str(11, 20)).unwrap();
        fs::write(root.join("dir/subdir/tweaked/Makefile"), seq_str(21, 30)).unwrap();
        fs::create_dir_all(root.join("dir/subdir/newsubdir")).unwrap();
        fs::rename(
            root.join("dir/subdir/e"),
            root.join("dir/subdir/newsubdir/e"),
        )
        .unwrap();
        fs::rename(root.join("dir"), root.join("folder")).unwrap();
        assert_eq!(crate::cmd::worktree::run(&opts, "add", &v(&["-A"])).unwrap(), 0);
        assert_eq!(crate::cmd::worktree::run(&opts, "commit", &v(&["-m", "A"])).unwrap(), 0);

        // Branch Bmod (from O): B1 adds newfile.c & newsubdir/newfile.py and modifies e & Makefiles;
        // B2 adds newfile.rs and modifies e further.
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["-b", "Bmod", &o_oid.to_hex()]))
                .unwrap(),
            0
        );
        fs::create_dir_all(root.join("dir/subdir/newsubdir")).unwrap();
        fs::write(root.join("dir/subdir/newfile.c"), "c code\n").unwrap();
        fs::write(root.join("dir/subdir/newsubdir/newfile.py"), "python code\n").unwrap();
        fs::write(root.join("dir/subdir/e"), seq_str(1, 11)).unwrap();
        fs::write(root.join("dir/subdir/Makefile"), seq_str(10, 21)).unwrap();
        fs::write(root.join("dir/subdir/tweaked/Makefile"), seq_str(20, 31)).unwrap();
        assert_eq!(crate::cmd::worktree::run(&opts, "add", &v(&["-A"])).unwrap(), 0);
        assert_eq!(crate::cmd::worktree::run(&opts, "commit", &v(&["-m", "B1"])).unwrap(), 0);

        fs::write(root.join("dir/subdir/newfile.rs"), "rust code\n").unwrap();
        fs::write(root.join("dir/subdir/e"), seq_str(1, 12)).unwrap();
        assert_eq!(crate::cmd::worktree::run(&opts, "add", &v(&["-A"])).unwrap(), 0);
        assert_eq!(crate::cmd::worktree::run(&opts, "commit", &v(&["-m", "B2"])).unwrap(), 0);

        let mut dir_opts = opts.clone();
        dir_opts
            .config_overrides
            .push(("merge.directoryRenames".to_string(), Some("true".to_string())));
        assert_eq!(run(&dir_opts, "rebase", &v(&["A", "Bmod"])).unwrap(), 0);

        assert!(!root.join("dir").exists());
        assert_eq!(
            fs::read_to_string(root.join("folder/subdir/newfile.c")).unwrap(),
            "c code\n"
        );
        assert_eq!(
            fs::read_to_string(root.join("folder/subdir/newsubdir/newfile.py")).unwrap(),
            "python code\n"
        );
        assert_eq!(
            fs::read_to_string(root.join("folder/subdir/newfile.rs")).unwrap(),
            "rust code\n"
        );
        assert_eq!(
            fs::read_to_string(root.join("folder/subdir/newsubdir/e")).unwrap(),
            seq_str(2, 12)
        );
        assert_eq!(
            fs::read_to_string(root.join("folder/subdir/Makefile")).unwrap(),
            seq_str(11, 21)
        );
        assert_eq!(
            fs::read_to_string(root.join("folder/subdir/tweaked/Makefile")).unwrap(),
            seq_str(21, 31)
        );

        let _ = fs::remove_dir_all(&root);
    }
}
