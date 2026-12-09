//! Sequencer subcommands (`cherry-pick`, `revert`, `rebase`, `am`) and the
//! `rebase_after_fetch` composition hook for `pull --rebase`.

use crate::cli_util::{
    abbrev_oid, current_unix_seconds, local_tz_offset_minutes, parse_git_date, peel_to_commit,
    resolve_rev, CliError, IdentResolver,
};
use crate::cmd::diff::{render_tree_diff, DiffCliOpts};
use crate::cmd::merge_ort::{
    apply_merge_to_worktree_cli, merge_trees_cli, parse_cli_merge_opts,
};
use crate::cmd::merge_rename::MergeRenameConfig;
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{
    checkout_tree, status, CheckoutTreeOptions, EntryFlags, Index, IndexEntry, IndexWriteOptions,
    StatData, StatusOptions, StatusState,
};
use rgit_merge_rebase::sequencer::state::{
    clear_operation_pseudorefs, format_conflict_merge_msg, read_merge_msg, read_oid_file,
    read_optional_string, remove_dir_if_exists, remove_file_if_exists, remove_pseudoref,
    strip_merge_msg_comments, write_auto_merge, write_file_atomic, write_merge_msg, write_oid_file,
    write_orig_head, write_pseudoref, AuthorScript, RebaseApplyState, RebaseMergeState,
    SequencerState,
};
use rgit_merge_rebase::{
    apply_merge_to_worktree, cherry_pick, cherry_pick_abort, cherry_pick_continue,
    cherry_pick_quit, cherry_pick_skip, compute_commit_patch_id, format_todo, merge_blobs,
    merge_trees, rebase_abort, rebase_continue_with_callbacks, rebase_edit_todo, rebase_quit,
    rebase_skip_with_callbacks, rebase_stop_reason, rebase_with_callbacks, reset, revert,
    revert_abort, revert_continue, revert_quit, revert_skip, stash_apply, stash_drop,
    stash_push_with_options, stash_store, BlobMergeOptions, CherryPickOptions, ConflictStyle,
    MergeOptions, MergeStatus, RebaseCallbacks, RebaseOptions, RebaseResult, RebaseStopReason,
    ResetKind, ResetOptions, RevertOptions, SequencerResult, SequencerStatus, StashPushOptions,
    TodoItem,
};
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Signature, Timestamp, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, Head, IgnoreStack, RefName};
use rgit_revwalk_diff::{
    apply_patch_with_index, diff_trees, fork_point, format_shortstat, format_unified, is_ancestor,
    merge_base_all, parse_patch, timestamp_to_civil, ApplyOptions, DiffOptions, IndexUpdate,
    IndexView, Order, RevWalk, ThreeWayHook,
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
use std::thread;
use std::time::Duration;

/// Empty tree canonical SHA-1 (`tree 0\0`).
const EMPTY_TREE_HEX: &str = "4b825dc642cb6eb9a060e54bf8d69288fbee4904";

/// Options passed from `cmd::transport`'s `pull --rebase` into [`rebase_after_fetch`].
#[derive(Clone, Debug, Default)]
pub struct PullRebaseOpts {
    /// Preserve/recreate merge topology (`--rebase=merges`).
    pub rebase_merges: bool,
    /// Interactive rebase (`--rebase=interactive`).
    pub interactive: bool,
    /// Automatically stash/unstash dirty worktree (`--autostash`).
    pub autostash: bool,
    /// Optional explicit `--onto` target.
    pub onto: Option<ObjectId>,
    /// Quiet output (`-q`).
    pub quiet: bool,
    /// Verbose output (`-v`).
    pub verbose: bool,
    /// Optional explicit merge strategy (`-s`).
    pub strategy: Option<String>,
    /// Optional merge strategy options (`-X`).
    pub strategy_options: Vec<String>,
}

/// Rebases the current branch onto `upstream` after a fetch (called by `git pull --rebase`).
pub fn rebase_after_fetch(
    repo: &mut Repo,
    upstream: &ObjectId,
    opts: &PullRebaseOpts,
) -> Result<i32, CliError> {
    let config_autostash = config_bool(repo.config(), "rebase.autostash", false);
    let autostash = opts.autostash || config_autostash;
    let config_autosquash = config_bool(repo.config(), "rebase.autosquash", false);
    let config_update_refs = config_bool(repo.config(), "rebase.updaterefs", false);
    let config_stat = config_bool(repo.config(), "rebase.stat", false);

    let rebase_opts = RebaseOptions {
        interactive: opts.interactive,
        autosquash: opts.interactive && config_autosquash,
        onto: opts.onto,
        upstream: Some(*upstream),
        root: false,
        rebase_merges: opts.rebase_merges,
        force: false,
        fork_point: false,
        whitespace: None,
        signoff: false,
        keep_empty: false,
        update_refs: config_update_refs,
    };

    let cli_ctx = RebaseRunContext {
        autostash,
        quiet: opts.quiet,
        verbose: opts.verbose,
        show_stat: !opts.quiet && (opts.verbose || config_stat),
        committer_date_is_author_date: false,
        reset_author_date: false,
        exec_cmds: Vec::new(),
        empty_mode: RebaseEmptyMode::Default,
        reapply_cherry_picks: false,
        drop_orig_empty: false,
        ask_empty: false,
        explicit_interactive: opts.interactive,
        strategy: opts.strategy.clone(),
        strategy_options: opts.strategy_options.clone(),
    };

    execute_rebase_start(repo, &rebase_opts, &cli_ctx)
}

/// Dispatches `cherry-pick`, `revert`, `rebase`, and `am`.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "cherry-pick" => cmd_cherry_pick_or_revert(opts, args, false),
        "revert" => cmd_cherry_pick_or_revert(opts, args, true),
        "rebase" => cmd_rebase(opts, args),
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

fn config_bool(config: &Config, key: &str, default: bool) -> bool {
    config
        .get_bool(key)
        .and_then(|r| r.ok())
        .unwrap_or(default)
}

fn empty_tree_id() -> ObjectId {
    ObjectId::from_hex(EMPTY_TREE_HEX).expect("valid empty tree sha")
}

fn load_commit_obj(odb: &Odb, oid: &ObjectId) -> Result<Commit, CliError> {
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

fn is_rebase_in_progress(git_dir: &Path) -> bool {
    RebaseMergeState::exists(git_dir) || RebaseApplyState::dir(git_dir).join("rebasing").is_file()
}

fn resolve_editor_value(config: &Config, sequence: bool) -> Option<String> {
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
fn apply_pure_rust_editor(editor_cmd: Option<&str>, content: &str) -> Result<String, CliError> {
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

fn append_signoff_line(message: &str, ident: &Signature) -> String {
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

fn map_sequencer_error(err: rgit_merge_rebase::Error, action: &str) -> CliError {
    map_sequencer_error_with_dir(err, action, None)
}

fn map_sequencer_error_with_dir(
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

fn format_seq_usage(cmd_name: &str, detail: &str) -> CliError {
    CliError::usage(format!(
        "error: {}\nusage: git {} [<options>] <commit-ish>...\n   or: git {} <subcommand>",
        detail, cmd_name, cmd_name
    ))
}

fn record_sequencer_stopped_marker(git_dir: &Path, res: &SequencerResult) {
    let marker = git_dir.join("sequencer").join("rgit-stopped-oid");
    if !SequencerState::exists(git_dir) {
        return;
    }
    match res.status {
        SequencerStatus::Conflicts | SequencerStatus::Empty => {
            if let Some(oid) = res.stopped_commit {
                let _ = write_oid_file(&marker, &oid);
            }
        }
        _ => {
            let _ = remove_file_if_exists(&marker);
        }
    }
}

fn persist_sequencer_edit_opt(git_dir: &Path, edit: Option<bool>) {
    let Some(val) = edit else { return };
    let opts_path = git_dir.join("sequencer").join("opts");
    if !opts_path.is_file() {
        return;
    }
    if let Ok(mut content) = fs::read_to_string(&opts_path) {
        if !content.contains("\tedit =") && !content.contains("edit =") {
            if !content.ends_with('\n') {
                content.push('\n');
            }
            content.push_str(&format!("\tedit = {}\n", if val { "true" } else { "false" }));
            let _ = write_file_atomic(&opts_path, content.as_bytes());
        }
    }
}

fn persist_sequencer_state_on_fatal(
    repo: &Repo,
    commits: &[ObjectId],
    is_revert: bool,
    mainline: Option<usize>,
    no_commit: bool,
    signoff: bool,
    record_origin: bool,
    allow_empty: bool,
    allow_empty_message: bool,
    keep_redundant_commits: bool,
    strategy: Option<&str>,
    strategy_options: &[String],
    edit: Option<bool>,
) {
    let gd = repo.paths().git_dir();
    if SequencerState::exists(gd) {
        persist_sequencer_edit_opt(gd, edit);
        return;
    }
    if commits.len() <= 1 {
        return;
    }
    let Ok(head) = repo.refs().read_head() else {
        return;
    };
    let Some(head_oid) = head.id() else {
        return;
    };
    let seq_dir = gd.join("sequencer");
    if fs::create_dir_all(&seq_dir).is_err() {
        return;
    }
    let _ = write_file_atomic(&seq_dir.join("head"), format!("{}\n", head_oid.to_hex()).as_bytes());
    let verb = if is_revert { "revert" } else { "pick" };
    let mut todo = String::new();
    for oid in commits {
        let subj = load_commit_obj(repo.odb(), oid)
            .map(|c| c.subject())
            .unwrap_or_default();
        todo.push_str(&format!("{} {} {}\n", verb, oid.to_hex(), subj));
    }
    let _ = write_file_atomic(&seq_dir.join("todo"), todo.as_bytes());

    let mut opts_text = String::from("[options]\n");
    if no_commit {
        opts_text.push_str("\tno-commit = true\n");
    }
    if let Some(e) = edit {
        opts_text.push_str(&format!("\tedit = {}\n", if e { "true" } else { "false" }));
    }
    if signoff {
        opts_text.push_str("\tsignoff = true\n");
    }
    if record_origin {
        opts_text.push_str("\trecord-origin = true\n");
    }
    if allow_empty {
        opts_text.push_str("\tallow-empty = true\n");
    }
    if allow_empty_message {
        opts_text.push_str("\tallow-empty-message = true\n");
    }
    if keep_redundant_commits {
        opts_text.push_str("\tkeep-redundant-commits = true\n");
    }
    if let Some(m) = mainline {
        opts_text.push_str(&format!("\tmainline = {}\n", m));
    }
    if let Some(s) = strategy {
        opts_text.push_str(&format!("\tstrategy = {}\n", s));
    }
    for so in strategy_options {
        opts_text.push_str(&format!("\tstrategy-option = {}\n", so));
    }
    let _ = write_file_atomic(&seq_dir.join("opts"), opts_text.as_bytes());
}

// ===========================================================================
// `cherry-pick` and `revert`
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SeqControl {
    Continue,
    Abort,
    Skip,
    Quit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EmptyPolicy {
    Stop,
    Keep,
    Drop,
}

fn cmd_cherry_pick_or_revert(
    opts: &GlobalOpts,
    args: &[String],
    is_revert: bool,
) -> Result<i32, CliError> {
    let cmd_name = if is_revert { "revert" } else { "cherry-pick" };

    let mut control: Option<SeqControl> = None;
    let mut no_commit = false;
    let mut record_origin = false;
    let mut edit: Option<bool> = None;
    let mut signoff = false;
    let mut mainline: Option<usize> = None;
    let mut fast_forward = false;
    let mut allow_empty = false;
    let mut allow_empty_message = false;
    let mut keep_redundant_commits = false;
    let mut empty_policy: Option<EmptyPolicy> = None;
    let mut strategy: Option<String> = None;
    let mut strategy_options: Vec<String> = Vec::new();
    let mut reference = false;
    let mut reference_explicit = false;
    let mut _rerere_autoupdate: Option<bool> = None;
    let mut _cleanup: Option<String> = None;
    let mut read_stdin = false;
    let mut explicit_reverse = false;
    let mut max_count: Option<usize> = None;
    let mut author_filter: Option<String> = None;
    let mut raw_revs: Vec<String> = Vec::new();
    let mut saw_double_dash = false;

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if saw_double_dash {
            raw_revs.push(a.clone());
            i += 1;
            continue;
        }
        if a == "--" {
            saw_double_dash = true;
            i += 1;
            continue;
        }
        let set_control = |slot: &mut Option<SeqControl>, next: SeqControl| -> Result<(), CliError> {
            if slot.is_some() {
                return Err(CliError::usage(format!(
                    "fatal: options cannot be combined in git {}",
                    cmd_name
                )));
            }
            *slot = Some(next);
            Ok(())
        };

        match a.as_str() {
            "--continue" => {
                set_control(&mut control, SeqControl::Continue)?;
                i += 1;
            }
            "--abort" => {
                set_control(&mut control, SeqControl::Abort)?;
                i += 1;
            }
            "--skip" => {
                set_control(&mut control, SeqControl::Skip)?;
                i += 1;
            }
            "--quit" => {
                set_control(&mut control, SeqControl::Quit)?;
                i += 1;
            }
            "-n" | "--no-commit" => {
                no_commit = true;
                i += 1;
            }
            "-x" if !is_revert => {
                record_origin = true;
                i += 1;
            }
            "-e" | "--edit" => {
                edit = Some(true);
                i += 1;
            }
            "--no-edit" => {
                edit = Some(false);
                i += 1;
            }
            "-s" | "--signoff" => {
                signoff = true;
                i += 1;
            }
            "--no-signoff" => {
                signoff = false;
                i += 1;
            }
            "-m" | "--mainline" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `mainline' requires a value"))?;
                mainline = Some(parse_mainline(val)?);
                i += 2;
            }
            "--ff" if !is_revert => {
                fast_forward = true;
                i += 1;
            }
            "--allow-empty" => {
                allow_empty = true;
                i += 1;
            }
            "--allow-empty-message" => {
                allow_empty_message = true;
                i += 1;
            }
            "--keep-redundant-commits" => {
                keep_redundant_commits = true;
                i += 1;
            }
            "--empty" if !is_revert => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `empty' requires a value"))?;
                empty_policy = Some(parse_empty_policy(val)?);
                i += 2;
            }
            "--strategy" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `strategy' requires a value"))?;
                strategy = Some(val.clone());
                i += 2;
            }
            "-X" | "--strategy-option" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `strategy-option' requires a value"))?;
                strategy_options.push(val.clone());
                i += 2;
            }
            "--reference" if is_revert => {
                reference = true;
                reference_explicit = true;
                i += 1;
            }
            "--no-reference" if is_revert => {
                reference = false;
                reference_explicit = true;
                i += 1;
            }
            "--rerere-autoupdate" => {
                _rerere_autoupdate = Some(true);
                i += 1;
            }
            "--no-rerere-autoupdate" => {
                _rerere_autoupdate = Some(false);
                i += 1;
            }
            "--cleanup" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `cleanup' requires a value"))?;
                _cleanup = Some(val.clone());
                i += 2;
            }
            "-S" | "--gpg-sign" | "--no-gpg-sign" => {
                i += 1;
            }
            "--stdin" => {
                read_stdin = true;
                i += 1;
            }
            "--reverse" => {
                explicit_reverse = true;
                i += 1;
            }
            "--not" => {
                raw_revs.push(a.clone());
                i += 1;
            }
            "--author" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| format_seq_usage(cmd_name, "option `author' requires a value"))?;
                author_filter = Some(val.clone());
                i += 2;
            }
            other if other.starts_with("--author=") => {
                author_filter = Some(other["--author=".len()..].to_string());
                i += 1;
            }
            "--max-count" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| format_seq_usage(cmd_name, "option `max-count' requires a value"))?;
                let n = val
                    .parse::<usize>()
                    .map_err(|_| format_seq_usage(cmd_name, &format!("invalid max-count '{}'", val)))?;
                max_count = Some(n);
                i += 2;
            }
            other if other.starts_with("--max-count=") => {
                let val = &other["--max-count=".len()..];
                let n = val
                    .parse::<usize>()
                    .map_err(|_| format_seq_usage(cmd_name, &format!("invalid max-count '{}'", val)))?;
                max_count = Some(n);
                i += 1;
            }
            other
                if other.starts_with('-')
                    && other.len() > 1
                    && other[1..].bytes().all(|b| b.is_ascii_digit()) =>
            {
                let n = other[1..].parse::<usize>().map_err(|_| {
                    format_seq_usage(cmd_name, &format!("invalid count '{}'", other))
                })?;
                max_count = Some(n);
                i += 1;
            }
            other if other.starts_with("--mainline=") => {
                mainline = Some(parse_mainline(&other["--mainline=".len()..])?);
                i += 1;
            }
            other if other.starts_with("-m") && other.len() > 2 => {
                mainline = Some(parse_mainline(&other[2..])?);
                i += 1;
            }
            other if !is_revert && other.starts_with("--empty=") => {
                empty_policy = Some(parse_empty_policy(&other["--empty=".len()..])?);
                i += 1;
            }
            other if other.starts_with("--strategy=") => {
                strategy = Some(other["--strategy=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--strategy-option=") => {
                strategy_options.push(other["--strategy-option=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("-X") && other.len() > 2 => {
                strategy_options.push(other[2..].to_string());
                i += 1;
            }
            other if other.starts_with("--cleanup=") => {
                _cleanup = Some(other["--cleanup=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--gpg-sign=") || other.starts_with("-S") => {
                i += 1;
            }
            other if other.starts_with('-') && other.len() > 1 && !other.starts_with("--") => {
                // Support bundled short flags like `-nx`, `-ns`, `-xs`, `-en`, `-m1`, etc.
                let chars: Vec<char> = other[1..].chars().collect();
                let mut ci = 0;
                while ci < chars.len() {
                    match chars[ci] {
                        'n' => no_commit = true,
                        'e' => edit = Some(true),
                        's' => signoff = true,
                        'x' if !is_revert => record_origin = true,
                        'm' => {
                            let rest: String = chars[ci + 1..].iter().collect();
                            if rest.is_empty() {
                                let val = args.get(i + 1).ok_or_else(|| {
                                    CliError::usage("option `mainline' requires a value")
                                })?;
                                mainline = Some(parse_mainline(val)?);
                                i += 1;
                            } else {
                                mainline = Some(parse_mainline(&rest)?);
                            }
                            break;
                        }
                        'X' => {
                            let rest: String = chars[ci + 1..].iter().collect();
                            if rest.is_empty() {
                                let val = args.get(i + 1).ok_or_else(|| {
                                    CliError::usage("option `strategy-option' requires a value")
                                })?;
                                strategy_options.push(val.clone());
                                i += 1;
                            } else {
                                strategy_options.push(rest);
                            }
                            break;
                        }
                        'S' => break,
                        unknown => {
                            return Err(format_seq_usage(
                                cmd_name,
                                &format!("unknown switch `{}`", unknown),
                            ));
                        }
                    }
                    ci += 1;
                }
                i += 1;
            }
            other if other.starts_with("--") => {
                return Err(format_seq_usage(
                    cmd_name,
                    &format!("unknown option `{}`", other),
                ));
            }
            _ => {
                raw_revs.push(a.clone());
                i += 1;
            }
        }
    }

    let repo = Repo::open(opts)?;
    let gd = repo.paths().git_dir().to_path_buf();

    // Validate option combinations matching Git 2.39.5.
    if let Some(ctrl) = control {
        if !raw_revs.is_empty() || read_stdin {
            return Err(CliError::usage(format!(
                "fatal: cannot combine control option with commits in git {}",
                cmd_name
            )));
        }
        if no_commit
            || record_origin
            || signoff
            || mainline.is_some()
            || fast_forward
            || allow_empty
            || allow_empty_message
            || keep_redundant_commits
            || empty_policy.is_some()
            || strategy.is_some()
            || !strategy_options.is_empty()
        {
            return Err(CliError::usage(format!(
                "fatal: control option is incompatible with other options in git {}",
                cmd_name
            )));
        }

        // Reject `--abort` on an unborn branch (Git 2.39.5 `t3510`).
        if ctrl == SeqControl::Abort && matches!(repo.refs().read_head()?, Head::Unborn { .. }) {
            return Err(CliError::new(
                128,
                format!(
                    "error: cannot abort from a branch yet to be born\nfatal: {} failed",
                    cmd_name
                ),
            ));
        }

        // Validate sequencer todo action matches the command on `--continue` (`t3510.47`).
        if ctrl == SeqControl::Continue {
            let todo_path = gd.join("sequencer").join("todo");
            if todo_path.is_file() {
                if let Ok(todo_text) = fs::read_to_string(&todo_path) {
                    let expected_verb = if is_revert { "revert" } else { "pick" };
                    let wrong_verb = if is_revert { "pick" } else { "revert" };
                    for line in todo_text.lines() {
                        let t = line.trim();
                        if t.is_empty() || t.starts_with('#') {
                            continue;
                        }
                        if t.starts_with(wrong_verb)
                            && t.as_bytes().get(wrong_verb.len()) == Some(&b' ')
                        {
                            return Err(CliError::fatal(format!(
                                "invalid instruction in sequencer todo: expected '{}' not '{}'",
                                expected_verb, wrong_verb
                            )));
                        }
                    }
                }
            }

            // If a stopped step had its pseudorefs cleared by `git reset` without advancing
            // HEAD (`t3510.39`), pop that already-discarded head item from `.git/sequencer/todo`
            // so `--continue` advances cleanly to the next commit instead of re-picking it.
            let stopped_marker = gd.join("sequencer").join("rgit-stopped-oid");
            if !gd.join("CHERRY_PICK_HEAD").is_file()
                && !gd.join("REVERT_HEAD").is_file()
                && !gd.join("MERGE_MSG").is_file()
                && stopped_marker.is_file()
            {
                if let Ok(Some(stopped_oid)) = read_oid_file(&stopped_marker) {
                    let cur_head = repo.refs().read_head()?.id();
                    let safety = SequencerState::read_abort_safety(&gd).ok().flatten();
                    if cur_head == safety {
                        if let Ok(mut items) = SequencerState::read_todo(&gd) {
                            if let Some(pos) = items.iter().position(|it| it.command.is_actionable())
                            {
                                if items[pos].matches_commit(&stopped_oid) {
                                    items.remove(pos);
                                    let _ = SequencerState::write_todo(&gd, &items);
                                }
                            }
                        }
                    }
                }
                let _ = remove_file_if_exists(&stopped_marker);
            }
        } else {
            let _ = remove_file_if_exists(&gd.join("sequencer").join("rgit-stopped-oid"));
        }

        let mut index = repo.index()?;
        let res = match (is_revert, ctrl) {
            (false, SeqControl::Continue) => {
                cherry_pick_continue(repo.paths(), repo.odb(), repo.refs(), &mut index)
            }
            (false, SeqControl::Abort) => {
                cherry_pick_abort(repo.paths(), repo.odb(), repo.refs(), &mut index)
            }
            (false, SeqControl::Skip) => {
                cherry_pick_skip(repo.paths(), repo.odb(), repo.refs(), &mut index)
            }
            (false, SeqControl::Quit) => cherry_pick_quit(repo.paths()),
            (true, SeqControl::Continue) => {
                revert_continue(repo.paths(), repo.odb(), repo.refs(), &mut index)
            }
            (true, SeqControl::Abort) => {
                revert_abort(repo.paths(), repo.odb(), repo.refs(), &mut index)
            }
            (true, SeqControl::Skip) => {
                revert_skip(repo.paths(), repo.odb(), repo.refs(), &mut index)
            }
            (true, SeqControl::Quit) => revert_quit(repo.paths()),
        }
        .map_err(|e| map_sequencer_error_with_dir(e, cmd_name, Some(&gd)))?;

        record_sequencer_stopped_marker(&gd, &res);
        return finish_sequencer_result(&repo, &res, cmd_name, no_commit, strategy.as_deref());
    }

    // Check `--ff` incompatibilities (matches Git 2.39.5 `t3506`).
    if fast_forward {
        if no_commit {
            return Err(CliError::fatal(
                "cherry-pick --ff cannot be used with --no-commit",
            ));
        }
        if record_origin {
            return Err(CliError::fatal(
                "cherry-pick --ff cannot be used with -x",
            ));
        }
        if edit == Some(true) {
            return Err(CliError::fatal(
                "cherry-pick --ff cannot be used with --edit",
            ));
        }
        if signoff {
            return Err(CliError::fatal(
                "cherry-pick --ff cannot be used with --signoff",
            ));
        }
    }

    if let Some(pol) = empty_policy {
        match pol {
            EmptyPolicy::Stop => {}
            EmptyPolicy::Keep => {
                allow_empty = true;
                keep_redundant_commits = true;
            }
            EmptyPolicy::Drop => {}
        }
    }

    if read_stdin {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf)?;
        for line in buf.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                raw_revs.push(trimmed.to_string());
            }
        }
    }

    if raw_revs.is_empty() {
        return Err(CliError::usage(format!(
            "usage: git {} [<options>] <commit-ish>...",
            cmd_name
        )));
    }

    let commits = resolve_sequencer_commits(
        &repo,
        &raw_revs,
        is_revert,
        explicit_reverse,
        max_count,
        author_filter.as_deref(),
    )?;
    if commits.is_empty() {
        return Err(CliError::fatal("empty commit set passed"));
    }

    if is_revert && !reference_explicit {
        reference = config_bool(repo.config(), "revert.reference", false);
    }

    let mut index = repo.index()?;

    // Pre-check: never stomp an existing sequencer session when launching a new sequence
    // or when the index has unmerged files (`t3510.14`, `t3510.31`).
    if SequencerState::exists(&gd) {
        if commits.len() > 1 {
            return Err(map_sequencer_error_with_dir(
                rgit_merge_rebase::Error::InProgress(cmd_name.to_string()),
                cmd_name,
                Some(&gd),
            ));
        }
        if index.has_conflicts() {
            return Err(CliError::new(
                128,
                format!(
                    "error: {} is not possible because you have unmerged files.\n\
                     hint: Fix them up in the work tree, and then use 'git add/rm <file>'\n\
                     hint: as appropriate to mark resolution and make a commit.",
                    if is_revert { "Reverting" } else { "Cherry-picking" }
                ),
            ));
        }
    }

    // Handle `--empty=drop` on cherry-pick by dropping any commit that results in `Empty`.
    if !is_revert && empty_policy == Some(EmptyPolicy::Drop) {
        let cp_opts = CherryPickOptions {
            mainline,
            no_commit,
            signoff,
            record_origin,
            allow_empty: false,
            allow_empty_message,
            keep_redundant_commits: false,
            fast_forward,
            strategy: strategy.clone(),
            strategy_options: strategy_options.clone(),
        };
        let mut res = run_sequencer_with_clean_symlink_retry(&repo, &mut index, |idx| {
            cherry_pick(
                repo.paths(),
                repo.odb(),
                repo.refs(),
                idx,
                &commits,
                &cp_opts,
            )
        })
        .map_err(|e| map_sequencer_error_with_dir(e, cmd_name, Some(&gd)))?;

        while res.status == SequencerStatus::Empty {
            if SequencerState::exists(&gd) {
                res = cherry_pick_skip(repo.paths(), repo.odb(), repo.refs(), &mut index)
                    .map_err(|e| map_sequencer_error_with_dir(e, cmd_name, Some(&gd)))?;
            } else {
                clear_operation_pseudorefs(&gd)
                    .map_err(|e| map_sequencer_error_with_dir(e, cmd_name, Some(&gd)))?;
                res.status = SequencerStatus::Completed;
                res.stopped_commit = None;
                res.messages.clear();
                break;
            }
        }
        persist_sequencer_edit_opt(&gd, edit);
        return finish_sequencer_result(&repo, &res, cmd_name, no_commit, strategy.as_deref());
    }

    if is_revert {
        let rv_opts = RevertOptions {
            mainline,
            no_commit,
            signoff,
            allow_empty,
            keep_redundant_commits,
            strategy: strategy.clone(),
            strategy_options: strategy_options.clone(),
        };
        let res = match run_sequencer_with_clean_symlink_retry(&repo, &mut index, |idx| {
            revert(
                repo.paths(),
                repo.odb(),
                repo.refs(),
                idx,
                &commits,
                &rv_opts,
            )
        }) {
            Ok(r) => r,
            Err(e) => {
                persist_sequencer_state_on_fatal(
                    &repo,
                    &commits,
                    true,
                    mainline,
                    no_commit,
                    signoff,
                    false,
                    allow_empty,
                    allow_empty_message,
                    keep_redundant_commits,
                    strategy.as_deref(),
                    &strategy_options,
                    edit,
                );
                return Err(map_sequencer_error_with_dir(e, cmd_name, Some(&gd)));
            }
        };
        persist_sequencer_edit_opt(&gd, edit);
        record_sequencer_stopped_marker(&gd, &res);

        // Apply `--reference` formatting if requested and commit(s) were created or MERGE_MSG written.
        if reference {
            apply_revert_reference_formatting(&repo, &commits, &res, no_commit, mainline, signoff)?;
        }

        // Handle `-e` / `--edit` pure-Rust editor check (fails if editor is `false`).
        if edit == Some(true) && res.status == SequencerStatus::Completed && !no_commit {
            let ed = resolve_editor_value(repo.config(), false);
            apply_pure_rust_editor(ed.as_deref(), "")?;
        }

        return finish_sequencer_result(&repo, &res, cmd_name, no_commit, strategy.as_deref());
    }

    let cp_opts = CherryPickOptions {
        mainline,
        no_commit,
        signoff,
        record_origin,
        allow_empty,
        allow_empty_message,
        keep_redundant_commits,
        fast_forward,
        strategy: strategy.clone(),
        strategy_options: strategy_options.clone(),
    };
    let res = match run_sequencer_with_clean_symlink_retry(&repo, &mut index, |idx| {
        cherry_pick(
            repo.paths(),
            repo.odb(),
            repo.refs(),
            idx,
            &commits,
            &cp_opts,
        )
    }) {
        Ok(r) => r,
        Err(e) => {
            persist_sequencer_state_on_fatal(
                &repo,
                &commits,
                false,
                mainline,
                no_commit,
                signoff,
                record_origin,
                allow_empty,
                allow_empty_message,
                keep_redundant_commits,
                strategy.as_deref(),
                &strategy_options,
                edit,
            );
            return Err(map_sequencer_error_with_dir(e, cmd_name, Some(&gd)));
        }
    };
    persist_sequencer_edit_opt(&gd, edit);
    record_sequencer_stopped_marker(&gd, &res);

    if edit == Some(true) && res.status == SequencerStatus::Completed && !no_commit {
        let ed = resolve_editor_value(repo.config(), false);
        apply_pure_rust_editor(ed.as_deref(), "")?;
    }

    finish_sequencer_result(&repo, &res, cmd_name, no_commit, strategy.as_deref())
}

/// Runs a sequencer operation (`cherry_pick` / `revert`) and recovers from false untracked
/// working-tree obstruction errors caused when a clean tracked symlink (e.g. `foo -> .`) is
/// replaced by a real directory (`foo/bar`) in the picked commit (`t6430` #25).
///
/// Only unlinks symlinks that are stage-0 tracked symlinks whose on-disk target matches the
/// indexed blob byte-for-byte, and always restores them if the retry fails or if the symlink
/// remains tracked at stage 0 in the resulting index.
fn run_sequencer_with_clean_symlink_retry<F>(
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

fn parse_mainline(val: &str) -> Result<usize, CliError> {
    let n = val.parse::<usize>().map_err(|_| {
        CliError::usage(format!(
            "option `mainline' expects a number greater than zero, got '{}'",
            val
        ))
    })?;
    if n == 0 {
        return Err(CliError::usage(
            "option `mainline' expects a number greater than zero",
        ));
    }
    Ok(n)
}

fn parse_empty_policy(val: &str) -> Result<EmptyPolicy, CliError> {
    match val {
        "stop" => Ok(EmptyPolicy::Stop),
        "keep" => Ok(EmptyPolicy::Keep),
        "drop" => Ok(EmptyPolicy::Drop),
        other => Err(CliError::usage(format!(
            "invalid value for --empty: '{}'",
            other
        ))),
    }
}

fn expand_dash_rev(spec: &str) -> &str {
    if spec == "-" {
        "@{-1}"
    } else {
        spec
    }
}

/// Resolves single commits and revision ranges (`A..B`, `A...B`, `^A B`, `A^!`, `--not`)
/// for `cherry-pick` (chronological / oldest-first on ranges) and `revert` (reverse-chronological
/// / newest-first on ranges). Plain lists of individual commits preserve exact CLI order.
fn resolve_sequencer_commits(
    repo: &Repo,
    specs: &[String],
    is_revert: bool,
    explicit_reverse: bool,
    max_count: Option<usize>,
    author_filter: Option<&str>,
) -> Result<Vec<ObjectId>, CliError> {
    let mut is_range = explicit_reverse || max_count.is_some() || author_filter.is_some();
    for s in specs {
        if s == "--not"
            || s.starts_with('^')
            || find_range_dots(s).is_some()
            || s.ends_with("^!")
            || s.ends_with("^@")
            || has_caret_minus_suffix(s)
        {
            is_range = true;
            break;
        }
    }

    if !is_range {
        let mut out = Vec::with_capacity(specs.len());
        for s in specs {
            let oid = resolve_rev(repo, expand_dash_rev(s))?;
            let cid = peel_to_commit(repo.odb(), &oid)?;
            out.push(cid);
        }
        return Ok(out);
    }

    let mut walk = RevWalk::new(repo.odb());
    walk.set_order(Order::Topo);
    let mut negated = false;

    for s in specs {
        if s == "--not" {
            negated = !negated;
            continue;
        }
        if let Some(rest) = s.strip_prefix('^') {
            let oid = resolve_rev(repo, expand_dash_rev(rest))?;
            let cid = peel_to_commit(repo.odb(), &oid)?;
            if negated {
                walk.push(cid);
            } else {
                walk.hide(cid);
            }
            continue;
        }
        if let Some((lhs, rhs, sym)) = find_range_dots(s) {
            let l_spec = if lhs.is_empty() { "HEAD" } else { expand_dash_rev(lhs) };
            let r_spec = if rhs.is_empty() { "HEAD" } else { expand_dash_rev(rhs) };
            let l_cid = peel_to_commit(repo.odb(), &resolve_rev(repo, l_spec)?)?;
            let r_cid = peel_to_commit(repo.odb(), &resolve_rev(repo, r_spec)?)?;
            if sym {
                let bases = merge_base_all(repo.odb(), &l_cid, &r_cid)?;
                walk.push(l_cid);
                walk.push(r_cid);
                for b in bases {
                    walk.hide(b);
                }
            } else if negated {
                walk.push(l_cid);
                walk.hide(r_cid);
            } else {
                walk.push(r_cid);
                walk.hide(l_cid);
            }
            continue;
        }
        if let Some(base) = s.strip_suffix("^!") {
            let cid = peel_to_commit(repo.odb(), &resolve_rev(repo, expand_dash_rev(base))?)?;
            let commit = load_commit_obj(repo.odb(), &cid)?;
            if negated {
                walk.hide(cid);
            } else {
                walk.push(cid);
                for &p in commit.parents() {
                    walk.hide(p);
                }
            }
            continue;
        }
        if let Some(base) = s.strip_suffix("^@") {
            let cid = peel_to_commit(repo.odb(), &resolve_rev(repo, expand_dash_rev(base))?)?;
            let commit = load_commit_obj(repo.odb(), &cid)?;
            for &p in commit.parents() {
                if negated {
                    walk.hide(p);
                } else {
                    walk.push(p);
                }
            }
            continue;
        }
        if let Some((base, parent_idx)) = parse_caret_minus(s) {
            let cid = peel_to_commit(repo.odb(), &resolve_rev(repo, expand_dash_rev(base))?)?;
            let commit = load_commit_obj(repo.odb(), &cid)?;
            if negated {
                walk.hide(cid);
            } else {
                walk.push(cid);
                if let Some(&p) = commit.parents().get(parent_idx.saturating_sub(1)) {
                    walk.hide(p);
                }
            }
            continue;
        }

        let cid = peel_to_commit(repo.odb(), &resolve_rev(repo, expand_dash_rev(s))?)?;
        if negated {
            walk.hide(cid);
        } else {
            walk.push(cid);
        }
    }

    let mut commits = walk.collect_all()?;
    if let Some(pat) = author_filter {
        commits.retain(|cid| {
            load_commit_obj(repo.odb(), cid).ok().is_some_and(|c| {
                let auth = format!("{} <{}>", c.author().name(), c.author().email());
                auth.contains(pat)
            })
        });
    }
    if let Some(n) = max_count {
        commits.truncate(n);
    }
    // `RevWalk` yields newest-first.
    // - `cherry-pick` walks ranges oldest-first (reversed), unless `--reverse` flips it.
    // - `revert` walks ranges newest-first, unless `--reverse` flips it.
    let should_reverse = if is_revert {
        explicit_reverse
    } else {
        !explicit_reverse
    };
    if should_reverse {
        commits.reverse();
    }
    Ok(commits)
}

fn find_range_dots(expr: &str) -> Option<(&str, &str, bool)> {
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

fn has_caret_minus_suffix(s: &str) -> bool {
    parse_caret_minus(s).is_some()
}

fn parse_caret_minus(s: &str) -> Option<(&str, usize)> {
    let idx = s.rfind("^-")?;
    let tail = &s[idx + 2..];
    if tail.is_empty() {
        return Some((&s[..idx], 1));
    }
    if tail.bytes().all(|b| b.is_ascii_digit()) {
        let n = tail.parse::<usize>().ok()?;
        if n > 0 {
            return Some((&s[..idx], n));
        }
    }
    None
}

fn apply_revert_reference_formatting(
    repo: &Repo,
    commits: &[ObjectId],
    res: &SequencerResult,
    no_commit: bool,
    mainline: Option<usize>,
    signoff: bool,
) -> Result<(), CliError> {
    let format_ref_msg = |oid: &ObjectId| -> Result<String, CliError> {
        let c = load_commit_obj(repo.odb(), oid)?;
        let abbrev = abbrev_oid(repo.odb(), repo.config(), oid, None);
        let ts = c.author().when();
        let civil = timestamp_to_civil(&ts);
        let date_str = format!("{:04}-{:02}-{:02}", civil.year, civil.month, civil.day);
        let subj = c.subject();
        let mut msg = format!(
            "Revert \"{}\"\n\nThis reverts commit {} ({}, {}).\n",
            subj, abbrev, subj, date_str
        );
        if let Some(m) = mainline {
            if let Some(mp) = c.parents().get(m - 1) {
                let mp_c = load_commit_obj(repo.odb(), mp)?;
                let mp_abbrev = abbrev_oid(repo.odb(), repo.config(), mp, None);
                let mp_ts = mp_c.author().when();
                let mp_civil = timestamp_to_civil(&mp_ts);
                let mp_date = format!(
                    "{:04}-{:02}-{:02}",
                    mp_civil.year, mp_civil.month, mp_civil.day
                );
                msg = format!(
                    "Revert \"{}\"\n\nThis reverts commit {} ({}, {}), reversing\nchanges made to {} ({}, {}).\n",
                    subj, abbrev, subj, date_str, mp_abbrev, mp_c.subject(), mp_date
                );
            }
        }
        if signoff {
            let ident = IdentResolver::new(repo.config()).resolve_committer(None)?;
            msg = append_signoff_line(&msg, &ident);
        }
        Ok(msg)
    };

    if no_commit {
        if let Some(last) = commits.last() {
            let msg = format_ref_msg(last)?;
            write_merge_msg(repo.paths().git_dir(), &msg)
                .map_err(|e| CliError::fatal(e.to_string()))?;
        }
        return Ok(());
    }

    // Rewrite created revert commits with reference messages if we committed them cleanly.
    if res.status == SequencerStatus::Completed && res.commits.len() == commits.len() && !res.commits.is_empty() {
        let mut parent_oid = {
            let first_c = load_commit_obj(repo.odb(), &res.commits[0])?;
            first_c.parents().first().copied()
        };
        let mut new_head = None;
        for (orig_reverted, created_oid) in commits.iter().zip(res.commits.iter()) {
            let old_c = load_commit_obj(repo.odb(), created_oid)?;
            let new_msg = format_ref_msg(orig_reverted)?;
            let parents = parent_oid.into_iter().collect();
            let rewritten = Commit::new(
                *old_c.tree(),
                parents,
                old_c.author().clone(),
                old_c.committer().clone(),
                old_c.extra_headers().to_vec(),
                new_msg,
            );
            let new_oid = repo.odb().write(ObjectKind::Commit, &rewritten.serialize())?;
            parent_oid = Some(new_oid);
            new_head = Some(new_oid);
        }
        if let Some(nh) = new_head {
            let head_ref = RefName::from_raw("HEAD");
            let subj = load_commit_obj(repo.odb(), &nh)?.subject();
            repo.refs()
                .update(&head_ref, &nh, res.head.as_ref(), Some(&format!("revert: {}", subj)))?;
        }
    }
    Ok(())
}

fn format_commit_summary_date(ts: &Timestamp) -> String {
    const WEEKDAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let c = timestamp_to_civil(ts);
    let wd = WEEKDAYS[usize::from(c.weekday).min(6)];
    let mo = MONTHS[usize::from(c.month.saturating_sub(1)).min(11)];
    let tz = ts.tz_minutes();
    let sign = if tz < 0 { '-' } else { '+' };
    let abs = tz.unsigned_abs();
    format!(
        "{} {} {} {:02}:{:02}:{:02} {} {}{:02}{:02}",
        wd,
        mo,
        c.day,
        c.hour,
        c.minute,
        c.second,
        c.year,
        sign,
        abs / 60,
        abs % 60
    )
}

fn finish_sequencer_result(
    repo: &Repo,
    res: &SequencerResult,
    cmd_name: &str,
    no_commit: bool,
    strategy: Option<&str>,
) -> Result<i32, CliError> {
    match res.status {
        SequencerStatus::Completed => {
            for msg in &res.messages {
                println!("{}", msg);
            }
            if !no_commit {
                let branch_label = match repo.refs().read_head()? {
                    Head::Attached { refname, .. } => refname
                        .strip_prefix("refs/heads/")
                        .unwrap_or(&refname)
                        .to_string(),
                    Head::Detached { .. } => "detached HEAD".to_string(),
                    Head::Unborn { refname } => refname
                        .strip_prefix("refs/heads/")
                        .unwrap_or(&refname)
                        .to_string(),
                };
                for cid in &res.commits {
                    if let Ok(c) = load_commit_obj(repo.odb(), cid) {
                        if strategy == Some("resolve") {
                            println!("Trying simple merge.");
                        }
                        let short = abbrev_oid(repo.odb(), repo.config(), cid, None);
                        println!("[{} {}] {}", branch_label, short, c.subject());
                        if c.author().name() != c.committer().name()
                            || c.author().email() != c.committer().email()
                        {
                            println!(
                                " Author: {} <{}>",
                                c.author().name(),
                                c.author().email()
                            );
                        }
                        if c.author().when() != c.committer().when() {
                            println!(
                                " Date: {}",
                                format_commit_summary_date(c.author().when())
                            );
                        }
                        let parent_tree = c
                            .parents()
                            .first()
                            .and_then(|p| load_commit_obj(repo.odb(), p).ok())
                            .map(|p| *p.tree());
                        if let Ok(diff_files) = diff_trees(
                            repo.odb(),
                            parent_tree.as_ref(),
                            Some(c.tree()),
                            &DiffOptions::default(),
                        ) {
                            let shortstat = format_shortstat(&diff_files);
                            if !shortstat.is_empty() {
                                print!("{}", shortstat);
                            }
                        }
                    }
                }
            }
            Ok(0)
        }
        SequencerStatus::Aborted | SequencerStatus::Quit => {
            for msg in &res.messages {
                eprintln!("{}", msg);
            }
            Ok(0)
        }
        SequencerStatus::Conflicts => {
            for msg in &res.messages {
                if msg.starts_with("error:") || msg.starts_with("fatal:") || msg.starts_with("hint:") {
                    eprintln!("{}", msg);
                } else {
                    println!("{}", msg);
                }
            }
            eprintln!("hint: After resolving the conflicts, mark them with");
            eprintln!("hint: \"git add/rm <pathspec>\", then run");
            eprintln!("hint: \"git {} --continue\".", cmd_name);
            eprintln!(
                "hint: You can instead skip this commit with \"git {} --skip\".",
                cmd_name
            );
            eprintln!(
                "hint: To abort and get back to the state before \"git {}\",",
                cmd_name
            );
            eprintln!("hint: run \"git {} --abort\".", cmd_name);
            Ok(1)
        }
        SequencerStatus::Empty => {
            for msg in &res.messages {
                eprintln!("{}", msg);
            }
            Ok(1)
        }
    }
}

// ===========================================================================
// `rebase`
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RebaseControl {
    Continue,
    Abort,
    Skip,
    Quit,
    EditTodo,
    ShowCurrentPatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RebaseEmptyMode {
    Default,
    Drop,
    Keep,
    Ask,
}

#[derive(Clone, Debug)]
struct RebaseRunContext {
    autostash: bool,
    quiet: bool,
    verbose: bool,
    show_stat: bool,
    committer_date_is_author_date: bool,
    reset_author_date: bool,
    exec_cmds: Vec<String>,
    empty_mode: RebaseEmptyMode,
    reapply_cherry_picks: bool,
    drop_orig_empty: bool,
    ask_empty: bool,
    explicit_interactive: bool,
    strategy: Option<String>,
    strategy_options: Vec<String>,
}

fn cmd_rebase(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut control: Option<RebaseControl> = None;
    let mut onto_arg: Option<String> = None;
    let mut interactive = false;
    let mut autosquash: Option<bool> = None;
    let mut autostash: Option<bool> = None;
    let mut root = false;
    let mut fork_point_opt: Option<bool> = None;
    let mut keep_base = false;
    let mut empty_mode = RebaseEmptyMode::Default;
    let mut keep_empty: Option<bool> = None;
    let mut allow_empty_message = false;
    let mut reapply_cherry_picks: Option<bool> = None;
    let mut use_merge = false;
    let mut use_apply = false;
    let mut strategy: Option<String> = None;
    let mut strategy_options: Vec<String> = Vec::new();
    let mut signoff = false;
    let mut committer_date_is_author_date = false;
    let mut reset_author_date = false;
    let mut rebase_merges = false;
    let mut update_refs: Option<bool> = None;
    let mut whitespace: Option<String> = None;
    let mut context_lines: Option<usize> = None;
    let mut force_rebase = false;
    let mut quiet = false;
    let mut verbose = false;
    let mut show_stat: Option<bool> = None;
    let mut exec_cmds: Vec<String> = Vec::new();
    let mut _reschedule_failed_exec: Option<bool> = None;
    let mut _rerere_autoupdate: Option<bool> = None;
    let mut _ignore_whitespace = false;
    let mut positionals: Vec<String> = Vec::new();
    let mut saw_double_dash = false;

    let set_ctrl = |slot: &mut Option<RebaseControl>, next: RebaseControl| -> Result<(), CliError> {
        if slot.is_some() {
            return Err(CliError::usage(
                "fatal: cannot combine rebase control options",
            ));
        }
        *slot = Some(next);
        Ok(())
    };

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if saw_double_dash {
            positionals.push(a.clone());
            i += 1;
            continue;
        }
        if a == "--" {
            saw_double_dash = true;
            i += 1;
            continue;
        }
        match a.as_str() {
            "--continue" => {
                set_ctrl(&mut control, RebaseControl::Continue)?;
                i += 1;
            }
            "--abort" => {
                set_ctrl(&mut control, RebaseControl::Abort)?;
                i += 1;
            }
            "--skip" => {
                set_ctrl(&mut control, RebaseControl::Skip)?;
                i += 1;
            }
            "--quit" => {
                set_ctrl(&mut control, RebaseControl::Quit)?;
                i += 1;
            }
            "--edit-todo" => {
                set_ctrl(&mut control, RebaseControl::EditTodo)?;
                i += 1;
            }
            "--show-current-patch" => {
                set_ctrl(&mut control, RebaseControl::ShowCurrentPatch)?;
                i += 1;
            }
            "--onto" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `onto' requires a value"))?;
                onto_arg = Some(val.clone());
                i += 2;
            }
            "-i" | "--interactive" => {
                interactive = true;
                i += 1;
            }
            "--autosquash" => {
                autosquash = Some(true);
                i += 1;
            }
            "--no-autosquash" => {
                autosquash = Some(false);
                i += 1;
            }
            "--autostash" => {
                autostash = Some(true);
                i += 1;
            }
            "--no-autostash" => {
                autostash = Some(false);
                i += 1;
            }
            "--root" => {
                root = true;
                i += 1;
            }
            "--fork-point" => {
                fork_point_opt = Some(true);
                i += 1;
            }
            "--no-fork-point" => {
                fork_point_opt = Some(false);
                i += 1;
            }
            "--keep-base" => {
                keep_base = true;
                i += 1;
            }
            "--empty" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `empty' requires a value"))?;
                empty_mode = parse_rebase_empty(val)?;
                i += 2;
            }
            "-k" | "--keep-empty" => {
                keep_empty = Some(true);
                i += 1;
            }
            "--no-keep-empty" => {
                keep_empty = Some(false);
                i += 1;
            }
            "--allow-empty-message" => {
                allow_empty_message = true;
                i += 1;
            }
            "--reapply-cherry-picks" => {
                reapply_cherry_picks = Some(true);
                i += 1;
            }
            "--no-reapply-cherry-picks" => {
                reapply_cherry_picks = Some(false);
                i += 1;
            }
            "-m" | "--merge" => {
                use_merge = true;
                i += 1;
            }
            "--apply" => {
                use_apply = true;
                i += 1;
            }
            "-s" | "--strategy" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `strategy' requires a value"))?;
                strategy = Some(val.clone());
                use_merge = true;
                i += 2;
            }
            "-X" | "--strategy-option" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `strategy-option' requires a value"))?;
                strategy_options.push(val.clone());
                use_merge = true;
                i += 2;
            }
            "--signoff" => {
                signoff = true;
                i += 1;
            }
            "--no-signoff" => {
                signoff = false;
                i += 1;
            }
            "--committer-date-is-author-date" => {
                committer_date_is_author_date = true;
                i += 1;
            }
            "--ignore-date" | "--reset-author-date" => {
                reset_author_date = true;
                i += 1;
            }
            "-r" | "--rebase-merges" => {
                rebase_merges = true;
                i += 1;
            }
            "--no-rebase-merges" => {
                rebase_merges = false;
                i += 1;
            }
            "--update-refs" => {
                update_refs = Some(true);
                i += 1;
            }
            "--no-update-refs" => {
                update_refs = Some(false);
                i += 1;
            }
            "--whitespace" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `whitespace' requires a value"))?;
                whitespace = Some(val.clone());
                i += 2;
            }
            "-C" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `C' requires a value"))?;
                context_lines = Some(
                    val.parse::<usize>()
                        .map_err(|_| CliError::usage(format!("invalid -C value '{}'", val)))?,
                );
                i += 2;
            }
            "-f" | "--force-rebase" | "--no-ff" => {
                force_rebase = true;
                i += 1;
            }
            "-q" | "--quiet" => {
                quiet = true;
                verbose = false;
                show_stat = Some(false);
                i += 1;
            }
            "-v" | "--verbose" => {
                verbose = true;
                quiet = false;
                show_stat = Some(true);
                i += 1;
            }
            "--stat" => {
                show_stat = Some(true);
                i += 1;
            }
            "-n" | "--no-stat" => {
                show_stat = Some(false);
                i += 1;
            }
            "-x" | "--exec" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `exec' requires a value"))?;
                exec_cmds.push(val.clone());
                i += 2;
            }
            "--reschedule-failed-exec" => {
                _reschedule_failed_exec = Some(true);
                i += 1;
            }
            "--no-reschedule-failed-exec" => {
                _reschedule_failed_exec = Some(false);
                i += 1;
            }
            "--rerere-autoupdate" => {
                _rerere_autoupdate = Some(true);
                i += 1;
            }
            "--no-rerere-autoupdate" => {
                _rerere_autoupdate = Some(false);
                i += 1;
            }
            "--ignore-whitespace" => {
                _ignore_whitespace = true;
                i += 1;
            }
            "-S" | "--gpg-sign" | "--no-gpg-sign" | "--verify" | "--no-verify" => {
                i += 1;
            }
            other if other.starts_with("--onto=") => {
                onto_arg = Some(other["--onto=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--empty=") => {
                empty_mode = parse_rebase_empty(&other["--empty=".len()..])?;
                i += 1;
            }
            other if other.starts_with("--strategy=") => {
                strategy = Some(other["--strategy=".len()..].to_string());
                use_merge = true;
                i += 1;
            }
            other if other.starts_with("--strategy-option=") => {
                strategy_options.push(other["--strategy-option=".len()..].to_string());
                use_merge = true;
                i += 1;
            }
            other if other.starts_with("-X") && other.len() > 2 => {
                strategy_options.push(other[2..].to_string());
                use_merge = true;
                i += 1;
            }
            other if other.starts_with("--rebase-merges=") => {
                let mode = &other["--rebase-merges=".len()..];
                match mode {
                    "rebase-cousins" | "no-rebase-cousins" | "" => rebase_merges = true,
                    bad => {
                        return Err(CliError::fatal(format!(
                            "Unknown rebase-merges mode: {}",
                            bad
                        )));
                    }
                }
                i += 1;
            }
            other if other.starts_with("--whitespace=") => {
                whitespace = Some(other["--whitespace=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("-C") && other.len() > 2 => {
                let val = &other[2..];
                context_lines = Some(
                    val.parse::<usize>()
                        .map_err(|_| CliError::usage(format!("invalid -C value '{}'", val)))?,
                );
                i += 1;
            }
            other if other.starts_with("--exec=") => {
                exec_cmds.push(other["--exec=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("-x") && other.len() > 2 => {
                exec_cmds.push(other[2..].to_string());
                i += 1;
            }
            other if other.starts_with("--gpg-sign=") || other.starts_with("-S") => {
                i += 1;
            }
            other if other.starts_with('-') && other.len() > 1 && !other.starts_with("--") => {
                let chars: Vec<char> = other[1..].chars().collect();
                let mut ci = 0;
                while ci < chars.len() {
                    match chars[ci] {
                        'i' => interactive = true,
                        'm' => use_merge = true,
                        'r' => rebase_merges = true,
                        'f' => force_rebase = true,
                        'q' => {
                            quiet = true;
                            verbose = false;
                            show_stat = Some(false);
                        }
                        'v' => {
                            verbose = true;
                            quiet = false;
                            show_stat = Some(true);
                        }
                        'n' => show_stat = Some(false),
                        'k' => keep_empty = Some(true),
                        's' => {
                            let rest: String = chars[ci + 1..].iter().collect();
                            if rest.is_empty() {
                                let val = args.get(i + 1).ok_or_else(|| {
                                    CliError::usage("option `strategy' requires a value")
                                })?;
                                strategy = Some(val.clone());
                                i += 1;
                            } else {
                                strategy = Some(rest);
                            }
                            use_merge = true;
                            break;
                        }
                        'X' => {
                            let rest: String = chars[ci + 1..].iter().collect();
                            if rest.is_empty() {
                                let val = args.get(i + 1).ok_or_else(|| {
                                    CliError::usage("option `strategy-option' requires a value")
                                })?;
                                strategy_options.push(val.clone());
                                i += 1;
                            } else {
                                strategy_options.push(rest);
                            }
                            use_merge = true;
                            break;
                        }
                        'x' => {
                            let rest: String = chars[ci + 1..].iter().collect();
                            if rest.is_empty() {
                                let val = args.get(i + 1).ok_or_else(|| {
                                    CliError::usage("option `exec' requires a value")
                                })?;
                                exec_cmds.push(val.clone());
                                i += 1;
                            } else {
                                exec_cmds.push(rest);
                            }
                            break;
                        }
                        'C' => {
                            let rest: String = chars[ci + 1..].iter().collect();
                            let val_str = if rest.is_empty() {
                                let val = args.get(i + 1).ok_or_else(|| {
                                    CliError::usage("option `C' requires a value")
                                })?;
                                i += 1;
                                val.as_str()
                            } else {
                                rest.as_str()
                            };
                            context_lines = Some(val_str.parse::<usize>().map_err(|_| {
                                CliError::usage(format!("invalid -C value '{}'", val_str))
                            })?);
                            break;
                        }
                        'S' => break,
                        unknown => {
                            return Err(CliError::usage(format!("unknown switch `{}`", unknown)));
                        }
                    }
                    ci += 1;
                }
                i += 1;
            }
            other if other.starts_with("--") => {
                return Err(CliError::usage(format!("unknown option `{}`", other)));
            }
            _ => {
                positionals.push(a.clone());
                i += 1;
            }
        }
    }

    let mut repo = Repo::open(opts)?;
    let gd = repo.paths().git_dir().to_path_buf();

    // Handle rebase control sub-actions first.
    if let Some(ctrl) = control {
        let has_other_opts = onto_arg.is_some()
            || interactive
            || autosquash.is_some()
            || autostash.is_some()
            || root
            || fork_point_opt.is_some()
            || keep_base
            || empty_mode != RebaseEmptyMode::Default
            || keep_empty.is_some()
            || allow_empty_message
            || reapply_cherry_picks.is_some()
            || use_merge
            || use_apply
            || strategy.is_some()
            || !strategy_options.is_empty()
            || signoff
            || committer_date_is_author_date
            || reset_author_date
            || rebase_merges
            || update_refs.is_some()
            || whitespace.is_some()
            || context_lines.is_some()
            || force_rebase
            || quiet
            || verbose
            || show_stat.is_some()
            || _reschedule_failed_exec.is_some()
            || _rerere_autoupdate.is_some()
            || _ignore_whitespace
            || !exec_cmds.is_empty()
            || !positionals.is_empty();
        if has_other_opts {
            return Err(CliError::usage(
                "fatal: cannot combine rebase control option with other options or arguments",
            ));
        }

        if !is_rebase_in_progress(&gd) {
            return Err(CliError::fatal("No rebase in progress?"));
        }

        return handle_rebase_control(&mut repo, ctrl);
    }

    // Validate incompatible option combinations (Git 2.39.5 `t3422`, `t3431`).
    if keep_base && onto_arg.is_some() {
        return Err(CliError::fatal(
            "cannot combine '--keep-base' with '--onto'",
        ));
    }
    if keep_base && root {
        return Err(CliError::fatal(
            "cannot combine '--keep-base' with '--root'",
        ));
    }
    if fork_point_opt == Some(true) && root {
        return Err(CliError::fatal(
            "--fork-point and --root cannot be used together",
        ));
    }
    if use_apply && use_merge {
        return Err(CliError::fatal(
            "cannot combine '--apply' with '--merge'",
        ));
    }
    let has_apply_only_opt = use_apply || whitespace.is_some() || context_lines.is_some();
    if has_apply_only_opt {
        let bad = if use_merge {
            Some("--merge")
        } else if interactive {
            Some("--interactive")
        } else if !exec_cmds.is_empty() {
            Some("--exec")
        } else if rebase_merges {
            Some("--rebase-merges")
        } else if autosquash.is_some() {
            Some("--autosquash")
        } else if update_refs.is_some() {
            Some("--update-refs")
        } else if empty_mode != RebaseEmptyMode::Default {
            Some("--empty")
        } else if keep_empty.is_some() {
            Some("--keep-empty")
        } else if reapply_cherry_picks.is_some() {
            Some("--reapply-cherry-picks")
        } else if root {
            Some("--root")
        } else if strategy.is_some() {
            Some("--strategy")
        } else if !strategy_options.is_empty() {
            Some("--strategy-option")
        } else if allow_empty_message {
            Some("--allow-empty-message")
        } else {
            None
        };
        if let Some(opt_name) = bad {
            return Err(CliError::fatal(format!(
                "cannot combine apply options with merge options ({})",
                opt_name
            )));
        }
    }
    if autosquash == Some(true) && !interactive {
        return Err(CliError::fatal(
            "--autosquash requires the interactive mode",
        ));
    }

    if is_rebase_in_progress(&gd) {
        return Err(CliError::fatal(
            "It seems that there is already a rebase-merge directory, and\n\
             I wonder if you are in the middle of another rebase.  If that is the\n\
             case, please try\n\
             \tgit rebase (--continue | --abort | --skip)\n\
             If that is not the case, please\n\
             \trm -fr \".git/rebase-merge\"\n\
             and run me again.  I am stopping in case you still have something\n\
             valuable there.",
        ));
    }

    // Parse positional arguments:
    // - Without `--root`: `[<upstream> [<branch>]]`
    // - With `--root`: `[<branch>]`
    let (upstream_spec, branch_spec) = if root {
        match positionals.len() {
            0 => (None, None),
            1 => (None, Some(positionals[0].clone())),
            _ => {
                return Err(CliError::usage(
                    "usage: git rebase --root [--onto <newbase>] [<branch>]",
                ));
            }
        }
    } else {
        match positionals.len() {
            0 => (None, None),
            1 => (Some(positionals[0].clone()), None),
            2 => (Some(positionals[0].clone()), Some(positionals[1].clone())),
            _ => {
                return Err(CliError::usage(
                    "usage: git rebase [-i] [options] [--onto <newbase>] [<upstream> [<branch>]]",
                ));
            }
        }
    };

    // Resolve config defaults.
    let eff_autostash =
        autostash.unwrap_or_else(|| config_bool(repo.config(), "rebase.autostash", false));
    let eff_autosquash = autosquash.unwrap_or_else(|| {
        interactive && config_bool(repo.config(), "rebase.autosquash", false)
    });
    let eff_update_refs =
        update_refs.unwrap_or_else(|| config_bool(repo.config(), "rebase.updaterefs", false));
    let eff_show_stat = show_stat
        .unwrap_or_else(|| !quiet && config_bool(repo.config(), "rebase.stat", false));
    let eff_empty_mode = match empty_mode {
        RebaseEmptyMode::Default => {
            if interactive {
                RebaseEmptyMode::Ask
            } else {
                RebaseEmptyMode::Drop
            }
        }
        other => other,
    };
    let drop_orig_empty = keep_empty == Some(false);
    let ask_empty = eff_empty_mode == RebaseEmptyMode::Ask;
    let keep_became_empty = eff_empty_mode == RebaseEmptyMode::Keep;
    let eff_reapply = match reapply_cherry_picks {
        Some(v) => v,
        None => keep_base,
    };

    // Resolve `<upstream>` and `--onto` BEFORE switching to `<branch>` (so `HEAD` and `-`
    // evaluate against the pre-switch state, matching Git 2.39.5 `t3416` & `t3400`).
    let pre_upstream_oid = match upstream_spec {
        Some(ref spec) => Some(resolve_rebase_target(&repo, expand_dash_rev(spec))?),
        None => None,
    };
    let pre_onto_oid = match onto_arg {
        Some(ref spec) => Some(resolve_rebase_target(&repo, expand_dash_rev(spec))?),
        None => None,
    };

    // Default `--fork-point` matches Git 2.39.5 (`t3431`):
    // respects `rebase.forkpoint` (default true) when no explicit `<upstream>` and not `--root`/`--keep-base`
    // (even when `--onto` is supplied!).
    let config_fork_point = config_bool(repo.config(), "rebase.forkpoint", true);
    let eff_fork_point = match fork_point_opt {
        Some(v) => v,
        None => upstream_spec.is_none() && !root && !keep_base && config_fork_point,
    };

    // If `--fork-point` is active with an explicit upstream short refname, reject ambiguity (`t3431.20`).
    if eff_fork_point {
        if let Some(ref spec) = upstream_spec {
            check_ambiguous_fork_point_ref(&repo, expand_dash_rev(spec))?;
        }
    }

    // If `--autostash` is enabled and we need to switch to `<branch>`, stash BEFORE checkout!
    let mut pre_stash: Option<ObjectId> = None;
    if eff_autostash && branch_spec.is_some() {
        pre_stash = maybe_create_autostash(&repo, quiet)?;
    }

    // Switch to `<branch>` if specified.
    if let Some(ref br) = branch_spec {
        if let Err(e) = checkout_rebase_branch(&repo, expand_dash_rev(br)) {
            if let Some(st) = pre_stash {
                let _ = restore_autostash_oid(&repo, &st, quiet);
            }
            return Err(e);
        }
    }

    let head_info = repo.refs().read_head()?;
    let head_id = head_info
        .id()
        .ok_or_else(|| CliError::fatal("cannot rebase: unborn HEAD"))?;

    // Handle `--root` linear no-op fast path (Git 2.39.5 `t3421.59..61`):
    // when `--root` has no `--onto`, no `-f`/`--signoff`/`--exec`/date-overrides/`--no-keep-empty`
    // and HEAD's history is strictly linear to a single root commit, it is already up to date.
    if root
        && pre_onto_oid.is_none()
        && !force_rebase
        && !signoff
        && !committer_date_is_author_date
        && !reset_author_date
        && exec_cmds.is_empty()
        && !drop_orig_empty
        && !interactive
        && is_strictly_linear_to_root(repo.odb(), &head_id)?
    {
        if let Some(st) = pre_stash {
            restore_autostash_oid(&repo, &st, quiet)?;
        }
        if !quiet {
            let label = match head_info.refname() {
                Some(r) => r.strip_prefix("refs/heads/").unwrap_or(r).to_string(),
                None => "HEAD".to_string(),
            };
            println!("Current branch {} is up to date.", label);
        }
        return Ok(0);
    }

    // Compute final `(upstream_oid, onto_oid)` incorporating `--keep-base`, `--reapply-cherry-picks`,
    // and `--fork-point` reflog analysis.
    let mut final_upstream_oid = pre_upstream_oid;
    let mut final_onto_oid = pre_onto_oid;

    if keep_base {
        let up_oid = match final_upstream_oid {
            Some(id) => id,
            None => resolve_default_upstream_with_ref(&repo)?.0,
        };
        let bases = merge_base_all(repo.odb(), &up_oid, &head_id)?;
        if bases.len() != 1 {
            if let Some(st) = pre_stash {
                let _ = restore_autostash_oid(&repo, &st, quiet);
            }
            return Err(CliError::fatal(
                "need exactly one merge base with branch",
            ));
        }
        let mb = bases[0];
        final_onto_oid = Some(mb);
        if eff_fork_point {
            let up_ref = match &upstream_spec {
                Some(spec) => resolve_refname_for_fork_point(&repo, expand_dash_rev(spec)),
                None => resolve_default_upstream_with_ref(&repo).ok().map(|(_, r)| r),
            };
            let mut reflog_oids = vec![up_oid];
            if let Some(ref rname) = up_ref {
                if let Ok(entries) = repo.refs().reflog(rname) {
                    for ent in entries.iter().rev() {
                        if *ent.new_id() != ObjectId::null() && !reflog_oids.contains(ent.new_id()) {
                            reflog_oids.push(*ent.new_id());
                        }
                        if *ent.old() != ObjectId::null() && !reflog_oids.contains(ent.old()) {
                            reflog_oids.push(*ent.old());
                        }
                    }
                }
            }
            let fp = fork_point(repo.odb(), &reflog_oids, &head_id)?;
            final_upstream_oid = Some(fp.unwrap_or(if eff_reapply { mb } else { up_oid }));
        } else if eff_reapply {
            // Setting upstream == merge-base prevents skipping patch-id-equivalent commits.
            final_upstream_oid = Some(mb);
        } else {
            final_upstream_oid = Some(up_oid);
        }
    } else if eff_fork_point && !root {
        let (up_oid, up_ref) = match (&upstream_spec, final_upstream_oid) {
            (Some(spec), Some(oid)) => (oid, resolve_refname_for_fork_point(&repo, expand_dash_rev(spec))),
            _ => {
                let (oid, refname) = resolve_default_upstream_with_ref(&repo)?;
                (oid, Some(refname))
            }
        };
        let mut reflog_oids = Vec::new();
        reflog_oids.push(up_oid);
        if let Some(ref rname) = up_ref {
            if let Ok(entries) = repo.refs().reflog(rname) {
                for ent in entries.iter().rev() {
                    if *ent.new_id() != ObjectId::null() && !reflog_oids.contains(ent.new_id()) {
                        reflog_oids.push(*ent.new_id());
                    }
                    if *ent.old() != ObjectId::null() && !reflog_oids.contains(ent.old()) {
                        reflog_oids.push(*ent.old());
                    }
                }
            }
        }
        let fp = fork_point(repo.odb(), &reflog_oids, &head_id)?;
        let eff_onto = final_onto_oid.unwrap_or(up_oid);
        final_onto_oid = Some(eff_onto);
        final_upstream_oid = Some(fp.unwrap_or(up_oid));
    } else if !root && eff_reapply {
        let up = match final_upstream_oid {
            Some(id) => id,
            None => resolve_default_upstream_with_ref(&repo)?.0,
        };
        let eff_onto = final_onto_oid.unwrap_or(up);
        let bases = merge_base_all(repo.odb(), &up, &head_id)?;
        if bases.len() == 1 {
            final_onto_oid = Some(eff_onto);
            final_upstream_oid = Some(bases[0]);
        }
    }

    // Dispatch apply-backend (`--apply`, `--whitespace`, `-C`) to native `.git/rebase-apply/` engine.
    if has_apply_only_opt {
        let up = match final_upstream_oid {
            Some(id) => id,
            None => resolve_default_upstream_with_ref(&repo)?.0,
        };
        let onto = final_onto_oid.unwrap_or(up);
        let apply_cfg = RebaseApplyRunOpts {
            upstream: up,
            onto,
            force: force_rebase
                || signoff
                || whitespace.is_some()
                || committer_date_is_author_date
                || reset_author_date,
            signoff,
            quiet,
            verbose,
            show_stat: eff_show_stat,
            whitespace,
            committer_date_is_author_date,
            reset_author_date,
            autostash: eff_autostash && pre_stash.is_none(),
            reapply_cherry_picks: eff_reapply,
        };
        return execute_rebase_apply_start(&mut repo, &apply_cfg, pre_stash);
    }

    // Interactive linear no-op fast-forward when `upstream == onto` and HEAD is a strictly
    // linear descendant with no forcing/rewriting flags (`t3416.16`, `t3421.8`).
    if interactive
        && !root
        && !force_rebase
        && !signoff
        && !committer_date_is_author_date
        && !reset_author_date
        && exec_cmds.is_empty()
        && !drop_orig_empty
        && !rebase_merges
        && !eff_autosquash
    {
        if let (Some(u), Some(o)) = (final_upstream_oid, final_onto_oid) {
            if u == o && is_linear_descendant_of(repo.odb(), &o, &head_id)? {
                let seq_ed = resolve_editor_value(repo.config(), true);
                apply_pure_rust_editor(seq_ed.as_deref(), "")?;
                if let Some(st) = pre_stash {
                    restore_autostash_oid(&repo, &st, quiet)?;
                }
                if !quiet {
                    let head_label = match head_info.refname() {
                        Some(r) => r.to_string(),
                        None => "detached HEAD".to_string(),
                    };
                    eprintln!("Successfully rebased and updated {}.", head_label);
                }
                return Ok(0);
            }
        }
    }

    let need_todo_preprocess = !exec_cmds.is_empty() || drop_orig_empty || ask_empty;
    let rebase_opts = RebaseOptions {
        interactive: interactive || need_todo_preprocess,
        autosquash: eff_autosquash,
        onto: final_onto_oid,
        upstream: final_upstream_oid,
        root,
        rebase_merges,
        force: force_rebase
            || signoff
            || committer_date_is_author_date
            || reset_author_date
            || reapply_cherry_picks == Some(true),
        fork_point: false,
        whitespace,
        signoff,
        keep_empty: keep_became_empty,
        update_refs: eff_update_refs,
    };

    let cli_ctx = RebaseRunContext {
        autostash: eff_autostash && pre_stash.is_none(),
        quiet,
        verbose,
        show_stat: eff_show_stat,
        committer_date_is_author_date,
        reset_author_date,
        exec_cmds,
        empty_mode: eff_empty_mode,
        reapply_cherry_picks: eff_reapply,
        drop_orig_empty,
        ask_empty,
        explicit_interactive: interactive,
        strategy,
        strategy_options,
    };

    let code = execute_rebase_start_with_prestash(&mut repo, &rebase_opts, &cli_ctx, pre_stash)?;
    Ok(code)
}

fn parse_rebase_empty(val: &str) -> Result<RebaseEmptyMode, CliError> {
    match val {
        "drop" => Ok(RebaseEmptyMode::Drop),
        "keep" => Ok(RebaseEmptyMode::Keep),
        "ask" => Ok(RebaseEmptyMode::Ask),
        other => Err(CliError::fatal(format!(
            "unrecognized --empty value '{}'",
            other
        ))),
    }
}

/// Resolves a rebase target (`--onto` or `<upstream>`), handling `A...B` (symmetric merge base).
fn resolve_rebase_target(repo: &Repo, spec: &str) -> Result<ObjectId, CliError> {
    if let Some((lhs, rhs, true)) = find_range_dots(spec) {
        let l_spec = if lhs.is_empty() { "HEAD" } else { lhs };
        let r_spec = if rhs.is_empty() { "HEAD" } else { rhs };
        let l_cid = peel_to_commit(repo.odb(), &resolve_rev(repo, l_spec)?)?;
        let r_cid = peel_to_commit(repo.odb(), &resolve_rev(repo, r_spec)?)?;
        let bases = merge_base_all(repo.odb(), &l_cid, &r_cid)?;
        return match bases.len() {
            1 => Ok(bases[0]),
            _ => Err(CliError::fatal(format!(
                "{}: need exactly one merge base",
                spec
            ))),
        };
    }
    let oid = resolve_rev(repo, spec)?;
    peel_to_commit(repo.odb(), &oid)
}

fn resolve_default_upstream_with_ref(repo: &Repo) -> Result<(ObjectId, String), CliError> {
    let head = repo.refs().read_head()?;
    let branch_ref = head.refname().ok_or_else(|| {
        CliError::fatal("There is no tracking information for the current branch.")
    })?;
    let short_branch = branch_ref.strip_prefix("refs/heads/").unwrap_or(branch_ref);
    let remote = repo.config().get(&format!("branch.{}.remote", short_branch));
    let merge_ref = repo.config().get(&format!("branch.{}.merge", short_branch));
    let (Some(r), Some(m)) = (remote, merge_ref) else {
        return Err(CliError::fatal(
            "There is no tracking information for the current branch.",
        ));
    };
    let target = if r == "." {
        m
    } else {
        let short_m = m.strip_prefix("refs/heads/").unwrap_or(&m);
        format!("refs/remotes/{}/{}", r, short_m)
    };
    let oid = repo.refs().resolve(&target)?.ok_or_else(|| {
        CliError::fatal(format!("cannot resolve upstream ref '{}'", target))
    })?;
    Ok((peel_to_commit(repo.odb(), &oid)?, target))
}

fn check_ambiguous_fork_point_ref(repo: &Repo, spec: &str) -> Result<(), CliError> {
    if spec.starts_with("refs/") || spec.contains('^') || spec.contains('~') || spec.contains(':') || spec.contains("@{") {
        return Ok(());
    }
    let candidates = [
        format!("refs/{}", spec),
        format!("refs/tags/{}", spec),
        format!("refs/heads/{}", spec),
        format!("refs/remotes/{}", spec),
        format!("refs/remotes/{}/HEAD", spec),
    ];
    let mut found = 0usize;
    for cand in &candidates {
        if repo.refs().resolve(cand)?.is_some() {
            found += 1;
        }
    }
    if found > 1 {
        return Err(CliError::fatal(format!("refname '{}' is ambiguous", spec)));
    }
    Ok(())
}

fn resolve_refname_for_fork_point(repo: &Repo, spec: &str) -> Option<String> {
    if spec.starts_with("refs/") {
        return Some(spec.to_string());
    }
    for prefix in ["refs/heads/", "refs/remotes/", "refs/tags/", "refs/"] {
        let full = format!("{}{}", prefix, spec);
        if repo.refs().resolve(&full).ok().flatten().is_some() {
            return Some(full);
        }
    }
    None
}

fn is_strictly_linear_to_root(odb: &Odb, head: &ObjectId) -> Result<bool, CliError> {
    let mut cur = *head;
    loop {
        let c = load_commit_obj(odb, &cur)?;
        match c.parents().len() {
            0 => return Ok(true),
            1 => cur = c.parents()[0],
            _ => return Ok(false),
        }
    }
}

fn check_branch_checked_out_elsewhere(repo: &Repo, target_ref: &str) -> Result<(), CliError> {
    let gd = repo.paths().git_dir();
    let common = repo.paths().common_dir();
    let check_head_file = |head_path: &Path, dir_label: &Path| -> Result<(), CliError> {
        if let Ok(text) = fs::read_to_string(head_path) {
            let trimmed = text.trim();
            if let Some(sym) = trimmed.strip_prefix("ref: ") {
                if sym.trim() == target_ref {
                    return Err(CliError::fatal(format!(
                        "'{}' is already checked out at '{}'",
                        target_ref.strip_prefix("refs/heads/").unwrap_or(target_ref),
                        dir_label.display()
                    )));
                }
            }
        }
        Ok(())
    };

    // If we are inside a linked worktree, check the main worktree's HEAD.
    if gd != common {
        check_head_file(&common.join("HEAD"), common)?;
    }
    // Check all linked worktrees under `<common>/worktrees/*`.
    let wt_dir = common.join("worktrees");
    if let Ok(entries) = fs::read_dir(&wt_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path == gd {
                continue;
            }
            if path.is_dir() {
                check_head_file(&path.join("HEAD"), &path)?;
            }
        }
    }
    Ok(())
}

fn checkout_rebase_branch(repo: &Repo, branch_spec: &str) -> Result<(), CliError> {
    let head = repo.refs().read_head()?;
    let old_oid = head.id();
    let old_tree = match old_oid {
        Some(id) => Some(*load_commit_obj(repo.odb(), &id)?.tree()),
        None => None,
    };

    let local_ref = format!("refs/heads/{}", branch_spec);
    let (target_oid, attach_ref) = if let Some(oid) = repo.refs().resolve(&local_ref)? {
        (peel_to_commit(repo.odb(), &oid)?, Some(local_ref))
    } else {
        let oid = resolve_rev(repo, branch_spec)?;
        (peel_to_commit(repo.odb(), &oid)?, None)
    };

    // Already on that exact branch/commit?
    if let Some(ref target_ref) = attach_ref {
        if head.refname() == Some(target_ref.as_str()) {
            return Ok(());
        }
        check_branch_checked_out_elsewhere(repo, target_ref)?;
    }

    let target_tree = *load_commit_obj(repo.odb(), &target_oid)?.tree();
    let mut index = repo.index()?;
    checkout_tree(
        repo.paths(),
        repo.odb(),
        &mut index,
        old_tree.as_ref(),
        &target_tree,
        &CheckoutTreeOptions::default(),
    )?;
    index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;

    let head_ref = RefName::from_raw("HEAD");
    if let Some(ref target_ref) = attach_ref {
        repo.refs().set_symbolic(
            &head_ref,
            target_ref,
            Some(&format!("rebase: checkout {}", branch_spec)),
        )?;
    } else {
        repo.refs().update_no_deref(
            &head_ref,
            &target_oid,
            old_oid.as_ref(),
            Some(&format!("rebase: checkout {}", branch_spec)),
        )?;
    }
    Ok(())
}

fn maybe_create_autostash(repo: &Repo, quiet: bool) -> Result<Option<ObjectId>, CliError> {
    let mut index = repo.index()?;
    let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;
    let st = status(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        &mut index,
        &ignore,
        &StatusOptions {
            untracked: Some(0),
            ..StatusOptions::default()
        },
    )?;
    if st.is_clean() {
        return Ok(None);
    }

    let stash_opts = StashPushOptions {
        message: Some("autostash".to_string()),
        ..StashPushOptions::default()
    };
    let Some(stash_oid) = stash_push_with_options(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        &mut index,
        &stash_opts,
    )?
    else {
        return Ok(None);
    };

    // Remove the temporary entry from `refs/stash` so `git stash list` stays clean during rebase.
    let _ = stash_drop(repo.paths(), repo.refs(), Some(0));
    if !quiet {
        let short = abbrev_oid(repo.odb(), repo.config(), &stash_oid, None);
        println!("Created autostash: {}", short);
    }
    Ok(Some(stash_oid))
}

fn restore_autostash_oid(repo: &Repo, stash_oid: &ObjectId, quiet: bool) -> Result<(), CliError> {
    // Push onto `refs/stash` temporarily, apply via `stash_apply`, and drop if clean.
    let ident = IdentResolver::new(repo.config()).resolve_committer(None).ok();
    stash_store(
        repo.paths(),
        repo.refs(),
        stash_oid,
        Some("autostash"),
        ident.as_ref(),
    )?;
    let mut index = repo.index()?;
    match stash_apply(repo.paths(), repo.odb(), repo.refs(), &mut index, Some(0), false) {
        Ok(()) => {
            let _ = stash_drop(repo.paths(), repo.refs(), Some(0));
            if !quiet {
                println!("Applied autostash.");
            }
            Ok(())
        }
        Err(_) => {
            eprintln!("Applying autostash resulted in conflicts.");
            eprintln!("Your changes are safe in the stash.");
            eprintln!("You can run \"git stash pop\" or \"git stash drop\" at any time.");
            Ok(())
        }
    }
}

fn execute_rebase_start(
    repo: &mut Repo,
    rebase_opts: &RebaseOptions,
    ctx: &RebaseRunContext,
) -> Result<i32, CliError> {
    execute_rebase_start_with_prestash(repo, rebase_opts, ctx, None)
}

fn is_linear_descendant_commit(odb: &Odb, ancestor: &ObjectId, descendant: &ObjectId) -> bool {
    let mut cur = *descendant;
    let mut steps = 0usize;
    while cur != *ancestor {
        steps += 1;
        if steps > 100_000 {
            return false;
        }
        let Ok(Some(obj)) = odb.read(&cur) else {
            return false;
        };
        let Ok(commit) = Commit::parse(obj.data()) else {
            return false;
        };
        if commit.parents().len() != 1 {
            return false;
        }
        cur = commit.parents()[0];
    }
    true
}

fn rebase_will_write_commits(
    repo: &Repo,
    orig_head: Option<ObjectId>,
    rebase_opts: &RebaseOptions,
    ctx: &RebaseRunContext,
) -> bool {
    let Some(orig_head) = orig_head else {
        return false;
    };
    if rebase_opts.root {
        return true;
    }
    let upstream = rebase_opts
        .upstream
        .or_else(|| resolve_default_upstream_with_ref(repo).ok().map(|(id, _)| id));
    let onto = rebase_opts.onto.or(upstream);
    let Some(onto_oid) = onto else {
        return false;
    };
    let can_skip_commits =
        !rebase_opts.force && !rebase_opts.rebase_merges && ctx.exec_cmds.is_empty();
    if can_skip_commits {
        let same_base = upstream.is_some_and(|u| u == onto_oid);
        if same_base && is_linear_descendant_commit(repo.odb(), &onto_oid, &orig_head) {
            return false;
        }
        let no_local_commits = match upstream {
            Some(u) => is_ancestor(repo.odb(), &orig_head, &u).unwrap_or(false),
            None => false,
        };
        if no_local_commits && is_ancestor(repo.odb(), &orig_head, &onto_oid).unwrap_or(false) {
            return false;
        }
    }
    true
}

fn execute_rebase_start_with_prestash(
    repo: &mut Repo,
    rebase_opts: &RebaseOptions,
    ctx: &RebaseRunContext,
    pre_stash: Option<ObjectId>,
) -> Result<i32, CliError> {
    let orig_head_before = repo.refs().read_head()?.id();
    if rebase_will_write_commits(repo, orig_head_before, rebase_opts, ctx) {
        if let Err(err) = IdentResolver::new(repo.config()).resolve_committer(None) {
            if let Some(st) = pre_stash {
                let _ = restore_autostash_oid(repo, &st, ctx.quiet);
            }
            return Err(err);
        }
    }
    let autostash_oid = if let Some(st) = pre_stash {
        Some(st)
    } else if ctx.autostash {
        maybe_create_autostash(repo, ctx.quiet)?
    } else {
        None
    };

    // Route non-interactive linear merge-rebase through `merge_trees_cli` +
    // `apply_merge_to_worktree_cli` whenever non-default `MergeRenameConfig`
    // (`merge.renameLimit`, `merge.renames`, `diff.renameLimit`, `diff.renames`),
    // explicit `merge.directoryRenames` configuration, active `GIT_TRACE2_PERF` tracing,
    // or explicit `-s`/`-X` merge strategy options apply (`t6429` #10, `t6423` #59).
    let rename_cfg = MergeRenameConfig::from_config(repo.config());
    let has_dir_rename_config = repo.config().get("merge.directoryrenames").is_some();
    let has_trace2_perf = crate::cmd::merge_ort::trace2_perf_enabled();
    let has_custom_merge_opts = rename_cfg.has_non_default_behavior()
        || has_dir_rename_config
        || has_trace2_perf
        || ctx.strategy.is_some()
        || !ctx.strategy_options.is_empty();
    if has_custom_merge_opts {
        let eff_strategy = ctx.strategy.as_deref().unwrap_or("ort");
        if !matches!(
            eff_strategy,
            "ort" | "recursive" | "resolve" | "ours" | "subtree"
        ) {
            if let Some(st) = autostash_oid {
                let _ = restore_autostash_oid(repo, &st, ctx.quiet);
            }
            return Err(CliError::fatal(format!(
                "Could not find merge strategy '{}'.",
                eff_strategy
            )));
        }
        if eff_strategy != "ours" {
            if let Err(err) = parse_cli_merge_opts(
                repo.config(),
                eff_strategy,
                &ctx.strategy_options,
                false,
                "HEAD",
                "",
            ) {
                if let Some(st) = autostash_oid {
                    let _ = restore_autostash_oid(repo, &st, ctx.quiet);
                }
                return Err(err);
            }
        }
        if !rebase_opts.interactive
            && !rebase_opts.rebase_merges
            && !rebase_opts.update_refs
            && (!rebase_opts.root || rebase_opts.onto.is_some())
        {
            return execute_cli_merge_rebase_start(
                repo,
                rebase_opts,
                ctx,
                eff_strategy,
                autostash_oid,
                orig_head_before,
            );
        }
    }

    let seq_editor = resolve_editor_value(repo.config(), true);
    let msg_editor = resolve_editor_value(repo.config(), false);
    let exec_cmds = ctx.exec_cmds.clone();
    let work_tree_for_exec = repo.paths().work_tree().map(Path::to_path_buf);

    let initial_onto_tree = if rebase_opts.root {
        empty_tree_id()
    } else {
        let base_oid = rebase_opts
            .onto
            .or(rebase_opts.upstream)
            .or_else(|| resolve_default_upstream_with_ref(repo).ok().map(|(id, _)| id));
        match base_oid {
            Some(oid) => load_commit_obj(repo.odb(), &oid)
                .map(|c| *c.tree())
                .unwrap_or_else(|_| empty_tree_id()),
            None => empty_tree_id(),
        }
    };

    let mut index = repo.index()?;
    let run_res = {
        let odb = repo.odb();
        let mut callbacks = RebaseCallbacks::new();
        if rebase_opts.interactive {
            let seq_ed = seq_editor.clone();
            let execs = exec_cmds.clone();
            let drop_orig_empty = ctx.drop_orig_empty;
            let ask_empty = ctx.ask_empty;
            let explicit_interactive = ctx.explicit_interactive;
            callbacks = callbacks.with_todo_editor(move |todo_text| {
                let mut text = todo_text.to_string();
                if drop_orig_empty || ask_empty {
                    text = preprocess_rebase_todo(
                        odb,
                        &text,
                        initial_onto_tree,
                        drop_orig_empty,
                        ask_empty,
                    );
                }
                if !execs.is_empty() {
                    let mut augmented = String::new();
                    for line in text.lines() {
                        augmented.push_str(line);
                        augmented.push('\n');
                        let trimmed = line.trim_start();
                        if trimmed.starts_with("pick ")
                            || trimmed.starts_with("p ")
                            || trimmed.starts_with("merge ")
                            || trimmed.starts_with("m ")
                        {
                            for cmd in &execs {
                                augmented.push_str("exec ");
                                augmented.push_str(cmd);
                                augmented.push('\n');
                            }
                        }
                    }
                    text = augmented;
                }
                if explicit_interactive {
                    apply_pure_rust_editor(seq_ed.as_deref(), &text)
                        .map_err(|e| rgit_merge_rebase::Error::Refused(e.message))
                } else {
                    Ok(text)
                }
            });
        }
        if let Some(ref me) = msg_editor {
            let me_owned = me.clone();
            callbacks = callbacks.with_message_editor(move |msg_text| {
                apply_pure_rust_editor(Some(&me_owned), msg_text)
                    .map_err(|e| rgit_merge_rebase::Error::Refused(e.message))
            });
        }
        if let Some(wt) = work_tree_for_exec {
            callbacks = callbacks.with_exec_hook(move |cmd| Ok(run_builtin_exec_cmd(&wt, cmd)));
        }

        rebase_with_callbacks(
            repo.paths(),
            odb,
            repo.refs(),
            &mut index,
            rebase_opts,
            &mut callbacks,
        )
    };

    let res = match run_res {
        Ok(r) => r,
        Err(e) => {
            if let Some(st) = autostash_oid {
                let _ = restore_autostash_oid(repo, &st, ctx.quiet);
            }
            return Err(map_sequencer_error(e, "rebase"));
        }
    };

    let gd = repo.paths().git_dir();
    if res.stopped {
        // Persist autostash OID and date-rewrite flags into `.git/rebase-merge/` for `--continue`/`--abort`.
        if let Some(st) = autostash_oid {
            let _ = write_oid_file(&RebaseMergeState::dir(gd).join("autostash"), &st);
        }
        if ctx.committer_date_is_author_date {
            let _ = write_file_atomic(
                &RebaseMergeState::dir(gd).join("rgit-committer-date-is-author-date"),
                b"1\n",
            );
        }
        if ctx.reset_author_date {
            let _ = write_file_atomic(
                &RebaseMergeState::dir(gd).join("rgit-reset-author-date"),
                b"1\n",
            );
        }
        maybe_reformat_rebase_merge_conflicts(repo)?;
        return finish_rebase_result(repo, &res, orig_head_before, ctx.quiet, false);
    }

    // Rebase completed immediately: apply post-completion date overrides if requested.
    if (ctx.committer_date_is_author_date || ctx.reset_author_date)
        && res.head.is_some()
        && res.head != orig_head_before
    {
        if let Some(new_head) = res.head {
            let base_stop = rebase_opts.onto.or(rebase_opts.upstream);
            rewrite_rebased_dates(
                repo,
                base_stop,
                new_head,
                ctx.committer_date_is_author_date,
                ctx.reset_author_date,
            )?;
        }
    }

    if let Some(st) = autostash_oid {
        restore_autostash_oid(repo, &st, ctx.quiet)?;
    }

    finish_rebase_result(repo, &res, orig_head_before, ctx.quiet, ctx.show_stat)
}

const RGIT_CLI_MERGE_REBASE_FILE: &str = "rgit-cli-merge-rebase";
const RGIT_CLI_STRATEGY_FILE: &str = "rgit-cli-strategy";
const RGIT_CLI_STRATEGY_OPTS_FILE: &str = "rgit-cli-strategy-opts";
const RGIT_CLI_SIGNOFF_FILE: &str = "rgit-cli-signoff";
const RGIT_CLI_KEEP_EMPTY_FILE: &str = "rgit-cli-keep-empty";
const RGIT_STOP_REASON_FILE: &str = "rgit-stop-reason";
const RGIT_CONFLICT_HEAD_FILE: &str = "rgit-conflict-head";

fn validate_cli_rebase_clean_worktree(repo: &Repo, index: &mut Index) -> Result<(), CliError> {
    if index.has_conflicts() {
        return Err(CliError::fatal("cannot rebase: you have unmerged paths"));
    }
    let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;
    let status_opts = StatusOptions {
        untracked: None,
        show_ignored: false,
        detect_renames: false,
        rename_threshold: 50,
        pathspec: None,
        may_write_index: false,
        show_branch: false,
        submodule_summary: false,
    };
    let report = status(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        index,
        &ignore,
        &status_opts,
    )?;
    for entry in &report.entries {
        if entry.index_state != StatusState::Unmodified
            && entry.index_state != StatusState::Untracked
            && entry.index_state != StatusState::Ignored
        {
            return Err(CliError::fatal(
                "cannot rebase: Your index contains uncommitted changes.",
            ));
        }
        if entry.worktree_state != StatusState::Unmodified
            && entry.worktree_state != StatusState::Untracked
            && entry.worktree_state != StatusState::Ignored
        {
            return Err(CliError::fatal(
                "cannot rebase: You have unstaged changes.",
            ));
        }
    }
    Ok(())
}

fn execute_cli_merge_rebase_start(
    repo: &mut Repo,
    rebase_opts: &RebaseOptions,
    ctx: &RebaseRunContext,
    eff_strategy: &str,
    autostash_oid: Option<ObjectId>,
    orig_head_before: Option<ObjectId>,
) -> Result<i32, CliError> {
    let head = repo.refs().read_head()?;
    let orig_head = head
        .id()
        .ok_or_else(|| CliError::fatal("cannot rebase: unborn HEAD"))?;
    let head_name = match &head {
        Head::Attached { refname, .. } => refname.clone(),
        Head::Detached { .. } => "detached HEAD".to_string(),
        Head::Unborn { .. } => unreachable!(),
    };

    let mut index = repo.index()?;
    if let Err(err) = validate_cli_rebase_clean_worktree(repo, &mut index) {
        if let Some(st) = autostash_oid {
            let _ = restore_autostash_oid(repo, &st, ctx.quiet);
        }
        return Err(err);
    }

    let upstream = if rebase_opts.root {
        None
    } else {
        match rebase_opts.upstream {
            Some(id) => Some(id),
            None => Some(resolve_default_upstream_with_ref(repo)?.0),
        }
    };
    let onto_oid = rebase_opts
        .onto
        .or(upstream)
        .ok_or_else(|| CliError::fatal("cannot resolve rebase target"))?;

    // Fast-path shortcuts when not forced and not `--root`.
    if !rebase_opts.force && !rebase_opts.root {
        let same_base = upstream.is_some_and(|u| u == onto_oid);
        if same_base && is_linear_descendant_commit(repo.odb(), &onto_oid, &orig_head) {
            if let Some(st) = autostash_oid {
                restore_autostash_oid(repo, &st, ctx.quiet)?;
            }
            if !ctx.quiet {
                let label = head_name.strip_prefix("refs/heads/").unwrap_or(&head_name);
                println!("Current branch {} is up to date.", label);
            }
            return Ok(0);
        }
        if let Some(up_oid) = upstream {
            if is_ancestor(repo.odb(), &orig_head, &up_oid)?
                && is_ancestor(repo.odb(), &orig_head, &onto_oid)?
            {
                let orig_tree = *load_commit_obj(repo.odb(), &orig_head)?.tree();
                let onto_tree = *load_commit_obj(repo.odb(), &onto_oid)?.tree();
                crate::cmd::checkout::check_untracked_overwrite_for_tree(
                    repo,
                    &index,
                    &onto_tree,
                    crate::cmd::checkout::UntrackedOverwriteOp::Merge,
                )?;
                checkout_tree(
                    repo.paths(),
                    repo.odb(),
                    &mut index,
                    Some(&orig_tree),
                    &onto_tree,
                    &CheckoutTreeOptions::default(),
                )?;
                index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
                let head_ref = RefName::from_raw("HEAD");
                repo.refs().update(
                    &head_ref,
                    &onto_oid,
                    Some(&orig_head),
                    Some("rebase (finish): fast-forward"),
                )?;
                if let Some(st) = autostash_oid {
                    restore_autostash_oid(repo, &st, ctx.quiet)?;
                }
                if !ctx.quiet {
                    let label = head_name.strip_prefix("refs/heads/").unwrap_or(&head_name);
                    println!("Fast-forwarded {} to {}.", label, onto_oid.to_hex());
                }
                return Ok(0);
            }
        }
    }

    // Collect upstream patch-ids for cherry-pick skipping (unless `--reapply-cherry-picks` / `--root`).
    let mut upstream_patch_ids = HashSet::new();
    if !ctx.reapply_cherry_picks {
        if let Some(up_oid) = upstream {
            let mut up_walk = RevWalk::new(repo.odb());
            up_walk.set_order(Order::Topo);
            up_walk.push(up_oid);
            up_walk.hide(orig_head);
            for cid in up_walk.collect_all()? {
                if let Ok(Some(pid)) = compute_commit_patch_id(repo.odb(), &cid) {
                    upstream_patch_ids.insert(pid);
                }
            }
        }
    }

    // Collect linear commits in `upstream..orig_head` oldest-first.
    let mut walk = RevWalk::new(repo.odb());
    walk.set_order(Order::Topo);
    walk.push(orig_head);
    if let Some(up_oid) = upstream {
        walk.hide(up_oid);
    }
    let mut commits = walk.collect_all()?;
    commits.reverse();

    let mut todo_items: Vec<TodoItem> = Vec::new();
    let mut pre_messages: Vec<String> = Vec::new();
    for cid in commits {
        let c = load_commit_obj(repo.odb(), &cid)?;
        if c.parents().len() > 1 {
            continue;
        }
        if !upstream_patch_ids.is_empty() {
            if let Ok(Some(pid)) = compute_commit_patch_id(repo.odb(), &cid) {
                if upstream_patch_ids.contains(&pid) {
                    pre_messages.push(format!(
                        "warning: skipped previously applied commit {}",
                        abbrev_oid(repo.odb(), repo.config(), &cid, None)
                    ));
                    continue;
                }
            }
        }
        todo_items.push(TodoItem::pick(cid, c.subject()));
    }

    let orig_tree = *load_commit_obj(repo.odb(), &orig_head)?.tree();
    let onto_tree = *load_commit_obj(repo.odb(), &onto_oid)?.tree();

    // Refuse before creating `.git/rebase-merge/` or moving `HEAD` if checking out `onto`
    // would overwrite any non-ignored untracked working-tree files.
    if let Err(err) = crate::cmd::checkout::check_untracked_overwrite_for_tree(
        repo,
        &index,
        &onto_tree,
        crate::cmd::checkout::UntrackedOverwriteOp::Merge,
    ) {
        if let Some(st) = autostash_oid {
            let _ = restore_autostash_oid(repo, &st, ctx.quiet);
        }
        return Err(err);
    }

    // Empty todo list (e.g. every commit skipped via patch-id): fast-forward to `onto_oid`.
    if todo_items.is_empty() {
        checkout_tree(
            repo.paths(),
            repo.odb(),
            &mut index,
            Some(&orig_tree),
            &onto_tree,
            &CheckoutTreeOptions::default(),
        )?;
        index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
        let head_ref = RefName::from_raw("HEAD");
        repo.refs().update(
            &head_ref,
            &onto_oid,
            Some(&orig_head),
            Some("rebase (finish): fast-forward"),
        )?;
        if let Some(st) = autostash_oid {
            restore_autostash_oid(repo, &st, ctx.quiet)?;
        }
        let mut msgs = pre_messages;
        msgs.push(format!("Successfully rebased and updated {}.", head_name));
        let res = RebaseResult {
            head: Some(onto_oid),
            stopped: false,
            messages: msgs,
        };
        return finish_rebase_result(repo, &res, orig_head_before, ctx.quiet, ctx.show_stat);
    }

    // Persist standard `.git/rebase-merge/` state and CLI merge-rebase strategy metadata.
    let gd = repo.paths().git_dir().to_path_buf();
    let initial_todo_text = format_todo(&todo_items);
    let total_steps = todo_items.len();
    let state = RebaseMergeState {
        head_name: head_name.clone(),
        orig_head,
        onto: onto_oid,
        todo: todo_items,
        todo_backup: Some(initial_todo_text),
        done: Vec::new(),
        msgnum: 0,
        end: total_steps,
        message: None,
        message_squash: None,
        author_script: None,
        stopped_sha: None,
        rewritten_list: Vec::new(),
        update_refs: Vec::new(),
        interactive: false,
    };
    write_orig_head(&gd, &orig_head).map_err(|e| map_sequencer_error(e, "rebase"))?;
    state
        .write(&gd)
        .map_err(|e| map_sequencer_error(e, "rebase"))?;

    let rm_dir = RebaseMergeState::dir(&gd);
    write_file_atomic(&rm_dir.join(RGIT_CLI_MERGE_REBASE_FILE), b"1\n")
        .map_err(|e| map_sequencer_error(e, "rebase"))?;
    write_file_atomic(
        &rm_dir.join(RGIT_CLI_STRATEGY_FILE),
        format!("{}\n", eff_strategy).as_bytes(),
    )
    .map_err(|e| map_sequencer_error(e, "rebase"))?;
    if !ctx.strategy_options.is_empty() {
        let mut opts_buf = String::new();
        for opt in &ctx.strategy_options {
            opts_buf.push_str(opt);
            opts_buf.push('\n');
        }
        write_file_atomic(&rm_dir.join(RGIT_CLI_STRATEGY_OPTS_FILE), opts_buf.as_bytes())
            .map_err(|e| map_sequencer_error(e, "rebase"))?;
    }
    if rebase_opts.signoff {
        write_file_atomic(&rm_dir.join(RGIT_CLI_SIGNOFF_FILE), b"1\n")
            .map_err(|e| map_sequencer_error(e, "rebase"))?;
    }
    if rebase_opts.keep_empty {
        write_file_atomic(&rm_dir.join(RGIT_CLI_KEEP_EMPTY_FILE), b"1\n")
            .map_err(|e| map_sequencer_error(e, "rebase"))?;
    }
    if let Some(st) = autostash_oid {
        let _ = write_oid_file(&rm_dir.join("autostash"), &st);
    }
    if ctx.committer_date_is_author_date {
        let _ = write_file_atomic(&rm_dir.join("rgit-committer-date-is-author-date"), b"1\n");
    }
    if ctx.reset_author_date {
        let _ = write_file_atomic(&rm_dir.join("rgit-reset-author-date"), b"1\n");
    }

    // Detach HEAD onto `onto_oid` and check out its tree.
    checkout_tree(
        repo.paths(),
        repo.odb(),
        &mut index,
        Some(&orig_tree),
        &onto_tree,
        &CheckoutTreeOptions::default(),
    )?;
    index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
    let head_ref = RefName::from_raw("HEAD");
    repo.refs().update_no_deref(
        &head_ref,
        &onto_oid,
        Some(&orig_head),
        Some("rebase (start): checkout onto"),
    )?;

    let mut res = run_cli_merge_rebase_loop(
        repo,
        eff_strategy,
        &ctx.strategy_options,
        rebase_opts.signoff,
        rebase_opts.keep_empty,
    )?;
    if !pre_messages.is_empty() {
        pre_messages.extend(res.messages);
        res.messages = pre_messages;
    }

    if res.stopped {
        return finish_rebase_result(repo, &res, orig_head_before, ctx.quiet, false);
    }

    if (ctx.committer_date_is_author_date || ctx.reset_author_date)
        && res.head.is_some()
        && res.head != orig_head_before
    {
        if let Some(new_head) = res.head {
            let base_stop = rebase_opts.onto.or(rebase_opts.upstream);
            rewrite_rebased_dates(
                repo,
                base_stop,
                new_head,
                ctx.committer_date_is_author_date,
                ctx.reset_author_date,
            )?;
        }
    }

    if let Some(st) = autostash_oid {
        restore_autostash_oid(repo, &st, ctx.quiet)?;
    }

    finish_rebase_result(repo, &res, orig_head_before, ctx.quiet, ctx.show_stat)
}

fn handle_cli_merge_rebase_continue_or_skip(
    repo: &mut Repo,
    ctrl: RebaseControl,
) -> Result<RebaseResult, CliError> {
    let gd = repo.paths().git_dir().to_path_buf();
    let rm_dir = RebaseMergeState::dir(&gd);
    let strategy = read_optional_string(&rm_dir.join(RGIT_CLI_STRATEGY_FILE))
        .ok()
        .flatten()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "ort".to_string());
    let strategy_opts: Vec<String> = read_optional_string(&rm_dir.join(RGIT_CLI_STRATEGY_OPTS_FILE))
        .ok()
        .flatten()
        .map(|s| {
            s.lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let signoff = rm_dir.join(RGIT_CLI_SIGNOFF_FILE).is_file();
    let keep_empty = rm_dir.join(RGIT_CLI_KEEP_EMPTY_FILE).is_file();

    let mut index = repo.index()?;
    if ctrl == RebaseControl::Continue {
        if index.has_conflicts() {
            let paths: Vec<String> = index
                .unmerged_paths()
                .into_iter()
                .map(|p| String::from_utf8_lossy(&p).into_owned())
                .collect();
            return Err(map_sequencer_error(
                rgit_merge_rebase::Error::Conflicts(paths),
                "rebase",
            ));
        }

        let cur_head = repo.refs().read_head()?.id();
        let conflict_head = read_oid_file(&rm_dir.join(RGIT_CONFLICT_HEAD_FILE))
            .ok()
            .flatten();
        let user_already_committed =
            conflict_head.is_some() && cur_head.is_some() && cur_head != conflict_head;

        if !user_already_committed {
            let head_oid = cur_head
                .ok_or_else(|| CliError::fatal("cannot continue rebase: unborn HEAD"))?;
            let head_tree = *load_commit_obj(repo.odb(), &head_oid)?.tree();
            let idx_tree = index.write_tree_and_cache(repo.odb())?;
            if idx_tree != head_tree || keep_empty {
                let stopped_sha = RebaseMergeState::read_stopped_sha(&gd)
                    .ok()
                    .flatten()
                    .or_else(|| read_oid_file(&gd.join("REBASE_HEAD")).ok().flatten());
                let stopped_commit = stopped_sha
                    .as_ref()
                    .and_then(|oid| load_commit_obj(repo.odb(), oid).ok());

                let comment_char = repo
                    .config()
                    .get("core.commentchar")
                    .and_then(|s| s.chars().next())
                    .unwrap_or('#');
                let raw_msg = read_merge_msg(&gd)
                    .ok()
                    .flatten()
                    .map(|m| strip_merge_msg_comments(&m, comment_char))
                    .filter(|m| !m.trim().is_empty())
                    .or_else(|| RebaseMergeState::read_message(&gd).ok().flatten())
                    .or_else(|| stopped_commit.as_ref().map(|c| c.message().to_string()))
                    .unwrap_or_default();
                if raw_msg.trim().is_empty() {
                    return Err(CliError::fatal(
                        "Aborting commit due to empty commit message.",
                    ));
                }

                let committer = IdentResolver::new(repo.config()).resolve_committer(None)?;
                let final_msg = if signoff {
                    append_signoff_line(&raw_msg, &committer)
                } else {
                    raw_msg
                };
                let author = match RebaseMergeState::read_author_script(&gd).ok().flatten() {
                    Some(script) => script
                        .to_signature()
                        .map_err(|e| map_sequencer_error(e, "rebase"))?,
                    None => stopped_commit
                        .as_ref()
                        .map(|c| c.author().clone())
                        .unwrap_or_else(|| committer.clone()),
                };
                let extra_headers = stopped_commit
                    .as_ref()
                    .map(|c| c.extra_headers().to_vec())
                    .unwrap_or_default();
                let new_commit = Commit::new(
                    idx_tree,
                    vec![head_oid],
                    author,
                    committer,
                    extra_headers,
                    final_msg.clone(),
                );
                let new_oid = repo
                    .odb()
                    .write(ObjectKind::Commit, &new_commit.serialize())?;
                let subject = final_msg.lines().next().unwrap_or("").trim();
                let head_ref = RefName::from_raw("HEAD");
                repo.refs().update_no_deref(
                    &head_ref,
                    &new_oid,
                    Some(&head_oid),
                    Some(&format!("rebase (continue): {}", subject)),
                )?;
                if let Some(orig) = stopped_sha {
                    let _ = RebaseMergeState::append_rewritten(&gd, &orig, &new_oid);
                }
            }
        }
    } else if let Some(head_oid) = repo.refs().read_head()?.id() {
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
        )
        .map_err(|e| map_sequencer_error(e, "rebase"))?;
    }

    clear_cli_rebase_step_state(&gd)?;
    run_cli_merge_rebase_loop(repo, &strategy, &strategy_opts, signoff, keep_empty)
}

fn clear_cli_rebase_step_state(git_dir: &Path) -> Result<(), CliError> {
    clear_operation_pseudorefs(git_dir).map_err(|e| map_sequencer_error(e, "rebase"))?;
    let _ = remove_pseudoref(git_dir, "REBASE_HEAD");
    let _ = RebaseMergeState::remove_stopped_sha(git_dir);
    let _ = RebaseMergeState::remove_message(git_dir);
    let rm_dir = RebaseMergeState::dir(git_dir);
    let _ = remove_file_if_exists(&rm_dir.join("author-script"));
    let _ = remove_file_if_exists(&rm_dir.join(RGIT_CONFLICT_HEAD_FILE));
    let _ = remove_file_if_exists(&rm_dir.join(RGIT_STOP_REASON_FILE));
    Ok(())
}

fn run_cli_merge_rebase_loop(
    repo: &mut Repo,
    strategy: &str,
    strategy_opts: &[String],
    signoff: bool,
    keep_empty: bool,
) -> Result<RebaseResult, CliError> {
    let gd = repo.paths().git_dir().to_path_buf();
    let rm_dir = RebaseMergeState::dir(&gd);
    let mut state = RebaseMergeState::read(&gd).map_err(|e| map_sequencer_error(e, "rebase"))?;
    let mut messages: Vec<String> = Vec::new();

    while !state.todo.is_empty() {
        let item = state.todo.remove(0);
        state.msgnum += 1;
        state.done.push(item.clone());
        RebaseMergeState::write_todo(&gd, &state.todo)
            .map_err(|e| map_sequencer_error(e, "rebase"))?;
        RebaseMergeState::write_done(&gd, &state.done)
            .map_err(|e| map_sequencer_error(e, "rebase"))?;
        RebaseMergeState::write_msgnum(&gd, state.msgnum)
            .map_err(|e| map_sequencer_error(e, "rebase"))?;

        let Some(commit_oid) = item.commit else {
            continue;
        };
        let orig_commit = load_commit_obj(repo.odb(), &commit_oid)?;
        let head_oid = repo
            .refs()
            .read_head()?
            .id()
            .ok_or_else(|| CliError::fatal("cannot rebase: unborn HEAD"))?;
        let head_tree = *load_commit_obj(repo.odb(), &head_oid)?.tree();

        let parent_tree = match orig_commit.parents().first() {
            Some(p) => Some(*load_commit_obj(repo.odb(), p)?.tree()),
            None => None,
        };
        let orig_was_empty = match parent_tree {
            Some(pt) => pt == *orig_commit.tree(),
            None => *orig_commit.tree() == empty_tree_id(),
        };

        let result_tree = if strategy == "ours" {
            head_tree
        } else {
            let short = abbrev_oid(repo.odb(), repo.config(), &commit_oid, None);
            let theirs_label = format!("{} ({})", short, orig_commit.subject());
            let cli_merge_opts = parse_cli_merge_opts(
                repo.config(),
                strategy,
                strategy_opts,
                false,
                "HEAD",
                &theirs_label,
            )?;

            let mut merge_res = merge_trees_cli(
                repo,
                parent_tree.as_ref(),
                &head_tree,
                orig_commit.tree(),
                &cli_merge_opts,
            )?;

            if merge_res.status == MergeStatus::Conflicts {
                apply_merge_to_worktree_cli(repo, &mut merge_res)?;

                let mut conflict_paths: Vec<String> = Vec::new();
                for c in &merge_res.conflicts {
                    let s = String::from_utf8_lossy(&c.path).into_owned();
                    if !conflict_paths.contains(&s) {
                        conflict_paths.push(s);
                    }
                }
                for p in merge_res.index.unmerged_paths() {
                    let s = String::from_utf8_lossy(&p).into_owned();
                    if !conflict_paths.contains(&s) {
                        conflict_paths.push(s);
                    }
                }
                conflict_paths.sort();

                let merge_msg = format_conflict_merge_msg(orig_commit.message(), &conflict_paths);
                write_merge_msg(&gd, &merge_msg).map_err(|e| map_sequencer_error(e, "rebase"))?;
                if let Some(auto_tree) = merge_res.tree {
                    write_auto_merge(&gd, &auto_tree)
                        .map_err(|e| map_sequencer_error(e, "rebase"))?;
                }
                write_pseudoref(&gd, "REBASE_HEAD", &commit_oid)
                    .map_err(|e| map_sequencer_error(e, "rebase"))?;
                write_oid_file(&rm_dir.join(RGIT_CONFLICT_HEAD_FILE), &head_oid)
                    .map_err(|e| map_sequencer_error(e, "rebase"))?;
                RebaseMergeState::write_stopped_sha(&gd, &commit_oid)
                    .map_err(|e| map_sequencer_error(e, "rebase"))?;
                RebaseMergeState::write_message(&gd, orig_commit.message())
                    .map_err(|e| map_sequencer_error(e, "rebase"))?;
                RebaseMergeState::write_author_script(
                    &gd,
                    &AuthorScript::from_signature(orig_commit.author()),
                )
                .map_err(|e| map_sequencer_error(e, "rebase"))?;

                let mut stop_text = format!("conflict {}\n", commit_oid.to_hex());
                for p in &conflict_paths {
                    stop_text.push_str(p);
                    stop_text.push('\n');
                }
                write_file_atomic(&rm_dir.join(RGIT_STOP_REASON_FILE), stop_text.as_bytes())
                    .map_err(|e| map_sequencer_error(e, "rebase"))?;

                messages.extend(merge_res.messages);
                messages.push(format!(
                    "error: could not apply {}... {}",
                    short,
                    orig_commit.subject()
                ));
                return Ok(RebaseResult {
                    head: Some(head_oid),
                    stopped: true,
                    messages,
                });
            }

            let tree = merge_res.tree.ok_or_else(|| {
                CliError::fatal("merge_trees_cli returned clean status without tree")
            })?;

            let became_empty = tree == head_tree;
            if became_empty && !orig_was_empty && !keep_empty {
                messages.push(format!(
                    "dropping {} {} -- patch contents already upstream",
                    commit_oid.to_hex(),
                    orig_commit.subject()
                ));
                continue;
            }

            apply_merge_to_worktree_cli(repo, &mut merge_res)?;
            tree
        };

        if strategy == "ours" && result_tree == head_tree && !orig_was_empty && !keep_empty {
            messages.push(format!(
                "dropping {} {} -- patch contents already upstream",
                commit_oid.to_hex(),
                orig_commit.subject()
            ));
            continue;
        }

        let committer = IdentResolver::new(repo.config()).resolve_committer(None)?;
        let final_msg = if signoff {
            append_signoff_line(orig_commit.message(), &committer)
        } else {
            orig_commit.message().to_string()
        };
        let new_commit = Commit::new(
            result_tree,
            vec![head_oid],
            orig_commit.author().clone(),
            committer,
            orig_commit.extra_headers().to_vec(),
            final_msg.clone(),
        );
        let new_oid = repo
            .odb()
            .write(ObjectKind::Commit, &new_commit.serialize())?;
        let subject = final_msg.lines().next().unwrap_or("").trim();
        let head_ref = RefName::from_raw("HEAD");
        repo.refs().update_no_deref(
            &head_ref,
            &new_oid,
            Some(&head_oid),
            Some(&format!("rebase (pick): {}", subject)),
        )?;
        let _ = RebaseMergeState::append_rewritten(&gd, &commit_oid, &new_oid);
    }

    // All steps complete: update branch ref if originally on a branch, clean up `.git/rebase-merge/`.
    let final_head = repo.refs().read_head()?.id().unwrap_or(state.onto);
    if state.head_name.starts_with("refs/") {
        let branch_ref = RefName::from_raw(&state.head_name);
        repo.refs().update_no_deref(
            &branch_ref,
            &final_head,
            Some(&state.orig_head),
            Some(&format!(
                "rebase (finish): {} onto {}",
                state.head_name,
                state.onto.to_hex()
            )),
        )?;
        let head_ref = RefName::from_raw("HEAD");
        repo.refs().set_symbolic(
            &head_ref,
            &state.head_name,
            Some(&format!("rebase (finish): returning to {}", state.head_name)),
        )?;
    }

    clear_operation_pseudorefs(&gd).map_err(|e| map_sequencer_error(e, "rebase"))?;
    let _ = remove_pseudoref(&gd, "REBASE_HEAD");
    remove_dir_if_exists(&rm_dir).map_err(|e| map_sequencer_error(e, "rebase"))?;

    messages.push(format!(
        "Successfully rebased and updated {}.",
        state.head_name
    ));
    Ok(RebaseResult {
        head: Some(final_head),
        stopped: false,
        messages,
    })
}

fn handle_rebase_control(repo: &mut Repo, ctrl: RebaseControl) -> Result<i32, CliError> {
    let gd = repo.paths().git_dir().to_path_buf();
    if RebaseApplyState::dir(&gd).join("rebasing").is_file() {
        return handle_rebase_apply_control(repo, ctrl);
    }

    let rm_dir = RebaseMergeState::dir(&gd);
    let autostash_oid = read_oid_file(&rm_dir.join("autostash")).ok().flatten();
    let orig_head = RebaseMergeState::read_orig_head(&gd).ok().flatten();
    let onto_oid = RebaseMergeState::read_onto(&gd).ok().flatten();
    let cdate_is_adate = rm_dir.join("rgit-committer-date-is-author-date").is_file();
    let reset_adate = rm_dir.join("rgit-reset-author-date").is_file();

    match ctrl {
        RebaseControl::ShowCurrentPatch => {
            if let Some(stopped) = RebaseMergeState::read_stopped_sha(&gd)
                .ok()
                .flatten()
                .or_else(|| read_oid_file(&gd.join("REBASE_HEAD")).ok().flatten())
            {
                let commit = load_commit_obj(repo.odb(), &stopped)?;
                let mut stdout = io::stdout();
                writeln!(stdout, "commit {}", stopped.to_hex())?;
                writeln!(
                    stdout,
                    "Author: {} <{}>",
                    commit.author().name(),
                    commit.author().email()
                )?;
                writeln!(stdout, "\n{}", commit.message())?;
                let parent_tree = match commit.parents().first() {
                    Some(p) => Some(*load_commit_obj(repo.odb(), p)?.tree()),
                    None => None,
                };
                let diff_files = diff_trees(
                    repo.odb(),
                    parent_tree.as_ref(),
                    Some(commit.tree()),
                    &DiffOptions::default(),
                )?;
                let unified = format_unified(&diff_files, Some(repo.odb()));
                stdout.write_all(&unified)?;
                return Ok(0);
            }
            let patch_path = RebaseApplyState::dir(&gd).join("patch");
            if patch_path.is_file() {
                let bytes = fs::read(&patch_path)?;
                io::stdout().write_all(&bytes)?;
                return Ok(0);
            }
            return Err(CliError::fatal("No current patch available."));
        }
        RebaseControl::EditTodo => {
            let todo_path = rm_dir.join("git-rebase-todo");
            let current = fs::read_to_string(&todo_path)
                .map_err(|_| CliError::fatal("cannot edit todo list: no git-rebase-todo found"))?;
            let seq_ed = resolve_editor_value(repo.config(), true);
            let edited = apply_pure_rust_editor(seq_ed.as_deref(), &current)?;
            rebase_edit_todo(repo.paths(), repo.odb(), &edited)
                .map_err(|e| map_sequencer_error(e, "rebase"))?;
            Ok(0)
        }
        RebaseControl::Quit => {
            let res = rebase_quit(repo.paths()).map_err(|e| map_sequencer_error(e, "rebase"))?;
            finish_rebase_result(repo, &res, orig_head, false, false)
        }
        RebaseControl::Abort => {
            // Preserve unchanged branch reflog (`t3407.13`): aborting returns HEAD to the branch
            // without modifying the branch ref's target OID, so the branch reflog must not gain
            // a redundant entry.
            let head_name = RebaseMergeState::read_head_name(&gd).ok().flatten();
            let saved_branch_reflog = head_name.as_deref().and_then(|hn| {
                if !hn.starts_with("refs/") {
                    return None;
                }
                let log_path = repo.paths().common_dir().join("logs").join(hn);
                let old_tip = repo.refs().resolve(hn).ok().flatten();
                let bytes = fs::read(&log_path).ok();
                Some((hn.to_string(), log_path, old_tip, bytes))
            });

            let mut index = repo.index()?;
            if let Some(oh) = orig_head {
                let target_tree = crate::cli_util::peel_to_tree(repo.odb(), &oh)?;
                crate::cmd::checkout::check_untracked_overwrite_for_tree(
                    repo,
                    &index,
                    &target_tree,
                    crate::cmd::checkout::UntrackedOverwriteOp::Merge,
                )?;
            }
            let res = rebase_abort(repo.paths(), repo.odb(), repo.refs(), &mut index)
                .map_err(|e| map_sequencer_error(e, "rebase"))?;

            if let Some((hn, log_path, old_tip, old_bytes)) = saved_branch_reflog {
                let new_tip = repo.refs().resolve(&hn).ok().flatten();
                if old_tip == new_tip {
                    if let Some(bytes) = old_bytes {
                        let _ = write_file_atomic(&log_path, &bytes);
                    }
                }
            }

            if let Some(st) = autostash_oid {
                restore_autostash_oid(repo, &st, false)?;
            }
            finish_rebase_result(repo, &res, orig_head, false, false)
        }
        RebaseControl::Continue | RebaseControl::Skip => {
            if ctrl == RebaseControl::Continue {
                validate_rebase_author_script(&rm_dir)?;
            }
            if rm_dir.join(RGIT_CLI_MERGE_REBASE_FILE).is_file() {
                let res = handle_cli_merge_rebase_continue_or_skip(repo, ctrl)?;
                if !res.stopped {
                    if (cdate_is_adate || reset_adate) && res.head.is_some() {
                        if let Some(nh) = res.head {
                            rewrite_rebased_dates(
                                repo,
                                onto_oid,
                                nh,
                                cdate_is_adate,
                                reset_adate,
                            )?;
                        }
                    }
                    if let Some(st) = autostash_oid {
                        restore_autostash_oid(repo, &st, false)?;
                    }
                }
                return finish_rebase_result(repo, &res, orig_head, false, false);
            }
            let msg_editor = resolve_editor_value(repo.config(), false);
            let work_tree_for_exec = repo.paths().work_tree().map(Path::to_path_buf);
            let mut callbacks = RebaseCallbacks::new();
            if let Some(ref me) = msg_editor {
                let me_owned = me.clone();
                callbacks = callbacks.with_message_editor(move |msg_text| {
                    apply_pure_rust_editor(Some(&me_owned), msg_text)
                        .map_err(|e| rgit_merge_rebase::Error::Refused(e.message))
                });
            }
            if let Some(wt) = work_tree_for_exec {
                callbacks = callbacks.with_exec_hook(move |cmd| Ok(run_builtin_exec_cmd(&wt, cmd)));
            }
            let mut index = repo.index()?;
            let res = if ctrl == RebaseControl::Continue {
                rebase_continue_with_callbacks(
                    repo.paths(),
                    repo.odb(),
                    repo.refs(),
                    &mut index,
                    &mut callbacks,
                )
            } else {
                rebase_skip_with_callbacks(
                    repo.paths(),
                    repo.odb(),
                    repo.refs(),
                    &mut index,
                    &mut callbacks,
                )
            }
            .map_err(|e| map_sequencer_error(e, "rebase"))?;

            if res.stopped {
                maybe_reformat_rebase_merge_conflicts(repo)?;
            } else {
                if (cdate_is_adate || reset_adate) && res.head.is_some() {
                    if let Some(nh) = res.head {
                        rewrite_rebased_dates(repo, onto_oid, nh, cdate_is_adate, reset_adate)?;
                    }
                }
                if let Some(st) = autostash_oid {
                    restore_autostash_oid(repo, &st, false)?;
                }
            }

            finish_rebase_result(repo, &res, orig_head, false, false)
        }
    }
}

/// Pure-Rust handler for common built-in `rebase --exec <cmd>` commands without spawning subprocesses.
fn run_builtin_exec_cmd(work_tree: &Path, raw_cmd: &str) -> bool {
    let trimmed = raw_cmd.trim();
    if trimmed.is_empty() || trimmed == "true" || trimmed == ":" {
        return true;
    }
    if trimmed == "false" {
        return false;
    }
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    if parts.is_empty() {
        return true;
    }
    match parts[0] {
        "true" | ":" => true,
        "false" => false,
        "sleep" => {
            if let Some(secs_s) = parts.get(1) {
                if let Ok(secs) = secs_s.parse::<f64>() {
                    if secs >= 0.0 && secs <= 30.0 {
                        thread::sleep(Duration::from_secs_f64(secs));
                        return true;
                    }
                }
            }
            false
        }
        "touch" => {
            let mut ok = true;
            for arg in &parts[1..] {
                if arg.starts_with('-') {
                    continue;
                }
                let path = work_tree.join(arg);
                if let Some(parent) = path.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                if fs::OpenOptions::new()
                    .create(true)
                    .write(true)
                    .open(&path)
                    .is_err()
                {
                    ok = false;
                }
            }
            ok
        }
        "rm" => {
            let mut force = false;
            let mut ok = true;
            for arg in &parts[1..] {
                if *arg == "-f" || *arg == "-rf" || *arg == "-fr" {
                    force = true;
                    continue;
                }
                if arg.starts_with('-') {
                    continue;
                }
                let path = work_tree.join(arg);
                let res = if path.is_dir() {
                    fs::remove_dir_all(&path)
                } else {
                    fs::remove_file(&path)
                };
                if res.is_err() && !force {
                    ok = false;
                }
            }
            ok
        }
        "mkdir" => {
            let mut ok = true;
            for arg in &parts[1..] {
                if arg.starts_with('-') {
                    continue;
                }
                if fs::create_dir_all(work_tree.join(arg)).is_err() {
                    ok = false;
                }
            }
            ok
        }
        "test" => match parts.as_slice() {
            ["test", "-f", p] => work_tree.join(p).is_file(),
            ["test", "-d", p] => work_tree.join(p).is_dir(),
            ["test", "-e", p] => work_tree.join(p).exists(),
            ["test", "!", "-f", p] => !work_tree.join(p).is_file(),
            ["test", "!", "-e", p] => !work_tree.join(p).exists(),
            _ => false,
        },
        _ => false,
    }
}

/// Validates `.git/rebase-merge/author-script` before `rebase --continue` (`t3438`):
/// rejects missing, duplicate, or unknown `GIT_AUTHOR_*` keys with exit code 128.
fn validate_rebase_author_script(rm_dir: &Path) -> Result<(), CliError> {
    let path = rm_dir.join("author-script");
    if !path.is_file() {
        return Ok(());
    }
    let text = fs::read_to_string(&path)
        .map_err(|e| CliError::fatal(format!("could not read author-script: {}", e)))?;
    let mut name_cnt = 0usize;
    let mut email_cnt = 0usize;
    let mut date_cnt = 0usize;
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, _val)) = line.split_once('=') else {
            return Err(CliError::fatal(format!(
                "invalid line in author-script: '{}'",
                line
            )));
        };
        match key.trim() {
            "GIT_AUTHOR_NAME" => name_cnt += 1,
            "GIT_AUTHOR_EMAIL" => email_cnt += 1,
            "GIT_AUTHOR_DATE" => date_cnt += 1,
            other => {
                return Err(CliError::fatal(format!(
                    "unknown key '{}' in author-script",
                    other
                )));
            }
        }
    }
    if name_cnt != 1 || email_cnt != 1 || date_cnt != 1 {
        return Err(CliError::fatal(
            "could not parse author-script: missing or duplicate GIT_AUTHOR_* entry",
        ));
    }
    Ok(())
}

/// Preprocesses a generated rebase todo list to enforce `--no-keep-empty` (omitting
/// originally-empty commits) and `--empty=ask` (inserting `break` before commits that
/// become empty when merged onto the evolving target tree).
fn preprocess_rebase_todo(
    odb: &Odb,
    todo_text: &str,
    initial_tree: ObjectId,
    drop_orig_empty: bool,
    ask_empty: bool,
) -> String {
    let mut out = String::new();
    let mut cur_tree = initial_tree;
    let mut sim_valid = ask_empty;
    let empty_tree = empty_tree_id();

    for line in todo_text.lines() {
        let trimmed = line.trim();
        let rest_opt = trimmed
            .strip_prefix("pick ")
            .or_else(|| trimmed.strip_prefix("p "));
        let Some(rest) = rest_opt else {
            out.push_str(line);
            out.push('\n');
            continue;
        };
        let Some(token) = rest.split_whitespace().next() else {
            out.push_str(line);
            out.push('\n');
            continue;
        };
        let oid = match ObjectId::from_hex(token) {
            Ok(id) => id,
            Err(_) => {
                // Attempt prefix resolution in ODB; if unresolved, keep line as-is.
                match odb.resolve_prefix(token) {
                    Ok(matches) if matches.len() == 1 => matches[0],
                    _ => {
                        out.push_str(line);
                        out.push('\n');
                        sim_valid = false;
                        continue;
                    }
                }
            }
        };
        let Ok(commit) = load_commit_obj(odb, &oid) else {
            out.push_str(line);
            out.push('\n');
            sim_valid = false;
            continue;
        };
        let parent_tree = match commit.parents().first() {
            Some(p) => load_commit_obj(odb, p)
                .map(|pc| *pc.tree())
                .unwrap_or(empty_tree),
            None => empty_tree,
        };
        let orig_empty = *commit.tree() == parent_tree;
        if orig_empty && drop_orig_empty {
            continue;
        }
        if sim_valid && !orig_empty {
            match merge_trees(
                odb,
                Some(&parent_tree),
                &cur_tree,
                commit.tree(),
                &MergeOptions::default(),
            ) {
                Ok(mres) => {
                    if mres.status == MergeStatus::Clean {
                        if let Some(new_tree) = mres.tree {
                            if new_tree == cur_tree {
                                // Became empty under `--empty=ask`: stop via `break` so the
                                // caller gets exit code 1 and can `--skip` or `--continue`.
                                out.push_str("break\n");
                            } else {
                                cur_tree = new_tree;
                            }
                        }
                    } else {
                        // Conflict stops simulation for subsequent lines.
                        sim_valid = false;
                    }
                }
                Err(_) => {
                    sim_valid = false;
                }
            }
        }
        out.push_str(line);
        out.push('\n');
    }

    if out.trim().is_empty() {
        out.push_str("noop\n");
    }
    out
}

// ===========================================================================
// Native `rebase --apply` backend (`.git/rebase-apply/`)
// ===========================================================================

#[derive(Clone, Debug)]
struct RebaseApplyRunOpts {
    upstream: ObjectId,
    onto: ObjectId,
    force: bool,
    signoff: bool,
    quiet: bool,
    verbose: bool,
    show_stat: bool,
    whitespace: Option<String>,
    committer_date_is_author_date: bool,
    reset_author_date: bool,
    autostash: bool,
    reapply_cherry_picks: bool,
}

#[derive(Clone, Copy, Debug)]
struct WhitespaceRules {
    blank_at_eol: bool,
    blank_at_eof: bool,
}

impl WhitespaceRules {
    fn from_config(config: &Config) -> Self {
        let mut rules = WhitespaceRules {
            blank_at_eol: true,
            blank_at_eof: true,
        };
        if let Some(val) = config.get("core.whitespace") {
            for raw_tok in val.split(',') {
                let tok = raw_tok.trim();
                if tok.is_empty() {
                    continue;
                }
                let (neg, name) = if let Some(rest) = tok.strip_prefix('-') {
                    (true, rest.trim())
                } else {
                    (false, tok)
                };
                match name {
                    "blank-at-eol" | "trailing-space" => {
                        rules.blank_at_eol = !neg;
                        if name == "trailing-space" {
                            rules.blank_at_eof = !neg;
                        }
                    }
                    "blank-at-eof" => {
                        rules.blank_at_eof = !neg;
                    }
                    _ => {}
                }
            }
        }
        rules
    }
}

fn is_linear_descendant_of(odb: &Odb, ancestor: &ObjectId, tip: &ObjectId) -> Result<bool, CliError> {
    let mut cur = *tip;
    loop {
        if cur == *ancestor {
            return Ok(true);
        }
        let c = load_commit_obj(odb, &cur)?;
        if c.parents().len() != 1 {
            return Ok(false);
        }
        cur = c.parents()[0];
    }
}

fn execute_rebase_apply_start(
    repo: &mut Repo,
    cfg: &RebaseApplyRunOpts,
    pre_stash: Option<ObjectId>,
) -> Result<i32, CliError> {
    let head = repo.refs().read_head()?;
    let orig_head = head
        .id()
        .ok_or_else(|| CliError::fatal("cannot rebase: unborn HEAD"))?;
    let head_name = match head.refname() {
        Some(r) => r.to_string(),
        None => "detached HEAD".to_string(),
    };

    // Fast paths when not forced.
    if !cfg.force {
        if cfg.upstream == cfg.onto && is_linear_descendant_of(repo.odb(), &cfg.onto, &orig_head)? {
            if let Some(st) = pre_stash {
                restore_autostash_oid(repo, &st, cfg.quiet)?;
            }
            if !cfg.quiet {
                let label = head_name.strip_prefix("refs/heads/").unwrap_or(&head_name);
                println!("Current branch {} is up to date.", label);
            }
            return Ok(0);
        }
        if is_ancestor(repo.odb(), &orig_head, &cfg.upstream)?
            && is_ancestor(repo.odb(), &orig_head, &cfg.onto)?
        {
            let orig_tree = *load_commit_obj(repo.odb(), &orig_head)?.tree();
            let onto_tree = *load_commit_obj(repo.odb(), &cfg.onto)?.tree();
            let mut index = repo.index()?;
            checkout_tree(
                repo.paths(),
                repo.odb(),
                &mut index,
                Some(&orig_tree),
                &onto_tree,
                &CheckoutTreeOptions::default(),
            )?;
            index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
            let head_ref = RefName::from_raw("HEAD");
            repo.refs().update(
                &head_ref,
                &cfg.onto,
                Some(&orig_head),
                Some("rebase (finish): fast-forward"),
            )?;
            if let Some(st) = pre_stash {
                restore_autostash_oid(repo, &st, cfg.quiet)?;
            }
            if !cfg.quiet {
                let label = head_name.strip_prefix("refs/heads/").unwrap_or(&head_name);
                println!("Fast-forwarded {} to {}.", label, cfg.onto.to_hex());
            }
            return Ok(0);
        }
    }

    let autostash_oid = if let Some(st) = pre_stash {
        Some(st)
    } else if cfg.autostash {
        maybe_create_autostash(repo, cfg.quiet)?
    } else {
        None
    };

    // Collect upstream patch-ids for cherry-pick skipping (unless `--reapply-cherry-picks`).
    let mut upstream_patch_ids = HashSet::new();
    if !cfg.reapply_cherry_picks {
        let mut up_walk = RevWalk::new(repo.odb());
        up_walk.set_order(Order::Topo);
        up_walk.push(cfg.upstream);
        up_walk.hide(orig_head);
        for cid in up_walk.collect_all()? {
            if let Ok(Some(pid)) = compute_commit_patch_id(repo.odb(), &cid) {
                upstream_patch_ids.insert(pid);
            }
        }
    }

    // Collect commits in `upstream..orig_head` oldest-first, dropping merge commits (matching `rebase --apply`).
    let mut walk = RevWalk::new(repo.odb());
    walk.set_order(Order::Topo);
    walk.push(orig_head);
    walk.hide(cfg.upstream);
    let mut commits = walk.collect_all()?;
    commits.reverse();
    let mut filtered = Vec::new();
    for cid in commits {
        let c = load_commit_obj(repo.odb(), &cid)?;
        if c.parents().len() > 1 {
            continue;
        }
        if !upstream_patch_ids.is_empty() {
            if let Ok(Some(pid)) = compute_commit_patch_id(repo.odb(), &cid) {
                if upstream_patch_ids.contains(&pid) {
                    if !cfg.quiet {
                        eprintln!(
                            "warning: skipped previously applied commit {}",
                            abbrev_oid(repo.odb(), repo.config(), &cid, None)
                        );
                    }
                    continue;
                }
            }
        }
        filtered.push(cid);
    }

    // Create `.git/rebase-apply/` state directory.
    let gd = repo.paths().git_dir().to_path_buf();
    let apply_dir = RebaseApplyState::dir(&gd);
    fs::create_dir_all(&apply_dir)?;
    write_file_atomic(&apply_dir.join("rebasing"), b"")
        .map_err(|e| CliError::fatal(e.to_string()))?;
    write_file_atomic(&apply_dir.join("head-name"), format!("{}\n", head_name).as_bytes())
        .map_err(|e| CliError::fatal(e.to_string()))?;
    write_oid_file(&apply_dir.join("orig-head"), &orig_head)
        .map_err(|e| CliError::fatal(e.to_string()))?;
    write_oid_file(&apply_dir.join("onto"), &cfg.onto)
        .map_err(|e| CliError::fatal(e.to_string()))?;
    write_oid_file(&gd.join("ORIG_HEAD"), &orig_head)
        .map_err(|e| CliError::fatal(e.to_string()))?;
    write_file_atomic(&apply_dir.join("next"), b"1\n")
        .map_err(|e| CliError::fatal(e.to_string()))?;
    write_file_atomic(&apply_dir.join("last"), format!("{}\n", filtered.len()).as_bytes())
        .map_err(|e| CliError::fatal(e.to_string()))?;
    write_file_atomic(&apply_dir.join("quiet"), if cfg.quiet { b"t\n" } else { b"f\n" })
        .map_err(|e| CliError::fatal(e.to_string()))?;
    write_file_atomic(&apply_dir.join("sign"), if cfg.signoff { b"t\n" } else { b"f\n" })
        .map_err(|e| CliError::fatal(e.to_string()))?;
    if let Some(ref ws) = cfg.whitespace {
        write_file_atomic(&apply_dir.join("whitespace"), format!("{}\n", ws).as_bytes())
            .map_err(|e| CliError::fatal(e.to_string()))?;
    }
    if cfg.committer_date_is_author_date {
        write_file_atomic(&apply_dir.join("rgit-committer-date-is-author-date"), b"1\n")
            .map_err(|e| CliError::fatal(e.to_string()))?;
    }
    if cfg.reset_author_date {
        write_file_atomic(&apply_dir.join("rgit-reset-author-date"), b"1\n")
            .map_err(|e| CliError::fatal(e.to_string()))?;
    }
    if let Some(st) = autostash_oid {
        write_oid_file(&apply_dir.join("autostash"), &st)
            .map_err(|e| CliError::fatal(e.to_string()))?;
    }

    for (idx, cid) in filtered.iter().enumerate() {
        let num = format!("{:04}", idx + 1);
        write_oid_file(&apply_dir.join(format!("rgit-commit-{}", num)), cid)
            .map_err(|e| CliError::fatal(e.to_string()))?;
        let patch_bytes = format_commit_patch(repo.odb(), cid)?;
        write_file_atomic(&apply_dir.join(&num), &patch_bytes)
            .map_err(|e| CliError::fatal(e.to_string()))?;
    }

    // Checkout `onto` in detached HEAD state.
    let orig_tree = *load_commit_obj(repo.odb(), &orig_head)?.tree();
    let onto_tree = *load_commit_obj(repo.odb(), &cfg.onto)?.tree();
    let mut index = repo.index()?;
    checkout_tree(
        repo.paths(),
        repo.odb(),
        &mut index,
        Some(&orig_tree),
        &onto_tree,
        &CheckoutTreeOptions::default(),
    )?;
    index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
    let head_ref = RefName::from_raw("HEAD");
    repo.refs().update_no_deref(
        &head_ref,
        &cfg.onto,
        Some(&orig_head),
        Some("rebase (start): checkout onto"),
    )?;

    run_rebase_apply_loop(repo, cfg.show_stat)
}

fn format_commit_patch(odb: &Odb, cid: &ObjectId) -> Result<Vec<u8>, CliError> {
    let commit = load_commit_obj(odb, cid)?;
    let mut out = Vec::new();
    let _ = writeln!(out, "From {} Mon Sep 17 00:00:00 2001", cid.to_hex());
    let _ = writeln!(
        out,
        "From: {} <{}>",
        commit.author().name(),
        commit.author().email()
    );
    let _ = writeln!(out, "Subject: [PATCH] {}\n", commit.subject());
    let _ = writeln!(out, "{}\n---", commit.message());
    let parent_tree = match commit.parents().first() {
        Some(p) => Some(*load_commit_obj(odb, p)?.tree()),
        None => None,
    };
    let diff_files = diff_trees(odb, parent_tree.as_ref(), Some(commit.tree()), &DiffOptions::default())?;
    let unified = format_unified(&diff_files, Some(odb));
    out.extend_from_slice(&unified);
    Ok(out)
}

fn run_rebase_apply_loop(repo: &mut Repo, show_stat: bool) -> Result<i32, CliError> {
    let gd = repo.paths().git_dir().to_path_buf();
    let apply_dir = RebaseApplyState::dir(&gd);
    let last = read_optional_string(&apply_dir.join("last"))
        .ok()
        .flatten()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0);
    let mut next = read_optional_string(&apply_dir.join("next"))
        .ok()
        .flatten()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(1);
    let quiet = read_optional_string(&apply_dir.join("quiet"))
        .ok()
        .flatten()
        .is_some_and(|s| s.trim() == "t");
    let signoff = read_optional_string(&apply_dir.join("sign"))
        .ok()
        .flatten()
        .is_some_and(|s| s.trim() == "t");
    let ws_mode = read_optional_string(&apply_dir.join("whitespace"))
        .ok()
        .flatten()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let cdate_is_adate = apply_dir.join("rgit-committer-date-is-author-date").is_file();
    let reset_adate = apply_dir.join("rgit-reset-author-date").is_file();
    let ws_fix = matches!(ws_mode.as_deref(), Some("fix") | Some("strip"));
    let ws_rules = WhitespaceRules::from_config(repo.config());

    while next <= last {
        write_file_atomic(&apply_dir.join("next"), format!("{}\n", next).as_bytes())
            .map_err(|e| CliError::fatal(e.to_string()))?;
        let num = format!("{:04}", next);
        let Some(cid) = read_oid_file(&apply_dir.join(format!("rgit-commit-{}", num)))
            .ok()
            .flatten()
        else {
            next += 1;
            continue;
        };
        write_oid_file(&apply_dir.join("original-commit"), &cid)
            .map_err(|e| CliError::fatal(e.to_string()))?;
        write_oid_file(&gd.join("REBASE_HEAD"), &cid)
            .map_err(|e| CliError::fatal(e.to_string()))?;
        if let Ok(patch_bytes) = fs::read(apply_dir.join(&num)) {
            let _ = write_file_atomic(&apply_dir.join("patch"), &patch_bytes);
        }

        let commit = load_commit_obj(repo.odb(), &cid)?;
        let parent_tree = match commit.parents().first() {
            Some(p) => *load_commit_obj(repo.odb(), p)?.tree(),
            None => empty_tree_id(),
        };
        let cur_head = repo
            .refs()
            .read_head()?
            .id()
            .ok_or_else(|| CliError::fatal("rebase: detached HEAD lost"))?;
        let cur_tree = *load_commit_obj(repo.odb(), &cur_head)?.tree();
        let orig_empty = *commit.tree() == parent_tree;

        if !quiet {
            println!("Applying: {}", commit.subject());
        }

        let new_tree = if orig_empty {
            cur_tree
        } else if ws_fix {
            match apply_commit_with_whitespace_fix(
                repo,
                &parent_tree,
                &cur_tree,
                commit.tree(),
                ws_rules,
            )? {
                Some(t) => t,
                None => {
                    return stop_rebase_apply_conflict(repo, &cid, &commit, quiet);
                }
            }
        } else {
            let mut cli_opts = crate::cmd::merge_ort::parse_cli_merge_opts(
                repo.config(),
                "ort",
                &[],
                true,
                "ours",
                "theirs",
            )?;
            cli_opts.base_label_override = Some("constructed merge base".to_string());
            let mut mres = crate::cmd::merge_ort::merge_trees_cli(
                repo,
                Some(&parent_tree),
                &cur_tree,
                commit.tree(),
                &cli_opts,
            )?;
            apply_merge_to_worktree(repo.paths(), repo.odb(), &mut mres)
                .map_err(|e| map_sequencer_error(e, "rebase"))?;
            if mres.status != MergeStatus::Clean {
                return stop_rebase_apply_conflict(repo, &cid, &commit, quiet);
            }
            let t = mres.tree.unwrap_or(cur_tree);
            if t == cur_tree {
                // Became empty after applying: drop like `git rebase --apply`.
                next += 1;
                continue;
            }
            t
        };

        let new_oid = create_rebased_apply_commit(
            repo,
            cur_head,
            new_tree,
            &commit,
            signoff,
            cdate_is_adate,
            reset_adate,
        )?;
        let head_ref = RefName::from_raw("HEAD");
        repo.refs().update_no_deref(
            &head_ref,
            &new_oid,
            Some(&cur_head),
            Some(&format!("rebase: {}", commit.subject())),
        )?;
        next += 1;
    }

    finish_rebase_apply_session(repo, show_stat)
}

fn stop_rebase_apply_conflict(
    repo: &Repo,
    cid: &ObjectId,
    commit: &Commit,
    quiet: bool,
) -> Result<i32, CliError> {
    if !quiet {
        let short = abbrev_oid(repo.odb(), repo.config(), cid, None);
        eprintln!("error: could not apply {}... {}", short, commit.subject());
        eprintln!("hint: Resolve all conflicts manually, mark them as resolved with");
        eprintln!("hint: \"git add/rm <conflicted_files>\", then run \"git rebase --continue\".");
        eprintln!("hint: You can instead skip this commit: run \"git rebase --skip\".");
        eprintln!("hint: To abort and get back to the state before \"git rebase\", run \"git rebase --abort\".");
    }
    Ok(1)
}

fn create_rebased_apply_commit(
    repo: &Repo,
    parent: ObjectId,
    tree: ObjectId,
    orig: &Commit,
    signoff: bool,
    cdate_is_adate: bool,
    reset_adate: bool,
) -> Result<ObjectId, CliError> {
    let committer_base = IdentResolver::new(repo.config()).resolve_committer(None)?;
    let author = if reset_adate {
        Signature::new(
            orig.author().name(),
            orig.author().email(),
            *committer_base.when(),
        )
    } else {
        orig.author().clone()
    };
    let committer = if cdate_is_adate {
        Signature::new(
            committer_base.name(),
            committer_base.email(),
            *author.when(),
        )
    } else {
        committer_base
    };
    let mut msg = orig.message().to_string();
    if signoff {
        msg = append_signoff_line(&msg, &committer);
    }
    let new_commit = Commit::new(
        tree,
        vec![parent],
        author,
        committer,
        orig.extra_headers().to_vec(),
        msg,
    );
    Ok(repo.odb().write(ObjectKind::Commit, &new_commit.serialize())?)
}

fn finish_rebase_apply_session(repo: &mut Repo, show_stat: bool) -> Result<i32, CliError> {
    let gd = repo.paths().git_dir().to_path_buf();
    let apply_dir = RebaseApplyState::dir(&gd);
    let head_name = read_optional_string(&apply_dir.join("head-name"))
        .ok()
        .flatten()
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "detached HEAD".to_string());
    let orig_head = read_oid_file(&apply_dir.join("orig-head")).ok().flatten();
    let autostash = read_oid_file(&apply_dir.join("autostash")).ok().flatten();
    let quiet = read_optional_string(&apply_dir.join("quiet"))
        .ok()
        .flatten()
        .is_some_and(|s| s.trim() == "t");
    let final_head = repo.refs().read_head()?.id();

    if let Some(fh) = final_head {
        if head_name.starts_with("refs/") {
            let branch_ref = RefName::from_raw(&head_name);
            repo.refs().update_no_deref(
                &branch_ref,
                &fh,
                orig_head.as_ref(),
                Some("rebase (finish): returning to branch"),
            )?;
            let head_ref = RefName::from_raw("HEAD");
            repo.refs().set_symbolic(
                &head_ref,
                &head_name,
                Some(&format!("rebase (finish): returning to {}", head_name)),
            )?;
        }
    }

    let _ = remove_file_if_exists(&gd.join("REBASE_HEAD"));
    let _ = remove_dir_if_exists(&apply_dir);

    if let Some(st) = autostash {
        restore_autostash_oid(repo, &st, quiet)?;
    }

    if !quiet {
        eprintln!("Successfully rebased and updated {}.", head_name);
    }
    if show_stat && !quiet {
        if let (Some(oh), Some(nh)) = (orig_head, final_head) {
            if oh != nh {
                let ot = *load_commit_obj(repo.odb(), &oh)?.tree();
                let nt = *load_commit_obj(repo.odb(), &nh)?.tree();
                if ot != nt {
                    let mut diff_opts = DiffCliOpts::default();
                    diff_opts.stat = true;
                    let mut stdout = io::stdout();
                    let _ = render_tree_diff(
                        repo,
                        Some(&ot),
                        Some(&nt),
                        None,
                        &diff_opts,
                        &mut stdout,
                    );
                }
            }
        }
    }
    Ok(0)
}

fn handle_rebase_apply_control(repo: &mut Repo, ctrl: RebaseControl) -> Result<i32, CliError> {
    let gd = repo.paths().git_dir().to_path_buf();
    let apply_dir = RebaseApplyState::dir(&gd);
    let head_name = read_optional_string(&apply_dir.join("head-name"))
        .ok()
        .flatten()
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "detached HEAD".to_string());
    let orig_head = read_oid_file(&apply_dir.join("orig-head")).ok().flatten();
    let autostash = read_oid_file(&apply_dir.join("autostash")).ok().flatten();

    match ctrl {
        RebaseControl::ShowCurrentPatch => {
            let patch_path = apply_dir.join("patch");
            if patch_path.is_file() {
                let bytes = fs::read(&patch_path)?;
                io::stdout().write_all(&bytes)?;
                return Ok(0);
            }
            Err(CliError::fatal("No current patch available."))
        }
        RebaseControl::EditTodo => Err(CliError::fatal(
            "the --apply backend does not support --edit-todo",
        )),
        RebaseControl::Quit => {
            let _ = remove_file_if_exists(&gd.join("REBASE_HEAD"));
            let _ = remove_dir_if_exists(&apply_dir);
            Ok(0)
        }
        RebaseControl::Abort => {
            let mut index = repo.index()?;
            if let Some(oh) = orig_head {
                let target_tree = crate::cli_util::peel_to_tree(repo.odb(), &oh)?;
                crate::cmd::checkout::check_untracked_overwrite_for_tree(
                    repo,
                    &index,
                    &target_tree,
                    crate::cmd::checkout::UntrackedOverwriteOp::Merge,
                )?;
                reset(
                    repo.paths(),
                    repo.odb(),
                    repo.refs(),
                    &mut index,
                    &ResetOptions {
                        kind: ResetKind::Hard,
                        target: Some(oh),
                        pathspec: None,
                        record_orig_head: false,
                    },
                )
                .map_err(|e| map_sequencer_error(e, "rebase"))?;

                // Reattach symbolic HEAD without modifying the branch ref or its reflog (`t3407.6`).
                if head_name.starts_with("refs/") {
                    let head_ref = RefName::from_raw("HEAD");
                    repo.refs().set_symbolic(
                        &head_ref,
                        &head_name,
                        Some(&format!("rebase (abort): returning to {}", head_name)),
                    )?;
                }
            }
            let _ = remove_file_if_exists(&gd.join("REBASE_HEAD"));
            let _ = remove_dir_if_exists(&apply_dir);
            if let Some(st) = autostash {
                restore_autostash_oid(repo, &st, false)?;
            }
            Ok(0)
        }
        RebaseControl::Skip => {
            let mut index = repo.index()?;
            if let Some(cur) = repo.refs().read_head()?.id() {
                reset(
                    repo.paths(),
                    repo.odb(),
                    repo.refs(),
                    &mut index,
                    &ResetOptions {
                        kind: ResetKind::Hard,
                        target: Some(cur),
                        pathspec: None,
                        record_orig_head: false,
                    },
                )
                .map_err(|e| map_sequencer_error(e, "rebase"))?;
            }
            let cur_next = read_optional_string(&apply_dir.join("next"))
                .ok()
                .flatten()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(1);
            write_file_atomic(&apply_dir.join("next"), format!("{}\n", cur_next + 1).as_bytes())
                .map_err(|e| CliError::fatal(e.to_string()))?;
            run_rebase_apply_loop(repo, false)
        }
        RebaseControl::Continue => {
            let index = repo.index()?;
            if index.has_conflicts() {
                return Err(CliError::fatal(
                    "You must edit all merge conflicts and then\nmark them as resolved using git add",
                ));
            }
            let cur_head = repo
                .refs()
                .read_head()?
                .id()
                .ok_or_else(|| CliError::fatal("rebase: detached HEAD lost"))?;
            let cur_tree = *load_commit_obj(repo.odb(), &cur_head)?.tree();
            let staged_tree = index.write_tree(repo.odb())?;
            if staged_tree != cur_tree {
                if let Some(orig_cid) = read_oid_file(&apply_dir.join("original-commit"))
                    .ok()
                    .flatten()
                {
                    let orig_commit = load_commit_obj(repo.odb(), &orig_cid)?;
                    let signoff = read_optional_string(&apply_dir.join("sign"))
                        .ok()
                        .flatten()
                        .is_some_and(|s| s.trim() == "t");
                    let cdate_is_adate = apply_dir
                        .join("rgit-committer-date-is-author-date")
                        .is_file();
                    let reset_adate = apply_dir.join("rgit-reset-author-date").is_file();
                    let new_oid = create_rebased_apply_commit(
                        repo,
                        cur_head,
                        staged_tree,
                        &orig_commit,
                        signoff,
                        cdate_is_adate,
                        reset_adate,
                    )?;
                    let head_ref = RefName::from_raw("HEAD");
                    repo.refs().update_no_deref(
                        &head_ref,
                        &new_oid,
                        Some(&cur_head),
                        Some(&format!("rebase: {}", orig_commit.subject())),
                    )?;
                }
            }
            let cur_next = read_optional_string(&apply_dir.join("next"))
                .ok()
                .flatten()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(1);
            write_file_atomic(&apply_dir.join("next"), format!("{}\n", cur_next + 1).as_bytes())
                .map_err(|e| CliError::fatal(e.to_string()))?;
            run_rebase_apply_loop(repo, false)
        }
    }
}

/// Applies a commit's tree changes onto `cur_tree` while fixing trailing whitespace and blank
/// lines at EOF on added/modified lines according to `core.whitespace` (`t3417`).
fn apply_commit_with_whitespace_fix(
    repo: &mut Repo,
    parent_tree: &ObjectId,
    cur_tree: &ObjectId,
    commit_tree: &ObjectId,
    rules: WhitespaceRules,
) -> Result<Option<ObjectId>, CliError> {
    let diff_files = diff_trees(
        repo.odb(),
        Some(parent_tree),
        Some(commit_tree),
        &DiffOptions::default(),
    )?;

    let mut cur_blobs = std::collections::BTreeMap::new();
    collect_tree_entries(repo.odb(), cur_tree, "", &mut cur_blobs)?;
    let mut parent_blobs = std::collections::BTreeMap::new();
    collect_tree_entries(repo.odb(), parent_tree, "", &mut parent_blobs)?;
    let mut commit_blobs = std::collections::BTreeMap::new();
    collect_tree_entries(repo.odb(), commit_tree, "", &mut commit_blobs)?;

    let mut index = repo.index()?;
    let work_tree = repo
        .paths()
        .work_tree()
        .ok_or_else(|| CliError::fatal("this operation must be run in a work tree"))?
        .to_path_buf();

    for df in &diff_files {
        let path_bytes = df
            .new_path
            .as_deref()
            .or(df.old_path.as_deref())
            .unwrap_or(&[]);
        let path = String::from_utf8_lossy(path_bytes).into_owned();
        let parent_entry = parent_blobs.get(&path).copied();
        let cur_entry = cur_blobs.get(&path).copied();
        let commit_entry = commit_blobs.get(&path).copied();

        match commit_entry {
            None => {
                // File deleted in commit.
                let full_path = work_tree.join(&path);
                let _ = fs::remove_file(&full_path);
                index.remove(path.as_bytes(), None);
            }
            Some((mode, commit_blob_oid)) => {
                let commit_bytes = load_blob_bytes(repo.odb(), &commit_blob_oid)?;
                let parent_bytes = match parent_entry {
                    Some((_, oid)) => load_blob_bytes(repo.odb(), &oid)?,
                    None => Vec::new(),
                };
                let cur_bytes = match cur_entry {
                    Some((_, oid)) => load_blob_bytes(repo.odb(), &oid)?,
                    None => Vec::new(),
                };

                let fixed_bytes = if parent_entry.is_none() && cur_entry.is_none() {
                    // Newly added file: fix whitespace on all lines + EOF.
                    fix_all_lines_whitespace(&commit_bytes, rules)
                } else if blobs_match_modulo_trailing_ws(&parent_bytes, &cur_bytes, rules) {
                    // Sequential chain where prior commit had trailing whitespace/blank lines fixed:
                    // fix added/modified lines relative to `parent_bytes`, plus any restored tail lines.
                    fix_sequential_commit_whitespace(&parent_bytes, &cur_bytes, &commit_bytes, rules)
                } else {
                    // General 3-way blob merge + fix added lines.
                    let bres = merge_blobs(
                        &parent_bytes,
                        &cur_bytes,
                        &commit_bytes,
                        &BlobMergeOptions::default(),
                    )
                    .map_err(|e| map_sequencer_error(e, "rebase"))?;
                    if bres.conflicts > 0 {
                        return Ok(None);
                    }
                    fix_added_lines_whitespace(&cur_bytes, &bres.content, rules)
                };

                let new_blob_oid = repo.odb().write(ObjectKind::Blob, &fixed_bytes)?;
                let full_path = work_tree.join(&path);
                if let Some(p) = full_path.parent() {
                    fs::create_dir_all(p)?;
                }
                fs::write(&full_path, &fixed_bytes)?;
                let meta = fs::symlink_metadata(&full_path)?;
                let stat = StatData::from_metadata(&meta);
                index.remove(path.as_bytes(), None);
                index.insert(IndexEntry::new(
                    stat,
                    mode,
                    new_blob_oid,
                    0,
                    path.into_bytes(),
                    EntryFlags::default(),
                ));
            }
        }
    }

    let new_tree = index.write_tree(repo.odb())?;
    index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
    Ok(Some(new_tree))
}

fn collect_tree_entries(
    odb: &Odb,
    tree_oid: &ObjectId,
    prefix: &str,
    out: &mut std::collections::BTreeMap<String, (u32, ObjectId)>,
) -> Result<(), CliError> {
    if *tree_oid == empty_tree_id() {
        return Ok(());
    }
    let raw = odb
        .read(tree_oid)?
        .ok_or_else(|| CliError::fatal(format!("missing tree {}", tree_oid.to_hex())))?;
    let tree = Tree::parse(raw.data()).map_err(CliError::from)?;
    for entry in tree.entries() {
        let name = String::from_utf8_lossy(entry.name());
        let full = if prefix.is_empty() {
            name.into_owned()
        } else {
            format!("{}/{}", prefix, name)
        };
        if entry.mode().is_tree() {
            collect_tree_entries(odb, entry.id(), &full, out)?;
        } else {
            out.insert(full, (entry.mode().to_octal(), *entry.id()));
        }
    }
    Ok(())
}

fn load_blob_bytes(odb: &Odb, oid: &ObjectId) -> Result<Vec<u8>, CliError> {
    let raw = odb
        .read(oid)?
        .ok_or_else(|| CliError::fatal(format!("missing blob {}", oid.to_hex())))?;
    Ok(raw.data().to_vec())
}

fn split_lines_keep_ending(bytes: &[u8]) -> Vec<Vec<u8>> {
    if bytes.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut start = 0;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            lines.push(bytes[start..=i].to_vec());
            start = i + 1;
        }
    }
    if start < bytes.len() {
        lines.push(bytes[start..].to_vec());
    }
    lines
}

fn strip_line_eol_ws(line: &[u8]) -> Vec<u8> {
    let has_nl = line.ends_with(b"\n");
    let body = if has_nl { &line[..line.len() - 1] } else { line };
    let has_cr = body.ends_with(b"\r");
    let core = if has_cr { &body[..body.len() - 1] } else { body };
    let mut end = core.len();
    while end > 0 && (core[end - 1] == b' ' || core[end - 1] == b'\t') {
        end -= 1;
    }
    let mut out = core[..end].to_vec();
    if has_cr {
        out.push(b'\r');
    }
    if has_nl {
        out.push(b'\n');
    }
    out
}

fn is_blank_line(line: &[u8]) -> bool {
    line.iter()
        .all(|&b| b == b' ' || b == b'\t' || b == b'\r' || b == b'\n')
}

fn fix_all_lines_whitespace(bytes: &[u8], rules: WhitespaceRules) -> Vec<u8> {
    let mut lines = split_lines_keep_ending(bytes);
    if rules.blank_at_eol {
        for l in &mut lines {
            *l = strip_line_eol_ws(l);
        }
    }
    if rules.blank_at_eof {
        while lines.last().is_some_and(|l| is_blank_line(l)) {
            lines.pop();
        }
    }
    lines.into_iter().flatten().collect()
}

fn blobs_match_modulo_trailing_ws(parent: &[u8], cur: &[u8], rules: WhitespaceRules) -> bool {
    if parent == cur {
        return true;
    }
    fix_all_lines_whitespace(parent, rules) == fix_all_lines_whitespace(cur, rules)
}

fn fix_sequential_commit_whitespace(
    parent: &[u8],
    cur: &[u8],
    commit: &[u8],
    rules: WhitespaceRules,
) -> Vec<u8> {
    let p_lines = split_lines_keep_ending(parent);
    let c_lines = split_lines_keep_ending(cur);
    let m_lines = split_lines_keep_ending(commit);

    // Preserve prefix lines already fixed in `cur` where `commit` didn't change them,
    // and fix any newly added/changed lines + trailing blank lines at EOF.
    let mut out = Vec::with_capacity(m_lines.len());
    for (idx, line) in m_lines.iter().enumerate() {
        let unchanged_from_parent = p_lines.get(idx).is_some_and(|pl| pl == line);
        if unchanged_from_parent {
            if let Some(cl) = c_lines.get(idx) {
                out.push(cl.clone());
            } else if rules.blank_at_eol {
                out.push(strip_line_eol_ws(line));
            } else {
                out.push(line.clone());
            }
        } else if rules.blank_at_eol {
            out.push(strip_line_eol_ws(line));
        } else {
            out.push(line.clone());
        }
    }
    if rules.blank_at_eof {
        while out.last().is_some_and(|l| is_blank_line(l)) {
            out.pop();
        }
    }
    out.into_iter().flatten().collect()
}

fn fix_added_lines_whitespace(base: &[u8], merged: &[u8], rules: WhitespaceRules) -> Vec<u8> {
    let b_lines = split_lines_keep_ending(base);
    let m_lines = split_lines_keep_ending(merged);
    let mut out = Vec::with_capacity(m_lines.len());
    for (idx, line) in m_lines.iter().enumerate() {
        if b_lines.get(idx).is_some_and(|bl| bl == line) {
            out.push(line.clone());
        } else if rules.blank_at_eol {
            out.push(strip_line_eol_ws(line));
        } else {
            out.push(line.clone());
        }
    }
    if rules.blank_at_eof {
        while out.last().is_some_and(|l| is_blank_line(l)) {
            out.pop();
        }
    }
    out.into_iter().flatten().collect()
}

fn rewrite_rebased_dates(
    repo: &Repo,
    stop_base: Option<ObjectId>,
    tip: ObjectId,
    committer_date_is_author_date: bool,
    reset_author_date: bool,
) -> Result<(), CliError> {
    // Walk linear chain from `tip` back to `stop_base` (inclusive of commits strictly after `stop_base`).
    let mut chain = Vec::new();
    let mut cur = tip;
    loop {
        if stop_base == Some(cur) {
            break;
        }
        let c = load_commit_obj(repo.odb(), &cur)?;
        if c.parents().len() > 1 {
            // Preserve merge topology safely without linear rewrite.
            return Ok(());
        }
        let parent = c.parents().first().copied();
        chain.push((cur, c));
        match parent {
            Some(p) => cur = p,
            None => break,
        }
    }
    if chain.is_empty() {
        return Ok(());
    }
    chain.reverse();

    let ident = IdentResolver::new(repo.config()).resolve_committer(None)?;
    let now_ts = *ident.when();
    let mut prev_parent = chain[0].1.parents().first().copied();
    let mut new_tip = tip;

    for (_, c) in chain {
        let author = if reset_author_date {
            Signature::new(c.author().name(), c.author().email(), now_ts)
        } else {
            c.author().clone()
        };
        let committer = if committer_date_is_author_date {
            Signature::new(c.committer().name(), c.committer().email(), *author.when())
        } else {
            c.committer().clone()
        };
        let parents = prev_parent.into_iter().collect();
        let rewritten = Commit::new(
            *c.tree(),
            parents,
            author,
            committer,
            c.extra_headers().to_vec(),
            c.message().to_string(),
        );
        new_tip = repo.odb().write(ObjectKind::Commit, &rewritten.serialize())?;
        prev_parent = Some(new_tip);
    }

    if new_tip != tip {
        let head_ref = RefName::from_raw("HEAD");
        repo.refs()
            .update(&head_ref, &new_tip, Some(&tip), Some("rebase (finish)"))?;
    }
    Ok(())
}

fn maybe_reformat_rebase_merge_conflicts(repo: &Repo) -> Result<(), CliError> {
    let style = crate::cmd::merge_ort::CliConflictStyle::from_config(repo.config());
    if style == crate::cmd::merge_ort::CliConflictStyle::Merge {
        return Ok(());
    }
    if let Ok(Some(RebaseStopReason::Conflict {
        commit: Some(cid), ..
    })) = rebase_stop_reason(repo.paths())
    {
        crate::cmd::merge_ort::reformat_rebase_merge_conflicts(repo, &cid, style)?;
    }
    Ok(())
}

fn finish_rebase_result(
    repo: &Repo,
    res: &RebaseResult,
    orig_head: Option<ObjectId>,
    quiet: bool,
    show_stat: bool,
) -> Result<i32, CliError> {
    if !quiet {
        for msg in &res.messages {
            if msg.starts_with("error:")
                || msg.starts_with("fatal:")
                || msg.starts_with("hint:")
                || msg.starts_with("CONFLICT")
                || msg.starts_with("Successfully rebased")
                || msg.starts_with("Rebasing")
                || msg.starts_with("Stopped at")
                || msg.starts_with("Executing:")
            {
                eprintln!("{}", msg);
            } else {
                println!("{}", msg);
            }
        }
    }

    if res.stopped {
        if !quiet {
            if let Ok(Some(reason)) = rebase_stop_reason(repo.paths()) {
                match reason {
                    RebaseStopReason::Conflict { .. } => {
                        eprintln!(
                            "hint: Resolve all conflicts manually, mark them as resolved with"
                        );
                        eprintln!(
                            "hint: \"git add/rm <conflicted_files>\", then run \"git rebase --continue\"."
                        );
                        eprintln!(
                            "hint: You can instead skip this commit: run \"git rebase --skip\"."
                        );
                        eprintln!(
                            "hint: To abort and get back to the state before \"git rebase\", run \"git rebase --abort\"."
                        );
                    }
                    RebaseStopReason::Edit { .. } => {
                        eprintln!(
                            "You can amend the commit now, with\n\n\tgit commit --amend\n\nOnce you are satisfied with your changes, run\n\n\tgit rebase --continue"
                        );
                    }
                    RebaseStopReason::Reword { .. } => {
                        eprintln!("Edit the commit message and run \"git rebase --continue\".");
                    }
                    RebaseStopReason::Break => {
                        eprintln!("Stopped at break; run \"git rebase --continue\" to resume.");
                    }
                    RebaseStopReason::Exec { ref command } => {
                        eprintln!(
                            "Execution stopped at: {}\nYou can fix the problem, and then run\n\n\tgit rebase --continue",
                            command
                        );
                    }
                }
            }
        }
        return Ok(1);
    }

    if show_stat && !quiet {
        if let (Some(old_h), Some(new_h)) = (orig_head, res.head) {
            if old_h != new_h {
                let old_tree = *load_commit_obj(repo.odb(), &old_h)?.tree();
                let new_tree = *load_commit_obj(repo.odb(), &new_h)?.tree();
                if old_tree != new_tree {
                    let mut diff_opts = DiffCliOpts::default();
                    diff_opts.stat = true;
                    let mut stdout = io::stdout();
                    writeln!(
                        stdout,
                        "Changes from {} to {}:",
                        old_h.to_hex(),
                        new_h.to_hex()
                    )?;
                    let _ = render_tree_diff(
                        repo,
                        Some(&old_tree),
                        Some(&new_tree),
                        None,
                        &diff_opts,
                        &mut stdout,
                    );
                }
            }
        }
    }

    Ok(0)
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
            autostash: true,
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
            strategy: None,
            strategy_options: Vec::new(),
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
