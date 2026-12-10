//! `cherry-pick` and `revert` CLI subcommand implementation.

use crate::cli_util::{abbrev_oid, peel_to_commit, resolve_rev, CliError, IdentResolver};
use crate::cmd::commit::{
    clean_commit_message_bytes, resolve_cleanup_mode, resolve_comment_char, CleanupMode,
};
use crate::cmd::sequencer::{
    config_bool, expand_dash_rev, find_range_dots, load_commit_obj,
    map_sequencer_error_with_dir, run_sequencer_with_clean_symlink_retry,
};
use crate::cmd::trailer::{append_signoff_bytes, find_trailer_block_start, TrailerConfig};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_merge_rebase::sequencer::state::{
    clear_operation_pseudorefs, read_merge_msg, read_oid_file, remove_file_if_exists,
    write_file_atomic, write_merge_msg, write_oid_file, SequencerState,
};
use rgit_merge_rebase::{
    cherry_pick_abort, cherry_pick_continue_with_callbacks, cherry_pick_quit,
    cherry_pick_skip_with_callbacks, cherry_pick_with_callbacks, revert_abort,
    revert_continue_with_callbacks, revert_quit, revert_skip_with_callbacks, revert_with_callbacks,
    CherryPickOptions, RevertOptions, SequencerCallbacks, SequencerResult, SequencerStatus,
    TodoCommand,
};
use rgit_object::{Commit, ObjectId, ObjectKind, Timestamp};
use rgit_refs_config::{Config, Head, RefName};
use rgit_revwalk_diff::{
    diff_trees, format_shortstat, merge_base_all, timestamp_to_civil, DiffOptions, Order, RevWalk,
};
use std::fs;
use std::io::{self, Read};
use std::path::Path;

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

/// Builds the sequencer editor callbacks. The editor is resolved lazily only when the engine
/// actually requests a message (i.e. `options.edit == Some(true)`), so non-editing commands never
/// fail on a dumb terminal. `cmd::exec` remains the single editor resolver.
fn sequencer_callbacks<'a>(repo: &Repo, gd: &Path) -> SequencerCallbacks<'a> {
    let cfg = repo.config().clone();
    let ctx = crate::cmd::exec::EditorContext::for_repo(repo);
    let git_dir = gd.to_path_buf();
    SequencerCallbacks::new().with_message_editor(move |draft| {
        let ed = crate::cmd::exec::resolve_editor(&cfg).map_err(|e| {
            rgit_merge_rebase::Error::Editor(format!(
                "error: {}\nPlease supply the message using either -m or -F option.",
                e.message
            ))
        })?;
        crate::cmd::exec::edit_text_in_context(&ed, draft, &git_dir, "COMMIT_EDITMSG", &ctx)
            .map_err(|e| {
                rgit_merge_rebase::Error::Editor(format!(
                    "error: {}\nPlease supply the message using either -m or -F option.",
                    e.message
                ))
            })
    })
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

pub(crate) fn cmd_cherry_pick_or_revert(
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
    let mut cleanup: Option<String> = None;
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
                cleanup = Some(val.clone());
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
                cleanup = Some(other["--cleanup=".len()..].to_string());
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

            // If the user already committed the resolved conflict (removing `CHERRY_PICK_HEAD` /
            // `REVERT_HEAD` and advancing `HEAD` past `sequencer/abort-safety`) while a sequencer
            // todo remains, `--skip` must refuse with Git 2.39.5's exact advice (`t3510` #13).
            // Preserve `t3510` #16 where a failed pick never moved `HEAD` (`HEAD == abort-safety`
            // or `abort-safety` is absent).
            if ctrl == SeqControl::Skip {
                if let Some(err) = check_nothing_to_skip(&repo, &gd, is_revert, cmd_name)? {
                    return Err(err);
                }
            }
        }

        let mut index = repo.index()?;
        let mut callbacks = sequencer_callbacks(&repo, &gd);
        let res = match (is_revert, ctrl) {
            (false, SeqControl::Continue) => cherry_pick_continue_with_callbacks(
                repo.paths(),
                repo.odb(),
                repo.refs(),
                &mut index,
                &mut callbacks,
            ),
            (false, SeqControl::Abort) => {
                cherry_pick_abort(repo.paths(), repo.odb(), repo.refs(), &mut index)
            }
            (false, SeqControl::Skip) => cherry_pick_skip_with_callbacks(
                repo.paths(),
                repo.odb(),
                repo.refs(),
                &mut index,
                &mut callbacks,
            ),
            (false, SeqControl::Quit) => cherry_pick_quit(repo.paths()),
            (true, SeqControl::Continue) => revert_continue_with_callbacks(
                repo.paths(),
                repo.odb(),
                repo.refs(),
                &mut index,
                &mut callbacks,
            ),
            (true, SeqControl::Abort) => {
                revert_abort(repo.paths(), repo.odb(), repo.refs(), &mut index)
            }
            (true, SeqControl::Skip) => revert_skip_with_callbacks(
                repo.paths(),
                repo.odb(),
                repo.refs(),
                &mut index,
                &mut callbacks,
            ),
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

    let mut callbacks = sequencer_callbacks(&repo, &gd);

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
            edit,
            fast_forward,
            strategy: strategy.clone(),
            strategy_options: strategy_options.clone(),
        };
        let mut res = run_sequencer_with_clean_symlink_retry(&repo, &mut index, |idx| {
            cherry_pick_with_callbacks(
                repo.paths(),
                repo.odb(),
                repo.refs(),
                idx,
                &commits,
                &cp_opts,
                &mut callbacks,
            )
        })
        .map_err(|e| map_sequencer_error_with_dir(e, cmd_name, Some(&gd)))?;

        while res.status == SequencerStatus::Empty {
            if SequencerState::exists(&gd) {
                res = cherry_pick_skip_with_callbacks(
                    repo.paths(),
                    repo.odb(),
                    repo.refs(),
                    &mut index,
                    &mut callbacks,
                )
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
        return finish_sequencer_result(&repo, &res, cmd_name, no_commit, strategy.as_deref());
    }

    if is_revert {
        let rv_opts = RevertOptions {
            mainline,
            no_commit,
            signoff,
            allow_empty,
            keep_redundant_commits,
            edit,
            strategy: strategy.clone(),
            strategy_options: strategy_options.clone(),
        };
        let res = match run_sequencer_with_clean_symlink_retry(&repo, &mut index, |idx| {
            revert_with_callbacks(
                repo.paths(),
                repo.odb(),
                repo.refs(),
                idx,
                &commits,
                &rv_opts,
                &mut callbacks,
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
        record_sequencer_stopped_marker(&gd, &res);

        // Apply `--reference` formatting if requested and commit(s) were created or MERGE_MSG written.
        if reference {
            apply_revert_reference_formatting(&repo, &commits, &res, no_commit, mainline, signoff)?;
        }

        return finish_sequencer_result(&repo, &res, cmd_name, no_commit, strategy.as_deref());
    }

    let cleanup_mode = resolve_cleanup_mode(repo.config(), cleanup.as_deref())?;
    let cp_opts = CherryPickOptions {
        mainline,
        no_commit,
        signoff,
        record_origin,
        allow_empty,
        allow_empty_message,
        keep_redundant_commits,
        edit,
        fast_forward,
        strategy: strategy.clone(),
        strategy_options: strategy_options.clone(),
    };
    let mut res = match run_sequencer_with_clean_symlink_retry(&repo, &mut index, |idx| {
        cherry_pick_with_callbacks(
            repo.paths(),
            repo.odb(),
            repo.refs(),
            idx,
            &commits,
            &cp_opts,
            &mut callbacks,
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
    record_sequencer_stopped_marker(&gd, &res);

    if record_origin
        || signoff
        || cleanup.is_some()
        || repo.config().get("commit.cleanup").is_some()
    {
        apply_cherry_pick_message_formatting(
            &repo,
            &commits,
            &mut res,
            no_commit,
            record_origin,
            signoff,
            cleanup_mode,
            edit,
        )?;
    }

    finish_sequencer_result(&repo, &res, cmd_name, no_commit, strategy.as_deref())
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

/// Checks whether `--skip` has nothing to skip because the user manually committed the stopped
/// step (removing `CHERRY_PICK_HEAD` / `REVERT_HEAD` and advancing `HEAD` past `abort-safety`)
/// while `.git/sequencer/todo` still has remaining items for this action (`t3510` #13).
fn check_nothing_to_skip(
    repo: &Repo,
    gd: &Path,
    is_revert: bool,
    cmd_name: &str,
) -> Result<Option<CliError>, CliError> {
    if gd.join("CHERRY_PICK_HEAD").is_file() || gd.join("REVERT_HEAD").is_file() {
        return Ok(None);
    }
    if !SequencerState::exists(gd) {
        return Ok(None);
    }
    let expected_cmd = if is_revert {
        TodoCommand::Revert
    } else {
        TodoCommand::Pick
    };
    let matches_action = SequencerState::read_todo(gd)
        .ok()
        .and_then(|items| items.into_iter().find(|it| it.command.is_actionable()))
        .is_some_and(|it| it.command == expected_cmd);
    if !matches_action {
        return Ok(None);
    }
    let safety = SequencerState::read_abort_safety(gd).ok().flatten();
    let cur_head = repo.refs().read_head()?.id();
    if safety.is_some() && cur_head != safety {
        let mut msg = String::from("error: there is nothing to skip\n");
        if config_bool(repo.config(), "advice.resolveConflict", true) {
            msg.push_str(&format!(
                "hint: have you committed already?\nhint: try \"git {} --continue\"\n",
                cmd_name
            ));
        }
        msg.push_str(&format!("fatal: {} failed", cmd_name));
        return Ok(Some(CliError::new(128, msg)));
    }
    Ok(None)
}

fn append_cherry_picked_from_bytes(
    msg: &[u8],
    commit_id: &ObjectId,
    cfg: &TrailerConfig,
) -> Vec<u8> {
    let line = format!("(cherry picked from commit {})", commit_id.to_hex());
    let trimmed = msg.strip_suffix(b"\n").unwrap_or(msg);
    let lines: Vec<&[u8]> = if msg.is_empty() {
        Vec::new()
    } else {
        trimmed
            .split(|&b| b == b'\n')
            .map(|l| l.strip_suffix(b"\r").unwrap_or(l))
            .collect()
    };
    let is_effectively_empty = lines
        .iter()
        .all(|l| l.iter().all(|b| b.is_ascii_whitespace()));
    if is_effectively_empty {
        let mut out = line.into_bytes();
        out.push(b'\n');
        return out;
    }

    let has_trailer_block = find_trailer_block_start(&lines, cfg).is_some();
    let mut out = msg.to_vec();
    while out.ends_with(b"\n\n") {
        out.pop();
    }
    if !out.ends_with(b"\n") {
        out.push(b'\n');
    }
    if !has_trailer_block {
        out.push(b'\n');
    }
    out.extend_from_slice(line.as_bytes());
    out.push(b'\n');
    out
}

/// Formats a cherry-pick commit message using `repo.config()` (including `-c` overrides) for
/// `commit.cleanup` / `--cleanup`, `core.commentChar`, and `trailer.*` configuration (`t3511`).
fn format_cherry_pick_message(
    raw_msg: &str,
    orig_oid: &ObjectId,
    record_origin: bool,
    signoff: bool,
    sob_line: Option<&str>,
    cleanup_mode: CleanupMode,
    edit: Option<bool>,
    config: &Config,
) -> Result<String, CliError> {
    if !record_origin && !signoff {
        if cleanup_mode == CleanupMode::Default {
            return Ok(raw_msg.to_string());
        }
        let comment_char = resolve_comment_char(
            config,
            raw_msg.as_bytes(),
            matches!(cleanup_mode, CleanupMode::Strip | CleanupMode::Scissors),
        )?;
        let cleaned = clean_commit_message_bytes(raw_msg.as_bytes(), cleanup_mode, comment_char);
        return Ok(String::from_utf8_lossy(&cleaned).into_owned());
    }

    let effective = match cleanup_mode {
        CleanupMode::Default => {
            if edit == Some(true) {
                CleanupMode::Strip
            } else {
                CleanupMode::Whitespace
            }
        }
        other => other,
    };
    let trailer_cfg = TrailerConfig::from_config(config);
    let comment_char = resolve_comment_char(
        config,
        raw_msg.as_bytes(),
        matches!(effective, CleanupMode::Strip | CleanupMode::Scissors),
    )?;
    let mut buf = clean_commit_message_bytes(raw_msg.as_bytes(), effective, comment_char);
    if record_origin {
        buf = append_cherry_picked_from_bytes(&buf, orig_oid, &trailer_cfg);
    }
    if signoff {
        if let Some(sob) = sob_line {
            buf = append_signoff_bytes(&buf, sob, &trailer_cfg, false);
        }
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

/// Splits an existing `MERGE_MSG` into `(body, conflicts_footer)` so conflict footers written by
/// the sequencer (`\n<comment_char> Conflicts:\n...`) are preserved when reformatting the body.
fn split_merge_msg_conflicts_footer(msg: &str) -> (&str, &str) {
    let bytes = msg.as_bytes();
    let mut pos = 0;
    while let Some(rel) = msg[pos..].find(" Conflicts:\n") {
        let abs = pos + rel;
        if abs >= 2 && bytes[abs - 2] == b'\n' {
            let cc = bytes[abs - 1];
            let footer_start = abs - 1;
            let tail = &msg[footer_start..];
            if tail
                .lines()
                .all(|l| l.as_bytes().first().copied() == Some(cc))
            {
                return (&msg[..footer_start], tail);
            }
        }
        pos = abs + 1;
    }
    (msg, "")
}

#[allow(clippy::too_many_arguments)]
fn apply_cherry_pick_message_formatting(
    repo: &Repo,
    commits: &[ObjectId],
    res: &mut SequencerResult,
    no_commit: bool,
    record_origin: bool,
    signoff: bool,
    cleanup_mode: CleanupMode,
    edit: Option<bool>,
) -> Result<(), CliError> {
    let gd = repo.paths().git_dir();
    let sob_line = if signoff {
        let ident = IdentResolver::new(repo.config()).resolve_committer(None)?;
        Some(format!("Signed-off-by: {} <{}>", ident.name(), ident.email()))
    } else {
        None
    };

    if no_commit {
        if res.status == SequencerStatus::Completed && commits.len() == 1 {
            let orig_oid = &commits[0];
            let orig_c = load_commit_obj(repo.odb(), orig_oid)?;
            let desired = format_cherry_pick_message(
                orig_c.message(),
                orig_oid,
                record_origin,
                signoff,
                sob_line.as_deref(),
                cleanup_mode,
                edit,
                repo.config(),
            )?;
            let current = read_merge_msg(gd).ok().flatten();
            if current.as_deref() != Some(desired.as_str()) {
                write_merge_msg(gd, &desired).map_err(|e| CliError::fatal(e.to_string()))?;
            }
        }
        return Ok(());
    }

    // Rewrite any newly created cherry-pick commits whose message differs from the CLI-formatted
    // message (e.g., due to `-c trailer.<name>.*`, `-c commit.cleanup=...`, or `--cleanup=...`).
    // When `-e` is active, the engine already committed the editor's text; rewriting here would
    // discard the user's edit.
    if edit != Some(true) && !res.commits.is_empty() && res.commits.len() <= commits.len() {
        let mut desired_msgs = Vec::with_capacity(res.commits.len());
        let mut any_changed = false;
        for (orig_oid, created_oid) in commits.iter().zip(res.commits.iter()) {
            let orig_c = load_commit_obj(repo.odb(), orig_oid)?;
            let old_c = load_commit_obj(repo.odb(), created_oid)?;
            let desired = format_cherry_pick_message(
                orig_c.message(),
                orig_oid,
                record_origin,
                signoff,
                sob_line.as_deref(),
                cleanup_mode,
                edit,
                repo.config(),
            )?;
            if old_c.message() != desired {
                any_changed = true;
            }
            desired_msgs.push(desired);
        }

        if any_changed {
            let mut parent_oid = {
                let first_c = load_commit_obj(repo.odb(), &res.commits[0])?;
                first_c.parents().first().copied()
            };
            let old_head = res.head;
            let mut new_commits = Vec::with_capacity(res.commits.len());
            let mut new_head = None;
            for (created_oid, desired_msg) in res.commits.iter().zip(desired_msgs.into_iter()) {
                let old_c = load_commit_obj(repo.odb(), created_oid)?;
                let parents = parent_oid.into_iter().collect();
                let rewritten = Commit::new(
                    *old_c.tree(),
                    parents,
                    old_c.author().clone(),
                    old_c.committer().clone(),
                    old_c.extra_headers().to_vec(),
                    desired_msg,
                );
                let new_oid = repo.odb().write(ObjectKind::Commit, &rewritten.serialize())?;
                parent_oid = Some(new_oid);
                new_head = Some(new_oid);
                new_commits.push(new_oid);
            }
            if let Some(nh) = new_head {
                let head_ref = RefName::from_raw("HEAD");
                let subj = load_commit_obj(repo.odb(), &nh)?.subject();
                repo.refs().update(
                    &head_ref,
                    &nh,
                    old_head.as_ref(),
                    Some(&format!("cherry-pick: {}", subj)),
                )?;
                if SequencerState::exists(gd)
                    && SequencerState::read_abort_safety(gd).ok().flatten() == old_head
                {
                    let _ = SequencerState::write_abort_safety(gd, &nh);
                }
                res.commits = new_commits;
                res.head = Some(nh);
            }
        }
    }

    // If the cherry-pick stopped on a conflict or empty commit, update `MERGE_MSG` while
    // preserving any `<comment_char> Conflicts:` footer.
    if matches!(
        res.status,
        SequencerStatus::Conflicts | SequencerStatus::Empty
    ) {
        if let Some(stopped_oid) = res.stopped_commit {
            if let Ok(Some(existing)) = read_merge_msg(gd) {
                let orig_c = load_commit_obj(repo.odb(), &stopped_oid)?;
                let desired_body = format_cherry_pick_message(
                    orig_c.message(),
                    &stopped_oid,
                    record_origin,
                    signoff,
                    sob_line.as_deref(),
                    cleanup_mode,
                    edit,
                    repo.config(),
                )?;
                let (cur_body, conflicts_footer) = split_merge_msg_conflicts_footer(&existing);
                let desired = if conflicts_footer.is_empty() {
                    desired_body
                } else {
                    let mut out = desired_body;
                    if !out.is_empty() && !out.ends_with('\n') {
                        out.push('\n');
                    }
                    out.push('\n');
                    out.push_str(conflicts_footer);
                    out
                };
                if cur_body != desired && existing != desired {
                    write_merge_msg(gd, &desired).map_err(|e| CliError::fatal(e.to_string()))?;
                }
            }
        }
    }

    Ok(())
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
            let sob = format!("Signed-off-by: {} <{}>", ident.name(), ident.email());
            let trailer_cfg = TrailerConfig::from_config(repo.config());
            let signed = append_signoff_bytes(msg.as_bytes(), &sob, &trailer_cfg, false);
            msg = String::from_utf8_lossy(&signed).into_owned();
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn v(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    fn make_test_repo(label: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit-cli-cp-test-{}-{}-{}",
            std::process::id(),
            label,
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        let gd = dir.join(".git");
        fs::create_dir_all(gd.join("objects/pack")).unwrap();
        fs::create_dir_all(gd.join("refs/heads")).unwrap();
        fs::create_dir_all(gd.join("refs/tags")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            gd.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n\
             [user]\n\tname = Test User\n\temail = test@example.com\n",
        )
        .unwrap();
        dir
    }

    fn opts_for(dir: &Path) -> GlobalOpts {
        GlobalOpts {
            git_dir: Some(dir.join(".git")),
            work_tree: Some(dir.to_path_buf()),
            ..GlobalOpts::default()
        }
    }

    fn opts_with_cfg(dir: &Path, overrides: &[(&str, &str)]) -> GlobalOpts {
        GlobalOpts {
            git_dir: Some(dir.join(".git")),
            work_tree: Some(dir.to_path_buf()),
            config_overrides: overrides
                .iter()
                .map(|(k, val)| ((*k).to_string(), Some((*val).to_string())))
                .collect(),
            ..GlobalOpts::default()
        }
    }

    fn commit_file(opts: &GlobalOpts, dir: &Path, name: &str, content: &str, msg: &str) -> ObjectId {
        let p = dir.join(name);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&p, content).unwrap();
        assert_eq!(
            crate::cmd::worktree::run(opts, "add", &v(&[name])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(opts, "commit", &v(&["-m", msg])).unwrap(),
            0
        );
        let repo = Repo::open(opts).unwrap();
        repo.refs().resolve("HEAD").unwrap().unwrap()
    }

    fn head_commit(opts: &GlobalOpts) -> Commit {
        let repo = Repo::open(opts).unwrap();
        let oid = repo.refs().resolve("HEAD").unwrap().unwrap();
        load_commit_obj(repo.odb(), &oid).unwrap()
    }

    #[test]
    fn cherry_pick_skip_advice_after_manual_commit_and_unmoved_head_skip() {
        let root = make_test_repo("skip-advice");
        let opts = opts_for(&root);

        let base = commit_file(&opts, &root, "foo", "a\n", "initial");
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["-b", "side"])).unwrap(),
            0
        );
        let _c1 = commit_file(&opts, &root, "foo", "b\n", "first pick");
        let c2 = commit_file(&opts, &root, "foo", "c\n", "second pick");
        let c3 = commit_file(&opts, &root, "bar", "d\n", "third pick");

        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["main"])).unwrap(),
            0
        );
        let _main_conflict = commit_file(&opts, &root, "foo", "main-diff\n", "main change");

        // Multi-commit cherry-pick stops on conflict for `_c1`.
        let range = format!("{}..{}", base.to_hex(), c3.to_hex());
        assert_eq!(
            cmd_cherry_pick_or_revert(&opts, &v(&[&range]), false).unwrap(),
            1
        );
        let gd = root.join(".git");
        assert!(gd.join("CHERRY_PICK_HEAD").is_file());
        assert!(SequencerState::exists(&gd));

        // Manually resolve and commit (removes CHERRY_PICK_HEAD and moves HEAD past abort-safety).
        fs::write(root.join("foo"), "resolved\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-a", "-m", "manual resolution"]))
                .unwrap(),
            0
        );
        assert!(!gd.join("CHERRY_PICK_HEAD").is_file());
        assert!(SequencerState::exists(&gd));

        // `--skip` must fail with Git 2.39.5's exact advice (`t3510` #13).
        let err = cmd_cherry_pick_or_revert(&opts, &v(&["--skip"]), false).unwrap_err();
        assert_eq!(err.code, 128);
        assert_eq!(
            err.message,
            "error: there is nothing to skip\n\
             hint: have you committed already?\n\
             hint: try \"git cherry-pick --continue\"\n\
             fatal: cherry-pick failed"
        );

        // If HEAD == abort-safety (e.g., stopped before creating CHERRY_PICK_HEAD as in t3510 #16),
        // `check_nothing_to_skip` must allow `--skip` to proceed.
        let repo = Repo::open(&opts).unwrap();
        let cur_head = repo.refs().read_head().unwrap().id().unwrap();
        SequencerState::write_abort_safety(&gd, &cur_head).unwrap();
        assert!(
            check_nothing_to_skip(&repo, &gd, false, "cherry-pick")
                .unwrap()
                .is_none()
        );

        // Verify `c2` is still reachable and clean up.
        let _ = c2;
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cherry_pick_signoff_recognizes_trailer_config_and_trailing_dedup() {
        let root = make_test_repo("trailer-cfg");
        let opts = opts_for(&root);

        let base = commit_file(&opts, &root, "foo", "a\n", "initial");
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["-b", "side"])).unwrap(),
            0
        );
        let broken_footer_msg = "base: commit message\n\n\
            OneWordBodyThatsNotA-S-o-B\n\n\
            This is not recognized as a footer because Myfooter is not a recognized token.\n\
            Myfooter: A.U. Thor <author@example.com>\n";
        let broken_oid = commit_file(&opts, &root, "foo", "b\n", broken_footer_msg);

        // Without trailer config: inserts blank line before Signed-off-by (`t3511` #4).
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["main"])).unwrap(),
            0
        );
        assert_eq!(
            cmd_cherry_pick_or_revert(&opts, &v(&["-s", &broken_oid.to_hex()]), false).unwrap(),
            0
        );
        assert_eq!(
            head_commit(&opts).message(),
            format!(
                "{}\nSigned-off-by: Test User <test@example.com>\n",
                broken_footer_msg
            )
        );

        // With `-c trailer.Myfooter.ifexists=add`: recognizes Myfooter as footer, NO blank line (`t3511` #5).
        assert_eq!(
            crate::cmd::merge::run(&opts, "reset", &v(&["--hard", &base.to_hex()])).unwrap(),
            0
        );
        let cfg_opts = opts_with_cfg(&root, &[("trailer.Myfooter.ifexists", "add")]);
        assert_eq!(
            cmd_cherry_pick_or_revert(&cfg_opts, &v(&["-s", &broken_oid.to_hex()]), false)
                .unwrap(),
            0
        );
        assert_eq!(
            head_commit(&opts).message(),
            format!(
                "{}Signed-off-by: Test User <test@example.com>\n",
                broken_footer_msg
            )
        );

        // Unit-test trailing vs non-trailing SOB deduplication and `-x -s` adjacency breaking.
        let repo = Repo::open(&opts).unwrap();
        let sob = "Signed-off-by: Test User <test@example.com>";
        let non_trailing = format!(
            "subj\n\nbody\n\n{}\nSigned-off-by: Other <o@example.com>\n",
            sob
        );
        let out_non_trailing = format_cherry_pick_message(
            &non_trailing,
            &broken_oid,
            false,
            true,
            Some(sob),
            CleanupMode::Default,
            None,
            repo.config(),
        )
        .unwrap();
        assert_eq!(out_non_trailing, format!("{}{}\n", non_trailing, sob));

        let trailing = format!("subj\n\nbody\n\n{}\n", sob);
        let out_trailing_s = format_cherry_pick_message(
            &trailing,
            &broken_oid,
            false,
            true,
            Some(sob),
            CleanupMode::Default,
            None,
            repo.config(),
        )
        .unwrap();
        assert_eq!(out_trailing_s, trailing);

        let out_trailing_xs = format_cherry_pick_message(
            &trailing,
            &broken_oid,
            true,
            true,
            Some(sob),
            CleanupMode::Default,
            None,
            repo.config(),
        )
        .unwrap();
        assert_eq!(
            out_trailing_xs,
            format!(
                "{}(cherry picked from commit {})\n{}\n",
                trailing,
                broken_oid.to_hex(),
                sob
            )
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cherry_pick_x_respects_commit_cleanup_modes() {
        let root = make_test_repo("cleanup-modes");
        let opts = opts_for(&root);

        let base = commit_file(&opts, &root, "foo", "a\n", "initial");
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["-b", "side"])).unwrap(),
            0
        );
        let unclean_msg = "base: commit message\n\n\nleading empty lines\n\n\nconsecutive empty lines\n\n# hash tag comment\n\ntrailing empty lines\n\n\n";
        let verbatim_opts = opts_with_cfg(&root, &[("commit.cleanup", "verbatim")]);
        let unclean_oid = commit_file(&verbatim_opts, &root, "foo", "b\n", unclean_msg);

        // Plain cherry-pick preserves verbatim message (`t3511` #20).
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["main"])).unwrap(),
            0
        );
        assert_eq!(
            cmd_cherry_pick_or_revert(&opts, &v(&[&unclean_oid.to_hex()]), false).unwrap(),
            0
        );
        assert_eq!(head_commit(&opts).message(), unclean_msg);

        // `cherry-pick -x` with default cleanup strips whitespace but keeps `#` comments (`t3511` #21).
        assert_eq!(
            crate::cmd::merge::run(&opts, "reset", &v(&["--hard", &base.to_hex()])).unwrap(),
            0
        );
        assert_eq!(
            cmd_cherry_pick_or_revert(&opts, &v(&["-x", &unclean_oid.to_hex()]), false).unwrap(),
            0
        );
        assert_eq!(
            head_commit(&opts).message(),
            format!(
                "base: commit message\n\nleading empty lines\n\nconsecutive empty lines\n\n# hash tag comment\n\ntrailing empty lines\n\n(cherry picked from commit {})\n",
                unclean_oid.to_hex()
            )
        );

        // `-c commit.cleanup=strip cherry-pick -x` strips `#` comments and cleans whitespace (`t3511` #22).
        assert_eq!(
            crate::cmd::merge::run(&opts, "reset", &v(&["--hard", &base.to_hex()])).unwrap(),
            0
        );
        let strip_opts = opts_with_cfg(&root, &[("commit.cleanup", "strip")]);
        assert_eq!(
            cmd_cherry_pick_or_revert(&strip_opts, &v(&["-x", &unclean_oid.to_hex()]), false)
                .unwrap(),
            0
        );
        assert_eq!(
            head_commit(&opts).message(),
            format!(
                "base: commit message\n\nleading empty lines\n\nconsecutive empty lines\n\ntrailing empty lines\n\n(cherry picked from commit {})\n",
                unclean_oid.to_hex()
            )
        );

        let _ = fs::remove_dir_all(&root);
    }
}

