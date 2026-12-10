//! `rebase` CLI subcommand (merge + apply backends) and the `rebase_after_fetch`
//! composition hook for `pull --rebase`.
//!
//! ## Shared composition primitives
//! - `fork_point_from_reflog` is the single CLI-side collector of `--fork-point`
//!   reflog candidates; it delegates to `rgit_revwalk_diff::fork_point` so the
//!   selection algorithm exists exactly once.
//! - `resolve_refname_for_fork_point` is reused by pull to map a user refspec to
//!   the full reflog ref, avoiding a parallel ref-resolution rule.
//! - `PullRebaseOpts::autostash` is tri-state: `None` follows `rebase.autostash`,
//!   while `Some(false)` / `Some(true)` override it.
//! - `PullRebaseOpts::range_base` is forwarded to both
//!   `RebaseOptions::range_base` (plan resolution) and `RebaseRunContext::range_base`
//!   (replay range) while the fetched tip stays `upstream` for patch-id deduplication.
//! - `validate_cli_rebase_clean_worktree` is exposed to pull for its pre-fetch dirty
//!   rejection.
//! - `--ignore-whitespace` is forwarded to `RebaseOptions::ignore_whitespace` and persisted in
//!   `.git/rebase-merge/rgit-opts`, so `--continue`/`--skip` replay the remaining picks with
//!   the same `-Xignore-space-change` semantics as the start.
//! - A user-authored `break` stops successfully (exit 0) so chained `rebase --continue` runs;
//!   a synthetic `break` inserted by `--empty=ask` is marked with `rgit-empty-ask-break` and
//!   still exits 1 because it requires explicit `--skip`/`--continue`.
//! - External `-s <name>` strategies are resolved via [`crate::cmd::merge_strategy`] before
//!   any autostash or `.git/rebase-merge/` state is written. The CLI merge-rebase loop passes
//!   `[<original-parent>] -- HEAD <pick-oid>` and adopts the helper-owned index/tree directly;
//!   on a non-zero/conflicted result it never re-applies a merge and writes only stop metadata.
//! - `rgit-cli-strategy` / `rgit-cli-strategy-opts` persist the external strategy and `-X`
//!   options so `--continue`/`--skip` replay the remaining picks through the same helper.
//! - Interactive/`-r` rebase attaches `RebaseCallbacks::custom_merge`, which calls the same
//!   [`crate::cmd::merge_strategy::run_replay_strategy`] helper; the library persists
//!   `strategy=` / `strategy_option=` in `.git/rebase-merge/rgit-opts` for `--continue`.

use crate::cli_util::{
    abbrev_oid, apply_smudge_filters_to_worktree, checkout_tree_case_aware,
    config_has_clean_filter, config_has_filter_drivers, load_worktree_attrs_for_filter,
    peel_to_commit, prefetch_commit_tree_blobs, resolve_rev,
    worktree_file_matches_oid_after_clean, CliError, IdentResolver,
};
use crate::cmd::diff::{render_tree_diff, DiffCliOpts};
use crate::cmd::merge_ort::{
    apply_merge_to_worktree_cli, merge_trees_cli, parse_cli_merge_opts,
};
use crate::cmd::exec::{edit_text, edit_text_in_context, run_shell_line, EditorContext};
use crate::cmd::merge_rename::MergeRenameConfig;
use crate::cmd::sequencer::{
    append_signoff_line, config_bool, empty_tree_id, expand_dash_rev, find_range_dots,
    is_rebase_in_progress, load_commit_obj, map_sequencer_error,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{
    status, CheckoutTreeOptions, EntryFlags, Index, IndexEntry, IndexWriteOptions, StatData,
    StatusOptions, StatusState,
};
use rgit_merge_rebase::sequencer::state::{
    clear_operation_pseudorefs, format_conflict_merge_msg, read_merge_msg, read_oid_file,
    read_optional_string, remove_dir_if_exists, remove_file_if_exists, remove_pseudoref,
    strip_merge_msg_comments, write_auto_merge, write_file_atomic, write_merge_msg,
    write_oid_file, write_orig_head, write_pseudoref, AuthorScript, RebaseApplyState,
    RebaseMergeState,
};
use rgit_merge_rebase::{
    apply_merge_to_worktree, compute_commit_patch_id, format_todo, merge_blobs, merge_trees,
    rebase_abort, rebase_continue_with_callbacks, rebase_edit_todo, rebase_quit,
    rebase_skip_with_callbacks, rebase_stop_reason, rebase_with_callbacks, stash_apply,
    stash_drop, stash_push_with_options, stash_store, BlobMergeOptions, CustomMergeRequest,
    MergeOptions, MergeResult, MergeStatus, RebaseCallbacks, RebaseOptions, RebaseResult,
    RebaseStopReason, StashPushOptions, TodoItem,
};
use rgit_object::{Commit, ObjectId, ObjectKind, Signature, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, Head, IgnoreStack, RefName};
use rgit_transport::{ProgramEnv, ProgramIo};
use rgit_revwalk_diff::{
    diff_trees, fork_point, format_unified, is_ancestor, merge_base_all, DiffOptions,
    Order, RevWalk,
};
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::fs;
use std::io::{self, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::rc::Rc;

/// Options passed from [`crate::cmd::pull`]'s `pull --rebase` into [`rebase_after_fetch`].
#[derive(Clone, Debug, Default)]
pub struct PullRebaseOpts {
    /// Preserve/recreate merge topology (`--rebase=merges`).
    pub rebase_merges: bool,
    /// Interactive rebase (`--rebase=interactive`).
    pub interactive: bool,
    /// Tri-state autostash: unset follows `rebase.autostash`, `Some(false)` overrides it,
    /// and `Some(true)` forces stashing (`--autostash` / `--no-autostash`).
    pub autostash: Option<bool>,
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
    /// Optional fork-point range base (pull resolves it from upstream reflog).
    pub range_base: Option<ObjectId>,
    /// Force rebase even when the upstream is an ancestor (`-f`).
    pub force: bool,
}

/// Resolves the effective `--autostash` value for `pull --rebase`.
///
/// Explicit `--autostash` / `--no-autostash` always wins; an unset option follows the
/// `rebase.autostash` configuration (default false). Shared with `pull` so the
/// pre-fetch dirty check and the eventual rebase/merge composition use one rule.
pub(crate) fn resolve_pull_rebase_autostash(config: &Config, explicit: Option<bool>) -> bool {
    explicit.unwrap_or_else(|| config_bool(config, "rebase.autostash", false))
}

/// Rebases the current branch onto `upstream` after a fetch (called by `git pull --rebase`).
pub fn rebase_after_fetch(
    repo: &mut Repo,
    upstream: &ObjectId,
    opts: &PullRebaseOpts,
) -> Result<i32, CliError> {
    let autostash = resolve_pull_rebase_autostash(repo.config(), opts.autostash);
    let config_autosquash = config_bool(repo.config(), "rebase.autosquash", false);
    let config_update_refs = config_bool(repo.config(), "rebase.updaterefs", false);
    let config_stat = config_bool(repo.config(), "rebase.stat", false);

    let rebase_opts = RebaseOptions {
        interactive: opts.interactive,
        autosquash: false,
        onto: opts.onto,
        upstream: Some(*upstream),
        root: false,
        rebase_merges: opts.rebase_merges,
        force: opts.force,
        fork_point: false,
        whitespace: None,
        ignore_whitespace: opts.strategy_options.iter().any(|o| {
            matches!(
                o.as_str(),
                "ignore-space-change" | "ignore-all-space" | "ignore-whitespace"
            )
        }),
        signoff: false,
        keep_empty: false,
        update_refs: config_update_refs,
        range_base: opts.range_base,
        strategy: opts.strategy.clone(),
        strategy_options: opts.strategy_options.clone(),
    };

    let onto_name = opts.onto.unwrap_or(*upstream).to_hex();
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
        explicit_force_rebase: opts.force,
        onto_name,
        strategy: opts.strategy.clone(),
        strategy_options: opts.strategy_options.clone(),
        range_base: opts.range_base,
        autosquash: opts.interactive && config_autosquash,
        explicit_no_autosquash: false,
        rerere_autoupdate: None,
        reschedule_failed_exec: false,
    };

    execute_rebase_start(repo, &rebase_opts, &cli_ctx)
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
#[cfg_attr(test, allow(dead_code))]
pub(crate) enum RebaseEmptyMode {
    Default,
    Drop,
    Keep,
    Ask,
}

#[derive(Clone, Debug)]
pub(crate) struct RebaseRunContext {
    pub(crate) autostash: bool,
    pub(crate) quiet: bool,
    pub(crate) verbose: bool,
    pub(crate) show_stat: bool,
    pub(crate) committer_date_is_author_date: bool,
    pub(crate) reset_author_date: bool,
    pub(crate) exec_cmds: Vec<String>,
    pub(crate) empty_mode: RebaseEmptyMode,
    pub(crate) reapply_cherry_picks: bool,
    pub(crate) drop_orig_empty: bool,
    pub(crate) ask_empty: bool,
    pub(crate) explicit_interactive: bool,
    pub(crate) explicit_force_rebase: bool,
    pub(crate) onto_name: String,
    pub(crate) strategy: Option<String>,
    pub(crate) strategy_options: Vec<String>,
    pub(crate) range_base: Option<ObjectId>,
    pub(crate) autosquash: bool,
    pub(crate) explicit_no_autosquash: bool,
    pub(crate) rerere_autoupdate: Option<bool>,
    pub(crate) reschedule_failed_exec: bool,
}

pub(crate) fn cmd_rebase(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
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
    let mut reschedule_failed_exec: Option<bool> = None;
    let mut rerere_autoupdate: Option<bool> = None;
    let mut ignore_whitespace = false;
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
                whitespace = Some(parse_rebase_whitespace(val)?);
                i += 2;
            }
            "-C" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `C' requires a value"))?;
                context_lines = Some(parse_context_lines(val)?);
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
                reschedule_failed_exec = Some(true);
                i += 1;
            }
            "--no-reschedule-failed-exec" => {
                reschedule_failed_exec = Some(false);
                i += 1;
            }
            "--rerere-autoupdate" => {
                rerere_autoupdate = Some(true);
                i += 1;
            }
            "--no-rerere-autoupdate" => {
                rerere_autoupdate = Some(false);
                i += 1;
            }
            "--ignore-whitespace" => {
                ignore_whitespace = true;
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
                whitespace = Some(parse_rebase_whitespace(&other["--whitespace=".len()..])?);
                i += 1;
            }
            other if other.starts_with("-C") && other.len() > 2 => {
                let val = &other[2..];
                context_lines = Some(parse_context_lines(val)?);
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
                            context_lines = Some(parse_context_lines(val_str)?);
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
            || reschedule_failed_exec.is_some()
            || rerere_autoupdate.is_some()
            || ignore_whitespace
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
        } else if root && onto_arg.is_none() {
            return Err(CliError::fatal(
                "--root without --onto requires the merge backend",
            ));
        } else if strategy.is_some() {
            Some("--strategy")
        } else if !strategy_options.is_empty() {
            Some("--strategy-option")
        } else if allow_empty_message {
            Some("--allow-empty-message")
        } else if reschedule_failed_exec.is_some() {
            Some("--reschedule-failed-exec")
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
        // Resolve an external strategy before the pre-checkout stash so a missing
        // `git-merge-<name>` helper cannot leave an autostash (or a conflicted pop) behind.
        if let Some(ref name) = strategy {
            if !crate::cmd::merge_strategy::is_builtin_strategy(name) {
                crate::cmd::merge_strategy::require_strategy_program(name)?;
            }
        }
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
        && !rebase_merges
        && !eff_autosquash
        && (!interactive
            || crate::cmd::exec::resolve_sequence_editor_opt(repo.config())
                .as_deref()
                .is_some_and(editor_is_noninteractive_noop))
        && is_strictly_linear_to_root(repo.odb(), &head_id)?
    {
        if !eff_autostash && pre_stash.is_none() {
            let mut index = repo.index()?;
            validate_cli_rebase_clean_worktree(&repo, &mut index)?;
        }
        if interactive {
            let seq_ed = crate::cmd::exec::resolve_sequence_editor_opt(repo.config());
            if let Some(ed) = seq_ed.as_deref() {
                let editor_dir = repo.paths().git_dir().to_path_buf();
                if let Err(err) = edit_text(ed, "", &editor_dir, "git-rebase-todo", Some(&repo)) {
                    if let Some(st) = pre_stash {
                        let _ = restore_autostash_oid(&repo, &st, quiet);
                    }
                    return Err(err);
                }
            }
        }
        if let Some(st) = pre_stash {
            restore_autostash_oid(&repo, &st, quiet)?;
        }
        if !quiet {
            if interactive {
                let head_label = match head_info.refname() {
                    Some(r) => r.to_string(),
                    None => "detached HEAD".to_string(),
                };
                eprintln!("Successfully rebased and updated {}.", head_label);
            } else {
                let label = match head_info.refname() {
                    Some(r) => r.strip_prefix("refs/heads/").unwrap_or(r).to_string(),
                    None => "HEAD".to_string(),
                };
                println!("Current branch {} is up to date.", label);
            }
        }
        return Ok(0);
    }

    // Compute final `(upstream_oid, onto_oid)` incorporating `--keep-base`, `--reapply-cherry-picks`,
    // and `--fork-point` reflog analysis.
    let mut final_upstream_oid = pre_upstream_oid;
    let mut final_onto_oid = pre_onto_oid;
    let mut final_range_base_oid: Option<ObjectId> = None;
    let mut use_lib_fork_point = false;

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
            let fp = fork_point_from_reflog(&repo, up_oid, up_ref.as_deref(), &head_id)?;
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
        let fp = fork_point_from_reflog(&repo, up_oid, up_ref.as_deref(), &head_id)?;
        let eff_onto = final_onto_oid.unwrap_or(up_oid);
        let range_base = fp.unwrap_or(up_oid);
        final_onto_oid = Some(eff_onto);
        final_range_base_oid = Some(range_base);
        // Keep `upstream` (`up_oid`) separate from `range_base` (`fp`) when `fp != up_oid`
        // and `up_oid` is NOT an ancestor of HEAD (`t3400` #21), so patch-id deduplication
        // walks `HEAD..up_oid` while replay walks `fp..HEAD`. When `up_oid` IS an ancestor of
        // HEAD (`t3400` #19), `HEAD..up_oid` is empty anyway and passing `upstream = fp`
        // prevents `rgit-merge-rebase` from treating `same_base` as up-to-date.
        if fp.is_some() && fp != Some(up_oid) && !is_ancestor(repo.odb(), &up_oid, &head_id)? {
            use_lib_fork_point = true;
            final_upstream_oid = Some(up_oid);
        } else {
            final_upstream_oid = Some(range_base);
        }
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

    // In Git 2.39.5, `--onto <onto> --root [<branch>]` uses `<onto>` as the symmetric range
    // limit (`onto...HEAD`): disjoint histories still walk to root while dropping patches
    // already present in `<onto>`, and histories sharing a merge-base stop at the merge-base
    // (`t3421` #44, #50..#55).
    let effective_root = if root && final_onto_oid.is_some() {
        if final_upstream_oid.is_none() {
            final_upstream_oid = final_onto_oid;
        }
        false
    } else {
        root
    };

    // Partial clones may not have the blobs needed to replay onto the target. Prefetch only
    // the immediate trees of the explicit merge-base / final-upstream (and explicit onto)
    // commits, never their parent history: `--reapply-cherry-picks` must fetch the merge-base
    // blob while leaving blobs reachable only through skipped upstream commits missing
    // (`t3402.14`). Without a promisor remote this is a cheap config-only no-op.
    let mut prefetch_tips: Vec<ObjectId> = Vec::new();
    for oid in [final_upstream_oid, final_onto_oid, final_range_base_oid]
        .into_iter()
        .flatten()
    {
        if !prefetch_tips.contains(&oid) {
            prefetch_tips.push(oid);
        }
    }
    prefetch_commit_tree_blobs(&repo, &prefetch_tips)?;

    // Determine user-facing `onto_name` label for `Fast-forwarded <head> to <onto_name>.`
    // and `${GIT_REFLOG_ACTION:-rebase} (start): checkout <onto_name>` reflog entries (`t3406`).
    let default_upstream_ref = if onto_arg.is_none() && upstream_spec.is_none() && !root {
        resolve_default_upstream_with_ref(&repo).ok().map(|(_, r)| r)
    } else {
        None
    };
    let onto_name = if let Some(ref spec) = onto_arg {
        expand_dash_rev(spec).to_string()
    } else if keep_base {
        final_onto_oid
            .map(|o| o.to_hex())
            .unwrap_or_else(|| "HEAD".to_string())
    } else if let Some(ref spec) = upstream_spec {
        expand_dash_rev(spec).to_string()
    } else if let Some(ref up_ref) = default_upstream_ref {
        up_ref
            .strip_prefix("refs/heads/")
            .or_else(|| up_ref.strip_prefix("refs/remotes/"))
            .unwrap_or(up_ref)
            .to_string()
    } else if root {
        "empty root".to_string()
    } else {
        final_onto_oid
            .or(final_upstream_oid)
            .map(|o| o.to_hex())
            .unwrap_or_else(|| "HEAD".to_string())
    };

    // Dispatch apply-backend (`--apply`, `--whitespace`, `-C`) to native `.git/rebase-apply/` engine.
    if has_apply_only_opt {
        let up = match final_upstream_oid {
            Some(id) => id,
            None => resolve_default_upstream_with_ref(&repo)?.0,
        };
        let range_base = final_range_base_oid.unwrap_or(up);
        let onto = final_onto_oid.unwrap_or(up);
        let apply_cfg = RebaseApplyRunOpts {
            upstream: up,
            range_base,
            onto,
            onto_name,
            force: force_rebase
                || signoff
                || whitespace.is_some()
                || committer_date_is_author_date
                || reset_author_date,
            explicit_force_rebase: force_rebase,
            signoff,
            quiet,
            verbose,
            show_stat: eff_show_stat,
            whitespace,
            ignore_whitespace,
            committer_date_is_author_date,
            reset_author_date,
            autostash: eff_autostash && pre_stash.is_none(),
            reapply_cherry_picks: eff_reapply,
            rerere_autoupdate,
        };
        return execute_rebase_apply_start(&mut repo, &apply_cfg, pre_stash);
    }

    if ignore_whitespace {
        strategy_options.push("ignore-space-change".to_string());
    }

    let eff_reschedule_failed_exec = reschedule_failed_exec.unwrap_or_else(|| {
        (interactive || !exec_cmds.is_empty())
            && config_bool(repo.config(), "rebase.reschedulefailedexec", false)
    });

    // Interactive linear no-op fast-forward when `upstream == onto` and HEAD is a strictly
    // linear descendant with no forcing/rewriting flags (`t3421.8`, `t3415.6`). When
    // `upstream != onto` (e.g. `--keep-base` in `t3416.16` / `t3416.17`), let the
    // interactive sequencer build and filter the todo list.
    if interactive
        && !effective_root
        && !force_rebase
        && !signoff
        && !committer_date_is_author_date
        && !reset_author_date
        && exec_cmds.is_empty()
        && !drop_orig_empty
        && !rebase_merges
        && crate::cmd::exec::resolve_sequence_editor_opt(repo.config())
            .as_deref()
            .is_some_and(editor_is_noninteractive_noop)
    {
        let eff_up = final_upstream_oid
            .or_else(|| resolve_default_upstream_with_ref(&repo).ok().map(|(id, _)| id));
        let eff_onto = final_onto_oid.or(eff_up);
        if let (Some(u), Some(o)) = (eff_up, eff_onto) {
            if u == o
                && is_linear_descendant_of(repo.odb(), &o, &head_id)?
                && (!eff_autosquash || !commits_would_autosquash(repo.odb(), &o, &head_id)?)
            {
                if !eff_autostash && pre_stash.is_none() {
                    let mut index = repo.index()?;
                    validate_cli_rebase_clean_worktree(&repo, &mut index)?;
                }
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
        autosquash: false,
        onto: final_onto_oid,
        upstream: if use_lib_fork_point && upstream_spec.is_none() {
            None
        } else {
            final_upstream_oid
        },
        root: effective_root,
        rebase_merges,
        force: force_rebase
            || signoff
            || committer_date_is_author_date
            || reset_author_date
            || reapply_cherry_picks == Some(true),
        fork_point: use_lib_fork_point,
        whitespace,
        ignore_whitespace,
        signoff,
        keep_empty: keep_became_empty,
        update_refs: eff_update_refs,
        range_base: None,
        strategy: strategy.clone(),
        strategy_options: strategy_options.clone(),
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
        explicit_force_rebase: force_rebase,
        onto_name,
        strategy,
        strategy_options,
        range_base: final_range_base_oid,
        autosquash: eff_autosquash,
        explicit_no_autosquash: autosquash == Some(false),
        rerere_autoupdate,
        reschedule_failed_exec: eff_reschedule_failed_exec,
    };

    let code = execute_rebase_start_with_prestash(&mut repo, &rebase_opts, &cli_ctx, pre_stash)?;
    Ok(code)
}

fn parse_context_lines(val: &str) -> Result<usize, CliError> {
    val.parse::<usize>()
        .map_err(|_| CliError::usage("switch `C' expects a numerical value"))
}

fn parse_rebase_whitespace(val: &str) -> Result<String, CliError> {
    match val {
        "nowarn" | "warn" | "fix" | "error" | "error-all" | "strip" => Ok(val.to_string()),
        other => Err(CliError::fatal(format!(
            "Invalid whitespace option: '{}'",
            other
        ))),
    }
}

fn rebase_reflog_action() -> String {
    match std::env::var("GIT_REFLOG_ACTION") {
        Ok(v) if !v.is_empty() => v,
        _ => "rebase".to_string(),
    }
}

fn format_up_to_date_msg(head_name: &str, forced: bool) -> String {
    if let Some(short) = head_name.strip_prefix("refs/heads/") {
        if forced {
            format!("Current branch {} is up to date, rebase forced.", short)
        } else {
            format!("Current branch {} is up to date.", short)
        }
    } else if head_name.starts_with("refs/") {
        if forced {
            format!("Current branch {} is up to date, rebase forced.", head_name)
        } else {
            format!("Current branch {} is up to date.", head_name)
        }
    } else if forced {
        "HEAD is up to date, rebase forced.".to_string()
    } else {
        "HEAD is up to date.".to_string()
    }
}

fn format_fast_forward_head_label(head_name: &str) -> &str {
    if head_name == "detached HEAD" {
        "HEAD"
    } else {
        head_name.strip_prefix("refs/heads/").unwrap_or(head_name)
    }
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

/// Collects `--fork-point` reflog candidates (upstream tip plus the reflog ref's old/new
/// ids, newest-first, deduped, null-skipping) and delegates to the single fork-point
/// algorithm in [`rgit_revwalk_diff::fork_point`].
pub(crate) fn fork_point_from_reflog(
    repo: &Repo,
    upstream_oid: ObjectId,
    reflog_ref: Option<&str>,
    head: &ObjectId,
) -> Result<Option<ObjectId>, CliError> {
    let mut reflog_oids = vec![upstream_oid];
    if let Some(rname) = reflog_ref {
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
    Ok(fork_point(repo.odb(), &reflog_oids, head)?)
}

pub(crate) fn resolve_refname_for_fork_point(repo: &Repo, spec: &str) -> Option<String> {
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

/// True for editor command lines that cannot modify the edited file (`:`, `true`).
///
/// Git still opens the sequence editor for `rebase -i --root` on a linear history, but the
/// resulting todo is an unchanged pick list, so fast-forwarding is observationally identical.
/// A real editor must go through the sequencer so `reword`/`squash`/`fixup` can mutate the todo.
fn editor_is_noninteractive_noop(editor: &str) -> bool {
    let trimmed = editor.trim();
    trimmed == ":" || trimmed == "true"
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
    checkout_tree_case_aware(
        repo,
        &mut index,
        old_tree.as_ref(),
        &target_tree,
        &CheckoutTreeOptions::default(),
    )?;
    index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;

    let action = rebase_reflog_action();
    let head_ref = RefName::from_raw("HEAD");
    if let Some(ref target_ref) = attach_ref {
        repo.refs().set_symbolic(
            &head_ref,
            target_ref,
            Some(&format!("{}: checkout {}", action, branch_spec)),
        )?;
    } else {
        repo.refs().update_no_deref(
            &head_ref,
            &target_oid,
            old_oid.as_ref(),
            Some(&format!("{}: checkout {}", action, branch_spec)),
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

fn can_fast_forward_noop(
    odb: &Odb,
    upstream: &ObjectId,
    onto: &ObjectId,
    orig_head: &ObjectId,
) -> Result<bool, CliError> {
    let bases = merge_base_all(odb, upstream, orig_head)?;
    if bases.len() != 1 || bases[0] != *onto {
        return Ok(false);
    }
    is_linear_descendant_of(odb, onto, orig_head)
}

fn range_has_merge_commits(
    odb: &Odb,
    upstream: Option<ObjectId>,
    orig_head: ObjectId,
) -> Result<bool, CliError> {
    let mut walk = RevWalk::new(odb);
    walk.set_order(Order::Topo);
    walk.push(orig_head);
    if let Some(up) = upstream {
        walk.hide(up);
    }
    for cid in walk.collect_all()? {
        if load_commit_obj(odb, &cid)?.parents().len() > 1 {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(crate) fn rebase_will_write_commits(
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
        let same_merge_base = upstream.is_some_and(|u| {
            can_fast_forward_noop(repo.odb(), &u, &onto_oid, &orig_head).unwrap_or(false)
        });
        if same_merge_base {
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
    // Route non-interactive linear merge-rebase through `merge_trees_cli` +
    // `apply_merge_to_worktree_cli` whenever non-default `MergeRenameConfig`
    // (`merge.renameLimit`, `merge.renames`, `diff.renameLimit`, `diff.renames`),
    // explicit `merge.directoryRenames` configuration, active `GIT_TRACE2_PERF` tracing,
    // configured `filter.<name>.clean`/`.smudge` drivers (`t3400` #30),
    // or explicit `-s`/`-X` merge strategy options apply (`t6429` #10, `t6423` #59).
    let rename_cfg = MergeRenameConfig::from_config(repo.config());
    let has_dir_rename_config = repo.config().get("merge.directoryrenames").is_some();
    let has_trace2_perf = crate::cmd::merge_ort::trace2_perf_enabled();
    let has_filter_drivers = config_has_filter_drivers(repo.config());
    let has_custom_merge_opts = rename_cfg.has_non_default_behavior()
        || has_dir_rename_config
        || has_trace2_perf
        || has_filter_drivers
        || ctx.strategy.is_some()
        || !ctx.strategy_options.is_empty();
    let eff_strategy = ctx.strategy.as_deref().unwrap_or("ort");
    let strategy_is_builtin = crate::cmd::merge_strategy::is_builtin_strategy(eff_strategy);

    // Resolve the strategy program and validate built-in options before creating an
    // autostash or any `.git/rebase-merge/` state, so a missing helper cannot leave
    // worktree/index mutations behind (`t3418.6`, `t3402.11`).
    if has_custom_merge_opts {
        let validation = if !strategy_is_builtin {
            crate::cmd::merge_strategy::require_strategy_program(eff_strategy).map(|_| ())
        } else if eff_strategy != "ours" {
            parse_cli_merge_opts(
                repo.config(),
                eff_strategy,
                &ctx.strategy_options,
                false,
                "HEAD",
                "",
            )
            .map(|_| ())
        } else {
            Ok(())
        };
        if let Err(err) = validation {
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

    if has_custom_merge_opts {
        let eff_up_for_check = if rebase_opts.root {
            None
        } else {
            rebase_opts
                .upstream
                .or_else(|| resolve_default_upstream_with_ref(repo).ok().map(|(id, _)| id))
        };
        let linear_for_cli_merge = !rebase_opts.rebase_merges
            || orig_head_before.is_some_and(|oh| {
                !range_has_merge_commits(repo.odb(), eff_up_for_check, oh).unwrap_or(true)
            });
        if !ctx.explicit_interactive
            && ctx.exec_cmds.is_empty()
            && linear_for_cli_merge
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

    // Fast-forward up-to-date check matching Git 2.39.5 `can_fast_forward()` (`t3432` #186, #188,
    // #216, #218; `t3406` #4): when `onto` equals the unique merge-base of `(upstream, HEAD)`, any
    // `--fork-point` restrict revision (`ctx.range_base`) also equals that merge-base, and `HEAD`
    // is a strictly linear descendant of `onto`, the branch is already up to date (noop with
    // unchanged reflog unless forced).
    if !rebase_opts.interactive && !rebase_opts.rebase_merges && !rebase_opts.root {
        if let Some(orig_head) = orig_head_before {
            let eff_up = rebase_opts
                .upstream
                .or_else(|| resolve_default_upstream_with_ref(repo).ok().map(|(id, _)| id));
            let eff_onto = rebase_opts.onto.or(eff_up);
            if let (Some(u), Some(o)) = (eff_up, eff_onto) {
                let restrict_ok = ctx.range_base.is_none_or(|rb| rb == o);
                if restrict_ok && can_fast_forward_noop(repo.odb(), &u, &o, &orig_head)? {
                    let mut idx = repo.index()?;
                    if let Err(err) = validate_cli_rebase_clean_worktree(repo, &mut idx) {
                        if let Some(st) = autostash_oid {
                            let _ = restore_autostash_oid(repo, &st, ctx.quiet);
                        }
                        return Err(err);
                    }
                    let head = repo.refs().read_head()?;
                    let head_name_str = head.refname().unwrap_or("detached HEAD");
                    if !rebase_opts.force {
                        if let Some(st) = autostash_oid {
                            restore_autostash_oid(repo, &st, ctx.quiet)?;
                        }
                        if !ctx.quiet {
                            println!("{}", format_up_to_date_msg(head_name_str, false));
                        }
                        return Ok(0);
                    } else if ctx.explicit_force_rebase && !ctx.quiet {
                        println!("{}", format_up_to_date_msg(head_name_str, true));
                    }
                }
            }
        }
    }

    let head_before_info = repo.refs().read_head()?;
    let head_name_before = match head_before_info.refname() {
        Some(r) => r.to_string(),
        None => "detached HEAD".to_string(),
    };
    let effective_onto_for_stat = if rebase_opts.root {
        rebase_opts.onto
    } else {
        rebase_opts
            .onto
            .or(rebase_opts.upstream)
            .or_else(|| resolve_default_upstream_with_ref(repo).ok().map(|(id, _)| id))
    };

    let seq_editor = crate::cmd::exec::resolve_sequence_editor_opt(repo.config());
    let msg_editor = crate::cmd::exec::resolve_editor_opt(repo.config());
    let editor_ctx = EditorContext::for_repo(repo);
    let editor_dir = repo.paths().git_dir().to_path_buf();
    let exec_cmds = ctx.exec_cmds.clone();
    let work_tree_for_exec = repo.paths().work_tree().map(Path::to_path_buf);

    let initial_onto_tree = if rebase_opts.root {
        empty_tree_id()
    } else {
        match effective_onto_for_stat {
            Some(oid) => load_commit_obj(repo.odb(), &oid)
                .map(|c| *c.tree())
                .unwrap_or_else(|_| empty_tree_id()),
            None => empty_tree_id(),
        }
    };

    let notes_orig_commits = if rebase_notes_rewrite_enabled(repo) {
        if let Some(oh) = orig_head_before {
            let range_base = if rebase_opts.root {
                None
            } else {
                ctx.range_base
                    .or(rebase_opts.upstream)
                    .or_else(|| resolve_default_upstream_with_ref(repo).ok().map(|(id, _)| id))
            };
            collect_rebase_orig_commits(repo.odb(), range_base, oh)?
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    let config_autosquash = config_bool(repo.config(), "rebase.autosquash", false);
    let orig_order: HashMap<ObjectId, usize> = if rebase_opts.interactive
        && config_autosquash
        && (ctx.autosquash || ctx.explicit_no_autosquash)
    {
        if let Some(oh) = orig_head_before {
            let range_base = if rebase_opts.root {
                None
            } else {
                ctx.range_base
                    .or(rebase_opts.upstream)
                    .or_else(|| resolve_default_upstream_with_ref(repo).ok().map(|(id, _)| id))
            };
            let mut walk = RevWalk::new(repo.odb());
            walk.set_order(Order::Topo);
            walk.push(oh);
            if let Some(base) = range_base {
                walk.hide(base);
            }
            let mut oids = walk.collect_all().unwrap_or_default();
            oids.reverse();
            oids.into_iter().enumerate().map(|(i, oid)| (oid, i)).collect()
        } else {
            HashMap::new()
        }
    } else {
        HashMap::new()
    };

    let reflog_snap = capture_reflog_snapshot(repo, Some(&head_name_before));
    let mut index = repo.index()?;
    // Set by the todo preprocessor when it inserts a synthetic `break` for `--empty=ask`.
    // Written after the library creates `.git/rebase-merge/` so it cannot look like an
    // already-in-progress rebase to the library's start check.
    let synthetic_empty_break = Rc::new(Cell::new(false));
    let run_res = {
        let odb = repo.odb();
        let mut callbacks = RebaseCallbacks::new();
        if rebase_opts.interactive {
            let seq_ed = seq_editor.clone();
            let seq_dir = editor_dir.clone();
            let seq_ctx = editor_ctx.clone();
            let execs = exec_cmds.clone();
            let drop_orig_empty = ctx.drop_orig_empty;
            let ask_empty = ctx.ask_empty;
            let explicit_interactive = ctx.explicit_interactive;
            let do_cli_autosquash = ctx.autosquash;
            let explicit_no_autosquash = ctx.explicit_no_autosquash;
            let orig_order_map = orig_order;
            let synthetic_empty_break = Rc::clone(&synthetic_empty_break);
            callbacks = callbacks.with_todo_editor(move |todo_text| {
                let mut text = todo_text.to_string();
                if config_autosquash && (do_cli_autosquash || explicit_no_autosquash) {
                    text = restore_chronological_pick_todo(odb, &text, &orig_order_map);
                }
                if do_cli_autosquash {
                    text = apply_cli_autosquash_todo(odb, &text);
                }
                if drop_orig_empty || ask_empty {
                    let breaks_before = text.lines().filter(|l| l.trim() == "break").count();
                    text = preprocess_rebase_todo(
                        odb,
                        &text,
                        initial_onto_tree,
                        drop_orig_empty,
                        ask_empty,
                    );
                    let breaks_after = text.lines().filter(|l| l.trim() == "break").count();
                    // `--empty=ask` pauses via a synthetic `break`; remember that this stop is
                    // a failure prompt (unlike a user-written `break`, which exits 0).
                    if breaks_after > breaks_before {
                        synthetic_empty_break.set(true);
                    }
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
                    match seq_ed.as_deref() {
                        Some(ed) => edit_text_in_context(
                            ed,
                            &text,
                            &seq_dir,
                            "git-rebase-todo",
                            &seq_ctx,
                        )
                        .map_err(|e| rgit_merge_rebase::Error::Refused(e.message)),
                        None => Ok(text),
                    }
                } else {
                    Ok(text)
                }
            });
        }
        {
            let me_owned = msg_editor.clone();
            let msg_dir = editor_dir.clone();
            let msg_ctx = editor_ctx.clone();
            callbacks = callbacks.with_message_editor(move |msg_text| {
                let preprocessed = comment_autosquash_subjects_in_squash_draft(msg_text);
                match me_owned.as_deref() {
                    Some(ed) => edit_text_in_context(
                        ed,
                        &preprocessed,
                        &msg_dir,
                        "COMMIT_EDITMSG",
                        &msg_ctx,
                    )
                    .map_err(|e| rgit_merge_rebase::Error::Refused(e.message)),
                    None => Ok(preprocessed),
                }
            });
        }
        if let Some(wt) = work_tree_for_exec {
            callbacks = callbacks.with_exec_hook(move |cmd| {
                run_rebase_exec_command(&wt, cmd)
                    .map_err(|e| rgit_merge_rebase::Error::Refused(e.message))
            });
        }
        {
            let repo_for_strategy: &Repo = repo;
            callbacks = callbacks.with_custom_merge(move |req| {
                run_rebase_custom_strategy(repo_for_strategy, req)
            });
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

    let mut res = match run_res {
        Ok(r) => r,
        Err(e) => {
            if let Some(st) = autostash_oid {
                let _ = restore_autostash_oid(repo, &st, ctx.quiet);
            }
            return Err(map_sequencer_error(e, "rebase"));
        }
    };

    // Normalize reflog entries appended by `rgit-merge-rebase` to match Git 2.39.5 (`t3406`).
    let action = rebase_reflog_action();
    normalize_rebase_reflogs(&reflog_snap, &action, ReflogNormalizeMode::Start { onto_name: &ctx.onto_name });

    // Rewrite `Fast-forwarded <label> to <40-hex>.` with user-supplied `onto_name` and `"HEAD"` when detached.
    let ff_head_label = format_fast_forward_head_label(&head_name_before);
    for msg in &mut res.messages {
        if msg.starts_with("Fast-forwarded ") && msg.ends_with('.') {
            *msg = format!("Fast-forwarded {} to {}.", ff_head_label, ctx.onto_name);
        }
    }

    let gd = repo.paths().git_dir().to_path_buf();
    if res.stopped {
        let rm_dir = RebaseMergeState::dir(&gd);
        // Persist autostash OID, rerere, reschedule, and date-rewrite flags into `.git/rebase-merge/`.
        if synthetic_empty_break.get() {
            let _ = write_file_atomic(&rm_dir.join(RGIT_EMPTY_ASK_BREAK_FILE), b"1\n");
        }
        if let Some(st) = autostash_oid {
            let _ = write_oid_file(&rm_dir.join("autostash"), &st);
        }
        write_rerere_autoupdate_state(&rm_dir, ctx.rerere_autoupdate);
        if ctx.reschedule_failed_exec {
            let _ = write_file_atomic(&rm_dir.join(RESCHEDULE_FAILED_EXEC_FILE), b"1\n");
        }
        if ctx.committer_date_is_author_date {
            let _ = write_file_atomic(
                &rm_dir.join("rgit-committer-date-is-author-date"),
                b"1\n",
            );
        }
        if ctx.reset_author_date {
            let _ = write_file_atomic(
                &rm_dir.join("rgit-reset-author-date"),
                b"1\n",
            );
        }
        maybe_reformat_rebase_merge_conflicts(repo)?;
        if matches!(
            rebase_stop_reason(repo.paths()),
            Ok(Some(RebaseStopReason::Conflict { .. }))
        ) {
            let autoupdate =
                resolve_rerere_autoupdate(repo.config(), &rm_dir, ctx.rerere_autoupdate);
            crate::cmd::merge::run_rerere_auto(repo, autoupdate)?;
        }
        maybe_reschedule_failed_exec(&rm_dir, &mut res)?;
        return finish_rebase_result(
            repo,
            &res,
            orig_head_before,
            effective_onto_for_stat,
            ctx.quiet,
            false,
            false,
        );
    }

    // Rebase completed immediately: apply post-completion date overrides if requested.
    let pre_date_head = res.head;
    if (ctx.committer_date_is_author_date || ctx.reset_author_date) && res.head.is_some() {
        if let Some(new_head) = res.head {
            let base_stop = if rebase_opts.root {
                rebase_opts.onto
            } else {
                rebase_opts.onto.or(rebase_opts.upstream)
            };
            rewrite_rebased_dates(
                repo,
                base_stop,
                new_head,
                ctx.committer_date_is_author_date,
                ctx.reset_author_date,
            )?;
        }
    }

    if !notes_orig_commits.is_empty() {
        let final_head = repo.refs().read_head()?.id().or(pre_date_head);
        if let Some(nh) = final_head {
            if Some(nh) != orig_head_before {
                let onto_stop = rebase_opts.onto.or(rebase_opts.upstream);
                copy_notes_for_rebased_range(repo, onto_stop, nh, &[], &notes_orig_commits)?;
            }
        }
    }

    if let Some(st) = autostash_oid {
        restore_autostash_oid(repo, &st, ctx.quiet)?;
    }

    finish_rebase_result(
        repo,
        &res,
        orig_head_before,
        effective_onto_for_stat,
        ctx.quiet,
        ctx.verbose,
        ctx.show_stat,
    )
}

const RGIT_CLI_MERGE_REBASE_FILE: &str = "rgit-cli-merge-rebase";
const RGIT_CLI_STRATEGY_FILE: &str = "rgit-cli-strategy";
const RGIT_CLI_STRATEGY_OPTS_FILE: &str = "rgit-cli-strategy-opts";
const RGIT_CLI_SIGNOFF_FILE: &str = "rgit-cli-signoff";
const RGIT_CLI_KEEP_EMPTY_FILE: &str = "rgit-cli-keep-empty";
const RGIT_CLI_ASK_EMPTY_FILE: &str = "rgit-cli-ask-empty";
/// Marker written when `preprocess_rebase_todo` inserts a synthetic `break` for
/// `--empty=ask` (as opposed to a user-authored `break` instruction).
const RGIT_EMPTY_ASK_BREAK_FILE: &str = "rgit-empty-ask-break";
const RGIT_CLI_DROP_ORIG_EMPTY_FILE: &str = "rgit-cli-drop-orig-empty";
const RGIT_STOP_REASON_FILE: &str = "rgit-stop-reason";
const RGIT_CONFLICT_HEAD_FILE: &str = "rgit-conflict-head";
const ALLOW_RERERE_AUTOUPDATE_FILE: &str = "allow_rerere_autoupdate";
const RESCHEDULE_FAILED_EXEC_FILE: &str = "reschedule-failed-exec";
const IGNORE_WHITESPACE_FILE: &str = "ignore-whitespace";

pub(crate) fn validate_cli_rebase_clean_worktree(repo: &Repo, index: &mut Index) -> Result<(), CliError> {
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
    let check_clean_filter = config_has_clean_filter(repo.config());
    let mut clean_attrs: Option<rgit_refs_config::AttributeStack> = None;
    let wt = repo.work_tree().ok().map(Path::to_path_buf);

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
            if entry.worktree_state == StatusState::Modified && check_clean_filter {
                if let (Some(wt_dir), Some(idx_ent)) = (wt.as_deref(), index.get(&entry.path, 0)) {
                    let fs_path = wt_dir.join(OsStr::from_bytes(&entry.path));
                    if let Ok(raw) = fs::read(&fs_path) {
                        let attrs = clean_attrs
                            .get_or_insert_with(|| load_worktree_attrs_for_filter(repo));
                        if worktree_file_matches_oid_after_clean(
                            repo,
                            attrs,
                            &entry.path,
                            &raw,
                            idx_ent.id(),
                        ) {
                            continue;
                        }
                    }
                }
            }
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
    let range_base = if rebase_opts.root {
        None
    } else {
        ctx.range_base.or(upstream)
    };
    let onto_oid = rebase_opts
        .onto
        .or(upstream)
        .ok_or_else(|| CliError::fatal("cannot resolve rebase target"))?;

    // Fast-path shortcuts when not `--root` and not `--rebase-merges`.
    if !rebase_opts.root && !rebase_opts.rebase_merges {
        let same_merge_base = range_base.is_some_and(|rb| {
            can_fast_forward_noop(repo.odb(), &rb, &onto_oid, &orig_head).unwrap_or(false)
        });
        if same_merge_base {
            if !rebase_opts.force {
                if let Some(st) = autostash_oid {
                    restore_autostash_oid(repo, &st, ctx.quiet)?;
                }
                if !ctx.quiet {
                    println!("{}", format_up_to_date_msg(&head_name, false));
                }
                return Ok(0);
            } else if ctx.explicit_force_rebase && !ctx.quiet {
                println!("{}", format_up_to_date_msg(&head_name, true));
            }
        }
        if !rebase_opts.force {
            if let Some(rb_oid) = range_base {
                if is_ancestor(repo.odb(), &orig_head, &rb_oid)?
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
                    checkout_tree_case_aware(
                        repo,
                        &mut index,
                        Some(&orig_tree),
                        &onto_tree,
                        &CheckoutTreeOptions::default(),
                    )?;
                    index.write_and_update_mtime(
                        repo.index_path(),
                        &IndexWriteOptions::default(),
                    )?;
                    let action = rebase_reflog_action();
                    let head_ref = RefName::from_raw("HEAD");
                    repo.refs().update_no_deref(
                        &head_ref,
                        &onto_oid,
                        Some(&orig_head),
                        Some(&format!("{} (start): checkout {}", action, ctx.onto_name)),
                    )?;
                    if head_name.starts_with("refs/") {
                        let branch_ref = RefName::from_raw(&head_name);
                        repo.refs().update_no_deref(
                            &branch_ref,
                            &onto_oid,
                            Some(&orig_head),
                            Some(&format!(
                                "{} (finish): {} onto {}",
                                action,
                                head_name,
                                onto_oid.to_hex()
                            )),
                        )?;
                        repo.refs().set_symbolic(
                            &head_ref,
                            &head_name,
                            Some(&format!("{} (finish): returning to {}", action, head_name)),
                        )?;
                    }
                    if let Some(st) = autostash_oid {
                        restore_autostash_oid(repo, &st, ctx.quiet)?;
                    }
                    if !ctx.quiet {
                        let label = format_fast_forward_head_label(&head_name);
                        println!("Fast-forwarded {} to {}.", label, ctx.onto_name);
                    }
                    emit_rebase_diffstat(
                        repo,
                        Some(orig_head),
                        Some(onto_oid),
                        ctx.verbose,
                        ctx.show_stat,
                        ctx.quiet,
                    )?;
                    return Ok(0);
                }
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

    // Collect linear commits in `range_base..orig_head` oldest-first.
    let mut walk = RevWalk::new(repo.odb());
    walk.set_order(Order::Topo);
    walk.push(orig_head);
    if let Some(rb_oid) = range_base {
        walk.hide(rb_oid);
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
        checkout_tree_case_aware(
            repo,
            &mut index,
            Some(&orig_tree),
            &onto_tree,
            &CheckoutTreeOptions::default(),
        )?;
        index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
        let action = rebase_reflog_action();
        let head_ref = RefName::from_raw("HEAD");
        repo.refs().update_no_deref(
            &head_ref,
            &onto_oid,
            Some(&orig_head),
            Some(&format!("{} (start): checkout {}", action, ctx.onto_name)),
        )?;
        if head_name.starts_with("refs/") {
            let branch_ref = RefName::from_raw(&head_name);
            repo.refs().update_no_deref(
                &branch_ref,
                &onto_oid,
                Some(&orig_head),
                Some(&format!(
                    "{} (finish): {} onto {}",
                    action,
                    head_name,
                    onto_oid.to_hex()
                )),
            )?;
            repo.refs().set_symbolic(
                &head_ref,
                &head_name,
                Some(&format!("{} (finish): returning to {}", action, head_name)),
            )?;
        }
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
        return finish_rebase_result(
            repo,
            &res,
            orig_head_before,
            Some(onto_oid),
            ctx.quiet,
            ctx.verbose,
            ctx.show_stat,
        );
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
    if ctx.ask_empty {
        write_file_atomic(&rm_dir.join(RGIT_CLI_ASK_EMPTY_FILE), b"1\n")
            .map_err(|e| map_sequencer_error(e, "rebase"))?;
    }
    if ctx.drop_orig_empty {
        write_file_atomic(&rm_dir.join(RGIT_CLI_DROP_ORIG_EMPTY_FILE), b"1\n")
            .map_err(|e| map_sequencer_error(e, "rebase"))?;
    }
    if let Some(st) = autostash_oid {
        let _ = write_oid_file(&rm_dir.join("autostash"), &st);
    }
    write_rerere_autoupdate_state(&rm_dir, ctx.rerere_autoupdate);
    if ctx.committer_date_is_author_date {
        let _ = write_file_atomic(&rm_dir.join("rgit-committer-date-is-author-date"), b"1\n");
    }
    if ctx.reset_author_date {
        let _ = write_file_atomic(&rm_dir.join("rgit-reset-author-date"), b"1\n");
    }

    // Detach HEAD onto `onto_oid` and check out its tree.
    checkout_tree_case_aware(
        repo,
        &mut index,
        Some(&orig_tree),
        &onto_tree,
        &CheckoutTreeOptions::default(),
    )?;
    index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
    let action = rebase_reflog_action();
    let head_ref = RefName::from_raw("HEAD");
    repo.refs().update_no_deref(
        &head_ref,
        &onto_oid,
        Some(&orig_head),
        Some(&format!("{} (start): checkout {}", action, ctx.onto_name)),
    )?;

    let mut res = run_cli_merge_rebase_loop(
        repo,
        eff_strategy,
        &ctx.strategy_options,
        rebase_opts.signoff,
        rebase_opts.keep_empty,
        ctx.ask_empty,
        ctx.drop_orig_empty,
    )?;
    if !pre_messages.is_empty() {
        pre_messages.extend(res.messages);
        res.messages = pre_messages;
    }

    if res.stopped {
        return finish_rebase_result(
            repo,
            &res,
            orig_head_before,
            Some(onto_oid),
            ctx.quiet,
            false,
            false,
        );
    }

    if (ctx.committer_date_is_author_date || ctx.reset_author_date) && res.head.is_some() {
        if let Some(new_head) = res.head {
            let base_stop = if rebase_opts.root {
                rebase_opts.onto
            } else {
                rebase_opts.onto.or(rebase_opts.upstream)
            };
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

    finish_rebase_result(
        repo,
        &res,
        orig_head_before,
        Some(onto_oid),
        ctx.quiet,
        ctx.verbose,
        ctx.show_stat,
    )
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
    let ask_empty = rm_dir.join(RGIT_CLI_ASK_EMPTY_FILE).is_file();
    let drop_orig_empty = rm_dir.join(RGIT_CLI_DROP_ORIG_EMPTY_FILE).is_file();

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
        crate::cmd::merge::run_rerere_auto(repo, false)?;
        index = repo.index()?;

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
                let action = rebase_reflog_action();
                let head_ref = RefName::from_raw("HEAD");
                repo.refs().update_no_deref(
                    &head_ref,
                    &new_oid,
                    Some(&head_oid),
                    Some(&format!("{} (continue): {}", action, subject)),
                )?;
                if let Some(orig) = stopped_sha {
                    let _ = RebaseMergeState::append_rewritten(&gd, &orig, &new_oid);
                }
            }
        }
    } else if let Some(head_oid) = repo.refs().read_head()?.id() {
        let _ = remove_file_if_exists(&gd.join("MERGE_RR"));
        let head_tree = *load_commit_obj(repo.odb(), &head_oid)?.tree();
        checkout_tree_case_aware(
            repo,
            &mut index,
            None,
            &head_tree,
            &CheckoutTreeOptions {
                force: true,
                ..CheckoutTreeOptions::default()
            },
        )?;
        index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
    }

    clear_cli_rebase_step_state(&gd)?;
    run_cli_merge_rebase_loop(
        repo,
        &strategy,
        &strategy_opts,
        signoff,
        keep_empty,
        ask_empty,
        drop_orig_empty,
    )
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

fn stop_cli_merge_rebase_empty(
    repo: &Repo,
    gd: &Path,
    rm_dir: &Path,
    head_oid: ObjectId,
    commit_oid: ObjectId,
    orig_commit: &Commit,
    mut messages: Vec<String>,
) -> Result<RebaseResult, CliError> {
    let short = abbrev_oid(repo.odb(), repo.config(), &commit_oid, None);
    write_merge_msg(gd, orig_commit.message()).map_err(|e| map_sequencer_error(e, "rebase"))?;
    write_pseudoref(gd, "REBASE_HEAD", &commit_oid)
        .map_err(|e| map_sequencer_error(e, "rebase"))?;
    write_oid_file(&rm_dir.join(RGIT_CONFLICT_HEAD_FILE), &head_oid)
        .map_err(|e| map_sequencer_error(e, "rebase"))?;
    RebaseMergeState::write_stopped_sha(gd, &commit_oid)
        .map_err(|e| map_sequencer_error(e, "rebase"))?;
    RebaseMergeState::write_message(gd, orig_commit.message())
        .map_err(|e| map_sequencer_error(e, "rebase"))?;
    RebaseMergeState::write_author_script(gd, &AuthorScript::from_signature(orig_commit.author()))
        .map_err(|e| map_sequencer_error(e, "rebase"))?;
    write_file_atomic(
        &rm_dir.join(RGIT_STOP_REASON_FILE),
        format!("empty {}\n", commit_oid.to_hex()).as_bytes(),
    )
    .map_err(|e| map_sequencer_error(e, "rebase"))?;

    messages.push(
        "The previous cherry-pick is now empty, possibly due to conflict resolution.\n\
         If you wish to commit it anyway, use:\n\
         \n\
             git commit --allow-empty\n\
         \n\
         Otherwise, please use 'git rebase --skip'"
            .to_string(),
    );
    messages.push(format!(
        "Could not apply {}... {}",
        short,
        orig_commit.subject()
    ));
    Ok(RebaseResult {
        head: Some(head_oid),
        stopped: true,
        messages,
    })
}

/// Collects the paths that a rebase merge step left conflicted.
fn collect_cli_rebase_conflict_paths(merge_res: &MergeResult) -> Vec<String> {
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
    conflict_paths
}

/// Persists the stopped-rebase state shared by built-in and external strategy conflicts.
///
/// The caller must already have conflict state in the worktree/index (for built-in merges
/// via `apply_merge_to_worktree_cli`); an external strategy owns that state itself, so this
/// function only writes sequencer metadata and never re-applies a merge.
#[allow(clippy::too_many_arguments)]
fn stop_cli_merge_rebase_conflict(
    repo: &Repo,
    gd: &Path,
    rm_dir: &Path,
    head_oid: ObjectId,
    commit_oid: ObjectId,
    orig_commit: &Commit,
    conflict_paths: &[String],
    auto_tree: Option<ObjectId>,
    messages: &mut Vec<String>,
) -> Result<RebaseResult, CliError> {
    let short = abbrev_oid(repo.odb(), repo.config(), &commit_oid, None);
    let merge_msg = format_conflict_merge_msg(orig_commit.message(), conflict_paths);
    write_merge_msg(gd, &merge_msg).map_err(|e| map_sequencer_error(e, "rebase"))?;
    if let Some(auto_tree) = auto_tree {
        write_auto_merge(gd, &auto_tree).map_err(|e| map_sequencer_error(e, "rebase"))?;
    }
    write_pseudoref(gd, "REBASE_HEAD", &commit_oid)
        .map_err(|e| map_sequencer_error(e, "rebase"))?;
    write_oid_file(&rm_dir.join(RGIT_CONFLICT_HEAD_FILE), &head_oid)
        .map_err(|e| map_sequencer_error(e, "rebase"))?;
    RebaseMergeState::write_stopped_sha(gd, &commit_oid)
        .map_err(|e| map_sequencer_error(e, "rebase"))?;
    RebaseMergeState::write_message(gd, orig_commit.message())
        .map_err(|e| map_sequencer_error(e, "rebase"))?;
    RebaseMergeState::write_author_script(gd, &AuthorScript::from_signature(orig_commit.author()))
        .map_err(|e| map_sequencer_error(e, "rebase"))?;

    let mut stop_text = format!("conflict {}\n", commit_oid.to_hex());
    for p in conflict_paths {
        stop_text.push_str(p);
        stop_text.push('\n');
    }
    write_file_atomic(&rm_dir.join(RGIT_STOP_REASON_FILE), stop_text.as_bytes())
        .map_err(|e| map_sequencer_error(e, "rebase"))?;

    let autoupdate = resolve_rerere_autoupdate(repo.config(), rm_dir, None);
    crate::cmd::merge::run_rerere_auto(repo, autoupdate)?;

    messages.push(format!(
        "error: could not apply {}... {}",
        short,
        orig_commit.subject()
    ));
    Ok(RebaseResult {
        head: Some(head_oid),
        stopped: true,
        messages: std::mem::take(messages),
    })
}

fn run_cli_merge_rebase_loop(
    repo: &mut Repo,
    strategy: &str,
    strategy_opts: &[String],
    signoff: bool,
    keep_empty: bool,
    ask_empty: bool,
    drop_orig_empty: bool,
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
        if orig_was_empty && drop_orig_empty {
            continue;
        }

        let result_tree = if strategy == "ours" {
            head_tree
        } else if !crate::cmd::merge_strategy::is_builtin_strategy(strategy) {
            let short = abbrev_oid(repo.odb(), repo.config(), &commit_oid, None);
            let theirs_label = format!("{} ({})", short, orig_commit.subject());
            let bases: Vec<ObjectId> = orig_commit
                .parents()
                .first()
                .copied()
                .into_iter()
                .collect();
            let mut custom_res = crate::cmd::merge_strategy::run_replay_strategy(
                repo,
                strategy,
                strategy_opts,
                &bases,
                &[(commit_oid, theirs_label)],
            )?;
            if custom_res.status == MergeStatus::Conflicts {
                let conflict_paths = collect_cli_rebase_conflict_paths(&custom_res);
                messages.extend(std::mem::take(&mut custom_res.messages));
                return stop_cli_merge_rebase_conflict(
                    repo,
                    &gd,
                    &rm_dir,
                    head_oid,
                    commit_oid,
                    &orig_commit,
                    &conflict_paths,
                    custom_res.tree,
                    &mut messages,
                );
            }
            let tree = custom_res.tree.ok_or_else(|| {
                CliError::fatal("custom merge strategy returned clean status without tree")
            })?;
            let became_empty = tree == head_tree;
            if became_empty && !orig_was_empty && !keep_empty {
                if ask_empty {
                    return stop_cli_merge_rebase_empty(
                        repo,
                        &gd,
                        &rm_dir,
                        head_oid,
                        commit_oid,
                        &orig_commit,
                        messages,
                    );
                }
                messages.push(format!(
                    "dropping {} {} -- patch contents already upstream",
                    commit_oid.to_hex(),
                    orig_commit.subject()
                ));
                continue;
            }
            // The helper owns the worktree/index; adopt its staged tree directly and do
            // not re-run an in-process merge or smudge filters here.
            tree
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

                let conflict_paths = collect_cli_rebase_conflict_paths(&merge_res);
                messages.extend(std::mem::take(&mut merge_res.messages));
                return stop_cli_merge_rebase_conflict(
                    repo,
                    &gd,
                    &rm_dir,
                    head_oid,
                    commit_oid,
                    &orig_commit,
                    &conflict_paths,
                    merge_res.tree,
                    &mut messages,
                );
            }

            let tree = merge_res.tree.ok_or_else(|| {
                CliError::fatal("merge_trees_cli returned clean status without tree")
            })?;

            let became_empty = tree == head_tree;
            if became_empty && !orig_was_empty && !keep_empty {
                if ask_empty {
                    return stop_cli_merge_rebase_empty(
                        repo,
                        &gd,
                        &rm_dir,
                        head_oid,
                        commit_oid,
                        &orig_commit,
                        messages,
                    );
                }
                messages.push(format!(
                    "dropping {} {} -- patch contents already upstream",
                    commit_oid.to_hex(),
                    orig_commit.subject()
                ));
                continue;
            }

            apply_merge_to_worktree_cli(repo, &mut merge_res)?;
            if config_has_filter_drivers(repo.config()) {
                let mut idx = repo.index()?;
                if apply_smudge_filters_to_worktree(repo, &mut idx, &tree, true)? {
                    idx.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
                }
            }
            tree
        };

        if strategy == "ours" && result_tree == head_tree && !orig_was_empty && !keep_empty {
            if ask_empty {
                return stop_cli_merge_rebase_empty(
                    repo,
                    &gd,
                    &rm_dir,
                    head_oid,
                    commit_oid,
                    &orig_commit,
                    messages,
                );
            }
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
        let action = rebase_reflog_action();
        let head_ref = RefName::from_raw("HEAD");
        repo.refs().update_no_deref(
            &head_ref,
            &new_oid,
            Some(&head_oid),
            Some(&format!("{} (pick): {}", action, subject)),
        )?;
        let _ = RebaseMergeState::append_rewritten(&gd, &commit_oid, &new_oid);
    }

    // All steps complete: update branch ref if originally on a branch, clean up `.git/rebase-merge/`.
    let final_head = repo.refs().read_head()?.id().unwrap_or(state.onto);
    if state.head_name.starts_with("refs/") {
        let action = rebase_reflog_action();
        let branch_ref = RefName::from_raw(&state.head_name);
        repo.refs().update_no_deref(
            &branch_ref,
            &final_head,
            Some(&state.orig_head),
            Some(&format!(
                "{} (finish): {} onto {}",
                action,
                state.head_name,
                state.onto.to_hex()
            )),
        )?;
        let head_ref = RefName::from_raw("HEAD");
        repo.refs().set_symbolic(
            &head_ref,
            &state.head_name,
            Some(&format!("{} (finish): returning to {}", action, state.head_name)),
        )?;
    }

    if rebase_notes_rewrite_enabled(repo) {
        copy_notes_from_rewritten_list(repo, &rm_dir.join("rewritten-list"))?;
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
                crate::repo::write_git_trace(
                    "GIT_TRACE",
                    "trace: built-in: git show REBASE_HEAD\n",
                );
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
                let target_label = read_oid_file(&RebaseApplyState::dir(&gd).join("original-commit"))
                    .ok()
                    .flatten()
                    .or_else(|| read_oid_file(&gd.join("REBASE_HEAD")).ok().flatten())
                    .map(|oid| oid.to_hex())
                    .unwrap_or_else(|| "REBASE_HEAD".to_string());
                crate::repo::write_git_trace(
                    "GIT_TRACE",
                    &format!("trace: built-in: git show {}\n", target_label),
                );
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
            let seq_ed = crate::cmd::exec::resolve_sequence_editor_opt(repo.config());
            let edited = match seq_ed.as_deref() {
                Some(ed) => edit_text(ed, &current, &rm_dir, "git-rebase-todo", Some(repo))?,
                None => current,
            };
            rebase_edit_todo(repo.paths(), repo.odb(), &edited)
                .map_err(|e| map_sequencer_error(e, "rebase"))?;
            Ok(0)
        }
        RebaseControl::Quit => {
            let res = rebase_quit(repo.paths()).map_err(|e| map_sequencer_error(e, "rebase"))?;
            finish_rebase_result(repo, &res, orig_head, onto_oid, false, false, false)
        }
        RebaseControl::Abort => {
            // Preserve unchanged branch reflog (`t3407.13`, `t3406`): aborting returns HEAD to the
            // branch without modifying the branch ref's target OID, so the branch reflog must not
            // gain a redundant entry, and HEAD reflog receives a single `(abort): returning to ...`.
            let head_name = RebaseMergeState::read_head_name(&gd).ok().flatten();
            let reflog_snap = capture_reflog_snapshot(repo, head_name.as_deref());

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
            let _ = remove_file_if_exists(&gd.join("MERGE_RR"));

            let action = rebase_reflog_action();
            let abort_target = match head_name.as_deref() {
                Some(hn) if hn.starts_with("refs/") => hn.to_string(),
                _ => orig_head
                    .or(res.head)
                    .map(|o| o.to_hex())
                    .unwrap_or_else(|| "HEAD".to_string()),
            };
            normalize_rebase_reflogs(
                &reflog_snap,
                &action,
                ReflogNormalizeMode::Abort {
                    target: &abort_target,
                    repo,
                },
            );

            if let Some(st) = autostash_oid {
                restore_autostash_oid(repo, &st, false)?;
            }
            finish_rebase_result(repo, &res, orig_head, onto_oid, false, false, false)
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
                return finish_rebase_result(repo, &res, orig_head, onto_oid, false, false, false);
            }
            let head_name = RebaseMergeState::read_head_name(&gd).ok().flatten();
            let reflog_snap = capture_reflog_snapshot(repo, head_name.as_deref());
            let (notes_pre_pairs, notes_remaining_orig) = if rebase_notes_rewrite_enabled(repo) {
                let pre_pairs = read_rewritten_list_pairs(&rm_dir.join("rewritten-list"));
                let rem = collect_remaining_todo_orig_commits(
                    repo.odb(),
                    &gd,
                    &rm_dir,
                    ctrl == RebaseControl::Continue,
                );
                (pre_pairs, rem)
            } else {
                (Vec::new(), Vec::new())
            };
            let msg_editor = crate::cmd::exec::resolve_editor_opt(repo.config());
            let continue_ctx = EditorContext::for_repo(repo);
            let continue_dir = repo.paths().git_dir().to_path_buf();
            let work_tree_for_exec = repo.paths().work_tree().map(Path::to_path_buf);
            let mut callbacks = RebaseCallbacks::new();
            {
                let me_owned = msg_editor.clone();
                let msg_ctx = continue_ctx.clone();
                let msg_dir = continue_dir.clone();
                callbacks = callbacks.with_message_editor(move |msg_text| {
                    let preprocessed = comment_autosquash_subjects_in_squash_draft(msg_text);
                    match me_owned.as_deref() {
                        Some(ed) => edit_text_in_context(
                            ed,
                            &preprocessed,
                            &msg_dir,
                            "COMMIT_EDITMSG",
                            &msg_ctx,
                        )
                        .map_err(|e| rgit_merge_rebase::Error::Refused(e.message)),
                        None => Ok(preprocessed),
                    }
                });
            }
            if let Some(wt) = work_tree_for_exec {
                callbacks = callbacks.with_exec_hook(move |cmd| {
                    run_rebase_exec_command(&wt, cmd)
                        .map_err(|e| rgit_merge_rebase::Error::Refused(e.message))
                });
            }
            {
                let repo_for_strategy: &Repo = repo;
                callbacks = callbacks.with_custom_merge(move |req| {
                    run_rebase_custom_strategy(repo_for_strategy, req)
                });
            }
            let mut index = repo.index()?;
            if ctrl == RebaseControl::Continue {
                if !index.has_conflicts() {
                    crate::cmd::merge::run_rerere_auto(repo, false)?;
                    index = repo.index()?;
                }
            } else {
                let _ = remove_file_if_exists(&gd.join("MERGE_RR"));
            }
            let mut res = if ctrl == RebaseControl::Continue {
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

            let action = rebase_reflog_action();
            normalize_rebase_reflogs(
                &reflog_snap,
                &action,
                if ctrl == RebaseControl::Skip {
                    ReflogNormalizeMode::Skip
                } else {
                    ReflogNormalizeMode::Continue
                },
            );

            if res.stopped {
                maybe_reformat_rebase_merge_conflicts(repo)?;
                if matches!(
                    rebase_stop_reason(repo.paths()),
                    Ok(Some(RebaseStopReason::Conflict { .. }))
                ) {
                    let autoupdate = resolve_rerere_autoupdate(repo.config(), &rm_dir, None);
                    crate::cmd::merge::run_rerere_auto(repo, autoupdate)?;
                }
                maybe_reschedule_failed_exec(&rm_dir, &mut res)?;
            } else {
                if (cdate_is_adate || reset_adate) && res.head.is_some() {
                    if let Some(nh) = res.head {
                        rewrite_rebased_dates(repo, onto_oid, nh, cdate_is_adate, reset_adate)?;
                    }
                }
                if !notes_pre_pairs.is_empty() || !notes_remaining_orig.is_empty() {
                    let final_head = repo.refs().read_head()?.id().or(res.head);
                    if let Some(nh) = final_head {
                        copy_notes_for_rebased_range(
                            repo,
                            onto_oid,
                            nh,
                            &notes_pre_pairs,
                            &notes_remaining_orig,
                        )?;
                    }
                }
                if let Some(st) = autostash_oid {
                    restore_autostash_oid(repo, &st, false)?;
                }
            }

            finish_rebase_result(repo, &res, orig_head, onto_oid, false, false, false)
        }
    }
}

/// Bridges the library's custom-strategy callback onto the shared CLI helper.
///
/// The helper executes `git-merge-<name>`, which owns the worktree and index, then returns
/// a [`MergeResult`] carrying the strategy's staged tree (or conflict state). Callers must
/// not replay an in-process merge over it.
fn run_rebase_custom_strategy(
    repo: &Repo,
    req: &CustomMergeRequest,
) -> rgit_merge_rebase::Result<MergeResult> {
    crate::cmd::merge_strategy::run_replay_strategy(
        repo,
        &req.strategy,
        &req.options,
        &req.bases,
        &req.remotes,
    )
    .map_err(|e| rgit_merge_rebase::Error::Refused(e.message))
}

/// Runs a `rebase --exec <cmd>` shell line from the worktree top.
///
/// Git runs exec commands with the caller's environment, but never injects `GIT_DIR` or
/// `GIT_WORK_TREE` (they stay absent unless the user set them, matching `t3409`). The shell
/// line is parsed by `/bin/sh`, so pipelines, redirections and variable expansion behave
/// exactly as in Git.
fn run_rebase_exec_command(work_tree: &Path, raw_cmd: &str) -> Result<bool, CliError> {
    if raw_cmd.trim().is_empty() {
        return Ok(true);
    }
    eprintln!("Executing: {}", raw_cmd);
    let code = run_shell_line(
        raw_cmd,
        &[],
        Some(work_tree),
        &ProgramEnv::default(),
        ProgramIo::INHERIT,
    )?;
    Ok(code == 0)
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
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                sim_valid = false;
            }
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
    range_base: ObjectId,
    onto: ObjectId,
    onto_name: String,
    force: bool,
    explicit_force_rebase: bool,
    signoff: bool,
    quiet: bool,
    verbose: bool,
    show_stat: bool,
    whitespace: Option<String>,
    ignore_whitespace: bool,
    committer_date_is_author_date: bool,
    reset_author_date: bool,
    autostash: bool,
    reapply_cherry_picks: bool,
    rerere_autoupdate: Option<bool>,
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

    // Fast paths and up-to-date messaging (`t3406` #3, #4, #5, #6, #13..#31; `t3432` #184).
    let up_to_date = can_fast_forward_noop(repo.odb(), &cfg.range_base, &cfg.onto, &orig_head)?;
    if up_to_date {
        if !cfg.force {
            if let Some(st) = pre_stash {
                restore_autostash_oid(repo, &st, cfg.quiet)?;
            }
            if !cfg.quiet {
                println!("{}", format_up_to_date_msg(&head_name, false));
            }
            return Ok(0);
        } else if cfg.explicit_force_rebase && !cfg.quiet {
            println!("{}", format_up_to_date_msg(&head_name, true));
        }
    }
    if !cfg.force
        && is_ancestor(repo.odb(), &orig_head, &cfg.range_base)?
        && is_ancestor(repo.odb(), &orig_head, &cfg.onto)?
    {
        let orig_tree = *load_commit_obj(repo.odb(), &orig_head)?.tree();
        let onto_tree = *load_commit_obj(repo.odb(), &cfg.onto)?.tree();
        let mut index = repo.index()?;
        checkout_tree_case_aware(
            repo,
            &mut index,
            Some(&orig_tree),
            &onto_tree,
            &CheckoutTreeOptions::default(),
        )?;
        index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
        let action = rebase_reflog_action();
        let head_ref = RefName::from_raw("HEAD");
        repo.refs().update_no_deref(
            &head_ref,
            &cfg.onto,
            Some(&orig_head),
            Some(&format!("{} (start): checkout {}", action, cfg.onto_name)),
        )?;
        if head_name.starts_with("refs/") {
            let branch_ref = RefName::from_raw(&head_name);
            repo.refs().update_no_deref(
                &branch_ref,
                &cfg.onto,
                Some(&orig_head),
                Some(&format!(
                    "{} (finish): {} onto {}",
                    action,
                    head_name,
                    cfg.onto.to_hex()
                )),
            )?;
            repo.refs().set_symbolic(
                &head_ref,
                &head_name,
                Some(&format!("{} (finish): returning to {}", action, head_name)),
            )?;
        }
        if let Some(st) = pre_stash {
            restore_autostash_oid(repo, &st, cfg.quiet)?;
        }
        if !cfg.quiet {
            let label = format_fast_forward_head_label(&head_name);
            println!("Fast-forwarded {} to {}.", label, cfg.onto_name);
        }
        emit_rebase_diffstat(
            repo,
            Some(orig_head),
            Some(cfg.onto),
            cfg.verbose,
            cfg.show_stat,
            cfg.quiet,
        )?;
        return Ok(0);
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

    // Collect commits in `range_base..orig_head` oldest-first, dropping merge commits (matching `rebase --apply`).
    let mut walk = RevWalk::new(repo.odb());
    walk.set_order(Order::Topo);
    walk.push(orig_head);
    walk.hide(cfg.range_base);
    let mut commits = walk.collect_all()?;
    commits.reverse();
    let mut filtered = Vec::new();
    for cid in commits {
        let c = load_commit_obj(repo.odb(), &cid)?;
        if c.parents().len() > 1 {
            continue;
        }
        // `git rebase --apply` uses `format-patch`/`am` which skips begin-empty commits
        // (matching Git 2.39.5 `t3421` #35).
        let parent_tree = match c.parents().first() {
            Some(p) => *load_commit_obj(repo.odb(), p)?.tree(),
            None => empty_tree_id(),
        };
        if *c.tree() == parent_tree {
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
    if cfg.verbose {
        write_file_atomic(&apply_dir.join("verbose"), b"t\n")
            .map_err(|e| CliError::fatal(e.to_string()))?;
    }
    write_file_atomic(&apply_dir.join("sign"), if cfg.signoff { b"t\n" } else { b"f\n" })
        .map_err(|e| CliError::fatal(e.to_string()))?;
    if let Some(ref ws) = cfg.whitespace {
        write_file_atomic(&apply_dir.join("whitespace"), format!("{}\n", ws).as_bytes())
            .map_err(|e| CliError::fatal(e.to_string()))?;
    }
    if cfg.ignore_whitespace {
        write_file_atomic(&apply_dir.join(IGNORE_WHITESPACE_FILE), b"1\n")
            .map_err(|e| CliError::fatal(e.to_string()))?;
    }
    write_rerere_autoupdate_state(&apply_dir, cfg.rerere_autoupdate);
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
    checkout_tree_case_aware(
        repo,
        &mut index,
        Some(&orig_tree),
        &onto_tree,
        &CheckoutTreeOptions::default(),
    )?;
    index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
    let action = rebase_reflog_action();
    let head_ref = RefName::from_raw("HEAD");
    repo.refs().update_no_deref(
        &head_ref,
        &cfg.onto,
        Some(&orig_head),
        Some(&format!("{} (start): checkout {}", action, cfg.onto_name)),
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
    let ignore_ws = apply_dir.join(IGNORE_WHITESPACE_FILE).is_file();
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

        if orig_empty {
            next += 1;
            continue;
        }
        let new_tree = if ws_fix {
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
            let xopts: Vec<String> = if ignore_ws {
                vec!["ignore-space-change".to_string()]
            } else {
                Vec::new()
            };
            let mut cli_opts = crate::cmd::merge_ort::parse_cli_merge_opts(
                repo.config(),
                "ort",
                &xopts,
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
            if config_has_filter_drivers(repo.config()) {
                let mut idx = repo.index()?;
                if apply_smudge_filters_to_worktree(repo, &mut idx, &t, true)? {
                    idx.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
                }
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
        append_rewritten_list_entry(&apply_dir.join("rewritten-list"), &cid, &new_oid);
        let action = rebase_reflog_action();
        let head_ref = RefName::from_raw("HEAD");
        repo.refs().update_no_deref(
            &head_ref,
            &new_oid,
            Some(&cur_head),
            Some(&format!("{} (pick): {}", action, commit.subject())),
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
    let apply_dir = RebaseApplyState::dir(repo.paths().git_dir());
    let autoupdate = resolve_rerere_autoupdate(repo.config(), &apply_dir, None);
    crate::cmd::merge::run_rerere_auto(repo, autoupdate)?;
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
            current_local_timestamp(),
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
    let onto_oid = read_oid_file(&apply_dir.join("onto")).ok().flatten();
    let autostash = read_oid_file(&apply_dir.join("autostash")).ok().flatten();
    let quiet = read_optional_string(&apply_dir.join("quiet"))
        .ok()
        .flatten()
        .is_some_and(|s| s.trim() == "t");
    let verbose = read_optional_string(&apply_dir.join("verbose"))
        .ok()
        .flatten()
        .is_some_and(|s| s.trim() == "t");
    let final_head = repo.refs().read_head()?.id();

    if let Some(fh) = final_head {
        if head_name.starts_with("refs/") {
            let action = rebase_reflog_action();
            let onto_hex = onto_oid.unwrap_or(fh).to_hex();
            let branch_ref = RefName::from_raw(&head_name);
            repo.refs().update_no_deref(
                &branch_ref,
                &fh,
                orig_head.as_ref(),
                Some(&format!(
                    "{} (finish): {} onto {}",
                    action, head_name, onto_hex
                )),
            )?;
            let head_ref = RefName::from_raw("HEAD");
            repo.refs().set_symbolic(
                &head_ref,
                &head_name,
                Some(&format!("{} (finish): returning to {}", action, head_name)),
            )?;
        }
    }

    if rebase_notes_rewrite_enabled(repo) {
        copy_notes_from_rewritten_list(repo, &apply_dir.join("rewritten-list"))?;
    }

    let _ = remove_file_if_exists(&gd.join("REBASE_HEAD"));
    let _ = remove_dir_if_exists(&apply_dir);

    if let Some(st) = autostash {
        restore_autostash_oid(repo, &st, quiet)?;
    }

    if !quiet {
        eprintln!("Successfully rebased and updated {}.", head_name);
    }
    emit_rebase_diffstat(repo, orig_head, onto_oid, verbose, show_stat, quiet)?;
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
                let target_label = read_oid_file(&apply_dir.join("original-commit"))
                    .ok()
                    .flatten()
                    .or_else(|| read_oid_file(&gd.join("REBASE_HEAD")).ok().flatten())
                    .map(|oid| oid.to_hex())
                    .unwrap_or_else(|| "REBASE_HEAD".to_string());
                crate::repo::write_git_trace(
                    "GIT_TRACE",
                    &format!("trace: built-in: git show {}\n", target_label),
                );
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
                checkout_tree_case_aware(
                    repo,
                    &mut index,
                    None,
                    &target_tree,
                    &CheckoutTreeOptions {
                        force: true,
                        ..CheckoutTreeOptions::default()
                    },
                )?;
                index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;

                let action = rebase_reflog_action();
                let head_ref = RefName::from_raw("HEAD");
                // Reattach symbolic HEAD without modifying the branch ref or its reflog (`t3407.6`, `t3406`).
                if head_name.starts_with("refs/") {
                    repo.refs().set_symbolic(
                        &head_ref,
                        &head_name,
                        Some(&format!("{} (abort): returning to {}", action, head_name)),
                    )?;
                } else {
                    let cur_head = repo.refs().read_head()?.id();
                    repo.refs().update_no_deref(
                        &head_ref,
                        &oh,
                        cur_head.as_ref(),
                        Some(&format!("{} (abort): returning to {}", action, oh.to_hex())),
                    )?;
                }
            }
            let _ = remove_file_if_exists(&gd.join("MERGE_RR"));
            let _ = remove_file_if_exists(&gd.join("REBASE_HEAD"));
            let _ = remove_dir_if_exists(&apply_dir);
            if let Some(st) = autostash {
                restore_autostash_oid(repo, &st, false)?;
            }
            Ok(0)
        }
        RebaseControl::Skip => {
            let _ = remove_file_if_exists(&gd.join("MERGE_RR"));
            let mut index = repo.index()?;
            if let Some(cur) = repo.refs().read_head()?.id() {
                let cur_tree = *load_commit_obj(repo.odb(), &cur)?.tree();
                checkout_tree_case_aware(
                    repo,
                    &mut index,
                    None,
                    &cur_tree,
                    &CheckoutTreeOptions {
                        force: true,
                        ..CheckoutTreeOptions::default()
                    },
                )?;
                index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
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
            crate::cmd::merge::run_rerere_auto(repo, false)?;
            let index = repo.index()?;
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
                    append_rewritten_list_entry(
                        &apply_dir.join("rewritten-list"),
                        &orig_cid,
                        &new_oid,
                    );
                    let action = rebase_reflog_action();
                    let head_ref = RefName::from_raw("HEAD");
                    repo.refs().update_no_deref(
                        &head_ref,
                        &new_oid,
                        Some(&cur_head),
                        Some(&format!("{} (pick): {}", action, orig_commit.subject())),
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
    if stop_base == Some(tip) {
        return Ok(());
    }
    // Walk the rebased DAG `stop_base..tip` in topological parent-first order so both linear
    // histories and `rebase -r` / `--root` merge graphs preserve full topology while rewriting
    // author/committer dates (`t3436` #5, #6, #8, #10..#15, #18).
    let mut walk = RevWalk::new(repo.odb());
    walk.set_order(Order::Topo);
    walk.push(tip);
    if let Some(base) = stop_base {
        walk.hide(base);
    }
    let mut oids = walk.collect_all()?;
    if oids.is_empty() {
        return Ok(());
    }
    oids.reverse();

    let now_ts = current_local_timestamp();
    let copy_notes = rebase_notes_rewrite_enabled(repo);
    let mut remap: HashMap<ObjectId, ObjectId> = HashMap::new();
    let mut rewritten_pairs: Vec<(ObjectId, ObjectId)> = Vec::new();

    for old_oid in oids {
        let c = load_commit_obj(repo.odb(), &old_oid)?;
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
        let parents: Vec<ObjectId> = c
            .parents()
            .iter()
            .map(|p| remap.get(p).copied().unwrap_or(*p))
            .collect();
        let rewritten = Commit::new(
            *c.tree(),
            parents,
            author,
            committer,
            c.extra_headers().to_vec(),
            c.message().to_string(),
        );
        let new_oid = repo.odb().write(ObjectKind::Commit, &rewritten.serialize())?;
        remap.insert(old_oid, new_oid);
        if copy_notes && old_oid != new_oid {
            rewritten_pairs.push((old_oid, new_oid));
        }
    }

    let new_tip = remap.get(&tip).copied().unwrap_or(tip);
    if new_tip != tip {
        let action = rebase_reflog_action();
        let head_ref = RefName::from_raw("HEAD");
        repo.refs().update(
            &head_ref,
            &new_tip,
            Some(&tip),
            Some(&format!("{} (finish)", action)),
        )?;
        for (old_oid, new_oid) in rewritten_pairs {
            crate::cmd::odb::copy_notes_on_rewrite(repo, "rebase", &old_oid, &new_oid)?;
        }
    }
    Ok(())
}

// ===========================================================================
// Rerere, reschedule-failed-exec & Git 2.39.5 CLI autosquash helpers
// ===========================================================================

fn current_local_timestamp() -> rgit_object::Timestamp {
    let secs = crate::cli_util::current_unix_seconds();
    let tz_minutes = crate::cli_util::local_tz_offset_minutes(secs);
    rgit_object::Timestamp::new(secs, tz_minutes)
}

fn write_rerere_autoupdate_state(state_dir: &Path, opt: Option<bool>) {
    let path = state_dir.join(ALLOW_RERERE_AUTOUPDATE_FILE);
    match opt {
        Some(true) => {
            let _ = write_file_atomic(&path, b"--rerere-autoupdate\n");
        }
        Some(false) => {
            let _ = write_file_atomic(&path, b"--no-rerere-autoupdate\n");
        }
        None => {
            let _ = remove_file_if_exists(&path);
        }
    }
}

fn resolve_rerere_autoupdate(config: &Config, state_dir: &Path, cli_opt: Option<bool>) -> bool {
    if let Some(v) = cli_opt {
        return v;
    }
    if let Ok(Some(raw)) = read_optional_string(&state_dir.join(ALLOW_RERERE_AUTOUPDATE_FILE)) {
        match raw.trim() {
            "--rerere-autoupdate" => return true,
            "--no-rerere-autoupdate" => return false,
            _ => {}
        }
    }
    config_bool(config, "rerere.autoupdate", false)
}

fn maybe_reschedule_failed_exec(rm_dir: &Path, res: &mut RebaseResult) -> Result<(), CliError> {
    if !rm_dir.join(RESCHEDULE_FAILED_EXEC_FILE).is_file() {
        return Ok(());
    }
    let Some(stop_raw) = read_optional_string(&rm_dir.join(RGIT_STOP_REASON_FILE))
        .ok()
        .flatten()
    else {
        return Ok(());
    };
    let stop_line = stop_raw.trim_end_matches(['\r', '\n']);
    let Some(cmd) = stop_line.strip_prefix("exec ") else {
        return Ok(());
    };
    let todo_path = rm_dir.join("git-rebase-todo");
    let existing = read_optional_string(&todo_path).ok().flatten().unwrap_or_default();
    let mut updated = format!("exec {}\n", cmd);
    updated.push_str(&existing);
    write_file_atomic(&todo_path, updated.as_bytes())
        .map_err(|e| CliError::fatal(e.to_string()))?;
    res.messages.push(
        "hint: It has been rescheduled; To edit the command before continuing, please\n\
         hint: edit the todo list first:\n\
         hint: \n\
         hint:     git rebase --edit-todo\n\
         hint:     git rebase --continue"
            .to_string(),
    );
    Ok(())
}

/// Computes Git's unwrapped `%s` commit subject by joining non-blank lines in the first
/// paragraph with single spaces (`t3415` #22).
fn unwrap_commit_subject(message: &str) -> String {
    let mut out = String::new();
    let mut started = false;
    for raw_line in message.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.trim().is_empty() {
            if started {
                break;
            }
            continue;
        }
        if started {
            out.push(' ');
        }
        out.push_str(line);
        started = true;
    }
    out
}

/// Parses a single leading `fixup! `, `squash! `, or `amend! ` prefix, returning the target
/// todo command (`"fixup"`, `"squash"`, `"fixup -C"`) and the remaining target text with extra
/// leading spaces stripped.
fn parse_autosquash_prefix(subject: &str) -> Option<(&'static str, &str)> {
    let (action, rest) = if let Some(r) = subject.strip_prefix("fixup! ") {
        ("fixup", r)
    } else if let Some(r) = subject.strip_prefix("squash! ") {
        ("squash", r)
    } else if let Some(r) = subject.strip_prefix("amend! ") {
        ("fixup -C", r)
    } else {
        return None;
    };
    let trimmed = rest.trim_start_matches([' ', '\t']);
    if trimmed.is_empty() {
        None
    } else {
        Some((action, trimmed))
    }
}

fn is_hex_oid_prefix(s: &str) -> bool {
    s.len() >= 4 && s.len() <= 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Finds the earliest target index `j < idx` matching `items[idx]`'s autosquash prefix,
/// checking strictly earlier entries ONLY (preventing self-cycles).
/// Each item is `Option<(hex_oid, unwrapped_subject)>` (`None` for non-pick lines).
fn find_cli_autosquash_target(
    items: &[Option<(String, String)>],
    idx: usize,
) -> Option<(&'static str, usize)> {
    let (_, subject) = items[idx].as_ref()?;
    let (action, after_first) = parse_autosquash_prefix(subject)?;

    let mut after_all = after_first;
    while let Some((_, next)) = parse_autosquash_prefix(after_all) {
        after_all = next;
    }

    // Pass 1: subject prefix match with `after_first` against strictly earlier commits `0..idx`.
    for (j, entry) in items.iter().enumerate().take(idx) {
        if let Some((_, earlier_subj)) = entry {
            if earlier_subj.starts_with(after_first) {
                return Some((action, j));
            }
        }
    }

    // Pass 2: hex OID prefix match (len >= 4) against ALL earlier commits `0..idx`,
    // including earlier fixup/squash commits (`t3415` #24 `XZWY`).
    if is_hex_oid_prefix(after_first) {
        let needle_lower = after_first.to_ascii_lowercase();
        let mut matched: Option<usize> = None;
        let mut ambiguous = false;
        for (j, entry) in items.iter().enumerate().take(idx) {
            if let Some((earlier_hex, _)) = entry {
                if earlier_hex.starts_with(&needle_lower) {
                    if matched.is_some() {
                        ambiguous = true;
                        break;
                    }
                    matched = Some(j);
                }
            }
        }
        if !ambiguous {
            if let Some(j) = matched {
                return Some((action, j));
            }
        }
    }

    // Pass 3: chained prefix (`fixup! squash! foo` -> `after_all = "foo"`).
    if after_all != after_first {
        for (j, entry) in items.iter().enumerate().take(idx) {
            if let Some((_, earlier_subj)) = entry {
                if earlier_subj.starts_with(after_all) {
                    return Some((action, j));
                }
            }
        }
    }

    None
}

/// Parses a todo line's OID token and trailing suffix when it begins with a commit-pick/squash/fixup
/// action (`pick`/`p`/`fixup`/`f`/`squash`/`s`, including `fixup -c`/`fixup -C`).
fn parse_todo_commit_action_line(
    odb: &Odb,
    line: &str,
    allow_squash_fixup: bool,
) -> Option<(ObjectId, String, String)> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let rest = if let Some(r) = trimmed
        .strip_prefix("pick ")
        .or_else(|| trimmed.strip_prefix("p "))
    {
        r.trim_start()
    } else if allow_squash_fixup {
        if let Some(r) = trimmed
            .strip_prefix("fixup ")
            .or_else(|| trimmed.strip_prefix("f "))
        {
            let r = r.trim_start();
            r.strip_prefix("-C ")
                .or_else(|| r.strip_prefix("-c "))
                .map(str::trim_start)
                .unwrap_or(r)
        } else if let Some(r) = trimmed
            .strip_prefix("squash ")
            .or_else(|| trimmed.strip_prefix("s "))
        {
            r.trim_start()
        } else {
            return None;
        }
    } else {
        return None;
    };

    let token_end = rest
        .find(|c: char| c.is_ascii_whitespace())
        .unwrap_or(rest.len());
    let token = &rest[..token_end];
    if token.is_empty() {
        return None;
    }
    let suffix = &rest[token_end..];
    let oid = match ObjectId::from_hex(token) {
        Ok(id) => id,
        Err(_) => match odb.resolve_prefix(token) {
            Ok(matches) if matches.len() == 1 => matches[0],
            _ => return None,
        },
    };
    Some((oid, token.to_string(), suffix.to_string()))
}

/// Restores chronological `pick` lines from a todo list that `rgit-merge-rebase` pre-reordered
/// because `rebase.autosquash=true` was set in gitconfig (used for explicit `--no-autosquash`
/// and before running `apply_cli_autosquash_todo`).
fn restore_chronological_pick_todo(
    odb: &Odb,
    todo_text: &str,
    orig_order: &HashMap<ObjectId, usize>,
) -> String {
    let mut commit_lines: Vec<(usize, usize, String)> = Vec::new();
    let mut other_lines: Vec<String> = Vec::new();
    let mut has_non_comment_other = false;

    for (seq, line) in todo_text.lines().enumerate() {
        if let Some((oid, token, suffix)) = parse_todo_commit_action_line(odb, line, true) {
            let order = orig_order.get(&oid).copied().unwrap_or(usize::MAX);
            commit_lines.push((order, seq, format!("pick {}{}", token, suffix)));
        } else {
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                has_non_comment_other = true;
            }
            other_lines.push(line.to_string());
        }
    }

    if has_non_comment_other || commit_lines.is_empty() {
        return todo_text.to_string();
    }

    commit_lines.sort_by_key(|(order, seq, _)| (*order, *seq));
    let mut out = String::new();
    for (_, _, line) in commit_lines {
        out.push_str(&line);
        out.push('\n');
    }
    for line in other_lines {
        out.push_str(&line);
        out.push('\n');
    }
    out
}

/// Applies full Git 2.39.5 `--autosquash` reordering over a todo list:
/// - Unwrapped first-paragraph subject matching (`t3415` #22).
/// - Hex OID prefix matching against ALL strictly earlier commits including fixup/squash (`t3415` #24).
/// - Tree DFS preorder attachment for nested fixup-a-fixup (`XZWY`).
/// - Self-cycle safety (`j < i` strictly).
/// - `amend!` -> `fixup -C`, `fixup!` -> `fixup`, `squash!` -> `squash`.
fn apply_cli_autosquash_todo(odb: &Odb, todo_text: &str) -> String {
    let raw_lines: Vec<&str> = todo_text.lines().collect();
    let n = raw_lines.len();
    let mut match_items: Vec<Option<(String, String)>> = Vec::with_capacity(n);
    let mut pick_parts: Vec<Option<(String, String)>> = Vec::with_capacity(n);

    for &line in &raw_lines {
        if let Some((oid, token, suffix)) = parse_todo_commit_action_line(odb, line, false) {
            if let Ok(commit) = load_commit_obj(odb, &oid) {
                let subj = unwrap_commit_subject(commit.message());
                match_items.push(Some((oid.to_hex(), subj)));
                pick_parts.push(Some((token, suffix)));
                continue;
            }
        }
        match_items.push(None);
        pick_parts.push(None);
    }

    let mut rewritten: Vec<String> = raw_lines.iter().map(|s| (*s).to_string()).collect();
    let mut attached_to: Vec<Option<usize>> = vec![None; n];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];

    for i in 0..n {
        if let Some((action, target)) = find_cli_autosquash_target(&match_items, i) {
            if let Some((ref token, ref suffix)) = pick_parts[i] {
                rewritten[i] = format!("{} {}{}", action, token, suffix);
                attached_to[i] = Some(target);
                children[target].push(i);
            }
        }
    }

    fn emit_dfs(idx: usize, lines: &[String], children: &[Vec<usize>], out: &mut String) {
        out.push_str(&lines[idx]);
        out.push('\n');
        for &child in &children[idx] {
            emit_dfs(child, lines, children, out);
        }
    }

    let mut out = String::new();
    for i in 0..n {
        if attached_to[i].is_none() {
            emit_dfs(i, &rewritten, &children, &mut out);
        }
    }
    out
}

/// Returns `true` if any commit in the linear range `base..tip` would match an earlier commit
/// under `--autosquash` (used so no-op/misspelled autosquash preserves original OIDs in `t3415` #6).
fn commits_would_autosquash(
    odb: &Odb,
    base: &ObjectId,
    tip: &ObjectId,
) -> Result<bool, CliError> {
    let mut oids = Vec::new();
    let mut cur = *tip;
    while cur != *base {
        let c = load_commit_obj(odb, &cur)?;
        let next = if c.parents().len() == 1 {
            Some(c.parents()[0])
        } else {
            None
        };
        oids.push((cur, c));
        match next {
            Some(p) => cur = p,
            None => break,
        }
    }
    oids.reverse();
    let items: Vec<Option<(String, String)>> = oids
        .into_iter()
        .map(|(oid, c)| Some((oid.to_hex(), unwrap_commit_subject(c.message()))))
        .collect();
    for i in 0..items.len() {
        if find_cli_autosquash_target(&items, i).is_some() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Comments out leading `squash! ` / `fixup! ` / `amend! ` subject lines inside `#2+` sections
/// of a squash-chain message draft and elides the duplicate blank lines so `strip_merge_msg_comments`
/// produces exact Git 2.39.5 single-blank-line paragraph separation (`t3415` #4, #5, #7, #9, #10, #13, #18).
fn comment_autosquash_subjects_in_squash_draft(draft: &str) -> String {
    if !draft.starts_with("# This is a combination of ") {
        return draft.to_string();
    }
    let lines: Vec<&str> = draft.lines().collect();
    let mut out = String::with_capacity(draft.len() + 32);
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i];
        out.push_str(line);
        out.push('\n');
        i += 1;

        let is_subsequent_msg_header = line.starts_with("# This is the commit message #")
            && line.ends_with(':');
        if !is_subsequent_msg_header {
            continue;
        }

        // Collect this section up to the next squash-chain header comment (or EOF).
        let sec_start = i;
        while i < lines.len()
            && !lines[i].starts_with("# This is the commit message #")
            && !lines[i].starts_with("# The commit message #")
        {
            i += 1;
        }
        let sec = &lines[sec_start..i];

        // Find the first non-blank line in the section.
        let mut first_non_blank = 0usize;
        while first_non_blank < sec.len() && sec[first_non_blank].trim().is_empty() {
            first_non_blank += 1;
        }

        if first_non_blank < sec.len()
            && (sec[first_non_blank].starts_with("squash! ")
                || sec[first_non_blank].starts_with("fixup! ")
                || sec[first_non_blank].starts_with("amend! "))
        {
            // Comment out the autosquash subject line and elide leading blank lines after it
            // so the single blank line left at the end of the previous section separates paragraphs.
            out.push_str("# ");
            out.push_str(sec[first_non_blank]);
            out.push('\n');
            let mut body_idx = first_non_blank + 1;
            while body_idx < sec.len() && sec[body_idx].trim().is_empty() {
                body_idx += 1;
            }
            for &body_line in &sec[body_idx..] {
                out.push_str(body_line);
                out.push('\n');
            }
        } else {
            for &sec_line in sec {
                out.push_str(sec_line);
                out.push('\n');
            }
        }
    }

    out
}

// ===========================================================================
// Notes rewrite helpers (`notes.rewrite.rebase` & `notes.rewriteRef`)
// ===========================================================================

fn rebase_notes_rewrite_enabled(repo: &Repo) -> bool {
    let enabled = repo
        .config()
        .get_bool("notes.rewrite.rebase")
        .and_then(|r| r.ok())
        .unwrap_or(true);
    if !enabled {
        return false;
    }
    let has_ref = !repo.config().get_all("notes.rewriteref").is_empty()
        || std::env::var("GIT_NOTES_REWRITE_REF")
            .ok()
            .is_some_and(|s| !s.is_empty());
    if !has_ref {
        return false;
    }
    let mode = std::env::var("GIT_NOTES_REWRITE_MODE")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| repo.config().get("notes.rewritemode"))
        .unwrap_or_else(|| "concatenate".to_string());
    !mode.eq_ignore_ascii_case("ignore")
}

fn append_rewritten_list_entry(list_path: &Path, old_oid: &ObjectId, new_oid: &ObjectId) {
    if let Ok(mut f) = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(list_path)
    {
        let _ = writeln!(f, "{} {}", old_oid.to_hex(), new_oid.to_hex());
    }
}

fn read_rewritten_list_pairs(list_path: &Path) -> Vec<(ObjectId, ObjectId)> {
    let Ok(text) = fs::read_to_string(list_path) else {
        return Vec::new();
    };
    let mut pairs = Vec::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        if let (Some(old_s), Some(new_s)) = (parts.next(), parts.next()) {
            if let (Ok(old_oid), Ok(new_oid)) =
                (ObjectId::from_hex(old_s), ObjectId::from_hex(new_s))
            {
                pairs.push((old_oid, new_oid));
            }
        }
    }
    pairs
}

fn copy_notes_from_rewritten_list(repo: &Repo, list_path: &Path) -> Result<(), CliError> {
    for (old_oid, new_oid) in read_rewritten_list_pairs(list_path) {
        crate::cmd::odb::copy_notes_on_rewrite(repo, "rebase", &old_oid, &new_oid)?;
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct RebaseOrigCommitMeta {
    oid: ObjectId,
    author_name: String,
    author_email: String,
    author_when_secs: i64,
    author_tz_mins: i16,
    message: String,
    subject: String,
}

fn orig_commit_meta(odb: &Odb, oid: ObjectId) -> Option<RebaseOrigCommitMeta> {
    let c = load_commit_obj(odb, &oid).ok()?;
    Some(RebaseOrigCommitMeta {
        oid,
        author_name: c.author().name().to_string(),
        author_email: c.author().email().to_string(),
        author_when_secs: c.author().when().seconds(),
        author_tz_mins: c.author().when().tz_minutes(),
        message: c.message().to_string(),
        subject: c.subject().to_string(),
    })
}

fn collect_rebase_orig_commits(
    odb: &Odb,
    range_base: Option<ObjectId>,
    orig_head: ObjectId,
) -> Result<Vec<RebaseOrigCommitMeta>, CliError> {
    let mut walk = RevWalk::new(odb);
    walk.set_order(Order::Topo);
    walk.push(orig_head);
    if let Some(base) = range_base {
        walk.hide(base);
    }
    let mut oids = walk.collect_all()?;
    oids.reverse();
    Ok(oids
        .into_iter()
        .filter_map(|oid| orig_commit_meta(odb, oid))
        .collect())
}

fn collect_remaining_todo_orig_commits(
    odb: &Odb,
    gd: &Path,
    rm_dir: &Path,
    include_stopped: bool,
) -> Vec<RebaseOrigCommitMeta> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    if include_stopped {
        if let Some(stopped) = RebaseMergeState::read_stopped_sha(gd)
            .ok()
            .flatten()
            .or_else(|| read_oid_file(&gd.join("REBASE_HEAD")).ok().flatten())
        {
            if seen.insert(stopped) {
                if let Some(meta) = orig_commit_meta(odb, stopped) {
                    out.push(meta);
                }
            }
        }
    }
    if let Ok(todo_text) = fs::read_to_string(rm_dir.join("git-rebase-todo")) {
        for line in todo_text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            let Some(verb) = parts.next() else {
                continue;
            };
            if matches!(
                verb,
                "pick" | "p" | "reword" | "r" | "edit" | "e" | "squash" | "s" | "fixup" | "f"
            ) {
                let Some(tok) = parts.next() else {
                    continue;
                };
                let resolved = ObjectId::from_hex(tok).ok().or_else(|| {
                    odb.resolve_prefix(tok)
                        .ok()
                        .filter(|v| v.len() == 1)
                        .map(|v| v[0])
                });
                if let Some(oid) = resolved {
                    if seen.insert(oid) {
                        if let Some(meta) = orig_commit_meta(odb, oid) {
                            out.push(meta);
                        }
                    }
                }
            }
        }
    }
    out
}

fn copy_notes_for_rebased_range(
    repo: &Repo,
    onto: Option<ObjectId>,
    new_head: ObjectId,
    pre_pairs: &[(ObjectId, ObjectId)],
    orig_commits: &[RebaseOrigCommitMeta],
) -> Result<(), CliError> {
    let mut covered_new = HashSet::new();
    for (old_oid, new_oid) in pre_pairs {
        crate::cmd::odb::copy_notes_on_rewrite(repo, "rebase", old_oid, new_oid)?;
        covered_new.insert(*new_oid);
    }
    if orig_commits.is_empty() {
        return Ok(());
    }
    let mut walk = RevWalk::new(repo.odb());
    walk.set_order(Order::Topo);
    walk.push(new_head);
    if let Some(base) = onto {
        walk.hide(base);
    }
    let mut new_oids = walk.collect_all()?;
    new_oids.reverse();

    let mut used_orig = vec![false; orig_commits.len()];
    for new_oid in new_oids {
        if covered_new.contains(&new_oid) {
            continue;
        }
        let Ok(nc) = load_commit_obj(repo.odb(), &new_oid) else {
            continue;
        };
        // Exact match on author identity + timestamp + full message first.
        let mut matched_idx = orig_commits.iter().enumerate().position(|(i, om)| {
            !used_orig[i]
                && om.author_name == nc.author().name()
                && om.author_email == nc.author().email()
                && om.author_when_secs == nc.author().when().seconds()
                && om.author_tz_mins == nc.author().when().tz_minutes()
                && om.message == nc.message()
        });
        // Fallback match on author identity + message (handles `--reset-author-date`).
        if matched_idx.is_none() {
            matched_idx = orig_commits.iter().enumerate().position(|(i, om)| {
                !used_orig[i]
                    && om.author_name == nc.author().name()
                    && om.author_email == nc.author().email()
                    && om.message == nc.message()
            });
        }
        // Fallback match on author identity + subject (handles `--signoff` / minor edits).
        if matched_idx.is_none() {
            let subj = nc.subject();
            matched_idx = orig_commits.iter().enumerate().position(|(i, om)| {
                !used_orig[i]
                    && om.author_name == nc.author().name()
                    && om.author_email == nc.author().email()
                    && om.subject == subj
            });
        }
        if let Some(idx) = matched_idx {
            used_orig[idx] = true;
            crate::cmd::odb::copy_notes_on_rewrite(
                repo,
                "rebase",
                &orig_commits[idx].oid,
                &new_oid,
            )?;
        }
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
    onto_oid: Option<ObjectId>,
    quiet: bool,
    verbose: bool,
    show_stat: bool,
) -> Result<i32, CliError> {
    if !quiet {
        for msg in &res.messages {
            if msg.starts_with("error:")
                || msg.starts_with("fatal:")
                || msg.starts_with("hint:")
                || msg.starts_with("warning:")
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
        let stop_reason = rebase_stop_reason(repo.paths()).ok().flatten();
        if !quiet {
            if let Some(reason) = stop_reason.as_ref() {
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
                        // The library already emits Git's single "You can amend..."
                        // hint when it stops on an `edit` command; do not duplicate it.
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
        // A `break`, `edit`, or `reword` instruction is an intentional successful pause:
        // Git's `rebase -i` exits 0 so chained `&&` invocations continue (`t3418.2`, `t3436.4`).
        // A `--empty=ask` rebase also pauses via a synthetic `break` line, but Git reports
        // that as a failure (the apply/empty prompt requires `--skip`/`--continue`).
        // Conflicts and failed `exec` commands remain non-zero as well.
        let synthetic_empty_ask_break = RebaseMergeState::dir(repo.paths().git_dir())
            .join(RGIT_EMPTY_ASK_BREAK_FILE)
            .is_file();
        return match stop_reason {
            Some(RebaseStopReason::Break) if synthetic_empty_ask_break => Ok(1),
            Some(RebaseStopReason::Break)
            | Some(RebaseStopReason::Edit { .. })
            | Some(RebaseStopReason::Reword { .. }) => Ok(0),
            _ => Ok(1),
        };
    }

    emit_rebase_diffstat(repo, orig_head, onto_oid, verbose, show_stat, quiet)?;
    Ok(0)
}

/// Emits Git 2.39.5 `rebase --stat` / `-v --stat` output comparing
/// `merge_base(orig_head, onto)` (or the empty tree for unrelated histories) to `onto`.
fn emit_rebase_diffstat(
    repo: &Repo,
    orig_head: Option<ObjectId>,
    onto_oid: Option<ObjectId>,
    verbose: bool,
    show_stat: bool,
    quiet: bool,
) -> Result<(), CliError> {
    if !show_stat || quiet {
        return Ok(());
    }
    let (Some(oh), Some(onto)) = (orig_head, onto_oid) else {
        return Ok(());
    };
    let bases = merge_base_all(repo.odb(), &oh, &onto)?;
    let orig_merge_base = bases.first().copied();
    let (old_tree, new_tree) = match orig_merge_base {
        Some(mb) => (
            *load_commit_obj(repo.odb(), &mb)?.tree(),
            *load_commit_obj(repo.odb(), &onto)?.tree(),
        ),
        None => (empty_tree_id(), *load_commit_obj(repo.odb(), &onto)?.tree()),
    };
    let mut stdout = io::stdout();
    if verbose {
        match orig_merge_base {
            Some(mb) => writeln!(stdout, "Changes from {} to {}:", mb.to_hex(), onto.to_hex())?,
            None => writeln!(stdout, "Changes to {}:", onto.to_hex())?,
        }
    }
    if old_tree != new_tree {
        let mut diff_opts = DiffCliOpts::default();
        diff_opts.stat = true;
        diff_opts.any_format_explicit = true;
        let _ = render_tree_diff(
            repo,
            Some(&old_tree),
            Some(&new_tree),
            None,
            &diff_opts,
            &mut stdout,
        );
    }
    Ok(())
}

// ===========================================================================
// Git 2.39.5 Reflog Normalization around `rgit-merge-rebase` calls (`t3406`)
// ===========================================================================

struct ReflogSnapshot {
    head_log_path: std::path::PathBuf,
    head_len: usize,
    branch_ref: Option<String>,
    branch_log_path: Option<std::path::PathBuf>,
    branch_len: usize,
    branch_old_bytes: Option<Vec<u8>>,
    branch_old_tip: Option<ObjectId>,
}

enum ReflogNormalizeMode<'a> {
    Start { onto_name: &'a str },
    Continue,
    Skip,
    Abort { target: &'a str, repo: &'a Repo },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RawReflogLine {
    old_hex: String,
    new_hex: String,
    ident: String,
    msg: String,
}

impl RawReflogLine {
    fn parse(line: &str) -> Option<Self> {
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        let (prefix, msg) = trimmed.split_once('\t')?;
        let (old_hex, rest) = prefix.split_once(' ')?;
        let (new_hex, ident) = rest.split_once(' ')?;
        if old_hex.len() != 40 || new_hex.len() != 40 {
            return None;
        }
        Some(Self {
            old_hex: old_hex.to_string(),
            new_hex: new_hex.to_string(),
            ident: ident.to_string(),
            msg: msg.to_string(),
        })
    }

    fn format(&self) -> String {
        format!(
            "{} {} {}\t{}\n",
            self.old_hex, self.new_hex, self.ident, self.msg
        )
    }
}

fn capture_reflog_snapshot(repo: &Repo, head_name: Option<&str>) -> ReflogSnapshot {
    let head_log_path = repo.paths().git_dir().join("logs").join("HEAD");
    let head_len = fs::metadata(&head_log_path)
        .map(|m| m.len() as usize)
        .unwrap_or(0);

    let branch_ref = head_name
        .filter(|hn| hn.starts_with("refs/"))
        .map(str::to_string);
    let branch_log_path = branch_ref
        .as_deref()
        .map(|hn| repo.paths().common_dir().join("logs").join(hn));
    let branch_old_bytes = branch_log_path.as_deref().and_then(|p| fs::read(p).ok());
    let branch_len = branch_old_bytes.as_ref().map_or(0, Vec::len);
    let branch_old_tip = branch_ref
        .as_deref()
        .and_then(|hn| repo.refs().resolve(hn).ok().flatten());

    ReflogSnapshot {
        head_log_path,
        head_len,
        branch_ref,
        branch_log_path,
        branch_len,
        branch_old_bytes,
        branch_old_tip,
    }
}

fn rewrite_rebase_action_prefix(msg: &str, action: &str) -> String {
    if let Some(rest) = msg.strip_prefix("rebase (") {
        format!("{} ({}", action, rest)
    } else {
        msg.to_string()
    }
}

fn normalize_head_reflog_lines(
    appended: &str,
    action: &str,
    mode: &ReflogNormalizeMode<'_>,
) -> String {
    let raw_lines: Vec<&str> = appended.lines().collect();
    if raw_lines.is_empty() {
        return String::new();
    }

    if let ReflogNormalizeMode::Abort { target, .. } = mode {
        let parsed: Vec<RawReflogLine> = raw_lines
            .iter()
            .filter_map(|l| RawReflogLine::parse(l))
            .collect();
        if let (Some(first), Some(last)) = (parsed.first(), parsed.last()) {
            let collapsed = RawReflogLine {
                old_hex: first.old_hex.clone(),
                new_hex: last.new_hex.clone(),
                ident: last.ident.clone(),
                msg: format!("{} (abort): returning to {}", action, target),
            };
            return collapsed.format();
        }
    }

    let mut out = String::new();
    let mut i = 0;
    while i < raw_lines.len() {
        let Some(mut cur) = RawReflogLine::parse(raw_lines[i]) else {
            out.push_str(raw_lines[i]);
            out.push('\n');
            i += 1;
            continue;
        };

        match mode {
            ReflogNormalizeMode::Start { onto_name } => {
                if cur.msg == "rebase (start)" {
                    cur.msg = format!("{} (start): checkout {}", action, onto_name);
                    out.push_str(&cur.format());
                    if raw_lines
                        .get(i + 1)
                        .and_then(|l| RawReflogLine::parse(l))
                        .is_some_and(|nxt| nxt.msg.starts_with("reset: moving to "))
                    {
                        i += 2;
                        continue;
                    }
                    i += 1;
                } else if cur.msg.starts_with("rebase (start): ")
                    || cur.msg.starts_with("rebase (reset): ")
                {
                    cur.msg = rewrite_rebase_action_prefix(&cur.msg, action);
                    out.push_str(&cur.format());
                    if raw_lines
                        .get(i + 1)
                        .and_then(|l| RawReflogLine::parse(l))
                        .is_some_and(|nxt| nxt.msg.starts_with("reset: moving to "))
                    {
                        i += 2;
                        continue;
                    }
                    i += 1;
                } else if i == 0 && cur.msg.starts_with("reset: moving to ") {
                    // Fast-forward rebase via `perform_fast_forward`: first entry is checkout onto.
                    cur.msg = format!("{} (start): checkout {}", action, onto_name);
                    out.push_str(&cur.format());
                    i += 1;
                } else {
                    cur.msg = rewrite_rebase_action_prefix(&cur.msg, action);
                    out.push_str(&cur.format());
                    i += 1;
                }
            }
            ReflogNormalizeMode::Continue => {
                if cur.msg.starts_with("rebase (reset): ") {
                    cur.msg = rewrite_rebase_action_prefix(&cur.msg, action);
                    out.push_str(&cur.format());
                    if raw_lines
                        .get(i + 1)
                        .and_then(|l| RawReflogLine::parse(l))
                        .is_some_and(|nxt| nxt.msg.starts_with("reset: moving to "))
                    {
                        i += 2;
                        continue;
                    }
                    i += 1;
                } else {
                    cur.msg = rewrite_rebase_action_prefix(&cur.msg, action);
                    out.push_str(&cur.format());
                    i += 1;
                }
            }
            ReflogNormalizeMode::Skip => {
                if cur.msg.starts_with("reset: moving to ") {
                    i += 1;
                    continue;
                }
                cur.msg = rewrite_rebase_action_prefix(&cur.msg, action);
                out.push_str(&cur.format());
                i += 1;
            }
            ReflogNormalizeMode::Abort { .. } => {
                unreachable!()
            }
        }
    }
    out
}

fn normalize_branch_reflog_lines(appended: &str, action: &str) -> String {
    let raw_lines: Vec<&str> = appended.lines().collect();
    if raw_lines.is_empty() {
        return String::new();
    }

    // Collapse fast-forward `reset: moving to ...` + `rebase (finish): ...` into a single
    // branch reflog entry so `<branch>@{1}` points to pre-rebase tip (`t3406` #13/#18/#23/#28).
    if raw_lines.len() == 2 {
        if let (Some(l0), Some(l1)) = (
            RawReflogLine::parse(raw_lines[0]),
            RawReflogLine::parse(raw_lines[1]),
        ) {
            if l0.msg.starts_with("reset: moving to ") && l1.msg.starts_with("rebase (finish):") {
                let collapsed = RawReflogLine {
                    old_hex: l0.old_hex,
                    new_hex: l1.new_hex,
                    ident: l1.ident,
                    msg: rewrite_rebase_action_prefix(&l1.msg, action),
                };
                return collapsed.format();
            }
        }
    }

    let mut out = String::new();
    for line in raw_lines {
        if let Some(mut cur) = RawReflogLine::parse(line) {
            cur.msg = rewrite_rebase_action_prefix(&cur.msg, action);
            out.push_str(&cur.format());
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn normalize_rebase_reflogs(
    snap: &ReflogSnapshot,
    action: &str,
    mode: ReflogNormalizeMode<'_>,
) {
    // 1. Normalize newly appended HEAD reflog entries.
    if let Ok(bytes) = fs::read(&snap.head_log_path) {
        if bytes.len() > snap.head_len {
            let prefix = &bytes[..snap.head_len];
            let appended = String::from_utf8_lossy(&bytes[snap.head_len..]);
            let normalized = normalize_head_reflog_lines(&appended, action, &mode);
            let mut updated = Vec::with_capacity(prefix.len() + normalized.len());
            updated.extend_from_slice(prefix);
            updated.extend_from_slice(normalized.as_bytes());
            let _ = write_file_atomic(&snap.head_log_path, &updated);
        }
    }

    // 2. Normalize or restore branch reflog entries.
    if let ReflogNormalizeMode::Abort { repo, .. } = mode {
        if let (Some(ref hn), Some(ref log_path)) = (&snap.branch_ref, &snap.branch_log_path) {
            let new_tip = repo.refs().resolve(hn).ok().flatten();
            if snap.branch_old_tip == new_tip {
                match &snap.branch_old_bytes {
                    Some(old_bytes) => {
                        let _ = write_file_atomic(log_path, old_bytes);
                    }
                    None => {
                        let _ = remove_file_if_exists(log_path);
                    }
                }
            }
        }
        return;
    }

    if let Some(ref log_path) = snap.branch_log_path {
        if let Ok(bytes) = fs::read(log_path) {
            if bytes.len() > snap.branch_len {
                let prefix = &bytes[..snap.branch_len];
                let appended = String::from_utf8_lossy(&bytes[snap.branch_len..]);
                let normalized = normalize_branch_reflog_lines(&appended, action);
                let mut updated = Vec::with_capacity(prefix.len() + normalized.len());
                updated.extend_from_slice(prefix);
                updated.extend_from_slice(normalized.as_bytes());
                let _ = write_file_atomic(log_path, &updated);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OID_A: &str = "1111111111111111111111111111111111111111";
    const OID_B: &str = "2222222222222222222222222222222222222222";
    const OID_C: &str = "3333333333333333333333333333333333333333";
    const IDENT: &str = "A U Thor <author@example.com> 1112911993 -0700";

    #[test]
    fn early_option_validation_rejects_bad_context_and_whitespace() {
        let err_c = parse_context_lines("not-a-number").unwrap_err();
        assert!(err_c.message.contains("numerical value"));
        assert_eq!(parse_context_lines("3").unwrap(), 3);

        let err_ws = parse_rebase_whitespace("bad").unwrap_err();
        assert!(err_ws.message.contains("Invalid whitespace option"));
        for valid in ["nowarn", "warn", "fix", "error", "error-all", "strip"] {
            assert_eq!(parse_rebase_whitespace(valid).unwrap(), valid);
        }
    }

    #[test]
    fn up_to_date_and_fast_forward_messages_match_git() {
        assert_eq!(
            format_up_to_date_msg("refs/heads/topic", false),
            "Current branch topic is up to date."
        );
        assert_eq!(
            format_up_to_date_msg("refs/heads/topic", true),
            "Current branch topic is up to date, rebase forced."
        );
        assert_eq!(
            format_up_to_date_msg("detached HEAD", true),
            "HEAD is up to date, rebase forced."
        );
        assert_eq!(format_fast_forward_head_label("detached HEAD"), "HEAD");
        assert_eq!(format_fast_forward_head_label("refs/heads/topic"), "topic");
    }

    #[test]
    fn reflog_normalization_handles_start_ff_skip_and_branch_collapse() {
        let start_raw = format!(
            "{OID_A} {OID_B} {IDENT}\trebase (start)\n\
             {OID_B} {OID_B} {IDENT}\treset: moving to {OID_B}\n\
             {OID_B} {OID_C} {IDENT}\trebase (pick): P\n"
        );
        let norm_start = normalize_head_reflog_lines(
            &start_raw,
            "my-action",
            &ReflogNormalizeMode::Start { onto_name: "main" },
        );
        assert_eq!(
            norm_start,
            format!(
                "{OID_A} {OID_B} {IDENT}\tmy-action (start): checkout main\n\
                 {OID_B} {OID_C} {IDENT}\tmy-action (pick): P\n"
            )
        );

        let ff_head_raw = format!(
            "{OID_A} {OID_B} {IDENT}\treset: moving to {OID_B}\n\
             {OID_B} {OID_B} {IDENT}\trebase (finish): returning to refs/heads/ff\n"
        );
        let norm_ff_head = normalize_head_reflog_lines(
            &ff_head_raw,
            "rebase",
            &ReflogNormalizeMode::Start { onto_name: "main" },
        );
        assert_eq!(
            norm_ff_head,
            format!(
                "{OID_A} {OID_B} {IDENT}\trebase (start): checkout main\n\
                 {OID_B} {OID_B} {IDENT}\trebase (finish): returning to refs/heads/ff\n"
            )
        );

        let ff_branch_raw = format!(
            "{OID_A} {OID_B} {IDENT}\treset: moving to {OID_B}\n\
             {OID_B} {OID_B} {IDENT}\trebase (finish): refs/heads/ff onto {OID_B}\n"
        );
        let norm_ff_branch = normalize_branch_reflog_lines(&ff_branch_raw, "my-action");
        assert_eq!(
            norm_ff_branch,
            format!("{OID_A} {OID_B} {IDENT}\tmy-action (finish): refs/heads/ff onto {OID_B}\n")
        );

        let skip_raw = format!(
            "{OID_B} {OID_B} {IDENT}\treset: moving to {OID_B}\n\
             {OID_B} {OID_C} {IDENT}\trebase (pick): Q\n\
             {OID_C} {OID_C} {IDENT}\trebase (finish): returning to refs/heads/conflicts\n"
        );
        let norm_skip =
            normalize_head_reflog_lines(&skip_raw, "my-action", &ReflogNormalizeMode::Skip);
        assert_eq!(
            norm_skip,
            format!(
                "{OID_B} {OID_C} {IDENT}\tmy-action (pick): Q\n\
                 {OID_C} {OID_C} {IDENT}\tmy-action (finish): returning to refs/heads/conflicts\n"
            )
        );
    }

    fn make_rebase_test_repo(tag: &str) -> (std::path::PathBuf, Repo) {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit-rebase-unit-{}-{}-{}",
            tag,
            std::process::id(),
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
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n[user]\n\tname = Test User\n\temail = test@example.com\n",
        )
        .unwrap();
        let opts = GlobalOpts {
            git_dir: Some(gd),
            work_tree: Some(dir.clone()),
            ..GlobalOpts::default()
        };
        let repo = Repo::open(&opts).unwrap();
        (dir, repo)
    }

    fn write_test_commit(
        odb: &Odb,
        parents: Vec<ObjectId>,
        author: Signature,
        committer: Signature,
        msg: &str,
    ) -> ObjectId {
        let tree = empty_tree_id();
        let _ = odb.write(ObjectKind::Tree, &[]);
        let commit = Commit::new(tree, parents, author, committer, Vec::new(), msg.to_string());
        odb.write(ObjectKind::Commit, &commit.serialize()).unwrap()
    }

    #[test]
    fn apply_cli_autosquash_handles_wrapped_nested_xzwy_self_cycle_and_amend() {
        let (dir, repo) = make_rebase_test_repo("autosquash");
        let sig = Signature::new(
            "A U Thor",
            "author@example.com",
            rgit_object::Timestamp::new(1_112_911_993, 0),
        );

        // 1. Wrapped original subject (`To\nfixup` matched by `fixup! To fixup`) + `amend!` -> `fixup -C`
        let c_wrap = write_test_commit(repo.odb(), vec![], sig.clone(), sig.clone(), "To\nfixup\n");
        let c_other = write_test_commit(
            repo.odb(),
            vec![c_wrap],
            sig.clone(),
            sig.clone(),
            "unrelated commit\n",
        );
        let c_fix = write_test_commit(
            repo.odb(),
            vec![c_other],
            sig.clone(),
            sig.clone(),
            "fixup!  To fixup\n",
        );
        let c_amend = write_test_commit(
            repo.odb(),
            vec![c_fix],
            sig.clone(),
            sig.clone(),
            "amend! To fixup\n\nreplacement subject\n",
        );
        let c_self = write_test_commit(
            repo.odb(),
            vec![c_amend],
            sig.clone(),
            sig.clone(),
            "fixup! self-cycle\n",
        );

        let todo = format!(
            "pick {} To fixup\n\
             pick {} unrelated commit\n\
             pick {} fixup!  To fixup\n\
             pick {} amend! To fixup\n\
             pick {} fixup! self-cycle\n",
            c_wrap.to_hex(),
            c_other.to_hex(),
            c_fix.to_hex(),
            c_amend.to_hex(),
            c_self.to_hex(),
        );
        let out = apply_cli_autosquash_todo(repo.odb(), &todo);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 5);
        assert!(lines[0].starts_with(&format!("pick {}", c_wrap.to_hex())));
        assert!(lines[1].starts_with(&format!("fixup {}", c_fix.to_hex())));
        assert!(lines[2].starts_with(&format!("fixup -C {}", c_amend.to_hex())));
        assert!(lines[3].starts_with(&format!("pick {}", c_other.to_hex())));
        // Self-cycle safety: `fixup! self-cycle` matches no earlier commit so stays `pick`.
        assert!(lines[4].starts_with(&format!("pick {}", c_self.to_hex())));

        // Verify `restore_chronological_pick_todo` restores original order from pre-reordered todo.
        let mut orig_order = HashMap::new();
        for (i, oid) in [c_wrap, c_other, c_fix, c_amend, c_self].iter().enumerate() {
            orig_order.insert(*oid, i);
        }
        let restored = restore_chronological_pick_todo(repo.odb(), &out, &orig_order);
        let rlines: Vec<&str> = restored.lines().collect();
        assert!(rlines[0].starts_with(&format!("pick {}", c_wrap.to_hex())));
        assert!(rlines[1].starts_with(&format!("pick {}", c_other.to_hex())));
        assert!(rlines[2].starts_with(&format!("pick {}", c_fix.to_hex())));
        assert!(rlines[3].starts_with(&format!("pick {}", c_amend.to_hex())));
        assert!(rlines[4].starts_with(&format!("pick {}", c_self.to_hex())));

        // 2. Nested fixup-a-fixup (`t3415` #24 `XZWY`) via OID targeting an earlier `squash!` commit.
        let c0 = write_test_commit(repo.odb(), vec![], sig.clone(), sig.clone(), "to-fixup\n");
        let cx = write_test_commit(
            repo.odb(),
            vec![c0],
            sig.clone(),
            sig.clone(),
            "squash! to-fixup\n\nX\n",
        );
        let cy = write_test_commit(
            repo.odb(),
            vec![cx],
            sig.clone(),
            sig.clone(),
            "squash! to-fixup\n\nY\n",
        );
        let cz = write_test_commit(
            repo.odb(),
            vec![cy],
            sig.clone(),
            sig.clone(),
            &format!("squash! {}\n\nZ\n", cx.to_hex()),
        );
        let cw = write_test_commit(
            repo.odb(),
            vec![cz],
            sig.clone(),
            sig.clone(),
            &format!("squash! {}\n\nW\n", &cx.to_hex()[..10]),
        );
        let todo_xzwy = format!(
            "pick {} to-fixup\n\
             pick {} squash! to-fixup\n\
             pick {} squash! to-fixup\n\
             pick {} squash! X\n\
             pick {} squash! X2\n",
            c0.to_hex(),
            cx.to_hex(),
            cy.to_hex(),
            cz.to_hex(),
            cw.to_hex(),
        );
        let out_xzwy = apply_cli_autosquash_todo(repo.odb(), &todo_xzwy);
        let xlines: Vec<&str> = out_xzwy.lines().collect();
        assert_eq!(xlines.len(), 5);
        assert!(xlines[0].starts_with(&format!("pick {}", c0.to_hex())));
        assert!(xlines[1].starts_with(&format!("squash {}", cx.to_hex())));
        assert!(xlines[2].starts_with(&format!("squash {}", cz.to_hex())));
        assert!(xlines[3].starts_with(&format!("squash {}", cw.to_hex())));
        assert!(xlines[4].starts_with(&format!("squash {}", cy.to_hex())));

        // 3. `commits_would_autosquash` returns false for misspelled target and true on match.
        let c_miss = write_test_commit(
            repo.odb(),
            vec![c0],
            sig.clone(),
            sig.clone(),
            "squash! to-fixup-misspelled\n",
        );
        assert!(!commits_would_autosquash(repo.odb(), &c0, &c_miss).unwrap());
        assert!(commits_would_autosquash(repo.odb(), &c0, &cw).unwrap());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn comment_autosquash_subjects_produces_git_squash_message() {
        let draft = "\
# This is a combination of 3 commits.
# This is the 1st commit message:

first commit

# This is the commit message #2:

squash! first

extra para for first

# This is the commit message #3:

squash! deadbeef

second extra para
";
        let commented = comment_autosquash_subjects_in_squash_draft(draft);
        assert!(commented.contains("# squash! first\n"));
        assert!(commented.contains("# squash! deadbeef\n"));
        let stripped = rgit_merge_rebase::sequencer::strip_merge_msg_comments(&commented, '#');
        assert_eq!(
            stripped,
            "first commit\n\nextra para for first\n\nsecond extra para\n"
        );

        // Subject-only squash commit (no body) leaves only the 1st commit message.
        let subject_only = "\
# This is a combination of 2 commits.
# This is the 1st commit message:

first commit

# This is the commit message #2:

fixup! first

";
        let stripped_only = rgit_merge_rebase::sequencer::strip_merge_msg_comments(
            &comment_autosquash_subjects_in_squash_draft(subject_only),
            '#',
        );
        assert_eq!(stripped_only, "first commit\n");

        // Non-squash draft (e.g. reword) is returned untouched.
        let reword = "squash! keep me verbatim\n\nbody\n";
        assert_eq!(comment_autosquash_subjects_in_squash_draft(reword), reword);
    }

    #[test]
    fn rerere_autoupdate_persistence_and_reschedule_failed_exec() {
        let (dir, repo) = make_rebase_test_repo("rerere-reschedule");
        let state_dir = dir.join(".git/rebase-merge");
        fs::create_dir_all(&state_dir).unwrap();

        // Default: no file, config false -> false
        assert!(!resolve_rerere_autoupdate(repo.config(), &state_dir, None));

        // Persisted `--rerere-autoupdate` overrides config=false; CLI overrides persisted state.
        write_rerere_autoupdate_state(&state_dir, Some(true));
        assert!(resolve_rerere_autoupdate(repo.config(), &state_dir, None));
        assert!(!resolve_rerere_autoupdate(repo.config(), &state_dir, Some(false)));

        // Persisted `--no-rerere-autoupdate` overrides config=true.
        let cfg_true = Config::parse("[rerere]\n\tautoUpdate = true\n").unwrap();
        write_rerere_autoupdate_state(&state_dir, Some(false));
        assert!(!resolve_rerere_autoupdate(&cfg_true, &state_dir, None));

        // Clearing state falls back to config.
        write_rerere_autoupdate_state(&state_dir, None);
        assert!(resolve_rerere_autoupdate(&cfg_true, &state_dir, None));

        // Reschedule failed exec: inactive without marker file.
        let todo_path = state_dir.join("git-rebase-todo");
        fs::write(&todo_path, "pick 1111111 next\n").unwrap();
        fs::write(state_dir.join(RGIT_STOP_REASON_FILE), "exec false\n").unwrap();
        let mut res = RebaseResult {
            head: None,
            stopped: true,
            messages: Vec::new(),
        };
        maybe_reschedule_failed_exec(&state_dir, &mut res).unwrap();
        assert_eq!(fs::read_to_string(&todo_path).unwrap(), "pick 1111111 next\n");
        assert!(res.messages.is_empty());

        // Active with marker file: prepends failed exec and appends Git 2.39.5 hint.
        fs::write(state_dir.join(RESCHEDULE_FAILED_EXEC_FILE), "1\n").unwrap();
        maybe_reschedule_failed_exec(&state_dir, &mut res).unwrap();
        assert_eq!(
            fs::read_to_string(&todo_path).unwrap(),
            "exec false\npick 1111111 next\n"
        );
        assert!(res
            .messages
            .iter()
            .any(|m| m.contains("has been rescheduled")));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rewrite_rebased_dates_rewrites_merge_dag_and_root() {
        let (dir, repo) = make_rebase_test_repo("dag-dates");
        let author_sig = Signature::new(
            "A U Thor",
            "author@example.com",
            rgit_object::Timestamp::new(923_020_400, 330), // +0530
        );
        let committer_sig = Signature::new(
            "C O Mitter",
            "committer@example.com",
            rgit_object::Timestamp::new(1_112_911_993, -420), // -0700
        );

        let c_root = write_test_commit(
            repo.odb(),
            vec![],
            author_sig.clone(),
            committer_sig.clone(),
            "root\n",
        );
        let c_left = write_test_commit(
            repo.odb(),
            vec![c_root],
            author_sig.clone(),
            committer_sig.clone(),
            "left\n",
        );
        let c_right = write_test_commit(
            repo.odb(),
            vec![c_root],
            author_sig.clone(),
            committer_sig.clone(),
            "right\n",
        );
        let c_merge = write_test_commit(
            repo.odb(),
            vec![c_left, c_right],
            author_sig.clone(),
            committer_sig.clone(),
            "merge left and right\n",
        );
        repo.refs()
            .update(&RefName::from_raw("HEAD"), &c_merge, None, Some("init"))
            .unwrap();

        // 1. `--committer-date-is-author-date` from `--root` (`stop_base = None`).
        rewrite_rebased_dates(&repo, None, c_merge, true, false).unwrap();
        let new_tip = repo.refs().read_head().unwrap().id().unwrap();
        assert_ne!(new_tip, c_merge);
        let new_merge = load_commit_obj(repo.odb(), &new_tip).unwrap();
        assert_eq!(new_merge.parents().len(), 2);
        assert_eq!(new_merge.committer().when(), new_merge.author().when());
        assert_eq!(new_merge.committer().when().tz_minutes(), 330);
        let new_left = load_commit_obj(repo.odb(), &new_merge.parents()[0]).unwrap();
        let new_right = load_commit_obj(repo.odb(), &new_merge.parents()[1]).unwrap();
        assert_eq!(new_left.parents()[0], new_right.parents()[0]);
        let new_root_oid = new_left.parents()[0];
        let new_root = load_commit_obj(repo.odb(), &new_root_oid).unwrap();
        assert_eq!(new_root.committer().when(), new_root.author().when());

        // 2. `--reset-author-date --committer-date-is-author-date` above `stop_base = Some(new_root_oid)`.
        rewrite_rebased_dates(&repo, Some(new_root_oid), new_tip, true, true).unwrap();
        let tip2 = repo.refs().read_head().unwrap().id().unwrap();
        let merge2 = load_commit_obj(repo.odb(), &tip2).unwrap();
        assert_eq!(merge2.parents().len(), 2);
        assert_ne!(merge2.author().when().seconds(), 923_020_400);
        assert_eq!(merge2.committer().when(), merge2.author().when());
        let left2 = load_commit_obj(repo.odb(), &merge2.parents()[0]).unwrap();
        // `new_root_oid` was hidden (`stop_base`), so its OID and original +0530 date are untouched.
        assert_eq!(left2.parents()[0], new_root_oid);
        let root_after = load_commit_obj(repo.odb(), &new_root_oid).unwrap();
        assert_eq!(root_after.author().when().seconds(), 923_020_400);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn commit_fixup_amend_and_reword_cli_parsing_with_autosquash_fixup_c() {
        let _env = crate::cmd::exec::tests::EnvGuard::new();
        std::env::set_var("GIT_EDITOR", ":");
        let (dir, repo) = make_rebase_test_repo("fixup-amend-cli");
        let opts = GlobalOpts {
            git_dir: Some(dir.join(".git")),
            work_tree: Some(dir.clone()),
            ..GlobalOpts::default()
        };
        let v = |xs: &[&str]| xs.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();

        // Initial commit via CLI.
        fs::write(dir.join("a.txt"), "v1\n").unwrap();
        crate::cmd::worktree::run(&opts, "add", &v(&["a.txt"])).unwrap();
        crate::cmd::commit::cmd_commit(&opts, &v(&["-m", "base subject"])).unwrap();
        let base_oid = repo.refs().read_head().unwrap().id().unwrap();

        // `--fixup=amend:` / `--fixup=reword:` reject `-m` per Git 2.39.5 (`t3437` / `t7500`).
        let err_a =
            crate::cmd::commit::cmd_commit(&opts, &v(&["--fixup=amend:HEAD", "-m", "x"]))
                .unwrap_err();
        assert!(err_a.message.contains("--fixup:amend"));
        let err_r =
            crate::cmd::commit::cmd_commit(&opts, &v(&["--fixup=reword:HEAD", "-m", "x"]))
                .unwrap_err();
        assert!(err_r.message.contains("--fixup:reword"));

        // Valid `--fixup=reword:HEAD` with non-interactive editor creates an `amend! base subject` commit.
        let mut opts_reword = opts.clone();
        opts_reword
            .config_overrides
            .push(("core.editor".to_string(), Some(":".to_string())));
        crate::cmd::commit::cmd_commit(&opts_reword, &v(&["--fixup=reword:HEAD"])).unwrap();
        let amend_oid = repo.refs().read_head().unwrap().id().unwrap();
        let amend_commit = load_commit_obj(repo.odb(), &amend_oid).unwrap();
        assert_eq!(amend_commit.subject(), "amend! base subject");

        // Autosquash turns the `amend!` commit into `fixup -C`.
        let todo = format!(
            "pick {} base subject\npick {} amend! base subject\n",
            base_oid.to_hex(),
            amend_oid.to_hex()
        );
        let reordered = apply_cli_autosquash_todo(repo.odb(), &todo);
        let lines: Vec<&str> = reordered.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with(&format!("pick {}", base_oid.to_hex())));
        assert!(lines[1].starts_with(&format!("fixup -C {}", amend_oid.to_hex())));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fork_point_from_reflog_selects_rewritten_upstream_base() {
        let (dir, repo) = make_rebase_test_repo("fork-point-reflog");
        let sig = Signature::new(
            "A U Thor",
            "author@example.com",
            rgit_object::Timestamp::new(1_112_911_993, 0),
        );
        let base = write_test_commit(
            repo.odb(),
            vec![],
            sig.clone(),
            sig.clone(),
            "base\n",
        );
        let old_u = write_test_commit(
            repo.odb(),
            vec![base],
            sig.clone(),
            sig.clone(),
            "upstream old\n",
        );
        let new_u = write_test_commit(
            repo.odb(),
            vec![base],
            sig.clone(),
            sig.clone(),
            "upstream rewritten\n",
        );
        let head = write_test_commit(
            repo.odb(),
            vec![old_u],
            sig.clone(),
            sig.clone(),
            "local work\n",
        );

        let upstream_ref = "refs/remotes/origin/main";
        repo.refs()
            .append_reflog(upstream_ref, &base, &old_u, &sig, "fetch: old")
            .unwrap();
        repo.refs()
            .append_reflog(upstream_ref, &old_u, &new_u, &sig, "fetch: rewritten")
            .unwrap();

        // The newest reflog candidate is `new_u`, but the unique merge base is the
        // pre-rewrite `old_u` that `head` actually descends from.
        let fp = fork_point_from_reflog(&repo, new_u, Some(upstream_ref), &head).unwrap();
        assert_eq!(fp, Some(old_u));

        // No reflog ref or a ref with no history: clean `None` fallback (the shared
        // merge base is not itself a reflog candidate).
        assert_eq!(
            fork_point_from_reflog(&repo, new_u, None, &head).unwrap(),
            None
        );
        assert_eq!(
            fork_point_from_reflog(
                &repo,
                new_u,
                Some("refs/remotes/origin/missing"),
                &head
            )
            .unwrap(),
            None
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pull_rebase_autostash_tristate_precedence() {
        let cfg_true = Config::parse("[rebase]\n\tautostash = true\n").unwrap();
        let cfg_default = Config::parse("[rebase]\n").unwrap();

        // Explicit `--no-autostash` beats `rebase.autostash=true`.
        assert!(!resolve_pull_rebase_autostash(&cfg_true, Some(false)));
        // Unset follows configuration (true and the default false).
        assert!(resolve_pull_rebase_autostash(&cfg_true, None));
        assert!(!resolve_pull_rebase_autostash(&cfg_default, None));
        // Explicit `--autostash` forces stashing regardless of configuration.
        assert!(resolve_pull_rebase_autostash(&cfg_true, Some(true)));
        assert!(resolve_pull_rebase_autostash(&cfg_default, Some(true)));
    }
}

