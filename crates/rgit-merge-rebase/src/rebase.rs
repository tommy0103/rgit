//! `git rebase` engine (`-i`, `--autosquash`, `--onto`, `--root`, `--fork-point`,
//! `--rebase-merges`, `--update-refs`, `--continue`, `--abort`, `--quit`, `--skip`,
//! `--edit-todo`).
//!
//! Hidden invariants:
//! - Persistent rebase state lives in `.git/rebase-merge/` using atomic `LockFile` writes
//!   compatible with Git 2.39.5 (`head-name`, `orig-head`, `onto`, `git-rebase-todo`,
//!   `git-rebase-todo.backup`, `done`, `msgnum`, `end`, `stopped-sha`, `message`,
//!   `message-squash`, `author-script`, `rewritten-list`, `update-refs`, `interactive`,
//!   plus root `.git/ORIG_HEAD`, `.git/REBASE_HEAD`, `.git/AUTO_MERGE`, `.git/MERGE_MSG`).
//! - Normalized diff `patch-id` computation matches `git patch-id --stable` (per-file SHA-1
//!   over whitespace-stripped diff lines excluding `index`/`@@` headers, summed with
//!   little-endian byte carry across files) so commits already applied upstream are skipped.
//! - Squash/fixup chains absorb each step's message before merging so a conflict stop already
//!   carries the full draft; `.git/rebase-merge/rgit-squash-prev` snapshots the pre-step chain so
//!   `--skip` and a no-change `--continue` roll the dropped step (message segment and flags) back
//!   out before finalizing.
//! - `TodoCommand::Exec` NEVER spawns a subprocess (process creation is forbidden). It invokes
//!   the caller-provided `exec_hook` callback when present, or stops cleanly with
//!   [`RebaseStopReason::Exec`] so the CLI/caller can run the command and resume with
//!   `rebase_continue`.
//! - `RebaseOptions::strategy` / `strategy_options` are persisted in `rgit-opts`. Built-in
//!   names keep the in-process merge engines; any other name calls
//!   [`RebaseCallbacks::custom_merge`] for pick/squash/merge steps. That hook owns the
//!   worktree/index, so the library adopts its result and never replays an in-process merge
//!   or worktree application over it.
//! - Generated todo lines spell commit ids with an unambiguous `%h` abbreviation honoring
//!   `core.abbrev` (default 7), and append ` # empty` to pick/squash/fixup lines whose tree
//!   equals the first parent's tree (including `--allow-empty` commits). `--autosquash`
//!   rewrites preserve that spelling and annotation.
//! - `--update-refs` records new target OIDs in `.git/rebase-merge/update-refs` as `update-ref`
//!   instructions execute, and updates those refs only upon successful completion (never on
//!   `--abort` or mid-rebase stop).

use crate::conflict::ConflictPath;
use crate::error::{Error, Result};
use crate::merge::{
    apply_merge_to_worktree, merge_commits, merge_trees, MergeOptions, MergeResult, MergeStatus,
};
use crate::reset::{reset, ResetKind, ResetOptions};
use crate::sequencer::state::{
    clear_operation_pseudorefs, format_conflict_merge_msg, read_merge_msg, read_optional_string,
    read_orig_head, remove_file_if_exists, remove_pseudoref, strip_merge_msg_comments,
    write_auto_merge, write_file_atomic, write_merge_msg, write_orig_head, write_pseudoref,
    AuthorScript, RebaseApplyState, RebaseMergeState, SequencerKind, UpdateRefEntry,
};
use crate::sequencer::todo::{
    format_todo, parse_todo_with_odb, TodoCommand, TodoFlag, TodoItem, TodoParseOptions,
};
use crate::sequencer::Sequencer;
use rgit_hash_zlib::Sha1;
use rgit_index_worktree::{status, Index, StatusOptions, StatusState};
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Signature, Timestamp, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, Head, IgnoreStack, MatchResult, RefName, RefStore, RepoPaths};
use rgit_revwalk_diff::{
    diff_trees, fork_point, format_unified, is_ancestor, merge_base, peel, resolve_single_object,
    DiffOptions, Order, RevWalk,
};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// Canonical SHA-1 of the empty Git tree (`tree 0\0`).
const EMPTY_TREE_HEX: &str = "4b825dc642cb6eb9a060e54bf8d69288fbee4904";

/// Special label sentinel emitted by Git for `reset [new root]`.
const NEW_ROOT_LABEL: &str = "[new root]";

/// Ref namespace used by Git 2.39.5 for `label` / `reset` / `merge` instructions.
const REWRITTEN_REF_PREFIX: &str = "refs/rewritten/";

/// Sentinel stored in `.git/rebase-merge/head-name` when rebasing a detached `HEAD`.
const DETACHED_HEAD_NAME: &str = "detached HEAD";

/// Internal file under `.git/rebase-merge/` persisting rebase options across stops/continues.
const RGIT_REBASE_OPTS_FILE: &str = "rgit-opts";

/// Internal file under `.git/rebase-merge/` persisting why the session stopped.
const RGIT_STOP_REASON_FILE: &str = "rgit-stop-reason";

/// Internal file under `.git/rebase-merge/` persisting active squash/fixup chain state.
const RGIT_SQUASH_STATE_FILE: &str = "rgit-squash-state";

/// Internal file under `.git/rebase-merge/` holding the squash chain snapshot taken before the
/// currently stopped squash/fixup step was absorbed. `git rebase --skip` restores it so the
/// skipped commit is rolled back out of the accumulated message draft.
const RGIT_SQUASH_PREV_FILE: &str = "rgit-squash-prev";

/// Internal marker file indicating we are currently positioned at an unborn root (`--root`
/// without `--onto` or `reset [new root]`) before the first root commit is created.
const RGIT_NEW_ROOT_FILE: &str = "rgit-new-root";

/// Internal file under `.git/rebase-merge/` recording the `HEAD` OID at the moment a conflict
/// paused the rebase, so `rebase_continue` can tell whether the user already ran `git commit`.
const RGIT_CONFLICT_HEAD_FILE: &str = "rgit-conflict-head";

/// Rebase configuration.
#[derive(Clone, Debug, Default)]
pub struct RebaseOptions {
    /// Interactive mode (`-i`): the caller supplies the edited todo list.
    pub interactive: bool,
    /// Reorder fixup/squash commits automatically (`--autosquash`).
    pub autosquash: bool,
    /// New base (`--onto`); defaults to the upstream.
    pub onto: Option<ObjectId>,
    /// Upstream to rebase onto.
    pub upstream: Option<ObjectId>,
    /// Rebase onto the root commit (`--root`).
    pub root: bool,
    /// Preserve merges (`-r`/`--rebase-merges`).
    pub rebase_merges: bool,
    /// Force a rebase even when the branch is up to date (`--force-rebase`).
    pub force: bool,
    /// Use the fork point of the upstream (`--fork-point`).
    pub fork_point: bool,
    /// Apply whitespace fixes while replaying (`--whitespace`).
    pub whitespace: Option<String>,
    /// Ignore whitespace changes while replaying (`--ignore-whitespace`).
    ///
    /// Persisted in `.git/rebase-merge/rgit-opts` so `--continue`/`--skip`
    /// replay the remaining picks with the same merge semantics as the start.
    pub ignore_whitespace: bool,
    /// Sign-off trailers (`--signoff`).
    pub signoff: bool,
    /// Keep empty commits (`--keep-empty`).
    pub keep_empty: bool,
    /// Update refs that point into the rebased range (`--update-refs`).
    pub update_refs: bool,
    /// Explicit lower bound for the replay range (`range_base..orig_head`).
    ///
    /// When `Some`, overrides the default upstream range base and `--fork-point`
    /// reflog resolution; `upstream` is still used for patch-id deduplication.
    /// `None` preserves the historical upstream/`--fork-point` behavior.
    pub range_base: Option<ObjectId>,
    /// Explicit merge strategy (`-s` / `--strategy`).
    ///
    /// Built-in names ([`is_builtin_merge_strategy`]) run through the existing in-process
    /// merge engines. Any other name is executed through the caller-provided
    /// [`RebaseCallbacks::custom_merge`] hook so CLI pipelines can spawn `git-merge-<name>`.
    pub strategy: Option<String>,
    /// Merge strategy options (`-X` / `--strategy-option`) forwarded verbatim to a
    /// custom-strategy helper. Persisted so `--continue` replays the same helper argv.
    pub strategy_options: Vec<String>,
}

/// Result of a rebase run.
#[derive(Clone, Debug)]
pub struct RebaseResult {
    /// New `HEAD` when the rebase completed.
    pub head: Option<ObjectId>,
    /// True when the session stopped (conflicts, `edit`, `reword`, `break`, or `exec`).
    pub stopped: bool,
    /// Messages to print, in order.
    pub messages: Vec<String>,
}

/// Reason why a rebase session paused (`result.stopped == true`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RebaseStopReason {
    /// Stopped on merge conflicts; resolve conflicts, stage them, and call `rebase_continue`.
    Conflict {
        /// Commit OID that conflicted (if applicable).
        commit: Option<ObjectId>,
        /// Conflicted repository-relative paths.
        paths: Vec<String>,
    },
    /// Stopped on `edit` after applying the commit so the caller can amend and continue.
    Edit {
        /// Original commit OID being edited.
        commit: ObjectId,
    },
    /// Stopped on `reword` (or `squash`/`fixup -c`/`merge -c`) when no `message_editor`
    /// callback was provided.
    Reword {
        /// Original commit OID being reworded (if applicable).
        commit: Option<ObjectId>,
    },
    /// Stopped on a `break` todo instruction.
    Break,
    /// Stopped on an `exec <cmd>` todo instruction when no `exec_hook` callback was provided
    /// or when `exec_hook` returned `Ok(false)` (non-zero command status).
    Exec {
        /// Command line from `exec <cmd>`.
        command: String,
    },
}

/// Description of a custom merge-strategy invocation requested by a rebase step.
///
/// The CLI attaches a hook that resolves `git-merge-<strategy>` on `PATH`, runs it with
/// `[--<option>]... <bases>... -- HEAD <remotes>...`, and snapshots the resulting index.
#[derive(Clone, Debug)]
pub struct CustomMergeRequest {
    /// Custom strategy name (without the `git-merge-` prefix).
    pub strategy: String,
    /// `-X` options passed as `--<option>`.
    pub options: Vec<String>,
    /// Merge-base commit OIDs passed before `--`.
    pub bases: Vec<ObjectId>,
    /// Label for the current side (always `HEAD` for rebase steps).
    pub head_label: String,
    /// `(commit-oid, refname)` pairs for the merged heads.
    pub remotes: Vec<(ObjectId, String)>,
}

/// Pure-Rust caller hooks for interactive rebase operations (`-i`, `reword`, `squash`,
/// `fixup -c`, `merge -c`, and `exec`).
///
/// Every callback is optional:
/// - `todo_editor`: receives the generated todo list text and returns edited todo text.
///   Returning an empty/comment-only todo list aborts the rebase cleanly (matching Git 2.39.5).
/// - `message_editor`: receives the initial commit message text (e.g. for `reword`, `squash`,
///   `fixup -c`, `merge -c`) and returns the edited message. If `None`, `reword` stops cleanly
///   (leaving `MERGE_MSG` / `.git/rebase-merge/message` for manual edit + `rebase_continue`),
///   while `squash` / `fixup -c` / `merge -c` either strip comments automatically or stop if
///   message editing is needed.
/// - `exec_hook`: runs a pure-Rust hook for `exec <cmd>` (returning `Ok(true)` to continue,
///   `Ok(false)` to pause with [`RebaseStopReason::Exec`] as on non-zero exit, or `Err` on
///   hard failure). When `None`, `exec` pauses with [`RebaseStopReason::Exec`] without ever
///   spawning a subprocess.
#[derive(Default)]
pub struct RebaseCallbacks<'a> {
    /// Interactive todo editor hook (`GIT_SEQUENCE_EDITOR`).
    pub todo_editor: Option<Box<dyn FnMut(&str) -> Result<String> + 'a>>,
    /// Commit message editor hook (`GIT_EDITOR`).
    pub message_editor: Option<Box<dyn FnMut(&str) -> Result<String> + 'a>>,
    /// Pure-Rust handler for `exec <cmd>` instructions.
    pub exec_hook: Option<Box<dyn FnMut(&str) -> Result<bool> + 'a>>,
    /// External custom merge-strategy hook (`git rebase -s <name>`).
    ///
    /// When the persisted strategy is not built-in, every replay/merge step calls this
    /// hook with the merge bases and merged heads. The returned [`MergeResult`] must
    /// carry the strategy-owned index (and tree when the merge is clean).
    pub custom_merge: Option<Box<dyn FnMut(&CustomMergeRequest) -> Result<MergeResult> + 'a>>,
}

impl<'a> RebaseCallbacks<'a> {
    /// Creates an empty callback bundle (no editors, no exec hook).
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the interactive todo editor callback.
    pub fn with_todo_editor<F>(mut self, f: F) -> Self
    where
        F: FnMut(&str) -> Result<String> + 'a,
    {
        self.todo_editor = Some(Box::new(f));
        self
    }

    /// Sets the commit message editor callback.
    pub fn with_message_editor<F>(mut self, f: F) -> Self
    where
        F: FnMut(&str) -> Result<String> + 'a,
    {
        self.message_editor = Some(Box::new(f));
        self
    }

    /// Sets the pure-Rust `exec` hook callback.
    pub fn with_exec_hook<F>(mut self, f: F) -> Self
    where
        F: FnMut(&str) -> Result<bool> + 'a,
    {
        self.exec_hook = Some(Box::new(f));
        self
    }

    /// Sets the external custom merge-strategy hook (`-s <custom>`).
    pub fn with_custom_merge<F>(mut self, f: F) -> Self
    where
        F: FnMut(&CustomMergeRequest) -> Result<MergeResult> + 'a,
    {
        self.custom_merge = Some(Box::new(f));
        self
    }
}

/// Inspects the persisted [`RebaseStopReason`] of a paused `.git/rebase-merge/` session, if any.
pub fn rebase_stop_reason(repo: &RepoPaths) -> Result<Option<RebaseStopReason>> {
    read_stop_reason(repo.git_dir())
}

/// Rebases the current branch onto `options.upstream`/`options.onto`.
pub fn rebase(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    options: &RebaseOptions,
) -> Result<RebaseResult> {
    let mut callbacks = RebaseCallbacks::default();
    rebase_with_callbacks(repo, odb, refs, index, options, &mut callbacks)
}

/// Rebases the current branch with caller-provided interactive/message/exec callbacks.
pub fn rebase_with_callbacks(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    options: &RebaseOptions,
    callbacks: &mut RebaseCallbacks<'_>,
) -> Result<RebaseResult> {
    let seq = Sequencer::new(repo);
    if seq.is_in_progress() {
        let what = match seq.kind() {
            Some(SequencerKind::RebaseMerge | SequencerKind::RebaseApply) => "rebase",
            _ => "cherry-pick/revert",
        };
        return Err(Error::InProgress(what.to_string()));
    }
    if crate::merge::is_merge_in_progress(repo) {
        return Err(Error::InProgress("merge".to_string()));
    }

    // Rebase requires a working tree.
    let _work_tree = repo
        .work_tree()
        .ok_or_else(|| Error::Refused("this operation must be run in a work tree".to_string()))?;

    // Resolve current HEAD (must be born).
    let head = refs.read_head()?;
    let orig_head = head
        .id()
        .ok_or_else(|| Error::Refused("cannot rebase: unborn HEAD".to_string()))?;
    let head_name = match &head {
        Head::Attached { refname, .. } => refname.clone(),
        Head::Detached { .. } => DETACHED_HEAD_NAME.to_string(),
        Head::Unborn { .. } => unreachable!(),
    };

    // Pre-flight clean index / worktree validation before mutating anything.
    validate_clean_worktree(repo, odb, refs, index)?;

    // Resolve upstream, fork-point, and onto targets.
    let plan = resolve_rebase_plan(repo, odb, refs, &head, orig_head, options)?;

    // Check up-to-date and fast-forward shortcuts (disabled by --force-rebase, -i,
    // --rebase-merges, or --root).
    let allow_shortcuts =
        !options.force && !options.interactive && !options.rebase_merges && !options.root;

    if allow_shortcuts {
        if let Some(onto_oid) = plan.onto {
            // Up-to-date: when upstream == onto and orig_head is a strictly linear
            // descendant of onto (no merge commits between onto and orig_head, matching
            // Git 2.39.5 `can_fast_forward()` in `builtin/rebase.c`).
            let same_base = plan.upstream.is_some_and(|u| u == onto_oid);
            if same_base && is_linear_descendant(odb, &onto_oid, &orig_head)? {
                let label = short_head_display(&head_name);
                return Ok(RebaseResult {
                    head: Some(orig_head),
                    stopped: false,
                    messages: vec![format!("Current branch {} is up to date.", label)],
                });
            }

            // Fast-forward: orig_head is an ancestor of onto AND no commits exist between
            // the effective upstream/fork-point and orig_head (i.e. `orig_head` is an ancestor
            // of `plan.range_base` or equals `plan.range_base`, and `onto` is a descendant of
            // `orig_head`).
            let no_local_commits = match plan.range_base {
                Some(base) => is_ancestor(odb, &orig_head, &base)?,
                None => false,
            };
            if no_local_commits && is_ancestor(odb, &orig_head, &onto_oid)? {
                return perform_fast_forward(
                    repo,
                    odb,
                    refs,
                    index,
                    &head_name,
                    orig_head,
                    onto_oid,
                );
            }
        }
    }

    // Generate the initial todo list and tracked update-refs entries.
    let (mut todo_items, update_refs, mut messages) =
        generate_todo_list(repo, odb, refs, &head_name, orig_head, &plan, options)?;

    // Apply --autosquash reordering when requested (or configured via rebase.autoSquash in -i).
    let do_autosquash = options.autosquash
        || (options.interactive && config_bool(repo, "rebase.autosquash", false));
    if do_autosquash {
        todo_items = apply_autosquash_with_abbrev(odb, todo_items, rebase_abbrev_len(repo))?;
    }

    // Build initial todo text (with `noop` if empty in interactive mode, matching Git 2.39.5).
    let initial_todo_text = if todo_items.is_empty() && options.interactive {
        "noop\n".to_string()
    } else {
        format_todo(&todo_items)
    };

    // If interactive and caller provided a todo editor, let them edit the todo list.
    if options.interactive {
        if let Some(ref mut editor) = callbacks.todo_editor {
            let edited = editor(&initial_todo_text)?;
            let comment_char = resolve_comment_char(repo);
            let parse_opts = TodoParseOptions {
                comment_char,
                preserve_comments: false,
            };
            let parsed = parse_todo_with_odb(&edited, odb, &parse_opts)?;
            if !parsed.iter().any(|i| i.command.is_actionable()) {
                return Ok(RebaseResult {
                    head: Some(orig_head),
                    stopped: false,
                    messages: vec!["Nothing to do".to_string()],
                });
            }
            todo_items = parsed;
        }
    }

    // Non-interactive empty todo list (e.g. every commit was skipped via patch-id or
    // `--onto` moved an ancestor onto a new base with 0 commits to replay).
    if !todo_items.iter().any(|i| i.command.is_actionable()) {
        if let Some(onto_oid) = plan.onto {
            let mut res = perform_fast_forward(
                repo,
                odb,
                refs,
                index,
                &head_name,
                orig_head,
                onto_oid,
            )?;
            let mut all_msgs = messages;
            all_msgs.extend(res.messages);
            res.messages = all_msgs;
            return Ok(res);
        }
        return Ok(RebaseResult {
            head: Some(orig_head),
            stopped: false,
            messages: vec!["Nothing to do".to_string()],
        });
    }

    // Refuse before creating `.git/rebase-merge/` or moving `HEAD` if checking out `onto`
    // would overwrite any non-ignored untracked working-tree files.
    if let Some(target_onto) = plan.onto {
        validate_no_untracked_collisions(repo, odb, index, &target_onto)?;
    }

    // Initialize the on-disk `.git/rebase-merge/` session, detach HEAD onto `onto` (or unborn
    // new root for `--root` without `--onto`), and run the todo loop.
    let onto_oid = match plan.onto {
        Some(id) => id,
        None => create_empty_root_sentinel_commit(repo, odb)?,
    };
    let starting_at_new_root = plan.onto.is_none();

    let total_steps = todo_items
        .iter()
        .filter(|i| i.command.is_actionable())
        .count();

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
        update_refs,
        interactive: options.interactive,
    };

    // Persist ORIG_HEAD and rebase-merge directory atomically.
    seq.start_rebase_merge(&state)?;
    let persisted_opts = PersistedRebaseOpts::from_options(options);
    persisted_opts.write(repo.git_dir())?;

    // Detach HEAD onto `onto` and update worktree + index.
    if starting_at_new_root {
        detach_to_new_root(repo, odb, refs, index, &onto_oid)?;
    } else {
        detach_to_commit(repo, odb, refs, index, &onto_oid, "rebase (start)")?;
    }

    // Drive the sequencer loop.
    let mut run_res = execute_rebase_loop(repo, odb, refs, index, callbacks)?;
    if !messages.is_empty() {
        messages.extend(run_res.messages);
        run_res.messages = messages;
    }
    Ok(run_res)
}

/// Continues a paused rebase session (`git rebase --continue`) with default (no) callbacks.
pub fn rebase_continue(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
) -> Result<RebaseResult> {
    let mut callbacks = RebaseCallbacks::default();
    rebase_continue_with_callbacks(repo, odb, refs, index, &mut callbacks)
}

/// Continues a paused rebase session with caller callbacks.
pub fn rebase_continue_with_callbacks(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    callbacks: &mut RebaseCallbacks<'_>,
) -> Result<RebaseResult> {
    require_rebase_in_progress(repo)?;
    let gd = repo.git_dir();

    // Refuse to continue if unresolved conflict entries remain in the index.
    if index.has_conflicts() {
        let paths: Vec<String> = index
            .unmerged_paths()
            .into_iter()
            .map(|p| String::from_utf8_lossy(&p).into_owned())
            .collect();
        return Err(Error::Conflicts(paths));
    }

    let persisted_opts = PersistedRebaseOpts::read(gd)?;
    let stop_reason = read_stop_reason(gd)?;
    let mut messages = Vec::new();

    match stop_reason {
        Some(RebaseStopReason::Break) => {
            remove_stop_reason(gd)?;
        }
        Some(RebaseStopReason::Exec { .. }) => {
            // Caller ran (or skipped) the failed exec command and is resuming.
            remove_stop_reason(gd)?;
        }
        Some(RebaseStopReason::Edit { commit }) => {
            // If the user staged additional changes without running `git commit --amend`,
            // amend the current HEAD commit (matching Git 2.39.5).
            let mut effective_msg: Option<String> = None;
            let head_oid = refs.read_head()?.id();
            if let Some(cur_head) = head_oid {
                let cur_commit = load_commit(odb, &cur_head)?;
                let head_tree = cur_commit.tree().clone();
                let idx_tree = index.write_tree_and_cache(odb)?;
                if idx_tree != head_tree {
                    let msg = resolve_continue_message(gd, Some(&cur_commit), repo, callbacks)?;
                    let msg = maybe_apply_signoff(&msg, persisted_opts.signoff, repo)?;
                    let author = load_author_for_continue(gd, Some(&cur_commit), repo)?;
                    let committer = resolve_committer(repo)?;
                    let new_commit = Commit::new(
                        idx_tree,
                        cur_commit.parents().to_vec(),
                        author,
                        committer,
                        cur_commit.extra_headers().to_vec(),
                        msg.clone(),
                    );
                    let new_oid = odb.write(ObjectKind::Commit, &new_commit.serialize())?;
                    let subject = first_line(&msg);
                    update_detached_head(
                        refs,
                        &new_oid,
                        &format!("rebase (amend): {}", subject),
                    )?;
                    RebaseMergeState::append_rewritten(gd, &commit, &new_oid)?;
                    effective_msg = Some(msg);
                } else {
                    effective_msg = Some(cur_commit.message().to_string());
                }
            }
            clear_step_state(gd)?;
            if next_actionable_is_squash_or_fixup(gd)? {
                if let Some(ref m) = effective_msg {
                    let sq = SquashChainState::start_with_message(m);
                    sq.write(gd)?;
                    RebaseMergeState::write_message_squash(gd, m)?;
                }
            } else if maybe_finalize_squash_chain(
                repo,
                odb,
                refs,
                index,
                &persisted_opts,
                callbacks,
                &mut messages,
            )? {
                return Ok(RebaseResult {
                    head: refs.read_head()?.id(),
                    stopped: true,
                    messages,
                });
            }
        }
        Some(RebaseStopReason::Reword { commit }) => {
            // Amend HEAD with the updated message from `MERGE_MSG` / `.git/rebase-merge/message`
            // (or via `message_editor` if supplied).
            let cur_head = refs
                .read_head()?
                .id()
                .ok_or_else(|| Error::Refused("cannot reword: unborn HEAD".to_string()))?;
            let cur_commit = load_commit(odb, &cur_head)?;
            let msg = resolve_continue_message(gd, Some(&cur_commit), repo, callbacks)?;
            if msg.trim().is_empty() {
                return Err(Error::Refused(
                    "Aborting commit due to empty commit message.".to_string(),
                ));
            }
            let msg = maybe_apply_signoff(&msg, persisted_opts.signoff, repo)?;
            let idx_tree = index.write_tree_and_cache(odb)?;
            let author = load_author_for_continue(gd, Some(&cur_commit), repo)?;
            let committer = resolve_committer(repo)?;
            let new_commit = Commit::new(
                idx_tree,
                cur_commit.parents().to_vec(),
                author,
                committer,
                cur_commit.extra_headers().to_vec(),
                msg.clone(),
            );
            let new_oid = odb.write(ObjectKind::Commit, &new_commit.serialize())?;
            let subject = first_line(&msg);
            update_detached_head(refs, &new_oid, &format!("rebase (reword): {}", subject))?;
            if let Some(orig) = commit {
                RebaseMergeState::append_rewritten(gd, &orig, &new_oid)?;
            }
            clear_step_state(gd)?;
            RebaseMergeState::remove_message_squash(gd)?;
            if next_actionable_is_squash_or_fixup(gd)? {
                let sq = SquashChainState::start_with_message(&msg);
                sq.write(gd)?;
                RebaseMergeState::write_message_squash(gd, &msg)?;
            } else if maybe_finalize_squash_chain(
                repo,
                odb,
                refs,
                index,
                &persisted_opts,
                callbacks,
                &mut messages,
            )? {
                return Ok(RebaseResult {
                    head: refs.read_head()?.id(),
                    stopped: true,
                    messages,
                });
            }
        }
        other @ (Some(RebaseStopReason::Conflict { .. }) | None) => {
            let commit = match other {
                Some(RebaseStopReason::Conflict { commit, .. }) => commit,
                _ => None,
            };
            // Check if a commit needs to be finalized from the resolved index.
            let stopped_sha = commit.or(RebaseMergeState::read_stopped_sha(gd)?);
            let last_done = RebaseMergeState::read_done(gd)?.pop();
            let last_cmd = last_done.as_ref().map(|i| i.command);

            let at_new_root = is_at_new_root(gd);
            let head_oid = refs.read_head()?.id();
            let head_tree = match (at_new_root, head_oid) {
                (false, Some(h)) => Some(*load_commit(odb, &h)?.tree()),
                _ => None,
            };
            let idx_tree = index.write_tree_and_cache(odb)?;
            let has_staged_changes = match head_tree {
                Some(ht) => idx_tree != ht,
                None => !index.entries().is_empty(),
            };

            let is_conflict_stop = matches!(other, Some(RebaseStopReason::Conflict { .. }))
                || stopped_sha.is_some()
                || gd.join("REBASE_HEAD").is_file()
                || gd.join("MERGE_HEAD").is_file()
                || gd.join("MERGE_MSG").is_file();
            let head_already_moved = match read_conflict_head(gd)? {
                Some(pre_head) => head_oid != pre_head,
                None => false,
            };

            let is_squash_or_fixup = matches!(
                last_cmd,
                Some(TodoCommand::Squash | TodoCommand::Fixup | TodoCommand::FixupC)
            );
            let is_merge_cmd = matches!(last_cmd, Some(TodoCommand::Merge));

            if is_squash_or_fixup && !head_already_moved && !has_staged_changes {
                // `git reset --hard` (or an empty fixup) discarded the step's changes; Git drops
                // the fixup/squash without touching HEAD or its message (`t3437.6`) and without
                // retaining the dropped commit in the accumulated squash draft.
                clear_step_state(gd)?;
                SquashChainState::restore_prev(gd)?;
                if !next_actionable_is_squash_or_fixup(gd)? {
                    // The chain is complete: rewrite the interim draft commit message to the
                    // cleaned combination (`t3437.6` expects `B`, not the editor draft).
                    if maybe_finalize_squash_chain(
                        repo,
                        odb,
                        refs,
                        index,
                        &persisted_opts,
                        callbacks,
                        &mut messages,
                    )? {
                        return Ok(RebaseResult {
                            head: refs.read_head()?.id(),
                            stopped: true,
                            messages,
                        });
                    }
                    SquashChainState::remove(gd)?;
                    RebaseMergeState::remove_message_squash(gd)?;
                }
            } else if is_squash_or_fixup && (!head_already_moved || has_staged_changes) {
                // Fold resolved index into HEAD (amend HEAD) and continue/finalize squash chain.
                let cur_head = head_oid.ok_or_else(|| {
                    Error::Refused("cannot squash without a previous commit".to_string())
                })?;
                let cur_commit = load_commit(odb, &cur_head)?;
                let mut sq_state = SquashChainState::read(gd)?.unwrap_or_default();
                // A `fixup -C` interrupted by a conflict opens the message editor when the
                // rebase resumes (Git 2.39.5 `t3437.5`).
                if last_cmd == Some(TodoCommand::FixupC) {
                    sq_state.needs_editor = true;
                }
                let next_is_squash = next_actionable_is_squash_or_fixup(gd)?;
                let mut stop_for_reword = false;
                let final_msg = if next_is_squash {
                    sq_state.render_clean_message()
                } else {
                    let (msg, reword) = finalize_squash_message(gd, repo, &sq_state, callbacks)?;
                    stop_for_reword = reword;
                    maybe_apply_signoff(&msg, persisted_opts.signoff, repo)?
                };
                let new_commit = Commit::new(
                    idx_tree,
                    cur_commit.parents().to_vec(),
                    cur_commit.author().clone(),
                    resolve_committer(repo)?,
                    cur_commit.extra_headers().to_vec(),
                    final_msg.clone(),
                );
                let new_oid = odb.write(ObjectKind::Commit, &new_commit.serialize())?;
                update_detached_head(
                    refs,
                    &new_oid,
                    &format!("rebase (squash): {}", first_line(&final_msg)),
                )?;
                if let Some(orig) = stopped_sha {
                    RebaseMergeState::append_rewritten(gd, &orig, &new_oid)?;
                }
                clear_step_state(gd)?;
                SquashChainState::remove_prev(gd)?;
                if !next_is_squash {
                    SquashChainState::remove(gd)?;
                    if !stop_for_reword {
                        RebaseMergeState::remove_message_squash(gd)?;
                    }
                }
                if stop_for_reword {
                    write_merge_msg(gd, &final_msg)?;
                    RebaseMergeState::write_message(gd, &final_msg)?;
                    if let Some(orig) = stopped_sha {
                        RebaseMergeState::write_stopped_sha(gd, &orig)?;
                    }
                    RebaseMergeState::write_author_script(
                        gd,
                        &AuthorScript::from_signature(cur_commit.author()),
                    )?;
                    write_stop_reason(
                        gd,
                        &RebaseStopReason::Reword {
                            commit: stopped_sha,
                        },
                    )?;
                    return Ok(RebaseResult {
                        head: Some(new_oid),
                        stopped: true,
                        messages,
                    });
                }
            } else if is_squash_or_fixup && head_already_moved {
                // User manually amended HEAD while resolving the squash/fixup conflict.
                if let (Some(orig), Some(cur_h)) = (stopped_sha, head_oid) {
                    RebaseMergeState::append_rewritten(gd, &orig, &cur_h)?;
                }
                clear_step_state(gd)?;
                SquashChainState::remove_prev(gd)?;
                if !next_actionable_is_squash_or_fixup(gd)? {
                    SquashChainState::remove(gd)?;
                    RebaseMergeState::remove_message_squash(gd)?;
                }
            } else if is_merge_cmd
                && (gd.join("MERGE_HEAD").exists() || (!head_already_moved && has_staged_changes))
            {
                // Commit resolved merge using MERGE_HEAD parents if present.
                let cur_head = head_oid
                    .ok_or_else(|| Error::Refused("cannot complete merge without HEAD".to_string()))?;
                let mut parents = vec![cur_head];
                if let Some(mh_text) = read_optional_string(&gd.join("MERGE_HEAD"))? {
                    for line in mh_text.lines() {
                        let t = line.trim();
                        if !t.is_empty() {
                            parents.push(ObjectId::from_hex(t).map_err(|e| {
                                Error::Refused(format!("invalid MERGE_HEAD '{}': {}", t, e))
                            })?);
                        }
                    }
                }
                let orig_commit = match stopped_sha {
                    Some(oid) => Some(load_commit(odb, &oid)?),
                    None => None,
                };
                let msg = resolve_continue_message(gd, orig_commit.as_ref(), repo, callbacks)?;
                let msg = maybe_apply_signoff(&msg, persisted_opts.signoff, repo)?;
                let author = load_author_for_continue(gd, orig_commit.as_ref(), repo)?;
                let committer = resolve_committer(repo)?;
                let new_commit = Commit::new(
                    idx_tree,
                    parents,
                    author,
                    committer,
                    Vec::new(),
                    msg.clone(),
                );
                let new_oid = odb.write(ObjectKind::Commit, &new_commit.serialize())?;
                update_detached_head(
                    refs,
                    &new_oid,
                    &format!("rebase (merge): {}", first_line(&msg)),
                )?;
                if let Some(orig) = stopped_sha {
                    RebaseMergeState::append_rewritten(gd, &orig, &new_oid)?;
                }
                crate::merge::clear_merge_state(repo)?;
                clear_step_state(gd)?;
            } else if has_staged_changes
                || (persisted_opts.keep_empty && is_conflict_stop && !head_already_moved)
            {
                let orig_commit = match stopped_sha {
                    Some(oid) => Some(load_commit(odb, &oid)?),
                    None => None,
                };
                let msg = resolve_continue_message(gd, orig_commit.as_ref(), repo, callbacks)?;
                let msg = maybe_apply_signoff(&msg, persisted_opts.signoff, repo)?;
                let author = load_author_for_continue(gd, orig_commit.as_ref(), repo)?;
                let committer = resolve_committer(repo)?;
                let parents = if at_new_root {
                    Vec::new()
                } else {
                    head_oid.into_iter().collect()
                };
                let new_commit = Commit::new(
                    idx_tree,
                    parents,
                    author,
                    committer,
                    orig_commit
                        .as_ref()
                        .map(|c| c.extra_headers().to_vec())
                        .unwrap_or_default(),
                    msg.clone(),
                );
                let new_oid = odb.write(ObjectKind::Commit, &new_commit.serialize())?;
                clear_at_new_root(gd)?;
                update_detached_head(
                    refs,
                    &new_oid,
                    &format!("rebase (continue): {}", first_line(&msg)),
                )?;
                if let Some(orig) = stopped_sha {
                    RebaseMergeState::append_rewritten(gd, &orig, &new_oid)?;
                }
                clear_step_state(gd)?;
                // If this was a `pick`/`reword`/`edit` that precedes a `squash`/`fixup`,
                // initialize the squash chain state for the newly committed base.
                if next_actionable_is_squash_or_fixup(gd)? {
                    let sq = SquashChainState::start_with_message(&msg);
                    sq.write(gd)?;
                }
            } else {
                // Either the user already manually committed the conflict resolution (advancing
                // detached HEAD), the conflict resolved to an empty diff without `--keep-empty`,
                // or we are resuming after `--edit-todo` with no pending conflict commit.
                if head_already_moved {
                    clear_at_new_root(gd)?;
                    if let (Some(orig), Some(cur_h)) = (stopped_sha, head_oid) {
                        RebaseMergeState::append_rewritten(gd, &orig, &cur_h)?;
                    }
                    if next_actionable_is_squash_or_fixup(gd)? {
                        if let Some(cur_h) = head_oid {
                            let cur_commit = load_commit(odb, &cur_h)?;
                            let sq = SquashChainState::start_with_message(cur_commit.message());
                            sq.write(gd)?;
                            RebaseMergeState::write_message_squash(gd, cur_commit.message())?;
                        }
                    }
                }
                crate::merge::clear_merge_state(repo)?;
                clear_step_state(gd)?;
            }
        }
    }

    let mut res = execute_rebase_loop(repo, odb, refs, index, callbacks)?;
    if !messages.is_empty() {
        messages.extend(res.messages);
        res.messages = messages;
    }
    Ok(res)
}

/// Aborts an in-progress rebase session, restoring the exact pre-rebase `HEAD`, branch ref,
/// index, and worktree, and leaving any `--update-refs` branches untouched.
pub fn rebase_abort(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
) -> Result<RebaseResult> {
    require_rebase_in_progress(repo)?;
    let gd = repo.git_dir();

    let (orig_head, head_name) = if RebaseMergeState::exists(gd) {
        let orig = RebaseMergeState::read_orig_head(gd)?
            .or(read_orig_head(gd)?)
            .ok_or_else(|| Error::Refused("missing orig-head in rebase-merge".to_string()))?;
        let name = RebaseMergeState::read_head_name(gd)?;
        (orig, name)
    } else {
        let apply = RebaseApplyState::read(gd)?;
        let orig = apply
            .orig_head
            .or(read_orig_head(gd)?)
            .ok_or_else(|| Error::Refused("missing orig-head in rebase-apply".to_string()))?;
        (orig, apply.head_name)
    };

    // Clean up any temporary `refs/rewritten/*` labels created during `--rebase-merges`.
    cleanup_rewritten_labels(refs)?;

    // Reset worktree and index back to `orig_head` BEFORE re-attaching the branch ref.
    reset(
        repo,
        odb,
        refs,
        index,
        &ResetOptions {
            kind: ResetKind::Hard,
            target: Some(orig_head),
            pathspec: None,
            record_orig_head: false,
        },
    )?;

    // Restore original branch attachment (or detached HEAD).
    let head_ref = RefName::from_raw("HEAD");
    if let Some(ref name) = head_name {
        if name.starts_with("refs/") {
            let branch_ref = RefName::new(name)?;
            refs.update_no_deref(&branch_ref, &orig_head, None, Some("rebase (abort)"))?;
            refs.set_symbolic(
                &head_ref,
                name,
                Some(&format!("rebase (abort): returning to {}", name)),
            )?;
        } else {
            refs.update_no_deref(&head_ref, &orig_head, None, Some("rebase (abort)"))?;
        }
    } else {
        refs.update_no_deref(&head_ref, &orig_head, None, Some("rebase (abort)"))?;
    }

    // Remove rebase state directories and transient pseudorefs (note: `update-refs` branches
    // were never modified during rebase, so they remain untouched).
    RebaseMergeState::cleanup(gd)?;
    RebaseApplyState::cleanup(gd)?;
    clear_operation_pseudorefs(gd)?;
    remove_pseudoref(gd, "REBASE_HEAD")?;
    crate::merge::clear_merge_state(repo)?;

    Ok(RebaseResult {
        head: Some(orig_head),
        stopped: false,
        messages: Vec::new(),
    })
}

/// Ends an in-progress rebase session without restoring `HEAD`, index, or worktree (`--quit`).
pub fn rebase_quit(repo: &RepoPaths) -> Result<RebaseResult> {
    require_rebase_in_progress(repo)?;
    let gd = repo.git_dir();

    if let Ok(refs) = RefStore::open(repo) {
        let _ = cleanup_rewritten_labels(&refs);
    }

    RebaseMergeState::cleanup(gd)?;
    RebaseApplyState::cleanup(gd)?;
    clear_operation_pseudorefs(gd)?;
    remove_pseudoref(gd, "REBASE_HEAD")?;
    crate::merge::clear_merge_state(repo)?;

    let head = RefStore::open(repo)
        .ok()
        .and_then(|r| r.read_head().ok())
        .and_then(|h| h.id());

    Ok(RebaseResult {
        head,
        stopped: false,
        messages: Vec::new(),
    })
}

/// Skips the current conflicting/stopped commit (`git rebase --skip`) and resumes the rebase.
pub fn rebase_skip(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
) -> Result<RebaseResult> {
    let mut callbacks = RebaseCallbacks::default();
    rebase_skip_with_callbacks(repo, odb, refs, index, &mut callbacks)
}

/// Skips the current conflicting/stopped commit with caller callbacks and resumes the rebase.
pub fn rebase_skip_with_callbacks(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    callbacks: &mut RebaseCallbacks<'_>,
) -> Result<RebaseResult> {
    require_rebase_in_progress(repo)?;
    let gd = repo.git_dir();

    // Reset worktree/index cleanly to current HEAD (or empty tree if at new root).
    if is_at_new_root(gd) {
        let empty_tree = empty_tree_id(odb)?;
        reset_worktree_to_tree(repo, odb, index, &empty_tree)?;
    } else if let Some(head_oid) = refs.read_head()?.id() {
        reset(
            repo,
            odb,
            refs,
            index,
            &ResetOptions {
                kind: ResetKind::Hard,
                target: Some(head_oid),
                pathspec: None,
                record_orig_head: false,
            },
        )?;
    }

    // Clear conflict/step markers for the skipped commit.
    crate::merge::clear_merge_state(repo)?;
    clear_step_state(gd)?;

    // Roll the skipped step back out of the squash chain. `execute_squash_like_step` absorbs
    // each step into the chain *before* attempting the merge so a conflict stop already has the
    // full draft; skipping the step must restore the pre-step snapshot (message segments and
    // `needs_editor`/`had_squash` flags), exactly like dropping it from the todo list.
    SquashChainState::restore_prev(gd)?;

    // If we were in a squash chain and the next command is NOT another squash/fixup,
    // finalize the squash message if needed before resuming.
    if SquashChainState::read(gd)?.is_some() && !next_actionable_is_squash_or_fixup(gd)? {
        let persisted_opts = PersistedRebaseOpts::read(gd)?;
        let mut msgs = Vec::new();
        if maybe_finalize_squash_chain(
            repo,
            odb,
            refs,
            index,
            &persisted_opts,
            callbacks,
            &mut msgs,
        )? {
            return Ok(RebaseResult {
                head: refs.read_head()?.id(),
                stopped: true,
                messages: msgs,
            });
        }
    }

    execute_rebase_loop(repo, odb, refs, index, callbacks)
}

/// Replaces the remaining todo list of an in-progress `.git/rebase-merge/` session
/// (`git rebase --edit-todo`).
pub fn rebase_edit_todo(
    repo: &RepoPaths,
    odb: &Odb,
    new_todo_text: &str,
) -> Result<Vec<TodoItem>> {
    require_rebase_in_progress(repo)?;
    let gd = repo.git_dir();
    if !RebaseMergeState::exists(gd) {
        return Err(Error::Refused(
            "cannot edit todo list: not an interactive/merge rebase".to_string(),
        ));
    }

    let comment_char = resolve_comment_char(repo);
    let parse_opts = TodoParseOptions {
        comment_char,
        preserve_comments: false,
    };
    let parsed = parse_todo_with_odb(new_todo_text, odb, &parse_opts)?;

    let seq = Sequencer::new(repo);
    seq.set_todo(&parsed)?;
    Ok(parsed)
}

// ===========================================================================
// Plan Resolution: upstream, --onto, --root, --fork-point
// ===========================================================================

/// Resolved endpoints for a rebase run.
#[derive(Clone, Debug)]
struct RebasePlan {
    /// Target commit to rebase onto (`None` only for `--root` without `--onto`).
    onto: Option<ObjectId>,
    /// Upstream commit OID (used for patch-id deduplication and up-to-date detection).
    upstream: Option<ObjectId>,
    /// Lower bound of commits to exclude from replay (`range_base..orig_head`).
    /// For `--fork-point`, this may be the fork point rather than `upstream`.
    /// `None` for `--root`.
    range_base: Option<ObjectId>,
}

/// Resolves `upstream`, `--fork-point`, `--onto`, and `--root` into a [`RebasePlan`].
fn resolve_rebase_plan(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    head: &Head,
    orig_head: ObjectId,
    options: &RebaseOptions,
) -> Result<RebasePlan> {
    if options.root {
        let onto = match options.onto {
            Some(id) => Some(peel_to_commit_id(odb, &id)?),
            None => None,
        };
        return Ok(RebasePlan {
            onto,
            upstream: None,
            range_base: None,
        });
    }

    // Resolve upstream: explicit `options.upstream`, or configured branch upstream.
    let (upstream_oid, upstream_ref_name) = match options.upstream {
        Some(id) => (peel_to_commit_id(odb, &id)?, None),
        None => resolve_configured_upstream(repo, odb, refs, head)?,
    };

    let onto_oid = match options.onto {
        Some(id) => peel_to_commit_id(odb, &id)?,
        None => upstream_oid,
    };

    // Determine effective range base. An explicit `range_base` (e.g. resolved by the
    // CLI from the upstream reflog) takes precedence; otherwise apply `--fork-point`
    // or fall back to the upstream.
    let range_base = if let Some(base) = options.range_base {
        Some(peel_to_commit_id(odb, &base)?)
    } else if options.fork_point {
        let reflog_oids = collect_upstream_reflog_oids(refs, upstream_oid, upstream_ref_name.as_deref())?;
        match fork_point(odb, &reflog_oids, &orig_head)? {
            Some(fp) => Some(fp),
            None => Some(upstream_oid),
        }
    } else {
        Some(upstream_oid)
    };

    Ok(RebasePlan {
        onto: Some(onto_oid),
        upstream: Some(upstream_oid),
        range_base,
    })
}

/// Resolves the upstream commit from gitconfig `branch.<name>.remote` + `branch.<name>.merge`.
fn resolve_configured_upstream(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    head: &Head,
) -> Result<(ObjectId, Option<String>)> {
    let branch_ref = head.refname().ok_or_else(|| {
        Error::Refused("There is no tracking information for the current branch.".to_string())
    })?;
    let short_branch = branch_ref.strip_prefix("refs/heads/").unwrap_or(branch_ref);

    let cfg = Config::load(repo.git_dir())?;
    let remote = cfg.get(&format!("branch.{}.remote", short_branch));
    let merge_ref = cfg.get(&format!("branch.{}.merge", short_branch));

    let (remote, merge_ref) = match (remote, merge_ref) {
        (Some(r), Some(m)) => (r, m),
        _ => {
            return Err(Error::Refused(
                "There is no tracking information for the current branch.".to_string(),
            ));
        }
    };

    let target_ref = if remote == "." {
        merge_ref
    } else {
        let short_merge = merge_ref.strip_prefix("refs/heads/").unwrap_or(&merge_ref);
        format!("refs/remotes/{}/{}", remote, short_merge)
    };

    let oid = refs.resolve(&target_ref)?.ok_or_else(|| {
        Error::Refused(format!(
            "cannot resolve upstream tracking ref '{}'",
            target_ref
        ))
    })?;
    Ok((peel_to_commit_id(odb, &oid)?, Some(target_ref)))
}

/// Collects candidate reflog OIDs for `--fork-point` (upstream tip + any matching branch
/// reflogs that currently point at `upstream_oid`).
fn collect_upstream_reflog_oids(
    refs: &RefStore,
    upstream_oid: ObjectId,
    explicit_ref_name: Option<&str>,
) -> Result<Vec<ObjectId>> {
    let mut oids = Vec::new();
    let mut seen = HashSet::new();
    let mut push_oid = |id: ObjectId| {
        if !id.is_null() && seen.insert(id) {
            oids.push(id);
        }
    };

    push_oid(upstream_oid);

    let mut candidate_refs: Vec<String> = Vec::new();
    if let Some(name) = explicit_ref_name {
        candidate_refs.push(name.to_string());
    } else {
        // Find all local and remote-tracking refs currently pointing at `upstream_oid`.
        for prefix in ["refs/heads/", "refs/remotes/"] {
            if let Ok(entries) = refs.list(prefix) {
                for entry in entries {
                    let resolved = entry
                        .peeled()
                        .copied()
                        .or_else(|| refs.resolve(entry.name().as_str()).ok().flatten());
                    if resolved == Some(upstream_oid) {
                        candidate_refs.push(entry.name().as_str().to_string());
                    }
                }
            }
        }
    }

    for ref_name in candidate_refs {
        if let Ok(entries) = refs.reflog(&ref_name) {
            // Walk newest to oldest (reflog entries are stored oldest-first).
            for entry in entries.iter().rev() {
                push_oid(*entry.new_id());
                push_oid(*entry.old());
            }
        }
    }

    Ok(oids)
}

// ===========================================================================
// Normalized Diff Patch-ID Computation (matches `git patch-id --stable`)
// ===========================================================================

/// Computes the normalized stable patch-id SHA-1 for a commit against its first parent
/// (or empty tree for a root commit), matching `git patch-id --stable`.
///
/// Returns `Ok(None)` for empty commits (no diff) or merge commits (>1 parent).
pub fn compute_commit_patch_id(odb: &Odb, commit_oid: &ObjectId) -> Result<Option<ObjectId>> {
    let commit = load_commit(odb, commit_oid)?;
    if commit.parents().len() > 1 {
        return Ok(None);
    }
    let parent_tree = match commit.parents().first() {
        Some(p) => Some(*load_commit(odb, p)?.tree()),
        None => None,
    };
    let diff_files = diff_trees(
        odb,
        parent_tree.as_ref(),
        Some(commit.tree()),
        &DiffOptions::default(),
    )?;
    if diff_files.is_empty() {
        return Ok(None);
    }
    let unified = format_unified(&diff_files, Some(odb));
    Ok(compute_patch_id_from_diff(&unified))
}

/// Computes a stable Git patch-id from unified diff bytes, matching `git patch-id --stable`.
///
/// Mirrors Git 2.39.5's `get_one_patchid()` in `builtin/patch-id.c`:
/// - Hashes whitespace-stripped diff lines per file (skipping `index`, `@@`, and `\`
///   no-trailing-newline marker lines) and sums each flushed SHA-1 digest into the 20-byte
///   accumulator with little-endian carry propagation.
/// - For binary diffs (`Binary files ... differ`), hashes the pre-image and post-image OIDs
///   captured from the `index <pre>..<post>` header and flushes the hunk immediately, matching
///   `git patch-id --stable` byte-for-byte.
pub fn compute_patch_id_from_diff(diff_bytes: &[u8]) -> Option<ObjectId> {
    let mut acc = [0u8; 20];
    let mut ctx = Sha1::new();
    let mut started = false;
    let mut patchlen: usize = 0;
    let mut pre_oid: Option<&[u8]> = None;
    let mut post_oid: Option<&[u8]> = None;
    let mut just_flushed_binary = false;

    for raw_line in diff_bytes.split(|&b| b == b'\n') {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line.starts_with(b"diff --git ") {
            if just_flushed_binary {
                // Git 2.39.5: after a `Binary files ... differ` flush, the next `diff --git`
                // begins the following file without flushing again or hashing the `diff --git`
                // header line (matching `git patch-id --stable`).
                just_flushed_binary = false;
                pre_oid = None;
                post_oid = None;
                continue;
            }
            if started {
                add_digest_stable(&mut acc, &ctx.finish());
                ctx = Sha1::new();
            }
            started = true;
            pre_oid = None;
            post_oid = None;
            patchlen += hash_stripped_ws(&mut ctx, line);
            continue;
        }
        if !started {
            continue;
        }
        if let Some(rest) = line.strip_prefix(b"index ") {
            let tok = rest.split(|&b| b == b' ').next().unwrap_or(rest);
            if let Some(dots) = tok.windows(2).position(|w| w == b"..") {
                pre_oid = Some(&tok[..dots]);
                post_oid = Some(&tok[dots + 2..]);
            }
            continue;
        }
        if line.starts_with(b"@@ ") || line.starts_with(b"\\") {
            continue;
        }
        if line.starts_with(b"Binary files ") && line.ends_with(b" differ") {
            if let (Some(pre), Some(post)) = (pre_oid, post_oid) {
                ctx.update(pre);
                ctx.update(post);
                add_digest_stable(&mut acc, &ctx.finish());
                ctx = Sha1::new();
                patchlen += pre.len() + post.len();
                just_flushed_binary = true;
            }
            continue;
        }
        if line.is_empty() {
            continue;
        }
        patchlen += hash_stripped_ws(&mut ctx, line);
    }

    if started && patchlen > 0 {
        add_digest_stable(&mut acc, &ctx.finish());
        Some(ObjectId::from_bytes(acc))
    } else {
        None
    }
}

fn hash_stripped_ws(hasher: &mut Sha1, line: &[u8]) -> usize {
    let mut buf = [0u8; 256];
    let mut len = 0usize;
    let mut total = 0usize;
    for &b in line {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c) {
            continue;
        }
        buf[len] = b;
        len += 1;
        total += 1;
        if len == buf.len() {
            hasher.update(&buf[..len]);
            len = 0;
        }
    }
    if len > 0 {
        hasher.update(&buf[..len]);
    }
    total
}

/// Adds `digest` into `acc` byte-by-byte with little-endian carry propagation, matching
/// Git's `add_to_hash()` in `patch-ids.c`.
fn add_digest_stable(acc: &mut [u8; 20], digest: &[u8; 20]) {
    let mut carry: u16 = 0;
    for i in 0..20 {
        let sum = acc[i] as u16 + digest[i] as u16 + carry;
        acc[i] = (sum & 0xff) as u8;
        carry = sum >> 8;
    }
}

/// Collects the set of normalized patch-ids already present on the upstream side
/// (`orig_head..upstream`), matching Git 2.39.5 (`--onto <newbase> <upstream>` checks
/// cherry-equivalent patch-ids strictly against `<upstream>`, NOT `<newbase>`).
fn collect_upstream_patch_ids(
    odb: &Odb,
    orig_head: ObjectId,
    plan: &RebasePlan,
) -> Result<HashSet<ObjectId>> {
    let mut upstream_ids = HashSet::new();
    let Some(upstream) = plan.upstream else {
        return Ok(upstream_ids);
    };

    let mut walk = RevWalk::new(odb);
    walk.push(upstream);
    walk.hide(orig_head);
    while let Some(cid) = walk.next()? {
        if let Some(pid) = compute_commit_patch_id(odb, &cid)? {
            upstream_ids.insert(pid);
        }
    }
    Ok(upstream_ids)
}

// ===========================================================================
// Todo List Generation (Linear, --rebase-merges, --update-refs)
// ===========================================================================

/// Default abbreviated object id length (`core.abbrev=auto` / unset).
const DEFAULT_ABBREV_LEN: usize = 7;

/// Minimum abbreviated object id length accepted by Git (`core.abbrev` floor).
const MIN_ABBREV_LEN: usize = 4;

/// Resolves the configured abbreviation length for generated todo commit ids.
fn rebase_abbrev_len(repo: &RepoPaths) -> usize {
    let Ok(cfg) = Config::load(repo.git_dir()) else {
        return DEFAULT_ABBREV_LEN;
    };
    match cfg.get("core.abbrev").as_deref().map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("no") || v.eq_ignore_ascii_case("false") => 40,
        Some(v) if v.is_empty() || v.eq_ignore_ascii_case("auto") => DEFAULT_ABBREV_LEN,
        Some(v) => v
            .parse::<usize>()
            .map(|n| n.clamp(MIN_ABBREV_LEN, 40))
            .unwrap_or(DEFAULT_ABBREV_LEN),
        None => DEFAULT_ABBREV_LEN,
    }
}

/// Returns the shortest unique hex prefix of `oid` (starting at `min_len`, growing to 40).
fn abbreviate_object(odb: &Odb, oid: &ObjectId, min_len: usize) -> String {
    let full = oid.to_hex();
    let mut len = min_len.clamp(MIN_ABBREV_LEN, 40);
    if len >= 40 {
        return full;
    }
    while len < 40 {
        match odb.resolve_prefix(&full[..len]) {
            Ok(matches) if matches.len() <= 1 && matches.iter().all(|m| m == oid) => {
                return full[..len].to_string();
            }
            Ok(_) => len += 1,
            Err(_) => return full,
        }
    }
    full
}

/// True when `oid`'s tree is identical to its first parent's tree (or the empty tree for a
/// root commit), i.e. the commit introduces no changes (`--allow-empty`).
fn commit_is_empty(odb: &Odb, oid: &ObjectId) -> Result<bool> {
    let commit = load_commit(odb, oid)?;
    let parent_tree = match commit.parents().first() {
        Some(parent) => *load_commit(odb, parent)?.tree(),
        None => ObjectId::from_hex(EMPTY_TREE_HEX).expect("valid empty tree hex"),
    };
    Ok(*commit.tree() == parent_tree)
}

/// Builds a generated `pick <abbrev> <subject>[ # empty]` todo item.
///
/// Git 2.39.5 spells generated commit ids with `%h` and appends ` # empty` when the commit's
/// tree equals its parent's tree (including `--allow-empty` commits).
fn todo_pick_item(
    odb: &Odb,
    oid: ObjectId,
    subject: &str,
    abbrev_len: usize,
    empty: bool,
) -> TodoItem {
    let mut display_subject = subject.trim().to_string();
    if empty {
        if display_subject.is_empty() {
            display_subject.push_str("# empty");
        } else {
            display_subject.push_str(" # empty");
        }
    }
    let display = abbreviate_object(odb, &oid, abbrev_len);
    let subject_opt = (!display_subject.is_empty()).then_some(display_subject.as_str());
    TodoItem::with_commit_display(TodoCommand::Pick, oid, &display, subject_opt)
}

/// Generates the initial todo list, tracked `update-refs` entries, and any patch-id skip
/// warning messages.
fn generate_todo_list(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    head_name: &str,
    orig_head: ObjectId,
    plan: &RebasePlan,
    options: &RebaseOptions,
) -> Result<(Vec<TodoItem>, Vec<UpdateRefEntry>, Vec<String>)> {
    if options.rebase_merges {
        return generate_rebase_merges_todo(repo, odb, refs, head_name, orig_head, plan, options);
    }

    // Standard linear todo: walk `range_base..orig_head` in oldest-first topological order,
    // ignoring merge commits (matching Git's `--no-merges` default for linear rebase).
    let mut walk = RevWalk::new(odb);
    walk.push(orig_head);
    if let Some(base) = plan.range_base {
        walk.hide(base);
    }
    walk.set_order(Order::Topo);
    walk.set_reverse(true);

    let all_in_range = walk.collect_all()?;

    // Discover in-range branch refs for `--update-refs`.
    let (refs_by_commit, update_ref_entries) = if options.update_refs {
        discover_update_refs(refs, head_name, &all_in_range)?
    } else {
        (HashMap::new(), Vec::new())
    };

    // Compute upstream patch-ids for cherry-equivalent deduplication (Git 2.39.5 skips
    // patch-id-identical upstream commits even under `--force-rebase`, except with `--root`
    // which has no upstream).
    let upstream_patch_ids = if !options.root {
        collect_upstream_patch_ids(odb, orig_head, plan)?
    } else {
        HashSet::new()
    };

    let mut todo = Vec::new();
    let mut messages = Vec::new();
    let abbrev_len = rebase_abbrev_len(repo);

    for cid in all_in_range {
        let commit = load_commit(odb, &cid)?;
        // Linear rebase skips merge commits (only replays non-merge commits).
        if commit.parents().len() > 1 {
            // Still attach any update-ref pointing at a skipped merge commit.
            if let Some(ref_names) = refs_by_commit.get(&cid) {
                for r in ref_names {
                    todo.push(TodoItem::update_ref(r.clone()));
                }
            }
            continue;
        }

        // Skip commits whose normalized patch-id already appears upstream.
        // Matching Git 2.39.5: do NOT emit `update-ref` for a commit skipped via patch-id.
        if !upstream_patch_ids.is_empty() {
            if let Some(pid) = compute_commit_patch_id(odb, &cid)? {
                if upstream_patch_ids.contains(&pid) {
                    messages.push(format!(
                        "warning: skipped previously applied commit {}",
                        short_oid(&cid)
                    ));
                    continue;
                }
            }
        }

        todo.push(todo_pick_item(
            odb,
            cid,
            &commit.subject(),
            abbrev_len,
            commit_is_empty(odb, &cid)?,
        ));

        if let Some(ref_names) = refs_by_commit.get(&cid) {
            for r in ref_names {
                todo.push(TodoItem::update_ref(r.clone()));
            }
        }
    }

    Ok((todo, update_ref_entries, messages))
}

/// Discovers local branches (`refs/heads/*`) other than the currently checked-out branch
/// pointing to commits inside `in_range`, returning `(commit -> sorted refnames, initial
/// UpdateRefEntry list)`.
fn discover_update_refs(
    refs: &RefStore,
    head_name: &str,
    in_range: &[ObjectId],
) -> Result<(HashMap<ObjectId, Vec<String>>, Vec<UpdateRefEntry>)> {
    let range_set: HashSet<ObjectId> = in_range.iter().copied().collect();
    let mut by_commit: HashMap<ObjectId, Vec<String>> = HashMap::new();
    let mut entries: Vec<UpdateRefEntry> = Vec::new();

    let all_heads = refs.list("refs/heads/")?;
    for entry in all_heads {
        let ref_name = entry.name().as_str();
        if ref_name == head_name {
            continue;
        }
        let target = entry
            .peeled()
            .copied()
            .or_else(|| refs.resolve(ref_name).ok().flatten());
        if let Some(oid) = target {
            if range_set.contains(&oid) {
                by_commit
                    .entry(oid)
                    .or_default()
                    .push(ref_name.to_string());
                entries.push(UpdateRefEntry {
                    ref_name: ref_name.to_string(),
                    old_oid: oid,
                    new_oid: ObjectId::null(),
                });
            }
        }
    }

    for list in by_commit.values_mut() {
        list.sort();
    }
    entries.sort_by(|a, b| a.ref_name.cmp(&b.ref_name));
    Ok((by_commit, entries))
}

/// Generates a `--rebase-merges` DAG replay todo list using `label`, `reset`, `pick`,
/// `merge -C`, and optional `update-ref` instructions matching Git 2.39.5.
fn generate_rebase_merges_todo(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    head_name: &str,
    orig_head: ObjectId,
    plan: &RebasePlan,
    options: &RebaseOptions,
) -> Result<(Vec<TodoItem>, Vec<UpdateRefEntry>, Vec<String>)> {
    let abbrev_len = rebase_abbrev_len(repo);
    let mut walk = RevWalk::new(odb);
    walk.push(orig_head);
    if let Some(base) = plan.range_base {
        walk.hide(base);
    }
    walk.set_order(Order::Topo);
    walk.set_reverse(true);

    let in_range_vec = walk.collect_all()?;
    let in_range: HashSet<ObjectId> = in_range_vec.iter().copied().collect();

    if in_range_vec.is_empty() {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }

    let (refs_by_commit, update_ref_entries) = if options.update_refs {
        discover_update_refs(refs, head_name, &in_range_vec)?
    } else {
        (HashMap::new(), Vec::new())
    };

    // Preload commits in range and identify fork points (commits in range that are parents
    // of more than one commit in range, or non-first parents of a merge commit in range).
    let mut commits: HashMap<ObjectId, Commit> = HashMap::with_capacity(in_range_vec.len());
    let mut empty_flags: HashMap<ObjectId, bool> = HashMap::with_capacity(in_range_vec.len());
    let mut child_count: HashMap<ObjectId, usize> = HashMap::new();
    let mut merged_parents: HashSet<ObjectId> = HashSet::new();
    let mut external_parents: BTreeSet<ObjectId> = BTreeSet::new();

    for &cid in &in_range_vec {
        let c = load_commit(odb, &cid)?;
        for (idx, &p) in c.parents().iter().enumerate() {
            if in_range.contains(&p) {
                *child_count.entry(p).or_insert(0) += 1;
                if idx > 0 {
                    merged_parents.insert(p);
                }
            } else if idx > 0 {
                // External side branch parent (outside range, e.g. already on upstream):
                // record so merge can reference its commit directly or via label.
                external_parents.insert(p);
            }
        }
        let parent_tree = match c.parents().first() {
            Some(p) => *load_commit(odb, p)?.tree(),
            None => ObjectId::from_hex(EMPTY_TREE_HEX).expect("valid empty tree hex"),
        };
        empty_flags.insert(cid, *c.tree() == parent_tree);
        commits.insert(cid, c);
    }

    // Commits inside the range that require a `label` after being replayed:
    // - any commit with > 1 child in range (branch point)
    // - any commit referenced as a 2nd+ parent of a merge commit in range
    let mut needs_label: HashSet<ObjectId> = HashSet::new();
    for (&cid, &cnt) in &child_count {
        if cnt > 1 {
            needs_label.insert(cid);
        }
    }
    for &cid in &merged_parents {
        needs_label.insert(cid);
    }

    // Assign deterministic, unique, Git-safe label names.
    let mut used_labels: HashSet<String> = HashSet::new();
    used_labels.insert("onto".to_string());
    let mut label_for_commit: HashMap<ObjectId, String> = HashMap::new();
    let mut branch_point_counter = 0usize;

    // Assign readable labels for merged branch tips from the merge commit subject (e.g.
    // "Merge branch 'side'" -> "side") and "branch-point[-N]" for internal fork points.
    let mut merge_tip_hint: HashMap<ObjectId, String> = HashMap::new();
    for &cid in &in_range_vec {
        let c = &commits[&cid];
        if c.parents().len() > 1 {
            let subj = c.subject();
            let extracted = extract_merge_branch_label(&subj);
            for &p in &c.parents()[1..] {
                if in_range.contains(&p) {
                    merge_tip_hint
                        .entry(p)
                        .or_insert_with(|| extracted.clone());
                }
            }
        }
    }

    for &cid in &in_range_vec {
        if !needs_label.contains(&cid) {
            continue;
        }
        let base_name = if let Some(hint) = merge_tip_hint.get(&cid) {
            sanitize_label_name(hint)
        } else {
            branch_point_counter += 1;
            if branch_point_counter == 1 {
                "branch-point".to_string()
            } else {
                format!("branch-point-{}", branch_point_counter)
            }
        };
        let unique = make_unique_label(&base_name, &mut used_labels);
        label_for_commit.insert(cid, unique);
    }

    let mut todo = Vec::new();
    let mut emitted: HashSet<ObjectId> = HashSet::new();
    let mut current_pos: Option<Option<ObjectId>> = None; // None = at `onto`, Some(None) = [new root], Some(Some(cid)) = at cid

    // Always begin with `label onto`.
    todo.push(TodoItem::label("onto"));

    /// Opens a new Git 2.39.5 rebase-merges branch group: a blank separator line followed
    /// by the `reset` that positions HEAD for the group (see `make_script_with_merges`).
    fn push_reset_group(todo: &mut Vec<TodoItem>, label: impl Into<String>) {
        todo.push(TodoItem::comment(""));
        todo.push(TodoItem::reset(label));
    }

    // Recursive post-order emission: to emit `cid`, first ensure all 2nd+ parents inside
    // `in_range` are emitted (and labeled), then ensure 1st parent is current HEAD (emitting
    // it if needed, or emitting `reset <label>` / `reset onto` / `reset [new root]`), then
    // emit `pick` or `merge -C` for `cid` and any `label` / `update-ref` for `cid`.
    fn emit_commit(
        cid: ObjectId,
        odb: &Odb,
        abbrev_len: usize,
        in_range: &HashSet<ObjectId>,
        commits: &HashMap<ObjectId, Commit>,
        empty_flags: &HashMap<ObjectId, bool>,
        label_for_commit: &HashMap<ObjectId, String>,
        refs_by_commit: &HashMap<ObjectId, Vec<String>>,
        emitted: &mut HashSet<ObjectId>,
        current_pos: &mut Option<Option<ObjectId>>,
        todo: &mut Vec<TodoItem>,
        is_root_without_onto: bool,
    ) {
        if emitted.contains(&cid) {
            return;
        }
        let commit = &commits[&cid];
        let parents = commit.parents();

        // 1. Emit all 2nd..Nth in-range parents first so their labels exist before the merge.
        for &p in parents.iter().skip(1) {
            if in_range.contains(&p) && !emitted.contains(&p) {
                emit_commit(
                    p,
                    odb,
                    abbrev_len,
                    in_range,
                    commits,
                    empty_flags,
                    label_for_commit,
                    refs_by_commit,
                    emitted,
                    current_pos,
                    todo,
                    is_root_without_onto,
                );
            }
        }

        // 2. Position HEAD at the 1st parent (or `onto` / `[new root]`).
        match parents.first().copied() {
            Some(p1) if in_range.contains(&p1) => {
                if !emitted.contains(&p1) {
                    emit_commit(
                        p1,
                        odb,
                        abbrev_len,
                        in_range,
                        commits,
                        empty_flags,
                        label_for_commit,
                        refs_by_commit,
                        emitted,
                        current_pos,
                        todo,
                        is_root_without_onto,
                    );
                }
                if *current_pos != Some(Some(p1)) {
                    if let Some(lbl) = label_for_commit.get(&p1) {
                        push_reset_group(todo, lbl.clone());
                        *current_pos = Some(Some(p1));
                    }
                }
            }
            None => {
                // Root commit: each Git branch group starts with an explicit reset even when
                // HEAD is already at that position (verified against Git 2.39.5).
                if is_root_without_onto {
                    push_reset_group(todo, NEW_ROOT_LABEL);
                    *current_pos = Some(None);
                } else {
                    push_reset_group(todo, "onto");
                    *current_pos = None;
                }
            }
            Some(_) => {
                // First parent is outside `in_range` (i.e. at or below `range_base`) -> `onto`.
                // Git always opens a fresh branch group with `reset onto`, even when the
                // previous group ended at `onto` (`t3418.8` FAKE_LINES line numbering).
                push_reset_group(todo, "onto");
                *current_pos = None;
            }
        }

        // 3. Emit the commit instruction (`pick` for normal/root, `merge -C` for merge).
        if parents.len() <= 1 {
            todo.push(todo_pick_item(
                odb,
                cid,
                &commit.subject(),
                abbrev_len,
                empty_flags.get(&cid).copied().unwrap_or(false),
            ));
        } else {
            let mut heads = Vec::with_capacity(parents.len() - 1);
            for &p in parents.iter().skip(1) {
                if let Some(lbl) = label_for_commit.get(&p) {
                    heads.push(lbl.clone());
                } else {
                    // External parent outside range: reference its full commit OID directly.
                    heads.push(p.to_hex());
                }
            }
            let heads_str = heads.join(" ");
            let subj = commit.subject();
            let subj_opt = (!subj.is_empty()).then_some(subj.as_str());
            let display = abbreviate_object(odb, &cid, abbrev_len);
            todo.push(TodoItem::merge_display(
                Some(TodoFlag::KeepMessage),
                Some(cid),
                Some(&display),
                &heads_str,
                subj_opt,
            ));
        }

        emitted.insert(cid);
        *current_pos = Some(Some(cid));

        if let Some(lbl) = label_for_commit.get(&cid) {
            todo.push(TodoItem::label(lbl.clone()));
        }
        if let Some(ref_names) = refs_by_commit.get(&cid) {
            for r in ref_names {
                todo.push(TodoItem::update_ref(r.clone()));
            }
        }
    }

    let is_root_without_onto = options.root && plan.onto.is_none();
    emit_commit(
        orig_head,
        odb,
        abbrev_len,
        &in_range,
        &commits,
        &empty_flags,
        &label_for_commit,
        &refs_by_commit,
        &mut emitted,
        &mut current_pos,
        &mut todo,
        is_root_without_onto,
    );

    Ok((todo, update_ref_entries, Vec::new()))
}

fn extract_merge_branch_label(subject: &str) -> String {
    // Git 2.39.5 `make_script_with_merges`: for any `Merge ...` subject, the label is the
    // first single-quoted token (`Merge branch 'side'`, `Merge tag 'v1'`, ...). GitHub-style
    // `Merge pull request #N from user/branch` uses everything after ` from `.
    if let Some(rest) = subject.strip_prefix("Merge ") {
        if let Some(open) = rest.find('\'') {
            if let Some(close) = rest[open + 1..].find('\'') {
                let name = &rest[open + 1..open + 1 + close];
                if !name.is_empty() {
                    return name.to_string();
                }
            }
        }
        if let Some(rest) = rest.strip_prefix("pull request ") {
            if let Some(pos) = rest.find(" from ") {
                let name = &rest[pos + " from ".len()..];
                if !name.is_empty() {
                    return name.to_string();
                }
            }
        }
    }
    if subject.is_empty() {
        "merge".to_string()
    } else {
        subject.to_string()
    }
}

fn sanitize_label_name(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' {
            out.push(ch);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') || out.ends_with('.') {
        out.pop();
    }
    while out.starts_with('-') || out.starts_with('.') {
        out.remove(0);
    }
    if out.is_empty() || out == "HEAD" || out == "onto" {
        "branch".to_string()
    } else {
        out
    }
}

fn make_unique_label(base: &str, used: &mut HashSet<String>) -> String {
    if used.insert(base.to_string()) {
        return base.to_string();
    }
    let mut idx = 2usize;
    loop {
        let candidate = format!("{}-{}", base, idx);
        if used.insert(candidate.clone()) {
            return candidate;
        }
        idx += 1;
    }
}

// ===========================================================================
// --autosquash Reordering (`fixup!`, `amend!`, `squash!`, chained & hash prefixes)
// ===========================================================================

/// Kind of autosquash prefix parsed from a commit subject.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AutosquashKind {
    Fixup,
    Amend,
    Squash,
}

/// Parses leading `fixup! `, `amend! `, or `squash! ` prefixes (including chained prefixes
/// like `fixup! fixup! foo`), returning `(outermost_kind, target_needle)`.
fn parse_autosquash_subject(subject: &str) -> Option<(AutosquashKind, &str)> {
    let (first_kind, mut rest) = strip_one_autosquash_prefix(subject)?;
    // Strip any chained prefixes (e.g. `fixup! squash! target` targets `target` while
    // retaining the outermost command `first_kind`, matching Git 2.39.5 `sequencer.c`).
    while let Some((_, next_rest)) = strip_one_autosquash_prefix(rest) {
        rest = next_rest;
    }
    let needle = rest.trim_start();
    if needle.is_empty() {
        None
    } else {
        Some((first_kind, needle))
    }
}

fn strip_one_autosquash_prefix(s: &str) -> Option<(AutosquashKind, &str)> {
    if let Some(rest) = s.strip_prefix("fixup! ") {
        Some((AutosquashKind::Fixup, rest.trim_start()))
    } else if let Some(rest) = s.strip_prefix("amend! ") {
        Some((AutosquashKind::Amend, rest.trim_start()))
    } else if let Some(rest) = s.strip_prefix("squash! ") {
        Some((AutosquashKind::Squash, rest.trim_start()))
    } else {
        None
    }
}

/// Reorders `fixup!`, `amend!`, and `squash!` commits behind their target commits,
/// matching Git 2.39.5 `--autosquash` semantics:
/// - Matches by subject prefix (exact or leading prefix of an earlier non-autosquash target
///   subject, or another matching subject if chained) OR by abbreviated/full hex commit OID.
/// - Converts `fixup!` -> `fixup`, `squash!` -> `squash`, `amend!` -> `fixup -C` (or
///   `fixup -c`? Note: Git 2.39.5 emits `fixup -C` for `amend!`!).
/// - Preserves relative chronological order among multiple autosquash commits targeting the
///   same base commit (each inserted at the end of that target's existing fixup/squash chain).
///
/// Uses Git's default 7-character abbreviation for rewritten todo lines; callers that resolve
/// `core.abbrev` should use [`apply_autosquash_with_abbrev`].
pub fn apply_autosquash(odb: &Odb, items: Vec<TodoItem>) -> Result<Vec<TodoItem>> {
    apply_autosquash_with_abbrev(odb, items, DEFAULT_ABBREV_LEN)
}

/// Like [`apply_autosquash`], but generates commit ids with `abbrev_len` minimum hex chars.
pub fn apply_autosquash_with_abbrev(
    odb: &Odb,
    items: Vec<TodoItem>,
    abbrev_len: usize,
) -> Result<Vec<TodoItem>> {
    let mut entries: Vec<AutosquashEntry> = Vec::with_capacity(items.len());
    for item in items {
        let orig_subject = if let Some(oid) = item.commit {
            load_commit(odb, &oid)
                .map(|c| c.subject())
                .unwrap_or_else(|_| item.subject().unwrap_or("").to_string())
        } else {
            item.subject().unwrap_or("").to_string()
        };
        entries.push(AutosquashEntry {
            item,
            orig_subject,
            is_autosquashed: false,
        });
    }

    let mut i = 0usize;
    while i < entries.len() {
        // Only reorder `pick` items with a commit and an autosquash subject prefix.
        if entries[i].item.command != TodoCommand::Pick || entries[i].is_autosquashed {
            i += 1;
            continue;
        }
        let Some(oid) = entries[i].item.commit else {
            i += 1;
            continue;
        };
        let Some((kind, needle_owned)) =
            parse_autosquash_subject(&entries[i].orig_subject).map(|(k, n)| (k, n.to_string()))
        else {
            i += 1;
            continue;
        };

        let target_idx = find_autosquash_target(&entries[..i], &needle_owned);

        let Some(mut insert_after) = target_idx else {
            i += 1;
            continue;
        };

        // Advance `insert_after` past any existing fixup/squash items already attached to this
        // target so multiple fixups stay in their original order.
        while insert_after + 1 < i
            && matches!(
                entries[insert_after + 1].item.command,
                TodoCommand::Fixup | TodoCommand::FixupC | TodoCommand::Squash
            )
        {
            insert_after += 1;
        }

        let mut moved = entries.remove(i);
        let display = abbreviate_object(odb, &oid, abbrev_len);
        let mut subj = moved.orig_subject.trim().to_string();
        if commit_is_empty(odb, &oid)? {
            if subj.is_empty() {
                subj.push_str("# empty");
            } else {
                subj.push_str(" # empty");
            }
        }
        let subj_opt = (!subj.is_empty()).then_some(subj.as_str());
        moved.item = match kind {
            AutosquashKind::Fixup => {
                TodoItem::with_commit_display(TodoCommand::Fixup, oid, &display, subj_opt)
            }
            AutosquashKind::Squash => {
                TodoItem::with_commit_display(TodoCommand::Squash, oid, &display, subj_opt)
            }
            AutosquashKind::Amend => {
                TodoItem::fixup_with_flag_display(TodoFlag::KeepMessage, oid, &display, subj_opt)
            }
        };
        moved.is_autosquashed = true;

        let insert_pos = insert_after + 1;
        entries.insert(insert_pos, moved);
        i += 1;
    }

    Ok(entries.into_iter().map(|e| e.item).collect())
}

struct AutosquashEntry {
    item: TodoItem,
    orig_subject: String,
    is_autosquashed: bool,
}

impl AutosquashLookup for AutosquashEntry {
    fn commit_oid(&self) -> Option<ObjectId> {
        self.item.commit
    }

    fn subject_str(&self) -> &str {
        &self.orig_subject
    }

    fn is_squash_like(&self) -> bool {
        matches!(
            self.item.command,
            TodoCommand::Fixup | TodoCommand::FixupC | TodoCommand::Squash
        )
    }
}

fn find_autosquash_target<T>(entries: &[T], needle: &str) -> Option<usize>
where
    T: AutosquashLookup,
{
    let is_hex = needle.len() >= 4 && needle.bytes().all(|b| b.is_ascii_hexdigit());
    let needle_lower = if is_hex {
        Some(needle.to_ascii_lowercase())
    } else {
        None
    };

    // Pass 1: match by hex commit OID prefix against any preceding commit item.
    if let Some(ref hex) = needle_lower {
        for (idx, e) in entries.iter().enumerate() {
            if let Some(oid) = e.commit_oid() {
                if oid.to_hex().starts_with(hex) && !e.is_squash_like() {
                    return Some(idx);
                }
            }
        }
    }

    // Pass 2a: exact subject match against preceding non-squash/non-fixup commits
    // (earliest matching commit wins, matching Git 2.39.5 `todo_list_rearrange_squash`).
    for (idx, e) in entries.iter().enumerate() {
        if e.commit_oid().is_none() || e.is_squash_like() {
            continue;
        }
        if e.subject_str() == needle {
            return Some(idx);
        }
    }

    // Pass 2b: subject prefix match against preceding non-squash/non-fixup commits
    // (earliest matching commit wins).
    for (idx, e) in entries.iter().enumerate() {
        if e.commit_oid().is_none() || e.is_squash_like() {
            continue;
        }
        if e.subject_str().starts_with(needle) {
            return Some(idx);
        }
    }

    // Pass 3: fallback — allow hex match even if commit is already a fixup/squash (chained).
    if let Some(ref hex) = needle_lower {
        for (idx, e) in entries.iter().enumerate() {
            if let Some(oid) = e.commit_oid() {
                if oid.to_hex().starts_with(hex) {
                    return Some(idx);
                }
            }
        }
    }

    None
}

trait AutosquashLookup {
    fn commit_oid(&self) -> Option<ObjectId>;
    fn subject_str(&self) -> &str;
    fn is_squash_like(&self) -> bool;
}

// ===========================================================================
// Main Rebase Execution Loop
// ===========================================================================

/// Runs remaining todo instructions from `.git/rebase-merge/git-rebase-todo` until completion
/// or a stop condition (conflict, `edit`, `reword`, `break`, or `exec`).
fn execute_rebase_loop(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    callbacks: &mut RebaseCallbacks<'_>,
) -> Result<RebaseResult> {
    let gd = repo.git_dir();
    let seq = Sequencer::new(repo);
    let persisted_opts = PersistedRebaseOpts::read(gd)?;
    let mut messages = Vec::new();

    loop {
        let Some(item) = seq.next()? else {
            // All todo items done: finalize rebase, re-attach branch, apply update-refs,
            // clean up `.git/rebase-merge/` and `refs/rewritten/*`.
            return finish_rebase(repo, odb, refs, messages);
        };

        match item.command {
            TodoCommand::Comment | TodoCommand::Noop | TodoCommand::Drop => {
                // Nothing to apply.
                continue;
            }
            TodoCommand::Break => {
                let head = refs.read_head()?.id();
                write_stop_reason(gd, &RebaseStopReason::Break)?;
                messages.push(format!(
                    "Stopped at {}",
                    head.map(|h| short_oid(&h)).unwrap_or_else(|| "HEAD".to_string())
                ));
                return Ok(RebaseResult {
                    head,
                    stopped: true,
                    messages,
                });
            }
            TodoCommand::Exec => {
                let cmd = item
                    .exec_command()
                    .ok_or_else(|| Error::Refused("exec instruction missing command".to_string()))?
                    .to_string();
                let mut ok = false;
                if let Some(ref mut hook) = callbacks.exec_hook {
                    ok = hook(&cmd)?;
                }
                if !ok {
                    let head = refs.read_head()?.id();
                    write_stop_reason(
                        gd,
                        &RebaseStopReason::Exec {
                            command: cmd.clone(),
                        },
                    )?;
                    messages.push(format!(
                        "Execution failed: {}\nYou can fix the problem, and then run\n\n  git rebase --continue\n",
                        cmd
                    ));
                    return Ok(RebaseResult {
                        head,
                        stopped: true,
                        messages,
                    });
                }
            }
            TodoCommand::Label => {
                let label = item
                    .label_name()
                    .ok_or_else(|| Error::Refused("label instruction missing name".to_string()))?;
                let head_oid = refs
                    .read_head()?
                    .id()
                    .ok_or_else(|| Error::Refused("cannot create label on unborn HEAD".to_string()))?;
                let ref_str = format!("{}{}", REWRITTEN_REF_PREFIX, label);
                let ref_name = RefName::new(&ref_str)?;
                refs.update_no_deref(&ref_name, &head_oid, None, None)?;
            }
            TodoCommand::Reset => {
                let label = item
                    .label_name()
                    .ok_or_else(|| Error::Refused("reset instruction missing label".to_string()))?;
                if label == NEW_ROOT_LABEL {
                    let onto = RebaseMergeState::read_onto(gd)?
                        .unwrap_or(create_empty_root_sentinel_commit(repo, odb)?);
                    detach_to_new_root(repo, odb, refs, index, &onto)?;
                } else {
                    let target_oid = resolve_label_or_commit(odb, refs, label)?;
                    clear_at_new_root(gd)?;
                    detach_to_commit(
                        repo,
                        odb,
                        refs,
                        index,
                        &target_oid,
                        &format!("rebase (reset): {}", label),
                    )?;
                }
            }
            TodoCommand::UpdateRef => {
                let ref_name = item.ref_name().ok_or_else(|| {
                    Error::Refused("update-ref instruction missing ref name".to_string())
                })?;
                let head_oid = refs
                    .read_head()?
                    .id()
                    .ok_or_else(|| Error::Refused("cannot record update-ref on unborn HEAD".to_string()))?;
                record_update_ref_target(gd, refs, ref_name, head_oid)?;
            }
            TodoCommand::Pick | TodoCommand::Reword | TodoCommand::Edit => {
                let commit_oid = resolve_item_commit(odb, refs, &item)?;
                let step = execute_pick_like_step(
                    repo,
                    odb,
                    refs,
                    index,
                    &item,
                    commit_oid,
                    &persisted_opts,
                    callbacks,
                    &mut messages,
                )?;
                if step.stopped {
                    return Ok(RebaseResult {
                        head: refs.read_head()?.id(),
                        stopped: true,
                        messages,
                    });
                }
            }
            TodoCommand::Squash | TodoCommand::Fixup | TodoCommand::FixupC => {
                let commit_oid = resolve_item_commit(odb, refs, &item)?;
                let step = execute_squash_like_step(
                    repo,
                    odb,
                    refs,
                    index,
                    &item,
                    commit_oid,
                    &persisted_opts,
                    callbacks,
                    &mut messages,
                )?;
                if step.stopped {
                    return Ok(RebaseResult {
                        head: refs.read_head()?.id(),
                        stopped: true,
                        messages,
                    });
                }
            }
            TodoCommand::Merge => {
                let step = execute_merge_step(
                    repo,
                    odb,
                    refs,
                    index,
                    &item,
                    &persisted_opts,
                    callbacks,
                    &mut messages,
                )?;
                if step.stopped {
                    return Ok(RebaseResult {
                        head: refs.read_head()?.id(),
                        stopped: true,
                        messages,
                    });
                }
            }
            TodoCommand::Revert => {
                return Err(Error::Refused(
                    "revert instruction is not supported in rebase-merge todo".to_string(),
                ));
            }
        }
    }
}

struct StepOutcome {
    stopped: bool,
}

/// Built-in merge strategies that are implemented in-process.
///
/// This is the single source of truth for the built-in set; CLI predicates delegate here so
/// there is never a second literal list to drift.
pub fn is_builtin_merge_strategy(name: &str) -> bool {
    matches!(
        name,
        "ort" | "recursive" | "resolve" | "octopus" | "ours" | "subtree"
    )
}

/// Result of one replay-step merge plus whether an external strategy owned the worktree.
#[derive(Debug)]
struct StepMerge {
    result: MergeResult,
    /// True when [`RebaseCallbacks::custom_merge`] produced `result`; the helper already
    /// updated the worktree/index, so callers must not replay an in-process merge over it.
    external: bool,
}

/// Applies persisted built-in `-s`/`-X` options to a replay step's merge options.
///
/// Custom strategies already receive the raw `strategy_options` through
/// [`CustomMergeRequest`]; this helper is the single translation point for the in-process
/// engines so `--continue`/`--skip` replay the same semantics as the initial run.
fn apply_persisted_merge_options(opts: &PersistedRebaseOpts, merge_opts: &mut MergeOptions) {
    if let Some(strategy) = opts.strategy.as_deref() {
        if matches!(
            strategy,
            "ort" | "recursive" | "resolve" | "ours" | "theirs"
        ) {
            merge_opts.strategy = strategy.to_string();
        }
    }
    for option in &opts.strategy_options {
        match option.as_str() {
            "ours" => merge_opts.favor_ours = true,
            "theirs" => merge_opts.favor_theirs = true,
            "ignore-space-change" | "ignore-all-space" | "ignore-space-at-eol"
            | "ignore-cr-at-eol" => merge_opts.ignore_whitespace = true,
            "diff3" | "zdiff3" => merge_opts.diff3 = true,
            "no-renormalize" | "renormalize" => {}
            s if s.starts_with("conflict-marker-size=") => {
                if let Ok(size) = s["conflict-marker-size=".len()..].parse::<usize>() {
                    if size > 0 {
                        merge_opts.marker_size = size;
                    }
                }
            }
            s if s.starts_with("diff-algorithm=") => {}
            // `rename-threshold=`, `subtree=`, and other engine-specific hints are validated
            // by the CLI or custom helper; the in-process engine ignores them safely.
            _ => {}
        }
    }
}

/// Runs the persisted strategy for one replay step.
///
/// Built-in strategies (and the default `ort`) use `builtin`, preserving the existing
/// in-process merge behavior. A non-built-in name calls the caller's
/// [`RebaseCallbacks::custom_merge`] hook with the merge bases/remotes; if no hook was
/// installed the helper is reported as missing with Git's exact message.
fn run_rebase_merge<F>(
    callbacks: &mut RebaseCallbacks<'_>,
    opts: &PersistedRebaseOpts,
    bases: Vec<ObjectId>,
    remotes: Vec<(ObjectId, String)>,
    builtin: F,
) -> Result<StepMerge>
where
    F: FnOnce() -> Result<MergeResult>,
{
    if let Some(strategy) = opts.strategy.as_deref() {
        if !is_builtin_merge_strategy(strategy) {
            let hook = callbacks.custom_merge.as_mut().ok_or_else(|| {
                Error::Refused(format!("Could not find merge strategy '{}'.", strategy))
            })?;
            let request = CustomMergeRequest {
                strategy: strategy.to_string(),
                options: opts.strategy_options.clone(),
                bases,
                head_label: "HEAD".to_string(),
                remotes,
            };
            let result = hook(&request)?;
            return Ok(StepMerge {
                result,
                external: true,
            });
        }
    }
    Ok(StepMerge {
        result: builtin()?,
        external: false,
    })
}

/// Executes `pick`, `reword`, or `edit`.
#[allow(clippy::too_many_arguments)]
fn execute_pick_like_step(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    item: &TodoItem,
    commit_oid: ObjectId,
    opts: &PersistedRebaseOpts,
    callbacks: &mut RebaseCallbacks<'_>,
    messages: &mut Vec<String>,
) -> Result<StepOutcome> {
    let gd = repo.git_dir();
    let orig_commit = load_commit(odb, &commit_oid)?;
    let at_new_root = is_at_new_root(gd);
    let head_oid = if at_new_root {
        None
    } else {
        refs.read_head()?.id()
    };

    let parent_tree = match orig_commit.parents().first() {
        Some(p) => Some(*load_commit(odb, p)?.tree()),
        None => None,
    };
    let orig_was_empty = match parent_tree {
        Some(pt) => pt == *orig_commit.tree(),
        None => *orig_commit.tree() == empty_tree_id(odb)?,
    };

    let head_tree = match head_oid {
        Some(h) => *load_commit(odb, &h)?.tree(),
        None => empty_tree_id(odb)?,
    };

    // Perform 3-way merge: base = parent_tree, ours = head_tree, theirs = orig_commit.tree().
    let mut merge_opts = MergeOptions::default();
    apply_persisted_merge_options(opts, &mut merge_opts);
    merge_opts.ours_label = "HEAD".to_string();
    merge_opts.theirs_label = format!("{} ({})", short_oid(&commit_oid), orig_commit.subject());
    merge_opts.ignore_whitespace |= opts.ignore_whitespace;
    if opts.whitespace.as_deref() == Some("fix") || opts.whitespace.as_deref() == Some("strip") {
        // Whitespace mode is noted; standard ort merge preserves exact lines.
    }

    let StepMerge {
        result: mut merge_res,
        external,
    } = run_rebase_merge(
        callbacks,
        opts,
        orig_commit.parents().first().copied().into_iter().collect(),
        vec![(commit_oid, merge_opts.theirs_label.clone())],
        || {
            merge_trees(
                odb,
                parent_tree.as_ref(),
                &head_tree,
                orig_commit.tree(),
                &merge_opts,
            )
        },
    )?;

    if merge_res.status == MergeStatus::Conflicts {
        if !external {
            apply_merge_to_worktree(repo, odb, &mut merge_res)?;
        }
        *index = merge_res.index.clone();
        let conflict_paths = collect_conflict_paths(&merge_res);
        let merge_msg = format_conflict_merge_msg(orig_commit.message(), &conflict_paths);
        write_merge_msg(gd, &merge_msg)?;
        if let Some(auto_tree) = merge_res.tree {
            write_auto_merge(gd, &auto_tree)?;
        }
        write_pseudoref(gd, "REBASE_HEAD", &commit_oid)?;
        write_conflict_head(gd, refs.read_head()?.id())?;
        RebaseMergeState::write_stopped_sha(gd, &commit_oid)?;
        RebaseMergeState::write_message(gd, orig_commit.message())?;
        RebaseMergeState::write_author_script(
            gd,
            &AuthorScript::from_signature(orig_commit.author()),
        )?;
        write_stop_reason(
            gd,
            &RebaseStopReason::Conflict {
                commit: Some(commit_oid),
                paths: conflict_paths.clone(),
            },
        )?;
        messages.extend(merge_res.messages);
        messages.push(format!(
            "error: could not apply {}... {}",
            short_oid(&commit_oid),
            orig_commit.subject()
        ));
        return Ok(StepOutcome { stopped: true });
    }

    // The step merged cleanly; its snapshot is no longer needed by `--skip`/`--continue`.
    SquashChainState::remove_prev(gd)?;

    let result_tree = merge_res
        .tree
        .ok_or_else(|| Error::Other("merge_trees returned clean status without tree".to_string()))?;

    // Check for empty / redundant commit.
    let became_empty = !at_new_root && result_tree == head_tree;
    if became_empty && !orig_was_empty && !opts.keep_empty {
        // Non-empty commit became redundant on top of HEAD -> drop silently with message
        // (matching Git 2.39.5 `dropping <oid> <subject> -- patch contents already upstream`).
        messages.push(format!(
            "dropping {} {} -- patch contents already upstream",
            commit_oid.to_hex(),
            orig_commit.subject()
        ));
        return Ok(StepOutcome { stopped: false });
    }

    // Apply resulting tree to working tree and index. A custom strategy already owns both
    // (the hook ran `git-merge-<name>` from the worktree top), so only adopt its index.
    if !external {
        apply_merge_to_worktree(repo, odb, &mut merge_res)?;
    }
    *index = merge_res.index;

    // Prepare commit message (handling `reword` and `--signoff`).
    let mut final_msg = orig_commit.message().to_string();
    let mut stop_for_reword = false;

    if item.command == TodoCommand::Reword {
        if let Some(ref mut editor) = callbacks.message_editor {
            let edited = editor(&final_msg)?;
            let comment_char = resolve_comment_char(repo);
            let cleaned = strip_merge_msg_comments(&edited, comment_char);
            if cleaned.trim().is_empty() {
                return Err(Error::Refused(
                    "Aborting commit due to empty commit message.".to_string(),
                ));
            }
            final_msg = cleaned;
        } else {
            stop_for_reword = true;
        }
    }

    final_msg = maybe_apply_signoff(&final_msg, opts.signoff, repo)?;

    // Build and write the replayed commit.
    let parents: Vec<ObjectId> = if at_new_root {
        Vec::new()
    } else {
        head_oid.into_iter().collect()
    };

    // Git 2.39.5 reuses the original commit object when a plain `pick`/`edit` lands back on
    // its original parent with an identical tree, message, and author (see `do_pick_commit()`
    // in `sequencer.c`). This keeps `rebase --keep-base HEAD G` byte-identical to `G` instead
    // of rewriting the same commits with a new committer timestamp. `--force-rebase` disables
    // the shortcut so every commit is re-created.
    let can_reuse_original = !at_new_root
        && !opts.force
        && item.command != TodoCommand::Reword
        && parents.len() == 1
        && orig_commit.parents().len() == 1
        && head_oid == Some(orig_commit.parents()[0])
        && result_tree == *orig_commit.tree()
        && final_msg == orig_commit.message();

    let new_oid = if can_reuse_original {
        commit_oid
    } else {
        let committer = resolve_committer(repo)?;
        let new_commit = Commit::new(
            result_tree,
            parents,
            orig_commit.author().clone(),
            committer,
            orig_commit.extra_headers().to_vec(),
            final_msg.clone(),
        );
        odb.write(ObjectKind::Commit, &new_commit.serialize())?
    };
    clear_at_new_root(gd)?;

    let reflog_verb = match item.command {
        TodoCommand::Reword => "reword",
        TodoCommand::Edit => "edit",
        _ => "pick",
    };
    update_detached_head(
        refs,
        &new_oid,
        &format!("rebase ({}): {}", reflog_verb, first_line(&final_msg)),
    )?;
    RebaseMergeState::append_rewritten(gd, &commit_oid, &new_oid)?;

    // If next actionable item is a squash/fixup, start a new squash chain seeded with this commit's message.
    if next_actionable_is_squash_or_fixup(gd)? {
        let sq = SquashChainState::start_with_message(&final_msg);
        sq.write(gd)?;
        RebaseMergeState::write_message_squash(gd, &final_msg)?;
    }

    if stop_for_reword {
        write_merge_msg(gd, &final_msg)?;
        RebaseMergeState::write_message(gd, &final_msg)?;
        RebaseMergeState::write_stopped_sha(gd, &commit_oid)?;
        RebaseMergeState::write_author_script(
            gd,
            &AuthorScript::from_signature(orig_commit.author()),
        )?;
        write_stop_reason(
            gd,
            &RebaseStopReason::Reword {
                commit: Some(commit_oid),
            },
        )?;
        messages.push(format!(
            "Stopped at {}... {}",
            short_oid(&commit_oid),
            orig_commit.subject()
        ));
        return Ok(StepOutcome { stopped: true });
    }

    if item.command == TodoCommand::Edit {
        RebaseMergeState::write_stopped_sha(gd, &commit_oid)?;
        RebaseMergeState::write_message(gd, &final_msg)?;
        RebaseMergeState::write_author_script(
            gd,
            &AuthorScript::from_signature(orig_commit.author()),
        )?;
        write_stop_reason(gd, &RebaseStopReason::Edit { commit: commit_oid })?;
        messages.push(format!(
            "Stopped at {}... {}",
            short_oid(&commit_oid),
            orig_commit.subject()
        ));
        messages.push(
            "You can amend the commit now, with\n\n  git commit --amend\n\nOnce you are satisfied with your changes, run\n\n  git rebase --continue"
                .to_string(),
        );
        return Ok(StepOutcome { stopped: true });
    }

    Ok(StepOutcome { stopped: false })
}

/// Executes `squash`, `fixup`, `fixup -c`, or `fixup -C`.
#[allow(clippy::too_many_arguments)]
fn execute_squash_like_step(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    item: &TodoItem,
    commit_oid: ObjectId,
    opts: &PersistedRebaseOpts,
    callbacks: &mut RebaseCallbacks<'_>,
    messages: &mut Vec<String>,
) -> Result<StepOutcome> {
    let gd = repo.git_dir();
    let verb = match item.command {
        TodoCommand::Squash => "squash",
        _ => "fixup",
    };
    let no_prev_err = || Error::Refused(format!("cannot '{}' without a previous commit", verb));

    if is_at_new_root(gd) {
        unpop_last_todo_item(gd, item)?;
        return Err(no_prev_err());
    }
    let Some(head_oid) = refs.read_head()?.id() else {
        unpop_last_todo_item(gd, item)?;
        return Err(no_prev_err());
    };

    // Refuse if HEAD is still sitting on `onto` (no commit has been created in this rebase),
    // preventing first-command `squash` / `fixup` from silently amending an upstream commit.
    let onto_oid = RebaseMergeState::read_onto(gd)?;
    if onto_oid == Some(head_oid) {
        unpop_last_todo_item(gd, item)?;
        return Err(no_prev_err());
    }

    let head_commit = load_commit(odb, &head_oid)?;
    let orig_commit = load_commit(odb, &commit_oid)?;

    // Initialize squash chain state if not already started (e.g. edited todo starting after a pick).
    let mut sq_state = match SquashChainState::read(gd)? {
        Some(s) => s,
        None => {
            let base = maybe_apply_signoff(head_commit.message(), opts.signoff, repo)?;
            SquashChainState::start_with_message(&base)
        }
    };

    // Record this step's message before merging so a conflict stop already has the full
    // squash draft (`fixup -C` replaces the message, and `--signoff` is applied to the
    // replacement message exactly like Git 2.39.5).
    let prepared_msg = if item.command == TodoCommand::FixupC && !sq_state.had_squash {
        maybe_apply_signoff(orig_commit.message(), opts.signoff, repo)?
    } else {
        orig_commit.message().to_string()
    };
    // Persist the pre-step chain so a conflict stop can be recovered by `--skip` (or a
    // continue that drops the step) without retaining the skipped commit's message.
    sq_state.write_prev(gd)?;
    sq_state.absorb_step(item, &prepared_msg);
    sq_state.write(gd)?;

    // 3-way merge of `orig_commit` onto `head_commit`.
    let parent_tree = match orig_commit.parents().first() {
        Some(p) => Some(*load_commit(odb, p)?.tree()),
        None => None,
    };
    let mut merge_opts = MergeOptions::default();
    apply_persisted_merge_options(opts, &mut merge_opts);
    merge_opts.ours_label = "HEAD".to_string();
    merge_opts.theirs_label = format!("{} ({})", short_oid(&commit_oid), orig_commit.subject());
    merge_opts.ignore_whitespace |= opts.ignore_whitespace;

    let StepMerge {
        result: mut merge_res,
        external,
    } = run_rebase_merge(
        callbacks,
        opts,
        orig_commit.parents().first().copied().into_iter().collect(),
        vec![(commit_oid, merge_opts.theirs_label.clone())],
        || {
            merge_trees(
                odb,
                parent_tree.as_ref(),
                head_commit.tree(),
                orig_commit.tree(),
                &merge_opts,
            )
        },
    )?;

    if merge_res.status == MergeStatus::Conflicts {
        if !external {
            apply_merge_to_worktree(repo, odb, &mut merge_res)?;
        }
        *index = merge_res.index.clone();
        let conflict_paths = collect_conflict_paths(&merge_res);
        // Git commits each cleanly-applied squash/fixup step with the accumulated
        // combination draft and writes the same draft (now including the conflicted step)
        // to `.git/MERGE_MSG` / `.git/rebase-merge/message` (`t3418.9`).
        let squash_draft = sq_state.render_editor_draft();
        let merge_msg = format_conflict_merge_msg(&squash_draft, &conflict_paths);
        write_merge_msg(gd, &merge_msg)?;
        if let Some(auto_tree) = merge_res.tree {
            write_auto_merge(gd, &auto_tree)?;
        }
        write_pseudoref(gd, "REBASE_HEAD", &commit_oid)?;
        write_conflict_head(gd, Some(head_oid))?;
        RebaseMergeState::write_stopped_sha(gd, &commit_oid)?;
        RebaseMergeState::write_message(gd, &squash_draft)?;
        RebaseMergeState::write_author_script(
            gd,
            &AuthorScript::from_signature(head_commit.author()),
        )?;
        write_stop_reason(
            gd,
            &RebaseStopReason::Conflict {
                commit: Some(commit_oid),
                paths: conflict_paths,
            },
        )?;
        messages.extend(merge_res.messages);
        messages.push(format!(
            "error: could not apply {}... {}",
            short_oid(&commit_oid),
            orig_commit.subject()
        ));
        return Ok(StepOutcome { stopped: true });
    }

    let result_tree = merge_res
        .tree
        .ok_or_else(|| Error::Other("merge_trees returned clean status without tree".to_string()))?;

    if !external {
        apply_merge_to_worktree(repo, odb, &mut merge_res)?;
    }
    *index = merge_res.index;

    // The step merged cleanly; its pre-step snapshot is no longer needed by `--skip`.
    SquashChainState::remove_prev(gd)?;

    let next_is_squash = next_actionable_is_squash_or_fixup(gd)?;

    // Determine the commit message:
    // - If another squash/fixup immediately follows, commit with an interim message and keep
    //   accumulating until the end of the chain (matching Git 2.39.5).
    // - Otherwise finalize the squash chain message (calling `message_editor` if `needs_editor`
    //   is set, i.e., `squash` or `fixup -c`).
    let mut stop_for_reword = false;
    let mut final_msg = if next_is_squash {
        // Another squash/fixup follows: Git commits the interim HEAD with the combination
        // draft (headers/commented fixup subjects intact) and only cleans it when the chain
        // ends or the next step conflicts (`t3418.9`).
        sq_state.render_editor_draft()
    } else if sq_state.needs_editor {
        let mut draft = sq_state.render_editor_draft();
        if !sq_state.had_squash {
            // Without an earlier `squash`, Git edits the message through the normal commit
            // template, which leaves a blank line before its trailing comment block. Keeping
            // that blank preserves the exact paragraph separation on strip (`t3437.3`, `.5`, `.9`).
            draft.push('\n');
        }
        RebaseMergeState::write_message_squash(gd, &draft)?;
        if let Some(ref mut editor) = callbacks.message_editor {
            let edited = editor(&draft)?;
            let comment_char = resolve_comment_char(repo);
            let cleaned = strip_merge_msg_comments(&edited, comment_char);
            if cleaned.trim().is_empty() {
                return Err(Error::Refused(
                    "Aborting commit due to empty commit message.".to_string(),
                ));
            }
            cleaned
        } else {
            // Without an editor callback:
            // - If any step in this chain was `fixup -c` (explicitly asks to reword), stop
            //   for reword when finalizing the chain (even if followed by plain `fixup`).
            // - For `squash` without `fixup -c`, auto-strip comments to produce combined
            //   message cleanly (matching `GIT_EDITOR=true` / non-interactive callers).
            if sq_state.has_fixup_c_reword {
                stop_for_reword = true;
            }
            sq_state.render_clean_message()
        }
    } else {
        sq_state.render_clean_message()
    };

    if !next_is_squash {
        final_msg = maybe_apply_signoff(&final_msg, opts.signoff, repo)?;
    }

    // Amend HEAD: preserve HEAD's parents and author (matching Git 2.39.5 verified in Probe 7!).
    let committer = resolve_committer(repo)?;
    let new_commit = Commit::new(
        result_tree,
        head_commit.parents().to_vec(),
        head_commit.author().clone(),
        committer,
        head_commit.extra_headers().to_vec(),
        final_msg.clone(),
    );
    let new_oid = odb.write(ObjectKind::Commit, &new_commit.serialize())?;

    let verb = match item.command {
        TodoCommand::Squash => "squash",
        _ => "fixup",
    };
    update_detached_head(
        refs,
        &new_oid,
        &format!("rebase ({}): {}", verb, first_line(&final_msg)),
    )?;
    RebaseMergeState::append_rewritten(gd, &commit_oid, &new_oid)?;

    if !next_is_squash {
        SquashChainState::remove(gd)?;
        if !stop_for_reword {
            RebaseMergeState::remove_message_squash(gd)?;
        }
    }

    if stop_for_reword {
        write_merge_msg(gd, &final_msg)?;
        RebaseMergeState::write_message(gd, &final_msg)?;
        RebaseMergeState::write_stopped_sha(gd, &commit_oid)?;
        RebaseMergeState::write_author_script(
            gd,
            &AuthorScript::from_signature(head_commit.author()),
        )?;
        write_stop_reason(
            gd,
            &RebaseStopReason::Reword {
                commit: Some(commit_oid),
            },
        )?;
        messages.push(format!(
            "Stopped at {}... {}",
            short_oid(&commit_oid),
            orig_commit.subject()
        ));
        return Ok(StepOutcome { stopped: true });
    }

    Ok(StepOutcome { stopped: false })
}

/// Executes `merge [-c|-C <commit>] <heads> [# <oneline>]`.
#[allow(clippy::too_many_arguments)]
fn execute_merge_step(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    item: &TodoItem,
    opts: &PersistedRebaseOpts,
    callbacks: &mut RebaseCallbacks<'_>,
    messages: &mut Vec<String>,
) -> Result<StepOutcome> {
    let gd = repo.git_dir();
    let head_oid = refs
        .read_head()?
        .id()
        .ok_or_else(|| Error::Refused("cannot merge onto unborn HEAD".to_string()))?;

    let (head_specs, oneline) = item
        .merge_heads_and_oneline_with_comment_char(resolve_comment_char(repo))
        .ok_or_else(|| Error::Refused(format!("malformed merge instruction: {}", item.raw)))?;

    let mut parent_oids = Vec::with_capacity(head_specs.len() + 1);
    parent_oids.push(head_oid);
    for spec in &head_specs {
        let oid = resolve_label_or_commit(odb, refs, spec)?;
        parent_oids.push(oid);
    }

    // Load original merge commit if `-C <commit>` or `-c <commit>` was specified.
    let orig_merge_oid = if item.commit.is_some() || item.flag().is_some() {
        Some(resolve_item_commit(odb, refs, item)?)
    } else {
        None
    };
    let orig_merge_commit = match orig_merge_oid {
        Some(oid) => Some(load_commit(odb, &oid)?),
        None => None,
    };

    // Perform 2-way (or sequential octopus) merge of `head_oid` with each merged parent.
    let mut cur_tree = *load_commit(odb, &head_oid)?.tree();
    let mut final_merge_res: Option<MergeResult> = None;
    let mut final_merge_external = false;

    for (idx, &theirs_oid) in parent_oids.iter().skip(1).enumerate() {
        let mut merge_opts = MergeOptions::default();
        apply_persisted_merge_options(opts, &mut merge_opts);
        merge_opts.allow_unrelated = true;
        merge_opts.ours_label = "HEAD".to_string();
        merge_opts.theirs_label = head_specs[idx].to_string();
        merge_opts.ignore_whitespace |= opts.ignore_whitespace;

        let base_oid = merge_base(odb, &head_oid, &theirs_oid)?;
        let StepMerge {
            result: merge_res,
            external,
        } = run_rebase_merge(
            callbacks,
            opts,
            base_oid.into_iter().collect(),
            vec![(theirs_oid, head_specs[idx].to_string())],
            || {
                if idx == 0 {
                    merge_commits(odb, &head_oid, &theirs_oid, &merge_opts)
                } else {
                    let base_tree = match base_oid {
                        Some(b) => Some(*load_commit(odb, &b)?.tree()),
                        None => None,
                    };
                    let theirs_tree = *load_commit(odb, &theirs_oid)?.tree();
                    merge_trees(
                        odb,
                        base_tree.as_ref(),
                        &cur_tree,
                        &theirs_tree,
                        &merge_opts,
                    )
                }
            },
        )?;

        if merge_res.status == MergeStatus::Conflicts {
            let mut mres = merge_res;
            // External strategies own the worktree/index; never overwrite their conflict state.
            if !external {
                apply_merge_to_worktree(repo, odb, &mut mres)?;
            }
            *index = mres.index.clone();

            let msg_text = build_merge_commit_message(
                orig_merge_commit.as_ref(),
                oneline,
                &head_specs,
            );
            let conflict_paths = collect_conflict_paths(&mres);
            let merge_msg = format_conflict_merge_msg(&msg_text, &conflict_paths);
            write_merge_msg(gd, &merge_msg)?;
            if let Some(auto_tree) = mres.tree {
                write_auto_merge(gd, &auto_tree)?;
            }
            // Write MERGE_HEAD with all secondary parents so `--continue` creates a real merge commit.
            let mut mh_buf = String::new();
            for p in parent_oids.iter().skip(1) {
                mh_buf.push_str(&p.to_hex());
                mh_buf.push('\n');
            }
            write_file_atomic(&gd.join("MERGE_HEAD"), mh_buf.as_bytes())?;
            if let Some(oid) = orig_merge_oid {
                write_pseudoref(gd, "REBASE_HEAD", &oid)?;
                RebaseMergeState::write_stopped_sha(gd, &oid)?;
            }
            write_conflict_head(gd, Some(head_oid))?;
            RebaseMergeState::write_message(gd, &msg_text)?;
            let author = orig_merge_commit
                .as_ref()
                .map(|c| c.author().clone())
                .unwrap_or(resolve_committer(repo)?);
            RebaseMergeState::write_author_script(gd, &AuthorScript::from_signature(&author))?;
            write_stop_reason(
                gd,
                &RebaseStopReason::Conflict {
                    commit: orig_merge_oid,
                    paths: conflict_paths,
                },
            )?;
            messages.extend(mres.messages);
            messages.push(format!(
                "error: could not merge {}",
                head_specs.join(" ")
            ));
            return Ok(StepOutcome { stopped: true });
        }

        cur_tree = match merge_res.status {
            MergeStatus::UpToDate => cur_tree,
            MergeStatus::FastForward | MergeStatus::Clean => merge_res.tree.unwrap_or(cur_tree),
            MergeStatus::Unrelated | MergeStatus::Conflicts => unreachable!(),
        };
        final_merge_res = Some(merge_res);
        final_merge_external = external;
    }

    if let Some(mut mres) = final_merge_res {
        if mres.tree.is_some() {
            // External strategies already staged their result; adopt it without replaying.
            if !final_merge_external {
                apply_merge_to_worktree(repo, odb, &mut mres)?;
            }
            *index = mres.index;
        }
    }

    // Build merge commit message (invoking editor on `merge -c`).
    let mut msg = build_merge_commit_message(orig_merge_commit.as_ref(), oneline, &head_specs);
    let mut stop_for_reword = false;
    if item.is_reword_flag() {
        if let Some(ref mut editor) = callbacks.message_editor {
            let edited = editor(&msg)?;
            let cleaned = strip_merge_msg_comments(&edited, resolve_comment_char(repo));
            if cleaned.trim().is_empty() {
                return Err(Error::Refused(
                    "Aborting commit due to empty commit message.".to_string(),
                ));
            }
            msg = cleaned;
        } else {
            stop_for_reword = true;
        }
    }
    msg = maybe_apply_signoff(&msg, opts.signoff, repo)?;

    let author = orig_merge_commit
        .as_ref()
        .map(|c| c.author().clone())
        .unwrap_or(resolve_committer(repo)?);
    let committer = resolve_committer(repo)?;
    let new_commit = Commit::new(
        cur_tree,
        parent_oids,
        author.clone(),
        committer,
        orig_merge_commit
            .as_ref()
            .map(|c| c.extra_headers().to_vec())
            .unwrap_or_default(),
        msg.clone(),
    );
    let new_oid = odb.write(ObjectKind::Commit, &new_commit.serialize())?;

    update_detached_head(
        refs,
        &new_oid,
        &format!("rebase (merge): {}", first_line(&msg)),
    )?;
    if let Some(oid) = orig_merge_oid {
        RebaseMergeState::append_rewritten(gd, &oid, &new_oid)?;
    }

    if stop_for_reword {
        write_merge_msg(gd, &msg)?;
        RebaseMergeState::write_message(gd, &msg)?;
        if let Some(oid) = orig_merge_oid {
            RebaseMergeState::write_stopped_sha(gd, &oid)?;
        }
        RebaseMergeState::write_author_script(gd, &AuthorScript::from_signature(&author))?;
        write_stop_reason(
            gd,
            &RebaseStopReason::Reword {
                commit: orig_merge_oid,
            },
        )?;
        return Ok(StepOutcome { stopped: true });
    }

    Ok(StepOutcome { stopped: false })
}

fn build_merge_commit_message(
    orig_merge: Option<&Commit>,
    oneline: Option<&str>,
    head_specs: &[&str],
) -> String {
    if let Some(c) = orig_merge {
        return c.message().to_string();
    }
    if let Some(line) = oneline {
        let mut s = line.to_string();
        if !s.ends_with('\n') {
            s.push('\n');
        }
        return s;
    }
    format!("Merge {}\n", head_specs.join(", "))
}

// ===========================================================================
// Rebase Completion & Atomic `--update-refs` Application
// ===========================================================================

/// Finalizes a rebase once `git-rebase-todo` is empty:
/// 1. Updates the original branch ref (when not detached) and re-attaches `HEAD` with
///    Git 2.39.5 reflog entries (`rebase (finish): ...`).
/// 2. Atomically applies all recorded `--update-refs` entries (verifying each ref's
///    pre-rebase `old_oid` via compare-and-swap before updating).
/// 3. Cleans up temporary `refs/rewritten/*` labels, `.git/rebase-merge/`, and transient
///    pseudorefs while preserving `ORIG_HEAD`.
fn finish_rebase(
    repo: &RepoPaths,
    _odb: &Odb,
    refs: &RefStore,
    mut messages: Vec<String>,
) -> Result<RebaseResult> {
    let gd = repo.git_dir();
    let head_name = RebaseMergeState::read_head_name(gd)?
        .unwrap_or_else(|| DETACHED_HEAD_NAME.to_string());
    let onto = RebaseMergeState::read_onto(gd)?;
    let update_refs = RebaseMergeState::read_update_refs(gd)?;
    let final_head = refs
        .read_head()?
        .id()
        .ok_or_else(|| Error::Refused("cannot finish rebase: unborn HEAD".to_string()))?;

    // 1. Re-attach original branch and update it to `final_head`.
    let head_ref = RefName::from_raw("HEAD");
    if head_name.starts_with("refs/") {
        let branch_ref = RefName::new(&head_name)?;
        let onto_hex = onto
            .map(|o| o.to_hex())
            .unwrap_or_else(|| final_head.to_hex());
        refs.update_no_deref(
            &branch_ref,
            &final_head,
            None,
            Some(&format!("rebase (finish): {} onto {}", head_name, onto_hex)),
        )?;
        refs.set_symbolic(
            &head_ref,
            &head_name,
            Some(&format!("rebase (finish): returning to {}", head_name)),
        )?;
        messages.push(format!(
            "Successfully rebased and updated {}.",
            head_name
        ));
    } else {
        messages.push("Successfully rebased and updated detached HEAD.".to_string());
    }

    // 2. Apply recorded `--update-refs` entries (validate all first for atomic behavior).
    let mut to_update: Vec<&UpdateRefEntry> = Vec::new();
    for entry in &update_refs {
        if entry.new_oid.is_null() {
            continue;
        }
        if entry.ref_name == head_name {
            continue;
        }
        // Check if ref still matches expected `old_oid` (if `old_oid` is non-null).
        if !entry.old_oid.is_null() {
            let cur = refs.resolve(&entry.ref_name)?;
            if cur != Some(entry.old_oid) {
                messages.push(format!(
                    "warning: skipped updating '{}' because it moved during rebase",
                    entry.ref_name
                ));
                continue;
            }
        }
        to_update.push(entry);
    }

    if !to_update.is_empty() {
        let mut updated_names = Vec::new();
        for entry in to_update {
            let rname = RefName::new(&entry.ref_name)?;
            let expected = (!entry.old_oid.is_null()).then_some(&entry.old_oid);
            refs.update_no_deref(
                &rname,
                &entry.new_oid,
                expected,
                Some("rewritten during rebase"),
            )?;
            updated_names.push(entry.ref_name.clone());
        }
        if !updated_names.is_empty() {
            let mut msg = String::from("Updated the following refs with --update-refs:");
            for name in updated_names {
                msg.push_str("\n\t");
                msg.push_str(&name);
            }
            messages.push(msg);
        }
    }

    // 3. Clean up `refs/rewritten/*` labels, `.git/rebase-merge/`, and transient pseudorefs
    //    (preserving `ORIG_HEAD` per Git 2.39.5).
    cleanup_rewritten_labels(refs)?;
    RebaseMergeState::cleanup(gd)?;
    clear_operation_pseudorefs(gd)?;
    remove_pseudoref(gd, "REBASE_HEAD")?;
    crate::merge::clear_merge_state(repo)?;

    Ok(RebaseResult {
        head: Some(final_head),
        stopped: false,
        messages,
    })
}

/// Fast-forwards `HEAD` (and attached branch) from `orig_head` to `onto_oid`, recording
/// `ORIG_HEAD` and reflog entries.
fn perform_fast_forward(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    head_name: &str,
    orig_head: ObjectId,
    onto_oid: ObjectId,
) -> Result<RebaseResult> {
    // Refuse before writing `ORIG_HEAD` or modifying `HEAD`/worktree if fast-forwarding
    // onto `onto_oid` would clobber any non-ignored untracked file.
    validate_no_untracked_collisions(repo, odb, index, &onto_oid)?;

    write_orig_head(repo.git_dir(), &orig_head)?;

    // Reset worktree/index to `onto_oid` and move HEAD/branch.
    reset(
        repo,
        odb,
        refs,
        index,
        &ResetOptions {
            kind: ResetKind::Hard,
            target: Some(onto_oid),
            pathspec: None,
            record_orig_head: false,
        },
    )?;

    // Write Git 2.39.5 fast-forward reflog message on the branch / HEAD.
    let label = short_head_display(head_name);
    let head_ref = RefName::from_raw("HEAD");
    if head_name.starts_with("refs/") {
        let branch_ref = RefName::new(head_name)?;
        refs.update_no_deref(
            &branch_ref,
            &onto_oid,
            None,
            Some(&format!("rebase (finish): {} onto {}", head_name, onto_oid.to_hex())),
        )?;
        refs.set_symbolic(
            &head_ref,
            head_name,
            Some(&format!("rebase (finish): returning to {}", head_name)),
        )?;
    }

    Ok(RebaseResult {
        head: Some(onto_oid),
        stopped: false,
        messages: vec![format!("Fast-forwarded {} to {}.", label, onto_oid.to_hex())],
    })
}

// ===========================================================================
// Squash / Fixup Chain Message State Machine
// ===========================================================================

/// Tracks accumulated messages across a contiguous `pick` + `squash`/`fixup`/`fixup -c`/`fixup -C`
/// chain, matching Git 2.39.5 `sequencer.c` semantics (verified against `/usr/bin/git 2.39.5`).
#[derive(Clone, Debug, Default)]
struct SquashChainState {
    /// Ordered message segments `(commented_out, text)`.
    segments: Vec<(bool, String)>,
    /// True once a `squash` or `fixup -c` has appeared in this chain (requires editor on finish).
    needs_editor: bool,
    /// True once a `squash` has appeared in this chain (affects whether a subsequent `fixup -C`
    /// replaces or appends uncommented).
    had_squash: bool,
    /// True once a `fixup -c` has appeared in this chain (requires pausing with
    /// [`RebaseStopReason::Reword`] on chain completion when no `message_editor` is provided).
    has_fixup_c_reword: bool,
}

impl SquashChainState {
    fn start_with_message(msg: &str) -> Self {
        SquashChainState {
            segments: vec![(false, normalize_msg_body(msg))],
            needs_editor: false,
            had_squash: false,
            has_fixup_c_reword: false,
        }
    }

    fn absorb_step(&mut self, item: &TodoItem, prepared_msg: &str) {
        let raw_msg = prepared_msg;
        match item.command {
            TodoCommand::Squash => {
                self.segments.push((false, normalize_msg_body(raw_msg)));
                self.needs_editor = true;
                self.had_squash = true;
            }
            TodoCommand::Fixup => {
                self.segments.push((true, normalize_msg_body(raw_msg)));
            }
            TodoCommand::FixupC => {
                if !self.had_squash {
                    // Comment out all previously uncommented segments so this message replaces them.
                    for seg in &mut self.segments {
                        seg.0 = true;
                    }
                }
                // The `amend! <subject>` line is retained in the editor draft but commented out
                // (Git 2.39.5); [`Self::render_editor_draft`] / [`Self::render_clean_message`]
                // handle that per segment.
                self.segments.push((false, normalize_msg_body(raw_msg)));
                if item.is_reword_flag() {
                    self.needs_editor = true;
                    self.has_fixup_c_reword = true;
                }
            }
            _ => {}
        }
    }

    /// Renders the editor draft (with Git 2.39.5 `# This is a combination of N commits.` headers).
    fn render_editor_draft(&self) -> String {
        let count = self.segments.len();
        let mut out = format!("# This is a combination of {} commits.\n", count);
        for (idx, (commented, text)) in self.segments.iter().enumerate() {
            if idx == 0 {
                if *commented {
                    out.push_str("# The 1st commit message will be skipped:\n\n");
                } else {
                    out.push_str("# This is the 1st commit message:\n\n");
                }
            } else if *commented {
                out.push_str(&format!(
                    "# The commit message #{} will be skipped:\n\n",
                    idx + 1
                ));
            } else {
                out.push_str(&format!("# This is the commit message #{}:\n\n", idx + 1));
            }
            if *commented {
                for line in text.lines() {
                    if line.is_empty() {
                        out.push('#');
                    } else {
                        out.push_str("# ");
                        out.push_str(line);
                    }
                    out.push('\n');
                }
            } else {
                for (line_idx, line) in text.lines().enumerate() {
                    if line_idx == 0 && is_autosquash_subject_line(line) {
                        out.push_str("# ");
                    }
                    out.push_str(line);
                    out.push('\n');
                }
            }
            if idx + 1 != count {
                out.push('\n');
            }
        }
        out
    }

    /// Renders the final uncommented commit message (equivalent to stripping comments from
    /// [`render_editor_draft`]).
    fn render_clean_message(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        for (commented, text) in &self.segments {
            if *commented {
                continue;
            }
            let cleaned = clean_squash_segment_text(text);
            if !cleaned.is_empty() {
                parts.push(cleaned);
            }
        }
        if parts.is_empty() {
            String::new()
        } else {
            let mut out = parts.join("\n\n");
            out.push('\n');
            out
        }
    }

    fn write(&self, git_dir: &Path) -> Result<()> {
        self.write_to_path(&Self::state_path(git_dir))
    }

    fn state_path(git_dir: &Path) -> std::path::PathBuf {
        RebaseMergeState::dir(git_dir).join(RGIT_SQUASH_STATE_FILE)
    }

    fn prev_path(git_dir: &Path) -> std::path::PathBuf {
        RebaseMergeState::dir(git_dir).join(RGIT_SQUASH_PREV_FILE)
    }

    /// Persists this state as the snapshot of the chain *before* the current step is absorbed.
    fn write_prev(&self, git_dir: &Path) -> Result<()> {
        self.write_to_path(&Self::prev_path(git_dir))
    }

    /// Restores the pre-step snapshot (if any) and consumes it. Called by `--skip` and by
    /// continue paths that drop the stopped step without committing it.
    fn restore_prev(git_dir: &Path) -> Result<()> {
        let path = Self::prev_path(git_dir);
        if let Some(prev) = Self::read_from_path(&path)? {
            prev.write(git_dir)?;
        }
        remove_file_if_exists(&path)?;
        Ok(())
    }

    fn remove_prev(git_dir: &Path) -> Result<()> {
        remove_file_if_exists(&Self::prev_path(git_dir))?;
        Ok(())
    }

    fn write_to_path(&self, path: &Path) -> Result<()> {
        let mut out = format!(
            "{} {} {}\n",
            if self.needs_editor { 1 } else { 0 },
            if self.had_squash { 1 } else { 0 },
            if self.has_fixup_c_reword { 1 } else { 0 }
        );
        for (commented, text) in &self.segments {
            let bytes = text.as_bytes();
            out.push_str(&format!(
                "{} {}\n",
                if *commented { 1 } else { 0 },
                bytes.len()
            ));
            out.push_str(text);
            out.push('\n');
        }
        write_file_atomic(&path, out.as_bytes())
    }

    fn read(git_dir: &Path) -> Result<Option<Self>> {
        Self::read_from_path(&Self::state_path(git_dir))
    }

    fn read_from_path(path: &Path) -> Result<Option<Self>> {
        let Some(text) = read_optional_string(path)? else {
            return Ok(None);
        };
        let bytes = text.as_bytes();
        let Some(nl) = bytes.iter().position(|&b| b == b'\n') else {
            return Ok(None);
        };
        let header = std::str::from_utf8(&bytes[..nl]).unwrap_or("");
        let mut hparts = header.split_whitespace();
        let needs_editor = hparts.next() == Some("1");
        let had_squash = hparts.next() == Some("1");
        let has_fixup_c_reword = hparts.next() == Some("1");

        let mut pos = nl + 1;
        let mut segments = Vec::new();
        while pos < bytes.len() {
            let Some(rel_nl) = bytes[pos..].iter().position(|&b| b == b'\n') else {
                break;
            };
            let line = std::str::from_utf8(&bytes[pos..pos + rel_nl]).unwrap_or("");
            pos += rel_nl + 1;
            let mut parts = line.split_whitespace();
            let commented = parts.next() == Some("1");
            let len: usize = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            if pos + len > bytes.len() {
                break;
            }
            let seg_text = String::from_utf8_lossy(&bytes[pos..pos + len]).into_owned();
            pos += len;
            if pos < bytes.len() && bytes[pos] == b'\n' {
                pos += 1;
            }
            segments.push((commented, seg_text));
        }

        Ok(Some(SquashChainState {
            segments,
            needs_editor,
            had_squash,
            has_fixup_c_reword,
        }))
    }

    fn remove(git_dir: &Path) -> Result<()> {
        remove_file_if_exists(&Self::state_path(git_dir))?;
        Ok(())
    }
}

/// True for a commit subject line Git marks as an autosquash directive
/// (`fixup!`, `squash!`, `amend!`).
fn is_autosquash_subject_line(line: &str) -> bool {
    line.starts_with("fixup! ") || line.starts_with("squash! ") || line.starts_with("amend! ")
}

/// Strips comment-marked autosquash subject lines and surrounding blank lines from one
/// squash-chain segment when producing the final (non-editor) message.
fn clean_squash_segment_text(text: &str) -> String {
    let mut lines: Vec<&str> = text.lines().collect();
    if lines
        .first()
        .is_some_and(|line| is_autosquash_subject_line(line))
    {
        lines.remove(0);
    }
    while lines.first().is_some_and(|line| line.trim().is_empty()) {
        lines.remove(0);
    }
    while lines.last().is_some_and(|line| line.trim().is_empty()) {
        lines.pop();
    }
    lines.join("\n")
}

fn normalize_msg_body(msg: &str) -> String {
    let trimmed = msg.trim_end_matches(['\r', '\n']);
    if trimmed.is_empty() {
        String::new()
    } else {
        format!("{}\n", trimmed)
    }
}

/// Finalizes a squash/fixup chain message, returning `(final_message, stop_for_reword)`.
///
/// `stop_for_reword` is `true` when the chain contains a `fixup -c` step and no
/// `message_editor` callback was provided.
fn finalize_squash_message(
    git_dir: &Path,
    repo: &RepoPaths,
    sq_state: &SquashChainState,
    callbacks: &mut RebaseCallbacks<'_>,
) -> Result<(String, bool)> {
    if sq_state.needs_editor {
        let mut draft = sq_state.render_editor_draft();
        if !sq_state.had_squash {
            draft.push('\n');
        }
        RebaseMergeState::write_message_squash(git_dir, &draft)?;
        if let Some(ref mut editor) = callbacks.message_editor {
            let edited = editor(&draft)?;
            let cleaned = strip_merge_msg_comments(&edited, resolve_comment_char(repo));
            if cleaned.trim().is_empty() {
                return Err(Error::Refused(
                    "Aborting commit due to empty commit message.".to_string(),
                ));
            }
            return Ok((cleaned, false));
        }
        return Ok((sq_state.render_clean_message(), sq_state.has_fixup_c_reword));
    }
    Ok((sq_state.render_clean_message(), false))
}

/// Finalizes any open squash chain once no more squash/fixup items follow.
/// Returns `Ok(true)` if the session must pause with [`RebaseStopReason::Reword`].
fn maybe_finalize_squash_chain(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    _index: &mut Index,
    opts: &PersistedRebaseOpts,
    callbacks: &mut RebaseCallbacks<'_>,
    _messages: &mut Vec<String>,
) -> Result<bool> {
    let gd = repo.git_dir();
    if next_actionable_is_squash_or_fixup(gd)? {
        return Ok(false);
    }
    let Some(sq_state) = SquashChainState::read(gd)? else {
        return Ok(false);
    };
    let Some(head_oid) = refs.read_head()?.id() else {
        SquashChainState::remove(gd)?;
        return Ok(false);
    };
    let head_commit = load_commit(odb, &head_oid)?;
    let (mut msg, stop_for_reword) = finalize_squash_message(gd, repo, &sq_state, callbacks)?;
    msg = maybe_apply_signoff(&msg, opts.signoff, repo)?;
    if msg != head_commit.message() {
        let new_commit = Commit::new(
            *head_commit.tree(),
            head_commit.parents().to_vec(),
            head_commit.author().clone(),
            resolve_committer(repo)?,
            head_commit.extra_headers().to_vec(),
            msg.clone(),
        );
        let new_oid = odb.write(ObjectKind::Commit, &new_commit.serialize())?;
        update_detached_head(
            refs,
            &new_oid,
            &format!("rebase (squash): {}", first_line(&msg)),
        )?;
    }
    SquashChainState::remove(gd)?;
    if stop_for_reword {
        write_merge_msg(gd, &msg)?;
        RebaseMergeState::write_message(gd, &msg)?;
        RebaseMergeState::write_author_script(
            gd,
            &AuthorScript::from_signature(head_commit.author()),
        )?;
        write_stop_reason(gd, &RebaseStopReason::Reword { commit: None })?;
        return Ok(true);
    }
    RebaseMergeState::remove_message_squash(gd)?;
    Ok(false)
}

// ===========================================================================
// Persistence Helpers (Options, Stop Reason, New-Root Marker, Update-Refs)
// ===========================================================================

#[derive(Clone, Debug, Default)]
struct PersistedRebaseOpts {
    signoff: bool,
    keep_empty: bool,
    force: bool,
    whitespace: Option<String>,
    ignore_whitespace: bool,
    strategy: Option<String>,
    strategy_options: Vec<String>,
}

impl PersistedRebaseOpts {
    fn from_options(opts: &RebaseOptions) -> Self {
        PersistedRebaseOpts {
            signoff: opts.signoff,
            keep_empty: opts.keep_empty,
            force: opts.force,
            whitespace: opts.whitespace.clone(),
            ignore_whitespace: opts.ignore_whitespace,
            strategy: opts.strategy.clone(),
            strategy_options: opts.strategy_options.clone(),
        }
    }

    fn write(&self, git_dir: &Path) -> Result<()> {
        let mut out = String::new();
        out.push_str(&format!("signoff={}\n", if self.signoff { 1 } else { 0 }));
        out.push_str(&format!(
            "keep_empty={}\n",
            if self.keep_empty { 1 } else { 0 }
        ));
        out.push_str(&format!("force={}\n", if self.force { 1 } else { 0 }));
        out.push_str(&format!(
            "ignore_whitespace={}\n",
            if self.ignore_whitespace { 1 } else { 0 }
        ));
        if let Some(ref ws) = self.whitespace {
            out.push_str(&format!("whitespace={}\n", ws));
        }
        if let Some(ref strategy) = self.strategy {
            out.push_str(&format!("strategy={}\n", strategy));
        }
        for option in &self.strategy_options {
            out.push_str(&format!("strategy_option={}\n", option));
        }
        write_file_atomic(
            &RebaseMergeState::dir(git_dir).join(RGIT_REBASE_OPTS_FILE),
            out.as_bytes(),
        )
    }

    fn read(git_dir: &Path) -> Result<Self> {
        let path = RebaseMergeState::dir(git_dir).join(RGIT_REBASE_OPTS_FILE);
        let Some(text) = read_optional_string(&path)? else {
            return Ok(Self::default());
        };
        let mut opts = Self::default();
        for line in text.lines() {
            if let Some((k, v)) = line.split_once('=') {
                match k {
                    "signoff" => opts.signoff = v == "1",
                    "keep_empty" => opts.keep_empty = v == "1",
                    "force" => opts.force = v == "1",
                    "ignore_whitespace" => opts.ignore_whitespace = v == "1",
                    "whitespace" if !v.is_empty() => opts.whitespace = Some(v.to_string()),
                    "strategy" if !v.is_empty() => opts.strategy = Some(v.to_string()),
                    "strategy_option" if !v.is_empty() => {
                        opts.strategy_options.push(v.to_string())
                    }
                    _ => {}
                }
            }
        }
        Ok(opts)
    }
}

fn write_stop_reason(git_dir: &Path, reason: &RebaseStopReason) -> Result<()> {
    let text = match reason {
        RebaseStopReason::Break => "break\n".to_string(),
        RebaseStopReason::Edit { commit } => format!("edit {}\n", commit.to_hex()),
        RebaseStopReason::Reword { commit } => match commit {
            Some(c) => format!("reword {}\n", c.to_hex()),
            None => "reword\n".to_string(),
        },
        RebaseStopReason::Exec { command } => format!("exec {}\n", command),
        RebaseStopReason::Conflict { commit, paths } => {
            let mut s = match commit {
                Some(c) => format!("conflict {}\n", c.to_hex()),
                None => "conflict\n".to_string(),
            };
            for p in paths {
                s.push_str(p);
                s.push('\n');
            }
            s
        }
    };
    write_file_atomic(
        &RebaseMergeState::dir(git_dir).join(RGIT_STOP_REASON_FILE),
        text.as_bytes(),
    )
}

fn read_stop_reason(git_dir: &Path) -> Result<Option<RebaseStopReason>> {
    let path = RebaseMergeState::dir(git_dir).join(RGIT_STOP_REASON_FILE);
    let Some(text) = read_optional_string(&path)? else {
        return Ok(None);
    };
    let mut lines = text.lines();
    let Some(first) = lines.next() else {
        return Ok(None);
    };
    if first == "break" {
        return Ok(Some(RebaseStopReason::Break));
    }
    if let Some(rest) = first.strip_prefix("edit ") {
        let oid = ObjectId::from_hex(rest.trim())
            .map_err(|e| Error::Refused(format!("corrupt edit stop reason: {}", e)))?;
        return Ok(Some(RebaseStopReason::Edit { commit: oid }));
    }
    if first == "reword" {
        return Ok(Some(RebaseStopReason::Reword { commit: None }));
    }
    if let Some(rest) = first.strip_prefix("reword ") {
        let oid = ObjectId::from_hex(rest.trim())
            .map_err(|e| Error::Refused(format!("corrupt reword stop reason: {}", e)))?;
        return Ok(Some(RebaseStopReason::Reword { commit: Some(oid) }));
    }
    if let Some(cmd) = first.strip_prefix("exec ") {
        return Ok(Some(RebaseStopReason::Exec {
            command: cmd.to_string(),
        }));
    }
    if first == "conflict" || first.starts_with("conflict ") {
        let commit = first
            .strip_prefix("conflict ")
            .and_then(|hex| ObjectId::from_hex(hex.trim()).ok());
        let paths: Vec<String> = lines
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect();
        return Ok(Some(RebaseStopReason::Conflict { commit, paths }));
    }
    Ok(None)
}

fn remove_stop_reason(git_dir: &Path) -> Result<()> {
    remove_file_if_exists(&RebaseMergeState::dir(git_dir).join(RGIT_STOP_REASON_FILE))?;
    Ok(())
}

fn clear_step_state(git_dir: &Path) -> Result<()> {
    clear_operation_pseudorefs(git_dir)?;
    remove_pseudoref(git_dir, "REBASE_HEAD")?;
    RebaseMergeState::remove_stopped_sha(git_dir)?;
    RebaseMergeState::remove_message(git_dir)?;
    remove_file_if_exists(&RebaseMergeState::dir(git_dir).join("author-script"))?;
    remove_file_if_exists(&RebaseMergeState::dir(git_dir).join(RGIT_CONFLICT_HEAD_FILE))?;
    remove_stop_reason(git_dir)?;
    Ok(())
}

fn write_conflict_head(git_dir: &Path, head_oid: Option<ObjectId>) -> Result<()> {
    let text = match head_oid {
        Some(id) => format!("{}\n", id.to_hex()),
        None => "unborn\n".to_string(),
    };
    write_file_atomic(
        &RebaseMergeState::dir(git_dir).join(RGIT_CONFLICT_HEAD_FILE),
        text.as_bytes(),
    )
}

fn read_conflict_head(git_dir: &Path) -> Result<Option<Option<ObjectId>>> {
    let path = RebaseMergeState::dir(git_dir).join(RGIT_CONFLICT_HEAD_FILE);
    let Some(text) = read_optional_string(&path)? else {
        return Ok(None);
    };
    let trimmed = text.trim();
    if trimmed == "unborn" || trimmed.is_empty() {
        return Ok(Some(None));
    }
    let oid = ObjectId::from_hex(trimmed)
        .map_err(|e| Error::Refused(format!("corrupt conflict-head '{}': {}", trimmed, e)))?;
    Ok(Some(Some(oid)))
}

/// Restores the most recently popped `TodoItem` back to the front of `git-rebase-todo`,
/// removes it from `done`, and decrements `msgnum`. Used when a command (such as first-command
/// `squash`/`fixup`) is refused so the paused session can be repaired with `--edit-todo`.
fn unpop_last_todo_item(git_dir: &Path, item: &TodoItem) -> Result<()> {
    let mut todo = RebaseMergeState::read_todo(git_dir)?;
    todo.insert(0, item.clone());
    RebaseMergeState::write_todo(git_dir, &todo)?;

    let mut done = RebaseMergeState::read_done(git_dir)?;
    if !done.is_empty() {
        done.pop();
        let done_path = RebaseMergeState::dir(git_dir).join("done");
        if done.is_empty() {
            remove_file_if_exists(&done_path)?;
        } else {
            write_file_atomic(&done_path, format_todo(&done).as_bytes())?;
        }
    }

    if let Some(msgnum) = RebaseMergeState::read_msgnum(git_dir)? {
        RebaseMergeState::write_msgnum(git_dir, msgnum.saturating_sub(1))?;
    }
    Ok(())
}

fn set_at_new_root(git_dir: &Path) -> Result<()> {
    write_file_atomic(&RebaseMergeState::dir(git_dir).join(RGIT_NEW_ROOT_FILE), b"1\n")
}

fn clear_at_new_root(git_dir: &Path) -> Result<()> {
    remove_file_if_exists(&RebaseMergeState::dir(git_dir).join(RGIT_NEW_ROOT_FILE))?;
    Ok(())
}

fn is_at_new_root(git_dir: &Path) -> bool {
    RebaseMergeState::dir(git_dir).join(RGIT_NEW_ROOT_FILE).exists()
}

/// Records `new_oid` for `ref_name` inside `.git/rebase-merge/update-refs` without modifying
/// the actual branch ref yet (refs are updated only on completion).
fn record_update_ref_target(
    git_dir: &Path,
    refs: &RefStore,
    ref_name: &str,
    new_oid: ObjectId,
) -> Result<()> {
    let mut entries = RebaseMergeState::read_update_refs(git_dir)?;
    if let Some(existing) = entries.iter_mut().find(|e| e.ref_name == ref_name) {
        existing.new_oid = new_oid;
    } else {
        let old_oid = refs.resolve(ref_name)?.unwrap_or_else(ObjectId::null);
        entries.push(UpdateRefEntry {
            ref_name: ref_name.to_string(),
            old_oid,
            new_oid,
        });
    }
    RebaseMergeState::write_update_refs(git_dir, &entries)
}

// ===========================================================================
// Low-Level Repository, Worktree, Ref, and Commit Helpers
// ===========================================================================

fn require_rebase_in_progress(repo: &RepoPaths) -> Result<()> {
    let gd = repo.git_dir();
    if RebaseMergeState::exists(gd) || RebaseApplyState::exists(gd) {
        Ok(())
    } else {
        Err(Error::Refused("No rebase in progress?".to_string()))
    }
}

/// Refuses starting a rebase when the index has unmerged/staged changes or tracked files have
/// unstaged modifications (matching Git 2.39.5 pre-flight cleanliness checks).
fn validate_clean_worktree(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
) -> Result<()> {
    if index.has_conflicts() {
        return Err(Error::Refused(
            "cannot rebase: you have unmerged paths".to_string(),
        ));
    }
    let cfg = Config::load(repo.git_dir())?;
    let ignore = IgnoreStack::load_repo_defaults(repo, &cfg)?;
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
    let report = status(repo, odb, refs, index, &ignore, &status_opts)?;
    for entry in &report.entries {
        if entry.index_state != StatusState::Unmodified
            && entry.index_state != StatusState::Untracked
            && entry.index_state != StatusState::Ignored
        {
            return Err(Error::Refused(
                "cannot rebase: Your index contains uncommitted changes.".to_string(),
            ));
        }
        if entry.worktree_state != StatusState::Unmodified
            && entry.worktree_state != StatusState::Untracked
            && entry.worktree_state != StatusState::Ignored
        {
            return Err(Error::Refused(
                "cannot rebase: You have unstaged changes.".to_string(),
            ));
        }
    }
    Ok(())
}

/// Checks whether checking out `target_oid`'s tree into the working tree would overwrite any
/// non-ignored untracked file (including direct path collisions and directory/file collisions).
///
/// Mirrors Git 2.39.5 checkout safety before mutating `.git/rebase-merge/`, `HEAD`, or the
/// working tree.
fn validate_no_untracked_collisions(
    repo: &RepoPaths,
    odb: &Odb,
    index: &Index,
    target_oid: &ObjectId,
) -> Result<()> {
    let Some(work_tree) = repo.work_tree() else {
        return Ok(());
    };
    let target_commit = load_commit(odb, target_oid)?;
    let mut target_entries: Vec<(Vec<u8>, FileMode)> = Vec::new();
    collect_tree_leaves(odb, target_commit.tree(), Vec::new(), &mut target_entries)?;

    let tracked: HashSet<&[u8]> = index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| e.path())
        .collect();

    let cfg = Config::load(repo.git_dir())?;
    let mut ignore = IgnoreStack::load_repo_defaults(repo, &cfg)?;
    let root_gitignore = work_tree.join(".gitignore");
    if root_gitignore.is_file() {
        let _ = ignore.add_file(Path::new(""), &root_gitignore);
    }

    let mut colliding: BTreeSet<String> = BTreeSet::new();
    let mut checked_ancestors: HashSet<Vec<u8>> = HashSet::new();

    for (rel_bytes, mode) in &target_entries {
        if tracked.contains(rel_bytes.as_slice()) {
            continue;
        }

        // 1. Check whether any ancestor path prefix is obstructed by an untracked non-directory.
        for (idx, &b) in rel_bytes.iter().enumerate() {
            if b == b'/' {
                let anc = &rel_bytes[..idx];
                if checked_ancestors.insert(anc.to_vec()) && !tracked.contains(anc) {
                    let anc_str = String::from_utf8_lossy(anc);
                    let anc_fs = work_tree.join(anc_str.as_ref());
                    if let Ok(meta) = std::fs::symlink_metadata(&anc_fs) {
                        if !meta.is_dir() && !is_path_ignored_in_worktree(work_tree, &ignore, anc, false) {
                            colliding.insert(anc_str.into_owned());
                        }
                    }
                }
            }
        }

        // 2. Check the exact target path on disk.
        let rel_str = String::from_utf8_lossy(rel_bytes);
        let fs_path = work_tree.join(rel_str.as_ref());
        let Ok(meta) = std::fs::symlink_metadata(&fs_path) else {
            continue;
        };

        if !meta.is_dir() {
            if !is_path_ignored_in_worktree(work_tree, &ignore, rel_bytes, false) {
                colliding.insert(rel_str.into_owned());
            }
        } else if *mode != FileMode::Gitlink {
            // Target wants a file/symlink where a directory currently exists: refuse if that
            // directory contains any non-ignored untracked file.
            let dir_ignore = ignore_stack_for_dir(work_tree, &ignore, rel_bytes);
            if dir_ignore.check_with_parents(rel_bytes, true) != MatchResult::Ignored {
                collect_untracked_files_under_dir(
                    &fs_path,
                    rel_bytes,
                    &tracked,
                    &dir_ignore,
                    &mut colliding,
                );
            }
        }
    }

    if !colliding.is_empty() {
        let list: Vec<&str> = colliding.iter().map(String::as_str).collect();
        return Err(Error::Refused(format!(
            "The following untracked working tree files would be overwritten by checkout:\n\t{}\nPlease move or remove them before you switch branches.\nAborting",
            list.join("\n\t")
        )));
    }
    Ok(())
}

fn collect_tree_leaves(
    odb: &Odb,
    tree_id: &ObjectId,
    prefix: Vec<u8>,
    out: &mut Vec<(Vec<u8>, FileMode)>,
) -> Result<()> {
    let obj = odb
        .read(tree_id)?
        .ok_or_else(|| Error::Other(format!("missing tree object {}", tree_id.to_hex())))?;
    let tree = Tree::parse(obj.data())?;
    for entry in tree.entries() {
        let mut path = prefix.clone();
        if !path.is_empty() {
            path.push(b'/');
        }
        path.extend_from_slice(entry.name());
        if entry.mode() == FileMode::Tree {
            collect_tree_leaves(odb, entry.id(), path, out)?;
        } else {
            out.push((path, entry.mode()));
        }
    }
    Ok(())
}

/// Builds an [`IgnoreStack`] including any nested `.gitignore` files from the repo root
/// down through `dir_rel` (inclusive).
fn ignore_stack_for_dir(work_tree: &Path, base_ignore: &IgnoreStack, dir_rel: &[u8]) -> IgnoreStack {
    let mut stack = base_ignore.clone();
    for (idx, &b) in dir_rel.iter().enumerate() {
        if b == b'/' {
            let anc_str = String::from_utf8_lossy(&dir_rel[..idx]);
            let gi = work_tree.join(anc_str.as_ref()).join(".gitignore");
            if gi.is_file() {
                let _ = stack.add_file(Path::new(anc_str.as_ref()), &gi);
            }
        }
    }
    if !dir_rel.is_empty() {
        let dir_str = String::from_utf8_lossy(dir_rel);
        let gi = work_tree.join(dir_str.as_ref()).join(".gitignore");
        if gi.is_file() {
            let _ = stack.add_file(Path::new(dir_str.as_ref()), &gi);
        }
    }
    stack
}

/// Checks whether `rel_path` (or any of its ancestor directories) is ignored, taking both
/// `base_ignore` (repo defaults + root `.gitignore`) and any nested ancestor `.gitignore`
/// files into account.
fn is_path_ignored_in_worktree(
    work_tree: &Path,
    base_ignore: &IgnoreStack,
    rel_path: &[u8],
    is_dir: bool,
) -> bool {
    let mut nested: Option<IgnoreStack> = None;
    for (idx, &b) in rel_path.iter().enumerate() {
        if b == b'/' {
            let anc_str = String::from_utf8_lossy(&rel_path[..idx]);
            let gi = work_tree.join(anc_str.as_ref()).join(".gitignore");
            if gi.is_file() {
                let s = nested.get_or_insert_with(|| base_ignore.clone());
                let _ = s.add_file(Path::new(anc_str.as_ref()), &gi);
            }
        }
    }
    let active = nested.as_ref().unwrap_or(base_ignore);
    active.check_with_parents(rel_path, is_dir) == MatchResult::Ignored
}

fn collect_untracked_files_under_dir(
    dir_fs: &Path,
    rel_prefix: &[u8],
    tracked: &HashSet<&[u8]>,
    ignore: &IgnoreStack,
    colliding: &mut BTreeSet<String>,
) {
    let Ok(rd) = std::fs::read_dir(dir_fs) else {
        return;
    };
    for entry in rd.flatten() {
        let name_os = entry.file_name();
        if name_os == ".git" {
            continue;
        }
        let name_str = name_os.to_string_lossy();
        let mut child_rel = Vec::with_capacity(rel_prefix.len() + 1 + name_str.len());
        child_rel.extend_from_slice(rel_prefix);
        if !child_rel.is_empty() {
            child_rel.push(b'/');
        }
        child_rel.extend_from_slice(name_str.as_bytes());

        let child_fs = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&child_fs) else {
            continue;
        };
        if meta.is_dir() {
            if ignore.check_with_parents(&child_rel, true) == MatchResult::Ignored {
                continue;
            }
            let gi = child_fs.join(".gitignore");
            if gi.is_file() {
                let mut child_ignore = ignore.clone();
                let _ = child_ignore.add_file(
                    Path::new(String::from_utf8_lossy(&child_rel).as_ref()),
                    &gi,
                );
                collect_untracked_files_under_dir(
                    &child_fs,
                    &child_rel,
                    tracked,
                    &child_ignore,
                    colliding,
                );
            } else {
                collect_untracked_files_under_dir(
                    &child_fs,
                    &child_rel,
                    tracked,
                    ignore,
                    colliding,
                );
            }
        } else if !tracked.contains(child_rel.as_slice())
            && ignore.check_with_parents(&child_rel, false) != MatchResult::Ignored
        {
            colliding.insert(String::from_utf8_lossy(&child_rel).into_owned());
        }
    }
}

/// Detaches `HEAD` directly to `target_oid` and resets index + worktree to match `target_oid`.
fn detach_to_commit(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    target_oid: &ObjectId,
    reflog_msg: &str,
) -> Result<()> {
    validate_no_untracked_collisions(repo, odb, index, target_oid)?;
    let head_ref = RefName::from_raw("HEAD");
    refs.update_no_deref(&head_ref, target_oid, None, Some(reflog_msg))?;
    reset(
        repo,
        odb,
        refs,
        index,
        &ResetOptions {
            kind: ResetKind::Hard,
            target: Some(*target_oid),
            pathspec: None,
            record_orig_head: false,
        },
    )?;
    Ok(())
}

/// Positions `HEAD` on a synthetic empty-tree sentinel commit and marks `rgit-new-root` so
/// the next `pick` creates an orphan root commit with 0 parents (matching Git 2.39.5
/// `--root` without `--onto` and `reset [new root]`).
fn detach_to_new_root(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    sentinel_oid: &ObjectId,
) -> Result<()> {
    detach_to_commit(
        repo,
        odb,
        refs,
        index,
        sentinel_oid,
        "rebase (start): checkout empty root",
    )?;
    set_at_new_root(repo.git_dir())?;
    Ok(())
}

/// Creates a sentinel commit pointing at the canonical empty tree (`4b825dc...`) used as
/// `.git/rebase-merge/onto` during `--root` without `--onto` (matching Git 2.39.5).
fn create_empty_root_sentinel_commit(repo: &RepoPaths, odb: &Odb) -> Result<ObjectId> {
    let empty_tree = empty_tree_id(odb)?;
    let sig = resolve_committer(repo)?;
    let commit = Commit::new(empty_tree, Vec::new(), sig.clone(), sig, Vec::new(), String::new());
    Ok(odb.write(ObjectKind::Commit, &commit.serialize())?)
}

fn reset_worktree_to_tree(
    repo: &RepoPaths,
    odb: &Odb,
    index: &mut Index,
    tree_id: &ObjectId,
) -> Result<()> {
    let mut fake = MergeResult {
        status: MergeStatus::Clean,
        tree: Some(*tree_id),
        index: Index::new(),
        conflicts: Vec::new(),
        messages: Vec::new(),
    };
    apply_merge_to_worktree(repo, odb, &mut fake)?;
    *index = fake.index;
    Ok(())
}

fn update_detached_head(refs: &RefStore, new_oid: &ObjectId, reflog_msg: &str) -> Result<()> {
    let head_ref = RefName::from_raw("HEAD");
    refs.update_no_deref(&head_ref, new_oid, None, Some(reflog_msg))?;
    Ok(())
}

fn cleanup_rewritten_labels(refs: &RefStore) -> Result<()> {
    if let Ok(entries) = refs.list(REWRITTEN_REF_PREFIX) {
        for entry in entries {
            let _ = refs.delete(entry.name(), None);
        }
    }
    Ok(())
}

fn resolve_label_or_commit(odb: &Odb, refs: &RefStore, spec: &str) -> Result<ObjectId> {
    let rewritten_ref = format!("{}{}", REWRITTEN_REF_PREFIX, spec);
    if let Some(oid) = refs.resolve(&rewritten_ref)? {
        return peel_to_commit_id(odb, &oid);
    }
    if let Some(oid) = refs.resolve(spec)? {
        return peel_to_commit_id(odb, &oid);
    }
    if let Some(oid) = refs.resolve(&format!("refs/heads/{}", spec))? {
        return peel_to_commit_id(odb, &oid);
    }
    if let Ok(oid) = resolve_single_object(odb, refs, None, spec, None) {
        return peel_to_commit_id(odb, &oid);
    }
    Err(Error::Refused(format!(
        "could not resolve label or commit '{}'",
        spec
    )))
}

fn resolve_item_commit(odb: &Odb, refs: &RefStore, item: &TodoItem) -> Result<ObjectId> {
    if let Some(oid) = item.commit {
        return peel_to_commit_id(odb, &oid);
    }
    if let Some(spec) = item.commit_spec() {
        if let Ok(oid) = resolve_single_object(odb, refs, None, spec, None) {
            return peel_to_commit_id(odb, &oid);
        }
    }
    Err(Error::Refused(format!(
        "missing or unresolved commit in todo item: {}",
        item.raw
    )))
}

fn next_actionable_is_squash_or_fixup(git_dir: &Path) -> Result<bool> {
    let remaining = RebaseMergeState::read_todo(git_dir)?;
    let next = remaining.iter().find(|i| i.command.is_actionable());
    Ok(matches!(
        next.map(|i| i.command),
        Some(TodoCommand::Squash | TodoCommand::Fixup | TodoCommand::FixupC)
    ))
}

fn resolve_continue_message(
    git_dir: &Path,
    orig_commit: Option<&Commit>,
    repo: &RepoPaths,
    callbacks: &mut RebaseCallbacks<'_>,
) -> Result<String> {
    let comment_char = resolve_comment_char(repo);
    let raw = if let Some(msg) = read_merge_msg(git_dir)? {
        msg
    } else if let Some(msg) = RebaseMergeState::read_message(git_dir)? {
        msg
    } else if let Some(c) = orig_commit {
        c.message().to_string()
    } else {
        String::new()
    };

    let edited = if let Some(ref mut editor) = callbacks.message_editor {
        editor(&raw)?
    } else {
        raw
    };
    let cleaned = strip_merge_msg_comments(&edited, comment_char);
    if cleaned.trim().is_empty() {
        if let Some(c) = orig_commit {
            return Ok(c.message().to_string());
        }
    }
    Ok(cleaned)
}

fn load_author_for_continue(
    git_dir: &Path,
    orig_commit: Option<&Commit>,
    repo: &RepoPaths,
) -> Result<Signature> {
    if let Some(script) = RebaseMergeState::read_author_script(git_dir)? {
        return script.to_signature();
    }
    if let Some(c) = orig_commit {
        return Ok(c.author().clone());
    }
    resolve_committer(repo)
}

fn maybe_apply_signoff(msg: &str, signoff: bool, repo: &RepoPaths) -> Result<String> {
    if !signoff {
        return Ok(msg.to_string());
    }
    let committer = resolve_committer(repo)?;
    let trailer = format!("Signed-off-by: {} <{}>", committer.name(), committer.email());

    let trimmed = msg.trim_end_matches(['\r', '\n']);
    if trimmed.lines().last().is_some_and(|l| l.trim() == trailer) {
        let mut out = trimmed.to_string();
        out.push('\n');
        return Ok(out);
    }

    // Detect whether the message already ends with a trailer block (e.g. `Key: value`).
    let ends_with_trailer = trimmed
        .lines()
        .rev()
        .take_while(|l| !l.trim().is_empty())
        .any(|l| {
            l.split_once(": ")
                .is_some_and(|(k, _)| !k.is_empty() && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'))
        });

    let mut out = trimmed.to_string();
    if !out.is_empty() {
        if ends_with_trailer {
            out.push('\n');
        } else {
            out.push_str("\n\n");
        }
    }
    out.push_str(&trailer);
    out.push('\n');
    Ok(out)
}

fn resolve_committer(repo: &RepoPaths) -> Result<Signature> {
    let cfg = Config::load(repo.git_dir()).ok();
    let name = std::env::var("GIT_COMMITTER_NAME")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| cfg.as_ref().and_then(|c| c.get("user.name")))
        .unwrap_or_else(|| "rgit".to_string());
    let email = std::env::var("GIT_COMMITTER_EMAIL")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| cfg.as_ref().and_then(|c| c.get("user.email")))
        .unwrap_or_else(|| "rgit@localhost".to_string());

    let ts = if let Ok(raw) = std::env::var("GIT_COMMITTER_DATE") {
        let cleaned = raw.trim().strip_prefix('@').unwrap_or(raw.trim());
        Timestamp::parse(cleaned).unwrap_or_else(|_| current_timestamp())
    } else {
        current_timestamp()
    };

    Ok(Signature::new(name, email, ts))
}

fn current_timestamp() -> Timestamp {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    Timestamp::new(secs, 0)
}

fn resolve_comment_char(repo: &RepoPaths) -> char {
    let cfg = match Config::load(repo.git_dir()) {
        Ok(c) => c,
        Err(_) => return '#',
    };
    match cfg.get("core.commentchar").as_deref() {
        Some("auto") | None => '#',
        Some(s) => s.chars().next().unwrap_or('#'),
    }
}

fn config_bool(repo: &RepoPaths, key: &str, default: bool) -> bool {
    Config::load(repo.git_dir())
        .ok()
        .and_then(|c| c.get_bool(key))
        .and_then(|r| r.ok())
        .unwrap_or(default)
}

/// Returns `true` iff `desc` reaches `anc` via a strictly linear chain of single-parent
/// commits (no merge commits between `anc` and `desc`), matching Git 2.39.5's
/// `can_fast_forward()` up-to-date check.
fn is_linear_descendant(odb: &Odb, anc: &ObjectId, desc: &ObjectId) -> Result<bool> {
    let mut cur = *desc;
    let mut visited = HashSet::new();
    while cur != *anc {
        if !visited.insert(cur) {
            return Ok(false);
        }
        let commit = load_commit(odb, &cur)?;
        let parents = commit.parents();
        if parents.len() != 1 {
            return Ok(false);
        }
        cur = parents[0];
    }
    Ok(true)
}

fn load_commit(odb: &Odb, oid: &ObjectId) -> Result<Commit> {
    let obj = odb
        .read(oid)?
        .ok_or_else(|| Error::Refused(format!("missing object {}", oid.to_hex())))?;
    if obj.kind() != ObjectKind::Commit {
        return Err(Error::Refused(format!(
            "object {} is not a commit",
            oid.to_hex()
        )));
    }
    Ok(Commit::parse(obj.data())?)
}

fn peel_to_commit_id(odb: &Odb, oid: &ObjectId) -> Result<ObjectId> {
    peel(odb, oid, ObjectKind::Commit)?
        .ok_or_else(|| Error::Refused(format!("object {} is not a commit", oid.to_hex())))
}

fn empty_tree_id(odb: &Odb) -> Result<ObjectId> {
    let oid = ObjectId::from_hex(EMPTY_TREE_HEX).expect("valid empty tree hex");
    if !odb.exists(&oid)? {
        let empty = Tree::new();
        let written = odb.write(ObjectKind::Tree, &empty.serialize())?;
        debug_assert_eq!(written, oid);
    }
    Ok(oid)
}

fn collect_conflict_paths(res: &MergeResult) -> Vec<String> {
    let mut paths: Vec<String> = res
        .index
        .unmerged_paths()
        .into_iter()
        .map(|p| String::from_utf8_lossy(&p).into_owned())
        .collect();
    if paths.is_empty() {
        paths = res
            .conflicts
            .iter()
            .map(|c: &ConflictPath| String::from_utf8_lossy(&c.path).into_owned())
            .collect();
    }
    paths.sort();
    paths.dedup();
    paths
}

fn short_oid(oid: &ObjectId) -> String {
    oid.to_hex()[..7].to_string()
}

fn short_head_display(head_name: &str) -> &str {
    head_name.strip_prefix("refs/heads/").unwrap_or(head_name)
}

fn first_line(msg: &str) -> &str {
    msg.lines().next().unwrap_or("")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sequencer::read_pseudoref;
    use rgit_index_worktree::{add_paths, AddOptions};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit-rebase-test-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    fn clean_merge_result() -> MergeResult {
        MergeResult {
            status: MergeStatus::Clean,
            tree: Some(ObjectId::null()),
            index: Index::new(),
            conflicts: Vec::new(),
            messages: Vec::new(),
        }
    }

    #[test]
    fn persisted_strategy_and_options_roundtrip_for_continue() {
        let git_dir = temp_dir("persist-strategy");
        std::fs::create_dir_all(RebaseMergeState::dir(&git_dir)).unwrap();
        let opts = PersistedRebaseOpts {
            signoff: true,
            strategy: Some("funny".to_string()),
            strategy_options: vec!["opt".to_string(), "foo=bar".to_string()],
            ..Default::default()
        };
        opts.write(&git_dir).unwrap();
        let restored = PersistedRebaseOpts::read(&git_dir).unwrap();
        assert_eq!(restored.strategy.as_deref(), Some("funny"));
        assert_eq!(restored.strategy_options, vec!["opt", "foo=bar"]);
        assert!(restored.signoff);
        let _ = std::fs::remove_dir_all(&git_dir);
    }

    #[test]
    fn run_rebase_merge_dispatches_only_non_builtin_strategies() {
        use std::cell::{Cell, RefCell};
        use std::rc::Rc;

        let base = ObjectId::null();
        let remote = ObjectId::null();

        // No strategy (and a built-in name) keeps the in-process closure untouched.
        let mut cb = RebaseCallbacks::new().with_custom_merge(|_| {
            panic!("custom hook must not run for built-in strategies")
        });
        let called = Cell::new(false);
        let opts = PersistedRebaseOpts::default();
        let step = run_rebase_merge(&mut cb, &opts, vec![base], vec![(remote, "r".into())], || {
            called.set(true);
            Ok(clean_merge_result())
        })
        .unwrap();
        assert!(called.get());
        assert!(!step.external);

        for builtin in ["ort", "recursive", "resolve", "octopus", "ours", "subtree"] {
            let opts = PersistedRebaseOpts {
                strategy: Some(builtin.to_string()),
                ..Default::default()
            };
            let step = run_rebase_merge(&mut cb, &opts, Vec::new(), Vec::new(), || {
                Ok(clean_merge_result())
            })
            .unwrap();
            assert!(!step.external, "{builtin} must stay in-process");
        }

        // A non-built-in name receives the exact merge request and is marked external.
        let seen: Rc<RefCell<Vec<CustomMergeRequest>>> = Rc::new(RefCell::new(Vec::new()));
        let seen_hook = Rc::clone(&seen);
        let mut cb = RebaseCallbacks::new().with_custom_merge(move |req| {
            seen_hook.borrow_mut().push(req.clone());
            Ok(clean_merge_result())
        });
        let opts = PersistedRebaseOpts {
            strategy: Some("funny".to_string()),
            strategy_options: vec!["opt".to_string(), "foo".to_string()],
            ..Default::default()
        };
        let step = run_rebase_merge(
            &mut cb,
            &opts,
            vec![base],
            vec![(remote, "refs/heads/topic".to_string())],
            || panic!("built-in merge must not run for a custom strategy"),
        )
        .unwrap();
        assert!(step.external);
        let requests = seen.borrow();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].strategy, "funny");
        assert_eq!(requests[0].options, vec!["opt", "foo"]);
        assert_eq!(requests[0].bases, vec![base]);
        assert_eq!(requests[0].head_label, "HEAD");
        assert_eq!(requests[0].remotes, vec![(remote, "refs/heads/topic".to_string())]);

        // Without a hook a custom strategy reports Git's exact missing-helper error.
        let mut no_hook = RebaseCallbacks::new();
        let err = run_rebase_merge(&mut no_hook, &opts, Vec::new(), Vec::new(), || {
            panic!("built-in merge must not run for a custom strategy")
        })
        .unwrap_err();
        assert!(matches!(
            err,
            Error::Refused(ref msg) if msg == "Could not find merge strategy 'funny'."
        ));
    }

    struct TestRepo {
        root: PathBuf,
        repo: RepoPaths,
        odb: Odb,
        refs: RefStore,
        index: Index,
        next_ts: i64,
    }

    impl Drop for TestRepo {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    impl TestRepo {
        fn new(tag: &str) -> Self {
            let root = temp_dir(tag);
            let git_dir = root.join(".git");
            std::fs::create_dir_all(git_dir.join("objects/info")).unwrap();
            std::fs::create_dir_all(git_dir.join("objects/pack")).unwrap();
            std::fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
            std::fs::create_dir_all(git_dir.join("refs/tags")).unwrap();
            std::fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();
            std::fs::write(
                git_dir.join("config"),
                b"[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n\tlogallrefupdates = true\n[user]\n\tname = Test User\n\temail = test@example.com\n",
            )
            .unwrap();
            let repo = RepoPaths::from_git_dir(&git_dir, Some(root.clone())).unwrap();
            let odb = Odb::open_repo(&repo).unwrap();
            let refs = RefStore::open(&repo).unwrap();
            let index = Index::new();
            TestRepo {
                root,
                repo,
                odb,
                refs,
                index,
                next_ts: 1_700_000_000,
            }
        }

        fn next_sig(&mut self, name: &str, email: &str) -> Signature {
            self.next_ts += 60;
            Signature::new(name, email, Timestamp::new(self.next_ts, 0))
        }

        /// Writes files into the worktree, stages them, and creates a commit on current HEAD.
        fn commit_files(&mut self, files: &[(&str, &str)], msg: &str) -> ObjectId {
            self.commit_files_with_author(files, msg, "Test User", "test@example.com")
        }

        fn commit_files_with_author(
            &mut self,
            files: &[(&str, &str)],
            msg: &str,
            author_name: &str,
            author_email: &str,
        ) -> ObjectId {
            for &(rel, content) in files {
                let full = self.root.join(rel);
                if let Some(p) = full.parent() {
                    std::fs::create_dir_all(p).unwrap();
                }
                std::fs::write(&full, content.as_bytes()).unwrap();
            }
            if !files.is_empty() {
                let paths: Vec<PathBuf> = files.iter().map(|&(p, _)| PathBuf::from(p)).collect();
                let ignore = IgnoreStack::new();
                add_paths(
                    &self.repo,
                    &self.odb,
                    &mut self.index,
                    &ignore,
                    &paths,
                    &AddOptions {
                        force: true,
                        ..Default::default()
                    },
                )
                .unwrap();
            }
            let tree_id = self.index.write_tree_and_cache(&self.odb).unwrap();
            let parents: Vec<ObjectId> = self.refs.read_head().unwrap().id().into_iter().collect();
            let author = self.next_sig(author_name, author_email);
            let committer = author.clone();
            let full_msg = if msg.ends_with('\n') {
                msg.to_string()
            } else {
                format!("{}\n", msg)
            };
            let commit = Commit::new(tree_id, parents, author, committer, Vec::new(), full_msg);
            let oid = self.odb.write(ObjectKind::Commit, &commit.serialize()).unwrap();
            let head_ref = RefName::from_raw("HEAD");
            self.refs
                .update(&head_ref, &oid, None, Some(&format!("commit: {}", first_line(msg))))
                .unwrap();
            oid
        }

        /// Creates a merge commit with explicit parents and tree built from `files`.
        fn commit_merge(
            &mut self,
            parent2: ObjectId,
            files: &[(&str, &str)],
            msg: &str,
        ) -> ObjectId {
            for &(rel, content) in files {
                let full = self.root.join(rel);
                if let Some(p) = full.parent() {
                    std::fs::create_dir_all(p).unwrap();
                }
                std::fs::write(&full, content.as_bytes()).unwrap();
            }
            if !files.is_empty() {
                let paths: Vec<PathBuf> = files.iter().map(|&(p, _)| PathBuf::from(p)).collect();
                let ignore = IgnoreStack::new();
                add_paths(
                    &self.repo,
                    &self.odb,
                    &mut self.index,
                    &ignore,
                    &paths,
                    &AddOptions::default(),
                )
                .unwrap();
            }
            let tree_id = self.index.write_tree_and_cache(&self.odb).unwrap();
            let p1 = self.refs.read_head().unwrap().id().unwrap();
            let sig = self.next_sig("Test User", "test@example.com");
            let full_msg = if msg.ends_with('\n') {
                msg.to_string()
            } else {
                format!("{}\n", msg)
            };
            let commit = Commit::new(
                tree_id,
                vec![p1, parent2],
                sig.clone(),
                sig,
                Vec::new(),
                full_msg,
            );
            let oid = self.odb.write(ObjectKind::Commit, &commit.serialize()).unwrap();
            let head_ref = RefName::from_raw("HEAD");
            self.refs
                .update(&head_ref, &oid, None, Some(&format!("merge: {}", first_line(msg))))
                .unwrap();
            oid
        }

        /// Creates a branch at current HEAD and switches to it.
        fn checkout_new_branch(&mut self, name: &str) {
            let head = self.refs.read_head().unwrap().id().unwrap();
            let rname = RefName::new(&format!("refs/heads/{}", name)).unwrap();
            self.refs
                .update_no_deref(&rname, &head, None, Some("branch: Created from HEAD"))
                .unwrap();
            self.refs
                .set_symbolic(&RefName::from_raw("HEAD"), rname.as_str(), Some("checkout"))
                .unwrap();
        }

        /// Switches to an existing branch and hard-resets index + worktree to match it.
        fn checkout_branch(&mut self, name: &str) {
            let rname = format!("refs/heads/{}", name);
            let target = self.refs.resolve(&rname).unwrap().unwrap();
            self.refs
                .set_symbolic(&RefName::from_raw("HEAD"), &rname, Some("checkout"))
                .unwrap();
            reset(
                &self.repo,
                &self.odb,
                &self.refs,
                &mut self.index,
                &ResetOptions {
                    kind: ResetKind::Hard,
                    target: Some(target),
                    pathspec: None,
                    record_orig_head: false,
                },
            )
            .unwrap();
        }

        fn branch_oid(&self, name: &str) -> ObjectId {
            self.refs
                .resolve(&format!("refs/heads/{}", name))
                .unwrap()
                .unwrap()
        }

        fn head_oid(&self) -> ObjectId {
            self.refs.read_head().unwrap().id().unwrap()
        }

        fn read_file(&self, rel: &str) -> String {
            std::fs::read_to_string(self.root.join(rel)).unwrap()
        }

        fn history_subjects(&self, tip: ObjectId) -> Vec<String> {
            let mut walk = RevWalk::new(&self.odb);
            walk.push(tip);
            walk.set_first_parent(true);
            walk.collect_all()
                .unwrap()
                .into_iter()
                .map(|id| load_commit(&self.odb, &id).unwrap().subject())
                .collect()
        }

        fn resolve_and_stage(&mut self, rel: &str, content: &str) {
            let full = self.root.join(rel);
            std::fs::write(&full, content.as_bytes()).unwrap();
            let ignore = IgnoreStack::new();
            add_paths(
                &self.repo,
                &self.odb,
                &mut self.index,
                &ignore,
                &[PathBuf::from(rel)],
                &AddOptions::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn linear_rebase_replays_commits_updates_branch_orig_head_and_reflog() {
        let mut r = TestRepo::new("linear");
        let _base = r.commit_files(&[("base.txt", "base\n")], "base");

        r.checkout_new_branch("feat");
        let f1 = r.commit_files_with_author(&[("f1.txt", "one\n")], "feat 1", "Alice", "alice@example.com");
        let f2 = r.commit_files_with_author(&[("f2.txt", "two\n")], "feat 2", "Bob", "bob@example.com");

        r.checkout_branch("main");
        let m1 = r.commit_files(&[("m1.txt", "main1\n")], "main 1");

        r.checkout_branch("feat");
        let opts = RebaseOptions {
            upstream: Some(m1),
            ..Default::default()
        };
        let res = rebase(&r.repo, &r.odb, &r.refs, &mut r.index, &opts).unwrap();
        assert!(!res.stopped);
        let new_head = res.head.unwrap();
        assert_ne!(new_head, f2);
        assert_eq!(r.branch_oid("feat"), new_head);
        assert_eq!(r.refs.read_head().unwrap().refname(), Some("refs/heads/feat"));
        assert_eq!(read_orig_head(r.repo.git_dir()).unwrap(), Some(f2));
        assert!(!RebaseMergeState::exists(r.repo.git_dir()));

        // Verify linear ancestry: new_head -> new_f1 -> m1 -> base
        let subjects = r.history_subjects(new_head);
        assert_eq!(subjects, vec!["feat 2", "feat 1", "main 1", "base"]);

        // Verify authors were preserved from original commits.
        let new_c2 = load_commit(&r.odb, &new_head).unwrap();
        assert_eq!(new_c2.author().name(), "Bob");
        let new_c1 = load_commit(&r.odb, &new_c2.parents()[0]).unwrap();
        assert_eq!(new_c1.author().name(), "Alice");
        assert_ne!(new_c2.parents()[0], f1);
        assert_eq!(new_c1.parents(), &[m1]);

        // Verify worktree files.
        assert_eq!(r.read_file("base.txt"), "base\n");
        assert_eq!(r.read_file("m1.txt"), "main1\n");
        assert_eq!(r.read_file("f1.txt"), "one\n");
        assert_eq!(r.read_file("f2.txt"), "two\n");

        // Verify branch reflog recorded rebase finish.
        let log = r.refs.reflog("refs/heads/feat").unwrap();
        assert!(log.last().unwrap().message().contains("rebase (finish)"));
    }

    #[test]
    fn up_to_date_fast_forward_and_force_rebase() {
        let mut r = TestRepo::new("utd-ff-force");
        let base = r.commit_files(&[("a.txt", "0\n")], "base");
        r.checkout_new_branch("feat");
        let f1 = r.commit_files(&[("f.txt", "1\n")], "feat 1");

        // 1. Up-to-date: main (base) is already an ancestor of feat.
        let res = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(base),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!res.stopped);
        assert_eq!(res.head, Some(f1));
        assert!(res.messages.iter().any(|m| m.contains("is up to date")));

        // 2. --force-rebase replays commits even when already up to date!
        let res_force = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(base),
                force: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!res_force.stopped);
        let forced_head = res_force.head.unwrap();
        assert_ne!(forced_head, f1);
        assert_eq!(r.history_subjects(forced_head), vec!["feat 1", "base"]);

        // 3. Fast-forward: switch back to main (at base) and rebase onto feat (forced_head).
        r.checkout_branch("main");
        let res_ff = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(forced_head),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!res_ff.stopped);
        assert_eq!(res_ff.head, Some(forced_head));
        assert_eq!(r.branch_oid("main"), forced_head);
        assert_eq!(r.read_file("f.txt"), "1\n");
        assert!(res_ff.messages.iter().any(|m| m.contains("Fast-forwarded")));
    }

    #[test]
    fn interactive_rebase_reuses_original_commits_unless_forced() {
        let mut r = TestRepo::new("rebase-reuse");
        let _base = r.commit_files(&[("a.txt", "0\n")], "base");
        r.checkout_new_branch("feat");
        let f1 = r.commit_files(&[("f1.txt", "1\n")], "feat 1");
        let f2 = r.commit_files(&[("f2.txt", "2\n")], "feat 2");

        // A plain `pick` that lands back on its original parent is identity-preserving:
        // Git reuses the original commit object instead of minting a new committer timestamp.
        let mut identity = RebaseCallbacks::new().with_todo_editor(|todo| Ok(todo.to_string()));
        let res = rebase_with_callbacks(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(f1),
                interactive: true,
                ..Default::default()
            },
            &mut identity,
        )
        .unwrap();
        assert!(!res.stopped);
        assert_eq!(res.head, Some(f2));
        assert_eq!(r.branch_oid("feat"), f2);

        // `--force-rebase` deliberately rewrites even an otherwise unchanged pick.
        let mut forced = RebaseCallbacks::new().with_todo_editor(|todo| Ok(todo.to_string()));
        let res_force = rebase_with_callbacks(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(f1),
                interactive: true,
                force: true,
                ..Default::default()
            },
            &mut forced,
        )
        .unwrap();
        assert!(!res_force.stopped);
        let forced_head = res_force.head.unwrap();
        assert_ne!(forced_head, f2);
        assert_eq!(r.history_subjects(forced_head), vec!["feat 2", "feat 1", "base"]);
    }

    #[test]
    fn onto_transplants_slice_and_root_rebases_from_initial_commit() {
        let mut r = TestRepo::new("onto-root");
        let _c0 = r.commit_files(&[("a.txt", "a\n")], "c0");
        r.checkout_new_branch("mid");
        let mid = r.commit_files(&[("m.txt", "m\n")], "mid");
        r.checkout_new_branch("topic");
        let _t1 = r.commit_files(&[("t1.txt", "1\n")], "t1");
        let _t2 = r.commit_files(&[("t2.txt", "2\n")], "t2");

        r.checkout_branch("main");
        let target = r.commit_files(&[("target.txt", "T\n")], "target");

        // Rebase topic --onto main mid: transplants ONLY t1, t2 onto target (dropping mid).
        r.checkout_branch("topic");
        let res = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                onto: Some(target),
                upstream: Some(mid),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!res.stopped);
        let new_topic = res.head.unwrap();
        assert_eq!(r.history_subjects(new_topic), vec!["t2", "t1", "target", "c0"]);
        assert!(!r.root.join("m.txt").exists());
        assert_eq!(r.read_file("target.txt"), "T\n");

        // --root without --onto: rewrites entire history starting from a fresh root commit!
        let mut cb = RebaseCallbacks::new().with_todo_editor(|todo| {
            // Reword the root commit c0!
            let mut lines: Vec<String> = todo.lines().map(str::to_string).collect();
            lines[0] = lines[0].replacen("pick ", "reword ", 1);
            Ok(format!("{}\n", lines.join("\n")))
        }).with_message_editor(|_msg| Ok("reworded root c0\n".to_string()));

        let res_root = rebase_with_callbacks(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                root: true,
                interactive: true,
                ..Default::default()
            },
            &mut cb,
        )
        .unwrap();
        assert!(!res_root.stopped);
        let root_tip = res_root.head.unwrap();
        assert_eq!(
            r.history_subjects(root_tip),
            vec!["t2", "t1", "target", "reworded root c0"]
        );
        // Verify bottom commit truly has 0 parents (real root commit).
        let mut walk = RevWalk::new(&r.odb);
        walk.push(root_tip);
        let all = walk.collect_all().unwrap();
        let bottom = load_commit(&r.odb, all.last().unwrap()).unwrap();
        assert!(bottom.parents().is_empty());

        // --root --onto <base>: transplants history from root onto `mid` (the redundant root
        // commit `reworded root c0` whose `a.txt` is already in `mid` is dropped unless
        // `--keep-empty` is passed, while all distinct commits replay cleanly).
        let res_root_onto = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                root: true,
                onto: Some(mid),
                keep_empty: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!res_root_onto.stopped);
        let transplanted = res_root_onto.head.unwrap();
        assert_eq!(
            r.history_subjects(transplanted),
            vec!["t2", "t1", "target", "reworded root c0", "mid", "c0"]
        );
    }

    #[test]
    fn fork_point_skips_rewritten_upstream_commits() {
        let mut r = TestRepo::new("fork-point");
        let base = r.commit_files(&[("f.txt", "base\n")], "base");
        let old_u = r.commit_files(&[("f.txt", "old-upstream\n")], "upstream v1");

        // Branch `feat` starts at `old_u` and adds `feat 1` on another file.
        r.checkout_new_branch("feat");
        let _feat = r.commit_files(&[("feat.txt", "feat\n")], "feat 1");

        // Rewrite `main` (simulate amend/reset): reset `main` back to `base` and commit `upstream v2`
        // modifying `f.txt` differently. Reflog of `refs/heads/main` contains [base, old_u, new_u]!
        r.checkout_branch("main");
        reset(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &ResetOptions {
                kind: ResetKind::Hard,
                target: Some(base),
                pathspec: None,
                record_orig_head: false,
            },
        )
        .unwrap();
        let new_u = r.commit_files(&[("f.txt", "new-upstream\n")], "upstream v2");
        assert_ne!(old_u, new_u);

        // Rebase `feat` onto `main` WITH `--fork-point`: fork_point finds `old_u`, so ONLY `feat 1`
        // is replayed onto `new_u` (NO conflict on `f.txt`, and `upstream v1` is NOT replayed!).
        r.checkout_branch("feat");
        let res = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(new_u),
                fork_point: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!res.stopped);
        let tip = res.head.unwrap();
        assert_eq!(r.history_subjects(tip), vec!["feat 1", "upstream v2", "base"]);
        assert_eq!(r.read_file("f.txt"), "new-upstream\n");
        assert_eq!(r.read_file("feat.txt"), "feat\n");
    }

    #[test]
    fn patch_id_matches_git_stable_and_skips_already_upstream_commit() {
        // Exact digest verification against `/usr/bin/git patch-id --stable` observed in probes:
        let diff_f1 = concat!(
            "diff --git a/f1.txt b/f1.txt\n",
            "index de98044..7be73ce 100644\n",
            "--- a/f1.txt\n",
            "+++ b/f1.txt\n",
            "@@ -1,3 +1,3 @@\n",
            " a\n",
            "-b\n",
            "+B\n",
            " c\n",
        );
        let pid_f1 = compute_patch_id_from_diff(diff_f1.as_bytes()).unwrap();
        assert_eq!(pid_f1.to_hex(), "8787c514ab4d75f0a949604a4a422a3170dd7564");

        // Multi-file stable addition matches `/usr/bin/git patch-id --stable` regardless of file order!
        let diff_f2 = concat!(
            "diff --git a/f2.txt b/f2.txt\n",
            "index 0000000..1111111 100644\n",
            "--- a/f2.txt\n",
            "+++ b/f2.txt\n",
            "@@ -1,3 +1,3 @@\n",
            " x\n",
            "-y\n",
            "+Y\n",
            " z\n",
        );
        let pid_12 = compute_patch_id_from_diff(format!("{}{}", diff_f1, diff_f2).as_bytes()).unwrap();
        let pid_21 = compute_patch_id_from_diff(format!("{}{}", diff_f2, diff_f1).as_bytes()).unwrap();
        assert_eq!(pid_12, pid_21);
        assert_eq!(pid_12.to_hex(), "d72de664a9ca82b93c116e1bf83c1cce49fced9b");

        // End-to-end rebase patch-id skip: feat has [change10, extra], main cherry-picked change10
        // (with different surrounding context on line 1) -> change10 is skipped cleanly!
        let mut r = TestRepo::new("patch-id-skip");
        let _base = r.commit_files(
            &[("f.txt", "1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n")],
            "base",
        );

        r.checkout_new_branch("feat");
        let _c1 = r.commit_files(
            &[("f.txt", "1\n2\n3\n4\n5\n6\n7\n8\n9\nTEN\n")],
            "change 10 on feat",
        );
        let _c2 = r.commit_files(&[("extra.txt", "extra\n")], "extra on feat");

        r.checkout_branch("main");
        let _m1 = r.commit_files(
            &[("f.txt", "ONE\n2\n3\n4\n5\n6\n7\n8\n9\n10\n")],
            "change 1 on main",
        );
        let m2 = r.commit_files(
            &[("f.txt", "ONE\n2\n3\n4\n5\n6\n7\n8\n9\nTEN\n")],
            "cherry-picked change 10 on main",
        );
        // Even if main further edits line 10, patch-id deduplication skips c1 BEFORE merge so no conflict!
        let m3 = r.commit_files(
            &[("f.txt", "ONE\n2\n3\n4\n5\n6\n7\n8\n9\nTEN-FINAL\n")],
            "refine 10 on main",
        );
        let _ = m2;

        r.checkout_branch("feat");
        let res = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(m3),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!res.stopped);
        assert!(res
            .messages
            .iter()
            .any(|m| m.contains("skipped previously applied commit")));
        assert_eq!(
            r.history_subjects(res.head.unwrap()),
            vec![
                "extra on feat",
                "refine 10 on main",
                "cherry-picked change 10 on main",
                "change 1 on main",
                "base",
            ]
        );
        assert_eq!(
            r.read_file("f.txt"),
            "ONE\n2\n3\n4\n5\n6\n7\n8\n9\nTEN-FINAL\n"
        );
    }

    #[test]
    fn interactive_reword_edit_squash_fixup_fixup_c_drop_break_noop_exec_hook() {
        let mut r = TestRepo::new("interactive-all");
        let base = r.commit_files(&[("base.txt", "0\n")], "base");
        r.checkout_new_branch("feat");
        let c1 = r.commit_files_with_author(&[("a.txt", "a1\n")], "commit 1", "Alice", "alice@example.com");
        let c2 = r.commit_files_with_author(&[("b.txt", "b1\n")], "commit 2", "Bob", "bob@example.com");
        let c3 = r.commit_files_with_author(&[("c.txt", "c1\n")], "commit 3", "Carol", "carol@example.com");
        let c4 = r.commit_files(&[("d.txt", "d1\n")], "commit 4 drop me");
        let c5 = r.commit_files(&[("e.txt", "e1\n")], "commit 5 fixupC");
        let c6 = r.commit_files(&[("f.txt", "f1\n")], "commit 6 edit me");
        let c7 = r.commit_files(&[("g.txt", "g1\n")], "commit 7 reword");

        // Build an interactive todo exercising EVERY command:
        // noop, reword c1, squash c2, fixup c3, drop c4, pick c5 -> fixup -C c5 onto c1?
        // Let's keep two groups so we test both `squash + fixup` AND `pick + fixup -C`,
        // plus `drop`, `noop`, `break`, `exec` (ok & fail), `edit`, `reword`!
        let mut exec_log: Vec<String> = Vec::new();
        let todo_script = format!(
            concat!(
                "noop\n",
                "reword {} commit 1\n",
                "squash {} commit 2\n",
                "fixup {} commit 3\n",
                "drop {} commit 4 drop me\n",
                "exec check-step-1\n",
                "break\n",
                "pick {} commit 5 fixupC\n",
                "fixup -C {} commit 6 edit me\n",
                "edit {} commit 7 reword\n",
                "exec fail-here\n",
            ),
            c1.to_hex(),
            c2.to_hex(),
            c3.to_hex(),
            c4.to_hex(),
            c5.to_hex(),
            c6.to_hex(),
            c7.to_hex(),
        );

        let mut cb = RebaseCallbacks::new()
            .with_todo_editor(move |_| Ok(todo_script.clone()))
            .with_message_editor(|draft| {
                if draft.contains("This is a combination of") {
                    Ok("combined 1+2 (3 fixed up)\n".to_string())
                } else if draft.contains("commit 1") {
                    Ok("reworded commit 1\n".to_string())
                } else {
                    Ok(draft.to_string())
                }
            })
            .with_exec_hook(|cmd| {
                exec_log.push(cmd.to_string());
                Ok(cmd != "fail-here")
            });

        let res1 = rebase_with_callbacks(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(base),
                interactive: true,
                ..Default::default()
            },
            &mut cb,
        )
        .unwrap();
        // Should stop at `break` after executing `reword c1`, `squash c2`, `fixup c3`, `drop c4`, `exec check-step-1`.
        assert!(res1.stopped);
        assert_eq!(rebase_stop_reason(&r.repo).unwrap(), Some(RebaseStopReason::Break));
        let mid_commit = load_commit(&r.odb, &r.head_oid()).unwrap();
        assert_eq!(mid_commit.subject(), "combined 1+2 (3 fixed up)");
        assert_eq!(mid_commit.author().name(), "Alice");
        assert_eq!(r.read_file("a.txt"), "a1\n");
        assert_eq!(r.read_file("b.txt"), "b1\n");
        assert_eq!(r.read_file("c.txt"), "c1\n");
        assert!(!r.root.join("d.txt").exists()); // c4 was dropped!

        // Continue past `break`: runs `pick c5`, `fixup -C c6`, and stops at `edit c7`.
        let res2 = rebase_continue_with_callbacks(&r.repo, &r.odb, &r.refs, &mut r.index, &mut cb).unwrap();
        assert!(res2.stopped);
        assert_eq!(
            rebase_stop_reason(&r.repo).unwrap(),
            Some(RebaseStopReason::Edit { commit: c7 })
        );
        // Verify parent of c7 is the `pick c5 + fixup -C c6` commit whose message became c6's!
        let c7_cur = load_commit(&r.odb, &r.head_oid()).unwrap();
        let c56 = load_commit(&r.odb, &c7_cur.parents()[0]).unwrap();
        assert_eq!(c56.subject(), "commit 6 edit me");
        assert_eq!(r.read_file("e.txt"), "e1\n");
        assert_eq!(r.read_file("f.txt"), "f1\n");

        // Stage an edit to g.txt during `edit` stop and continue -> amends c7, then hits `exec fail-here`!
        r.resolve_and_stage("g.txt", "g1-amended\n");
        let res3 = rebase_continue_with_callbacks(&r.repo, &r.odb, &r.refs, &mut r.index, &mut cb).unwrap();
        assert!(res3.stopped);
        assert_eq!(
            rebase_stop_reason(&r.repo).unwrap(),
            Some(RebaseStopReason::Exec {
                command: "fail-here".to_string()
            })
        );
        assert_eq!(r.read_file("g.txt"), "g1-amended\n");

        // Continue past failed `exec` -> finishes cleanly!
        let res4 = rebase_continue_with_callbacks(&r.repo, &r.odb, &r.refs, &mut r.index, &mut cb).unwrap();
        assert!(!res4.stopped);
        drop(cb);
        assert_eq!(exec_log, vec!["check-step-1", "fail-here"]);

        let final_head = res4.head.unwrap();
        assert_eq!(r.branch_oid("feat"), final_head);
        assert_eq!(
            r.history_subjects(final_head),
            vec![
                "commit 7 reword",
                "commit 6 edit me",
                "combined 1+2 (3 fixed up)",
                "base",
            ]
        );
        assert_eq!(r.read_file("g.txt"), "g1-amended\n");

        // Also test `exec` without ANY exec_hook callback -> stops with RebaseStopReason::Exec!
        let head_before = r.head_oid();
        let mut cb_no_exec = RebaseCallbacks::new()
            .with_todo_editor(move |t| Ok(format!("exec my-check\n{}", t)));
        let res_no_exec = rebase_with_callbacks(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(base),
                interactive: true,
                ..Default::default()
            },
            &mut cb_no_exec,
        )
        .unwrap();
        assert!(res_no_exec.stopped);
        assert_eq!(
            rebase_stop_reason(&r.repo).unwrap(),
            Some(RebaseStopReason::Exec {
                command: "my-check".to_string()
            })
        );
        rebase_abort(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap();
        assert_eq!(r.head_oid(), head_before);
    }

    #[test]
    fn autosquash_single_multiple_chained_and_hash_prefix() {
        let mut r = TestRepo::new("autosquash");
        let base = r.commit_files(&[("a.txt", "0\n")], "base");
        r.checkout_new_branch("feat");

        let c1 = r.commit_files(&[("a.txt", "1\n")], "first feature");
        let c1_short = c1.to_hex()[..7].to_string();
        let c2 = r.commit_files(&[("b.txt", "1\n")], "second feature");
        let c3 = r.commit_files(&[("a.txt", "2\n")], "fixup! first feature");
        let c4 = r.commit_files(&[("a.txt", "3\n")], "fixup! fixup! first feature");
        let c5 = r.commit_files(
            &[("a.txt", "4\n")],
            &format!("amend! {}\n\nfirst feature amended\n\nDetailed body", c1_short),
        );
        let c6 = r.commit_files(&[("b.txt", "2\n")], "squash! second");

        let mut captured_todo = String::new();
        let mut captured_draft = String::new();
        let mut cb = RebaseCallbacks::new()
            .with_todo_editor(|todo| {
                captured_todo = todo.to_string();
                Ok(todo.to_string())
            })
            .with_message_editor(|draft| {
                captured_draft = draft.to_string();
                // Keep clean combined message for squash! second.
                Ok(strip_merge_msg_comments(draft, '#'))
            });

        let res = rebase_with_callbacks(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(base),
                interactive: true,
                autosquash: true,
                ..Default::default()
            },
            &mut cb,
        )
        .unwrap();
        drop(cb);
        assert!(!res.stopped);

        // Verify exact reordered todo structure:
        // pick c1 -> fixup c3 -> fixup c4 -> fixup -C c5 -> pick c2 -> squash c6
        let lines: Vec<&str> = captured_todo.lines().collect();
        assert_eq!(lines.len(), 6);
        let short = |oid: &ObjectId| abbreviate_object(&r.odb, oid, DEFAULT_ABBREV_LEN);
        assert!(lines[0].starts_with(&format!("pick {}", short(&c1))));
        assert!(lines[1].starts_with(&format!("fixup {}", short(&c3))));
        assert!(lines[2].starts_with(&format!("fixup {}", short(&c4))));
        assert!(lines[3].starts_with(&format!("fixup -C {}", short(&c5))));
        assert!(lines[4].starts_with(&format!("pick {}", short(&c2))));
        assert!(lines[5].starts_with(&format!("squash {}", short(&c6))));

        // Verify final history has only 2 squashed commits on top of base!
        let tip = res.head.unwrap();
        let new_c2 = load_commit(&r.odb, &tip).unwrap();
        let new_c1 = load_commit(&r.odb, &new_c2.parents()[0]).unwrap();
        assert_eq!(new_c1.parents(), &[base]);
        assert_eq!(new_c1.message(), "first feature amended\n\nDetailed body\n");
        // Git comments out the `squash! <subject>` directive in the editor draft and drops it
        // from the clean message, leaving only the target pick's message (`t3437`).
        assert!(captured_draft.contains("# squash! second"));
        assert_eq!(new_c2.message(), "second feature\n");
        assert_eq!(r.read_file("a.txt"), "4\n");
        assert_eq!(r.read_file("b.txt"), "2\n");
    }

    #[test]
    fn skip_conflicting_squash_rolls_back_absorbed_message() {
        let mut r = TestRepo::new("skip-squash");
        let _base = r.commit_files(&[("f.txt", "base\n")], "base");
        r.checkout_new_branch("feat");
        let c1 = r.commit_files(&[("a.txt", "1\n")], "feat 1");
        let c2 = r.commit_files(&[("f.txt", "feat2\n")], "feat 2");
        r.checkout_branch("main");
        let m1 = r.commit_files(&[("f.txt", "main1\n")], "main 1");
        r.checkout_branch("feat");

        let todo = format!("pick {}\nsquash {}\n", c1.to_hex(), c2.to_hex());
        let mut cb = RebaseCallbacks::new().with_todo_editor(move |_| Ok(todo.clone()));
        let res = rebase_with_callbacks(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(m1),
                interactive: true,
                ..Default::default()
            },
            &mut cb,
        )
        .unwrap();
        assert!(res.stopped);
        drop(cb);

        // `--skip` must roll the absorbed squash segment back out of the chain and must not
        // invoke the message editor (Git 2.39.5 completes with the preceding pick's message).
        let mut skip_cb = RebaseCallbacks::new()
            .with_message_editor(|_| Err(Error::Refused("editor must not run".to_string())));
        let skipped =
            rebase_skip_with_callbacks(&r.repo, &r.odb, &r.refs, &mut r.index, &mut skip_cb)
                .unwrap();
        assert!(!skipped.stopped);
        let tip = skipped.head.unwrap();
        assert_eq!(r.history_subjects(tip), vec!["feat 1", "main 1", "base"]);
        assert_eq!(load_commit(&r.odb, &tip).unwrap().message(), "feat 1\n");
    }

    #[test]
    fn rebase_merges_replays_merge_dag_with_label_reset_merge() {
        let mut r = TestRepo::new("rebase-merges");
        let base = r.commit_files(&[("base.txt", "base\n")], "base");

        // Build a branch `work` with a real merge DAG on top of `base`:
        // base -> side1 (side branch)
        // base -> main1 (work branch)
        // merge(main1, side1) -> after
        r.checkout_new_branch("side");
        let side1 = r.commit_files(&[("side.txt", "side1\n")], "side 1");

        r.checkout_branch("main");
        r.checkout_new_branch("work");
        let _main1 = r.commit_files(&[("work.txt", "work1\n")], "work 1");
        let _m = r.commit_merge(
            side1,
            &[("side.txt", "side1\n"), ("work.txt", "work1\n")],
            "Merge branch 'side'",
        );
        let _after = r.commit_files(&[("after.txt", "after\n")], "after merge");

        // Advance `main` with a new commit `onto`.
        r.checkout_branch("main");
        let onto = r.commit_files(&[("onto.txt", "onto\n")], "new base on main");

        // Rebase `work` onto `onto` with `--rebase-merges`!
        r.checkout_branch("work");
        let res = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(base),
                onto: Some(onto),
                rebase_merges: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!res.stopped);
        let new_tip = res.head.unwrap();
        assert_eq!(r.branch_oid("work"), new_tip);

        // Verify temporary `refs/rewritten/*` labels were cleaned up.
        assert!(r.refs.list(REWRITTEN_REF_PREFIX).unwrap().is_empty());

        // Verify DAG topology: new_tip ("after merge") -> new_merge (2 parents!)
        let c_after = load_commit(&r.odb, &new_tip).unwrap();
        assert_eq!(c_after.subject(), "after merge");
        assert_eq!(c_after.parents().len(), 1);

        let c_merge = load_commit(&r.odb, &c_after.parents()[0]).unwrap();
        assert_eq!(c_merge.subject(), "Merge branch 'side'");
        assert_eq!(c_merge.parents().len(), 2);

        let p1 = load_commit(&r.odb, &c_merge.parents()[0]).unwrap();
        let p2 = load_commit(&r.odb, &c_merge.parents()[1]).unwrap();
        assert_eq!(p1.subject(), "work 1");
        assert_eq!(p2.subject(), "side 1");
        assert_eq!(p1.parents(), &[onto]);
        assert_eq!(p2.parents(), &[onto]);

        // All files from onto + work + side + after exist in worktree.
        assert_eq!(r.read_file("onto.txt"), "onto\n");
        assert_eq!(r.read_file("work.txt"), "work1\n");
        assert_eq!(r.read_file("side.txt"), "side1\n");
        assert_eq!(r.read_file("after.txt"), "after\n");

        // Also test `--root --rebase-merges` on the same DAG!
        let res_root = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                root: true,
                rebase_merges: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!res_root.stopped);
        let root_tip = res_root.head.unwrap();
        let rc_after = load_commit(&r.odb, &root_tip).unwrap();
        let rc_merge = load_commit(&r.odb, &rc_after.parents()[0]).unwrap();
        assert_eq!(rc_merge.parents().len(), 2);
        assert_eq!(rc_merge.subject(), "Merge branch 'side'");
    }

    #[test]
    fn update_refs_updates_in_range_branches_on_finish_and_leaves_untouched_on_abort() {
        let mut r = TestRepo::new("update-refs");
        let _base = r.commit_files(&[("base.txt", "0\n")], "base");

        // Stacked branches: main -> b1 (c1) -> b2 (c2) -> b3 (c3)
        r.checkout_new_branch("b1");
        let orig_b1 = r.commit_files(&[("b1.txt", "1\n")], "c1");
        r.checkout_new_branch("b2");
        let orig_b2 = r.commit_files(&[("b2.txt", "2\n")], "c2");
        r.checkout_new_branch("b3");
        let orig_b3 = r.commit_files(&[("b3.txt", "3\n")], "c3");

        r.checkout_branch("main");
        let main_tip = r.commit_files(&[("main.txt", "m\n")], "main update");

        // 1. Start interactive rebase with `--update-refs` and pause on `break` after c2, then `--abort`:
        //    Verify b1, b2, b3 are NEVER modified mid-rebase or after abort!
        r.checkout_branch("b3");
        let mut cb_break = RebaseCallbacks::new()
            .with_todo_editor(|todo| Ok(format!("{}break\n", todo)));
        let paused = rebase_with_callbacks(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(main_tip),
                interactive: true,
                update_refs: true,
                ..Default::default()
            },
            &mut cb_break,
        )
        .unwrap();
        assert!(paused.stopped);
        assert_eq!(r.branch_oid("b1"), orig_b1);
        assert_eq!(r.branch_oid("b2"), orig_b2);
        assert_eq!(r.branch_oid("b3"), orig_b3);

        rebase_abort(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap();
        assert_eq!(r.branch_oid("b1"), orig_b1);
        assert_eq!(r.branch_oid("b2"), orig_b2);
        assert_eq!(r.branch_oid("b3"), orig_b3);
        assert_eq!(r.refs.read_head().unwrap().refname(), Some("refs/heads/b3"));

        // 2. Now run `--update-refs` to completion -> b1, b2, and b3 ALL update atomically!
        let res = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(main_tip),
                update_refs: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!res.stopped);
        let new_b3 = res.head.unwrap();
        let new_b2 = r.branch_oid("b2");
        let new_b1 = r.branch_oid("b1");

        assert_ne!(new_b1, orig_b1);
        assert_ne!(new_b2, orig_b2);
        assert_ne!(new_b3, orig_b3);
        assert_eq!(r.branch_oid("b3"), new_b3);

        // Verify ancestry chain: new_b3 -> new_b2 -> new_b1 -> main_tip.
        assert_eq!(load_commit(&r.odb, &new_b3).unwrap().parents(), &[new_b2]);
        assert_eq!(load_commit(&r.odb, &new_b2).unwrap().parents(), &[new_b1]);
        assert_eq!(load_commit(&r.odb, &new_b1).unwrap().parents(), &[main_tip]);
        assert!(res
            .messages
            .iter()
            .any(|m| m.contains("Updated the following refs with --update-refs:")
                && m.contains("refs/heads/b1")
                && m.contains("refs/heads/b2")));
        assert!(r
            .refs
            .reflog("refs/heads/b1")
            .unwrap()
            .last()
            .unwrap()
            .message()
            .contains("rewritten during rebase"));
    }

    #[test]
    fn conflict_resolve_continue_skip_abort_quit_and_edit_todo() {
        let mut r = TestRepo::new("conflict-lifecycle");
        let _base = r.commit_files(&[("f.txt", "base\n")], "base");

        r.checkout_new_branch("feat");
        let c1 = r.commit_files(&[("f.txt", "feat-1\n")], "feat 1");
        let c2 = r.commit_files(&[("g.txt", "feat-2\n")], "feat 2");
        let c3 = r.commit_files(&[("h.txt", "feat-3\n")], "feat 3");

        r.checkout_branch("main");
        let m1 = r.commit_files(&[("f.txt", "main-1\n")], "main 1");

        // --- A. Conflict -> refuse continue while unmerged -> resolve -> --continue ---
        r.checkout_branch("feat");
        let res = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(m1),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(res.stopped);
        assert!(RebaseMergeState::exists(r.repo.git_dir()));
        assert_eq!(
            RebaseMergeState::read_stopped_sha(r.repo.git_dir()).unwrap(),
            Some(c1)
        );
        assert_eq!(
            read_pseudoref(r.repo.git_dir(), "REBASE_HEAD").unwrap(),
            Some(c1)
        );
        assert_eq!(read_orig_head(r.repo.git_dir()).unwrap(), Some(c3));
        assert!(matches!(
            rebase_stop_reason(&r.repo).unwrap(),
            Some(RebaseStopReason::Conflict { commit: Some(cid), .. }) if cid == c1
        ));
        assert!(r.read_file("f.txt").contains("<<<<<<<"));

        // Continuing before resolving MUST fail with Error::Conflicts.
        let err = rebase_continue(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap_err();
        assert!(err.is_conflicts());

        // Resolve conflict, stage, and --continue -> completes cleanly!
        r.resolve_and_stage("f.txt", "resolved\n");
        let cont = rebase_continue(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap();
        assert!(!cont.stopped);
        assert!(!RebaseMergeState::exists(r.repo.git_dir()));
        assert_eq!(
            r.history_subjects(cont.head.unwrap()),
            vec!["feat 3", "feat 2", "feat 1", "main 1", "base"]
        );
        assert_eq!(r.read_file("f.txt"), "resolved\n");
        assert_eq!(r.read_file("g.txt"), "feat-2\n");
        assert_eq!(r.read_file("h.txt"), "feat-3\n");

        // Reset `feat` back to `c3` for `--skip`, `--abort`, `--quit`, and `--edit-todo` tests.
        reset(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &ResetOptions {
                kind: ResetKind::Hard,
                target: Some(c3),
                pathspec: None,
                record_orig_head: false,
            },
        )
        .unwrap();

        // --- B. Conflict -> --skip ---
        let res_s = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(m1),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(res_s.stopped);
        let skipped = rebase_skip(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap();
        assert!(!skipped.stopped);
        assert_eq!(
            r.history_subjects(skipped.head.unwrap()),
            vec!["feat 3", "feat 2", "main 1", "base"]
        );
        assert_eq!(r.read_file("f.txt"), "main-1\n");

        // Reset `feat` back to `c3`.
        reset(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &ResetOptions {
                kind: ResetKind::Hard,
                target: Some(c3),
                pathspec: None,
                record_orig_head: false,
            },
        )
        .unwrap();

        // --- C. Conflict -> --edit-todo (drop c2 using short hash, keep c3) -> --skip c1 ---
        let res_e = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(m1),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(res_e.stopped);
        let new_todo = format!("drop {} feat 2\npick {} feat 3\n", &c2.to_hex()[..7], &c3.to_hex()[..7]);
        let edited_items = rebase_edit_todo(&r.repo, &r.odb, &new_todo).unwrap();
        assert_eq!(edited_items.len(), 2);
        assert_eq!(edited_items[0].commit, Some(c2));
        let done_edit = rebase_skip(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap();
        assert!(!done_edit.stopped);
        assert_eq!(
            r.history_subjects(done_edit.head.unwrap()),
            vec!["feat 3", "main 1", "base"]
        );
        assert!(!r.root.join("g.txt").exists());
        assert_eq!(r.read_file("h.txt"), "feat-3\n");

        // Reset `feat` back to `c3`.
        reset(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &ResetOptions {
                kind: ResetKind::Hard,
                target: Some(c3),
                pathspec: None,
                record_orig_head: false,
            },
        )
        .unwrap();

        // --- D. Conflict -> --abort restores exact pre-rebase branch & worktree ---
        let res_a = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(m1),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(res_a.stopped);
        let aborted = rebase_abort(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap();
        assert!(!aborted.stopped);
        assert_eq!(aborted.head, Some(c3));
        assert_eq!(r.branch_oid("feat"), c3);
        assert_eq!(r.refs.read_head().unwrap().refname(), Some("refs/heads/feat"));
        assert!(!RebaseMergeState::exists(r.repo.git_dir()));
        assert_eq!(r.read_file("f.txt"), "feat-1\n");

        // --- E. Conflict -> --quit removes state without restoring HEAD/worktree ---
        let res_q = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(m1),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(res_q.stopped);
        let detached_oid = r.head_oid();
        assert_eq!(detached_oid, m1);
        let quit = rebase_quit(&r.repo).unwrap();
        assert!(!quit.stopped);
        assert!(!RebaseMergeState::exists(r.repo.git_dir()));
        // Still detached at `m1`, and `feat` branch untouched at `c3`.
        assert_eq!(r.head_oid(), m1);
        assert_eq!(r.refs.read_head().unwrap().refname(), None);
        assert_eq!(r.branch_oid("feat"), c3);
    }

    #[test]
    fn signoff_detached_head_dirty_worktree_and_no_session_errors() {
        let mut r = TestRepo::new("misc-guards");
        let _base = r.commit_files(&[("a.txt", "0\n")], "base");
        r.checkout_new_branch("feat");
        let f1 = r.commit_files(&[("f.txt", "1\n")], "feat 1");
        r.checkout_branch("main");
        let m1 = r.commit_files(&[("m.txt", "m\n")], "main 1");

        // No-session errors for all control commands.
        assert!(rebase_continue(&r.repo, &r.odb, &r.refs, &mut r.index).is_err());
        assert!(rebase_abort(&r.repo, &r.odb, &r.refs, &mut r.index).is_err());
        assert!(rebase_skip(&r.repo, &r.odb, &r.refs, &mut r.index).is_err());
        assert!(rebase_quit(&r.repo).is_err());
        assert!(rebase_edit_todo(&r.repo, &r.odb, "noop\n").is_err());

        // Dirty worktree refusal leaves no state dir.
        r.checkout_branch("feat");
        std::fs::write(r.root.join("f.txt"), b"dirty\n").unwrap();
        let err = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(m1),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("unstaged changes"));
        assert!(!RebaseMergeState::exists(r.repo.git_dir()));

        // Restore clean file, detach HEAD at f1, and rebase with `--signoff`.
        std::fs::write(r.root.join("f.txt"), b"1\n").unwrap();
        r.refs
            .update_no_deref(&RefName::from_raw("HEAD"), &f1, None, Some("detach"))
            .unwrap();
        let res = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(m1),
                signoff: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!res.stopped);
        assert_eq!(r.refs.read_head().unwrap().refname(), None); // still detached!
        let new_commit = load_commit(&r.odb, &res.head.unwrap()).unwrap();
        assert!(new_commit
            .message()
            .contains("Signed-off-by: Test User <test@example.com>"));
    }

    #[test]
    fn non_linear_up_to_date_linearizes_and_force_still_skips_upstream_patch_id() {
        let mut r = TestRepo::new("nonlinear-and-force-pid");
        let base = r.commit_files(&[("a.txt", "0\n")], "base");

        // 1. Merge commit on top of `main`: `main` IS an ancestor of `feat`, yet `rebase main`
        //    MUST linearize (NOT say "up to date"), matching Git 2.39.5.
        r.checkout_new_branch("side");
        let side = r.commit_files(&[("s.txt", "side\n")], "side commit");
        r.checkout_branch("main");
        r.checkout_new_branch("feat");
        let _f1 = r.commit_files(&[("f.txt", "feat\n")], "feat 1");
        let merge_oid = r.commit_merge(
            side,
            &[("s.txt", "side\n"), ("f.txt", "feat\n")],
            "Merge branch 'side'",
        );

        let res = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(base),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!res.stopped);
        let lin_tip = res.head.unwrap();
        assert_ne!(lin_tip, merge_oid);
        let lin_c = load_commit(&r.odb, &lin_tip).unwrap();
        assert_eq!(lin_c.parents().len(), 1);
        assert_eq!(r.history_subjects(lin_tip).len(), 3); // base + feat 1 + side commit

        // 2. `--force-rebase` + `--update-refs`: commit with upstream patch-id is still
        //    skipped, and a branch pointing at that skipped commit is left untouched!
        r.checkout_branch("main");
        r.checkout_new_branch("topic");
        let orig_mid = r.commit_files(&[("dup.txt", "dup\n")], "local dup");
        r.refs
            .update_no_deref(&RefName::new("refs/heads/mid").unwrap(), &orig_mid, None, None)
            .unwrap();
        let _extra = r.commit_files(&[("extra.txt", "ex\n")], "topic extra");

        r.checkout_branch("main");
        let main_dup = r.commit_files(&[("dup.txt", "dup\n")], "upstream dup");

        r.checkout_branch("topic");
        let res_f = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(main_dup),
                force: true,
                update_refs: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!res_f.stopped);
        assert_eq!(
            r.history_subjects(res_f.head.unwrap()),
            vec!["topic extra", "upstream dup", "base"]
        );
        // `mid` pointed at the skipped commit -> left untouched, matching Git 2.39.5.
        assert_eq!(r.branch_oid("mid"), orig_mid);
    }

    #[test]
    fn fixup_c_without_editor_reword_into_squash_and_squash_conflict_continue() {
        let mut r = TestRepo::new("fixup-c-reword-squash-conflict");
        let base = r.commit_files(&[("f.txt", "base\n")], "base");

        // 1. `fixup -c` without message_editor pauses with RebaseStopReason::Reword,
        //    and editing MERGE_MSG + rebase_continue finishes with the new message.
        r.checkout_new_branch("b1");
        let c1 = r.commit_files(&[("a.txt", "1\n")], "first");
        let c2 = r.commit_files(&[("a.txt", "2\n")], "amend! first\n\nreplacement draft");
        let todo1 = format!("pick {} first\nfixup -c {} second\n", c1.to_hex(), c2.to_hex());
        let mut cb1 = RebaseCallbacks::new().with_todo_editor(move |_| Ok(todo1.clone()));
        let stop1 = rebase_with_callbacks(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(base),
                interactive: true,
                ..Default::default()
            },
            &mut cb1,
        )
        .unwrap();
        assert!(stop1.stopped);
        assert_eq!(
            rebase_stop_reason(&r.repo).unwrap(),
            Some(RebaseStopReason::Reword { commit: Some(c2) })
        );
        write_merge_msg(r.repo.git_dir(), "final fixup -c message\n").unwrap();
        let done1 = rebase_continue(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap();
        assert!(!done1.stopped);
        assert_eq!(
            load_commit(&r.odb, &done1.head.unwrap()).unwrap().message(),
            "final fixup -c message\n"
        );

        // 2. `reword` without editor followed by `squash`: reworded message MUST propagate
        //    into the squash combination!
        r.checkout_branch("main");
        r.checkout_new_branch("b2");
        let d1 = r.commit_files(&[("x.txt", "1\n")], "orig d1");
        let d2 = r.commit_files(&[("y.txt", "2\n")], "d2 squash me");
        let todo2 = format!("reword {} orig d1\nsquash {} d2 squash me\n", d1.to_hex(), d2.to_hex());
        let mut cb2 = RebaseCallbacks::new().with_todo_editor(move |_| Ok(todo2.clone()));
        let stop2 = rebase_with_callbacks(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(base),
                interactive: true,
                ..Default::default()
            },
            &mut cb2,
        )
        .unwrap();
        assert!(stop2.stopped);
        assert_eq!(
            rebase_stop_reason(&r.repo).unwrap(),
            Some(RebaseStopReason::Reword { commit: Some(d1) })
        );
        write_merge_msg(r.repo.git_dir(), "REWORDED d1\n").unwrap();
        let done2 = rebase_continue(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap();
        assert!(!done2.stopped);
        let sq_msg = load_commit(&r.odb, &done2.head.unwrap())
            .unwrap()
            .message()
            .to_string();
        assert!(sq_msg.contains("REWORDED d1"), "got: {:?}", sq_msg);
        assert!(sq_msg.contains("d2 squash me"), "got: {:?}", sq_msg);
        assert!(!sq_msg.contains("orig d1"), "got: {:?}", sq_msg);

        // 3. Conflict during `squash` -> resolve -> `rebase_continue` folds cleanly!
        r.checkout_branch("main");
        r.checkout_new_branch("b3");
        let e1 = r.commit_files(&[("f.txt", "v1\n")], "e1");
        let e2 = r.commit_files(&[("f.txt", "v2\n")], "e2");
        let e3 = r.commit_files(&[("f.txt", "v3\n")], "e3");
        // Drop e2 and squash e3 onto e1 -> e3's patch (v2->v3) conflicts with v1!
        let todo3 = format!(
            "pick {} e1\ndrop {} e2\nsquash {} e3\n",
            e1.to_hex(),
            e2.to_hex(),
            e3.to_hex()
        );
        let mut cb3 = RebaseCallbacks::new().with_todo_editor(move |_| Ok(todo3.clone()));
        let stop3 = rebase_with_callbacks(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(base),
                interactive: true,
                ..Default::default()
            },
            &mut cb3,
        )
        .unwrap();
        assert!(stop3.stopped);
        assert!(matches!(
            rebase_stop_reason(&r.repo).unwrap(),
            Some(RebaseStopReason::Conflict { commit: Some(c), .. }) if c == e3
        ));
        r.resolve_and_stage("f.txt", "v1+v3\n");
        let mut cb3_cont = RebaseCallbacks::new()
            .with_message_editor(|_| Ok("squashed e1+e3 after conflict\n".to_string()));
        let done3 =
            rebase_continue_with_callbacks(&r.repo, &r.odb, &r.refs, &mut r.index, &mut cb3_cont)
                .unwrap();
        assert!(!done3.stopped);
        assert_eq!(r.read_file("f.txt"), "v1+v3\n");
        assert_eq!(
            r.history_subjects(done3.head.unwrap()),
            vec!["squashed e1+e3 after conflict", "base"]
        );
    }

    #[test]
    fn generated_todo_uses_abbreviated_oids_and_empty_annotation() {
        let mut r = TestRepo::new("todo-abbrev-empty");
        let base = r.commit_files(&[("a.txt", "0\n")], "base");
        let empty = r.commit_files(&[], "fixup! self-cycle");
        let rname = RefName::new("refs/heads/self-cycle").unwrap();
        r.refs
            .update_no_deref(&rname, &empty, None, Some("branch: self-cycle"))
            .unwrap();

        let base_commit = load_commit(&r.odb, &base).unwrap();
        let base_item = todo_pick_item(
            &r.odb,
            base,
            &base_commit.subject(),
            DEFAULT_ABBREV_LEN,
            commit_is_empty(&r.odb, &base).unwrap(),
        );
        assert_eq!(
            format_todo(&[base_item]),
            format!("pick {} base\n", abbreviate_object(&r.odb, &base, 7))
        );

        let empty_commit = load_commit(&r.odb, &empty).unwrap();
        let empty_item = todo_pick_item(
            &r.odb,
            empty,
            &empty_commit.subject(),
            DEFAULT_ABBREV_LEN,
            commit_is_empty(&r.odb, &empty).unwrap(),
        );
        let text = format_todo(&[empty_item]);
        assert_eq!(
            text,
            format!(
                "pick {} fixup! self-cycle # empty\n",
                abbreviate_object(&r.odb, &empty, 7)
            )
        );
        assert!(!text.contains(&empty.to_hex()));
    }

    #[test]
    fn autosquash_rewrite_uses_abbreviated_oids_and_marks_empty_fixups() {
        let mut r = TestRepo::new("autosquash-abbrev-empty");
        let first = r.commit_files(&[("a.txt", "0\n")], "first");
        let empty_fix = r.commit_files(&[], "fixup! first");
        let first_item = todo_pick_item(
            &r.odb,
            first,
            "first",
            DEFAULT_ABBREV_LEN,
            commit_is_empty(&r.odb, &first).unwrap(),
        );
        let items = vec![first_item, TodoItem::pick(empty_fix, "fixup! first")];

        let rewritten = apply_autosquash_with_abbrev(&r.odb, items, DEFAULT_ABBREV_LEN).unwrap();
        let text = format_todo(&rewritten);
        assert_eq!(
            text,
            format!(
                "pick {} first\nfixup {} fixup! first # empty\n",
                abbreviate_object(&r.odb, &first, 7),
                abbreviate_object(&r.odb, &empty_fix, 7)
            )
        );
        assert!(!text.contains(&first.to_hex()));
        assert!(!text.contains(&empty_fix.to_hex()));
    }

    #[test]
    fn autosquash_self_cycle_branch_ref_stays_pick_and_marks_empty() {
        use std::cell::RefCell;
        use std::rc::Rc;

        let mut r = TestRepo::new("autosquash-self-cycle-branch");
        let first = r.commit_files(&[("a.txt", "0\n")], "first commit");
        let second = r.commit_files(&[("b.txt", "0\n")], "second commit");
        let cycle = r.commit_files(&[], "fixup! self-cycle");
        let rname = RefName::new("refs/heads/self-cycle").unwrap();
        r.refs
            .update_no_deref(&rname, &cycle, None, Some("branch: self-cycle"))
            .unwrap();

        let captured = Rc::new(RefCell::new(String::new()));
        let cap = Rc::clone(&captured);
        let mut cb = RebaseCallbacks::new().with_todo_editor(move |todo| {
            *cap.borrow_mut() = todo.to_string();
            Ok(String::new())
        });
        let res = rebase_with_callbacks(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(first),
                interactive: true,
                autosquash: true,
                ..Default::default()
            },
            &mut cb,
        )
        .unwrap();
        assert!(!res.stopped);

        let expected = format!(
            "pick {} second commit\npick {} fixup! self-cycle # empty\n",
            abbreviate_object(&r.odb, &second, 7),
            abbreviate_object(&r.odb, &cycle, 7)
        );
        assert_eq!(*captured.borrow(), expected);
    }

    #[test]
    fn autosquash_exact_vs_prefix_and_rebase_merges_external_parent_and_merge_c() {
        let mut r = TestRepo::new("autosquash-exact-and-merge-ext");
        let base = r.commit_files(&[("a.txt", "0\n")], "base");

        // 1. Exact subject match beats earlier prefix match (`foo` over `foo bar`),
        //    and earliest exact match beats later exact match.
        r.checkout_new_branch("asq");
        let p_foobar = r.commit_files(&[("1.txt", "1\n")], "foo bar");
        let p_foo1 = r.commit_files(&[("2.txt", "1\n")], "foo");
        let p_foo2 = r.commit_files(&[("3.txt", "1\n")], "foo");
        let p_fix = r.commit_files(&[("2.txt", "2\n")], "fixup! foo");
        let items = vec![
            TodoItem::pick(p_foobar, "foo bar"),
            TodoItem::pick(p_foo1, "foo"),
            TodoItem::pick(p_foo2, "foo"),
            TodoItem::pick(p_fix, "fixup! foo"),
        ];
        let reordered = apply_autosquash(&r.odb, items).unwrap();
        assert_eq!(reordered[0].commit, Some(p_foobar));
        assert_eq!(reordered[1].commit, Some(p_foo1));
        assert_eq!(reordered[2].commit, Some(p_fix));
        assert_eq!(reordered[2].command, TodoCommand::Fixup);
        assert_eq!(reordered[3].commit, Some(p_foo2));

        // 2. `--rebase-merges` with an external 2nd parent (an ancestor of `upstream`, so
        //    outside `upstream..work`, yet not in `--onto`) + `merge -c` rewording via callback!
        r.checkout_branch("main");
        r.checkout_new_branch("other");
        let other_onto = r.commit_files(&[("other.txt", "other\n")], "other onto");

        r.checkout_branch("main");
        r.checkout_new_branch("ext");
        let ext_tip = r.commit_files(&[("ext.txt", "ext\n")], "external commit");

        // `work` branches from `base`, adds `w1`, and merges `ext_tip`.
        r.checkout_branch("main");
        r.checkout_new_branch("work");
        let _w1 = r.commit_files(&[("w.txt", "w1\n")], "work 1");
        let _m_ext = r.commit_merge(
            ext_tip,
            &[("ext.txt", "ext\n"), ("w.txt", "w1\n")],
            "Merge branch 'ext'",
        );

        // Make `upstream` include `ext_tip` so `ext_tip` is OUTSIDE `upstream..work`.
        let upstream = ext_tip;

        let mut cb = RebaseCallbacks::new()
            .with_todo_editor(|todo| Ok(todo.replace("merge -C ", "merge -c ")))
            .with_message_editor(|_| Ok("Reworded merge with external parent\n".to_string()));
        let res = rebase_with_callbacks(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(upstream),
                onto: Some(other_onto),
                interactive: true,
                rebase_merges: true,
                ..Default::default()
            },
            &mut cb,
        )
        .unwrap();
        assert!(!res.stopped);
        let tip = res.head.unwrap();
        let m = load_commit(&r.odb, &tip).unwrap();
        assert_eq!(m.subject(), "Reworded merge with external parent");
        assert_eq!(m.parents().len(), 2);
        // External parent `ext_tip` MUST be preserved verbatim as 2nd parent!
        assert_eq!(m.parents()[1], ext_tip);
        assert_eq!(
            load_commit(&r.odb, &m.parents()[0]).unwrap().parents(),
            &[other_onto]
        );
        assert_eq!(r.read_file("ext.txt"), "ext\n");
        assert_eq!(r.read_file("other.txt"), "other\n");
        assert_eq!(r.read_file("w.txt"), "w1\n");
        let _ = base;
    }

    #[test]
    fn first_command_squash_and_fixup_refused_and_recoverable() {
        let mut r = TestRepo::new("first-cmd-squash-fixup-guard");
        let base = r.commit_files(&[("a.txt", "base\n")], "base");
        let c1 = r.commit_files(&[("b.txt", "c1\n")], "c1");
        let c2 = r.commit_files(&[("c.txt", "c2\n")], "c2");

        // All four squash-like commands as the very first actionable command MUST be refused
        // without amending `base`, leaving HEAD at `base` and `.git/rebase-merge/` paused.
        for (cmd_str, expected_verb) in [
            ("squash", "squash"),
            ("fixup", "fixup"),
            ("fixup -c", "fixup"),
            ("fixup -C", "fixup"),
        ] {
            let todo = format!("{} {} c1\npick {} c2\n", cmd_str, c1.to_hex(), c2.to_hex());
            let mut cb = RebaseCallbacks::new().with_todo_editor(move |_| Ok(todo.clone()));
            let err = rebase_with_callbacks(
                &r.repo,
                &r.odb,
                &r.refs,
                &mut r.index,
                &RebaseOptions {
                    upstream: Some(base),
                    interactive: true,
                    ..Default::default()
                },
                &mut cb,
            )
            .unwrap_err();
            let err_msg = format!("{}", err);
            assert!(
                err_msg.contains(&format!("cannot '{}' without a previous commit", expected_verb)),
                "cmd={}: unexpected error {}",
                cmd_str,
                err_msg
            );
            assert_eq!(r.refs.read_head().unwrap().id(), Some(base));
            assert!(RebaseMergeState::exists(r.repo.git_dir()));
            // Offending item was restored to the front of `git-rebase-todo`.
            let remaining = RebaseMergeState::read_todo(r.repo.git_dir()).unwrap();
            assert_eq!(remaining.len(), 2);
            assert_eq!(remaining[0].commit, Some(c1));

            // Abort restores the original branch cleanly.
            let aborted = rebase_abort(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap();
            assert!(!aborted.stopped);
            assert_eq!(r.refs.resolve("HEAD").unwrap(), Some(c2));
            assert!(!RebaseMergeState::exists(r.repo.git_dir()));
        }

        // Recovering via `rebase_edit_todo` (fixing `squash` -> `pick`) + `rebase_continue`.
        let todo = format!("squash {} c1\npick {} c2\n", c1.to_hex(), c2.to_hex());
        let mut cb = RebaseCallbacks::new().with_todo_editor(move |_| Ok(todo.clone()));
        assert!(rebase_with_callbacks(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(base),
                interactive: true,
                ..Default::default()
            },
            &mut cb,
        )
        .is_err());

        let repaired = format!("pick {} c1\npick {} c2\n", c1.to_hex(), c2.to_hex());
        rebase_edit_todo(&r.repo, &r.odb, &repaired).unwrap();
        let done = rebase_continue(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap();
        assert!(!done.stopped);
        assert_eq!(r.history_subjects(done.head.unwrap()), vec!["c2", "c1", "base"]);
        assert_eq!(r.read_file("a.txt"), "base\n");
        assert_eq!(r.read_file("b.txt"), "c1\n");
        assert_eq!(r.read_file("c.txt"), "c2\n");
    }

    #[test]
    fn untracked_collision_safety_start_fast_forward_df_and_ignored() {
        let mut r = TestRepo::new("untracked-collision-safety");
        let _base = r.commit_files(
            &[
                (".gitignore", "ignored.txt\n"),
                ("sub/.gitignore", "sub_ign.txt\n"),
                ("a.txt", "base\n"),
            ],
            "base",
        );

        // Branch `ff` stays at `base` (for fast-forward test).
        r.checkout_new_branch("ff");
        // Branch `feat` adds a commit on top of `base` (for regular rebase test).
        r.checkout_branch("main");
        r.checkout_new_branch("feat");
        let feat_tip = r.commit_files(&[("f.txt", "feat\n")], "feat");

        // Advance `main` with `m.txt`, `sub/deep.txt`, `as_file`, `ignored.txt`, `sub/sub_ign.txt`.
        r.checkout_branch("main");
        let main_tip = r.commit_files(
            &[
                ("m.txt", "main-m\n"),
                ("sub/deep.txt", "main-deep\n"),
                ("as_file", "main-as-file\n"),
                ("ignored.txt", "main-ignored\n"),
                ("sub/sub_ign.txt", "main-sub-ignored\n"),
            ],
            "main changes",
        );

        // 1. Direct untracked file collision on normal rebase start -> refused, no state left.
        r.checkout_branch("feat");
        std::fs::write(r.root.join("m.txt"), "precious-untracked\n").unwrap();
        let err = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(main_tip),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(
            format!("{}", err).contains("untracked working tree files would be overwritten"),
            "unexpected err: {}",
            err
        );
        assert_eq!(r.read_file("m.txt"), "precious-untracked\n");
        assert!(!RebaseMergeState::exists(r.repo.git_dir()));
        assert_eq!(r.refs.resolve("HEAD").unwrap(), Some(feat_tip));
        std::fs::remove_file(r.root.join("m.txt")).unwrap();

        // 2. Direct untracked file collision on fast-forward rebase -> refused, untouched.
        r.checkout_branch("ff");
        std::fs::write(r.root.join("m.txt"), "precious-ff\n").unwrap();
        let err_ff = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(main_tip),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(format!("{}", err_ff).contains("untracked working tree files would be overwritten"));
        assert_eq!(r.read_file("m.txt"), "precious-ff\n");
        assert!(!RebaseMergeState::exists(r.repo.git_dir()));
        std::fs::remove_file(r.root.join("m.txt")).unwrap();

        // 3. Directory-vs-file collision: untracked file inside dir `as_file/u.txt` obstructing
        //    target file `as_file` -> refused and preserved.
        r.checkout_branch("feat");
        std::fs::create_dir_all(r.root.join("as_file")).unwrap();
        std::fs::write(r.root.join("as_file/u.txt"), "nested-untracked\n").unwrap();
        let err_df = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(main_tip),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(format!("{}", err_df).contains("as_file/u.txt"));
        assert_eq!(r.read_file("as_file/u.txt"), "nested-untracked\n");
        assert!(!RebaseMergeState::exists(r.repo.git_dir()));
        std::fs::remove_dir_all(r.root.join("as_file")).unwrap();

        // 4. Ignored untracked files (matched by root `.gitignore` and nested `sub/.gitignore`)
        //    DO NOT block rebase and are cleanly replaced by `onto`'s tracked versions.
        std::fs::write(r.root.join("ignored.txt"), "local-ignored\n").unwrap();
        std::fs::write(r.root.join("sub/sub_ign.txt"), "local-sub-ignored\n").unwrap();
        let ok = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(main_tip),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!ok.stopped);
        assert_eq!(r.read_file("ignored.txt"), "main-ignored\n");
        assert_eq!(r.read_file("sub/sub_ign.txt"), "main-sub-ignored\n");
        assert_eq!(r.read_file("f.txt"), "feat\n");
    }

    #[test]
    fn onto_patch_id_checks_only_upstream_not_newbase() {
        let mut r = TestRepo::new("onto-patch-id-scope");
        let _base = r.commit_files(&[("a.txt", "1\n")], "base");

        // `onto_br` has commit X (`a.txt` -> "2\n") followed by X2 (`a.txt` -> "3\n").
        r.checkout_new_branch("onto_br");
        let _onto_x = r.commit_files(&[("a.txt", "2\n")], "X on onto");
        let onto_tip = r.commit_files(&[("a.txt", "3\n")], "X2 on onto");

        // `main` does NOT have X.
        r.checkout_branch("main");
        let main_tip = r.commit_files(&[("m.txt", "m\n")], "main commit");

        // `feat` has cherry-equivalent X (`a.txt` -> "2\n") + `f.txt`.
        r.checkout_branch("main");
        r.checkout_new_branch("feat");
        let _feat_x = r.commit_files(&[("a.txt", "2\n")], "X on feat");
        let _feat_y = r.commit_files(&[("f.txt", "f\n")], "feat Y");

        // `rebase --onto onto_br main` MUST check patch-ids strictly against `main` (upstream),
        // NOT `onto_br`, so `feat`'s X is replayed and conflicts against `onto_br`'s X2.
        let res = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(main_tip),
                onto: Some(onto_tip),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(res.stopped, "expected conflict replaying X onto onto_br");
        assert!(matches!(
            rebase_stop_reason(&r.repo).unwrap(),
            Some(RebaseStopReason::Conflict { .. })
        ));
        rebase_abort(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap();

        // Conversely, when `main` DOES contain cherry-equivalent X, `--onto onto_br main`
        // skips `feat`'s X and cleanly replays only `feat Y`!
        r.checkout_branch("main");
        let main_with_x = r.commit_files(&[("a.txt", "2\n")], "X on main");
        r.checkout_branch("feat");
        let res2 = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(main_with_x),
                onto: Some(onto_tip),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!res2.stopped);
        assert_eq!(
            r.history_subjects(res2.head.unwrap()),
            vec!["feat Y", "X2 on onto", "X on onto", "base"]
        );
    }

    #[test]
    fn fixup_c_chain_without_editor_pauses_and_signoff_on_conflict_continue() {
        let mut r = TestRepo::new("fixup-c-chain-and-signoff");
        let base = r.commit_files(&[("a.txt", "v0\n")], "base");

        // 1. `pick c1` -> `fixup -c c2` -> `fixup c3` without `message_editor` MUST pause
        //    with `RebaseStopReason::Reword` after `c3` finishes the chain.
        r.checkout_new_branch("b1");
        let c1 = r.commit_files(&[("a.txt", "v1\n")], "c1");
        let c2 = r.commit_files(&[("b.txt", "v2\n")], "c2 reword me");
        let c3 = r.commit_files(&[("c.txt", "v3\n")], "c3 quiet fixup");
        let todo1 = format!(
            "pick {} c1\nfixup -c {} c2 reword me\nfixup {} c3 quiet fixup\n",
            c1.to_hex(),
            c2.to_hex(),
            c3.to_hex()
        );
        let mut cb1 = RebaseCallbacks::new().with_todo_editor(move |_| Ok(todo1.clone()));
        let stop1 = rebase_with_callbacks(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(base),
                interactive: true,
                signoff: true,
                ..Default::default()
            },
            &mut cb1,
        )
        .unwrap();
        assert!(stop1.stopped);
        assert!(matches!(
            rebase_stop_reason(&r.repo).unwrap(),
            Some(RebaseStopReason::Reword { .. })
        ));
        write_merge_msg(r.repo.git_dir(), "reworded fixup-c chain\n").unwrap();
        let done1 = rebase_continue(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap();
        assert!(!done1.stopped);
        let msg1 = load_commit(&r.odb, &done1.head.unwrap())
            .unwrap()
            .message()
            .to_string();
        assert!(msg1.starts_with("reworded fixup-c chain\n"), "got: {:?}", msg1);
        assert!(msg1.contains("Signed-off-by: Test User <test@example.com>"), "got: {:?}", msg1);

        // 2. Conflict inside `fixup -c` with `signoff: true` and no `message_editor`:
        //    resolve -> continue -> pauses with `Reword` -> edit `MERGE_MSG` -> continue -> signed off!
        r.checkout_branch("main");
        r.checkout_new_branch("b2");
        let d1 = r.commit_files(&[("f.txt", "1\n")], "d1");
        let d2 = r.commit_files(&[("f.txt", "2\n")], "d2");
        let d3 = r.commit_files(&[("f.txt", "3\n")], "d3 fixup-c conflict");
        let todo2 = format!(
            "pick {} d1\ndrop {} d2\nfixup -c {} d3 fixup-c conflict\n",
            d1.to_hex(),
            d2.to_hex(),
            d3.to_hex()
        );
        let mut cb2 = RebaseCallbacks::new().with_todo_editor(move |_| Ok(todo2.clone()));
        let stop2 = rebase_with_callbacks(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(base),
                interactive: true,
                signoff: true,
                ..Default::default()
            },
            &mut cb2,
        )
        .unwrap();
        assert!(stop2.stopped);
        assert!(matches!(
            rebase_stop_reason(&r.repo).unwrap(),
            Some(RebaseStopReason::Conflict { .. })
        ));
        r.resolve_and_stage("f.txt", "1+3\n");
        let stop2_reword = rebase_continue(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap();
        assert!(stop2_reword.stopped);
        assert!(matches!(
            rebase_stop_reason(&r.repo).unwrap(),
            Some(RebaseStopReason::Reword { .. })
        ));
        write_merge_msg(r.repo.git_dir(), "resolved fixup-c msg\n").unwrap();
        let done2 = rebase_continue(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap();
        assert!(!done2.stopped);
        let msg2 = load_commit(&r.odb, &done2.head.unwrap())
            .unwrap()
            .message()
            .to_string();
        assert!(msg2.contains("resolved fixup-c msg"), "got: {:?}", msg2);
        assert!(msg2.contains("Signed-off-by: Test User <test@example.com>"), "got: {:?}", msg2);
    }

    #[test]
    fn manual_commit_after_conflict_with_keep_empty_no_duplicate() {
        let mut r = TestRepo::new("manual-commit-keep-empty");
        let _base = r.commit_files(&[("c.txt", "base\n")], "base");

        r.checkout_new_branch("feat");
        let _f1 = r.commit_files(&[("c.txt", "feat-1\n")], "feat 1");
        let _f2 = r.commit_files(&[("extra.txt", "feat-2\n")], "feat 2");

        r.checkout_branch("main");
        let main_tip = r.commit_files(&[("c.txt", "main-1\n")], "main 1");

        // 1. Conflict with `keep_empty: true`, user resolves AND manually commits on detached
        //    HEAD -> `rebase_continue` MUST NOT create a duplicate empty commit.
        r.checkout_branch("feat");
        let stop = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(main_tip),
                keep_empty: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(stop.stopped);

        r.resolve_and_stage("c.txt", "resolved-manually\n");
        let tree_id = r.index.write_tree_and_cache(&r.odb).unwrap();
        r.index
            .write(
                &r.repo.index_path(),
                &rgit_index_worktree::IndexWriteOptions::default(),
            )
            .unwrap();
        let cur_head = r.refs.read_head().unwrap().id().unwrap();
        let sig = r.next_sig("Test User", "test@example.com");
        let manual = Commit::new(
            tree_id,
            vec![cur_head],
            sig.clone(),
            sig,
            Vec::new(),
            "manually committed feat 1\n".to_string(),
        );
        let manual_oid = r.odb.write(ObjectKind::Commit, &manual.serialize()).unwrap();
        r.refs
            .update_no_deref(&RefName::from_raw("HEAD"), &manual_oid, None, Some("commit"))
            .unwrap();

        let done = rebase_continue(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap();
        assert!(!done.stopped);
        assert_eq!(
            r.history_subjects(done.head.unwrap()),
            vec!["feat 2", "manually committed feat 1", "main 1", "base"]
        );

        // 2. Without a manual commit (conflict resolved identically to HEAD, so 0 staged diff),
        //    `keep_empty: true` DOES still create the empty commit on `rebase_continue`.
        r.checkout_branch("main");
        r.checkout_new_branch("feat_empty");
        let _e1 = r.commit_files(&[("c.txt", "alt\n")], "alt change");
        r.checkout_branch("main");
        let main2 = r.commit_files(&[("c.txt", "main-2\n")], "main 2");
        r.checkout_branch("feat_empty");
        let stop2 = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(main2),
                keep_empty: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(stop2.stopped);
        // Resolve identically to HEAD (`main-2\n`) without committing manually.
        r.resolve_and_stage("c.txt", "main-2\n");
        let done2 = rebase_continue(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap();
        assert!(!done2.stopped);
        assert_eq!(
            r.history_subjects(done2.head.unwrap()),
            vec!["alt change", "main 2", "main 1", "base"]
        );
    }

    #[test]
    fn patch_id_stable_no_trailing_newline_and_binary_diffs() {
        // 1. No-trailing-newline diff (must skip `\ No newline at end of file` lines and match
        //    `/usr/bin/git 2.39.5 patch-id --stable`).
        let no_nl_diff = concat!(
            "diff --git a/nonl.txt b/nonl.txt\n",
            "new file mode 100644\n",
            "index 0000000..c57eff5\n",
            "--- /dev/null\n",
            "+++ b/nonl.txt\n",
            "@@ -0,0 +1 @@\n",
            "+hello\n",
            "\\ No newline at end of file\n",
        );
        let pid_nonl = compute_patch_id_from_diff(no_nl_diff.as_bytes()).unwrap();
        assert_eq!(pid_nonl.to_hex(), "c5ee7921118002ca0b61404fd3c065c24f835554");
        let with_nl_diff = no_nl_diff.replace("\\ No newline at end of file\n", "");
        assert_eq!(
            compute_patch_id_from_diff(with_nl_diff.as_bytes()).unwrap(),
            pid_nonl,
            "`\\ No newline at end of file` marker must be ignored by stable patch-id"
        );

        // 2. Binary diffs: include pre/post OIDs from `index <pre>..<post>` so two distinct
        //    binary edits to the same path NEVER collide, and match `git patch-id --stable`.
        let bin_diff_1 = concat!(
            "diff --git a/bin.dat b/bin.dat\n",
            "new file mode 100644\n",
            "index 0000000..eaf36c1\n",
            "Binary files /dev/null and b/bin.dat differ\n",
        );
        let bin_diff_2 = concat!(
            "diff --git a/bin.dat b/bin.dat\n",
            "new file mode 100644\n",
            "index 0000000..f75c32a\n",
            "Binary files /dev/null and b/bin.dat differ\n",
        );
        let pid_bin_1 = compute_patch_id_from_diff(bin_diff_1.as_bytes()).unwrap();
        let pid_bin_2 = compute_patch_id_from_diff(bin_diff_2.as_bytes()).unwrap();
        assert_ne!(pid_bin_1, pid_bin_2, "distinct binary diffs must not collide");

        // 3. Multi-file binary + text combinations verified byte-for-byte against
        //    `/usr/bin/git 2.39.5 patch-id --stable`:
        // 3a. bin + txt
        let bin_txt = concat!(
            "diff --git a/a.bin b/a.bin\n",
            "new file mode 100644\n",
            "index 0000000..eaf36c1\n",
            "Binary files /dev/null and b/a.bin differ\n",
            "diff --git a/z.txt b/z.txt\n",
            "index ce01362..3b18e51 100644\n",
            "--- a/z.txt\n",
            "+++ b/z.txt\n",
            "@@ -1 +1 @@\n",
            "-hello\n",
            "+hello world\n",
        );
        assert_eq!(
            compute_patch_id_from_diff(bin_txt.as_bytes()).unwrap().to_hex(),
            "67fb5db7cc0b3413404093422c55d86abacbdba5"
        );

        // 3b. bin + bin
        let bin_bin = concat!(
            "diff --git a/a.bin b/a.bin\n",
            "index eaf36c1..f75c32a 100644\n",
            "Binary files a/a.bin and b/a.bin differ\n",
            "diff --git a/b.bin b/b.bin\n",
            "new file mode 100644\n",
            "index 0000000..951aa10\n",
            "Binary files /dev/null and b/b.bin differ\n",
        );
        assert_eq!(
            compute_patch_id_from_diff(bin_bin.as_bytes()).unwrap().to_hex(),
            "476a42e2dfbe1761f62b414028469ab638592d5d"
        );

        // 3c. txt + bin
        let txt_bin = concat!(
            "diff --git a/0.txt b/0.txt\n",
            "new file mode 100644\n",
            "index 0000000..26af6a8\n",
            "--- /dev/null\n",
            "+++ b/0.txt\n",
            "@@ -0,0 +1 @@\n",
            "+zero\n",
            "diff --git a/a.bin b/a.bin\n",
            "index f75c32a..8c93974 100644\n",
            "Binary files a/a.bin and b/a.bin differ\n",
        );
        assert_eq!(
            compute_patch_id_from_diff(txt_bin.as_bytes()).unwrap().to_hex(),
            "8ab69051d099b4c242139623a06f0780c7e8d27f"
        );
    }

    #[test]
    fn ignore_whitespace_is_persisted_across_break_and_continue() {
        let mut r = TestRepo::new("ignore-ws-continue");
        r.commit_files(&[("file", "line 1\n\tline 2\nline 3\n")], "base");

        // `side` updates the second line; `main` only changes its leading whitespace.
        r.checkout_new_branch("side");
        let side = r.commit_files(
            &[("file", "line 1\nnew line 2\nline 3\n")],
            "update file",
        );
        r.checkout_branch("main");
        let main = r.commit_files(
            &[("file", "line 1\n        line 2\nline 3\n")],
            "main 1",
        );
        r.checkout_branch("side");

        let todo = format!("break\npick {}\n", side.to_hex());
        let mut cb = RebaseCallbacks::new().with_todo_editor(move |_| Ok(todo.clone()));
        let res = rebase_with_callbacks(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(main),
                interactive: true,
                ignore_whitespace: true,
                ..Default::default()
            },
            &mut cb,
        )
        .unwrap();
        assert!(res.stopped);
        assert_eq!(
            rebase_stop_reason(&r.repo).unwrap(),
            Some(RebaseStopReason::Break)
        );
        drop(cb);

        // The option must survive in `.git/rebase-merge/rgit-opts` so `--continue` replays
        // the remaining pick with `-Xignore-space-change` and completes without a conflict.
        let opts = std::fs::read_to_string(
            RebaseMergeState::dir(r.repo.git_dir()).join(RGIT_REBASE_OPTS_FILE),
        )
        .unwrap();
        assert!(opts.contains("ignore_whitespace=1\n"), "opts: {opts}");

        let cont = rebase_continue(&r.repo, &r.odb, &r.refs, &mut r.index).unwrap();
        assert!(!cont.stopped);
        assert!(!RebaseMergeState::exists(r.repo.git_dir()));
        assert_eq!(r.read_file("file"), "line 1\nnew line 2\nline 3\n");
        let tip = cont.head.unwrap();
        assert_eq!(
            r.history_subjects(tip),
            vec!["update file", "main 1", "base"]
        );
    }
}



