//! Single- and multi-commit `cherry-pick` and `revert` execution drivers built on top of
//! [`crate::sequencer`] persistent state, [`crate::merge`], and [`crate::reset`].
//!
//! Hidden invariants:
//! - Single-commit operations never create `.git/sequencer/`; they only write root `.git/`
//!   pseudorefs (`CHERRY_PICK_HEAD` / `REVERT_HEAD`, `MERGE_MSG`, `AUTO_MERGE`) when stopping
//!   (or `MERGE_MSG` on `--no-commit`, plus `REVERT_HEAD` on `revert --no-commit` per Git 2.39.5).
//! - Multi-commit operations persist `.git/sequencer/{head, abort-safety, todo, opts}` with the
//!   currently active/conflicting commit kept at index 0 of `sequencer/todo` until committed or
//!   skipped, and update `sequencer/abort-safety` after every commit created by the sequencer.
//! - Pre-flight index/worktree safety checks run BEFORE mutating disk state: staged changes
//!   (unless `--no-commit`), unmerged index entries, dirty worktree files touched by the merge,
//!   and obstructing untracked files are refused without leaving stale `CHERRY_PICK_HEAD` /
//!   `REVERT_HEAD`. Untouched locally modified worktree files are preserved across both apply
//!   and `--abort` / `--skip` (`ResetKind::Merge`).
//! - Commit messages, `-x` / `-s` trailer placement and signoff deduplication, revert wording,
//!   mainline `-m` validation, empty/redundant commit stops, and reflog entries match Git 2.39.5.

use crate::conflict::ConflictPath;
use crate::error::{Error, Result};
use crate::merge::{apply_merge_to_worktree, merge_trees, MergeOptions, MergeResult, MergeStatus};
use crate::reset::{reset, ResetKind, ResetOptions};
use crate::sequencer::state::{
    clear_operation_pseudorefs, format_conflict_merge_msg, read_cherry_pick_head, read_merge_msg,
    read_revert_head, strip_merge_msg_comments, write_auto_merge, write_cherry_pick_head,
    write_merge_msg, write_revert_head, RebaseApplyState, RebaseMergeState, SequencerOpts,
    SequencerState,
};
use crate::sequencer::todo::{TodoCommand, TodoItem};
use rgit_index_worktree::entry::canonical_mode_from_metadata;
use rgit_index_worktree::{Index, IndexEntry, IndexWriteOptions, StatData};
use rgit_object::{hash_object, Commit, FileMode, ObjectId, ObjectKind, Signature, Timestamp, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, RefName, RefStore, RepoPaths};
use rgit_revwalk_diff::peel;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Canonical SHA-1 of the empty Git tree (`tree 0\0`).
const EMPTY_TREE_HEX: &str = "4b825dc642cb6eb9a060e54bf8d69288fbee4904";

/// Exact Git 2.39.5 warning emitted by `--abort` when `HEAD != sequencer/abort-safety`.
pub const ABORT_SAFETY_WARNING: &str =
    "warning: You seem to have moved HEAD. Not rewinding, check your HEAD!";

/// Options controlling `cherry_pick`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CherryPickOptions {
    /// 1-based parent number for merge commits (`-m <parent>`).
    pub mainline: Option<usize>,
    /// Apply changes to index/worktree and write `MERGE_MSG` without committing (`-n` / `--no-commit`).
    pub no_commit: bool,
    /// Append a `Signed-off-by:` trailer (`-s` / `--signoff`).
    pub signoff: bool,
    /// Append `(cherry picked from commit <oid>)` (`-x`).
    pub record_origin: bool,
    /// Allow committing originally-empty commits (`--allow-empty`).
    pub allow_empty: bool,
    /// Allow commits with empty messages (`--allow-empty-message`).
    pub allow_empty_message: bool,
    /// Commit even when a non-empty commit becomes redundant on target (`--keep-redundant-commits`).
    pub keep_redundant_commits: bool,
    /// Edit each created commit message (`-e` / `--edit`, `--no-edit`).
    pub edit: Option<bool>,
    /// Fast-forward when `HEAD` equals the picked commit's parent (`--ff`).
    pub fast_forward: bool,
    /// Merge strategy (`--strategy=<name>`, defaults to `"ort"`).
    pub strategy: Option<String>,
    /// Merge strategy options (`-X <opt>` / `--strategy-option=<opt>`).
    pub strategy_options: Vec<String>,
}

impl CherryPickOptions {
    fn to_sequencer_opts(&self) -> SequencerOpts {
        SequencerOpts {
            no_commit: self.no_commit,
            signoff: self.signoff,
            record_origin: self.record_origin,
            mainline: self.mainline,
            allow_empty: self.allow_empty,
            allow_empty_message: self.allow_empty_message,
            keep_redundant_commits: self.keep_redundant_commits,
            edit: self.edit,
            fast_forward: self.fast_forward,
            strategy: self.strategy.clone(),
            strategy_options: self.strategy_options.clone(),
        }
    }
}

/// Options controlling `revert`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RevertOptions {
    /// 1-based parent number for merge commits (`-m <parent>`).
    pub mainline: Option<usize>,
    /// Apply revert changes to index/worktree without committing (`-n` / `--no-commit`).
    pub no_commit: bool,
    /// Append a `Signed-off-by:` trailer (`-s` / `--signoff`).
    pub signoff: bool,
    /// Allow committing originally-empty reverts (`--allow-empty`).
    pub allow_empty: bool,
    /// Keep redundant empty reverts (`--keep-redundant-commits`).
    pub keep_redundant_commits: bool,
    /// Edit each created commit message (`-e` / `--edit`, `--no-edit`).
    pub edit: Option<bool>,
    /// Merge strategy (`--strategy=<name>`, defaults to `"ort"`).
    pub strategy: Option<String>,
    /// Merge strategy options (`-X <opt>` / `--strategy-option=<opt>`).
    pub strategy_options: Vec<String>,
}

impl RevertOptions {
    fn to_sequencer_opts(&self) -> SequencerOpts {
        SequencerOpts {
            no_commit: self.no_commit,
            signoff: self.signoff,
            record_origin: false,
            mainline: self.mainline,
            allow_empty: self.allow_empty,
            allow_empty_message: false,
            keep_redundant_commits: self.keep_redundant_commits,
            edit: self.edit,
            fast_forward: false,
            strategy: self.strategy.clone(),
            strategy_options: self.strategy_options.clone(),
        }
    }
}

/// Optional caller hooks for the sequencer.
///
/// `message_editor` receives each commit's draft message (already carrying `-x`/`-s` trailers
/// and configured cleanup) and returns the edited text. The engine only invokes it when the
/// effective `options.edit` is `Some(true)`, including for `--continue`/`--skip` sessions whose
/// `.git/sequencer/opts` record `edit = true`. Single-commit sessions never persist options, so
/// their `--continue` never opens an editor.
#[derive(Default)]
pub struct SequencerCallbacks<'a> {
    /// Commit message editor hook (`GIT_EDITOR`).
    pub message_editor: Option<Box<dyn FnMut(&str) -> Result<String> + 'a>>,
}

impl<'a> SequencerCallbacks<'a> {
    /// Creates an empty callback bundle (no editor).
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the commit message editor callback.
    pub fn with_message_editor<F>(mut self, f: F) -> Self
    where
        F: FnMut(&str) -> Result<String> + 'a,
    {
        self.message_editor = Some(Box::new(f));
        self
    }
}

/// Cherry-pick callback alias (same editor contract as [`SequencerCallbacks`]).
pub type CherryPickCallbacks<'a> = SequencerCallbacks<'a>;

/// Revert callback alias (same editor contract as [`SequencerCallbacks`]).
pub type RevertCallbacks<'a> = SequencerCallbacks<'a>;

/// High-level outcome of a `cherry_pick` / `revert` operation or control command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequencerStatus {
    /// All requested commits were applied cleanly (and committed unless `--no-commit`).
    Completed,
    /// Stopped on merge conflicts; conflict markers and state files have been written.
    Conflicts,
    /// Stopped because the commit is empty or became redundant on `HEAD`.
    Empty,
    /// Aborted cleanly; check `head_rewound` to see whether `HEAD` was rewound or left alone
    /// due to an `abort-safety` mismatch.
    Aborted,
    /// Ended sequencer state without touching `HEAD`, index, or worktree (`--quit`).
    Quit,
}

/// Result returned by `cherry_pick*` and `revert*` drivers.
#[derive(Clone, Debug)]
pub struct SequencerResult {
    /// Outcome classification.
    pub status: SequencerStatus,
    /// Commits created during this call (in order).
    pub commits: Vec<ObjectId>,
    /// Current `HEAD` commit OID after the call, if `HEAD` is born.
    pub head: Option<ObjectId>,
    /// Commit OID currently stopped on (when `status` is `Conflicts` or `Empty`).
    pub stopped_commit: Option<ObjectId>,
    /// Conflicted paths (non-empty when `status == SequencerStatus::Conflicts`).
    pub conflicts: Vec<ConflictPath>,
    /// Upstream-formatted status/conflict/warning messages.
    pub messages: Vec<String>,
    /// On `Aborted`, `true` when `HEAD`/index/worktree was reset, `false` when `abort-safety`
    /// mismatched and `HEAD` was preserved.
    pub head_rewound: bool,
}

/// Result alias for `cherry_pick*` entry points.
pub type CherryPickResult = SequencerResult;

/// Result alias for `revert*` entry points.
pub type RevertResult = SequencerResult;

/// Internal action kind shared by cherry-pick and revert execution paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    CherryPick,
    Revert,
}

impl Action {
    fn verb(self) -> &'static str {
        match self {
            Action::CherryPick => "cherry-pick",
            Action::Revert => "revert",
        }
    }

    fn gerund_cap(self) -> &'static str {
        match self {
            Action::CherryPick => "Cherry-picking",
            Action::Revert => "Reverting",
        }
    }

    fn todo_item(self, oid: ObjectId, subject: &str) -> TodoItem {
        match self {
            Action::CherryPick => TodoItem::pick(oid, subject),
            Action::Revert => TodoItem::revert(oid, subject),
        }
    }
}

// ===========================================================================
// Public Cherry-Pick API
// ===========================================================================

/// Cherry-picks one or more commits onto `HEAD` (or onto the index when `options.no_commit`).
pub fn cherry_pick(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    commits: &[ObjectId],
    options: &CherryPickOptions,
) -> Result<CherryPickResult> {
    let mut callbacks = SequencerCallbacks::default();
    cherry_pick_with_callbacks(repo, odb, refs, index, commits, options, &mut callbacks)
}

/// Cherry-picks with caller-provided [`SequencerCallbacks`] (commit message editor).
pub fn cherry_pick_with_callbacks(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    commits: &[ObjectId],
    options: &CherryPickOptions,
    callbacks: &mut SequencerCallbacks<'_>,
) -> Result<CherryPickResult> {
    run_sequence_start(
        repo,
        odb,
        refs,
        index,
        commits,
        Action::CherryPick,
        &options.to_sequencer_opts(),
        callbacks,
    )
}

/// Continues an in-progress cherry-pick after conflicts have been resolved and staged.
pub fn cherry_pick_continue(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
) -> Result<CherryPickResult> {
    let mut callbacks = SequencerCallbacks::default();
    cherry_pick_continue_with_callbacks(repo, odb, refs, index, &mut callbacks)
}

/// Continues an in-progress cherry-pick with caller-provided editor callbacks.
pub fn cherry_pick_continue_with_callbacks(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    callbacks: &mut SequencerCallbacks<'_>,
) -> Result<CherryPickResult> {
    run_continue(repo, odb, refs, index, Action::CherryPick, callbacks)
}

/// Aborts an in-progress cherry-pick, restoring pre-session `HEAD`/index/worktree via
/// `ResetKind::Merge` while honoring `.git/sequencer/abort-safety`.
pub fn cherry_pick_abort(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
) -> Result<CherryPickResult> {
    run_abort(repo, odb, refs, index)
}

/// Ends an in-progress cherry-pick without touching `HEAD`, index, or worktree (`--quit`).
///
/// No-op (`Ok`) when no cherry-pick/revert session is active.
pub fn cherry_pick_quit(repo: &RepoPaths) -> Result<CherryPickResult> {
    run_quit(repo)
}

/// Skips the currently conflicting/stopped cherry-pick commit and resumes remaining todo items.
pub fn cherry_pick_skip(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
) -> Result<CherryPickResult> {
    let mut callbacks = SequencerCallbacks::default();
    cherry_pick_skip_with_callbacks(repo, odb, refs, index, &mut callbacks)
}

/// Skips the stopped cherry-pick commit and edits any remaining commits per persisted options.
pub fn cherry_pick_skip_with_callbacks(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    callbacks: &mut SequencerCallbacks<'_>,
) -> Result<CherryPickResult> {
    run_skip(repo, odb, refs, index, Action::CherryPick, callbacks)
}

// ===========================================================================
// Public Revert API
// ===========================================================================

/// Reverts one or more commits onto `HEAD` (or onto the index when `options.no_commit`).
pub fn revert(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    commits: &[ObjectId],
    options: &RevertOptions,
) -> Result<RevertResult> {
    let mut callbacks = SequencerCallbacks::default();
    revert_with_callbacks(repo, odb, refs, index, commits, options, &mut callbacks)
}

/// Reverts with caller-provided [`SequencerCallbacks`] (commit message editor).
pub fn revert_with_callbacks(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    commits: &[ObjectId],
    options: &RevertOptions,
    callbacks: &mut SequencerCallbacks<'_>,
) -> Result<RevertResult> {
    run_sequence_start(
        repo,
        odb,
        refs,
        index,
        commits,
        Action::Revert,
        &options.to_sequencer_opts(),
        callbacks,
    )
}

/// Continues an in-progress revert after conflicts have been resolved and staged.
pub fn revert_continue(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
) -> Result<RevertResult> {
    let mut callbacks = SequencerCallbacks::default();
    revert_continue_with_callbacks(repo, odb, refs, index, &mut callbacks)
}

/// Continues an in-progress revert with caller-provided editor callbacks.
pub fn revert_continue_with_callbacks(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    callbacks: &mut SequencerCallbacks<'_>,
) -> Result<RevertResult> {
    run_continue(repo, odb, refs, index, Action::Revert, callbacks)
}

/// Aborts an in-progress revert, restoring pre-session `HEAD`/index/worktree via
/// `ResetKind::Merge` while honoring `.git/sequencer/abort-safety`.
pub fn revert_abort(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
) -> Result<RevertResult> {
    run_abort(repo, odb, refs, index)
}

/// Ends an in-progress revert without touching `HEAD`, index, or worktree (`--quit`).
///
/// No-op (`Ok`) when no cherry-pick/revert session is active.
pub fn revert_quit(repo: &RepoPaths) -> Result<RevertResult> {
    run_quit(repo)
}

/// Skips the currently conflicting/stopped revert commit and resumes remaining todo items.
pub fn revert_skip(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
) -> Result<RevertResult> {
    let mut callbacks = SequencerCallbacks::default();
    revert_skip_with_callbacks(repo, odb, refs, index, &mut callbacks)
}

/// Skips the stopped revert commit and edits any remaining commits per persisted options.
pub fn revert_skip_with_callbacks(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    callbacks: &mut SequencerCallbacks<'_>,
) -> Result<RevertResult> {
    run_skip(repo, odb, refs, index, Action::Revert, callbacks)
}

// ===========================================================================
// Core sequence start / loop / continue / skip / abort / quit drivers
// ===========================================================================

fn run_sequence_start(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    commits: &[ObjectId],
    action: Action,
    opts: &SequencerOpts,
    callbacks: &mut SequencerCallbacks<'_>,
) -> Result<SequencerResult> {
    if commits.is_empty() {
        return Err(Error::Refused("no commits specified".to_string()));
    }
    if opts.mainline == Some(0) {
        return Err(Error::Refused(
            "option `mainline' expects a number greater than zero".to_string(),
        ));
    }
    require_work_tree(repo)?;

    let git_dir = repo.git_dir();
    let is_multi = commits.len() > 1;

    if RebaseMergeState::exists(git_dir) || RebaseApplyState::exists(git_dir) {
        return Err(Error::InProgress("rebase".to_string()));
    }
    if is_multi && SequencerState::exists(git_dir) {
        return Err(Error::InProgress(action.verb().to_string()));
    }
    if index.has_conflicts() {
        return Err(Error::Refused(format!(
            "{} is not possible because you have unmerged files.",
            action.gerund_cap()
        )));
    }

    // Peel all requested commit-ishes up front and assemble todo items.
    let mut todo = Vec::with_capacity(commits.len());
    for raw_id in commits {
        let (cid, commit) = peel_to_commit(odb, raw_id)?;
        let subj = commit.subject();
        todo.push(action.todo_item(cid, &subj));
    }

    // For multi-commit operations, initialize `.git/sequencer/` before applying commits so any
    // conflict, empty stop, or error mid-sequence leaves resumable/abortable state on disk.
    // Single-commit operations NEVER create `.git/sequencer/`.
    if is_multi {
        let start_head = refs.read_head()?.id().unwrap_or_else(ObjectId::null);
        let state = SequencerState {
            head: start_head,
            abort_safety: (!start_head.is_null()).then_some(start_head),
            todo: todo.clone(),
            opts: opts.clone(),
        };
        state.write(git_dir)?;
    }

    let mut created_commits = Vec::new();
    let mut all_messages = Vec::new();
    execute_todo_loop(
        repo,
        odb,
        refs,
        index,
        todo,
        opts,
        is_multi,
        &mut created_commits,
        &mut all_messages,
        callbacks,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_todo_loop(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    mut todo: Vec<TodoItem>,
    opts: &SequencerOpts,
    persist_sequencer: bool,
    created_commits: &mut Vec<ObjectId>,
    all_messages: &mut Vec<String>,
    callbacks: &mut SequencerCallbacks<'_>,
) -> Result<SequencerResult> {
    let git_dir = repo.git_dir();

    while let Some(pos) = todo.iter().position(|i| i.command.is_actionable()) {
        let item = todo[pos].clone();
        let step_action = match item.command {
            TodoCommand::Pick => Action::CherryPick,
            TodoCommand::Revert => Action::Revert,
            other => {
                return Err(Error::Refused(format!(
                    "unsupported command '{}' in sequencer todo",
                    other.as_str()
                )));
            }
        };

        let commit_id = resolve_todo_commit(odb, &item)?;

        match apply_single_step(
            repo,
            odb,
            refs,
            index,
            commit_id,
            step_action,
            opts,
            persist_sequencer,
            callbacks,
        )? {
            StepOutcome::Committed(new_oid, msgs) => {
                created_commits.push(new_oid);
                all_messages.extend(msgs);
                todo.remove(pos);
                if persist_sequencer {
                    SequencerState::write_todo(git_dir, &todo)?;
                    SequencerState::write_abort_safety(git_dir, &new_oid)?;
                }
            }
            StepOutcome::NoCommitApplied(msgs) => {
                all_messages.extend(msgs);
                todo.remove(pos);
                if persist_sequencer {
                    SequencerState::write_todo(git_dir, &todo)?;
                }
            }
            StepOutcome::Conflicts(conflicts, msgs) => {
                all_messages.extend(msgs);
                // Keep the conflicting item at the head of `.git/sequencer/todo` so `--continue`,
                // `--skip`, and `--abort` match Git 2.39.5.
                if persist_sequencer {
                    SequencerState::write_todo(git_dir, &todo)?;
                }
                return Ok(SequencerResult {
                    status: SequencerStatus::Conflicts,
                    commits: std::mem::take(created_commits),
                    head: refs.read_head()?.id(),
                    stopped_commit: Some(commit_id),
                    conflicts,
                    messages: std::mem::take(all_messages),
                    head_rewound: false,
                });
            }
            StepOutcome::Empty(msgs) => {
                all_messages.extend(msgs);
                if persist_sequencer {
                    SequencerState::write_todo(git_dir, &todo)?;
                }
                return Ok(SequencerResult {
                    status: SequencerStatus::Empty,
                    commits: std::mem::take(created_commits),
                    head: refs.read_head()?.id(),
                    stopped_commit: Some(commit_id),
                    conflicts: Vec::new(),
                    messages: std::mem::take(all_messages),
                    head_rewound: false,
                });
            }
        }
    }

    if persist_sequencer {
        SequencerState::cleanup(git_dir)?;
    }
    if !opts.no_commit {
        clear_operation_pseudorefs(git_dir)?;
    }

    Ok(SequencerResult {
        status: SequencerStatus::Completed,
        commits: std::mem::take(created_commits),
        head: refs.read_head()?.id(),
        stopped_commit: None,
        conflicts: Vec::new(),
        messages: std::mem::take(all_messages),
        head_rewound: false,
    })
}

fn run_continue(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    requested_action: Action,
    callbacks: &mut SequencerCallbacks<'_>,
) -> Result<SequencerResult> {
    require_work_tree(repo)?;
    let git_dir = repo.git_dir();

    let cp_head = read_cherry_pick_head(git_dir)?;
    let rv_head = read_revert_head(git_dir)?;
    let has_seq = SequencerState::exists(git_dir);

    if !has_seq && cp_head.is_none() && rv_head.is_none() {
        return Err(Error::NoSession);
    }

    if index.has_conflicts() {
        return Err(Error::Refused(
            "Committing is not possible because you have unmerged files.".to_string(),
        ));
    }

    let mut created_commits = Vec::new();
    let mut all_messages = Vec::new();

    let opts = if has_seq {
        SequencerState::read_opts(git_dir)?
    } else {
        SequencerOpts::default()
    };

    // Determine whether there is a pending stopped commit to finish before resuming `todo`.
    let pending_step: Option<(Action, ObjectId)> = if let Some(oid) = cp_head {
        Some((Action::CherryPick, oid))
    } else if let Some(oid) = rv_head {
        Some((Action::Revert, oid))
    } else {
        None
    };

    if let Some((step_action, stopped_oid)) = pending_step {
        let (_, stopped_commit) = peel_to_commit(odb, &stopped_oid)?;
        let head_oid = refs.read_head()?.id();
        let head_tree_id = commit_tree_or_empty(odb, head_oid)?;
        let staged_tree_id = index.write_tree(odb)?;

        // Check if resolution produced an empty commit (tree identical to HEAD).
        // Matches Git 2.39.5: even if `--allow-empty` or `--keep-redundant-commits` was passed
        // when starting the sequencer, `--continue` on an empty resolution stops and asks the
        // user to either `git commit --allow-empty` or `--skip`.
        if staged_tree_id == head_tree_id {
            let msg = empty_stop_message(step_action);
            return Ok(SequencerResult {
                status: SequencerStatus::Empty,
                commits: Vec::new(),
                head: head_oid,
                stopped_commit: Some(stopped_oid),
                conflicts: Vec::new(),
                messages: vec![msg],
                head_rewound: false,
            });
        }

        let cfg = Config::load(git_dir).ok();
        let committer = resolve_committer_signature(cfg.as_ref());

        // Read MERGE_MSG and strip comment lines (matching Git 2.39.5 `core.commentChar`,
        // including `auto` adjustment across `#;@!$%^&|:`).
        let raw_msg = match read_merge_msg(git_dir)? {
            Some(m) => m,
            None => build_commit_message(
                step_action,
                &stopped_oid,
                &stopped_commit,
                resolve_mainline_parent(&stopped_oid, &stopped_commit, opts.mainline)?,
                opts.record_origin,
                opts.signoff,
                &committer,
                cfg.as_ref(),
            ),
        };
        // A multi-commit `-e` session persists `edit = true`; `--continue` then opens the
        // editor for the conflict-resolved pending commit (single-commit sessions never persist
        // options, so they take the `None` branch and launch no editor).
        let final_msg = match maybe_edit_message(callbacks, &opts, cfg.as_ref(), &raw_msg)? {
            Some(edited) => edited,
            None => {
                let comment_char = resolve_continue_comment_char(cfg.as_ref(), &raw_msg);
                let cleaned = strip_merge_msg_comments(&raw_msg, comment_char);
                if cleaned.is_empty() && !opts.allow_empty_message {
                    return Err(Error::Refused(
                        "Aborting commit due to empty commit message.".to_string(),
                    ));
                }
                cleaned
            }
        };

        let author = match step_action {
            Action::CherryPick => stopped_commit.author().clone(),
            Action::Revert => resolve_revert_author_signature(cfg.as_ref(), &committer),
        };

        let parents = head_oid.into_iter().collect();
        let new_commit = Commit::new(
            staged_tree_id,
            parents,
            author,
            committer,
            Vec::new(),
            final_msg.clone(),
        );
        let new_oid = odb.write(ObjectKind::Commit, &new_commit.serialize())?;

        let subject = new_commit.subject();
        let reflog_msg = match step_action {
            Action::CherryPick => format!("commit (cherry-pick): {}", subject),
            Action::Revert => format!("commit: {}", subject),
        };
        let head_ref = RefName::from_raw("HEAD");
        refs.update(&head_ref, &new_oid, head_oid.as_ref(), Some(&reflog_msg))?;
        index.write_and_update_mtime(&repo.index_path(), &IndexWriteOptions::default())?;

        created_commits.push(new_oid);
        clear_operation_pseudorefs(git_dir)?;

        if has_seq {
            SequencerState::write_abort_safety(git_dir, &new_oid)?;
            let mut todo = SequencerState::read_todo(git_dir)?;
            if let Some(pos) = todo.iter().position(|i| i.command.is_actionable()) {
                if todo[pos].matches_commit(&stopped_oid) {
                    todo.remove(pos);
                    SequencerState::write_todo(git_dir, &todo)?;
                }
            }
            return execute_todo_loop(
                repo,
                odb,
                refs,
                index,
                todo,
                &opts,
                true,
                &mut created_commits,
                &mut all_messages,
                callbacks,
            );
        }

        return Ok(SequencerResult {
            status: SequencerStatus::Completed,
            commits: created_commits,
            head: Some(new_oid),
            stopped_commit: None,
            conflicts: Vec::new(),
            messages: all_messages,
            head_rewound: false,
        });
    }

    // `.git/sequencer/` exists without `CHERRY_PICK_HEAD`/`REVERT_HEAD` (e.g. user manually
    // committed the conflicted step before running `--continue`, or an empty revert stopped).
    let mut todo = SequencerState::read_todo(git_dir)?;
    let current_head = refs.read_head()?.id();
    let safety = SequencerState::read_abort_safety(git_dir)?;
    let head_moved = match (safety, current_head) {
        (Some(s), Some(cur)) => cur != s,
        _ => false,
    };

    if head_moved {
        // User manually committed the stopped step; pop it and advance abort-safety.
        if let Some(pos) = todo.iter().position(|i| i.command.is_actionable()) {
            todo.remove(pos);
            SequencerState::write_todo(git_dir, &todo)?;
        }
        if let Some(cur) = current_head {
            SequencerState::write_abort_safety(git_dir, &cur)?;
        }
        clear_operation_pseudorefs(git_dir)?;
    } else if read_merge_msg(git_dir)?.is_some() {
        // Stopped on an empty revert without REVERT_HEAD and HEAD has not moved.
        let head_tree = commit_tree_or_empty(odb, current_head)?;
        let staged_tree = index.write_tree(odb)?;
        if staged_tree == head_tree {
            let stopped_oid = todo
                .iter()
                .find(|i| i.command.is_actionable())
                .and_then(|i| resolve_todo_commit(odb, i).ok());
            return Ok(SequencerResult {
                status: SequencerStatus::Empty,
                commits: Vec::new(),
                head: current_head,
                stopped_commit: stopped_oid,
                conflicts: Vec::new(),
                messages: vec![empty_stop_message(requested_action)],
                head_rewound: false,
            });
        }
        // User staged changes to resolve: commit with MERGE_MSG and pop todo[0].
        let cfg = Config::load(git_dir).ok();
        let committer = resolve_committer_signature(cfg.as_ref());
        let raw_msg = read_merge_msg(git_dir)?.unwrap_or_default();
        let final_msg = match maybe_edit_message(callbacks, &opts, cfg.as_ref(), &raw_msg)? {
            Some(edited) => edited,
            None => {
                let comment_char = resolve_continue_comment_char(cfg.as_ref(), &raw_msg);
                strip_merge_msg_comments(&raw_msg, comment_char)
            }
        };
        let author = resolve_revert_author_signature(cfg.as_ref(), &committer);
        let parents = current_head.into_iter().collect();
        let new_commit = Commit::new(staged_tree, parents, author, committer, Vec::new(), final_msg);
        let new_oid = odb.write(ObjectKind::Commit, &new_commit.serialize())?;
        let reflog_msg = format!("commit: {}", new_commit.subject());
        let head_ref = RefName::from_raw("HEAD");
        refs.update(&head_ref, &new_oid, current_head.as_ref(), Some(&reflog_msg))?;
        index.write_and_update_mtime(&repo.index_path(), &IndexWriteOptions::default())?;
        created_commits.push(new_oid);
        clear_operation_pseudorefs(git_dir)?;
        SequencerState::write_abort_safety(git_dir, &new_oid)?;
        if let Some(pos) = todo.iter().position(|i| i.command.is_actionable()) {
            todo.remove(pos);
            SequencerState::write_todo(git_dir, &todo)?;
        }
    }

    execute_todo_loop(
        repo,
        odb,
        refs,
        index,
        todo,
        &opts,
        true,
        &mut created_commits,
        &mut all_messages,
        callbacks,
    )
}

fn run_abort(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
) -> Result<SequencerResult> {
    require_work_tree(repo)?;
    let git_dir = repo.git_dir();

    let has_seq = SequencerState::exists(git_dir);
    let has_cp = git_dir.join("CHERRY_PICK_HEAD").is_file();
    let has_rv = git_dir.join("REVERT_HEAD").is_file();

    if !has_seq && !has_cp && !has_rv {
        return Err(Error::NoSession);
    }

    if has_seq {
        let target_head = SequencerState::read_head(git_dir)?;
        let safety = SequencerState::read_abort_safety(git_dir)?;
        let current_head = refs.read_head()?.id();

        if let (Some(safety_oid), Some(cur_oid)) = (safety, current_head) {
            if cur_oid != safety_oid {
                SequencerState::cleanup(git_dir)?;
                clear_operation_pseudorefs(git_dir)?;
                return Ok(SequencerResult {
                    status: SequencerStatus::Aborted,
                    commits: Vec::new(),
                    head: current_head,
                    stopped_commit: None,
                    conflicts: Vec::new(),
                    messages: vec![ABORT_SAFETY_WARNING.to_string()],
                    head_rewound: false,
                });
            }
        }

        let target = target_head.filter(|id| !id.is_null());
        reset(
            repo,
            odb,
            refs,
            index,
            &ResetOptions {
                kind: ResetKind::Merge,
                target,
                pathspec: None,
                record_orig_head: false,
            },
        )?;

        SequencerState::cleanup(git_dir)?;
        clear_operation_pseudorefs(git_dir)?;

        return Ok(SequencerResult {
            status: SequencerStatus::Aborted,
            commits: Vec::new(),
            head: refs.read_head()?.id(),
            stopped_commit: None,
            conflicts: Vec::new(),
            messages: Vec::new(),
            head_rewound: true,
        });
    }

    // Single-commit CHERRY_PICK_HEAD / REVERT_HEAD abort: reset index & worktree to current HEAD
    // using ResetKind::Merge so untouched dirty worktree files are preserved.
    let current_head = refs.read_head()?.id();
    reset(
        repo,
        odb,
        refs,
        index,
        &ResetOptions {
            kind: ResetKind::Merge,
            target: current_head,
            pathspec: None,
            record_orig_head: false,
        },
    )?;
    clear_operation_pseudorefs(git_dir)?;

    Ok(SequencerResult {
        status: SequencerStatus::Aborted,
        commits: Vec::new(),
        head: refs.read_head()?.id(),
        stopped_commit: None,
        conflicts: Vec::new(),
        messages: Vec::new(),
        head_rewound: true,
    })
}

fn run_quit(repo: &RepoPaths) -> Result<SequencerResult> {
    let git_dir = repo.git_dir();
    SequencerState::cleanup(git_dir)?;
    clear_operation_pseudorefs(git_dir)?;
    let head = RefStore::open(repo)
        .ok()
        .and_then(|r| r.read_head().ok())
        .and_then(|h| h.id());
    Ok(SequencerResult {
        status: SequencerStatus::Quit,
        commits: Vec::new(),
        head,
        stopped_commit: None,
        conflicts: Vec::new(),
        messages: Vec::new(),
        head_rewound: false,
    })
}

fn run_skip(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    action: Action,
    callbacks: &mut SequencerCallbacks<'_>,
) -> Result<SequencerResult> {
    require_work_tree(repo)?;
    let git_dir = repo.git_dir();

    let has_cp = git_dir.join("CHERRY_PICK_HEAD").is_file();
    let has_rv = git_dir.join("REVERT_HEAD").is_file();
    let has_seq = SequencerState::exists(git_dir);

    // Git 2.39.5 validates that `--skip` matches the active action (`no cherry-pick in progress`
    // vs `no revert in progress`).
    let matches_action = match action {
        Action::CherryPick => {
            if has_cp {
                true
            } else if has_rv {
                false
            } else if has_seq {
                SequencerState::read_todo(git_dir)?
                    .iter()
                    .find(|i| i.command.is_actionable())
                    .is_some_and(|i| i.command == TodoCommand::Pick)
            } else {
                false
            }
        }
        Action::Revert => {
            if has_rv {
                true
            } else if has_cp {
                false
            } else if has_seq {
                SequencerState::read_todo(git_dir)?
                    .iter()
                    .find(|i| i.command.is_actionable())
                    .is_some_and(|i| i.command == TodoCommand::Revert)
            } else {
                false
            }
        }
    };

    if !matches_action {
        return Err(Error::Refused(format!(
            "no {} in progress",
            action.verb()
        )));
    }

    // Reset conflicted/staged index & worktree back to current HEAD via ResetKind::Merge
    // (preserving untouched dirty worktree files and refusing if staged files were dirtied).
    let current_head = refs.read_head()?.id();
    reset(
        repo,
        odb,
        refs,
        index,
        &ResetOptions {
            kind: ResetKind::Merge,
            target: current_head,
            pathspec: None,
            record_orig_head: false,
        },
    )?;
    clear_operation_pseudorefs(git_dir)?;

    if !has_seq {
        return Ok(SequencerResult {
            status: SequencerStatus::Completed,
            commits: Vec::new(),
            head: refs.read_head()?.id(),
            stopped_commit: None,
            conflicts: Vec::new(),
            messages: Vec::new(),
            head_rewound: false,
        });
    }

    let opts = SequencerState::read_opts(git_dir)?;
    let mut todo = SequencerState::read_todo(git_dir)?;
    if let Some(pos) = todo.iter().position(|i| i.command.is_actionable()) {
        todo.remove(pos);
    }

    if !todo.iter().any(|i| i.command.is_actionable()) {
        SequencerState::cleanup(git_dir)?;
        return Ok(SequencerResult {
            status: SequencerStatus::Completed,
            commits: Vec::new(),
            head: refs.read_head()?.id(),
            stopped_commit: None,
            conflicts: Vec::new(),
            messages: Vec::new(),
            head_rewound: false,
        });
    }

    SequencerState::write_todo(git_dir, &todo)?;
    let mut created_commits = Vec::new();
    let mut all_messages = Vec::new();
    execute_todo_loop(
        repo,
        odb,
        refs,
        index,
        todo,
        &opts,
        true,
        &mut created_commits,
        &mut all_messages,
        callbacks,
    )
}

// ===========================================================================
// Single-commit execution step
// ===========================================================================

enum StepOutcome {
    Committed(ObjectId, Vec<String>),
    NoCommitApplied(Vec<String>),
    Conflicts(Vec<ConflictPath>, Vec<String>),
    Empty(Vec<String>),
}

#[allow(clippy::too_many_arguments)]
fn apply_single_step(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    index: &mut Index,
    commit_id: ObjectId,
    action: Action,
    opts: &SequencerOpts,
    _is_multi: bool,
    callbacks: &mut SequencerCallbacks<'_>,
) -> Result<StepOutcome> {
    let git_dir = repo.git_dir();
    let work_tree = require_work_tree(repo)?;

    let (_, commit) = peel_to_commit(odb, &commit_id)?;
    let mainline_parent = resolve_mainline_parent(&commit_id, &commit, opts.mainline)?;

    let head_oid = refs.read_head()?.id();
    let head_tree_id = commit_tree_or_empty(odb, head_oid)?;
    let head_leaves = flatten_tree(odb, &head_tree_id)?;

    // Pre-flight check 1: index must not have unmerged entries.
    if index.has_conflicts() {
        return Err(Error::Refused(format!(
            "{} is not possible because you have unmerged files.",
            action.gerund_cap()
        )));
    }

    // Pre-flight check 2: unless `--no-commit`, staged changes relative to HEAD are forbidden.
    if !opts.no_commit && index_differs_from_tree(index, &head_leaves) {
        return Err(Error::Refused(format!(
            "your local changes would be overwritten by {}.",
            action.verb()
        )));
    }

    let parent_tree_id = match mainline_parent {
        Some(pid) => *peel_to_commit(odb, &pid)?.1.tree(),
        None => empty_tree_id(),
    };
    let commit_tree_id = *commit.tree();

    // `ours` tree is the current index tree under `--no-commit` (allowing multi-commit `-n` and
    // `-n` on top of staged edits), or `HEAD` tree otherwise.
    let ours_tree_id = if opts.no_commit {
        index.write_tree(odb)?
    } else {
        head_tree_id
    };
    let ours_leaves = if opts.no_commit {
        flatten_tree(odb, &ours_tree_id)?
    } else {
        head_leaves
    };

    // Fast-forward shortcut for `cherry-pick --ff` (Git 2.39.5 t3506):
    // when `!no_commit && !signoff && !record_origin` and `HEAD == parent`.
    if action == Action::CherryPick
        && opts.fast_forward
        && !opts.no_commit
        && !opts.signoff
        && !opts.record_origin
        && mainline_parent == head_oid
    {
        let target_leaves = flatten_tree(odb, &commit_tree_id)?;
        let mut ff_result = MergeResult {
            status: MergeStatus::Clean,
            tree: Some(commit_tree_id),
            index: index_from_leaves(&target_leaves),
            conflicts: Vec::new(),
            messages: Vec::new(),
        };
        apply_merge_safely(repo, work_tree, odb, index, &ours_leaves, &mut ff_result)?;
        let head_ref = RefName::from_raw("HEAD");
        refs.update(
            &head_ref,
            &commit_id,
            head_oid.as_ref(),
            Some("cherry-pick: fast-forward"),
        )?;
        return Ok(StepOutcome::Committed(commit_id, Vec::new()));
    }

    let cfg = Config::load(git_dir).ok();
    let committer = resolve_committer_signature(cfg.as_ref());
    let subject = commit.subject();

    // Build 3-way merge inputs & conflict labels matching Git 2.39.5.
    let (base_tree, theirs_tree, theirs_label) = match action {
        Action::CherryPick => {
            let base = mainline_parent.map(|_| parent_tree_id);
            let label = format_theirs_label(&commit_id, &subject, false, mainline_parent.is_none());
            (base, commit_tree_id, label)
        }
        Action::Revert => {
            let label = format_theirs_label(&commit_id, &subject, true, mainline_parent.is_none());
            (Some(commit_tree_id), parent_tree_id, label)
        }
    };

    let merge_opts = build_merge_options(opts, cfg.as_ref(), theirs_label)?;
    let mut merge_result = merge_trees(
        odb,
        base_tree.as_ref(),
        &ours_tree_id,
        &theirs_tree,
        &merge_opts,
    )?;

    let commit_message = build_commit_message(
        action,
        &commit_id,
        &commit,
        mainline_parent,
        opts.record_origin,
        opts.signoff,
        &committer,
        cfg.as_ref(),
    );

    // Apply merge result to worktree & index after verifying no dirty/untracked clobbering,
    // preserving untouched dirty worktree files.
    apply_merge_safely(repo, work_tree, odb, index, &ours_leaves, &mut merge_result)?;

    // Conflict stop handling.
    if merge_result.status == MergeStatus::Conflicts {
        let conflict_paths = collect_conflict_path_strings(&merge_result);
        let comment_char = config_comment_char(cfg.as_ref());
        let conflict_msg = format_conflict_merge_msg_with_comment_char(
            &commit_message,
            &conflict_paths,
            comment_char,
        );
        write_merge_msg(git_dir, &conflict_msg)?;
        if let Some(auto_tree) = merge_result.tree {
            write_auto_merge(git_dir, &auto_tree)?;
        }
        match action {
            Action::CherryPick => {
                if !opts.no_commit {
                    write_cherry_pick_head(git_dir, &commit_id)?;
                }
            }
            Action::Revert => {
                write_revert_head(git_dir, &commit_id)?;
            }
        }
        let mut msgs = merge_result.messages;
        let fail_verb = match action {
            Action::CherryPick => "apply",
            Action::Revert => "revert",
        };
        msgs.push(format!(
            "error: could not {} {}... {}",
            fail_verb,
            short_oid(&commit_id),
            subject
        ));
        return Ok(StepOutcome::Conflicts(merge_result.conflicts, msgs));
    }

    // `--no-commit`: stage changes and write `MERGE_MSG`, without creating a commit.
    // Matches Git 2.39.5: `cherry-pick -n` does NOT write `CHERRY_PICK_HEAD`, while
    // `revert -n` sets `REVERT_HEAD` (verified against upstream `t3507`).
    if opts.no_commit {
        write_merge_msg(git_dir, &commit_message)?;
        if action == Action::Revert {
            write_revert_head(git_dir, &commit_id)?;
        }
        return Ok(StepOutcome::NoCommitApplied(merge_result.messages));
    }

    // Clean merge: check empty / redundant commit rules.
    let result_tree_id = merge_result
        .tree
        .ok_or_else(|| Error::Other("clean merge produced no tree".to_string()))?;
    let originally_empty = commit_tree_id == parent_tree_id;
    let result_is_empty = result_tree_id == ours_tree_id && head_oid.is_some();

    if result_is_empty {
        let should_commit = if originally_empty {
            opts.allow_empty || opts.keep_redundant_commits
        } else {
            // Non-empty commit became redundant on HEAD: ONLY `--keep-redundant-commits`
            // commits it (even if `--allow-empty` is passed, matching Git 2.39.5).
            opts.keep_redundant_commits
        };

        if !should_commit {
            write_merge_msg(git_dir, &commit_message)?;
            if action == Action::CherryPick {
                write_cherry_pick_head(git_dir, &commit_id)?;
            }
            let mut msgs = merge_result.messages;
            msgs.push(empty_stop_message(action));
            return Ok(StepOutcome::Empty(msgs));
        }
    }

    // `-e` / `--edit`: launch the caller's editor on the real draft (after `-x`/`-s` trailer
    // formatting and configured cleanup) and commit the edited message. A failing editor or an
    // empty result aborts before any commit object is written (the index/worktree stay staged,
    // matching Git).
    let commit_message = match maybe_edit_message(callbacks, opts, cfg.as_ref(), &commit_message)? {
        Some(edited) => edited,
        None => commit_message,
    };

    // Ensure the empty tree exists in ODB if the resulting commit has an empty tree
    // (e.g. reverting a root commit).
    if result_tree_id == empty_tree_id() && !odb.exists(&result_tree_id)? {
        odb.write(ObjectKind::Tree, b"")?;
    }

    // Build and write the new commit object.
    let author = match action {
        Action::CherryPick => commit.author().clone(),
        Action::Revert => resolve_revert_author_signature(cfg.as_ref(), &committer),
    };

    let parents = head_oid.into_iter().collect();
    let new_commit = Commit::new(
        result_tree_id,
        parents,
        author,
        committer,
        Vec::new(),
        commit_message,
    );
    let new_oid = odb.write(ObjectKind::Commit, &new_commit.serialize())?;

    let new_subject = new_commit.subject();
    let reflog_msg = match action {
        Action::CherryPick => format!("cherry-pick: {}", new_subject),
        Action::Revert => format!("revert: {}", new_subject),
    };
    let head_ref = RefName::from_raw("HEAD");
    refs.update(&head_ref, &new_oid, head_oid.as_ref(), Some(&reflog_msg))?;

    Ok(StepOutcome::Committed(new_oid, merge_result.messages))
}

// ===========================================================================
// Commit message editing (`-e` / `--edit`)
// ===========================================================================

/// Invokes the caller's [`SequencerCallbacks::message_editor`] when `opts.edit == Some(true)`.
///
/// Returns `Ok(None)` when editing is disabled (or `--no-commit`, which never creates a commit).
/// The edited text is cleaned with Git's default editor cleanup (strip comments, trim trailing
/// whitespace, collapse leading/trailing/multiple blank lines) unless `commit.cleanup` selects
/// `whitespace`/`verbatim`. An empty cleaned message aborts (`--allow-empty-message` overrides).
fn maybe_edit_message(
    callbacks: &mut SequencerCallbacks<'_>,
    opts: &SequencerOpts,
    cfg: Option<&Config>,
    draft: &str,
) -> Result<Option<String>> {
    if opts.edit != Some(true) || opts.no_commit {
        return Ok(None);
    }
    let Some(editor) = callbacks.message_editor.as_mut() else {
        return Err(Error::Other(
            "commit message editor callback was not provided".to_string(),
        ));
    };
    let edited = editor(draft).map_err(|e| match e {
        Error::Editor(msg) => Error::Editor(msg),
        other => Error::Editor(other.to_string()),
    })?;
    let cleaned = cleanup_edited_message(&edited, cfg);
    if cleaned.trim().is_empty() && !opts.allow_empty_message {
        return Err(Error::Refused(
            "Aborting commit due to empty commit message.".to_string(),
        ));
    }
    Ok(Some(cleaned))
}

/// Git's commit-message cleanup for an editor round-trip (`-e` implies `strip` by default).
fn cleanup_edited_message(message: &str, cfg: Option<&Config>) -> String {
    let cleanup = cfg
        .and_then(|c| c.get("commit.cleanup"))
        .unwrap_or_else(|| "strip".to_string());
    if cleanup.eq_ignore_ascii_case("verbatim") {
        return message.to_string();
    }
    let strip_comments = !cleanup.eq_ignore_ascii_case("whitespace");
    let comment_char = config_comment_char(cfg);

    let mut out_lines: Vec<&str> = Vec::new();
    let mut prev_blank = true; // suppresses leading blank lines
    for raw_line in message.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if strip_comments && line.starts_with(comment_char) {
            continue;
        }
        let trimmed = line.trim_end_matches([' ', '\t']);
        if trimmed.is_empty() {
            if !prev_blank {
                out_lines.push("");
                prev_blank = true;
            }
        } else {
            out_lines.push(trimmed);
            prev_blank = false;
        }
    }
    while out_lines.last().is_some_and(|l| l.is_empty()) {
        out_lines.pop();
    }
    if out_lines.is_empty() {
        String::new()
    } else {
        let mut s = out_lines.join("\n");
        s.push('\n');
        s
    }
}

// ===========================================================================
// Mainline validation
// ===========================================================================

/// Resolves the 1-based `-m <mainline>` parent for `commit` following Git 2.39.5 rules:
/// - `mainline == Some(0)` -> error.
/// - Merge commit (`parents.len() > 1`) without `-m` -> error.
/// - Commit with parents (`parents.len() >= 1`) and `m > parents.len()` -> error.
/// - Single-parent commit with `-m 1` -> allowed (uses `parents[0]`, matching Git 2.39.5 `t3502`).
/// - Root commit (`parents.len() == 0`) -> `Ok(None)` (empty-tree parent).
fn resolve_mainline_parent(
    commit_id: &ObjectId,
    commit: &Commit,
    mainline: Option<usize>,
) -> Result<Option<ObjectId>> {
    if mainline == Some(0) {
        return Err(Error::Refused(
            "option `mainline' expects a number greater than zero".to_string(),
        ));
    }

    let parents = commit.parents();
    if parents.len() > 1 {
        let Some(m) = mainline else {
            return Err(Error::Refused(format!(
                "commit {} is a merge but no -m option was given.",
                commit_id.to_hex()
            )));
        };
        if m > parents.len() {
            return Err(Error::Refused(format!(
                "commit {} does not have parent {}",
                commit_id.to_hex(),
                m
            )));
        }
        return Ok(Some(parents[m - 1]));
    }

    if parents.len() == 1 {
        if let Some(m) = mainline {
            if m > 1 {
                return Err(Error::Refused(format!(
                    "commit {} does not have parent {}",
                    commit_id.to_hex(),
                    m
                )));
            }
        }
        return Ok(Some(parents[0]));
    }

    // Root commit (0 parents): empty-tree base.
    Ok(None)
}

// ===========================================================================
// Commit message & trailer formatting (Git 2.39.5 parity)
// ===========================================================================

#[allow(clippy::too_many_arguments)]
fn build_commit_message(
    action: Action,
    commit_id: &ObjectId,
    commit: &Commit,
    mainline_parent: Option<ObjectId>,
    record_origin: bool,
    signoff: bool,
    committer: &Signature,
    cfg: Option<&Config>,
) -> String {
    match action {
        Action::Revert => {
            let merge_parent = if commit.parents().len() > 1 {
                mainline_parent
            } else {
                None
            };
            let mut msg = format_revert_message(&commit.subject(), commit_id, merge_parent.as_ref());
            if signoff {
                msg = append_signoff(&msg, committer, cfg);
            }
            msg
        }
        Action::CherryPick => {
            let raw = commit.message();
            if !record_origin && !signoff {
                return raw.to_string();
            }
            let mut msg = clean_message_for_cherry_pick_x(raw, cfg);
            if record_origin {
                msg = append_cherry_picked_from(&msg, commit_id, cfg);
            }
            if signoff {
                msg = append_signoff(&msg, committer, cfg);
            }
            msg
        }
    }
}

/// Formats a Git 2.39.5 revert commit message.
///
/// - Regular commit:
///   ```text
///   Revert "<subject>"
///
///   This reverts commit <40-hex-oid>.
///   ```
/// - Merge commit (`mainline_parent.is_some()`):
///   ```text
///   Revert "<subject>"
///
///   This reverts commit <40-hex-oid>, reversing
///   changes made to <40-hex-parent-oid>.
///   ```
/// - Revert-of-revert produces nested `Revert "Revert \"...\""` (literally `Revert "Revert "...""`).
pub fn format_revert_message(
    subject: &str,
    commit_id: &ObjectId,
    mainline_parent: Option<&ObjectId>,
) -> String {
    let clean_subject = subject.trim_end_matches(['\r', '\n']);
    match mainline_parent {
        Some(parent_id) => format!(
            "Revert \"{}\"\n\nThis reverts commit {}, reversing\nchanges made to {}.\n",
            clean_subject,
            commit_id.to_hex(),
            parent_id.to_hex()
        ),
        None => format!(
            "Revert \"{}\"\n\nThis reverts commit {}.\n",
            clean_subject,
            commit_id.to_hex()
        ),
    }
}

/// Appends `(cherry picked from commit <40-hex-oid>)` following Git 2.39.5 footer/spacing rules.
fn append_cherry_picked_from(message: &str, commit_id: &ObjectId, cfg: Option<&Config>) -> String {
    let line = format!("(cherry picked from commit {})", commit_id.to_hex());
    append_trailer_line(message, &line, cfg)
}

/// Appends `Signed-off-by: <name> <<email>>` unless the message's trailing non-empty line is
/// already identical to that exact `Signed-off-by:` line.
fn append_signoff(message: &str, committer: &Signature, cfg: Option<&Config>) -> String {
    let sob = format!("Signed-off-by: {} <{}>", committer.name(), committer.email());
    // Deduplicate against the last non-empty line (matches Git 2.39.5 `append_signoff` / t3511).
    let last_non_empty = message
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .map(|l| l.strip_suffix('\r').unwrap_or(l));
    if last_non_empty == Some(sob.as_str()) {
        let mut out = message.to_string();
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        return out;
    }
    append_trailer_line(message, &sob, cfg)
}

fn append_trailer_line(message: &str, trailer_line: &str, cfg: Option<&Config>) -> String {
    let trimmed = message.trim_end_matches(['\r', '\n']);
    if trimmed.is_empty() {
        return format!("{}\n", trailer_line);
    }
    let needs_blank = !has_conforming_footer(trimmed, cfg);
    let mut out = String::with_capacity(trimmed.len() + trailer_line.len() + 4);
    out.push_str(trimmed);
    out.push('\n');
    if needs_blank {
        out.push('\n');
    }
    out.push_str(trailer_line);
    out.push('\n');
    out
}

/// Determines whether `message` (already trimmed of trailing newlines) ends with a conforming
/// Git trailer/footer block (matching Git 2.39.5 `trailer.c` / `t3511-cherry-pick-x.sh`).
fn has_conforming_footer(message: &str, cfg: Option<&Config>) -> bool {
    let lines: Vec<&str> = message
        .lines()
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();

    // Find the start of the last paragraph (after the last blank line).
    let last_blank = lines.iter().rposition(|l| l.trim().is_empty());
    let Some(blank_idx) = last_blank else {
        // Only a single paragraph (subject-only message): never treated as a trailer block.
        return false;
    };

    let footer_lines = &lines[blank_idx + 1..];
    if footer_lines.is_empty() {
        return false;
    }

    let configured_tokens = collect_configured_trailer_tokens(cfg);
    let mut any_recognized = false;
    let mut all_valid_trailers = true;

    for line in footer_lines {
        if is_cherry_pick_trailer(line) {
            any_recognized = true;
            continue;
        }
        if let Some(token) = parse_trailer_token(line) {
            if is_known_trailer_token(token, &configured_tokens) {
                any_recognized = true;
            }
        } else {
            all_valid_trailers = false;
        }
    }

    // Git's `has_conforming_footer`: either at least one line is a known/configured trailer
    // (like `Signed-off-by:`, `(cherry picked from commit ...)`, or a `trailer.<tok>.*` config)
    // OR every line in the final paragraph is syntactically a `Token: value` trailer.
    any_recognized || all_valid_trailers
}

fn is_cherry_pick_trailer(line: &str) -> bool {
    line.starts_with("(cherry picked from commit ")
}

fn parse_trailer_token(line: &str) -> Option<&str> {
    let (token, rest) = line.split_once(':')?;
    if token.is_empty() || !token.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
        return None;
    }
    if rest.is_empty() || !rest.starts_with([' ', '\t']) {
        return None;
    }
    Some(token)
}

fn is_known_trailer_token(token: &str, configured: &BTreeSet<String>) -> bool {
    let lower = token.to_ascii_lowercase();
    if configured.contains(&lower) {
        return true;
    }
    matches!(
        lower.as_str(),
        "signed-off-by"
            | "acked-by"
            | "reviewed-by"
            | "tested-by"
            | "reported-by"
            | "suggested-by"
            | "co-authored-by"
            | "helped-by"
            | "cc"
            | "fixes"
            | "closes"
            | "resolves"
            | "change-id"
            | "conflicts"
    )
}

fn collect_configured_trailer_tokens(cfg: Option<&Config>) -> BTreeSet<String> {
    let mut tokens = BTreeSet::new();
    let Some(cfg) = cfg else {
        return tokens;
    };
    for sub in cfg.subsections("trailer") {
        tokens.insert(sub.to_ascii_lowercase());
    }
    tokens
}

/// Cleans a commit message according to `git stripspace` / `commit.cleanup` when `-x` is used
/// (matches Git 2.39.5 `t3511-cherry-pick-x.sh`).
fn clean_message_for_cherry_pick_x(message: &str, cfg: Option<&Config>) -> String {
    let cleanup = cfg
        .and_then(|c| c.get("commit.cleanup"))
        .unwrap_or_else(|| "whitespace".to_string());
    let strip_comments = cleanup.eq_ignore_ascii_case("strip");
    let comment_char = config_comment_char(cfg);

    if cleanup.eq_ignore_ascii_case("verbatim") {
        return message.to_string();
    }

    let mut out_lines: Vec<&str> = Vec::new();
    let mut prev_blank = true; // suppresses leading blank lines
    for raw_line in message.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if strip_comments && line.starts_with(comment_char) {
            continue;
        }
        let trimmed = line.trim_end_matches([' ', '\t']);
        if trimmed.is_empty() {
            if !prev_blank {
                out_lines.push("");
                prev_blank = true;
            }
        } else {
            out_lines.push(trimmed);
            prev_blank = false;
        }
    }
    while out_lines.last().is_some_and(|l| l.is_empty()) {
        out_lines.pop();
    }
    if out_lines.is_empty() {
        String::new()
    } else {
        let mut s = out_lines.join("\n");
        s.push('\n');
        s
    }
}

fn format_theirs_label(
    commit_id: &ObjectId,
    subject: &str,
    is_revert: bool,
    is_root: bool,
) -> String {
    let short = short_oid(commit_id);
    if is_revert {
        if is_root {
            "(empty tree)".to_string()
        } else {
            format!("parent of {} ({})", short, subject)
        }
    } else {
        format!("{} ({})", short, subject)
    }
}

fn empty_stop_message(action: Action) -> String {
    match action {
        Action::CherryPick => concat!(
            "The previous cherry-pick is now empty, possibly due to conflict resolution.\n",
            "If you wish to commit it anyway, use:\n\n",
            "    git commit --allow-empty\n\n",
            "Otherwise, please use 'git cherry-pick --skip'"
        )
        .to_string(),
        Action::Revert => "nothing to commit, working tree clean".to_string(),
    }
}

// ===========================================================================
// MergeOptions translation
// ===========================================================================

fn build_merge_options(
    opts: &SequencerOpts,
    cfg: Option<&Config>,
    theirs_label: String,
) -> Result<MergeOptions> {
    let mut m = MergeOptions {
        ours_label: "HEAD".to_string(),
        theirs_label,
        ..MergeOptions::default()
    };

    if let Some(ref strat) = opts.strategy {
        m.strategy = strat.clone();
    }

    if let Some(cfg) = cfg {
        if let Some(style) = cfg.get("merge.conflictstyle") {
            if style.eq_ignore_ascii_case("diff3") || style.eq_ignore_ascii_case("zdiff3") {
                m.diff3 = true;
            }
        }
        if let Some(Ok(renames)) = cfg.get_bool("merge.renames") {
            m.detect_renames = renames;
        }
    }

    for raw_opt in &opts.strategy_options {
        let opt = raw_opt.trim();
        match opt {
            "ours" => {
                m.favor_ours = true;
                m.favor_theirs = false;
            }
            "theirs" => {
                m.favor_theirs = true;
                m.favor_ours = false;
            }
            "ignore-space-change"
            | "ignore-all-space"
            | "ignore-space-at-eol"
            | "ignore-cr-at-eol" => {
                m.ignore_whitespace = true;
            }
            "no-renames" => {
                m.detect_renames = false;
            }
            "find-renames" => {
                m.detect_renames = true;
            }
            "patience"
            | "histogram"
            | "minimal"
            | "myers"
            | "renormalize"
            | "no-renormalize"
            | "subtree" => {}
            other if other.starts_with("find-renames=") || other.starts_with("rename-threshold=") => {
                let val = other.split_once('=').unwrap().1.trim_end_matches('%');
                let pct = val.parse::<u8>().map_err(|_| {
                    Error::Refused(format!("invalid rename threshold in -X {}", other))
                })?;
                if pct > 100 {
                    return Err(Error::Refused(format!(
                        "invalid rename threshold in -X {}",
                        other
                    )));
                }
                m.detect_renames = true;
                m.rename_threshold = pct;
            }
            other if other.starts_with("diff-algorithm=") || other.starts_with("subtree=") => {}
            other => {
                return Err(Error::Refused(format!(
                    "unknown strategy option: '{}'",
                    other
                )));
            }
        }
    }

    Ok(m)
}

// ===========================================================================
// Worktree safety checks & untouched dirty worktree preservation
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TreeLeaf {
    mode: FileMode,
    oid: ObjectId,
}

enum SavedWorktreeEntry {
    Missing,
    Regular { bytes: Vec<u8>, executable: bool },
    Symlink { target: Vec<u8> },
}

/// Validates worktree safety before calling `apply_merge_to_worktree`, preserves any untouched
/// locally dirty worktree files across materialization, and updates `index` in place.
fn apply_merge_safely(
    repo: &RepoPaths,
    work_tree: &Path,
    odb: &Odb,
    index: &mut Index,
    ours_leaves: &BTreeMap<Vec<u8>, TreeLeaf>,
    merge_result: &mut MergeResult,
) -> Result<()> {
    let target_tree_id = merge_result
        .tree
        .ok_or_else(|| Error::Refused("merge result has no tree".to_string()))?;
    let target_leaves = flatten_tree(odb, &target_tree_id)?;

    let mut conflicted_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    for p in merge_result.index.unmerged_paths() {
        conflicted_paths.insert(p);
    }
    for c in &merge_result.conflicts {
        conflicted_paths.insert(c.path.clone());
    }

    let mut old_stage0: BTreeMap<Vec<u8>, IndexEntry> = BTreeMap::new();
    for entry in index.entries() {
        if entry.stage() == 0 {
            old_stage0.insert(entry.path().to_vec(), entry.clone());
        }
    }

    let mut all_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    for p in ours_leaves.keys() {
        all_paths.insert(p.clone());
    }
    for p in target_leaves.keys() {
        all_paths.insert(p.clone());
    }
    for p in &conflicted_paths {
        all_paths.insert(p.clone());
    }

    let mut dirty_touched: Vec<String> = Vec::new();
    let mut untracked_clobber: Vec<String> = Vec::new();
    let mut saved_untouched: Vec<(Vec<u8>, SavedWorktreeEntry, StatData)> = Vec::new();

    for path in &all_paths {
        let ours_leaf = ours_leaves.get(path).copied();
        let target_leaf = target_leaves.get(path).copied();
        let is_touched = conflicted_paths.contains(path) || ours_leaf != target_leaf;
        let fs_path = join_repo_path(work_tree, path)?;

        if is_touched {
            if let Some(old_entry) = old_stage0.get(path) {
                if is_worktree_entry_dirty(work_tree, index, old_entry, &fs_path)? {
                    dirty_touched.push(String::from_utf8_lossy(path).into_owned());
                }
            } else if target_leaf.is_some() {
                if has_untracked_obstruction(
                    work_tree,
                    &fs_path,
                    path,
                    &old_stage0,
                    &target_leaves,
                )? {
                    untracked_clobber.push(String::from_utf8_lossy(path).into_owned());
                }
            }
        } else if let Some(old_entry) = old_stage0.get(path) {
            // Untouched tracked file: if dirty or missing on disk, snapshot so we can preserve it.
            if let Some(saved) = snapshot_if_dirty_or_missing(&fs_path, old_entry)? {
                saved_untouched.push((path.clone(), saved, *old_entry.stat()));
            }
        }
    }

    if !dirty_touched.is_empty() {
        return Err(Error::Refused(format!(
            "Your local changes to the following files would be overwritten by merge:\n\t{}\nPlease commit your changes or stash them before you merge.\nAborting",
            dirty_touched.join("\n\t")
        )));
    }
    if !untracked_clobber.is_empty() {
        return Err(Error::Refused(format!(
            "The following untracked working tree files would be overwritten by merge:\n\t{}\nPlease move or remove them before you merge.\nAborting",
            untracked_clobber.join("\n\t")
        )));
    }

    // Before materializing files replacing directories (D/F transitions), prune any empty
    // nested subdirectories under those target file paths so `apply_merge_to_worktree` can
    // cleanly remove the now-empty directory after deleting its tracked files.
    for (rel, leaf) in &target_leaves {
        if leaf.mode != FileMode::Gitlink {
            let fs_path = join_repo_path(work_tree, rel)?;
            if fs::symlink_metadata(&fs_path).is_ok_and(|m| m.is_dir()) {
                prune_empty_subdirs(&fs_path);
            }
        }
    }

    // Materialize the merge result and write `.git/index` atomically.
    apply_merge_to_worktree(repo, odb, merge_result)?;

    // Restore any untouched dirty worktree files that `apply_merge_to_worktree` refreshed,
    // keeping their index stat cache stale so `status` and `reset --merge` see them accurately.
    if !saved_untouched.is_empty() {
        for (rel, saved, old_stat) in &saved_untouched {
            let fs_path = join_repo_path(work_tree, rel)?;
            restore_saved_worktree_entry(&fs_path, saved)?;
            if let Some(entry) = merge_result.index.get_mut(rel, 0) {
                // Zero stat if `old_stat` could coincidentally match the restored metadata.
                let new_stat = match fs::symlink_metadata(&fs_path) {
                    Ok(meta) if old_stat.matches(&StatData::from_metadata(&meta)) => {
                        StatData::default()
                    }
                    _ => *old_stat,
                };
                entry.set_stat(new_stat);
            }
        }
        merge_result
            .index
            .write_and_update_mtime(&repo.index_path(), &IndexWriteOptions::default())?;
    }

    *index = merge_result.index.clone();
    Ok(())
}

fn is_worktree_entry_dirty(
    _work_tree: &Path,
    _index: &Index,
    entry: &IndexEntry,
    fs_path: &Path,
) -> Result<bool> {
    let meta = match fs::symlink_metadata(fs_path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(Error::Io(e)),
    };

    if entry.mode() == FileMode::Gitlink.to_octal() {
        return Ok(!meta.is_dir());
    }

    if meta.is_dir() {
        // Directory replacing a file is dirty if non-empty.
        return Ok(fs::read_dir(fs_path)?.next().is_some());
    }

    let Some(cur_mode) = canonical_mode_from_metadata(&meta) else {
        return Ok(true);
    };
    if cur_mode != entry.mode() {
        return Ok(true);
    }

    let cur_stat = StatData::from_metadata(&meta);
    if !entry.stat().is_zero() && entry.stat().matches(&cur_stat) {
        // Fast stat match; verify hash only if needed when size matches.
        // For safety on freshly written files within the same second (racy-git), hash below.
        let bytes = read_worktree_blob_bytes(fs_path, cur_mode)?;
        let actual_id = hash_object(ObjectKind::Blob, &bytes);
        return Ok(actual_id != *entry.id());
    }

    let bytes = read_worktree_blob_bytes(fs_path, cur_mode)?;
    let actual_id = hash_object(ObjectKind::Blob, &bytes);
    Ok(actual_id != *entry.id())
}

fn snapshot_if_dirty_or_missing(
    fs_path: &Path,
    entry: &IndexEntry,
) -> Result<Option<SavedWorktreeEntry>> {
    if entry.mode() == FileMode::Gitlink.to_octal() {
        return Ok(None);
    }
    let meta = match fs::symlink_metadata(fs_path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return Ok(Some(SavedWorktreeEntry::Missing));
        }
        Err(e) => return Err(Error::Io(e)),
    };
    if meta.is_dir() {
        return Ok(None);
    }
    let Some(cur_mode) = canonical_mode_from_metadata(&meta) else {
        return Ok(None);
    };
    let bytes = read_worktree_blob_bytes(fs_path, cur_mode)?;
    let actual_id = hash_object(ObjectKind::Blob, &bytes);
    if cur_mode == entry.mode() && actual_id == *entry.id() {
        return Ok(None);
    }
    if cur_mode == FileMode::Symlink.to_octal() {
        Ok(Some(SavedWorktreeEntry::Symlink { target: bytes }))
    } else {
        Ok(Some(SavedWorktreeEntry::Regular {
            bytes,
            executable: cur_mode == FileMode::Executable.to_octal(),
        }))
    }
}

fn restore_saved_worktree_entry(fs_path: &Path, saved: &SavedWorktreeEntry) -> Result<()> {
    match saved {
        SavedWorktreeEntry::Missing => match fs::remove_file(fs_path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(Error::Io(e)),
        },
        SavedWorktreeEntry::Regular { bytes, executable } => {
            if let Some(parent) = fs_path.parent() {
                fs::create_dir_all(parent)?;
            }
            if fs::symlink_metadata(fs_path)
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(false)
            {
                fs::remove_file(fs_path)?;
            }
            fs::write(fs_path, bytes)?;
            set_file_mode(fs_path, *executable)?;
            Ok(())
        }
        SavedWorktreeEntry::Symlink { target } => {
            if let Some(parent) = fs_path.parent() {
                fs::create_dir_all(parent)?;
            }
            match fs::symlink_metadata(fs_path) {
                Ok(_) => fs::remove_file(fs_path)?,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(Error::Io(e)),
            }
            create_symlink(target, fs_path)?;
            Ok(())
        }
    }
}

fn has_untracked_obstruction(
    work_tree: &Path,
    fs_path: &Path,
    rel: &[u8],
    old_stage0: &BTreeMap<Vec<u8>, IndexEntry>,
    target_leaves: &BTreeMap<Vec<u8>, TreeLeaf>,
) -> Result<bool> {
    if let Ok(meta) = fs::symlink_metadata(fs_path) {
        if meta.is_dir() {
            if dir_has_obstruction(work_tree, fs_path, rel, old_stage0, target_leaves)? {
                return Ok(true);
            }
        } else {
            return Ok(true);
        }
    }
    // Check if an untracked file blocks any ancestor directory component.
    let mut cur = Vec::new();
    for (i, part) in rel.split(|&b| b == b'/').enumerate() {
        if i > 0 {
            cur.push(b'/');
        }
        cur.extend_from_slice(part);
        if cur.len() == rel.len() {
            break;
        }
        if old_stage0.contains_key(&cur) {
            continue;
        }
        let anc_path = join_repo_path(work_tree, &cur)?;
        if let Ok(meta) = fs::symlink_metadata(&anc_path) {
            if !meta.is_dir() {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Recursively inspects an existing directory at `dir_path` (repo-relative `rel_prefix`) to
/// determine whether replacing it with a file would lose untracked files or overwrite a tracked
/// file that is not being cleanly removed by the merge.
fn dir_has_obstruction(
    work_tree: &Path,
    dir_path: &Path,
    rel_prefix: &[u8],
    old_stage0: &BTreeMap<Vec<u8>, IndexEntry>,
    target_leaves: &BTreeMap<Vec<u8>, TreeLeaf>,
) -> Result<bool> {
    let entries = match fs::read_dir(dir_path) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(Error::Io(e)),
    };
    let empty_index = Index::new();
    for entry_res in entries {
        let entry = entry_res?;
        let child_path = entry.path();
        let name_bytes = path_to_bytes(Path::new(&entry.file_name()));
        let mut child_rel = Vec::with_capacity(rel_prefix.len() + 1 + name_bytes.len());
        child_rel.extend_from_slice(rel_prefix);
        child_rel.push(b'/');
        child_rel.extend_from_slice(&name_bytes);

        let meta = match fs::symlink_metadata(&child_path) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(Error::Io(e)),
        };

        if meta.is_dir() {
            if let Some(old_entry) = old_stage0.get(&child_rel) {
                if old_entry.mode() == FileMode::Gitlink.to_octal() {
                    if target_leaves.contains_key(&child_rel) {
                        return Ok(true);
                    }
                    continue;
                }
            }
            if dir_has_obstruction(work_tree, &child_path, &child_rel, old_stage0, target_leaves)? {
                return Ok(true);
            }
        } else {
            let Some(old_entry) = old_stage0.get(&child_rel) else {
                // Untracked file inside the directory being replaced by a file.
                return Ok(true);
            };
            if target_leaves.contains_key(&child_rel) {
                return Ok(true);
            }
            if is_worktree_entry_dirty(work_tree, &empty_index, old_entry, &child_path)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Removes empty subdirectories inside `dir` (bottom-up), leaving `dir` itself and any
/// non-empty entries intact.
fn prune_empty_subdirs(dir: &Path) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if fs::symlink_metadata(&p).is_ok_and(|m| m.is_dir()) {
            prune_empty_subdirs(&p);
            let _ = fs::remove_dir(&p);
        }
    }
}

fn read_worktree_blob_bytes(fs_path: &Path, mode: u32) -> Result<Vec<u8>> {
    if mode == FileMode::Symlink.to_octal() {
        let target = fs::read_link(fs_path)?;
        return Ok(path_to_bytes(&target));
    }
    Ok(fs::read(fs_path)?)
}

// ===========================================================================
// Tree / Index / ODB / Identity helpers
// ===========================================================================

fn require_work_tree(repo: &RepoPaths) -> Result<&Path> {
    repo.work_tree()
        .ok_or_else(|| Error::Refused("this operation must be run in a work tree".to_string()))
}

fn empty_tree_id() -> ObjectId {
    ObjectId::from_hex(EMPTY_TREE_HEX).expect("valid empty tree oid")
}

fn short_oid(oid: &ObjectId) -> String {
    oid.abbreviated(7)
}

fn peel_to_commit(odb: &Odb, id: &ObjectId) -> Result<(ObjectId, Commit)> {
    let peeled_id = peel(odb, id, ObjectKind::Commit)?.ok_or_else(|| {
        Error::Refused(format!("object {} cannot be peeled to a commit", id.to_hex()))
    })?;
    let obj = odb
        .read(&peeled_id)?
        .ok_or_else(|| Error::Other(format!("missing commit object {}", peeled_id.to_hex())))?;
    if obj.kind() != ObjectKind::Commit {
        return Err(Error::Refused(format!(
            "object {} is not a commit",
            peeled_id.to_hex()
        )));
    }
    Ok((peeled_id, Commit::parse(obj.data())?))
}

fn resolve_todo_commit(odb: &Odb, item: &TodoItem) -> Result<ObjectId> {
    if let Some(oid) = item.commit {
        return Ok(oid);
    }
    let Some(spec) = item.commit_spec() else {
        return Err(Error::Refused(format!(
            "missing commit in todo line '{}'",
            item.raw
        )));
    };
    let matches = odb.resolve_prefix(spec)?;
    if matches.len() == 1 {
        return Ok(matches[0]);
    }
    let commits: Vec<ObjectId> = matches
        .into_iter()
        .filter(|id| {
            odb.read_header(id)
                .ok()
                .flatten()
                .map(|(k, _)| k == ObjectKind::Commit)
                .unwrap_or(false)
        })
        .collect();
    if commits.len() == 1 {
        Ok(commits[0])
    } else {
        Err(Error::Refused(format!(
            "could not resolve commit '{}' in todo",
            spec
        )))
    }
}

fn commit_tree_or_empty(odb: &Odb, commit_oid: Option<ObjectId>) -> Result<ObjectId> {
    match commit_oid {
        Some(cid) => Ok(*peel_to_commit(odb, &cid)?.1.tree()),
        None => Ok(empty_tree_id()),
    }
}

fn flatten_tree(odb: &Odb, tree_id: &ObjectId) -> Result<BTreeMap<Vec<u8>, TreeLeaf>> {
    let mut leaves = BTreeMap::new();
    let mut prefix = Vec::new();
    flatten_tree_rec(odb, tree_id, &mut prefix, &mut leaves)?;
    Ok(leaves)
}

fn flatten_tree_rec(
    odb: &Odb,
    tree_id: &ObjectId,
    prefix: &mut Vec<u8>,
    out: &mut BTreeMap<Vec<u8>, TreeLeaf>,
) -> Result<()> {
    let tree = match odb.read(tree_id)? {
        Some(obj) => {
            if obj.kind() != ObjectKind::Tree {
                return Err(Error::Other(format!(
                    "expected tree object for {}",
                    tree_id.to_hex()
                )));
            }
            Tree::parse(obj.data())?
        }
        None if *tree_id == empty_tree_id() => Tree::new(),
        None => {
            return Err(Error::Other(format!(
                "missing tree object {}",
                tree_id.to_hex()
            )));
        }
    };
    let base_len = prefix.len();
    for entry in tree.entries() {
        prefix.truncate(base_len);
        if base_len > 0 {
            prefix.push(b'/');
        }
        prefix.extend_from_slice(entry.name());
        if entry.mode() == FileMode::Tree {
            flatten_tree_rec(odb, entry.id(), prefix, out)?;
        } else {
            out.insert(
                prefix.clone(),
                TreeLeaf {
                    mode: entry.mode(),
                    oid: *entry.id(),
                },
            );
        }
    }
    prefix.truncate(base_len);
    Ok(())
}

fn index_from_leaves(leaves: &BTreeMap<Vec<u8>, TreeLeaf>) -> Index {
    let mut idx = Index::new();
    for (path, leaf) in leaves {
        idx.insert(IndexEntry::new(
            StatData::default(),
            leaf.mode.to_octal(),
            leaf.oid,
            0,
            path.clone(),
            rgit_index_worktree::EntryFlags::default(),
        ));
    }
    idx
}

fn index_differs_from_tree(index: &Index, tree_leaves: &BTreeMap<Vec<u8>, TreeLeaf>) -> bool {
    let mut stage0_count = 0usize;
    for entry in index.entries() {
        if entry.stage() != 0 {
            return true;
        }
        stage0_count += 1;
        match tree_leaves.get(entry.path()) {
            Some(leaf) if leaf.oid == *entry.id() && leaf.mode.to_octal() == entry.mode() => {}
            _ => return true,
        }
    }
    stage0_count != tree_leaves.len()
}

fn collect_conflict_path_strings(result: &MergeResult) -> Vec<String> {
    let mut paths: Vec<String> = result
        .index
        .unmerged_paths()
        .into_iter()
        .map(|p| String::from_utf8_lossy(&p).into_owned())
        .collect();
    if paths.is_empty() {
        paths = result
            .conflicts
            .iter()
            .map(|c| String::from_utf8_lossy(&c.path).into_owned())
            .collect();
    }
    paths.sort();
    paths.dedup();
    paths
}

const AUTO_COMMENT_CHARS: &[char] = &['#', ';', '@', '!', '$', '%', '^', '&', '|', ':'];

fn config_comment_char(cfg: Option<&Config>) -> char {
    let Some(raw) = cfg.and_then(|c| c.get("core.commentchar")) else {
        return '#';
    };
    if raw.eq_ignore_ascii_case("auto") {
        return '#';
    }
    let mut chars = raw.chars();
    match (chars.next(), chars.next()) {
        (Some(ch), None) => ch,
        _ => '#',
    }
}

/// Mirrors Git 2.39.5 `adjust_comment_line_char` in `builtin/commit.c`: when `core.commentChar`
/// is `auto`, selects the first character from `#;@!$%^&|:` that does not begin any line in
/// `message` (falling back to `#` if all 10 candidates appear).
fn resolve_continue_comment_char(cfg: Option<&Config>, message: &str) -> char {
    let is_auto = cfg
        .and_then(|c| c.get("core.commentchar"))
        .is_some_and(|raw| raw.eq_ignore_ascii_case("auto"));
    if !is_auto {
        return config_comment_char(cfg);
    }
    let mut used = [false; 10];
    for line in message.lines() {
        if let Some(first) = line.chars().next() {
            for (i, &cand) in AUTO_COMMENT_CHARS.iter().enumerate() {
                if first == cand {
                    used[i] = true;
                }
            }
        }
    }
    for (i, &cand) in AUTO_COMMENT_CHARS.iter().enumerate() {
        if !used[i] {
            return cand;
        }
    }
    '#'
}

fn format_conflict_merge_msg_with_comment_char<S: AsRef<str>>(
    message: &str,
    conflict_paths: &[S],
    comment_char: char,
) -> String {
    if comment_char == '#' {
        return format_conflict_merge_msg(message, conflict_paths);
    }
    let mut out = message.to_string();
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    if !conflict_paths.is_empty() {
        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        out.push(comment_char);
        out.push_str(" Conflicts:\n");
        let mut sorted: Vec<&str> = conflict_paths.iter().map(AsRef::as_ref).collect();
        sorted.sort();
        sorted.dedup();
        for path in sorted {
            out.push(comment_char);
            out.push('\t');
            out.push_str(path);
            out.push('\n');
        }
    }
    out
}

fn resolve_committer_signature(cfg: Option<&Config>) -> Signature {
    let name = env_non_empty("GIT_COMMITTER_NAME")
        .or_else(|| cfg.and_then(|c| c.get("committer.name")))
        .or_else(|| cfg.and_then(|c| c.get("user.name")))
        .or_else(|| env_non_empty("USER"))
        .unwrap_or_else(|| "unknown".to_string());
    let email = env_non_empty("GIT_COMMITTER_EMAIL")
        .or_else(|| cfg.and_then(|c| c.get("committer.email")))
        .or_else(|| cfg.and_then(|c| c.get("user.email")))
        .or_else(|| env_non_empty("EMAIL"))
        .unwrap_or_else(|| "unknown@localhost".to_string());
    let ts = env_non_empty("GIT_COMMITTER_DATE")
        .and_then(|raw| parse_git_env_timestamp(&raw))
        .unwrap_or_else(now_timestamp);
    Signature::new(name, email, ts)
}

fn resolve_revert_author_signature(cfg: Option<&Config>, committer: &Signature) -> Signature {
    let name = env_non_empty("GIT_AUTHOR_NAME")
        .or_else(|| cfg.and_then(|c| c.get("author.name")))
        .or_else(|| cfg.and_then(|c| c.get("user.name")))
        .or_else(|| env_non_empty("USER"))
        .unwrap_or_else(|| committer.name().to_string());
    let email = env_non_empty("GIT_AUTHOR_EMAIL")
        .or_else(|| cfg.and_then(|c| c.get("author.email")))
        .or_else(|| cfg.and_then(|c| c.get("user.email")))
        .or_else(|| env_non_empty("EMAIL"))
        .unwrap_or_else(|| committer.email().to_string());
    let ts = env_non_empty("GIT_AUTHOR_DATE")
        .and_then(|raw| parse_git_env_timestamp(&raw))
        .unwrap_or_else(|| {
            if env_non_empty("GIT_COMMITTER_DATE").is_some() {
                now_timestamp()
            } else {
                *committer.when()
            }
        });
    Signature::new(name, email, ts)
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.is_empty())
}

fn parse_git_env_timestamp(raw: &str) -> Option<Timestamp> {
    let trimmed = raw.trim();
    let normalized = trimmed.strip_prefix('@').unwrap_or(trimmed);
    Timestamp::parse(normalized).ok()
}

fn now_timestamp() -> Timestamp {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    Timestamp::new(secs, 0)
}

fn join_repo_path(work_tree: &Path, rel: &[u8]) -> Result<PathBuf> {
    let rel_path = bytes_to_path(rel);
    if rel_path.is_absolute() {
        return Err(Error::Refused(format!(
            "refusing to access absolute path '{}'",
            String::from_utf8_lossy(rel)
        )));
    }
    for comp in rel_path.components() {
        match comp {
            Component::Normal(name) if name == ".git" => {
                return Err(Error::Refused(format!(
                    "refusing to access path inside '.git': '{}'",
                    String::from_utf8_lossy(rel)
                )));
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(Error::Refused(format!(
                    "refusing to access invalid path '{}'",
                    String::from_utf8_lossy(rel)
                )));
            }
            _ => {}
        }
    }
    Ok(work_tree.join(rel_path))
}

#[cfg(unix)]
fn bytes_to_path(bytes: &[u8]) -> PathBuf {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    PathBuf::from(OsStr::from_bytes(bytes))
}

#[cfg(not(unix))]
fn bytes_to_path(bytes: &[u8]) -> PathBuf {
    PathBuf::from(String::from_utf8_lossy(bytes).into_owned())
}

#[cfg(unix)]
fn path_to_bytes(path: &Path) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt;
    path.as_os_str().as_bytes().to_vec()
}

#[cfg(not(unix))]
fn path_to_bytes(path: &Path) -> Vec<u8> {
    path.to_string_lossy().into_owned().into_bytes()
}

#[cfg(unix)]
fn create_symlink(target_bytes: &[u8], link_path: &Path) -> Result<()> {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    std::os::unix::fs::symlink(OsStr::from_bytes(target_bytes), link_path)?;
    Ok(())
}

#[cfg(not(unix))]
fn create_symlink(target_bytes: &[u8], link_path: &Path) -> Result<()> {
    fs::write(link_path, target_bytes)?;
    Ok(())
}

#[cfg(unix)]
fn set_file_mode(path: &Path, executable: bool) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let mode = if executable { 0o755 } else { 0o644 };
    fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
    Ok(())
}

#[cfg(not(unix))]
fn set_file_mode(_path: &Path, _executable: bool) -> Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sequencer::state::{read_auto_merge, read_merge_msg};
    use rgit_object::TreeEntry;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestRepo {
        root: PathBuf,
        repo: RepoPaths,
        odb: Odb,
        refs: RefStore,
        index: Index,
    }

    impl TestRepo {
        fn new(tag: &str) -> Self {
            let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "rgit-cp-test-{}-{}-{}",
                std::process::id(),
                tag,
                n
            ));
            let _ = fs::remove_dir_all(&root);
            let git_dir = root.join(".git");
            fs::create_dir_all(git_dir.join("objects/info")).unwrap();
            fs::create_dir_all(git_dir.join("objects/pack")).unwrap();
            fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
            fs::create_dir_all(git_dir.join("refs/tags")).unwrap();
            fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();
            fs::write(
                git_dir.join("config"),
                concat!(
                    "[core]\n",
                    "\trepositoryformatversion = 0\n",
                    "\tfilemode = true\n",
                    "\tbare = false\n",
                    "[user]\n",
                    "\tname = Test Committer\n",
                    "\temail = committer@example.com\n",
                ),
            )
            .unwrap();
            let repo = RepoPaths::from_git_dir(&git_dir, Some(root.clone())).unwrap();
            let odb = Odb::open_repo(&repo).unwrap();
            let refs = RefStore::open(&repo).unwrap();
            let index = Index::new();
            Self {
                root,
                repo,
                odb,
                refs,
                index,
            }
        }

        fn work_tree(&self) -> &Path {
            self.repo.work_tree().unwrap()
        }

        fn git_dir(&self) -> &Path {
            self.repo.git_dir()
        }

        fn make_tree(&self, files: &[(&str, &[u8])]) -> ObjectId {
            let mut tree = Tree::new();
            for &(name, data) in files {
                let blob_id = self.odb.write(ObjectKind::Blob, data).unwrap();
                tree.insert(TreeEntry::new(FileMode::Regular, name.as_bytes(), blob_id));
            }
            self.odb
                .write(ObjectKind::Tree, &tree.serialize())
                .unwrap()
        }

        fn commit_raw(
            &self,
            parents: Vec<ObjectId>,
            files: &[(&str, &[u8])],
            author: Signature,
            committer: Signature,
            msg: &str,
        ) -> ObjectId {
            let tree_id = self.make_tree(files);
            let body = if msg.ends_with('\n') || msg.is_empty() {
                msg.to_string()
            } else {
                format!("{}\n", msg)
            };
            let commit = Commit::new(tree_id, parents, author, committer, Vec::new(), body);
            self.odb
                .write(ObjectKind::Commit, &commit.serialize())
                .unwrap()
        }

        fn commit_with_author(
            &self,
            parents: Vec<ObjectId>,
            files: &[(&str, &[u8])],
            author_name: &str,
            author_email: &str,
            ts: i64,
            msg: &str,
        ) -> ObjectId {
            let author = Signature::new(author_name, author_email, Timestamp::new(ts, -480));
            let committer = Signature::new(
                "Orig Committer",
                "orig@example.com",
                Timestamp::new(ts + 10, 0),
            );
            self.commit_raw(parents, files, author, committer, msg)
        }

        fn commit(&self, parents: Vec<ObjectId>, files: &[(&str, &[u8])], msg: &str) -> ObjectId {
            self.commit_with_author(
                parents,
                files,
                "Alice Author",
                "alice@example.com",
                1_700_000_000,
                msg,
            )
        }

        fn checkout_commit(&mut self, oid: ObjectId) {
            let head_ref = RefName::from_raw("HEAD");
            self.refs.update(&head_ref, &oid, None, None).unwrap();
            reset(
                &self.repo,
                &self.odb,
                &self.refs,
                &mut self.index,
                &ResetOptions {
                    kind: ResetKind::Hard,
                    target: Some(oid),
                    pathspec: None,
                    record_orig_head: false,
                },
            )
            .unwrap();
        }

        fn read_commit(&self, oid: &ObjectId) -> Commit {
            let obj = self.odb.read(oid).unwrap().expect("commit exists");
            Commit::parse(obj.data()).unwrap()
        }

        fn head_oid(&self) -> Option<ObjectId> {
            self.refs.read_head().unwrap().id()
        }

        fn read_file(&self, rel: &str) -> String {
            fs::read_to_string(self.work_tree().join(rel)).unwrap()
        }

        fn write_file(&self, rel: &str, content: &str) {
            let path = self.work_tree().join(rel);
            if let Some(p) = path.parent() {
                fs::create_dir_all(p).unwrap();
            }
            fs::write(path, content).unwrap();
        }

        fn stage_file(&mut self, rel: &str, content: &str) {
            self.write_file(rel, content);
            let blob_id = self.odb.write(ObjectKind::Blob, content.as_bytes()).unwrap();
            let path_bytes = rel.as_bytes().to_vec();
            self.index.remove(&path_bytes, None);
            let meta = fs::symlink_metadata(self.work_tree().join(rel)).unwrap();
            self.index.insert(IndexEntry::new(
                StatData::from_metadata(&meta),
                FileMode::Regular.to_octal(),
                blob_id,
                0,
                path_bytes,
                rgit_index_worktree::EntryFlags::default(),
            ));
            self.index
                .write_and_update_mtime(&self.repo.index_path(), &IndexWriteOptions::default())
                .unwrap();
        }

        fn remove_from_index(&mut self, rel: &str) {
            let path_bytes = rel.as_bytes().to_vec();
            self.index.remove(&path_bytes, None);
            let _ = fs::remove_file(self.work_tree().join(rel));
            self.index
                .write_and_update_mtime(&self.repo.index_path(), &IndexWriteOptions::default())
                .unwrap();
        }

        fn expected_committer_sob(&self) -> String {
            let cfg = Config::load(self.git_dir()).ok();
            let sig = resolve_committer_signature(cfg.as_ref());
            format!("Signed-off-by: {} <{}>", sig.name(), sig.email())
        }
    }

    impl Drop for TestRepo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    // -----------------------------------------------------------------------
    // 1. Single-commit cherry-pick: clean, author preservation, reflog, no sequencer dir
    // -----------------------------------------------------------------------

    #[test]
    fn single_cherry_pick_clean_preserves_author_reflog_and_omits_sequencer_dir() {
        let mut t = TestRepo::new("single-clean");
        let base = t.commit(vec![], &[("a.txt", b"base\n")], "initial");
        let side = t.commit_with_author(
            vec![base],
            &[("a.txt", b"base\n"), ("b.txt", b"from side\n")],
            "Bob Side",
            "bob@example.com",
            1_700_000_500,
            "add b from side",
        );
        let main_tip = t.commit(vec![base], &[("a.txt", b"main\n")], "edit a on main");
        t.checkout_commit(main_tip);

        let res = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[side],
            &CherryPickOptions::default(),
        )
        .unwrap();

        assert_eq!(res.status, SequencerStatus::Completed);
        assert_eq!(res.commits.len(), 1);
        assert_eq!(res.head, Some(res.commits[0]));
        assert_eq!(t.head_oid(), Some(res.commits[0]));
        assert_eq!(t.read_file("a.txt"), "main\n");
        assert_eq!(t.read_file("b.txt"), "from side\n");

        // Author preserved from picked commit; committer is current repo identity.
        let picked = t.read_commit(&res.commits[0]);
        assert_eq!(picked.parents(), &[main_tip]);
        assert_eq!(picked.author().name(), "Bob Side");
        assert_eq!(picked.author().email(), "bob@example.com");
        assert_eq!(picked.author().when().seconds(), 1_700_000_500);
        assert_eq!(picked.message(), "add b from side\n");

        // No `.git/sequencer/` or pseudorefs left behind.
        assert!(!SequencerState::exists(t.git_dir()));
        assert_eq!(read_cherry_pick_head(t.git_dir()).unwrap(), None);
        assert_eq!(read_merge_msg(t.git_dir()).unwrap(), None);

        // Reflog matches Git 2.39.5 `cherry-pick: <subject>`.
        let reflog = t.refs.reflog("HEAD").unwrap();
        assert_eq!(
            reflog.last().unwrap().message(),
            "cherry-pick: add b from side"
        );
    }

    // -----------------------------------------------------------------------
    // 2. Single-commit cherry-pick conflict -> resolve -> --continue
    // -----------------------------------------------------------------------

    #[test]
    fn single_cherry_pick_conflict_writes_pseudorefs_and_continue_strips_conflicts_footer() {
        let mut t = TestRepo::new("single-conflict-continue");
        let base = t.commit(vec![], &[("a.txt", b"line1\nline2\n")], "base");
        let ours = t.commit(vec![base], &[("a.txt", b"ours\nline2\n")], "ours edit");
        let theirs = t.commit_with_author(
            vec![base],
            &[("a.txt", b"theirs\nline2\n")],
            "Theirs Author",
            "theirs@example.com",
            1_700_001_000,
            "theirs edit",
        );
        t.checkout_commit(ours);

        let res = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[theirs],
            &CherryPickOptions::default(),
        )
        .unwrap();

        assert_eq!(res.status, SequencerStatus::Conflicts);
        assert_eq!(res.stopped_commit, Some(theirs));
        assert!(res.commits.is_empty());
        assert_eq!(res.head, Some(ours));
        assert!(!res.conflicts.is_empty());
        assert!(t.index.has_conflicts());

        // Single-commit conflict MUST NOT create `.git/sequencer/`.
        assert!(!SequencerState::exists(t.git_dir()));
        assert_eq!(read_cherry_pick_head(t.git_dir()).unwrap(), Some(theirs));
        assert!(read_auto_merge(t.git_dir()).unwrap().is_some());

        let merge_msg = read_merge_msg(t.git_dir()).unwrap().unwrap();
        assert!(merge_msg.contains("theirs edit"));
        assert!(merge_msg.contains("# Conflicts:\n#\ta.txt\n"));

        // Conflict markers in working tree reference HEAD and `<short> (<subject>)`.
        let wt = t.read_file("a.txt");
        assert!(wt.contains("<<<<<<< HEAD\nours\n=======\ntheirs\n>>>>>>> "));
        assert!(wt.contains("(theirs edit)"));

        // `--continue` refuses while unmerged entries remain.
        assert!(cherry_pick_continue(&t.repo, &t.odb, &t.refs, &mut t.index).is_err());

        // Resolve conflict and stage.
        t.stage_file("a.txt", "resolved\nline2\n");

        let cont = cherry_pick_continue(&t.repo, &t.odb, &t.refs, &mut t.index).unwrap();
        assert_eq!(cont.status, SequencerStatus::Completed);
        assert_eq!(cont.commits.len(), 1);
        let new_commit = t.read_commit(&cont.commits[0]);
        assert_eq!(new_commit.parents(), &[ours]);
        assert_eq!(new_commit.author().name(), "Theirs Author");
        // `# Conflicts:` footer stripped on `--continue`.
        assert_eq!(new_commit.message(), "theirs edit\n");
        assert_eq!(read_cherry_pick_head(t.git_dir()).unwrap(), None);
        assert_eq!(read_merge_msg(t.git_dir()).unwrap(), None);
        assert_eq!(read_auto_merge(t.git_dir()).unwrap(), None);

        // Continue reflog matches Git 2.39.5 `commit (cherry-pick): <subject>`.
        let reflog = t.refs.reflog("HEAD").unwrap();
        assert_eq!(
            reflog.last().unwrap().message(),
            "commit (cherry-pick): theirs edit"
        );
    }

    // -----------------------------------------------------------------------
    // 3. Multi-commit cherry-pick: conflict mid-sequence -> --continue / --skip / --abort
    // -----------------------------------------------------------------------

    #[test]
    fn multi_commit_cherry_pick_conflict_then_continue_completes_sequence() {
        let mut t = TestRepo::new("multi-continue");
        let base = t.commit(vec![], &[("a.txt", b"base\n")], "base");
        let ours = t.commit(vec![base], &[("a.txt", b"ours\n")], "ours");

        let c1 = t.commit(vec![base], &[("a.txt", b"base\n"), ("f1.txt", b"1\n")], "add f1");
        let c2 = t.commit(
            vec![c1],
            &[("a.txt", b"theirs\n"), ("f1.txt", b"1\n")],
            "conflict a",
        );
        let c3 = t.commit(
            vec![c2],
            &[("a.txt", b"theirs\n"), ("f1.txt", b"1\n"), ("f3.txt", b"3\n")],
            "add f3",
        );

        t.checkout_commit(ours);

        let res = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1, c2, c3],
            &CherryPickOptions::default(),
        )
        .unwrap();

        assert_eq!(res.status, SequencerStatus::Conflicts);
        assert_eq!(res.commits.len(), 1);
        let picked_c1 = res.commits[0];
        assert_eq!(res.stopped_commit, Some(c2));
        assert_eq!(t.head_oid(), Some(picked_c1));

        // `.git/sequencer/` exists with head=ours, abort-safety=picked_c1, todo=[c2, c3].
        assert!(SequencerState::exists(t.git_dir()));
        let seq = SequencerState::read(t.git_dir()).unwrap();
        assert_eq!(seq.head, ours);
        assert_eq!(seq.abort_safety, Some(picked_c1));
        assert_eq!(seq.todo.len(), 2);
        assert_eq!(seq.todo[0].commit, Some(c2));
        assert_eq!(seq.todo[1].commit, Some(c3));

        // Resolve c2 conflict and continue -> should commit c2 and c3 and clean up sequencer.
        t.stage_file("a.txt", "merged\n");
        let cont = cherry_pick_continue(&t.repo, &t.odb, &t.refs, &mut t.index).unwrap();
        assert_eq!(cont.status, SequencerStatus::Completed);
        assert_eq!(cont.commits.len(), 2);
        assert!(!SequencerState::exists(t.git_dir()));
        assert_eq!(t.read_file("a.txt"), "merged\n");
        assert_eq!(t.read_file("f1.txt"), "1\n");
        assert_eq!(t.read_file("f3.txt"), "3\n");
    }

    #[test]
    fn multi_commit_cherry_pick_skip_preserves_untouched_dirty_and_resumes_todo() {
        let mut t = TestRepo::new("multi-skip");
        let base = t.commit(
            vec![],
            &[("a.txt", b"base\n"), ("keep.txt", b"clean\n")],
            "base",
        );
        let ours = t.commit(
            vec![base],
            &[("a.txt", b"ours\n"), ("keep.txt", b"clean\n")],
            "ours",
        );
        let c1 = t.commit(
            vec![base],
            &[("a.txt", b"theirs\n"), ("keep.txt", b"clean\n")],
            "conflict c1",
        );
        let c2 = t.commit(
            vec![c1],
            &[
                ("a.txt", b"theirs\n"),
                ("keep.txt", b"clean\n"),
                ("c2.txt", b"two\n"),
            ],
            "add c2",
        );

        t.checkout_commit(ours);
        // Dirty an untouched tracked file before starting.
        t.write_file("keep.txt", "local untouched edit\n");

        let res = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1, c2],
            &CherryPickOptions::default(),
        )
        .unwrap();
        assert_eq!(res.status, SequencerStatus::Conflicts);
        assert_eq!(t.read_file("keep.txt"), "local untouched edit\n");

        // Wrong action `--skip` (`revert --skip`) MUST be rejected.
        assert!(revert_skip(&t.repo, &t.odb, &t.refs, &mut t.index).is_err());

        // `cherry_pick_skip` resets conflict via ResetKind::Merge, preserves keep.txt, applies c2.
        let skipped = cherry_pick_skip(&t.repo, &t.odb, &t.refs, &mut t.index).unwrap();
        assert_eq!(skipped.status, SequencerStatus::Completed);
        assert_eq!(skipped.commits.len(), 1);
        assert!(!SequencerState::exists(t.git_dir()));
        assert_eq!(t.read_file("a.txt"), "ours\n");
        assert_eq!(t.read_file("c2.txt"), "two\n");
        assert_eq!(t.read_file("keep.txt"), "local untouched edit\n");
    }

    // -----------------------------------------------------------------------
    // 4. --abort: normal rewind preserving untouched dirty worktree + abort-safety mismatch
    // -----------------------------------------------------------------------

    #[test]
    fn multi_commit_abort_rewinds_head_and_preserves_untouched_dirty_worktree() {
        let mut t = TestRepo::new("multi-abort-dirty");
        let base = t.commit(
            vec![],
            &[("a.txt", b"base\n"), ("untouched.txt", b"orig\n")],
            "base",
        );
        let ours = t.commit(
            vec![base],
            &[("a.txt", b"ours\n"), ("untouched.txt", b"orig\n")],
            "ours",
        );
        let c1 = t.commit(
            vec![base],
            &[
                ("a.txt", b"base\n"),
                ("untouched.txt", b"orig\n"),
                ("b.txt", b"from c1\n"),
            ],
            "add b",
        );
        let c2 = t.commit(
            vec![c1],
            &[
                ("a.txt", b"theirs\n"),
                ("untouched.txt", b"orig\n"),
                ("b.txt", b"from c1\n"),
            ],
            "conflict a",
        );

        t.checkout_commit(ours);
        t.write_file("untouched.txt", "my local edits\n");

        let res = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1, c2],
            &CherryPickOptions::default(),
        )
        .unwrap();
        assert_eq!(res.status, SequencerStatus::Conflicts);
        assert_eq!(res.commits.len(), 1);
        assert!(t.work_tree().join("b.txt").is_file());

        let ab = cherry_pick_abort(&t.repo, &t.odb, &t.refs, &mut t.index).unwrap();
        assert_eq!(ab.status, SequencerStatus::Aborted);
        assert!(ab.head_rewound);
        assert_eq!(ab.head, Some(ours));
        assert_eq!(t.head_oid(), Some(ours));
        assert!(!SequencerState::exists(t.git_dir()));
        assert_eq!(read_cherry_pick_head(t.git_dir()).unwrap(), None);
        assert_eq!(t.read_file("a.txt"), "ours\n");
        assert!(!t.work_tree().join("b.txt").exists());
        assert_eq!(t.read_file("untouched.txt"), "my local edits\n");
    }

    #[test]
    fn abort_safety_mismatch_warns_and_does_not_rewind_head() {
        let mut t = TestRepo::new("abort-safety-mismatch");
        let base = t.commit(vec![], &[("a.txt", b"base\n")], "base");
        let ours = t.commit(vec![base], &[("a.txt", b"ours\n")], "ours");
        let c1 = t.commit(vec![base], &[("a.txt", b"base\n"), ("b.txt", b"b\n")], "c1");
        let c2 = t.commit(vec![c1], &[("a.txt", b"theirs\n"), ("b.txt", b"b\n")], "c2");
        let c3 = t.commit(
            vec![c2],
            &[("a.txt", b"theirs\n"), ("b.txt", b"b\n"), ("c.txt", b"c\n")],
            "c3",
        );

        t.checkout_commit(ours);

        let res = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1, c2, c3],
            &CherryPickOptions::default(),
        )
        .unwrap();
        assert_eq!(res.status, SequencerStatus::Conflicts);
        let after_c1 = t.head_oid().unwrap();

        // Simulate user manually committing on top of `after_c1` (moving HEAD away from abort-safety).
        let manual = t.commit(
            vec![after_c1],
            &[("a.txt", b"manual\n"), ("b.txt", b"b\n")],
            "manual move",
        );
        t.checkout_commit(manual);

        let ab = cherry_pick_abort(&t.repo, &t.odb, &t.refs, &mut t.index).unwrap();
        assert_eq!(ab.status, SequencerStatus::Aborted);
        assert!(!ab.head_rewound);
        assert_eq!(ab.head, Some(manual));
        assert_eq!(t.head_oid(), Some(manual));
        assert!(ab.messages.iter().any(|m| m == ABORT_SAFETY_WARNING));
        assert!(!SequencerState::exists(t.git_dir()));
        assert_eq!(read_cherry_pick_head(t.git_dir()).unwrap(), None);
    }

    // -----------------------------------------------------------------------
    // 5. --quit: cleans up state without touching HEAD/index/worktree; no-op if idle
    // -----------------------------------------------------------------------

    #[test]
    fn quit_clears_state_without_touching_head_index_worktree_and_is_noop_when_idle() {
        let mut t = TestRepo::new("quit");
        let base = t.commit(vec![], &[("a.txt", b"base\n")], "base");
        let ours = t.commit(vec![base], &[("a.txt", b"ours\n")], "ours");
        let c1 = t.commit(vec![base], &[("a.txt", b"base\n"), ("b.txt", b"b\n")], "c1");
        let c2 = t.commit(vec![c1], &[("a.txt", b"theirs\n"), ("b.txt", b"b\n")], "c2");
        t.checkout_commit(ours);

        // Idle `--quit` is a clean no-op.
        let idle = cherry_pick_quit(&t.repo).unwrap();
        assert_eq!(idle.status, SequencerStatus::Quit);
        assert_eq!(idle.head, Some(ours));

        // Idle `--abort` / `--continue` / `--skip` return errors.
        assert!(matches!(
            cherry_pick_abort(&t.repo, &t.odb, &t.refs, &mut t.index),
            Err(Error::NoSession)
        ));
        assert!(matches!(
            cherry_pick_continue(&t.repo, &t.odb, &t.refs, &mut t.index),
            Err(Error::NoSession)
        ));
        assert!(cherry_pick_skip(&t.repo, &t.odb, &t.refs, &mut t.index).is_err());

        // Trigger multi-commit conflict on c2 after committing c1.
        let res = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1, c2],
            &CherryPickOptions::default(),
        )
        .unwrap();
        assert_eq!(res.status, SequencerStatus::Conflicts);
        let head_during_conflict = t.head_oid().unwrap();
        let a_during_conflict = t.read_file("a.txt");

        let q = cherry_pick_quit(&t.repo).unwrap();
        assert_eq!(q.status, SequencerStatus::Quit);
        assert!(!SequencerState::exists(t.git_dir()));
        assert_eq!(read_cherry_pick_head(t.git_dir()).unwrap(), None);
        assert_eq!(read_merge_msg(t.git_dir()).unwrap(), None);
        // HEAD, index, and worktree are untouched.
        assert_eq!(t.head_oid(), Some(head_during_conflict));
        assert_eq!(t.read_file("a.txt"), a_during_conflict);
        assert!(t.index.has_conflicts());
    }

    // -----------------------------------------------------------------------
    // 6. Root commit cherry-pick (empty-tree parent)
    // -----------------------------------------------------------------------

    #[test]
    fn cherry_pick_root_commit_onto_existing_and_unborn_branches() {
        let mut t = TestRepo::new("root-cp");
        let root_a = t.commit(vec![], &[("a.txt", b"root a\n")], "root a");
        let root_b = t.commit(vec![], &[("b.txt", b"root b\n")], "root b");

        // 1. Cherry-pick root_b onto unborn branch HEAD.
        let res_unborn = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[root_b],
            &CherryPickOptions::default(),
        )
        .unwrap();
        assert_eq!(res_unborn.status, SequencerStatus::Completed);
        assert_eq!(res_unborn.commits.len(), 1);
        assert!(t.read_commit(&res_unborn.commits[0]).parents().is_empty());
        assert_eq!(t.read_file("b.txt"), "root b\n");

        // 2. Cherry-pick root_a onto existing branch containing b.txt.
        let res_existing = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[root_a],
            &CherryPickOptions::default(),
        )
        .unwrap();
        assert_eq!(res_existing.status, SequencerStatus::Completed);
        assert_eq!(t.read_file("a.txt"), "root a\n");
        assert_eq!(t.read_file("b.txt"), "root b\n");
    }

    // -----------------------------------------------------------------------
    // 7. Merge commit `-m <mainline>` + error cases
    // -----------------------------------------------------------------------

    #[test]
    fn cherry_pick_merge_commit_mainline_and_error_cases() {
        let mut t = TestRepo::new("merge-mainline");
        let base = t.commit(vec![], &[("base.txt", b"0\n")], "base");
        let p1 = t.commit(vec![base], &[("base.txt", b"0\n"), ("p1.txt", b"1\n")], "p1");
        let p2 = t.commit(vec![base], &[("base.txt", b"0\n"), ("p2.txt", b"2\n")], "p2");
        let merge_c = t.commit(
            vec![p1, p2],
            &[
                ("base.txt", b"0\n"),
                ("p1.txt", b"1\n"),
                ("p2.txt", b"2\n"),
            ],
            "Merge p2 into p1",
        );

        t.checkout_commit(base);

        // Missing `-m` on merge commit -> error.
        let err_no_m = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[merge_c],
            &CherryPickOptions::default(),
        )
        .unwrap_err();
        assert!(err_no_m.to_string().contains("is a merge but no -m option"));

        // `-m 0` -> error.
        let err_zero = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[merge_c],
            &CherryPickOptions {
                mainline: Some(0),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err_zero.to_string().contains("greater than zero"));

        // `-m 3` on 2-parent merge -> error.
        let err_oob = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[merge_c],
            &CherryPickOptions {
                mainline: Some(3),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err_oob.to_string().contains("does not have parent 3"));

        // `-m 2` on 1-parent non-merge -> error.
        let err_non_merge = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[p1],
            &CherryPickOptions {
                mainline: Some(2),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err_non_merge.to_string().contains("does not have parent 2"));

        // `-m 1` on 1-parent non-merge -> allowed (Git 2.39.5 t3502).
        let ok_non_merge = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[p1],
            &CherryPickOptions {
                mainline: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(ok_non_merge.status, SequencerStatus::Completed);
        assert_eq!(t.read_file("p1.txt"), "1\n");

        // `-m 1` on merge commit picks changes introduced by p2 (p1 -> merge_c).
        t.checkout_commit(base);
        let ok_m1 = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[merge_c],
            &CherryPickOptions {
                mainline: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(ok_m1.status, SequencerStatus::Completed);
        assert_eq!(t.read_file("p2.txt"), "2\n");
        assert!(!t.work_tree().join("p1.txt").exists());

        // `-m 2` on merge commit picks changes introduced by p1 (p2 -> merge_c).
        t.checkout_commit(base);
        let ok_m2 = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[merge_c],
            &CherryPickOptions {
                mainline: Some(2),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(ok_m2.status, SequencerStatus::Completed);
        assert_eq!(t.read_file("p1.txt"), "1\n");
        assert!(!t.work_tree().join("p2.txt").exists());
    }

    // -----------------------------------------------------------------------
    // 8. `-n` (`--no-commit`) for single- and multi-commit cherry-pick
    // -----------------------------------------------------------------------

    #[test]
    fn cherry_pick_no_commit_writes_merge_msg_without_cherry_pick_head_and_stacks() {
        let mut t = TestRepo::new("no-commit");
        let base = t.commit(vec![], &[("a.txt", b"base\n")], "base");
        let c1 = t.commit(vec![base], &[("a.txt", b"base\n"), ("b.txt", b"b\n")], "add b");
        let c2 = t.commit(
            vec![c1],
            &[("a.txt", b"base\n"), ("b.txt", b"b\n"), ("c.txt", b"c\n")],
            "add c",
        );

        t.checkout_commit(base);
        let res = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1, c2],
            &CherryPickOptions {
                no_commit: true,
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(res.status, SequencerStatus::Completed);
        assert!(res.commits.is_empty());
        assert_eq!(t.head_oid(), Some(base));
        assert_eq!(t.read_file("b.txt"), "b\n");
        assert_eq!(t.read_file("c.txt"), "c\n");
        assert!(t.index.get(b"b.txt", 0).is_some());
        assert!(t.index.get(b"c.txt", 0).is_some());
        assert_eq!(read_cherry_pick_head(t.git_dir()).unwrap(), None);
        assert_eq!(read_merge_msg(t.git_dir()).unwrap().as_deref(), Some("add c\n"));
        assert!(!SequencerState::exists(t.git_dir()));
    }

    // -----------------------------------------------------------------------
    // 9. `-x`, `-s`, `-x -s` trailer spacing, conforming footers & signoff dedup
    // -----------------------------------------------------------------------

    #[test]
    fn cherry_pick_x_and_signoff_trailer_spacing_and_dedup() {
        let mut t = TestRepo::new("trailers");
        let sob = t.expected_committer_sob();
        let base = t.commit(vec![], &[("a.txt", b"0\n")], "base");

        let c_plain = t.commit(vec![base], &[("a.txt", b"0\n"), ("f1.txt", b"1\n")], "plain subject");
        let c_trailer = t.commit(
            vec![base],
            &[("a.txt", b"0\n"), ("f2.txt", b"2\n")],
            "with trailer\n\nBody text.\n\nSigned-off-by: Other Person <other@example.com>",
        );
        let c_dup_sob = t.commit(
            vec![base],
            &[("a.txt", b"0\n"), ("f3.txt", b"3\n")],
            &format!("dup sob\n\n{}", sob),
        );
        let c_non_adj_sob = t.commit(
            vec![base],
            &[("a.txt", b"0\n"), ("f4.txt", b"4\n")],
            &format!(
                "non adj sob\n\n{}\nSigned-off-by: Other Person <other@example.com>",
                sob
            ),
        );

        // 1. plain + `-x`: blank line before `(cherry picked from ...)`.
        t.checkout_commit(base);
        let r1 = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c_plain],
            &CherryPickOptions {
                record_origin: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            t.read_commit(&r1.commits[0]).message(),
            format!("plain subject\n\n(cherry picked from commit {})\n", c_plain.to_hex())
        );

        // 2. plain + `-s`: blank line before `Signed-off-by:`.
        t.checkout_commit(base);
        let r2 = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c_plain],
            &CherryPickOptions {
                signoff: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            t.read_commit(&r2.commits[0]).message(),
            format!("plain subject\n\n{}\n", sob)
        );

        // 3. plain + `-x -s`: `-x` and `-s` are ADJACENT with NO blank line between them.
        t.checkout_commit(base);
        let r3 = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c_plain],
            &CherryPickOptions {
                record_origin: true,
                signoff: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            t.read_commit(&r3.commits[0]).message(),
            format!(
                "plain subject\n\n(cherry picked from commit {})\n{}\n",
                c_plain.to_hex(),
                sob
            )
        );

        // 4. existing trailer block + `-x -s`: no extra blank line inserted.
        t.checkout_commit(base);
        let r4 = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c_trailer],
            &CherryPickOptions {
                record_origin: true,
                signoff: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            t.read_commit(&r4.commits[0]).message(),
            format!(
                "with trailer\n\nBody text.\n\nSigned-off-by: Other Person <other@example.com>\n(cherry picked from commit {})\n{}\n",
                c_trailer.to_hex(),
                sob
            )
        );

        // 5. duplicate trailing `Signed-off-by:` + `-s` -> deduplicated.
        t.checkout_commit(base);
        let r5 = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c_dup_sob],
            &CherryPickOptions {
                signoff: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            t.read_commit(&r5.commits[0]).message(),
            format!("dup sob\n\n{}\n", sob)
        );

        // 6. duplicate `Signed-off-by:` + `-x -s` -> `-x` breaks adjacency, so `-s` IS appended (Git 2.39.5).
        t.checkout_commit(base);
        let r6 = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c_dup_sob],
            &CherryPickOptions {
                record_origin: true,
                signoff: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            t.read_commit(&r6.commits[0]).message(),
            format!(
                "dup sob\n\n{}\n(cherry picked from commit {})\n{}\n",
                sob,
                c_dup_sob.to_hex(),
                sob
            )
        );

        // 7. non-trailing duplicate `Signed-off-by:` + `-s` -> appended (Git 2.39.5 only dedups last line).
        t.checkout_commit(base);
        let r7 = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c_non_adj_sob],
            &CherryPickOptions {
                signoff: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            t.read_commit(&r7.commits[0]).message(),
            format!(
                "non adj sob\n\n{}\nSigned-off-by: Other Person <other@example.com>\n{}\n",
                sob, sob
            )
        );
    }

    // -----------------------------------------------------------------------
    // 10. Originally-empty & redundant commits with/without --allow-empty & --keep-redundant-commits
    // -----------------------------------------------------------------------

    #[test]
    fn empty_and_redundant_commits_matrix_matches_git_2_39_5() {
        let mut t = TestRepo::new("empty-redundant");
        let base = t.commit(vec![], &[("a.txt", b"base\n")], "base");
        let orig_empty = t.commit(vec![base], &[("a.txt", b"base\n")], "originally empty");
        let add_dup = t.commit(
            vec![base],
            &[("a.txt", b"base\n"), ("dup.txt", b"same\n")],
            "add dup",
        );
        let target = t.commit(
            vec![base],
            &[("a.txt", b"base\n"), ("dup.txt", b"same\n")],
            "already has dup",
        );

        // 1. Originally-empty without flags -> Empty stop with CHERRY_PICK_HEAD & MERGE_MSG.
        t.checkout_commit(target);
        let r1 = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[orig_empty],
            &CherryPickOptions::default(),
        )
        .unwrap();
        assert_eq!(r1.status, SequencerStatus::Empty);
        assert_eq!(r1.stopped_commit, Some(orig_empty));
        assert_eq!(read_cherry_pick_head(t.git_dir()).unwrap(), Some(orig_empty));
        assert!(read_merge_msg(t.git_dir()).unwrap().is_some());
        cherry_pick_abort(&t.repo, &t.odb, &t.refs, &mut t.index).unwrap();

        // 2. Originally-empty with `--allow-empty` -> commits cleanly.
        let r2 = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[orig_empty],
            &CherryPickOptions {
                allow_empty: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(r2.status, SequencerStatus::Completed);
        assert_eq!(r2.commits.len(), 1);
        assert_eq!(t.read_commit(&r2.commits[0]).message(), "originally empty\n");

        // 3. Redundant commit without flags -> Empty stop.
        t.checkout_commit(target);
        let r3 = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[add_dup],
            &CherryPickOptions::default(),
        )
        .unwrap();
        assert_eq!(r3.status, SequencerStatus::Empty);
        assert_eq!(read_cherry_pick_head(t.git_dir()).unwrap(), Some(add_dup));
        cherry_pick_abort(&t.repo, &t.odb, &t.refs, &mut t.index).unwrap();

        // 4. Redundant commit with `--allow-empty` ONLY -> STILL stops (Git 2.39.5!).
        let r4 = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[add_dup],
            &CherryPickOptions {
                allow_empty: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(r4.status, SequencerStatus::Empty);
        cherry_pick_abort(&t.repo, &t.odb, &t.refs, &mut t.index).unwrap();

        // 5. Redundant commit with `--keep-redundant-commits` -> commits cleanly.
        let r5 = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[add_dup],
            &CherryPickOptions {
                keep_redundant_commits: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(r5.status, SequencerStatus::Completed);
        assert_eq!(r5.commits.len(), 1);
        assert_eq!(t.read_commit(&r5.commits[0]).message(), "add dup\n");
    }

    // -----------------------------------------------------------------------
    // 11. Pre-flight worktree/index guards & --ff & -X strategy options
    // -----------------------------------------------------------------------

    #[test]
    fn preflight_dirty_untracked_and_staged_guards_leave_no_pseudorefs() {
        let mut t = TestRepo::new("preflight");
        let base = t.commit(vec![], &[("a.txt", b"base\n")], "base");
        let c1 = t.commit(vec![base], &[("a.txt", b"changed\n"), ("new.txt", b"new\n")], "c1");
        t.checkout_commit(base);

        // 1. Dirty touched file refuses without setting CHERRY_PICK_HEAD.
        t.write_file("a.txt", "local dirty\n");
        assert!(cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1],
            &CherryPickOptions::default(),
        )
        .is_err());
        assert_eq!(read_cherry_pick_head(t.git_dir()).unwrap(), None);
        t.write_file("a.txt", "base\n");

        // 2. Untracked obstructing file refuses without setting CHERRY_PICK_HEAD.
        t.write_file("new.txt", "untracked\n");
        assert!(cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1],
            &CherryPickOptions::default(),
        )
        .is_err());
        assert_eq!(read_cherry_pick_head(t.git_dir()).unwrap(), None);
        fs::remove_file(t.work_tree().join("new.txt")).unwrap();

        // 3. Staged change refuses unless `--no-commit`.
        t.stage_file("staged.txt", "staged\n");
        assert!(cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1],
            &CherryPickOptions::default(),
        )
        .is_err());
        assert_eq!(read_cherry_pick_head(t.git_dir()).unwrap(), None);
    }

    #[test]
    fn cherry_pick_fast_forward_and_strategy_options() {
        let mut t = TestRepo::new("ff-and-xopts");
        let base = t.commit(vec![], &[("a.txt", b"base\n")], "base");
        let child = t.commit(vec![base], &[("a.txt", b"child\n")], "child");
        let alt = t.commit(vec![base], &[("a.txt", b"alt\n")], "alt");

        // `--ff` fast-forwards HEAD directly to `child` when HEAD == child^1.
        t.checkout_commit(base);
        let ff = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[child],
            &CherryPickOptions {
                fast_forward: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(ff.status, SequencerStatus::Completed);
        assert_eq!(ff.commits, vec![child]);
        assert_eq!(t.head_oid(), Some(child));
        let reflog = t.refs.reflog("HEAD").unwrap();
        assert_eq!(reflog.last().unwrap().message(), "cherry-pick: fast-forward");

        // `-X theirs` resolves content conflict in favor of picked commit.
        let favored = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[alt],
            &CherryPickOptions {
                strategy_options: vec!["theirs".to_string()],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(favored.status, SequencerStatus::Completed);
        assert_eq!(t.read_file("a.txt"), "alt\n");

        // Unknown `-X` strategy option returns error.
        assert!(cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[child],
            &CherryPickOptions {
                strategy_options: vec!["bogus-opt".to_string()],
                ..Default::default()
            },
        )
        .is_err());
    }

    // -----------------------------------------------------------------------
    // 12. Revert: clean, author-as-committer, revert-of-revert, reflog, -s
    // -----------------------------------------------------------------------

    #[test]
    fn revert_clean_and_revert_of_revert_messages_and_author() {
        let mut t = TestRepo::new("revert-clean");
        let sob = t.expected_committer_sob();
        let base = t.commit(vec![], &[("a.txt", b"v1\n")], "base");
        let c1 = t.commit_with_author(
            vec![base],
            &[("a.txt", b"v2\n")],
            "Original Author",
            "orig-auth@example.com",
            1_700_000_100,
            "change \"a\" to v2",
        );
        t.checkout_commit(c1);

        // 1. Clean revert with `-s`: author is current committer (NOT Original Author).
        let r1 = revert(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1],
            &RevertOptions {
                signoff: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(r1.status, SequencerStatus::Completed);
        assert_eq!(r1.commits.len(), 1);
        let rev1_oid = r1.commits[0];
        let rev1 = t.read_commit(&rev1_oid);
        assert_eq!(t.read_file("a.txt"), "v1\n");
        assert_ne!(rev1.author().name(), "Original Author");
        assert_eq!(rev1.author().name(), rev1.committer().name());
        assert_eq!(
            rev1.message(),
            format!(
                "Revert \"change \"a\" to v2\"\n\nThis reverts commit {}.\n\n{}\n",
                c1.to_hex(),
                sob
            )
        );
        let reflog = t.refs.reflog("HEAD").unwrap();
        assert_eq!(
            reflog.last().unwrap().message(),
            "revert: Revert \"change \"a\" to v2\""
        );

        // 2. Revert-of-revert produces nested `Revert "Revert \"...\""` (Git 2.39.5).
        let r2 = revert(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[rev1_oid],
            &RevertOptions::default(),
        )
        .unwrap();
        assert_eq!(r2.status, SequencerStatus::Completed);
        assert_eq!(t.read_file("a.txt"), "v2\n");
        let rev2 = t.read_commit(&r2.commits[0]);
        assert_eq!(
            rev2.message(),
            format!(
                "Revert \"Revert \"change \"a\" to v2\"\"\n\nThis reverts commit {}.\n",
                rev1_oid.to_hex()
            )
        );
    }

    // -----------------------------------------------------------------------
    // 13. Revert merge commit `-m` and root commit revert
    // -----------------------------------------------------------------------

    #[test]
    fn revert_merge_commit_mainline_and_root_commit() {
        let mut t = TestRepo::new("revert-merge-root");
        let root = t.commit(vec![], &[("root.txt", b"root\n")], "initial root");
        let p1 = t.commit(vec![root], &[("root.txt", b"root\n"), ("p1.txt", b"1\n")], "p1");
        let p2 = t.commit(vec![root], &[("root.txt", b"root\n"), ("p2.txt", b"2\n")], "p2");
        let merge_c = t.commit(
            vec![p1, p2],
            &[
                ("root.txt", b"root\n"),
                ("p1.txt", b"1\n"),
                ("p2.txt", b"2\n"),
            ],
            "Merge branch p2",
        );

        // Merge revert without `-m` fails.
        t.checkout_commit(merge_c);
        assert!(revert(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[merge_c],
            &RevertOptions::default(),
        )
        .is_err());

        // Merge revert `-m 1`: reverses changes from p2, keeping p1.txt and removing p2.txt.
        let rm1 = revert(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[merge_c],
            &RevertOptions {
                mainline: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rm1.status, SequencerStatus::Completed);
        assert_eq!(t.read_file("p1.txt"), "1\n");
        assert!(!t.work_tree().join("p2.txt").exists());
        assert_eq!(
            t.read_commit(&rm1.commits[0]).message(),
            format!(
                "Revert \"Merge branch p2\"\n\nThis reverts commit {}, reversing\nchanges made to {}.\n",
                merge_c.to_hex(),
                p1.to_hex()
            )
        );

        // Merge revert `-m 2`: reverses changes from p1, keeping p2.txt and removing p1.txt.
        t.checkout_commit(merge_c);
        let rm2 = revert(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[merge_c],
            &RevertOptions {
                mainline: Some(2),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rm2.status, SequencerStatus::Completed);
        assert_eq!(t.read_file("p2.txt"), "2\n");
        assert!(!t.work_tree().join("p1.txt").exists());
        assert_eq!(
            t.read_commit(&rm2.commits[0]).message(),
            format!(
                "Revert \"Merge branch p2\"\n\nThis reverts commit {}, reversing\nchanges made to {}.\n",
                merge_c.to_hex(),
                p2.to_hex()
            )
        );

        // Root commit revert removes root.txt cleanly and produces empty tree.
        t.checkout_commit(root);
        let rr = revert(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[root],
            &RevertOptions::default(),
        )
        .unwrap();
        assert_eq!(rr.status, SequencerStatus::Completed);
        assert!(!t.work_tree().join("root.txt").exists());
        assert_eq!(t.read_commit(&rr.commits[0]).tree(), &empty_tree_id());
        assert_eq!(
            t.read_commit(&rr.commits[0]).message(),
            format!(
                "Revert \"initial root\"\n\nThis reverts commit {}.\n",
                root.to_hex()
            )
        );
    }

    // -----------------------------------------------------------------------
    // 14. Revert conflict -> --continue / --abort / multi-commit / -n
    // -----------------------------------------------------------------------

    #[test]
    fn revert_conflict_continue_abort_and_multi_commit() {
        let mut t = TestRepo::new("revert-conflict-multi");
        let base = t.commit(vec![], &[("a.txt", b"v1\n"), ("k.txt", b"k\n")], "base");
        let c1 = t.commit(vec![base], &[("a.txt", b"v2\n"), ("k.txt", b"k\n")], "edit a to v2");
        let c2 = t.commit(
            vec![c1],
            &[("a.txt", b"v3\n"), ("b.txt", b"b\n"), ("k.txt", b"k\n")],
            "edit a to v3 and add b",
        );

        // 1. Single-commit revert conflict on c1 (while HEAD is at c2):
        t.checkout_commit(c2);
        let conf = revert(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1],
            &RevertOptions::default(),
        )
        .unwrap();
        assert_eq!(conf.status, SequencerStatus::Conflicts);
        assert_eq!(conf.stopped_commit, Some(c1));
        assert_eq!(read_revert_head(t.git_dir()).unwrap(), Some(c1));
        assert!(!SequencerState::exists(t.git_dir()));
        assert!(conf
            .messages
            .iter()
            .any(|m| m.contains("error: could not revert")));
        let wt = t.read_file("a.txt");
        assert!(wt.contains("parent of "));
        assert!(wt.contains("(edit a to v2)"));

        // Abort single-commit revert restores HEAD & cleans REVERT_HEAD.
        let ab = revert_abort(&t.repo, &t.odb, &t.refs, &mut t.index).unwrap();
        assert_eq!(ab.status, SequencerStatus::Aborted);
        assert!(ab.head_rewound);
        assert_eq!(read_revert_head(t.git_dir()).unwrap(), None);
        assert_eq!(t.read_file("a.txt"), "v3\n");

        // 2. Single-commit revert conflict -> resolve -> `--continue`.
        let conf2 = revert(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1],
            &RevertOptions::default(),
        )
        .unwrap();
        assert_eq!(conf2.status, SequencerStatus::Conflicts);
        t.stage_file("a.txt", "v3-without-v2\n");
        let cont = revert_continue(&t.repo, &t.odb, &t.refs, &mut t.index).unwrap();
        assert_eq!(cont.status, SequencerStatus::Completed);
        assert_eq!(cont.commits.len(), 1);
        assert_eq!(read_revert_head(t.git_dir()).unwrap(), None);
        let rev_c = t.read_commit(&cont.commits[0]);
        assert!(!rev_c.message().contains("# Conflicts:"));
        assert_eq!(
            rev_c.message(),
            format!(
                "Revert \"edit a to v2\"\n\nThis reverts commit {}.\n",
                c1.to_hex()
            )
        );
        let reflog = t.refs.reflog("HEAD").unwrap();
        assert_eq!(
            reflog.last().unwrap().message(),
            "commit: Revert \"edit a to v2\""
        );

        // 3. Multi-commit clean revert (c2 then c1) brings tree back to base.
        t.checkout_commit(c2);
        let multi = revert(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c2, c1],
            &RevertOptions::default(),
        )
        .unwrap();
        assert_eq!(multi.status, SequencerStatus::Completed);
        assert_eq!(multi.commits.len(), 2);
        assert!(!SequencerState::exists(t.git_dir()));
        assert_eq!(t.read_file("a.txt"), "v1\n");
        assert!(!t.work_tree().join("b.txt").exists());

        // 4. Multi-commit revert conflict -> `--abort` preserves untouched dirty file.
        t.checkout_commit(c2);
        t.write_file("k.txt", "dirty k\n");
        // Reversing in wrong order [c1, c2] conflicts immediately on c1.
        let multi_conf = revert(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1, c2],
            &RevertOptions::default(),
        )
        .unwrap();
        assert_eq!(multi_conf.status, SequencerStatus::Conflicts);
        assert!(SequencerState::exists(t.git_dir()));
        assert_eq!(t.read_file("k.txt"), "dirty k\n");

        // Wrong action `--skip` (`cherry_pick_skip`) fails; `revert_abort` restores cleanly.
        assert!(cherry_pick_skip(&t.repo, &t.odb, &t.refs, &mut t.index).is_err());
        let multi_ab = revert_abort(&t.repo, &t.odb, &t.refs, &mut t.index).unwrap();
        assert_eq!(multi_ab.status, SequencerStatus::Aborted);
        assert!(multi_ab.head_rewound);
        assert_eq!(t.head_oid(), Some(c2));
        assert!(!SequencerState::exists(t.git_dir()));
        assert_eq!(t.read_file("a.txt"), "v3\n");
        assert_eq!(t.read_file("k.txt"), "dirty k\n");

        // 5. `revert -n` applies cleanly, writes `MERGE_MSG` and `REVERT_HEAD` (t3507), and
        // `revert_quit` cleans up without touching index/worktree.
        t.checkout_commit(c2);
        let rv_n = revert(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c2],
            &RevertOptions {
                no_commit: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rv_n.status, SequencerStatus::Completed);
        assert!(rv_n.commits.is_empty());
        assert_eq!(t.head_oid(), Some(c2));
        assert_eq!(t.read_file("a.txt"), "v2\n");
        assert!(!t.work_tree().join("b.txt").exists());
        assert_eq!(read_revert_head(t.git_dir()).unwrap(), Some(c2));
        assert!(read_merge_msg(t.git_dir()).unwrap().is_some());
        revert_quit(&t.repo).unwrap();
        assert_eq!(read_revert_head(t.git_dir()).unwrap(), None);
        assert_eq!(t.read_file("a.txt"), "v2\n");

        // 6. Removing b.txt manually and trying to revert an empty commit stops with Empty.
        t.checkout_commit(base);
        let empty_c = t.commit(vec![base], &[("a.txt", b"v1\n"), ("k.txt", b"k\n")], "empty");
        t.checkout_commit(empty_c);
        let rv_empty = revert(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[empty_c],
            &RevertOptions::default(),
        )
        .unwrap();
        assert_eq!(rv_empty.status, SequencerStatus::Empty);
        assert_eq!(read_revert_head(t.git_dir()).unwrap(), None);
        t.remove_from_index("k.txt");
    }

    // -----------------------------------------------------------------------
    // 15. Regression tests for D/F replacement, core.commentChar, empty
    //     continue with --keep-redundant-commits, revert author config, and
    //     signoff whitespace cleanup
    // -----------------------------------------------------------------------

    #[test]
    fn dir_to_file_replacement_succeeds_and_protects_untracked_or_dirty() {
        let mut t = TestRepo::new("dir-to-file");

        // Build a commit containing `foo/a.txt` (subdirectory `foo`).
        let blob_a = t.odb.write(ObjectKind::Blob, b"inside foo\n").unwrap();
        let mut foo_tree = Tree::new();
        foo_tree.insert(TreeEntry::new(FileMode::Regular, b"a.txt", blob_a));
        let foo_tree_id = t
            .odb
            .write(ObjectKind::Tree, &foo_tree.serialize())
            .unwrap();
        let mut base_tree = Tree::new();
        base_tree.insert(TreeEntry::new(FileMode::Tree, b"foo", foo_tree_id));
        let base_tree_id = t
            .odb
            .write(ObjectKind::Tree, &base_tree.serialize())
            .unwrap();

        let sig = Signature::new("Alice", "alice@example.com", Timestamp::new(1_700_000_000, 0));
        let base_commit = Commit::new(
            base_tree_id,
            vec![],
            sig.clone(),
            sig.clone(),
            Vec::new(),
            "base with dir foo\n".to_string(),
        );
        let base = t
            .odb
            .write(ObjectKind::Commit, &base_commit.serialize())
            .unwrap();

        // Commit replacing directory `foo/` with regular file `foo`.
        let d2f = t.commit(vec![base], &[("foo", b"now a regular file\n")], "dir to file");

        // 1. Clean dir -> file replacement succeeds (even with a nested empty dir `foo/empty`).
        t.checkout_commit(base);
        fs::create_dir_all(t.work_tree().join("foo/empty")).unwrap();
        let res = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[d2f],
            &CherryPickOptions::default(),
        )
        .unwrap();
        assert_eq!(res.status, SequencerStatus::Completed);
        assert!(t.work_tree().join("foo").is_file());
        assert_eq!(t.read_file("foo"), "now a regular file\n");

        // 2. Directory containing an untracked file `foo/untracked.txt` is refused.
        t.checkout_commit(base);
        t.write_file("foo/untracked.txt", "keep me\n");
        let err = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[d2f],
            &CherryPickOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(err, Error::Refused(_)));
        assert_eq!(t.read_file("foo/untracked.txt"), "keep me\n");
        assert_eq!(read_cherry_pick_head(t.git_dir()).unwrap(), None);

        // 3. Directory containing a dirty tracked file `foo/a.txt` is refused.
        fs::remove_file(t.work_tree().join("foo/untracked.txt")).unwrap();
        t.write_file("foo/a.txt", "local modification\n");
        let err_dirty = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[d2f],
            &CherryPickOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(err_dirty, Error::Refused(_)));
        assert_eq!(t.read_file("foo/a.txt"), "local modification\n");
    }

    #[test]
    fn comment_char_auto_and_custom_semicolon_on_conflict_continue() {
        let mut t = TestRepo::new("comment-char");
        let base = t.commit(vec![], &[("f.txt", b"base\n")], "base");
        let ours = t.commit(vec![base], &[("f.txt", b"ours\n")], "ours");
        let theirs = t.commit(
            vec![base],
            &[("f.txt", b"theirs\n")],
            "add feature\n\nanother line\n",
        );

        // 1. `core.commentChar = auto`: never strips 'a' lines; uses `#` for conflict footer.
        t.checkout_commit(ours);
        fs::write(
            t.git_dir().join("config"),
            concat!(
                "[core]\n",
                "\trepositoryformatversion = 0\n",
                "\tfilemode = true\n",
                "\tbare = false\n",
                "\tcommentChar = auto\n",
                "[user]\n",
                "\tname = Test Committer\n",
                "\temail = committer@example.com\n",
            ),
        )
        .unwrap();
        let conf = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[theirs],
            &CherryPickOptions::default(),
        )
        .unwrap();
        assert_eq!(conf.status, SequencerStatus::Conflicts);
        let mm = read_merge_msg(t.git_dir()).unwrap().unwrap();
        assert!(mm.contains("# Conflicts:\n#\tf.txt\n"));

        t.stage_file("f.txt", "resolved\n");
        let cont = cherry_pick_continue(&t.repo, &t.odb, &t.refs, &mut t.index).unwrap();
        assert_eq!(cont.status, SequencerStatus::Completed);
        // Matches Git 2.39.5 `adjust_comment_line_char` under `core.commentChar = auto`:
        // lines starting with `'a'` are preserved, and because `#` appears in `MERGE_MSG`
        // (`# Conflicts:`), Git selects `;` as the comment char and retains `# Conflicts:`.
        assert_eq!(
            t.read_commit(&cont.commits[0]).message(),
            "add feature\n\nanother line\n\n# Conflicts:\n#\tf.txt\n"
        );

        // 2. `core.commentChar = ;`: formats `; Conflicts:` footer and strips `;` lines while
        // preserving `#` lines in the commit body.
        let with_hash = t.commit(
            vec![base],
            &[("f.txt", b"theirs2\n")],
            "add feature\n\n# keep hash line\n",
        );
        t.checkout_commit(ours);
        fs::write(
            t.git_dir().join("config"),
            concat!(
                "[core]\n",
                "\trepositoryformatversion = 0\n",
                "\tfilemode = true\n",
                "\tbare = false\n",
                "\tcommentChar = \";\"\n",
                "[user]\n",
                "\tname = Test Committer\n",
                "\temail = committer@example.com\n",
            ),
        )
        .unwrap();
        let conf2 = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[with_hash],
            &CherryPickOptions::default(),
        )
        .unwrap();
        assert_eq!(conf2.status, SequencerStatus::Conflicts);
        let mm2 = read_merge_msg(t.git_dir()).unwrap().unwrap();
        assert!(mm2.contains("; Conflicts:\n;\tf.txt\n"));

        t.stage_file("f.txt", "resolved2\n");
        let cont2 = cherry_pick_continue(&t.repo, &t.odb, &t.refs, &mut t.index).unwrap();
        assert_eq!(cont2.status, SequencerStatus::Completed);
        assert_eq!(
            t.read_commit(&cont2.commits[0]).message(),
            "add feature\n\n# keep hash line\n"
        );
    }

    #[test]
    fn conflict_resolved_to_empty_with_keep_redundant_commits_stops_on_continue() {
        let mut t = TestRepo::new("empty-cont-krc");
        let base = t.commit(vec![], &[("f.txt", b"base\n")], "base");
        let ours = t.commit(vec![base], &[("f.txt", b"ours\n")], "ours");
        let c1 = t.commit(vec![base], &[("f.txt", b"theirs\n")], "c1");
        let c2 = t.commit(vec![c1], &[("f.txt", b"theirs\n"), ("g.txt", b"g\n")], "c2");

        t.checkout_commit(ours);
        let r1 = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1, c2],
            &CherryPickOptions {
                keep_redundant_commits: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(r1.status, SequencerStatus::Conflicts);

        // Resolve conflict back to HEAD's content (`ours\n`) so staged tree == HEAD tree.
        t.stage_file("f.txt", "ours\n");
        let r2 = cherry_pick_continue(&t.repo, &t.odb, &t.refs, &mut t.index).unwrap();
        assert_eq!(r2.status, SequencerStatus::Empty);
        assert!(r2.commits.is_empty());
        assert_eq!(t.head_oid(), Some(ours));
        assert!(r2
            .messages
            .iter()
            .any(|m| m.contains("The previous cherry-pick is now empty")));
    }

    #[test]
    fn revert_author_uses_repo_config_over_overridden_committer() {
        let t = TestRepo::new("revert-author-cfg");
        fs::write(
            t.git_dir().join("config"),
            concat!(
                "[core]\n",
                "\trepositoryformatversion = 0\n",
                "\tfilemode = true\n",
                "\tbare = false\n",
                "[user]\n",
                "\tname = Config User\n",
                "\temail = cfg@example.com\n",
            ),
        )
        .unwrap();
        let cfg = Config::load(t.git_dir()).unwrap();
        let env_committer = Signature::new(
            "Env Committer",
            "env-committer@example.com",
            Timestamp::new(1_700_000_500, 0),
        );
        // Only assert config precedence when the host environment doesn't override GIT_AUTHOR_*.
        if env_non_empty("GIT_AUTHOR_NAME").is_none() && env_non_empty("GIT_AUTHOR_EMAIL").is_none()
        {
            let author = resolve_revert_author_signature(Some(&cfg), &env_committer);
            assert_eq!(author.name(), "Config User");
            assert_eq!(author.email(), "cfg@example.com");
        }
    }

    #[test]
    fn cherry_pick_signoff_without_x_cleans_whitespace() {
        let mut t = TestRepo::new("signoff-ws");
        let sob = t.expected_committer_sob();
        let base = t.commit(vec![], &[("a.txt", b"1\n")], "base");
        let c1 = t.commit(
            vec![base],
            &[("a.txt", b"2\n")],
            "subj   \n\n\nbody   \n\n\n",
        );

        t.checkout_commit(base);
        let res = cherry_pick(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1],
            &CherryPickOptions {
                signoff: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(res.status, SequencerStatus::Completed);
        assert_eq!(
            t.read_commit(&res.commits[0]).message(),
            format!("subj\n\nbody\n\n{}\n", sob)
        );
    }

    #[test]
    fn cherry_pick_edit_round_trips_single_commit_message() {
        let mut t = TestRepo::new("edit-single");
        let base = t.commit(vec![], &[("a.txt", b"1\n")], "base");
        let c1 = t.commit(vec![base], &[("a.txt", b"2\n")], "side commit");
        t.checkout_commit(base);

        let seen = Rc::new(RefCell::new(Vec::<String>::new()));
        let seen_cb = Rc::clone(&seen);
        let mut callbacks = SequencerCallbacks::new().with_message_editor(move |draft| {
            seen_cb.borrow_mut().push(draft.to_string());
            Ok("EDITED MESSAGE\n\nbody here\n".to_string())
        });
        let res = cherry_pick_with_callbacks(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1],
            &CherryPickOptions {
                edit: Some(true),
                ..Default::default()
            },
            &mut callbacks,
        )
        .unwrap();

        assert_eq!(res.status, SequencerStatus::Completed);
        let seen = seen.borrow();
        assert_eq!(seen.len(), 1);
        assert!(seen[0].starts_with("side commit\n"));
        assert_eq!(
            t.read_commit(&res.commits[0]).message(),
            "EDITED MESSAGE\n\nbody here\n"
        );
    }

    #[test]
    fn cherry_pick_edit_invokes_editor_once_per_created_commit() {
        let mut t = TestRepo::new("edit-multi");
        let base = t.commit(vec![], &[("a.txt", b"1\n")], "base");
        let c1 = t.commit(vec![base], &[("a.txt", b"2\n")], "side one");
        let c2 = t.commit(vec![c1], &[("a.txt", b"3\n")], "side two");
        t.checkout_commit(base);

        let calls = Rc::new(Cell::new(0usize));
        let calls_cb = Rc::clone(&calls);
        let mut callbacks = SequencerCallbacks::new().with_message_editor(move |draft| {
            calls_cb.set(calls_cb.get() + 1);
            Ok(format!("EDITED {}\n", draft.lines().next().unwrap_or_default()))
        });
        let res = cherry_pick_with_callbacks(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1, c2],
            &CherryPickOptions {
                edit: Some(true),
                ..Default::default()
            },
            &mut callbacks,
        )
        .unwrap();

        assert_eq!(res.status, SequencerStatus::Completed);
        assert_eq!(res.commits.len(), 2);
        assert_eq!(calls.get(), 2);
        assert_eq!(t.read_commit(&res.commits[0]).subject(), "EDITED side one");
        assert_eq!(t.read_commit(&res.commits[1]).subject(), "EDITED side two");
    }

    #[test]
    fn cherry_pick_edit_failure_aborts_without_commit() {
        let mut t = TestRepo::new("edit-fail");
        let base = t.commit(vec![], &[("a.txt", b"1\n")], "base");
        let c1 = t.commit(vec![base], &[("a.txt", b"2\n")], "side commit");
        t.checkout_commit(base);
        let head_before = t.head_oid();

        let mut callbacks = SequencerCallbacks::new().with_message_editor(|_| {
            Err(Error::Editor(
                "error: There was a problem with the editor 'false'.".to_string(),
            ))
        });
        let err = cherry_pick_with_callbacks(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1],
            &CherryPickOptions {
                edit: Some(true),
                ..Default::default()
            },
            &mut callbacks,
        )
        .unwrap_err();

        assert!(matches!(err, Error::Editor(_)));
        assert_eq!(t.head_oid(), head_before);
        assert_eq!(t.read_commit(&head_before.unwrap()).subject(), "base");
        // Changes stay staged, but no commit object/ref update was written.
        assert!(t.git_dir().join("CHERRY_PICK_HEAD").is_file() == false);
    }

    #[test]
    fn cherry_pick_edit_persisted_opts_drive_continue_for_multi_commit() {
        let mut t = TestRepo::new("edit-continue-multi");
        let base = t.commit(vec![], &[("f", b"base\n")], "base");
        let c1 = t.commit(vec![base], &[("f", b"side one\n")], "side one");
        let c2 = t.commit(vec![c1], &[("f", b"side one\n"), ("g", b"gg\n")], "side two");
        let main = t.commit(vec![base], &[("f", b"main\n")], "main change");
        t.checkout_commit(main);

        let initial_calls = Rc::new(Cell::new(0usize));
        let initial_calls_cb = Rc::clone(&initial_calls);
        let mut callbacks = SequencerCallbacks::new().with_message_editor(move |_| {
            initial_calls_cb.set(initial_calls_cb.get() + 1);
            Ok("SHOULD NOT RUN ON CONFLICT\n".to_string())
        });
        let res = cherry_pick_with_callbacks(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1, c2],
            &CherryPickOptions {
                edit: Some(true),
                ..Default::default()
            },
            &mut callbacks,
        )
        .unwrap();
        assert_eq!(res.status, SequencerStatus::Conflicts);
        assert_eq!(initial_calls.get(), 0);
        assert_eq!(
            SequencerState::read_opts(t.git_dir()).unwrap().edit,
            Some(true)
        );

        // Resolve the first pick, then continue: the persisted `edit = true` opens the editor
        // for the pending commit and for the remaining commit (two calls).
        t.stage_file("f", "resolved\n");
        let drafts = Rc::new(RefCell::new(Vec::<String>::new()));
        let drafts_cb = Rc::clone(&drafts);
        let mut callbacks = SequencerCallbacks::new().with_message_editor(move |draft| {
            let mut d = drafts_cb.borrow_mut();
            d.push(draft.to_string());
            Ok(format!("EDITED {}\n", d.len()))
        });
        let res = cherry_pick_continue_with_callbacks(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &mut callbacks,
        )
        .unwrap();

        assert_eq!(res.status, SequencerStatus::Completed);
        let drafts = drafts.borrow();
        assert_eq!(drafts.len(), 2);
        assert!(drafts[0].starts_with("side one\n"));
        assert!(drafts[1].starts_with("side two\n"));
        assert_eq!(res.commits.len(), 2);
        assert_eq!(t.read_commit(&res.commits[0]).subject(), "EDITED 1");
        assert_eq!(t.read_commit(&res.commits[1]).subject(), "EDITED 2");
    }

    #[test]
    fn cherry_pick_edit_single_commit_conflict_continue_skips_editor() {
        let mut t = TestRepo::new("edit-continue-single");
        let base = t.commit(vec![], &[("f", b"base\n")], "base");
        let c1 = t.commit(vec![base], &[("f", b"side one\n")], "side one");
        let main = t.commit(vec![base], &[("f", b"main\n")], "main change");
        t.checkout_commit(main);

        let mut res = cherry_pick_with_callbacks(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &[c1],
            &CherryPickOptions {
                edit: Some(true),
                ..Default::default()
            },
            &mut SequencerCallbacks::new(),
        )
        .unwrap();
        assert_eq!(res.status, SequencerStatus::Conflicts);
        assert!(!SequencerState::exists(t.git_dir()));

        t.stage_file("f", "resolved\n");
        let mut callbacks = SequencerCallbacks::new().with_message_editor(|_| {
            Err(Error::Editor(
                "editor must not run for a single-commit conflict continue".to_string(),
            ))
        });
        res = cherry_pick_continue_with_callbacks(
            &t.repo,
            &t.odb,
            &t.refs,
            &mut t.index,
            &mut callbacks,
        )
        .unwrap();

        assert_eq!(res.status, SequencerStatus::Completed);
        assert_eq!(t.read_commit(&res.commits[0]).subject(), "side one");
    }
}
