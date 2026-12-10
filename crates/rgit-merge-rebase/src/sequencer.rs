//! The sequencer state machine (`cherry-pick`, `revert`, `rebase`).
//!
//! Organized into three focused internal submodules:
//! - [`todo`]: Git 2.39.5 todo-list codec (`parse_todo`, `format_todo`, `TodoCommand`,
//!   `TodoItem`, `TodoFlag`).
//! - [`state`]: Atomic persistent state store for `.git/sequencer/`, `.git/rebase-merge/`,
//!   `.git/rebase-apply/`, and root `.git/` pseudorefs (`ORIG_HEAD`, `CHERRY_PICK_HEAD`,
//!   `REVERT_HEAD`, `MERGE_MSG`, `AUTO_MERGE`).
//! - [`cherry_pick`]: Single- and multi-commit `cherry-pick` and `revert` execution drivers.

pub mod cherry_pick;
pub mod state;
pub mod todo;

pub use cherry_pick::{
    cherry_pick, cherry_pick_abort, cherry_pick_continue, cherry_pick_continue_with_callbacks,
    cherry_pick_quit, cherry_pick_skip, cherry_pick_skip_with_callbacks, cherry_pick_with_callbacks,
    format_revert_message, revert, revert_abort, revert_continue, revert_continue_with_callbacks,
    revert_quit, revert_skip, revert_skip_with_callbacks, revert_with_callbacks,
    CherryPickCallbacks, CherryPickOptions, CherryPickResult, RevertCallbacks, RevertOptions,
    RevertResult, SequencerCallbacks, SequencerResult, SequencerStatus, ABORT_SAFETY_WARNING,
};

pub use state::{
    clear_operation_pseudorefs, detect_state_dir, detect_state_kind, format_conflict_merge_msg,
    format_rewritten_list, format_update_refs, parse_posix_single_quoted, parse_rewritten_list,
    parse_update_refs, posix_single_quote, read_auto_merge, read_cherry_pick_head, read_merge_msg,
    read_oid_file, read_optional_string, read_orig_head, read_pseudoref, read_revert_head,
    remove_auto_merge, remove_cherry_pick_head, remove_dir_if_exists, remove_file_if_exists,
    remove_merge_msg, remove_orig_head, remove_pseudoref, remove_revert_head,
    strip_merge_msg_comments, write_auto_merge, write_cherry_pick_head, write_file_atomic,
    write_merge_msg, write_oid_file, write_orig_head, write_pseudoref, write_revert_head,
    AuthorScript, RebaseApplyState, RebaseMergeState, SequencerKind, SequencerOpts,
    SequencerState, UpdateRefEntry,
};
pub use todo::{
    format_todo, format_todo_item, parse_todo, parse_todo_with_odb, parse_todo_with_options,
    TodoCommand, TodoFlag, TodoItem, TodoParseOptions,
};

use crate::error::{Error, Result};
use crate::reset::{reset, ResetKind, ResetOptions};
use rgit_index_worktree::Index;
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;
use rgit_refs_config::{RefName, RefStore, RepoPaths};
use std::path::{Path, PathBuf};

/// Persistent sequencer session (`.git/sequencer`, `.git/rebase-merge`, `.git/rebase-apply`).
#[derive(Debug)]
pub struct Sequencer {
    repo: RepoPaths,
}

impl Sequencer {
    /// Binds a sequencer to a repository.
    pub fn new(repo: &RepoPaths) -> Self {
        Sequencer { repo: repo.clone() }
    }

    /// Underlying `.git` directory path.
    pub fn git_dir(&self) -> &Path {
        self.repo.git_dir()
    }

    /// Active state directory kind (`.git/rebase-merge`, `.git/rebase-apply`, or `.git/sequencer`).
    pub fn kind(&self) -> Option<SequencerKind> {
        detect_state_kind(self.repo.git_dir())
    }

    /// Directory holding the active session state, if any.
    pub fn state_dir(&self) -> Option<PathBuf> {
        detect_state_dir(self.repo.git_dir())
    }

    /// True when a cherry-pick/revert/rebase session is in progress (either a state directory
    /// or a single-commit `CHERRY_PICK_HEAD` / `REVERT_HEAD`).
    pub fn is_in_progress(&self) -> bool {
        self.state_dir().is_some()
            || self.repo.git_dir().join("CHERRY_PICK_HEAD").is_file()
            || self.repo.git_dir().join("REVERT_HEAD").is_file()
    }

    /// True when conflict/stop markers (`MERGE_MSG`, `CHERRY_PICK_HEAD`, `REVERT_HEAD`, or
    /// `rebase-merge/stopped-sha`) are currently present on disk.
    pub fn has_conflict_state(&self) -> bool {
        let gd = self.repo.git_dir();
        gd.join("MERGE_MSG").is_file()
            || gd.join("CHERRY_PICK_HEAD").is_file()
            || gd.join("REVERT_HEAD").is_file()
            || RebaseMergeState::dir(gd).join("stopped-sha").is_file()
    }

    /// Starts a new `.git/sequencer/` session with `todo` and default options.
    pub fn start(&self, todo: &[TodoItem], head: &ObjectId) -> Result<()> {
        self.start_with_opts(todo, head, &SequencerOpts::default())
    }

    /// Starts a new `.git/sequencer/` session with explicit [`SequencerOpts`].
    pub fn start_with_opts(
        &self,
        todo: &[TodoItem],
        head: &ObjectId,
        opts: &SequencerOpts,
    ) -> Result<()> {
        if self.is_in_progress() {
            let what = match self.kind() {
                Some(SequencerKind::RebaseMerge | SequencerKind::RebaseApply) => "rebase",
                _ => "cherry-pick/revert",
            };
            return Err(Error::InProgress(what.to_string()));
        }
        if !todo.iter().any(|item| item.command.is_actionable()) {
            return Err(Error::Refused("empty todo list".to_string()));
        }

        let state = SequencerState {
            head: *head,
            abort_safety: Some(*head),
            todo: todo.to_vec(),
            opts: opts.clone(),
        };
        state.write(self.repo.git_dir())?;
        write_orig_head(self.repo.git_dir(), head)?;
        Ok(())
    }

    /// Starts a new `.git/rebase-merge/` session from a [`RebaseMergeState`].
    pub fn start_rebase_merge(&self, state: &RebaseMergeState) -> Result<()> {
        if self.is_in_progress() {
            let what = match self.kind() {
                Some(SequencerKind::RebaseMerge | SequencerKind::RebaseApply) => "rebase",
                _ => "cherry-pick/revert",
            };
            return Err(Error::InProgress(what.to_string()));
        }
        state.write(self.repo.git_dir())?;
        write_orig_head(self.repo.git_dir(), &state.orig_head)?;
        Ok(())
    }

    /// Reads `.git/sequencer/head` (or `orig-head` in `rebase-merge` / `rebase-apply`).
    pub fn head(&self) -> Result<Option<ObjectId>> {
        let gd = self.repo.git_dir();
        match self.kind() {
            Some(SequencerKind::Sequencer) => SequencerState::read_head(gd),
            Some(SequencerKind::RebaseMerge) => RebaseMergeState::read_orig_head(gd),
            Some(SequencerKind::RebaseApply) => Ok(RebaseApplyState::read(gd)?.orig_head),
            None => Ok(None),
        }
    }

    /// Reads `.git/sequencer/abort-safety` (or `rebase-apply/abort-safety`).
    pub fn abort_safety(&self) -> Result<Option<ObjectId>> {
        let gd = self.repo.git_dir();
        match self.kind() {
            Some(SequencerKind::Sequencer) => SequencerState::read_abort_safety(gd),
            Some(SequencerKind::RebaseApply) => Ok(RebaseApplyState::read(gd)?.abort_safety),
            _ => Ok(None),
        }
    }

    /// Atomically updates `.git/sequencer/abort-safety` to `oid`.
    pub fn set_abort_safety(&self, oid: &ObjectId) -> Result<()> {
        if self.kind() != Some(SequencerKind::Sequencer) {
            return Err(Error::NoSession);
        }
        SequencerState::write_abort_safety(self.repo.git_dir(), oid)
    }

    /// Reads `.git/sequencer/opts`.
    pub fn opts(&self) -> Result<SequencerOpts> {
        if self.kind() != Some(SequencerKind::Sequencer) {
            return Err(Error::NoSession);
        }
        SequencerState::read_opts(self.repo.git_dir())
    }

    /// Atomically writes `.git/sequencer/opts`.
    pub fn set_opts(&self, opts: &SequencerOpts) -> Result<()> {
        if self.kind() != Some(SequencerKind::Sequencer) {
            return Err(Error::NoSession);
        }
        SequencerState::write_opts(self.repo.git_dir(), opts)
    }

    /// Reads the full [`RebaseMergeState`] when a `.git/rebase-merge/` session is active.
    pub fn rebase_merge_state(&self) -> Result<RebaseMergeState> {
        RebaseMergeState::read(self.repo.git_dir())
    }

    /// Reads the [`RebaseApplyState`] when a `.git/rebase-apply/` session is active.
    pub fn rebase_apply_state(&self) -> Result<RebaseApplyState> {
        RebaseApplyState::read(self.repo.git_dir())
    }

    /// Reads the remaining todo items.
    pub fn todo(&self) -> Result<Vec<TodoItem>> {
        let gd = self.repo.git_dir();
        match self.kind() {
            Some(SequencerKind::RebaseMerge) => RebaseMergeState::read_todo(gd),
            Some(SequencerKind::Sequencer) => SequencerState::read_todo(gd),
            Some(SequencerKind::RebaseApply) => Err(Error::Refused(
                "rebase-apply session does not have a todo list".to_string(),
            )),
            None => Err(Error::NoSession),
        }
    }

    /// Reads the remaining todo items and resolves abbreviated commit prefixes against `odb`.
    pub fn todo_resolved(&self, odb: &Odb) -> Result<Vec<TodoItem>> {
        let gd = self.repo.git_dir();
        let path = match self.kind() {
            Some(SequencerKind::RebaseMerge) => RebaseMergeState::dir(gd).join("git-rebase-todo"),
            Some(SequencerKind::Sequencer) => SequencerState::dir(gd).join("todo"),
            Some(SequencerKind::RebaseApply) => {
                return Err(Error::Refused(
                    "rebase-apply session does not have a todo list".to_string(),
                ));
            }
            None => return Err(Error::NoSession),
        };
        let text = match read_optional_string(&path)? {
            Some(t) => t,
            None => return Ok(Vec::new()),
        };
        parse_todo_with_odb(&text, odb, &TodoParseOptions::default())
    }

    /// Replaces the todo list (used by `rebase --edit-todo`).
    pub fn set_todo(&self, todo: &[TodoItem]) -> Result<()> {
        let gd = self.repo.git_dir();
        match self.kind() {
            Some(SequencerKind::RebaseMerge) => {
                RebaseMergeState::write_todo(gd, todo)?;
                // Keep `end` synchronized with `done + remaining` when `end` is tracked.
                if RebaseMergeState::read_end(gd)?.is_some() {
                    let done_count = RebaseMergeState::read_done(gd)?
                        .iter()
                        .filter(|i| i.command.is_actionable())
                        .count();
                    let remaining_count = todo
                        .iter()
                        .filter(|i| i.command.is_actionable())
                        .count();
                    RebaseMergeState::write_end(gd, done_count + remaining_count)?;
                }
                Ok(())
            }
            Some(SequencerKind::Sequencer) => SequencerState::write_todo(gd, todo),
            Some(SequencerKind::RebaseApply) => Err(Error::Refused(
                "rebase-apply session does not have a todo list".to_string(),
            )),
            None => Err(Error::NoSession),
        }
    }

    /// Pops and returns the next actionable todo item, persisting the updated list.
    pub fn next(&self) -> Result<Option<TodoItem>> {
        let gd = self.repo.git_dir();
        match self.kind() {
            Some(SequencerKind::RebaseMerge) => {
                let mut items = RebaseMergeState::read_todo(gd)?;
                let pos = match items.iter().position(|i| i.command.is_actionable()) {
                    Some(p) => p,
                    None => return Ok(None),
                };
                let item = items.remove(pos);
                RebaseMergeState::write_todo(gd, &items)?;
                RebaseMergeState::append_done(gd, &item)?;
                let prev_msgnum = RebaseMergeState::read_msgnum(gd)?.unwrap_or(0);
                RebaseMergeState::write_msgnum(gd, prev_msgnum + 1)?;
                Ok(Some(item))
            }
            Some(SequencerKind::Sequencer) => {
                let mut items = SequencerState::read_todo(gd)?;
                let pos = match items.iter().position(|i| i.command.is_actionable()) {
                    Some(p) => p,
                    None => return Ok(None),
                };
                let item = items.remove(pos);
                SequencerState::write_todo(gd, &items)?;
                Ok(Some(item))
            }
            Some(SequencerKind::RebaseApply) => Err(Error::Refused(
                "rebase-apply session does not support todo stepping".to_string(),
            )),
            None => Err(Error::NoSession),
        }
    }

    /// Records that the current step stopped on conflicts.
    pub fn stop_on_conflict(&self, message: &str) -> Result<()> {
        if !self.is_in_progress() {
            return Err(Error::NoSession);
        }
        let gd = self.repo.git_dir();
        write_merge_msg(gd, message)?;

        if self.kind() == Some(SequencerKind::RebaseMerge) {
            RebaseMergeState::write_message(gd, message)?;
            if RebaseMergeState::read_stopped_sha(gd)?.is_none() {
                if let Some(last_oid) = RebaseMergeState::read_done(gd)?
                    .iter()
                    .rev()
                    .find_map(|item| item.commit)
                {
                    RebaseMergeState::write_stopped_sha(gd, &last_oid)?;
                }
            }
        }
        Ok(())
    }

    /// Continues after conflicts were resolved, clearing conflict markers and popping the
    /// next todo item.
    pub fn continue_(&self) -> Result<Option<TodoItem>> {
        if !self.is_in_progress() {
            return Err(Error::NoSession);
        }
        let gd = self.repo.git_dir();
        let stopped_head = read_cherry_pick_head(gd)?.or(read_revert_head(gd)?);

        self.clear_step_conflict_files()?;

        match self.kind() {
            Some(SequencerKind::Sequencer) => {
                // In Git's `.git/sequencer/todo`, cherry-pick/revert drivers keep the
                // currently conflicting commit at the front of `todo` (often using an
                // abbreviated OID prefix like `pick acc6e44 s1`) alongside full 40-hex
                // `CHERRY_PICK_HEAD` / `REVERT_HEAD`. Drop that completed head item before
                // popping the next one.
                if let Some(stopped_oid) = stopped_head {
                    let mut items = SequencerState::read_todo(gd)?;
                    if let Some(pos) = items.iter().position(|i| i.command.is_actionable()) {
                        if items[pos].matches_commit(&stopped_oid) {
                            items.remove(pos);
                            SequencerState::write_todo(gd, &items)?;
                        }
                    }
                }
                self.next()
            }
            Some(SequencerKind::RebaseMerge) => self.next(),
            Some(SequencerKind::RebaseApply) => Err(Error::Refused(
                "rebase-apply session does not support todo continuation".to_string(),
            )),
            // Single-commit CHERRY_PICK_HEAD / REVERT_HEAD session (no state directory).
            None => Ok(None),
        }
    }

    /// Aborts the session, restoring pre-session `HEAD`/index/worktree when repository objects
    /// are available (honoring `.git/sequencer/abort-safety`), and removes all session state.
    pub fn abort(&self) -> Result<()> {
        if !self.is_in_progress() {
            return Err(Error::NoSession);
        }
        let gd = self.repo.git_dir();

        match self.kind() {
            Some(SequencerKind::Sequencer) => {
                let target_head = SequencerState::read_head(gd)?;
                let safety = SequencerState::read_abort_safety(gd)?;

                if let Some(target_oid) = target_head {
                    self.try_restore_sequencer_head(target_oid, safety)?;
                }

                SequencerState::cleanup(gd)?;
                clear_operation_pseudorefs(gd)?;
            }
            Some(SequencerKind::RebaseMerge) => {
                let orig_head = RebaseMergeState::read_orig_head(gd)?;
                let head_name = RebaseMergeState::read_head_name(gd)?;

                if let Some(orig_oid) = orig_head {
                    self.try_restore_rebase_head(orig_oid, head_name.as_deref())?;
                }

                RebaseMergeState::cleanup(gd)?;
                clear_operation_pseudorefs(gd)?;
            }
            Some(SequencerKind::RebaseApply) => {
                let apply_state = RebaseApplyState::read(gd)?;
                if let Some(orig_oid) = apply_state.orig_head {
                    self.try_restore_rebase_head(orig_oid, apply_state.head_name.as_deref())?;
                }

                RebaseApplyState::cleanup(gd)?;
                clear_operation_pseudorefs(gd)?;
            }
            // Single-commit CHERRY_PICK_HEAD / REVERT_HEAD session without `.git/sequencer/`.
            None => {
                self.try_restore_single_step_head()?;
                clear_operation_pseudorefs(gd)?;
            }
        }

        Ok(())
    }

    /// Ends the session without restoring `HEAD`, index, or worktree (`--quit`).
    ///
    /// Per Git 2.39.5, `--quit` is a no-op (`Ok(())`) when no session is in progress.
    pub fn quit(&self) -> Result<()> {
        let gd = self.repo.git_dir();
        SequencerState::cleanup(gd)?;
        RebaseMergeState::cleanup(gd)?;
        RebaseApplyState::cleanup(gd)?;
        clear_operation_pseudorefs(gd)?;
        Ok(())
    }

    /// Skips the current step, clearing any conflict state, and pops/returns the next todo item.
    pub fn skip(&self) -> Result<Option<TodoItem>> {
        if !self.is_in_progress() {
            return Err(Error::NoSession);
        }
        let gd = self.repo.git_dir();
        let was_stopped = self.has_conflict_state();
        let stopped_head = read_cherry_pick_head(gd)?.or(read_revert_head(gd)?);

        self.clear_step_conflict_files()?;

        match self.kind() {
            Some(SequencerKind::Sequencer) => {
                let mut items = SequencerState::read_todo(gd)?;
                let first_actionable = items.iter().position(|i| i.command.is_actionable());
                let head_matches_stopped = match (stopped_head, first_actionable) {
                    (Some(oid), Some(pos)) => items[pos].matches_commit(&oid),
                    _ => false,
                };
                if head_matches_stopped || !was_stopped {
                    // Drop the skipped step from the front of `todo`.
                    if let Some(pos) = first_actionable {
                        items.remove(pos);
                        SequencerState::write_todo(gd, &items)?;
                    }
                }
                self.next()
            }
            Some(SequencerKind::RebaseMerge) => {
                if !was_stopped {
                    // Drop the un-popped current step from `git-rebase-todo` before stepping.
                    let mut items = RebaseMergeState::read_todo(gd)?;
                    if let Some(pos) = items.iter().position(|i| i.command.is_actionable()) {
                        let skipped = items.remove(pos);
                        RebaseMergeState::write_todo(gd, &items)?;
                        RebaseMergeState::append_done(gd, &skipped)?;
                        let prev = RebaseMergeState::read_msgnum(gd)?.unwrap_or(0);
                        RebaseMergeState::write_msgnum(gd, prev + 1)?;
                    }
                }
                self.next()
            }
            Some(SequencerKind::RebaseApply) => Err(Error::Refused(
                "rebase-apply session does not support todo skipping".to_string(),
            )),
            None => Ok(None),
        }
    }

    // =======================================================================
    // Internal helpers
    // =======================================================================

    fn clear_step_conflict_files(&self) -> Result<()> {
        let gd = self.repo.git_dir();
        clear_operation_pseudorefs(gd)?;
        if self.kind() == Some(SequencerKind::RebaseMerge) {
            RebaseMergeState::remove_stopped_sha(gd)?;
            RebaseMergeState::remove_message(gd)?;
        }
        Ok(())
    }

    /// Restores `HEAD`/index/worktree to `target_oid` using `ResetKind::Merge` when a backing
    /// ODB containing `target_oid` is present, honoring `abort-safety`.
    fn try_restore_sequencer_head(
        &self,
        target_oid: ObjectId,
        abort_safety: Option<ObjectId>,
    ) -> Result<()> {
        let odb = match Odb::open_repo(&self.repo) {
            Ok(o) => o,
            Err(_) => return Ok(()),
        };
        if !odb.exists(&target_oid)? {
            return Ok(());
        }
        let refs = RefStore::open(&self.repo)?;
        let current_head = refs.read_head()?.id();

        // Git 2.39.5 abort-safety check: if user moved HEAD away from `abort-safety`,
        // clean up sequencer state without rewinding HEAD.
        if let (Some(safety), Some(cur)) = (abort_safety, current_head) {
            if cur != safety {
                return Ok(());
            }
        }

        if self.repo.work_tree().is_some() {
            let mut index = load_or_empty_index(&self.repo)?;
            reset(
                &self.repo,
                &odb,
                &refs,
                &mut index,
                &ResetOptions {
                    kind: ResetKind::Merge,
                    target: Some(target_oid),
                    pathspec: None,
                    record_orig_head: false,
                },
            )?;
        } else {
            let head_ref = RefName::from_raw("HEAD");
            refs.update(&head_ref, &target_oid, None, Some("sequencer: abort"))?;
        }
        Ok(())
    }

    /// Restores `HEAD`/branch/index/worktree for `rebase-merge` / `rebase-apply` abort when
    /// a backing ODB containing `orig_oid` is present.
    fn try_restore_rebase_head(
        &self,
        orig_oid: ObjectId,
        head_name: Option<&str>,
    ) -> Result<()> {
        let odb = match Odb::open_repo(&self.repo) {
            Ok(o) => o,
            Err(_) => return Ok(()),
        };
        if !odb.exists(&orig_oid)? {
            return Ok(());
        }
        let refs = RefStore::open(&self.repo)?;

        if self.repo.work_tree().is_some() {
            let mut index = load_or_empty_index(&self.repo)?;
            reset(
                &self.repo,
                &odb,
                &refs,
                &mut index,
                &ResetOptions {
                    kind: ResetKind::Hard,
                    target: Some(orig_oid),
                    pathspec: None,
                    record_orig_head: false,
                },
            )?;
        }

        let head_ref = RefName::from_raw("HEAD");
        if let Some(name) = head_name {
            if name.starts_with("refs/") {
                let branch_ref = RefName::new(name)?;
                refs.update_no_deref(&branch_ref, &orig_oid, None, Some("rebase (abort)"))?;
                refs.set_symbolic(
                    &head_ref,
                    name,
                    Some(&format!("rebase (abort): returning to {}", name)),
                )?;
                return Ok(());
            }
        }
        refs.update_no_deref(&head_ref, &orig_oid, None, Some("rebase (abort)"))?;
        Ok(())
    }

    /// Restores index/worktree to current `HEAD` via `ResetKind::Merge` for a single-commit
    /// `CHERRY_PICK_HEAD` / `REVERT_HEAD` abort when a backing ODB is present.
    fn try_restore_single_step_head(&self) -> Result<()> {
        if self.repo.work_tree().is_none() || !self.repo.git_dir().join("HEAD").is_file() {
            return Ok(());
        }
        let odb = match Odb::open_repo(&self.repo) {
            Ok(o) => o,
            Err(_) => return Ok(()),
        };
        let refs = RefStore::open(&self.repo)?;
        let Some(head_oid) = refs.read_head()?.id() else {
            return Ok(());
        };
        if !odb.exists(&head_oid)? {
            return Ok(());
        }
        let mut index = load_or_empty_index(&self.repo)?;
        reset(
            &self.repo,
            &odb,
            &refs,
            &mut index,
            &ResetOptions {
                kind: ResetKind::Merge,
                target: Some(head_oid),
                pathspec: None,
                record_orig_head: false,
            },
        )?;
        Ok(())
    }
}

fn load_or_empty_index(repo: &RepoPaths) -> Result<Index> {
    let idx_path = repo.index_path();
    if idx_path.is_file() {
        Ok(Index::read(&idx_path)?)
    } else {
        Ok(Index::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{Commit, FileMode, ObjectKind, Signature, Timestamp, Tree, TreeEntry};
    use rgit_refs_config::LockFile;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit-sequencer-test-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    fn oid(ch: char) -> ObjectId {
        let hex: String = std::iter::repeat(ch).take(40).collect();
        ObjectId::from_hex(&hex).expect("valid hex")
    }

    fn init_real_repo(tag: &str) -> (PathBuf, RepoPaths, Odb, RefStore) {
        let root = temp_dir(tag);
        let git_dir = root.join(".git");
        fs::create_dir_all(git_dir.join("objects/info")).unwrap();
        fs::create_dir_all(git_dir.join("objects/pack")).unwrap();
        fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
        fs::create_dir_all(git_dir.join("refs/tags")).unwrap();
        fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();
        fs::write(
            git_dir.join("config"),
            b"[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n",
        )
        .unwrap();
        let repo = RepoPaths::from_git_dir(&git_dir, Some(root.clone())).unwrap();
        let odb = Odb::open_repo(&repo).unwrap();
        let refs = RefStore::open(&repo).unwrap();
        (root, repo, odb, refs)
    }

    fn write_commit(
        odb: &Odb,
        parents: Vec<ObjectId>,
        files: &[(&str, &[u8])],
        msg: &str,
    ) -> ObjectId {
        let mut tree = Tree::new();
        for &(name, data) in files {
            let blob_id = odb.write(ObjectKind::Blob, data).unwrap();
            tree.insert(TreeEntry::new(FileMode::Regular, name.as_bytes(), blob_id));
        }
        let tree_id = odb.write(ObjectKind::Tree, &tree.serialize()).unwrap();
        let sig = Signature::new("Test User", "test@example.com", Timestamp::new(1_700_000_000, 0));
        let commit = Commit::new(
            tree_id,
            parents,
            sig.clone(),
            sig,
            Vec::new(),
            format!("{}\n", msg),
        );
        odb.write(ObjectKind::Commit, &commit.serialize()).unwrap()
    }

    // -----------------------------------------------------------------------
    // Existing baseline tests (preserved)
    // -----------------------------------------------------------------------

    #[test]
    fn command_spellings() {
        assert_eq!(TodoCommand::Pick.as_str(), "pick");
        assert_eq!(TodoCommand::UpdateRef.as_str(), "update-ref");
        assert_eq!(TodoCommand::Fixup.as_str(), "fixup");
        assert_eq!(TodoCommand::FixupC.as_str(), "fixup");
        assert_eq!(TodoCommand::Drop.as_str(), "drop");
        assert_eq!(TodoCommand::Revert.as_str(), "revert");
    }

    #[test]
    fn no_session_by_default() {
        let repo = RepoPaths::from_git_dir("/tmp/none-rgit-seq-default", None).expect("paths");
        let s = Sequencer::new(&repo);
        assert!(!s.is_in_progress());
        assert!(s.state_dir().is_none());
        assert!(s.kind().is_none());
    }

    // -----------------------------------------------------------------------
    // Todo codec tests: every command, alias, -c/-C flag, comments, errors
    // -----------------------------------------------------------------------

    #[test]
    fn parse_and_format_all_commands_and_aliases_roundtrip() {
        let c1 = oid('1');
        let c2 = oid('2');
        let c3 = oid('3');
        let c4 = oid('4');
        let c5 = oid('5');
        let c6 = oid('6');
        let c7 = oid('7');
        let c8 = oid('8');
        let c9 = oid('9');
        let ca = oid('a');

        let input = format!(
            concat!(
                "# leading comment\n",
                "\n",
                "pick {c1} first commit\n",
                "p {c2} short pick\n",
                "reword {c3} reword subject\n",
                "r {c3} short reword\n",
                "edit {c4} edit me\n",
                "e {c4}\n",
                "squash {c5} squash me\n",
                "s {c5} short squash\n",
                "fixup {c6} plain fixup\n",
                "f {c6} short fixup\n",
                "fixup -c {c7} fixup reword msg\n",
                "f -C {c7} fixup keep msg\n",
                "fixup -C {c7}\n",
                "exec echo \"hello world\"\n",
                "x cargo test --quiet\n",
                "break\n",
                "b\n",
                "label onto\n",
                "l branch-1\n",
                "reset onto\n",
                "t branch-1\n",
                "merge -C {c8} branch-1 # Merge branch-1\n",
                "m -c {c8} branch-1 branch-2 # Octopus merge\n",
                "merge branch-1 # Synthesized merge\n",
                "m branch-2\n",
                "update-ref refs/heads/feat\n",
                "u refs/heads/other\n",
                "drop {c9} drop this\n",
                "d {c9} short drop\n",
                "revert {ca} revert this\n",
                "noop\n",
                "   # indented comment\n",
            ),
            c1 = c1.to_hex(),
            c2 = c2.to_hex(),
            c3 = c3.to_hex(),
            c4 = c4.to_hex(),
            c5 = c5.to_hex(),
            c6 = c6.to_hex(),
            c7 = c7.to_hex(),
            c8 = c8.to_hex(),
            c9 = c9.to_hex(),
            ca = ca.to_hex(),
        );

        let items = parse_todo(&input).expect("parse all commands");
        assert_eq!(items.len(), 31);

        // Verify parsed structure for every single command & flag.
        assert_eq!(items[0].command, TodoCommand::Pick);
        assert_eq!(items[0].commit, Some(c1));
        assert_eq!(items[0].subject(), Some("first commit"));

        assert_eq!(items[1].command, TodoCommand::Pick);
        assert_eq!(items[1].commit, Some(c2));
        assert_eq!(items[1].raw, format!("p {} short pick", c2.to_hex()));

        assert_eq!(items[2].command, TodoCommand::Reword);
        assert_eq!(items[3].command, TodoCommand::Reword);

        assert_eq!(items[4].command, TodoCommand::Edit);
        assert_eq!(items[5].command, TodoCommand::Edit);
        assert_eq!(items[5].subject(), None);

        assert_eq!(items[6].command, TodoCommand::Squash);
        assert_eq!(items[7].command, TodoCommand::Squash);

        assert_eq!(items[8].command, TodoCommand::Fixup);
        assert_eq!(items[8].flag(), None);
        assert_eq!(items[9].command, TodoCommand::Fixup);

        assert_eq!(items[10].command, TodoCommand::FixupC);
        assert_eq!(items[10].commit, Some(c7));
        assert_eq!(items[10].flag(), Some(TodoFlag::RewordMessage));
        assert!(items[10].is_reword_flag());
        assert_eq!(items[10].subject(), Some("fixup reword msg"));

        assert_eq!(items[11].command, TodoCommand::FixupC);
        assert_eq!(items[11].flag(), Some(TodoFlag::KeepMessage));
        assert!(items[11].is_keep_message_flag());
        assert_eq!(items[11].subject(), Some("fixup keep msg"));

        assert_eq!(items[12].command, TodoCommand::FixupC);
        assert_eq!(items[12].flag(), Some(TodoFlag::KeepMessage));
        assert_eq!(items[12].subject(), None);

        assert_eq!(items[13].command, TodoCommand::Exec);
        assert_eq!(items[13].exec_command(), Some("echo \"hello world\""));
        assert_eq!(items[14].command, TodoCommand::Exec);
        assert_eq!(items[14].exec_command(), Some("cargo test --quiet"));

        assert_eq!(items[15].command, TodoCommand::Break);
        assert_eq!(items[16].command, TodoCommand::Break);

        assert_eq!(items[17].command, TodoCommand::Label);
        assert_eq!(items[17].label_name(), Some("onto"));
        assert_eq!(items[18].command, TodoCommand::Label);
        assert_eq!(items[18].label_name(), Some("branch-1"));

        assert_eq!(items[19].command, TodoCommand::Reset);
        assert_eq!(items[19].label_name(), Some("onto"));
        assert_eq!(items[20].command, TodoCommand::Reset);
        assert_eq!(items[20].label_name(), Some("branch-1"));

        assert_eq!(items[21].command, TodoCommand::Merge);
        assert_eq!(items[21].commit, Some(c8));
        assert_eq!(items[21].flag(), Some(TodoFlag::KeepMessage));
        assert_eq!(
            items[21].merge_heads_and_oneline(),
            Some((vec!["branch-1"], Some("Merge branch-1")))
        );

        assert_eq!(items[22].command, TodoCommand::Merge);
        assert_eq!(items[22].commit, Some(c8));
        assert_eq!(items[22].flag(), Some(TodoFlag::RewordMessage));
        assert_eq!(
            items[22].merge_heads_and_oneline(),
            Some((vec!["branch-1", "branch-2"], Some("Octopus merge")))
        );

        assert_eq!(items[23].command, TodoCommand::Merge);
        assert_eq!(items[23].commit, None);
        assert_eq!(items[23].flag(), None);
        assert_eq!(
            items[23].merge_heads_and_oneline(),
            Some((vec!["branch-1"], Some("Synthesized merge")))
        );

        assert_eq!(items[24].command, TodoCommand::Merge);
        assert_eq!(
            items[24].merge_heads_and_oneline(),
            Some((vec!["branch-2"], None))
        );

        assert_eq!(items[25].command, TodoCommand::UpdateRef);
        assert_eq!(items[25].ref_name(), Some("refs/heads/feat"));
        assert_eq!(items[26].command, TodoCommand::UpdateRef);
        assert_eq!(items[26].ref_name(), Some("refs/heads/other"));

        assert_eq!(items[27].command, TodoCommand::Drop);
        assert_eq!(items[27].commit, Some(c9));
        assert_eq!(items[28].command, TodoCommand::Drop);

        assert_eq!(items[29].command, TodoCommand::Revert);
        assert_eq!(items[29].commit, Some(ca));
        assert_eq!(items[29].subject(), Some("revert this"));

        assert_eq!(items[30].command, TodoCommand::Noop);

        // Round-trip through `format_todo` preserves `raw` lines (including short aliases).
        let formatted = format_todo(&items);
        let reparsed = parse_todo(&formatted).expect("reparse formatted");
        assert_eq!(reparsed, items);

        // Also verify full comment-preserving round-trip byte-for-byte!
        let preserved = parse_todo_with_options(
            &input,
            &TodoParseOptions {
                comment_char: '#',
                preserve_comments: true,
            },
        )
        .expect("parse preserving comments");
        assert_eq!(preserved.len(), 34);
        assert_eq!(preserved[0].command, TodoCommand::Comment);
        assert_eq!(preserved[1].command, TodoCommand::Comment);
        assert_eq!(format_todo(&preserved), input);
    }

    #[test]
    fn format_todo_synthesizes_canonical_lines_when_raw_is_empty() {
        let c1 = oid('a');
        let c2 = oid('b');
        let items = vec![
            TodoItem {
                command: TodoCommand::Pick,
                commit: Some(c1),
                argument: Some("hello".into()),
                raw: String::new(),
            },
            TodoItem {
                command: TodoCommand::FixupC,
                commit: Some(c1),
                argument: Some("-c reworded".into()),
                raw: String::new(),
            },
            TodoItem {
                command: TodoCommand::FixupC,
                commit: Some(c2),
                argument: Some("-C".into()),
                raw: String::new(),
            },
            TodoItem {
                command: TodoCommand::Merge,
                commit: Some(c2),
                argument: Some("-C feat # Merge feat".into()),
                raw: String::new(),
            },
            TodoItem {
                command: TodoCommand::Merge,
                commit: None,
                argument: Some("feat".into()),
                raw: String::new(),
            },
            TodoItem {
                command: TodoCommand::Exec,
                commit: None,
                argument: Some("true".into()),
                raw: String::new(),
            },
            TodoItem {
                command: TodoCommand::Break,
                commit: None,
                argument: None,
                raw: String::new(),
            },
            TodoItem {
                command: TodoCommand::Drop,
                commit: Some(c1),
                argument: None,
                raw: String::new(),
            },
            TodoItem {
                command: TodoCommand::Revert,
                commit: Some(c2),
                argument: Some("undo".into()),
                raw: String::new(),
            },
            TodoItem {
                command: TodoCommand::UpdateRef,
                commit: None,
                argument: Some("refs/heads/x".into()),
                raw: String::new(),
            },
            TodoItem {
                command: TodoCommand::Noop,
                commit: None,
                argument: None,
                raw: String::new(),
            },
        ];

        let text = format_todo(&items);
        let parsed = parse_todo(&text).expect("reparse synthesized");
        assert_eq!(parsed.len(), items.len());
        assert_eq!(parsed[0].command, TodoCommand::Pick);
        assert_eq!(parsed[1].command, TodoCommand::FixupC);
        assert_eq!(parsed[1].flag(), Some(TodoFlag::RewordMessage));
        assert_eq!(parsed[1].subject(), Some("reworded"));
        assert_eq!(parsed[2].command, TodoCommand::FixupC);
        assert_eq!(parsed[2].flag(), Some(TodoFlag::KeepMessage));
        assert_eq!(parsed[2].subject(), None);
        assert_eq!(parsed[3].command, TodoCommand::Merge);
        assert_eq!(parsed[3].commit, Some(c2));
        assert_eq!(parsed[3].flag(), Some(TodoFlag::KeepMessage));
        assert_eq!(parsed[4].command, TodoCommand::Merge);
        assert_eq!(parsed[4].commit, None);
        assert_eq!(parsed[8].command, TodoCommand::Revert);
        assert_eq!(parsed[9].command, TodoCommand::UpdateRef);
        assert_eq!(parsed[10].command, TodoCommand::Noop);
    }

    #[test]
    fn parse_todo_handles_crlf_custom_comment_char_and_abbreviated_oids() {
        let (root, _repo, odb, _refs) = init_real_repo("abbrev-oid");
        let commit_id = write_commit(&odb, vec![], &[("a.txt", b"hello\n")], "initial");
        let short = commit_id.abbreviated(7);

        let crlf_input = format!("; custom comment\r\npick {} initial\r\n", short);
        let opts = TodoParseOptions {
            comment_char: ';',
            preserve_comments: false,
        };

        // Without ODB, abbreviated hex parses cleanly and preserves raw + commit_spec.
        let parsed = parse_todo_with_options(&crlf_input, &opts).expect("parse abbrev");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].commit, None);
        assert_eq!(parsed[0].commit_spec(), Some(short.as_str()));
        assert_eq!(parsed[0].subject(), Some("initial"));
        assert_eq!(format_todo(&parsed), format!("pick {} initial\n", short));

        // With ODB, abbreviated hex resolves to the full ObjectId.
        let resolved = parse_todo_with_odb(&crlf_input, &odb, &opts).expect("resolve abbrev");
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].commit, Some(commit_id));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn parse_todo_rejects_unknown_and_malformed_lines() {
        let valid = oid('1').to_hex();
        let bad_cases = [
            "bogus 1234567 msg",
            "pick",
            "pick nothex msg",
            "pick 123 short-hex",
            "reword",
            "edit not-a-sha",
            "squash",
            "drop",
            "revert",
            "fixup",
            "fixup -c",
            "fixup -z 1234567",
            "fixup -C nothex",
            "exec",
            "exec    ",
            "break extra",
            "b # trailing comment not allowed by git",
            "noop extra",
            "label",
            "reset",
            "update-ref",
            "merge",
            "merge # only comment",
            "merge -z 1234567 feat",
            "merge -C nothex feat",
            &format!("merge -C {}", valid),
            &format!("merge -c {} # no label", valid),
        ];

        for case in bad_cases {
            let err = parse_todo(case).expect_err(&format!("expected error for '{}'", case));
            assert!(
                matches!(err, Error::Refused(_)),
                "case '{}' produced unexpected error {:?}",
                case,
                err
            );
        }
    }

    // -----------------------------------------------------------------------
    // Root `.git/` pseudoref & MERGE_MSG tests
    // -----------------------------------------------------------------------

    #[test]
    fn pseudorefs_and_merge_msg_atomic_roundtrip() {
        let dir = temp_dir("pseudorefs");
        let h1 = oid('1');
        let h2 = oid('2');
        let h3 = oid('3');
        let tree = oid('4');

        assert_eq!(read_orig_head(&dir).unwrap(), None);
        assert_eq!(read_cherry_pick_head(&dir).unwrap(), None);
        assert_eq!(read_revert_head(&dir).unwrap(), None);
        assert_eq!(read_auto_merge(&dir).unwrap(), None);
        assert_eq!(read_merge_msg(&dir).unwrap(), None);

        write_orig_head(&dir, &h1).unwrap();
        write_cherry_pick_head(&dir, &h2).unwrap();
        write_revert_head(&dir, &h3).unwrap();
        write_auto_merge(&dir, &tree).unwrap();
        let msg = format_conflict_merge_msg("Fix bug", &["z.txt", "a.txt", "z.txt"]);
        assert_eq!(msg, "Fix bug\n\n# Conflicts:\n#\ta.txt\n#\tz.txt\n");
        write_merge_msg(&dir, &msg).unwrap();

        assert_eq!(read_orig_head(&dir).unwrap(), Some(h1));
        assert_eq!(read_cherry_pick_head(&dir).unwrap(), Some(h2));
        assert_eq!(read_revert_head(&dir).unwrap(), Some(h3));
        assert_eq!(read_auto_merge(&dir).unwrap(), Some(tree));
        assert_eq!(read_merge_msg(&dir).unwrap().as_deref(), Some(msg.as_str()));

        // Verify exact on-disk newline termination and absence of stale `.lock` files.
        assert_eq!(
            fs::read_to_string(dir.join("ORIG_HEAD")).unwrap(),
            format!("{}\n", h1.to_hex())
        );
        for name in [
            "ORIG_HEAD",
            "CHERRY_PICK_HEAD",
            "REVERT_HEAD",
            "AUTO_MERGE",
            "MERGE_MSG",
        ] {
            assert!(!LockFile::lock_path_for(&dir.join(name)).exists());
        }

        // Verify `# Conflicts:` comment stripping for `--continue`.
        assert_eq!(strip_merge_msg_comments(&msg, '#'), "Fix bug\n");

        // `clear_operation_pseudorefs` removes transient files while preserving `ORIG_HEAD`.
        clear_operation_pseudorefs(&dir).unwrap();
        assert_eq!(read_orig_head(&dir).unwrap(), Some(h1));
        assert_eq!(read_cherry_pick_head(&dir).unwrap(), None);
        assert_eq!(read_revert_head(&dir).unwrap(), None);
        assert_eq!(read_auto_merge(&dir).unwrap(), None);
        assert_eq!(read_merge_msg(&dir).unwrap(), None);

        let _ = fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // `.git/sequencer/` state & `SequencerOpts` tests
    // -----------------------------------------------------------------------

    #[test]
    fn sequencer_state_and_opts_roundtrip_and_cleanup() {
        let dir = temp_dir("seq-state");
        assert!(!SequencerState::exists(&dir));

        let head = oid('a');
        let safety = oid('b');
        let c1 = oid('c');
        let c2 = oid('d');
        let state = SequencerState {
            head,
            abort_safety: Some(safety),
            todo: vec![TodoItem::pick(c1, "first"), TodoItem::revert(c2, "second")],
            opts: SequencerOpts {
                no_commit: true,
                signoff: true,
                record_origin: true,
                mainline: Some(2),
                allow_empty: true,
                allow_empty_message: true,
                keep_redundant_commits: true,
                edit: Some(true),
                fast_forward: true,
                strategy: Some("ort".to_string()),
                strategy_options: vec![
                    "ignore-space-change".to_string(),
                    "patience".to_string(),
                ],
            },
        };

        state.write(&dir).expect("write sequencer state");
        assert!(SequencerState::exists(&dir));
        assert_eq!(detect_state_kind(&dir), Some(SequencerKind::Sequencer));

        let opts_raw = fs::read_to_string(dir.join("sequencer/opts")).unwrap();
        assert!(opts_raw.starts_with("[options]\n"));
        assert!(opts_raw.contains("strategy-option = ignore-space-change\n"));
        assert!(opts_raw.contains("strategy-option = patience\n"));
        assert!(opts_raw.contains("mainline = 2\n"));

        let loaded = SequencerState::read(&dir).expect("read sequencer state");
        assert_eq!(loaded, state);

        assert!(SequencerState::cleanup(&dir).unwrap());
        assert!(!SequencerState::exists(&dir));
        assert!(!SequencerState::cleanup(&dir).unwrap());

        let _ = fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // `.git/rebase-merge/` state, `author-script`, `rewritten-list`, `update-refs`
    // -----------------------------------------------------------------------

    #[test]
    fn author_script_posix_single_quote_escaping_and_signature_roundtrip() {
        let tricky_names = [
            "O'Connor",
            "A'B \"C\" $D `E` \\F",
            "'leading and trailing'",
            "double''quote",
            "Plain Name",
            "",
        ];
        for name in tricky_names {
            let script = AuthorScript {
                name: name.to_string(),
                email: "o'c+tag@example.com".to_string(),
                date: "@1796475745 -0800".to_string(),
            };
            let formatted = script.format();
            if name == "O'Connor" {
                assert!(
                    formatted.starts_with("GIT_AUTHOR_NAME='O'\\''Connor'\n"),
                    "unexpected format: {}",
                    formatted
                );
            }
            let parsed = AuthorScript::parse(&formatted).expect("parse author-script");
            assert_eq!(parsed, script, "round-trip failed for {:?}", name);

            let sig = parsed.to_signature().expect("to_signature");
            assert_eq!(sig.name(), name);
            assert_eq!(sig.email(), "o'c+tag@example.com");
            assert_eq!(sig.when().seconds(), 1_796_475_745);
            assert_eq!(sig.when().tz_minutes(), -480);
            assert_eq!(AuthorScript::from_signature(&sig), script);
        }

        // Malformed author-script rejected cleanly.
        assert!(AuthorScript::parse("GIT_AUTHOR_NAME='unterminated\n").is_err());
        assert!(AuthorScript::parse("GIT_AUTHOR_NAME='only name'\n").is_err());
    }

    #[test]
    fn rebase_merge_state_full_roundtrip_and_cleanup() {
        let dir = temp_dir("rebase-merge");
        assert!(!RebaseMergeState::exists(&dir));

        let orig = oid('1');
        let onto = oid('2');
        let c1 = oid('3');
        let c2 = oid('4');
        let c1_new = oid('5');

        let state = RebaseMergeState {
            head_name: "refs/heads/feature".to_string(),
            orig_head: orig,
            onto,
            todo: vec![
                TodoItem::pick(c2, "second commit"),
                TodoItem::update_ref("refs/heads/sub-branch"),
            ],
            todo_backup: Some(format!(
                "pick {} first commit\npick {} second commit\n",
                c1.to_hex(),
                c2.to_hex()
            )),
            done: vec![TodoItem::with_commit(TodoCommand::Edit, c1, Some("first commit"))],
            msgnum: 1,
            end: 3,
            message: Some("first commit\n".to_string()),
            message_squash: Some("# This is a combination of 2 commits.\nfirst commit\n".to_string()),
            author_script: Some(AuthorScript {
                name: "O'Connor the III".to_string(),
                email: "oc@example.com".to_string(),
                date: "@1796475745 -0800".to_string(),
            }),
            stopped_sha: Some(c1),
            rewritten_list: vec![(c1, c1_new)],
            update_refs: vec![
                UpdateRefEntry {
                    ref_name: "refs/heads/sub-branch".to_string(),
                    old_oid: c1,
                    new_oid: c1_new,
                },
                UpdateRefEntry {
                    ref_name: "refs/heads/main".to_string(),
                    old_oid: c2,
                    new_oid: ObjectId::null(),
                },
            ],
            interactive: true,
        };

        state.write(&dir).expect("write rebase-merge state");
        assert!(RebaseMergeState::exists(&dir));
        assert_eq!(detect_state_kind(&dir), Some(SequencerKind::RebaseMerge));

        // Verify exact on-disk formats matching Git 2.39.5.
        assert_eq!(
            fs::read_to_string(dir.join("rebase-merge/msgnum")).unwrap(),
            "1\n"
        );
        assert_eq!(
            fs::read_to_string(dir.join("rebase-merge/end")).unwrap(),
            "3\n"
        );
        assert_eq!(
            fs::read_to_string(dir.join("rebase-merge/rewritten-list")).unwrap(),
            format!("{} {}\n", c1.to_hex(), c1_new.to_hex())
        );
        assert_eq!(
            fs::read_to_string(dir.join("rebase-merge/update-refs")).unwrap(),
            format!(
                "refs/heads/sub-branch\n{}\n{}\nrefs/heads/main\n{}\n{}\n",
                c1.to_hex(),
                c1_new.to_hex(),
                c2.to_hex(),
                ObjectId::null().to_hex()
            )
        );
        assert!(dir.join("rebase-merge/interactive").is_file());

        let loaded = RebaseMergeState::read(&dir).expect("read rebase-merge state");
        assert_eq!(loaded, state);

        // Incremental append helpers.
        let c2_new = oid('6');
        RebaseMergeState::append_rewritten(&dir, &c2, &c2_new).unwrap();
        assert_eq!(
            RebaseMergeState::read_rewritten_list(&dir).unwrap(),
            vec![(c1, c1_new), (c2, c2_new)]
        );

        assert!(RebaseMergeState::cleanup(&dir).unwrap());
        assert!(!RebaseMergeState::exists(&dir));

        let _ = fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // `.git/rebase-apply/` detection, metadata read, and cleanup
    // -----------------------------------------------------------------------

    #[test]
    fn rebase_apply_detection_read_and_cleanup() {
        let dir = temp_dir("rebase-apply");
        let apply_dir = dir.join("rebase-apply");
        fs::create_dir_all(&apply_dir).unwrap();

        let orig = oid('a');
        let onto = oid('b');
        let safety = oid('c');
        fs::write(apply_dir.join("head-name"), b"refs/heads/topic\n").unwrap();
        write_oid_file(&apply_dir.join("orig-head"), &orig).unwrap();
        write_oid_file(&apply_dir.join("onto"), &onto).unwrap();
        write_oid_file(&apply_dir.join("abort-safety"), &safety).unwrap();
        fs::write(apply_dir.join("next"), b"2\n").unwrap();
        fs::write(apply_dir.join("last"), b"5\n").unwrap();
        fs::write(apply_dir.join("rebasing"), b"").unwrap();

        let repo = RepoPaths::from_git_dir(&dir, None).unwrap();
        let seq = Sequencer::new(&repo);
        assert!(seq.is_in_progress());
        assert_eq!(seq.kind(), Some(SequencerKind::RebaseApply));
        assert_eq!(seq.state_dir(), Some(apply_dir.clone()));

        let parsed = seq.rebase_apply_state().expect("read rebase-apply");
        assert_eq!(parsed.head_name.as_deref(), Some("refs/heads/topic"));
        assert_eq!(parsed.orig_head, Some(orig));
        assert_eq!(parsed.onto, Some(onto));
        assert_eq!(parsed.abort_safety, Some(safety));
        assert_eq!(parsed.next, Some(2));
        assert_eq!(parsed.last, Some(5));
        assert!(parsed.is_rebasing);
        assert!(!parsed.is_applying);

        seq.quit().expect("quit rebase-apply");
        assert!(!seq.is_in_progress());
        assert!(!RebaseApplyState::exists(&dir));

        let _ = fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // `Sequencer` lifecycle tests across reloads
    // -----------------------------------------------------------------------

    #[test]
    fn sequencer_lifecycle_start_next_conflict_continue_skip_reload_and_quit() {
        let dir = temp_dir("lifecycle");
        let repo = RepoPaths::from_git_dir(&dir, None).unwrap();
        let seq = Sequencer::new(&repo);

        // No-session errors and no-op quit.
        assert!(matches!(seq.todo(), Err(Error::NoSession)));
        assert!(matches!(seq.next(), Err(Error::NoSession)));
        assert!(matches!(seq.continue_(), Err(Error::NoSession)));
        assert!(matches!(seq.skip(), Err(Error::NoSession)));
        assert!(matches!(seq.abort(), Err(Error::NoSession)));
        assert!(matches!(seq.stop_on_conflict("x"), Err(Error::NoSession)));
        seq.quit().expect("quit is no-op without session");

        let head = oid('0');
        let i1 = TodoItem::pick(oid('1'), "one");
        let i2 = TodoItem::pick(oid('2'), "two");
        let i3 = TodoItem::pick(oid('3'), "three");
        let i4 = TodoItem::pick(oid('4'), "four");

        // Empty todo refused.
        assert!(matches!(seq.start(&[], &head), Err(Error::Refused(_))));

        // Start session.
        seq.start(&[i1.clone(), i2.clone(), i3.clone()], &head)
            .expect("start");
        assert!(seq.is_in_progress());
        assert_eq!(seq.state_dir(), Some(dir.join("sequencer")));
        assert_eq!(read_orig_head(&dir).unwrap(), Some(head));
        assert_eq!(seq.head().unwrap(), Some(head));
        assert_eq!(seq.abort_safety().unwrap(), Some(head));

        // Duplicate start refused.
        assert!(matches!(
            seq.start(&[i1.clone()], &head),
            Err(Error::InProgress(_))
        ));

        // Reload from disk and replace todo via `set_todo`.
        let seq2 = Sequencer::new(&repo);
        assert_eq!(seq2.todo().unwrap(), vec![i1.clone(), i2.clone(), i3.clone()]);
        seq2.set_todo(&[i1.clone(), i2.clone(), i3.clone(), i4.clone()])
            .expect("set_todo");
        assert_eq!(seq2.todo().unwrap().len(), 4);

        // Pop item 1 cleanly.
        assert_eq!(seq2.next().unwrap(), Some(i1));
        assert_eq!(seq2.todo().unwrap().len(), 3);

        // Pop item 2 and stop on conflict.
        assert_eq!(seq2.next().unwrap(), Some(i2));
        seq2.stop_on_conflict("two\n\n# Conflicts:\n#\tf.txt\n")
            .expect("stop_on_conflict");
        assert!(seq2.has_conflict_state());
        assert_eq!(
            read_merge_msg(&dir).unwrap().as_deref(),
            Some("two\n\n# Conflicts:\n#\tf.txt\n")
        );

        // Reload and continue -> clears MERGE_MSG and returns item 3.
        let seq3 = Sequencer::new(&repo);
        assert_eq!(seq3.continue_().unwrap(), Some(i3));
        assert!(!seq3.has_conflict_state());
        assert_eq!(read_merge_msg(&dir).unwrap(), None);

        // Stop on item 3, reload, and skip -> returns item 4.
        seq3.stop_on_conflict("three conflict\n").unwrap();
        let seq4 = Sequencer::new(&repo);
        assert_eq!(seq4.skip().unwrap(), Some(i4));
        assert!(!seq4.has_conflict_state());
        assert_eq!(seq4.next().unwrap(), None);

        // Quit removes state without altering ORIG_HEAD.
        seq4.quit().expect("quit");
        assert!(!seq4.is_in_progress());
        assert_eq!(read_orig_head(&dir).unwrap(), Some(head));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sequencer_continue_and_skip_handle_git_head_of_todo_convention() {
        let dir = temp_dir("git-head-todo");
        let repo = RepoPaths::from_git_dir(&dir, None).unwrap();
        let seq = Sequencer::new(&repo);

        let head = oid('0');
        let c1 = oid('1');
        let c2 = oid('2');
        let i1 = TodoItem::pick(c1, "first");
        let i2 = TodoItem::pick(c2, "second");

        // Simulate Git 2.39.5 cherry-pick conflict layout: conflicting commit `c1` stays at
        // index 0 of `.git/sequencer/todo`, and `CHERRY_PICK_HEAD` points to `c1`.
        seq.start(&[i1.clone(), i2.clone()], &head).unwrap();
        write_cherry_pick_head(&dir, &c1).unwrap();
        seq.stop_on_conflict("first\n").unwrap();

        let reloaded = Sequencer::new(&repo);
        let next = reloaded.continue_().unwrap();
        assert_eq!(next, Some(i2.clone()));
        assert_eq!(read_cherry_pick_head(&dir).unwrap(), None);
        assert!(reloaded.todo().unwrap().is_empty());
        reloaded.quit().unwrap();

        // Same check for `skip()`.
        seq.start(&[i1, i2.clone()], &head).unwrap();
        write_cherry_pick_head(&dir, &c1).unwrap();
        seq.stop_on_conflict("first\n").unwrap();

        let reloaded2 = Sequencer::new(&repo);
        let next_after_skip = reloaded2.skip().unwrap();
        assert_eq!(next_after_skip, Some(i2));
        assert_eq!(read_cherry_pick_head(&dir).unwrap(), None);
        reloaded2.quit().unwrap();

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sequencer_lifecycle_in_rebase_merge_mode_across_reloads() {
        let dir = temp_dir("rebase-lifecycle");
        let repo = RepoPaths::from_git_dir(&dir, None).unwrap();
        let seq = Sequencer::new(&repo);

        let orig = oid('1');
        let onto = oid('2');
        let c1 = oid('3');
        let c2 = oid('4');
        let i1 = TodoItem::pick(c1, "first");
        let i2 = TodoItem::pick(c2, "second");

        let rm_state = RebaseMergeState {
            head_name: "refs/heads/main".to_string(),
            orig_head: orig,
            onto,
            todo: vec![i1.clone(), i2.clone()],
            todo_backup: Some(format_todo(&[i1.clone(), i2.clone()])),
            done: Vec::new(),
            msgnum: 0,
            end: 2,
            message: None,
            message_squash: None,
            author_script: None,
            stopped_sha: None,
            rewritten_list: Vec::new(),
            update_refs: Vec::new(),
            interactive: true,
        };

        seq.start_rebase_merge(&rm_state).unwrap();
        assert_eq!(seq.kind(), Some(SequencerKind::RebaseMerge));

        // Step 1: pop i1 -> `done` gets i1, `msgnum` becomes 1.
        assert_eq!(seq.next().unwrap(), Some(i1.clone()));
        assert_eq!(RebaseMergeState::read_msgnum(&dir).unwrap(), Some(1));
        assert_eq!(RebaseMergeState::read_done(&dir).unwrap(), vec![i1]);

        // Stop on conflict -> writes `message` and `stopped-sha` = c1.
        seq.stop_on_conflict("first\n").unwrap();
        assert_eq!(RebaseMergeState::read_stopped_sha(&dir).unwrap(), Some(c1));
        assert_eq!(
            RebaseMergeState::read_message(&dir).unwrap().as_deref(),
            Some("first\n")
        );

        // Reload and continue -> clears `stopped-sha` & `message`, returns i2, `msgnum` -> 2.
        let seq2 = Sequencer::new(&repo);
        assert_eq!(seq2.continue_().unwrap(), Some(i2));
        assert_eq!(RebaseMergeState::read_stopped_sha(&dir).unwrap(), None);
        assert_eq!(RebaseMergeState::read_msgnum(&dir).unwrap(), Some(2));

        // Abort cleans up `.git/rebase-merge/`.
        seq2.abort().unwrap();
        assert!(!seq2.is_in_progress());
        assert!(!RebaseMergeState::exists(&dir));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sequencer_abort_restores_real_repo_and_respects_abort_safety() {
        let (root, repo, odb, refs) = init_real_repo("real-abort");
        let c1 = write_commit(&odb, vec![], &[("f.txt", b"v1\n")], "c1");
        let c2 = write_commit(&odb, vec![c1], &[("f.txt", b"v2\n")], "c2");
        let c3 = write_commit(&odb, vec![c2], &[("f.txt", b"v3\n")], "c3");

        let main_ref = RefName::new("refs/heads/main").unwrap();
        refs.update_no_deref(&main_ref, &c1, None, None).unwrap();
        fs::write(root.join("f.txt"), b"v1\n").unwrap();
        let mut idx = Index::new();
        reset(
            &repo,
            &odb,
            &refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Hard,
                target: Some(c1),
                pathspec: None,
                record_orig_head: false,
            },
        )
        .unwrap();

        // 1. Sequencer abort restores HEAD + worktree back to c1 when HEAD == abort-safety.
        let seq = Sequencer::new(&repo);
        seq.start(&[TodoItem::pick(c2, "c2"), TodoItem::pick(c3, "c3")], &c1)
            .unwrap();
        // Simulate sequencer advancing HEAD to c2 and updating abort-safety to c2.
        reset(
            &repo,
            &odb,
            &refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Hard,
                target: Some(c2),
                pathspec: None,
                record_orig_head: false,
            },
        )
        .unwrap();
        seq.set_abort_safety(&c2).unwrap();

        let reloaded = Sequencer::new(&repo);
        reloaded.abort().expect("abort back to c1");
        assert!(!reloaded.is_in_progress());
        assert_eq!(refs.read_head().unwrap().id(), Some(c1));
        assert_eq!(fs::read(root.join("f.txt")).unwrap(), b"v1\n");

        // 2. Abort-safety guard: if user manually moved HEAD away from abort-safety (to c3),
        //    abort cleans up `.git/sequencer/` WITHOUT rewinding HEAD!
        seq.start(&[TodoItem::pick(c2, "c2")], &c1).unwrap();
        reset(
            &repo,
            &odb,
            &refs,
            &mut idx,
            &ResetOptions {
                kind: ResetKind::Hard,
                target: Some(c3),
                pathspec: None,
                record_orig_head: false,
            },
        )
        .unwrap();
        // abort-safety is still c1, while HEAD is now c3.
        seq.abort().expect("abort with moved HEAD");
        assert!(!seq.is_in_progress());
        assert_eq!(refs.read_head().unwrap().id(), Some(c3));
        assert_eq!(fs::read(root.join("f.txt")).unwrap(), b"v3\n");

        // 3. Rebase-merge abort reattaches detached HEAD to `refs/heads/main` at `orig_head`.
        let head_ref = RefName::from_raw("HEAD");
        refs.update_no_deref(&head_ref, &c2, None, None).unwrap(); // detach HEAD at c2
        let rm_state = RebaseMergeState {
            head_name: "refs/heads/main".to_string(),
            orig_head: c1,
            onto: c2,
            todo: vec![TodoItem::pick(c3, "c3")],
            todo_backup: None,
            done: Vec::new(),
            msgnum: 0,
            end: 1,
            message: None,
            message_squash: None,
            author_script: None,
            stopped_sha: None,
            rewritten_list: Vec::new(),
            update_refs: Vec::new(),
            interactive: false,
        };
        seq.start_rebase_merge(&rm_state).unwrap();
        seq.abort().expect("abort rebase-merge");
        assert!(!seq.is_in_progress());
        let head_after = refs.read_head().unwrap();
        assert_eq!(head_after.refname(), Some("refs/heads/main"));
        assert_eq!(head_after.id(), Some(c1));
        assert_eq!(fs::read(root.join("f.txt")).unwrap(), b"v1\n");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn single_step_pseudoref_detection_abort_quit_and_lock_contention() {
        let dir = temp_dir("single-step-lock");
        let repo = RepoPaths::from_git_dir(&dir, None).unwrap();
        let seq = Sequencer::new(&repo);

        let c1 = oid('e');
        let orig = oid('f');
        write_orig_head(&dir, &orig).unwrap();
        write_cherry_pick_head(&dir, &c1).unwrap();
        write_merge_msg(&dir, "single pick\n").unwrap();

        // Single-commit cherry-pick has no state_dir, yet `is_in_progress()` is true.
        assert_eq!(seq.state_dir(), None);
        assert!(seq.is_in_progress());
        assert!(seq.has_conflict_state());

        // `continue_()` clears single-step markers and returns `Ok(None)`.
        assert_eq!(seq.continue_().unwrap(), None);
        assert!(!seq.is_in_progress());
        assert_eq!(read_orig_head(&dir).unwrap(), Some(orig));

        // Single-commit revert `abort()` cleans up REVERT_HEAD & MERGE_MSG.
        write_revert_head(&dir, &c1).unwrap();
        write_merge_msg(&dir, "single revert\n").unwrap();
        assert!(seq.is_in_progress());
        seq.abort().expect("abort single revert");
        assert!(!seq.is_in_progress());
        assert_eq!(read_revert_head(&dir).unwrap(), None);
        assert_eq!(read_merge_msg(&dir).unwrap(), None);
        assert_eq!(read_orig_head(&dir).unwrap(), Some(orig));

        // Atomic LockFile guard: pre-existing `.lock` prevents overwriting target.
        let lock_path = LockFile::lock_path_for(&dir.join("ORIG_HEAD"));
        fs::write(&lock_path, b"locked").unwrap();
        assert!(write_orig_head(&dir, &c1).is_err());
        assert_eq!(read_orig_head(&dir).unwrap(), Some(orig));
        let _ = fs::remove_file(&lock_path);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sequencer_continue_and_skip_drop_abbreviated_conflicting_head() {
        let dir = temp_dir("abbrev-head-todo");
        let repo = RepoPaths::from_git_dir(&dir, None).unwrap();
        let seq = Sequencer::new(&repo);

        let head = ObjectId::from_hex("0123456789abcdef0123456789abcdef01234567").unwrap();
        let c1 = ObjectId::from_hex("acc6e44deadbeef0123456789abcdef012345678").unwrap();
        let c2 = ObjectId::from_hex("b771234deadbeef0123456789abcdef012345678").unwrap();

        // Git 2.39.5 writes abbreviated OIDs in `.git/sequencer/todo` alongside 40-hex
        // `CHERRY_PICK_HEAD` / `REVERT_HEAD`.
        let abbrev_todo = parse_todo("pick acc6e44 s1\npick b771234 s2\n").unwrap();
        assert_eq!(abbrev_todo[0].commit, None);
        assert_eq!(abbrev_todo[0].commit_spec(), Some("acc6e44"));
        assert!(abbrev_todo[0].matches_commit(&c1));
        assert!(!abbrev_todo[0].matches_commit(&c2));

        // Case-insensitive hex prefix match as well.
        let upper_todo = parse_todo("revert ACC6E44 s1\nrevert B771234 s2\n").unwrap();
        assert!(upper_todo[0].matches_commit(&c1));

        // 1. `continue_()` drops the abbreviated conflicting head and advances to `s2`.
        seq.start(&abbrev_todo, &head).unwrap();
        write_cherry_pick_head(&dir, &c1).unwrap();
        seq.stop_on_conflict("s1\n").unwrap();

        let reloaded = Sequencer::new(&repo);
        let next_after_continue = reloaded.continue_().unwrap();
        assert_eq!(
            next_after_continue.as_ref().and_then(|i| i.subject()),
            Some("s2")
        );
        assert_eq!(
            next_after_continue.as_ref().and_then(|i| i.commit_spec()),
            Some("b771234")
        );
        assert!(reloaded.todo().unwrap().is_empty());
        reloaded.quit().unwrap();

        // 2. `skip()` drops the abbreviated conflicting head (even uppercase/revert) and advances.
        seq.start(&upper_todo, &head).unwrap();
        write_revert_head(&dir, &c1).unwrap();
        seq.stop_on_conflict("Revert \"s1\"\n").unwrap();

        let reloaded2 = Sequencer::new(&repo);
        let next_after_skip = reloaded2.skip().unwrap();
        assert_eq!(
            next_after_skip.as_ref().and_then(|i| i.subject()),
            Some("s2")
        );
        assert!(reloaded2.todo().unwrap().is_empty());
        reloaded2.quit().unwrap();

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reset_new_root_and_merge_label_with_hash() {
        // `reset [new root]` (emitted by `git rebase -i --rebase-merges --root`).
        let items = parse_todo(concat!(
            "reset [new root]\n",
            "t [new root]\n",
            "reset onto # base commit\n",
            "label branch-1 # topic\n",
            "merge issue#1 # merge msg\n",
            "merge issue#1 issue#2 # octopus #3\n",
            "merge issue#42\n",
        ))
        .expect("parse reset [new root] and merge with #");

        assert_eq!(items[0].command, TodoCommand::Reset);
        assert_eq!(items[0].label_name(), Some("[new root]"));
        assert_eq!(items[1].command, TodoCommand::Reset);
        assert_eq!(items[1].label_name(), Some("[new root]"));
        assert_eq!(items[2].command, TodoCommand::Reset);
        assert_eq!(items[2].label_name(), Some("onto"));
        assert_eq!(items[3].command, TodoCommand::Label);
        assert_eq!(items[3].label_name(), Some("branch-1"));

        // Trailing comment on `reset [new root]` is NOT treated as `[new root]` sentinel.
        let with_comment = parse_todo("reset [new root] # comment\n").unwrap();
        assert_ne!(with_comment[0].label_name(), Some("[new root]"));

        // `#` embedded in merge label name is preserved; only whitespace-preceded `#` starts comment.
        assert_eq!(
            items[4].merge_heads_and_oneline(),
            Some((vec!["issue#1"], Some("merge msg")))
        );
        assert_eq!(
            items[5].merge_heads_and_oneline(),
            Some((vec!["issue#1", "issue#2"], Some("octopus #3")))
        );
        assert_eq!(
            items[6].merge_heads_and_oneline(),
            Some((vec!["issue#42"], None))
        );
    }

    #[test]
    fn sequencer_opts_gitconfig_escaping_roundtrips_cr_and_special_chars() {
        let opts = SequencerOpts {
            strategy: Some("custom \"strat\" \\ # ;".to_string()),
            strategy_options: vec![
                "with\rcarriage".to_string(),
                "with\nnewline\tand\x08backspace".to_string(),
                " leading and trailing ".to_string(),
                "plain".to_string(),
            ],
            ..Default::default()
        };

        let formatted = opts.format();
        // Must NOT emit invalid `\r` escape rejected by gitconfig / Git 2.39.5.
        assert!(
            !formatted.contains("\\r"),
            "invalid \\r escape emitted in opts:\n{}",
            formatted
        );
        assert!(formatted.contains("\\b"));
        assert!(formatted.contains("\\n"));
        assert!(formatted.contains("\\t"));

        let parsed = SequencerOpts::parse(&formatted).expect("parse formatted sequencer/opts");
        assert_eq!(parsed, opts);
    }
}
