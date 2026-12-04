//! The sequencer state machine (`cherry-pick`, `revert`, `rebase`).

use crate::error::{Error, Result};
use rgit_object::ObjectId;
use rgit_refs_config::RepoPaths;

/// A todo-list command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TodoCommand {
    /// `pick`
    Pick,
    /// `reword`
    Reword,
    /// `edit`
    Edit,
    /// `squash`
    Squash,
    /// `fixup`
    Fixup,
    /// `fixup -C` / `fixup -c`
    FixupC,
    /// `exec`
    Exec,
    /// `break`
    Break,
    /// `label`
    Label,
    /// `reset`
    Reset,
    /// `merge`
    Merge,
    /// `update-ref`
    UpdateRef,
    /// `noop`
    Noop,
}

impl TodoCommand {
    /// Canonical spelling used in todo files.
    pub fn as_str(self) -> &'static str {
        match self {
            TodoCommand::Pick => "pick",
            TodoCommand::Reword => "reword",
            TodoCommand::Edit => "edit",
            TodoCommand::Squash => "squash",
            TodoCommand::Fixup => "fixup",
            TodoCommand::FixupC => "fixup",
            TodoCommand::Exec => "exec",
            TodoCommand::Break => "break",
            TodoCommand::Label => "label",
            TodoCommand::Reset => "reset",
            TodoCommand::Merge => "merge",
            TodoCommand::UpdateRef => "update-ref",
            TodoCommand::Noop => "noop",
        }
    }
}

/// One todo-list entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TodoItem {
    /// Command.
    pub command: TodoCommand,
    /// Commit the command applies to (absent for `exec`, `label`, `break`).
    pub commit: Option<ObjectId>,
    /// Argument (`exec` command line, `label`/`reset` name, `merge` flags).
    pub argument: Option<String>,
    /// Original text of the line, for `rebase --edit-todo` round-tripping.
    pub raw: String,
}

/// Persistent sequencer session (`.git/sequencer`, `.git/rebase-merge`, `.git/rebase-apply`).
#[derive(Debug)]
pub struct Sequencer {
    repo: std::path::PathBuf,
}

impl Sequencer {
    /// Binds a sequencer to a repository.
    pub fn new(repo: &RepoPaths) -> Self {
        Sequencer {
            repo: repo.git_dir().to_path_buf(),
        }
    }

    /// Directory holding the active session state, if any.
    pub fn state_dir(&self) -> Option<std::path::PathBuf> {
        let _ = &self.repo;
        None
    }

    /// True when a cherry-pick/revert/rebase session is in progress.
    pub fn is_in_progress(&self) -> bool {
        self.state_dir().is_some()
    }

    /// Starts a new session with `todo`.
    pub fn start(&self, _todo: &[TodoItem], _head: &ObjectId) -> Result<()> {
        Err(Error::Unimplemented("Sequencer::start"))
    }

    /// Reads the remaining todo items.
    pub fn todo(&self) -> Result<Vec<TodoItem>> {
        Err(Error::Unimplemented("Sequencer::todo"))
    }

    /// Replaces the todo list (used by `rebase --edit-todo`).
    pub fn set_todo(&self, _todo: &[TodoItem]) -> Result<()> {
        Err(Error::Unimplemented("Sequencer::set_todo"))
    }

    /// Pops and returns the next todo item.
    pub fn next(&self) -> Result<Option<TodoItem>> {
        Err(Error::Unimplemented("Sequencer::next"))
    }

    /// Records that the current step stopped on conflicts.
    pub fn stop_on_conflict(&self, _message: &str) -> Result<()> {
        Err(Error::Unimplemented("Sequencer::stop_on_conflict"))
    }

    /// Continues after conflicts were resolved.
    pub fn continue_(&self) -> Result<Option<TodoItem>> {
        Err(Error::Unimplemented("Sequencer::continue"))
    }

    /// Aborts the session and restores the pre-session state.
    pub fn abort(&self) -> Result<()> {
        Err(Error::Unimplemented("Sequencer::abort"))
    }

    /// Ends the session without restoring state (`--quit`).
    pub fn quit(&self) -> Result<()> {
        Err(Error::Unimplemented("Sequencer::quit"))
    }

    /// Skips the current step.
    pub fn skip(&self) -> Result<Option<TodoItem>> {
        Err(Error::Unimplemented("Sequencer::skip"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_spellings() {
        assert_eq!(TodoCommand::Pick.as_str(), "pick");
        assert_eq!(TodoCommand::UpdateRef.as_str(), "update-ref");
        assert_eq!(TodoCommand::Fixup.as_str(), "fixup");
    }

    #[test]
    fn no_session_by_default() {
        let repo = rgit_refs_config::RepoPaths::from_git_dir("/tmp/none", None).expect("paths");
        let s = Sequencer::new(&repo);
        assert!(!s.is_in_progress());
        assert!(s.state_dir().is_none());
    }
}
