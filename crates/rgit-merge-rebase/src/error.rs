//! Error type for merge, sequencer and ref-mutating operations.

use std::fmt;
use std::io;

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Merge/sequencer failures.
#[derive(Debug)]
pub enum Error {
    /// Interface exists but has no implementation yet.
    Unimplemented(&'static str),
    /// Underlying filesystem failure.
    Io(io::Error),
    /// The operation stopped because of conflicts; the caller must resolve and continue.
    Conflicts(Vec<String>),
    /// A sequencer session is already in progress.
    InProgress(String),
    /// No sequencer session is in progress.
    NoSession,
    /// The requested operation is not possible (e.g. unrelated histories, empty todo).
    Refused(String),
    /// The caller's editor hook failed (message is already user-facing, including advice).
    Editor(String),
    /// A lower-layer error.
    Other(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unimplemented(what) => write!(f, "unimplemented: {}", what),
            Error::Io(e) => write!(f, "{}", e),
            Error::Conflicts(paths) => write!(f, "conflict in {}", paths.join(", ")),
            Error::InProgress(what) => write!(f, "{} already in progress", what),
            Error::NoSession => write!(f, "no cherry-pick or revert in progress"),
            Error::Refused(msg) => write!(f, "{}", msg),
            Error::Editor(msg) => write!(f, "{}", msg),
            Error::Other(msg) => write!(f, "{}", msg),
        }
    }
}

impl Error {
    /// Returns `true` if this error represents unresolved merge/sequencer conflicts.
    pub fn is_conflicts(&self) -> bool {
        matches!(self, Error::Conflicts(_))
    }

    /// Constructs an [`Error::Conflicts`] from a slice of [`ConflictPath`] entries.
    pub fn from_conflicts(conflicts: &[crate::conflict::ConflictPath]) -> Self {
        let paths = conflicts
            .iter()
            .map(|c| String::from_utf8_lossy(&c.path).into_owned())
            .collect();
        Error::Conflicts(paths)
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<rgit_object::Error> for Error {
    fn from(e: rgit_object::Error) -> Self {
        Error::Other(e.to_string())
    }
}

impl From<rgit_refs_config::Error> for Error {
    fn from(e: rgit_refs_config::Error) -> Self {
        Error::Other(e.to_string())
    }
}

impl From<rgit_odb_pack::Error> for Error {
    fn from(e: rgit_odb_pack::Error) -> Self {
        Error::Other(e.to_string())
    }
}

impl From<rgit_revwalk_diff::Error> for Error {
    fn from(e: rgit_revwalk_diff::Error) -> Self {
        Error::Other(e.to_string())
    }
}

impl From<rgit_index_worktree::Error> for Error {
    fn from(e: rgit_index_worktree::Error) -> Self {
        Error::Other(e.to_string())
    }
}
