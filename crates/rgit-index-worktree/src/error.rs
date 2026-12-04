//! Error type for index and worktree operations.

use std::fmt;
use std::io;

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Index/worktree failures.
#[derive(Debug)]
pub enum Error {
    /// Interface exists but has no implementation yet.
    Unimplemented(&'static str),
    /// Underlying filesystem failure.
    Io(io::Error),
    /// Malformed `.git/index` or extension payload.
    Corrupt(String),
    /// A path does not exist in the index / worktree.
    PathNotFound(String),
    /// A path would be overwritten or is otherwise protected from modification.
    ProtectedPath(String),
    /// A lower-layer error.
    Other(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unimplemented(what) => write!(f, "unimplemented: {}", what),
            Error::Io(e) => write!(f, "{}", e),
            Error::Corrupt(msg) => write!(f, "corrupt index: {}", msg),
            Error::PathNotFound(p) => write!(f, "path not found: {}", p),
            Error::ProtectedPath(p) => write!(f, "refusing to touch protected path: {}", p),
            Error::Other(msg) => write!(f, "{}", msg),
        }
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
