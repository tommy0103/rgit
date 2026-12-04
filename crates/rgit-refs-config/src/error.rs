//! Error type for configuration, refs and path-matching failures.

use std::fmt;
use std::io;

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Failures produced by this crate.
#[derive(Debug)]
pub enum Error {
    /// Interface exists but has no implementation yet.
    Unimplemented(&'static str),
    /// Underlying filesystem failure.
    Io(io::Error),
    /// Malformed configuration or ref file.
    Config(String),
    /// A reference name is syntactically invalid.
    BadRefName(String),
    /// A reference does not exist.
    RefNotFound(String),
    /// A compare-and-swap precondition failed (`update-ref` old-value mismatch).
    LockContention(String),
    /// A pathspec / ignore pattern could not be parsed.
    BadPattern(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unimplemented(what) => write!(f, "unimplemented: {}", what),
            Error::Io(e) => write!(f, "{}", e),
            Error::Config(msg) => write!(f, "bad config: {}", msg),
            Error::BadRefName(name) => write!(f, "invalid reference name: {}", name),
            Error::RefNotFound(name) => write!(f, "reference not found: {}", name),
            Error::LockContention(path) => write!(f, "unable to lock '{}'", path),
            Error::BadPattern(p) => write!(f, "bad pattern: {}", p),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}
