//! Error type for revision walking, diffing and text analysis.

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
    /// A revision expression could not be resolved.
    BadRevision(String),
    /// A diff/patch/blame input was malformed.
    BadInput(String),
    /// A lower-layer error.
    Other(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unimplemented(what) => write!(f, "unimplemented: {}", what),
            Error::Io(e) => write!(f, "{}", e),
            Error::BadRevision(r) => write!(f, "bad revision: {}", r),
            Error::BadInput(msg) => write!(f, "bad input: {}", msg),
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
