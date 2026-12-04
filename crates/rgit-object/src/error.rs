//! Error type for object parsing and serialization.

use std::fmt;

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Object-model failures.
#[derive(Debug)]
pub enum Error {
    /// Interface exists but has no implementation yet.
    Unimplemented(&'static str),
    /// Malformed object payload or header.
    Corrupt(String),
    /// A hex string was not 40 valid hexadecimal characters.
    BadHex(String),
    /// A required field was missing from a commit/tag/tree payload.
    MissingField(&'static str),
    /// A numeric field could not be parsed.
    BadNumber(String),
    /// An object kind string was not one of blob/tree/commit/tag.
    BadKind(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unimplemented(what) => write!(f, "unimplemented: {}", what),
            Error::Corrupt(msg) => write!(f, "corrupt object: {}", msg),
            Error::BadHex(s) => write!(f, "not a valid object name: {}", s),
            Error::MissingField(field) => write!(f, "object is missing field '{}'", field),
            Error::BadNumber(s) => write!(f, "bad numeric field: {}", s),
            Error::BadKind(s) => write!(f, "unknown object type: {}", s),
        }
    }
}

impl std::error::Error for Error {}
