//! Error type for the object database.

use std::fmt;
use std::io;

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Object-database failures.
#[derive(Debug)]
pub enum Error {
    /// Interface exists but has no implementation yet.
    Unimplemented(&'static str),
    /// Underlying filesystem failure.
    Io(io::Error),
    /// Object not present in the database.
    NotFound(String),
    /// Malformed pack/idx/loose object.
    Corrupt(String),
    /// A delta chain exceeded the configured depth or contains a cycle.
    DeltaChain(String),
    /// The requested operation is not supported by this build.
    Unsupported(String),
    /// A lower-layer error (hashing, zlib, object model, refs).
    Other(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unimplemented(what) => write!(f, "unimplemented: {}", what),
            Error::Io(e) => write!(f, "{}", e),
            Error::NotFound(id) => write!(f, "object not found: {}", id),
            Error::Corrupt(msg) => write!(f, "corrupt object database: {}", msg),
            Error::DeltaChain(msg) => write!(f, "bad delta chain: {}", msg),
            Error::Unsupported(msg) => write!(f, "unsupported: {}", msg),
            Error::Other(msg) => write!(f, "{}", msg),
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

impl From<rgit_object::Error> for Error {
    fn from(e: rgit_object::Error) -> Self {
        Error::Other(e.to_string())
    }
}

impl From<rgit_hash_zlib::Error> for Error {
    fn from(e: rgit_hash_zlib::Error) -> Self {
        Error::Other(e.to_string())
    }
}

impl From<rgit_refs_config::Error> for Error {
    fn from(e: rgit_refs_config::Error) -> Self {
        Error::Other(e.to_string())
    }
}
