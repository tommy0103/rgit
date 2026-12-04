//! Error type shared by every routine in this crate.

use std::fmt;

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Failures produced by hashing and DEFLATE/zlib routines.
#[derive(Debug)]
pub enum Error {
    /// The routine exists as an interface but has no implementation yet.
    Unimplemented(&'static str),
    /// The compressed stream is malformed (bad header, bad huffman table, bad distance, ...).
    Corrupt(String),
    /// The compressed stream ended before the final block / checksum.
    Truncated,
    /// The caller's output buffer or size hint was not usable.
    Invalid(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unimplemented(what) => write!(f, "unimplemented: {}", what),
            Error::Corrupt(msg) => write!(f, "corrupt compressed stream: {}", msg),
            Error::Truncated => write!(f, "truncated compressed stream"),
            Error::Invalid(msg) => write!(f, "invalid argument: {}", msg),
        }
    }
}

impl std::error::Error for Error {}
