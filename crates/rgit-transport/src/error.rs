//! Error type for transport and protocol failures.

use rgit_object::ObjectId;
use std::ffi::OsString;
use std::fmt;
use std::io;

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Transport failures.
#[derive(Debug)]
pub enum Error {
    /// Interface exists but has no implementation yet.
    Unimplemented(&'static str),
    /// Underlying I/O failure.
    Io(io::Error),
    /// The peer violated the protocol.
    Protocol(String),
    /// The remote rejected a request (push refusal, missing ref, ...).
    Rejected(String),
    /// A URL could not be parsed or its scheme is unsupported.
    BadUrl(String),
    /// A refspec could not be parsed or is invalid.
    BadRefSpec(String),
    /// An out-of-scope protocol feature (such as shallow or partial clone) was requested.
    Unsupported(String),
    /// A program exists but the kernel cannot execute its format (`ENOEXEC`). Callers may
    /// retry through `/bin/sh` exactly like Git's `run-command` fallback.
    ExecFormat(OsString),
    /// The remote hung up or the connection failed.
    Connection(String),
    /// An object required by a walk is absent and may have to be lazily fetched.
    MissingObject(ObjectId),
    /// A lower-layer error.
    Other(String),
}

impl Error {
    /// True when this error wraps an `io::ErrorKind::UnexpectedEof`.
    pub fn is_unexpected_eof(&self) -> bool {
        matches!(self, Error::Io(e) if e.kind() == io::ErrorKind::UnexpectedEof)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unimplemented(what) => write!(f, "unimplemented: {}", what),
            Error::Io(e) => write!(f, "{}", e),
            Error::Protocol(msg) => write!(f, "protocol error: {}", msg),
            Error::Rejected(msg) => write!(f, "rejected: {}", msg),
            Error::BadUrl(url) => write!(f, "bad url: {}", url),
            Error::BadRefSpec(spec) => write!(f, "invalid refspec '{}'", spec),
            Error::Unsupported(msg) => write!(f, "unsupported: {}", msg),
            Error::ExecFormat(program) => {
                write!(f, "cannot execute '{}': exec format error", program.to_string_lossy())
            }
            Error::Connection(msg) => write!(f, "connection failure: {}", msg),
            Error::MissingObject(oid) => write!(f, "missing object {}", oid.to_hex()),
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

impl From<rgit_hash_zlib::Error> for Error {
    fn from(e: rgit_hash_zlib::Error) -> Self {
        Error::Other(e.to_string())
    }
}
