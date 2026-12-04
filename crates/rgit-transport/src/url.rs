//! Remote URL parsing.

use crate::error::{Error, Result};

/// A parsed remote URL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Url {
    /// A local filesystem path or a bare repository path.
    Local {
        /// Absolute or relative path.
        path: String,
    },
    /// `file:///path`
    File {
        /// Path component.
        path: String,
    },
    /// `http://` or `https://`
    Http {
        /// Full URL text.
        url: String,
    },
    /// `ssh://[user@]host[:port]/path`
    Ssh {
        /// Optional user.
        user: Option<String>,
        /// Host name.
        host: String,
        /// Optional port.
        port: Option<u16>,
        /// Absolute path on the remote.
        path: String,
    },
    /// SCP-style `[user@]host:path`
    Scp {
        /// Optional user.
        user: Option<String>,
        /// Host name.
        host: String,
        /// Path on the remote (may be relative).
        path: String,
    },
}

impl Url {
    /// Path component for local-ish URLs.
    pub fn path(&self) -> Option<&str> {
        match self {
            Url::Local { path } | Url::File { path } => Some(path),
            Url::Ssh { path, .. } | Url::Scp { path, .. } => Some(path),
            Url::Http { .. } => None,
        }
    }

    /// True when the URL requires an SSH client.
    pub fn is_ssh(&self) -> bool {
        matches!(self, Url::Ssh { .. } | Url::Scp { .. })
    }
}

/// Parses a remote URL string.
///
/// Handles `ssh://`, `git://` (unsupported), `http(s)://`, `file://`, SCP-style
/// `[user@]host:path` (only when the part before `:` is not a Windows drive or a local path
/// containing `:`), and plain local paths.
pub fn parse_url(_url: &str) -> Result<Url> {
    Err(Error::Unimplemented("parse_url"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accessors() {
        let u = Url::Ssh {
            user: Some("git".into()),
            host: "example.com".into(),
            port: Some(2222),
            path: "/srv/repo.git".into(),
        };
        assert!(u.is_ssh());
        assert_eq!(u.path(), Some("/srv/repo.git"));
        assert!(!Url::Http { url: "http://x/".into() }.is_ssh());
        assert_eq!(Url::Local { path: "/tmp/r".into() }.path(), Some("/tmp/r"));
    }
}
