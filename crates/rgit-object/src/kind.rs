//! The four Git object kinds.

use crate::error::{Error, Result};

/// Kind of a Git object, as spelled in the object header and in `cat-file -t` output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ObjectKind {
    /// Raw file content.
    Blob,
    /// Directory listing.
    Tree,
    /// Snapshot metadata with parents and message.
    Commit,
    /// Annotated tag pointing at another object.
    Tag,
}

impl ObjectKind {
    /// Canonical lowercase type name.
    pub fn as_str(self) -> &'static str {
        match self {
            ObjectKind::Blob => "blob",
            ObjectKind::Tree => "tree",
            ObjectKind::Commit => "commit",
            ObjectKind::Tag => "tag",
        }
    }

    /// Parses a canonical type name.
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "blob" => Ok(ObjectKind::Blob),
            "tree" => Ok(ObjectKind::Tree),
            "commit" => Ok(ObjectKind::Commit),
            "tag" => Ok(ObjectKind::Tag),
            other => Err(Error::BadKind(other.to_string())),
        }
    }

    /// Parses a canonical type name from raw header bytes.
    pub fn from_name_bytes(name: &[u8]) -> Result<Self> {
        let s = std::str::from_utf8(name).map_err(|_| Error::BadKind(String::from_utf8_lossy(name).into_owned()))?;
        ObjectKind::from_name(s)
    }

    /// True for the two kinds that can appear as a commit's parent or a tag's target chain.
    pub fn is_commit_like(self) -> bool {
        matches!(self, ObjectKind::Commit | ObjectKind::Tag)
    }
}

impl std::fmt::Display for ObjectKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        for k in [ObjectKind::Blob, ObjectKind::Tree, ObjectKind::Commit, ObjectKind::Tag] {
            assert_eq!(ObjectKind::from_name(k.as_str()).expect("parse"), k);
        }
        assert!(ObjectKind::from_name("nope").is_err());
        assert!(ObjectKind::Commit.is_commit_like());
        assert!(!ObjectKind::Blob.is_commit_like());
    }
}
