//! Commit objects.

use crate::error::{Error, Result};
use crate::ident::Signature;
use crate::oid::ObjectId;

/// A parsed commit object. Extra headers (e.g. `gpgsig`, `encoding`, `mergetag`) are preserved
/// verbatim in order so that round-tripping never loses information.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Commit {
    tree: ObjectId,
    parents: Vec<ObjectId>,
    author: Signature,
    committer: Signature,
    extra_headers: Vec<(String, String)>,
    message: String,
}

impl Commit {
    /// Builds a commit from its parts; extra headers keep their given order.
    pub fn new(
        tree: ObjectId,
        parents: Vec<ObjectId>,
        author: Signature,
        committer: Signature,
        extra_headers: Vec<(String, String)>,
        message: impl Into<String>,
    ) -> Self {
        Commit {
            tree,
            parents,
            author,
            committer,
            extra_headers,
            message: message.into(),
        }
    }

    /// Root tree of the snapshot.
    pub fn tree(&self) -> &ObjectId {
        &self.tree
    }

    /// Parent commits in declaration order (empty for a root commit).
    pub fn parents(&self) -> &[ObjectId] {
        &self.parents
    }

    /// Author identity.
    pub fn author(&self) -> &Signature {
        &self.author
    }

    /// Committer identity.
    pub fn committer(&self) -> &Signature {
        &self.committer
    }

    /// Message body (everything after the header block, including the trailing newline).
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Message with trailing whitespace/newlines trimmed, as `log --format=%s` shows it.
    pub fn subject(&self) -> String {
        self.message.lines().next().unwrap_or("").to_string()
    }

    /// All non-canonical headers in original order.
    pub fn extra_headers(&self) -> &[(String, String)] {
        &self.extra_headers
    }

    /// First value of a non-canonical header, if present.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.extra_headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// Parses a commit payload (the bytes after the object header).
    pub fn parse(_payload: &[u8]) -> Result<Self> {
        Err(Error::Unimplemented("Commit::parse"))
    }

    /// Serializes to the canonical commit payload.
    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"tree ");
        out.extend_from_slice(self.tree.to_hex().as_bytes());
        out.push(b'\n');
        for p in &self.parents {
            out.extend_from_slice(b"parent ");
            out.extend_from_slice(p.to_hex().as_bytes());
            out.push(b'\n');
        }
        out.extend_from_slice(b"author ");
        out.extend_from_slice(self.author.format().as_bytes());
        out.push(b'\n');
        out.extend_from_slice(b"committer ");
        out.extend_from_slice(self.committer.format().as_bytes());
        out.push(b'\n');
        for (k, v) in &self.extra_headers {
            out.extend_from_slice(k.as_bytes());
            if !v.is_empty() {
                out.push(b' ');
                // Continuation lines of multi-line headers are indented with one space.
                out.extend_from_slice(v.replace('\n', "\n ").as_bytes());
            }
            out.push(b'\n');
        }
        out.push(b'\n');
        out.extend_from_slice(self.message.as_bytes());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ident::Timestamp;

    fn sig() -> Signature {
        Signature::new("A U Thor", "author@example.com", Timestamp::new(1_112_911_993, -420))
    }

    #[test]
    fn serialize_has_canonical_header_order() {
        let tree = ObjectId::from_bytes([1u8; 20]);
        let parent = ObjectId::from_bytes([2u8; 20]);
        let c = Commit::new(tree, vec![parent], sig(), sig(), vec![], "subject\n");
        let text = String::from_utf8(c.serialize()).expect("utf8");
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines[0].starts_with("tree "));
        assert!(lines[1].starts_with("parent "));
        assert!(lines[2].starts_with("author A U Thor <author@example.com> 1112911993 -0700"));
        assert!(lines[3].starts_with("committer "));
        assert_eq!(lines[4], "");
        assert_eq!(lines[5], "subject");
        assert_eq!(c.subject(), "subject");
        assert_eq!(c.parents().len(), 1);
    }
}
