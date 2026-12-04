//! Annotated tag objects.

use crate::error::{Error, Result};
use crate::ident::Signature;
use crate::kind::ObjectKind;
use crate::oid::ObjectId;

/// A parsed annotated tag object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tag {
    object: ObjectId,
    target_kind: ObjectKind,
    name: String,
    tagger: Option<Signature>,
    message: String,
}

impl Tag {
    /// Builds a tag from its parts.
    pub fn new(
        object: ObjectId,
        target_kind: ObjectKind,
        name: impl Into<String>,
        tagger: Option<Signature>,
        message: impl Into<String>,
    ) -> Self {
        Tag {
            object,
            target_kind,
            name: name.into(),
            tagger,
            message: message.into(),
        }
    }

    /// Tagged object id.
    pub fn object(&self) -> &ObjectId {
        &self.object
    }

    /// Kind of the tagged object.
    pub fn target_kind(&self) -> ObjectKind {
        self.target_kind
    }

    /// Tag name (`refs/tags/<name>`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Tagger identity, when present (very old tags omit it).
    pub fn tagger(&self) -> Option<&Signature> {
        self.tagger.as_ref()
    }

    /// Tag message.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Parses a tag payload (the bytes after the object header).
    pub fn parse(_payload: &[u8]) -> Result<Self> {
        Err(Error::Unimplemented("Tag::parse"))
    }

    /// Serializes to the canonical tag payload.
    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"object ");
        out.extend_from_slice(self.object.to_hex().as_bytes());
        out.push(b'\n');
        out.extend_from_slice(b"type ");
        out.extend_from_slice(self.target_kind.as_str().as_bytes());
        out.push(b'\n');
        out.extend_from_slice(b"tag ");
        out.extend_from_slice(self.name.as_bytes());
        out.push(b'\n');
        if let Some(t) = &self.tagger {
            out.extend_from_slice(b"tagger ");
            out.extend_from_slice(t.format().as_bytes());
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

    #[test]
    fn serialize_round_trip_shape() {
        let t = Tag::new(
            ObjectId::from_bytes([7u8; 20]),
            ObjectKind::Commit,
            "v1.0",
            Some(Signature::new("T Agger", "tag@example.com", Timestamp::new(0, 0))),
            "msg\n",
        );
        let text = String::from_utf8(t.serialize()).expect("utf8");
        assert!(text.starts_with("object 0707070707070707070707070707070707070707\ntype commit\ntag v1.0\ntagger "));
        assert!(text.ends_with("\n\nmsg\n"));
        assert_eq!(t.target_kind(), ObjectKind::Commit);
        assert_eq!(t.name(), "v1.0");
    }
}
