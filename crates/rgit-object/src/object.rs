//! Object header framing, canonical serialization and hashing.

use crate::commit::Commit;
use crate::error::{Error, Result};
use crate::kind::ObjectKind;
use crate::oid::ObjectId;
use crate::tag::Tag;
use crate::tree::Tree;

/// The `"<kind> <size>\0"` prefix of a loose object / canonical object byte string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectHeader {
    kind: ObjectKind,
    size: u64,
    header_len: usize,
}

impl ObjectHeader {
    /// Object kind.
    pub fn kind(&self) -> ObjectKind {
        self.kind
    }

    /// Declared payload size in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Number of bytes consumed by the header itself (including the NUL terminator).
    pub fn header_len(&self) -> usize {
        self.header_len
    }
}

/// Parses the leading `"<kind> <size>\0"` header of a canonical object byte string.
pub fn parse_header(data: &[u8]) -> Result<ObjectHeader> {
    let space = data
        .iter()
        .position(|b| *b == b' ')
        .ok_or_else(|| Error::Corrupt("object header has no space".into()))?;
    let kind = ObjectKind::from_name_bytes(&data[..space])?;
    let nul_rel = data[space + 1..]
        .iter()
        .position(|b| *b == 0)
        .ok_or_else(|| Error::Corrupt("object header is not NUL terminated".into()))?;
    let nul = space + 1 + nul_rel;
    let size_text = std::str::from_utf8(&data[space + 1..nul])
        .map_err(|_| Error::Corrupt("object size is not ASCII".into()))?;
    if size_text.is_empty() || !size_text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Error::BadNumber(size_text.to_string()));
    }
    let size = size_text
        .parse::<u64>()
        .map_err(|_| Error::BadNumber(size_text.to_string()))?;
    Ok(ObjectHeader {
        kind,
        size,
        header_len: nul + 1,
    })
}

/// Builds the canonical object byte string: `"<kind> <size>\0" + payload`.
pub fn serialize_object(kind: ObjectKind, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 32);
    out.extend_from_slice(kind.as_str().as_bytes());
    out.push(b' ');
    out.extend_from_slice(payload.len().to_string().as_bytes());
    out.push(0);
    out.extend_from_slice(payload);
    out
}

/// Object id of `(kind, payload)`: SHA-1 over the canonical object byte string.
pub fn hash_object(kind: ObjectKind, payload: &[u8]) -> ObjectId {
    let buf = serialize_object(kind, payload);
    ObjectId::from_bytes(rgit_hash_zlib::sha1(&buf))
}

/// A fully parsed object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Object {
    /// Blob payload.
    Blob(Vec<u8>),
    /// Parsed tree.
    Tree(Tree),
    /// Parsed commit.
    Commit(Commit),
    /// Parsed annotated tag.
    Tag(Tag),
}

impl Object {
    /// Kind of this object.
    pub fn kind(&self) -> ObjectKind {
        match self {
            Object::Blob(_) => ObjectKind::Blob,
            Object::Tree(_) => ObjectKind::Tree,
            Object::Commit(_) => ObjectKind::Commit,
            Object::Tag(_) => ObjectKind::Tag,
        }
    }

    /// Canonical payload bytes (without the object header).
    pub fn payload(&self) -> Vec<u8> {
        match self {
            Object::Blob(data) => data.clone(),
            Object::Tree(t) => t.serialize(),
            Object::Commit(c) => c.serialize(),
            Object::Tag(t) => t.serialize(),
        }
    }

    /// Canonical object byte string (header + payload).
    pub fn serialize(&self) -> Vec<u8> {
        serialize_object(self.kind(), &self.payload())
    }

    /// Parses a canonical object byte string (header + payload).
    pub fn parse(_data: &[u8]) -> Result<Self> {
        Err(Error::Unimplemented("Object::parse"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_round_trip() {
        let raw = serialize_object(ObjectKind::Blob, b"hello");
        assert_eq!(raw, b"blob 5\0hello".to_vec());
        let h = parse_header(&raw).expect("header");
        assert_eq!(h.kind(), ObjectKind::Blob);
        assert_eq!(h.size(), 5);
        assert_eq!(h.header_len(), 7);
        assert_eq!(&raw[h.header_len()..], b"hello");
    }

    #[test]
    fn header_rejects_garbage() {
        assert!(parse_header(b"blob").is_err());
        assert!(parse_header(b"blob 5").is_err());
        assert!(parse_header(b"nope 5\0").is_err());
        assert!(parse_header(b"blob x\0").is_err());
        assert!(parse_header(b"blob \0").is_err());
    }

    #[test]
    fn empty_blob_header() {
        let raw = serialize_object(ObjectKind::Blob, b"");
        assert_eq!(raw, b"blob 0\0".to_vec());
        assert_eq!(parse_header(&raw).expect("header").size(), 0);
    }
}
