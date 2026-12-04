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
    if size_text.len() > 1 && size_text.starts_with('0') {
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
///
/// Streams header and payload directly into [`rgit_hash_zlib::Sha1`] without allocating a copy
/// of the payload.
pub fn hash_object(kind: ObjectKind, payload: &[u8]) -> ObjectId {
    let mut hasher = rgit_hash_zlib::Sha1::new();
    let header = format!("{} {}\0", kind.as_str(), payload.len());
    hasher.update(header.as_bytes());
    hasher.update(payload);
    ObjectId::from_bytes(hasher.finish())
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

    /// Parses a payload of known `kind` (without the leading `"<kind> <size>\0"` header).
    pub fn parse_payload(kind: ObjectKind, payload: &[u8]) -> Result<Self> {
        match kind {
            ObjectKind::Blob => Ok(Object::Blob(payload.to_vec())),
            ObjectKind::Tree => Ok(Object::Tree(Tree::parse(payload)?)),
            ObjectKind::Commit => Ok(Object::Commit(Commit::parse(payload)?)),
            ObjectKind::Tag => Ok(Object::Tag(Tag::parse(payload)?)),
        }
    }

    /// Parses a canonical object byte string (header + payload).
    ///
    /// Verifies that the actual payload length matches the size declared in the header.
    pub fn parse(data: &[u8]) -> Result<Self> {
        let header = parse_header(data)?;
        let payload = &data[header.header_len()..];
        if payload.len() as u64 != header.size() {
            return Err(Error::Corrupt(format!(
                "object payload length {} does not match header size {}",
                payload.len(),
                header.size()
            )));
        }
        Self::parse_payload(header.kind(), payload)
    }

    /// Computes the object id of this object.
    pub fn id(&self) -> ObjectId {
        hash_object(self.kind(), &self.payload())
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

    #[test]
    fn hash_object_matches_host_git_known_vectors() {
        assert_eq!(
            hash_object(ObjectKind::Blob, b"").to_hex(),
            "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
        );
        assert_eq!(
            hash_object(ObjectKind::Blob, b"hello\n").to_hex(),
            "ce013625030ba8dba906f756967f9e9ca394464a"
        );
        assert_eq!(
            hash_object(ObjectKind::Tree, b"").to_hex(),
            "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
        );
        let commit_payload = concat!(
            "tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n",
            "author A U Thor <author@example.com> 1112911993 -0700\n",
            "committer C O Mitter <committer@example.com> 1112911993 -0700\n",
            "\n",
            "initial\n",
        );
        assert_eq!(
            hash_object(ObjectKind::Commit, commit_payload.as_bytes()).to_hex(),
            "66fe8b3f2df5c2a6e67944af865f3a0893093d69"
        );
    }

    #[test]
    fn object_parse_and_serialize_round_trip_all_kinds() {
        // Blob
        let raw_blob = serialize_object(ObjectKind::Blob, b"hello\n");
        let blob = Object::parse(&raw_blob).expect("parse blob");
        assert_eq!(blob, Object::Blob(b"hello\n".to_vec()));
        assert_eq!(blob.serialize(), raw_blob);
        assert_eq!(blob.id().to_hex(), "ce013625030ba8dba906f756967f9e9ca394464a");

        // Empty tree
        let raw_tree = serialize_object(ObjectKind::Tree, b"");
        let tree = Object::parse(&raw_tree).expect("parse empty tree");
        assert_eq!(tree, Object::Tree(Tree::new()));
        assert_eq!(tree.serialize(), raw_tree);
        assert_eq!(tree.id().to_hex(), "4b825dc642cb6eb9a060e54bf8d69288fbee4904");

        // Commit
        let commit_payload = concat!(
            "tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n",
            "author A U Thor <author@example.com> 1112911993 -0700\n",
            "committer C O Mitter <committer@example.com> 1112911993 -0700\n",
            "\n",
            "initial\n",
        );
        let raw_commit = serialize_object(ObjectKind::Commit, commit_payload.as_bytes());
        let commit = Object::parse(&raw_commit).expect("parse commit");
        assert_eq!(commit.kind(), ObjectKind::Commit);
        assert_eq!(commit.serialize(), raw_commit);
        assert_eq!(
            commit.id().to_hex(),
            "66fe8b3f2df5c2a6e67944af865f3a0893093d69"
        );

        // Tag
        let tag_payload = concat!(
            "object 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n",
            "type tree\n",
            "tag v0.1\n",
            "tagger T Agger <tagger@example.com> 1112911993 -0700\n",
            "\n",
            "release v0.1\n",
        );
        let raw_tag = serialize_object(ObjectKind::Tag, tag_payload.as_bytes());
        let tag = Object::parse(&raw_tag).expect("parse tag");
        assert_eq!(tag.kind(), ObjectKind::Tag);
        assert_eq!(tag.serialize(), raw_tag);
        assert_eq!(
            tag.id().to_hex(),
            "dc7d50490b20a27f836dcfcce0e9305402bfd843"
        );
    }

    #[test]
    fn object_parse_rejects_size_mismatch_and_bad_headers() {
        // Declared size > actual payload
        assert!(matches!(
            Object::parse(b"blob 10\0hello"),
            Err(Error::Corrupt(_))
        ));
        // Declared size < actual payload
        assert!(matches!(
            Object::parse(b"blob 2\0hello"),
            Err(Error::Corrupt(_))
        ));
        // Leading zero in non-zero size
        assert!(matches!(
            parse_header(b"blob 05\0hello"),
            Err(Error::BadNumber(_))
        ));
        // Bad kind
        assert!(matches!(
            Object::parse(b"weird 0\0"),
            Err(Error::BadKind(_))
        ));
    }
}
