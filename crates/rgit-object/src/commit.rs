//! Commit objects.

use crate::error::{Error, Result};
use crate::ident::Signature;
use crate::oid::ObjectId;

/// A parsed commit object. Extra headers (e.g. `gpgsig`, `encoding`, `mergetag`) are preserved
/// verbatim in order so that round-tripping never loses information.
#[derive(Clone, Debug)]
pub struct Commit {
    tree: ObjectId,
    parents: Vec<ObjectId>,
    author: Signature,
    committer: Signature,
    extra_headers: Vec<(String, String)>,
    message: String,
    /// Optional raw bytes for extra headers (key, value, has_space_after_key) when exact
    /// serialization preservation is needed (non-UTF-8 or trailing space on empty header).
    raw_extra_headers: Option<Vec<(Vec<u8>, Vec<u8>, bool)>>,
    raw_message: Option<Vec<u8>>,
    /// True if the original commit had no blank-line separator before an empty message.
    no_message_separator: bool,
}

impl PartialEq for Commit {
    fn eq(&self, other: &Self) -> bool {
        self.tree == other.tree
            && self.parents == other.parents
            && self.author == other.author
            && self.committer == other.committer
            && self.extra_headers == other.extra_headers
            && self.message == other.message
    }
}

impl Eq for Commit {}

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
            raw_extra_headers: None,
            raw_message: None,
            no_message_separator: false,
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

    /// Raw message bytes (preserving non-UTF-8 bytes verbatim if present in the source commit).
    pub fn message_bytes(&self) -> &[u8] {
        match &self.raw_message {
            Some(raw) => raw.as_slice(),
            None => self.message.as_bytes(),
        }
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

    /// Declared `encoding` header, if present.
    pub fn encoding(&self) -> Option<&str> {
        self.header("encoding")
    }

    /// Parses a commit payload (the bytes after the object header).
    ///
    /// Required headers: `tree`, `author`, `committer` (plus zero or more `parent` headers).
    /// Extra headers (`encoding`, `gpgsig`, `mergetag`, custom headers) and their space-indented
    /// continuation lines are preserved verbatim in order.
    pub fn parse(payload: &[u8]) -> Result<Self> {
        let mut tree: Option<ObjectId> = None;
        let mut parents: Vec<ObjectId> = Vec::new();
        let mut author: Option<Signature> = None;
        let mut committer: Option<Signature> = None;
        let mut extra_headers: Vec<(String, String)> = Vec::new();
        let mut raw_extra_headers: Vec<(Vec<u8>, Vec<u8>, bool)> = Vec::new();
        let mut preserve_raw_extra = false;

        let mut cursor = 0usize;
        let mut found_separator = false;

        while cursor < payload.len() {
            // Blank line terminates the header section; message starts immediately after `\n`.
            if payload[cursor] == b'\n' {
                cursor += 1;
                found_separator = true;
                break;
            }

            // Read one header line up to `\n`.
            let nl_rel = payload[cursor..]
                .iter()
                .position(|&b| b == b'\n')
                .ok_or_else(|| Error::Corrupt("commit header line missing newline".into()))?;
            let line = &payload[cursor..cursor + nl_rel];
            cursor += nl_rel + 1;

            if line.first() == Some(&b' ') {
                return Err(Error::Corrupt(
                    "unexpected continuation line without preceding commit header".into(),
                ));
            }

            let (key_bytes, val_first, has_space) = match line.iter().position(|&b| b == b' ') {
                Some(sp) => (&line[..sp], &line[sp + 1..], true),
                None => (line, &[][..], false),
            };
            if key_bytes.is_empty() {
                return Err(Error::Corrupt("empty commit header key".into()));
            }

            // Collect any space-indented continuation lines belonging to this header.
            let mut val_bytes = val_first.to_vec();
            while cursor < payload.len() && payload[cursor] == b' ' {
                let cont_nl = payload[cursor..]
                    .iter()
                    .position(|&b| b == b'\n')
                    .ok_or_else(|| {
                        Error::Corrupt("commit header continuation line missing newline".into())
                    })?;
                val_bytes.push(b'\n');
                // Strip the single leading indentation space.
                val_bytes.extend_from_slice(&payload[cursor + 1..cursor + cont_nl]);
                cursor += cont_nl + 1;
            }

            match key_bytes {
                b"tree" => {
                    if tree.is_some() {
                        return Err(Error::Corrupt("duplicate 'tree' header in commit".into()));
                    }
                    let hex = std::str::from_utf8(&val_bytes)
                        .map_err(|_| Error::Corrupt("non-ASCII tree id in commit".into()))?;
                    tree = Some(ObjectId::from_hex(hex)?);
                }
                b"parent" => {
                    let hex = std::str::from_utf8(&val_bytes)
                        .map_err(|_| Error::Corrupt("non-ASCII parent id in commit".into()))?;
                    parents.push(ObjectId::from_hex(hex)?);
                }
                b"author" => {
                    if author.is_some() {
                        return Err(Error::Corrupt("duplicate 'author' header in commit".into()));
                    }
                    author = Some(Signature::parse_bytes(&val_bytes)?);
                }
                b"committer" => {
                    if committer.is_some() {
                        return Err(Error::Corrupt(
                            "duplicate 'committer' header in commit".into(),
                        ));
                    }
                    committer = Some(Signature::parse_bytes(&val_bytes)?);
                }
                _ => {
                    let key_str = match std::str::from_utf8(key_bytes) {
                        Ok(s) => s.to_string(),
                        Err(_) => {
                            preserve_raw_extra = true;
                            String::from_utf8_lossy(key_bytes).into_owned()
                        }
                    };
                    let val_str = match std::str::from_utf8(&val_bytes) {
                        Ok(s) => s.to_string(),
                        Err(_) => {
                            preserve_raw_extra = true;
                            String::from_utf8_lossy(&val_bytes).into_owned()
                        }
                    };
                    if val_bytes.is_empty() && has_space {
                        preserve_raw_extra = true;
                    }
                    if !val_bytes.is_empty() && !has_space {
                        preserve_raw_extra = true;
                    }
                    extra_headers.push((key_str, val_str));
                    raw_extra_headers.push((key_bytes.to_vec(), val_bytes, has_space));
                }
            }
        }

        let tree = tree.ok_or(Error::MissingField("tree"))?;
        let author = author.ok_or(Error::MissingField("author"))?;
        let committer = committer.ok_or(Error::MissingField("committer"))?;

        let msg_slice = &payload[cursor..];
        let (message, raw_message) = match std::str::from_utf8(msg_slice) {
            Ok(s) => (s.to_string(), None),
            Err(_) => (
                String::from_utf8_lossy(msg_slice).into_owned(),
                Some(msg_slice.to_vec()),
            ),
        };

        Ok(Commit {
            tree,
            parents,
            author,
            committer,
            extra_headers,
            message,
            raw_extra_headers: if preserve_raw_extra {
                Some(raw_extra_headers)
            } else {
                None
            },
            raw_message,
            no_message_separator: !found_separator,
        })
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
        out.extend_from_slice(&self.author.to_bytes());
        out.push(b'\n');
        out.extend_from_slice(b"committer ");
        out.extend_from_slice(&self.committer.to_bytes());
        out.push(b'\n');
        if let Some(raw_headers) = &self.raw_extra_headers {
            for (k, v, has_space) in raw_headers {
                write_extra_header(&mut out, k, v, *has_space);
            }
        } else {
            for (k, v) in &self.extra_headers {
                write_extra_header(&mut out, k.as_bytes(), v.as_bytes(), !v.is_empty());
            }
        }
        if !self.no_message_separator || !self.message_bytes().is_empty() {
            out.push(b'\n');
            out.extend_from_slice(self.message_bytes());
        }
        out
    }
}

pub(crate) fn write_extra_header(out: &mut Vec<u8>, key: &[u8], value: &[u8], has_space: bool) {
    out.extend_from_slice(key);
    if has_space {
        out.push(b' ');
    }
    if !value.is_empty() {
        for &b in value {
            out.push(b);
            if b == b'\n' {
                out.push(b' ');
            }
        }
    }
    out.push(b'\n');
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

    #[test]
    fn parse_and_round_trip_with_multiline_and_unknown_headers() {
        let payload = concat!(
            "tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n",
            "parent 66fe8b3f2df5c2a6e67944af865f3a0893093d69\n",
            "parent 0123456789abcdef0123456789abcdef01234567\n",
            "author A U Thor <author@example.com> 1112911993 -0700\n",
            "committer C O Mitter <committer@example.com> 1112912000 +0530\n",
            "encoding ISO-8859-1\n",
            "mergetag object 0123456789abcdef0123456789abcdef01234567\n",
            " type commit\n",
            " tag v1.0\n",
            " tagger T <t@e> 1112911993 +0000\n",
            " \n",
            " signed tag body\n",
            "gpgsig -----BEGIN PGP SIGNATURE-----\n",
            " \n",
            " iQEzBAABCAAdFiEEtest\n",
            " -----END PGP SIGNATURE-----\n",
            "x-custom custom value\n",
            "\n",
            "Merge branch feature\n",
            "\n",
            "Detailed body.\n",
        );

        let c = Commit::parse(payload.as_bytes()).expect("parse commit");
        assert_eq!(
            c.tree().to_hex(),
            "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
        );
        assert_eq!(c.parents().len(), 2);
        assert_eq!(
            c.parents()[0].to_hex(),
            "66fe8b3f2df5c2a6e67944af865f3a0893093d69"
        );
        assert_eq!(
            c.parents()[1].to_hex(),
            "0123456789abcdef0123456789abcdef01234567"
        );
        assert_eq!(c.author().name(), "A U Thor");
        assert_eq!(c.committer().when().tz_minutes(), 330);
        assert_eq!(c.encoding(), Some("ISO-8859-1"));
        assert_eq!(c.extra_headers().len(), 4);
        assert_eq!(c.extra_headers()[0].0, "encoding");
        assert_eq!(c.extra_headers()[1].0, "mergetag");
        assert!(c.extra_headers()[1].1.contains("\ntag v1.0\n"));
        assert_eq!(c.extra_headers()[2].0, "gpgsig");
        assert!(c.extra_headers()[2]
            .1
            .starts_with("-----BEGIN PGP SIGNATURE-----\n\n"));
        assert_eq!(c.extra_headers()[3], ("x-custom".into(), "custom value".into()));
        assert_eq!(c.subject(), "Merge branch feature");
        assert_eq!(c.message(), "Merge branch feature\n\nDetailed body.\n");

        // Exact byte-for-byte round-trip and host git hash parity
        let serialized = c.serialize();
        assert_eq!(serialized, payload.as_bytes());
        let oid = crate::hash_object(crate::ObjectKind::Commit, &serialized);
        assert_eq!(oid.to_hex(), "86b450ab1a7d5621c1784bb8de6f58c38f65ae43");
    }

    #[test]
    fn parse_root_commit_and_non_utf8_message_round_trip() {
        let mut raw = Vec::new();
        raw.extend_from_slice(b"tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n");
        raw.extend_from_slice(b"author J\xf6rg <j@e> 1000 +0100\n");
        raw.extend_from_slice(b"committer J\xf6rg <j@e> 1000 +0100\n");
        raw.extend_from_slice(b"encoding ISO-8859-1\n");
        raw.extend_from_slice(b"\n");
        raw.extend_from_slice(b"caf\xe9\n");

        let c = Commit::parse(&raw).expect("parse latin1 commit");
        assert!(c.parents().is_empty());
        assert_eq!(c.message_bytes(), b"caf\xe9\n");
        assert_eq!(c.serialize(), raw);
    }

    #[test]
    fn parse_commit_without_message_or_separator() {
        let raw = concat!(
            "tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n",
            "author A <a@b> 0 +0000\n",
            "committer A <a@b> 0 +0000\n",
        );
        let c = Commit::parse(raw.as_bytes()).expect("no message separator");
        assert_eq!(c.message(), "");
        assert_eq!(c.serialize(), raw.as_bytes());
    }

    #[test]
    fn parse_rejects_malformed_commits() {
        // Missing tree
        let no_tree = b"author A <a@b> 0 +0000\ncommitter A <a@b> 0 +0000\n\nhi\n";
        assert!(matches!(Commit::parse(no_tree), Err(Error::MissingField("tree"))));

        // Missing author
        let no_author = b"tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904\ncommitter A <a@b> 0 +0000\n\nhi\n";
        assert!(matches!(Commit::parse(no_author), Err(Error::MissingField("author"))));

        // Missing committer
        let no_committer = b"tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904\nauthor A <a@b> 0 +0000\n\nhi\n";
        assert!(matches!(
            Commit::parse(no_committer),
            Err(Error::MissingField("committer"))
        ));

        // Bad tree hex
        let bad_tree = b"tree nothex\nauthor A <a@b> 0 +0000\ncommitter A <a@b> 0 +0000\n\nhi\n";
        assert!(matches!(Commit::parse(bad_tree), Err(Error::BadHex(_))));

        // Orphan continuation line
        let orphan = b" tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n";
        assert!(matches!(Commit::parse(orphan), Err(Error::Corrupt(_))));

        // Duplicate tree header
        let dup_tree = concat!(
            "tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n",
            "tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n",
            "author A <a@b> 0 +0000\n",
            "committer A <a@b> 0 +0000\n\n"
        );
        assert!(matches!(
            Commit::parse(dup_tree.as_bytes()),
            Err(Error::Corrupt(_))
        ));

        // Truncated header line (no newline)
        assert!(Commit::parse(b"tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904").is_err());
    }
}
