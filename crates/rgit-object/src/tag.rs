//! Annotated tag objects.

use crate::commit::write_extra_header;
use crate::error::{Error, Result};
use crate::ident::Signature;
use crate::kind::ObjectKind;
use crate::oid::ObjectId;

/// A parsed annotated tag object. Extra headers (if any) are preserved verbatim in order.
#[derive(Clone, Debug)]
pub struct Tag {
    object: ObjectId,
    target_kind: ObjectKind,
    name: String,
    raw_name: Option<Vec<u8>>,
    tagger: Option<Signature>,
    extra_headers: Vec<(String, String)>,
    message: String,
    raw_extra_headers: Option<Vec<(Vec<u8>, Vec<u8>, bool)>>,
    raw_message: Option<Vec<u8>>,
    no_message_separator: bool,
}

impl PartialEq for Tag {
    fn eq(&self, other: &Self) -> bool {
        self.object == other.object
            && self.target_kind == other.target_kind
            && self.name_bytes() == other.name_bytes()
            && self.tagger == other.tagger
            && self.extra_headers == other.extra_headers
            && self.message_bytes() == other.message_bytes()
    }
}

impl Eq for Tag {}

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
            raw_name: None,
            tagger,
            extra_headers: Vec::new(),
            message: message.into(),
            raw_extra_headers: None,
            raw_message: None,
            no_message_separator: false,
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

    /// Raw tag name bytes (preserving non-UTF-8 bytes verbatim if present in the source tag).
    pub fn name_bytes(&self) -> &[u8] {
        match &self.raw_name {
            Some(raw) => raw.as_slice(),
            None => self.name.as_bytes(),
        }
    }

    /// Tagger identity, when present (very old tags omit it).
    pub fn tagger(&self) -> Option<&Signature> {
        self.tagger.as_ref()
    }

    /// Non-canonical headers in original order.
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

    /// Tag message.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Raw message bytes (preserving non-UTF-8 bytes verbatim if present in the source tag).
    pub fn message_bytes(&self) -> &[u8] {
        match &self.raw_message {
            Some(raw) => raw.as_slice(),
            None => self.message.as_bytes(),
        }
    }

    /// Parses a tag payload (the bytes after the object header).
    ///
    /// Required headers: `object`, `type`, `tag`. `tagger` is optional (early Git tags omitted
    /// it). Unknown/extra headers and continuation lines are preserved verbatim in order.
    pub fn parse(payload: &[u8]) -> Result<Self> {
        let mut object: Option<ObjectId> = None;
        let mut target_kind: Option<ObjectKind> = None;
        let mut name: Option<String> = None;
        let mut raw_name: Option<Vec<u8>> = None;
        let mut tagger: Option<Signature> = None;
        let mut extra_headers: Vec<(String, String)> = Vec::new();
        let mut raw_extra_headers: Vec<(Vec<u8>, Vec<u8>, bool)> = Vec::new();
        let mut preserve_raw_extra = false;

        let mut cursor = 0usize;
        let mut found_separator = false;

        while cursor < payload.len() {
            if payload[cursor] == b'\n' {
                cursor += 1;
                found_separator = true;
                break;
            }

            let nl_rel = payload[cursor..]
                .iter()
                .position(|&b| b == b'\n')
                .ok_or_else(|| Error::Corrupt("tag header line missing newline".into()))?;
            let line = &payload[cursor..cursor + nl_rel];
            cursor += nl_rel + 1;

            if line.first() == Some(&b' ') {
                return Err(Error::Corrupt(
                    "unexpected continuation line without preceding tag header".into(),
                ));
            }

            let (key_bytes, val_first, has_space) = match line.iter().position(|&b| b == b' ') {
                Some(sp) => (&line[..sp], &line[sp + 1..], true),
                None => (line, &[][..], false),
            };
            if key_bytes.is_empty() {
                return Err(Error::Corrupt("empty tag header key".into()));
            }

            let mut val_bytes = val_first.to_vec();
            while cursor < payload.len() && payload[cursor] == b' ' {
                let cont_nl = payload[cursor..]
                    .iter()
                    .position(|&b| b == b'\n')
                    .ok_or_else(|| {
                        Error::Corrupt("tag header continuation line missing newline".into())
                    })?;
                val_bytes.push(b'\n');
                val_bytes.extend_from_slice(&payload[cursor + 1..cursor + cont_nl]);
                cursor += cont_nl + 1;
            }

            match key_bytes {
                b"object" => {
                    if object.is_some() {
                        return Err(Error::Corrupt("duplicate 'object' header in tag".into()));
                    }
                    let hex = std::str::from_utf8(&val_bytes)
                        .map_err(|_| Error::Corrupt("non-ASCII object id in tag".into()))?;
                    object = Some(ObjectId::from_hex(hex)?);
                }
                b"type" => {
                    if target_kind.is_some() {
                        return Err(Error::Corrupt("duplicate 'type' header in tag".into()));
                    }
                    target_kind = Some(ObjectKind::from_name_bytes(&val_bytes)?);
                }
                b"tag" => {
                    if name.is_some() {
                        return Err(Error::Corrupt("duplicate 'tag' header in tag".into()));
                    }
                    if val_bytes.is_empty() {
                        return Err(Error::Corrupt("empty 'tag' name in tag object".into()));
                    }
                    match std::str::from_utf8(&val_bytes) {
                        Ok(s) => name = Some(s.to_string()),
                        Err(_) => {
                            name = Some(String::from_utf8_lossy(&val_bytes).into_owned());
                            raw_name = Some(val_bytes);
                        }
                    }
                }
                b"tagger" => {
                    if tagger.is_some() {
                        return Err(Error::Corrupt("duplicate 'tagger' header in tag".into()));
                    }
                    tagger = Some(Signature::parse_bytes(&val_bytes)?);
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

        let object = object.ok_or(Error::MissingField("object"))?;
        let target_kind = target_kind.ok_or(Error::MissingField("type"))?;
        let name = name.ok_or(Error::MissingField("tag"))?;

        let msg_slice = &payload[cursor..];
        let (message, raw_message) = match std::str::from_utf8(msg_slice) {
            Ok(s) => (s.to_string(), None),
            Err(_) => (
                String::from_utf8_lossy(msg_slice).into_owned(),
                Some(msg_slice.to_vec()),
            ),
        };

        Ok(Tag {
            object,
            target_kind,
            name,
            raw_name,
            tagger,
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
        out.extend_from_slice(self.name_bytes());
        out.push(b'\n');
        if let Some(t) = &self.tagger {
            out.extend_from_slice(b"tagger ");
            out.extend_from_slice(&t.to_bytes());
            out.push(b'\n');
        }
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

    #[test]
    fn parse_and_round_trip_with_tagger_and_extra_headers() {
        let payload = concat!(
            "object 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n",
            "type tree\n",
            "tag v0.1\n",
            "tagger T Agger <tagger@example.com> 1112911993 -0700\n",
            "\n",
            "release v0.1\n",
        );
        let tag = Tag::parse(payload.as_bytes()).expect("parse tag");
        assert_eq!(
            tag.object().to_hex(),
            "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
        );
        assert_eq!(tag.target_kind(), ObjectKind::Tree);
        assert_eq!(tag.name(), "v0.1");
        assert_eq!(tag.tagger().unwrap().name(), "T Agger");
        assert_eq!(tag.message(), "release v0.1\n");
        assert_eq!(tag.serialize(), payload.as_bytes());
        assert_eq!(
            crate::hash_object(ObjectKind::Tag, &tag.serialize()).to_hex(),
            "dc7d50490b20a27f836dcfcce0e9305402bfd843"
        );

        // Tag with unknown multi-line header preserved verbatim in order
        let with_extra = concat!(
            "object 66fe8b3f2df5c2a6e67944af865f3a0893093d69\n",
            "type commit\n",
            "tag v2.0\n",
            "tagger T <t@e> 100 +0000\n",
            "x-note line1\n",
            " line2\n",
            "x-other val\n",
            "\n",
            "body\n",
            "-----BEGIN PGP SIGNATURE-----\n",
            "sigdata\n",
            "-----END PGP SIGNATURE-----\n",
        );
        let parsed = Tag::parse(with_extra.as_bytes()).expect("parse extra tag");
        assert_eq!(parsed.extra_headers().len(), 2);
        assert_eq!(parsed.header("x-note"), Some("line1\nline2"));
        assert_eq!(parsed.header("x-other"), Some("val"));
        assert_eq!(parsed.serialize(), with_extra.as_bytes());
    }

    #[test]
    fn parse_tag_without_tagger() {
        let payload = concat!(
            "object 66fe8b3f2df5c2a6e67944af865f3a0893093d69\n",
            "type commit\n",
            "tag v0.0-ancient\n",
            "\n",
            "ancient tag without tagger\n",
        );
        let tag = Tag::parse(payload.as_bytes()).expect("tag without tagger");
        assert!(tag.tagger().is_none());
        assert_eq!(tag.name(), "v0.0-ancient");
        assert_eq!(tag.message(), "ancient tag without tagger\n");
        assert_eq!(tag.serialize(), payload.as_bytes());
        assert_eq!(
            crate::hash_object(ObjectKind::Tag, &tag.serialize()).to_hex(),
            "7d43d44183988dab3ffe83e4199a1f87c435880a"
        );
    }

    #[test]
    fn parse_tag_with_non_utf8_name_preserves_bytes() {
        let mut payload = Vec::new();
        payload.extend_from_slice(b"object 66fe8b3f2df5c2a6e67944af865f3a0893093d69\n");
        payload.extend_from_slice(b"type commit\n");
        payload.extend_from_slice(b"tag v1.0-caf\xe9\n");
        payload.extend_from_slice(b"tagger T <t@e> 100 +0000\n");
        payload.extend_from_slice(b"\n");
        payload.extend_from_slice(b"release caf\xe9\n");

        let tag = Tag::parse(&payload).expect("parse non-utf8 tag");
        assert_eq!(tag.name_bytes(), b"v1.0-caf\xe9");
        assert_eq!(tag.message_bytes(), b"release caf\xe9\n");
        assert_eq!(tag.serialize(), payload);
    }

    #[test]
    fn parse_rejects_malformed_tags() {
        // Missing object
        assert!(matches!(
            Tag::parse(b"type commit\ntag v1\n\nhi\n"),
            Err(Error::MissingField("object"))
        ));
        // Missing type
        assert!(matches!(
            Tag::parse(b"object 66fe8b3f2df5c2a6e67944af865f3a0893093d69\ntag v1\n\nhi\n"),
            Err(Error::MissingField("type"))
        ));
        // Missing tag name
        assert!(matches!(
            Tag::parse(b"object 66fe8b3f2df5c2a6e67944af865f3a0893093d69\ntype commit\n\nhi\n"),
            Err(Error::MissingField("tag"))
        ));
        // Unknown target type
        assert!(matches!(
            Tag::parse(b"object 66fe8b3f2df5c2a6e67944af865f3a0893093d69\ntype bogus\ntag v1\n\n"),
            Err(Error::BadKind(_))
        ));
        // Bad object id
        assert!(matches!(
            Tag::parse(b"object xyz\ntype commit\ntag v1\n\n"),
            Err(Error::BadHex(_))
        ));
        // Empty tag name
        assert!(matches!(
            Tag::parse(b"object 66fe8b3f2df5c2a6e67944af865f3a0893093d69\ntype commit\ntag \n\n"),
            Err(Error::Corrupt(_))
        ));
        // Truncated header line
        assert!(Tag::parse(b"object 66fe8b3f2df5c2a6e67944af865f3a0893093d69").is_err());
    }
}
