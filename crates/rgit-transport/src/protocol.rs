//! Protocol version and capability negotiation.

/// Wire protocol version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProtocolVersion {
    /// Protocol v0/v1 (`GIT_PROTOCOL` unset or `version=1`).
    V1,
    /// Protocol v2 (`version=2`).
    V2,
}

impl ProtocolVersion {
    /// Parses a `version=N` token or bare `N`.
    pub fn parse(token: &str) -> Option<ProtocolVersion> {
        let n = token.strip_prefix("version=").unwrap_or(token);
        match n {
            "0" | "1" => Some(ProtocolVersion::V1),
            "2" => Some(ProtocolVersion::V2),
            _ => None,
        }
    }

    /// Value for the `Git-Protocol` header / `GIT_PROTOCOL` env var.
    pub fn header_value(self) -> &'static str {
        match self {
            ProtocolVersion::V1 => "version=1",
            ProtocolVersion::V2 => "version=2",
        }
    }
}

/// A capability advertised by a peer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capability {
    /// Capability name (e.g. `multi_ack`, `side-band-64k`, `object-format`).
    pub name: String,
    /// Optional value (e.g. `sha1` for `object-format`).
    pub value: Option<String>,
}

impl Capability {
    /// Builds a capability with no value.
    pub fn new(name: impl Into<String>) -> Self {
        Capability {
            name: name.into(),
            value: None,
        }
    }

    /// Builds a capability with a value.
    pub fn with_value(name: impl Into<String>, value: impl Into<String>) -> Self {
        Capability {
            name: name.into(),
            value: Some(value.into()),
        }
    }

    /// Parses one whitespace-separated capability token.
    pub fn parse(token: &str) -> Capability {
        match token.split_once('=') {
            Some((n, v)) => Capability::with_value(n, v),
            None => Capability::new(token),
        }
    }

    /// Canonical token form.
    pub fn to_token(&self) -> String {
        match &self.value {
            Some(v) => format!("{}={}", self.name, v),
            None => self.name.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_parsing() {
        assert_eq!(ProtocolVersion::parse("version=2"), Some(ProtocolVersion::V2));
        assert_eq!(ProtocolVersion::parse("1"), Some(ProtocolVersion::V1));
        assert_eq!(ProtocolVersion::parse("3"), None);
        assert_eq!(ProtocolVersion::V2.header_value(), "version=2");
    }

    #[test]
    fn capability_tokens() {
        let c = Capability::parse("object-format=sha1");
        assert_eq!(c.name, "object-format");
        assert_eq!(c.value.as_deref(), Some("sha1"));
        assert_eq!(c.to_token(), "object-format=sha1");
        assert_eq!(Capability::parse("side-band-64k").to_token(), "side-band-64k");
    }
}
