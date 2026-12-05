//! Protocol version, capability negotiation, v1/v2 ref advertisement, v2 `ls-refs` codec,
//! and out-of-scope feature refusal helpers.

use crate::error::{Error, Result};
use crate::pktline::{strip_pkt_lf, PktLineWriter};
use rgit_object::ObjectId;
use std::io::Write;

/// Sentinel refname used in protocol v1 when advertising capabilities for an empty repository.
pub const EMPTY_REPO_CAPABILITIES_REF: &str = "capabilities^{}";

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

    /// Parses a `GIT_PROTOCOL` environment variable or `Git-Protocol` HTTP header
    /// (colon-separated `key=value` tokens, e.g. `"version=2"` or `"foo=1:version=2"`).
    pub fn parse_env(env_val: &str) -> Option<ProtocolVersion> {
        for token in env_val.split(':') {
            if let Some(rest) = token.strip_prefix("version=") {
                if let Some(v) = ProtocolVersion::parse(rest) {
                    return Some(v);
                }
            }
        }
        None
    }

    /// Value for the `Git-Protocol` header / `GIT_PROTOCOL` env var.
    pub fn header_value(self) -> &'static str {
        match self {
            ProtocolVersion::V1 => "version=1",
            ProtocolVersion::V2 => "version=2",
        }
    }
}

/// Detects the server protocol version from the first pkt-line of a greeting.
pub fn detect_greeting_version(first_line: &[u8]) -> ProtocolVersion {
    if strip_pkt_lf(first_line) == b"version 2" {
        ProtocolVersion::V2
    } else {
        ProtocolVersion::V1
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

    /// Parses one capability token (`name` or `name=value`).
    pub fn parse(token: &str) -> Capability {
        match token.split_once('=') {
            Some((n, v)) => Capability::with_value(n, v),
            None => Capability::new(token),
        }
    }

    /// Canonical token form (`name` or `name=value`).
    pub fn to_token(&self) -> String {
        match &self.value {
            Some(v) => format!("{}={}", self.name, v),
            None => self.name.clone(),
        }
    }
}

/// An ordered collection of protocol capabilities.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Capabilities {
    caps: Vec<Capability>,
}

impl Capabilities {
    /// Creates an empty capability list.
    pub fn new() -> Self {
        Capabilities { caps: Vec::new() }
    }

    /// Wraps an existing vector of capabilities.
    pub fn from_vec(caps: Vec<Capability>) -> Self {
        Capabilities { caps }
    }

    /// Parses a space-separated protocol v1 capability string.
    pub fn parse_v1_str(s: &str) -> Self {
        let caps = s
            .split_ascii_whitespace()
            .filter(|t| !t.is_empty())
            .map(Capability::parse)
            .collect();
        Capabilities { caps }
    }

    /// Parses protocol v2 capability lines (one `name` or `name=value` per line).
    pub fn parse_v2_lines(lines: &[Vec<u8>]) -> Result<Self> {
        let mut caps = Vec::with_capacity(lines.len());
        for raw in lines {
            let trimmed = strip_pkt_lf(raw);
            if trimmed.is_empty() {
                continue;
            }
            let text = std::str::from_utf8(trimmed)
                .map_err(|_| Error::Protocol("non-UTF-8 capability line".into()))?;
            caps.push(Capability::parse(text));
        }
        Ok(Capabilities { caps })
    }

    /// Appends a valueless capability.
    pub fn push(&mut self, name: impl Into<String>) {
        self.caps.push(Capability::new(name));
    }

    /// Appends a key=value capability.
    pub fn push_kv(&mut self, name: impl Into<String>, value: impl Into<String>) {
        self.caps.push(Capability::with_value(name, value));
    }

    /// True when a capability with `name` is present.
    pub fn has(&self, name: &str) -> bool {
        self.caps.iter().any(|c| c.name == name)
    }

    /// First value associated with `name`, if present.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.caps
            .iter()
            .find(|c| c.name == name)
            .and_then(|c| c.value.as_deref())
    }

    /// All values associated with `name` (e.g. multiple `symref=...` entries).
    pub fn get_all(&self, name: &str) -> Vec<&str> {
        self.caps
            .iter()
            .filter(|c| c.name == name)
            .filter_map(|c| c.value.as_deref())
            .collect()
    }

    /// Checks whether a v2 capability's space-separated value includes `feature`
    /// (for example `caps.has_subfeature("fetch", "wait-for-done")`).
    pub fn has_subfeature(&self, cap_name: &str, feature: &str) -> bool {
        self.get(cap_name)
            .map(|v| v.split_ascii_whitespace().any(|tok| tok == feature))
            .unwrap_or(false)
    }

    /// Extracts all `(symref_name, target_ref)` pairs from `symref=<name>:<target>` capabilities.
    pub fn symrefs(&self) -> Vec<(&str, &str)> {
        self.get_all("symref")
            .into_iter()
            .filter_map(|v| v.split_once(':'))
            .collect()
    }

    /// Returns the underlying slice of capabilities.
    pub fn as_slice(&self) -> &[Capability] {
        &self.caps
    }

    /// Iterates over all capabilities in order.
    pub fn iter(&self) -> impl Iterator<Item = &Capability> {
        self.caps.iter()
    }

    /// True when empty.
    pub fn is_empty(&self) -> bool {
        self.caps.is_empty()
    }

    /// Number of capabilities.
    pub fn len(&self) -> usize {
        self.caps.len()
    }

    /// Formats as a single space-separated v1 capability string.
    pub fn to_v1_string(&self) -> String {
        self.caps
            .iter()
            .map(Capability::to_token)
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Formats as protocol v2 lines (each ending with `\n`).
    pub fn to_v2_lines(&self) -> Vec<Vec<u8>> {
        self.caps
            .iter()
            .map(|c| format!("{}\n", c.to_token()).into_bytes())
            .collect()
    }
}

/// Checks whether a single capability or command-argument token requests an out-of-scope
/// shallow or partial-clone feature, returning `Err(Error::Unsupported(...))` if so.
pub fn check_unsupported_feature_token(token: &str) -> Result<()> {
    let key = token.split_once('=').map(|(k, _)| k).unwrap_or(token);
    let key = key.split_ascii_whitespace().next().unwrap_or(key);
    match key {
        "shallow" | "deepen" | "deepen-since" | "deepen-not" | "deepen-relative" | "unshallow" => {
            Err(Error::Unsupported(format!(
                "shallow clone feature '{}' is not supported",
                key
            )))
        }
        "filter" => Err(Error::Unsupported(
            "partial clone 'filter' feature is not supported".into(),
        )),
        _ => Ok(()),
    }
}

/// Checks whether a protocol request line (e.g. from v1 upload-pack or v2 fetch args)
/// requests an out-of-scope shallow or partial-clone operation.
pub fn check_unsupported_request_line(line: &str) -> Result<()> {
    let trimmed = line.trim_end_matches('\n');
    let first = trimmed.split_ascii_whitespace().next().unwrap_or("");
    check_unsupported_feature_token(first)
}

/// Checks a client's requested capability list and refuses out-of-scope shallow/filter
/// capabilities.
pub fn check_unsupported_capabilities(caps: &Capabilities) -> Result<()> {
    for cap in caps.iter() {
        check_unsupported_feature_token(&cap.name)?;
    }
    Ok(())
}

/// One reference exchanged in protocol v1 or v2 advertisements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdvertisedRef {
    /// Fully-qualified ref name (e.g. `HEAD`, `refs/heads/main`, `refs/tags/v1.0`).
    pub name: String,
    /// Object ID (`ObjectId::null()` when `unborn` is true).
    pub id: ObjectId,
    /// Peeled target object ID for annotated tags (`^{}` in v1 or `peeled:` in v2).
    pub peeled: Option<ObjectId>,
    /// Symbolic ref target (`symref=HEAD:...` in v1 or `symref-target:...` in v2).
    pub symref_target: Option<String>,
    /// True when the ref is unborn (protocol v2 `unborn HEAD symref-target:...`).
    pub unborn: bool,
}

impl AdvertisedRef {
    /// Creates a normal advertised ref.
    pub fn new(name: impl Into<String>, id: ObjectId) -> Self {
        AdvertisedRef {
            name: name.into(),
            id,
            peeled: None,
            symref_target: None,
            unborn: false,
        }
    }

    /// Creates an unborn symbolic ref (e.g. empty repository `HEAD -> refs/heads/main`).
    pub fn unborn_symref(name: impl Into<String>, target: impl Into<String>) -> Self {
        AdvertisedRef {
            name: name.into(),
            id: ObjectId::null(),
            peeled: None,
            symref_target: Some(target.into()),
            unborn: true,
        }
    }
}

/// Parsed protocol v1 ref advertisement.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct V1Advertisement {
    /// Advertised references (excluding the empty-repo `capabilities^{}` sentinel).
    pub refs: Vec<AdvertisedRef>,
    /// Server capabilities from the first line after `\0`.
    pub capabilities: Capabilities,
}

/// Parses protocol v1 ref advertisement pkt-line payloads (up to, not including, flush).
///
/// Handles:
/// - `<oid> <ref>\0<caps>\n` on the first line
/// - Empty-repository sentinel `0000...0000 capabilities^{}\0<caps>\n`
/// - Peeled tag lines `<peeled-oid> <ref>^{}\n`
/// - `symref=<name>:<target>` capabilities mapped onto matching `AdvertisedRef::symref_target`
pub fn parse_v1_advertisement(lines: &[Vec<u8>]) -> Result<V1Advertisement> {
    let mut refs: Vec<AdvertisedRef> = Vec::new();
    let mut capabilities = Capabilities::new();

    for (idx, raw) in lines.iter().enumerate() {
        let line = strip_pkt_lf(raw);
        if line.is_empty() {
            continue;
        }

        let (head_bytes, cap_bytes) = if idx == 0 {
            match line.iter().position(|&b| b == 0) {
                Some(nul) => (&line[..nul], Some(&line[nul + 1..])),
                None => (line, None),
            }
        } else {
            // Unexpected NUL on subsequent lines is a protocol violation.
            if line.contains(&0) {
                return Err(Error::Protocol(
                    "unexpected NUL byte in v1 ref advertisement line".into(),
                ));
            }
            (line, None)
        };

        if let Some(cb) = cap_bytes {
            let cap_str = std::str::from_utf8(cb)
                .map_err(|_| Error::Protocol("non-UTF-8 capabilities in v1 advertisement".into()))?;
            capabilities = Capabilities::parse_v1_str(cap_str);
        }

        let head_str = std::str::from_utf8(head_bytes)
            .map_err(|_| Error::Protocol("non-UTF-8 ref line in v1 advertisement".into()))?;
        let Some((oid_hex, refname)) = head_str.split_once(' ') else {
            return Err(Error::Protocol(format!(
                "malformed v1 ref advertisement line: {:?}",
                head_str
            )));
        };
        if refname.is_empty() {
            return Err(Error::Protocol(
                "empty refname in v1 ref advertisement".into(),
            ));
        }

        let oid = ObjectId::from_hex(oid_hex)
            .map_err(|_| Error::Protocol(format!("invalid OID '{}' in v1 advertisement", oid_hex)))?;

        // Empty-repository capabilities sentinel.
        if idx == 0 && oid.is_null() && refname == EMPTY_REPO_CAPABILITIES_REF {
            continue;
        }

        // Peeled tag entry: `<oid> <refname>^{}`.
        if let Some(base_ref) = refname.strip_suffix("^{}") {
            let Some(last) = refs.last_mut() else {
                return Err(Error::Protocol(format!(
                    "peeled ref '{}' has no preceding ref",
                    refname
                )));
            };
            if last.name != base_ref {
                return Err(Error::Protocol(format!(
                    "peeled ref '{}' does not match preceding ref '{}'",
                    refname, last.name
                )));
            }
            last.peeled = Some(oid);
            continue;
        }

        refs.push(AdvertisedRef::new(refname, oid));
    }

    // Apply `symref=<name>:<target>` capabilities to matching advertised refs.
    for (sym_name, sym_target) in capabilities.symrefs() {
        if let Some(entry) = refs.iter_mut().find(|r| r.name == sym_name) {
            entry.symref_target = Some(sym_target.to_string());
        }
    }

    Ok(V1Advertisement { refs, capabilities })
}

/// Formats protocol v1 ref advertisement lines (each payload terminated by `\n`).
///
/// Automatically injects `symref=<name>:<target>` into the advertised capabilities for any
/// ref with `symref_target` (if not already present in `caps`). When there are no non-unborn
/// refs, emits the standard empty-repository `0000...0000 capabilities^{}\0<caps>\n` line.
pub fn format_v1_advertisement(refs: &[AdvertisedRef], caps: &Capabilities) -> Vec<Vec<u8>> {
    let mut effective_caps = caps.clone();
    for r in refs {
        if let Some(target) = &r.symref_target {
            let value = format!("{}:{}", r.name, target);
            let already = effective_caps
                .get_all("symref")
                .into_iter()
                .any(|v| v == value);
            if !already {
                effective_caps.push_kv("symref", value);
            }
        }
    }

    let cap_str = effective_caps.to_v1_string();
    let concrete: Vec<&AdvertisedRef> = refs.iter().filter(|r| !r.unborn).collect();

    if concrete.is_empty() {
        let line = format!(
            "{} {}\0{}\n",
            ObjectId::null().to_hex(),
            EMPTY_REPO_CAPABILITIES_REF,
            cap_str
        );
        return vec![line.into_bytes()];
    }

    let mut out = Vec::with_capacity(concrete.len() * 2);
    for (idx, r) in concrete.iter().enumerate() {
        if idx == 0 {
            out.push(format!("{} {}\0{}\n", r.id.to_hex(), r.name, cap_str).into_bytes());
        } else {
            out.push(format!("{} {}\n", r.id.to_hex(), r.name).into_bytes());
        }
        if let Some(peeled) = r.peeled {
            out.push(format!("{} {}^{{}}\n", peeled.to_hex(), r.name).into_bytes());
        }
    }
    out
}

/// Writes a protocol v1 ref advertisement followed by a flush packet.
pub fn write_v1_advertisement<W: Write>(
    writer: &mut PktLineWriter<W>,
    refs: &[AdvertisedRef],
    caps: &Capabilities,
) -> Result<()> {
    for line in format_v1_advertisement(refs, caps) {
        writer.write_packet(&line)?;
    }
    writer.write_flush()
}

/// Parsed protocol v2 server capability advertisement.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct V2Advertisement {
    /// Advertised v2 capabilities (e.g. `agent=...`, `ls-refs=unborn`, `fetch=wait-for-done`).
    pub capabilities: Capabilities,
}

/// Parses a protocol v2 capability advertisement (lines read up to flush).
pub fn parse_v2_advertisement(lines: &[Vec<u8>]) -> Result<V2Advertisement> {
    let Some(first) = lines.first() else {
        return Err(Error::Protocol("empty protocol v2 advertisement".into()));
    };
    if strip_pkt_lf(first) != b"version 2" {
        return Err(Error::Protocol(format!(
            "expected 'version 2' greeting, got {:?}",
            String::from_utf8_lossy(strip_pkt_lf(first))
        )));
    }
    let capabilities = Capabilities::parse_v2_lines(&lines[1..])?;
    Ok(V2Advertisement { capabilities })
}

/// Formats a protocol v2 capability advertisement (each line terminated by `\n`).
pub fn format_v2_advertisement(caps: &Capabilities) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(1 + caps.len());
    out.push(b"version 2\n".to_vec());
    out.extend(caps.to_v2_lines());
    out
}

/// Writes a protocol v2 capability advertisement followed by a flush packet.
pub fn write_v2_advertisement<W: Write>(
    writer: &mut PktLineWriter<W>,
    caps: &Capabilities,
) -> Result<()> {
    for line in format_v2_advertisement(caps) {
        writer.write_packet(&line)?;
    }
    writer.write_flush()
}

/// Parsed arguments for a protocol v2 `ls-refs` command.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LsRefsRequest {
    /// Request peeled object IDs for annotated tags (`peel`).
    pub peel: bool,
    /// Request symbolic ref targets (`symrefs`).
    pub symrefs: bool,
    /// Include unborn HEAD symref (`unborn`).
    pub unborn: bool,
    /// Optional ref prefixes to filter by (`ref-prefix <prefix>`).
    pub ref_prefixes: Vec<String>,
}

/// Parses protocol v2 `ls-refs` argument lines (the section after `0001` delim up to `0000`).
pub fn parse_ls_refs_args(lines: &[Vec<u8>]) -> Result<LsRefsRequest> {
    let mut req = LsRefsRequest::default();
    for raw in lines {
        let text = std::str::from_utf8(strip_pkt_lf(raw))
            .map_err(|_| Error::Protocol("non-UTF-8 ls-refs argument".into()))?;
        if text.is_empty() {
            continue;
        }
        check_unsupported_request_line(text)?;
        if text == "peel" {
            req.peel = true;
        } else if text == "symrefs" {
            req.symrefs = true;
        } else if text == "unborn" {
            req.unborn = true;
        } else if let Some(prefix) = text.strip_prefix("ref-prefix ") {
            req.ref_prefixes.push(prefix.to_string());
        } else {
            return Err(Error::Protocol(format!(
                "unknown ls-refs argument '{}'",
                text
            )));
        }
    }
    Ok(req)
}

/// Writes a protocol v2 `ls-refs` command request (`command=ls-refs`, optional capabilities,
/// `0001` delim, arguments, `0000` flush).
pub fn write_ls_refs_request<W: Write>(
    writer: &mut PktLineWriter<W>,
    req: &LsRefsRequest,
    client_caps: &Capabilities,
) -> Result<()> {
    writer.write_text("command=ls-refs")?;
    for cap in client_caps.iter() {
        writer.write_text(&cap.to_token())?;
    }
    let has_args = req.peel || req.symrefs || req.unborn || !req.ref_prefixes.is_empty();
    if has_args {
        writer.write_delim()?;
        if req.peel {
            writer.write_text("peel")?;
        }
        if req.symrefs {
            writer.write_text("symrefs")?;
        }
        if req.unborn {
            writer.write_text("unborn")?;
        }
        for prefix in &req.ref_prefixes {
            writer.write_text(&format!("ref-prefix {}", prefix))?;
        }
    }
    writer.write_flush()
}

/// Parses protocol v2 `ls-refs` response lines (up to flush).
///
/// Format per line:
/// - `<oid> <refname>[ symref-target:<target>][ peeled:<oid>]\n`
/// - `unborn <refname>[ symref-target:<target>]\n`
pub fn parse_v2_ls_refs_response(lines: &[Vec<u8>]) -> Result<Vec<AdvertisedRef>> {
    let mut out = Vec::with_capacity(lines.len());
    for raw in lines {
        let trimmed = strip_pkt_lf(raw);
        if trimmed.is_empty() {
            continue;
        }
        let text = std::str::from_utf8(trimmed)
            .map_err(|_| Error::Protocol("non-UTF-8 ls-refs response line".into()))?;
        let mut parts = text.split(' ');
        let first = parts
            .next()
            .ok_or_else(|| Error::Protocol("empty ls-refs response line".into()))?;
        let name = parts
            .next()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                Error::Protocol(format!("missing refname in ls-refs line: {:?}", text))
            })?;

        let (id, unborn) = if first == "unborn" {
            (ObjectId::null(), true)
        } else {
            let oid = ObjectId::from_hex(first).map_err(|_| {
                Error::Protocol(format!("invalid OID '{}' in ls-refs response", first))
            })?;
            (oid, false)
        };

        let mut symref_target = None;
        let mut peeled = None;
        for attr in parts {
            if let Some(target) = attr.strip_prefix("symref-target:") {
                symref_target = Some(target.to_string());
            } else if let Some(peeled_hex) = attr.strip_prefix("peeled:") {
                let p_oid = ObjectId::from_hex(peeled_hex).map_err(|_| {
                    Error::Protocol(format!(
                        "invalid peeled OID '{}' in ls-refs response",
                        peeled_hex
                    ))
                })?;
                peeled = Some(p_oid);
            }
            // Unknown attributes are ignored for protocol v2 forward compatibility.
        }

        out.push(AdvertisedRef {
            name: name.to_string(),
            id,
            peeled,
            symref_target,
            unborn,
        });
    }
    Ok(out)
}

/// Formats protocol v2 `ls-refs` response lines according to `req` flags
/// (`peel`, `symrefs`, `unborn`, and `ref_prefixes`).
pub fn format_v2_ls_refs_response(refs: &[AdvertisedRef], req: &LsRefsRequest) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for r in refs {
        if r.unborn && !req.unborn {
            continue;
        }
        if !req.ref_prefixes.is_empty()
            && !req
                .ref_prefixes
                .iter()
                .any(|prefix| r.name.starts_with(prefix))
        {
            continue;
        }
        let mut line = if r.unborn {
            format!("unborn {}", r.name)
        } else {
            format!("{} {}", r.id.to_hex(), r.name)
        };
        if req.symrefs {
            if let Some(target) = &r.symref_target {
                line.push_str(" symref-target:");
                line.push_str(target);
            }
        }
        if req.peel && !r.unborn {
            if let Some(peeled) = r.peeled {
                line.push_str(" peeled:");
                line.push_str(&peeled.to_hex());
            }
        }
        line.push('\n');
        out.push(line.into_bytes());
    }
    out
}

/// Writes a protocol v2 `ls-refs` response followed by a flush packet.
pub fn write_v2_ls_refs_response<W: Write>(
    writer: &mut PktLineWriter<W>,
    refs: &[AdvertisedRef],
    req: &LsRefsRequest,
) -> Result<()> {
    for line in format_v2_ls_refs_response(refs, req) {
        writer.write_packet(&line)?;
    }
    writer.write_flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pktline::{Packet, PktLineReader};
    use std::io::Cursor;

    fn oid(ch: char) -> ObjectId {
        let hex: String = std::iter::repeat(ch).take(40).collect();
        ObjectId::from_hex(&hex).unwrap()
    }

    #[test]
    fn version_and_env_parsing() {
        assert_eq!(ProtocolVersion::parse("version=2"), Some(ProtocolVersion::V2));
        assert_eq!(ProtocolVersion::parse("1"), Some(ProtocolVersion::V1));
        assert_eq!(ProtocolVersion::parse("0"), Some(ProtocolVersion::V1));
        assert_eq!(ProtocolVersion::parse("3"), None);
        assert_eq!(ProtocolVersion::V1.header_value(), "version=1");
        assert_eq!(ProtocolVersion::V2.header_value(), "version=2");

        assert_eq!(
            ProtocolVersion::parse_env("version=2"),
            Some(ProtocolVersion::V2)
        );
        assert_eq!(
            ProtocolVersion::parse_env("extra=1:version=2:other=x"),
            Some(ProtocolVersion::V2)
        );
        assert_eq!(ProtocolVersion::parse_env("foo=bar"), None);

        assert_eq!(detect_greeting_version(b"version 2\n"), ProtocolVersion::V2);
        assert_eq!(detect_greeting_version(b"version 2"), ProtocolVersion::V2);
        assert_eq!(
            detect_greeting_version(b"0000000000000000000000000000000000000000 capabilities^{}\0agent=git\n"),
            ProtocolVersion::V1
        );
    }

    #[test]
    fn capability_tokens_and_collection() {
        let c = Capability::parse("object-format=sha1");
        assert_eq!(c.name, "object-format");
        assert_eq!(c.value.as_deref(), Some("sha1"));
        assert_eq!(c.to_token(), "object-format=sha1");
        assert_eq!(Capability::parse("side-band-64k").to_token(), "side-band-64k");

        let caps = Capabilities::parse_v1_str(
            "multi_ack side-band-64k symref=HEAD:refs/heads/main object-format=sha1 agent=rgit/0.1",
        );
        assert!(caps.has("multi_ack"));
        assert!(caps.has("side-band-64k"));
        assert!(!caps.has("shallow"));
        assert_eq!(caps.get("object-format"), Some("sha1"));
        assert_eq!(caps.get("agent"), Some("rgit/0.1"));
        assert_eq!(caps.symrefs(), vec![("HEAD", "refs/heads/main")]);
        assert_eq!(
            caps.to_v1_string(),
            "multi_ack side-band-64k symref=HEAD:refs/heads/main object-format=sha1 agent=rgit/0.1"
        );
    }

    #[test]
    fn v1_advertisement_round_trip_with_symref_and_peeled() {
        let head_id = oid('a');
        let tag_id = oid('b');
        let commit_id = oid('c');

        let refs = vec![
            AdvertisedRef {
                name: "HEAD".into(),
                id: head_id,
                peeled: None,
                symref_target: Some("refs/heads/main".into()),
                unborn: false,
            },
            AdvertisedRef::new("refs/heads/main", head_id),
            AdvertisedRef {
                name: "refs/tags/v1.0".into(),
                id: tag_id,
                peeled: Some(commit_id),
                symref_target: None,
                unborn: false,
            },
        ];

        let mut caps = Capabilities::new();
        caps.push("multi_ack_detailed");
        caps.push("side-band-64k");
        caps.push_kv("object-format", "sha1");

        let mut wire = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut wire);
            write_v1_advertisement(&mut w, &refs, &caps).unwrap();
        }

        let mut r = PktLineReader::new(Cursor::new(wire));
        let lines = r.read_until_flush().unwrap();
        let parsed = parse_v1_advertisement(&lines).unwrap();
        assert_eq!(parsed.refs, refs);
        assert!(parsed.capabilities.has("multi_ack_detailed"));
        assert!(parsed.capabilities.has("side-band-64k"));
        assert_eq!(parsed.capabilities.get("object-format"), Some("sha1"));
        assert_eq!(
            parsed.capabilities.symrefs(),
            vec![("HEAD", "refs/heads/main")]
        );
    }

    #[test]
    fn v1_advertisement_empty_repo_capabilities_sentinel() {
        let mut caps = Capabilities::new();
        caps.push("report-status");
        caps.push("delete-refs");
        caps.push_kv("object-format", "sha1");

        let mut wire = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut wire);
            write_v1_advertisement(&mut w, &[], &caps).unwrap();
        }

        let mut r = PktLineReader::new(Cursor::new(wire));
        let lines = r.read_until_flush().unwrap();
        assert_eq!(lines.len(), 1);
        assert!(lines[0].starts_with(b"0000000000000000000000000000000000000000 capabilities^{}\0"));

        let parsed = parse_v1_advertisement(&lines).unwrap();
        assert!(parsed.refs.is_empty());
        assert!(parsed.capabilities.has("report-status"));
        assert!(parsed.capabilities.has("delete-refs"));
        assert_eq!(parsed.capabilities.get("object-format"), Some("sha1"));
    }

    #[test]
    fn v1_advertisement_rejects_malformed_peeled_or_oid() {
        // Orphan peeled ref
        let orphan = vec![format!("{} refs/tags/v1^{{}}\n", oid('a').to_hex()).into_bytes()];
        assert!(matches!(
            parse_v1_advertisement(&orphan),
            Err(Error::Protocol(_))
        ));

        // Mismatched peeled ref
        let mismatch = vec![
            format!("{} refs/tags/v1\n", oid('a').to_hex()).into_bytes(),
            format!("{} refs/tags/v2^{{}}\n", oid('b').to_hex()).into_bytes(),
        ];
        assert!(matches!(
            parse_v1_advertisement(&mismatch),
            Err(Error::Protocol(_))
        ));

        // Bad OID
        let bad_oid = vec![b"not-a-valid-oid refs/heads/main\n".to_vec()];
        assert!(matches!(
            parse_v1_advertisement(&bad_oid),
            Err(Error::Protocol(_))
        ));
    }

    #[test]
    fn v2_capability_advertisement_and_ls_refs_round_trip() {
        let mut caps = Capabilities::new();
        caps.push_kv("agent", "rgit/0.1");
        caps.push_kv("ls-refs", "unborn");
        caps.push_kv("fetch", "wait-for-done");
        caps.push_kv("object-format", "sha1");

        let mut adv_wire = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut adv_wire);
            write_v2_advertisement(&mut w, &caps).unwrap();
        }
        let mut r = PktLineReader::new(Cursor::new(adv_wire));
        let adv_lines = r.read_until_flush().unwrap();
        let parsed_adv = parse_v2_advertisement(&adv_lines).unwrap();
        assert_eq!(parsed_adv.capabilities, caps);
        assert!(parsed_adv.capabilities.has_subfeature("fetch", "wait-for-done"));
        assert!(parsed_adv.capabilities.has_subfeature("ls-refs", "unborn"));

        // ls-refs request round-trip
        let req = LsRefsRequest {
            peel: true,
            symrefs: true,
            unborn: true,
            ref_prefixes: vec!["HEAD".into(), "refs/heads/".into(), "refs/tags/".into()],
        };
        let mut client_caps = Capabilities::new();
        client_caps.push_kv("agent", "rgit/0.1");
        let mut req_wire = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req_wire);
            write_ls_refs_request(&mut w, &req, &client_caps).unwrap();
        }
        let mut rr = PktLineReader::new(Cursor::new(req_wire));
        let (hdr, term1) = rr.read_until_delim_or_flush().unwrap();
        assert_eq!(term1, Packet::Delim);
        assert_eq!(hdr[0], b"command=ls-refs\n");
        let (args, term2) = rr.read_until_delim_or_flush().unwrap();
        assert_eq!(term2, Packet::Flush);
        assert_eq!(parse_ls_refs_args(&args).unwrap(), req);

        // ls-refs response round-trip (including unborn HEAD, peeled tag, prefix filtering)
        let all_refs = vec![
            AdvertisedRef::unborn_symref("HEAD", "refs/heads/main"),
            AdvertisedRef::new("refs/heads/main", oid('1')),
            AdvertisedRef {
                name: "refs/tags/v1.0".into(),
                id: oid('2'),
                peeled: Some(oid('1')),
                symref_target: None,
                unborn: false,
            },
            AdvertisedRef::new("refs/notes/commits", oid('3')),
        ];

        let mut resp_wire = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut resp_wire);
            write_v2_ls_refs_response(&mut w, &all_refs, &req).unwrap();
        }
        let mut rresp = PktLineReader::new(Cursor::new(resp_wire));
        let resp_lines = rresp.read_until_flush().unwrap();
        let parsed_refs = parse_v2_ls_refs_response(&resp_lines).unwrap();
        // `refs/notes/commits` was filtered out by `ref_prefixes`.
        assert_eq!(parsed_refs.len(), 3);
        assert_eq!(parsed_refs[0], all_refs[0]);
        assert!(parsed_refs[0].unborn);
        assert_eq!(parsed_refs[0].symref_target.as_deref(), Some("refs/heads/main"));
        assert_eq!(parsed_refs[1], all_refs[1]);
        assert_eq!(parsed_refs[2], all_refs[2]);
        assert_eq!(parsed_refs[2].peeled, Some(oid('1')));

        // When unborn=false, unborn refs are omitted from formatted response.
        let req_no_unborn = LsRefsRequest {
            peel: false,
            symrefs: false,
            unborn: false,
            ref_prefixes: vec![],
        };
        let formatted_no_unborn = format_v2_ls_refs_response(&all_refs, &req_no_unborn);
        let parsed_no_unborn = parse_v2_ls_refs_response(&formatted_no_unborn).unwrap();
        assert_eq!(parsed_no_unborn.len(), 3);
        assert!(parsed_no_unborn.iter().all(|r| !r.unborn));
        assert!(parsed_no_unborn.iter().all(|r| r.peeled.is_none()));
    }

    #[test]
    fn explicit_refusal_of_shallow_and_partial_clone_tokens() {
        for bad_tok in [
            "shallow",
            "deepen",
            "deepen-since",
            "deepen-not",
            "deepen-relative",
            "unshallow",
            "filter",
            "filter=blob:none",
        ] {
            assert!(
                matches!(
                    check_unsupported_feature_token(bad_tok),
                    Err(Error::Unsupported(_))
                ),
                "expected '{}' to be refused",
                bad_tok
            );
        }

        for bad_line in [
            "shallow 0123456789abcdef0123456789abcdef01234567\n",
            "deepen 1\n",
            "deepen-since 1700000000\n",
            "deepen-not refs/heads/main\n",
            "deepen-relative\n",
            "filter blob:none\n",
        ] {
            assert!(
                matches!(
                    check_unsupported_request_line(bad_line),
                    Err(Error::Unsupported(_))
                ),
                "expected line {:?} to be refused",
                bad_line
            );
        }

        let mut bad_caps = Capabilities::new();
        bad_caps.push("side-band-64k");
        bad_caps.push("filter");
        assert!(matches!(
            check_unsupported_capabilities(&bad_caps),
            Err(Error::Unsupported(_))
        ));

        let mut ok_caps = Capabilities::new();
        ok_caps.push("side-band-64k");
        ok_caps.push("ofs-delta");
        ok_caps.push("thin-pack");
        ok_caps.push_kv("object-format", "sha1");
        assert!(check_unsupported_capabilities(&ok_caps).is_ok());
    }
}
