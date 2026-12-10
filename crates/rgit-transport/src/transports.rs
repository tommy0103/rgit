//! Transport backends: local paths, `file://`, Smart HTTP (v1/v2) and SSH, plus the shared
//! Git wire-protocol client for `upload-pack` (v1/v2) and `receive-pack` (v1).

use crate::error::{Error, Result};
use crate::pktline::{strip_pkt_lf, Packet, PktLineReader, PktLineWriter, SidebandReader};
use crate::protocol::{
    detect_greeting_version, parse_v1_advertisement, parse_v2_advertisement,
    parse_v2_ls_refs_response, write_ls_refs_request, AdvertisedRef, Capabilities, LsRefsRequest,
    ProtocolVersion,
};
use crate::server::{receive_pack, upload_pack, ReceivePackOptions, UploadPackOptions};
use crate::ssh::{build_invocation_from_env, SshChild, SshInvocation};
use crate::url::{HttpUrlParts, Url};
use rgit_hash_zlib::Sha1;
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;
use rgit_refs_config::repo::{is_git_directory, parse_gitfile, resolve_common_dir};
use rgit_refs_config::{Config, RefStore, RepoPaths};
use std::collections::VecDeque;
use std::ffi::OsString;
use std::fmt;
use std::io::{self, BufRead, BufReader, Cursor, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, ChildStdout};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Client agent string advertised in Git wire capabilities.
const CLIENT_AGENT: &str = "rgit/0.1";

/// HTTP `User-Agent` header value.
const HTTP_USER_AGENT: &str = "git/rgit-0.1";

/// Maximum number of HTTP redirects followed per request.
const MAX_HTTP_REDIRECTS: usize = 5;

/// Maximum number of HTTP response header lines accepted before rejecting.
const MAX_HTTP_HEADERS: usize = 1024;

/// Maximum number of `have` lines sent per v1 bidirectional negotiation batch before flushing.
const V1_HAVE_BATCH_SIZE: usize = 32;

/// Bounded buffer size (256 KiB) for each direction of the in-memory `DuplexPipe`.
const DUPLEX_PIPE_CAPACITY: usize = 256 * 1024;

// ============================================================================
// Public Core Types & Trait
// ============================================================================

/// One advertised reference on a remote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteRef {
    /// Fully-qualified ref name.
    pub name: String,
    /// Object id.
    pub id: ObjectId,
    /// Peeled id for annotated tags.
    pub peeled: Option<ObjectId>,
    /// Symref target advertised in protocol v2 (`unborn HEAD symref-target=...`) or v1 `symref=`.
    pub symref_target: Option<String>,
}

impl RemoteRef {
    fn from_advertised(r: AdvertisedRef) -> Self {
        RemoteRef {
            name: r.name,
            id: r.id,
            peeled: r.peeled,
            symref_target: r.symref_target,
        }
    }
}

/// Remote Git wire service selected for a transport session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Service {
    /// Fetch / `ls-remote` service (`git-upload-pack`).
    UploadPack,
    /// Push service (`git-receive-pack`).
    ReceivePack,
}

impl Service {
    /// Full wire service name (`"git-upload-pack"` or `"git-receive-pack"`).
    pub fn as_git_service(self) -> &'static str {
        match self {
            Service::UploadPack => "git-upload-pack",
            Service::ReceivePack => "git-receive-pack",
        }
    }

    /// Short service name (`"upload-pack"` or `"receive-pack"`).
    pub fn as_short_name(self) -> &'static str {
        match self {
            Service::UploadPack => "upload-pack",
            Service::ReceivePack => "receive-pack",
        }
    }

    /// Default protocol version for this service (`V2` for `upload-pack`, `V1` for `receive-pack`).
    pub fn default_protocol(self) -> ProtocolVersion {
        match self {
            Service::UploadPack => ProtocolVersion::V2,
            Service::ReceivePack => ProtocolVersion::V1,
        }
    }
}

/// A connected remote endpoint speaking the Git wire protocol.
pub trait Transport {
    /// Advertised references (also performs the initial handshake).
    fn refs(&mut self) -> Result<Vec<RemoteRef>>;

    /// Negotiates and receives a pack containing `wants` (empty for a full fetch).
    fn fetch_pack(&mut self, wants: &[ObjectId], haves: &[ObjectId]) -> Result<Vec<u8>>;

    /// Negotiates and receives a pack, requesting the optional partial-clone
    /// `--filter=<spec>` object filter.
    ///
    /// The default implementation ignores `filter` and calls [`Self::fetch_pack`], preserving
    /// the existing behaviour for every implementation that does not override it. Transports
    /// that speak the filter wire feature override this method.
    fn fetch_pack_with_filter(
        &mut self,
        wants: &[ObjectId],
        haves: &[ObjectId],
        filter: Option<&str>,
    ) -> Result<Vec<u8>> {
        let _ = filter;
        self.fetch_pack(wants, haves)
    }

    /// Sends a pack for `updates` (`(refname, old, new)` triples) and returns per-ref status.
    fn push_pack(
        &mut self,
        updates: &[(String, ObjectId, ObjectId)],
        pack: &[u8],
    ) -> Result<Vec<(String, String)>>;

    /// Protocol version in use.
    fn protocol_version(&self) -> ProtocolVersion;
}

/// Reads a pkt-line stream from an SSH/local pipe.
pub type RemoteReader<R> = PktLineReader<R>;
/// Writes a pkt-line stream to an SSH/local pipe.
pub type RemoteWriter<W> = PktLineWriter<W>;

/// Opens the transport for `url` (defaults to `upload-pack` with protocol v2 preference,
/// automatically falling back to v1 or opening `receive-pack` if `push_pack` is called).
pub fn connect(url: &Url, _refs: Option<&RefStore>) -> Result<Box<dyn Transport>> {
    match url {
        Url::Local { .. } | Url::File { .. } => Ok(Box::new(LocalTransport::connect(url)?)),
        Url::Http { url: raw } => Ok(Box::new(HttpTransport::connect(
            raw,
            ProtocolVersion::V2,
        )?)),
        Url::Ssh { .. } | Url::Scp { .. } => Ok(Box::new(SshTransport::connect(
            url,
            Service::UploadPack,
            Some(ProtocolVersion::V2),
        )?)),
    }
}

/// Opens a single-service transport session for `url` (`UploadPack` for fetch/`ls-remote`,
/// `ReceivePack` for push) using `protocol` (defaults to v2 for `UploadPack` and v1 for
/// `ReceivePack`).
pub fn connect_for_service(
    url: &Url,
    service: Service,
    protocol: Option<ProtocolVersion>,
) -> Result<Box<dyn Transport>> {
    match url {
        Url::Local { .. } | Url::File { .. } => Ok(Box::new(
            LocalTransport::connect_for_service(url, service, protocol)?,
        )),
        Url::Http { url: raw } => Ok(Box::new(HttpTransport::connect_for_service(
            raw, service, protocol,
        )?)),
        Url::Ssh { .. } | Url::Scp { .. } => Ok(Box::new(SshTransport::connect(
            url, service, protocol,
        )?)),
    }
}

/// Convenience: reads a packet from a buffered reader.
pub fn read_packet<R: BufRead>(reader: &mut PktLineReader<R>) -> Result<Packet> {
    reader.read_packet()
}

/// Convenience: writes a data packet.
pub fn write_packet<W: Write>(writer: &mut PktLineWriter<W>, data: &[u8]) -> Result<()> {
    writer.write_packet(data)
}

// ============================================================================
// Shared Wire-Protocol Client Helpers (v1 & v2, Bidirectional & Stateless)
// ============================================================================

/// Builds a canonical 32-byte empty Packfile v2 (`PACK`, version 2, 0 objects, SHA-1 trailer).
fn empty_pack_v2() -> Vec<u8> {
    let mut pack = Vec::with_capacity(32);
    pack.extend_from_slice(b"PACK");
    pack.extend_from_slice(&2u32.to_be_bytes());
    pack.extend_from_slice(&0u32.to_be_bytes());
    let mut hasher = Sha1::new();
    hasher.update(&pack);
    let digest = hasher.finish();
    pack.extend_from_slice(&digest);
    pack
}

/// Deduplicates OIDs preserving first-seen order.
fn dedup_oids(oids: &[ObjectId]) -> Vec<ObjectId> {
    let mut out = Vec::with_capacity(oids.len());
    for &id in oids {
        if !out.contains(&id) {
            out.push(id);
        }
    }
    out
}

/// Normalizes a caller-supplied filter spec for the wire using the single shared parser.
fn normalize_filter_spec(filter: Option<&str>) -> Option<String> {
    filter.map(|spec| crate::filter::parse(spec).normalized())
}

/// Resolves `wants`: when empty ("full fetch"), collects all deduplicated non-null OIDs from
/// `cached_refs`.
fn resolve_effective_wants(wants: &[ObjectId], cached_refs: &[RemoteRef]) -> Vec<ObjectId> {
    if !wants.is_empty() {
        return dedup_oids(wants);
    }
    let mut out = Vec::new();
    for r in cached_refs {
        if !r.id.is_null() && !out.contains(&r.id) {
            out.push(r.id);
        }
    }
    out
}

/// Builds client capabilities for a protocol v1 `upload-pack` `want` line.
///
/// Deliberately omits `thin-pack` so every fetched packfile is self-contained and validates
/// directly under `rgit_odb_pack::index_pack` and `fsck`, and omits `no-done` so batched
/// `have` rounds always terminate cleanly on `NAK` until `done`.
fn build_v1_upload_pack_client_caps(server_caps: &Capabilities, stateless: bool) -> Capabilities {
    let mut caps = Capabilities::new();
    if !stateless {
        if server_caps.has("multi_ack_detailed") {
            caps.push("multi_ack_detailed");
        } else if server_caps.has("multi_ack") {
            caps.push("multi_ack");
        }
    }
    if server_caps.has("side-band-64k") {
        caps.push("side-band-64k");
    } else if server_caps.has("side-band") {
        caps.push("side-band");
    }
    if server_caps.has("ofs-delta") {
        caps.push("ofs-delta");
    }
    if server_caps.has("agent") {
        caps.push_kv("agent", CLIENT_AGENT);
    }
    caps
}

/// Builds client capabilities for a protocol v2 command header (`ls-refs` / `fetch`).
fn build_v2_client_caps(server_caps: &Capabilities) -> Capabilities {
    let mut caps = Capabilities::new();
    caps.push_kv("agent", CLIENT_AGENT);
    if server_caps.has("object-format") {
        caps.push_kv("object-format", "sha1");
    }
    caps
}

/// Writes a protocol v2 `fetch` command request (`command=fetch`, caps, `0001`, args, `0000`).
fn write_v2_fetch_request<W: Write>(
    writer: &mut PktLineWriter<W>,
    server_caps: &Capabilities,
    wants: &[ObjectId],
    haves: &[ObjectId],
    filter: Option<&str>,
) -> Result<()> {
    writer.write_text("command=fetch")?;
    for cap in build_v2_client_caps(server_caps).iter() {
        writer.write_text(&cap.to_token())?;
    }
    writer.write_delim()?;
    writer.write_text("ofs-delta")?;
    if let Some(spec) = filter {
        if server_caps.has_subfeature("fetch", "filter") {
            let spec = crate::filter::parse(spec).normalized();
            writer.write_text(&format!("filter {spec}"))?;
        }
    }
    for want in wants {
        writer.write_text(&format!("want {}", want.to_hex()))?;
    }
    for have in haves {
        writer.write_text(&format!("have {}", have.to_hex()))?;
    }
    writer.write_text("done")?;
    writer.write_flush()
}

/// Reads a protocol v2 `fetch` response across all sections (`acknowledgments`,
/// `wanted-refs`, `packfile`, etc.) and returns the demultiplexed packfile bytes.
fn read_v2_fetch_response<R: BufRead>(reader: &mut PktLineReader<R>) -> Result<Vec<u8>> {
    loop {
        let header_pkt = match reader.read_packet()? {
            Packet::Data(d) => d,
            Packet::Flush => {
                return Err(Error::Protocol(
                    "protocol v2 fetch response ended without a packfile section".into(),
                ));
            }
            Packet::Delim | Packet::ResponseEnd => {
                return Err(Error::Protocol(
                    "unexpected delim/response-end expecting v2 fetch section header".into(),
                ));
            }
        };

        let header = std::str::from_utf8(strip_pkt_lf(&header_pkt))
            .map_err(|_| Error::Protocol("non-UTF-8 v2 fetch section header".into()))?;
        if let Some(err_msg) = header.strip_prefix("ERR ") {
            return Err(Error::Rejected(err_msg.trim().to_string()));
        }

        if header == "packfile" {
            let mut pack_bytes = Vec::new();
            let mut progress_sink = io::sink();
            let mut sb = SidebandReader::new(PktLineReader::new(reader.get_mut()));
            sb.demux_to(&mut pack_bytes, &mut progress_sink)?;
            return Ok(pack_bytes);
        }

        // Non-packfile section (`acknowledgments`, `wanted-refs`, `shallow-info`, etc.):
        // consume lines until `0001` delim (next section) or `0000` flush (end of response).
        loop {
            match reader.read_packet()? {
                Packet::Data(line) => {
                    if let Ok(text) = std::str::from_utf8(strip_pkt_lf(&line)) {
                        if let Some(err_msg) = text.strip_prefix("ERR ") {
                            return Err(Error::Rejected(err_msg.trim().to_string()));
                        }
                    }
                }
                Packet::Delim => break,
                Packet::Flush => {
                    return Err(Error::Protocol(
                        "protocol v2 fetch response ended without a packfile section".into(),
                    ));
                }
                Packet::ResponseEnd => {
                    return Err(Error::Protocol(
                        "unexpected response-end inside v2 fetch section".into(),
                    ));
                }
            }
        }
    }
}

/// Reads the final v1 `ACK`/`NAK` preamble after `done` and then reads the packfile payload
/// (demultiplexed via sideband when `use_sideband` is true, or raw to EOF otherwise).
fn read_v1_upload_pack_after_done<R: BufRead>(
    reader: &mut PktLineReader<R>,
    use_sideband: bool,
) -> Result<Vec<u8>> {
    loop {
        match reader.read_packet()? {
            Packet::Data(raw) => {
                let line = std::str::from_utf8(strip_pkt_lf(&raw))
                    .map_err(|_| Error::Protocol("non-UTF-8 v1 upload-pack response line".into()))?;
                if let Some(err_msg) = line.strip_prefix("ERR ") {
                    return Err(Error::Rejected(err_msg.trim().to_string()));
                }
                if line == "NAK" {
                    break;
                }
                if let Some(rest) = line.strip_prefix("ACK ") {
                    let mut parts = rest.split_ascii_whitespace();
                    let _oid = parts.next();
                    match parts.next() {
                        Some("common" | "continue" | "ready") => continue,
                        None => break,
                        Some(other) => {
                            return Err(Error::Protocol(format!(
                                "unexpected ACK qualifier '{}' in v1 upload-pack",
                                other
                            )));
                        }
                    }
                }
                return Err(Error::Protocol(format!(
                    "unexpected v1 upload-pack line '{}' expecting ACK/NAK",
                    line
                )));
            }
            Packet::Flush => {
                return Err(Error::Protocol(
                    "unexpected flush expecting ACK/NAK in v1 upload-pack".into(),
                ));
            }
            Packet::Delim | Packet::ResponseEnd => {
                return Err(Error::Protocol(
                    "unexpected delim/response-end in v1 upload-pack".into(),
                ));
            }
        }
    }

    read_v1_pack_payload(reader, use_sideband)
}

/// Reads the packfile payload after the final `ACK`/`NAK` in protocol v1.
fn read_v1_pack_payload<R: BufRead>(
    reader: &mut PktLineReader<R>,
    use_sideband: bool,
) -> Result<Vec<u8>> {
    let mut pack_bytes = Vec::new();
    if use_sideband {
        let mut progress_sink = io::sink();
        let mut sb = SidebandReader::new(PktLineReader::new(reader.get_mut()));
        sb.demux_to(&mut pack_bytes, &mut progress_sink)?;
    } else {
        reader.get_mut().read_to_end(&mut pack_bytes)?;
    }
    Ok(pack_bytes)
}

/// Builds client capabilities for a protocol v1 `receive-pack` command line.
fn build_receive_pack_client_caps(server_caps: &Capabilities) -> Capabilities {
    let mut caps = Capabilities::new();
    if server_caps.has("report-status") {
        caps.push("report-status");
    }
    if server_caps.has("side-band-64k") {
        caps.push("side-band-64k");
    }
    if server_caps.has("ofs-delta") {
        caps.push("ofs-delta");
    }
    if server_caps.has("agent") {
        caps.push_kv("agent", CLIENT_AGENT);
    }
    caps
}

/// Writes `receive-pack` ref-update command lines, flush, and (when any update has a non-null
/// new OID) the raw packfile bytes. Returns `(report_status, use_sideband_64k)`.
fn write_receive_pack_request<W: Write>(
    writer: &mut PktLineWriter<W>,
    server_caps: &Capabilities,
    updates: &[(String, ObjectId, ObjectId)],
    pack: &[u8],
) -> Result<(bool, bool)> {
    let client_caps = build_receive_pack_client_caps(server_caps);
    let report_status = client_caps.has("report-status");
    let use_sideband_64k = client_caps.has("side-band-64k");
    let cap_str = client_caps.to_v1_string();

    for (idx, (refname, old_oid, new_oid)) in updates.iter().enumerate() {
        if idx == 0 && !cap_str.is_empty() {
            let line = format!(
                "{} {} {}\0{}\n",
                old_oid.to_hex(),
                new_oid.to_hex(),
                refname,
                cap_str
            );
            writer.write_packet(line.as_bytes())?;
        } else {
            writer.write_text(&format!(
                "{} {} {}",
                old_oid.to_hex(),
                new_oid.to_hex(),
                refname
            ))?;
        }
    }
    writer.write_flush()?;

    // Per Git's pack protocol, delete-only pushes MUST NOT transmit a packfile.
    let needs_pack = updates.iter().any(|(_, _, new_oid)| !new_oid.is_null());
    if needs_pack {
        if pack.is_empty() {
            let empty = empty_pack_v2();
            writer.get_mut().write_all(&empty)?;
        } else {
            writer.get_mut().write_all(pack)?;
        }
    }

    Ok((report_status, use_sideband_64k))
}

/// Reads and parses a `receive-pack` `report-status` response (over sideband-64k or raw
/// pkt-lines) into `(refname, status)` tuples (`"ok"` on success, or the server's rejection
/// reason on `ng`).
fn read_receive_pack_report<R: BufRead>(
    reader: &mut PktLineReader<R>,
    updates: &[(String, ObjectId, ObjectId)],
    report_status: bool,
    use_sideband_64k: bool,
) -> Result<Vec<(String, String)>> {
    if !report_status {
        return Ok(updates
            .iter()
            .map(|(refname, _, _)| (refname.clone(), "ok".to_string()))
            .collect());
    }

    let lines = if use_sideband_64k {
        let mut inner_wire = Vec::new();
        let mut progress_sink = io::sink();
        let mut sb = SidebandReader::new(PktLineReader::new(reader.get_mut()));
        sb.demux_to(&mut inner_wire, &mut progress_sink)?;
        let mut inner_reader = PktLineReader::new(Cursor::new(inner_wire));
        inner_reader.read_until_flush()?
    } else {
        reader.read_until_flush()?
    };

    parse_receive_pack_status_lines(&lines)
}

fn parse_receive_pack_status_lines(lines: &[Vec<u8>]) -> Result<Vec<(String, String)>> {
    let mut unpack_seen = false;
    let mut unpack_error: Option<String> = None;
    let mut statuses: Vec<(String, String)> = Vec::new();

    for raw in lines {
        let line = std::str::from_utf8(strip_pkt_lf(raw))
            .map_err(|_| Error::Protocol("non-UTF-8 line in receive-pack report-status".into()))?;
        if line.is_empty() {
            continue;
        }
        if let Some(err_msg) = line.strip_prefix("ERR ") {
            return Err(Error::Rejected(err_msg.trim().to_string()));
        }
        if let Some(rest) = line.strip_prefix("unpack ") {
            unpack_seen = true;
            let status = rest.trim();
            if status != "ok" {
                unpack_error = Some(status.to_string());
            }
            continue;
        }
        if let Some(refname) = line.strip_prefix("ok ") {
            statuses.push((refname.trim().to_string(), "ok".to_string()));
            continue;
        }
        if let Some(rest) = line.strip_prefix("ng ") {
            let (refname, reason) = match rest.split_once(' ') {
                Some((r, msg)) => (r.trim().to_string(), msg.trim().to_string()),
                None => (rest.trim().to_string(), "rejected".to_string()),
            };
            let reason = if reason.is_empty() {
                "rejected".to_string()
            } else {
                reason
            };
            statuses.push((refname, reason));
            continue;
        }
        if line.starts_with("option ") {
            // Forward-compatible report-status-v2 extension lines.
            continue;
        }
        return Err(Error::Protocol(format!(
            "unexpected line '{}' in receive-pack report-status",
            line
        )));
    }

    if let Some(err) = unpack_error {
        return Err(Error::Rejected(format!("unpack failed: {}", err)));
    }
    if !unpack_seen && statuses.is_empty() {
        return Err(Error::Protocol(
            "empty report-status from receive-pack".into(),
        ));
    }

    Ok(statuses)
}

// ============================================================================
// Bidirectional Streaming Wire Client (Shared by LocalTransport & SshTransport)
// ============================================================================

struct WireSession<R: BufRead, W: Write> {
    reader: PktLineReader<R>,
    writer: PktLineWriter<W>,
    service: Service,
    protocol: ProtocolVersion,
    server_caps: Capabilities,
    cached_refs: Option<Vec<RemoteRef>>,
    finished: bool,
}

impl<R: BufRead, W: Write> fmt::Debug for WireSession<R, W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WireSession")
            .field("service", &self.service)
            .field("protocol", &self.protocol)
            .field("finished", &self.finished)
            .finish()
    }
}

impl<R: BufRead, W: Write> WireSession<R, W> {
    /// Performs the initial server greeting / ref advertisement handshake.
    fn handshake(reader: R, writer: W, service: Service) -> Result<Self> {
        let mut pkt_reader = PktLineReader::new(reader);
        let pkt_writer = PktLineWriter::new(writer);

        let first = match pkt_reader.read_packet_opt()? {
            None => {
                return Err(Error::Connection(
                    "remote hung up unexpectedly during initial handshake".into(),
                ));
            }
            Some(Packet::Flush) => {
                // Empty v1 advertisement with no capability sentinel.
                return Ok(WireSession {
                    reader: pkt_reader,
                    writer: pkt_writer,
                    service,
                    protocol: ProtocolVersion::V1,
                    server_caps: Capabilities::new(),
                    cached_refs: Some(Vec::new()),
                    finished: false,
                });
            }
            Some(Packet::Data(d)) => d,
            Some(Packet::Delim | Packet::ResponseEnd) => {
                return Err(Error::Protocol(
                    "unexpected delim/response-end during initial handshake".into(),
                ));
            }
        };

        if let Ok(text) = std::str::from_utf8(strip_pkt_lf(&first)) {
            if let Some(err_msg) = text.strip_prefix("ERR ") {
                return Err(Error::Rejected(err_msg.trim().to_string()));
            }
        }

        let mut lines = vec![first];
        lines.extend(pkt_reader.read_until_flush()?);

        if service == Service::UploadPack && detect_greeting_version(&lines[0]) == ProtocolVersion::V2
        {
            let adv = parse_v2_advertisement(&lines)?;
            Ok(WireSession {
                reader: pkt_reader,
                writer: pkt_writer,
                service,
                protocol: ProtocolVersion::V2,
                server_caps: adv.capabilities,
                cached_refs: None,
                finished: false,
            })
        } else {
            let adv = parse_v1_advertisement(&lines)?;
            let refs = adv
                .refs
                .into_iter()
                .map(RemoteRef::from_advertised)
                .collect();
            Ok(WireSession {
                reader: pkt_reader,
                writer: pkt_writer,
                service,
                protocol: ProtocolVersion::V1,
                server_caps: adv.capabilities,
                cached_refs: Some(refs),
                finished: false,
            })
        }
    }

    fn refs(&mut self) -> Result<Vec<RemoteRef>> {
        if let Some(ref cached) = self.cached_refs {
            return Ok(cached.clone());
        }
        if self.protocol == ProtocolVersion::V2 && self.service == Service::UploadPack {
            let req = LsRefsRequest {
                peel: true,
                symrefs: true,
                unborn: self.server_caps.has_subfeature("ls-refs", "unborn"),
                ref_prefixes: Vec::new(),
            };
            let client_caps = build_v2_client_caps(&self.server_caps);
            write_ls_refs_request(&mut self.writer, &req, &client_caps)?;
            self.writer.flush()?;

            let resp_lines = self.reader.read_until_flush()?;
            if let Some(first) = resp_lines.first() {
                if let Ok(text) = std::str::from_utf8(strip_pkt_lf(first)) {
                    if let Some(err_msg) = text.strip_prefix("ERR ") {
                        return Err(Error::Rejected(err_msg.trim().to_string()));
                    }
                }
            }
            let adv_refs = parse_v2_ls_refs_response(&resp_lines)?;
            let refs: Vec<RemoteRef> = adv_refs
                .into_iter()
                .map(RemoteRef::from_advertised)
                .collect();
            self.cached_refs = Some(refs.clone());
            return Ok(refs);
        }

        Ok(Vec::new())
    }

    fn fetch_pack(&mut self, wants: &[ObjectId], haves: &[ObjectId]) -> Result<Vec<u8>> {
        self.fetch_pack_with_filter(wants, haves, None)
    }

    fn fetch_pack_with_filter(
        &mut self,
        wants: &[ObjectId],
        haves: &[ObjectId],
        filter: Option<&str>,
    ) -> Result<Vec<u8>> {
        if self.service != Service::UploadPack {
            return Err(Error::Protocol(
                "cannot fetch_pack on a receive-pack session".into(),
            ));
        }
        if self.finished {
            return Err(Error::Protocol("wire session has already finished".into()));
        }

        let filter = normalize_filter_spec(filter);

        if wants.is_empty() && self.cached_refs.is_none() {
            let _ = self.refs()?;
        }
        let effective_wants =
            resolve_effective_wants(wants, self.cached_refs.as_deref().unwrap_or(&[]));
        let dedup_haves = dedup_oids(haves);

        if effective_wants.is_empty() {
            if self.protocol == ProtocolVersion::V1 {
                self.writer.write_flush()?;
                self.writer.flush()?;
                self.finished = true;
            }
            return Ok(empty_pack_v2());
        }

        match self.protocol {
            ProtocolVersion::V2 => {
                write_v2_fetch_request(
                    &mut self.writer,
                    &self.server_caps,
                    &effective_wants,
                    &dedup_haves,
                    filter.as_deref(),
                )?;
                self.writer.flush()?;
                read_v2_fetch_response(&mut self.reader)
            }
            ProtocolVersion::V1 => {
                let res = self.fetch_pack_v1(&effective_wants, &dedup_haves, filter.as_deref());
                self.finished = true;
                res
            }
        }
    }

    fn fetch_pack_v1(
        &mut self,
        wants: &[ObjectId],
        haves: &[ObjectId],
        filter: Option<&str>,
    ) -> Result<Vec<u8>> {
        let mut client_caps = build_v1_upload_pack_client_caps(&self.server_caps, false);
        let filter_supported = self.server_caps.has("filter");
        if filter.is_some() && filter_supported {
            client_caps.push("filter");
        }
        let multi_ack_detailed = client_caps.has("multi_ack_detailed");
        let multi_ack = !multi_ack_detailed && client_caps.has("multi_ack");
        let use_sideband =
            client_caps.has("side-band-64k") || client_caps.has("side-band");
        let cap_str = client_caps.to_v1_string();

        for (idx, want) in wants.iter().enumerate() {
            if idx == 0 && !cap_str.is_empty() {
                self.writer
                    .write_text(&format!("want {} {}", want.to_hex(), cap_str))?;
            } else {
                self.writer.write_text(&format!("want {}", want.to_hex()))?;
            }
        }
        if let Some(spec) = filter {
            if filter_supported {
                self.writer.write_text(&format!("filter {spec}"))?;
            }
        }
        self.writer.write_flush()?;

        // Small `have` list (<= 32): send all haves + `done` in a single round-trip.
        if haves.len() <= V1_HAVE_BATCH_SIZE {
            let mut write_err = None;
            for have in haves {
                if let Err(e) = self.writer.write_text(&format!("have {}", have.to_hex())) {
                    write_err = Some(e);
                    break;
                }
            }
            if write_err.is_none() {
                if let Err(e) = self.writer.write_text("done") {
                    write_err = Some(e);
                }
            }
            if write_err.is_none() {
                if let Err(e) = self.writer.flush() {
                    write_err = Some(e);
                }
            }
            if let Some(err) = write_err {
                // Server may have sent an `ERR ...` packet and closed stdin (e.g. rejected want).
                if let Ok(Some(Packet::Data(raw))) = self.reader.read_packet_opt() {
                    if let Ok(line) = std::str::from_utf8(strip_pkt_lf(&raw)) {
                        if let Some(msg) = line.strip_prefix("ERR ") {
                            return Err(Error::Rejected(msg.trim().to_string()));
                        }
                    }
                }
                return Err(err);
            }
            return read_v1_upload_pack_after_done(&mut self.reader, use_sideband);
        }

        // Larger `have` list: stream in bounded batches so bidirectional pipes never fill up.
        let mut pack_already_started = false;
        'batches: for chunk in haves.chunks(V1_HAVE_BATCH_SIZE) {
            for have in chunk {
                self.writer.write_text(&format!("have {}", have.to_hex()))?;
            }
            self.writer.write_flush()?;
            self.writer.flush()?;

            let mut saw_ready = false;
            loop {
                match self.reader.read_packet()? {
                    Packet::Data(raw) => {
                        let line = std::str::from_utf8(strip_pkt_lf(&raw)).map_err(|_| {
                            Error::Protocol("non-UTF-8 v1 negotiation response".into())
                        })?;
                        if let Some(err_msg) = line.strip_prefix("ERR ") {
                            return Err(Error::Rejected(err_msg.trim().to_string()));
                        }
                        if line == "NAK" {
                            break;
                        }
                        if let Some(rest) = line.strip_prefix("ACK ") {
                            let mut parts = rest.split_ascii_whitespace();
                            let _oid = parts.next();
                            match parts.next() {
                                Some("common" | "continue") => continue,
                                Some("ready") => {
                                    saw_ready = true;
                                    continue;
                                }
                                None => {
                                    // Basic v1 server (no multi_ack) ended negotiation on first ACK.
                                    if !multi_ack_detailed && !multi_ack {
                                        pack_already_started = true;
                                        break 'batches;
                                    }
                                    return Err(Error::Protocol(
                                        "unexpected bare ACK before done with multi_ack".into(),
                                    ));
                                }
                                Some(other) => {
                                    return Err(Error::Protocol(format!(
                                        "unexpected ACK qualifier '{}'",
                                        other
                                    )));
                                }
                            }
                        }
                        return Err(Error::Protocol(format!(
                            "unexpected v1 negotiation line '{}'",
                            line
                        )));
                    }
                    Packet::Flush | Packet::Delim | Packet::ResponseEnd => {
                        return Err(Error::Protocol(
                            "unexpected control packet during v1 negotiation".into(),
                        ));
                    }
                }
            }

            if saw_ready {
                break;
            }
        }

        if pack_already_started {
            read_v1_pack_payload(&mut self.reader, use_sideband)
        } else {
            self.writer.write_text("done")?;
            self.writer.flush()?;
            read_v1_upload_pack_after_done(&mut self.reader, use_sideband)
        }
    }

    fn push_pack(
        &mut self,
        updates: &[(String, ObjectId, ObjectId)],
        pack: &[u8],
    ) -> Result<Vec<(String, String)>> {
        if self.service != Service::ReceivePack {
            return Err(Error::Protocol(
                "cannot push_pack on an upload-pack session".into(),
            ));
        }
        if self.finished {
            return Err(Error::Protocol("wire session has already finished".into()));
        }

        if updates.is_empty() {
            self.writer.write_flush()?;
            self.writer.flush()?;
            self.finished = true;
            return Ok(Vec::new());
        }

        let (report_status, use_sideband_64k) =
            write_receive_pack_request(&mut self.writer, &self.server_caps, updates, pack)?;
        self.writer.flush()?;

        let res = read_receive_pack_report(
            &mut self.reader,
            updates,
            report_status,
            use_sideband_64k,
        );
        self.finished = true;
        res
    }

    /// Sends a clean `0000` flush packet if the session is still open at a command boundary.
    fn send_shutdown_flush(&mut self) {
        if !self.finished {
            let _ = self.writer.write_flush();
            let _ = self.writer.flush();
            self.finished = true;
        }
    }
}

// ============================================================================
// In-Memory Bounded Duplex Pipe (Zero Subprocesses for LocalTransport)
// ============================================================================

struct PipeState {
    buf: VecDeque<u8>,
    writer_closed: bool,
    reader_closed: bool,
}

struct PipeReader {
    shared: Arc<(Mutex<PipeState>, Condvar)>,
}

struct PipeWriter {
    shared: Arc<(Mutex<PipeState>, Condvar)>,
}

fn memory_pipe() -> (PipeReader, PipeWriter) {
    let shared = Arc::new((
        Mutex::new(PipeState {
            buf: VecDeque::new(),
            writer_closed: false,
            reader_closed: false,
        }),
        Condvar::new(),
    ));
    (
        PipeReader {
            shared: Arc::clone(&shared),
        },
        PipeWriter { shared },
    )
}

impl Read for PipeReader {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        let (lock, cvar) = &*self.shared;
        let mut state = lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while state.buf.is_empty() && !state.writer_closed {
            state = cvar
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        if state.buf.is_empty() {
            return Ok(0);
        }
        let (first, second) = state.buf.as_slices();
        let take1 = first.len().min(dst.len());
        dst[..take1].copy_from_slice(&first[..take1]);
        let mut total = take1;
        if total < dst.len() && !second.is_empty() {
            let take2 = second.len().min(dst.len() - total);
            dst[total..total + take2].copy_from_slice(&second[..take2]);
            total += take2;
        }
        state.buf.drain(..total);
        cvar.notify_all();
        Ok(total)
    }
}

impl Drop for PipeReader {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.shared;
        let mut state = lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.reader_closed = true;
        cvar.notify_all();
    }
}

impl Write for PipeWriter {
    fn write(&mut self, src: &[u8]) -> io::Result<usize> {
        if src.is_empty() {
            return Ok(0);
        }
        let (lock, cvar) = &*self.shared;
        let mut state = lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while state.buf.len() >= DUPLEX_PIPE_CAPACITY && !state.reader_closed {
            state = cvar
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        if state.reader_closed {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "in-memory pipe reader closed",
            ));
        }
        let space = DUPLEX_PIPE_CAPACITY.saturating_sub(state.buf.len()).max(1);
        let n = src.len().min(space);
        state.buf.extend(&src[..n]);
        cvar.notify_all();
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for PipeWriter {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.shared;
        let mut state = lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.writer_closed = true;
        cvar.notify_all();
    }
}

// ============================================================================
// LocalTransport (In-Process Server Over DuplexPipe, Zero Subprocesses)
// ============================================================================

/// Resolves a local repository path (`<dir>`, `<dir>/.git`, `<dir>.git`) to `RepoPaths`.
fn resolve_local_repo(path: &Path) -> Result<RepoPaths> {
    // 1. `<dir>/.git` (non-bare working tree or linked gitfile)
    let dot_git = path.join(".git");
    if dot_git.is_dir() && is_git_directory(&dot_git) {
        return Ok(RepoPaths::from_git_dir(dot_git, Some(path.to_path_buf()))?);
    }
    if dot_git.is_file() {
        if let Ok(resolved) = parse_gitfile(&dot_git) {
            if is_git_directory(&resolved) {
                return Ok(RepoPaths::from_git_dir(resolved, Some(path.to_path_buf()))?);
            }
        }
    }

    // 2. `<dir>` itself is a git directory (bare repo or explicit `.../.git`)
    if is_git_directory(path) {
        return open_direct_git_dir(path);
    }

    // 3. `<dir>.git` fallback (e.g. `clone /path/to/repo` resolving `/path/to/repo.git`)
    let mut with_git = OsString::from(path.as_os_str());
    with_git.push(".git");
    let suffixed = PathBuf::from(with_git);
    if is_git_directory(&suffixed) {
        return open_direct_git_dir(&suffixed);
    }

    Err(Error::Connection(format!(
        "'{}' does not appear to be a git repository",
        path.display()
    )))
}

fn open_direct_git_dir(git_dir: &Path) -> Result<RepoPaths> {
    let common_dir = resolve_common_dir(git_dir).unwrap_or_else(|_| git_dir.to_path_buf());
    let is_dot_git_name = git_dir.file_name().and_then(|n| n.to_str()) == Some(".git");

    // Check explicit `core.bare` setting from the repo's local config if present.
    let cfg_bare = Config::load(&common_dir)
        .ok()
        .and_then(|cfg| cfg.get_bool("core.bare").and_then(|r| r.ok()));

    if is_dot_git_name && cfg_bare != Some(true) {
        let work_tree = git_dir.parent().map(|p| p.to_path_buf());
        return Ok(RepoPaths::from_git_dir(git_dir, work_tree)?);
    }

    let bare = cfg_bare.unwrap_or(true);
    Ok(RepoPaths::from_parts(git_dir, common_dir, None, bare))
}

struct LocalSession {
    service: Service,
    wire: Option<WireSession<BufReader<PipeReader>, PipeWriter>>,
    worker: Option<JoinHandle<Result<()>>>,
}

impl fmt::Debug for LocalSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalSession")
            .field("service", &self.service)
            .field("wire", &self.wire)
            .finish()
    }
}

impl LocalSession {
    fn close(mut self) -> Result<()> {
        if let Some(mut wire) = self.wire.take() {
            wire.send_shutdown_flush();
            drop(wire);
        }
        if let Some(handle) = self.worker.take() {
            match handle.join() {
                Ok(res) => return res,
                Err(_) => {
                    return Err(Error::Connection(
                        "in-process local server thread panicked".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

impl Drop for LocalSession {
    fn drop(&mut self) {
        if let Some(mut wire) = self.wire.take() {
            wire.send_shutdown_flush();
            drop(wire);
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Local path / `file://` transport: runs `server::upload_pack` and `server::receive_pack`
/// in-process over a bounded in-memory duplex pipe with zero subprocesses.
#[derive(Debug)]
pub struct LocalTransport {
    url: Url,
    repo: RepoPaths,
    preferred_protocol: ProtocolVersion,
    negotiated_protocol: ProtocolVersion,
    service_hint: Option<Service>,
    session: Option<LocalSession>,
}

impl LocalTransport {
    /// Connects to a local repository path (`Url::Local` or `Url::File`).
    pub fn connect(url: &Url) -> Result<Self> {
        Self::connect_inner(url, None, ProtocolVersion::V2)
    }

    /// Connects to a local repository path with an explicit protocol version preference.
    pub fn connect_with_protocol(url: &Url, protocol: ProtocolVersion) -> Result<Self> {
        Self::connect_inner(url, None, protocol)
    }

    /// Connects to a local repository path for a specific service and optional protocol version.
    pub fn connect_for_service(
        url: &Url,
        service: Service,
        protocol: Option<ProtocolVersion>,
    ) -> Result<Self> {
        let effective = match service {
            Service::ReceivePack => ProtocolVersion::V1,
            Service::UploadPack => protocol.unwrap_or_else(|| service.default_protocol()),
        };
        Self::connect_inner(url, Some(service), effective)
    }

    fn connect_inner(
        url: &Url,
        service_hint: Option<Service>,
        protocol: ProtocolVersion,
    ) -> Result<Self> {
        let raw_path = match url {
            Url::Local { path } | Url::File { path } => path,
            _ => {
                return Err(Error::BadUrl(format!(
                    "LocalTransport requires a local path or file:// URL, got {:?}",
                    url
                )));
            }
        };
        let repo = resolve_local_repo(Path::new(raw_path))?;
        Ok(LocalTransport {
            url: url.clone(),
            repo,
            preferred_protocol: protocol,
            negotiated_protocol: protocol,
            service_hint,
            session: None,
        })
    }

    fn close_session(&mut self) -> Result<()> {
        if let Some(session) = self.session.take() {
            session.close()?;
        }
        Ok(())
    }

    fn ensure_session(&mut self, service: Service) -> Result<&mut LocalSession> {
        let can_reuse = self.session.as_ref().is_some_and(|s| {
            s.service == service && s.wire.as_ref().is_some_and(|w| !w.finished)
        });
        if !can_reuse {
            let _ = self.close_session();
            let session = self.spawn_session(service)?;
            self.negotiated_protocol = session
                .wire
                .as_ref()
                .map(|w| w.protocol)
                .unwrap_or(self.preferred_protocol);
            self.session = Some(session);
        }
        Ok(self.session.as_mut().expect("session initialized"))
    }

    fn spawn_session(&self, service: Service) -> Result<LocalSession> {
        let (c2s_rx, c2s_tx) = memory_pipe();
        let (s2c_rx, mut s2c_tx) = memory_pipe();

        let repo = self.repo.clone();
        let protocol = match service {
            Service::UploadPack => self.preferred_protocol,
            Service::ReceivePack => ProtocolVersion::V1,
        };

        let worker = thread::spawn(move || -> Result<()> {
            let odb = Odb::open_repo(&repo)?;
            let refs = RefStore::open(&repo)?;
            let config = Config::load(repo.common_dir()).unwrap_or_default();
            let mut input = BufReader::new(c2s_rx);

            match service {
                Service::UploadPack => {
                    let allow_reachable = config
                        .get_bool("uploadpack.allowreachablesha1inwant")
                        .and_then(|r| r.ok())
                        .unwrap_or(false)
                        || config
                            .get_bool("uploadpack.allowanysha1inwant")
                            .and_then(|r| r.ok())
                            .unwrap_or(false);
                    let allow_filter = config
                        .get_bool("uploadpack.allowfilter")
                        .and_then(|r| r.ok())
                        .unwrap_or(false);
                    let opts = UploadPackOptions {
                        protocol_v2: protocol == ProtocolVersion::V2,
                        allow_reachable_sha1_in_want: allow_reachable,
                        allow_filter,
                        sideband: true,
                        ..UploadPackOptions::default()
                    };
                    upload_pack(&repo, &odb, &refs, &mut input, &mut s2c_tx, &opts)
                }
                Service::ReceivePack => {
                    let deny_deletes = config
                        .get_bool("receive.denydeletes")
                        .and_then(|r| r.ok())
                        .unwrap_or(false);
                    let deny_non_ff = config
                        .get_bool("receive.denynonfastforwards")
                        .and_then(|r| r.ok())
                        .unwrap_or(false);
                    let allow_update_current = match config.get("receive.denycurrentbranch") {
                        Some(v) => matches!(
                            v.to_ascii_lowercase().as_str(),
                            "ignore" | "false" | "warn"
                        ),
                        None => false,
                    };
                    let opts = ReceivePackOptions {
                        allow_delete: !deny_deletes,
                        allow_non_fast_forward: !deny_non_ff,
                        allow_update_current,
                        ..ReceivePackOptions::default()
                    };
                    receive_pack(&repo, &odb, &refs, &mut input, &mut s2c_tx, &opts)
                }
            }
        });

        let client_reader = BufReader::new(s2c_rx);
        match WireSession::handshake(client_reader, c2s_tx, service) {
            Ok(wire) => Ok(LocalSession {
                service,
                wire: Some(wire),
                worker: Some(worker),
            }),
            Err(client_err) => {
                // Join server thread to surface the underlying server error if any.
                if let Ok(Err(server_err)) = worker.join() {
                    return Err(server_err);
                }
                Err(client_err)
            }
        }
    }
}

impl Transport for LocalTransport {
    fn refs(&mut self) -> Result<Vec<RemoteRef>> {
        let service = self
            .session
            .as_ref()
            .filter(|s| s.wire.as_ref().is_some_and(|w| !w.finished))
            .map(|s| s.service)
            .or(self.service_hint)
            .unwrap_or(Service::UploadPack);

        let res = {
            let session = self.ensure_session(service)?;
            session
                .wire
                .as_mut()
                .expect("wire active")
                .refs()
        };

        if let Err(client_err) = res {
            if let Err(server_err) = self.close_session() {
                return Err(server_err);
            }
            return Err(client_err);
        }
        res
    }

    fn fetch_pack(&mut self, wants: &[ObjectId], haves: &[ObjectId]) -> Result<Vec<u8>> {
        self.fetch_pack_with_filter(wants, haves, None)
    }

    fn fetch_pack_with_filter(
        &mut self,
        wants: &[ObjectId],
        haves: &[ObjectId],
        filter: Option<&str>,
    ) -> Result<Vec<u8>> {
        let res = {
            let session = self.ensure_session(Service::UploadPack)?;
            session
                .wire
                .as_mut()
                .expect("wire active")
                .fetch_pack_with_filter(wants, haves, filter)
        };

        let should_close = self
            .session
            .as_ref()
            .and_then(|s| s.wire.as_ref())
            .is_none_or(|w| w.finished);

        match res {
            Ok(pack) => {
                if should_close {
                    self.close_session()?;
                }
                Ok(pack)
            }
            Err(client_err) => {
                let server_res = self.close_session();
                match (&client_err, server_res) {
                    (Error::Rejected(_), _) => Err(client_err),
                    (_, Err(server_err)) => Err(server_err),
                    _ => Err(client_err),
                }
            }
        }
    }

    fn push_pack(
        &mut self,
        updates: &[(String, ObjectId, ObjectId)],
        pack: &[u8],
    ) -> Result<Vec<(String, String)>> {
        let res = {
            let session = self.ensure_session(Service::ReceivePack)?;
            session
                .wire
                .as_mut()
                .expect("wire active")
                .push_pack(updates, pack)
        };

        let server_res = self.close_session();
        match res {
            Ok(statuses) => {
                server_res?;
                Ok(statuses)
            }
            Err(client_err) => match (&client_err, server_res) {
                (Error::Rejected(_), _) => Err(client_err),
                (_, Err(server_err)) => Err(server_err),
                _ => Err(client_err),
            },
        }
    }

    fn protocol_version(&self) -> ProtocolVersion {
        self.negotiated_protocol
    }
}

// ============================================================================
// Zero-Dep HTTP/1.1 Client & Smart HTTP v1/v2 Transport
// ============================================================================

/// Encodes `input` using standard RFC 4648 Base64 with `=` padding.
fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[derive(Debug)]
struct HttpResponse {
    status: u16,
    reason: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    final_parts: HttpUrlParts,
}

impl HttpResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .rev()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn is_chunked(&self) -> bool {
        self.headers.iter().any(|(k, v)| {
            k.eq_ignore_ascii_case("transfer-encoding")
                && v.split(',')
                    .any(|tok| tok.trim().eq_ignore_ascii_case("chunked"))
        })
    }

    fn content_length(&self) -> Result<Option<usize>> {
        let Some(val) = self.header("content-length") else {
            return Ok(None);
        };
        let n = val.trim().parse::<usize>().map_err(|_| {
            Error::Protocol(format!("invalid HTTP Content-Length '{}'", val.trim()))
        })?;
        Ok(Some(n))
    }
}

/// Reads a single CRLF/LF-terminated HTTP line as UTF-8 (stripping trailing `\r\n` or `\n`).
fn read_http_line<R: BufRead>(reader: &mut R) -> Result<Option<String>> {
    let mut buf = Vec::new();
    let n = reader.read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Ok(None);
    }
    if buf.ends_with(b"\n") {
        buf.pop();
        if buf.ends_with(b"\r") {
            buf.pop();
        }
    }
    let s = String::from_utf8(buf)
        .map_err(|_| Error::Protocol("non-UTF-8 HTTP header line".into()))?;
    Ok(Some(s))
}

fn parse_http_status_line(line: &str) -> Result<(u16, String)> {
    let mut parts = line.splitn(3, ' ');
    let version = parts
        .next()
        .ok_or_else(|| Error::Protocol(format!("malformed HTTP status line '{}'", line)))?;
    if !version.starts_with("HTTP/1.") {
        return Err(Error::Protocol(format!(
            "unsupported HTTP response version in '{}'",
            line
        )));
    }
    let code_str = parts
        .next()
        .ok_or_else(|| Error::Protocol(format!("missing HTTP status code in '{}'", line)))?;
    let code: u16 = code_str.parse().map_err(|_| {
        Error::Protocol(format!("invalid HTTP status code '{}' in '{}'", code_str, line))
    })?;
    let reason = parts.next().unwrap_or("").trim().to_string();
    Ok((code, reason))
}

fn decode_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let Some(size_line) = read_http_line(reader)? else {
            return Err(Error::Protocol(
                "unexpected EOF reading HTTP chunk size".into(),
            ));
        };
        let hex_part = size_line
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        if hex_part.is_empty() {
            return Err(Error::Protocol("empty HTTP chunk size line".into()));
        }
        let chunk_size = usize::from_str_radix(hex_part, 16).map_err(|_| {
            Error::Protocol(format!("invalid HTTP chunk size '{}'", hex_part))
        })?;
        if chunk_size == 0 {
            // Consume optional trailing headers until blank line.
            loop {
                match read_http_line(reader)? {
                    None => break,
                    Some(line) if line.is_empty() => break,
                    Some(_) => continue,
                }
            }
            break;
        }
        let start = out.len();
        out.resize(start + chunk_size, 0);
        reader.read_exact(&mut out[start..start + chunk_size])?;

        // Consume trailing `\r\n` (or `\n`) after chunk data.
        let Some(crlf) = read_http_line(reader)? else {
            return Err(Error::Protocol(
                "unexpected EOF after HTTP chunk payload".into(),
            ));
        };
        if !crlf.is_empty() {
            return Err(Error::Protocol(
                "missing CRLF terminator after HTTP chunk payload".into(),
            ));
        }
    }
    Ok(out)
}

/// Resolves an HTTP `Location` redirect target relative to `base`.
///
/// Strips Basic Auth credentials if the redirect changes host or port.
fn resolve_redirect_url(base: &HttpUrlParts, location: &str) -> Result<HttpUrlParts> {
    let loc = location.trim();
    if loc.is_empty() {
        return Err(Error::Protocol("empty HTTP redirect Location header".into()));
    }

    let mut target = if loc.contains("://") {
        HttpUrlParts::parse(loc)?
    } else if let Some(rest) = loc.strip_prefix("//") {
        HttpUrlParts::parse(&format!("{}://{}", base.scheme, rest))?
    } else if loc.starts_with('/') {
        let (path, query) = match loc.split_once('?') {
            Some((p, q)) => (p.to_string(), Some(q.to_string())),
            None => (loc.to_string(), None),
        };
        HttpUrlParts {
            scheme: base.scheme.clone(),
            user: base.user.clone(),
            password: base.password.clone(),
            host: base.host.clone(),
            port: base.port,
            explicit_port: base.explicit_port,
            path,
            query,
        }
    } else {
        // Relative path resolved against current directory segment.
        let dir = match base.path.rsplit_once('/') {
            Some((prefix, _)) => prefix,
            None => "",
        };
        let joined = format!("{}/{}", dir, loc);
        let (path, query) = match joined.split_once('?') {
            Some((p, q)) => (p.to_string(), Some(q.to_string())),
            None => (joined, None),
        };
        HttpUrlParts {
            scheme: base.scheme.clone(),
            user: base.user.clone(),
            password: base.password.clone(),
            host: base.host.clone(),
            port: base.port,
            explicit_port: base.explicit_port,
            path,
            query,
        }
    };

    if target.is_https() {
        return Err(Error::Unsupported(
            "https:// transport is not supported without TLS".into(),
        ));
    }

    // Preserve credentials only when staying on the exact same origin (host + port) and the
    // redirect URL did not supply its own credentials.
    let same_origin =
        target.host.eq_ignore_ascii_case(&base.host) && target.port == base.port;
    if same_origin && target.user.is_none() && target.password.is_none() {
        target.user = base.user.clone();
        target.password = base.password.clone();
    }

    Ok(target)
}

fn execute_http_request(
    initial_method: &str,
    initial_parts: &HttpUrlParts,
    extra_headers: &[(&str, &str)],
    body: &[u8],
) -> Result<HttpResponse> {
    let mut current_parts = initial_parts.clone();
    let mut method = initial_method;
    let mut req_body = body;

    for hop in 0..=MAX_HTTP_REDIRECTS {
        if current_parts.is_https() {
            return Err(Error::Unsupported(
                "https:// transport is not supported without TLS".into(),
            ));
        }

        let addr = current_parts.socket_addr_str();
        let mut stream = TcpStream::connect(&addr).map_err(|e| {
            Error::Connection(format!("failed to connect to {}: {}", addr, e))
        })?;

        // Build HTTP/1.1 request head.
        let mut head = String::new();
        head.push_str(&format!(
            "{} {} HTTP/1.1\r\n",
            method,
            current_parts.path_and_query()
        ));
        head.push_str(&format!("Host: {}\r\n", current_parts.host_header()));
        head.push_str(&format!("User-Agent: {}\r\n", HTTP_USER_AGENT));
        if let Some(userinfo) = current_parts.basic_auth_userinfo() {
            head.push_str(&format!(
                "Authorization: Basic {}\r\n",
                base64_encode(userinfo.as_bytes())
            ));
        }
        for (name, val) in extra_headers {
            head.push_str(&format!("{}: {}\r\n", name, val));
        }
        if method == "POST" || !req_body.is_empty() {
            head.push_str(&format!("Content-Length: {}\r\n", req_body.len()));
        }
        head.push_str("Connection: close\r\n\r\n");

        stream.write_all(head.as_bytes())?;
        if !req_body.is_empty() {
            stream.write_all(req_body)?;
        }
        stream.flush()?;

        let mut reader = BufReader::new(stream);

        // Read status line + headers, skipping any interim `1xx` responses (e.g. `100 Continue`).
        let (status, reason, headers) = loop {
            let Some(status_line) = read_http_line(&mut reader)? else {
                return Err(Error::Connection(format!(
                    "HTTP peer {} closed connection without response",
                    addr
                )));
            };
            let (code, reason) = parse_http_status_line(&status_line)?;
            let mut hdrs = Vec::new();
            loop {
                let Some(line) = read_http_line(&mut reader)? else {
                    return Err(Error::Connection(format!(
                        "HTTP peer {} closed connection while reading headers",
                        addr
                    )));
                };
                if line.is_empty() {
                    break;
                }
                if hdrs.len() >= MAX_HTTP_HEADERS {
                    return Err(Error::Protocol("too many HTTP response headers".into()));
                }
                if let Some((k, v)) = line.split_once(':') {
                    hdrs.push((k.trim().to_string(), v.trim().to_string()));
                } else {
                    return Err(Error::Protocol(format!(
                        "malformed HTTP response header '{}'",
                        line
                    )));
                }
            }
            if (100..200).contains(&code) {
                continue;
            }
            break (code, reason, hdrs);
        };

        let mut resp = HttpResponse {
            status,
            reason,
            headers,
            body: Vec::new(),
            final_parts: current_parts.clone(),
        };

        // Handle redirects (`301`, `302`, `303`, `307`, `308`).
        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            let Some(loc) = resp.header("location") else {
                return Err(Error::Protocol(format!(
                    "HTTP {} redirect missing Location header",
                    status
                )));
            };
            if hop == MAX_HTTP_REDIRECTS {
                return Err(Error::Connection(format!(
                    "too many HTTP redirects (exceeded {})",
                    MAX_HTTP_REDIRECTS
                )));
            }
            current_parts = resolve_redirect_url(&current_parts, loc)?;
            if status == 303 {
                method = "GET";
                req_body = &[];
            }
            continue;
        }

        // Decode response body according to framing headers.
        if resp.is_chunked() {
            resp.body = decode_chunked_body(&mut reader)?;
        } else if let Some(len) = resp.content_length()? {
            let mut buf = vec![0u8; len];
            reader.read_exact(&mut buf)?;
            resp.body = buf;
        } else {
            reader.read_to_end(&mut resp.body)?;
        }

        if (200..300).contains(&resp.status) {
            return Ok(resp);
        }

        let target_desc = format!(
            "{}://{}{}",
            current_parts.scheme,
            current_parts.host_header(),
            current_parts.path_and_query()
        );
        return match resp.status {
            401 | 403 => Err(Error::Rejected(format!(
                "HTTP {} {} for {}",
                resp.status, resp.reason, target_desc
            ))),
            404 => Err(Error::Rejected(format!(
                "HTTP 404 repository not found: {}",
                target_desc
            ))),
            code => Err(Error::Connection(format!(
                "HTTP {} {} from {}",
                code, resp.reason, target_desc
            ))),
        };
    }

    Err(Error::Connection("HTTP redirect loop terminated".into()))
}

/// Validates and strips the Smart HTTP `# service=git-<svc>\n` + `0000` preamble, returning
/// a `PktLineReader` positioned at the start of the actual v1 or v2 wire advertisement.
fn strip_smart_http_preamble<'a>(
    body: &'a [u8],
    content_type: Option<&str>,
    expected_service: &str,
) -> Result<(PktLineReader<Cursor<&'a [u8]>>, Option<Packet>)> {
    if let Some(ct) = content_type {
        let media_type = ct.split(';').next().unwrap_or("").trim();
        let expected_ct = format!("application/x-{}-advertisement", expected_service);
        if !media_type.is_empty()
            && !media_type.eq_ignore_ascii_case(&expected_ct)
            && !media_type.eq_ignore_ascii_case("application/octet-stream")
        {
            return Err(Error::Unsupported(format!(
                "dumb HTTP protocol is not supported (unexpected Content-Type '{}')",
                media_type
            )));
        }
    }

    if body.len() < 4 || !body[..4].iter().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::Unsupported(
            "dumb HTTP protocol is not supported (expected Smart HTTP pkt-line response)".into(),
        ));
    }

    let mut reader = PktLineReader::new(Cursor::new(body));
    let Some(first) = (match reader.read_packet_opt() {
        Ok(pkt) => pkt,
        Err(e) if e.is_unexpected_eof() => {
            return Err(Error::Unsupported(
                "dumb HTTP protocol is not supported (response is not valid Smart HTTP pkt-line)"
                    .into(),
            ));
        }
        Err(e) => return Err(e),
    }) else {
        return Err(Error::Protocol(
            "empty Smart HTTP /info/refs response".into(),
        ));
    };

    if let Packet::Data(ref data) = first {
        let trimmed = strip_pkt_lf(data);
        if let Some(svc) = trimmed.strip_prefix(b"# service=") {
            if svc != expected_service.as_bytes() {
                return Err(Error::Protocol(format!(
                    "Smart HTTP service preamble mismatch: expected '{}', got '{}'",
                    expected_service,
                    String::from_utf8_lossy(svc)
                )));
            }
            // Consume any additional `#` comment lines up to the terminating flush (`0000`).
            loop {
                match reader.read_packet()? {
                    Packet::Flush => break,
                    Packet::Data(comment) if comment.starts_with(b"#") => continue,
                    Packet::Data(other) => {
                        return Err(Error::Protocol(format!(
                            "unexpected packet {:?} before flush in Smart HTTP preamble",
                            String::from_utf8_lossy(&other)
                        )));
                    }
                    Packet::Delim | Packet::ResponseEnd => {
                        return Err(Error::Protocol(
                            "unexpected delim/response-end in Smart HTTP preamble".into(),
                        ));
                    }
                }
            }
            return Ok((reader, None));
        }
    }

    // No `# service=` preamble (e.g., direct pkt-line advertisement): pass `first` through.
    Ok((reader, Some(first)))
}

/// Smart HTTP v1/v2 transport over `std::net::TcpStream` (dumb HTTP is out of scope).
#[derive(Debug)]
pub struct HttpTransport {
    url: String,
    base_parts: HttpUrlParts,
    preferred_protocol: ProtocolVersion,
    negotiated_protocol: ProtocolVersion,
    service_hint: Option<Service>,
    discovered_service: Option<Service>,
    server_caps: Capabilities,
    cached_refs: Option<Vec<RemoteRef>>,
}

impl HttpTransport {
    /// Connects to an `http://` URL, optionally advertising protocol v2.
    ///
    /// Cleanly rejects `https://` when TLS is unavailable (`Error::Unsupported`).
    pub fn connect(url: &str, protocol: ProtocolVersion) -> Result<Self> {
        Self::connect_inner(url, None, protocol)
    }

    /// Connects to an `http://` URL targeting a specific service (`UploadPack` or `ReceivePack`).
    pub fn connect_for_service(
        url: &str,
        service: Service,
        protocol: Option<ProtocolVersion>,
    ) -> Result<Self> {
        let effective = match service {
            Service::ReceivePack => ProtocolVersion::V1,
            Service::UploadPack => protocol.unwrap_or_else(|| service.default_protocol()),
        };
        Self::connect_inner(url, Some(service), effective)
    }

    fn connect_inner(
        url: &str,
        service_hint: Option<Service>,
        protocol: ProtocolVersion,
    ) -> Result<Self> {
        let parts = HttpUrlParts::parse(url)?;
        if parts.is_https() {
            return Err(Error::Unsupported(
                "https:// transport is not supported without TLS".into(),
            ));
        }
        Ok(HttpTransport {
            url: url.to_string(),
            base_parts: parts,
            preferred_protocol: protocol,
            negotiated_protocol: protocol,
            service_hint,
            discovered_service: None,
            server_caps: Capabilities::new(),
            cached_refs: None,
        })
    }

    fn info_refs_url(&self, service: Service) -> HttpUrlParts {
        let base_path = self.base_parts.path_without_trailing_slashes();
        let path = format!("{}/info/refs", base_path);
        let svc_param = format!("service={}", service.as_git_service());
        let query = match &self.base_parts.query {
            Some(q) if !q.is_empty() => Some(format!("{}&{}", q, svc_param)),
            _ => Some(svc_param),
        };
        HttpUrlParts {
            scheme: self.base_parts.scheme.clone(),
            user: self.base_parts.user.clone(),
            password: self.base_parts.password.clone(),
            host: self.base_parts.host.clone(),
            port: self.base_parts.port,
            explicit_port: self.base_parts.explicit_port,
            path,
            query,
        }
    }

    fn service_post_url(&self, service: Service) -> HttpUrlParts {
        let base_path = self.base_parts.path_without_trailing_slashes();
        let path = format!("{}/{}", base_path, service.as_git_service());
        HttpUrlParts {
            scheme: self.base_parts.scheme.clone(),
            user: self.base_parts.user.clone(),
            password: self.base_parts.password.clone(),
            host: self.base_parts.host.clone(),
            port: self.base_parts.port,
            explicit_port: self.base_parts.explicit_port,
            path,
            query: self.base_parts.query.clone(),
        }
    }

    /// Updates `self.base_parts` if a `GET /info/refs` request followed a redirect to a new
    /// repository base URL.
    fn update_base_from_info_refs_redirect(&mut self, final_parts: &HttpUrlParts) {
        if let Some(stripped_path) = final_parts.path.strip_suffix("/info/refs") {
            let new_path = if stripped_path.is_empty() {
                "/".to_string()
            } else {
                stripped_path.to_string()
            };
            let filtered_query = final_parts.query.as_deref().and_then(|q| {
                let kept: Vec<&str> = q
                    .split('&')
                    .filter(|p| !p.starts_with("service="))
                    .collect();
                if kept.is_empty() {
                    None
                } else {
                    Some(kept.join("&"))
                }
            });
            self.base_parts = HttpUrlParts {
                scheme: final_parts.scheme.clone(),
                user: final_parts.user.clone(),
                password: final_parts.password.clone(),
                host: final_parts.host.clone(),
                port: final_parts.port,
                explicit_port: final_parts.explicit_port,
                path: new_path,
                query: filtered_query,
            };
        }
    }

    fn discover(&mut self, service: Service) -> Result<Vec<RemoteRef>> {
        let req_parts = self.info_refs_url(service);
        let accept = format!("application/x-{}-advertisement", service.as_git_service());
        let mut headers: Vec<(&str, &str)> = vec![("Accept", &accept)];
        let request_v2 =
            service == Service::UploadPack && self.preferred_protocol == ProtocolVersion::V2;
        if request_v2 {
            headers.push(("Git-Protocol", ProtocolVersion::V2.header_value()));
        }

        let resp = execute_http_request("GET", &req_parts, &headers, &[])?;
        self.update_base_from_info_refs_redirect(&resp.final_parts);

        let (mut reader, peeked) = strip_smart_http_preamble(
            &resp.body,
            resp.header("content-type"),
            service.as_git_service(),
        )?;

        let first = match peeked {
            Some(pkt) => Some(pkt),
            None => reader.read_packet_opt()?,
        };

        let first_data = match first {
            None | Some(Packet::Flush) => {
                self.negotiated_protocol = ProtocolVersion::V1;
                self.server_caps = Capabilities::new();
                self.cached_refs = Some(Vec::new());
                self.discovered_service = Some(service);
                return Ok(Vec::new());
            }
            Some(Packet::Data(d)) => d,
            Some(Packet::Delim | Packet::ResponseEnd) => {
                return Err(Error::Protocol(
                    "unexpected delim/response-end in Smart HTTP advertisement".into(),
                ));
            }
        };

        if let Ok(text) = std::str::from_utf8(strip_pkt_lf(&first_data)) {
            if let Some(err_msg) = text.strip_prefix("ERR ") {
                return Err(Error::Rejected(err_msg.trim().to_string()));
            }
        }

        let mut lines = vec![first_data];
        lines.extend(reader.read_until_flush()?);

        if service == Service::UploadPack && detect_greeting_version(&lines[0]) == ProtocolVersion::V2
        {
            let adv = parse_v2_advertisement(&lines)?;
            self.negotiated_protocol = ProtocolVersion::V2;
            self.server_caps = adv.capabilities;
            self.discovered_service = Some(service);

            let refs = self.http_v2_ls_refs()?;
            self.cached_refs = Some(refs.clone());
            Ok(refs)
        } else {
            let adv = parse_v1_advertisement(&lines)?;
            let refs: Vec<RemoteRef> = adv
                .refs
                .into_iter()
                .map(RemoteRef::from_advertised)
                .collect();
            self.negotiated_protocol = ProtocolVersion::V1;
            self.server_caps = adv.capabilities;
            self.cached_refs = Some(refs.clone());
            self.discovered_service = Some(service);
            Ok(refs)
        }
    }

    fn http_v2_ls_refs(&self) -> Result<Vec<RemoteRef>> {
        let req = LsRefsRequest {
            peel: true,
            symrefs: true,
            unborn: self.server_caps.has_subfeature("ls-refs", "unborn"),
            ref_prefixes: Vec::new(),
        };
        let client_caps = build_v2_client_caps(&self.server_caps);
        let mut req_body = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req_body);
            write_ls_refs_request(&mut w, &req, &client_caps)?;
        }

        let post_parts = self.service_post_url(Service::UploadPack);
        let headers = [
            ("Content-Type", "application/x-git-upload-pack-request"),
            ("Accept", "application/x-git-upload-pack-result"),
            ("Git-Protocol", ProtocolVersion::V2.header_value()),
        ];
        let resp = execute_http_request("POST", &post_parts, &headers, &req_body)?;

        let mut reader = PktLineReader::new(Cursor::new(resp.body.as_slice()));
        let resp_lines = reader.read_until_flush()?;
        if let Some(first) = resp_lines.first() {
            if let Ok(text) = std::str::from_utf8(strip_pkt_lf(first)) {
                if let Some(err_msg) = text.strip_prefix("ERR ") {
                    return Err(Error::Rejected(err_msg.trim().to_string()));
                }
            }
        }
        let adv_refs = parse_v2_ls_refs_response(&resp_lines)?;
        Ok(adv_refs
            .into_iter()
            .map(RemoteRef::from_advertised)
            .collect())
    }
}

impl Transport for HttpTransport {
    fn refs(&mut self) -> Result<Vec<RemoteRef>> {
        let _ = &self.url;
        let service = self.service_hint.unwrap_or(Service::UploadPack);
        self.discover(service)
    }

    fn fetch_pack(&mut self, wants: &[ObjectId], haves: &[ObjectId]) -> Result<Vec<u8>> {
        self.fetch_pack_with_filter(wants, haves, None)
    }

    fn fetch_pack_with_filter(
        &mut self,
        wants: &[ObjectId],
        haves: &[ObjectId],
        filter: Option<&str>,
    ) -> Result<Vec<u8>> {
        if self.discovered_service != Some(Service::UploadPack) {
            self.discover(Service::UploadPack)?;
        }

        let filter = normalize_filter_spec(filter);
        let effective_wants =
            resolve_effective_wants(wants, self.cached_refs.as_deref().unwrap_or(&[]));
        let dedup_haves = dedup_oids(haves);

        if effective_wants.is_empty() {
            return Ok(empty_pack_v2());
        }

        let post_parts = self.service_post_url(Service::UploadPack);

        match self.negotiated_protocol {
            ProtocolVersion::V2 => {
                let mut req_body = Vec::new();
                {
                    let mut w = PktLineWriter::new(&mut req_body);
                    write_v2_fetch_request(
                        &mut w,
                        &self.server_caps,
                        &effective_wants,
                        &dedup_haves,
                        filter.as_deref(),
                    )?;
                }
                let headers = [
                    ("Content-Type", "application/x-git-upload-pack-request"),
                    ("Accept", "application/x-git-upload-pack-result"),
                    ("Git-Protocol", ProtocolVersion::V2.header_value()),
                ];
                let resp = execute_http_request("POST", &post_parts, &headers, &req_body)?;
                let mut reader = PktLineReader::new(Cursor::new(resp.body.as_slice()));
                read_v2_fetch_response(&mut reader)
            }
            ProtocolVersion::V1 => {
                let mut client_caps = build_v1_upload_pack_client_caps(&self.server_caps, true);
                let filter_supported = self.server_caps.has("filter");
                if filter.is_some() && filter_supported {
                    client_caps.push("filter");
                }
                let use_sideband =
                    client_caps.has("side-band-64k") || client_caps.has("side-band");
                let cap_str = client_caps.to_v1_string();

                let mut req_body = Vec::new();
                {
                    let mut w = PktLineWriter::new(&mut req_body);
                    for (idx, want) in effective_wants.iter().enumerate() {
                        if idx == 0 && !cap_str.is_empty() {
                            w.write_text(&format!("want {} {}", want.to_hex(), cap_str))?;
                        } else {
                            w.write_text(&format!("want {}", want.to_hex()))?;
                        }
                    }
                    if let Some(spec) = filter.as_deref() {
                        if filter_supported {
                            w.write_text(&format!("filter {spec}"))?;
                        }
                    }
                    w.write_flush()?;
                    for have in &dedup_haves {
                        w.write_text(&format!("have {}", have.to_hex()))?;
                    }
                    w.write_text("done")?;
                }

                let headers = [
                    ("Content-Type", "application/x-git-upload-pack-request"),
                    ("Accept", "application/x-git-upload-pack-result"),
                ];
                let resp = execute_http_request("POST", &post_parts, &headers, &req_body)?;
                let mut reader = PktLineReader::new(Cursor::new(resp.body.as_slice()));
                read_v1_upload_pack_after_done(&mut reader, use_sideband)
            }
        }
    }

    fn push_pack(
        &mut self,
        updates: &[(String, ObjectId, ObjectId)],
        pack: &[u8],
    ) -> Result<Vec<(String, String)>> {
        if self.discovered_service != Some(Service::ReceivePack) {
            self.discover(Service::ReceivePack)?;
        }
        if updates.is_empty() {
            return Ok(Vec::new());
        }

        let mut req_body = Vec::new();
        let (report_status, use_sideband_64k) = {
            let mut w = PktLineWriter::new(&mut req_body);
            write_receive_pack_request(&mut w, &self.server_caps, updates, pack)?
        };

        let post_parts = self.service_post_url(Service::ReceivePack);
        let headers = [
            ("Content-Type", "application/x-git-receive-pack-request"),
            ("Accept", "application/x-git-receive-pack-result"),
        ];
        let resp = execute_http_request("POST", &post_parts, &headers, &req_body)?;

        let mut reader = PktLineReader::new(Cursor::new(resp.body.as_slice()));
        read_receive_pack_report(&mut reader, updates, report_status, use_sideband_64k)
    }

    fn protocol_version(&self) -> ProtocolVersion {
        self.negotiated_protocol
    }
}

// ============================================================================
// SshTransport (Wires crate::ssh::SshChild to Shared Bidirectional WireSession)
// ============================================================================

struct SshSession {
    service: Service,
    wire: Option<WireSession<BufReader<ChildStdout>, ChildStdin>>,
    child: Option<SshChild>,
}

impl fmt::Debug for SshSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SshSession")
            .field("service", &self.service)
            .field("wire", &self.wire)
            .finish()
    }
}

impl SshSession {
    fn close(mut self, check_exit: bool) -> Result<()> {
        if let Some(mut wire) = self.wire.take() {
            wire.send_shutdown_flush();
            drop(wire);
        }
        if let Some(child) = self.child.take() {
            if check_exit {
                return child.finish();
            }
            drop(child);
        }
        Ok(())
    }
}

impl Drop for SshSession {
    fn drop(&mut self) {
        if let Some(mut wire) = self.wire.take() {
            wire.send_shutdown_flush();
            drop(wire);
        }
        let _ = self.child.take();
    }
}

/// SSH transport (`ssh://` and SCP-style `[user@]host:path`) delegating process execution
/// exclusively to [`crate::ssh`].
#[derive(Debug)]
pub struct SshTransport {
    url: Url,
    service: Service,
    preferred_protocol: ProtocolVersion,
    negotiated_protocol: ProtocolVersion,
    config_ssh_command: Option<String>,
    invocation: SshInvocation,
    custom_invocation: bool,
    session: Option<SshSession>,
}

impl SshTransport {
    /// Connects to an `ssh://` or SCP-style URL for `service` using `GIT_SSH_COMMAND` /
    /// `GIT_SSH` / `/usr/bin/ssh`.
    pub fn connect(
        url: &Url,
        service: Service,
        protocol: Option<ProtocolVersion>,
    ) -> Result<Self> {
        Self::connect_with_config(url, service, protocol, None)
    }

    /// Connects to an `ssh://` or SCP-style URL, honoring an optional `core.sshCommand` config
    /// value below `GIT_SSH_COMMAND`.
    pub fn connect_with_config(
        url: &Url,
        service: Service,
        protocol: Option<ProtocolVersion>,
        config_ssh_command: Option<&str>,
    ) -> Result<Self> {
        let inv = build_invocation_from_env(url, service.as_short_name(), config_ssh_command)?;
        let effective_proto = match service {
            Service::ReceivePack => ProtocolVersion::V1,
            Service::UploadPack => protocol.unwrap_or_else(|| service.default_protocol()),
        };
        Ok(SshTransport {
            url: url.clone(),
            service,
            preferred_protocol: effective_proto,
            negotiated_protocol: effective_proto,
            config_ssh_command: config_ssh_command.map(str::to_string),
            invocation: inv,
            custom_invocation: false,
            session: None,
        })
    }

    /// Connects using a pre-built [`SshInvocation`] (useful for deterministic testing or
    /// custom SSH command overrides).
    pub fn connect_with_invocation(
        url: &Url,
        service: Service,
        protocol: Option<ProtocolVersion>,
        invocation: SshInvocation,
    ) -> Result<Self> {
        if !url.is_ssh() {
            return Err(Error::BadUrl(
                "SshTransport requires an ssh:// or SCP-style URL".into(),
            ));
        }
        let effective_proto = match service {
            Service::ReceivePack => ProtocolVersion::V1,
            Service::UploadPack => protocol.unwrap_or_else(|| service.default_protocol()),
        };
        Ok(SshTransport {
            url: url.clone(),
            service,
            preferred_protocol: effective_proto,
            negotiated_protocol: effective_proto,
            config_ssh_command: None,
            invocation,
            custom_invocation: true,
            session: None,
        })
    }

    /// Returns the resolved SSH invocation for this transport.
    pub fn invocation(&self) -> &SshInvocation {
        &self.invocation
    }

    fn close_session(&mut self, check_exit: bool) -> Result<()> {
        if let Some(session) = self.session.take() {
            session.close(check_exit)?;
        }
        Ok(())
    }

    fn ensure_session(&mut self, service: Service) -> Result<&mut SshSession> {
        let can_reuse = self.session.as_ref().is_some_and(|s| {
            s.service == service && s.wire.as_ref().is_some_and(|w| !w.finished)
        });
        if !can_reuse {
            let _ = self.close_session(false);
            let inv = if service == self.service {
                self.invocation.clone()
            } else if self.custom_invocation {
                return Err(Error::Protocol(format!(
                    "SSH transport was configured with a custom invocation for {}, cannot run {}",
                    self.service.as_git_service(),
                    service.as_git_service()
                )));
            } else {
                build_invocation_from_env(
                    &self.url,
                    service.as_short_name(),
                    self.config_ssh_command.as_deref(),
                )?
            };

            let proto = match service {
                Service::UploadPack => self.preferred_protocol,
                Service::ReceivePack => ProtocolVersion::V1,
            };

            let mut child = SshChild::spawn(&inv, Some(proto))?;
            let (reader, writer) = child
                .take_io()
                .ok_or_else(|| Error::Connection("failed to take SSH child I/O pipes".into()))?;

            let wire = match WireSession::handshake(reader, writer, service) {
                Ok(w) => w,
                Err(wire_err) => {
                    // Close pipes and collect SSH stderr diagnostics if child exited non-zero.
                    if let Err(ssh_err) = child.finish() {
                        return Err(ssh_err);
                    }
                    return Err(wire_err);
                }
            };

            self.negotiated_protocol = wire.protocol;
            self.session = Some(SshSession {
                service,
                wire: Some(wire),
                child: Some(child),
            });
        }
        Ok(self.session.as_mut().expect("SSH session initialized"))
    }
}

impl Transport for SshTransport {
    fn refs(&mut self) -> Result<Vec<RemoteRef>> {
        let service = self
            .session
            .as_ref()
            .filter(|s| s.wire.as_ref().is_some_and(|w| !w.finished))
            .map(|s| s.service)
            .unwrap_or(self.service);

        let res = {
            let session = self.ensure_session(service)?;
            session.wire.as_mut().expect("wire active").refs()
        };

        if let Err(wire_err) = res {
            if let Err(ssh_err) = self.close_session(true) {
                return Err(ssh_err);
            }
            return Err(wire_err);
        }
        res
    }

    fn fetch_pack(&mut self, wants: &[ObjectId], haves: &[ObjectId]) -> Result<Vec<u8>> {
        self.fetch_pack_with_filter(wants, haves, None)
    }

    fn fetch_pack_with_filter(
        &mut self,
        wants: &[ObjectId],
        haves: &[ObjectId],
        filter: Option<&str>,
    ) -> Result<Vec<u8>> {
        let res = {
            let session = self.ensure_session(Service::UploadPack)?;
            session
                .wire
                .as_mut()
                .expect("wire active")
                .fetch_pack_with_filter(wants, haves, filter)
        };

        let should_close = self
            .session
            .as_ref()
            .and_then(|s| s.wire.as_ref())
            .is_none_or(|w| w.finished);

        match res {
            Ok(pack) => {
                if should_close {
                    self.close_session(true)?;
                }
                Ok(pack)
            }
            Err(wire_err) => {
                let close_res = self.close_session(true);
                match (&wire_err, close_res) {
                    (Error::Rejected(_), _) => Err(wire_err),
                    (_, Err(ssh_err)) => Err(ssh_err),
                    _ => Err(wire_err),
                }
            }
        }
    }

    fn push_pack(
        &mut self,
        updates: &[(String, ObjectId, ObjectId)],
        pack: &[u8],
    ) -> Result<Vec<(String, String)>> {
        let res = {
            let session = self.ensure_session(Service::ReceivePack)?;
            session
                .wire
                .as_mut()
                .expect("wire active")
                .push_pack(updates, pack)
        };

        let close_res = self.close_session(true);
        match res {
            Ok(statuses) => {
                close_res?;
                Ok(statuses)
            }
            Err(wire_err) => match (&wire_err, close_res) {
                (Error::Rejected(_), _) => Err(wire_err),
                (_, Err(ssh_err)) => Err(ssh_err),
                _ => Err(wire_err),
            },
        }
    }

    fn protocol_version(&self) -> ProtocolVersion {
        self.negotiated_protocol
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pktline::SidebandWriter;
    use crate::server::{build_pack_bytes, collect_objects_to_send, ingest_pack_bytes};
    use crate::ssh::build_invocation;
    use crate::url::parse_url;
    use rgit_object::{Commit, FileMode, ObjectKind, Signature, Tag, Timestamp, Tree, TreeEntry};
    use rgit_odb_pack::{fsck, index_pack, FsckOptions, IndexPackOptions};
    use rgit_refs_config::RefName;
    use std::fs;
    use std::net::TcpListener;
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(label: &str) -> Self {
            let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "rgit-transports-test-{}-{}-{}",
                label,
                std::process::id(),
                n
            ));
            fs::create_dir_all(&dir).expect("create test temp dir");
            TestDir(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn init_repo(dir: &Path, bare: bool) -> RepoPaths {
        let git_dir = if bare { dir.to_path_buf() } else { dir.join(".git") };
        fs::create_dir_all(git_dir.join("objects").join("pack")).unwrap();
        fs::create_dir_all(git_dir.join("objects").join("info")).unwrap();
        fs::create_dir_all(git_dir.join("refs").join("heads")).unwrap();
        fs::create_dir_all(git_dir.join("refs").join("tags")).unwrap();
        fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();
        let cfg = format!(
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = {}\n",
            bare
        );
        fs::write(git_dir.join("config"), cfg).unwrap();
        if bare {
            RepoPaths::from_parts(&git_dir, &git_dir, None, true)
        } else {
            RepoPaths::from_git_dir(&git_dir, Some(dir.to_path_buf())).unwrap()
        }
    }

    fn test_sig(ts: i64) -> Signature {
        Signature::new("Test Author", "test@example.com", Timestamp::new(ts, 0))
    }

    fn write_blob(odb: &Odb, content: &[u8]) -> ObjectId {
        odb.loose().write(ObjectKind::Blob, content).unwrap()
    }

    fn write_tree(odb: &Odb, files: &[(&str, ObjectId)]) -> ObjectId {
        let mut tree = Tree::new();
        for (name, id) in files {
            tree.insert(TreeEntry::new(
                FileMode::Regular,
                name.as_bytes().to_vec(),
                *id,
            ));
        }
        odb.loose().write(ObjectKind::Tree, &tree.serialize()).unwrap()
    }

    fn write_commit(
        odb: &Odb,
        tree: ObjectId,
        parents: Vec<ObjectId>,
        msg: &str,
        ts: i64,
    ) -> ObjectId {
        let sig = test_sig(ts);
        let commit = Commit::new(tree, parents, sig.clone(), sig, Vec::new(), msg);
        odb.loose()
            .write(ObjectKind::Commit, &commit.serialize())
            .unwrap()
    }

    fn write_annotated_tag(odb: &Odb, target: ObjectId, name: &str, ts: i64) -> ObjectId {
        let tag = Tag::new(
            target,
            ObjectKind::Commit,
            name,
            Some(test_sig(ts)),
            format!("release {}\n", name),
        );
        odb.loose().write(ObjectKind::Tag, &tag.serialize()).unwrap()
    }

    struct SampleRepo {
        repo: RepoPaths,
        c1: ObjectId,
        c2: ObjectId,
        c3: ObjectId,
        tag_oid: ObjectId,
    }

    fn populate_sample_repo(dir: &Path, bare: bool) -> SampleRepo {
        let repo = init_repo(dir, bare);
        let odb = Odb::open_repo(&repo).unwrap();
        let refs = RefStore::open(&repo).unwrap();

        let b1 = write_blob(&odb, b"hello world\n");
        let t1 = write_tree(&odb, &[("README.md", b1)]);
        let c1 = write_commit(&odb, t1, vec![], "initial commit\n", 1_700_000_001);

        let b2 = write_blob(&odb, b"hello world\nsecond line\n");
        let b_lib = write_blob(&odb, b"pub fn answer() -> u32 { 42 }\n");
        let t2 = write_tree(&odb, &[("README.md", b2), ("lib.rs", b_lib)]);
        let c2 = write_commit(&odb, t2, vec![c1], "add lib.rs\n", 1_700_000_002);

        let b3 = write_blob(&odb, b"feature branch content\n");
        let t3 = write_tree(&odb, &[("README.md", b1), ("feat.txt", b3)]);
        let c3 = write_commit(&odb, t3, vec![c1], "feature work\n", 1_700_000_003);

        let tag_oid = write_annotated_tag(&odb, c2, "v1.0", 1_700_000_004);

        let main_ref = RefName::new("refs/heads/main").unwrap();
        let feat_ref = RefName::new("refs/heads/feature").unwrap();
        let tag_ref = RefName::new("refs/tags/v1.0").unwrap();
        refs.update(&main_ref, &c2, None, None).unwrap();
        refs.update(&feat_ref, &c3, None, None).unwrap();
        refs.update(&tag_ref, &tag_oid, None, None).unwrap();

        SampleRepo {
            repo,
            c1,
            c2,
            c3,
            tag_oid,
        }
    }

    /// Validates a transferred packfile with `rgit_odb_pack::index_pack` AND installs it into
    /// a fresh repo (optionally seeded with `base_pack` for incremental fetches) and runs
    /// `rgit_odb_pack::fsck` to assert 0 problems.
    fn assert_pack_valid_and_fsck_clean(
        pack_bytes: &[u8],
        expected_oids: &[ObjectId],
        base_pack: Option<&[u8]>,
    ) {
        let scratch = TestDir::new("verify-pack");
        let verify_repo = init_repo(scratch.path(), true);
        let pack_dir = verify_repo.object_dir().join("pack");

        let pack_path = pack_dir.join("transferred.pack");
        fs::write(&pack_path, pack_bytes).unwrap();
        let idx_path = index_pack(
            &pack_path,
            &IndexPackOptions {
                verify_only: false,
                install: true,
                keep_pack: false,
            },
        )
        .expect("index_pack must succeed on transferred pack");
        assert!(idx_path.is_file());

        if let Some(base) = base_pack {
            let base_path = pack_dir.join("base.pack");
            fs::write(&base_path, base).unwrap();
            let _ = index_pack(
                &base_path,
                &IndexPackOptions {
                    verify_only: false,
                    install: true,
                    keep_pack: false,
                },
            )
            .expect("index_pack on base pack");
        }

        let odb = Odb::open_repo(&verify_repo).unwrap();
        let refs = RefStore::open(&verify_repo).unwrap();
        for (idx, oid) in expected_oids.iter().enumerate() {
            assert!(
                odb.exists(oid).unwrap(),
                "expected object {} missing from indexed pack",
                oid.to_hex()
            );
            let r = RefName::new(&format!("refs/heads/check-{}", idx)).unwrap();
            refs.update(&r, oid, None, None).unwrap();
        }
        let report = fsck(&verify_repo, &odb, &refs, &FsckOptions::default()).unwrap();
        assert!(
            report.is_clean(),
            "fsck reported problems: {:?}",
            report.problems
        );
    }

    fn build_base_pack(repo: &RepoPaths, tip: ObjectId) -> Vec<u8> {
        let odb = Odb::open_repo(repo).unwrap();
        build_pack_bytes(
            &odb,
            &collect_objects_to_send(&odb, &[tip], &[]).unwrap(),
            true,
        )
        .unwrap()
    }

    fn assert_repo_fsck_clean(repo: &RepoPaths) {
        let odb = Odb::open_repo(repo).unwrap();
        let refs = RefStore::open(repo).unwrap();
        let report = fsck(repo, &odb, &refs, &FsckOptions::default()).unwrap();
        assert!(
            report.is_clean(),
            "repo fsck reported problems: {:?}",
            report.problems
        );
    }

    #[test]
    fn v2_fetch_request_emits_only_normalized_advertised_filter() {
        let oid = ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap();
        let mut server_caps = Capabilities::new();
        server_caps.push_kv("fetch", "wait-for-done filter");

        let mut buf = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut buf);
            write_v2_fetch_request(
                &mut w,
                &server_caps,
                &[oid],
                &[],
                Some("blob:limit=1k"),
            )
            .unwrap();
        }
        let mut r = PktLineReader::new(Cursor::new(buf));
        let mut texts = Vec::new();
        loop {
            match r.read_packet().unwrap() {
                Packet::Data(line) => {
                    texts.push(String::from_utf8(strip_pkt_lf(&line).to_vec()).unwrap())
                }
                Packet::Delim => {}
                Packet::Flush => break,
                Packet::ResponseEnd => panic!("unexpected response-end"),
            }
        }
        assert!(texts.iter().any(|line| line == "filter blob:limit=1024"));
        assert!(!texts.iter().any(|line| line.contains("1k")));

        // A server that does not advertise the feature must not receive a filter line.
        let mut buf = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut buf);
            write_v2_fetch_request(&mut w, &Capabilities::new(), &[oid], &[], Some("blob:none"))
                .unwrap();
        }
        let mut r = PktLineReader::new(Cursor::new(buf));
        loop {
            match r.read_packet().unwrap() {
                Packet::Data(line) => assert!(
                    !std::str::from_utf8(strip_pkt_lf(&line))
                        .map(|text| text.starts_with("filter "))
                        .unwrap_or(false)
                ),
                Packet::Delim => {}
                Packet::Flush => break,
                Packet::ResponseEnd => panic!("unexpected response-end"),
            }
        }
    }

    // ------------------------------------------------------------------------
    // 1. Base64 RFC 4648 & Dispatch / HTTPS Rejection Tests
    // ------------------------------------------------------------------------

    #[test]
    fn base64_encode_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(
            base64_encode(b"Aladdin:open sesame"),
            "QWxhZGRpbjpvcGVuIHNlc2FtZQ=="
        );
    }

    #[test]
    fn connect_and_connect_for_service_dispatch_all_schemes_and_reject_https() {
        let tmp = TestDir::new("dispatch");
        let bare_dir = tmp.path().join("repo.git");
        let _ = init_repo(&bare_dir, true);

        // Local
        let local_url = Url::Local {
            path: bare_dir.to_str().unwrap().to_string(),
        };
        let t_local = connect(&local_url, None).unwrap();
        assert_eq!(t_local.protocol_version(), ProtocolVersion::V2);
        let t_local_v1 =
            connect_for_service(&local_url, Service::UploadPack, Some(ProtocolVersion::V1))
                .unwrap();
        assert_eq!(t_local_v1.protocol_version(), ProtocolVersion::V1);
        let t_local_push =
            connect_for_service(&local_url, Service::ReceivePack, Some(ProtocolVersion::V2))
                .unwrap();
        assert_eq!(t_local_push.protocol_version(), ProtocolVersion::V1);

        // File
        let file_url = parse_url(&format!("file://{}", bare_dir.display())).unwrap();
        assert!(connect(&file_url, None).is_ok());
        assert!(connect_for_service(&file_url, Service::UploadPack, None).is_ok());

        // Nonexistent local path fails immediately
        let missing = Url::Local {
            path: tmp.path().join("does-not-exist").to_str().unwrap().into(),
        };
        assert!(matches!(connect(&missing, None), Err(Error::Connection(_))));

        // HTTP succeeds at connect time; HTTPS is cleanly rejected as Unsupported
        let http_url = parse_url("http://127.0.0.1:9999/repo.git").unwrap();
        let t_http = connect(&http_url, None).unwrap();
        assert_eq!(t_http.protocol_version(), ProtocolVersion::V2);
        let t_http_v1 =
            connect_for_service(&http_url, Service::UploadPack, Some(ProtocolVersion::V1)).unwrap();
        assert_eq!(t_http_v1.protocol_version(), ProtocolVersion::V1);
        let t_http_push =
            connect_for_service(&http_url, Service::ReceivePack, Some(ProtocolVersion::V2))
                .unwrap();
        assert_eq!(t_http_push.protocol_version(), ProtocolVersion::V1);

        let https_url = parse_url("https://example.com/repo.git").unwrap();
        assert!(matches!(
            connect(&https_url, None),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            connect_for_service(&https_url, Service::UploadPack, Some(ProtocolVersion::V2)),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            HttpTransport::connect("https://example.com/repo.git", ProtocolVersion::V2),
            Err(Error::Unsupported(_))
        ));

        // SSH & SCP URLs dispatch cleanly (lazy spawn, validates invocation eagerly)
        let ssh_url = parse_url("ssh://git@example.com:2222/srv/repo.git").unwrap();
        let t_ssh = connect(&ssh_url, None).unwrap();
        assert_eq!(t_ssh.protocol_version(), ProtocolVersion::V2);
        let t_ssh_push =
            connect_for_service(&ssh_url, Service::ReceivePack, Some(ProtocolVersion::V2)).unwrap();
        assert_eq!(t_ssh_push.protocol_version(), ProtocolVersion::V1);

        let scp_url = parse_url("git@example.com:org/repo.git").unwrap();
        let t_scp = connect(&scp_url, None).unwrap();
        assert_eq!(t_scp.protocol_version(), ProtocolVersion::V2);
        let t_scp_v1 =
            connect_for_service(&scp_url, Service::UploadPack, Some(ProtocolVersion::V1)).unwrap();
        assert_eq!(t_scp_v1.protocol_version(), ProtocolVersion::V1);

        // SSH option-injection URL rejected immediately at connect time
        let bad_ssh = Url::Ssh {
            user: None,
            host: "-oProxyCommand=id".into(),
            port: None,
            path: "/repo.git".into(),
        };
        assert!(matches!(connect(&bad_ssh, None), Err(Error::BadUrl(_))));
    }

    // ------------------------------------------------------------------------
    // 2. LocalTransport Tests (Bare & Non-Bare, Local & File, v1 & v2, Fetch & Push)
    // ------------------------------------------------------------------------

    #[test]
    fn local_transport_v1_and_v2_fetch_bare_non_bare_and_file_urls() {
        let tmp = TestDir::new("local-fetch");
        let bare_dir = tmp.path().join("origin.git");
        let bare_sample = populate_sample_repo(&bare_dir, true);

        let work_dir = tmp.path().join("worktree-repo");
        let work_sample = populate_sample_repo(&work_dir, false);

        let targets: Vec<(Url, &SampleRepo)> = vec![
            (
                Url::Local {
                    path: bare_dir.to_str().unwrap().into(),
                },
                &bare_sample,
            ),
            (
                Url::Local {
                    path: tmp.path().join("origin").to_str().unwrap().into(),
                },
                &bare_sample,
            ),
            (
                parse_url(&format!("file://{}", bare_dir.display())).unwrap(),
                &bare_sample,
            ),
            (
                parse_url(&format!("file://localhost{}", bare_dir.display())).unwrap(),
                &bare_sample,
            ),
            (
                Url::Local {
                    path: work_dir.to_str().unwrap().into(),
                },
                &work_sample,
            ),
            (
                Url::Local {
                    path: work_dir.join(".git").to_str().unwrap().into(),
                },
                &work_sample,
            ),
        ];

        for (url, sample) in targets {
            for proto in [ProtocolVersion::V1, ProtocolVersion::V2] {
                let mut t =
                    connect_for_service(&url, Service::UploadPack, Some(proto)).unwrap();
                let refs = t.refs().unwrap();
                assert_eq!(t.protocol_version(), proto);

                let head = refs.iter().find(|r| r.name == "HEAD").expect("HEAD ref");
                assert_eq!(head.id, sample.c2);
                assert_eq!(head.symref_target.as_deref(), Some("refs/heads/main"));

                let main = refs
                    .iter()
                    .find(|r| r.name == "refs/heads/main")
                    .expect("main ref");
                assert_eq!(main.id, sample.c2);

                let tag = refs
                    .iter()
                    .find(|r| r.name == "refs/tags/v1.0")
                    .expect("v1.0 tag");
                assert_eq!(tag.id, sample.tag_oid);
                assert_eq!(tag.peeled, Some(sample.c2));

                // Full fetch reusing the exact same session after `refs()`.
                let full_pack = t.fetch_pack(&[sample.c2, sample.c3], &[]).unwrap();
                assert_pack_valid_and_fsck_clean(&full_pack, &[sample.c2, sample.c3], None);

                // Incremental fetch: client already has `c1`, wants `c2`.
                let base_pack = build_base_pack(&sample.repo, sample.c1);
                let inc_pack = t.fetch_pack(&[sample.c2], &[sample.c1]).unwrap();
                assert!(
                    inc_pack.len() < full_pack.len(),
                    "incremental pack ({} B) should be smaller than full pack ({} B)",
                    inc_pack.len(),
                    full_pack.len()
                );
                assert_pack_valid_and_fsck_clean(&inc_pack, &[sample.c2], Some(&base_pack));

                // Wanting an unadvertised commit without allowReachableSHA1InWant must be rejected cleanly.
                let err = t.fetch_pack(&[sample.c1], &[]).unwrap_err();
                assert!(
                    matches!(err, Error::Rejected(_)),
                    "expected Rejected for unadvertised want, got {:?}",
                    err
                );
            }
        }

        // Empty `wants` triggers a full fetch of all advertised refs.
        let bare_url = Url::Local {
            path: bare_dir.to_str().unwrap().into(),
        };
        let mut t_full =
            connect_for_service(&bare_url, Service::UploadPack, Some(ProtocolVersion::V2)).unwrap();
        let all_pack = t_full.fetch_pack(&[], &[]).unwrap();
        assert_pack_valid_and_fsck_clean(
            &all_pack,
            &[bare_sample.c2, bare_sample.c3, bare_sample.tag_oid],
            None,
        );
    }

    #[test]
    fn local_transport_empty_repo_and_batched_v1_haves() {
        let tmp = TestDir::new("local-edge");
        let empty_dir = tmp.path().join("empty.git");
        let _ = init_repo(&empty_dir, true);
        let empty_url = Url::Local {
            path: empty_dir.to_str().unwrap().into(),
        };

        // Empty repo in v2 advertises unborn HEAD
        let mut t_v2 =
            connect_for_service(&empty_url, Service::UploadPack, Some(ProtocolVersion::V2))
                .unwrap();
        let refs_v2 = t_v2.refs().unwrap();
        assert_eq!(refs_v2.len(), 1);
        assert_eq!(refs_v2[0].name, "HEAD");
        assert!(refs_v2[0].id.is_null());
        assert_eq!(refs_v2[0].symref_target.as_deref(), Some("refs/heads/main"));
        let empty_pack = t_v2.fetch_pack(&[], &[]).unwrap();
        assert_pack_valid_and_fsck_clean(&empty_pack, &[], None);

        // Empty repo in v1 has no concrete refs
        let mut t_v1 =
            connect_for_service(&empty_url, Service::UploadPack, Some(ProtocolVersion::V1))
                .unwrap();
        assert!(t_v1.refs().unwrap().is_empty());
        let empty_pack_v1 = t_v1.fetch_pack(&[], &[]).unwrap();
        assert_pack_valid_and_fsck_clean(&empty_pack_v1, &[], None);

        // Large `haves` list (> V1_HAVE_BATCH_SIZE = 32) exercises batched v1 negotiation
        let src_dir = tmp.path().join("src.git");
        let sample = populate_sample_repo(&src_dir, true);
        let src_url = Url::Local {
            path: src_dir.to_str().unwrap().into(),
        };
        let mut many_haves: Vec<ObjectId> = (0..45u8)
            .map(|i| {
                let mut bytes = [0x11u8; 20];
                bytes[0] = i;
                ObjectId::from_bytes(bytes)
            })
            .collect();
        many_haves.push(sample.c1);

        let base_pack = build_base_pack(&sample.repo, sample.c1);
        let mut t_batch =
            connect_for_service(&src_url, Service::UploadPack, Some(ProtocolVersion::V1)).unwrap();
        let inc_pack = t_batch.fetch_pack(&[sample.c2], &many_haves).unwrap();
        assert_pack_valid_and_fsck_clean(&inc_pack, &[sample.c2], Some(&base_pack));
    }

    #[test]
    fn local_transport_push_pack_create_update_delete_and_rejections() {
        let tmp = TestDir::new("local-push");
        let src_dir = tmp.path().join("src.git");
        let src = populate_sample_repo(&src_dir, true);
        let src_odb = Odb::open_repo(&src.repo).unwrap();

        // 1. Bare target repository: initial push, update, and delete-only push.
        let dst_bare_dir = tmp.path().join("dst.git");
        let dst_bare = init_repo(&dst_bare_dir, true);
        let dst_url = parse_url(&format!("file://{}", dst_bare_dir.display())).unwrap();

        let pack_c1 = build_pack_bytes(
            &src_odb,
            &collect_objects_to_send(&src_odb, &[src.c1], &[]).unwrap(),
            true,
        )
        .unwrap();

        let mut t_push = connect_for_service(&dst_url, Service::ReceivePack, None).unwrap();
        assert!(t_push.refs().unwrap().is_empty());
        let statuses = t_push
            .push_pack(
                &[("refs/heads/main".into(), ObjectId::null(), src.c1)],
                &pack_c1,
            )
            .unwrap();
        assert_eq!(statuses, vec![("refs/heads/main".into(), "ok".into())]);
        assert_repo_fsck_clean(&dst_bare);

        // Fast-forward push c1 -> c2 + create refs/heads/feature in one push.
        let pack_inc = build_pack_bytes(
            &src_odb,
            &collect_objects_to_send(&src_odb, &[src.c2, src.c3], &[src.c1]).unwrap(),
            true,
        )
        .unwrap();
        let mut t_push2 = connect_for_service(&dst_url, Service::ReceivePack, None).unwrap();
        let remote_refs = t_push2.refs().unwrap();
        assert_eq!(remote_refs.len(), 1);
        assert_eq!(remote_refs[0].id, src.c1);
        let statuses2 = t_push2
            .push_pack(
                &[
                    ("refs/heads/main".into(), src.c1, src.c2),
                    ("refs/heads/feature".into(), ObjectId::null(), src.c3),
                ],
                &pack_inc,
            )
            .unwrap();
        assert_eq!(
            statuses2,
            vec![
                ("refs/heads/main".into(), "ok".into()),
                ("refs/heads/feature".into(), "ok".into()),
            ]
        );
        assert_repo_fsck_clean(&dst_bare);

        // Delete-only push (`new_oid = null`, empty pack slice).
        let mut t_del = connect_for_service(&dst_url, Service::ReceivePack, None).unwrap();
        let del_statuses = t_del
            .push_pack(
                &[("refs/heads/feature".into(), src.c3, ObjectId::null())],
                &[],
            )
            .unwrap();
        assert_eq!(
            del_statuses,
            vec![("refs/heads/feature".into(), "ok".into())]
        );
        let refs_after = RefStore::open(&dst_bare).unwrap();
        assert!(refs_after.resolve("refs/heads/feature").unwrap().is_none());
        assert_repo_fsck_clean(&dst_bare);

        // 2. Non-bare target repository refuses updating checked-out branch `refs/heads/main`,
        //    while allowing pushing a different branch `refs/heads/topic`.
        let dst_work_dir = tmp.path().join("dst-work");
        let dst_work = init_repo(&dst_work_dir, false);
        let dst_work_url = Url::Local {
            path: dst_work_dir.to_str().unwrap().into(),
        };
        let mut t_nb = connect_for_service(&dst_work_url, Service::ReceivePack, None).unwrap();
        let nb_statuses = t_nb
            .push_pack(
                &[
                    ("refs/heads/main".into(), ObjectId::null(), src.c1),
                    ("refs/heads/topic".into(), ObjectId::null(), src.c1),
                ],
                &pack_c1,
            )
            .unwrap();
        assert_eq!(nb_statuses[0].0, "refs/heads/main");
        assert_ne!(nb_statuses[0].1, "ok", "checked-out branch must be refused");
        assert_eq!(nb_statuses[1], ("refs/heads/topic".into(), "ok".into()));
        assert_repo_fsck_clean(&dst_work);
    }

    // ------------------------------------------------------------------------
    // 3. In-Process Smart HTTP Test Server & Smart HTTP v1/v2 Tests
    // ------------------------------------------------------------------------

    #[derive(Clone, Debug)]
    struct RecordedHttpReq {
        method: String,
        target: String,
        headers: Vec<(String, String)>,
    }

    impl RecordedHttpReq {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                .map(|(_, v)| v.as_str())
        }
    }

    #[derive(Clone)]
    struct HttpServerConfig {
        repo: RepoPaths,
        allow_v2: bool,
        use_chunked: bool,
        require_auth: Option<String>,
        redirect_prefix: Option<(String, String, u16)>,
        deny_non_ff: bool,
    }

    struct TestHttpServer {
        addr: String,
        recorded: Arc<Mutex<Vec<RecordedHttpReq>>>,
        shutdown: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl TestHttpServer {
        fn start(cfg: HttpServerConfig) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            let addr = listener.local_addr().unwrap().to_string();
            let recorded = Arc::new(Mutex::new(Vec::new()));
            let shutdown = Arc::new(AtomicBool::new(false));

            let rec_clone = Arc::clone(&recorded);
            let shut_clone = Arc::clone(&shutdown);
            let handle = thread::spawn(move || {
                for stream_res in listener.incoming() {
                    if shut_clone.load(Ordering::SeqCst) {
                        break;
                    }
                    let Ok(stream) = stream_res else {
                        break;
                    };
                    if shut_clone.load(Ordering::SeqCst) {
                        break;
                    }
                    handle_test_http_conn(stream, &cfg, &rec_clone);
                }
            });

            TestHttpServer {
                addr,
                recorded,
                shutdown,
                handle: Some(handle),
            }
        }

        fn base_url(&self, path: &str) -> String {
            format!("http://{}{}", self.addr, path)
        }

        fn requests(&self) -> Vec<RecordedHttpReq> {
            self.recorded.lock().unwrap().clone()
        }
    }

    impl Drop for TestHttpServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::SeqCst);
            let _ = TcpStream::connect(&self.addr);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    fn write_http_response(
        stream: &mut TcpStream,
        status: u16,
        reason: &str,
        extra_headers: &[(&str, &str)],
        body: &[u8],
        chunked: bool,
    ) {
        let mut head = format!("HTTP/1.1 {} {}\r\n", status, reason);
        for (k, v) in extra_headers {
            head.push_str(&format!("{}: {}\r\n", k, v));
        }
        if chunked {
            head.push_str("Transfer-Encoding: chunked\r\n");
        } else {
            head.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        head.push_str("Connection: close\r\n\r\n");
        let _ = stream.write_all(head.as_bytes());
        if chunked {
            let chunk_size = (body.len() / 3).max(17);
            for (idx, chunk) in body.chunks(chunk_size).enumerate() {
                let ext = if idx == 0 { ";ext=1" } else { "" };
                let _ = write!(stream, "{:x}{}\r\n", chunk.len(), ext);
                let _ = stream.write_all(chunk);
                let _ = stream.write_all(b"\r\n");
            }
            let _ = stream.write_all(b"0\r\nX-Test-Trailer: done\r\n\r\n");
        } else {
            let _ = stream.write_all(body);
        }
        let _ = stream.flush();
    }

    fn handle_test_http_conn(
        stream: TcpStream,
        cfg: &HttpServerConfig,
        recorded: &Arc<Mutex<Vec<RecordedHttpReq>>>,
    ) {
        let mut stream_clone = stream.try_clone().unwrap();
        let mut reader = BufReader::new(stream);

        let Ok(Some(req_line)) = read_http_line(&mut reader) else {
            return;
        };
        let mut parts = req_line.split_whitespace();
        let method = parts.next().unwrap_or("").to_string();
        let target = parts.next().unwrap_or("").to_string();

        let mut headers = Vec::new();
        let mut content_len = 0usize;
        while let Ok(Some(line)) = read_http_line(&mut reader) {
            if line.is_empty() {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_string();
                let val = v.trim().to_string();
                if key.eq_ignore_ascii_case("content-length") {
                    content_len = val.parse().unwrap_or(0);
                }
                headers.push((key, val));
            }
        }

        let mut body = vec![0u8; content_len];
        if content_len > 0 && reader.read_exact(&mut body).is_err() {
            return;
        }

        let req = RecordedHttpReq {
            method: method.clone(),
            target: target.clone(),
            headers: headers.clone(),
        };
        let git_protocol = req.header("git-protocol").map(str::to_string);
        let auth_hdr = req.header("authorization").map(str::to_string);
        recorded.lock().unwrap().push(req);

        if target.starts_with("/status-403") {
            write_http_response(&mut stream_clone, 403, "Forbidden", &[], b"denied", false);
            return;
        }
        if target.starts_with("/status-404") {
            write_http_response(&mut stream_clone, 404, "Not Found", &[], b"missing", false);
            return;
        }
        if target.starts_with("/status-500") {
            write_http_response(
                &mut stream_clone,
                500,
                "Internal Server Error",
                &[],
                b"boom",
                false,
            );
            return;
        }
        if target.starts_with("/dumb") {
            write_http_response(
                &mut stream_clone,
                200,
                "OK",
                &[("Content-Type", "text/plain")],
                b"0123456789abcdef0123456789abcdef01234567\trefs/heads/main\n",
                false,
            );
            return;
        }
        if target.starts_with("/bad-preamble") {
            let mut bad = Vec::new();
            {
                let mut w = PktLineWriter::new(&mut bad);
                w.write_text("# service=git-receive-pack").unwrap();
                w.write_flush().unwrap();
            }
            write_http_response(
                &mut stream_clone,
                200,
                "OK",
                &[("Content-Type", "application/x-git-upload-pack-advertisement")],
                &bad,
                false,
            );
            return;
        }
        if target.starts_with("/loop") {
            write_http_response(
                &mut stream_clone,
                302,
                "Found",
                &[("Location", "/loop/info/refs?service=git-upload-pack")],
                b"",
                false,
            );
            return;
        }
        if target.starts_with("/to-https") {
            write_http_response(
                &mut stream_clone,
                301,
                "Moved Permanently",
                &[("Location", "https://example.com/repo.git/info/refs?service=git-upload-pack")],
                b"",
                false,
            );
            return;
        }

        if let Some((ref from_prefix, ref to_prefix, code)) = cfg.redirect_prefix {
            if let Some(rest) = target.strip_prefix(from_prefix) {
                let loc = format!("{}{}", to_prefix, rest);
                write_http_response(
                    &mut stream_clone,
                    code,
                    "Redirect",
                    &[("Location", &loc)],
                    b"",
                    false,
                );
                return;
            }
        }

        if let Some(ref expected_auth) = cfg.require_auth {
            if auth_hdr.as_deref() != Some(expected_auth.as_str()) {
                write_http_response(
                    &mut stream_clone,
                    401,
                    "Unauthorized",
                    &[("WWW-Authenticate", "Basic realm=\"rgit\"")],
                    b"auth required",
                    false,
                );
                return;
            }
        }

        let odb = Odb::open_repo(&cfg.repo).unwrap();
        let refs = RefStore::open(&cfg.repo).unwrap();
        let use_v2 = cfg.allow_v2
            && git_protocol
                .as_deref()
                .and_then(ProtocolVersion::parse_env)
                == Some(ProtocolVersion::V2);

        let (path, query) = match target.split_once('?') {
            Some((p, q)) => (p, Some(q)),
            None => (target.as_str(), None),
        };

        if method == "GET" && path.ends_with("/info/refs") {
            let service = query.and_then(|q| {
                q.split('&')
                    .find_map(|kv| kv.strip_prefix("service="))
            });
            match service {
                Some("git-upload-pack") => {
                    let mut out = Vec::new();
                    {
                        let mut w = PktLineWriter::new(&mut out);
                        w.write_text("# service=git-upload-pack").unwrap();
                        w.write_flush().unwrap();
                    }
                    let opts = UploadPackOptions {
                        protocol_v2: use_v2,
                        advertise_refs: true,
                        ..UploadPackOptions::default()
                    };
                    let mut empty_in = Cursor::new(Vec::<u8>::new());
                    upload_pack(&cfg.repo, &odb, &refs, &mut empty_in, &mut out, &opts).unwrap();
                    write_http_response(
                        &mut stream_clone,
                        200,
                        "OK",
                        &[("Content-Type", "application/x-git-upload-pack-advertisement")],
                        &out,
                        cfg.use_chunked,
                    );
                }
                Some("git-receive-pack") => {
                    let mut out = Vec::new();
                    {
                        let mut w = PktLineWriter::new(&mut out);
                        w.write_text("# service=git-receive-pack").unwrap();
                        w.write_flush().unwrap();
                    }
                    let opts = ReceivePackOptions {
                        advertise_refs: true,
                        allow_delete: true,
                        allow_non_fast_forward: !cfg.deny_non_ff,
                        ..ReceivePackOptions::default()
                    };
                    let mut empty_in = Cursor::new(Vec::<u8>::new());
                    receive_pack(&cfg.repo, &odb, &refs, &mut empty_in, &mut out, &opts).unwrap();
                    write_http_response(
                        &mut stream_clone,
                        200,
                        "OK",
                        &[("Content-Type", "application/x-git-receive-pack-advertisement")],
                        &out,
                        cfg.use_chunked,
                    );
                }
                _ => {
                    write_http_response(&mut stream_clone, 404, "Not Found", &[], b"", false);
                }
            }
            return;
        }

        if method == "POST" && path.ends_with("/git-upload-pack") {
            let mut out = Vec::new();
            let opts = UploadPackOptions {
                protocol_v2: use_v2,
                stateless_rpc: true,
                sideband: true,
                ..UploadPackOptions::default()
            };
            let mut input = Cursor::new(body);
            upload_pack(&cfg.repo, &odb, &refs, &mut input, &mut out, &opts).unwrap();
            write_http_response(
                &mut stream_clone,
                200,
                "OK",
                &[("Content-Type", "application/x-git-upload-pack-result")],
                &out,
                cfg.use_chunked,
            );
            return;
        }

        if method == "POST" && path.ends_with("/git-receive-pack") {
            let mut out = Vec::new();
            let opts = ReceivePackOptions {
                stateless_rpc: true,
                allow_delete: true,
                allow_non_fast_forward: !cfg.deny_non_ff,
                ..ReceivePackOptions::default()
            };
            let mut input = Cursor::new(body);
            receive_pack(&cfg.repo, &odb, &refs, &mut input, &mut out, &opts).unwrap();
            write_http_response(
                &mut stream_clone,
                200,
                "OK",
                &[("Content-Type", "application/x-git-receive-pack-result")],
                &out,
                cfg.use_chunked,
            );
            return;
        }

        write_http_response(&mut stream_clone, 404, "Not Found", &[], b"not found", false);
    }

    #[test]
    fn http_transport_smart_v1_and_v2_fetch_and_push_round_trips() {
        let tmp = TestDir::new("http-v1-v2");
        let src_dir = tmp.path().join("src.git");
        let src = populate_sample_repo(&src_dir, true);

        let srv = TestHttpServer::start(HttpServerConfig {
            repo: src.repo.clone(),
            allow_v2: true,
            use_chunked: false,
            require_auth: None,
            redirect_prefix: None,
            deny_non_ff: true,
        });
        let repo_url = srv.base_url("/repo.git");

        // 1. Smart HTTP v2: verify `Git-Protocol: version=2` header, peeled tag, symref, fetch
        let mut t_v2 = HttpTransport::connect(&repo_url, ProtocolVersion::V2).unwrap();
        let refs_v2 = t_v2.refs().unwrap();
        assert_eq!(t_v2.protocol_version(), ProtocolVersion::V2);
        let head = refs_v2.iter().find(|r| r.name == "HEAD").unwrap();
        assert_eq!(head.id, src.c2);
        assert_eq!(head.symref_target.as_deref(), Some("refs/heads/main"));
        let tag = refs_v2.iter().find(|r| r.name == "refs/tags/v1.0").unwrap();
        assert_eq!(tag.id, src.tag_oid);
        assert_eq!(tag.peeled, Some(src.c2));

        let pack_v2 = t_v2.fetch_pack(&[src.c2, src.c3], &[]).unwrap();
        assert_pack_valid_and_fsck_clean(&pack_v2, &[src.c2, src.c3], None);

        let base_v2 = build_base_pack(&src.repo, src.c1);
        let inc_v2 = t_v2.fetch_pack(&[src.c2], &[src.c1]).unwrap();
        assert_pack_valid_and_fsck_clean(&inc_v2, &[src.c2], Some(&base_v2));

        let reqs_v2 = srv.requests();
        assert!(
            reqs_v2.iter().any(|r| {
                r.method == "GET"
                    && r.target == "/repo.git/info/refs?service=git-upload-pack"
                    && r.header("git-protocol") == Some("version=2")
            }),
            "expected Git-Protocol: version=2 on GET /info/refs, got {:?}",
            reqs_v2
        );
        assert!(
            reqs_v2.iter().any(|r| {
                r.method == "POST"
                    && r.target == "/repo.git/git-upload-pack"
                    && r.header("git-protocol") == Some("version=2")
            }),
            "expected Git-Protocol: version=2 on POST /git-upload-pack"
        );

        // 2. Smart HTTP v1: full + incremental fetch
        let mut t_v1 = HttpTransport::connect(&repo_url, ProtocolVersion::V1).unwrap();
        let refs_v1 = t_v1.refs().unwrap();
        assert_eq!(t_v1.protocol_version(), ProtocolVersion::V1);
        assert_eq!(refs_v1.iter().find(|r| r.name == "HEAD").unwrap().id, src.c2);
        assert_eq!(
            refs_v1
                .iter()
                .find(|r| r.name == "refs/tags/v1.0")
                .unwrap()
                .peeled,
            Some(src.c2)
        );
        let pack_v1 = t_v1.fetch_pack(&[src.c2], &[]).unwrap();
        assert_pack_valid_and_fsck_clean(&pack_v1, &[src.c2], None);
        let inc_v1 = t_v1.fetch_pack(&[src.c2], &[src.c1]).unwrap();
        assert_pack_valid_and_fsck_clean(&inc_v1, &[src.c2], Some(&base_v2));
        drop(srv);

        // --- Smart HTTP push round-trip (create, FF update, non-FF reject, delete) ---
        let dst_dir = tmp.path().join("http-dst.git");
        let dst_repo = init_repo(&dst_dir, true);
        let push_srv = TestHttpServer::start(HttpServerConfig {
            repo: dst_repo.clone(),
            allow_v2: true,
            use_chunked: false,
            require_auth: None,
            redirect_prefix: None,
            deny_non_ff: true,
        });
        let push_url = push_srv.base_url("/dst.git");

        let src_odb = Odb::open_repo(&src.repo).unwrap();
        let pack_c1 = build_pack_bytes(
            &src_odb,
            &collect_objects_to_send(&src_odb, &[src.c1], &[]).unwrap(),
            true,
        )
        .unwrap();
        let pack_c2_c3 = build_pack_bytes(
            &src_odb,
            &collect_objects_to_send(&src_odb, &[src.c2, src.c3], &[src.c1]).unwrap(),
            true,
        )
        .unwrap();

        let mut t_push =
            HttpTransport::connect_for_service(&push_url, Service::ReceivePack, None).unwrap();
        assert!(t_push.refs().unwrap().is_empty());
        let st1 = t_push
            .push_pack(
                &[("refs/heads/main".into(), ObjectId::null(), src.c1)],
                &pack_c1,
            )
            .unwrap();
        assert_eq!(st1, vec![("refs/heads/main".into(), "ok".into())]);
        assert_repo_fsck_clean(&dst_repo);

        let st2 = t_push
            .push_pack(
                &[
                    ("refs/heads/main".into(), src.c1, src.c2),
                    ("refs/heads/feature".into(), ObjectId::null(), src.c3),
                ],
                &pack_c2_c3,
            )
            .unwrap();
        assert_eq!(
            st2,
            vec![
                ("refs/heads/main".into(), "ok".into()),
                ("refs/heads/feature".into(), "ok".into()),
            ]
        );

        let st_nff = t_push
            .push_pack(&[("refs/heads/main".into(), src.c2, src.c3)], &[])
            .unwrap();
        assert_eq!(st_nff[0].0, "refs/heads/main");
        assert_eq!(st_nff[0].1, "non-fast-forward");

        let st_del = t_push
            .push_pack(
                &[("refs/heads/feature".into(), src.c3, ObjectId::null())],
                &[],
            )
            .unwrap();
        assert_eq!(st_del, vec![("refs/heads/feature".into(), "ok".into())]);
        assert_repo_fsck_clean(&dst_repo);
    }

    #[test]
    fn http_transport_v2_to_v1_graceful_fallback() {
        let tmp = TestDir::new("http-fallback");
        let src = populate_sample_repo(&tmp.path().join("v1only.git"), true);
        let srv = TestHttpServer::start(HttpServerConfig {
            repo: src.repo.clone(),
            allow_v2: false,
            use_chunked: false,
            require_auth: None,
            redirect_prefix: None,
            deny_non_ff: false,
        });

        let mut t = HttpTransport::connect(&srv.base_url("/repo.git"), ProtocolVersion::V2).unwrap();
        let refs = t.refs().unwrap();
        assert_eq!(t.protocol_version(), ProtocolVersion::V1);
        assert_eq!(refs.iter().find(|r| r.name == "HEAD").unwrap().id, src.c2);

        let pack = t.fetch_pack(&[src.c2], &[]).unwrap();
        assert_pack_valid_and_fsck_clean(&pack, &[src.c2], None);
    }

    #[test]
    fn http_transport_chunked_redirects_basic_auth_and_error_codes() {
        let tmp = TestDir::new("http-features");
        let src = populate_sample_repo(&tmp.path().join("repo.git"), true);

        let expected_auth = format!("Basic {}", base64_encode(b"alice:s3cr3t"));
        let srv = TestHttpServer::start(HttpServerConfig {
            repo: src.repo.clone(),
            allow_v2: true,
            use_chunked: true,
            require_auth: Some(expected_auth.clone()),
            redirect_prefix: Some(("/old".into(), "/new.git".into(), 301)),
            deny_non_ff: false,
        });

        // 1. Missing credentials -> 401 Rejected
        let no_auth_url = format!("http://{}/new.git", srv.addr);
        let mut t_unauth = HttpTransport::connect(&no_auth_url, ProtocolVersion::V2).unwrap();
        assert!(matches!(t_unauth.refs(), Err(Error::Rejected(_))));

        // 2. Valid Basic Auth + 301 Redirect + Chunked Transfer-Encoding + Protocol v2 fetch
        let auth_redir_url = format!("http://alice:s3cr3t@{}/old", srv.addr);
        let mut t_ok = HttpTransport::connect(&auth_redir_url, ProtocolVersion::V2).unwrap();
        let refs = t_ok.refs().unwrap();
        assert_eq!(t_ok.protocol_version(), ProtocolVersion::V2);
        assert_eq!(refs.iter().find(|r| r.name == "HEAD").unwrap().id, src.c2);

        let pack = t_ok.fetch_pack(&[src.c2], &[]).unwrap();
        assert_pack_valid_and_fsck_clean(&pack, &[src.c2], None);

        let reqs = srv.requests();
        assert!(reqs.iter().any(|r| {
            r.method == "POST"
                && r.target == "/new.git/git-upload-pack"
                && r.header("authorization") == Some(expected_auth.as_str())
        }));

        // 3. HTTP error status codes: 403, 404, 500
        let mut t_403 =
            HttpTransport::connect(&srv.base_url("/status-403"), ProtocolVersion::V1).unwrap();
        assert!(matches!(t_403.refs(), Err(Error::Rejected(_))));

        let mut t_404 =
            HttpTransport::connect(&srv.base_url("/status-404"), ProtocolVersion::V1).unwrap();
        assert!(matches!(t_404.refs(), Err(Error::Rejected(_))));

        let mut t_500 =
            HttpTransport::connect(&srv.base_url("/status-500"), ProtocolVersion::V1).unwrap();
        assert!(matches!(t_500.refs(), Err(Error::Connection(_))));

        // 4. Dumb HTTP response & mismatched `# service=` preamble rejected cleanly
        let mut t_dumb =
            HttpTransport::connect(&srv.base_url("/dumb"), ProtocolVersion::V1).unwrap();
        assert!(matches!(t_dumb.refs(), Err(Error::Unsupported(_))));

        let mut t_bad_pre =
            HttpTransport::connect(&srv.base_url("/bad-preamble"), ProtocolVersion::V1).unwrap();
        assert!(matches!(t_bad_pre.refs(), Err(Error::Protocol(_))));

        // 5. Redirect loop limit & redirect to https:// rejected cleanly
        let mut t_loop =
            HttpTransport::connect(&srv.base_url("/loop"), ProtocolVersion::V1).unwrap();
        assert!(matches!(t_loop.refs(), Err(Error::Connection(_))));

        let mut t_https_redir =
            HttpTransport::connect(&srv.base_url("/to-https"), ProtocolVersion::V1).unwrap();
        assert!(matches!(t_https_redir.refs(), Err(Error::Unsupported(_))));

        // 6. Cross-origin redirect strips Basic Auth credentials
        let origin_parts = HttpUrlParts::parse("http://alice:s3cr3t@127.0.0.1:8080/repo").unwrap();
        let same_host = resolve_redirect_url(&origin_parts, "/moved/repo").unwrap();
        assert_eq!(same_host.basic_auth_userinfo().as_deref(), Some("alice:s3cr3t"));
        let diff_host =
            resolve_redirect_url(&origin_parts, "http://other.example:8080/repo").unwrap();
        assert_eq!(diff_host.basic_auth_userinfo(), None);
    }

    // ------------------------------------------------------------------------
    // 4. SshTransport End-to-End Wire Tests (via ssh::build_invocation + SshChild)
    // ------------------------------------------------------------------------

    fn write_exec_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, body).unwrap();
        let mut perms = fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).unwrap();
        path
    }

    #[test]
    fn ssh_transport_v1_v2_fetch_and_push_over_real_ssh_child_pipes() {
        let tmp = TestDir::new("ssh-wire");
        let src_dir = tmp.path().join("src.git");
        let src = populate_sample_repo(&src_dir, true);
        let src_odb = Odb::open_repo(&src.repo).unwrap();
        let pack_bytes = build_pack_bytes(
            &src_odb,
            &collect_objects_to_send(&src_odb, &[src.c2], &[]).unwrap(),
            true,
        )
        .unwrap();

        let mut v2_greeting = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut v2_greeting);
            w.write_text("version 2").unwrap();
            w.write_text("agent=rgit-test/0.1").unwrap();
            w.write_text("ls-refs=unborn").unwrap();
            w.write_text("fetch=wait-for-done").unwrap();
            w.write_text("object-format=sha1").unwrap();
            w.write_flush().unwrap();
        }
        let mut v2_ls_refs = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut v2_ls_refs);
            w.write_text(&format!(
                "{} HEAD symref-target:refs/heads/main",
                src.c2.to_hex()
            ))
            .unwrap();
            w.write_text(&format!("{} refs/heads/main", src.c2.to_hex()))
                .unwrap();
            w.write_flush().unwrap();
        }
        let mut v2_fetch_resp = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut v2_fetch_resp);
            w.write_text("packfile").unwrap();
            let mut sb = SidebandWriter::new(w);
            sb.write_progress(b"remote: counting objects\n").unwrap();
            sb.write_data(&pack_bytes).unwrap();
            sb.write_flush().unwrap();
        }

        let g_path = tmp.path().join("v2_greet.bin");
        let l_path = tmp.path().join("v2_ls.bin");
        let f_path = tmp.path().join("v2_fetch.bin");
        let proto_log = tmp.path().join("proto.txt");
        fs::write(&g_path, &v2_greeting).unwrap();
        fs::write(&l_path, &v2_ls_refs).unwrap();
        fs::write(&f_path, &v2_fetch_resp).unwrap();

        let v2_shim = write_exec_script(
            tmp.path(),
            "fake-ssh-v2.sh",
            &format!(
                r#"#!/bin/sh
set -eu
read_pkt_until_flush() {{
    while true; do
        len=$(dd bs=1 count=4 2>/dev/null)
        [ -z "$len" ] && break
        [ "$len" = "0000" ] && break
        [ "$len" = "0001" ] && continue
        [ "$len" = "0002" ] && continue
        n=$(printf '%d' "0x$len")
        rem=$((n - 4))
        [ "$rem" -gt 0 ] && dd bs=1 count="$rem" >/dev/null 2>&1
    done
}}
printf '%s' "${{GIT_PROTOCOL:-UNSET}}" > "{proto}"
cat "{greet}"
read_pkt_until_flush
cat "{ls}"
read_pkt_until_flush
cat "{fetch}"
read_pkt_until_flush
"#,
                proto = proto_log.display(),
                greet = g_path.display(),
                ls = l_path.display(),
                fetch = f_path.display(),
            ),
        );

        let ssh_url = parse_url("ssh://git@example.com:2222/srv/repo.git").unwrap();
        let inv_v2 = build_invocation(
            &ssh_url,
            "upload-pack",
            None,
            Some(v2_shim.to_str().unwrap()),
            "/usr/bin/ssh",
        )
        .unwrap();
        let mut t_ssh_v2 = SshTransport::connect_with_invocation(
            &ssh_url,
            Service::UploadPack,
            Some(ProtocolVersion::V2),
            inv_v2,
        )
        .unwrap();
        let refs = t_ssh_v2.refs().unwrap();
        assert_eq!(t_ssh_v2.protocol_version(), ProtocolVersion::V2);
        assert_eq!(refs.len(), 2);
        assert_eq!(refs[0].name, "HEAD");
        assert_eq!(refs[0].id, src.c2);
        assert_eq!(refs[0].symref_target.as_deref(), Some("refs/heads/main"));

        let fetched = t_ssh_v2.fetch_pack(&[src.c2], &[]).unwrap();
        assert_eq!(fetched, pack_bytes);
        assert_pack_valid_and_fsck_clean(&fetched, &[src.c2], None);
        drop(t_ssh_v2);
        assert_eq!(fs::read_to_string(&proto_log).unwrap(), "version=2");

        // Test SshTransport receive-pack push over side-band-64k report-status
        let mut rp_adv = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut rp_adv);
            let line = format!(
                "{} capabilities^{{}}\0report-status delete-refs side-band-64k ofs-delta\n",
                ObjectId::null().to_hex()
            );
            w.write_packet(line.as_bytes()).unwrap();
            w.write_flush().unwrap();
        }
        let mut rp_report = Vec::new();
        {
            let mut inner = Vec::new();
            {
                let mut iw = PktLineWriter::new(&mut inner);
                iw.write_text("unpack ok").unwrap();
                iw.write_text("ok refs/heads/main").unwrap();
                iw.write_flush().unwrap();
            }
            let mut sb = SidebandWriter::new(PktLineWriter::new(&mut rp_report));
            sb.write_data(&inner).unwrap();
            sb.write_flush().unwrap();
        }
        let rp_adv_path = tmp.path().join("rp_adv.bin");
        let rp_rep_path = tmp.path().join("rp_rep.bin");
        fs::write(&rp_adv_path, &rp_adv).unwrap();
        fs::write(&rp_rep_path, &rp_report).unwrap();

        let rp_shim = write_exec_script(
            tmp.path(),
            "fake-ssh-rp.sh",
            &format!(
                r#"#!/bin/sh
set -eu
read_pkt_until_flush() {{
    while true; do
        len=$(dd bs=1 count=4 2>/dev/null)
        [ -z "$len" ] && break
        [ "$len" = "0000" ] && break
        [ "$len" = "0001" ] && continue
        [ "$len" = "0002" ] && continue
        n=$(printf '%d' "0x$len")
        rem=$((n - 4))
        [ "$rem" -gt 0 ] && dd bs=1 count="$rem" >/dev/null 2>&1
    done
}}
cat "{adv}"
read_pkt_until_flush
dd bs=1 count="{pack_len}" >/dev/null 2>&1
cat "{rep}"
"#,
                adv = rp_adv_path.display(),
                pack_len = pack_bytes.len(),
                rep = rp_rep_path.display(),
            ),
        );

        let scp_url = parse_url("git@example.com:org/repo.git").unwrap();
        let inv_rp = build_invocation(
            &scp_url,
            "receive-pack",
            None,
            Some(rp_shim.to_str().unwrap()),
            "/usr/bin/ssh",
        )
        .unwrap();
        let mut t_ssh_push = SshTransport::connect_with_invocation(
            &scp_url,
            Service::ReceivePack,
            None,
            inv_rp,
        )
        .unwrap();
        assert!(t_ssh_push.refs().unwrap().is_empty());
        assert_eq!(t_ssh_push.protocol_version(), ProtocolVersion::V1);
        let push_status = t_ssh_push
            .push_pack(
                &[("refs/heads/main".into(), ObjectId::null(), src.c2)],
                &pack_bytes,
            )
            .unwrap();
        assert_eq!(push_status, vec![("refs/heads/main".into(), "ok".into())]);

        let ingest_dir = tmp.path().join("ingest.git");
        let ingest_repo = init_repo(&ingest_dir, true);
        let ingest_odb = Odb::open_repo(&ingest_repo).unwrap();
        let count = ingest_pack_bytes(&ingest_odb, &fetched, 100).unwrap();
        assert!(count > 0);
        assert!(ingest_odb.exists(&src.c2).unwrap());
    }
}
