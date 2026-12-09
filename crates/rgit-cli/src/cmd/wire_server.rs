//! Wire-server and archive subcommands: `upload-pack`, `receive-pack`,
//! `upload-archive`, `archive`, and `shell`, plus the archive packet helpers.
//!
//! This module is the server/archive half of the transfer family. The shared
//! repository-discovery, config and remote plumbing lives in [`super::transport`]
//! and is imported here; nothing in this file is re-exported for other commands.
//!
//! `upload-pack` preflights every advertised/reachable `want` by re-hashing and parsing the
//! reachable object graph (`UploadRequestFilter`, `validate_upload_reachable`) and handles
//! stateless clients that stop after an idle want block by replying with a lone flush packet.

use crate::cli_util::{peel_to_tree, resolve_rev, CliError};
use crate::cmd::pathspec::{
    load_repo_attributes_for_pathspec, CliPathspec, CliPathspecFlags,
};
use crate::cmd::transport::{
    config_bool, env_protocol_version, open_server_repo, protocol_from_config,
};
use crate::dispatch::split_cmdline;
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_object::{hash_object, Commit, FileMode, ObjectId, ObjectKind, Tag, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{RefStore, RefValue, RepoPaths};
use rgit_transport::{
    build_invocation_from_env, parse_url, receive_pack, rewrite_url_with_config, upload_archive,
    upload_pack, Packet, PktLineReader, PktLineWriter, ProtocolVersion, ReceivePackOptions,
    Remote, SidebandReader, SshChild, UploadArchiveOptions, UploadPackOptions, Url,
};
use std::collections::HashSet;
use std::fs;
use std::io::{self, BufRead, BufReader, Cursor, Read, Write};
use std::path::{Path, PathBuf};

// ============================================================================
// Upload-pack reachable-object validation
// ============================================================================

/// Maximum total length of a pkt-line, mirroring `rgit_transport::pktline::MAX_PKT_LEN`.
const PKT_LINE_MAX: usize = 65520;

/// One raw pkt-line decoded while preflighting an upload-pack request.
enum RawPacket {
    Data(Vec<u8>),
    Flush,
    Delim,
    ResponseEnd,
}

/// Parses one complete pkt-line at `offset`. Returns `None` for an incomplete packet so the
/// caller can wait for more input; malformed/oversized framing also stops scanning and is left
/// for the library's own protocol diagnostics.
fn next_raw_packet(buf: &[u8], offset: usize) -> Option<(usize, RawPacket)> {
    let rest = buf.get(offset..)?;
    if rest.len() < 4 {
        return None;
    }
    let len_bytes = &rest[..4];
    if !len_bytes.iter().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let len = std::str::from_utf8(len_bytes)
        .ok()
        .and_then(|s| usize::from_str_radix(s, 16).ok())?;
    match len {
        0 => Some((4, RawPacket::Flush)),
        1 => Some((4, RawPacket::Delim)),
        2 => Some((4, RawPacket::ResponseEnd)),
        3 => None,
        n if n > PKT_LINE_MAX || n < 4 => None,
        n => {
            if rest.len() < n {
                return None;
            }
            Some((n, RawPacket::Data(rest[4..n].to_vec())))
        }
    }
}

fn packet_text(raw: &[u8]) -> Option<&str> {
    let raw = raw.strip_suffix(b"\n").unwrap_or(raw);
    std::str::from_utf8(raw).ok()
}

/// Extracts the OID from a v1/v2 `want <oid> [capabilities...]` line.
fn want_line_oid(line: &str) -> Option<ObjectId> {
    let rest = line.strip_prefix("want ")?;
    let oid = rest.split_whitespace().next()?;
    ObjectId::from_hex(oid).ok()
}

fn is_negotiation_line(line: &str) -> bool {
    line == "done" || line.starts_with("have ")
}

/// Summary of the first want block in a fully-buffered stateless request.
#[derive(Default)]
struct PktRequestSummary {
    wants: Vec<ObjectId>,
    /// Byte offset immediately after the first flush packet (`None` when no flush was seen).
    first_flush_end: Option<usize>,
    /// Whether a `have`/`done` line appeared before the first flush (protocol v2 fetch).
    saw_negotiation: bool,
}

/// Scans complete pkt-lines up to and including the first flush, collecting wants and
/// detecting whether the client included any negotiation state in the same block.
fn summarize_pkt_request(bytes: &[u8]) -> Option<PktRequestSummary> {
    let mut summary = PktRequestSummary::default();
    let mut offset = 0usize;
    while offset < bytes.len() {
        let (consumed, packet) = next_raw_packet(bytes, offset)?;
        match packet {
            RawPacket::Data(raw) => {
                let line = packet_text(&raw)?;
                if let Some(oid) = want_line_oid(line) {
                    if !summary.wants.contains(&oid) {
                        summary.wants.push(oid);
                    }
                } else if is_negotiation_line(line) {
                    summary.saw_negotiation = true;
                }
            }
            RawPacket::Flush => {
                summary.first_flush_end = Some(offset + consumed);
                break;
            }
            RawPacket::Delim | RawPacket::ResponseEnd => {}
        }
        offset += consumed;
    }
    Some(summary)
}

fn upload_missing_detail(oid: ObjectId, expected: Option<ObjectKind>) -> String {
    match expected {
        Some(ObjectKind::Tree) => format!("bad tree object {}", oid),
        Some(ObjectKind::Commit) => format!("bad commit object {}", oid),
        Some(ObjectKind::Tag) => format!("bad tag object {}", oid),
        _ => format!("unable to read {}", oid),
    }
}

fn upload_corrupt_detail(oid: ObjectId, kind: ObjectKind) -> String {
    match kind {
        ObjectKind::Tree => format!("bad tree object {}", oid),
        ObjectKind::Commit => format!("bad commit object {}", oid),
        ObjectKind::Tag => format!("bad tag object {}", oid),
        ObjectKind::Blob => format!("unable to read {}", oid),
    }
}

/// Collects OIDs the server advertises for upload-pack: `HEAD`, every `refs/*` tip, and
/// peeled annotated-tag targets. Used to defer unadvertised `want`s to the library's
/// `not our ref` ERR path instead of reporting them as corrupt/missing objects.
fn upload_advertised_oids(odb: &Odb, refs: &RefStore) -> Result<HashSet<ObjectId>, CliError> {
    let mut advertised = HashSet::new();
    if let Some(oid) = refs.resolve("HEAD")? {
        if odb.exists(&oid)? {
            advertised.insert(oid);
        }
    }
    for entry in refs.list("refs/")? {
        let oid = match entry.value() {
            RefValue::Direct(id) => Some(*id),
            RefValue::Symbolic(_) => refs.resolve(entry.name().as_str())?,
        };
        let Some(oid) = oid else {
            continue;
        };
        if oid.is_null() || !odb.exists(&oid)? {
            continue;
        }
        advertised.insert(oid);

        // Include peeled annotated-tag targets, matching upload-pack advertisement.
        let mut cur = oid;
        let mut seen = HashSet::new();
        while seen.insert(cur) {
            let Ok(Some(object)) = odb.read(&cur) else {
                break;
            };
            if object.kind() != ObjectKind::Tag {
                break;
            }
            let Ok(tag) = Tag::parse(object.data()) else {
                break;
            };
            cur = *tag.object();
            advertised.insert(cur);
        }
    }
    Ok(advertised)
}

/// Returns the subset of `wants` safe to preflight. When any want is not advertised (and
/// reachable wants are not explicitly allowed by config), returns empty so the library emits
/// its exact `upload-pack: not our ref <oid>` ERR response.
fn preflight_upload_wants(
    odb: &Odb,
    refs: &RefStore,
    wants: &[ObjectId],
    allow_reachable: bool,
) -> Result<Vec<ObjectId>, CliError> {
    if wants.is_empty() {
        return Ok(Vec::new());
    }
    if allow_reachable {
        // `allow-reachable-sha1-in-want`/`allow-any-sha1-in-want`: let the library do the
        // precise reachability check; only preflight wants that actually exist.
        for &want in wants {
            if !odb.exists(&want)? {
                return Ok(Vec::new());
            }
        }
        return Ok(wants.to_vec());
    }
    let advertised = upload_advertised_oids(odb, refs)?;
    if wants.iter().any(|want| !advertised.contains(want)) {
        return Ok(Vec::new());
    }
    Ok(wants.to_vec())
}

/// Walks every object reachable from `wants`, verifying loose-object hash parity and
/// structural validity. Returns one human-readable diagnostic per broken object.
///
/// `Odb::read` deliberately does not re-hash loose objects, so this preflight recomputes the
/// canonical SHA-1 (`rgit_object::hash_object`) and compares it against the requested OID.
pub(crate) fn validate_upload_reachable(
    odb: &Odb,
    wants: &[ObjectId],
) -> Result<Vec<String>, CliError> {
    let mut issues = Vec::new();
    let mut seen: HashSet<ObjectId> = HashSet::new();
    let mut stack: Vec<(ObjectId, Option<ObjectKind>)> =
        wants.iter().map(|&oid| (oid, None)).collect();

    while let Some((oid, expected)) = stack.pop() {
        if !seen.insert(oid) {
            continue;
        }
        let object = match odb.read(&oid) {
            Ok(Some(object)) => object,
            Ok(None) | Err(_) => {
                issues.push(upload_missing_detail(oid, expected));
                continue;
            }
        };
        let kind = object.kind();
        let data = object.data();
        if hash_object(kind, data) != oid {
            issues.push(upload_corrupt_detail(oid, kind));
            continue;
        }

        match kind {
            ObjectKind::Blob => {}
            ObjectKind::Commit => match Commit::parse(data) {
                Ok(commit) => {
                    stack.push((*commit.tree(), Some(ObjectKind::Tree)));
                    for &parent in commit.parents() {
                        stack.push((parent, Some(ObjectKind::Commit)));
                    }
                }
                Err(_) => {
                    issues.push(format!("bad commit object {}", oid));
                    let lenient = crate::cmd::pretty::LenientCommit::parse(data);
                    if let Some(tree) = lenient.tree {
                        stack.push((tree, Some(ObjectKind::Tree)));
                    }
                    for parent in lenient.parents {
                        stack.push((parent, Some(ObjectKind::Commit)));
                    }
                }
            },
            ObjectKind::Tree => match Tree::parse(data) {
                Ok(tree) => {
                    for entry in tree.entries() {
                        match entry.mode() {
                            FileMode::Tree => stack.push((*entry.id(), Some(ObjectKind::Tree))),
                            FileMode::Gitlink => {}
                            _ => stack.push((*entry.id(), Some(ObjectKind::Blob))),
                        }
                    }
                }
                Err(_) => issues.push(format!("bad tree object {}", oid)),
            },
            ObjectKind::Tag => match Tag::parse(data) {
                Ok(tag) => stack.push((*tag.object(), Some(tag.target_kind()))),
                Err(_) => issues.push(format!("bad tag object {}", oid)),
            },
        }
    }

    Ok(issues)
}

fn emit_upload_issues(issues: &[String]) {
    for issue in issues {
        eprintln!("error: {}", issue);
    }
}

fn pack_objects_died_io_error() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "pack-objects died")
}

/// Interactive-safe validating `Read`/`BufRead` wrapper.
///
/// The wrapped `upload_pack` implementation writes the ref advertisement before its first read,
/// so this wrapper never delays advertisement. As bytes arrive it scans complete pkt-lines; at
/// each flush that terminates a block containing `want` lines it validates the reachable object
/// graph. Corrupt/missing objects therefore abort before out-of-scope `shallow`/`deepen` lines
/// are parsed by the library.
struct UploadRequestFilter<'a, R: BufRead> {
    inner: R,
    odb: &'a Odb,
    refs: &'a RefStore,
    allow_reachable: bool,
    pending: Vec<u8>,
    pos: usize,
    scan: usize,
    block_wants: Vec<ObjectId>,
}

impl<'a, R: BufRead> UploadRequestFilter<'a, R> {
    fn new(inner: R, odb: &'a Odb, refs: &'a RefStore, allow_reachable: bool) -> Self {
        UploadRequestFilter {
            inner,
            odb,
            refs,
            allow_reachable,
            pending: Vec::new(),
            pos: 0,
            scan: 0,
            block_wants: Vec::new(),
        }
    }

    fn scan_packets(&mut self) -> io::Result<()> {
        let mut offset = self.scan;
        loop {
            let Some((consumed, packet)) = next_raw_packet(&self.pending, offset) else {
                break;
            };
            offset += consumed;
            match packet {
                RawPacket::Flush => {
                    if !self.block_wants.is_empty() {
                        let wants = std::mem::take(&mut self.block_wants);
                        self.validate(&wants)?;
                    }
                }
                RawPacket::Data(raw) => {
                    if let Some(line) = packet_text(&raw) {
                        if let Some(oid) = want_line_oid(line) {
                            if !self.block_wants.contains(&oid) {
                                self.block_wants.push(oid);
                            }
                        }
                    }
                }
                RawPacket::Delim | RawPacket::ResponseEnd => {}
            }
        }
        self.scan = offset;
        Ok(())
    }

    fn validate(&self, wants: &[ObjectId]) -> io::Result<()> {
        let eligible = preflight_upload_wants(self.odb, self.refs, wants, self.allow_reachable)
            .map_err(io::Error::other)?;
        let issues = validate_upload_reachable(self.odb, &eligible).map_err(io::Error::other)?;
        if issues.is_empty() {
            return Ok(());
        }
        emit_upload_issues(&issues);
        Err(pack_objects_died_io_error())
    }

    fn refill(&mut self) -> io::Result<()> {
        if self.pos < self.pending.len() {
            return Ok(());
        }
        if self.scan == self.pending.len() {
            self.pending.clear();
            self.pos = 0;
            self.scan = 0;
        }
        let consumed = {
            let chunk = self.inner.fill_buf()?;
            if chunk.is_empty() {
                return Ok(());
            }
            self.pending.extend_from_slice(chunk);
            chunk.len()
        };
        self.inner.consume(consumed);
        self.scan_packets()
    }
}

impl<R: BufRead> Read for UploadRequestFilter<'_, R> {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        if self.pos >= self.pending.len() {
            self.refill()?;
        }
        let available = &self.pending[self.pos..];
        if available.is_empty() {
            return Ok(0);
        }
        let take = dst.len().min(available.len());
        dst[..take].copy_from_slice(&available[..take]);
        self.pos += take;
        Ok(take)
    }
}

impl<R: BufRead> BufRead for UploadRequestFilter<'_, R> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.pos >= self.pending.len() {
            self.refill()?;
        }
        Ok(&self.pending[self.pos..])
    }

    fn consume(&mut self, amount: usize) {
        let remaining = self.pending.len() - self.pos;
        self.pos += amount.min(remaining);
    }
}

// ============================================================================
// Wire Server Commands: upload-pack, receive-pack, upload-archive, archive, shell
// ============================================================================

pub(crate) fn cmd_upload_pack(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    Repo::apply_chdirs(opts)?;

    let mut stateless_rpc = false;
    let mut advertise_refs = false;
    let mut strict = false;
    let mut _timeout: Option<u64> = None;
    let mut dir: Option<String> = None;
    let mut end_opts = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if !end_opts {
            match arg {
                "--" => {
                    end_opts = true;
                    i += 1;
                    continue;
                }
                "--stateless-rpc" => {
                    stateless_rpc = true;
                    i += 1;
                    continue;
                }
                "--advertise-refs" | "--http-backend-info-refs" => {
                    advertise_refs = true;
                    i += 1;
                    continue;
                }
                "--strict" => {
                    strict = true;
                    i += 1;
                    continue;
                }
                "--timeout" => {
                    i += 1;
                    let val = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--timeout' requires a value"))?;
                    _timeout = Some(
                        val.parse::<u64>()
                            .map_err(|_| CliError::usage(format!("invalid timeout '{}'", val)))?,
                    );
                    i += 1;
                    continue;
                }
                other if other.starts_with("--timeout=") => {
                    let val = &other["--timeout=".len()..];
                    _timeout = Some(
                        val.parse::<u64>()
                            .map_err(|_| CliError::usage(format!("invalid timeout '{}'", val)))?,
                    );
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for upload-pack",
                        other
                    )));
                }
                _ => {}
            }
        }
        if dir.is_some() {
            return Err(CliError::usage("usage: git upload-pack [<options>] <dir>"));
        }
        dir = Some(arg.to_string());
        i += 1;
    }

    let dir = dir.ok_or_else(|| CliError::usage("usage: git upload-pack [<options>] <dir>"))?;
    let (paths, odb, refs, config) = open_server_repo(opts, Path::new(&dir), strict)?;

    let env_proto = env_protocol_version();
    let cfg_proto = protocol_from_config(&config);
    let protocol_v2 =
        env_proto == Some(ProtocolVersion::V2) && cfg_proto != Some(ProtocolVersion::V1);

    let allow_reachable = config_bool(&config, "uploadpack.allowreachablesha1inwant", false)
        || config_bool(&config, "uploadpack.allowanysha1inwant", false);

    let up_opts = UploadPackOptions {
        protocol_v2,
        allow_reachable_sha1_in_want: allow_reachable,
        allow_filter: false,
        sideband: true,
        advertise_capabilities: true,
        stateless_rpc,
        advertise_refs,
    };

    let stdin = io::stdin();
    let stdout = io::stdout();

    if stateless_rpc && !advertise_refs {
        // HTTP stateless requests are complete self-contained buffers, so buffer stdin to
        // distinguish an idle want block (wants/shallow/deepen + flush with EOF) from a real
        // negotiation and to preflight every wanted object before pack generation.
        let mut request = Vec::new();
        stdin.lock().read_to_end(&mut request)?;
        if let Some(summary) = summarize_pkt_request(&request) {
            let idle_want_block = summary.first_flush_end == Some(request.len())
                && !summary.wants.is_empty()
                && !summary.saw_negotiation;
            if idle_want_block {
                let mut writer = stdout.lock();
                writer.write_all(b"0000")?;
                writer.flush()?;
                return Ok(0);
            }
            let eligible = preflight_upload_wants(&odb, &refs, &summary.wants, allow_reachable)?;
            let issues = validate_upload_reachable(&odb, &eligible)?;
            if !issues.is_empty() {
                emit_upload_issues(&issues);
                return Err(CliError::fatal("pack-objects died"));
            }
        }
        let mut reader = BufReader::new(Cursor::new(request));
        let mut writer = stdout.lock();
        upload_pack(&paths, &odb, &refs, &mut reader, &mut writer, &up_opts)?;
        writer.flush()?;
        return Ok(0);
    }

    // Interactive/non-stateless: validate wants at the first want-block flush while still
    // letting the library advertise refs before it starts reading.
    let mut reader =
        UploadRequestFilter::new(BufReader::new(stdin.lock()), &odb, &refs, allow_reachable);
    let mut writer = stdout.lock();
    upload_pack(&paths, &odb, &refs, &mut reader, &mut writer, &up_opts)?;
    writer.flush()?;
    Ok(0)
}

pub(crate) fn cmd_receive_pack(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    Repo::apply_chdirs(opts)?;

    let mut stateless_rpc = false;
    let mut advertise_refs = false;
    let mut _quiet = false;
    let mut dir: Option<String> = None;
    let mut end_opts = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if !end_opts {
            match arg {
                "--" => {
                    end_opts = true;
                    i += 1;
                    continue;
                }
                "--stateless-rpc" => {
                    stateless_rpc = true;
                    i += 1;
                    continue;
                }
                "--advertise-refs" | "--http-backend-info-refs" => {
                    advertise_refs = true;
                    i += 1;
                    continue;
                }
                "-q" | "--quiet" => {
                    _quiet = true;
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for receive-pack",
                        other
                    )));
                }
                _ => {}
            }
        }
        if dir.is_some() {
            return Err(CliError::usage("usage: git receive-pack [<options>] <dir>"));
        }
        dir = Some(arg.to_string());
        i += 1;
    }

    let dir = dir.ok_or_else(|| CliError::usage("usage: git receive-pack [<options>] <dir>"))?;
    let (paths, odb, refs, config) = open_server_repo(opts, Path::new(&dir), false)?;

    let deny_deletes = config_bool(&config, "receive.denydeletes", false);
    let deny_non_ff = config_bool(&config, "receive.denynonfastforwards", false);
    let allow_update_current = match config.get("receive.denycurrentbranch") {
        Some(v) => matches!(v.to_ascii_lowercase().as_str(), "ignore" | "false" | "warn"),
        None => false,
    };

    let rp_opts = ReceivePackOptions {
        allow_delete: !deny_deletes,
        allow_non_fast_forward: !deny_non_ff,
        allow_update_current,
        protocol_v2: false,
        stateless_rpc,
        advertise_refs,
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    receive_pack(&paths, &odb, &refs, &mut reader, &mut writer, &rp_opts)?;
    writer.flush()?;
    Ok(0)
}

pub(crate) fn cmd_upload_archive(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    Repo::apply_chdirs(opts)?;

    let mut dir: Option<String> = None;
    let mut end_opts = false;
    for arg in args {
        if !end_opts && arg == "--" {
            end_opts = true;
            continue;
        }
        if !end_opts && arg.starts_with('-') {
            return Err(CliError::usage(format!(
                "unknown option '{}' for upload-archive",
                arg
            )));
        }
        if dir.is_some() {
            return Err(CliError::usage("usage: git upload-archive <repo>"));
        }
        dir = Some(arg.clone());
    }

    let dir = dir.ok_or_else(|| CliError::usage("usage: git upload-archive <repo>"))?;
    let (paths, odb, refs, _config) = open_server_repo(opts, Path::new(&dir), false)?;

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    upload_archive(
        &paths,
        &odb,
        &refs,
        &mut reader,
        &mut writer,
        &UploadArchiveOptions::default(),
    )?;
    writer.flush()?;
    Ok(0)
}

pub(crate) fn cmd_shell(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    if args.is_empty() {
        return Err(CliError::fatal("Interactive git shell is not enabled."));
    }
    if args.len() != 2 || args[0] != "-c" {
        return Err(CliError::fatal(
            "Run with no arguments or with -c cmd",
        ));
    }
    let raw_cmd = args[1].trim();
    let tokens = split_cmdline(raw_cmd)
        .map_err(|e| CliError::fatal(format!("bad git-shell command: {}", e)))?;
    if tokens.is_empty() {
        return Err(CliError::fatal("unrecognized command ''"));
    }

    let (service, rest): (&str, &[String]) = match tokens[0].as_str() {
        "git-upload-pack" => ("upload-pack", &tokens[1..]),
        "git-receive-pack" => ("receive-pack", &tokens[1..]),
        "git-upload-archive" => ("upload-archive", &tokens[1..]),
        "git" if tokens.len() >= 2 => match tokens[1].as_str() {
            "upload-pack" => ("upload-pack", &tokens[2..]),
            "receive-pack" => ("receive-pack", &tokens[2..]),
            "upload-archive" => ("upload-archive", &tokens[2..]),
            _ => {
                return Err(CliError::fatal(format!(
                    "unrecognized command '{}'",
                    raw_cmd
                )));
            }
        },
        _ => {
            return Err(CliError::fatal(format!(
                "unrecognized command '{}'",
                raw_cmd
            )));
        }
    };

    match service {
        "upload-pack" => cmd_upload_pack(opts, rest),
        "receive-pack" => cmd_receive_pack(opts, rest),
        "upload-archive" => cmd_upload_archive(opts, rest),
        _ => unreachable!(),
    }
}

pub(crate) fn cmd_archive(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut format: Option<String> = None;
    let mut prefix = String::new();
    let mut output_path: Option<PathBuf> = None;
    let mut remote: Option<String> = None;
    let mut exec_path: Option<String> = None;
    let mut list_formats = false;
    let mut verbose = false;
    let mut positional: Vec<String> = Vec::new();
    let mut end_opts = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if !end_opts {
            match arg {
                "--" => {
                    end_opts = true;
                    i += 1;
                    continue;
                }
                "-l" | "--list" => {
                    list_formats = true;
                    i += 1;
                    continue;
                }
                "-v" | "--verbose" => {
                    verbose = true;
                    i += 1;
                    continue;
                }
                "--worktree-attributes" => {
                    i += 1;
                    continue;
                }
                "--format" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--format' requires a value"))?;
                    format = Some(v.clone());
                    i += 1;
                    continue;
                }
                "--prefix" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--prefix' requires a value"))?;
                    prefix = v.clone();
                    i += 1;
                    continue;
                }
                "-o" | "--output" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--output' requires a value"))?;
                    output_path = Some(PathBuf::from(v));
                    i += 1;
                    continue;
                }
                "--remote" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--remote' requires a value"))?;
                    remote = Some(v.clone());
                    i += 1;
                    continue;
                }
                "--exec" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--exec' requires a value"))?;
                    exec_path = Some(v.clone());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--format=") => {
                    format = Some(other["--format=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--prefix=") => {
                    prefix = other["--prefix=".len()..].to_string();
                    i += 1;
                    continue;
                }
                other if other.starts_with("--output=") => {
                    output_path = Some(PathBuf::from(&other["--output=".len()..]));
                    i += 1;
                    continue;
                }
                other if other.starts_with("-o") && other.len() > 2 => {
                    output_path = Some(PathBuf::from(&other[2..]));
                    i += 1;
                    continue;
                }
                other if other.starts_with("--remote=") => {
                    remote = Some(other["--remote=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--exec=") => {
                    exec_path = Some(other["--exec=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other
                    if other.len() == 2
                        && other.starts_with('-')
                        && other.as_bytes()[1].is_ascii_digit() =>
                {
                    // Compression level `-0`..`-9`
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for archive",
                        other
                    )));
                }
                _ => {}
            }
        }
        positional.push(arg.to_string());
        i += 1;
    }

    if list_formats {
        println!("tar");
        println!("tar.gz");
        println!("tgz");
        return Ok(0);
    }

    let treeish = positional
        .first()
        .cloned()
        .ok_or_else(|| CliError::usage("usage: git archive [<options>] <tree-ish> [<path>...]"))?;
    let paths: Vec<String> = positional[1..].to_vec();

    // Infer format from output filename when `--format` is omitted.
    let effective_format = match format {
        Some(f) => f,
        None => {
            if let Some(ref out) = output_path {
                let s = out.to_string_lossy();
                if s.ends_with(".tar.gz") {
                    "tar.gz".to_string()
                } else if s.ends_with(".tgz") {
                    "tgz".to_string()
                } else {
                    "tar".to_string()
                }
            } else {
                "tar".to_string()
            }
        }
    };

    if effective_format != "tar" && effective_format != "tar.gz" && effective_format != "tgz" {
        return Err(CliError::fatal(format!(
            "Unknown archive format '{}'",
            effective_format
        )));
    }

    let archive_bytes = if let Some(remote_spec) = remote {
        Repo::apply_chdirs(opts)?;
        let config = Repo::open_with_config_only(opts)?;
        let effective_url = if let Some(rem) = Remote::from_config(&config, &remote_spec)? {
            rem.effective_fetch_url(&config).unwrap_or(remote_spec)
        } else {
            rewrite_url_with_config(&remote_spec, &config, false)
        };
        let parsed_url = parse_url(&effective_url)?;
        fetch_remote_archive(
            opts,
            &parsed_url,
            &effective_format,
            &prefix,
            &treeish,
            &paths,
            exec_path.as_deref(),
        )?
    } else {
        let repo = Repo::open(opts)?;
        // Resolve <tree-ish> locally so full rev-parse syntax (`HEAD~1`, `HEAD:sub`, tags, abbrevs) works.
        let resolved_oid = resolve_rev(&repo, &treeish)?;
        let root_tree_id = peel_to_tree(repo.odb(), &resolved_oid)?;
        let repo_prefix = repo.prefix().trim_matches('/');
        let (base_tree_id, archive_treeish, strip_prefix) = if repo_prefix.is_empty() {
            (root_tree_id, resolved_oid.to_hex(), String::new())
        } else {
            let sub_tid = lookup_archive_subtree(repo.odb(), &root_tree_id, repo_prefix)?;
            (sub_tid, sub_tid.to_hex(), format!("{}/", repo_prefix))
        };

        let rel_paths: Vec<String> = if paths.is_empty() {
            Vec::new()
        } else {
            let cli_ps = CliPathspec::parse(
                opts,
                repo.prefix(),
                &paths,
                CliPathspecFlags::prefer_cwd(),
            )?;
            let attr_stack = if cli_ps.has_attrs() {
                Some(load_repo_attributes_for_pathspec(
                    &repo,
                    None,
                    Some(&root_tree_id),
                )?)
            } else {
                None
            };
            let mut matched = Vec::new();
            collect_matching_archive_paths(
                repo.odb(),
                &base_tree_id,
                &strip_prefix,
                "",
                &cli_ps,
                attr_stack.as_ref(),
                &mut matched,
            )?;
            if matched.is_empty() {
                if !cli_ps.is_all_negative() {
                    return Err(CliError::fatal(format!(
                        "pathspec '{}' did not match any files",
                        paths[0]
                    )));
                }
                // Pass a filter that never matches any tree entry so `upload_archive`
                // produces an empty archive instead of archiving the whole tree.
                vec![".".to_string()]
            } else {
                matched
            }
        };
        run_local_upload_archive(
            repo.paths(),
            repo.odb(),
            repo.refs(),
            &effective_format,
            &prefix,
            &archive_treeish,
            &rel_paths,
        )?
    };

    if let Some(ref out_file) = output_path {
        fs::write(out_file, &archive_bytes)?;
    } else {
        let stdout = io::stdout();
        let mut lock = stdout.lock();
        lock.write_all(&archive_bytes)?;
        lock.flush()?;
    }

    if verbose {
        eprintln!("archive generated ({} bytes)", archive_bytes.len());
    }

    Ok(0)
}

fn lookup_archive_subtree(
    odb: &Odb,
    root_tree_id: &ObjectId,
    rel_dir: &str,
) -> Result<ObjectId, CliError> {
    let mut cur = *root_tree_id;
    for comp in rel_dir.split('/').filter(|c| !c.is_empty()) {
        let obj = odb
            .read(&cur)?
            .ok_or_else(|| CliError::fatal(format!("missing tree {}", cur.to_hex())))?;
        let tree = Tree::parse(obj.data())?;
        let Some(entry) = tree.entries().iter().find(|e| e.name() == comp.as_bytes()) else {
            return Err(CliError::fatal("current working directory is untracked"));
        };
        if entry.mode() != FileMode::Tree {
            return Err(CliError::fatal("current working directory is untracked"));
        }
        cur = *entry.id();
    }
    Ok(cur)
}

fn collect_matching_archive_paths(
    odb: &Odb,
    tree_id: &ObjectId,
    strip_prefix: &str,
    rel_dir: &str,
    cli_ps: &CliPathspec,
    attrs: Option<&rgit_refs_config::AttributeStack>,
    out: &mut Vec<String>,
) -> Result<(), CliError> {
    let obj = odb
        .read(tree_id)?
        .ok_or_else(|| CliError::fatal(format!("missing tree {}", tree_id.to_hex())))?;
    let tree = Tree::parse(obj.data())?;
    for entry in tree.entries() {
        let name = String::from_utf8_lossy(entry.name());
        let archive_rel = if rel_dir.is_empty() {
            name.into_owned()
        } else {
            format!("{}/{}", rel_dir, name)
        };
        let repo_rel = if strip_prefix.is_empty() {
            archive_rel.clone()
        } else {
            format!("{}{}", strip_prefix, archive_rel)
        };
        if entry.mode() == FileMode::Tree {
            if cli_ps.matches_prefix(repo_rel.as_bytes()) || cli_ps.matches(repo_rel.as_bytes(), true)
            {
                collect_matching_archive_paths(
                    odb,
                    entry.id(),
                    strip_prefix,
                    &archive_rel,
                    cli_ps,
                    attrs,
                    out,
                )?;
            }
        } else {
            let is_dir = entry.mode() == FileMode::Gitlink;
            if cli_ps.matches_with_attrs(repo_rel.as_bytes(), is_dir, attrs) {
                out.push(archive_rel);
            }
        }
    }
    Ok(())
}

fn build_upload_archive_request(
    format: &str,
    prefix: &str,
    treeish: &str,
    paths: &[String],
) -> Result<Vec<u8>, CliError> {
    let mut req = Vec::new();
    let mut w = PktLineWriter::new(&mut req);
    w.write_text(&format!("argument --format={}", format))?;
    if !prefix.is_empty() {
        w.write_text(&format!("argument --prefix={}", prefix))?;
    }
    w.write_text(&format!("argument {}", treeish))?;
    for p in paths {
        w.write_text(&format!("argument {}", p))?;
    }
    w.write_flush()?;
    w.flush()?;
    Ok(req)
}

fn decode_upload_archive_response<R: BufRead>(input: &mut R) -> Result<Vec<u8>, CliError> {
    let mut reader = PktLineReader::new(input);
    match reader.read_packet()? {
        Packet::Data(raw) => {
            let text = std::str::from_utf8(raw.strip_suffix(b"\n").unwrap_or(&raw))
                .unwrap_or("");
            if text == "ACK" {
                match reader.read_packet()? {
                    Packet::Flush => {}
                    _ => {
                        return Err(CliError::fatal(
                            "expected flush after upload-archive ACK",
                        ));
                    }
                }
            } else if let Some(msg) = text.strip_prefix("NACK ") {
                return Err(CliError::fatal(format!(
                    "remote error from upload-archive: {}",
                    msg
                )));
            } else {
                return Err(CliError::fatal(format!(
                    "unexpected upload-archive response: {}",
                    text
                )));
            }
        }
        _ => {
            return Err(CliError::fatal(
                "unexpected packet from upload-archive server",
            ));
        }
    }

    let mut out = Vec::new();
    let mut stderr = io::stderr();
    let mut sb = SidebandReader::new(reader);
    sb.demux_to(&mut out, &mut stderr)?;
    Ok(out)
}

fn run_local_upload_archive(
    paths: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    format: &str,
    prefix: &str,
    treeish: &str,
    path_filters: &[String],
) -> Result<Vec<u8>, CliError> {
    let req = build_upload_archive_request(format, prefix, treeish, path_filters)?;
    let mut req_cur = Cursor::new(req);
    let mut resp = Vec::new();
    upload_archive(
        paths,
        odb,
        refs,
        &mut req_cur,
        &mut resp,
        &UploadArchiveOptions {
            default_format: Some(format.to_string()),
        },
    )?;
    let mut resp_cur = Cursor::new(resp);
    decode_upload_archive_response(&mut resp_cur)
}

fn fetch_remote_archive(
    opts: &GlobalOpts,
    url: &Url,
    format: &str,
    prefix: &str,
    treeish: &str,
    paths: &[String],
    exec_path: Option<&str>,
) -> Result<Vec<u8>, CliError> {
    match url {
        Url::Local { path } | Url::File { path } => {
            let (rpaths, odb, refs, _cfg) = open_server_repo(opts, Path::new(path), false)?;
            run_local_upload_archive(&rpaths, &odb, &refs, format, prefix, treeish, paths)
        }
        Url::Ssh { .. } | Url::Scp { .. } => {
            let service = exec_path.unwrap_or("git-upload-archive");
            let inv = build_invocation_from_env(url, service, None)?;
            let mut child = SshChild::spawn(&inv, None)?;
            let req = build_upload_archive_request(format, prefix, treeish, paths)?;
            if let Some(mut stdin) = child.take_writer() {
                stdin.write_all(&req)?;
                stdin.flush()?;
            }
            let mut reader = child
                .take_reader()
                .ok_or_else(|| CliError::fatal("failed to capture upload-archive stdout"))?;
            let data = decode_upload_archive_response(&mut reader)?;
            drop(reader);
            child.finish()?;
            Ok(data)
        }
        Url::Http { .. } => Err(CliError::fatal(
            "Operation not supported by protocol (archive --remote over HTTP)",
        )),
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn pkt(payload: &str) -> Vec<u8> {
        let mut out = format!("{:04x}", payload.len() + 4).into_bytes();
        out.extend_from_slice(payload.as_bytes());
        out
    }

    fn oid(byte: u8) -> ObjectId {
        ObjectId::from_bytes([byte; 20])
    }

    #[test]
    fn summary_detects_idle_stateless_want_block() {
        let id = oid(0x11);
        let mut request = pkt(&format!("want {}\n", id.to_hex()));
        request.extend(pkt(&format!("shallow {}", id.to_hex())));
        request.extend(pkt("deepen 1\n"));
        request.extend_from_slice(b"0000");

        let summary = summarize_pkt_request(&request).unwrap();
        assert_eq!(summary.wants, vec![id]);
        assert_eq!(summary.first_flush_end, Some(request.len()));
        assert!(!summary.saw_negotiation);
    }

    #[test]
    fn summary_does_not_treat_bytes_after_flush_as_idle() {
        let id = oid(0x22);
        let mut request = pkt(&format!("want {}\n", id.to_hex()));
        request.extend_from_slice(b"0000");
        request.extend(pkt("done\n"));

        let summary = summarize_pkt_request(&request).unwrap();
        assert_eq!(summary.wants, vec![id]);
        assert!(summary.first_flush_end.unwrap() < request.len());
    }

    #[test]
    fn summary_sees_v2_negotiation_before_flush() {
        let id = oid(0x33);
        let mut request = pkt("command=fetch\n");
        request.extend_from_slice(b"0001");
        request.extend(pkt(&format!("want {}\n", id.to_hex())));
        request.extend(pkt(&format!("have {}\n", id.to_hex())));
        request.extend_from_slice(b"0000");

        let summary = summarize_pkt_request(&request).unwrap();
        assert_eq!(summary.wants, vec![id]);
        assert_eq!(summary.first_flush_end, Some(request.len()));
        assert!(summary.saw_negotiation);
    }

    #[test]
    fn want_line_accepts_capabilities_and_rejects_malformed_oids() {
        let id = oid(0x44);
        assert_eq!(
            want_line_oid(&format!("want {} multi_ack_detailed\n", id.to_hex())),
            Some(id)
        );
        assert_eq!(want_line_oid("want not-an-oid"), None);
        assert_eq!(want_line_oid("want-ref refs/heads/main"), None);
    }
}
