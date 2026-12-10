//! Server side: `git-upload-pack`, `git-receive-pack`, `git-upload-archive`, plus shared
//! pack/reachability helpers reused by the client-side transport and operations modules.
//!
//! Optional partial-clone filtering is negotiated through `uploadpack.allowFilter`
//! (`UploadPackOptions::allow_filter`): when enabled the server advertises `filter` and honors
//! a client `filter <spec>` line on protocol v1 and v2, normalizing and applying the single
//! [`crate::filter`] parser. Shallow/deepen requests remain refused.

use crate::error::{Error, Result};
use crate::filter::{parse as parse_filter, ObjectFilter};
use crate::pktline::{
    strip_pkt_lf, Packet, PktLineReader, PktLineWriter, SidebandWriter, SIDEBAND_SMALL_MAX_LEN,
};
use crate::promisor::{
    discover_repo_promisor, lazy_fetch_objects_with_policy, server_lazy_fetch_allowed,
    LAZY_FETCH_DISABLED_MESSAGE,
};
use crate::protocol::{
    check_unsupported_request_line, parse_ls_refs_args, write_v1_advertisement,
    write_v2_advertisement, write_v2_ls_refs_response, AdvertisedRef, Capabilities,
};
use rgit_hash_zlib::{crc32, deflate_raw, CompressionLevel, InflateStream, Sha1};
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tag, Tree};
use rgit_odb_pack::{
    index_pack, unpack_objects, IndexPackOptions, Odb, PackWriter, PackWriterOptions,
    UnpackObjectsOptions,
};
use rgit_refs_config::{RefName, RefStore, RefValue, RepoPaths};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{self, BufRead, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Default threshold below which `ingest_pack_bytes` unpacks objects loose instead of
/// installing a `.pack`/`.idx` pair (matches Git's `transfer.unpackLimit = 100`).
pub(crate) const DEFAULT_UNPACK_LIMIT: usize = 100;

/// Agent identifier advertised in Git wire capabilities.
const AGENT_STRING: &str = "rgit/0.1";

/// Maximum tag peeling depth to prevent infinite loops on corrupt tag cycles.
const MAX_TAG_PEEL_DEPTH: usize = 64;

/// Maximum number of missing-object retries for a single upload-pack collection.
const MAX_LAZY_FETCH_RETRIES: usize = 32;

/// Monotonic counter for unique temporary file/directory names.
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ============================================================================
// Public option structs
// ============================================================================

/// Options for `upload-pack`.
#[derive(Clone, Debug, Default)]
pub struct UploadPackOptions {
    /// Advertise protocol v2 (`GIT_PROTOCOL=version=2`).
    pub protocol_v2: bool,
    /// Allow uploading from a repository with `uploadpack.allowReachableSHA1InWant`.
    pub allow_reachable_sha1_in_want: bool,
    /// Allow `filter` (partial clone / partial fetch) and advertise the capability.
    pub allow_filter: bool,
    /// Enable sideband progress.
    pub sideband: bool,
    /// Statistics output.
    pub advertise_capabilities: bool,
    /// Stateless RPC mode (e.g. Smart HTTP `POST /git-upload-pack`): skip the initial
    /// advertisement and process a single request/response cycle.
    pub stateless_rpc: bool,
    /// Advertise refs / v2 capabilities only and return immediately (`--advertise-refs`).
    pub advertise_refs: bool,
}

/// Options for `receive-pack`.
#[derive(Clone, Debug, Default)]
pub struct ReceivePackOptions {
    /// Allow deleting refs.
    pub allow_delete: bool,
    /// Allow non-fast-forward updates.
    pub allow_non_fast_forward: bool,
    /// Allow updating the currently checked out branch.
    pub allow_update_current: bool,
    /// Advertise protocol v2.
    pub protocol_v2: bool,
    /// Stateless RPC mode (e.g. Smart HTTP `POST /git-receive-pack`).
    pub stateless_rpc: bool,
    /// Advertise refs only and return immediately (`--advertise-refs`).
    pub advertise_refs: bool,
}

/// Options for `upload-archive`.
#[derive(Clone, Debug, Default)]
pub struct UploadArchiveOptions {
    /// Default archive format when not specified in client arguments (`"tar"` or `"tar.gz"`).
    pub default_format: Option<String>,
}

// ============================================================================
// Temp path RAII guards
// ============================================================================

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn create(prefix: &str) -> Result<Self> {
        Self::create_in(&std::env::temp_dir(), prefix)
    }

    fn create_in(parent: &Path, prefix: &str) -> Result<Self> {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = parent.join(format!("rgit-{}-{}-{}", prefix, std::process::id(), seq));
        fs::create_dir_all(&dir)?;
        Ok(TempDirGuard(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct TempPackFileGuard {
    pack_path: Option<PathBuf>,
}

impl TempPackFileGuard {
    fn new(pack_path: PathBuf) -> Self {
        TempPackFileGuard {
            pack_path: Some(pack_path),
        }
    }

    fn path(&self) -> &Path {
        self.pack_path.as_deref().unwrap_or_else(|| Path::new(""))
    }

    fn disarm(&mut self) {
        self.pack_path = None;
    }
}

impl Drop for TempPackFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.pack_path.take() {
            let _ = fs::remove_file(&p);
            let idx = p.with_extension("idx");
            let _ = fs::remove_file(&idx);
        }
    }
}

// ============================================================================
// Shared pub(crate) graph and pack helpers
// ============================================================================

/// Returns `true` if `ancestor` is an ancestor of (or equal to) `descendant` in the commit
/// graph stored in `odb`, using an iterative breadth-first traversal.
pub(crate) fn is_ancestor(
    odb: &Odb,
    ancestor: ObjectId,
    descendant: ObjectId,
) -> Result<bool> {
    if ancestor == descendant {
        return Ok(true);
    }

    let mut visited: HashSet<ObjectId> = HashSet::new();
    let mut queue: VecDeque<ObjectId> = VecDeque::new();
    visited.insert(descendant);
    queue.push_back(descendant);

    while let Some(cur) = queue.pop_front() {
        let Some(obj) = odb.read(&cur)? else {
            continue;
        };
        if obj.kind() != ObjectKind::Commit {
            continue;
        }
        let commit = Commit::parse(obj.data())?;
        for &parent in commit.parents() {
            if parent == ancestor {
                return Ok(true);
            }
            if visited.insert(parent) {
                queue.push_back(parent);
            }
        }
    }

    Ok(false)
}

/// Peels an object through any chain of annotated `Tag` objects, returning the final
/// non-tag `(ObjectId, ObjectKind)` if the object exists.
fn peel_to_non_tag(odb: &Odb, mut oid: ObjectId) -> Result<Option<(ObjectId, ObjectKind)>> {
    for _ in 0..MAX_TAG_PEEL_DEPTH {
        let Some(obj) = odb.read(&oid)? else {
            return Ok(None);
        };
        if obj.kind() != ObjectKind::Tag {
            return Ok(Some((oid, obj.kind())));
        }
        let tag = Tag::parse(obj.data())?;
        oid = *tag.object();
    }
    Err(Error::Protocol("tag peeling depth exceeded".into()))
}

/// Peels an annotated tag ref to its non-tag target OID (returns `None` for non-tags).
fn peel_tag_if_annotated(odb: &Odb, oid: ObjectId) -> Result<Option<ObjectId>> {
    let Some((kind, _)) = odb.read_header(&oid)? else {
        return Ok(None);
    };
    if kind != ObjectKind::Tag {
        return Ok(None);
    }
    Ok(peel_to_non_tag(odb, oid)?.map(|(target, _)| target))
}

/// Extracts the `tree` and `parent` links from a commit without validating its identity
/// headers. Pack generation (like upstream `pack-objects`) must be able to transfer a commit
/// whose author/committer is structurally bad when the receiving side's fsck policy allows it.
pub(crate) fn parse_commit_links_lenient(payload: &[u8]) -> (Option<ObjectId>, Vec<ObjectId>) {
    let mut tree = None;
    let mut parents = Vec::new();
    for raw_line in payload.split(|&b| b == b'\n') {
        if raw_line.is_empty() {
            break;
        }
        let Some(space) = raw_line.iter().position(|&b| b == b' ') else {
            continue;
        };
        let key = &raw_line[..space];
        let value = &raw_line[space + 1..];
        let Ok(hex) = std::str::from_utf8(value) else {
            continue;
        };
        let Ok(oid) = ObjectId::from_hex(hex.trim()) else {
            continue;
        };
        match key {
            b"tree" if tree.is_none() => tree = Some(oid),
            b"parent" => parents.push(oid),
            _ => {}
        }
    }
    (tree, parents)
}

/// The canonical SHA-1 empty tree object id (`git hash-object -t tree /dev/null`).
const EMPTY_TREE_HEX: &str = "4b825dc642cb6eb9a060e54bf8d69288fbee4904";

/// Returns `true` for the canonical empty-tree object id.
///
/// Git treats the empty tree as implicitly present even when no loose/packed object exists
/// for it, so object-graph walks must neither report it as missing nor attempt to pack it.
pub fn is_empty_tree_oid(oid: &ObjectId) -> bool {
    oid.to_hex() == EMPTY_TREE_HEX
}

/// Walks all objects reachable from `roots` that exist in `odb`, inserting them into `out`.
///
/// Missing root objects (for example client `have` OIDs unknown to the server) are silently
/// ignored when `ignore_missing` is `true`, and passive `160000` (`FileMode::Gitlink`) tree
/// entries are always skipped. The canonical empty tree is implicitly present and is never
/// added to the output (matching upstream `pack-objects`).
fn mark_reachable(
    odb: &Odb,
    roots: &[ObjectId],
    out: &mut HashSet<ObjectId>,
    ordered: Option<&mut Vec<ObjectId>>,
    stop_set: Option<&HashSet<ObjectId>>,
    ignore_missing: bool,
) -> Result<()> {
    mark_reachable_filtered(odb, roots, out, ordered, stop_set, ignore_missing, None)
}

/// Filter-aware core of [`mark_reachable`].
///
/// `filter` is applied to every non-root object (roots are explicit `want`s and are always
/// included). Omitted commits/trees/tags are still traversed so that filters like
/// `object:type=blob` can discover matching descendants; only omitted objects are left out
/// of `out`/`ordered`. `tree:<n>` depth is tracked per tree root (root tree depth 0).
fn mark_reachable_filtered(
    odb: &Odb,
    roots: &[ObjectId],
    out: &mut HashSet<ObjectId>,
    ordered: Option<&mut Vec<ObjectId>>,
    stop_set: Option<&HashSet<ObjectId>>,
    ignore_missing: bool,
    filter: Option<&ObjectFilter>,
) -> Result<()> {
    let mut stack: Vec<(ObjectId, u64, bool)> = Vec::with_capacity(roots.len());
    let mut ordered = ordered;

    for &root in roots {
        if stop_set.is_some_and(|s| s.contains(&root)) {
            continue;
        }
        if out.insert(root) {
            stack.push((root, 0, true));
        }
    }

    while let Some((id, depth, explicit)) = stack.pop() {
        let Some(obj) = odb.read(&id)? else {
            if is_empty_tree_oid(&id) {
                out.remove(&id);
                continue;
            }
            if ignore_missing {
                out.remove(&id);
                continue;
            }
            return Err(Error::MissingObject(id));
        };

        let kind = obj.kind();
        let omitted = !explicit
            && filter.is_some_and(|f| f.omits_object_at_depth(kind, obj.data(), depth));
        if omitted {
            out.remove(&id);
        } else if let Some(vec) = ordered.as_deref_mut() {
            vec.push(id);
        }

        match kind {
            ObjectKind::Blob => {}
            ObjectKind::Commit => {
                let (tree_id, parents) = match Commit::parse(obj.data()) {
                    Ok(commit) => (Some(*commit.tree()), commit.parents().to_vec()),
                    Err(_) => parse_commit_links_lenient(obj.data()),
                };
                // Tree filters are rooted at the commit's tree, not at the commit itself.
                if let Some(tree_id) = tree_id {
                    if !stop_set.is_some_and(|s| s.contains(&tree_id)) && out.insert(tree_id) {
                        stack.push((tree_id, 0, false));
                    }
                }
                for parent in parents {
                    if !stop_set.is_some_and(|s| s.contains(&parent)) && out.insert(parent) {
                        stack.push((parent, 0, false));
                    }
                }
            }
            ObjectKind::Tree => {
                let tree = Tree::parse(obj.data())?;
                for entry in tree.entries() {
                    if entry.mode() == FileMode::Gitlink {
                        continue;
                    }
                    let entry_id = *entry.id();
                    if !stop_set.is_some_and(|s| s.contains(&entry_id)) && out.insert(entry_id) {
                        stack.push((entry_id, depth + 1, false));
                    }
                }
            }
            ObjectKind::Tag => {
                let tag = Tag::parse(obj.data())?;
                let target_id = *tag.object();
                if !stop_set.is_some_and(|s| s.contains(&target_id)) && out.insert(target_id) {
                    stack.push((target_id, 0, false));
                }
            }
        }
    }

    Ok(())
}

/// Enumerates all unique objects reachable from `wants` excluding objects reachable from
/// `haves`, cleanly skipping passive `160000` gitlink entries and unknown `haves`.
pub(crate) fn collect_objects_to_send(
    odb: &Odb,
    wants: &[ObjectId],
    haves: &[ObjectId],
) -> Result<Vec<ObjectId>> {
    collect_objects_to_send_filtered(odb, wants, haves, None)
}

/// Filter-aware variant of [`collect_objects_to_send`].
///
/// Explicit `wants` are always included; `filter` only affects objects reached by graph
/// traversal. Haves/exclusion walks are never filtered (the client's existing objects must
/// be excluded exactly as before).
pub(crate) fn collect_objects_to_send_filtered(
    odb: &Odb,
    wants: &[ObjectId],
    haves: &[ObjectId],
    filter: Option<&ObjectFilter>,
) -> Result<Vec<ObjectId>> {
    let mut excluded: HashSet<ObjectId> = HashSet::new();
    if !haves.is_empty() {
        mark_reachable(odb, haves, &mut excluded, None, None, true)?;
    }

    let mut seen: HashSet<ObjectId> = HashSet::new();
    let mut result: Vec<ObjectId> = Vec::new();
    mark_reachable_filtered(
        odb,
        wants,
        &mut seen,
        Some(&mut result),
        Some(&excluded),
        false,
        filter,
    )?;

    Ok(result)
}

/// Server-side object collection with promisor lazy-fetch retry.
///
/// `upload-pack` refuses lazy fetching by default (mirroring Git's internal
/// `GIT_NO_LAZY_FETCH=1`) unless the caller explicitly re-enabled it with `GIT_NO_LAZY_FETCH=0`.
/// On [`Error::MissingObject`] a disabled server prints Git's exact diagnostic and fails
/// without running any configured helper; an enabled server fetches the missing object
/// through the promisor module and retries the walk.
pub(crate) fn collect_objects_to_send_lazy(
    repo: &RepoPaths,
    odb: &Odb,
    wants: &[ObjectId],
    haves: &[ObjectId],
    filter: Option<&ObjectFilter>,
) -> Result<Vec<ObjectId>> {
    collect_objects_to_send_lazy_with_policy(
        repo,
        odb,
        wants,
        haves,
        filter,
        server_lazy_fetch_allowed(),
    )
}

/// Policy-parameterized form of [`collect_objects_to_send_lazy`] for deterministic testing.
pub(crate) fn collect_objects_to_send_lazy_with_policy(
    repo: &RepoPaths,
    odb: &Odb,
    wants: &[ObjectId],
    haves: &[ObjectId],
    filter: Option<&ObjectFilter>,
    allowed: bool,
) -> Result<Vec<ObjectId>> {
    for _ in 0..MAX_LAZY_FETCH_RETRIES {
        match collect_objects_to_send_filtered(odb, wants, haves, filter) {
            Ok(oids) => return Ok(oids),
            Err(Error::MissingObject(oid)) => {
                if discover_repo_promisor(repo)?.is_none() {
                    return Err(Error::MissingObject(oid));
                }
                if !allowed {
                    eprintln!("{}", LAZY_FETCH_DISABLED_MESSAGE);
                    return Err(Error::MissingObject(oid));
                }
                lazy_fetch_objects_with_policy(repo, odb, &[oid], true)?;
            }
            Err(err) => return Err(err),
        }
    }
    Err(Error::Connection(
        "promisor lazy fetch did not resolve missing objects".into(),
    ))
}

/// Builds a canonical Packfile v2 byte stream containing `oids` from `odb`.
///
/// Uses `rgit_odb_pack::PackWriter` in a private temporary directory that is always cleaned
/// up on exit or error.
pub(crate) fn build_pack_bytes(
    odb: &Odb,
    oids: &[ObjectId],
    use_ofs_delta: bool,
) -> Result<Vec<u8>> {
    let tmp_dir = TempDirGuard::create("build-pack")?;
    let opts = PackWriterOptions {
        use_ofs_delta,
        ..PackWriterOptions::default()
    };
    let mut writer = PackWriter::new(tmp_dir.path(), opts);
    writer.add_from_odb(odb, oids)?;
    let written = writer.finish()?;
    let bytes = fs::read(&written.pack_path)?;
    Ok(bytes)
}

/// Validates and ingests Packfile v2 bytes into `odb`, returning the number of objects
/// ingested.
///
/// Packs with fewer than `unpack_limit` objects (or empty packs) are unpacked loose via
/// `unpack_objects`; larger self-contained packs are installed into `objects/pack` via
/// `index_pack`, automatically falling back to `unpack_objects` when a thin pack requires
/// external `REF_DELTA` base resolution from `odb`.
pub(crate) fn ingest_pack_bytes(
    odb: &Odb,
    pack_bytes: &[u8],
    unpack_limit: usize,
) -> Result<u32> {
    if pack_bytes.len() < 32 {
        return Err(Error::Protocol(format!(
            "packfile too short ({} bytes, minimum 32)",
            pack_bytes.len()
        )));
    }
    if &pack_bytes[0..4] != b"PACK" {
        return Err(Error::Protocol("invalid packfile signature".into()));
    }
    let version = u32::from_be_bytes([pack_bytes[4], pack_bytes[5], pack_bytes[6], pack_bytes[7]]);
    if version != 2 {
        return Err(Error::Unsupported(format!(
            "unsupported packfile version {}",
            version
        )));
    }
    let object_count =
        u32::from_be_bytes([pack_bytes[8], pack_bytes[9], pack_bytes[10], pack_bytes[11]]);

    let pack_dir = odb.objects_dir().join("pack");
    fs::create_dir_all(&pack_dir)?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_pack_path = pack_dir.join(format!(
        "tmp_incoming_{}_{}.pack",
        std::process::id(),
        seq
    ));
    fs::write(&tmp_pack_path, pack_bytes)?;
    ingest_pack_file(odb, tmp_pack_path, object_count, unpack_limit)
}

/// Validates and ingests an already-written temporary Packfile v2 file into `odb`.
fn ingest_pack_file(
    odb: &Odb,
    tmp_pack_path: PathBuf,
    object_count: u32,
    unpack_limit: usize,
) -> Result<u32> {
    let mut guard = TempPackFileGuard::new(tmp_pack_path);

    if object_count == 0 || (object_count as usize) < unpack_limit {
        let count = unpack_objects(odb, guard.path(), &UnpackObjectsOptions::default())?;
        return Ok(count);
    }

    let idx_opts = IndexPackOptions {
        verify_only: false,
        install: true,
        keep_pack: false,
    };
    match index_pack(guard.path(), &idx_opts) {
        Ok(_idx_path) => {
            // `index_pack` renamed the temp pack into its canonical `pack-<hash>.pack` name.
            guard.disarm();
            Ok(object_count)
        }
        Err(rgit_odb_pack::Error::DeltaChain(_)) => {
            // Thin pack with external REF_DELTA base(s): unpack against `odb`.
            let count = unpack_objects(odb, guard.path(), &UnpackObjectsOptions::default())?;
            Ok(count)
        }
        Err(e) => Err(Error::from(e)),
    }
}

/// Reads up to `dst.len()` bytes from a `BufRead` without requesting extra bytes beyond
/// `dst.len()`, returning the number of bytes filled (`< dst.len()` only on EOF).
fn read_exact_from_bufread<R: BufRead>(input: &mut R, dst: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0usize;
    while filled < dst.len() {
        let consumed = match input.fill_buf() {
            Ok([]) => break,
            Ok(buf) => {
                let take = buf.len().min(dst.len() - filled);
                dst[filled..filled + take].copy_from_slice(&buf[..take]);
                filled += take;
                take
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        input.consume(consumed);
    }
    Ok(filled)
}

/// Streams a single Packfile v2 from `input` into `out`, stopping at the exact byte boundary
/// immediately after the 20-byte pack SHA-1 trailer without waiting for EOF.
///
/// Validates the 12-byte `PACK` v2 header, every entry header (`COMMIT`/`TREE`/`BLOB`/`TAG`/
/// `OFS_DELTA`/`REF_DELTA`), every entry's streaming zlib payload via `InflateStream::update_into`,
/// and the trailing 20-byte SHA-1 checksum. Returns the declared `object_count`.
fn read_pack_stream_exact<R: BufRead, W: Write>(input: &mut R, out: &mut W) -> Result<u32> {
    const OBJ_COMMIT: u8 = 1;
    const OBJ_TREE: u8 = 2;
    const OBJ_BLOB: u8 = 3;
    const OBJ_TAG: u8 = 4;
    const OBJ_OFS_DELTA: u8 = 6;
    const OBJ_REF_DELTA: u8 = 7;

    let mut hdr = [0u8; 12];
    let hdr_read = read_exact_from_bufread(input, &mut hdr)?;
    if hdr_read == 0 {
        return Err(Error::Protocol("empty packfile".into()));
    }
    if hdr_read < 12 {
        return Err(Error::Protocol(format!(
            "truncated packfile header ({} bytes)",
            hdr_read
        )));
    }
    if &hdr[0..4] != b"PACK" {
        return Err(Error::Protocol("invalid packfile signature".into()));
    }
    let version = u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if version != 2 {
        return Err(Error::Unsupported(format!(
            "unsupported packfile version {}",
            version
        )));
    }
    let object_count = u32::from_be_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);

    let mut pack_sha1 = Sha1::new();
    out.write_all(&hdr)?;
    pack_sha1.update(&hdr);
    let mut offset: u64 = 12;

    let read_byte_tee = |input: &mut R,
                         out: &mut W,
                         sha1: &mut Sha1,
                         offset: &mut u64|
     -> Result<u8> {
        let mut b = [0u8; 1];
        if read_exact_from_bufread(input, &mut b)? != 1 {
            return Err(Error::Protocol(format!(
                "unexpected EOF in packfile at offset {}",
                *offset
            )));
        }
        out.write_all(&b)?;
        sha1.update(&b);
        *offset += 1;
        Ok(b[0])
    };

    let mut scratch = Vec::with_capacity(16 * 1024);

    for _ in 0..object_count {
        let entry_offset = offset;
        let first = read_byte_tee(input, out, &mut pack_sha1, &mut offset)?;
        let obj_type = (first >> 4) & 0x07;
        let mut size: u64 = (first & 0x0f) as u64;
        let mut shift: u32 = 4;
        let mut cont = first & 0x80 != 0;

        while cont {
            let b = read_byte_tee(input, out, &mut pack_sha1, &mut offset)?;
            let low = (b & 0x7f) as u64;
            if shift >= 64 || (shift == 63 && low > 1) {
                return Err(Error::Protocol(format!(
                    "pack entry size varint overflow at offset {}",
                    entry_offset
                )));
            }
            size |= low << shift;
            shift += 7;
            cont = b & 0x80 != 0;
        }

        match obj_type {
            OBJ_COMMIT | OBJ_TREE | OBJ_BLOB | OBJ_TAG => {}
            OBJ_OFS_DELTA => {
                let mut c = read_byte_tee(input, out, &mut pack_sha1, &mut offset)?;
                let mut neg_off: u64 = (c & 0x7f) as u64;
                while c & 0x80 != 0 {
                    neg_off = neg_off
                        .checked_add(1)
                        .and_then(|v| v.checked_shl(7))
                        .ok_or_else(|| {
                            Error::Protocol(format!(
                                "OFS_DELTA negative offset overflow at offset {}",
                                entry_offset
                            ))
                        })?;
                    c = read_byte_tee(input, out, &mut pack_sha1, &mut offset)?;
                    neg_off |= (c & 0x7f) as u64;
                }
                if neg_off == 0 || neg_off > entry_offset - 12 {
                    return Err(Error::Protocol(format!(
                        "invalid OFS_DELTA negative offset {} at offset {}",
                        neg_off, entry_offset
                    )));
                }
            }
            OBJ_REF_DELTA => {
                let mut base_oid = [0u8; 20];
                if read_exact_from_bufread(input, &mut base_oid)? != 20 {
                    return Err(Error::Protocol(format!(
                        "unexpected EOF reading REF_DELTA base OID at offset {}",
                        entry_offset
                    )));
                }
                out.write_all(&base_oid)?;
                pack_sha1.update(&base_oid);
                offset += 20;
            }
            other => {
                return Err(Error::Protocol(format!(
                    "invalid pack entry type {} at offset {}",
                    other, entry_offset
                )));
            }
        }

        // Stream the entry's zlib payload consuming the exact compressed byte count.
        let mut inflate = InflateStream::new();
        let mut total_out: u64 = 0;

        while !inflate.is_finished() {
            let consumed = loop {
                match input.fill_buf() {
                    Ok([]) => {
                        return Err(Error::Protocol(format!(
                            "truncated packfile zlib stream at offset {}",
                            entry_offset
                        )));
                    }
                    Ok(buf) => {
                        scratch.clear();
                        let consumed = inflate.update_into(buf, &mut scratch).map_err(|e| {
                            Error::Protocol(format!(
                                "corrupt packfile zlib stream at offset {}: {}",
                                entry_offset, e
                            ))
                        })?;
                        if consumed == 0 && !inflate.is_finished() {
                            return Err(Error::Protocol(format!(
                                "stalled packfile zlib stream at offset {}",
                                entry_offset
                            )));
                        }
                        let raw_slice = &buf[..consumed];
                        out.write_all(raw_slice)?;
                        pack_sha1.update(raw_slice);
                        offset += consumed as u64;
                        total_out += scratch.len() as u64;
                        if total_out > size {
                            return Err(Error::Protocol(format!(
                                "packfile entry at offset {} inflated past declared size {}",
                                entry_offset, size
                            )));
                        }
                        break consumed;
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(Error::Io(e)),
                }
            };
            input.consume(consumed);
        }

        if total_out != size {
            return Err(Error::Protocol(format!(
                "packfile entry at offset {} inflated to {} bytes, expected {}",
                entry_offset, total_out, size
            )));
        }
    }

    let mut trailer = [0u8; 20];
    if read_exact_from_bufread(input, &mut trailer)? != 20 {
        return Err(Error::Protocol("truncated packfile SHA-1 trailer".into()));
    }
    let expected_sha1 = pack_sha1.finish();
    if trailer != expected_sha1 {
        return Err(Error::Protocol("packfile SHA-1 checksum mismatch".into()));
    }
    out.write_all(&trailer)?;
    out.flush()?;

    Ok(object_count)
}

// ============================================================================
// Ref advertisement helpers
// ============================================================================

/// Collects references for server advertisement.
///
/// - When `include_head` is `true` (`upload-pack` / v2 `ls-refs`), `HEAD` is emitted first
///   with its symbolic target if symbolic.
/// - When `include_unborn_head` is `true`, an unborn symbolic `HEAD` is also included as an
///   `AdvertisedRef::unborn_symref`.
/// - When `peel_tags` is `true`, annotated tags include their peeled non-tag OID.
fn collect_advertised_refs(
    odb: &Odb,
    refs: &RefStore,
    include_head: bool,
    include_unborn_head: bool,
    peel_tags: bool,
) -> Result<Vec<AdvertisedRef>> {
    let mut out = Vec::new();

    if include_head {
        match refs.read("HEAD")? {
            Some(RefValue::Symbolic(target)) => {
                if let Some(oid) = refs.resolve("HEAD")? {
                    if odb.exists(&oid)? {
                        out.push(AdvertisedRef {
                            name: "HEAD".into(),
                            id: oid,
                            peeled: None,
                            symref_target: Some(target),
                            unborn: false,
                        });
                    } else if include_unborn_head {
                        out.push(AdvertisedRef::unborn_symref("HEAD", target));
                    }
                } else if include_unborn_head {
                    out.push(AdvertisedRef::unborn_symref("HEAD", target));
                }
            }
            Some(RefValue::Direct(oid)) => {
                if odb.exists(&oid)? {
                    out.push(AdvertisedRef::new("HEAD", oid));
                }
            }
            None => {}
        }
    }

    let mut entries = refs.list("refs/")?;
    entries.sort_by(|a, b| a.name().as_str().cmp(b.name().as_str()));

    for entry in entries {
        let name = entry.name().as_str().to_string();
        let (oid, symref_target) = match entry.value() {
            RefValue::Direct(id) => (*id, None),
            RefValue::Symbolic(target) => match refs.resolve(&name)? {
                Some(id) => (id, Some(target.clone())),
                None => continue,
            },
        };
        if oid.is_null() {
            continue;
        }
        let peeled = if peel_tags {
            peel_tag_if_annotated(odb, oid)?
        } else {
            None
        };
        out.push(AdvertisedRef {
            name,
            id: oid,
            peeled,
            symref_target,
            unborn: false,
        });
    }

    Ok(out)
}

/// Checks whether every OID in `wants` has at least one ancestor (or equal commit) in `haves`.
fn all_wants_have_common_ancestor(
    odb: &Odb,
    wants: &[ObjectId],
    haves: &[ObjectId],
) -> Result<bool> {
    if wants.is_empty() || haves.is_empty() {
        return Ok(false);
    }
    for &want in wants {
        let mut covered = false;
        for &have in haves {
            if is_ancestor(odb, have, want)? {
                covered = true;
                break;
            }
        }
        if !covered {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Appends annotated tag objects under `refs/tags/` whose peeled target is in `oids`
/// (implementing the `include-tag` capability).
fn append_included_tags(
    odb: &Odb,
    refs: &RefStore,
    oids: &mut Vec<ObjectId>,
    haves: &[ObjectId],
) -> Result<()> {
    let mut sent_set: HashSet<ObjectId> = oids.iter().copied().collect();
    let mut excluded: HashSet<ObjectId> = HashSet::new();
    if !haves.is_empty() {
        mark_reachable(odb, haves, &mut excluded, None, None, true)?;
    }

    let tag_refs = refs.list("refs/tags/")?;
    for entry in tag_refs {
        let Some(tag_oid) = (match entry.value() {
            RefValue::Direct(id) => Some(*id),
            RefValue::Symbolic(_) => refs.resolve(entry.name().as_str())?,
        }) else {
            continue;
        };
        if sent_set.contains(&tag_oid) || excluded.contains(&tag_oid) {
            continue;
        }
        let Some((kind, _)) = odb.read_header(&tag_oid)? else {
            continue;
        };
        if kind != ObjectKind::Tag {
            continue;
        }

        // Collect any chained tag objects down to the first non-tag target.
        let mut chain = Vec::new();
        let mut cur = tag_oid;
        let mut target_in_sent = false;
        for _ in 0..MAX_TAG_PEEL_DEPTH {
            let Some(obj) = odb.read(&cur)? else {
                break;
            };
            if obj.kind() != ObjectKind::Tag {
                target_in_sent = sent_set.contains(&cur);
                break;
            }
            chain.push(cur);
            let tag = Tag::parse(obj.data())?;
            cur = *tag.object();
            if sent_set.contains(&cur) {
                target_in_sent = true;
                break;
            }
        }

        if target_in_sent {
            for id in chain {
                if !excluded.contains(&id) && sent_set.insert(id) {
                    oids.push(id);
                }
            }
        }
    }

    Ok(())
}

/// Validates that every wanted OID exists in `odb` and is allowed to be fetched.
///
/// `allow_any_existing` covers both `uploadpack.allowAnySHA1InWant` and
/// `uploadpack.allowFilter` (host Git permits arbitrary existing blob/tree OIDs during a
/// filtered partial clone checkout even without `allowAnySHA1InWant`).
fn validate_wants(
    odb: &Odb,
    adv_refs: &[AdvertisedRef],
    wants: &[ObjectId],
    allow_reachable: bool,
    allow_any_existing: bool,
) -> Result<()> {
    let mut advertised_oids: HashSet<ObjectId> = HashSet::new();
    let mut tip_roots: Vec<ObjectId> = Vec::new();
    for r in adv_refs {
        if r.unborn || r.id.is_null() {
            continue;
        }
        advertised_oids.insert(r.id);
        tip_roots.push(r.id);
        if let Some(peeled) = r.peeled {
            advertised_oids.insert(peeled);
        }
    }

    let mut reachable_cache: Option<HashSet<ObjectId>> = None;

    for &want in wants {
        if !odb.exists(&want)? {
            return Err(Error::Rejected(format!(
                "upload-pack: not our ref {}",
                want.to_hex()
            )));
        }
        if advertised_oids.contains(&want) {
            continue;
        }
        if allow_any_existing {
            continue;
        }
        if allow_reachable {
            let reachable = match &reachable_cache {
                Some(set) => set,
                None => {
                    let mut set = HashSet::new();
                    mark_reachable(odb, &tip_roots, &mut set, None, None, true)?;
                    reachable_cache = Some(set);
                    reachable_cache.as_ref().unwrap()
                }
            };
            if reachable.contains(&want) {
                continue;
            }
        }
        return Err(Error::Rejected(format!(
            "upload-pack: not our ref {}",
            want.to_hex()
        )));
    }

    Ok(())
}

// ============================================================================
// upload_pack (protocol v1 and v2)
// ============================================================================

/// Serves `git-upload-pack` over `input`/`output`.
pub fn upload_pack<R: BufRead, W: Write>(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    input: &mut R,
    output: &mut W,
    options: &UploadPackOptions,
) -> Result<()> {
    if options.protocol_v2 {
        upload_pack_v2(repo, odb, refs, input, output, options)
    } else {
        upload_pack_v1(repo, odb, refs, input, output, options)
    }
}

fn build_v1_upload_pack_caps(options: &UploadPackOptions) -> Capabilities {
    let mut caps = Capabilities::new();
    caps.push("multi_ack");
    caps.push("multi_ack_detailed");
    caps.push("no-done");
    caps.push("side-band");
    caps.push("side-band-64k");
    caps.push("ofs-delta");
    caps.push("thin-pack");
    caps.push("no-progress");
    caps.push("include-tag");
    caps.push("allow-tip-sha1-in-want");
    if options.allow_reachable_sha1_in_want {
        caps.push("allow-reachable-sha1-in-want");
    }
    if options.allow_filter {
        caps.push("filter");
    }
    caps.push_kv("object-format", "sha1");
    caps.push_kv("agent", AGENT_STRING);
    caps
}

fn upload_pack_v1<R: BufRead, W: Write>(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    input: &mut R,
    output: &mut W,
    options: &UploadPackOptions,
) -> Result<()> {
    let adv_refs = collect_advertised_refs(odb, refs, true, true, true)?;
    let server_caps = build_v1_upload_pack_caps(options);

    let mut reader = PktLineReader::new(input);
    let mut writer = PktLineWriter::new(output);

    if options.advertise_refs {
        write_v1_advertisement(&mut writer, &adv_refs, &server_caps)?;
        writer.flush()?;
        return Ok(());
    }

    if !options.stateless_rpc {
        write_v1_advertisement(&mut writer, &adv_refs, &server_caps)?;
        writer.flush()?;
    }

    // Phase 1: Read `want`/`filter` lines until flush (or clean EOF if client disconnects).
    let mut wants: Vec<ObjectId> = Vec::new();
    let mut client_caps = Capabilities::new();
    let mut filter_spec: Option<ObjectFilter> = None;

    match reader.read_packet_opt()? {
        None | Some(Packet::Flush) => return Ok(()),
        Some(Packet::Data(first)) => {
            if let Some(spec) = parse_v1_filter_line(&first, options.allow_filter)? {
                filter_spec = Some(spec);
            } else {
                parse_v1_want_line(&first, true, &mut wants, &mut client_caps)?;
            }
        }
        Some(Packet::Delim | Packet::ResponseEnd) => {
            return Err(Error::Protocol(
                "unexpected delim/response-end in v1 upload-pack want phase".into(),
            ));
        }
    }

    loop {
        match reader.read_packet()? {
            Packet::Flush => break,
            Packet::Data(raw) => {
                if let Some(spec) = parse_v1_filter_line(&raw, options.allow_filter)? {
                    filter_spec = Some(spec);
                } else {
                    parse_v1_want_line(&raw, false, &mut wants, &mut client_caps)?;
                }
            }
            Packet::Delim | Packet::ResponseEnd => {
                return Err(Error::Protocol(
                    "unexpected delim/response-end in v1 upload-pack want phase".into(),
                ));
            }
        }
    }

    if wants.is_empty() {
        return Ok(());
    }

    // Refuse out-of-scope shallow capabilities, but accept `filter` when allow_filter is set.
    check_server_capabilities(&client_caps, options.allow_filter)?;
    if let Some(fmt) = client_caps.get("object-format") {
        if fmt != "sha1" {
            return Err(Error::Unsupported(format!(
                "unsupported object-format '{}'",
                fmt
            )));
        }
    }

    if let Err(err) = validate_wants(
        odb,
        &adv_refs,
        &wants,
        options.allow_reachable_sha1_in_want,
        options.allow_reachable_sha1_in_want || options.allow_filter,
    ) {
        let _ = writer.write_text(&format!("ERR {}", err));
        let _ = writer.flush();
        return Err(err);
    }

    let multi_ack_detailed = client_caps.has("multi_ack_detailed");
    let multi_ack = !multi_ack_detailed && client_caps.has("multi_ack");
    let no_done = client_caps.has("no-done");
    let use_sideband_64k = client_caps.has("side-band-64k");
    let use_sideband = !use_sideband_64k && client_caps.has("side-band");
    let use_ofs_delta = client_caps.has("ofs-delta");
    let include_tag = client_caps.has("include-tag");
    let no_progress = client_caps.has("no-progress");

    // Phase 2: Read `have` / `done` negotiation loop.
    let mut haves: Vec<ObjectId> = Vec::new();
    let mut last_common: Option<ObjectId> = None;
    let mut sent_final_ack = false;

    loop {
        match reader.read_packet_opt()? {
            None => {
                // Client disconnected before sending `done`.
                return Ok(());
            }
            Some(Packet::Data(raw)) => {
                let line = std::str::from_utf8(strip_pkt_lf(&raw))
                    .map_err(|_| Error::Protocol("non-UTF-8 negotiation line".into()))?;
                check_unsupported_request_line(line)?;

                if line == "done" {
                    break;
                } else if let Some(hex) = line.strip_prefix("have ") {
                    let oid = ObjectId::from_hex(hex.trim()).map_err(|_| {
                        Error::Protocol(format!("invalid OID '{}' in have line", hex.trim()))
                    })?;
                    if odb.exists(&oid)? {
                        haves.push(oid);
                        last_common = Some(oid);
                        if multi_ack_detailed {
                            writer.write_text(&format!("ACK {} common", oid.to_hex()))?;
                        } else if multi_ack {
                            writer.write_text(&format!("ACK {} continue", oid.to_hex()))?;
                        }
                    }
                } else {
                    return Err(Error::Protocol(format!(
                        "unexpected upload-pack negotiation line '{}'",
                        line
                    )));
                }
            }
            Some(Packet::Flush) => {
                if multi_ack_detailed {
                    if let Some(common) = last_common {
                        if all_wants_have_common_ancestor(odb, &wants, &haves)? {
                            writer.write_text(&format!("ACK {} ready", common.to_hex()))?;
                            if no_done {
                                writer.write_text(&format!("ACK {}", common.to_hex()))?;
                                writer.flush()?;
                                sent_final_ack = true;
                                break;
                            }
                        }
                    }
                    writer.write_text("NAK")?;
                    writer.flush()?;
                } else if multi_ack {
                    writer.write_text("NAK")?;
                    writer.flush()?;
                } else if let Some(common) = last_common {
                    // Basic v1 (without multi_ack): first common ACK terminates negotiation.
                    writer.write_text(&format!("ACK {}", common.to_hex()))?;
                    writer.flush()?;
                    sent_final_ack = true;
                    break;
                } else {
                    writer.write_text("NAK")?;
                    writer.flush()?;
                }

                if options.stateless_rpc {
                    return Ok(());
                }
            }
            Some(Packet::Delim | Packet::ResponseEnd) => {
                return Err(Error::Protocol(
                    "unexpected delim/response-end in v1 upload-pack negotiation".into(),
                ));
            }
        }
    }

    // Final ACK/NAK after `done`.
    if !sent_final_ack {
        if let Some(common) = last_common {
            writer.write_text(&format!("ACK {}", common.to_hex()))?;
        } else {
            writer.write_text("NAK")?;
        }
        writer.flush()?;
    }

    // Phase 3: Compute object closure and stream packfile.
    let mut oids =
        collect_objects_to_send_lazy(repo, odb, &wants, &haves, filter_spec.as_ref())?;
    if include_tag {
        append_included_tags(odb, refs, &mut oids, &haves)?;
    }
    let pack_bytes = build_pack_bytes(odb, &oids, use_ofs_delta)?;

    if use_sideband_64k {
        let mut sb = SidebandWriter::new(writer);
        if !no_progress && options.sideband {
            sb.write_progress(
                format!("Enumerating objects: {}, done.\n", oids.len()).as_bytes(),
            )?;
        }
        sb.write_data(&pack_bytes)?;
        sb.write_flush()?;
        sb.flush()?;
    } else if use_sideband {
        let mut sb = SidebandWriter::with_max_packet_size(writer, SIDEBAND_SMALL_MAX_LEN)?;
        if !no_progress && options.sideband {
            sb.write_progress(
                format!("Enumerating objects: {}, done.\n", oids.len()).as_bytes(),
            )?;
        }
        sb.write_data(&pack_bytes)?;
        sb.write_flush()?;
        sb.flush()?;
    } else {
        let raw_out = writer.into_inner();
        raw_out.write_all(&pack_bytes)?;
        raw_out.flush()?;
    }

    Ok(())
}

fn parse_v1_filter_line(raw: &[u8], allow_filter: bool) -> Result<Option<ObjectFilter>> {
    let line = std::str::from_utf8(strip_pkt_lf(raw))
        .map_err(|_| Error::Protocol("non-UTF-8 filter line".into()))?;
    let Some(spec) = line.strip_prefix("filter ") else {
        return Ok(None);
    };
    if !allow_filter {
        return Err(Error::Unsupported(
            "partial clone 'filter' feature is not supported".into(),
        ));
    }
    Ok(Some(parse_filter(spec.trim())))
}

fn check_server_capabilities(caps: &Capabilities, allow_filter: bool) -> Result<()> {
    for cap in caps.iter() {
        if allow_filter && cap.name == "filter" {
            continue;
        }
        crate::protocol::check_unsupported_feature_token(&cap.name)?;
    }
    Ok(())
}

fn parse_v1_want_line(
    raw: &[u8],
    is_first: bool,
    wants: &mut Vec<ObjectId>,
    client_caps: &mut Capabilities,
) -> Result<()> {
    let line = std::str::from_utf8(strip_pkt_lf(raw))
        .map_err(|_| Error::Protocol("non-UTF-8 want line".into()))?;
    check_unsupported_request_line(line)?;

    let Some(rest) = line.strip_prefix("want ") else {
        return Err(Error::Protocol(format!(
            "expected 'want <oid>' line, got '{}'",
            line
        )));
    };

    let (oid_hex, cap_part) = match rest.split_once(' ') {
        Some((oid, caps)) => (oid, Some(caps)),
        None => (rest, None),
    };

    let oid = ObjectId::from_hex(oid_hex)
        .map_err(|_| Error::Protocol(format!("invalid want OID '{}'", oid_hex)))?;
    if !wants.contains(&oid) {
        wants.push(oid);
    }

    if let Some(caps) = cap_part {
        if is_first {
            *client_caps = Capabilities::parse_v1_str(caps);
        } else if !caps.trim().is_empty() {
            return Err(Error::Protocol(
                "capabilities are only allowed on the first want line".into(),
            ));
        }
    }

    Ok(())
}

fn build_v2_upload_pack_caps(options: &UploadPackOptions) -> Capabilities {
    let mut caps = Capabilities::new();
    caps.push_kv("agent", AGENT_STRING);
    caps.push_kv("ls-refs", "unborn");
    let fetch_features = if options.allow_filter {
        "wait-for-done filter"
    } else {
        "wait-for-done"
    };
    caps.push_kv("fetch", fetch_features);
    caps.push_kv("object-format", "sha1");
    caps
}

fn upload_pack_v2<R: BufRead, W: Write>(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    input: &mut R,
    output: &mut W,
    options: &UploadPackOptions,
) -> Result<()> {
    let server_caps = build_v2_upload_pack_caps(options);
    let mut reader = PktLineReader::new(input);
    let mut writer = PktLineWriter::new(output);

    if options.advertise_refs {
        write_v2_advertisement(&mut writer, &server_caps)?;
        writer.flush()?;
        return Ok(());
    }

    if !options.stateless_rpc {
        write_v2_advertisement(&mut writer, &server_caps)?;
        writer.flush()?;
    }

    loop {
        // Read command header block up to delim (`0001`) or flush (`0000`).
        let first_pkt = match reader.read_packet_opt()? {
            None | Some(Packet::Flush) => return Ok(()),
            Some(Packet::Data(d)) => d,
            Some(Packet::Delim | Packet::ResponseEnd) => {
                return Err(Error::Protocol(
                    "unexpected delim/response-end before v2 command".into(),
                ));
            }
        };

        let mut header_lines = vec![first_pkt];
        let term = loop {
            match reader.read_packet()? {
                Packet::Data(d) => header_lines.push(d),
                Packet::Delim => break Packet::Delim,
                Packet::Flush => break Packet::Flush,
                Packet::ResponseEnd => {
                    return Err(Error::Protocol(
                        "unexpected response-end in v2 command header".into(),
                    ));
                }
            }
        };

        let mut command: Option<String> = None;
        let mut client_caps = Capabilities::new();
        for raw in &header_lines {
            let text = std::str::from_utf8(strip_pkt_lf(raw))
                .map_err(|_| Error::Protocol("non-UTF-8 v2 header line".into()))?;
            if let Some(cmd) = text.strip_prefix("command=") {
                if command.is_some() {
                    return Err(Error::Protocol("duplicate command= line in v2 request".into()));
                }
                command = Some(cmd.to_string());
            } else if !text.is_empty() {
                let cap = crate::protocol::Capability::parse(text);
                match cap.value {
                    Some(v) => client_caps.push_kv(cap.name, v),
                    None => client_caps.push(cap.name),
                }
            }
        }
        check_server_capabilities(&client_caps, options.allow_filter)?;
        if let Some(fmt) = client_caps.get("object-format") {
            if !fmt.is_empty() && fmt != "sha1" {
                return Err(Error::Unsupported(format!(
                    "unsupported object-format '{}'",
                    fmt
                )));
            }
        }

        let args = if term == Packet::Delim {
            reader.read_until_flush()?
        } else {
            Vec::new()
        };

        let cmd = command.ok_or_else(|| {
            Error::Protocol("missing 'command=' header in protocol v2 request".into())
        })?;

        match cmd.as_str() {
            "ls-refs" => {
                let req = parse_ls_refs_args(&args)?;
                let adv_refs = collect_advertised_refs(odb, refs, true, true, true)?;
                write_v2_ls_refs_response(&mut writer, &adv_refs, &req)?;
                writer.flush()?;
            }
            "fetch" => {
                writer = handle_v2_fetch(repo, odb, refs, &args, writer, options)?;
            }
            other => {
                return Err(Error::Protocol(format!(
                    "unknown protocol v2 command '{}'",
                    other
                )));
            }
        }

        if options.stateless_rpc {
            return Ok(());
        }
    }
}

fn handle_v2_fetch<W: Write>(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    args: &[Vec<u8>],
    mut writer: PktLineWriter<W>,
    options: &UploadPackOptions,
) -> Result<PktLineWriter<W>> {
    let mut wants: Vec<ObjectId> = Vec::new();
    let mut wanted_refs: Vec<(ObjectId, String)> = Vec::new();
    let mut haves: Vec<ObjectId> = Vec::new();
    let mut done = false;
    let mut wait_for_done = false;
    let mut ofs_delta = false;
    let mut include_tag = false;
    let mut no_progress = false;
    let mut filter_spec: Option<ObjectFilter> = None;

    for raw in args {
        let line = std::str::from_utf8(strip_pkt_lf(raw))
            .map_err(|_| Error::Protocol("non-UTF-8 v2 fetch argument".into()))?;
        if line.is_empty() {
            continue;
        }
        if let Some(spec) = line.strip_prefix("filter ") {
            if !options.allow_filter {
                return Err(Error::Unsupported(
                    "partial clone 'filter' feature is not supported".into(),
                ));
            }
            filter_spec = Some(parse_filter(spec.trim()));
            continue;
        }
        // Explicitly refuse shallow / deepen* arguments; `filter` is handled above.
        check_unsupported_request_line(line)?;

        if line == "done" {
            done = true;
        } else if line == "wait-for-done" {
            wait_for_done = true;
        } else if line == "ofs-delta" {
            ofs_delta = true;
        } else if line == "thin-pack" {
            // Accepted; server packs are self-contained or valid against haves.
        } else if line == "include-tag" {
            include_tag = true;
        } else if line == "no-progress" {
            no_progress = true;
        } else if let Some(hex) = line.strip_prefix("want ") {
            let oid = ObjectId::from_hex(hex.trim()).map_err(|_| {
                Error::Protocol(format!("invalid want OID '{}'", hex.trim()))
            })?;
            if !wants.contains(&oid) {
                wants.push(oid);
            }
        } else if let Some(refname) = line.strip_prefix("want-ref ") {
            let oid = refs.resolve(refname.trim())?.ok_or_else(|| {
                Error::Rejected(format!("upload-pack: unknown want-ref '{}'", refname.trim()))
            })?;
            if !wants.contains(&oid) {
                wants.push(oid);
            }
            wanted_refs.push((oid, refname.trim().to_string()));
        } else if let Some(hex) = line.strip_prefix("have ") {
            let oid = ObjectId::from_hex(hex.trim()).map_err(|_| {
                Error::Protocol(format!("invalid have OID '{}'", hex.trim()))
            })?;
            haves.push(oid);
        } else {
            return Err(Error::Protocol(format!(
                "unknown v2 fetch argument '{}'",
                line
            )));
        }
    }

    let adv_refs = collect_advertised_refs(odb, refs, true, false, true)?;
    if let Err(err) = validate_wants(
        odb,
        &adv_refs,
        &wants,
        options.allow_reachable_sha1_in_want,
        options.allow_reachable_sha1_in_want || options.allow_filter,
    ) {
        let _ = writer.write_text(&format!("ERR {}", err));
        let _ = writer.flush();
        return Err(err);
    }

    let mut common_haves: Vec<ObjectId> = Vec::new();
    for oid in haves {
        if odb.exists(&oid)? {
            common_haves.push(oid);
        }
    }

    let ready_without_done = !done
        && !wait_for_done
        && !common_haves.is_empty()
        && all_wants_have_common_ancestor(odb, &wants, &common_haves)?;

    if !done && !ready_without_done {
        writer.write_text("acknowledgments")?;
        if common_haves.is_empty() {
            writer.write_text("NAK")?;
        } else {
            for oid in &common_haves {
                writer.write_text(&format!("ACK {}", oid.to_hex()))?;
            }
        }
        writer.write_flush()?;
        writer.flush()?;
        return Ok(writer);
    }

    if ready_without_done {
        writer.write_text("acknowledgments")?;
        for oid in &common_haves {
            writer.write_text(&format!("ACK {}", oid.to_hex()))?;
        }
        writer.write_text("ready")?;
        writer.write_delim()?;
    }

    if !wanted_refs.is_empty() {
        writer.write_text("wanted-refs")?;
        for (oid, name) in &wanted_refs {
            writer.write_text(&format!("{} {}", oid.to_hex(), name))?;
        }
        writer.write_delim()?;
    }

    let mut oids =
        collect_objects_to_send_lazy(repo, odb, &wants, &common_haves, filter_spec.as_ref())?;
    if include_tag {
        append_included_tags(odb, refs, &mut oids, &common_haves)?;
    }
    let pack_bytes = build_pack_bytes(odb, &oids, ofs_delta)?;

    writer.write_text("packfile")?;
    let mut sb = SidebandWriter::new(writer);
    if !no_progress && options.sideband {
        sb.write_progress(
            format!("Enumerating objects: {}, done.\n", oids.len()).as_bytes(),
        )?;
    }
    sb.write_data(&pack_bytes)?;
    sb.write_flush()?;
    sb.flush()?;
    Ok(sb.into_inner())
}

// ============================================================================
// receive_pack
// ============================================================================

#[derive(Clone, Debug)]
struct ReceiveCommand {
    old_oid: ObjectId,
    new_oid: ObjectId,
    refname: String,
    error: Option<String>,
}

fn build_receive_pack_caps(options: &ReceivePackOptions) -> Capabilities {
    let mut caps = Capabilities::new();
    caps.push("report-status");
    caps.push("report-status-v2");
    if options.allow_delete {
        caps.push("delete-refs");
    }
    caps.push("side-band-64k");
    caps.push("ofs-delta");
    caps.push("atomic");
    caps.push("quiet");
    caps.push("push-options");
    caps.push_kv("object-format", "sha1");
    caps.push_kv("agent", AGENT_STRING);
    caps
}

/// Serves `git-receive-pack` over `input`/`output`.
pub fn receive_pack<R: BufRead, W: Write>(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    input: &mut R,
    output: &mut W,
    options: &ReceivePackOptions,
) -> Result<()> {
    let adv_refs = collect_advertised_refs(odb, refs, false, false, false)?;
    let server_caps = build_receive_pack_caps(options);

    let mut reader = PktLineReader::new(input);
    let mut writer = PktLineWriter::new(output);

    if options.advertise_refs {
        write_v1_advertisement(&mut writer, &adv_refs, &server_caps)?;
        writer.flush()?;
        return Ok(());
    }

    if !options.stateless_rpc {
        write_v1_advertisement(&mut writer, &adv_refs, &server_caps)?;
        writer.flush()?;
    }

    // Phase 1: Read ref update commands until flush (or clean EOF if client disconnects).
    let mut commands: Vec<ReceiveCommand> = Vec::new();
    let mut client_caps = Capabilities::new();

    match reader.read_packet_opt()? {
        None | Some(Packet::Flush) => return Ok(()),
        Some(Packet::Data(first)) => {
            commands.push(parse_receive_command_line(&first, true, &mut client_caps)?);
        }
        Some(Packet::Delim | Packet::ResponseEnd) => {
            return Err(Error::Protocol(
                "unexpected delim/response-end in receive-pack command list".into(),
            ));
        }
    }

    loop {
        match reader.read_packet()? {
            Packet::Flush => break,
            Packet::Data(raw) => {
                commands.push(parse_receive_command_line(&raw, false, &mut client_caps)?);
            }
            Packet::Delim | Packet::ResponseEnd => {
                return Err(Error::Protocol(
                    "unexpected delim/response-end in receive-pack command list".into(),
                ));
            }
        }
    }

    if commands.is_empty() {
        return Ok(());
    }

    if let Some(fmt) = client_caps.get("object-format") {
        if fmt != "sha1" {
            return Err(Error::Unsupported(format!(
                "unsupported object-format '{}'",
                fmt
            )));
        }
    }

    let report_status = client_caps.has("report-status") || client_caps.has("report-status-v2");
    let use_sideband_64k = client_caps.has("side-band-64k");
    let atomic = client_caps.has("atomic");
    let push_options_cap = client_caps.has("push-options");

    // Phase 1b: Optional push-options pkt-line block terminated by flush.
    let mut _push_options: Vec<String> = Vec::new();
    if push_options_cap {
        let opt_lines = reader.read_until_flush()?;
        for raw in opt_lines {
            let opt = std::str::from_utf8(strip_pkt_lf(&raw))
                .map_err(|_| Error::Protocol("non-UTF-8 push option".into()))?;
            _push_options.push(opt.to_string());
        }
    }

    // Phase 2: Stream and ingest packfile into a quarantine object directory (if any command
    // creates or updates a ref) without waiting for EOF on persistent bidirectional pipes.
    let needs_pack = commands.iter().any(|c| !c.new_oid.is_null());
    let mut unpack_status: std::result::Result<(), String> = Ok(());
    let mut quarantine_guard: Option<TempDirGuard> = None;

    if needs_pack {
        let q_dir = TempDirGuard::create_in(odb.objects_dir(), "incoming")?;
        fs::create_dir_all(q_dir.path().join("info"))?;
        fs::write(q_dir.path().join("info").join("alternates"), b"..\n")?;
        let q_pack_dir = q_dir.path().join("pack");
        fs::create_dir_all(&q_pack_dir)?;

        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_pack_path = q_pack_dir.join(format!(
            "tmp_incoming_{}_{}.pack",
            std::process::id(),
            seq
        ));

        let read_res = {
            let mut file_writer = BufWriter::new(File::create(&tmp_pack_path)?);
            read_pack_stream_exact(reader.get_mut(), &mut file_writer)
        };

        match read_res {
            Ok(object_count) => {
                let quarantine_odb = Odb::open(q_dir.path())?;
                if let Err(e) = ingest_pack_file(
                    &quarantine_odb,
                    tmp_pack_path,
                    object_count,
                    DEFAULT_UNPACK_LIMIT,
                ) {
                    unpack_status = Err(e.to_string());
                }
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_pack_path);
                unpack_status = Err(e.to_string());
            }
        }

        quarantine_guard = Some(q_dir);
    }

    // Phase 3: Validate connectivity & policy, migrate accepted objects out of quarantine,
    // and apply ref updates (only if pack ingestion succeeded).
    if unpack_status.is_err() {
        for cmd in &mut commands {
            cmd.error = Some("unpacker error".into());
        }
    } else {
        if let Some(q_dir) = &quarantine_guard {
            let any_missing_objects;
            let accepted_tips: Vec<ObjectId>;
            let should_apply_atomic_fail;
            {
                // Open quarantine ODB (which sees both incoming objects and main repo via `..`).
                let quarantine_odb = Odb::open(q_dir.path())?;
                validate_receive_commands(
                    repo,
                    &quarantine_odb,
                    odb,
                    refs,
                    &mut commands,
                    options,
                )?;
                should_apply_atomic_fail = atomic && commands.iter().any(|c| c.error.is_some());
                any_missing_objects = commands
                    .iter()
                    .any(|c| c.error.as_deref() == Some("missing necessary objects"));
                accepted_tips = if should_apply_atomic_fail {
                    Vec::new()
                } else {
                    commands
                        .iter()
                        .filter(|c| c.error.is_none() && !c.new_oid.is_null())
                        .map(|c| c.new_oid)
                        .collect()
                };

                if !accepted_tips.is_empty() && any_missing_objects {
                    // Mixed non-atomic batch: copy only objects reachable from accepted refs so
                    // broken objects from rejected commands never pollute the main object store.
                    migrate_reachable_objects(&quarantine_odb, odb, &accepted_tips)?;
                }
            }

            if !accepted_tips.is_empty() && !any_missing_objects {
                migrate_quarantine_dir(q_dir.path(), odb.objects_dir())?;
            }
        } else {
            validate_receive_commands(repo, odb, odb, refs, &mut commands, options)?;
        }

        apply_receive_commands(repo, refs, &mut commands, atomic)?;
    }

    // Drop quarantine directory before returning so no temporary incoming dir lingers.
    drop(quarantine_guard);

    // Phase 4: Emit report-status (raw or side-band-64k).
    if report_status {
        let mut report_buf = Vec::new();
        {
            let mut rw = PktLineWriter::new(&mut report_buf);
            match &unpack_status {
                Ok(()) => rw.write_text("unpack ok")?,
                Err(msg) => rw.write_text(&format!("unpack {}", msg))?,
            }
            for cmd in &commands {
                match &cmd.error {
                    None => rw.write_text(&format!("ok {}", cmd.refname))?,
                    Some(reason) => rw.write_text(&format!("ng {} {}", cmd.refname, reason))?,
                }
            }
            rw.write_flush()?;
        }

        if use_sideband_64k {
            let mut sb = SidebandWriter::new(writer);
            sb.write_data(&report_buf)?;
            sb.write_flush()?;
            sb.flush()?;
        } else {
            let raw_out = writer.into_inner();
            raw_out.write_all(&report_buf)?;
            raw_out.flush()?;
        }
    } else if let Err(msg) = unpack_status {
        return Err(Error::Rejected(format!("unpack failed: {}", msg)));
    }

    Ok(())
}

fn parse_receive_command_line(
    raw: &[u8],
    is_first: bool,
    client_caps: &mut Capabilities,
) -> Result<ReceiveCommand> {
    let line = strip_pkt_lf(raw);
    let (head_bytes, cap_bytes) = if is_first {
        match line.iter().position(|&b| b == 0) {
            Some(nul) => (&line[..nul], Some(&line[nul + 1..])),
            None => (line, None),
        }
    } else {
        if line.contains(&0) {
            return Err(Error::Protocol(
                "unexpected NUL byte in subsequent receive-pack command".into(),
            ));
        }
        (line, None)
    };

    if let Some(cb) = cap_bytes {
        let cap_str = std::str::from_utf8(cb)
            .map_err(|_| Error::Protocol("non-UTF-8 capabilities in receive-pack".into()))?;
        *client_caps = Capabilities::parse_v1_str(cap_str);
    }

    let head = std::str::from_utf8(head_bytes)
        .map_err(|_| Error::Protocol("non-UTF-8 receive-pack command".into()))?;
    let mut parts = head.splitn(3, ' ');
    let old_hex = parts
        .next()
        .ok_or_else(|| Error::Protocol(format!("malformed receive-pack command '{}'", head)))?;
    let new_hex = parts
        .next()
        .ok_or_else(|| Error::Protocol(format!("malformed receive-pack command '{}'", head)))?;
    let refname = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| Error::Protocol(format!("malformed receive-pack command '{}'", head)))?;

    let old_oid = ObjectId::from_hex(old_hex)
        .map_err(|_| Error::Protocol(format!("invalid old OID '{}'", old_hex)))?;
    let new_oid = ObjectId::from_hex(new_hex)
        .map_err(|_| Error::Protocol(format!("invalid new OID '{}'", new_hex)))?;

    if old_oid.is_null() && new_oid.is_null() {
        return Err(Error::Protocol(format!(
            "receive-pack command for '{}' has both old and new OIDs null",
            refname
        )));
    }

    Ok(ReceiveCommand {
        old_oid,
        new_oid,
        refname: refname.to_string(),
        error: None,
    })
}

/// Seeds `verified` with every pre-existing ref tip (and peeled annotated tag target)
/// already present in `pre_odb`, so connectivity walks stop immediately upon reaching
/// already-verified repository history.
fn seed_verified_ref_tips(
    pre_odb: &Odb,
    refs: &RefStore,
    verified: &mut HashMap<ObjectId, ObjectKind>,
) -> Result<()> {
    let mut tip_oids: Vec<ObjectId> = Vec::new();
    if let Some(head_oid) = refs.resolve("HEAD")? {
        if !head_oid.is_null() {
            tip_oids.push(head_oid);
        }
    }
    for entry in refs.list("refs/")? {
        let oid = match entry.value() {
            RefValue::Direct(id) => Some(*id),
            RefValue::Symbolic(_) => refs.resolve(entry.name().as_str())?,
        };
        if let Some(id) = oid {
            if !id.is_null() {
                tip_oids.push(id);
            }
        }
    }

    for oid in tip_oids {
        if verified.contains_key(&oid) {
            continue;
        }
        if let Some((kind, _)) = pre_odb.read_header(&oid)? {
            verified.insert(oid, kind);
            if kind == ObjectKind::Tag {
                if let Some((target_oid, target_kind)) = peel_to_non_tag(pre_odb, oid)? {
                    verified.entry(target_oid).or_insert(target_kind);
                }
            }
        }
    }

    Ok(())
}

/// Verifies full object-graph connectivity starting from `root` in `odb`.
///
/// Walks reachable commits (tree + parents), trees (recursing into subtrees and checking
/// blob presence/kind while skipping passive `160000` `FileMode::Gitlink` entries), and
/// annotated tags (target OID + target kind). Stops early when hitting objects already
/// recorded in `verified` (while still checking expected object kind).
///
/// On success, merges all newly verified objects into `verified` and returns `Ok(true)`.
/// If any referenced object is missing, has a mismatched type, or fails structural parsing,
/// leaves `verified` unmodified and returns `Ok(false)`.
fn verify_object_connectivity(
    odb: &Odb,
    root: ObjectId,
    verified: &mut HashMap<ObjectId, ObjectKind>,
) -> Result<bool> {
    let mut local_visited: HashMap<ObjectId, ObjectKind> = HashMap::new();
    let mut stack: Vec<(ObjectId, Option<ObjectKind>)> = vec![(root, None)];

    while let Some((oid, expected_kind)) = stack.pop() {
        if let Some(&known_kind) = verified.get(&oid).or_else(|| local_visited.get(&oid)) {
            if let Some(exp) = expected_kind {
                if known_kind != exp {
                    return Ok(false);
                }
            }
            continue;
        }

        // The canonical empty tree is implicitly present in every repository, even though no
        // loose/packed object exists for it, so it always satisfies tree connectivity.
        if is_empty_tree_oid(&oid) {
            if expected_kind.is_some_and(|exp| exp != ObjectKind::Tree) {
                return Ok(false);
            }
            local_visited.insert(oid, ObjectKind::Tree);
            continue;
        }

        let Some((kind, _)) = odb.read_header(&oid)? else {
            return Ok(false);
        };
        if let Some(exp) = expected_kind {
            if kind != exp {
                return Ok(false);
            }
        }

        // Blobs have no outgoing references; header presence + kind check suffices.
        if kind == ObjectKind::Blob {
            local_visited.insert(oid, ObjectKind::Blob);
            continue;
        }

        let Some(obj) = odb.read(&oid)? else {
            return Ok(false);
        };
        if obj.kind() != kind {
            return Ok(false);
        }
        local_visited.insert(oid, kind);

        match kind {
            ObjectKind::Blob => {}
            ObjectKind::Commit => {
                // Connectivity only needs tree/parent links. A structurally bad identity line
                // is a receiving-side fsck policy decision, not a missing-object error, so fall
                // back to lenient link extraction instead of rejecting the push outright.
                let (tree, parents) = match Commit::parse(obj.data()) {
                    Ok(commit) => (Some(*commit.tree()), commit.parents().to_vec()),
                    Err(_) => parse_commit_links_lenient(obj.data()),
                };
                if let Some(tree) = tree {
                    stack.push((tree, Some(ObjectKind::Tree)));
                }
                for parent in parents {
                    stack.push((parent, Some(ObjectKind::Commit)));
                }
            }
            ObjectKind::Tree => {
                let Ok(tree) = Tree::parse(obj.data()) else {
                    return Ok(false);
                };
                for entry in tree.entries() {
                    if entry.mode() == FileMode::Gitlink {
                        continue;
                    }
                    let exp = if entry.mode() == FileMode::Tree {
                        ObjectKind::Tree
                    } else {
                        ObjectKind::Blob
                    };
                    stack.push((*entry.id(), Some(exp)));
                }
            }
            ObjectKind::Tag => {
                let Ok(tag) = Tag::parse(obj.data()) else {
                    return Ok(false);
                };
                stack.push((*tag.object(), Some(tag.target_kind())));
            }
        }
    }

    verified.extend(local_visited);
    Ok(true)
}

/// Atomically moves loose objects and `.pack`/`.idx` pairs from a receive-pack quarantine
/// directory into the repository's main `objects_dir` (`.pack` before `.idx`).
fn migrate_quarantine_dir(quarantine_dir: &Path, dest_objects_dir: &Path) -> Result<()> {
    for entry_res in fs::read_dir(quarantine_dir)? {
        let entry = entry_res?;
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str.len() != 2 || !name_str.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let src_sub = entry.path();
        if !src_sub.is_dir() {
            continue;
        }
        let dst_sub = dest_objects_dir.join(name_str);
        fs::create_dir_all(&dst_sub)?;
        for obj_res in fs::read_dir(&src_sub)? {
            let obj_entry = obj_res?;
            let src_file = obj_entry.path();
            if !src_file.is_file() {
                continue;
            }
            let dst_file = dst_sub.join(obj_entry.file_name());
            if !dst_file.exists() {
                if let Err(e) = fs::rename(&src_file, &dst_file) {
                    if e.kind() != io::ErrorKind::AlreadyExists && !dst_file.exists() {
                        return Err(Error::Io(e));
                    }
                }
            }
        }
    }

    let src_pack_dir = quarantine_dir.join("pack");
    if src_pack_dir.is_dir() {
        let mut pack_files: Vec<PathBuf> = Vec::new();
        for entry_res in fs::read_dir(&src_pack_dir)? {
            let entry = entry_res?;
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("pack") {
                pack_files.push(p);
            }
        }
        if !pack_files.is_empty() {
            let dst_pack_dir = dest_objects_dir.join("pack");
            fs::create_dir_all(&dst_pack_dir)?;
            for pack_src in pack_files {
                let Some(pack_name) = pack_src.file_name() else {
                    continue;
                };
                let pack_dst = dst_pack_dir.join(pack_name);
                let idx_src = pack_src.with_extension("idx");
                let idx_dst = pack_dst.with_extension("idx");

                if !pack_dst.exists() {
                    if let Err(e) = fs::rename(&pack_src, &pack_dst) {
                        if e.kind() != io::ErrorKind::AlreadyExists && !pack_dst.exists() {
                            return Err(Error::Io(e));
                        }
                    }
                }
                if idx_src.is_file() && !idx_dst.exists() {
                    if let Err(e) = fs::rename(&idx_src, &idx_dst) {
                        if e.kind() != io::ErrorKind::AlreadyExists && !idx_dst.exists() {
                            return Err(Error::Io(e));
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

/// Selectively copies only objects reachable from `accepted_tips` that are not already in
/// `dest_odb`, used when a non-atomic push mixes valid refs and broken/incomplete refs in the
/// same pack so unreferenced broken objects never pollute the main object store.
fn migrate_reachable_objects(
    quarantine_odb: &Odb,
    dest_odb: &Odb,
    accepted_tips: &[ObjectId],
) -> Result<()> {
    let mut visited: HashSet<ObjectId> = HashSet::new();
    let mut stack: Vec<ObjectId> = Vec::with_capacity(accepted_tips.len());
    for &tip in accepted_tips {
        if visited.insert(tip) {
            stack.push(tip);
        }
    }

    while let Some(oid) = stack.pop() {
        if dest_odb.exists(&oid)? {
            continue;
        }
        let Some(obj) = quarantine_odb.read(&oid)? else {
            return Err(Error::Other(format!("missing object {}", oid.to_hex())));
        };
        dest_odb.loose().write(obj.kind(), obj.data())?;

        match obj.kind() {
            ObjectKind::Blob => {}
            ObjectKind::Commit => {
                let commit = Commit::parse(obj.data())?;
                if visited.insert(*commit.tree()) {
                    stack.push(*commit.tree());
                }
                for &parent in commit.parents() {
                    if visited.insert(parent) {
                        stack.push(parent);
                    }
                }
            }
            ObjectKind::Tree => {
                let tree = Tree::parse(obj.data())?;
                for entry in tree.entries() {
                    if entry.mode() == FileMode::Gitlink {
                        continue;
                    }
                    if visited.insert(*entry.id()) {
                        stack.push(*entry.id());
                    }
                }
            }
            ObjectKind::Tag => {
                let tag = Tag::parse(obj.data())?;
                if visited.insert(*tag.object()) {
                    stack.push(*tag.object());
                }
            }
        }
    }

    Ok(())
}

fn validate_receive_commands(
    repo: &RepoPaths,
    odb: &Odb,
    pre_odb: &Odb,
    refs: &RefStore,
    commands: &mut [ReceiveCommand],
    options: &ReceivePackOptions,
) -> Result<()> {
    let checked_out_branch = if !repo.is_bare() {
        match refs.read("HEAD")? {
            Some(RefValue::Symbolic(target)) => Some(target),
            _ => None,
        }
    } else {
        None
    };

    // Seed already-existing ref tips from the pre-push ODB for fast connectivity checks.
    let mut verified_connected: HashMap<ObjectId, ObjectKind> = HashMap::new();
    if commands.iter().any(|c| !c.new_oid.is_null()) {
        seed_verified_ref_tips(pre_odb, refs, &mut verified_connected)?;
    }

    // Detect duplicate refnames and intra-batch directory/file conflicts among creates/updates.
    let mut seen_refs: HashSet<String> = HashSet::new();
    let active_names: Vec<String> = commands
        .iter()
        .filter(|c| !c.new_oid.is_null())
        .map(|c| c.refname.clone())
        .collect();

    for cmd in commands.iter_mut() {
        if !seen_refs.insert(cmd.refname.clone()) {
            cmd.error = Some("duplicate ref update".into());
            continue;
        }

        if !cmd.refname.starts_with("refs/") || RefName::new(&cmd.refname).is_err() {
            cmd.error = Some("funny refname".into());
            continue;
        }

        // Intra-batch D/F conflict check (`refs/heads/a` vs `refs/heads/a/b`).
        if !cmd.new_oid.is_null() {
            let prefix = format!("{}/", cmd.refname);
            let df_conflict = active_names.iter().any(|other| {
                other != &cmd.refname
                    && (other.starts_with(&prefix)
                        || cmd.refname.starts_with(&format!("{}/", other)))
            });
            if df_conflict {
                cmd.error = Some("directory/file conflict".into());
                continue;
            }
        }

        let current_oid = refs.resolve(&cmd.refname)?.unwrap_or_else(ObjectId::null);
        if current_oid != cmd.old_oid {
            cmd.error = Some("failed to lock".into());
            continue;
        }

        let is_checked_out = checked_out_branch.as_deref() == Some(cmd.refname.as_str());

        if cmd.new_oid.is_null() {
            // Delete ref.
            if !options.allow_delete {
                cmd.error = Some("deletion prohibited".into());
                continue;
            }
            if is_checked_out && !options.allow_update_current {
                cmd.error = Some("deletion of the current branch prohibited".into());
                continue;
            }
            if current_oid.is_null() {
                cmd.error = Some("ref does not exist".into());
                continue;
            }
        } else {
            // Create or update ref: verify full object-graph reachability/connectivity.
            if !verify_object_connectivity(odb, cmd.new_oid, &mut verified_connected)? {
                cmd.error = Some("missing necessary objects".into());
                continue;
            }
            if is_checked_out && !options.allow_update_current {
                cmd.error = Some("branch is currently checked out".into());
                continue;
            }
            if !cmd.old_oid.is_null()
                && !options.allow_non_fast_forward
                && !is_ancestor(odb, cmd.old_oid, cmd.new_oid)?
            {
                cmd.error = Some("non-fast-forward".into());
                continue;
            }
        }
    }

    Ok(())
}

fn apply_receive_commands(
    repo: &RepoPaths,
    refs: &RefStore,
    commands: &mut [ReceiveCommand],
    atomic: bool,
) -> Result<()> {
    if atomic && commands.iter().any(|c| c.error.is_some()) {
        for cmd in commands.iter_mut() {
            if cmd.error.is_none() {
                cmd.error = Some("atomic push failed".into());
            }
        }
        return Ok(());
    }

    // Apply validated delete commands before creates/updates so batches that replace
    // `refs/heads/a` with `refs/heads/a/b` (or vice versa) in any wire order succeed cleanly.
    let mut apply_order: Vec<usize> = Vec::with_capacity(commands.len());
    for (idx, cmd) in commands.iter().enumerate() {
        if cmd.error.is_none() && cmd.new_oid.is_null() {
            apply_order.push(idx);
        }
    }
    for (idx, cmd) in commands.iter().enumerate() {
        if cmd.error.is_none() && !cmd.new_oid.is_null() {
            apply_order.push(idx);
        }
    }

    // Track applied mutations so atomic pushes can roll back cleanly in reverse order.
    struct AppliedChange {
        refname: RefName,
        old_oid: ObjectId,
        was_delete: bool,
    }
    let mut applied: Vec<AppliedChange> = Vec::new();
    let mut atomic_aborted = false;

    for idx in apply_order {
        let cmd = &mut commands[idx];
        let Ok(ref_name) = RefName::new(&cmd.refname) else {
            cmd.error = Some("funny refname".into());
            if atomic {
                atomic_aborted = true;
                break;
            }
            continue;
        };

        let log_msg = if repo.is_bare() { None } else { Some("push") };
        let res = if cmd.new_oid.is_null() {
            refs.delete(&ref_name, Some(&cmd.old_oid))
        } else {
            refs.update_no_deref(&ref_name, &cmd.new_oid, Some(&cmd.old_oid), log_msg)
        };

        match res {
            Ok(()) => {
                applied.push(AppliedChange {
                    refname: ref_name,
                    old_oid: cmd.old_oid,
                    was_delete: cmd.new_oid.is_null(),
                });
            }
            Err(e) => {
                cmd.error = Some(e.to_string());
                if atomic {
                    atomic_aborted = true;
                    break;
                }
            }
        }
    }

    if atomic_aborted {
        // Roll back previously applied updates in reverse order (creates/updates first, then
        // deleted refs restored).
        for change in applied.into_iter().rev() {
            if change.was_delete || !change.old_oid.is_null() {
                let _ = refs.update_no_deref(&change.refname, &change.old_oid, None, None);
            } else {
                let _ = refs.delete(&change.refname, None);
            }
        }
        for cmd in commands.iter_mut() {
            if cmd.error.is_none() {
                cmd.error = Some("atomic push failed".into());
            }
        }
    }

    Ok(())
}

// ============================================================================
// upload_archive (POSIX ustar tar + optional gzip over pkt-line/sideband)
// ============================================================================

/// Serves `git-upload-archive` over `input`/`output`.
pub fn upload_archive<R: BufRead, W: Write>(
    _repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    input: &mut R,
    output: &mut W,
    options: &UploadArchiveOptions,
) -> Result<()> {
    let mut reader = PktLineReader::new(input);
    let mut writer = PktLineWriter::new(output);

    let mut args: Vec<String> = Vec::new();
    loop {
        match reader.read_packet_opt()? {
            None | Some(Packet::Flush) => break,
            Some(Packet::Data(raw)) => {
                let line = std::str::from_utf8(strip_pkt_lf(&raw))
                    .map_err(|_| Error::Protocol("non-UTF-8 upload-archive argument".into()))?;
                let arg = line.strip_prefix("argument ").ok_or_else(|| {
                    Error::Protocol(format!("expected 'argument <arg>', got '{}'", line))
                })?;
                args.push(arg.to_string());
            }
            Some(Packet::Delim | Packet::ResponseEnd) => {
                return Err(Error::Protocol(
                    "unexpected delim/response-end in upload-archive".into(),
                ));
            }
        }
    }

    let parsed = match parse_archive_args(&args, options) {
        Ok(p) => p,
        Err(e) => {
            let _ = writer.write_text(&format!("NACK {}", e));
            let _ = writer.write_flush();
            let _ = writer.flush();
            return Err(e);
        }
    };

    let (tree_id, mtime) = match resolve_archive_tree(odb, refs, &parsed.treeish) {
        Ok(v) => v,
        Err(e) => {
            let _ = writer.write_text(&format!("NACK {}", e));
            let _ = writer.write_flush();
            let _ = writer.flush();
            return Err(e);
        }
    };

    // Handshake accepted: send ACK + flush before switching to sideband stream.
    writer.write_text("ACK")?;
    writer.write_flush()?;
    writer.flush()?;

    let mut sb = SidebandWriter::new(writer);
    let archive_res = build_archive_bytes(
        odb,
        tree_id,
        mtime,
        &parsed.prefix,
        &parsed.paths,
        &parsed.format,
    );

    match archive_res {
        Ok(bytes) => {
            sb.write_data(&bytes)?;
            sb.write_flush()?;
            sb.flush()?;
            Ok(())
        }
        Err(e) => {
            let _ = sb.write_error(format!("fatal: {}\n", e).as_bytes());
            let _ = sb.write_flush();
            let _ = sb.flush();
            Err(e)
        }
    }
}

struct ParsedArchiveArgs {
    prefix: String,
    format: String,
    treeish: String,
    paths: Vec<String>,
}

fn parse_archive_args(
    args: &[String],
    options: &UploadArchiveOptions,
) -> Result<ParsedArchiveArgs> {
    let mut prefix = String::new();
    let mut format = options
        .default_format
        .clone()
        .unwrap_or_else(|| "tar".to_string());
    let mut positional: Vec<String> = Vec::new();
    let mut end_of_opts = false;
    let mut i = 0;

    while i < args.len() {
        let arg = &args[i];
        if !end_of_opts {
            if arg == "--" {
                end_of_opts = true;
                i += 1;
                continue;
            }
            if let Some(val) = arg.strip_prefix("--prefix=") {
                prefix = val.to_string();
                i += 1;
                continue;
            }
            if arg == "--prefix" {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    Error::Protocol("--prefix requires a value".into())
                })?;
                prefix = val.clone();
                i += 1;
                continue;
            }
            if let Some(val) = arg.strip_prefix("--format=") {
                format = val.to_string();
                i += 1;
                continue;
            }
            if arg == "--format" {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    Error::Protocol("--format requires a value".into())
                })?;
                format = val.clone();
                i += 1;
                continue;
            }
            if arg == "-v" || arg == "--verbose" || arg == "--worktree-attributes" {
                i += 1;
                continue;
            }
            if arg.starts_with('-') {
                return Err(Error::Unsupported(format!(
                    "unsupported upload-archive option '{}'",
                    arg
                )));
            }
        }
        positional.push(arg.clone());
        i += 1;
    }

    if format != "tar" && format != "tar.gz" && format != "tgz" {
        return Err(Error::Unsupported(format!(
            "unsupported archive format '{}'",
            format
        )));
    }

    let treeish = positional
        .first()
        .cloned()
        .ok_or_else(|| Error::Protocol("upload-archive requires a <tree-ish> argument".into()))?;
    let paths = positional[1..].to_vec();

    Ok(ParsedArchiveArgs {
        prefix,
        format,
        treeish,
        paths,
    })
}

fn resolve_rev_oid(odb: &Odb, refs: &RefStore, rev: &str) -> Result<ObjectId> {
    // 1. Direct ref or symbolic ref (HEAD, refs/heads/..., refs/tags/...).
    if let Some(oid) = refs.resolve(rev)? {
        return Ok(oid);
    }
    for prefix in ["refs/heads/", "refs/tags/", "refs/remotes/"] {
        if let Some(oid) = refs.resolve(&format!("{}{}", prefix, rev))? {
            return Ok(oid);
        }
    }
    // 2. Full or abbreviated hex OID.
    if let Ok(oid) = ObjectId::from_hex(rev) {
        if odb.exists(&oid)? {
            return Ok(oid);
        }
    }
    if rev.len() >= 4 && rev.len() < 40 && rev.bytes().all(|b| b.is_ascii_hexdigit()) {
        let matches = odb.resolve_prefix(rev)?;
        if matches.len() == 1 {
            return Ok(matches[0]);
        }
    }
    Err(Error::Rejected(format!("not a valid object name: {}", rev)))
}

fn resolve_archive_tree(
    odb: &Odb,
    refs: &RefStore,
    treeish: &str,
) -> Result<(ObjectId, u64)> {
    let (rev_part, subpath) = match treeish.split_once(':') {
        Some((r, p)) => (r, Some(p)),
        None => (treeish, None),
    };

    let oid = resolve_rev_oid(odb, refs, rev_part)?;
    let (peeled_oid, kind) = peel_to_non_tag(odb, oid)?
        .ok_or_else(|| Error::Rejected(format!("missing object {}", oid.to_hex())))?;

    let (mut tree_id, mtime) = match kind {
        ObjectKind::Commit => {
            let obj = odb
                .read(&peeled_oid)?
                .ok_or_else(|| Error::Rejected(format!("missing commit {}", peeled_oid.to_hex())))?;
            let commit = Commit::parse(obj.data())?;
            let secs = commit.committer().when().seconds().max(0) as u64;
            (*commit.tree(), secs)
        }
        ObjectKind::Tree => (peeled_oid, 0),
        _ => {
            return Err(Error::Rejected(format!(
                "not a tree object: {}",
                treeish
            )));
        }
    };

    if let Some(sub) = subpath {
        let clean = sub.trim_matches('/');
        if !clean.is_empty() {
            for comp in clean.split('/') {
                let obj = odb
                    .read(&tree_id)?
                    .ok_or_else(|| Error::Rejected(format!("missing tree {}", tree_id.to_hex())))?;
                let tree = Tree::parse(obj.data())?;
                let entry = tree
                    .entries()
                    .iter()
                    .find(|e| e.name() == comp.as_bytes())
                    .ok_or_else(|| {
                        Error::Rejected(format!("path '{}' not found in {}", sub, rev_part))
                    })?;
                if entry.mode() != FileMode::Tree {
                    return Err(Error::Rejected(format!(
                        "path '{}' is not a tree in {}",
                        sub, rev_part
                    )));
                }
                tree_id = *entry.id();
            }
        }
    }

    Ok((tree_id, mtime))
}

fn build_archive_bytes(
    odb: &Odb,
    root_tree: ObjectId,
    mtime: u64,
    prefix: &str,
    path_filters: &[String],
    format: &str,
) -> Result<Vec<u8>> {
    let mut tar = Vec::new();

    // Emit directory headers for leading `--prefix` components ending in `/`.
    if !prefix.is_empty() && prefix.ends_with('/') {
        let mut accum = String::new();
        for comp in prefix.split('/').filter(|c| !c.is_empty()) {
            accum.push_str(comp);
            accum.push('/');
            write_tar_entry(&mut tar, accum.as_bytes(), 0o755, b'5', mtime, b"", b"")?;
        }
    }

    let normalized_filters: Vec<String> = path_filters
        .iter()
        .map(|p| p.trim_matches('/').to_string())
        .filter(|p| !p.is_empty())
        .collect();

    write_tree_to_tar(
        odb,
        root_tree,
        "",
        prefix,
        mtime,
        &normalized_filters,
        &mut tar,
    )?;

    // End-of-archive marker: two 512-byte zero blocks.
    tar.resize(tar.len() + 1024, 0);

    if format == "tar.gz" || format == "tgz" {
        wrap_gzip(&tar)
    } else {
        Ok(tar)
    }
}

fn path_matches_filters(rel_path: &str, is_dir: bool, filters: &[String]) -> bool {
    if filters.is_empty() {
        return true;
    }
    for f in filters {
        if rel_path == f || rel_path.starts_with(&format!("{}/", f)) {
            return true;
        }
        // Traverse ancestor directories of a filter path.
        if is_dir && f.starts_with(&format!("{}/", rel_path)) {
            return true;
        }
    }
    false
}

fn write_tree_to_tar(
    odb: &Odb,
    tree_id: ObjectId,
    rel_dir: &str,
    prefix: &str,
    mtime: u64,
    filters: &[String],
    out: &mut Vec<u8>,
) -> Result<()> {
    let obj = odb
        .read(&tree_id)?
        .ok_or_else(|| Error::Other(format!("missing tree {}", tree_id.to_hex())))?;
    let tree = Tree::parse(obj.data())?;

    for entry in tree.entries() {
        let name_str = String::from_utf8_lossy(entry.name());
        let rel_path = if rel_dir.is_empty() {
            name_str.into_owned()
        } else {
            format!("{}/{}", rel_dir, name_str)
        };
        let is_dir = entry.mode() == FileMode::Tree || entry.mode() == FileMode::Gitlink;
        if !path_matches_filters(&rel_path, is_dir, filters) {
            continue;
        }

        match entry.mode() {
            FileMode::Tree => {
                let full_dir = format!("{}{}/", prefix, rel_path);
                write_tar_entry(out, full_dir.as_bytes(), 0o755, b'5', mtime, b"", b"")?;
                write_tree_to_tar(odb, *entry.id(), &rel_path, prefix, mtime, filters, out)?;
            }
            FileMode::Gitlink => {
                // Passive 160000 gitlink: emit an empty directory without looking up ODB.
                let full_dir = format!("{}{}/", prefix, rel_path);
                write_tar_entry(out, full_dir.as_bytes(), 0o755, b'5', mtime, b"", b"")?;
            }
            FileMode::Regular | FileMode::Executable => {
                let blob = odb
                    .read(entry.id())?
                    .ok_or_else(|| Error::Other(format!("missing blob {}", entry.id().to_hex())))?;
                let mode = if entry.mode() == FileMode::Executable {
                    0o755
                } else {
                    0o644
                };
                let full_path = format!("{}{}", prefix, rel_path);
                write_tar_entry(out, full_path.as_bytes(), mode, b'0', mtime, b"", blob.data())?;
            }
            FileMode::Symlink => {
                let blob = odb
                    .read(entry.id())?
                    .ok_or_else(|| Error::Other(format!("missing symlink {}", entry.id().to_hex())))?;
                let full_path = format!("{}{}", prefix, rel_path);
                write_tar_entry(out, full_path.as_bytes(), 0o777, b'2', mtime, blob.data(), b"")?;
            }
        }
    }

    Ok(())
}

/// Splits a path into `(ustar_prefix, ustar_name)` if it fits within POSIX ustar limits
/// (`prefix <= 155`, `name <= 100`), or returns `None` if a PAX extended header is needed.
fn split_ustar_path(path: &[u8]) -> Option<(&[u8], &[u8])> {
    if path.len() <= 100 {
        return Some((b"", path));
    }
    if path.len() > 256 {
        return None;
    }
    // Find a '/' split where prefix <= 155 and name <= 100.
    let min_split = path.len().saturating_sub(101);
    let max_split = path.len().min(156) - 1;
    for idx in (min_split..=max_split).rev() {
        if path[idx] == b'/' {
            let prefix = &path[..idx];
            let name = &path[idx + 1..];
            if !prefix.is_empty() && prefix.len() <= 155 && !name.is_empty() && name.len() <= 100 {
                return Some((prefix, name));
            }
        }
    }
    None
}

fn format_pax_record(key: &str, value: &[u8]) -> Vec<u8> {
    // PAX record format: `<decimal-len> <key>=<value>\n` where `<decimal-len>` includes itself.
    let base_len = 1 + key.len() + 1 + value.len() + 1;
    let mut digits = 1usize;
    loop {
        let total = digits + base_len;
        let actual_digits = total.to_string().len();
        if actual_digits == digits {
            let mut rec = Vec::with_capacity(total);
            rec.extend_from_slice(total.to_string().as_bytes());
            rec.push(b' ');
            rec.extend_from_slice(key.as_bytes());
            rec.push(b'=');
            rec.extend_from_slice(value);
            rec.push(b'\n');
            return rec;
        }
        digits = actual_digits;
    }
}

fn write_tar_entry(
    out: &mut Vec<u8>,
    path: &[u8],
    mode: u32,
    typeflag: u8,
    mtime: u64,
    linkname: &[u8],
    payload: &[u8],
) -> Result<()> {
    let mut pax_data = Vec::new();
    let (ustar_prefix, ustar_name) = match split_ustar_path(path) {
        Some(pair) => pair,
        None => {
            pax_data.extend_from_slice(&format_pax_record("path", path));
            let truncated = &path[..path.len().min(100)];
            (b"".as_slice(), truncated)
        }
    };

    let ustar_link = if linkname.len() > 100 {
        pax_data.extend_from_slice(&format_pax_record("linkpath", linkname));
        &linkname[..100]
    } else {
        linkname
    };

    if !pax_data.is_empty() {
        write_ustar_block(out, b"", b"paxheader", 0o644, b'x', mtime, b"", &pax_data);
    }

    write_ustar_block(
        out,
        ustar_prefix,
        ustar_name,
        mode,
        typeflag,
        mtime,
        ustar_link,
        payload,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_ustar_block(
    out: &mut Vec<u8>,
    prefix: &[u8],
    name: &[u8],
    mode: u32,
    typeflag: u8,
    mtime: u64,
    linkname: &[u8],
    payload: &[u8],
) {
    let mut header = [0u8; 512];
    let nlen = name.len().min(100);
    header[0..nlen].copy_from_slice(&name[..nlen]);

    let mode_s = format!("{:07o}\0", mode);
    header[100..108].copy_from_slice(mode_s.as_bytes());
    header[108..116].copy_from_slice(b"0000000\0");
    header[116..124].copy_from_slice(b"0000000\0");

    let size_s = format!("{:011o}\0", payload.len());
    header[124..136].copy_from_slice(size_s.as_bytes());

    let mtime_s = format!("{:011o}\0", mtime);
    header[136..148].copy_from_slice(mtime_s.as_bytes());

    // Checksum field starts as 8 ASCII spaces.
    header[148..156].fill(b' ');
    header[156] = typeflag;

    let llen = linkname.len().min(100);
    header[157..157 + llen].copy_from_slice(&linkname[..llen]);

    header[257..263].copy_from_slice(b"ustar\0");
    header[263..265].copy_from_slice(b"00");
    header[265..270].copy_from_slice(b"root\0");
    header[297..302].copy_from_slice(b"root\0");
    header[329..337].copy_from_slice(b"0000000\0");
    header[337..345].copy_from_slice(b"0000000\0");

    let plen = prefix.len().min(155);
    header[345..345 + plen].copy_from_slice(&prefix[..plen]);

    let chksum: u32 = header.iter().map(|&b| b as u32).sum();
    let chksum_s = format!("{:06o}\0 ", chksum);
    header[148..156].copy_from_slice(chksum_s.as_bytes());

    out.extend_from_slice(&header);
    out.extend_from_slice(payload);

    let rem = payload.len() % 512;
    if rem != 0 {
        out.resize(out.len() + (512 - rem), 0);
    }
}

/// Wraps raw uncompressed bytes in an RFC 1952 gzip container using `rgit-hash-zlib`.
fn wrap_gzip(data: &[u8]) -> Result<Vec<u8>> {
    let compressed = deflate_raw(data, CompressionLevel::Default)?;
    let checksum = crc32(data);
    let isize_val = (data.len() as u32).to_le_bytes();

    let mut gz = Vec::with_capacity(10 + compressed.len() + 8);
    gz.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff]);
    gz.extend_from_slice(&compressed);
    gz.extend_from_slice(&checksum.to_le_bytes());
    gz.extend_from_slice(&isize_val);
    Ok(gz)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pktline::{SidebandReader, BAND_DATA};
    use crate::protocol::{
        parse_v1_advertisement, parse_v2_advertisement, parse_v2_ls_refs_response,
        write_ls_refs_request, LsRefsRequest,
    };
    use rgit_hash_zlib::{deflate_zlib, inflate_raw};
    use rgit_object::{Signature, Timestamp, TreeEntry};
    use rgit_odb_pack::{fsck, FsckOptions, PackFile, PackIndex};
    use std::io::{BufReader, Cursor, Read};

    struct TestRepo {
        _dir: TempDirGuard,
        repo: RepoPaths,
        odb: Odb,
        refs: RefStore,
    }

    impl TestRepo {
        fn new(bare: bool) -> Self {
            let dir = TempDirGuard::create(if bare { "srv-bare" } else { "srv-work" }).unwrap();
            let git_dir = if bare {
                dir.path().to_path_buf()
            } else {
                dir.path().join(".git")
            };
            fs::create_dir_all(git_dir.join("objects").join("pack")).unwrap();
            fs::create_dir_all(git_dir.join("refs").join("heads")).unwrap();
            fs::create_dir_all(git_dir.join("refs").join("tags")).unwrap();
            fs::write(git_dir.join("HEAD"), "ref: refs/heads/main\n").unwrap();
            fs::write(
                git_dir.join("config"),
                format!(
                    "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = {}\n",
                    bare
                ),
            )
            .unwrap();

            let repo = if bare {
                RepoPaths::from_git_dir(&git_dir, None).unwrap()
            } else {
                RepoPaths::from_parts(&git_dir, &git_dir, Some(dir.path().to_path_buf()), false)
            };
            let odb = Odb::open_repo(&repo).unwrap();
            let refs = RefStore::open(&repo).unwrap();
            TestRepo {
                _dir: dir,
                repo,
                odb,
                refs,
            }
        }

        fn reopen_odb(&mut self) {
            self.odb = Odb::open_repo(&self.repo).unwrap();
        }

        fn write_blob(&self, data: &[u8]) -> ObjectId {
            self.odb.write(ObjectKind::Blob, data).unwrap()
        }

        fn write_tree(&self, entries: Vec<TreeEntry>) -> ObjectId {
            let mut tree = Tree::new();
            for e in entries {
                tree.insert(e);
            }
            let bytes = tree.serialize();
            self.odb.write(ObjectKind::Tree, &bytes).unwrap()
        }

        fn write_commit(
            &self,
            tree: ObjectId,
            parents: Vec<ObjectId>,
            msg: &str,
            secs: i64,
        ) -> ObjectId {
            let sig = Signature::new("Test User", "test@example.com", Timestamp::new(secs, 0));
            let commit = Commit::new(tree, parents, sig.clone(), sig, vec![], msg);
            let bytes = commit.serialize();
            self.odb.write(ObjectKind::Commit, &bytes).unwrap()
        }

        fn write_tag(&self, target: ObjectId, kind: ObjectKind, name: &str, msg: &str) -> ObjectId {
            let sig = Signature::new("Test User", "test@example.com", Timestamp::new(1700000100, 0));
            let tag = Tag::new(target, kind, name, Some(sig), msg);
            let bytes = tag.serialize();
            self.odb.write(ObjectKind::Tag, &bytes).unwrap()
        }

        fn set_ref(&self, name: &str, oid: ObjectId) {
            let rn = RefName::new(name).unwrap();
            self.refs.update_no_deref(&rn, &oid, None, None).unwrap();
        }

        fn assert_fsck_clean(&self) {
            let fresh = Odb::open_repo(&self.repo).unwrap();
            let report = fsck(&self.repo, &fresh, &self.refs, &FsckOptions::default()).unwrap();
            assert!(
                report.is_clean(),
                "fsck found problems: {:?}",
                report.problems
            );
        }
    }

    fn verify_pack_with_index_pack(pack_bytes: &[u8]) {
        let dir = TempDirGuard::create("verify-pack").unwrap();
        let pack_path = dir.path().join("test.pack");
        fs::write(&pack_path, pack_bytes).unwrap();
        let idx_path = index_pack(&pack_path, &IndexPackOptions::default()).unwrap();
        assert!(idx_path.is_file());
        index_pack(
            &pack_path,
            &IndexPackOptions {
                verify_only: true,
                install: false,
                keep_pack: true,
            },
        )
        .unwrap();
    }

    /// Materializes a pack and returns every contained `(id, kind, payload)` triple.
    fn pack_objects(pack_bytes: &[u8]) -> Vec<(ObjectId, ObjectKind, Vec<u8>)> {
        let dir = TempDirGuard::create("read-pack").unwrap();
        let pack_path = dir.path().join("filter.pack");
        fs::write(&pack_path, pack_bytes).unwrap();
        let idx_path = index_pack(&pack_path, &IndexPackOptions::default()).unwrap();
        let index = PackIndex::open(&idx_path).unwrap();
        let pack = PackFile::open(&pack_path).unwrap();
        let mut objects = Vec::new();
        for n in 0..index.object_count() {
            let id = index.id_at(n).unwrap();
            let (kind, data) = pack.read(&id).unwrap().unwrap();
            objects.push((id, kind, data));
        }
        objects
    }

    /// Populates a sample repository with 2 linear commits, an annotated tag on c1,
    /// a branch `refs/heads/main -> c2`, a branch `refs/heads/side -> c3` (diverged from c1),
    /// and a passive `160000` gitlink entry in c2's tree.
    struct SampleHistory {
        c1: ObjectId,
        c2: ObjectId,
        c3: ObjectId,
        tag_v1: ObjectId,
        b1: ObjectId,
        b2: ObjectId,
    }

    fn populate_sample(tr: &TestRepo) -> SampleHistory {
        let b1 = tr.write_blob(b"hello world\nline two\n".repeat(4).as_slice());
        let t1 = tr.write_tree(vec![TreeEntry::new(FileMode::Regular, b"README.md", b1)]);
        let c1 = tr.write_commit(t1, vec![], "initial commit\n", 1700000000);

        let b2 = tr.write_blob(b"hello world\nline two\nline three added\n".repeat(4).as_slice());
        let exec_blob = tr.write_blob(b"#!/bin/sh\necho hi\n");
        let link_blob = tr.write_blob(b"README.md");
        let bin_tree = tr.write_tree(vec![TreeEntry::new(
            FileMode::Executable,
            b"run.sh",
            exec_blob,
        )]);
        let fake_gitlink = ObjectId::from_hex("1234567890abcdef1234567890abcdef12345678").unwrap();
        let t2 = tr.write_tree(vec![
            TreeEntry::new(FileMode::Regular, b"README.md", b2),
            TreeEntry::new(FileMode::Tree, b"bin", bin_tree),
            TreeEntry::new(FileMode::Symlink, b"link", link_blob),
            TreeEntry::new(FileMode::Gitlink, b"submod", fake_gitlink),
        ]);
        let c2 = tr.write_commit(t2, vec![c1], "second commit\n", 1700000010);

        let b3 = tr.write_blob(b"side branch content\n");
        let t3 = tr.write_tree(vec![TreeEntry::new(FileMode::Regular, b"side.txt", b3)]);
        let c3 = tr.write_commit(t3, vec![c1], "side commit\n", 1700000020);

        let tag_v1 = tr.write_tag(c1, ObjectKind::Commit, "v1.0", "release v1.0\n");

        tr.set_ref("refs/heads/main", c2);
        tr.set_ref("refs/heads/side", c3);
        tr.set_ref("refs/tags/v1.0", tag_v1);

        SampleHistory {
            c1,
            c2,
            c3,
            tag_v1,
            b1,
            b2,
        }
    }

    /// Builds a valid thin pack containing a single REF_DELTA entry whose base `base_id`
    /// is NOT inside the pack (must be resolved from target `Odb`).
    fn build_thin_ref_delta_pack(
        base_id: ObjectId,
        base_payload: &[u8],
        new_payload: &[u8],
    ) -> Vec<u8> {
        let mut pack = Vec::new();
        pack.extend_from_slice(b"PACK");
        pack.extend_from_slice(&2u32.to_be_bytes());
        pack.extend_from_slice(&1u32.to_be_bytes());

        // Minimal literal-insert delta: base_size varint, target_size varint, literal chunks.
        let mut delta = Vec::new();
        let encode_varint = |mut v: usize, dst: &mut Vec<u8>| loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            dst.push(b);
            if v == 0 {
                break;
            }
        };
        encode_varint(base_payload.len(), &mut delta);
        encode_varint(new_payload.len(), &mut delta);
        for chunk in new_payload.chunks(127) {
            delta.push(chunk.len() as u8);
            delta.extend_from_slice(chunk);
        }

        // Pack entry header for OBJ_REF_DELTA (type 7) with uncompressed delta size.
        let mut sz = delta.len() as u64;
        let mut first = (7u8 << 4) | ((sz & 0x0f) as u8);
        sz >>= 4;
        if sz != 0 {
            first |= 0x80;
        }
        pack.push(first);
        while sz != 0 {
            let mut b = (sz & 0x7f) as u8;
            sz >>= 7;
            if sz != 0 {
                b |= 0x80;
            }
            pack.push(b);
        }
        pack.extend_from_slice(base_id.as_bytes());
        let compressed = deflate_zlib(&delta, CompressionLevel::Default).unwrap();
        pack.extend_from_slice(&compressed);

        let mut sha = Sha1::new();
        sha.update(&pack);
        pack.extend_from_slice(&sha.finish());
        pack
    }

    #[test]
    fn shared_helpers_ancestry_reachability_gitlink_and_pack_round_trip() {
        let tr = TestRepo::new(true);
        let h = populate_sample(&tr);

        assert!(is_ancestor(&tr.odb, h.c1, h.c1).unwrap());
        assert!(is_ancestor(&tr.odb, h.c1, h.c2).unwrap());
        assert!(is_ancestor(&tr.odb, h.c1, h.c3).unwrap());
        assert!(!is_ancestor(&tr.odb, h.c2, h.c1).unwrap());
        assert!(!is_ancestor(&tr.odb, h.c2, h.c3).unwrap());

        // Full reachability skips 160000 gitlink cleanly.
        let all = collect_objects_to_send(&tr.odb, &[h.c2], &[]).unwrap();
        assert!(all.contains(&h.c2));
        assert!(all.contains(&h.c1));
        assert!(all.contains(&h.b1));
        assert!(all.contains(&h.b2));

        // Incremental reachability excludes c1 and unknown haves cleanly.
        let unknown = ObjectId::from_hex("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa").unwrap();
        let inc = collect_objects_to_send(&tr.odb, &[h.c2], &[h.c1, unknown]).unwrap();
        assert!(inc.contains(&h.c2));
        assert!(inc.contains(&h.b2));
        assert!(!inc.contains(&h.c1));
        assert!(!inc.contains(&h.b1));

        // Both OFS_DELTA and REF_DELTA packs validate with index_pack.
        let pack_ofs = build_pack_bytes(&tr.odb, &all, true).unwrap();
        verify_pack_with_index_pack(&pack_ofs);
        let pack_ref = build_pack_bytes(&tr.odb, &all, false).unwrap();
        verify_pack_with_index_pack(&pack_ref);

        // Ingest into fresh repo using pack install path (`unpack_limit = 1`).
        let mut dst = TestRepo::new(true);
        let n = ingest_pack_bytes(&dst.odb, &pack_ofs, 1).unwrap();
        assert_eq!(n as usize, all.len());
        dst.reopen_odb();
        assert!(dst.odb.exists(&h.c2).unwrap());
        assert!(dst.odb.exists(&h.c1).unwrap());
        assert!(!dst.odb.packs().is_empty());
        dst.set_ref("refs/heads/main", h.c2);
        dst.assert_fsck_clean();

        // Thin pack ingestion falls back to unpack_objects even when unpack_limit = 0.
        let base_payload = b"hello world\nline two\n".repeat(4);
        let derived_payload = b"derived blob payload from external base\n";
        let derived_id = rgit_object::hash_object(ObjectKind::Blob, derived_payload);
        let thin_pack = build_thin_ref_delta_pack(h.b1, &base_payload, derived_payload);
        let n_thin = ingest_pack_bytes(&dst.odb, &thin_pack, 0).unwrap();
        assert_eq!(n_thin, 1);
        dst.reopen_odb();
        let got = dst.odb.read(&derived_id).unwrap().unwrap();
        assert_eq!(got.kind(), ObjectKind::Blob);
        assert_eq!(got.data(), derived_payload);
    }

    #[test]
    fn canonical_empty_tree_is_implicitly_present_but_not_packed() {
        let tr = TestRepo::new(true);
        let empty_tree = ObjectId::from_hex("4b825dc642cb6eb9a060e54bf8d69288fbee4904").unwrap();
        assert!(is_empty_tree_oid(&empty_tree));
        assert!(!tr.odb.exists(&empty_tree).unwrap());

        // A commit may reference the canonical empty tree without it ever being written.
        let commit = tr.write_commit(empty_tree, vec![], "empty tree commit\n", 1700000700);
        let oids = collect_objects_to_send(&tr.odb, &[commit], &[]).unwrap();
        assert_eq!(oids, vec![commit]);
        assert!(!oids.contains(&empty_tree));

        // The empty tree must not abort pack generation, and index-pack accepts the pack.
        let pack = build_pack_bytes(&tr.odb, &oids, false).unwrap();
        verify_pack_with_index_pack(&pack);

        // Receive-side connectivity also treats the unwritten empty tree as present.
        let mut verified = HashMap::new();
        assert!(verify_object_connectivity(&tr.odb, commit, &mut verified).unwrap());
        assert_eq!(verified.get(&empty_tree), Some(&ObjectKind::Tree));
    }

    #[test]
    fn upload_pack_v1_empty_repo_and_advertise_refs() {
        let tr = TestRepo::new(true);
        let mut input = Cursor::new(Vec::<u8>::new());
        let mut output = Vec::new();
        upload_pack(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut input,
            &mut output,
            &UploadPackOptions {
                advertise_refs: true,
                ..UploadPackOptions::default()
            },
        )
        .unwrap();

        let mut reader = PktLineReader::new(Cursor::new(output));
        let lines = reader.read_until_flush().unwrap();
        assert!(lines[0].starts_with(b"0000000000000000000000000000000000000000 capabilities^{}\0"));
        let adv = parse_v1_advertisement(&lines).unwrap();
        assert!(adv.refs.is_empty());
        assert!(adv.capabilities.has("multi_ack_detailed"));
        assert!(adv.capabilities.has("side-band-64k"));
        assert!(adv.capabilities.has("ofs-delta"));
        assert!(adv.capabilities.has("include-tag"));
        assert!(!adv.capabilities.has("shallow"));
        assert!(!adv.capabilities.has("filter"));
        assert_eq!(
            adv.capabilities.symrefs(),
            vec![("HEAD", "refs/heads/main")]
        );
    }

    #[test]
    fn upload_pack_v1_full_fetch_sideband64k_peeled_tags_and_include_tag() {
        let tr = TestRepo::new(true);
        let h = populate_sample(&tr);

        // Client wants only `refs/heads/main` (c2) with `include-tag` — server should also
        // auto-include `tag_v1` because c1 is sent in the pack!
        let mut client_in = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut client_in);
            w.write_text(&format!(
                "want {} multi_ack_detailed side-band-64k ofs-delta include-tag",
                h.c2.to_hex()
            ))
            .unwrap();
            w.write_flush().unwrap();
            w.write_text("done").unwrap();
        }

        let mut input = Cursor::new(client_in);
        let mut output = Vec::new();
        upload_pack(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut input,
            &mut output,
            &UploadPackOptions {
                sideband: true,
                ..UploadPackOptions::default()
            },
        )
        .unwrap();

        let mut r = PktLineReader::new(Cursor::new(output));
        let adv_lines = r.read_until_flush().unwrap();
        let adv = parse_v1_advertisement(&adv_lines).unwrap();

        // HEAD with symref, refs/heads/main, refs/heads/side, refs/tags/v1.0 with peeled c1.
        assert_eq!(adv.refs[0].name, "HEAD");
        assert_eq!(adv.refs[0].id, h.c2);
        assert_eq!(adv.refs[0].symref_target.as_deref(), Some("refs/heads/main"));
        let tag_ref = adv.refs.iter().find(|r| r.name == "refs/tags/v1.0").unwrap();
        assert_eq!(tag_ref.id, h.tag_v1);
        assert_eq!(tag_ref.peeled, Some(h.c1));

        // Expect NAK after `done` (no haves).
        assert_eq!(r.read_packet().unwrap(), Packet::Data(b"NAK\n".to_vec()));

        // Demux sideband packfile.
        let mut sb = SidebandReader::new(r);
        let mut pack_bytes = Vec::new();
        let mut progress = Vec::new();
        sb.demux_to(&mut pack_bytes, &mut progress).unwrap();
        assert!(!progress.is_empty());
        verify_pack_with_index_pack(&pack_bytes);

        // Ingest into empty destination repo and verify c2, c1, AND auto-included tag_v1!
        let mut dst = TestRepo::new(true);
        ingest_pack_bytes(&dst.odb, &pack_bytes, DEFAULT_UNPACK_LIMIT).unwrap();
        dst.reopen_odb();
        assert!(dst.odb.exists(&h.c2).unwrap());
        assert!(dst.odb.exists(&h.c1).unwrap());
        assert!(dst.odb.exists(&h.tag_v1).unwrap());
        assert!(!dst.odb.exists(&h.c3).unwrap());
        dst.set_ref("refs/heads/main", h.c2);
        dst.set_ref("refs/tags/v1.0", h.tag_v1);
        dst.assert_fsck_clean();
    }

    #[test]
    fn upload_pack_v1_multi_ack_and_no_done_negotiation() {
        let tr = TestRepo::new(true);
        let h = populate_sample(&tr);

        // 1. multi_ack_detailed + no-done: client sends have c1 + flush (NO `done`),
        // server sends ACK c1 common, ACK c1 ready, ACK c1, and packfile immediately!
        let mut client_in = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut client_in);
            w.write_text(&format!(
                "want {} multi_ack_detailed no-done side-band-64k ofs-delta",
                h.c2.to_hex()
            ))
            .unwrap();
            w.write_flush().unwrap();
            w.write_text(&format!("have {}", h.c1.to_hex())).unwrap();
            w.write_flush().unwrap();
        }
        let mut output = Vec::new();
        upload_pack(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut Cursor::new(client_in),
            &mut output,
            &UploadPackOptions {
                stateless_rpc: true,
                ..UploadPackOptions::default()
            },
        )
        .unwrap();

        let mut r = PktLineReader::new(Cursor::new(output));
        assert_eq!(
            r.read_packet().unwrap(),
            Packet::Data(format!("ACK {} common\n", h.c1.to_hex()).into_bytes())
        );
        assert_eq!(
            r.read_packet().unwrap(),
            Packet::Data(format!("ACK {} ready\n", h.c1.to_hex()).into_bytes())
        );
        assert_eq!(
            r.read_packet().unwrap(),
            Packet::Data(format!("ACK {}\n", h.c1.to_hex()).into_bytes())
        );
        let mut sb = SidebandReader::new(r);
        let mut pack_bytes = Vec::new();
        sb.demux_to(&mut pack_bytes, &mut Vec::new()).unwrap();
        verify_pack_with_index_pack(&pack_bytes);

        // Incremental pack should NOT contain c1.
        let mut dst = TestRepo::new(true);
        ingest_pack_bytes(&dst.odb, &pack_bytes, DEFAULT_UNPACK_LIMIT).unwrap();
        dst.reopen_odb();
        assert!(dst.odb.exists(&h.c2).unwrap());
        assert!(!dst.odb.exists(&h.c1).unwrap());

        // 2. Classic multi_ack (interactive 2-round session): unknown have + flush -> NAK,
        // then known have + done -> ACK continue + ACK final + raw pack.
        let unknown = ObjectId::from_hex("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb").unwrap();
        let mut client_in2 = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut client_in2);
            w.write_text(&format!("want {} multi_ack ofs-delta", h.c2.to_hex()))
                .unwrap();
            w.write_flush().unwrap();
            w.write_text(&format!("have {}", unknown.to_hex())).unwrap();
            w.write_flush().unwrap();
            w.write_text(&format!("have {}", h.c1.to_hex())).unwrap();
            w.write_text("done").unwrap();
        }
        let mut output2 = Vec::new();
        upload_pack(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut Cursor::new(client_in2),
            &mut output2,
            &UploadPackOptions::default(),
        )
        .unwrap();

        let mut r2 = PktLineReader::new(Cursor::new(output2));
        let _adv2 = r2.read_until_flush().unwrap();
        assert_eq!(r2.read_packet().unwrap(), Packet::Data(b"NAK\n".to_vec()));
        assert_eq!(
            r2.read_packet().unwrap(),
            Packet::Data(format!("ACK {} continue\n", h.c1.to_hex()).into_bytes())
        );
        assert_eq!(
            r2.read_packet().unwrap(),
            Packet::Data(format!("ACK {}\n", h.c1.to_hex()).into_bytes())
        );
        // Raw pack follows directly (no sideband negotiated).
        let mut raw_pack = Vec::new();
        r2.into_inner().read_to_end(&mut raw_pack).unwrap();
        verify_pack_with_index_pack(&raw_pack);

        // 3. Stateless RPC single-round probe without `done` returns NAK and finishes cleanly.
        let mut probe_in = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut probe_in);
            w.write_text(&format!("want {} multi_ack_detailed", h.c2.to_hex()))
                .unwrap();
            w.write_flush().unwrap();
            w.write_text(&format!("have {}", unknown.to_hex())).unwrap();
            w.write_flush().unwrap();
        }
        let mut probe_out = Vec::new();
        upload_pack(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut Cursor::new(probe_in),
            &mut probe_out,
            &UploadPackOptions {
                stateless_rpc: true,
                ..UploadPackOptions::default()
            },
        )
        .unwrap();
        let mut pr = PktLineReader::new(Cursor::new(probe_out));
        assert_eq!(pr.read_packet().unwrap(), Packet::Data(b"NAK\n".to_vec()));
        assert_eq!(pr.read_packet_opt().unwrap(), None);
    }

    #[test]
    fn upload_pack_v1_reachable_sha1_and_small_sideband() {
        let tr = TestRepo::new(true);
        let h = populate_sample(&tr);
        // Delete tag_v1 so c1 is only reachable (not an advertised tip or peeled tag).
        let tag_ref = RefName::new("refs/tags/v1.0").unwrap();
        tr.refs.delete(&tag_ref, None).unwrap();

        let make_want_c1 = || {
            let mut buf = Vec::new();
            let mut w = PktLineWriter::new(&mut buf);
            w.write_text(&format!("want {} side-band ofs-delta", h.c1.to_hex()))
                .unwrap();
            w.write_flush().unwrap();
            w.write_text("done").unwrap();
            buf
        };

        // Rejected when allow_reachable_sha1_in_want=false.
        let mut err_out = Vec::new();
        let err = upload_pack(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut Cursor::new(make_want_c1()),
            &mut err_out,
            &UploadPackOptions {
                stateless_rpc: true,
                allow_reachable_sha1_in_want: false,
                ..UploadPackOptions::default()
            },
        )
        .unwrap_err();
        assert!(matches!(err, Error::Rejected(_)));

        // Allowed when allow_reachable_sha1_in_want=true, using classic 1000-byte side-band.
        let mut ok_out = Vec::new();
        upload_pack(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut Cursor::new(make_want_c1()),
            &mut ok_out,
            &UploadPackOptions {
                stateless_rpc: true,
                allow_reachable_sha1_in_want: true,
                ..UploadPackOptions::default()
            },
        )
        .unwrap();
        let mut r = PktLineReader::new(Cursor::new(ok_out));
        assert_eq!(r.read_packet().unwrap(), Packet::Data(b"NAK\n".to_vec()));
        let mut sb = SidebandReader::new(r);
        let mut pack = Vec::new();
        sb.demux_to(&mut pack, &mut Vec::new()).unwrap();
        verify_pack_with_index_pack(&pack);
    }

    #[test]
    fn receive_pack_corrupt_pack_cas_mismatch_and_df_conflict() {
        let src = TestRepo::new(true);
        let h = populate_sample(&src);
        let dst = TestRepo::new(true);
        let pack_c1 = build_pack_bytes(
            &src.odb,
            &collect_objects_to_send(&src.odb, &[h.c1], &[]).unwrap(),
            true,
        )
        .unwrap();

        // 1. Corrupt pack reports unpack error and leaves refs untouched.
        let mut req_corrupt = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req_corrupt);
            w.write_line(
                format!(
                    "{} {} refs/heads/main\0report-status",
                    ObjectId::null().to_hex(),
                    h.c1.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_flush().unwrap();
        }
        req_corrupt.extend_from_slice(b"NOT-A-VALID-PACKFILE-AT-ALL-0123456789");
        let mut out_corrupt = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(req_corrupt),
            &mut out_corrupt,
            &ReceivePackOptions {
                stateless_rpc: true,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        let lines = read_report_lines(out_corrupt, false, false);
        assert!(lines[0].starts_with("unpack "));
        assert_ne!(lines[0], "unpack ok");
        assert_eq!(lines[1], "ng refs/heads/main unpacker error");
        assert_eq!(dst.refs.resolve("refs/heads/main").unwrap(), None);

        // 2. Stale old_oid CAS mismatch rejected with failed to lock.
        let wrong_old = ObjectId::from_hex("9999999999999999999999999999999999999999").unwrap();
        let mut req_cas = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req_cas);
            w.write_line(
                format!(
                    "{} {} refs/heads/main\0report-status",
                    wrong_old.to_hex(),
                    h.c1.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_flush().unwrap();
        }
        req_cas.extend_from_slice(&pack_c1);
        let mut out_cas = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(req_cas),
            &mut out_cas,
            &ReceivePackOptions {
                stateless_rpc: true,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            read_report_lines(out_cas, false, false),
            vec!["unpack ok", "ng refs/heads/main failed to lock"]
        );

        // 3. Intra-batch D/F conflict rejected cleanly.
        let mut req_df = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req_df);
            w.write_line(
                format!(
                    "{} {} refs/heads/foo\0report-status",
                    ObjectId::null().to_hex(),
                    h.c1.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_line(
                format!(
                    "{} {} refs/heads/foo/bar",
                    ObjectId::null().to_hex(),
                    h.c1.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_flush().unwrap();
        }
        req_df.extend_from_slice(&pack_c1);
        let mut out_df = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(req_df),
            &mut out_df,
            &ReceivePackOptions {
                stateless_rpc: true,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            read_report_lines(out_df, false, false),
            vec![
                "unpack ok",
                "ng refs/heads/foo directory/file conflict",
                "ng refs/heads/foo/bar directory/file conflict",
            ]
        );
        dst.assert_fsck_clean();
    }

    #[test]
    fn upload_pack_v1_gates_filter_and_refuses_shallow_deepen() {
        let tr = TestRepo::new(true);
        let h = populate_sample(&tr);

        // 1. Refuses `filter` capability on want line when allow_filter is off.
        let mut in1 = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut in1);
            w.write_text(&format!("want {} filter", h.c2.to_hex()))
                .unwrap();
            w.write_flush().unwrap();
        }
        let err1 = upload_pack(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut Cursor::new(in1),
            &mut Vec::new(),
            &UploadPackOptions {
                stateless_rpc: true,
                ..UploadPackOptions::default()
            },
        )
        .unwrap_err();
        assert!(matches!(err1, Error::Unsupported(_)));

        // 2. Refuses `deepen 1` line.
        let mut in2 = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut in2);
            w.write_text(&format!("want {}", h.c2.to_hex())).unwrap();
            w.write_text("deepen 1").unwrap();
            w.write_flush().unwrap();
        }
        let err2 = upload_pack(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut Cursor::new(in2),
            &mut Vec::new(),
            &UploadPackOptions {
                stateless_rpc: true,
                ..UploadPackOptions::default()
            },
        )
        .unwrap_err();
        assert!(matches!(err2, Error::Unsupported(_)));

        // 3. Refuses `shallow <oid>` line.
        let mut in3 = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut in3);
            w.write_text(&format!("want {}", h.c2.to_hex())).unwrap();
            w.write_text(&format!("shallow {}", h.c1.to_hex())).unwrap();
            w.write_flush().unwrap();
        }
        let err3 = upload_pack(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut Cursor::new(in3),
            &mut Vec::new(),
            &UploadPackOptions {
                stateless_rpc: true,
                ..UploadPackOptions::default()
            },
        )
        .unwrap_err();
        assert!(matches!(err3, Error::Unsupported(_)));
    }

    #[test]
    fn upload_pack_v2_ls_refs_and_fetch_round_trip() {
        // Test unborn HEAD on empty repo first.
        let empty = TestRepo::new(true);
        let mut empty_req = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut empty_req);
            write_ls_refs_request(
                &mut w,
                &LsRefsRequest {
                    peel: true,
                    symrefs: true,
                    unborn: true,
                    ref_prefixes: vec!["HEAD".into()],
                },
                &Capabilities::new(),
            )
            .unwrap();
        }
        let mut empty_out = Vec::new();
        upload_pack(
            &empty.repo,
            &empty.odb,
            &empty.refs,
            &mut Cursor::new(empty_req),
            &mut empty_out,
            &UploadPackOptions {
                protocol_v2: true,
                ..UploadPackOptions::default()
            },
        )
        .unwrap();
        let mut er = PktLineReader::new(Cursor::new(empty_out));
        let adv = parse_v2_advertisement(&er.read_until_flush().unwrap()).unwrap();
        assert!(adv.capabilities.has_subfeature("ls-refs", "unborn"));
        assert!(adv.capabilities.has_subfeature("fetch", "wait-for-done"));
        assert_eq!(adv.capabilities.get("object-format"), Some("sha1"));
        assert!(!adv.capabilities.has_subfeature("fetch", "filter"));
        assert!(!adv.capabilities.has_subfeature("fetch", "shallow"));

        let unborn_refs = parse_v2_ls_refs_response(&er.read_until_flush().unwrap()).unwrap();
        assert_eq!(unborn_refs.len(), 1);
        assert!(unborn_refs[0].unborn);
        assert_eq!(unborn_refs[0].name, "HEAD");
        assert_eq!(
            unborn_refs[0].symref_target.as_deref(),
            Some("refs/heads/main")
        );

        // Now test populated repo: ls-refs + multi-round fetch in one persistent session.
        let tr = TestRepo::new(true);
        let h = populate_sample(&tr);

        let mut req_bytes = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req_bytes);
            // Command 1: ls-refs filtered to HEAD and refs/tags/
            write_ls_refs_request(
                &mut w,
                &LsRefsRequest {
                    peel: true,
                    symrefs: true,
                    unborn: false,
                    ref_prefixes: vec!["HEAD".into(), "refs/tags/".into()],
                },
                &Capabilities::new(),
            )
            .unwrap();
            // Command 2: fetch round 1 (with unknown have, no done -> acknowledgments NAK)
            w.write_text("command=fetch").unwrap();
            w.write_text("agent=test-client/1").unwrap();
            w.write_delim().unwrap();
            w.write_text("ofs-delta").unwrap();
            w.write_text(&format!("want {}", h.c2.to_hex())).unwrap();
            w.write_text("have cccccccccccccccccccccccccccccccccccccccc")
                .unwrap();
            w.write_flush().unwrap();
            // Command 3: fetch round 2 (with done + include-tag -> packfile band-1 stream)
            w.write_text("command=fetch").unwrap();
            w.write_delim().unwrap();
            w.write_text("ofs-delta").unwrap();
            w.write_text("include-tag").unwrap();
            w.write_text(&format!("want {}", h.c2.to_hex())).unwrap();
            w.write_text("done").unwrap();
            w.write_flush().unwrap();
        }

        let mut resp = Vec::new();
        upload_pack(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut Cursor::new(req_bytes),
            &mut resp,
            &UploadPackOptions {
                protocol_v2: true,
                ..UploadPackOptions::default()
            },
        )
        .unwrap();

        let mut rr = PktLineReader::new(Cursor::new(resp));
        let _adv = parse_v2_advertisement(&rr.read_until_flush().unwrap()).unwrap();

        // Response 1: ls-refs
        let ls_refs = parse_v2_ls_refs_response(&rr.read_until_flush().unwrap()).unwrap();
        assert_eq!(ls_refs.len(), 2);
        assert_eq!(ls_refs[0].name, "HEAD");
        assert_eq!(ls_refs[0].symref_target.as_deref(), Some("refs/heads/main"));
        assert_eq!(ls_refs[1].name, "refs/tags/v1.0");
        assert_eq!(ls_refs[1].peeled, Some(h.c1));

        // Response 2: acknowledgments NAK
        let ack_lines = rr.read_until_flush().unwrap();
        assert_eq!(ack_lines, vec![b"acknowledgments\n".to_vec(), b"NAK\n".to_vec()]);

        // Response 3: packfile section
        assert_eq!(rr.read_packet().unwrap(), Packet::Data(b"packfile\n".to_vec()));
        let mut sb = SidebandReader::new(rr);
        let mut pack_bytes = Vec::new();
        sb.demux_to(&mut pack_bytes, &mut Vec::new()).unwrap();
        verify_pack_with_index_pack(&pack_bytes);

        let mut dst = TestRepo::new(true);
        ingest_pack_bytes(&dst.odb, &pack_bytes, DEFAULT_UNPACK_LIMIT).unwrap();
        dst.reopen_odb();
        assert!(dst.odb.exists(&h.c2).unwrap());
        assert!(dst.odb.exists(&h.tag_v1).unwrap());
        dst.set_ref("refs/heads/main", h.c2);
        dst.set_ref("refs/tags/v1.0", h.tag_v1);
        dst.assert_fsck_clean();
    }

    #[test]
    fn upload_pack_v2_refuses_filter_without_allow_and_refuses_deepen() {
        let tr = TestRepo::new(true);
        let h = populate_sample(&tr);

        for bad_arg in ["filter blob:none", "deepen 1", "shallow 0000000000000000000000000000000000000001"] {
            let mut req = Vec::new();
            {
                let mut w = PktLineWriter::new(&mut req);
                w.write_text("command=fetch").unwrap();
                w.write_delim().unwrap();
                w.write_text(&format!("want {}", h.c2.to_hex())).unwrap();
                w.write_text(bad_arg).unwrap();
                w.write_text("done").unwrap();
                w.write_flush().unwrap();
            }
            let err = upload_pack(
                &tr.repo,
                &tr.odb,
                &tr.refs,
                &mut Cursor::new(req),
                &mut Vec::new(),
                &UploadPackOptions {
                    protocol_v2: true,
                    stateless_rpc: true,
                    ..UploadPackOptions::default()
                },
            )
            .unwrap_err();
            assert!(
                matches!(err, Error::Unsupported(_)),
                "expected Unsupported for '{}', got {:?}",
                bad_arg,
                err
            );
        }
    }

    #[test]
    fn upload_pack_filter_is_allowed_and_omits_blobs_on_v1_and_v2() {
        let tr = TestRepo::new(true);
        let small = tr.write_blob(b"small blob\n");
        let large = tr.write_blob(&vec![b'x'; 2048]);
        let tree = tr.write_tree(vec![
            TreeEntry::new(FileMode::Regular, b"small.txt", small),
            TreeEntry::new(FileMode::Regular, b"large.bin", large),
        ]);
        let commit = tr.write_commit(tree, vec![], "filtered\n", 1700000900);
        tr.set_ref("refs/heads/main", commit);

        // Protocol v2: filter is advertised and honored.
        let mut req = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req);
            w.write_text("command=fetch").unwrap();
            w.write_delim().unwrap();
            w.write_text("ofs-delta").unwrap();
            w.write_text("filter blob:limit=1k").unwrap();
            w.write_text(&format!("want {}", commit.to_hex())).unwrap();
            w.write_text("done").unwrap();
            w.write_flush().unwrap();
        }
        let mut resp = Vec::new();
        upload_pack(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut Cursor::new(req),
            &mut resp,
            &UploadPackOptions {
                protocol_v2: true,
                allow_filter: true,
                ..UploadPackOptions::default()
            },
        )
        .unwrap();

        let mut rr = PktLineReader::new(Cursor::new(resp));
        let adv = parse_v2_advertisement(&rr.read_until_flush().unwrap()).unwrap();
        assert!(adv.capabilities.has_subfeature("fetch", "filter"));
        assert_eq!(rr.read_packet().unwrap(), Packet::Data(b"packfile\n".to_vec()));
        let mut sb = SidebandReader::new(rr);
        let mut pack_bytes = Vec::new();
        sb.demux_to(&mut pack_bytes, &mut Vec::new()).unwrap();
        let v2_objects = pack_objects(&pack_bytes);
        let v2_ids: Vec<ObjectId> = v2_objects.iter().map(|(id, _, _)| *id).collect();
        assert!(v2_ids.contains(&commit));
        assert!(v2_ids.contains(&tree));
        assert!(v2_ids.contains(&small));
        assert!(!v2_ids.contains(&large), "blob >= 1024 bytes must be omitted");
        assert!(tr.odb.exists(&large).unwrap());

        // Protocol v1: filter capability + `filter` line are accepted when allowed.
        let mut req1 = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req1);
            w.write_text(&format!("want {} multi_ack_detailed filter", commit.to_hex()))
                .unwrap();
            w.write_text("filter blob:none").unwrap();
            w.write_flush().unwrap();
            w.write_text("done").unwrap();
        }
        let mut resp1 = Vec::new();
        upload_pack(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut Cursor::new(req1),
            &mut resp1,
            &UploadPackOptions {
                stateless_rpc: true,
                allow_filter: true,
                ..UploadPackOptions::default()
            },
        )
        .unwrap();

        let mut r1 = PktLineReader::new(Cursor::new(resp1));
        assert_eq!(r1.read_packet().unwrap(), Packet::Data(b"NAK\n".to_vec()));
        let mut raw_pack = Vec::new();
        r1.into_inner().read_to_end(&mut raw_pack).unwrap();
        let v1_objects = pack_objects(&raw_pack);
        let v1_ids: Vec<ObjectId> = v1_objects.iter().map(|(id, _, _)| *id).collect();
        assert!(v1_ids.contains(&commit));
        assert!(v1_ids.contains(&tree));
        assert!(!v1_ids.contains(&small));
        assert!(!v1_ids.contains(&large));
    }

    fn read_report_lines(raw_resp: Vec<u8>, sideband: bool, skip_adv: bool) -> Vec<String> {
        let mut r = PktLineReader::new(Cursor::new(raw_resp));
        if skip_adv {
            let _ = r.read_until_flush().unwrap();
        }
        let report_wire = if sideband {
            let mut sb = SidebandReader::new(r);
            let mut data = Vec::new();
            sb.demux_to(&mut data, &mut Vec::new()).unwrap();
            data
        } else {
            let mut rest = Vec::new();
            r.into_inner().read_to_end(&mut rest).unwrap();
            rest
        };
        let mut rr = PktLineReader::new(Cursor::new(report_wire));
        rr.read_until_flush()
            .unwrap()
            .into_iter()
            .map(|b| String::from_utf8(strip_pkt_lf(&b).to_vec()).unwrap())
            .collect()
    }

    #[test]
    fn receive_pack_create_ff_non_ff_delete_and_report_status_modes() {
        let src = TestRepo::new(true);
        let h = populate_sample(&src);
        let dst = TestRepo::new(true);

        // 1. Ref advertisement on empty bare repo.
        let mut adv_out = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(Vec::<u8>::new()),
            &mut adv_out,
            &ReceivePackOptions {
                advertise_refs: true,
                allow_delete: true,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        let adv = parse_v1_advertisement(
            &PktLineReader::new(Cursor::new(adv_out))
                .read_until_flush()
                .unwrap(),
        )
        .unwrap();
        assert!(adv.refs.is_empty());
        assert!(adv.capabilities.has("report-status"));
        assert!(adv.capabilities.has("report-status-v2"));
        assert!(adv.capabilities.has("delete-refs"));
        assert!(adv.capabilities.has("side-band-64k"));
        assert!(adv.capabilities.has("atomic"));
        assert!(adv.capabilities.has("push-options"));

        // 2. Push new branch `refs/heads/main -> c1` using side-band-64k + push-options.
        let oids_c1 = collect_objects_to_send(&src.odb, &[h.c1], &[]).unwrap();
        let pack_c1 = build_pack_bytes(&src.odb, &oids_c1, true).unwrap();
        let mut req1 = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req1);
            w.write_line(
                format!(
                    "{} {} refs/heads/main\0report-status side-band-64k ofs-delta push-options",
                    ObjectId::null().to_hex(),
                    h.c1.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_flush().unwrap();
            // Push options block
            w.write_text("ci.skip=1").unwrap();
            w.write_flush().unwrap();
        }
        req1.extend_from_slice(&pack_c1);

        let mut out1 = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(req1),
            &mut out1,
            &ReceivePackOptions::default(),
        )
        .unwrap();
        let lines1 = read_report_lines(out1, true, true);
        assert_eq!(lines1, vec!["unpack ok", "ok refs/heads/main"]);
        assert_eq!(dst.refs.resolve("refs/heads/main").unwrap(), Some(h.c1));
        dst.assert_fsck_clean();

        // 3. Fast-forward update `c1 -> c2` using raw report-status (no sideband) + stateless_rpc.
        let oids_c2 = collect_objects_to_send(&src.odb, &[h.c2], &[h.c1]).unwrap();
        let pack_c2 = build_pack_bytes(&src.odb, &oids_c2, true).unwrap();
        let mut req2 = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req2);
            w.write_line(
                format!(
                    "{} {} refs/heads/main\0report-status-v2",
                    h.c1.to_hex(),
                    h.c2.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_flush().unwrap();
        }
        req2.extend_from_slice(&pack_c2);

        let mut out2 = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(req2),
            &mut out2,
            &ReceivePackOptions {
                stateless_rpc: true,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        let lines2 = read_report_lines(out2, false, false);
        assert_eq!(lines2, vec!["unpack ok", "ok refs/heads/main"]);
        assert_eq!(dst.refs.resolve("refs/heads/main").unwrap(), Some(h.c2));

        // 4. Non-FF update `c2 -> c3` rejected when allow_non_fast_forward=false.
        let oids_c3 = collect_objects_to_send(&src.odb, &[h.c3], &[h.c1]).unwrap();
        let pack_c3 = build_pack_bytes(&src.odb, &oids_c3, true).unwrap();
        let build_c2_to_c3 = || {
            let mut req = Vec::new();
            {
                let mut w = PktLineWriter::new(&mut req);
                w.write_line(
                    format!(
                        "{} {} refs/heads/main\0report-status side-band-64k",
                        h.c2.to_hex(),
                        h.c3.to_hex()
                    )
                    .as_bytes(),
                )
                .unwrap();
                w.write_flush().unwrap();
            }
            req.extend_from_slice(&pack_c3);
            req
        };

        let mut out_nonff = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(build_c2_to_c3()),
            &mut out_nonff,
            &ReceivePackOptions {
                stateless_rpc: true,
                allow_non_fast_forward: false,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        let lines_nonff = read_report_lines(out_nonff, true, false);
        assert_eq!(
            lines_nonff,
            vec!["unpack ok", "ng refs/heads/main non-fast-forward"]
        );
        assert_eq!(dst.refs.resolve("refs/heads/main").unwrap(), Some(h.c2));

        // 5. Same non-FF succeeds when allow_non_fast_forward=true.
        let mut out_ff_ok = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(build_c2_to_c3()),
            &mut out_ff_ok,
            &ReceivePackOptions {
                stateless_rpc: true,
                allow_non_fast_forward: true,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        let lines_ff_ok = read_report_lines(out_ff_ok, true, false);
        assert_eq!(lines_ff_ok, vec!["unpack ok", "ok refs/heads/main"]);
        assert_eq!(dst.refs.resolve("refs/heads/main").unwrap(), Some(h.c3));

        // 6. Delete ref (no pack sent) rejected when allow_delete=false, allowed when true.
        let build_del = || {
            let mut req = Vec::new();
            let mut w = PktLineWriter::new(&mut req);
            w.write_line(
                format!(
                    "{} {} refs/heads/main\0report-status",
                    h.c3.to_hex(),
                    ObjectId::null().to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_flush().unwrap();
            req
        };

        let mut out_del_no = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(build_del()),
            &mut out_del_no,
            &ReceivePackOptions {
                stateless_rpc: true,
                allow_delete: false,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            read_report_lines(out_del_no, false, false),
            vec!["unpack ok", "ng refs/heads/main deletion prohibited"]
        );
        assert_eq!(dst.refs.resolve("refs/heads/main").unwrap(), Some(h.c3));

        let mut out_del_yes = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(build_del()),
            &mut out_del_yes,
            &ReceivePackOptions {
                stateless_rpc: true,
                allow_delete: true,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            read_report_lines(out_del_yes, false, false),
            vec!["unpack ok", "ok refs/heads/main"]
        );
        assert_eq!(dst.refs.resolve("refs/heads/main").unwrap(), None);
        dst.assert_fsck_clean();
    }

    #[test]
    fn receive_pack_checked_out_branch_atomic_rollback_and_thin_pack() {
        let src = TestRepo::new(true);
        let h = populate_sample(&src);

        // Non-bare destination repo with HEAD -> refs/heads/main at c2.
        let dst = TestRepo::new(false);
        let all_oids = collect_objects_to_send(&src.odb, &[h.c2, h.c3], &[]).unwrap();
        let full_pack = build_pack_bytes(&src.odb, &all_oids, true).unwrap();
        ingest_pack_bytes(&dst.odb, &full_pack, DEFAULT_UNPACK_LIMIT).unwrap();
        dst.set_ref("refs/heads/main", h.c2);

        // Create a commit c4 descending from c2 so it's a valid FF on main.
        let b4 = src.write_blob(b"fourth commit content\n");
        let t4 = src.write_tree(vec![TreeEntry::new(FileMode::Regular, b"f4.txt", b4)]);
        let c4 = src.write_commit(t4, vec![h.c2], "fourth commit\n", 1700000040);
        let pack_c4 = build_pack_bytes(
            &src.odb,
            &collect_objects_to_send(&src.odb, &[c4], &[h.c2]).unwrap(),
            true,
        )
        .unwrap();

        // 1. Pushing to checked-out branch `refs/heads/main` with `atomic` + a valid new
        // branch `refs/heads/topic` MUST reject BOTH when allow_update_current=false.
        let mut req_atomic = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req_atomic);
            w.write_line(
                format!(
                    "{} {} refs/heads/main\0report-status side-band-64k atomic",
                    h.c2.to_hex(),
                    c4.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_line(
                format!(
                    "{} {} refs/heads/topic",
                    ObjectId::null().to_hex(),
                    c4.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_flush().unwrap();
        }
        req_atomic.extend_from_slice(&pack_c4);

        let mut out_atomic = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(req_atomic.clone()),
            &mut out_atomic,
            &ReceivePackOptions {
                stateless_rpc: true,
                allow_update_current: false,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        let lines = read_report_lines(out_atomic, true, false);
        assert_eq!(
            lines,
            vec![
                "unpack ok",
                "ng refs/heads/main branch is currently checked out",
                "ng refs/heads/topic atomic push failed",
            ]
        );
        // Neither ref was updated!
        assert_eq!(dst.refs.resolve("refs/heads/main").unwrap(), Some(h.c2));
        assert_eq!(dst.refs.resolve("refs/heads/topic").unwrap(), None);

        // 2. With allow_update_current=true, BOTH succeed atomically.
        let mut out_ok = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(req_atomic),
            &mut out_ok,
            &ReceivePackOptions {
                stateless_rpc: true,
                allow_update_current: true,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            read_report_lines(out_ok, true, false),
            vec!["unpack ok", "ok refs/heads/main", "ok refs/heads/topic"]
        );
        assert_eq!(dst.refs.resolve("refs/heads/main").unwrap(), Some(c4));
        assert_eq!(dst.refs.resolve("refs/heads/topic").unwrap(), Some(c4));

        // 3. Thin-pack ingestion through receive_pack: push a ref pointing to a blob
        // delta-compressed against `h.b1` (which exists in dst.odb, NOT in the pushed pack).
        let base_bytes = b"hello world\nline two\n".repeat(4);
        let new_blob_bytes = b"thin pack blob delivered via receive-pack\n";
        let new_blob_id = rgit_object::hash_object(ObjectKind::Blob, new_blob_bytes);
        let thin_pack = build_thin_ref_delta_pack(h.b1, &base_bytes, new_blob_bytes);
        let mut req_thin = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req_thin);
            w.write_line(
                format!(
                    "{} {} refs/tags/thin-blob\0report-status",
                    ObjectId::null().to_hex(),
                    new_blob_id.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_flush().unwrap();
        }
        req_thin.extend_from_slice(&thin_pack);

        let mut out_thin = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(req_thin),
            &mut out_thin,
            &ReceivePackOptions {
                stateless_rpc: true,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            read_report_lines(out_thin, false, false),
            vec!["unpack ok", "ok refs/tags/thin-blob"]
        );
        assert_eq!(
            dst.refs.resolve("refs/tags/thin-blob").unwrap(),
            Some(new_blob_id)
        );
        dst.assert_fsck_clean();
    }

    #[test]
    fn upload_archive_tar_with_prefix_modes_symlink_gitlink_and_gzip() {
        let tr = TestRepo::new(true);
        let _h = populate_sample(&tr);

        // 1. Plain ustar tar with --prefix=proj/
        let mut req = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req);
            w.write_text("argument --prefix=proj/").unwrap();
            w.write_text("argument HEAD").unwrap();
            w.write_flush().unwrap();
        }
        let mut out = Vec::new();
        upload_archive(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut Cursor::new(req),
            &mut out,
            &UploadArchiveOptions::default(),
        )
        .unwrap();

        let mut r = PktLineReader::new(Cursor::new(out));
        assert_eq!(r.read_packet().unwrap(), Packet::Data(b"ACK\n".to_vec()));
        assert_eq!(r.read_packet().unwrap(), Packet::Flush);

        let mut sb = SidebandReader::new(r);
        let mut tar_bytes = Vec::new();
        while let Some((band, payload)) = sb.read_band().unwrap() {
            assert_eq!(band, BAND_DATA);
            tar_bytes.extend_from_slice(&payload);
        }

        // Parse ustar tar blocks and verify checksums, paths, modes, and contents.
        assert_eq!(tar_bytes.len() % 512, 0);
        let mut entries: Vec<(String, u32, u8, String, Vec<u8>)> = Vec::new();
        let mut pos = 0;
        while pos + 512 <= tar_bytes.len() {
            let hdr = &tar_bytes[pos..pos + 512];
            pos += 512;
            if hdr.iter().all(|&b| b == 0) {
                break;
            }
            assert_eq!(&hdr[257..263], b"ustar\0");
            assert_eq!(&hdr[263..265], b"00");

            // Verify tar header checksum.
            let stored_cksum_str = std::str::from_utf8(&hdr[148..156])
                .unwrap()
                .trim_matches(|c: char| c == '\0' || c == ' ');
            let stored_cksum = u32::from_str_radix(stored_cksum_str, 8).unwrap();
            let mut copy = [0u8; 512];
            copy.copy_from_slice(hdr);
            copy[148..156].fill(b' ');
            let computed: u32 = copy.iter().map(|&b| b as u32).sum();
            assert_eq!(stored_cksum, computed);

            let name = std::str::from_utf8(hdr[0..100].split(|&b| b == 0).next().unwrap())
                .unwrap()
                .to_string();
            let mode = u32::from_str_radix(
                std::str::from_utf8(&hdr[100..108])
                    .unwrap()
                    .trim_matches(|c: char| c == '\0' || c == ' '),
                8,
            )
            .unwrap();
            let size = usize::from_str_radix(
                std::str::from_utf8(&hdr[124..136])
                    .unwrap()
                    .trim_matches(|c: char| c == '\0' || c == ' '),
                8,
            )
            .unwrap();
            let typeflag = hdr[156];
            let linkname = std::str::from_utf8(hdr[157..257].split(|&b| b == 0).next().unwrap())
                .unwrap()
                .to_string();

            let data = tar_bytes[pos..pos + size].to_vec();
            let padded = (size + 511) & !511;
            pos += padded;
            entries.push((name, mode, typeflag, linkname, data));
        }

        let find = |p: &str| entries.iter().find(|e| e.0 == p).cloned().unwrap();
        assert_eq!(find("proj/").1, 0o755);
        assert_eq!(find("proj/").2, b'5');

        let readme = find("proj/README.md");
        assert_eq!(readme.1, 0o644);
        assert_eq!(readme.2, b'0');
        assert_eq!(readme.4, b"hello world\nline two\nline three added\n".repeat(4));

        let bin_dir = find("proj/bin/");
        assert_eq!(bin_dir.1, 0o755);
        assert_eq!(bin_dir.2, b'5');

        let run_sh = find("proj/bin/run.sh");
        assert_eq!(run_sh.1, 0o755);
        assert_eq!(run_sh.2, b'0');
        assert_eq!(run_sh.4, b"#!/bin/sh\necho hi\n");

        let link = find("proj/link");
        assert_eq!(link.1, 0o777);
        assert_eq!(link.2, b'2');
        assert_eq!(link.3, "README.md");

        let submod = find("proj/submod/");
        assert_eq!(submod.1, 0o755);
        assert_eq!(submod.2, b'5');

        // 2. tar.gz format wraps the exact same tar bytes in a valid RFC 1952 gzip frame.
        let mut gz_req = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut gz_req);
            w.write_text("argument --format=tar.gz").unwrap();
            w.write_text("argument --prefix=proj/").unwrap();
            w.write_text("argument HEAD").unwrap();
            w.write_flush().unwrap();
        }
        let mut gz_out = Vec::new();
        upload_archive(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut Cursor::new(gz_req),
            &mut gz_out,
            &UploadArchiveOptions::default(),
        )
        .unwrap();
        let mut gr = PktLineReader::new(Cursor::new(gz_out));
        assert_eq!(gr.read_packet().unwrap(), Packet::Data(b"ACK\n".to_vec()));
        assert_eq!(gr.read_packet().unwrap(), Packet::Flush);
        let mut gsb = SidebandReader::new(gr);
        let mut gz_bytes = Vec::new();
        gsb.demux_to(&mut gz_bytes, &mut Vec::new()).unwrap();
        assert_eq!(&gz_bytes[0..3], &[0x1f, 0x8b, 0x08]);
        let inflated = inflate_raw(&gz_bytes[10..gz_bytes.len() - 8], None).unwrap();
        assert_eq!(inflated, tar_bytes);

        // 3. Unknown ref returns NACK + Err(Error::Rejected).
        let mut bad_req = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut bad_req);
            w.write_text("argument refs/heads/nonexistent").unwrap();
            w.write_flush().unwrap();
        }
        let mut bad_out = Vec::new();
        let err = upload_archive(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut Cursor::new(bad_req),
            &mut bad_out,
            &UploadArchiveOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(err, Error::Rejected(_)));
        let mut br = PktLineReader::new(Cursor::new(bad_out));
        let nack = br.read_until_flush().unwrap();
        assert!(nack[0].starts_with(b"NACK "));
    }

    #[test]
    fn upload_archive_path_filters_subpath_and_long_paths() {
        let tr = TestRepo::new(true);
        let deep_blob = tr.write_blob(b"deep file content\n");
        let other_blob = tr.write_blob(b"other content\n");

        // Build a path > 100 bytes (ustar prefix+name split) and a path > 260 bytes (PAX).
        let long_name = "a".repeat(120);
        let t_leaf = tr.write_tree(vec![TreeEntry::new(
            FileMode::Regular,
            long_name.as_bytes(),
            deep_blob,
        )]);
        let dir_seg = "d".repeat(80);
        let t_mid2 = tr.write_tree(vec![TreeEntry::new(FileMode::Tree, dir_seg.as_bytes(), t_leaf)]);
        let t_mid1 = tr.write_tree(vec![TreeEntry::new(FileMode::Tree, dir_seg.as_bytes(), t_mid2)]);
        let t_root = tr.write_tree(vec![
            TreeEntry::new(FileMode::Tree, b"sub", t_mid1),
            TreeEntry::new(FileMode::Regular, b"top.txt", other_blob),
        ]);
        let c = tr.write_commit(t_root, vec![], "long paths\n", 1700000200);
        tr.set_ref("refs/heads/main", c);

        // Request archive filtered to `sub` only.
        let mut req = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req);
            w.write_text("argument HEAD").unwrap();
            w.write_text("argument sub").unwrap();
            w.write_flush().unwrap();
        }
        let mut out = Vec::new();
        upload_archive(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            &mut Cursor::new(req),
            &mut out,
            &UploadArchiveOptions::default(),
        )
        .unwrap();

        let mut r = PktLineReader::new(Cursor::new(out));
        assert_eq!(r.read_packet().unwrap(), Packet::Data(b"ACK\n".to_vec()));
        assert_eq!(r.read_packet().unwrap(), Packet::Flush);
        let mut sb = SidebandReader::new(r);
        let mut tar_bytes = Vec::new();
        sb.demux_to(&mut tar_bytes, &mut Vec::new()).unwrap();

        // Verify PAX extended header (`typeflag == b'x'`) was emitted for >260 byte path
        // and `top.txt` was filtered out.
        let mut found_pax = false;
        let mut found_top = false;
        let mut pos = 0;
        while pos + 512 <= tar_bytes.len() {
            let hdr = &tar_bytes[pos..pos + 512];
            pos += 512;
            if hdr.iter().all(|&b| b == 0) {
                break;
            }
            let name = std::str::from_utf8(hdr[0..100].split(|&b| b == 0).next().unwrap()).unwrap();
            if name == "top.txt" {
                found_top = true;
            }
            let typeflag = hdr[156];
            let size = usize::from_str_radix(
                std::str::from_utf8(&hdr[124..136])
                    .unwrap()
                    .trim_matches(|c: char| c == '\0' || c == ' '),
                8,
            )
            .unwrap();
            let payload = &tar_bytes[pos..pos + size];
            if typeflag == b'x' {
                let pax_text = std::str::from_utf8(payload).unwrap();
                let expected = format!("path=sub/{}/{}/{}\n", dir_seg, dir_seg, long_name);
                if pax_text.contains(&expected) {
                    found_pax = true;
                }
            }
            pos += (size + 511) & !511;
        }
        assert!(found_pax, "expected PAX header for >260-byte path");
        assert!(!found_top, "top.txt should have been excluded by path filter");
    }

    /// Helper: builds a minimal valid Packfile v2 containing raw `(ObjectKind, Vec<u8>)`
    /// objects without requiring referenced objects to exist in any ODB.
    fn build_raw_pack_entries(entries: &[(ObjectKind, Vec<u8>)]) -> Vec<u8> {
        let mut pack = Vec::new();
        pack.extend_from_slice(b"PACK");
        pack.extend_from_slice(&2u32.to_be_bytes());
        pack.extend_from_slice(&(entries.len() as u32).to_be_bytes());

        for (kind, payload) in entries {
            let type_code: u8 = match kind {
                ObjectKind::Commit => 1,
                ObjectKind::Tree => 2,
                ObjectKind::Blob => 3,
                ObjectKind::Tag => 4,
            };
            let mut sz = payload.len() as u64;
            let mut first = (type_code << 4) | ((sz & 0x0f) as u8);
            sz >>= 4;
            if sz != 0 {
                first |= 0x80;
            }
            pack.push(first);
            while sz != 0 {
                let mut b = (sz & 0x7f) as u8;
                sz >>= 7;
                if sz != 0 {
                    b |= 0x80;
                }
                pack.push(b);
            }
            let compressed = deflate_zlib(payload, CompressionLevel::Default).unwrap();
            pack.extend_from_slice(&compressed);
        }

        let mut sha = Sha1::new();
        sha.update(&pack);
        pack.extend_from_slice(&sha.finish());
        pack
    }

    fn read_raw_report_status(bytes: &[u8]) -> Vec<String> {
        let mut r = PktLineReader::new(Cursor::new(bytes));
        r.read_until_flush()
            .unwrap()
            .into_iter()
            .map(|p| std::str::from_utf8(strip_pkt_lf(&p)).unwrap().to_string())
            .collect()
    }

    #[test]
    fn receive_pack_rejects_incomplete_object_graph_and_preserves_fsck() {
        let dst = TestRepo::new(true);
        let null_hex = ObjectId::null().to_hex();
        let sig = Signature::new("Test User", "test@example.com", Timestamp::new(1700000300, 0));

        // 1. Structurally valid pack containing a commit whose tree OID (`1111...`) is missing.
        let missing_tree = ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap();
        let broken_commit = Commit::new(
            missing_tree,
            vec![],
            sig.clone(),
            sig.clone(),
            vec![],
            "broken tree ref\n",
        );
        let broken_commit_bytes = broken_commit.serialize();
        let broken_commit_id =
            rgit_object::hash_object(ObjectKind::Commit, &broken_commit_bytes);
        let pack = build_raw_pack_entries(&[(ObjectKind::Commit, broken_commit_bytes.clone())]);

        let mut req = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req);
            w.write_packet(
                format!(
                    "{} {} refs/heads/broken\0report-status\n",
                    null_hex,
                    broken_commit_id.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_flush().unwrap();
        }
        req.extend_from_slice(&pack);

        let mut out = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(req),
            &mut out,
            &ReceivePackOptions {
                stateless_rpc: true,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();

        let status = read_raw_report_status(&out);
        assert_eq!(
            status,
            vec![
                "unpack ok".to_string(),
                "ng refs/heads/broken missing necessary objects".to_string(),
            ]
        );
        assert!(dst.refs.resolve("refs/heads/broken").unwrap().is_none());
        let fresh_odb = Odb::open_repo(&dst.repo).unwrap();
        assert!(!fresh_odb.exists(&broken_commit_id).unwrap());
        let report = fsck(
            &dst.repo,
            &fresh_odb,
            &dst.refs,
            &FsckOptions {
                full: true,
                strict: true,
                ..FsckOptions::default()
            },
        )
        .unwrap();
        assert!(report.is_clean(), "fsck problems: {:?}", report.problems);

        // 2. Commit + tree referencing a missing blob (`2222...`).
        let missing_blob = ObjectId::from_hex("2222222222222222222222222222222222222222").unwrap();
        let mut bad_tree = Tree::new();
        bad_tree.insert(TreeEntry::new(FileMode::Regular, b"ghost.txt", missing_blob));
        let bad_tree_bytes = bad_tree.serialize();
        let bad_tree_id = rgit_object::hash_object(ObjectKind::Tree, &bad_tree_bytes);
        let commit_bad_blob = Commit::new(
            bad_tree_id,
            vec![],
            sig.clone(),
            sig.clone(),
            vec![],
            "missing blob\n",
        );
        let commit_bad_blob_bytes = commit_bad_blob.serialize();
        let commit_bad_blob_id =
            rgit_object::hash_object(ObjectKind::Commit, &commit_bad_blob_bytes);
        let pack_bad_blob = build_raw_pack_entries(&[
            (ObjectKind::Tree, bad_tree_bytes),
            (ObjectKind::Commit, commit_bad_blob_bytes),
        ]);

        let mut req2 = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req2);
            w.write_packet(
                format!(
                    "{} {} refs/heads/broken-blob\0report-status\n",
                    null_hex,
                    commit_bad_blob_id.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_flush().unwrap();
        }
        req2.extend_from_slice(&pack_bad_blob);

        let mut out2 = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(req2),
            &mut out2,
            &ReceivePackOptions {
                stateless_rpc: true,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            read_raw_report_status(&out2),
            vec![
                "unpack ok".to_string(),
                "ng refs/heads/broken-blob missing necessary objects".to_string(),
            ]
        );
        assert!(dst.refs.resolve("refs/heads/broken-blob").unwrap().is_none());
        dst.assert_fsck_clean();

        // 3. Commit with valid tree + blob but missing parent (`3333...`).
        let ok_blob_bytes = b"hello\n".to_vec();
        let ok_blob_id = rgit_object::hash_object(ObjectKind::Blob, &ok_blob_bytes);
        let mut ok_tree = Tree::new();
        ok_tree.insert(TreeEntry::new(FileMode::Regular, b"hello.txt", ok_blob_id));
        let ok_tree_bytes = ok_tree.serialize();
        let ok_tree_id = rgit_object::hash_object(ObjectKind::Tree, &ok_tree_bytes);
        let missing_parent =
            ObjectId::from_hex("3333333333333333333333333333333333333333").unwrap();
        let commit_bad_parent = Commit::new(
            ok_tree_id,
            vec![missing_parent],
            sig.clone(),
            sig.clone(),
            vec![],
            "missing parent\n",
        );
        let commit_bad_parent_bytes = commit_bad_parent.serialize();
        let commit_bad_parent_id =
            rgit_object::hash_object(ObjectKind::Commit, &commit_bad_parent_bytes);
        let pack_bad_parent = build_raw_pack_entries(&[
            (ObjectKind::Blob, ok_blob_bytes.clone()),
            (ObjectKind::Tree, ok_tree_bytes.clone()),
            (ObjectKind::Commit, commit_bad_parent_bytes),
        ]);

        let mut req3 = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req3);
            w.write_packet(
                format!(
                    "{} {} refs/heads/broken-parent\0report-status\n",
                    null_hex,
                    commit_bad_parent_id.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_flush().unwrap();
        }
        req3.extend_from_slice(&pack_bad_parent);

        let mut out3 = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(req3),
            &mut out3,
            &ReceivePackOptions {
                stateless_rpc: true,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            read_raw_report_status(&out3),
            vec![
                "unpack ok".to_string(),
                "ng refs/heads/broken-parent missing necessary objects".to_string(),
            ]
        );
        assert!(dst.refs.resolve("refs/heads/broken-parent").unwrap().is_none());
        dst.assert_fsck_clean();

        // 4. Annotated tag pointing to a missing target commit (`4444...`).
        let missing_target =
            ObjectId::from_hex("4444444444444444444444444444444444444444").unwrap();
        let bad_tag = Tag::new(
            missing_target,
            ObjectKind::Commit,
            "v-broken",
            Some(sig.clone()),
            "dangling tag\n",
        );
        let bad_tag_bytes = bad_tag.serialize();
        let bad_tag_id = rgit_object::hash_object(ObjectKind::Tag, &bad_tag_bytes);
        let pack_bad_tag = build_raw_pack_entries(&[(ObjectKind::Tag, bad_tag_bytes)]);

        let mut req4 = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req4);
            w.write_packet(
                format!(
                    "{} {} refs/tags/v-broken\0report-status\n",
                    null_hex,
                    bad_tag_id.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_flush().unwrap();
        }
        req4.extend_from_slice(&pack_bad_tag);

        let mut out4 = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(req4),
            &mut out4,
            &ReceivePackOptions {
                stateless_rpc: true,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            read_raw_report_status(&out4),
            vec![
                "unpack ok".to_string(),
                "ng refs/tags/v-broken missing necessary objects".to_string(),
            ]
        );
        assert!(dst.refs.resolve("refs/tags/v-broken").unwrap().is_none());
        dst.assert_fsck_clean();

        // 5. Commit with passive 160000 gitlink pointing to a nonexistent submodule OID MUST pass.
        let submod_oid = ObjectId::from_hex("5555555555555555555555555555555555555555").unwrap();
        let mut gitlink_tree = Tree::new();
        gitlink_tree.insert(TreeEntry::new(FileMode::Regular, b"hello.txt", ok_blob_id));
        gitlink_tree.insert(TreeEntry::new(FileMode::Gitlink, b"submod", submod_oid));
        let gitlink_tree_bytes = gitlink_tree.serialize();
        let gitlink_tree_id = rgit_object::hash_object(ObjectKind::Tree, &gitlink_tree_bytes);
        let good_commit = Commit::new(
            gitlink_tree_id,
            vec![],
            sig.clone(),
            sig,
            vec![],
            "good with gitlink\n",
        );
        let good_commit_bytes = good_commit.serialize();
        let good_commit_id = rgit_object::hash_object(ObjectKind::Commit, &good_commit_bytes);

        // Also mix in `broken_commit` in the same non-atomic push to verify selective migration
        // keeps `refs/heads/good` valid while keeping the broken commit out of the main ODB.
        let mixed_pack = build_raw_pack_entries(&[
            (ObjectKind::Blob, ok_blob_bytes),
            (ObjectKind::Tree, gitlink_tree_bytes),
            (ObjectKind::Commit, good_commit_bytes),
            (ObjectKind::Commit, broken_commit_bytes),
        ]);
        let mut req5 = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req5);
            w.write_packet(
                format!(
                    "{} {} refs/heads/with-gitlink\0report-status\n",
                    null_hex,
                    good_commit_id.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_text(&format!(
                "{} {} refs/heads/broken-mixed",
                null_hex,
                broken_commit_id.to_hex()
            ))
            .unwrap();
            w.write_flush().unwrap();
        }
        req5.extend_from_slice(&mixed_pack);

        let mut out5 = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(req5),
            &mut out5,
            &ReceivePackOptions {
                stateless_rpc: true,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            read_raw_report_status(&out5),
            vec![
                "unpack ok".to_string(),
                "ok refs/heads/with-gitlink".to_string(),
                "ng refs/heads/broken-mixed missing necessary objects".to_string(),
            ]
        );
        assert_eq!(
            dst.refs.resolve("refs/heads/with-gitlink").unwrap(),
            Some(good_commit_id)
        );
        assert!(dst.refs.resolve("refs/heads/broken-mixed").unwrap().is_none());
        let fresh_after_mixed = Odb::open_repo(&dst.repo).unwrap();
        assert!(!fresh_after_mixed.exists(&broken_commit_id).unwrap());
        let report_after_mixed = fsck(
            &dst.repo,
            &fresh_after_mixed,
            &dst.refs,
            &FsckOptions {
                full: true,
                strict: true,
                ..FsckOptions::default()
            },
        )
        .unwrap();
        assert!(
            report_after_mixed.is_clean(),
            "fsck problems after mixed push: {:?}",
            report_after_mixed.problems
        );
    }

    #[test]
    fn receive_pack_streaming_duplex_pipe_responds_without_eof() {
        use std::os::unix::net::UnixStream;
        use std::time::Duration;

        let src = TestRepo::new(true);
        let b1_data = b"base line 1\nbase line 2\nbase line 3\n".repeat(12);
        let b2_data = b"base line 1\nbase line 2 modified\nbase line 3\n".repeat(12);
        let b1 = src.write_blob(&b1_data);
        let b2 = src.write_blob(&b2_data);
        let t1 = src.write_tree(vec![TreeEntry::new(FileMode::Regular, b"file.txt", b1)]);
        let t2 = src.write_tree(vec![TreeEntry::new(FileMode::Regular, b"file.txt", b2)]);
        let c1 = src.write_commit(t1, vec![], "commit 1\n", 1700000400);
        let c2 = src.write_commit(t2, vec![c1], "commit 2\n", 1700000401);
        src.set_ref("refs/heads/main", c2);

        let oids = collect_objects_to_send(&src.odb, &[c2], &[]).unwrap();
        let pack = build_pack_bytes(&src.odb, &oids, true).unwrap();

        let dst = TestRepo::new(true);
        let dst_git_dir = dst.repo.git_dir().to_path_buf();

        // Round-trip 1: Full push with OFS_DELTA + side-band-64k over a persistent UnixStream
        // where the client MUST receive report-status BEFORE closing its write side.
        let (client_sock, server_sock) = UnixStream::pair().unwrap();
        client_sock
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        server_sock
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();

        let server_git_dir = dst_git_dir.clone();
        let server_handle = std::thread::spawn(move || {
            let repo = RepoPaths::from_git_dir(&server_git_dir, None).unwrap();
            let odb = Odb::open_repo(&repo).unwrap();
            let refs = RefStore::open(&repo).unwrap();
            let mut srv_rx = BufReader::new(server_sock.try_clone().unwrap());
            let mut srv_tx = server_sock;
            receive_pack(
                &repo,
                &odb,
                &refs,
                &mut srv_rx,
                &mut srv_tx,
                &ReceivePackOptions {
                    allow_delete: true,
                    ..ReceivePackOptions::default()
                },
            )
        });

        let mut cli_rx = BufReader::new(client_sock.try_clone().unwrap());
        let mut cli_tx = client_sock;

        // Read ref advertisement.
        let mut pkt_rx = PktLineReader::new(&mut cli_rx);
        let adv_lines = pkt_rx.read_until_flush().unwrap();
        assert!(!adv_lines.is_empty());

        // Write commands + 0000 + pack WITHOUT closing cli_tx!
        {
            let mut pkt_tx = PktLineWriter::new(&mut cli_tx);
            pkt_tx
                .write_packet(
                    format!(
                        "{} {} refs/heads/main\0report-status side-band-64k ofs-delta\n",
                        ObjectId::null().to_hex(),
                        c2.to_hex()
                    )
                    .as_bytes(),
                )
                .unwrap();
            pkt_tx.write_flush().unwrap();
            pkt_tx.flush().unwrap();
        }
        cli_tx.write_all(&pack).unwrap();
        cli_tx.flush().unwrap();

        // Client reads full sideband report-status while cli_tx is still open (no EOF!).
        let mut sb = SidebandReader::new(pkt_rx);
        let mut status_payload = Vec::new();
        while let Some((band, chunk)) = sb.read_band().unwrap() {
            assert_eq!(band, BAND_DATA);
            status_payload.extend_from_slice(&chunk);
        }
        let status_lines = read_raw_report_status(&status_payload);
        assert_eq!(
            status_lines,
            vec!["unpack ok".to_string(), "ok refs/heads/main".to_string()]
        );

        // Only now close the client socket and join the server.
        drop(cli_tx);
        drop(sb);
        server_handle.join().unwrap().unwrap();

        assert_eq!(dst.refs.resolve("refs/heads/main").unwrap(), Some(c2));
        dst.assert_fsck_clean();

        // Round-trip 2: Empty 0-object pack (creating a branch at already-present commit `c1`)
        // over raw report-status on a persistent non-EOF duplex stream.
        let empty_pack = build_raw_pack_entries(&[]);
        assert_eq!(empty_pack.len(), 32);

        let (client_sock2, server_sock2) = UnixStream::pair().unwrap();
        client_sock2
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        server_sock2
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();

        let server_git_dir2 = dst_git_dir;
        let server_handle2 = std::thread::spawn(move || {
            let repo = RepoPaths::from_git_dir(&server_git_dir2, None).unwrap();
            let odb = Odb::open_repo(&repo).unwrap();
            let refs = RefStore::open(&repo).unwrap();
            let mut srv_rx = BufReader::new(server_sock2.try_clone().unwrap());
            let mut srv_tx = server_sock2;
            receive_pack(
                &repo,
                &odb,
                &refs,
                &mut srv_rx,
                &mut srv_tx,
                &ReceivePackOptions::default(),
            )
        });

        let mut cli_rx2 = BufReader::new(client_sock2.try_clone().unwrap());
        let mut cli_tx2 = client_sock2;

        let mut pkt_rx2 = PktLineReader::new(&mut cli_rx2);
        let _adv2 = pkt_rx2.read_until_flush().unwrap();

        {
            let mut pkt_tx2 = PktLineWriter::new(&mut cli_tx2);
            pkt_tx2
                .write_packet(
                    format!(
                        "{} {} refs/heads/v1\0report-status\n",
                        ObjectId::null().to_hex(),
                        c1.to_hex()
                    )
                    .as_bytes(),
                )
                .unwrap();
            pkt_tx2.write_flush().unwrap();
            pkt_tx2.flush().unwrap();
        }
        cli_tx2.write_all(&empty_pack).unwrap();
        cli_tx2.flush().unwrap();

        // Read raw report-status before closing cli_tx2!
        let raw_pkts = pkt_rx2.read_until_flush().unwrap();
        let raw_lines: Vec<String> = raw_pkts
            .into_iter()
            .map(|p| std::str::from_utf8(strip_pkt_lf(&p)).unwrap().to_string())
            .collect();
        assert_eq!(
            raw_lines,
            vec!["unpack ok".to_string(), "ok refs/heads/v1".to_string()]
        );

        drop(cli_tx2);
        drop(pkt_rx2);
        server_handle2.join().unwrap().unwrap();

        assert_eq!(dst.refs.resolve("refs/heads/v1").unwrap(), Some(c1));
        dst.assert_fsck_clean();
    }

    #[test]
    fn receive_pack_applies_deletes_before_creates_for_df_swap_and_atomic_rollback() {
        let tr = TestRepo::new(true);
        let b1 = tr.write_blob(b"one\n");
        let t1 = tr.write_tree(vec![TreeEntry::new(FileMode::Regular, b"f", b1)]);
        let c1 = tr.write_commit(t1, vec![], "c1\n", 1700000500);
        let c2 = tr.write_commit(t1, vec![c1], "c2\n", 1700000501);
        tr.set_ref("refs/heads/a", c1);

        let empty_pack = build_raw_pack_entries(&[]);
        let null_hex = ObjectId::null().to_hex();
        let opts = ReceivePackOptions {
            allow_delete: true,
            stateless_rpc: true,
            ..ReceivePackOptions::default()
        };

        // 1. Wire order: create `refs/heads/a/b` BEFORE delete `refs/heads/a`.
        let mut req1 = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req1);
            w.write_packet(
                format!(
                    "{} {} refs/heads/a/b\0report-status delete-refs\n",
                    null_hex,
                    c2.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_text(&format!("{} {} refs/heads/a", c1.to_hex(), null_hex))
                .unwrap();
            w.write_flush().unwrap();
        }
        req1.extend_from_slice(&empty_pack);

        let mut out1 = Vec::new();
        receive_pack(&tr.repo, &tr.odb, &tr.refs, &mut Cursor::new(req1), &mut out1, &opts)
            .unwrap();
        assert_eq!(
            read_raw_report_status(&out1),
            vec![
                "unpack ok".to_string(),
                "ok refs/heads/a/b".to_string(),
                "ok refs/heads/a".to_string(),
            ]
        );
        assert!(tr.refs.resolve("refs/heads/a").unwrap().is_none());
        assert_eq!(tr.refs.resolve("refs/heads/a/b").unwrap(), Some(c2));

        // 2. Reverse swap in wire order: create `refs/heads/a` BEFORE delete `refs/heads/a/b`.
        let mut req2 = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req2);
            w.write_packet(
                format!(
                    "{} {} refs/heads/a\0report-status delete-refs\n",
                    null_hex,
                    c2.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_text(&format!("{} {} refs/heads/a/b", c2.to_hex(), null_hex))
                .unwrap();
            w.write_flush().unwrap();
        }
        req2.extend_from_slice(&empty_pack);

        let mut out2 = Vec::new();
        receive_pack(&tr.repo, &tr.odb, &tr.refs, &mut Cursor::new(req2), &mut out2, &opts)
            .unwrap();
        assert_eq!(
            read_raw_report_status(&out2),
            vec![
                "unpack ok".to_string(),
                "ok refs/heads/a".to_string(),
                "ok refs/heads/a/b".to_string(),
            ]
        );
        assert_eq!(tr.refs.resolve("refs/heads/a").unwrap(), Some(c2));
        assert!(tr.refs.resolve("refs/heads/a/b").unwrap().is_none());

        // 3. Atomic rollback after delete+create succeeded when a later create hits a pre-existing
        //    on-disk D/F conflict (`refs/heads/existing/nested`).
        tr.set_ref("refs/heads/existing/nested", c1);
        let mut req3 = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req3);
            w.write_packet(
                format!(
                    "{} {} refs/heads/a/b\0report-status delete-refs atomic\n",
                    null_hex,
                    c2.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_text(&format!("{} {} refs/heads/a", c2.to_hex(), null_hex))
                .unwrap();
            w.write_text(&format!(
                "{} {} refs/heads/existing",
                null_hex,
                c2.to_hex()
            ))
            .unwrap();
            w.write_flush().unwrap();
        }
        req3.extend_from_slice(&empty_pack);

        let mut out3 = Vec::new();
        receive_pack(&tr.repo, &tr.odb, &tr.refs, &mut Cursor::new(req3), &mut out3, &opts)
            .unwrap();
        let status3 = read_raw_report_status(&out3);
        assert_eq!(status3[0], "unpack ok");
        assert!(status3[1].starts_with("ng refs/heads/a/b "), "{:?}", status3);
        assert!(status3[2].starts_with("ng refs/heads/a "), "{:?}", status3);
        assert!(
            status3[3].starts_with("ng refs/heads/existing "),
            "{:?}",
            status3
        );

        // Rollback must have removed `refs/heads/a/b` first, then restored `refs/heads/a` -> `c2`.
        assert_eq!(tr.refs.resolve("refs/heads/a").unwrap(), Some(c2));
        assert!(tr.refs.resolve("refs/heads/a/b").unwrap().is_none());
        assert_eq!(
            tr.refs.resolve("refs/heads/existing/nested").unwrap(),
            Some(c1)
        );
        tr.assert_fsck_clean();
    }

    #[test]
    fn receive_pack_large_pack_quarantine_migration_type_mismatch_and_chunked_boundary() {
        // 1. Test `read_pack_stream_exact` over a tiny 7-byte chunked BufRead with trailing
        //    sentinel bytes after the 20-byte SHA-1 trailer to prove zero over-consumption.
        struct TinyChunkBufRead {
            data: Vec<u8>,
            pos: usize,
            chunk_size: usize,
        }
        impl std::io::Read for TinyChunkBufRead {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let rem = self.data.len() - self.pos;
                let n = rem.min(buf.len()).min(self.chunk_size);
                buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
                self.pos += n;
                Ok(n)
            }
        }
        impl BufRead for TinyChunkBufRead {
            fn fill_buf(&mut self) -> io::Result<&[u8]> {
                let end = (self.pos + self.chunk_size).min(self.data.len());
                Ok(&self.data[self.pos..end])
            }
            fn consume(&mut self, amt: usize) {
                self.pos += amt;
            }
        }

        // Build a repo with > DEFAULT_UNPACK_LIMIT (105+) objects so receive_pack uses
        // `index_pack` + `.pack`/`.idx` quarantine migration AND produces multi-byte OFS_DELTA.
        let src = TestRepo::new(true);
        let mut entries = Vec::new();
        for i in 0..110u32 {
            let content = format!(
                "shared header line for delta compression {}\n{}\n",
                "x".repeat(200),
                i
            );
            let blob = src.write_blob(content.as_bytes());
            entries.push(TreeEntry::new(
                FileMode::Regular,
                format!("f{:03}.txt", i).as_bytes(),
                blob,
            ));
        }
        let tree = src.write_tree(entries);
        let commit = src.write_commit(tree, vec![], "110 blobs\n", 1700000600);
        src.set_ref("refs/heads/main", commit);

        let oids = collect_objects_to_send(&src.odb, &[commit], &[]).unwrap();
        assert!(oids.len() >= DEFAULT_UNPACK_LIMIT);
        let large_pack = build_pack_bytes(&src.odb, &oids, true).unwrap();

        let sentinel = b"TRAILING_UNREAD_SENTINEL";
        let mut framed = large_pack.clone();
        framed.extend_from_slice(sentinel);
        let mut tiny_reader = TinyChunkBufRead {
            data: framed,
            pos: 0,
            chunk_size: 7,
        };
        let mut captured = Vec::new();
        let obj_count = read_pack_stream_exact(&mut tiny_reader, &mut captured).unwrap();
        assert_eq!(obj_count as usize, oids.len());
        assert_eq!(captured, large_pack);
        assert_eq!(&tiny_reader.data[tiny_reader.pos..], sentinel);

        // 2. Push the >=100-object pack into a fresh bare repo and verify `.pack`/`.idx`
        //    quarantine migration, zero leftover incoming dirs, and clean strict fsck.
        let dst = TestRepo::new(true);
        let null_hex = ObjectId::null().to_hex();
        let mut req = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req);
            w.write_packet(
                format!(
                    "{} {} refs/heads/main\0report-status ofs-delta\n",
                    null_hex,
                    commit.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_flush().unwrap();
        }
        req.extend_from_slice(&large_pack);

        let mut out = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(req),
            &mut out,
            &ReceivePackOptions {
                stateless_rpc: true,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            read_raw_report_status(&out),
            vec!["unpack ok".to_string(), "ok refs/heads/main".to_string()]
        );
        assert_eq!(dst.refs.resolve("refs/heads/main").unwrap(), Some(commit));

        let fresh_odb = Odb::open_repo(&dst.repo).unwrap();
        assert!(
            !fresh_odb.packs().is_empty(),
            "expected large pack to be migrated as a .pack/.idx pair"
        );
        for entry in fs::read_dir(dst.odb.objects_dir()).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(
                !name.starts_with("rgit-incoming-"),
                "quarantine directory leaked: {}",
                name
            );
        }
        dst.assert_fsck_clean();

        // 3. Wrong object type in connectivity graph: a commit whose `tree` points to an
        //    existing BLOB OID must be rejected with `missing necessary objects`.
        let existing_blob = dst.write_blob(b"i am a blob not a tree\n");
        let sig = Signature::new("Test User", "test@example.com", Timestamp::new(1700000605, 0));
        let bad_type_commit = Commit::new(
            existing_blob,
            vec![],
            sig.clone(),
            sig,
            vec![],
            "tree is actually a blob\n",
        );
        let bad_type_bytes = bad_type_commit.serialize();
        let bad_type_id = rgit_object::hash_object(ObjectKind::Commit, &bad_type_bytes);
        let bad_type_pack = build_raw_pack_entries(&[(ObjectKind::Commit, bad_type_bytes)]);

        let mut req_bad = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut req_bad);
            w.write_packet(
                format!(
                    "{} {} refs/heads/bad-type\0report-status\n",
                    null_hex,
                    bad_type_id.to_hex()
                )
                .as_bytes(),
            )
            .unwrap();
            w.write_flush().unwrap();
        }
        req_bad.extend_from_slice(&bad_type_pack);

        let mut out_bad = Vec::new();
        receive_pack(
            &dst.repo,
            &dst.odb,
            &dst.refs,
            &mut Cursor::new(req_bad),
            &mut out_bad,
            &ReceivePackOptions {
                stateless_rpc: true,
                ..ReceivePackOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            read_raw_report_status(&out_bad),
            vec![
                "unpack ok".to_string(),
                "ng refs/heads/bad-type missing necessary objects".to_string(),
            ]
        );
        assert!(dst.refs.resolve("refs/heads/bad-type").unwrap().is_none());
        dst.assert_fsck_clean();
    }
}
