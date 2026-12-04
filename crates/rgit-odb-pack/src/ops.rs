//! Whole-database operations: `index-pack`, `unpack-objects`, `repack`, `gc`, `prune`, `fsck`.
//!
//! Hidden invariants:
//! - Pack streaming (`index_pack`, `unpack_objects`, `fsck` pack verification) reads `.pack`
//!   files sequentially in bounded 64 KiB chunks while maintaining exact byte offsets, raw
//!   entry IEEE CRC32s, and pack-wide SHA-1 verification without ever buffering a whole `.pack`.
//! - `index_pack` resolves both `OFS_DELTA` and `REF_DELTA` (including out-of-order/forward
//!   `REF_DELTA` entries via a pending delta table) with iterative worklists, cycle/unresolved
//!   detection, and bounded LRU caching of reconstructed base payloads, then delegates `.idx` v2
//!   serialization to [`crate::writer::write_idx_v2`].
//! - `repack` preserves `.keep`-protected packs and never deletes the newly created pack; `prune`
//!   protects objects reachable from all refs, `HEAD`, pseudorefs, reflog old/new OIDs, and
//!   `extra_roots`, as well as objects newer than `expire`.

use crate::delta::apply_delta;
use crate::error::{Error, Result};
use crate::odb::Odb;
use crate::pack::{PackFile, PackIndex};
use crate::writer::{compute_pack_stem, write_idx_v2, PackIndexEntry, PackWriter, PackWriterOptions};
use rgit_hash_zlib::{Crc32, InflateStream, Sha1};
use rgit_object::{compare_tree_names, Commit, FileMode, Object, ObjectId, ObjectKind, Tag, Tree};
use rgit_refs_config::{PackRefsOptions, RefStore, RefValue, RepoPaths};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{self, Read};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

/// Packfile v2 magic bytes (`PACK`).
const PACK_MAGIC: [u8; 4] = *b"PACK";
/// Packfile v2 version number.
const PACK_VERSION: u32 = 2;
/// Packfile header length (`PACK` + version + count).
const PACK_HEADER_SIZE: u64 = 12;
/// Packfile trailing SHA-1 length.
const PACK_TRAILER_SIZE: u64 = 20;

/// Pack entry type codes (3 bits).
const OBJ_COMMIT: u8 = 1;
const OBJ_TREE: u8 = 2;
const OBJ_BLOB: u8 = 3;
const OBJ_TAG: u8 = 4;
const OBJ_OFS_DELTA: u8 = 6;
const OBJ_REF_DELTA: u8 = 7;

/// Sequential streaming read buffer size (64 KiB).
const STREAM_BUF_SIZE: usize = 64 * 1024;
/// Cap on initial payload `Vec` reservation to prevent OOM on corrupt declared sizes.
const MAX_INITIAL_RESERVE: usize = 1024 * 1024;
/// Default maximum delta chain depth when none is explicitly configured.
const DEFAULT_MAX_DELTA_DEPTH: usize = 512;

/// Bounded LRU cache limits used during pack indexing / unpacking.
const RESOLVE_CACHE_MAX_BYTES: usize = 32 * 1024 * 1024;
const RESOLVE_CACHE_MAX_ENTRIES: usize = 512;
const RESOLVE_CACHE_MAX_ENTRY_BYTES: usize = 4 * 1024 * 1024;

/// Top-level pseudorefs checked for reachability roots in `repack`, `prune`, and `fsck`.
const PSEUDOREFS: &[&str] = &[
    "HEAD",
    "ORIG_HEAD",
    "MERGE_HEAD",
    "FETCH_HEAD",
    "CHERRY_PICK_HEAD",
    "REVERT_HEAD",
    "BISECT_HEAD",
    "AUTO_MERGE",
];

// ============================================================================
// Public option & report types
// ============================================================================

/// Options for `index-pack`.
#[derive(Clone, Debug, Default)]
pub struct IndexPackOptions {
    /// Verify the pack instead of installing it (`--verify`).
    pub verify_only: bool,
    /// Write the pack into `objects/pack` (`--stdin` without a target dir).
    pub install: bool,
    /// Keep the pack file where it is instead of moving it.
    pub keep_pack: bool,
}

/// Options for `unpack-objects`.
#[derive(Clone, Debug, Default)]
pub struct UnpackObjectsOptions {
    /// Write loose objects instead of a pack (`-r` inverts).
    pub dry_run: bool,
    /// Maximum accepted delta chain depth.
    pub max_depth: Option<usize>,
}

/// Options for `repack`.
#[derive(Clone, Debug)]
pub struct RepackOptions {
    /// Repack every reachable object (`-a`).
    pub all: bool,
    /// Delete redundant packs afterwards (`-d`).
    pub delete_redundant: bool,
    /// Pass through to the pack writer.
    pub writer: PackWriterOptions,
    /// Also repack unreachable objects (`-A`/`--unpack-unreachable` handling).
    pub keep_unreachable: bool,
}

impl Default for RepackOptions {
    fn default() -> Self {
        RepackOptions {
            all: false,
            delete_redundant: false,
            writer: PackWriterOptions::default(),
            keep_unreachable: false,
        }
    }
}

/// Options for `gc`.
#[derive(Clone, Debug, Default)]
pub struct GcOptions {
    /// Aggressive repacking (`--aggressive`).
    pub aggressive: bool,
    /// Prune unreachable objects older than this many seconds (`--prune=<n>`).
    pub prune_expire: Option<u64>,
    /// Do not prune at all.
    pub no_prune: bool,
}

/// Options for `prune`.
#[derive(Clone, Debug, Default)]
pub struct PruneOptions {
    /// Only report what would be removed (`-n`).
    pub dry_run: bool,
    /// Remove objects older than this many seconds.
    pub expire: Option<u64>,
    /// Extra object ids to treat as roots.
    pub extra_roots: Vec<ObjectId>,
}

/// Options for `fsck`.
#[derive(Clone, Debug, Default)]
pub struct FsckOptions {
    /// Check every object, not just reachable ones (`--full`).
    pub full: bool,
    /// Enable strict mode (`--strict`).
    pub strict: bool,
    /// Report unreachable objects (`--unreachable`).
    pub unreachable: bool,
    /// Suppress progress output.
    pub quiet: bool,
}

/// Result of an `fsck` run.
#[derive(Clone, Debug, Default)]
pub struct FsckReport {
    /// Human-readable problems; empty means the database is clean.
    pub problems: Vec<String>,
    /// Number of objects checked.
    pub checked: u64,
}

impl FsckReport {
    /// True when no problems were found.
    pub fn is_clean(&self) -> bool {
        self.problems.is_empty()
    }
}

// ============================================================================
// Streaming sequential pack reader (bounded buffer, exact offset / SHA-1 / CRC32)
// ============================================================================

/// Decoded pack entry kind during sequential streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RawEntryKind {
    Base(ObjectKind),
    OfsDelta { base_offset: u64 },
    RefDelta { base_id: ObjectId },
}

/// Metadata captured while sequentially scanning a `.pack` entry.
#[derive(Clone, Copy, Debug)]
struct ScannedEntry {
    offset: u64,
    data_offset: u64,
    inflated_size: u64,
    crc32: u32,
    kind: RawEntryKind,
}

/// Bounded streaming reader over a `.pack` file that computes the pack-wide SHA-1 over the
/// body (excluding the trailing 20-byte checksum) and supports per-entry IEEE CRC32 tracking.
struct PackStreamReader {
    file: File,
    path: PathBuf,
    file_len: u64,
    data_end: u64,
    buf: Vec<u8>,
    buf_pos: usize,
    buf_len: usize,
    /// Logical stream offset (byte offset of `buf[buf_pos]` in the file).
    offset: u64,
    /// File offset up to which raw bytes have been read into `buf`.
    file_pos: u64,
    pack_sha1: Sha1,
    active_crc: Option<Crc32>,
}

impl PackStreamReader {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < PACK_HEADER_SIZE + PACK_TRAILER_SIZE {
            return Err(Error::Corrupt(format!(
                "packfile {} is too short ({} bytes)",
                path.display(),
                file_len
            )));
        }
        Ok(PackStreamReader {
            file,
            path: path.to_path_buf(),
            file_len,
            data_end: file_len - PACK_TRAILER_SIZE,
            buf: vec![0u8; STREAM_BUF_SIZE],
            buf_pos: 0,
            buf_len: 0,
            offset: 0,
            file_pos: 0,
            pack_sha1: Sha1::new(),
            active_crc: None,
        })
    }

    fn position(&self) -> u64 {
        self.offset
    }

    fn data_end(&self) -> u64 {
        self.data_end
    }

    fn begin_entry_crc(&mut self) {
        self.active_crc = Some(Crc32::new());
    }

    fn finish_entry_crc(&mut self) -> u32 {
        self.active_crc
            .take()
            .map(|c| c.finish())
            .unwrap_or(0)
    }

    /// Ensures at least 1 byte from the body region (`< data_end`) is available in `buf`.
    fn fill_body(&mut self) -> Result<usize> {
        if self.buf_pos < self.buf_len {
            return Ok(self.buf_len - self.buf_pos);
        }
        if self.file_pos >= self.data_end {
            return Ok(0);
        }
        let max_read = ((self.data_end - self.file_pos) as usize).min(self.buf.len());
        let n = self.file.read(&mut self.buf[..max_read])?;
        self.buf_pos = 0;
        self.buf_len = n;
        self.file_pos += n as u64;
        Ok(n)
    }

    /// Marks `n` bytes from the front of the current buffer as consumed, updating offset,
    /// pack-wide SHA-1, and active entry CRC32.
    fn consume(&mut self, n: usize) {
        debug_assert!(self.buf_pos + n <= self.buf_len);
        let slice = &self.buf[self.buf_pos..self.buf_pos + n];
        self.pack_sha1.update(slice);
        if let Some(crc) = &mut self.active_crc {
            crc.update(slice);
        }
        self.buf_pos += n;
        self.offset += n as u64;
    }

    fn read_byte(&mut self) -> Result<u8> {
        if self.fill_body()? == 0 {
            return Err(Error::Corrupt(format!(
                "unexpected EOF in packfile {} at offset {}",
                self.path.display(),
                self.offset
            )));
        }
        let b = self.buf[self.buf_pos];
        self.consume(1);
        Ok(b)
    }

    fn read_exact_body(&mut self, out: &mut [u8]) -> Result<()> {
        let mut written = 0usize;
        while written < out.len() {
            let avail = self.fill_body()?;
            if avail == 0 {
                return Err(Error::Corrupt(format!(
                    "unexpected EOF reading {} bytes in packfile {} at offset {}",
                    out.len(),
                    self.path.display(),
                    self.offset
                )));
            }
            let take = avail.min(out.len() - written);
            out[written..written + take]
                .copy_from_slice(&self.buf[self.buf_pos..self.buf_pos + take]);
            self.consume(take);
            written += take;
        }
        Ok(())
    }

    /// Reads and validates the 12-byte pack header, returning the declared object count.
    fn read_pack_header(&mut self) -> Result<u32> {
        let mut hdr = [0u8; 12];
        self.read_exact_body(&mut hdr)?;
        if hdr[0..4] != PACK_MAGIC {
            return Err(Error::Corrupt(format!(
                "packfile {} has invalid magic",
                self.path.display()
            )));
        }
        let version = u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        if version != PACK_VERSION {
            return Err(Error::Unsupported(format!(
                "packfile {} has unsupported version {}",
                self.path.display(),
                version
            )));
        }
        Ok(u32::from_be_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]))
    }

    /// Reads one pack entry header (type, inflated size, and OFS/REF descriptor).
    fn read_entry_header(&mut self) -> Result<(RawEntryKind, u64)> {
        let entry_offset = self.offset;
        let first = self.read_byte()?;
        let obj_type = (first >> 4) & 0x07;
        let mut size: u64 = (first & 0x0f) as u64;
        let mut shift: u32 = 4;
        let mut cont = first & 0x80 != 0;

        while cont {
            let b = self.read_byte()?;
            let low = (b & 0x7f) as u64;
            if shift >= 64 || (shift == 63 && low > 1) {
                return Err(Error::Corrupt(format!(
                    "pack entry size varint overflow at offset {}",
                    entry_offset
                )));
            }
            size |= low << shift;
            shift += 7;
            cont = b & 0x80 != 0;
        }

        let kind = match obj_type {
            OBJ_COMMIT => RawEntryKind::Base(ObjectKind::Commit),
            OBJ_TREE => RawEntryKind::Base(ObjectKind::Tree),
            OBJ_BLOB => RawEntryKind::Base(ObjectKind::Blob),
            OBJ_TAG => RawEntryKind::Base(ObjectKind::Tag),
            OBJ_OFS_DELTA => {
                let mut c = self.read_byte()?;
                let mut neg_off: u64 = (c & 0x7f) as u64;
                while c & 0x80 != 0 {
                    neg_off = neg_off
                        .checked_add(1)
                        .and_then(|v| v.checked_shl(7))
                        .ok_or_else(|| {
                            Error::Corrupt(format!(
                                "OFS_DELTA negative offset overflow at pack offset {}",
                                entry_offset
                            ))
                        })?;
                    c = self.read_byte()?;
                    neg_off |= (c & 0x7f) as u64;
                }
                if neg_off == 0 || neg_off > entry_offset - PACK_HEADER_SIZE {
                    return Err(Error::Corrupt(format!(
                        "invalid OFS_DELTA negative offset {} at pack offset {}",
                        neg_off, entry_offset
                    )));
                }
                RawEntryKind::OfsDelta {
                    base_offset: entry_offset - neg_off,
                }
            }
            OBJ_REF_DELTA => {
                let mut oid_bytes = [0u8; 20];
                self.read_exact_body(&mut oid_bytes)?;
                RawEntryKind::RefDelta {
                    base_id: ObjectId::from_bytes(oid_bytes),
                }
            }
            other => {
                return Err(Error::Corrupt(format!(
                    "invalid pack entry type {} at offset {}",
                    other, entry_offset
                )));
            }
        };

        Ok((kind, size))
    }

    /// Inflates a zlib entry stream from the current position, invoking `on_chunk` for each
    /// inflated slice so callers can either hash-only (O(1) memory) or collect into a `Vec<u8>`.
    ///
    /// Guarantees exact consumption of the zlib stream (never over-consuming into the next entry)
    /// and verifies `total_inflated == expected_size`.
    fn inflate_entry_streaming<F>(&mut self, expected_size: u64, mut on_chunk: F) -> Result<()>
    where
        F: FnMut(&[u8]) -> Result<()>,
    {
        let start_offset = self.offset;
        let mut inflate = InflateStream::new();
        let mut scratch = Vec::with_capacity(16 * 1024);
        let mut total_out: u64 = 0;

        loop {
            let avail = self.fill_body()?;
            if avail == 0 {
                return Err(Error::Corrupt(format!(
                    "truncated zlib stream at pack offset {} in {}",
                    start_offset,
                    self.path.display()
                )));
            }

            scratch.clear();
            let consumed = {
                let slice = &self.buf[self.buf_pos..self.buf_len];
                inflate.update_into(slice, &mut scratch).map_err(|e| {
                    Error::Corrupt(format!(
                        "corrupt zlib stream at pack offset {} in {}: {}",
                        start_offset,
                        self.path.display(),
                        e
                    ))
                })?
            };
            self.consume(consumed);

            if !scratch.is_empty() {
                total_out = total_out.checked_add(scratch.len() as u64).ok_or_else(|| {
                    Error::Corrupt(format!(
                        "inflated size overflow at pack offset {}",
                        start_offset
                    ))
                })?;
                if total_out > expected_size {
                    return Err(Error::Corrupt(format!(
                        "pack entry at offset {} inflated past declared size {}",
                        start_offset, expected_size
                    )));
                }
                on_chunk(&scratch)?;
            }

            if inflate.is_finished() {
                break;
            }
            if consumed == 0 {
                return Err(Error::Corrupt(format!(
                    "stalled zlib stream at pack offset {} in {}",
                    start_offset,
                    self.path.display()
                )));
            }
        }

        if total_out != expected_size {
            return Err(Error::Corrupt(format!(
                "pack entry at offset {} inflated to {} bytes, expected {}",
                start_offset, total_out, expected_size
            )));
        }

        Ok(())
    }

    /// Inflates an entry directly into a `Vec<u8>`.
    fn inflate_entry_vec(&mut self, expected_size: u64) -> Result<Vec<u8>> {
        let cap = usize::try_from(expected_size)
            .map_err(|_| {
                Error::Corrupt(format!(
                    "pack entry size {} exceeds platform usize",
                    expected_size
                ))
            })?
            .min(MAX_INITIAL_RESERVE);
        let mut out = Vec::with_capacity(cap);
        self.inflate_entry_streaming(expected_size, |chunk| {
            out.extend_from_slice(chunk);
            Ok(())
        })?;
        Ok(out)
    }

    /// Verifies that the stream reached exact `data_end` (no trailing garbage before the trailer)
    /// and that the trailing 20-byte SHA-1 matches the computed SHA-1 over the pack body.
    fn verify_trailer(self) -> Result<[u8; 20]> {
        if self.offset != self.data_end {
            return Err(Error::Corrupt(format!(
                "packfile {} has {} unexpected trailing bytes before trailer",
                self.path.display(),
                self.data_end.saturating_sub(self.offset)
            )));
        }
        let mut trailer = [0u8; 20];
        self.file.read_exact_at(&mut trailer, self.data_end)?;
        let computed = self.pack_sha1.finish();
        if computed != trailer {
            return Err(Error::Corrupt(format!(
                "packfile {} SHA-1 trailer mismatch: expected {}, computed {}",
                self.path.display(),
                ObjectId::from_bytes(trailer),
                ObjectId::from_bytes(computed)
            )));
        }
        Ok(trailer)
    }
}

/// Inflates a pack entry payload starting at `data_offset` via positioned `pread` calls on `file`.
fn pread_inflate_entry(
    file: &File,
    data_end: u64,
    data_offset: u64,
    expected_size: u64,
) -> Result<Vec<u8>> {
    let cap = usize::try_from(expected_size)
        .map_err(|_| Error::Corrupt(format!("pack entry size {} exceeds usize", expected_size)))?
        .min(MAX_INITIAL_RESERVE);
    let mut out = Vec::with_capacity(cap);
    let mut inflate = InflateStream::new();
    let mut chunk = [0u8; 16 * 1024];
    let mut cur = data_offset;

    loop {
        if cur >= data_end {
            return Err(Error::Corrupt(format!(
                "truncated zlib stream at pack offset {}",
                data_offset
            )));
        }
        let avail = ((data_end - cur) as usize).min(chunk.len());
        file.read_exact_at(&mut chunk[..avail], cur)?;
        let consumed = inflate
            .update_into(&chunk[..avail], &mut out)
            .map_err(|e| {
                Error::Corrupt(format!(
                    "corrupt zlib stream at pack offset {}: {}",
                    data_offset, e
                ))
            })?;
        cur += consumed as u64;
        if out.len() as u64 > expected_size {
            return Err(Error::Corrupt(format!(
                "pack entry at offset {} inflated past declared size {}",
                data_offset, expected_size
            )));
        }
        if inflate.is_finished() {
            break;
        }
        if consumed == 0 {
            return Err(Error::Corrupt(format!(
                "stalled zlib stream at pack offset {}",
                data_offset
            )));
        }
    }

    if out.len() as u64 != expected_size {
        return Err(Error::Corrupt(format!(
            "pack entry at offset {} inflated to {} bytes, expected {}",
            data_offset,
            out.len(),
            expected_size
        )));
    }
    Ok(out)
}

// ============================================================================
// Bounded LRU payload cache for pack resolution (`index_pack` / `unpack_objects`)
// ============================================================================

struct BoundedPayloadCache {
    max_bytes: usize,
    max_entries: usize,
    max_entry_bytes: usize,
    total_bytes: usize,
    next_gen: u64,
    map: HashMap<u64, (ObjectKind, Arc<[u8]>, u64)>,
    lru: VecDeque<(u64, u64)>,
}

impl BoundedPayloadCache {
    fn new() -> Self {
        BoundedPayloadCache {
            max_bytes: RESOLVE_CACHE_MAX_BYTES,
            max_entries: RESOLVE_CACHE_MAX_ENTRIES,
            max_entry_bytes: RESOLVE_CACHE_MAX_ENTRY_BYTES,
            total_bytes: 0,
            next_gen: 0,
            map: HashMap::new(),
            lru: VecDeque::new(),
        }
    }

    fn get(&mut self, offset: u64) -> Option<(ObjectKind, Arc<[u8]>)> {
        let entry = self.map.get_mut(&offset)?;
        self.next_gen = self.next_gen.wrapping_add(1);
        entry.2 = self.next_gen;
        let out = (entry.0, Arc::clone(&entry.1));
        self.lru.push_back((offset, entry.2));
        if self.lru.len() > self.max_entries * 4 + 64 {
            let map = &self.map;
            self.lru
                .retain(|(k, g)| map.get(k).is_some_and(|e| e.2 == *g));
        }
        Some(out)
    }

    fn insert(&mut self, offset: u64, kind: ObjectKind, data: Arc<[u8]>) {
        let size = data.len();
        if size > self.max_entry_bytes || size > self.max_bytes {
            return;
        }
        if let Some((_, old, _)) = self.map.remove(&offset) {
            self.total_bytes = self.total_bytes.saturating_sub(old.len());
        }
        while self.total_bytes + size > self.max_bytes || self.map.len() >= self.max_entries {
            let mut evicted = false;
            while let Some((k, g)) = self.lru.pop_front() {
                if self.map.get(&k).is_some_and(|e| e.2 == g) {
                    if let Some((_, removed, _)) = self.map.remove(&k) {
                        self.total_bytes = self.total_bytes.saturating_sub(removed.len());
                        evicted = true;
                        break;
                    }
                }
            }
            if !evicted {
                break;
            }
        }
        if self.total_bytes + size > self.max_bytes || self.map.len() >= self.max_entries {
            return;
        }
        self.next_gen = self.next_gen.wrapping_add(1);
        let gen = self.next_gen;
        self.total_bytes += size;
        self.map.insert(offset, (kind, data, gen));
        self.lru.push_back((offset, gen));
    }
}

// ============================================================================
// Core streaming pack indexer / resolver shared by index_pack, unpack_objects, fsck
// ============================================================================

/// Result of resolving every entry in a `.pack` file.
struct ResolvedPack {
    entries: Vec<PackIndexEntry>,
    pack_checksum: [u8; 20],
}

/// Streams `pack_path`, validates header + zlib streams + trailer SHA-1, resolves all base,
/// `OFS_DELTA`, and `REF_DELTA` entries (including out-of-order / forward `REF_DELTA` chains),
/// and optionally invokes `on_object(id, kind, payload)` for every resolved object.
///
/// If `external_odb` is `Some`, unresolved `REF_DELTA` bases are looked up in `external_odb`
/// (thin-pack support for `unpack_objects`).
fn stream_and_resolve_pack<F>(
    pack_path: &Path,
    external_odb: Option<&Odb>,
    max_depth: usize,
    mut on_object: F,
) -> Result<ResolvedPack>
where
    F: FnMut(ObjectId, ObjectKind, &[u8]) -> Result<()>,
{
    let mut stream = PackStreamReader::open(pack_path)?;
    let object_count = stream.read_pack_header()? as usize;
    let data_end = stream.data_end();

    // Open a separate read-only file handle for positioned re-reads of delta payloads/bases
    // when resolving pending delta trees.
    let pread_file = File::open(pack_path)?;

    let mut scanned: Vec<ScannedEntry> = Vec::with_capacity(object_count);
    let mut offset_to_idx: HashMap<u64, usize> = HashMap::with_capacity(object_count);
    // Maps resolved entry index -> (ObjectId, ObjectKind, delta_depth).
    let mut resolved_meta: Vec<Option<(ObjectId, ObjectKind, usize)>> = vec![None; object_count];
    // Maps resolved ObjectId -> entry index (for resolving REF_DELTA).
    let mut oid_to_idx: HashMap<ObjectId, usize> = HashMap::with_capacity(object_count);
    // Pending delta children keyed by base offset (OFS_DELTA) or base OID (REF_DELTA).
    let mut pending_ofs: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut pending_ref: HashMap<ObjectId, Vec<usize>> = HashMap::new();
    // Bounded LRU cache of reconstructed payloads keyed by pack offset.
    let mut cache = BoundedPayloadCache::new();

    // Pass 1: Sequential single-pass stream over the entire `.pack` body.
    // - Base entries are inflated & hashed immediately (and cached if small).
    // - Delta entries have their zlib stream validated & CRC32 recorded immediately; if their
    //   base is already resolved and cached, or queued for Pass 2, they are registered in the
    //   pending delta graph.
    let mut ready_roots: Vec<usize> = Vec::new();

    for idx in 0..object_count {
        let entry_offset = stream.position();
        stream.begin_entry_crc();
        let (kind, inflated_size) = stream.read_entry_header()?;
        let data_offset = stream.position();

        match kind {
            RawEntryKind::Base(obj_kind) => {
                // Stream-inflate and compute canonical SHA-1. For small/medium objects we keep
                // the payload to pass to `on_object` and seed the LRU cache; for huge blobs we
                // still pass full payload to `on_object` (needed by unpack_objects/fsck),
                // while bounded LRU skips caching oversized entries.
                let payload = stream.inflate_entry_vec(inflated_size)?;
                let crc32 = stream.finish_entry_crc();
                let id = rgit_object::hash_object(obj_kind, &payload);

                scanned.push(ScannedEntry {
                    offset: entry_offset,
                    data_offset,
                    inflated_size,
                    crc32,
                    kind,
                });
                offset_to_idx.insert(entry_offset, idx);
                if oid_to_idx.insert(id, idx).is_some() {
                    return Err(Error::Corrupt(format!(
                        "duplicate object {} in packfile {}",
                        id,
                        pack_path.display()
                    )));
                }
                resolved_meta[idx] = Some((id, obj_kind, 0));
                on_object(id, obj_kind, &payload)?;

                if payload.len() <= RESOLVE_CACHE_MAX_ENTRY_BYTES {
                    cache.insert(entry_offset, obj_kind, Arc::from(payload.as_slice()));
                }
                ready_roots.push(idx);
            }
            RawEntryKind::OfsDelta { base_offset } => {
                // Validate the compressed delta stream and compute its exact CRC32 without
                // holding every delta payload in heap simultaneously.
                stream.inflate_entry_streaming(inflated_size, |_| Ok(()))?;
                let crc32 = stream.finish_entry_crc();
                scanned.push(ScannedEntry {
                    offset: entry_offset,
                    data_offset,
                    inflated_size,
                    crc32,
                    kind,
                });
                offset_to_idx.insert(entry_offset, idx);
                pending_ofs.entry(base_offset).or_default().push(idx);
            }
            RawEntryKind::RefDelta { base_id } => {
                stream.inflate_entry_streaming(inflated_size, |_| Ok(()))?;
                let crc32 = stream.finish_entry_crc();
                scanned.push(ScannedEntry {
                    offset: entry_offset,
                    data_offset,
                    inflated_size,
                    crc32,
                    kind,
                });
                offset_to_idx.insert(entry_offset, idx);
                pending_ref.entry(base_id).or_default().push(idx);
            }
        }
    }

    // Verify exact EOF before trailer and pack-wide SHA-1.
    let pack_checksum = stream.verify_trailer()?;

    // Validate that every OFS_DELTA points to an actual entry offset inside this pack.
    for (&base_off, children) in &pending_ofs {
        if !offset_to_idx.contains_key(&base_off) {
            return Err(Error::Corrupt(format!(
                "OFS_DELTA at offset {} references non-existent base offset {}",
                scanned[children[0]].offset, base_off
            )));
        }
    }

    // Pass 2: Iterative DFS delta-tree resolution starting from all resolved base roots
    // (and any external thin-pack bases when `external_odb` is provided).
    //
    // Using an explicit stack carrying `(parent_entry_idx_or_none, parent_kind, parent_payload,
    // parent_depth, child_indices)` guarantees:
    // - Both backward AND forward/out-of-order `REF_DELTA` entries resolve cleanly.
    // - At most one chain of active ancestor payloads is live; we drop each payload once its
    //   immediate children are queued, or re-materialize from cache/pread on demand so memory
    //   stays bounded even for deep chains.
    struct WorkItem {
        base_kind: ObjectKind,
        base_payload: Arc<[u8]>,
        base_depth: usize,
        child_idx: usize,
    }

    // Helper: push all pending delta children of a newly resolved entry `entry_idx`.
    let push_children = |entry_idx: usize,
                         id: ObjectId,
                         kind: ObjectKind,
                         payload: Arc<[u8]>,
                         depth: usize,
                         pending_ofs: &mut HashMap<u64, Vec<usize>>,
                         pending_ref: &mut HashMap<ObjectId, Vec<usize>>,
                         stack: &mut Vec<WorkItem>| {
        let entry_offset = scanned[entry_idx].offset;
        if let Some(children) = pending_ofs.remove(&entry_offset) {
            for child_idx in children.into_iter().rev() {
                stack.push(WorkItem {
                    base_kind: kind,
                    base_payload: Arc::clone(&payload),
                    base_depth: depth,
                    child_idx,
                });
            }
        }
        if let Some(children) = pending_ref.remove(&id) {
            for child_idx in children.into_iter().rev() {
                stack.push(WorkItem {
                    base_kind: kind,
                    base_payload: Arc::clone(&payload),
                    base_depth: depth,
                    child_idx,
                });
            }
        }
    };

    let mut stack: Vec<WorkItem> = Vec::new();

    // Seed stack with base objects that actually have pending delta children (avoiding
    // unnecessary re-inflation of base objects that have no deltas depending on them!).
    for root_idx in ready_roots {
        let (root_id, root_kind, root_depth) = resolved_meta[root_idx].unwrap();
        let root_off = scanned[root_idx].offset;
        let has_children =
            pending_ofs.contains_key(&root_off) || pending_ref.contains_key(&root_id);
        if !has_children {
            continue;
        }
        let payload = if let Some((_, cached)) = cache.get(root_off) {
            cached
        } else {
            let entry = scanned[root_idx];
            let raw = pread_inflate_entry(
                &pread_file,
                data_end,
                entry.data_offset,
                entry.inflated_size,
            )?;
            let arc: Arc<[u8]> = Arc::from(raw);
            cache.insert(root_off, root_kind, Arc::clone(&arc));
            arc
        };
        push_children(
            root_idx,
            root_id,
            root_kind,
            payload,
            root_depth,
            &mut pending_ofs,
            &mut pending_ref,
            &mut stack,
        );
    }

    // Drain stack iteratively.
    let drain_stack = |stack: &mut Vec<WorkItem>,
                           pending_ofs: &mut HashMap<u64, Vec<usize>>,
                           pending_ref: &mut HashMap<ObjectId, Vec<usize>>,
                           resolved_meta: &mut [Option<(ObjectId, ObjectKind, usize)>],
                           oid_to_idx: &mut HashMap<ObjectId, usize>,
                           cache: &mut BoundedPayloadCache,
                           on_object: &mut F|
     -> Result<()> {
        while let Some(item) = stack.pop() {
            let child_depth = item.base_depth + 1;
            if child_depth > max_depth {
                return Err(Error::DeltaChain(format!(
                    "delta chain depth {} exceeds maximum {} at offset {}",
                    child_depth, max_depth, scanned[item.child_idx].offset
                )));
            }
            if resolved_meta[item.child_idx].is_some() {
                return Err(Error::DeltaChain(format!(
                    "duplicate/cyclic delta resolution at offset {}",
                    scanned[item.child_idx].offset
                )));
            }

            let entry = scanned[item.child_idx];
            let delta_bytes = pread_inflate_entry(
                &pread_file,
                data_end,
                entry.data_offset,
                entry.inflated_size,
            )?;
            let reconstructed = apply_delta(&item.base_payload, &delta_bytes)?;
            drop(delta_bytes);
            // Drop reference to parent payload immediately before pushing children.
            let base_kind = item.base_kind;
            drop(item.base_payload);

            let child_id = rgit_object::hash_object(base_kind, &reconstructed);
            if oid_to_idx.insert(child_id, item.child_idx).is_some() {
                return Err(Error::Corrupt(format!(
                    "duplicate object {} in packfile {}",
                    child_id,
                    pack_path.display()
                )));
            }
            resolved_meta[item.child_idx] = Some((child_id, base_kind, child_depth));
            on_object(child_id, base_kind, &reconstructed)?;

            let has_children = pending_ofs.contains_key(&entry.offset)
                || pending_ref.contains_key(&child_id);
            if has_children {
                let arc: Arc<[u8]> = Arc::from(reconstructed);
                cache.insert(entry.offset, base_kind, Arc::clone(&arc));
                push_children(
                    item.child_idx,
                    child_id,
                    base_kind,
                    arc,
                    child_depth,
                    pending_ofs,
                    pending_ref,
                    stack,
                );
            }
        }
        Ok(())
    };

    drain_stack(
        &mut stack,
        &mut pending_ofs,
        &mut pending_ref,
        &mut resolved_meta,
        &mut oid_to_idx,
        &mut cache,
        &mut on_object,
    )?;

    // If thin-pack external ODB resolution is enabled and REF_DELTA bases remain unresolved,
    // fetch them from `external_odb` and continue draining delta subtrees.
    if let Some(odb) = external_odb {
        while !pending_ref.is_empty() {
            let ext_ids: Vec<ObjectId> = pending_ref.keys().copied().collect();
            let mut progressed = false;
            for base_id in ext_ids {
                // A previous iteration's subtree may already have resolved this base_id.
                if !pending_ref.contains_key(&base_id) {
                    continue;
                }
                if let Some(obj) = odb.read(&base_id)? {
                    let obj_kind = obj.kind();
                    let children = pending_ref.remove(&base_id).unwrap_or_default();
                    let arc: Arc<[u8]> = Arc::from(obj.into_data());
                    for child_idx in children.into_iter().rev() {
                        stack.push(WorkItem {
                            base_kind: obj_kind,
                            base_payload: Arc::clone(&arc),
                            base_depth: 0,
                            child_idx,
                        });
                    }
                    progressed = true;
                    drain_stack(
                        &mut stack,
                        &mut pending_ofs,
                        &mut pending_ref,
                        &mut resolved_meta,
                        &mut oid_to_idx,
                        &mut cache,
                        &mut on_object,
                    )?;
                }
            }
            if !progressed {
                break;
            }
        }
    }

    // Any remaining unresolved entries indicate either missing REF_DELTA bases or a delta cycle.
    if !pending_ofs.is_empty() || !pending_ref.is_empty() {
        let unresolved_count = resolved_meta.iter().filter(|m| m.is_none()).count();
        if let Some((&missing_base, _)) = pending_ref.iter().next() {
            // Check whether missing_base is actually an unresolved cycle inside this pack
            // (all remaining entries depend on each other) vs a missing external base.
            if !pending_ofs.is_empty() || unresolved_count > 0 {
                return Err(Error::DeltaChain(format!(
                    "unable to resolve {} delta object(s) in {} (unresolved base {})",
                    unresolved_count,
                    pack_path.display(),
                    missing_base
                )));
            }
        }
        return Err(Error::DeltaChain(format!(
            "delta cycle or unresolved base in {} ({} unresolved entries)",
            pack_path.display(),
            unresolved_count
        )));
    }

    let mut index_entries = Vec::with_capacity(object_count);
    for (idx, meta) in resolved_meta.into_iter().enumerate() {
        let (id, _, _) = meta.ok_or_else(|| {
            Error::DeltaChain(format!(
                "unresolved pack entry at offset {}",
                scanned[idx].offset
            ))
        })?;
        index_entries.push(PackIndexEntry {
            id,
            offset: scanned[idx].offset,
            crc32: scanned[idx].crc32,
        });
    }
    index_entries.sort_unstable_by_key(|e| e.id);

    Ok(ResolvedPack {
        entries: index_entries,
        pack_checksum,
    })
}

// ============================================================================
// 1. index_pack
// ============================================================================

/// Validates a `.pack` file (optionally installing it and writing its `.idx`).
pub fn index_pack(pack_path: &Path, options: &IndexPackOptions) -> Result<PathBuf> {
    let resolved = stream_and_resolve_pack(
        pack_path,
        None,
        DEFAULT_MAX_DELTA_DEPTH,
        |_id, _kind, _payload| Ok(()),
    )?;

    if options.verify_only {
        let idx_path = pack_path.with_extension("idx");
        verify_idx_matches_pack(&idx_path, &resolved)?;
        return Ok(idx_path);
    }

    if options.install && !options.keep_pack {
        let target_dir = resolve_pack_install_dir(pack_path);
        fs::create_dir_all(&target_dir)?;
        let stem = compute_pack_stem(&resolved.entries);
        let final_pack = target_dir.join(format!("{}.pack", stem));
        let final_idx = target_dir.join(format!("{}.idx", stem));

        if pack_path != final_pack {
            // Rename if on the same filesystem; fall back to copy + remove across filesystems.
            if fs::rename(pack_path, &final_pack).is_err() {
                fs::copy(pack_path, &final_pack)?;
                let _ = fs::remove_file(pack_path);
            }
        }
        write_idx_v2(&final_idx, &resolved.entries, resolved.pack_checksum)?;
        return Ok(final_idx);
    }

    let idx_path = pack_path.with_extension("idx");
    write_idx_v2(&idx_path, &resolved.entries, resolved.pack_checksum)?;
    Ok(idx_path)
}

/// Determines the destination `objects/pack` directory for `index_pack` installation.
fn resolve_pack_install_dir(pack_path: &Path) -> PathBuf {
    let parent = pack_path.parent().unwrap_or_else(|| Path::new("."));
    if parent.file_name().and_then(|s| s.to_str()) == Some("pack") {
        parent.to_path_buf()
    } else if parent.file_name().and_then(|s| s.to_str()) == Some("objects") {
        parent.join("pack")
    } else if parent.join("objects").is_dir() {
        parent.join("objects").join("pack")
    } else {
        parent.to_path_buf()
    }
}

/// Verifies that an existing `.idx` v2 file matches the resolved pack entries, pack checksum,
/// `.idx` checksum, OIDs, offsets, and per-entry CRC32s.
fn verify_idx_matches_pack(idx_path: &Path, resolved: &ResolvedPack) -> Result<()> {
    let idx = PackIndex::open(idx_path)?;
    idx.verify_checksum()?;

    if idx.pack_checksum() != resolved.pack_checksum {
        return Err(Error::Corrupt(format!(
            "pack index {} pack checksum mismatch: idx records {}, pack has {}",
            idx_path.display(),
            ObjectId::from_bytes(idx.pack_checksum()),
            ObjectId::from_bytes(resolved.pack_checksum)
        )));
    }
    if idx.object_count() as usize != resolved.entries.len() {
        return Err(Error::Corrupt(format!(
            "pack index {} object count ({}) disagrees with pack ({})",
            idx_path.display(),
            idx.object_count(),
            resolved.entries.len()
        )));
    }

    for (pos, expected) in resolved.entries.iter().enumerate() {
        let pos_u32 = pos as u32;
        let actual_id = idx.id_at(pos_u32)?;
        if actual_id != expected.id {
            return Err(Error::Corrupt(format!(
                "pack index {} OID mismatch at position {}: idx has {}, pack has {}",
                idx_path.display(),
                pos,
                actual_id,
                expected.id
            )));
        }
        let actual_off = idx.offset_at(pos_u32)?;
        if actual_off != expected.offset {
            return Err(Error::Corrupt(format!(
                "pack index {} offset mismatch for {}: idx has {}, pack has {}",
                idx_path.display(),
                expected.id,
                actual_off,
                expected.offset
            )));
        }
        let actual_crc = idx.crc32_at(pos_u32)?;
        if actual_crc != expected.crc32 {
            return Err(Error::Corrupt(format!(
                "pack index {} CRC32 mismatch for {}: idx has {:08x}, pack has {:08x}",
                idx_path.display(),
                expected.id,
                actual_crc,
                expected.crc32
            )));
        }
    }

    Ok(())
}

// ============================================================================
// 2. unpack_objects
// ============================================================================

/// Reads a pack stream and writes its objects out (loose by default).
pub fn unpack_objects(odb: &Odb, pack_path: &Path, options: &UnpackObjectsOptions) -> Result<u32> {
    let max_depth = options.max_depth.unwrap_or(DEFAULT_MAX_DELTA_DEPTH);
    let mut count: u32 = 0;

    let _resolved = stream_and_resolve_pack(
        pack_path,
        Some(odb),
        max_depth,
        |_id, kind, payload| {
            if !options.dry_run {
                odb.loose().write(kind, payload)?;
            }
            count = count.checked_add(1).ok_or_else(|| {
                Error::Unsupported("unpacked object count exceeds u32::MAX".into())
            })?;
            Ok(())
        },
    )?;

    Ok(count)
}

// ============================================================================
// Reachability helpers shared by repack, prune, fsck
// ============================================================================

/// Collects root OIDs from all refs (`refs.list("")`), `HEAD`, and standard pseudorefs.
/// Optionally also includes reflog old/new OIDs and caller-supplied extra roots.
fn collect_reachability_roots(
    repo: &RepoPaths,
    refs: &RefStore,
    include_reflogs: bool,
    extra_roots: &[ObjectId],
) -> Result<Vec<ObjectId>> {
    let mut roots: HashSet<ObjectId> = HashSet::new();

    // 1. All refs from RefStore.
    let all_refs = refs.list("")?;
    for entry in &all_refs {
        match entry.value() {
            RefValue::Direct(oid) => {
                if !oid.is_null() {
                    roots.insert(*oid);
                }
            }
            RefValue::Symbolic(_) => {
                if let Some(oid) = refs.resolve(entry.name().as_str())? {
                    if !oid.is_null() {
                        roots.insert(oid);
                    }
                }
            }
        }
    }

    // 2. HEAD and top-level pseudorefs.
    for &pseudo in PSEUDOREFS {
        if let Ok(Some(oid)) = refs.resolve(pseudo) {
            if !oid.is_null() {
                roots.insert(oid);
            }
        }
        // FETCH_HEAD / MERGE_HEAD may contain multiple OID lines; parse them defensively.
        if pseudo == "MERGE_HEAD" || pseudo == "FETCH_HEAD" {
            let p = repo.git_dir().join(pseudo);
            if let Ok(content) = fs::read_to_string(&p) {
                for line in content.lines() {
                    let token = line.split_whitespace().next().unwrap_or("");
                    if token.len() == 40 {
                        if let Ok(oid) = ObjectId::from_hex(token) {
                            if !oid.is_null() {
                                roots.insert(oid);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Reflogs (for prune / gc preservation).
    if include_reflogs {
        collect_all_reflog_oids(&repo.git_dir().join("logs"), &mut roots)?;
        if repo.common_dir() != repo.git_dir() {
            collect_all_reflog_oids(&repo.common_dir().join("logs"), &mut roots)?;
        }
    }

    // 4. Caller-provided extra roots.
    for &oid in extra_roots {
        if !oid.is_null() {
            roots.insert(oid);
        }
    }

    Ok(roots.into_iter().collect())
}

/// Recursively walks a `<dir>/logs` directory and collects every non-null old/new OID
/// recorded in reflog files.
fn collect_all_reflog_oids(logs_dir: &Path, out: &mut HashSet<ObjectId>) -> Result<()> {
    if !logs_dir.is_dir() {
        return Ok(());
    }
    let mut stack = vec![logs_dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let rd = match fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(Error::Io(e)),
        };
        for entry_res in rd {
            let entry = entry_res?;
            let path = entry.path();
            let ft = entry.file_type()?;
            if ft.is_dir() {
                stack.push(path);
            } else if ft.is_file() {
                if let Ok(data) = fs::read(&path) {
                    for raw_line in data.split(|&b| b == b'\n') {
                        if raw_line.len() < 81 {
                            continue;
                        }
                        if raw_line[40] != b' ' {
                            continue;
                        }
                        if let Ok(old_hex) = std::str::from_utf8(&raw_line[0..40]) {
                            if let Ok(oid) = ObjectId::from_hex(old_hex) {
                                if !oid.is_null() {
                                    out.insert(oid);
                                }
                            }
                        }
                        if let Ok(new_hex) = std::str::from_utf8(&raw_line[41..81]) {
                            if let Ok(oid) = ObjectId::from_hex(new_hex) {
                                if !oid.is_null() {
                                    out.insert(oid);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Walks the object graph reachable from `roots` iteratively, collecting:
/// - the set of reachable OIDs (with their kinds), and
/// - repository-relative path hints for trees and blobs so `PackWriter` clusters versions of
///   the same file together in the sliding delta window.
///
/// Missing root/child objects can optionally be tolerated (for `prune` when stale reflog
/// entries reference already-pruned commits) or rejected (for `repack`).
fn walk_reachable_with_hints(
    odb: &Odb,
    roots: &[ObjectId],
    tolerate_missing: bool,
) -> Result<(HashMap<ObjectId, ObjectKind>, HashMap<ObjectId, Vec<u8>>)> {
    let mut visited: HashMap<ObjectId, ObjectKind> = HashMap::new();
    let mut path_hints: HashMap<ObjectId, Vec<u8>> = HashMap::new();
    let mut stack: Vec<(ObjectId, Option<Vec<u8>>)> = Vec::with_capacity(roots.len());

    for &root in roots {
        stack.push((root, None));
    }

    while let Some((id, path_hint)) = stack.pop() {
        if let Some(hint) = path_hint.as_ref() {
            path_hints.entry(id).or_insert_with(|| hint.clone());
        }
        if visited.contains_key(&id) {
            continue;
        }

        let obj = match odb.read(&id)? {
            Some(obj) => obj,
            None if tolerate_missing => continue,
            None => return Err(Error::NotFound(id.to_hex())),
        };
        let kind = obj.kind();
        visited.insert(id, kind);

        match kind {
            ObjectKind::Blob => {}
            ObjectKind::Commit => {
                let commit = Commit::parse(obj.data())?;
                stack.push((*commit.tree(), Some(Vec::new())));
                for &parent in commit.parents() {
                    if !visited.contains_key(&parent) {
                        stack.push((parent, None));
                    }
                }
            }
            ObjectKind::Tree => {
                let tree = Tree::parse(obj.data())?;
                let prefix = path_hint.as_deref().unwrap_or(b"");
                for entry in tree.entries() {
                    if entry.mode() == FileMode::Gitlink {
                        continue;
                    }
                    let mut child_path =
                        Vec::with_capacity(prefix.len() + 1 + entry.name().len());
                    if !prefix.is_empty() {
                        child_path.extend_from_slice(prefix);
                        child_path.push(b'/');
                    }
                    child_path.extend_from_slice(entry.name());
                    let entry_id = *entry.id();
                    path_hints.entry(entry_id).or_insert_with(|| child_path.clone());
                    if !visited.contains_key(&entry_id) {
                        stack.push((entry_id, Some(child_path)));
                    }
                }
            }
            ObjectKind::Tag => {
                let tag = Tag::parse(obj.data())?;
                let target = *tag.object();
                if !visited.contains_key(&target) {
                    stack.push((target, None));
                }
            }
        }
    }

    Ok((visited, path_hints))
}

/// True when a `.pack` file has a companion `.keep` file protecting it from deletion/repacking.
fn is_pack_kept(pack_path: &Path) -> bool {
    pack_path.with_extension("keep").exists()
}

// ============================================================================
// 3. repack
// ============================================================================

/// Repacks objects into a new pack, optionally deleting redundant packs.
pub fn repack(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    options: &RepackOptions,
) -> Result<Vec<PathBuf>> {
    let roots = collect_reachability_roots(repo, refs, false, &[])?;

    // Compute reachable objects and path hints for optimal delta locality.
    // Also cross-validate reachability via `odb.for_each_reachable` semantics (same graph).
    let (reachable, path_hints) = walk_reachable_with_hints(odb, &roots, false)?;

    // Snapshot existing local packs in `<objects_dir>/pack` before writing the new pack.
    let existing_packs: Vec<PackFile> = odb.packs().to_vec();
    let kept_packs: Vec<&PackFile> = existing_packs
        .iter()
        .filter(|p| is_pack_kept(p.pack_path()))
        .collect();

    // Build set of OIDs already stored in kept packs (always skipped when `!options.all`,
    // and in `all` mode kept packs remain intact so we still only need to pack objects not in
    // kept packs, matching `git repack -a` with `.keep` packs).
    let mut kept_oids: HashSet<ObjectId> = HashSet::new();
    for kp in &kept_packs {
        let idx = kp.index();
        for i in 0..idx.object_count() {
            kept_oids.insert(idx.id_at(i)?);
        }
    }

    // Build set of OIDs already present in any existing pack (used when `!options.all`).
    let mut already_packed: HashSet<ObjectId> = HashSet::new();
    if !options.all {
        for pack in &existing_packs {
            let idx = pack.index();
            for i in 0..idx.object_count() {
                already_packed.insert(idx.id_at(i)?);
            }
        }
    }

    // Determine target OID list to write into the new pack.
    let mut target_oids: Vec<ObjectId> = Vec::new();
    let mut target_set: HashSet<ObjectId> = HashSet::new();

    if options.all {
        for &id in reachable.keys() {
            if !kept_oids.contains(&id) && target_set.insert(id) {
                target_oids.push(id);
            }
        }
        if options.keep_unreachable {
            // Also preserve unreachable loose & non-kept packed objects.
            odb.loose().for_each_id(&mut |id| {
                if !kept_oids.contains(&id) && target_set.insert(id) {
                    target_oids.push(id);
                }
                Ok(())
            })?;
            for pack in &existing_packs {
                if is_pack_kept(pack.pack_path()) {
                    continue;
                }
                let idx = pack.index();
                for i in 0..idx.object_count() {
                    let id = idx.id_at(i)?;
                    if !kept_oids.contains(&id) && target_set.insert(id) {
                        target_oids.push(id);
                    }
                }
            }
        }
    } else {
        // Incremental repack: pack only reachable objects not already present in any existing pack.
        for &id in reachable.keys() {
            if !already_packed.contains(&id) && target_set.insert(id) {
                target_oids.push(id);
            }
        }
        if options.keep_unreachable {
            odb.loose().for_each_id(&mut |id| {
                if !already_packed.contains(&id) && target_set.insert(id) {
                    target_oids.push(id);
                }
                Ok(())
            })?;
        }
    }

    // Nothing new to pack.
    if target_oids.is_empty() {
        if options.delete_redundant {
            remove_covered_loose_objects(odb, &kept_oids, &existing_packs)?;
        }
        return Ok(Vec::new());
    }

    let pack_dir = odb.objects_dir().join("pack");
    let mut writer = PackWriter::new(&pack_dir, options.writer.clone());

    for &id in &target_oids {
        let obj = odb
            .read(&id)?
            .ok_or_else(|| Error::NotFound(id.to_hex()))?;
        let hint = path_hints.get(&id).map(|v| v.as_slice());
        writer.add_with_path_hint(obj.kind(), id, obj.data(), hint)?;
    }

    let write_res = writer.finish()?;
    let new_pack_path = write_res.pack_path.clone();

    if options.delete_redundant {
        // 1. Delete superseded packs when `options.all` is set (never deleting the newly
        //    written pack or any pack protected by a `.keep` file).
        if options.all {
            let new_canon = fs::canonicalize(&new_pack_path)
                .unwrap_or_else(|_| new_pack_path.clone());
            for old_pack in &existing_packs {
                let old_path = old_pack.pack_path();
                if is_pack_kept(old_path) {
                    continue;
                }
                let old_canon =
                    fs::canonicalize(old_path).unwrap_or_else(|_| old_path.to_path_buf());
                if old_canon == new_canon {
                    continue;
                }
                let old_idx = old_path.with_extension("idx");
                let _ = fs::remove_file(&old_idx);
                let _ = fs::remove_file(old_path);
            }
        }

        // 2. Remove loose objects now covered by the new pack or by kept/retained packs.
        let mut covered: HashSet<ObjectId> = target_set;
        covered.extend(kept_oids.iter().copied());
        if !options.all {
            covered.extend(already_packed.iter().copied());
        }
        remove_loose_in_set(odb, &covered)?;
    }

    Ok(vec![new_pack_path])
}

/// Removes loose objects whose OIDs exist in `covered`, pruning empty 2-hex fanout directories.
fn remove_loose_in_set(odb: &Odb, covered: &HashSet<ObjectId>) -> Result<()> {
    let mut to_remove = Vec::new();
    odb.loose().for_each_id(&mut |id| {
        if covered.contains(&id) {
            to_remove.push(id);
        }
        Ok(())
    })?;

    let mut touched_dirs = HashSet::new();
    for id in to_remove {
        let path = odb.loose().path_for(&id);
        if odb.loose().remove(&id)? {
            if let Some(parent) = path.parent() {
                touched_dirs.insert(parent.to_path_buf());
            }
        }
    }
    for dir in touched_dirs {
        let _ = fs::remove_dir(&dir);
    }
    Ok(())
}

/// Removes loose objects already covered by `existing_packs` or `kept_oids`.
fn remove_covered_loose_objects(
    odb: &Odb,
    kept_oids: &HashSet<ObjectId>,
    existing_packs: &[PackFile],
) -> Result<()> {
    let mut covered: HashSet<ObjectId> = kept_oids.clone();
    for pack in existing_packs {
        let idx = pack.index();
        for i in 0..idx.object_count() {
            covered.insert(idx.id_at(i)?);
        }
    }
    remove_loose_in_set(odb, &covered)
}

// ============================================================================
// 4. prune
// ============================================================================

/// Removes unreachable loose objects.
pub fn prune(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    options: &PruneOptions,
) -> Result<Vec<ObjectId>> {
    // Collect roots from all refs, HEAD, pseudorefs, reflog old/new OIDs, and extra_roots.
    let roots = collect_reachability_roots(repo, refs, true, &options.extra_roots)?;

    // Walk reachability tolerating stale reflog OIDs that may no longer exist in ODB.
    let (reachable, _) = walk_reachable_with_hints(odb, &roots, true)?;

    let cutoff: Option<SystemTime> = options.expire.map(|secs| {
        SystemTime::now()
            .checked_sub(Duration::from_secs(secs))
            .unwrap_or(SystemTime::UNIX_EPOCH)
    });

    let mut candidates: Vec<ObjectId> = Vec::new();
    odb.loose().for_each_id(&mut |id| {
        if reachable.contains_key(&id) {
            return Ok(());
        }
        if let Some(cutoff_time) = cutoff {
            let path = odb.loose().path_for(&id);
            if let Ok(meta) = fs::metadata(&path) {
                if let Ok(mtime) = meta.modified() {
                    if mtime > cutoff_time {
                        return Ok(());
                    }
                }
            }
        }
        candidates.push(id);
        Ok(())
    })?;

    candidates.sort();

    if !options.dry_run {
        let mut touched_dirs = HashSet::new();
        for id in &candidates {
            let path = odb.loose().path_for(id);
            if odb.loose().remove(id)? {
                if let Some(parent) = path.parent() {
                    touched_dirs.insert(parent.to_path_buf());
                }
            }
        }
        for dir in touched_dirs {
            // `remove_dir` succeeds only when the 2-hex fanout directory is now empty.
            let _ = fs::remove_dir(&dir);
        }
    }

    Ok(candidates)
}

// ============================================================================
// 5. gc
// ============================================================================

/// Runs `pack-refs` (with tag peeling), `repack -a -d`, and `prune`.
pub fn gc(repo: &RepoPaths, odb: &Odb, refs: &RefStore, options: &GcOptions) -> Result<()> {
    // 1. Pack all refs with peeled tag OIDs.
    let pack_refs_opts = PackRefsOptions {
        all: true,
        prune: true,
        keep_unreachable: false,
    };
    refs.pack_refs_with_peeler(&pack_refs_opts, |oid| peel_tag_to_target(odb, oid))?;

    // 2. Repack all reachable objects and delete redundant packs/loose objects.
    let mut writer_opts = PackWriterOptions::default();
    if options.aggressive {
        writer_opts.window = 250;
        writer_opts.depth = 250;
    }
    let repack_opts = RepackOptions {
        all: true,
        delete_redundant: true,
        writer: writer_opts,
        keep_unreachable: false,
    };
    let _ = repack(repo, odb, refs, &repack_opts)?;

    // 3. Prune unreachable loose objects unless disabled.
    if !options.no_prune {
        // Re-open ODB view so `prune` sees the freshly written pack state cleanly.
        let fresh_odb = Odb::open(odb.objects_dir())?;
        let prune_opts = PruneOptions {
            dry_run: false,
            expire: options.prune_expire,
            extra_roots: Vec::new(),
        };
        let _ = prune(repo, &fresh_odb, refs, &prune_opts)?;
    }

    Ok(())
}

/// Peels an annotated tag chain via `odb` to its final non-tag target OID (returning `None`
/// if `oid` is not a tag or cannot be peeled).
fn peel_tag_to_target(odb: &Odb, oid: &ObjectId) -> Option<ObjectId> {
    let mut cur = *oid;
    let mut peeled_any = false;
    let mut seen = HashSet::new();
    for _ in 0..32 {
        if !seen.insert(cur) {
            return None;
        }
        let obj = odb.read(&cur).ok()??;
        if obj.kind() != ObjectKind::Tag {
            return if peeled_any { Some(cur) } else { None };
        }
        let tag = Tag::parse(obj.data()).ok()?;
        cur = *tag.object();
        peeled_any = true;
    }
    None
}

// ============================================================================
// 6. fsck
// ============================================================================

/// Validates object integrity, formatting, and graph connectivity across loose objects,
/// packs, and references.
pub fn fsck(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    options: &FsckOptions,
) -> Result<FsckReport> {
    let mut report = FsckReport::default();

    // Map of every verified object ID -> kind (plus parsed references to check connectivity).
    let mut verified_kinds: HashMap<ObjectId, ObjectKind> = HashMap::new();
    // Connectivity edges: `(source_kind, source_id, relation, target_id, expected_target_kind)`.
    let mut edges: Vec<(ObjectKind, ObjectId, &'static str, ObjectId, Option<ObjectKind>)> =
        Vec::new();

    // 1. Validate every loose object (zlib, header, SHA-1 matches filename, structural parse).
    let mut loose_ids = Vec::new();
    odb.loose().for_each_id(&mut |id| {
        loose_ids.push(id);
        Ok(())
    })?;
    loose_ids.sort();

    for id in loose_ids {
        report.checked += 1;
        match odb.loose().read_verified(&id) {
            Ok(Some((kind, payload))) => {
                verified_kinds.insert(id, kind);
                validate_object_structure(
                    id,
                    kind,
                    &payload,
                    options.strict,
                    &mut report.problems,
                    &mut edges,
                );
            }
            Ok(None) => {
                report
                    .problems
                    .push(format!("missing loose object file for {}", id));
            }
            Err(err) => {
                report
                    .problems
                    .push(format!("corrupt loose object {}: {}", id, err));
            }
        }
    }

    // 2. Validate every packfile in `<objects_dir>/pack`:
    //    - `.idx` v2 header/fanout/checksum
    //    - `.pack` header/trailer SHA-1
    //    - per-entry CRC32 & OID/offset agreement with `.idx`
    //    - canonical SHA-1 and structural validity of every inflated/reconstructed object
    let pack_dir = odb.objects_dir().join("pack");
    if let Ok(rd) = fs::read_dir(&pack_dir) {
        let mut pack_paths: Vec<PathBuf> = Vec::new();
        for entry_res in rd {
            let entry = entry_res?;
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("pack") {
                pack_paths.push(p);
            }
        }
        pack_paths.sort();

        for pack_path in pack_paths {
            let idx_path = pack_path.with_extension("idx");
            if !idx_path.is_file() {
                report.problems.push(format!(
                    "packfile {} is missing companion .idx file",
                    pack_path.display()
                ));
            }

            let mut pack_checked: u64 = 0;
            let resolve_res = stream_and_resolve_pack(
                &pack_path,
                Some(odb),
                DEFAULT_MAX_DELTA_DEPTH,
                |id, kind, payload| {
                    pack_checked += 1;
                    // Avoid duplicate edge collection if object was already checked as loose.
                    if verified_kinds.insert(id, kind).is_none() {
                        validate_object_structure(
                            id,
                            kind,
                            payload,
                            options.strict,
                            &mut report.problems,
                            &mut edges,
                        );
                    }
                    Ok(())
                },
            );
            report.checked += pack_checked;

            match resolve_res {
                Ok(resolved) => {
                    if idx_path.is_file() {
                        if let Err(err) = verify_idx_matches_pack(&idx_path, &resolved) {
                            report.problems.push(format!(
                                "pack index verification failed for {}: {}",
                                idx_path.display(),
                                err
                            ));
                        }
                    }
                }
                Err(err) => {
                    report.problems.push(format!(
                        "corrupt packfile {}: {}",
                        pack_path.display(),
                        err
                    ));
                }
            }
        }
    }

    // Also inspect any objects present only in alternate ODBs so connectivity checks can
    // resolve targets in alternates without false positives.
    let lookup_target_kind = |target_id: &ObjectId,
                              verified_kinds: &HashMap<ObjectId, ObjectKind>|
     -> Result<Option<ObjectKind>> {
        if let Some(&k) = verified_kinds.get(target_id) {
            return Ok(Some(k));
        }
        for alt in odb.alternates() {
            if let Some((k, _)) = alt.read_header(target_id)? {
                return Ok(Some(k));
            }
        }
        Ok(None)
    };

    // 3. Verify full object graph connectivity.
    for (src_kind, src_id, rel, target_id, expected_kind) in &edges {
        match lookup_target_kind(target_id, &verified_kinds)? {
            None => {
                report.problems.push(format!(
                    "broken link from {} {} ({}) to missing object {}",
                    src_kind.as_str(),
                    src_id,
                    rel,
                    target_id
                ));
            }
            Some(actual_kind) => {
                if let Some(exp) = expected_kind {
                    if actual_kind != *exp {
                        report.problems.push(format!(
                            "wrong object type from {} {} ({}): {} is {}, expected {}",
                            src_kind.as_str(),
                            src_id,
                            rel,
                            target_id,
                            actual_kind.as_str(),
                            exp.as_str()
                        ));
                    }
                }
            }
        }
    }

    // 4. Verify all references resolve to existing objects and collect reachability roots.
    let mut ref_roots: HashSet<ObjectId> = HashSet::new();
    for entry in refs.list("")? {
        let name = entry.name().as_str();
        match entry.value() {
            RefValue::Direct(oid) => {
                if lookup_target_kind(oid, &verified_kinds)?.is_none() {
                    report.problems.push(format!(
                        "dangling/broken ref {}: target {} does not exist",
                        name, oid
                    ));
                } else {
                    ref_roots.insert(*oid);
                }
            }
            RefValue::Symbolic(target_ref) => match refs.resolve(name)? {
                Some(oid) => {
                    if lookup_target_kind(&oid, &verified_kinds)?.is_none() {
                        report.problems.push(format!(
                            "broken symbolic ref {} -> {}: target {} does not exist",
                            name, target_ref, oid
                        ));
                    } else {
                        ref_roots.insert(oid);
                    }
                }
                None => {
                    report.problems.push(format!(
                        "broken symbolic ref {}: target {} does not resolve",
                        name, target_ref
                    ));
                }
            },
        }
    }

    // Check HEAD specifically (note: unborn HEAD pointing at a non-existent branch is valid in
    // an empty repo, whereas a detached HEAD pointing to a missing object is broken).
    match refs.read("HEAD")? {
        Some(RefValue::Direct(oid)) => {
            if lookup_target_kind(&oid, &verified_kinds)?.is_none() {
                report
                    .problems
                    .push(format!("broken detached HEAD: target {} does not exist", oid));
            } else {
                ref_roots.insert(oid);
            }
        }
        Some(RefValue::Symbolic(_)) => {
            if let Some(oid) = refs.resolve("HEAD")? {
                if lookup_target_kind(&oid, &verified_kinds)?.is_none() {
                    report
                        .problems
                        .push(format!("broken HEAD: target {} does not exist", oid));
                } else {
                    ref_roots.insert(oid);
                }
            }
        }
        None => {}
    }

    // 5. Unreachable object reporting when requested.
    if options.unreachable {
        // Include reflog roots just like `collect_reachability_roots`? No: upstream `git fsck
        // --unreachable` checks reachability from refs/HEAD (reflogs are checked separately).
        let roots_vec: Vec<ObjectId> = ref_roots.into_iter().collect();
        let (reachable, _) = walk_reachable_with_hints(odb, &roots_vec, true)?;
        let mut unreachable_ids: Vec<(ObjectId, ObjectKind)> = verified_kinds
            .iter()
            .filter(|(id, _)| !reachable.contains_key(id))
            .map(|(&id, &kind)| (id, kind))
            .collect();
        unreachable_ids.sort_by_key(|&(id, _)| id);
        for (id, kind) in unreachable_ids {
            report
                .problems
                .push(format!("unreachable {} {}", kind.as_str(), id));
        }
    }

    let _ = repo; // reserved for future index/reflog fsck checks
    Ok(report)
}

/// Parses an object payload, records any structural / strict errors, and appends outgoing
/// connectivity edges.
fn validate_object_structure(
    id: ObjectId,
    kind: ObjectKind,
    payload: &[u8],
    strict: bool,
    problems: &mut Vec<String>,
    edges: &mut Vec<(ObjectKind, ObjectId, &'static str, ObjectId, Option<ObjectKind>)>,
) {
    if strict && kind == ObjectKind::Tree {
        validate_tree_strict(id, payload, problems);
    }

    match Object::parse_payload(kind, payload) {
        Ok(Object::Blob(_)) => {}
        Ok(Object::Commit(commit)) => {
            edges.push((
                ObjectKind::Commit,
                id,
                "tree",
                *commit.tree(),
                Some(ObjectKind::Tree),
            ));
            for &parent in commit.parents() {
                edges.push((
                    ObjectKind::Commit,
                    id,
                    "parent",
                    parent,
                    Some(ObjectKind::Commit),
                ));
            }
        }
        Ok(Object::Tree(tree)) => {
            for entry in tree.entries() {
                match entry.mode() {
                    FileMode::Gitlink => {
                        // Passive 160000 submodule commit pointer; never required in this ODB.
                    }
                    FileMode::Tree => {
                        edges.push((
                            ObjectKind::Tree,
                            id,
                            "tree",
                            *entry.id(),
                            Some(ObjectKind::Tree),
                        ));
                    }
                    FileMode::Regular | FileMode::Executable | FileMode::Symlink => {
                        edges.push((
                            ObjectKind::Tree,
                            id,
                            "blob",
                            *entry.id(),
                            Some(ObjectKind::Blob),
                        ));
                    }
                }
            }
        }
        Ok(Object::Tag(tag)) => {
            edges.push((
                ObjectKind::Tag,
                id,
                "object",
                *tag.object(),
                Some(tag.target_kind()),
            ));
        }
        Err(err) => {
            problems.push(format!(
                "invalid {} object {}: {}",
                kind.as_str(),
                id,
                err
            ));
        }
    }
}

/// Strict tree validation (matching `git fsck --strict`):
/// - Rejects zero-padded or non-canonical modes (e.g. `040000` instead of `40000`, `100664`
///   instead of `100644`).
/// - Rejects duplicate entry names (including directory/file name collisions).
/// - Rejects unsorted tree entries (must follow Git's directory-trailing-`/` sort order).
fn validate_tree_strict(id: ObjectId, payload: &[u8], problems: &mut Vec<String>) {
    let mut cursor = 0usize;
    let mut prev_entry: Option<(Vec<u8>, bool)> = None;
    let mut seen_names: HashSet<Vec<u8>> = HashSet::new();

    while cursor < payload.len() {
        let rest = &payload[cursor..];
        let Some(space) = rest.iter().position(|&b| b == b' ') else {
            return; // Structural error will be reported by `Tree::parse`.
        };
        let mode_bytes = &rest[..space];
        let Ok(mode_str) = std::str::from_utf8(mode_bytes) else {
            return;
        };

        // Check zero-padded or non-canonical mode strings.
        let parsed_mode = u32::from_str_radix(mode_str, 8)
            .ok()
            .and_then(FileMode::from_octal);
        match parsed_mode {
            Some(mode) => {
                if mode_str != mode.canonical_str() {
                    problems.push(format!(
                        "tree {}: non-canonical mode '{}' (expected '{}')",
                        id,
                        mode_str,
                        mode.canonical_str()
                    ));
                }
            }
            None => {
                // Could be a historical mode like 100664 or 040000 which non-strict accepts.
                problems.push(format!(
                    "tree {}: non-canonical mode '{}'",
                    id, mode_str
                ));
            }
        }

        let is_dir = parsed_mode.is_some_and(FileMode::is_tree)
            || mode_str == "040000"
            || mode_str == "40000";

        let after_space = &rest[space + 1..];
        let Some(nul) = after_space.iter().position(|&b| b == 0) else {
            return;
        };
        let name = &after_space[..nul];
        let oid_end = space + 1 + nul + 1 + 20;
        if rest.len() < oid_end {
            return;
        }

        if !seen_names.insert(name.to_vec()) {
            problems.push(format!(
                "tree {}: duplicate entry name '{}'",
                id,
                String::from_utf8_lossy(name)
            ));
        }

        if let Some((ref prev_name, prev_is_dir)) = prev_entry {
            if compare_tree_names(prev_name, prev_is_dir, name, is_dir).is_gt() {
                problems.push(format!(
                    "tree {}: entries not properly sorted ('{}' before '{}')",
                    id,
                    String::from_utf8_lossy(prev_name),
                    String::from_utf8_lossy(name)
                ));
            }
        }
        prev_entry = Some((name.to_vec(), is_dir));
        cursor += oid_end;
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delta::create_delta;
    use crate::pack::test_helpers::{
        encode_ofs_delta_distance, encode_pack_entry_header, write_pack_and_idx, RawPackEntry,
        TempDir,
    };
    use rgit_hash_zlib::{deflate_zlib, sha1, CompressionLevel};
    use rgit_object::{Signature, Timestamp, TreeEntry};
    use rgit_refs_config::RefName;

    fn make_sig(name: &str, secs: i64) -> Signature {
        Signature::new(name, "dev@example.com", Timestamp::new(secs, 0))
    }

    /// Initializes a minimal bare-like repository layout (`git_dir`) and returns
    /// `(RepoPaths, Odb, RefStore)`.
    fn init_test_repo(root: &Path) -> (RepoPaths, Odb, RefStore) {
        let git_dir = root.join(".git");
        fs::create_dir_all(git_dir.join("objects/pack")).unwrap();
        fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
        fs::create_dir_all(git_dir.join("refs/tags")).unwrap();
        fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();
        let repo = RepoPaths::from_git_dir(&git_dir, Some(root.to_path_buf())).unwrap();
        let odb = Odb::open_repo(&repo).unwrap();
        let refs = RefStore::open(&repo).unwrap();
        (repo, odb, refs)
    }

    /// Writes a small multi-commit history (with evolving blobs, nested trees, passive 160000
    /// gitlink, and an annotated tag) into `odb` and points `refs/heads/main` and `refs/tags/v1`.
    fn build_sample_history(
        odb: &Odb,
        refs: &RefStore,
        commits: usize,
    ) -> (ObjectId, ObjectId, Vec<ObjectId>) {
        let mut commit_ids = Vec::with_capacity(commits);
        let mut base_src = String::new();
        for i in 0..120 {
            base_src.push_str(&format!(
                "pub fn compute_{:03}(x: u64) -> u64 {{ x.wrapping_mul({}) }}\n",
                i,
                i * 13 + 7
            ));
        }

        let mut prev_commit: Option<ObjectId> = None;
        for rev in 0..commits {
            let mut src = base_src.clone();
            src.push_str(&format!("// revision {}\n", rev));
            let blob_src = odb.write(ObjectKind::Blob, src.as_bytes()).unwrap();
            let readme = format!("# Project rev {}\n", rev);
            let blob_readme = odb.write(ObjectKind::Blob, readme.as_bytes()).unwrap();

            let mut sub_tree = Tree::new();
            sub_tree.insert(TreeEntry::new(
                FileMode::Regular,
                b"lib.rs".to_vec(),
                blob_src,
            ));
            let sub_tree_id = odb.write(ObjectKind::Tree, &sub_tree.serialize()).unwrap();

            let mut root_tree = Tree::new();
            root_tree.insert(TreeEntry::new(
                FileMode::Regular,
                b"README.md".to_vec(),
                blob_readme,
            ));
            root_tree.insert(TreeEntry::new(
                FileMode::Tree,
                b"src".to_vec(),
                sub_tree_id,
            ));
            // Passive 160000 gitlink pointing to an external commit OID not in this ODB.
            root_tree.insert(TreeEntry::new(
                FileMode::Gitlink,
                b"ext_submod".to_vec(),
                ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap(),
            ));
            let root_tree_id = odb.write(ObjectKind::Tree, &root_tree.serialize()).unwrap();

            let parents = prev_commit.into_iter().collect();
            let commit = Commit::new(
                root_tree_id,
                parents,
                make_sig("Alice", 1_700_000_000 + (rev as i64) * 60),
                make_sig("Alice", 1_700_000_000 + (rev as i64) * 60),
                vec![],
                format!("commit revision {}\n", rev),
            );
            let cid = odb.write(ObjectKind::Commit, &commit.serialize()).unwrap();
            commit_ids.push(cid);
            prev_commit = Some(cid);
        }

        let tip = *commit_ids.last().unwrap();
        let main_ref = RefName::new("refs/heads/main").unwrap();
        refs.update(&main_ref, &tip, None, Some("commit: initial history"))
            .unwrap();

        let tag = Tag::new(
            tip,
            ObjectKind::Commit,
            "v1.0",
            Some(make_sig("Alice", 1_700_100_100)),
            "Release v1.0\n",
        );
        let tag_id = odb.write(ObjectKind::Tag, &tag.serialize()).unwrap();
        let tag_ref = RefName::new("refs/tags/v1.0").unwrap();
        refs.update(&tag_ref, &tag_id, None, None).unwrap();

        (tip, tag_id, commit_ids)
    }

    #[test]
    fn clean_report_has_no_problems() {
        let r = FsckReport::default();
        assert!(r.is_clean());
        assert_eq!(r.checked, 0);
    }

    #[test]
    fn repack_defaults_do_not_delete() {
        let o = RepackOptions::default();
        assert!(!o.all && !o.delete_redundant && !o.keep_unreachable);
    }

    #[test]
    fn index_pack_generates_verifies_handles_forward_ref_delta_and_detects_corruption() {
        let tmp = TempDir::new("index_pack");

        // Build a raw .pack (WITHOUT .idx) containing:
        //  0: Forward REF_DELTA (child2 -> child1) — out-of-order!
        //  1: Forward REF_DELTA (child1 -> base)   — out-of-order!
        //  2: Base blob
        //  3: OFS_DELTA (child3 -> base)
        let base = b"The quick brown fox jumps over the lazy dog.\n".repeat(10);
        let base_id = rgit_object::hash_object(ObjectKind::Blob, &base);
        let mut child1 = base.clone();
        child1.extend_from_slice(b"child1 suffix line\n");
        let child1_id = rgit_object::hash_object(ObjectKind::Blob, &child1);
        let mut child2 = child1.clone();
        child2.extend_from_slice(b"child2 extra line\n");
        let child2_id = rgit_object::hash_object(ObjectKind::Blob, &child2);
        let mut child3 = base.clone();
        child3.extend_from_slice(b"child3 ofs delta line\n");
        let child3_id = rgit_object::hash_object(ObjectKind::Blob, &child3);

        let d_c1_c2 = create_delta(&child1, &child2, None).unwrap();
        let d_base_c1 = create_delta(&base, &child1, None).unwrap();
        let d_base_c3 = create_delta(&base, &child3, None).unwrap();

        let mut pack = Vec::new();
        pack.extend_from_slice(&PACK_MAGIC);
        pack.extend_from_slice(&PACK_VERSION.to_be_bytes());
        pack.extend_from_slice(&4u32.to_be_bytes());

        // Entry 0: forward REF_DELTA(child2 -> child1)
        encode_pack_entry_header(OBJ_REF_DELTA, d_c1_c2.len() as u64, &mut pack);
        pack.extend_from_slice(child1_id.as_bytes());
        pack.extend_from_slice(&deflate_zlib(&d_c1_c2, CompressionLevel::Default).unwrap());

        // Entry 1: forward REF_DELTA(child1 -> base)
        encode_pack_entry_header(OBJ_REF_DELTA, d_base_c1.len() as u64, &mut pack);
        pack.extend_from_slice(base_id.as_bytes());
        pack.extend_from_slice(&deflate_zlib(&d_base_c1, CompressionLevel::Default).unwrap());

        // Entry 2: Base blob
        let base_offset = pack.len() as u64;
        encode_pack_entry_header(OBJ_BLOB, base.len() as u64, &mut pack);
        pack.extend_from_slice(&deflate_zlib(&base, CompressionLevel::Default).unwrap());

        // Entry 3: OFS_DELTA(child3 -> base)
        let ofs_offset = pack.len() as u64;
        encode_pack_entry_header(OBJ_OFS_DELTA, d_base_c3.len() as u64, &mut pack);
        encode_ofs_delta_distance(ofs_offset - base_offset, &mut pack);
        pack.extend_from_slice(&deflate_zlib(&d_base_c3, CompressionLevel::Default).unwrap());

        let checksum = sha1(&pack);
        pack.extend_from_slice(&checksum);

        let pack_path = tmp.path.join("incoming.pack");
        fs::write(&pack_path, &pack).unwrap();

        // 1. Index in place.
        let idx_path = index_pack(&pack_path, &IndexPackOptions::default()).expect("index_pack");
        assert_eq!(idx_path, tmp.path.join("incoming.idx"));
        assert!(idx_path.is_file());

        // Verify all 4 objects read back cleanly via PackFile.
        let pf = PackFile::open(&pack_path).expect("open indexed pack");
        assert_eq!(pf.object_count(), 4);
        assert_eq!(pf.read(&base_id).unwrap().unwrap().1, base);
        assert_eq!(pf.read(&child1_id).unwrap().unwrap().1, child1);
        assert_eq!(pf.read(&child2_id).unwrap().unwrap().1, child2);
        assert_eq!(pf.read(&child3_id).unwrap().unwrap().1, child3);

        // 2. Verify mode succeeds on valid pack+idx.
        let verified_idx = index_pack(
            &pack_path,
            &IndexPackOptions {
                verify_only: true,
                ..IndexPackOptions::default()
            },
        )
        .expect("verify_only");
        assert_eq!(verified_idx, idx_path);

        // 3. Corrupt a byte in .idx and verify --verify rejects it.
        let orig_idx = fs::read(&idx_path).unwrap();
        let mut bad_idx = orig_idx.clone();
        bad_idx[20] ^= 0xff;
        fs::write(&idx_path, &bad_idx).unwrap();
        assert!(matches!(
            index_pack(
                &pack_path,
                &IndexPackOptions {
                    verify_only: true,
                    ..IndexPackOptions::default()
                }
            ),
            Err(Error::Corrupt(_))
        ));
        fs::write(&idx_path, &orig_idx).unwrap();

        // 4. Corrupt the pack trailer SHA-1 and verify index_pack rejects it.
        let bad_pack_path = tmp.path.join("bad_trailer.pack");
        let mut bad_pack = pack.clone();
        let last = bad_pack.len() - 1;
        bad_pack[last] ^= 0x01;
        fs::write(&bad_pack_path, &bad_pack).unwrap();
        assert!(matches!(
            index_pack(&bad_pack_path, &IndexPackOptions::default()),
            Err(Error::Corrupt(_))
        ));

        // 5. Install mode moves pack into objects/pack as pack-<hash>.{pack,idx}.
        let objects_dir = tmp.path.join("objects");
        fs::create_dir_all(&objects_dir).unwrap();
        let staged_pack = objects_dir.join("tmp_recv.pack");
        fs::write(&staged_pack, &pack).unwrap();
        let installed_idx = index_pack(
            &staged_pack,
            &IndexPackOptions {
                install: true,
                keep_pack: false,
                verify_only: false,
            },
        )
        .expect("install pack");
        assert!(installed_idx.starts_with(objects_dir.join("pack")));
        assert!(installed_idx
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("pack-"));
        assert!(installed_idx.with_extension("pack").is_file());
        assert!(!staged_pack.exists());

        // 6. Cyclic / unresolvable REF_DELTA pack is rejected.
        let mut cyc = Vec::new();
        cyc.extend_from_slice(&PACK_MAGIC);
        cyc.extend_from_slice(&PACK_VERSION.to_be_bytes());
        cyc.extend_from_slice(&1u32.to_be_bytes());
        let missing_base = ObjectId::from_hex("deadbeefdeadbeefdeadbeefdeadbeefdeadbeef").unwrap();
        let dummy_delta = vec![0x01, 0x01, 0x01, b'x'];
        encode_pack_entry_header(OBJ_REF_DELTA, dummy_delta.len() as u64, &mut cyc);
        cyc.extend_from_slice(missing_base.as_bytes());
        cyc.extend_from_slice(&deflate_zlib(&dummy_delta, CompressionLevel::Default).unwrap());
        let cyc_sha = sha1(&cyc);
        cyc.extend_from_slice(&cyc_sha);
        let cyc_path = tmp.path.join("missing_base.pack");
        fs::write(&cyc_path, &cyc).unwrap();
        assert!(matches!(
            index_pack(&cyc_path, &IndexPackOptions::default()),
            Err(Error::DeltaChain(_))
        ));
    }

    #[test]
    fn unpack_objects_full_dry_run_max_depth_and_thin_pack() {
        let tmp = TempDir::new("unpack_objects");
        let objects_dir = tmp.path.join("objects");
        fs::create_dir_all(&objects_dir).unwrap();
        let odb = Odb::open(&objects_dir).unwrap();

        // Write an external base blob into the loose ODB (for thin pack test).
        let ext_base = b"external base payload for thin pack testing\n".repeat(4);
        let ext_base_id = odb.write(ObjectKind::Blob, &ext_base).unwrap();

        // Build a thin pack with:
        //  - REF_DELTA referencing `ext_base_id` (not inside the pack!) -> level 1
        //  - OFS_DELTA referencing entry 0 -> level 2
        //  - Standalone base commit/blob
        let mut v1 = ext_base.clone();
        v1.extend_from_slice(b"thin delta level 1\n");
        let v1_id = rgit_object::hash_object(ObjectKind::Blob, &v1);
        let d_ext_v1 = create_delta(&ext_base, &v1, None).unwrap();

        let mut v2 = v1.clone();
        v2.extend_from_slice(b"thin delta level 2\n");
        let v2_id = rgit_object::hash_object(ObjectKind::Blob, &v2);
        let d_v1_v2 = create_delta(&v1, &v2, None).unwrap();

        let standalone = b"standalone unpacked blob\n".to_vec();
        let standalone_id = rgit_object::hash_object(ObjectKind::Blob, &standalone);

        let (pack_path, _, _) = write_pack_and_idx(
            &tmp.path.join("incoming"),
            "thin",
            &[
                RawPackEntry::RefDelta {
                    id: v1_id,
                    base_id: ext_base_id,
                    delta: d_ext_v1,
                },
                RawPackEntry::OfsDelta {
                    id: v2_id,
                    base_index: 0,
                    delta: d_v1_v2,
                },
                RawPackEntry::Base {
                    kind: ObjectKind::Blob,
                    payload: standalone.clone(),
                },
            ],
            CompressionLevel::Default,
        );

        // 1. max_depth = 1 rejects depth-2 delta chain cleanly.
        assert!(matches!(
            unpack_objects(
                &odb,
                &pack_path,
                &UnpackObjectsOptions {
                    dry_run: true,
                    max_depth: Some(1),
                }
            ),
            Err(Error::DeltaChain(_))
        ));

        // 2. dry_run = true validates and counts without writing loose files.
        let dry_count = unpack_objects(
            &odb,
            &pack_path,
            &UnpackObjectsOptions {
                dry_run: true,
                max_depth: Some(10),
            },
        )
        .expect("dry_run unpack");
        assert_eq!(dry_count, 3);
        assert!(!odb.loose().exists(&v1_id));
        assert!(!odb.loose().exists(&v2_id));
        assert!(!odb.loose().exists(&standalone_id));

        // 3. Full unpack writes all 3 objects as loose objects with exact payloads.
        let count = unpack_objects(
            &odb,
            &pack_path,
            &UnpackObjectsOptions {
                dry_run: false,
                max_depth: Some(10),
            },
        )
        .expect("full unpack");
        assert_eq!(count, 3);
        assert_eq!(odb.loose().read_verified(&v1_id).unwrap().unwrap().1, v1);
        assert_eq!(odb.loose().read_verified(&v2_id).unwrap().unwrap().1, v2);
        assert_eq!(
            odb.loose().read_verified(&standalone_id).unwrap().unwrap().1,
            standalone
        );
    }

    #[test]
    fn repack_all_delete_keep_protection_and_delta_compression() {
        let tmp = TempDir::new("repack");
        let (repo, mut odb, refs) = init_test_repo(&tmp.path);

        let (_tip, _tag_id, commit_ids) = build_sample_history(&odb, &refs, 25);
        // Also add an unreachable loose blob.
        let orphan_id = odb.write(ObjectKind::Blob, b"unreachable orphan\n").unwrap();

        // Measure total loose object bytes before repack.
        let mut loose_count_before = 0usize;
        odb.loose()
            .for_each_id(&mut |_| {
                loose_count_before += 1;
                Ok(())
            })
            .unwrap();
        assert!(loose_count_before > 50);

        // Repack -a -d.
        let packs = repack(
            &repo,
            &odb,
            &refs,
            &RepackOptions {
                all: true,
                delete_redundant: true,
                writer: PackWriterOptions::default(),
                keep_unreachable: false,
            },
        )
        .expect("repack -a -d");
        assert_eq!(packs.len(), 1);
        let first_pack = packs[0].clone();
        assert!(first_pack.is_file());
        assert!(first_pack.with_extension("idx").is_file());

        // Reachable loose objects were removed; unreachable orphan remains loose.
        odb.refresh().unwrap();
        assert_eq!(odb.packs().len(), 1);
        let mut loose_after = Vec::new();
        odb.loose()
            .for_each_id(&mut |id| {
                loose_after.push(id);
                Ok(())
            })
            .unwrap();
        assert_eq!(loose_after, vec![orphan_id]);

        // Verify fsck is clean after repack.
        let report = fsck(&repo, &odb, &refs, &FsckOptions { full: true, strict: true, ..Default::default() })
            .expect("fsck after repack");
        assert!(report.is_clean(), "problems: {:?}", report.problems);

        // Verify `.keep` protects first_pack across a subsequent repack -a -d!
        let keep_path = first_pack.with_extension("keep");
        fs::write(&keep_path, b"keep this base pack\n").unwrap();

        // Add one more commit on top of main.
        let tip = *commit_ids.last().unwrap();
        let new_blob = odb.write(ObjectKind::Blob, b"new post-keep file\n").unwrap();
        let mut t = Tree::new();
        t.insert(TreeEntry::new(FileMode::Regular, b"new.txt".to_vec(), new_blob));
        let t_id = odb.write(ObjectKind::Tree, &t.serialize()).unwrap();
        let c_new = Commit::new(
            t_id,
            vec![tip],
            make_sig("Bob", 1_700_200_000),
            make_sig("Bob", 1_700_200_000),
            vec![],
            "post-keep commit\n",
        );
        let c_new_id = odb.write(ObjectKind::Commit, &c_new.serialize()).unwrap();
        let main_ref = RefName::new("refs/heads/main").unwrap();
        refs.update(&main_ref, &c_new_id, Some(&tip), None).unwrap();

        let packs2 = repack(
            &repo,
            &odb,
            &refs,
            &RepackOptions {
                all: true,
                delete_redundant: true,
                writer: PackWriterOptions::default(),
                keep_unreachable: false,
            },
        )
        .expect("repack with .keep");
        assert_eq!(packs2.len(), 1);
        assert!(first_pack.is_file(), ".keep pack must NOT be deleted");
        assert!(packs2[0].is_file(), "new pack must exist");
        assert_ne!(first_pack, packs2[0]);

        odb.refresh().unwrap();
        assert_eq!(odb.packs().len(), 2);
        let report2 = fsck(&repo, &odb, &refs, &FsckOptions { full: true, strict: true, ..Default::default() })
            .expect("fsck after keep repack");
        assert!(report2.is_clean(), "problems: {:?}", report2.problems);
    }

    #[test]
    fn prune_respects_reachability_reflogs_extra_roots_expire_and_dry_run() {
        let tmp = TempDir::new("prune");
        let (repo, odb, refs) = init_test_repo(&tmp.path);

        let (tip, _, _) = build_sample_history(&odb, &refs, 3);

        // Create 3 unreachable loose objects:
        //  1. `reflog_blob`: referenced only in HEAD reflog -> MUST be preserved!
        //  2. `extra_blob`: passed via `extra_roots` -> MUST be preserved!
        //  3. `orphan_blob`: completely unreachable -> MUST be pruned (when expire allows).
        let reflog_blob = odb.write(ObjectKind::Blob, b"saved by reflog\n").unwrap();
        refs.append_reflog(
            "HEAD",
            &reflog_blob,
            &tip,
            &make_sig("Alice", 1_700_000_500),
            "checkout: test",
        )
        .unwrap();

        let extra_blob = odb.write(ObjectKind::Blob, b"saved by extra_roots\n").unwrap();
        let orphan_blob = odb.write(ObjectKind::Blob, b"true orphan\n").unwrap();

        // 1. expire = 3600 seconds: freshly written orphan is too new -> nothing pruned.
        let skipped = prune(
            &repo,
            &odb,
            &refs,
            &PruneOptions {
                dry_run: false,
                expire: Some(3600),
                extra_roots: vec![extra_blob],
            },
        )
        .expect("prune with future expire");
        assert!(skipped.is_empty());
        assert!(odb.loose().exists(&orphan_blob));

        // 2. dry_run = true with expire = None: reports only `orphan_blob`, deletes nothing.
        let dry = prune(
            &repo,
            &odb,
            &refs,
            &PruneOptions {
                dry_run: true,
                expire: None,
                extra_roots: vec![extra_blob],
            },
        )
        .expect("prune dry_run");
        assert_eq!(dry, vec![orphan_blob]);
        assert!(odb.loose().exists(&orphan_blob));

        // 3. Real prune deletes `orphan_blob` while preserving `reflog_blob` and `extra_blob`.
        let pruned = prune(
            &repo,
            &odb,
            &refs,
            &PruneOptions {
                dry_run: false,
                expire: None,
                extra_roots: vec![extra_blob],
            },
        )
        .expect("real prune");
        assert_eq!(pruned, vec![orphan_blob]);
        assert!(!odb.loose().exists(&orphan_blob));
        assert!(odb.loose().exists(&reflog_blob));
        assert!(odb.loose().exists(&extra_blob));
    }

    #[test]
    fn gc_packs_refs_with_peeling_repacks_and_prunes() {
        let tmp = TempDir::new("gc");
        let (repo, mut odb, refs) = init_test_repo(&tmp.path);

        let (tip, tag_id, _) = build_sample_history(&odb, &refs, 10);
        let orphan = odb.write(ObjectKind::Blob, b"gc orphan blob\n").unwrap();

        gc(
            &repo,
            &odb,
            &refs,
            &GcOptions {
                aggressive: false,
                prune_expire: None,
                no_prune: false,
            },
        )
        .expect("gc");

        odb.refresh().unwrap();

        // 1. Refs were packed with peeled tag OID.
        assert!(repo.common_dir().join("packed-refs").is_file());
        assert_eq!(refs.resolve("refs/heads/main").unwrap(), Some(tip));
        assert_eq!(refs.resolve("refs/tags/v1.0").unwrap(), Some(tag_id));
        assert_eq!(refs.read_peeled("refs/tags/v1.0").unwrap(), Some(tip));

        // 2. Reachable objects are packed, orphan was pruned, zero loose objects remain.
        assert_eq!(odb.packs().len(), 1);
        assert!(!odb.exists(&orphan).unwrap());
        let mut loose_remaining = 0usize;
        odb.loose()
            .for_each_id(&mut |_| {
                loose_remaining += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(loose_remaining, 0);

        // 3. Clean fsck.
        let rep = fsck(
            &repo,
            &odb,
            &refs,
            &FsckOptions {
                full: true,
                strict: true,
                unreachable: true,
                quiet: true,
            },
        )
        .expect("fsck after gc");
        assert!(rep.is_clean(), "problems: {:?}", rep.problems);
        assert!(rep.checked >= 30);
    }

    #[test]
    fn fsck_detects_missing_objects_corruption_strict_tree_issues_and_unreachable() {
        let tmp = TempDir::new("fsck_errors");
        let (repo, odb, refs) = init_test_repo(&tmp.path);
        let (_tip, _tag_id, _) = build_sample_history(&odb, &refs, 4);

        // Clean baseline.
        let clean = fsck(
            &repo,
            &odb,
            &refs,
            &FsckOptions {
                full: true,
                strict: true,
                unreachable: true,
                quiet: true,
            },
        )
        .unwrap();
        assert!(clean.is_clean(), "baseline problems: {:?}", clean.problems);

        // 1. Unreachable object reported only when `unreachable: true`.
        let orphan = odb.write(ObjectKind::Blob, b"dangling blob\n").unwrap();
        let rep_no_unreach = fsck(&repo, &odb, &refs, &FsckOptions::default()).unwrap();
        assert!(rep_no_unreach.is_clean());
        let rep_unreach = fsck(
            &repo,
            &odb,
            &refs,
            &FsckOptions {
                unreachable: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!rep_unreach.is_clean());
        assert!(rep_unreach
            .problems
            .iter()
            .any(|p| p.contains("unreachable blob") && p.contains(&orphan.to_hex())));
        odb.loose().remove(&orphan).unwrap();

        // 2. Strict tree checks: non-canonical `040000` mode, unsorted entries, duplicate names.
        let b1 = odb.write(ObjectKind::Blob, b"x").unwrap();
        let mut raw_bad_tree = Vec::new();
        // Unsorted: "z.txt" before "a.txt", plus non-canonical "100664" mode and duplicate "z.txt".
        raw_bad_tree.extend_from_slice(b"100664 z.txt\0");
        raw_bad_tree.extend_from_slice(b1.as_bytes());
        raw_bad_tree.extend_from_slice(b"100644 a.txt\0");
        raw_bad_tree.extend_from_slice(b1.as_bytes());
        raw_bad_tree.extend_from_slice(b"100644 z.txt\0");
        raw_bad_tree.extend_from_slice(b1.as_bytes());
        let bad_tree_id = odb.write(ObjectKind::Tree, &raw_bad_tree).unwrap();

        let non_strict = fsck(&repo, &odb, &refs, &FsckOptions::default()).unwrap();
        assert!(
            non_strict.is_clean(),
            "non-strict should tolerate historical 100664: {:?}",
            non_strict.problems
        );
        let strict = fsck(
            &repo,
            &odb,
            &refs,
            &FsckOptions {
                strict: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!strict.is_clean());
        assert!(strict
            .problems
            .iter()
            .any(|p| p.contains("non-canonical mode")));
        assert!(strict.problems.iter().any(|p| p.contains("not properly sorted")));
        assert!(strict.problems.iter().any(|p| p.contains("duplicate entry name")));
        odb.loose().remove(&bad_tree_id).unwrap();

        // 3. Broken connectivity: commit referencing missing tree & missing parent.
        let missing_tree = ObjectId::from_hex("2222222222222222222222222222222222222222").unwrap();
        let missing_parent =
            ObjectId::from_hex("3333333333333333333333333333333333333333").unwrap();
        let broken_commit = Commit::new(
            missing_tree,
            vec![missing_parent],
            make_sig("Alice", 1_700_000_999),
            make_sig("Alice", 1_700_000_999),
            vec![],
            "broken\n",
        );
        let broken_cid = odb
            .write(ObjectKind::Commit, &broken_commit.serialize())
            .unwrap();
        let rep_broken = fsck(&repo, &odb, &refs, &FsckOptions::default()).unwrap();
        assert!(rep_broken
            .problems
            .iter()
            .any(|p| p.contains(&missing_tree.to_hex())));
        assert!(rep_broken
            .problems
            .iter()
            .any(|p| p.contains(&missing_parent.to_hex())));
        odb.loose().remove(&broken_cid).unwrap();

        // 4. Corrupt loose object checksum.
        let target_blob = odb.write(ObjectKind::Blob, b"good data\n").unwrap();
        let loose_path = odb.loose().path_for(&target_blob);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&loose_path, fs::Permissions::from_mode(0o644)).unwrap();
        }
        let wrong_zlib =
            deflate_zlib(b"blob 10\0GOOD DATA\n", CompressionLevel::Default).unwrap();
        fs::write(&loose_path, &wrong_zlib).unwrap();
        let rep_corrupt_loose = fsck(&repo, &odb, &refs, &FsckOptions::default()).unwrap();
        assert!(rep_corrupt_loose
            .problems
            .iter()
            .any(|p| p.contains("corrupt loose object") && p.contains(&target_blob.to_hex())));
        odb.loose().remove(&target_blob).unwrap();

        // 5. Corrupt pack checksum.
        let mut odb2 = Odb::open_repo(&repo).unwrap();
        let packs = repack(
            &repo,
            &odb2,
            &refs,
            &RepackOptions {
                all: true,
                delete_redundant: true,
                writer: PackWriterOptions::default(),
                keep_unreachable: false,
            },
        )
        .unwrap();
        odb2.refresh().unwrap();
        let pack_path = &packs[0];
        let mut raw_pack = fs::read(pack_path).unwrap();
        let last = raw_pack.len() - 1;
        raw_pack[last] ^= 0xff;
        fs::write(pack_path, &raw_pack).unwrap();
        let rep_corrupt_pack = fsck(&repo, &odb2, &refs, &FsckOptions::default()).unwrap();
        assert!(rep_corrupt_pack
            .problems
            .iter()
            .any(|p| p.contains("corrupt packfile")));
    }

    #[test]
    fn bounded_read_and_50_deep_ofs_delta_chain_verification() {
        let tmp = TempDir::new("bounded_50_deep");
        let pack_dir = tmp.path.join("pack");

        // Build a 50-deep OFS_DELTA chain on a 16 KiB base plus 200 unrelated 8 KiB blobs
        // (~1.6 MiB pack) to confirm single-object lookup reads only the chain, not the pack.
        let mut base = Vec::with_capacity(16_384);
        for i in 0..512 {
            base.extend_from_slice(format!("base_line_{:04}_abcdefghijklmnop\n", i).as_bytes());
        }

        let mut entries = Vec::new();
        entries.push(RawPackEntry::Base {
            kind: ObjectKind::Blob,
            payload: base.clone(),
        });

        let mut prev = base;
        let mut chain_ids = Vec::new();
        for depth in 1..=50 {
            let mut next = prev.clone();
            next.extend_from_slice(format!("// depth {}\n", depth).as_bytes());
            let id = rgit_object::hash_object(ObjectKind::Blob, &next);
            let delta = create_delta(&prev, &next, None).unwrap();
            entries.push(RawPackEntry::OfsDelta {
                id,
                base_index: depth - 1,
                delta,
            });
            chain_ids.push((id, next.clone()));
            prev = next;
        }

        // Add 200 unrelated incompressible 8 KiB blobs to bulk up the pack (~1.6 MiB).
        let mut prng: u64 = 0x1234_5678_9abc_def0;
        for _ in 0..200 {
            let mut buf = vec![0u8; 8192];
            for b in &mut buf {
                prng = prng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = (prng >> 32) as u8;
            }
            entries.push(RawPackEntry::Base {
                kind: ObjectKind::Blob,
                payload: buf,
            });
        }

        let (pack_path, _, _) =
            write_pack_and_idx(&pack_dir, "pack-deep", &entries, CompressionLevel::Default);
        let pack_len = fs::metadata(&pack_path).unwrap().len();
        assert!(pack_len > 1_500_000, "pack should be > 1.5 MiB");

        // Re-index from scratch using our `index_pack` and verify.
        let idx_path = pack_path.with_extension("idx");
        fs::remove_file(&idx_path).unwrap();
        let gen_idx = index_pack(&pack_path, &IndexPackOptions::default()).expect("index_pack 50");
        assert_eq!(gen_idx, idx_path);
        index_pack(
            &pack_path,
            &IndexPackOptions {
                verify_only: true,
                ..Default::default()
            },
        )
        .expect("verify_only 50");

        let pf = PackFile::open(&pack_path).expect("open 50-deep pack");
        pf.reset_bytes_read();
        pf.index().reset_bytes_read();

        let (tip_id, tip_expected) = chain_ids.last().unwrap();
        let (kind, actual) = pf.read(tip_id).unwrap().expect("read depth-50 tip");
        assert_eq!(kind, ObjectKind::Blob);
        assert_eq!(&actual, tip_expected);

        let pack_bytes_read = pf.bytes_read();
        let idx_bytes_read = pf.index().bytes_read();
        // Each of the 51 entries reads at most one bounded STREAM_CHUNK_SIZE (16 KiB) + 64B header,
        // staying well under 1 MiB (and far below the 4 MiB real-repo single-object cap, while
        // skipping the unrelated 1.6 MiB of blobs completely).
        assert!(
            pack_bytes_read < 1024 * 1024 && pack_bytes_read < pack_len,
            "expected bounded .pack read (< 1 MiB and < pack_len) on {} B pack, read {} B",
            pack_len,
            pack_bytes_read
        );
        // Re-reading an ancestor in the chain should hit the bounded LRU delta cache with 0 reads!
        pf.reset_bytes_read();
        let (mid_id, mid_expected) = &chain_ids[25];
        let (_, mid_actual) = pf.read(mid_id).unwrap().expect("cached mid read");
        assert_eq!(&mid_actual, mid_expected);
        assert_eq!(pf.bytes_read(), 0, "cached delta ancestor must read 0 bytes");
        assert!(
            idx_bytes_read < 4096,
            "expected bounded .idx read (< 4 KiB), read {} B",
            idx_bytes_read
        );
        assert!(
            pf.delta_cache_bytes() <= 16 * 1024 * 1024,
            "delta cache must remain bounded"
        );
    }

    #[test]
    fn optional_real_repo_pack_bounded_read_and_verify() {
        // Optional env-gated test against real-world cpython / ffmpeg fixtures when present.
        let candidates = [
            std::env::var("RGIT_TEST_REAL_PACK").ok().map(PathBuf::from),
            Some(PathBuf::from(
                "/Users/tomiya/Code/loongtree/benchmarks/rust-git/fixtures/real-repos/cpython/.git/objects/pack",
            )),
            Some(PathBuf::from(
                "/Users/tomiya/Code/loongtree/benchmarks/rust-git/fixtures/real-repos/ffmpeg/.git/objects/pack",
            )),
        ];

        for maybe_path in candidates.into_iter().flatten() {
            let pack_path = if maybe_path.is_file() {
                maybe_path
            } else if maybe_path.is_dir() {
                let Some(found) = fs::read_dir(&maybe_path)
                    .ok()
                    .and_then(|rd| {
                        rd.filter_map(|e| e.ok())
                            .map(|e| e.path())
                            .find(|p| p.extension().and_then(|s| s.to_str()) == Some("pack"))
                    })
                else {
                    continue;
                };
                found
            } else {
                continue;
            };

            let pf = PackFile::open(&pack_path).expect("open real pack");
            let count = pf.object_count();
            if count == 0 {
                continue;
            }
            pf.reset_bytes_read();
            let sample_id = pf.index().id_at(count / 2).unwrap();
            let (kind, data) = pf.read(&sample_id).unwrap().expect("read real object");
            assert_eq!(rgit_object::hash_object(kind, &data), sample_id);
            assert!(
                pf.bytes_read() <= 4 * 1024 * 1024,
                "single-object read on {} read {} bytes (> 4 MiB)",
                pack_path.display(),
                pf.bytes_read()
            );
        }
    }
}
