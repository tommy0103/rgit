//! Packfile v2 reading: `.idx` v2 index and `.pack` object access with bounded delta chains.
//!
//! Hidden invariants:
//! - Neither `.idx` nor `.pack` files are ever buffered wholesale in memory.
//! - [`PackIndex`] keeps only the 256-entry fanout table, trailer checksums, and an open
//!   file handle, serving lookups via positioned `pread` (`FileExt::read_exact_at`).
//! - [`PackFile`] resolves `OFS_DELTA` and `REF_DELTA` chains iteratively (never recursively)
//!   with cycle detection, a bounded max chain depth, and a bounded LRU [`DeltaBaseCache`]
//!   so a 50-deep chain holds at most ~2 full object buffers simultaneously.

use crate::delta::{apply_delta, parse_delta_header};
use crate::error::{Error, Result};
use rgit_hash_zlib::{InflateStream, Sha1};
use rgit_object::{ObjectId, ObjectKind};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Pack index v2 magic bytes (`\xfftOc`).
const IDX_V2_MAGIC: [u8; 4] = [0xff, b't', b'O', b'c'];
/// Pack index v2 version number.
const IDX_V2_VERSION: u32 = 2;
/// Byte offset where the 256-entry fanout table begins in an `.idx` v2 file.
const IDX_FANOUT_OFFSET: u64 = 8;
/// Byte offset where the sorted 20-byte OID table begins (`8 + 256 * 4`).
const IDX_OIDS_OFFSET: u64 = 8 + 256 * 4;

/// Packfile v2 magic bytes (`PACK`).
const PACK_MAGIC: [u8; 4] = *b"PACK";
/// Packfile v2 version number.
const PACK_VERSION: u32 = 2;
/// Packfile header size (`PACK` + version + object count).
const PACK_HEADER_SIZE: u64 = 12;
/// Packfile trailing SHA-1 checksum size.
const PACK_TRAILER_SIZE: u64 = 20;

/// Pack entry object type codes (3 bits).
const OBJ_COMMIT: u8 = 1;
const OBJ_TREE: u8 = 2;
const OBJ_BLOB: u8 = 3;
const OBJ_TAG: u8 = 4;
const OBJ_OFS_DELTA: u8 = 6;
const OBJ_REF_DELTA: u8 = 7;

/// Chunk size for streaming zlib inflation via positioned reads (16 KiB).
const STREAM_CHUNK_SIZE: usize = 16 * 1024;
/// Small chunk size for header-only delta inflation (512 B).
const HEADER_STREAM_CHUNK: usize = 512;
/// Small slice size for header-only delta inflation so we stop immediately after varints.
const HEADER_INFLATE_SLICE: usize = 32;
/// Maximum bytes needed to decode a pack entry header + OFS/REF descriptor.
const ENTRY_HEADER_READ_BUF: usize = 64;
/// Cap on initial payload `Vec` reservation to prevent OOM on corrupt declared sizes.
const MAX_INITIAL_RESERVE: usize = 1024 * 1024;

/// Default maximum delta chain depth (matches generous real-repo tolerance while stopping abuse).
const DEFAULT_MAX_DELTA_DEPTH: usize = 512;
/// Bounded LRU delta base cache maximum total bytes (16 MiB).
const DELTA_CACHE_MAX_BYTES: usize = 16 * 1024 * 1024;
/// Bounded LRU delta base cache maximum entry count.
const DELTA_CACHE_MAX_ENTRIES: usize = 256;
/// Maximum size of any single cached delta base (2 MiB).
const DELTA_CACHE_MAX_ENTRY_BYTES: usize = 2 * 1024 * 1024;

/// Internal pack index state shared behind an `Arc`.
struct PackIndexInner {
    path: PathBuf,
    file: File,
    file_len: u64,
    fanout: [u32; 256],
    object_count: u32,
    crc_table_offset: u64,
    off32_table_offset: u64,
    off64_table_offset: u64,
    large_offset_count: u64,
    pack_checksum: [u8; 20],
    idx_checksum: [u8; 20],
    bytes_read: AtomicU64,
}

impl fmt::Debug for PackIndexInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackIndex")
            .field("path", &self.path)
            .field("object_count", &self.object_count)
            .field("file_len", &self.file_len)
            .finish()
    }
}

/// A parsed pack index (`.idx` v2) supporting fanout-accelerated binary search.
///
/// The index keeps only the 256-entry fanout table, header/trailer metadata, and an open file
/// handle in memory; object names, CRC32s, and offsets are read via positioned `pread` calls.
#[derive(Clone, Debug)]
pub struct PackIndex {
    inner: Arc<PackIndexInner>,
}

impl PackIndex {
    /// Opens and validates the header, fanout table, length bounds, and trailer layout of an
    /// `.idx` v2 file. Does not read the OID/CRC/offset tables into memory.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();

        // Minimum valid v2 .idx size: 8-byte header + 1024-byte fanout + 40-byte trailer.
        let min_header_len = IDX_OIDS_OFFSET + 40;
        if file_len < min_header_len {
            return Err(Error::Corrupt(format!(
                "pack index {} is too short ({} bytes)",
                path.display(),
                file_len
            )));
        }

        // Read magic (4) + version (4) + 256 fanout u32s (1024) in a single positioned read.
        let mut hdr = [0u8; 8 + 256 * 4];
        file.read_exact_at(&mut hdr, 0)?;

        if hdr[0..4] != IDX_V2_MAGIC {
            return Err(Error::Corrupt(format!(
                "pack index {} has invalid magic (expected v2 \\xfftOc)",
                path.display()
            )));
        }
        let version = u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        if version != IDX_V2_VERSION {
            return Err(Error::Unsupported(format!(
                "pack index {} has unsupported version {}",
                path.display(),
                version
            )));
        }

        let mut fanout = [0u32; 256];
        let mut prev = 0u32;
        for (i, slot) in fanout.iter_mut().enumerate() {
            let off = (IDX_FANOUT_OFFSET as usize) + i * 4;
            let val = u32::from_be_bytes([hdr[off], hdr[off + 1], hdr[off + 2], hdr[off + 3]]);
            if val < prev {
                return Err(Error::Corrupt(format!(
                    "pack index {} has non-monotonic fanout at bucket {} ({} < {})",
                    path.display(),
                    i,
                    val,
                    prev
                )));
            }
            *slot = val;
            prev = val;
        }

        let object_count = fanout[255];
        let n = object_count as u64;
        let crc_table_offset = IDX_OIDS_OFFSET
            .checked_add(n.checked_mul(20).ok_or_else(|| {
                Error::Corrupt("pack index object count overflow".into())
            })?)
            .ok_or_else(|| Error::Corrupt("pack index offset overflow".into()))?;
        let off32_table_offset = crc_table_offset
            .checked_add(n.checked_mul(4).ok_or_else(|| {
                Error::Corrupt("pack index CRC table overflow".into())
            })?)
            .ok_or_else(|| Error::Corrupt("pack index offset overflow".into()))?;
        let off64_table_offset = off32_table_offset
            .checked_add(n.checked_mul(4).ok_or_else(|| {
                Error::Corrupt("pack index offset table overflow".into())
            })?)
            .ok_or_else(|| Error::Corrupt("pack index offset overflow".into()))?;

        let min_body_and_trailer = off64_table_offset
            .checked_add(40)
            .ok_or_else(|| Error::Corrupt("pack index size overflow".into()))?;
        if file_len < min_body_and_trailer {
            return Err(Error::Corrupt(format!(
                "pack index {} is truncated: expected at least {} bytes for {} objects, got {}",
                path.display(),
                min_body_and_trailer,
                object_count,
                file_len
            )));
        }

        let large_bytes = file_len - min_body_and_trailer;
        if large_bytes % 8 != 0 {
            return Err(Error::Corrupt(format!(
                "pack index {} has misaligned 64-bit offset table ({} trailing bytes)",
                path.display(),
                large_bytes
            )));
        }
        let large_offset_count = large_bytes / 8;

        let mut trailer = [0u8; 40];
        file.read_exact_at(&mut trailer, file_len - 40)?;
        let mut pack_checksum = [0u8; 20];
        let mut idx_checksum = [0u8; 20];
        pack_checksum.copy_from_slice(&trailer[0..20]);
        idx_checksum.copy_from_slice(&trailer[20..40]);

        Ok(PackIndex {
            inner: Arc::new(PackIndexInner {
                path: path.to_path_buf(),
                file,
                file_len,
                fanout,
                object_count,
                crc_table_offset,
                off32_table_offset,
                off64_table_offset,
                large_offset_count,
                pack_checksum,
                idx_checksum,
                bytes_read: AtomicU64::new((hdr.len() + trailer.len()) as u64),
            }),
        })
    }

    /// Path of the `.idx` file.
    pub fn path(&self) -> &Path {
        &self.inner.path
    }

    /// Total number of indexed objects.
    pub fn object_count(&self) -> u32 {
        self.inner.object_count
    }

    /// 20-byte SHA-1 checksum of the companion `.pack` file recorded in the `.idx` trailer.
    pub fn pack_checksum(&self) -> [u8; 20] {
        self.inner.pack_checksum
    }

    /// 20-byte SHA-1 checksum of the `.idx` file itself recorded in the trailer.
    pub fn idx_checksum(&self) -> [u8; 20] {
        self.inner.idx_checksum
    }

    /// Total bytes read from this `.idx` file handle so far (useful for I/O auditing/tests).
    pub fn bytes_read(&self) -> u64 {
        self.inner.bytes_read.load(Ordering::Relaxed)
    }

    /// Resets the recorded read-byte counter (useful for measuring single-operation reads).
    pub fn reset_bytes_read(&self) {
        self.inner.bytes_read.store(0, Ordering::Relaxed);
    }

    #[inline]
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> Result<()> {
        self.inner.file.read_exact_at(buf, offset).map_err(|e| {
            if e.kind() == io::ErrorKind::UnexpectedEof {
                Error::Corrupt(format!(
                    "unexpected EOF reading {} bytes at offset {} in {}",
                    buf.len(),
                    offset,
                    self.inner.path.display()
                ))
            } else {
                Error::Io(e)
            }
        })?;
        self.inner
            .bytes_read
            .fetch_add(buf.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Returns the `[lo, hi)` index range for objects whose first OID byte is `first_byte`.
    #[inline]
    fn fanout_range(&self, first_byte: u8) -> (u32, u32) {
        let lo = if first_byte == 0 {
            0
        } else {
            self.inner.fanout[(first_byte - 1) as usize]
        };
        let hi = self.inner.fanout[first_byte as usize];
        (lo, hi)
    }

    /// Binary-searches the sorted OID table for `id`, returning its 0-based index position.
    pub fn position_of(&self, id: &ObjectId) -> Result<Option<u32>> {
        let target = id.as_bytes();
        let (mut lo, mut hi) = self.fanout_range(target[0]);
        let mut oid_buf = [0u8; 20];

        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let pos = IDX_OIDS_OFFSET + (mid as u64) * 20;
            self.read_exact_at(&mut oid_buf, pos)?;
            match oid_buf.cmp(target) {
                std::cmp::Ordering::Equal => return Ok(Some(mid)),
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        Ok(None)
    }

    /// Reads the pack byte offset stored at index position `n` (supporting both 32-bit and
    /// 64-bit large offset table entries).
    pub fn offset_at(&self, n: u32) -> Result<u64> {
        if n >= self.inner.object_count {
            return Err(Error::Corrupt(format!(
                "pack index position {} out of bounds (count {})",
                n, self.inner.object_count
            )));
        }
        let mut raw = [0u8; 4];
        self.read_exact_at(&mut raw, self.inner.off32_table_offset + (n as u64) * 4)?;
        let val = u32::from_be_bytes(raw);
        if val & 0x8000_0000 == 0 {
            Ok(val as u64)
        } else {
            let large_idx = (val & 0x7fff_ffff) as u64;
            if large_idx >= self.inner.large_offset_count {
                return Err(Error::Corrupt(format!(
                    "pack index large offset index {} out of bounds (count {})",
                    large_idx, self.inner.large_offset_count
                )));
            }
            let mut raw64 = [0u8; 8];
            self.read_exact_at(&mut raw64, self.inner.off64_table_offset + large_idx * 8)?;
            Ok(u64::from_be_bytes(raw64))
        }
    }

    /// Byte offset of `id` inside the pack, or `None` when absent.
    pub fn offset_of(&self, id: &ObjectId) -> Result<Option<u64>> {
        match self.position_of(id)? {
            Some(pos) => Ok(Some(self.offset_at(pos)?)),
            None => Ok(None),
        }
    }

    /// True when `id` is present.
    pub fn contains(&self, id: &ObjectId) -> Result<bool> {
        Ok(self.position_of(id)?.is_some())
    }

    /// Object id at index position `n` (0-based, in sorted-name order).
    pub fn id_at(&self, n: u32) -> Result<ObjectId> {
        if n >= self.inner.object_count {
            return Err(Error::Corrupt(format!(
                "pack index position {} out of bounds (count {})",
                n, self.inner.object_count
            )));
        }
        let mut buf = [0u8; 20];
        self.read_exact_at(&mut buf, IDX_OIDS_OFFSET + (n as u64) * 20)?;
        Ok(ObjectId::from_bytes(buf))
    }

    /// CRC32 stored at index position `n` (0-based, in sorted-name order).
    pub fn crc32_at(&self, n: u32) -> Result<u32> {
        if n >= self.inner.object_count {
            return Err(Error::Corrupt(format!(
                "pack index position {} out of bounds (count {})",
                n, self.inner.object_count
            )));
        }
        let mut buf = [0u8; 4];
        self.read_exact_at(&mut buf, self.inner.crc_table_offset + (n as u64) * 4)?;
        Ok(u32::from_be_bytes(buf))
    }

    /// CRC32 recorded for the object at `offset`.
    ///
    /// Scans the 32-bit offset table in bounded chunks to locate the matching entry and returns
    /// its recorded CRC32.
    pub fn crc32_of(&self, offset: u64) -> Result<u32> {
        let count = self.inner.object_count as usize;
        if count == 0 {
            return Err(Error::NotFound(format!("offset {}", offset)));
        }

        // Read 4-byte offset table in 4096-entry (16 KiB) chunks.
        const ENTRIES_PER_CHUNK: usize = 4096;
        let mut chunk_buf = vec![0u8; ENTRIES_PER_CHUNK * 4];
        let mut idx = 0usize;
        while idx < count {
            let take = (count - idx).min(ENTRIES_PER_CHUNK);
            let slice = &mut chunk_buf[..take * 4];
            self.read_exact_at(
                slice,
                self.inner.off32_table_offset + (idx as u64) * 4,
            )?;
            for i in 0..take {
                let raw = u32::from_be_bytes([
                    slice[i * 4],
                    slice[i * 4 + 1],
                    slice[i * 4 + 2],
                    slice[i * 4 + 3],
                ]);
                let entry_off = if raw & 0x8000_0000 == 0 {
                    raw as u64
                } else {
                    let large_idx = (raw & 0x7fff_ffff) as u64;
                    if large_idx >= self.inner.large_offset_count {
                        return Err(Error::Corrupt(format!(
                            "pack index large offset index {} out of bounds",
                            large_idx
                        )));
                    }
                    let mut raw64 = [0u8; 8];
                    self.read_exact_at(&mut raw64, self.inner.off64_table_offset + large_idx * 8)?;
                    u64::from_be_bytes(raw64)
                };
                if entry_off == offset {
                    return self.crc32_at((idx + i) as u32);
                }
            }
            idx += take;
        }

        Err(Error::NotFound(format!(
            "no pack index entry for offset {}",
            offset
        )))
    }

    /// Finds every object id in this index matching `hex_prefix` (case-insensitive, 1..=40 hex chars).
    pub fn find_prefix(&self, hex_prefix: &str) -> Result<Vec<ObjectId>> {
        let p = hex_prefix.as_bytes();
        if p.is_empty() || p.len() > 40 {
            return Ok(Vec::new());
        }

        // Parse hex nibbles into lower and upper bound 20-byte keys.
        let mut lo_key = [0u8; 20];
        let mut hi_key = [0xffu8; 20];
        for (i, &c) in p.iter().enumerate() {
            let Some(nib) = hex_nibble(c) else {
                return Ok(Vec::new());
            };
            let byte_idx = i / 2;
            if i % 2 == 0 {
                lo_key[byte_idx] = nib << 4;
                hi_key[byte_idx] = (nib << 4) | 0x0f;
            } else {
                lo_key[byte_idx] |= nib;
                hi_key[byte_idx] = (hi_key[byte_idx] & 0xf0) | nib;
            }
        }

        // Narrow initial search range via the fanout table.
        let fanout_lo = if lo_key[0] == 0 {
            0
        } else {
            self.inner.fanout[(lo_key[0] - 1) as usize]
        };
        let fanout_hi = self.inner.fanout[hi_key[0] as usize];
        if fanout_lo >= fanout_hi {
            return Ok(Vec::new());
        }

        // Binary-search lower bound for `lo_key`.
        let mut lo = fanout_lo;
        let mut hi = fanout_hi;
        let mut oid_buf = [0u8; 20];
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            self.read_exact_at(&mut oid_buf, IDX_OIDS_OFFSET + (mid as u64) * 20)?;
            if oid_buf < lo_key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        let mut matches = Vec::new();
        let mut cur = lo;
        while cur < fanout_hi {
            self.read_exact_at(&mut oid_buf, IDX_OIDS_OFFSET + (cur as u64) * 20)?;
            if oid_buf > hi_key {
                break;
            }
            let id = ObjectId::from_bytes(oid_buf);
            if id.starts_with_hex(hex_prefix) {
                matches.push(id);
            }
            cur += 1;
        }
        Ok(matches)
    }

    /// Streams the entire `.idx` file and verifies its trailing SHA-1 checksum (and sorted OID
    /// monotonicity). Intended for `fsck` and `index-pack --verify`, not hot-path lookups.
    pub fn verify_checksum(&self) -> Result<()> {
        let hashed_len = self.inner.file_len - 20;
        let mut hasher = Sha1::new();
        let mut buf = vec![0u8; STREAM_CHUNK_SIZE];
        let mut off = 0u64;
        while off < hashed_len {
            let take = ((hashed_len - off) as usize).min(buf.len());
            self.read_exact_at(&mut buf[..take], off)?;
            hasher.update(&buf[..take]);
            off += take as u64;
        }
        let computed = hasher.finish();
        if computed != self.inner.idx_checksum {
            return Err(Error::Corrupt(format!(
                "pack index {} checksum mismatch: expected {}, computed {}",
                self.inner.path.display(),
                ObjectId::from_bytes(self.inner.idx_checksum),
                ObjectId::from_bytes(computed)
            )));
        }

        // Also validate strict sorted OID ordering and fanout consistency.
        let mut prev_oid: Option<[u8; 20]> = None;
        let mut counts = [0u32; 256];
        let total = self.inner.object_count as usize;
        const OIDS_PER_CHUNK: usize = 512;
        let mut oid_chunk = vec![0u8; OIDS_PER_CHUNK * 20];
        let mut idx = 0usize;
        while idx < total {
            let take = (total - idx).min(OIDS_PER_CHUNK);
            self.read_exact_at(
                &mut oid_chunk[..take * 20],
                IDX_OIDS_OFFSET + (idx as u64) * 20,
            )?;
            for i in 0..take {
                let mut cur = [0u8; 20];
                cur.copy_from_slice(&oid_chunk[i * 20..(i + 1) * 20]);
                if let Some(prev) = prev_oid {
                    if cur <= prev {
                        return Err(Error::Corrupt(format!(
                            "pack index {} OIDs are not strictly sorted at position {}",
                            self.inner.path.display(),
                            idx + i
                        )));
                    }
                }
                counts[cur[0] as usize] += 1;
                prev_oid = Some(cur);
            }
            idx += take;
        }

        let mut cumulative = 0u32;
        for b in 0..256 {
            cumulative += counts[b];
            if cumulative != self.inner.fanout[b] {
                return Err(Error::Corrupt(format!(
                    "pack index {} fanout mismatch at bucket {}: expected {}, got {}",
                    self.inner.path.display(),
                    b,
                    cumulative,
                    self.inner.fanout[b]
                )));
            }
        }

        Ok(())
    }
}

#[inline]
fn hex_nibble(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

// ============================================================================
// Bounded LRU DeltaBaseCache
// ============================================================================

/// Cache key identifying a reconstructed object inside a pack (by offset) or external base (by OID).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum CacheKey {
    Offset(u64),
    Ref(ObjectId),
}

struct CacheEntry {
    kind: ObjectKind,
    data: Arc<[u8]>,
    gen: u64,
}

/// Bounded LRU cache for reconstructed delta bases.
///
/// Enforces strict caps on total cached bytes (`max_bytes`), entry count (`max_entries`), and
/// individual entry size (`max_entry_bytes`). Uses a generational queue so hits and evictions
/// are O(1) amortized with zero unsafe code.
struct DeltaBaseCache {
    max_bytes: usize,
    max_entries: usize,
    max_entry_bytes: usize,
    total_bytes: usize,
    next_gen: u64,
    map: HashMap<CacheKey, CacheEntry>,
    lru: VecDeque<(CacheKey, u64)>,
}

impl DeltaBaseCache {
    fn new(max_bytes: usize, max_entries: usize, max_entry_bytes: usize) -> Self {
        DeltaBaseCache {
            max_bytes,
            max_entries,
            max_entry_bytes,
            total_bytes: 0,
            next_gen: 0,
            map: HashMap::new(),
            lru: VecDeque::new(),
        }
    }

    fn get(&mut self, key: CacheKey) -> Option<(ObjectKind, Arc<[u8]>)> {
        let entry = self.map.get_mut(&key)?;
        self.next_gen = self.next_gen.wrapping_add(1);
        let gen = self.next_gen;
        entry.gen = gen;
        let out = (entry.kind, Arc::clone(&entry.data));
        self.lru.push_back((key, gen));
        self.compact_lru_if_needed();
        Some(out)
    }

    fn insert(&mut self, key: CacheKey, kind: ObjectKind, data: Arc<[u8]>) {
        let size = data.len();
        if size > self.max_entry_bytes || size > self.max_bytes || self.max_entries == 0 {
            return;
        }

        if let Some(old) = self.map.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(old.data.len());
        }

        while self.total_bytes + size > self.max_bytes || self.map.len() >= self.max_entries {
            if !self.evict_one() {
                break;
            }
        }

        if self.total_bytes + size > self.max_bytes || self.map.len() >= self.max_entries {
            return;
        }

        self.next_gen = self.next_gen.wrapping_add(1);
        let gen = self.next_gen;
        self.total_bytes += size;
        self.map.insert(key, CacheEntry { kind, data, gen });
        self.lru.push_back((key, gen));
        self.compact_lru_if_needed();
    }

    fn evict_one(&mut self) -> bool {
        while let Some((key, gen)) = self.lru.pop_front() {
            if let Some(entry) = self.map.get(&key) {
                if entry.gen == gen {
                    if let Some(removed) = self.map.remove(&key) {
                        self.total_bytes = self.total_bytes.saturating_sub(removed.data.len());
                        return true;
                    }
                }
            }
        }
        false
    }

    fn compact_lru_if_needed(&mut self) {
        if self.lru.len() > self.max_entries * 4 + 64 {
            let map = &self.map;
            self.lru
                .retain(|(k, g)| map.get(k).is_some_and(|e| e.gen == *g));
        }
    }

    fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    fn len(&self) -> usize {
        self.map.len()
    }
}

// ============================================================================
// Pack entry header decoding
// ============================================================================

/// Decoded pack entry header (without inflating its payload).
#[derive(Clone, Debug, PartialEq, Eq)]
enum PackEntryKind {
    Base(ObjectKind),
    OfsDelta { base_offset: u64 },
    RefDelta { base_id: ObjectId },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PackEntryHeader {
    kind: PackEntryKind,
    inflated_size: u64,
    data_offset: u64,
}

// ============================================================================
// PackFile
// ============================================================================

struct PackFileInner {
    pack_path: PathBuf,
    file: File,
    file_len: u64,
    index: PackIndex,
    max_delta_depth: usize,
    delta_cache: Mutex<DeltaBaseCache>,
    bytes_read: AtomicU64,
}

impl fmt::Debug for PackFileInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackFile")
            .field("pack_path", &self.pack_path)
            .field("file_len", &self.file_len)
            .field("object_count", &self.index.object_count())
            .finish()
    }
}

/// A packfile paired with its `.idx` v2 index and a bounded LRU delta base cache.
#[derive(Clone, Debug)]
pub struct PackFile {
    inner: Arc<PackFileInner>,
}

impl PackFile {
    /// Opens `<stem>.pack` together with `<stem>.idx`, validating both headers and matching
    /// object counts.
    pub fn open(pack_path: &Path) -> Result<Self> {
        let idx_path = pack_path.with_extension("idx");
        let index = PackIndex::open(&idx_path)?;
        Self::open_with_index(pack_path, index)
    }

    /// Opens `<stem>.pack` using an already-opened [`PackIndex`].
    pub fn open_with_index(pack_path: &Path, index: PackIndex) -> Result<Self> {
        let file = File::open(pack_path)?;
        let file_len = file.metadata()?.len();

        let min_pack_len = PACK_HEADER_SIZE + PACK_TRAILER_SIZE;
        if file_len < min_pack_len {
            return Err(Error::Corrupt(format!(
                "packfile {} is too short ({} bytes)",
                pack_path.display(),
                file_len
            )));
        }

        let mut hdr = [0u8; 12];
        file.read_exact_at(&mut hdr, 0)?;

        if hdr[0..4] != PACK_MAGIC {
            return Err(Error::Corrupt(format!(
                "packfile {} has invalid magic",
                pack_path.display()
            )));
        }
        let version = u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        if version != PACK_VERSION {
            return Err(Error::Unsupported(format!(
                "packfile {} has unsupported version {}",
                pack_path.display(),
                version
            )));
        }
        let pack_obj_count = u32::from_be_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
        if pack_obj_count != index.object_count() {
            return Err(Error::Corrupt(format!(
                "packfile {} object count ({}) disagrees with index ({})",
                pack_path.display(),
                pack_obj_count,
                index.object_count()
            )));
        }

        Ok(PackFile {
            inner: Arc::new(PackFileInner {
                pack_path: pack_path.to_path_buf(),
                file,
                file_len,
                index,
                max_delta_depth: DEFAULT_MAX_DELTA_DEPTH,
                delta_cache: Mutex::new(DeltaBaseCache::new(
                    DELTA_CACHE_MAX_BYTES,
                    DELTA_CACHE_MAX_ENTRIES,
                    DELTA_CACHE_MAX_ENTRY_BYTES,
                )),
                bytes_read: AtomicU64::new(hdr.len() as u64),
            }),
        })
    }

    /// Path of the `.pack` file.
    pub fn pack_path(&self) -> &Path {
        &self.inner.pack_path
    }

    /// Companion index.
    pub fn index(&self) -> &PackIndex {
        &self.inner.index
    }

    /// Number of objects in the pack.
    pub fn object_count(&self) -> u32 {
        self.inner.index.object_count()
    }

    /// Pack file size in bytes.
    pub fn file_len(&self) -> u64 {
        self.inner.file_len
    }

    /// Total bytes read from this `.pack` file handle so far (useful for I/O auditing/tests).
    pub fn bytes_read(&self) -> u64 {
        self.inner.bytes_read.load(Ordering::Relaxed)
    }

    /// Resets the recorded `.pack` read-byte counter.
    pub fn reset_bytes_read(&self) {
        self.inner.bytes_read.store(0, Ordering::Relaxed);
    }

    /// Current byte occupancy of the bounded LRU delta base cache.
    pub fn delta_cache_bytes(&self) -> usize {
        self.inner
            .delta_cache
            .lock()
            .expect("delta cache lock poisoned")
            .total_bytes()
    }

    /// Current number of cached entries in the bounded LRU delta base cache.
    pub fn delta_cache_entries(&self) -> usize {
        self.inner
            .delta_cache
            .lock()
            .expect("delta cache lock poisoned")
            .len()
    }

    /// Reads up to `buf.len()` bytes starting at `offset` within the pack data region
    /// (excluding the 20-byte trailing SHA-1 checksum).
    fn read_pack_slice(&self, offset: u64, buf: &mut [u8]) -> Result<usize> {
        let data_end = self.inner.file_len - PACK_TRAILER_SIZE;
        if offset >= data_end {
            return Ok(0);
        }
        let avail = (data_end - offset).min(buf.len() as u64) as usize;
        self.inner
            .file
            .read_exact_at(&mut buf[..avail], offset)
            .map_err(|e| {
                if e.kind() == io::ErrorKind::UnexpectedEof {
                    Error::Corrupt(format!(
                        "unexpected EOF reading packfile {} at offset {}",
                        self.inner.pack_path.display(),
                        offset
                    ))
                } else {
                    Error::Io(e)
                }
            })?;
        self.inner
            .bytes_read
            .fetch_add(avail as u64, Ordering::Relaxed);
        Ok(avail)
    }

    /// Decodes the variable-length pack entry header at `offset` (including `OFS_DELTA` biased
    /// negative offset or `REF_DELTA` 20-byte base OID). Performs zero zlib inflation.
    fn decode_entry_header(&self, offset: u64) -> Result<PackEntryHeader> {
        let data_end = self.inner.file_len - PACK_TRAILER_SIZE;
        if offset < PACK_HEADER_SIZE || offset >= data_end {
            return Err(Error::Corrupt(format!(
                "pack entry offset {} out of range [{}..{}) in {}",
                offset,
                PACK_HEADER_SIZE,
                data_end,
                self.inner.pack_path.display()
            )));
        }

        let mut buf = [0u8; ENTRY_HEADER_READ_BUF];
        let n = self.read_pack_slice(offset, &mut buf)?;
        if n == 0 {
            return Err(Error::Corrupt(format!(
                "truncated pack entry header at offset {}",
                offset
            )));
        }

        let first = buf[0];
        let obj_type = (first >> 4) & 0x07;
        let mut size: u64 = (first & 0x0f) as u64;
        let mut shift: u32 = 4;
        let mut pos = 1usize;
        let mut cont = first & 0x80 != 0;

        while cont {
            if pos >= n {
                return Err(Error::Corrupt(format!(
                    "truncated pack entry size varint at offset {}",
                    offset
                )));
            }
            let b = buf[pos];
            pos += 1;
            let low = (b & 0x7f) as u64;
            if shift >= 64 || (shift == 63 && low > 1) {
                return Err(Error::Corrupt(format!(
                    "pack entry size varint overflow at offset {}",
                    offset
                )));
            }
            size |= low << shift;
            shift += 7;
            cont = b & 0x80 != 0;
        }

        let kind = match obj_type {
            OBJ_COMMIT => PackEntryKind::Base(ObjectKind::Commit),
            OBJ_TREE => PackEntryKind::Base(ObjectKind::Tree),
            OBJ_BLOB => PackEntryKind::Base(ObjectKind::Blob),
            OBJ_TAG => PackEntryKind::Base(ObjectKind::Tag),
            OBJ_OFS_DELTA => {
                // Git's biased big-endian base-128 negative offset encoding:
                //   c = buf[pos++]; val = c & 0x7f;
                //   while (c & 0x80) { val += 1; c = buf[pos++]; val = (val << 7) | (c & 0x7f); }
                if pos >= n {
                    return Err(Error::Corrupt(format!(
                        "truncated OFS_DELTA offset at pack offset {}",
                        offset
                    )));
                }
                let mut c = buf[pos];
                pos += 1;
                let mut neg_off: u64 = (c & 0x7f) as u64;
                while c & 0x80 != 0 {
                    if pos >= n {
                        return Err(Error::Corrupt(format!(
                            "truncated OFS_DELTA offset varint at pack offset {}",
                            offset
                        )));
                    }
                    neg_off = neg_off
                        .checked_add(1)
                        .and_then(|v| v.checked_shl(7))
                        .ok_or_else(|| {
                            Error::Corrupt(format!(
                                "OFS_DELTA negative offset overflow at pack offset {}",
                                offset
                            ))
                        })?;
                    c = buf[pos];
                    pos += 1;
                    neg_off |= (c & 0x7f) as u64;
                }
                if neg_off == 0 || neg_off > offset - PACK_HEADER_SIZE {
                    return Err(Error::Corrupt(format!(
                        "invalid OFS_DELTA negative offset {} at pack offset {}",
                        neg_off, offset
                    )));
                }
                PackEntryKind::OfsDelta {
                    base_offset: offset - neg_off,
                }
            }
            OBJ_REF_DELTA => {
                if pos + 20 > n {
                    return Err(Error::Corrupt(format!(
                        "truncated REF_DELTA base OID at pack offset {}",
                        offset
                    )));
                }
                let mut oid_bytes = [0u8; 20];
                oid_bytes.copy_from_slice(&buf[pos..pos + 20]);
                pos += 20;
                PackEntryKind::RefDelta {
                    base_id: ObjectId::from_bytes(oid_bytes),
                }
            }
            other => {
                return Err(Error::Corrupt(format!(
                    "invalid pack entry type {} at offset {}",
                    other, offset
                )));
            }
        };

        Ok(PackEntryHeader {
            kind,
            inflated_size: size,
            data_offset: offset + pos as u64,
        })
    }

    /// Streams and inflates the zlib entry payload starting at `data_offset`, verifying that
    /// the inflated byte count matches `expected_size`.
    fn inflate_entry_payload(&self, data_offset: u64, expected_size: u64) -> Result<Vec<u8>> {
        let expected_usize = usize::try_from(expected_size).map_err(|_| {
            Error::Corrupt(format!(
                "pack entry inflated size {} exceeds platform usize",
                expected_size
            ))
        })?;
        let mut out = Vec::with_capacity(expected_usize.min(MAX_INITIAL_RESERVE));
        let mut inflate = InflateStream::new();
        let mut chunk = [0u8; STREAM_CHUNK_SIZE];
        let mut cur_off = data_offset;

        loop {
            let n = self.read_pack_slice(cur_off, &mut chunk)?;
            if n == 0 {
                return Err(Error::Corrupt(format!(
                    "truncated zlib stream at pack offset {} in {}",
                    data_offset,
                    self.inner.pack_path.display()
                )));
            }
            let consumed = inflate.update_into(&chunk[..n], &mut out).map_err(|e| {
                Error::Corrupt(format!(
                    "corrupt zlib stream at pack offset {} in {}: {}",
                    data_offset,
                    self.inner.pack_path.display(),
                    e
                ))
            })?;
            cur_off += consumed as u64;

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
                    "stalled zlib stream at pack offset {} in {}",
                    data_offset,
                    self.inner.pack_path.display()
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

    /// Inflates only enough leading bytes of a delta entry to decode `DeltaHeader::result_size`.
    fn inflate_delta_result_size(&self, data_offset: u64, expected_delta_size: u64) -> Result<u64> {
        let mut inflate = InflateStream::new();
        let mut chunk = [0u8; HEADER_STREAM_CHUNK];
        let mut prefix = Vec::with_capacity(64);
        let mut cur_off = data_offset;

        loop {
            let n = self.read_pack_slice(cur_off, &mut chunk)?;
            if n == 0 {
                return Err(Error::Corrupt(format!(
                    "truncated delta stream header at pack offset {}",
                    data_offset
                )));
            }
            let mut offset_in_chunk = 0usize;
            while offset_in_chunk < n {
                let end = (offset_in_chunk + HEADER_INFLATE_SLICE).min(n);
                let sub = &chunk[offset_in_chunk..end];
                let consumed = inflate.update_into(sub, &mut prefix).map_err(|e| {
                    Error::Corrupt(format!(
                        "corrupt delta zlib stream at pack offset {}: {}",
                        data_offset, e
                    ))
                })?;
                offset_in_chunk += consumed;

                // Try parsing the two varints as soon as we have at least 2 bytes.
                if prefix.len() >= 2 {
                    if let Ok(hdr) = parse_delta_header(&prefix) {
                        return Ok(hdr.result_size);
                    }
                    // Two u64 varints can be at most 20 bytes total.
                    if prefix.len() >= 20 {
                        // Force error propagation from parse_delta_header.
                        let hdr = parse_delta_header(&prefix)?;
                        return Ok(hdr.result_size);
                    }
                }

                if inflate.is_finished() {
                    if (prefix.len() as u64) != expected_delta_size {
                        return Err(Error::Corrupt(format!(
                            "delta entry at offset {} inflated to {} bytes, expected {}",
                            data_offset,
                            prefix.len(),
                            expected_delta_size
                        )));
                    }
                    let hdr = parse_delta_header(&prefix)?;
                    return Ok(hdr.result_size);
                }

                if consumed == 0 {
                    return Err(Error::Corrupt(format!(
                        "stalled delta zlib stream at pack offset {}",
                        data_offset
                    )));
                }
            }
            cur_off += offset_in_chunk as u64;
        }
    }

    /// Reads the object stored at `offset`, resolving `OFS_DELTA`/`REF_DELTA` chains iteratively
    /// with a bounded LRU cache. Only the bytes of the requested chain are read from disk.
    pub fn read_at(&self, offset: u64) -> Result<(ObjectKind, Vec<u8>)> {
        self.read_at_with_resolver(offset, &|id| Err(Error::NotFound(id.to_hex())))
    }

    /// Reads the object stored at `offset`, using `external_resolver` to locate any `REF_DELTA`
    /// base OID that does not live inside this pack (e.g. thin packs or cross-pack deltas).
    pub fn read_at_with_resolver(
        &self,
        offset: u64,
        external_resolver: &dyn Fn(&ObjectId) -> Result<(ObjectKind, Vec<u8>)>,
    ) -> Result<(ObjectKind, Vec<u8>)> {
        // Fast path: check delta cache first for this exact offset.
        if let Some((kind, cached)) = self
            .inner
            .delta_cache
            .lock()
            .expect("delta cache lock poisoned")
            .get(CacheKey::Offset(offset))
        {
            return Ok((kind, cached.to_vec()));
        }

        // Phase 1: Walk down the delta chain iteratively recording only lightweight descriptors
        // (pack offset + data_offset + declared delta size), NOT inflating any delta payloads yet.
        // Stop immediately when we hit a base entry, a cached ancestor, or an external REF_DELTA.
        struct DeltaStep {
            entry_offset: u64,
            data_offset: u64,
            delta_size: u64,
        }

        let mut chain: Vec<DeltaStep> = Vec::new();
        let mut visited_offsets: HashSet<u64> = HashSet::new();
        let mut visited_refs: HashSet<ObjectId> = HashSet::new();
        let mut cur_offset = offset;

        let (base_kind, mut current_buf): (ObjectKind, Vec<u8>) = loop {
            if !visited_offsets.insert(cur_offset) {
                return Err(Error::DeltaChain(format!(
                    "delta cycle detected at pack offset {} in {}",
                    cur_offset,
                    self.inner.pack_path.display()
                )));
            }

            if chain.len() > self.inner.max_delta_depth {
                return Err(Error::DeltaChain(format!(
                    "delta chain depth exceeds maximum ({}) at pack offset {} in {}",
                    self.inner.max_delta_depth,
                    cur_offset,
                    self.inner.pack_path.display()
                )));
            }

            // Check bounded LRU cache at every ancestor step (except initial offset, already checked).
            if !chain.is_empty() {
                if let Some((kind, cached)) = self
                    .inner
                    .delta_cache
                    .lock()
                    .expect("delta cache lock poisoned")
                    .get(CacheKey::Offset(cur_offset))
                {
                    break (kind, cached.to_vec());
                }
            }

            let hdr = self.decode_entry_header(cur_offset)?;
            match hdr.kind {
                PackEntryKind::Base(kind) => {
                    let data = self.inflate_entry_payload(hdr.data_offset, hdr.inflated_size)?;
                    // Cache base if this lookup walked a delta chain (so sibling deltas hit cache).
                    if !chain.is_empty() && data.len() <= DELTA_CACHE_MAX_ENTRY_BYTES {
                        let shared: Arc<[u8]> = Arc::from(data.as_slice());
                        self.inner
                            .delta_cache
                            .lock()
                            .expect("delta cache lock poisoned")
                            .insert(CacheKey::Offset(cur_offset), kind, shared);
                    }
                    break (kind, data);
                }
                PackEntryKind::OfsDelta { base_offset } => {
                    chain.push(DeltaStep {
                        entry_offset: cur_offset,
                        data_offset: hdr.data_offset,
                        delta_size: hdr.inflated_size,
                    });
                    cur_offset = base_offset;
                }
                PackEntryKind::RefDelta { base_id } => {
                    if !visited_refs.insert(base_id) {
                        return Err(Error::DeltaChain(format!(
                            "REF_DELTA cycle detected on base {} in {}",
                            base_id,
                            self.inner.pack_path.display()
                        )));
                    }
                    chain.push(DeltaStep {
                        entry_offset: cur_offset,
                        data_offset: hdr.data_offset,
                        delta_size: hdr.inflated_size,
                    });
                    if let Some(base_off) = self.inner.index.offset_of(&base_id)? {
                        cur_offset = base_off;
                    } else {
                        // External base (thin pack / cross-pack REF_DELTA): check REF cache first.
                        if let Some((kind, cached)) = self
                            .inner
                            .delta_cache
                            .lock()
                            .expect("delta cache lock poisoned")
                            .get(CacheKey::Ref(base_id))
                        {
                            break (kind, cached.to_vec());
                        }
                        let (kind, data) = external_resolver(&base_id)?;
                        if data.len() <= DELTA_CACHE_MAX_ENTRY_BYTES {
                            let shared: Arc<[u8]> = Arc::from(data.as_slice());
                            self.inner
                                .delta_cache
                                .lock()
                                .expect("delta cache lock poisoned")
                                .insert(CacheKey::Ref(base_id), kind, shared);
                        }
                        break (kind, data);
                    }
                }
            }
        };

        // Phase 2: Apply deltas iteratively from base -> target, inflating one delta at a time
        // and immediately dropping the previous object buffer so at most ~2 object buffers exist
        // in memory simultaneously regardless of chain depth.
        for step in chain.into_iter().rev() {
            let delta_bytes = self.inflate_entry_payload(step.data_offset, step.delta_size)?;
            let next_buf = apply_delta(&current_buf, &delta_bytes)?;
            drop(delta_bytes);
            current_buf = next_buf;

            if current_buf.len() <= DELTA_CACHE_MAX_ENTRY_BYTES {
                let shared: Arc<[u8]> = Arc::from(current_buf.as_slice());
                self.inner
                    .delta_cache
                    .lock()
                    .expect("delta cache lock poisoned")
                    .insert(CacheKey::Offset(step.entry_offset), base_kind, shared);
            }
        }

        Ok((base_kind, current_buf))
    }

    /// Reads the object with the given id, if present in this pack.
    pub fn read(&self, id: &ObjectId) -> Result<Option<(ObjectKind, Vec<u8>)>> {
        match self.inner.index.offset_of(id)? {
            Some(off) => Ok(Some(self.read_at(off)?)),
            None => Ok(None),
        }
    }

    /// Reads the object with `id` using `external_resolver` for any external `REF_DELTA` base.
    pub fn read_with_resolver(
        &self,
        id: &ObjectId,
        external_resolver: &dyn Fn(&ObjectId) -> Result<(ObjectKind, Vec<u8>)>,
    ) -> Result<Option<(ObjectKind, Vec<u8>)>> {
        match self.inner.index.offset_of(id)? {
            Some(off) => Ok(Some(self.read_at_with_resolver(off, external_resolver)?)),
            None => Ok(None),
        }
    }

    /// Reads only the object header (kind + inflated size) at `offset`.
    ///
    /// For non-delta entries this reads only the entry header bytes (zero zlib inflation).
    /// For delta entries it inflates only the leading delta varints to extract `result_size`
    /// and walks base headers without inflating any base payloads.
    pub fn read_header_at(&self, offset: u64) -> Result<(ObjectKind, u64)> {
        self.read_header_at_with_resolver(offset, &|id| Err(Error::NotFound(id.to_hex())))
    }

    /// Reads only `(ObjectKind, inflated_size)` at `offset`, consulting `external_header_resolver`
    /// if a `REF_DELTA` base lives outside this pack.
    pub fn read_header_at_with_resolver(
        &self,
        offset: u64,
        external_header_resolver: &dyn Fn(&ObjectId) -> Result<(ObjectKind, u64)>,
    ) -> Result<(ObjectKind, u64)> {
        let first_hdr = self.decode_entry_header(offset)?;
        match first_hdr.kind {
            PackEntryKind::Base(kind) => Ok((kind, first_hdr.inflated_size)),
            PackEntryKind::OfsDelta { base_offset } => {
                let result_size =
                    self.inflate_delta_result_size(first_hdr.data_offset, first_hdr.inflated_size)?;
                let kind = self.resolve_kind_chain(
                    offset,
                    base_offset,
                    None,
                    external_header_resolver,
                )?;
                Ok((kind, result_size))
            }
            PackEntryKind::RefDelta { base_id } => {
                let result_size =
                    self.inflate_delta_result_size(first_hdr.data_offset, first_hdr.inflated_size)?;
                let kind = self.resolve_kind_chain(
                    offset,
                    0,
                    Some(base_id),
                    external_header_resolver,
                )?;
                Ok((kind, result_size))
            }
        }
    }

    /// Walks delta entry headers (with zero base payload inflation) to determine the base
    /// `ObjectKind`, enforcing cycle detection and max chain depth.
    fn resolve_kind_chain(
        &self,
        start_offset: u64,
        initial_base_offset: u64,
        initial_ref: Option<ObjectId>,
        external_header_resolver: &dyn Fn(&ObjectId) -> Result<(ObjectKind, u64)>,
    ) -> Result<ObjectKind> {
        let mut visited_offsets = HashSet::new();
        visited_offsets.insert(start_offset);
        let mut visited_refs = HashSet::new();
        let mut depth = 1usize;

        let mut cur_offset = if let Some(base_id) = initial_ref {
            visited_refs.insert(base_id);
            match self.inner.index.offset_of(&base_id)? {
                Some(off) => off,
                None => return Ok(external_header_resolver(&base_id)?.0),
            }
        } else {
            initial_base_offset
        };

        loop {
            if !visited_offsets.insert(cur_offset) {
                return Err(Error::DeltaChain(format!(
                    "delta cycle detected while reading header at offset {}",
                    cur_offset
                )));
            }
            if depth > self.inner.max_delta_depth {
                return Err(Error::DeltaChain(format!(
                    "delta chain depth exceeds maximum ({}) while reading header at offset {}",
                    self.inner.max_delta_depth, cur_offset
                )));
            }

            // Cache hit gives us the kind immediately without even reading disk.
            if let Some((kind, _)) = self
                .inner
                .delta_cache
                .lock()
                .expect("delta cache lock poisoned")
                .get(CacheKey::Offset(cur_offset))
            {
                return Ok(kind);
            }

            let hdr = self.decode_entry_header(cur_offset)?;
            match hdr.kind {
                PackEntryKind::Base(kind) => return Ok(kind),
                PackEntryKind::OfsDelta { base_offset } => {
                    depth += 1;
                    cur_offset = base_offset;
                }
                PackEntryKind::RefDelta { base_id } => {
                    if !visited_refs.insert(base_id) {
                        return Err(Error::DeltaChain(format!(
                            "REF_DELTA cycle detected on base {} while reading header",
                            base_id
                        )));
                    }
                    depth += 1;
                    match self.inner.index.offset_of(&base_id)? {
                        Some(off) => cur_offset = off,
                        None => return Ok(external_header_resolver(&base_id)?.0),
                    }
                }
            }
        }
    }

    /// Reads only `(ObjectKind, inflated_size)` for `id`, if present in this pack.
    pub fn read_header(&self, id: &ObjectId) -> Result<Option<(ObjectKind, u64)>> {
        match self.inner.index.offset_of(id)? {
            Some(off) => Ok(Some(self.read_header_at(off)?)),
            None => Ok(None),
        }
    }

    /// Reads only `(ObjectKind, inflated_size)` for `id` with an external base header resolver.
    pub fn read_header_with_resolver(
        &self,
        id: &ObjectId,
        external_header_resolver: &dyn Fn(&ObjectId) -> Result<(ObjectKind, u64)>,
    ) -> Result<Option<(ObjectKind, u64)>> {
        match self.inner.index.offset_of(id)? {
            Some(off) => Ok(Some(
                self.read_header_at_with_resolver(off, external_header_resolver)?,
            )),
            None => Ok(None),
        }
    }

    /// Iterates every object in pack-offset order (ascending byte offset in `.pack`) without
    /// buffering object payloads.
    pub fn iter(&self) -> PackObjectIter {
        let count = self.object_count();
        let mut entries: Vec<(u64, u32)> = Vec::with_capacity(count as usize);
        let mut init_error: Option<Error> = None;

        for idx in 0..count {
            match self.inner.index.offset_at(idx) {
                Ok(off) => entries.push((off, idx)),
                Err(e) => {
                    init_error = Some(e);
                    break;
                }
            }
        }
        entries.sort_unstable_by_key(|&(off, _)| off);

        PackObjectIter {
            pack: self.clone(),
            entries: Arc::from(entries),
            cursor: 0,
            init_error: init_error.map(|e| e.to_string()),
        }
    }
}

/// Iterator over pack entries in ascending pack-offset order.
///
/// Only stores lightweight `(offset, index_pos)` pairs (12 bytes per object) and inflates each
/// object lazily on `next()`.
#[derive(Clone)]
pub struct PackObjectIter {
    pack: PackFile,
    entries: Arc<[(u64, u32)]>,
    cursor: usize,
    init_error: Option<String>,
}

impl fmt::Debug for PackObjectIter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackObjectIter")
            .field("cursor", &self.cursor)
            .field("total", &self.entries.len())
            .finish()
    }
}

impl Iterator for PackObjectIter {
    type Item = Result<(ObjectId, ObjectKind, Vec<u8>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(msg) = self.init_error.take() {
            return Some(Err(Error::Corrupt(msg)));
        }
        if self.cursor >= self.entries.len() {
            return None;
        }
        let (off, idx_pos) = self.entries[self.cursor];
        self.cursor += 1;
        Some((|| {
            let id = self.pack.index().id_at(idx_pos)?;
            let (kind, data) = self.pack.read_at(off)?;
            Ok((id, kind, data))
        })())
    }
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::*;
    use rgit_hash_zlib::{crc32, deflate_zlib, sha1, CompressionLevel};
    use std::fs;
    use std::sync::atomic::AtomicU64;

    pub struct TempDir {
        pub path: PathBuf,
    }

    impl TempDir {
        pub fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "rgit_pack_test_{}_{}_{}",
                label,
                std::process::id(),
                seq
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            TempDir { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    pub enum RawPackEntry {
        Base {
            kind: ObjectKind,
            payload: Vec<u8>,
        },
        OfsDelta {
            id: ObjectId,
            base_index: usize,
            delta: Vec<u8>,
        },
        RefDelta {
            id: ObjectId,
            base_id: ObjectId,
            delta: Vec<u8>,
        },
    }

    pub fn encode_pack_entry_header(obj_type: u8, mut size: u64, out: &mut Vec<u8>) {
        let mut byte = ((obj_type & 0x07) << 4) | ((size & 0x0f) as u8);
        size >>= 4;
        while size > 0 {
            out.push(byte | 0x80);
            byte = (size & 0x7f) as u8;
            size >>= 7;
        }
        out.push(byte);
    }

    pub fn encode_ofs_delta_distance(mut dist: u64, out: &mut Vec<u8>) {
        let mut bytes = Vec::new();
        bytes.push((dist & 0x7f) as u8);
        dist >>= 7;
        while dist > 0 {
            dist -= 1;
            bytes.push(((dist & 0x7f) as u8) | 0x80);
            dist >>= 7;
        }
        bytes.reverse();
        out.extend_from_slice(&bytes);
    }

    /// Writes a real Git v2 `.pack` and `.idx` pair into `dir` with stem `stem`, returning
    /// `(pack_path, idx_path, offsets_in_entry_order)`.
    pub fn write_pack_and_idx(
        dir: &Path,
        stem: &str,
        entries: &[RawPackEntry],
        level: CompressionLevel,
    ) -> (PathBuf, PathBuf, Vec<(ObjectId, u64, u32)>) {
        fs::create_dir_all(dir).expect("create pack dir");
        let mut pack = Vec::new();
        pack.extend_from_slice(&PACK_MAGIC);
        pack.extend_from_slice(&PACK_VERSION.to_be_bytes());
        pack.extend_from_slice(&(entries.len() as u32).to_be_bytes());

        let mut recorded: Vec<(ObjectId, u64, u32)> = Vec::with_capacity(entries.len());

        for entry in entries {
            let offset = pack.len() as u64;
            let entry_start = pack.len();
            let id = match entry {
                RawPackEntry::Base { kind, payload } => {
                    let obj_type = match kind {
                        ObjectKind::Commit => OBJ_COMMIT,
                        ObjectKind::Tree => OBJ_TREE,
                        ObjectKind::Blob => OBJ_BLOB,
                        ObjectKind::Tag => OBJ_TAG,
                    };
                    encode_pack_entry_header(obj_type, payload.len() as u64, &mut pack);
                    let compressed = deflate_zlib(payload, level).expect("deflate base");
                    pack.extend_from_slice(&compressed);
                    rgit_object::hash_object(*kind, payload)
                }
                RawPackEntry::OfsDelta {
                    id,
                    base_index,
                    delta,
                } => {
                    let base_off = recorded[*base_index].1;
                    let dist = offset - base_off;
                    encode_pack_entry_header(OBJ_OFS_DELTA, delta.len() as u64, &mut pack);
                    encode_ofs_delta_distance(dist, &mut pack);
                    let compressed = deflate_zlib(delta, level).expect("deflate ofs delta");
                    pack.extend_from_slice(&compressed);
                    *id
                }
                RawPackEntry::RefDelta { id, base_id, delta } => {
                    encode_pack_entry_header(OBJ_REF_DELTA, delta.len() as u64, &mut pack);
                    pack.extend_from_slice(base_id.as_bytes());
                    let compressed = deflate_zlib(delta, level).expect("deflate ref delta");
                    pack.extend_from_slice(&compressed);
                    *id
                }
            };
            let entry_crc = crc32(&pack[entry_start..]);
            recorded.push((id, offset, entry_crc));
        }

        let pack_sha1 = sha1(&pack);
        pack.extend_from_slice(&pack_sha1);

        let idx = build_idx_v2(&recorded, pack_sha1, false);

        let pack_path = dir.join(format!("{}.pack", stem));
        let idx_path = dir.join(format!("{}.idx", stem));
        fs::write(&pack_path, &pack).expect("write pack");
        fs::write(&idx_path, &idx).expect("write idx");
        (pack_path, idx_path, recorded)
    }

    pub fn build_idx_v2(
        entries: &[(ObjectId, u64, u32)],
        pack_checksum: [u8; 20],
        force_large_offsets: bool,
    ) -> Vec<u8> {
        let mut sorted = entries.to_vec();
        sorted.sort_by_key(|(id, _, _)| *id);

        let mut idx = Vec::new();
        idx.extend_from_slice(&IDX_V2_MAGIC);
        idx.extend_from_slice(&IDX_V2_VERSION.to_be_bytes());

        let mut fanout = [0u32; 256];
        for (id, _, _) in &sorted {
            fanout[id.as_bytes()[0] as usize] += 1;
        }
        let mut running = 0u32;
        for slot in &mut fanout {
            running += *slot;
            *slot = running;
            idx.extend_from_slice(&slot.to_be_bytes());
        }

        for (id, _, _) in &sorted {
            idx.extend_from_slice(id.as_bytes());
        }
        for (_, _, entry_crc) in &sorted {
            idx.extend_from_slice(&entry_crc.to_be_bytes());
        }

        let mut large_offsets: Vec<u64> = Vec::new();
        for (_, off, _) in &sorted {
            if force_large_offsets || *off >= 0x8000_0000 {
                let large_idx = large_offsets.len() as u32;
                large_offsets.push(*off);
                idx.extend_from_slice(&(0x8000_0000u32 | large_idx).to_be_bytes());
            } else {
                idx.extend_from_slice(&(*off as u32).to_be_bytes());
            }
        }
        for off64 in large_offsets {
            idx.extend_from_slice(&off64.to_be_bytes());
        }

        idx.extend_from_slice(&pack_checksum);
        let idx_sha1 = sha1(&idx);
        idx.extend_from_slice(&idx_sha1);
        idx
    }
}

#[cfg(test)]
mod tests {
    use super::test_helpers::*;
    use super::*;
    use crate::delta::create_delta;
    use rgit_hash_zlib::{deflate_zlib, sha1, CompressionLevel};
    use std::fs;

    #[test]
    fn pack_index_lookup_crc_prefix_large_offsets_and_verify() {
        let tmp = TempDir::new("idx_basics");

        let payloads: Vec<(ObjectKind, Vec<u8>)> = vec![
            (ObjectKind::Blob, b"alpha blob".to_vec()),
            (ObjectKind::Blob, b"beta blob content".to_vec()),
            (ObjectKind::Tree, b"".to_vec()),
            (
                ObjectKind::Commit,
                b"tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904\nauthor A <a@b> 1 +0000\ncommitter A <a@b> 1 +0000\n\nmsg\n".to_vec(),
            ),
        ];
        let raw_entries: Vec<RawPackEntry> = payloads
            .iter()
            .map(|(k, p)| RawPackEntry::Base {
                kind: *k,
                payload: p.clone(),
            })
            .collect();

        let (pack_path, idx_path, recorded) = write_pack_and_idx(
            &tmp.path,
            "pack-test",
            &raw_entries,
            CompressionLevel::Default,
        );

        let idx = PackIndex::open(&idx_path).expect("open idx");
        assert_eq!(idx.path(), idx_path.as_path());
        assert_eq!(idx.object_count(), recorded.len() as u32);
        idx.verify_checksum().expect("verify checksum");

        // Verify pack checksum matches trailing 20 bytes of .pack.
        let pack_raw = fs::read(&pack_path).unwrap();
        assert_eq!(&idx.pack_checksum()[..], &pack_raw[pack_raw.len() - 20..]);

        // Verify offset_of, contains, crc32_of, id_at, crc32_at, find_prefix.
        for (id, expected_off, expected_crc) in &recorded {
            assert!(idx.contains(id).unwrap());
            assert_eq!(idx.offset_of(id).unwrap(), Some(*expected_off));
            assert_eq!(idx.crc32_of(*expected_off).unwrap(), *expected_crc);

            let pos = idx.position_of(id).unwrap().expect("pos");
            assert_eq!(idx.id_at(pos).unwrap(), *id);
            assert_eq!(idx.crc32_at(pos).unwrap(), *expected_crc);

            let prefix = id.abbreviated(7);
            let found = idx.find_prefix(&prefix).unwrap();
            assert!(found.contains(id), "prefix {} should find {}", prefix, id);
        }

        let missing = ObjectId::from_hex("ffffffffffffffffffffffffffffffffffffffff").unwrap();
        assert_eq!(idx.offset_of(&missing).unwrap(), None);
        assert!(!idx.contains(&missing).unwrap());
        assert!(matches!(idx.crc32_of(999_999), Err(Error::NotFound(_))));
        assert!(matches!(idx.id_at(99), Err(Error::Corrupt(_))));

        // Exercise 64-bit large offset table support via force_large_offsets = true.
        let idx64_bytes = build_idx_v2(&recorded, idx.pack_checksum(), true);
        let idx64_path = tmp.path.join("pack-large.idx");
        fs::write(&idx64_path, &idx64_bytes).unwrap();
        let idx64 = PackIndex::open(&idx64_path).expect("open idx64");
        idx64.verify_checksum().expect("verify idx64");
        for (id, expected_off, expected_crc) in &recorded {
            assert_eq!(idx64.offset_of(id).unwrap(), Some(*expected_off));
            assert_eq!(idx64.crc32_of(*expected_off).unwrap(), *expected_crc);
        }
    }

    #[test]
    fn pack_index_rejects_corrupt_files() {
        let tmp = TempDir::new("idx_corrupt");
        let entries = vec![RawPackEntry::Base {
            kind: ObjectKind::Blob,
            payload: b"hello".to_vec(),
        }];
        let (_, good_idx_path, _) = write_pack_and_idx(
            &tmp.path,
            "pack-good",
            &entries,
            CompressionLevel::Default,
        );
        let good = fs::read(&good_idx_path).unwrap();

        // 1. Bad magic.
        let mut bad_magic = good.clone();
        bad_magic[0] = 0x00;
        let p = tmp.path.join("bad_magic.idx");
        fs::write(&p, &bad_magic).unwrap();
        assert!(matches!(PackIndex::open(&p), Err(Error::Corrupt(_))));

        // 2. Bad version (v3).
        let mut bad_ver = good.clone();
        bad_ver[7] = 3;
        let p = tmp.path.join("bad_ver.idx");
        fs::write(&p, &bad_ver).unwrap();
        assert!(matches!(PackIndex::open(&p), Err(Error::Unsupported(_))));

        // 3. Non-monotonic fanout.
        let mut bad_fanout = good.clone();
        // Set fanout[0] = 2 while fanout[1] = 1.
        bad_fanout[8..12].copy_from_slice(&2u32.to_be_bytes());
        bad_fanout[12..16].copy_from_slice(&1u32.to_be_bytes());
        let p = tmp.path.join("bad_fanout.idx");
        fs::write(&p, &bad_fanout).unwrap();
        assert!(matches!(PackIndex::open(&p), Err(Error::Corrupt(_))));

        // 4. Truncated file.
        let p = tmp.path.join("truncated.idx");
        fs::write(&p, &good[..good.len() - 10]).unwrap();
        assert!(matches!(PackIndex::open(&p), Err(Error::Corrupt(_))));

        // 5. Bad trailing checksum (caught by verify_checksum).
        let mut bad_csum = good.clone();
        let last = bad_csum.len() - 1;
        bad_csum[last] ^= 0xff;
        let p = tmp.path.join("bad_csum.idx");
        fs::write(&p, &bad_csum).unwrap();
        let opened = PackIndex::open(&p).expect("open skips full scan");
        assert!(matches!(opened.verify_checksum(), Err(Error::Corrupt(_))));
    }

    #[test]
    fn pack_file_reads_base_ofs_delta_ref_delta_headers_and_iter_order() {
        let tmp = TempDir::new("pack_deltas");

        let base_blob = b"The quick brown fox jumps over the lazy dog.\n".repeat(40);
        let base_id = rgit_object::hash_object(ObjectKind::Blob, &base_blob);

        let mut v1 = base_blob.clone();
        v1.extend_from_slice(b"--- version 1 suffix ---\n");
        let v1_id = rgit_object::hash_object(ObjectKind::Blob, &v1);
        let d_base_v1 = create_delta(&base_blob, &v1, None).expect("delta base->v1");

        let mut v2 = b"--- version 2 prefix ---\n".to_vec();
        v2.extend_from_slice(&v1);
        let v2_id = rgit_object::hash_object(ObjectKind::Blob, &v2);
        let d_v1_v2 = create_delta(&v1, &v2, None).expect("delta v1->v2");

        let mut v3 = v2.clone();
        v3.extend_from_slice(b"--- version 3 via ref-delta ---\n");
        let v3_id = rgit_object::hash_object(ObjectKind::Blob, &v3);
        let d_v2_v3 = create_delta(&v2, &v3, None).expect("delta v2->v3");

        let entries = vec![
            RawPackEntry::Base {
                kind: ObjectKind::Blob,
                payload: base_blob.clone(),
            },
            RawPackEntry::OfsDelta {
                id: v1_id,
                base_index: 0,
                delta: d_base_v1,
            },
            RawPackEntry::OfsDelta {
                id: v2_id,
                base_index: 1,
                delta: d_v1_v2,
            },
            RawPackEntry::RefDelta {
                id: v3_id,
                base_id: v2_id,
                delta: d_v2_v3,
            },
        ];

        let (pack_path, _, recorded) = write_pack_and_idx(
            &tmp.path,
            "pack-deltas",
            &entries,
            CompressionLevel::Default,
        );

        let pack = PackFile::open(&pack_path).expect("open pack");
        assert_eq!(pack.object_count(), 4);

        // Header-only reads work for both base and delta entries without inflating base payloads.
        assert_eq!(
            pack.read_header(&base_id).unwrap(),
            Some((ObjectKind::Blob, base_blob.len() as u64))
        );
        assert_eq!(
            pack.read_header(&v1_id).unwrap(),
            Some((ObjectKind::Blob, v1.len() as u64))
        );
        assert_eq!(
            pack.read_header(&v2_id).unwrap(),
            Some((ObjectKind::Blob, v2.len() as u64))
        );
        assert_eq!(
            pack.read_header(&v3_id).unwrap(),
            Some((ObjectKind::Blob, v3.len() as u64))
        );

        // Full reads match exact bytes.
        assert_eq!(pack.read(&base_id).unwrap(), Some((ObjectKind::Blob, base_blob.clone())));
        assert_eq!(pack.read(&v1_id).unwrap(), Some((ObjectKind::Blob, v1.clone())));
        assert_eq!(pack.read(&v2_id).unwrap(), Some((ObjectKind::Blob, v2.clone())));
        assert_eq!(pack.read(&v3_id).unwrap(), Some((ObjectKind::Blob, v3.clone())));

        // PackObjectIter yields entries strictly in ascending pack-offset order.
        let iterated: Vec<(ObjectId, ObjectKind, Vec<u8>)> =
            pack.iter().map(|r| r.expect("iter entry")).collect();
        assert_eq!(iterated.len(), 4);
        assert_eq!(iterated[0].0, recorded[0].0);
        assert_eq!(iterated[1].0, recorded[1].0);
        assert_eq!(iterated[2].0, recorded[2].0);
        assert_eq!(iterated[3].0, recorded[3].0);
        assert_eq!(iterated[3].2, v3);
    }

    #[test]
    fn deep_55_step_ofs_delta_chain_and_bounded_lru_cache() {
        let tmp = TempDir::new("deep_chain");

        // Build a 55-step OFS_DELTA chain (exceeds 50-deep cpython chains).
        let mut versions: Vec<(ObjectId, Vec<u8>)> = Vec::new();
        let mut cur = Vec::with_capacity(4096);
        for i in 0..100 {
            cur.extend_from_slice(format!("line {:04}: initial payload data here\n", i).as_bytes());
        }
        let base_id = rgit_object::hash_object(ObjectKind::Blob, &cur);
        versions.push((base_id, cur.clone()));

        let mut entries = vec![RawPackEntry::Base {
            kind: ObjectKind::Blob,
            payload: cur.clone(),
        }];

        for step in 1..=55 {
            let mut next = cur.clone();
            next.extend_from_slice(format!("delta revision #{:03}\n", step).as_bytes());
            let next_id = rgit_object::hash_object(ObjectKind::Blob, &next);
            let delta = create_delta(&cur, &next, None).expect("delta");
            entries.push(RawPackEntry::OfsDelta {
                id: next_id,
                base_index: step - 1,
                delta,
            });
            versions.push((next_id, next.clone()));
            cur = next;
        }

        let (pack_path, _, _) = write_pack_and_idx(
            &tmp.path,
            "pack-deep55",
            &entries,
            CompressionLevel::Fast,
        );

        let pack = PackFile::open(&pack_path).expect("open deep pack");
        let (tip_id, tip_payload) = versions.last().unwrap();

        // Header read on tip of 55-deep chain succeeds accurately.
        assert_eq!(
            pack.read_header(tip_id).unwrap(),
            Some((ObjectKind::Blob, tip_payload.len() as u64))
        );

        // Full read on tip reconstructs all 55 deltas cleanly and warms the LRU cache.
        let (kind, got) = pack.read(tip_id).unwrap().expect("tip");
        assert_eq!(kind, ObjectKind::Blob);
        assert_eq!(&got, tip_payload);
        assert!(pack.delta_cache_entries() > 0);
        assert!(pack.delta_cache_bytes() <= DELTA_CACHE_MAX_BYTES);

        // Reading an ancestor after tip should hit the warm cache with 0 pack bytes read!
        let (mid_id, mid_payload) = &versions[30];
        pack.reset_bytes_read();
        let (mid_kind, mid_got) = pack.read(mid_id).unwrap().expect("mid");
        assert_eq!(mid_kind, ObjectKind::Blob);
        assert_eq!(&mid_got, mid_payload);
        assert_eq!(
            pack.bytes_read(),
            0,
            "warm DeltaBaseCache hit should require 0 pack bytes read"
        );
    }

    #[test]
    fn bounded_read_on_large_multi_mib_pack() {
        let tmp = TempDir::new("large_pack_io");

        // Create a > 4.5 MiB pack containing 75 distinct 64 KiB incompressible blobs.
        let mut entries = Vec::with_capacity(75);
        let mut target_id = ObjectId::null();
        let mut target_payload = Vec::new();

        for i in 0u32..75 {
            let mut payload = Vec::with_capacity(64 * 1024);
            let mut state = 0x9e37_79b9u32.wrapping_mul(i.wrapping_add(1));
            for _ in 0..(64 * 1024) {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                payload.push((state >> 24) as u8);
            }
            if i == 42 {
                target_id = rgit_object::hash_object(ObjectKind::Blob, &payload);
                target_payload = payload.clone();
            }
            entries.push(RawPackEntry::Base {
                kind: ObjectKind::Blob,
                payload,
            });
        }

        let (pack_path, _, _) = write_pack_and_idx(
            &tmp.path,
            "pack-large",
            &entries,
            CompressionLevel::Store,
        );

        let pack = PackFile::open(&pack_path).expect("open large pack");
        assert!(
            pack.file_len() > 4 * 1024 * 1024,
            "synthetic pack should exceed 4 MiB (got {} bytes)",
            pack.file_len()
        );

        pack.reset_bytes_read();
        pack.index().reset_bytes_read();

        let (kind, got) = pack.read(&target_id).unwrap().expect("target blob");
        assert_eq!(kind, ObjectKind::Blob);
        assert_eq!(got, target_payload);

        let pack_read = pack.bytes_read();
        let idx_read = pack.index().bytes_read();
        assert!(
            pack_read < 256 * 1024,
            "reading one 64 KiB blob from a {} B pack read {} B (must be < 256 KiB)",
            pack.file_len(),
            pack_read
        );
        assert!(
            idx_read < 4096,
            "binary-searching .idx read {} B (must be < 4 KiB)",
            idx_read
        );

        // Header-only read should touch <= 64 bytes of the packfile!
        pack.reset_bytes_read();
        assert_eq!(
            pack.read_header(&target_id).unwrap(),
            Some((ObjectKind::Blob, target_payload.len() as u64))
        );
        assert!(
            pack.bytes_read() <= ENTRY_HEADER_READ_BUF as u64,
            "read_header should touch only entry header bytes, read {}",
            pack.bytes_read()
        );
    }

    #[test]
    fn delta_error_detection_cycles_depth_size_mismatch_truncated_and_missing_ref() {
        let tmp = TempDir::new("delta_errors");

        // 1. Missing REF_DELTA base returns Error::NotFound without resolver, succeeds with resolver.
        let ext_base = b"external base content for thin pack\n".to_vec();
        let ext_base_id = rgit_object::hash_object(ObjectKind::Blob, &ext_base);
        let derived = b"external base content for thin pack\nwith extra line\n".to_vec();
        let derived_id = rgit_object::hash_object(ObjectKind::Blob, &derived);
        let delta = create_delta(&ext_base, &derived, None).expect("delta");

        let (thin_pack_path, _, _) = write_pack_and_idx(
            &tmp.path,
            "pack-thin",
            &[RawPackEntry::RefDelta {
                id: derived_id,
                base_id: ext_base_id,
                delta,
            }],
            CompressionLevel::Default,
        );
        let thin_pack = PackFile::open(&thin_pack_path).expect("open thin pack");
        assert!(matches!(thin_pack.read(&derived_id), Err(Error::NotFound(_))));
        let resolved = thin_pack
            .read_with_resolver(&derived_id, &|id| {
                if *id == ext_base_id {
                    Ok((ObjectKind::Blob, ext_base.clone()))
                } else {
                    Err(Error::NotFound(id.to_hex()))
                }
            })
            .expect("resolved thin pack")
            .expect("present");
        assert_eq!(resolved, (ObjectKind::Blob, derived.clone()));

        // 2. REF_DELTA cycle: A -> B -> A must return Error::DeltaChain.
        let id_a = ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap();
        let id_b = ObjectId::from_hex("2222222222222222222222222222222222222222").unwrap();
        let dummy_delta = vec![0x01, 0x01, 0x01, b'x'];
        let (cycle_pack_path, _, _) = write_pack_and_idx(
            &tmp.path,
            "pack-cycle",
            &[
                RawPackEntry::RefDelta {
                    id: id_a,
                    base_id: id_b,
                    delta: dummy_delta.clone(),
                },
                RawPackEntry::RefDelta {
                    id: id_b,
                    base_id: id_a,
                    delta: dummy_delta,
                },
            ],
            CompressionLevel::Default,
        );
        let cycle_pack = PackFile::open(&cycle_pack_path).expect("open cycle pack");
        assert!(matches!(
            cycle_pack.read(&id_a),
            Err(Error::DeltaChain(_))
        ));
        assert!(matches!(
            cycle_pack.read_header(&id_a),
            Err(Error::DeltaChain(_))
        ));

        // 3. Excessive delta chain depth (> DEFAULT_MAX_DELTA_DEPTH) returns Error::DeltaChain.
        let depth_count = DEFAULT_MAX_DELTA_DEPTH + 5;
        let base_payload = b"base".to_vec();
        let self_delta = create_delta(&base_payload, &base_payload, None).unwrap();
        let mut deep_entries = vec![RawPackEntry::Base {
            kind: ObjectKind::Blob,
            payload: base_payload,
        }];
        let mut last_id = ObjectId::null();
        for i in 1..=depth_count {
            let mut id_bytes = [0u8; 20];
            id_bytes[0..4].copy_from_slice(&(i as u32).to_be_bytes());
            last_id = ObjectId::from_bytes(id_bytes);
            deep_entries.push(RawPackEntry::OfsDelta {
                id: last_id,
                base_index: i - 1,
                delta: self_delta.clone(),
            });
        }
        let (deep_path, _, _) = write_pack_and_idx(
            &tmp.path,
            "pack-too-deep",
            &deep_entries,
            CompressionLevel::Store,
        );
        let deep_pack = PackFile::open(&deep_path).expect("open too-deep pack");
        assert!(matches!(
            deep_pack.read(&last_id),
            Err(Error::DeltaChain(_))
        ));
        assert!(matches!(
            deep_pack.read_header(&last_id),
            Err(Error::DeltaChain(_))
        ));

        // 4. Declared pack entry size mismatch (corrupt header claiming wrong inflated size).
        let mut bad_pack = Vec::new();
        bad_pack.extend_from_slice(&PACK_MAGIC);
        bad_pack.extend_from_slice(&PACK_VERSION.to_be_bytes());
        bad_pack.extend_from_slice(&1u32.to_be_bytes());
        let off = bad_pack.len() as u64;
        // Claim blob of 100 bytes, actually store 5 bytes.
        encode_pack_entry_header(OBJ_BLOB, 100, &mut bad_pack);
        let comp = deflate_zlib(b"hello", CompressionLevel::Default).unwrap();
        bad_pack.extend_from_slice(&comp);
        let bad_sha = sha1(&bad_pack);
        bad_pack.extend_from_slice(&bad_sha);
        let bad_id = rgit_object::hash_object(ObjectKind::Blob, b"hello");
        let bad_idx = build_idx_v2(&[(bad_id, off, 0)], bad_sha, false);
        let bad_pack_path = tmp.path.join("pack-size-mismatch.pack");
        fs::write(&bad_pack_path, &bad_pack).unwrap();
        fs::write(tmp.path.join("pack-size-mismatch.idx"), &bad_idx).unwrap();
        let bad_pf = PackFile::open(&bad_pack_path).expect("open bad size pack");
        assert!(matches!(bad_pf.read(&bad_id), Err(Error::Corrupt(_))));

        // 5. Truncated compressed entry stream.
        let mut trunc_pack = Vec::new();
        trunc_pack.extend_from_slice(&PACK_MAGIC);
        trunc_pack.extend_from_slice(&PACK_VERSION.to_be_bytes());
        trunc_pack.extend_from_slice(&1u32.to_be_bytes());
        let off2 = trunc_pack.len() as u64;
        encode_pack_entry_header(OBJ_BLOB, 5, &mut trunc_pack);
        trunc_pack.extend_from_slice(&comp[..comp.len() - 3]);
        let trunc_sha = sha1(&trunc_pack);
        trunc_pack.extend_from_slice(&trunc_sha);
        let trunc_idx = build_idx_v2(&[(bad_id, off2, 0)], trunc_sha, false);
        let trunc_pack_path = tmp.path.join("pack-trunc.pack");
        fs::write(&trunc_pack_path, &trunc_pack).unwrap();
        fs::write(tmp.path.join("pack-trunc.idx"), &trunc_idx).unwrap();
        let trunc_pf = PackFile::open(&trunc_pack_path).expect("open trunc pack");
        assert!(matches!(trunc_pf.read(&bad_id), Err(Error::Corrupt(_))));
    }

    #[test]
    fn delta_base_cache_enforces_byte_and_entry_caps() {
        let mut cache = DeltaBaseCache::new(100, 3, 60);

        // Single entry > max_entry_bytes (60) is skipped.
        cache.insert(CacheKey::Offset(1), ObjectKind::Blob, Arc::from(vec![0u8; 61]));
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.total_bytes(), 0);

        // Insert 3 entries of 30 bytes each (90 <= 100, 3 <= 3).
        cache.insert(CacheKey::Offset(10), ObjectKind::Blob, Arc::from(vec![1u8; 30]));
        cache.insert(CacheKey::Offset(20), ObjectKind::Blob, Arc::from(vec![2u8; 30]));
        cache.insert(CacheKey::Offset(30), ObjectKind::Blob, Arc::from(vec![3u8; 30]));
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.total_bytes(), 90);

        // Touch offset 10 so offset 20 becomes LRU.
        assert!(cache.get(CacheKey::Offset(10)).is_some());

        // Insert offset 40 (30 bytes): evicts offset 20 (LRU).
        cache.insert(CacheKey::Offset(40), ObjectKind::Blob, Arc::from(vec![4u8; 30]));
        assert!(cache.total_bytes() <= 100);
        assert!(cache.len() <= 3);
        assert!(cache.get(CacheKey::Offset(20)).is_none());
        assert!(cache.get(CacheKey::Offset(10)).is_some());
        assert!(cache.get(CacheKey::Offset(40)).is_some());
    }
}
