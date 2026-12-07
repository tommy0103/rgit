//! Pack index (`.idx` v1 & v2), bounded pack verification, raw entry inspection, and
//! tolerant fallback pack store for CLI pack/inspection commands.
//!
//! Hidden invariants:
//! - `CliPackIndex` opens `.idx` files with O(1) header + trailer reads and performs O(log N)
//!   binary searches via `FileExt::read_at`, never buffering whole `.idx` or `.pack` files.
//! - Both `.idx` v1 and `.idx` v2 enforce strict fanout monotonicity, exact/aligned file-size
//!   checks, and 64-bit extended offset table bounds checks before touching `.pack` bytes.
//! - `TolerantPackStore` is ONLY invoked as a fallback when `Repo::open` fails due to a v1 or
//!   corrupt `.idx`/`.pack`, keeping healthy v2 repositories on the fast `Odb::open` path.
//! - Within `TolerantPackStore`, a valid `.idx` paired with a corrupt/mismatched `.pack`
//!   remains enumerable (yielding `<oid> missing` if no other valid copy exists), whereas a
//!   bogus `.idx` is skipped entirely without aborting repository inspection.

use crate::cli_util::CliError;
use rgit_hash_zlib::{crc32, InflateStream, Sha1};
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tag, Tree};
use rgit_odb_pack::{apply_delta, parse_delta_header, LooseStore};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

/// Magic header for `.idx` v2 files (`\xfftOc`).
const IDX_V2_MAGIC: [u8; 4] = [0xff, b't', b'O', b'c'];
/// Fanout table size: 256 big-endian `u32` entries (1024 bytes).
const FANOUT_BYTES: u64 = 256 * 4;
/// Trailer size: 20-byte pack checksum + 20-byte idx checksum (40 bytes).
const TRAILER_BYTES: u64 = 40;
/// Packfile header size: `PACK` + version (4) + object count (4).
const PACK_HEADER_BYTES: u64 = 12;
/// Packfile trailer size: 20-byte SHA-1 checksum.
const PACK_TRAILER_BYTES: u64 = 20;
/// Default 32-bit offset limit in `.idx` v2 (offsets >= `0x8000_0000` use 64-bit table).
pub const DEFAULT_OFF64_LIMIT: u64 = 0x8000_0000;
/// Maximum delta chain depth tolerated during object resolution before aborting as cyclic/corrupt.
const MAX_DELTA_DEPTH: usize = 512;

// ============================================================================
// `IndexVersionSpec` (`--index-version=1|2[,<off64_limit>]`)
// ============================================================================

/// Parsed specification for `--index-version=<version>[,<offset>]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexVersionSpec {
    /// Legacy pack index v1 (32-bit offsets, no CRC32 table).
    V1,
    /// Pack index v2 with optional 64-bit offset threshold (`off64_limit`).
    V2 { off64_limit: Option<u64> },
}

impl Default for IndexVersionSpec {
    fn default() -> Self {
        Self::V2 { off64_limit: None }
    }
}

impl IndexVersionSpec {
    /// Parses `--index-version` values: `"1"`, `"2"`, or `"2,<off64_limit>"` (decimal or
    /// `0x`-prefixed hexadecimal). Rejects malformed values such as `"2,"` or `"1,0x100"`.
    pub fn parse(spec: &str) -> Result<Self, CliError> {
        let s = spec.trim();
        if s.is_empty() {
            return Err(CliError::fatal("bad --index-version=''"));
        }
        if let Some((ver_str, limit_str)) = s.split_once(',') {
            if ver_str != "2" {
                return Err(CliError::fatal(format!(
                    "bad --index-version='{}'",
                    spec
                )));
            }
            if limit_str.is_empty() {
                return Err(CliError::fatal(format!(
                    "bad --index-version='{}'",
                    spec
                )));
            }
            let limit = parse_off64_limit(limit_str)
                .ok_or_else(|| CliError::fatal(format!("bad --index-version='{}'", spec)))?;
            Ok(Self::V2 {
                off64_limit: Some(limit),
            })
        } else {
            match s {
                "1" => Ok(Self::V1),
                "2" => Ok(Self::V2 { off64_limit: None }),
                _ => Err(CliError::fatal(format!(
                    "bad --index-version='{}'",
                    spec
                ))),
            }
        }
    }

    /// Returns the numeric version (`1` or `2`).
    pub fn version(&self) -> u8 {
        match self {
            Self::V1 => 1,
            Self::V2 { .. } => 2,
        }
    }

    /// Returns the configured 64-bit offset threshold, if any.
    pub fn off64_limit(&self) -> Option<u64> {
        match self {
            Self::V1 => None,
            Self::V2 { off64_limit } => *off64_limit,
        }
    }
}

fn parse_off64_limit(raw: &str) -> Option<u64> {
    if raw.is_empty() {
        return None;
    }
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        u64::from_str_radix(hex, 16).ok()
    } else if raw.starts_with('0') && raw.len() > 1 {
        if !raw.bytes().all(|b| (b'0'..=b'7').contains(&b)) {
            return None;
        }
        u64::from_str_radix(raw, 8).ok()
    } else {
        if !raw.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        raw.parse::<u64>().ok()
    }
}

// ============================================================================
// `CliPackIndex` (bounded positioned-read `.idx` v1 & v2 parser)
// ============================================================================

/// Bounded positioned-read parser for Git `.idx` v1 and `.idx` v2 files.
#[derive(Debug)]
pub struct CliPackIndex {
    path: PathBuf,
    file: File,
    version: u8,
    fanout: [u32; 256],
    file_len: u64,
    off64_count: u64,
    pack_checksum: [u8; 20],
    idx_checksum: [u8; 20],
}

impl CliPackIndex {
    /// Opens and validates a `.idx` v1 or v2 file using bounded header/trailer reads.
    pub fn open(path: &Path) -> Result<Self, CliError> {
        let file = File::open(path).map_err(|e| {
            CliError::fatal(format!("cannot open pack index '{}': {}", path.display(), e))
        })?;
        let file_len = file.metadata()?.len();

        // Must be at least large enough for v1 header + trailer (1024 + 40).
        if file_len < FANOUT_BYTES + TRAILER_BYTES {
            return Err(CliError::fatal(format!(
                "pack index '{}' is too short ({} bytes)",
                path.display(),
                file_len
            )));
        }

        let mut magic = [0u8; 4];
        read_exact_at(&file, &mut magic, 0)?;

        let (version, fanout_offset) = if magic == IDX_V2_MAGIC {
            if file_len < 8 + FANOUT_BYTES + TRAILER_BYTES {
                return Err(CliError::fatal(format!(
                    "pack index '{}' v2 is too short ({} bytes)",
                    path.display(),
                    file_len
                )));
            }
            let mut ver_bytes = [0u8; 4];
            read_exact_at(&file, &mut ver_bytes, 4)?;
            let ver = u32::from_be_bytes(ver_bytes);
            if ver != 2 {
                return Err(CliError::fatal(format!(
                    "unsupported pack index version {} in '{}'",
                    ver,
                    path.display()
                )));
            }
            (2u8, 8u64)
        } else {
            (1u8, 0u64)
        };

        let mut fanout_raw = [0u8; 1024];
        read_exact_at(&file, &mut fanout_raw, fanout_offset)?;
        let mut fanout = [0u32; 256];
        for i in 0..256 {
            let p = i * 4;
            fanout[i] = u32::from_be_bytes([
                fanout_raw[p],
                fanout_raw[p + 1],
                fanout_raw[p + 2],
                fanout_raw[p + 3],
            ]);
            if i > 0 && fanout[i] < fanout[i - 1] {
                return Err(CliError::fatal(format!(
                    "corrupt pack index '{}': non-monotonic fanout at bucket {}",
                    path.display(),
                    i
                )));
            }
        }

        let count = fanout[255] as u64;
        let off64_count = if version == 1 {
            let entries_bytes = count
                .checked_mul(24)
                .ok_or_else(|| CliError::fatal("pack index v1 size overflow"))?;
            let expected = FANOUT_BYTES
                .checked_add(entries_bytes)
                .and_then(|v| v.checked_add(TRAILER_BYTES))
                .ok_or_else(|| CliError::fatal("pack index v1 size overflow"))?;
            if file_len != expected {
                return Err(CliError::fatal(format!(
                    "corrupt pack index v1 '{}': size {} != expected {}",
                    path.display(),
                    file_len,
                    expected
                )));
            }
            0u64
        } else {
            let tables_bytes = count
                .checked_mul(28) // 20 (OID) + 4 (CRC) + 4 (off32)
                .ok_or_else(|| CliError::fatal("pack index v2 size overflow"))?;
            let min_size = 8u64
                .checked_add(FANOUT_BYTES)
                .and_then(|v| v.checked_add(tables_bytes))
                .and_then(|v| v.checked_add(TRAILER_BYTES))
                .ok_or_else(|| CliError::fatal("pack index v2 size overflow"))?;
            if file_len < min_size {
                return Err(CliError::fatal(format!(
                    "corrupt pack index v2 '{}': size {} < minimum {}",
                    path.display(),
                    file_len,
                    min_size
                )));
            }
            let ext_bytes = file_len - min_size;
            if ext_bytes % 8 != 0 {
                return Err(CliError::fatal(format!(
                    "corrupt pack index v2 '{}': unaligned 64-bit offset table ({} bytes)",
                    path.display(),
                    ext_bytes
                )));
            }
            ext_bytes / 8
        };

        let mut trailer = [0u8; 40];
        read_exact_at(&file, &mut trailer, file_len - TRAILER_BYTES)?;
        let mut pack_checksum = [0u8; 20];
        let mut idx_checksum = [0u8; 20];
        pack_checksum.copy_from_slice(&trailer[0..20]);
        idx_checksum.copy_from_slice(&trailer[20..40]);

        Ok(Self {
            path: path.to_path_buf(),
            file,
            version,
            fanout,
            file_len,
            off64_count,
            pack_checksum,
            idx_checksum,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn version(&self) -> u8 {
        self.version
    }

    pub fn object_count(&self) -> u32 {
        self.fanout[255]
    }

    pub fn off64_count(&self) -> u64 {
        self.off64_count
    }

    pub fn pack_checksum(&self) -> &[u8; 20] {
        &self.pack_checksum
    }

    pub fn idx_checksum(&self) -> &[u8; 20] {
        &self.idx_checksum
    }

    /// Reads the OID at slot `index` (`0 <= index < object_count()`).
    pub fn id_at(&self, index: u32) -> Result<ObjectId, CliError> {
        if index >= self.object_count() {
            return Err(CliError::fatal(format!(
                "pack index slot {} out of bounds (count {})",
                index,
                self.object_count()
            )));
        }
        let pos = if self.version == 1 {
            FANOUT_BYTES + (index as u64) * 24 + 4
        } else {
            8 + FANOUT_BYTES + (index as u64) * 20
        };
        let mut buf = [0u8; 20];
        read_exact_at(&self.file, &mut buf, pos)?;
        Ok(ObjectId::from_bytes(buf))
    }

    /// Reads the pack offset for slot `index`, enforcing v2 extended 64-bit table bounds.
    pub fn offset_at(&self, index: u32) -> Result<u64, CliError> {
        if index >= self.object_count() {
            return Err(CliError::fatal(format!(
                "pack index slot {} out of bounds (count {})",
                index,
                self.object_count()
            )));
        }
        if self.version == 1 {
            let pos = FANOUT_BYTES + (index as u64) * 24;
            let mut buf = [0u8; 4];
            read_exact_at(&self.file, &mut buf, pos)?;
            Ok(u32::from_be_bytes(buf) as u64)
        } else {
            let n = self.object_count() as u64;
            let off32_base = 8 + FANOUT_BYTES + n * 24; // n*20 OIDs + n*4 CRCs
            let pos = off32_base + (index as u64) * 4;
            let mut buf = [0u8; 4];
            read_exact_at(&self.file, &mut buf, pos)?;
            let raw = u32::from_be_bytes(buf);
            if raw & 0x8000_0000 == 0 {
                Ok(raw as u64)
            } else {
                let ext_idx = (raw & 0x7fff_ffff) as u64;
                if ext_idx >= self.off64_count {
                    return Err(CliError::fatal(format!(
                        "corrupt pack index '{}': 64-bit offset index {} out of bounds (table entries: {})",
                        self.path.display(),
                        ext_idx,
                        self.off64_count
                    )));
                }
                let off64_base = off32_base + n * 4;
                let mut buf64 = [0u8; 8];
                read_exact_at(&self.file, &mut buf64, off64_base + ext_idx * 8)?;
                Ok(u64::from_be_bytes(buf64))
            }
        }
    }

    /// Reads the CRC32 for slot `index` (`None` for v1 indexes, `Some(crc)` for v2).
    pub fn crc_at(&self, index: u32) -> Result<Option<u32>, CliError> {
        if index >= self.object_count() {
            return Err(CliError::fatal(format!(
                "pack index slot {} out of bounds (count {})",
                index,
                self.object_count()
            )));
        }
        if self.version == 1 {
            return Ok(None);
        }
        let n = self.object_count() as u64;
        let crc_base = 8 + FANOUT_BYTES + n * 20;
        let mut buf = [0u8; 4];
        read_exact_at(&self.file, &mut buf, crc_base + (index as u64) * 4)?;
        Ok(Some(u32::from_be_bytes(buf)))
    }

    /// Binary-searches the index for `oid`, returning its slot index if present.
    pub fn lookup(&self, oid: &ObjectId) -> Result<Option<u32>, CliError> {
        let first = oid.as_bytes()[0] as usize;
        let mut lo = if first == 0 { 0 } else { self.fanout[first - 1] };
        let mut hi = self.fanout[first];
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let cand = self.id_at(mid)?;
            match cand.as_bytes().cmp(oid.as_bytes()) {
                std::cmp::Ordering::Equal => return Ok(Some(mid)),
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        Ok(None)
    }

    /// Finds all OIDs in this index matching lowercase hex `prefix`.
    pub fn resolve_prefix(&self, prefix: &str) -> Result<Vec<ObjectId>, CliError> {
        if prefix.len() < 2 || !prefix.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Ok(Vec::new());
        }
        let lower = prefix.to_ascii_lowercase();
        let first_byte = u8::from_str_radix(&lower[..2], 16).unwrap_or(0) as usize;
        let lo = if first_byte == 0 {
            0
        } else {
            self.fanout[first_byte - 1]
        };
        let hi = self.fanout[first_byte];
        let mut out = Vec::new();
        for idx in lo..hi {
            let id = self.id_at(idx)?;
            if id.to_hex().starts_with(&lower) {
                out.push(id);
            }
        }
        Ok(out)
    }

    /// Verifies the trailing 20-byte SHA-1 checksum over the entire `.idx` file in bounded chunks.
    pub fn verify_checksum(&self) -> Result<(), CliError> {
        let body_len = self
            .file_len
            .checked_sub(20)
            .ok_or_else(|| CliError::fatal("pack index shorter than checksum"))?;
        let mut sha = Sha1::new();
        let mut buf = [0u8; 64 * 1024];
        let mut pos = 0u64;
        while pos < body_len {
            let want = ((body_len - pos) as usize).min(buf.len());
            read_exact_at(&self.file, &mut buf[..want], pos)?;
            sha.update(&buf[..want]);
            pos += want as u64;
        }
        let actual = sha.finish();
        if actual != self.idx_checksum {
            return Err(CliError::fatal(format!(
                "pack index '{}' checksum mismatch",
                self.path.display()
            )));
        }
        Ok(())
    }

    /// Computes the canonical 20-byte pack name hash (SHA-1 of all sorted OIDs in the index).
    pub fn pack_name_hash(&self) -> Result<ObjectId, CliError> {
        let mut sha = Sha1::new();
        for i in 0..self.object_count() {
            let id = self.id_at(i)?;
            sha.update(id.as_bytes());
        }
        Ok(ObjectId::from_bytes(sha.finish()))
    }
}

// ============================================================================
// Canonical `.idx` v1 and `.idx` v2 writers
// ============================================================================

/// Single object entry to serialize into a `.idx` v1 or v2 file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdxEntry {
    pub oid: ObjectId,
    pub offset: u64,
    pub crc: u32,
}

/// Serializes sorted `entries` into a canonical `.idx` v1 byte vector with pack + idx trailers.
pub fn write_idx_v1(entries: &[IdxEntry], pack_checksum: [u8; 20]) -> Result<Vec<u8>, CliError> {
    let mut sorted: Vec<IdxEntry> = entries.to_vec();
    sorted.sort_by(|a, b| a.oid.cmp(&b.oid).then_with(|| a.offset.cmp(&b.offset)));

    let mut fanout = [0u32; 256];
    for e in &sorted {
        if e.offset > u32::MAX as u64 {
            return Err(CliError::fatal(format!(
                "offset {} exceeds pack index v1 32-bit limit",
                e.offset
            )));
        }
        fanout[e.oid.as_bytes()[0] as usize] += 1;
    }

    let mut out = Vec::with_capacity(1024 + sorted.len() * 24 + 40);
    let mut acc = 0u32;
    for f in &mut fanout {
        acc += *f;
        *f = acc;
        out.extend_from_slice(&(*f).to_be_bytes());
    }
    for e in &sorted {
        out.extend_from_slice(&(e.offset as u32).to_be_bytes());
        out.extend_from_slice(e.oid.as_bytes());
    }
    out.extend_from_slice(&pack_checksum);

    let mut sha = Sha1::new();
    sha.update(&out);
    out.extend_from_slice(&sha.finish());
    Ok(out)
}

/// Serializes sorted `entries` into a canonical `.idx` v2 byte vector with an optional
/// 64-bit offset threshold (`off64_limit`).
///
/// Any entry with `offset >= off64_limit.unwrap_or(0x8000_0000).min(0x8000_0000)` is placed in
/// the 64-bit extended offset table with MSB `0x8000_0000` set in the 32-bit offset table.
pub fn write_idx_v2_with_limit(
    entries: &[IdxEntry],
    pack_checksum: [u8; 20],
    off64_limit: Option<u64>,
) -> Result<Vec<u8>, CliError> {
    let mut sorted: Vec<IdxEntry> = entries.to_vec();
    sorted.sort_by(|a, b| a.oid.cmp(&b.oid).then_with(|| a.offset.cmp(&b.offset)));

    let threshold = off64_limit
        .unwrap_or(DEFAULT_OFF64_LIMIT)
        .min(DEFAULT_OFF64_LIMIT);

    let mut fanout = [0u32; 256];
    for e in &sorted {
        fanout[e.oid.as_bytes()[0] as usize] += 1;
    }

    let mut out = Vec::with_capacity(8 + 1024 + sorted.len() * 28 + 40);
    out.extend_from_slice(&IDX_V2_MAGIC);
    out.extend_from_slice(&2u32.to_be_bytes());

    let mut acc = 0u32;
    for f in &mut fanout {
        acc += *f;
        *f = acc;
        out.extend_from_slice(&(*f).to_be_bytes());
    }
    for e in &sorted {
        out.extend_from_slice(e.oid.as_bytes());
    }
    for e in &sorted {
        out.extend_from_slice(&e.crc.to_be_bytes());
    }

    let mut large_offsets: Vec<u64> = Vec::new();
    for e in &sorted {
        if e.offset < threshold {
            out.extend_from_slice(&(e.offset as u32).to_be_bytes());
        } else {
            let idx64 = u32::try_from(large_offsets.len())
                .map_err(|_| CliError::fatal("too many 64-bit offsets in pack index"))?;
            if idx64 & 0x8000_0000 != 0 {
                return Err(CliError::fatal("64-bit offset table index overflow"));
            }
            large_offsets.push(e.offset);
            out.extend_from_slice(&(0x8000_0000u32 | idx64).to_be_bytes());
        }
    }
    for off64 in &large_offsets {
        out.extend_from_slice(&off64.to_be_bytes());
    }

    out.extend_from_slice(&pack_checksum);
    let mut sha = Sha1::new();
    sha.update(&out);
    out.extend_from_slice(&sha.finish());
    Ok(out)
}

/// Serializes `entries` according to `spec` (`V1` or `V2 { off64_limit }`).
pub fn write_idx_for_spec(
    spec: IndexVersionSpec,
    entries: &[IdxEntry],
    pack_checksum: [u8; 20],
) -> Result<Vec<u8>, CliError> {
    match spec {
        IndexVersionSpec::V1 => write_idx_v1(entries, pack_checksum),
        IndexVersionSpec::V2 { off64_limit } => {
            write_idx_v2_with_limit(entries, pack_checksum, off64_limit)
        }
    }
}

/// Serializes the entries of an existing `.idx` file into a new byte vector according to
/// `spec` (`V1` or `V2 { off64_limit }`), without mutating disk.
#[must_use = "returns the serialized .idx bytes without writing to disk"]
pub fn rebuild_idx_bytes_with_spec(
    idx_path: &Path,
    pack_path: &Path,
    spec: IndexVersionSpec,
) -> Result<Vec<u8>, CliError> {
    let idx = CliPackIndex::open(idx_path)?;
    let count = idx.object_count();
    let mut entries = Vec::with_capacity(count as usize);

    // If converting v1 -> v2, we need CRCs from raw pack entries; if v2 -> v1 or v2 -> v2,
    // CRCs are already present in the index.
    let raw_crcs: Option<HashMap<u64, u32>> = if idx.version() == 1 && spec.version() == 2 {
        let raw = extract_pack_entries(pack_path, &idx)?;
        Some(raw.into_iter().map(|e| (e.offset, e.crc)).collect())
    } else {
        None
    };

    for i in 0..count {
        let oid = idx.id_at(i)?;
        let offset = idx.offset_at(i)?;
        let crc = if let Some(c) = idx.crc_at(i)? {
            c
        } else if let Some(ref map) = raw_crcs {
            *map.get(&offset).unwrap_or(&0)
        } else {
            0
        };
        entries.push(IdxEntry { oid, offset, crc });
    }
    write_idx_for_spec(spec, &entries, *idx.pack_checksum())
}

// ============================================================================
// `TolerantPackStore` (fallback store for v1 or corrupt `.idx`/`.pack` repos)
// ============================================================================

/// One discovered pack in [`TolerantPackStore`].
#[derive(Debug)]
pub struct TolerantPack {
    pub idx_path: PathBuf,
    pub pack_path: PathBuf,
    pub idx: CliPackIndex,
    /// `Some` only when `.pack` opened cleanly with valid `PACK` v2 header and object count
    /// matching `idx.object_count()`. `None` means the `.idx` is enumerable but `.pack` is
    /// missing or corrupt.
    pub pack_file: Option<File>,
    pub pack_len: u64,
}

/// Fallback object store over loose objects and `<object_dir>/pack` that tolerates `.idx` v1
/// files and corrupt packs/indexes without aborting the entire repository open.
#[derive(Debug)]
pub struct TolerantPackStore {
    object_dir: PathBuf,
    loose: LooseStore,
    packs: Vec<TolerantPack>,
    alternates: Vec<TolerantPackStore>,
}

impl TolerantPackStore {
    /// Opens `object_dir` (plus any readable alternates) while isolating corrupt `.idx`/`.pack`
    /// files individually.
    pub fn open(object_dir: &Path) -> Result<Self, CliError> {
        let mut visited = HashSet::new();
        Self::open_inner(object_dir, true, 0, &mut visited)
    }

    fn open_inner(
        object_dir: &Path,
        include_env_alternates: bool,
        depth: usize,
        visited: &mut HashSet<PathBuf>,
    ) -> Result<Self, CliError> {
        let canon = fs::canonicalize(object_dir).unwrap_or_else(|_| object_dir.to_path_buf());
        visited.insert(canon);

        let loose = LooseStore::new(object_dir.to_path_buf());
        let mut packs = Vec::new();
        let pack_dir = object_dir.join("pack");
        if pack_dir.is_dir() {
            let mut idx_paths: Vec<PathBuf> = Vec::new();
            if let Ok(rd) = fs::read_dir(&pack_dir) {
                for entry in rd.flatten() {
                    let p = entry.path();
                    if p.extension().and_then(|s| s.to_str()) == Some("idx") && p.is_file() {
                        idx_paths.push(p);
                    }
                }
            }
            // Prefer newest packs first (matching Git's pack ordering).
            idx_paths.sort_by(|a, b| {
                let ma = fs::metadata(a).and_then(|m| m.modified()).ok();
                let mb = fs::metadata(b).and_then(|m| m.modified()).ok();
                mb.cmp(&ma).then_with(|| a.cmp(b))
            });

            for idx_path in idx_paths {
                // If `.idx` itself is bogus, skip it entirely (e.g. `t5313.4`).
                let Ok(idx) = CliPackIndex::open(&idx_path) else {
                    continue;
                };
                let pack_path = idx_path.with_extension("pack");
                let (pack_file, pack_len) = open_validated_pack_handle(&pack_path, idx.object_count());
                packs.push(TolerantPack {
                    idx_path,
                    pack_path,
                    idx,
                    pack_file,
                    pack_len,
                });
            }
        }

        let mut alternates = Vec::new();
        if depth < 5 {
            let mut alt_dirs: Vec<PathBuf> = Vec::new();
            if include_env_alternates {
                alt_dirs.extend(crate::repo::Repo::alternate_object_dirs());
            }
            let alt_file = object_dir.join("info/alternates");
            if let Ok(contents) = fs::read_to_string(&alt_file) {
                for line in contents.lines() {
                    let t = line.trim();
                    if t.is_empty() || t.starts_with('#') {
                        continue;
                    }
                    let p = Path::new(t);
                    let resolved = if p.is_absolute() {
                        p.to_path_buf()
                    } else {
                        object_dir.join(p)
                    };
                    alt_dirs.push(resolved);
                }
            }
            for alt in alt_dirs {
                let c = fs::canonicalize(&alt).unwrap_or_else(|_| alt.clone());
                if visited.contains(&c) || !alt.is_dir() {
                    continue;
                }
                if let Ok(store) = Self::open_inner(&alt, false, depth + 1, visited) {
                    alternates.push(store);
                }
            }
        }

        Ok(Self {
            object_dir: object_dir.to_path_buf(),
            loose,
            packs,
            alternates,
        })
    }

    pub fn object_dir(&self) -> &Path {
        &self.object_dir
    }

    pub fn loose(&self) -> &LooseStore {
        &self.loose
    }

    pub fn packs(&self) -> &[TolerantPack] {
        &self.packs
    }

    /// Enumerates every OID in loose storage and in every valid `.idx` (including packs whose
    /// companion `.pack` failed header validation so `--batch-all-objects` can report `missing`).
    pub fn for_each_id(&self, f: &mut dyn FnMut(ObjectId) -> Result<(), CliError>) -> Result<(), CliError> {
        let mut loose_ids = Vec::new();
        self.loose.for_each_id(&mut |id| {
            loose_ids.push(id);
            Ok(())
        })?;
        for id in loose_ids {
            f(id)?;
        }
        for pack in &self.packs {
            for i in 0..pack.idx.object_count() {
                if let Ok(id) = pack.idx.id_at(i) {
                    f(id)?;
                }
            }
        }
        for alt in &self.alternates {
            alt.for_each_id(f)?;
        }
        Ok(())
    }

    /// Resolves a short hex OID prefix across loose objects, valid packs, and alternates.
    pub fn resolve_prefix(&self, prefix: &str) -> Result<Vec<ObjectId>, CliError> {
        let mut found: HashSet<ObjectId> = HashSet::new();
        if prefix.len() >= 2 && prefix.bytes().all(|b| b.is_ascii_hexdigit()) {
            let lower = prefix.to_ascii_lowercase();
            let fan_dir = self.object_dir.join(&lower[..2]);
            if let Ok(rd) = fs::read_dir(&fan_dir) {
                for entry in rd.flatten() {
                    if let Some(name) = entry.file_name().to_str() {
                        if name.len() == 38 {
                            let full = format!("{}{}", &lower[..2], name);
                            if full.starts_with(&lower) {
                                if let Ok(id) = ObjectId::from_hex(&full) {
                                    found.insert(id);
                                }
                            }
                        }
                    }
                }
            }
        }
        for pack in &self.packs {
            if let Ok(matches) = pack.idx.resolve_prefix(prefix) {
                found.extend(matches);
            }
        }
        for alt in &self.alternates {
            if let Ok(matches) = alt.resolve_prefix(prefix) {
                found.extend(matches);
            }
        }
        let mut out: Vec<ObjectId> = found.into_iter().collect();
        out.sort();
        Ok(out)
    }

    /// Reads an object with fallback across loose storage, all readable packs, and alternates.
    pub fn read(&self, oid: &ObjectId) -> Result<Option<(ObjectKind, Vec<u8>)>, CliError> {
        let mut visiting = HashSet::new();
        self.read_depth(oid, 0, &mut visiting)
    }

    fn read_depth(
        &self,
        oid: &ObjectId,
        depth: usize,
        visiting: &mut HashSet<ObjectId>,
    ) -> Result<Option<(ObjectKind, Vec<u8>)>, CliError> {
        if depth > MAX_DELTA_DEPTH {
            return Err(CliError::fatal("delta chain depth exceeded"));
        }
        if !visiting.insert(*oid) {
            return Err(CliError::fatal(
                "delta chain depth exceeded (cyclic delta reference)",
            ));
        }
        let result = self.read_depth_inner(oid, depth, visiting);
        visiting.remove(oid);
        result
    }

    fn read_depth_inner(
        &self,
        oid: &ObjectId,
        depth: usize,
        visiting: &mut HashSet<ObjectId>,
    ) -> Result<Option<(ObjectKind, Vec<u8>)>, CliError> {
        let mut first_err: Option<CliError> = None;
        match self.loose.read(oid) {
            Ok(Some(obj)) => return Ok(Some(obj)),
            Ok(None) => {}
            Err(e) => {
                first_err = Some(CliError::from(e));
            }
        }
        for pack in &self.packs {
            let Some(ref pf) = pack.pack_file else {
                continue;
            };
            let slot = match pack.idx.lookup(oid) {
                Ok(Some(s)) => s,
                Ok(None) => continue,
                Err(e) => {
                    first_err.get_or_insert(e);
                    continue;
                }
            };
            match pack.idx.offset_at(slot) {
                Ok(off) => {
                    match read_pack_object_at(
                        self,
                        pf,
                        pack.pack_len,
                        &pack.idx,
                        off,
                        depth,
                        visiting,
                    ) {
                        Ok(val) => return Ok(Some(val)),
                        Err(e) => {
                            first_err.get_or_insert(e);
                        }
                    }
                }
                Err(e) => {
                    first_err.get_or_insert(e);
                }
            }
        }

        for alt in &self.alternates {
            match alt.read_depth_inner(oid, depth, visiting) {
                Ok(Some(val)) => return Ok(Some(val)),
                Ok(None) => {}
                Err(e) => {
                    first_err.get_or_insert(e);
                }
            }
        }

        if let Some(e) = first_err {
            Err(e)
        } else {
            Ok(None)
        }
    }

    /// Reads only object kind & uncompressed size with fallback across loose/packs/alternates.
    pub fn read_header(&self, oid: &ObjectId) -> Result<Option<(ObjectKind, u64)>, CliError> {
        let mut visiting = HashSet::new();
        self.read_header_depth(oid, 0, &mut visiting)
    }

    fn read_header_depth(
        &self,
        oid: &ObjectId,
        depth: usize,
        visiting: &mut HashSet<ObjectId>,
    ) -> Result<Option<(ObjectKind, u64)>, CliError> {
        if depth > MAX_DELTA_DEPTH {
            return Err(CliError::fatal("delta chain depth exceeded"));
        }
        if !visiting.insert(*oid) {
            return Err(CliError::fatal(
                "delta chain depth exceeded (cyclic delta reference)",
            ));
        }
        let result = self.read_header_depth_inner(oid, depth, visiting);
        visiting.remove(oid);
        result
    }

    fn read_header_depth_inner(
        &self,
        oid: &ObjectId,
        depth: usize,
        visiting: &mut HashSet<ObjectId>,
    ) -> Result<Option<(ObjectKind, u64)>, CliError> {
        if let Ok(Some(hdr)) = self.loose.read_header(oid) {
            return Ok(Some(hdr));
        }

        let mut first_err: Option<CliError> = None;
        for pack in &self.packs {
            let Some(ref pf) = pack.pack_file else {
                continue;
            };
            let slot = match pack.idx.lookup(oid) {
                Ok(Some(s)) => s,
                Ok(None) => continue,
                Err(e) => {
                    first_err.get_or_insert(e);
                    continue;
                }
            };
            match pack.idx.offset_at(slot) {
                Ok(off) => {
                    match read_pack_header_at(
                        self,
                        pf,
                        pack.pack_len,
                        &pack.idx,
                        off,
                        depth,
                        visiting,
                    ) {
                        Ok(val) => return Ok(Some(val)),
                        Err(e) => {
                            first_err.get_or_insert(e);
                        }
                    }
                }
                Err(e) => {
                    first_err.get_or_insert(e);
                }
            }
        }

        for alt in &self.alternates {
            match alt.read_header_depth_inner(oid, depth, visiting) {
                Ok(Some(val)) => return Ok(Some(val)),
                Ok(None) => {}
                Err(e) => {
                    first_err.get_or_insert(e);
                }
            }
        }

        if let Some(e) = first_err {
            Err(e)
        } else {
            Ok(None)
        }
    }

    /// Returns `(disk_size, optional_delta_base_oid)` for `cat-file` batch format placeholders.
    pub fn read_disk_info(&self, oid: &ObjectId) -> Result<Option<(u64, Option<ObjectId>)>, CliError> {
        let loose_path = self.loose.path_for(oid);
        if let Ok(meta) = fs::metadata(&loose_path) {
            return Ok(Some((meta.len(), None)));
        }
        for pack in &self.packs {
            let Some(ref pf) = pack.pack_file else {
                continue;
            };
            let Ok(Some(slot)) = pack.idx.lookup(oid) else {
                continue;
            };
            let Ok(off) = pack.idx.offset_at(slot) else {
                continue;
            };
            let data_end = pack.pack_len.saturating_sub(PACK_TRAILER_BYTES);
            if off < PACK_HEADER_BYTES || off >= data_end {
                continue;
            }
            // Find next offset in this pack to compute exact packed span.
            let mut next_off = data_end;
            for i in 0..pack.idx.object_count() {
                if let Ok(o) = pack.idx.offset_at(i) {
                    if o > off && o < next_off {
                        next_off = o;
                    }
                }
            }
            let disk_size = next_off.saturating_sub(off);
            let parsed = parse_entry_header_at(pf, pack.pack_len, off)?;
            let base_oid = match parsed.kind {
                EntryKind::Obj(_) => None,
                EntryKind::OfsDelta { base_offset } => {
                    // Find OID at base_offset in this pack.
                    let mut found_base = None;
                    for i in 0..pack.idx.object_count() {
                        if pack.idx.offset_at(i).ok() == Some(base_offset) {
                            found_base = pack.idx.id_at(i).ok();
                            break;
                        }
                    }
                    found_base
                }
                EntryKind::RefDelta { base_oid } => Some(base_oid),
            };
            return Ok(Some((disk_size, base_oid)));
        }
        for alt in &self.alternates {
            if let Ok(Some(info)) = alt.read_disk_info(oid) {
                return Ok(Some(info));
            }
        }
        Ok(None)
    }
}

fn open_validated_pack_handle(pack_path: &Path, expected_count: u32) -> (Option<File>, u64) {
    let Ok(file) = File::open(pack_path) else {
        return (None, 0);
    };
    let Ok(meta) = file.metadata() else {
        return (None, 0);
    };
    let len = meta.len();
    if len < PACK_HEADER_BYTES + PACK_TRAILER_BYTES {
        return (None, 0);
    }
    let mut hdr = [0u8; 12];
    if read_exact_at(&file, &mut hdr, 0).is_err() {
        return (None, 0);
    }
    if &hdr[0..4] != b"PACK" {
        return (None, 0);
    }
    let version = u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    let count = u32::from_be_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    if version != 2 || count != expected_count {
        return (None, 0);
    }
    (Some(file), len)
}

// ============================================================================
// Pack entry parsing, inflation, verification & delta chain stats
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum EntryKind {
    Obj(ObjectKind),
    OfsDelta { base_offset: u64 },
    RefDelta { base_oid: ObjectId },
}

#[derive(Clone, Copy, Debug)]
struct ParsedEntryHeader {
    obj_type: u8,
    kind: EntryKind,
    uncompressed_size: u64,
    zlib_offset: u64,
}

fn parse_entry_header_at(
    file: &File,
    pack_len: u64,
    offset: u64,
) -> Result<ParsedEntryHeader, CliError> {
    let data_end = pack_len
        .checked_sub(PACK_TRAILER_BYTES)
        .ok_or_else(|| CliError::fatal("packfile too short"))?;
    if offset < PACK_HEADER_BYTES || offset >= data_end {
        return Err(CliError::fatal(format!(
            "pack offset {} out of bounds (data range {}..{})",
            offset, PACK_HEADER_BYTES, data_end
        )));
    }

    let mut buf = [0u8; 64];
    let avail = ((data_end - offset) as usize).min(buf.len());
    read_exact_at(file, &mut buf[..avail], offset)?;

    let mut pos = 0usize;
    let first = buf[pos];
    pos += 1;
    let obj_type = (first >> 4) & 0x07;
    let mut size: u64 = (first & 0x0f) as u64;
    let mut shift = 4u32;
    let mut cur = first;
    while cur & 0x80 != 0 {
        if pos >= avail || shift >= 64 {
            return Err(CliError::fatal("corrupt pack entry size varint"));
        }
        cur = buf[pos];
        pos += 1;
        let low = (cur & 0x7f) as u64;
        if shift == 63 && low > 1 {
            return Err(CliError::fatal("pack entry size overflow"));
        }
        size |= low << shift;
        shift += 7;
    }

    let kind = match obj_type {
        1 => EntryKind::Obj(ObjectKind::Commit),
        2 => EntryKind::Obj(ObjectKind::Tree),
        3 => EntryKind::Obj(ObjectKind::Blob),
        4 => EntryKind::Obj(ObjectKind::Tag),
        6 => {
            if pos >= avail {
                return Err(CliError::fatal("truncated OFS_DELTA base offset"));
            }
            let mut c = buf[pos];
            pos += 1;
            let mut dist: u64 = (c & 0x7f) as u64;
            while c & 0x80 != 0 {
                if pos >= avail {
                    return Err(CliError::fatal("truncated OFS_DELTA varint"));
                }
                c = buf[pos];
                pos += 1;
                dist = dist
                    .checked_add(1)
                    .and_then(|d| d.checked_shl(7))
                    .map(|d| d | ((c & 0x7f) as u64))
                    .ok_or_else(|| CliError::fatal("OFS_DELTA offset overflow"))?;
            }
            if dist == 0 || dist > offset {
                return Err(CliError::fatal(format!(
                    "invalid OFS_DELTA negative distance {} at offset {}",
                    dist, offset
                )));
            }
            let base_offset = offset - dist;
            if base_offset < PACK_HEADER_BYTES || base_offset >= offset {
                return Err(CliError::fatal(format!(
                    "OFS_DELTA base offset {} out of bounds",
                    base_offset
                )));
            }
            EntryKind::OfsDelta { base_offset }
        }
        7 => {
            if pos + 20 > avail {
                return Err(CliError::fatal("truncated REF_DELTA base OID"));
            }
            let mut oid_bytes = [0u8; 20];
            oid_bytes.copy_from_slice(&buf[pos..pos + 20]);
            pos += 20;
            EntryKind::RefDelta {
                base_oid: ObjectId::from_bytes(oid_bytes),
            }
        }
        _ => {
            return Err(CliError::fatal(format!(
                "invalid pack object type {} at offset {}",
                obj_type, offset
            )));
        }
    };

    let zlib_offset = offset + pos as u64;
    if zlib_offset >= data_end {
        return Err(CliError::fatal("truncated pack entry zlib stream"));
    }

    Ok(ParsedEntryHeader {
        obj_type,
        kind,
        uncompressed_size: size,
        zlib_offset,
    })
}

/// Inflates one zlib stream starting at `zlib_offset`, returning `(inflated_bytes, consumed_len)`.
fn inflate_entry_at(
    file: &File,
    pack_len: u64,
    zlib_offset: u64,
    expected_size: u64,
) -> Result<(Vec<u8>, u64), CliError> {
    let data_end = pack_len
        .checked_sub(PACK_TRAILER_BYTES)
        .ok_or_else(|| CliError::fatal("packfile too short"))?;
    if zlib_offset >= data_end {
        return Err(CliError::fatal("zlib offset out of bounds"));
    }
    let mut inf = InflateStream::new();
    let mut out = Vec::with_capacity((expected_size as usize).min(1024 * 1024));
    let mut in_buf = [0u8; 16 * 1024];
    let mut pos = zlib_offset;
    let mut total_consumed = 0u64;

    while !inf.is_finished() {
        if pos >= data_end {
            return Err(CliError::fatal("truncated zlib stream in packfile"));
        }
        let want = ((data_end - pos) as usize).min(in_buf.len());
        read_exact_at(file, &mut in_buf[..want], pos)?;
        let consumed = inf
            .update_into(&in_buf[..want], &mut out)
            .map_err(|e| CliError::fatal(format!("zlib inflate error in packfile: {}", e)))?;
        pos += consumed as u64;
        total_consumed += consumed as u64;
        if consumed == 0 && !inf.is_finished() {
            return Err(CliError::fatal("stalled zlib inflate in packfile"));
        }
        if out.len() as u64 > expected_size {
            return Err(CliError::fatal("pack entry inflated beyond declared size"));
        }
    }

    if out.len() as u64 != expected_size {
        return Err(CliError::fatal(format!(
            "pack entry size mismatch: got {}, expected {}",
            out.len(),
            expected_size
        )));
    }
    Ok((out, total_consumed))
}

fn read_pack_object_at(
    store: &TolerantPackStore,
    file: &File,
    pack_len: u64,
    idx: &CliPackIndex,
    mut offset: u64,
    mut depth: usize,
    visiting: &mut HashSet<ObjectId>,
) -> Result<(ObjectKind, Vec<u8>), CliError> {
    let mut deltas: Vec<Vec<u8>> = Vec::new();
    let (base_kind, mut resolved) = loop {
        if depth > MAX_DELTA_DEPTH {
            return Err(CliError::fatal("delta chain depth exceeded"));
        }
        let hdr = parse_entry_header_at(file, pack_len, offset)?;
        let (data, _) = inflate_entry_at(file, pack_len, hdr.zlib_offset, hdr.uncompressed_size)?;
        match hdr.kind {
            EntryKind::Obj(k) => break (k, data),
            EntryKind::OfsDelta { base_offset } => {
                deltas.push(data);
                offset = base_offset;
                depth += 1;
            }
            EntryKind::RefDelta { base_oid } => {
                deltas.push(data);
                if let Ok(Some(slot)) = idx.lookup(&base_oid) {
                    offset = idx.offset_at(slot)?;
                    depth += 1;
                } else {
                    break store
                        .read_depth(&base_oid, depth + 1, visiting)?
                        .ok_or_else(|| {
                            CliError::fatal(format!("missing delta base {}", base_oid))
                        })?;
                }
            }
        }
    };

    for delta in deltas.into_iter().rev() {
        resolved = apply_delta(&resolved, &delta)
            .map_err(|e| CliError::fatal(format!("delta apply failed: {}", e)))?;
    }
    Ok((base_kind, resolved))
}

fn read_pack_header_at(
    store: &TolerantPackStore,
    file: &File,
    pack_len: u64,
    idx: &CliPackIndex,
    mut offset: u64,
    mut depth: usize,
    visiting: &mut HashSet<ObjectId>,
) -> Result<(ObjectKind, u64), CliError> {
    let mut top_result_size: Option<u64> = None;
    loop {
        if depth > MAX_DELTA_DEPTH {
            return Err(CliError::fatal("delta chain depth exceeded"));
        }
        let hdr = parse_entry_header_at(file, pack_len, offset)?;
        match hdr.kind {
            EntryKind::Obj(k) => {
                return Ok((k, top_result_size.unwrap_or(hdr.uncompressed_size)));
            }
            EntryKind::OfsDelta { base_offset } => {
                if top_result_size.is_none() {
                    let (delta, _) =
                        inflate_entry_at(file, pack_len, hdr.zlib_offset, hdr.uncompressed_size)?;
                    let dh = parse_delta_header(&delta)
                        .map_err(|e| CliError::fatal(format!("corrupt delta header: {}", e)))?;
                    top_result_size = Some(dh.result_size);
                }
                offset = base_offset;
                depth += 1;
            }
            EntryKind::RefDelta { base_oid } => {
                if top_result_size.is_none() {
                    let (delta, _) =
                        inflate_entry_at(file, pack_len, hdr.zlib_offset, hdr.uncompressed_size)?;
                    let dh = parse_delta_header(&delta)
                        .map_err(|e| CliError::fatal(format!("corrupt delta header: {}", e)))?;
                    top_result_size = Some(dh.result_size);
                }
                if let Ok(Some(slot)) = idx.lookup(&base_oid) {
                    offset = idx.offset_at(slot)?;
                    depth += 1;
                } else {
                    let (base_kind, _) = store
                        .read_header_depth(&base_oid, depth + 1, visiting)?
                        .ok_or_else(|| {
                            CliError::fatal(format!("missing delta base {}", base_oid))
                        })?;
                    return Ok((base_kind, top_result_size.unwrap_or(0)));
                }
            }
        }
    }
}

// ============================================================================
// Delta chain statistics, full pack+idx verification & raw entry extraction
// ============================================================================

/// Histogram of non-delta and delta chain depths in a packfile.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PackChainStats {
    pub non_delta: u64,
    pub chains: BTreeMap<usize, u64>,
}

impl PackChainStats {
    /// Returns the maximum delta chain length present in the pack (`0` if no deltas).
    pub fn max_depth(&self) -> usize {
        self.chains.keys().next_back().copied().unwrap_or(0)
    }
}

/// Formats `stats` matching upstream `git index-pack --verify-stat-only` / `verify-pack -s`.
pub fn format_chain_stats<W: Write>(stats: &PackChainStats, out: &mut W) -> io::Result<()> {
    if stats.non_delta == 1 {
        writeln!(out, "non delta: 1 object")?;
    } else {
        writeln!(out, "non delta: {} objects", stats.non_delta)?;
    }
    for (&depth, &count) in &stats.chains {
        if count == 1 {
            writeln!(out, "chain length = {}: 1 object", depth)?;
        } else {
            writeln!(out, "chain length = {}: {} objects", depth, count)?;
        }
    }
    Ok(())
}

/// Metadata for a single raw packfile entry (supporting cross-pack delta reuse & CRC checks).
#[derive(Clone, Debug)]
pub struct RawPackEntry {
    pub oid: ObjectId,
    pub offset: u64,
    /// Full packed entry byte length (header + optional delta base + zlib stream).
    pub entry_len: u64,
    /// Pack type code: 1=commit, 2=tree, 3=blob, 4=tag, 6=OFS_DELTA, 7=REF_DELTA.
    pub obj_type: u8,
    pub uncompressed_size: u64,
    /// Byte offset inside the `.pack` file where the raw zlib stream begins.
    pub data_offset: u64,
    /// Byte length of the raw zlib stream inside the `.pack` file.
    pub data_len: u64,
    /// Full entry CRC32 (from `.idx` v2 when present, or computed for `.idx` v1).
    pub crc: u32,
    /// Stored `.idx` CRC32 (`Some(crc)` for `.idx` v2, `None` for `.idx` v1).
    pub stored_crc: Option<u32>,
    /// Base object OID if this entry is an `OFS_DELTA` or `REF_DELTA`.
    pub delta_base: Option<ObjectId>,
}

/// Verifies the on-disk CRC32 of a raw pack entry against its stored `.idx` v2 CRC32.
///
/// For `.idx` v1 entries (`stored_crc == None`), returns `Ok(())` because v1 stores no CRCs.
pub fn verify_raw_entry_crc(pack_path: &Path, entry: &RawPackEntry) -> Result<(), CliError> {
    let Some(expected_crc) = entry.stored_crc else {
        return Ok(());
    };
    let raw = read_raw_slice(pack_path, entry.offset, entry.entry_len)?;
    let actual_crc = crc32(&raw);
    if actual_crc != expected_crc {
        return Err(CliError::fatal(format!(
            "CRC32 mismatch for packed object {} at offset {}: expected {:08x}, got {:08x}",
            entry.oid, entry.offset, expected_crc, actual_crc
        )));
    }
    Ok(())
}

/// Extracts metadata for every entry in `pack_path` using `idx` (supports both `.idx` v1 and v2).
pub fn extract_pack_entries(
    pack_path: &Path,
    idx: &CliPackIndex,
) -> Result<Vec<RawPackEntry>, CliError> {
    let pack_file = File::open(pack_path).map_err(|e| {
        CliError::fatal(format!("cannot open packfile '{}': {}", pack_path.display(), e))
    })?;
    let pack_len = pack_file.metadata()?.len();
    let data_end = pack_len
        .checked_sub(PACK_TRAILER_BYTES)
        .ok_or_else(|| CliError::fatal("packfile too short"))?;

    let count = idx.object_count();
    let mut sorted: Vec<(u64, u32, ObjectId)> = Vec::with_capacity(count as usize);
    let mut offset_to_oid: HashMap<u64, ObjectId> = HashMap::with_capacity(count as usize);

    for slot in 0..count {
        let oid = idx.id_at(slot)?;
        let off = idx.offset_at(slot)?;
        if off < PACK_HEADER_BYTES || off >= data_end {
            return Err(CliError::fatal(format!(
                "corrupt pack index: offset {} out of pack bounds",
                off
            )));
        }
        sorted.push((off, slot, oid));
        offset_to_oid.insert(off, oid);
    }
    sorted.sort_unstable_by_key(|&(off, _, _)| off);

    let mut out = Vec::with_capacity(sorted.len());
    for (k, &(off, slot, oid)) in sorted.iter().enumerate() {
        let next_off = sorted
            .get(k + 1)
            .map(|&(o, _, _)| o)
            .unwrap_or(data_end);
        if next_off <= off {
            return Err(CliError::fatal(format!(
                "corrupt pack index: duplicate or overlapping offset {}",
                off
            )));
        }
        let hdr = parse_entry_header_at(&pack_file, pack_len, off)?;
        if hdr.zlib_offset > next_off {
            return Err(CliError::fatal(format!(
                "corrupt pack entry header at offset {} exceeds next entry",
                off
            )));
        }
        let data_len = next_off - hdr.zlib_offset;
        let delta_base = match hdr.kind {
            EntryKind::Obj(_) => None,
            EntryKind::OfsDelta { base_offset } => {
                let b = offset_to_oid.get(&base_offset).copied().ok_or_else(|| {
                    CliError::fatal(format!(
                        "OFS_DELTA at {} references non-entry offset {}",
                        off, base_offset
                    ))
                })?;
                Some(b)
            }
            EntryKind::RefDelta { base_oid } => Some(base_oid),
        };

        let stored_crc = idx.crc_at(slot)?;
        let entry_len = next_off - off;
        let crc = if let Some(c) = stored_crc {
            c
        } else {
            // v1 index has no stored CRC: compute entry CRC over `off..next_off`.
            let mut buf = vec![0u8; entry_len as usize];
            read_exact_at(&pack_file, &mut buf, off)?;
            crc32(&buf)
        };

        out.push(RawPackEntry {
            oid,
            offset: off,
            entry_len,
            obj_type: hdr.obj_type,
            uncompressed_size: hdr.uncompressed_size,
            data_offset: hdr.zlib_offset,
            data_len,
            crc,
            stored_crc,
            delta_base,
        });
    }

    Ok(out)
}

/// Reads an exact raw byte slice `[offset .. offset + len)` from `pack_path`.
pub fn read_raw_slice(pack_path: &Path, offset: u64, len: u64) -> Result<Vec<u8>, CliError> {
    let f = File::open(pack_path)?;
    let mut buf = vec![0u8; len as usize];
    read_exact_at(&f, &mut buf, offset)?;
    Ok(buf)
}

/// Computes exact delta chain depth histogram for `pack_path` + `idx` without re-inflating
/// payloads.
pub fn pack_chain_stats(pack_path: &Path, idx: &CliPackIndex) -> Result<PackChainStats, CliError> {
    let entries = extract_pack_entries(pack_path, idx)?;
    let mut parent_map: HashMap<ObjectId, ObjectId> = HashMap::new();
    for e in &entries {
        if let Some(base) = e.delta_base {
            parent_map.insert(e.oid, base);
        }
    }
    let mut stats = PackChainStats::default();
    for e in &entries {
        let mut depth = 0usize;
        let mut cur = e.oid;
        while let Some(&base) = parent_map.get(&cur) {
            depth += 1;
            if depth > MAX_DELTA_DEPTH {
                return Err(CliError::fatal("delta cycle detected in packfile"));
            }
            cur = base;
        }
        if depth == 0 {
            stats.non_delta += 1;
        } else {
            *stats.chains.entry(depth).or_insert(0) += 1;
        }
    }
    Ok(stats)
}

/// Verified per-object metadata returned by [`verify_pack_and_index_detailed`].
#[derive(Clone, Debug)]
pub struct VerifiedPackEntry {
    pub oid: ObjectId,
    pub kind: ObjectKind,
    pub inflated_size: u64,
    pub size_in_pack: u64,
    pub offset: u64,
    pub depth: usize,
    pub base_oid: Option<ObjectId>,
}

/// Complete verification summary returned by [`verify_pack_and_index_detailed`].
#[derive(Clone, Debug)]
pub struct VerifiedPackInfo {
    pub stats: PackChainStats,
    pub entries: Vec<VerifiedPackEntry>,
}

/// Fully verifies a `.pack` and `.idx` pair (v1 or v2) and returns chain stats.
pub fn verify_pack_and_index(
    pack_path: &Path,
    idx_path: &Path,
) -> Result<PackChainStats, CliError> {
    Ok(verify_pack_and_index_detailed(pack_path, idx_path)?.stats)
}

/// Fully verifies a `.pack` and `.idx` pair (v1 or v2):
/// - Validates `.idx` header, fanout, table sizes, 64-bit offsets, and `.idx` SHA-1 checksum.
/// - Validates `.pack` header (`PACK`, v2, matching object count) and `.pack` SHA-1 checksum.
/// - Walks every pack entry, verifies exact offset alignment, entry CRC32 (for v2 `.idx`),
///   zlib decompression, delta chain reconstruction, and object SHA-1 parity against `.idx`.
/// - Returns both [`PackChainStats`] and offset-ordered [`VerifiedPackEntry`] details.
pub fn verify_pack_and_index_detailed(
    pack_path: &Path,
    idx_path: &Path,
) -> Result<VerifiedPackInfo, CliError> {
    let idx = CliPackIndex::open(idx_path)?;
    idx.verify_checksum()?;

    let pack_file = File::open(pack_path).map_err(|e| {
        CliError::fatal(format!("cannot open packfile '{}': {}", pack_path.display(), e))
    })?;
    let pack_len = pack_file.metadata()?.len();
    if pack_len < PACK_HEADER_BYTES + PACK_TRAILER_BYTES {
        return Err(CliError::fatal(format!(
            "packfile '{}' is too short ({} bytes)",
            pack_path.display(),
            pack_len
        )));
    }
    let data_end = pack_len - PACK_TRAILER_BYTES;

    let mut hdr = [0u8; 12];
    read_exact_at(&pack_file, &mut hdr, 0)?;
    if &hdr[0..4] != b"PACK" {
        return Err(CliError::fatal("invalid packfile magic"));
    }
    let version = u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if version != 2 {
        return Err(CliError::fatal(format!(
            "unsupported packfile version {}",
            version
        )));
    }
    let pack_count = u32::from_be_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    if pack_count != idx.object_count() {
        return Err(CliError::fatal(format!(
            "packfile object count ({}) disagrees with index ({})",
            pack_count,
            idx.object_count()
        )));
    }

    // Verify packfile SHA-1 checksum against both pack trailer and idx pack_checksum.
    let mut pack_trailer = [0u8; 20];
    read_exact_at(&pack_file, &mut pack_trailer, data_end)?;
    if &pack_trailer != idx.pack_checksum() {
        return Err(CliError::fatal(
            "packfile checksum does not match index pack checksum",
        ));
    }
    let mut sha = Sha1::new();
    let mut buf = [0u8; 64 * 1024];
    let mut pos = 0u64;
    while pos < data_end {
        let want = ((data_end - pos) as usize).min(buf.len());
        read_exact_at(&pack_file, &mut buf[..want], pos)?;
        sha.update(&buf[..want]);
        pos += want as u64;
    }
    if sha.finish() != pack_trailer {
        return Err(CliError::fatal("packfile SHA-1 checksum mismatch"));
    }

    // Collect and validate all index offsets before traversing pack entries.
    let mut idx_by_offset: HashMap<u64, (ObjectId, Option<u32>)> =
        HashMap::with_capacity(pack_count as usize);
    for slot in 0..pack_count {
        let oid = idx.id_at(slot)?;
        let off = idx.offset_at(slot)?;
        if off < PACK_HEADER_BYTES || off >= data_end {
            return Err(CliError::fatal(format!(
                "corrupt pack index: offset {} out of pack bounds (data {}..{})",
                off, PACK_HEADER_BYTES, data_end
            )));
        }
        let crc = idx.crc_at(slot)?;
        if idx_by_offset.insert(off, (oid, crc)).is_some() {
            return Err(CliError::fatal(format!(
                "duplicate offset {} in pack index",
                off
            )));
        }
    }

    // Walk every pack entry sequentially from byte 12 to `data_end`.
    enum Pending {
        Ofs {
            offset: u64,
            size_in_pack: u64,
            expected_oid: ObjectId,
            base_offset: u64,
            delta: Vec<u8>,
        },
        Ref {
            offset: u64,
            size_in_pack: u64,
            expected_oid: ObjectId,
            base_oid: ObjectId,
            delta: Vec<u8>,
        },
    }

    let mut cur_off = PACK_HEADER_BYTES;
    let mut resolved_by_off: HashMap<u64, (ObjectKind, Vec<u8>, usize)> =
        HashMap::with_capacity(pack_count as usize);
    let mut resolved_by_oid: HashMap<ObjectId, (ObjectKind, Vec<u8>, usize)> =
        HashMap::with_capacity(pack_count as usize);
    let mut pending: Vec<Pending> = Vec::new();
    let mut stats = PackChainStats::default();
    let mut verified_entries: Vec<VerifiedPackEntry> = Vec::with_capacity(pack_count as usize);

    for _ in 0..pack_count {
        let Some(&(expected_oid, expected_crc)) = idx_by_offset.get(&cur_off) else {
            return Err(CliError::fatal(format!(
                "pack entry at offset {} missing from index",
                cur_off
            )));
        };
        let eh = parse_entry_header_at(&pack_file, pack_len, cur_off)?;
        let (inflated, consumed) =
            inflate_entry_at(&pack_file, pack_len, eh.zlib_offset, eh.uncompressed_size)?;
        let entry_end = eh.zlib_offset + consumed;
        let size_in_pack = entry_end - cur_off;

        // Verify v2 entry CRC32 when present in index.
        if let Some(exp_crc) = expected_crc {
            let entry_len = size_in_pack as usize;
            let mut raw = vec![0u8; entry_len];
            read_exact_at(&pack_file, &mut raw, cur_off)?;
            let actual_crc = crc32(&raw);
            if actual_crc != exp_crc {
                return Err(CliError::fatal(format!(
                    "CRC32 mismatch for object {} at offset {}: expected {:08x}, got {:08x}",
                    expected_oid, cur_off, exp_crc, actual_crc
                )));
            }
        }

        match eh.kind {
            EntryKind::Obj(kind) => {
                let actual_oid = rgit_object::hash_object(kind, &inflated);
                if actual_oid != expected_oid {
                    return Err(CliError::fatal(format!(
                        "object hash mismatch at offset {}: index has {}, pack has {}",
                        cur_off, expected_oid, actual_oid
                    )));
                }
                stats.non_delta += 1;
                verified_entries.push(VerifiedPackEntry {
                    oid: expected_oid,
                    kind,
                    inflated_size: inflated.len() as u64,
                    size_in_pack,
                    offset: cur_off,
                    depth: 0,
                    base_oid: None,
                });
                resolved_by_off.insert(cur_off, (kind, inflated.clone(), 0));
                resolved_by_oid
                    .entry(actual_oid)
                    .or_insert((kind, inflated, 0));
            }
            EntryKind::OfsDelta { base_offset } => {
                if !idx_by_offset.contains_key(&base_offset) {
                    return Err(CliError::fatal(format!(
                        "OFS_DELTA at {} references invalid base offset {}",
                        cur_off, base_offset
                    )));
                }
                pending.push(Pending::Ofs {
                    offset: cur_off,
                    size_in_pack,
                    expected_oid,
                    base_offset,
                    delta: inflated,
                });
            }
            EntryKind::RefDelta { base_oid } => {
                pending.push(Pending::Ref {
                    offset: cur_off,
                    size_in_pack,
                    expected_oid,
                    base_oid,
                    delta: inflated,
                });
            }
        }

        cur_off = entry_end;
    }

    if cur_off != data_end {
        return Err(CliError::fatal(format!(
            "trailing garbage in packfile: ended at {}, expected {}",
            cur_off, data_end
        )));
    }

    // Resolve all deltas iteratively and verify hashes + chain depths.
    while !pending.is_empty() {
        let mut next_pending = Vec::new();
        let mut progressed = false;
        for item in pending {
            match item {
                Pending::Ofs {
                    offset,
                    size_in_pack,
                    expected_oid,
                    base_offset,
                    delta,
                } => {
                    if let Some((kind, base_data, base_depth)) = resolved_by_off.get(&base_offset) {
                        let kind = *kind;
                        let depth = base_depth + 1;
                        if depth > MAX_DELTA_DEPTH {
                            return Err(CliError::fatal("delta chain depth exceeded"));
                        }
                        let resolved = apply_delta(base_data, &delta)
                            .map_err(|e| CliError::fatal(format!("delta apply failed: {}", e)))?;
                        let actual_oid = rgit_object::hash_object(kind, &resolved);
                        if actual_oid != expected_oid {
                            return Err(CliError::fatal(format!(
                                "delta object hash mismatch at offset {}: index has {}, computed {}",
                                offset, expected_oid, actual_oid
                            )));
                        }
                        let base_oid = idx_by_offset.get(&base_offset).map(|&(id, _)| id);
                        *stats.chains.entry(depth).or_insert(0) += 1;
                        verified_entries.push(VerifiedPackEntry {
                            oid: expected_oid,
                            kind,
                            inflated_size: resolved.len() as u64,
                            size_in_pack,
                            offset,
                            depth,
                            base_oid,
                        });
                        resolved_by_off.insert(offset, (kind, resolved.clone(), depth));
                        resolved_by_oid
                            .entry(actual_oid)
                            .or_insert((kind, resolved, depth));
                        progressed = true;
                    } else {
                        next_pending.push(Pending::Ofs {
                            offset,
                            size_in_pack,
                            expected_oid,
                            base_offset,
                            delta,
                        });
                    }
                }
                Pending::Ref {
                    offset,
                    size_in_pack,
                    expected_oid,
                    base_oid,
                    delta,
                } => {
                    if let Some((kind, base_data, base_depth)) = resolved_by_oid.get(&base_oid) {
                        let kind = *kind;
                        let depth = base_depth + 1;
                        if depth > MAX_DELTA_DEPTH {
                            return Err(CliError::fatal("delta chain depth exceeded"));
                        }
                        let resolved = apply_delta(base_data, &delta)
                            .map_err(|e| CliError::fatal(format!("delta apply failed: {}", e)))?;
                        let actual_oid = rgit_object::hash_object(kind, &resolved);
                        if actual_oid != expected_oid {
                            return Err(CliError::fatal(format!(
                                "delta object hash mismatch at offset {}: index has {}, computed {}",
                                offset, expected_oid, actual_oid
                            )));
                        }
                        *stats.chains.entry(depth).or_insert(0) += 1;
                        verified_entries.push(VerifiedPackEntry {
                            oid: expected_oid,
                            kind,
                            inflated_size: resolved.len() as u64,
                            size_in_pack,
                            offset,
                            depth,
                            base_oid: Some(base_oid),
                        });
                        resolved_by_off.insert(offset, (kind, resolved.clone(), depth));
                        resolved_by_oid
                            .entry(actual_oid)
                            .or_insert((kind, resolved, depth));
                        progressed = true;
                    } else {
                        next_pending.push(Pending::Ref {
                            offset,
                            size_in_pack,
                            expected_oid,
                            base_oid,
                            delta,
                        });
                    }
                }
            }
        }
        if !progressed {
            return Err(CliError::fatal(
                "unresolved delta or delta cycle in packfile",
            ));
        }
        pending = next_pending;
    }

    verified_entries.sort_unstable_by_key(|e| e.offset);
    Ok(VerifiedPackInfo {
        stats,
        entries: verified_entries,
    })
}

/// Output of [`index_pack_file_to_entries`] and [`index_pack_file_to_entries_checked`].
#[derive(Clone, Debug)]
pub struct IndexPackResult {
    pub entries: Vec<IdxEntry>,
    pub pack_checksum: [u8; 20],
    pub delta_count: u32,
    pub warnings: Vec<String>,
    /// Referenced OIDs `(source_oid, source_kind, target_oid)` that are not present in the pack
    /// itself (populated when `strict` or `check_self_contained` is enabled).
    pub missing_in_pack_refs: Vec<(ObjectId, ObjectKind, ObjectId)>,
}

/// Computes the canonical 20-byte pack name hash (SHA-1 of sorted OIDs).
pub fn pack_name_hash_from_entries(entries: &[IdxEntry]) -> ObjectId {
    let mut sorted: Vec<IdxEntry> = entries.to_vec();
    sorted.sort_by(|a, b| a.oid.cmp(&b.oid).then_with(|| a.offset.cmp(&b.offset)));
    let mut sha = Sha1::new();
    for e in &sorted {
        sha.update(e.oid.as_bytes());
    }
    ObjectId::from_bytes(sha.finish())
}

/// Validates and indexes a `.pack` v2 file without touching any `.idx` file on disk.
///
/// Supports optional duplicate tolerance (`allow_duplicates`), strict object structural checks
/// including `missingTaggerEntry` warnings (`strict`), and self-contained connectivity checks
/// (`check_self_contained`).
pub fn index_pack_file_to_entries(
    pack_path: &Path,
    allow_duplicates: bool,
    strict: bool,
    check_self_contained: bool,
) -> Result<IndexPackResult, CliError> {
    index_pack_file_to_entries_checked::<
        fn(&ObjectId) -> Result<Option<(ObjectKind, Vec<u8>)>, CliError>,
    >(
        pack_path,
        allow_duplicates,
        strict,
        check_self_contained,
        None,
    )
}

/// Validates and indexes a `.pack` v2 file with optional local-repository SHA-1 collision checking.
///
/// When `existing_reader` is `Some(f)`, every resolved object `(oid, kind, payload)` is compared
/// against any pre-existing local copy returned by `f(&oid)`:
/// - `Ok(None)`: object does not exist locally.
/// - `Ok(Some((local_kind, local_data)))`: if type or bytes differ, fails with
///   `SHA1 COLLISION FOUND WITH <oid> !`.
/// - `Err(err)`: local object exists but is corrupt (bad zlib/header/CRC); propagates `err`
///   without emitting a misleading collision message.
pub fn index_pack_file_to_entries_checked<F>(
    pack_path: &Path,
    allow_duplicates: bool,
    strict: bool,
    check_self_contained: bool,
    mut existing_reader: Option<F>,
) -> Result<IndexPackResult, CliError>
where
    F: FnMut(&ObjectId) -> Result<Option<(ObjectKind, Vec<u8>)>, CliError>,
{
    let pack_file = File::open(pack_path).map_err(|e| {
        CliError::fatal(format!("cannot open packfile '{}': {}", pack_path.display(), e))
    })?;
    let pack_len = pack_file.metadata()?.len();
    if pack_len < PACK_HEADER_BYTES + PACK_TRAILER_BYTES {
        return Err(CliError::fatal(format!(
            "packfile '{}' is too short ({} bytes)",
            pack_path.display(),
            pack_len
        )));
    }
    let data_end = pack_len - PACK_TRAILER_BYTES;

    let mut hdr = [0u8; 12];
    read_exact_at(&pack_file, &mut hdr, 0)?;
    if &hdr[0..4] != b"PACK" {
        return Err(CliError::fatal("invalid packfile header"));
    }
    let version = u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if version != 2 {
        return Err(CliError::fatal(format!(
            "unsupported pack version {}",
            version
        )));
    }
    let count = u32::from_be_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);

    let mut pack_checksum = [0u8; 20];
    read_exact_at(&pack_file, &mut pack_checksum, data_end)?;
    let mut sha = Sha1::new();
    let mut buf = [0u8; 64 * 1024];
    let mut pos = 0u64;
    while pos < data_end {
        let want = ((data_end - pos) as usize).min(buf.len());
        read_exact_at(&pack_file, &mut buf[..want], pos)?;
        sha.update(&buf[..want]);
        pos += want as u64;
    }
    if sha.finish() != pack_checksum {
        return Err(CliError::fatal("packfile checksum mismatch"));
    }

    enum PendingDelta {
        Ofs {
            offset: u64,
            crc: u32,
            base_offset: u64,
            delta: Vec<u8>,
        },
        Ref {
            offset: u64,
            crc: u32,
            base_oid: ObjectId,
            delta: Vec<u8>,
        },
    }

    let mut cur_off = PACK_HEADER_BYTES;
    let mut entries: Vec<IdxEntry> = Vec::with_capacity(count as usize);
    let mut seen_oids: HashSet<ObjectId> = HashSet::with_capacity(count as usize);
    let mut resolved_by_off: HashMap<u64, (ObjectKind, Vec<u8>, usize)> =
        HashMap::with_capacity(count as usize);
    let mut resolved_by_oid: HashMap<ObjectId, (ObjectKind, Vec<u8>, usize)> =
        HashMap::with_capacity(count as usize);
    let mut pending: Vec<PendingDelta> = Vec::new();
    let mut delta_count: u32 = 0;
    let mut warnings: Vec<String> = Vec::new();
    let mut refs_to_check: Vec<(ObjectId, ObjectKind, Vec<ObjectId>)> = Vec::new();

    let mut check_object = |oid: ObjectId,
                            kind: ObjectKind,
                            payload: &[u8],
                            prev: Option<&(ObjectKind, Vec<u8>, usize)>|
     -> Result<(), CliError> {
        if let Some((prev_kind, prev_data, _)) = prev {
            if *prev_kind != kind || prev_data.as_slice() != payload {
                return Err(CliError::fatal(format!(
                    "SHA1 COLLISION FOUND WITH {} !",
                    oid
                )));
            }
        }
        if let Some(ref mut read_existing) = existing_reader {
            if let Some((local_kind, local_data)) = read_existing(&oid)? {
                if local_kind != kind || local_data.as_slice() != payload {
                    return Err(CliError::fatal(format!(
                        "SHA1 COLLISION FOUND WITH {} !",
                        oid
                    )));
                }
            }
        }
        if !strict && !check_self_contained {
            return Ok(());
        }
        match kind {
            ObjectKind::Blob => {}
            ObjectKind::Commit => {
                let commit = Commit::parse(payload).map_err(|e| {
                    CliError::fatal(format!("fsck error in commit {}: {}", oid, e))
                })?;
                let mut refs = Vec::with_capacity(1 + commit.parents().len());
                refs.push(*commit.tree());
                refs.extend_from_slice(commit.parents());
                refs_to_check.push((oid, ObjectKind::Commit, refs));
            }
            ObjectKind::Tree => {
                let tree = Tree::parse(payload)
                    .map_err(|e| CliError::fatal(format!("fsck error in tree {}: {}", oid, e)))?;
                if strict {
                    for w in tree.entries().windows(2) {
                        if w[0].name() == w[1].name() {
                            return Err(CliError::fatal(format!(
                                "duplicate entry in tree {}",
                                oid
                            )));
                        }
                    }
                }
                let refs: Vec<ObjectId> = tree
                    .entries()
                    .iter()
                    .filter(|e| e.mode() != FileMode::Gitlink)
                    .map(|e| *e.id())
                    .collect();
                refs_to_check.push((oid, ObjectKind::Tree, refs));
            }
            ObjectKind::Tag => {
                let tag = Tag::parse(payload)
                    .map_err(|e| CliError::fatal(format!("fsck error in tag {}: {}", oid, e)))?;
                if strict && tag.tagger().is_none() {
                    warnings.push(format!(
                        "warning: object {}: missingTaggerEntry: invalid format - expected 'tagger' line",
                        oid
                    ));
                }
                refs_to_check.push((oid, ObjectKind::Tag, vec![*tag.object()]));
            }
        }
        Ok(())
    };

    for _ in 0..count {
        let eh = parse_entry_header_at(&pack_file, pack_len, cur_off)?;
        let (inflated, consumed) =
            inflate_entry_at(&pack_file, pack_len, eh.zlib_offset, eh.uncompressed_size)?;
        let entry_end = eh.zlib_offset + consumed;
        let entry_len = (entry_end - cur_off) as usize;
        let mut raw = vec![0u8; entry_len];
        read_exact_at(&pack_file, &mut raw, cur_off)?;
        let entry_crc = crc32(&raw);

        match eh.kind {
            EntryKind::Obj(kind) => {
                let oid = rgit_object::hash_object(kind, &inflated);
                if !seen_oids.insert(oid) && !allow_duplicates {
                    return Err(CliError::fatal(format!(
                        "duplicate object {} in packfile",
                        oid
                    )));
                }
                check_object(oid, kind, &inflated, resolved_by_oid.get(&oid))?;
                entries.push(IdxEntry {
                    oid,
                    offset: cur_off,
                    crc: entry_crc,
                });
                resolved_by_off.insert(cur_off, (kind, inflated.clone(), 0));
                resolved_by_oid.entry(oid).or_insert((kind, inflated, 0));
            }
            EntryKind::OfsDelta { base_offset } => {
                delta_count += 1;
                pending.push(PendingDelta::Ofs {
                    offset: cur_off,
                    crc: entry_crc,
                    base_offset,
                    delta: inflated,
                });
            }
            EntryKind::RefDelta { base_oid } => {
                delta_count += 1;
                pending.push(PendingDelta::Ref {
                    offset: cur_off,
                    crc: entry_crc,
                    base_oid,
                    delta: inflated,
                });
            }
        }

        cur_off = entry_end;
    }

    if cur_off != data_end {
        return Err(CliError::fatal(format!(
            "trailing garbage in packfile: ended at {}, expected {}",
            cur_off, data_end
        )));
    }

    while !pending.is_empty() {
        let mut next_pending = Vec::new();
        let mut progressed = false;
        for d in pending {
            match d {
                PendingDelta::Ofs {
                    offset,
                    crc,
                    base_offset,
                    delta,
                } => {
                    if let Some((kind, base_data, base_depth)) = resolved_by_off.get(&base_offset) {
                        let kind = *kind;
                        let depth = base_depth + 1;
                        if depth > MAX_DELTA_DEPTH {
                            return Err(CliError::fatal("delta chain depth exceeded"));
                        }
                        let resolved = apply_delta(base_data, &delta)
                            .map_err(|e| CliError::fatal(format!("delta apply failed: {}", e)))?;
                        let oid = rgit_object::hash_object(kind, &resolved);
                        if !seen_oids.insert(oid) && !allow_duplicates {
                            return Err(CliError::fatal(format!(
                                "duplicate object {} in packfile",
                                oid
                            )));
                        }
                        check_object(oid, kind, &resolved, resolved_by_oid.get(&oid))?;
                        entries.push(IdxEntry { oid, offset, crc });
                        resolved_by_off.insert(offset, (kind, resolved.clone(), depth));
                        resolved_by_oid.entry(oid).or_insert((kind, resolved, depth));
                        progressed = true;
                    } else {
                        next_pending.push(PendingDelta::Ofs {
                            offset,
                            crc,
                            base_offset,
                            delta,
                        });
                    }
                }
                PendingDelta::Ref {
                    offset,
                    crc,
                    base_oid,
                    delta,
                } => {
                    if let Some((kind, base_data, base_depth)) = resolved_by_oid.get(&base_oid) {
                        let kind = *kind;
                        let depth = base_depth + 1;
                        if depth > MAX_DELTA_DEPTH {
                            return Err(CliError::fatal("delta chain depth exceeded"));
                        }
                        let resolved = apply_delta(base_data, &delta)
                            .map_err(|e| CliError::fatal(format!("delta apply failed: {}", e)))?;
                        let oid = rgit_object::hash_object(kind, &resolved);
                        if !seen_oids.insert(oid) && !allow_duplicates {
                            return Err(CliError::fatal(format!(
                                "duplicate object {} in packfile",
                                oid
                            )));
                        }
                        check_object(oid, kind, &resolved, resolved_by_oid.get(&oid))?;
                        entries.push(IdxEntry { oid, offset, crc });
                        resolved_by_off.insert(offset, (kind, resolved.clone(), depth));
                        resolved_by_oid.entry(oid).or_insert((kind, resolved, depth));
                        progressed = true;
                    } else {
                        next_pending.push(PendingDelta::Ref {
                            offset,
                            crc,
                            base_oid,
                            delta,
                        });
                    }
                }
            }
        }
        if !progressed {
            return Err(CliError::fatal(
                "unresolved delta or delta cycle in packfile",
            ));
        }
        pending = next_pending;
    }

    let mut missing_in_pack_refs: Vec<(ObjectId, ObjectKind, ObjectId)> = Vec::new();
    for (oid, kind, refs) in &refs_to_check {
        for &target in refs {
            if !seen_oids.contains(&target) {
                if check_self_contained {
                    return Err(CliError::fatal(format!(
                        "pack is not self-contained: {} {} references missing object {}",
                        kind.as_str(),
                        oid,
                        target
                    )));
                }
                missing_in_pack_refs.push((*oid, *kind, target));
            }
        }
    }

    entries.sort_by(|a, b| a.oid.cmp(&b.oid).then_with(|| a.offset.cmp(&b.offset)));
    Ok(IndexPackResult {
        entries,
        pack_checksum,
        delta_count,
        warnings,
        missing_in_pack_refs,
    })
}

/// Encodes a positive `OFS_DELTA` negative distance (`entry_offset - base_offset`).
pub fn encode_ofs_delta_dist(mut dist: u64, out: &mut Vec<u8>) {
    let mut buf = [0u8; 10];
    let mut pos = buf.len() - 1;
    buf[pos] = (dist & 0x7f) as u8;
    loop {
        dist >>= 7;
        if dist == 0 {
            break;
        }
        dist -= 1;
        pos -= 1;
        buf[pos] = 0x80 | ((dist & 0x7f) as u8);
    }
    out.extend_from_slice(&buf[pos..]);
}

fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> Result<(), CliError> {
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(CliError::fatal("unexpected EOF while reading pack/index"));
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_hash_zlib::{deflate_zlib, CompressionLevel};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit_pack_idx_test_{}_{}_{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn build_minimal_pack(objects: &[(ObjectKind, &[u8])]) -> (Vec<u8>, Vec<IdxEntry>, [u8; 20]) {
        let mut pack = Vec::new();
        pack.extend_from_slice(b"PACK");
        pack.extend_from_slice(&2u32.to_be_bytes());
        pack.extend_from_slice(&(objects.len() as u32).to_be_bytes());

        let mut entries = Vec::new();
        for &(kind, data) in objects {
            let off = pack.len() as u64;
            let ty: u8 = match kind {
                ObjectKind::Commit => 1,
                ObjectKind::Tree => 2,
                ObjectKind::Blob => 3,
                ObjectKind::Tag => 4,
            };
            let mut size = data.len() as u64;
            let mut b = ((ty & 0x07) << 4) | ((size & 0x0f) as u8);
            size >>= 4;
            while size > 0 {
                pack.push(b | 0x80);
                b = (size & 0x7f) as u8;
                size >>= 7;
            }
            pack.push(b);
            let z = deflate_zlib(data, CompressionLevel::Default).unwrap();
            pack.extend_from_slice(&z);
            let crc = crc32(&pack[off as usize..]);
            let oid = rgit_object::hash_object(kind, data);
            entries.push(IdxEntry {
                oid,
                offset: off,
                crc,
            });
        }

        let mut sha = Sha1::new();
        sha.update(&pack);
        let pack_checksum = sha.finish();
        pack.extend_from_slice(&pack_checksum);
        (pack, entries, pack_checksum)
    }

    #[test]
    fn index_version_spec_parsing_and_rejection() {
        assert_eq!(IndexVersionSpec::parse("1").unwrap(), IndexVersionSpec::V1);
        assert_eq!(
            IndexVersionSpec::parse("2").unwrap(),
            IndexVersionSpec::V2 { off64_limit: None }
        );
        assert_eq!(
            IndexVersionSpec::parse("2,0x40000").unwrap(),
            IndexVersionSpec::V2 {
                off64_limit: Some(0x40000)
            }
        );
        assert_eq!(
            IndexVersionSpec::parse("2,1024").unwrap(),
            IndexVersionSpec::V2 {
                off64_limit: Some(1024)
            }
        );
        assert_eq!(
            IndexVersionSpec::parse("2,0").unwrap(),
            IndexVersionSpec::V2 {
                off64_limit: Some(0)
            }
        );

        assert!(IndexVersionSpec::parse("").is_err());
        assert!(IndexVersionSpec::parse("2,").is_err());
        assert!(IndexVersionSpec::parse("1,100").is_err());
        assert!(IndexVersionSpec::parse("3").is_err());
        assert!(IndexVersionSpec::parse("2,0x").is_err());
        assert!(IndexVersionSpec::parse("2,notanumber").is_err());
    }

    #[test]
    fn idx_v1_and_v2_roundtrip_with_off64_limit() {
        let dir = temp_dir("roundtrip");
        let (pack_bytes, entries, pack_checksum) = build_minimal_pack(&[
            (ObjectKind::Blob, b"hello world\n"),
            (ObjectKind::Blob, b"second blob payload\n"),
        ]);
        let pack_path = dir.join("test.pack");
        fs::write(&pack_path, &pack_bytes).unwrap();

        // v1 roundtrip
        let v1_bytes = write_idx_v1(&entries, pack_checksum).unwrap();
        let v1_path = dir.join("test.idx");
        fs::write(&v1_path, &v1_bytes).unwrap();
        let idx1 = CliPackIndex::open(&v1_path).unwrap();
        assert_eq!(idx1.version(), 1);
        assert_eq!(idx1.object_count(), 2);
        idx1.verify_checksum().unwrap();
        for e in &entries {
            let slot = idx1.lookup(&e.oid).unwrap().expect("found in v1");
            assert_eq!(idx1.offset_at(slot).unwrap(), e.offset);
            assert_eq!(idx1.crc_at(slot).unwrap(), None);
        }
        let stats1 = verify_pack_and_index(&pack_path, &v1_path).unwrap();
        assert_eq!(stats1.non_delta, 2);
        assert!(stats1.chains.is_empty());

        // v2 with low off64_limit forcing 64-bit extended offset table usage
        let v2_bytes = write_idx_v2_with_limit(&entries, pack_checksum, Some(20)).unwrap();
        fs::write(&v1_path, &v2_bytes).unwrap();
        let idx2 = CliPackIndex::open(&v1_path).unwrap();
        assert_eq!(idx2.version(), 2);
        assert!(idx2.off64_count() >= 1);
        idx2.verify_checksum().unwrap();
        for e in &entries {
            let slot = idx2.lookup(&e.oid).unwrap().expect("found in v2");
            assert_eq!(idx2.offset_at(slot).unwrap(), e.offset);
            assert_eq!(idx2.crc_at(slot).unwrap(), Some(e.crc));
        }
        let stats2 = verify_pack_and_index(&pack_path, &v1_path).unwrap();
        assert_eq!(stats2.non_delta, 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn idx_bounds_checks_reject_corrupt_fanout_and_ext_table() {
        let dir = temp_dir("bounds");
        let (pack_bytes, entries, pack_checksum) =
            build_minimal_pack(&[(ObjectKind::Blob, b"bounds test\n")]);
        let pack_path = dir.join("bad.pack");
        let idx_path = dir.join("bad.idx");
        fs::write(&pack_path, &pack_bytes).unwrap();

        // Non-monotonic fanout in v2 (simulating t5313.4).
        let mut bad_fanout = write_idx_v2_with_limit(&entries, pack_checksum, None).unwrap();
        bad_fanout[255 * 4..255 * 4 + 4].copy_from_slice(&[0xff, 0, 0, 0]);
        fs::write(&idx_path, &bad_fanout).unwrap();
        assert!(CliPackIndex::open(&idx_path).is_err());

        // Out-of-bounds 64-bit offset table index (simulating t5313.7).
        let mut bad_ext = write_idx_v2_with_limit(&entries, pack_checksum, None).unwrap();
        let off32_pos = 8 + 1024 + 20 + 4;
        bad_ext[off32_pos..off32_pos + 4].copy_from_slice(&[0xff, 0, 0, 0]);
        fs::write(&idx_path, &bad_ext).unwrap();
        let idx = CliPackIndex::open(&idx_path).unwrap();
        assert!(idx.offset_at(0).is_err());
        assert!(verify_pack_and_index(&pack_path, &idx_path).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tolerant_pack_store_distinguishes_pack_mismatch_from_bogus_idx() {
        let dir = temp_dir("tolerant");
        let obj_dir = dir.join("objects");
        let pack_dir = obj_dir.join("pack");
        fs::create_dir_all(&pack_dir).unwrap();

        let (mut pack_bytes, entries, pack_checksum) =
            build_minimal_pack(&[(ObjectKind::Blob, b"tolerant payload\n")]);
        let target_oid = entries[0].oid;
        let idx_bytes = write_idx_v2_with_limit(&entries, pack_checksum, None).unwrap();

        // Case 1: valid .idx + corrupt .pack object count -> enumerable, but read returns None.
        pack_bytes[8..12].copy_from_slice(&[0xff, 0, 0, 0]);
        fs::write(pack_dir.join("pack-corrupt.pack"), &pack_bytes).unwrap();
        fs::write(pack_dir.join("pack-corrupt.idx"), &idx_bytes).unwrap();

        let store = TolerantPackStore::open(&obj_dir).unwrap();
        let mut ids = Vec::new();
        store
            .for_each_id(&mut |id| {
                ids.push(id);
                Ok(())
            })
            .unwrap();
        assert_eq!(ids, vec![target_oid]);
        assert!(store.read(&target_oid).unwrap().is_none());

        // Case 2: add a second healthy copy -> fallback read succeeds!
        let (good_pack, _, _) =
            build_minimal_pack(&[(ObjectKind::Blob, b"tolerant payload\n")]);
        fs::write(pack_dir.join("pack-good.pack"), &good_pack).unwrap();
        fs::write(pack_dir.join("pack-good.idx"), &idx_bytes).unwrap();
        let store2 = TolerantPackStore::open(&obj_dir).unwrap();
        let (kind, data) = store2.read(&target_oid).unwrap().expect("fallback read");
        assert_eq!(kind, ObjectKind::Blob);
        assert_eq!(data, b"tolerant payload\n");

        // Case 3: bogus .idx alone -> not even enumerated.
        fs::remove_file(pack_dir.join("pack-good.pack")).unwrap();
        fs::remove_file(pack_dir.join("pack-good.idx")).unwrap();
        let mut bogus_idx = idx_bytes;
        bogus_idx[255 * 4..255 * 4 + 4].copy_from_slice(&[0xff, 0, 0, 0]);
        fs::write(pack_dir.join("pack-corrupt.idx"), &bogus_idx).unwrap();
        let store3 = TolerantPackStore::open(&obj_dir).unwrap();
        let mut ids3 = Vec::new();
        store3
            .for_each_id(&mut |id| {
                ids3.push(id);
                Ok(())
            })
            .unwrap();
        assert!(ids3.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tolerant_pack_store_read_header_enforces_depth_limit_on_cross_pack_ref_delta_cycle() {
        fn build_ref_delta_pack(
            entry_oid: ObjectId,
            base_oid: ObjectId,
        ) -> (Vec<u8>, Vec<u8>) {
            // Minimal valid delta stream: source_size=1, result_size=1, insert 1 byte ('x').
            let delta = [0x01u8, 0x01, 0x01, b'x'];
            let mut pack = Vec::new();
            pack.extend_from_slice(b"PACK");
            pack.extend_from_slice(&2u32.to_be_bytes());
            pack.extend_from_slice(&1u32.to_be_bytes());
            let off = pack.len() as u64;
            // obj_type = 7 (REF_DELTA), uncompressed_size = delta.len() = 4.
            pack.push((7u8 << 4) | (delta.len() as u8));
            pack.extend_from_slice(base_oid.as_bytes());
            let z = deflate_zlib(&delta, CompressionLevel::Default).unwrap();
            pack.extend_from_slice(&z);
            let crc = crc32(&pack[off as usize..]);
            let mut sha = Sha1::new();
            sha.update(&pack);
            let pack_checksum = sha.finish();
            pack.extend_from_slice(&pack_checksum);
            let idx = write_idx_v2_with_limit(
                &[IdxEntry {
                    oid: entry_oid,
                    offset: off,
                    crc,
                }],
                pack_checksum,
                None,
            )
            .unwrap();
            (pack, idx)
        }

        let dir = temp_dir("ref_delta_cycle");
        let obj_dir = dir.join("objects");
        let pack_dir = obj_dir.join("pack");
        fs::create_dir_all(&pack_dir).unwrap();

        let oid_a = ObjectId::from_bytes([0x11; 20]);
        let oid_b = ObjectId::from_bytes([0x22; 20]);
        let (pack_a, idx_a) = build_ref_delta_pack(oid_a, oid_b);
        let (pack_b, idx_b) = build_ref_delta_pack(oid_b, oid_a);

        fs::write(pack_dir.join("pack-a.pack"), &pack_a).unwrap();
        fs::write(pack_dir.join("pack-a.idx"), &idx_a).unwrap();
        fs::write(pack_dir.join("pack-b.pack"), &pack_b).unwrap();
        fs::write(pack_dir.join("pack-b.idx"), &idx_b).unwrap();

        let store = TolerantPackStore::open(&obj_dir).unwrap();
        let err_hdr = store
            .read_header(&oid_a)
            .expect_err("cyclic cross-pack REF_DELTA must fail read_header");
        assert!(
            err_hdr.to_string().contains("delta chain depth exceeded"),
            "unexpected error: {}",
            err_hdr
        );
        let err_read = store
            .read(&oid_a)
            .expect_err("cyclic cross-pack REF_DELTA must fail read");
        assert!(
            err_read.to_string().contains("delta chain depth exceeded"),
            "unexpected error: {}",
            err_read
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn encode_ofs_delta_dist_roundtrips() {
        for &dist in &[1u64, 12, 127, 128, 129, 255, 256, 3000, 16384, 1_000_000] {
            let mut enc = Vec::new();
            encode_ofs_delta_dist(dist, &mut enc);
            let mut pos = 0usize;
            let mut c = enc[pos];
            pos += 1;
            let mut dec = (c & 0x7f) as u64;
            while c & 0x80 != 0 {
                c = enc[pos];
                pos += 1;
                dec = ((dec + 1) << 7) | ((c & 0x7f) as u64);
            }
            assert_eq!(pos, enc.len());
            assert_eq!(dec, dist);
        }
    }

    #[test]
    fn index_version_spec_parses_and_rejects_malformed() {
        assert_eq!(IndexVersionSpec::parse("1").unwrap(), IndexVersionSpec::V1);
        assert_eq!(
            IndexVersionSpec::parse("2").unwrap(),
            IndexVersionSpec::V2 { off64_limit: None }
        );
        assert_eq!(
            IndexVersionSpec::parse("2,0x40000").unwrap(),
            IndexVersionSpec::V2 {
                off64_limit: Some(0x40000)
            }
        );
        assert_eq!(
            IndexVersionSpec::parse("2,1024").unwrap(),
            IndexVersionSpec::V2 {
                off64_limit: Some(1024)
            }
        );
        assert!(IndexVersionSpec::parse("2,").is_err());
        assert!(IndexVersionSpec::parse("1,0x10").is_err());
        assert!(IndexVersionSpec::parse("3").is_err());
        assert!(IndexVersionSpec::parse("").is_err());
    }

    #[test]
    fn crc32_mismatch_detected_by_verify_and_raw_reuse() {
        let dir = temp_dir("crc_mismatch");
        let (pack_bytes, mut entries, pack_checksum) =
            build_minimal_pack(&[(ObjectKind::Blob, b"crc verification payload\n")]);
        let pack_path = dir.join("crc.pack");
        let idx_path = dir.join("crc.idx");
        fs::write(&pack_path, &pack_bytes).unwrap();

        // Corrupt the stored CRC32 in `.idx` v2 while keeping valid pack/idx SHA-1 trailers.
        entries[0].crc ^= 0x0000_00ff;
        let bad_crc_idx = write_idx_v2_with_limit(&entries, pack_checksum, None).unwrap();
        fs::write(&idx_path, &bad_crc_idx).unwrap();

        let err = verify_pack_and_index_detailed(&pack_path, &idx_path)
            .expect_err("verify_pack_and_index_detailed must reject CRC32 mismatch");
        assert!(
            err.message.contains("CRC"),
            "expected CRC mismatch error, got: {}",
            err.message
        );

        let idx = CliPackIndex::open(&idx_path).unwrap();
        let raw_entries = extract_pack_entries(&pack_path, &idx).unwrap();
        assert_eq!(raw_entries.len(), 1);
        let reuse_err = verify_raw_entry_crc(&pack_path, &raw_entries[0])
            .expect_err("verify_raw_entry_crc must reject CRC32 mismatch");
        assert!(
            reuse_err.message.contains("CRC"),
            "expected CRC error on raw reuse, got: {}",
            reuse_err.message
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn index_pack_file_to_entries_warns_on_missing_tagger_under_strict() {
        let dir = temp_dir("missing_tagger");
        let blob_data = b"tagged blob\n";
        let blob_oid = rgit_object::hash_object(ObjectKind::Blob, blob_data);
        let tag_body = format!(
            "object {}\ntype blob\ntag v0\n\nmissing tagger line\n",
            blob_oid
        );
        let tag_oid = rgit_object::hash_object(ObjectKind::Tag, tag_body.as_bytes());

        let (pack_bytes, _, _) = build_minimal_pack(&[
            (ObjectKind::Blob, blob_data),
            (ObjectKind::Tag, tag_body.as_bytes()),
        ]);
        let pack_path = dir.join("tag.pack");
        fs::write(&pack_path, &pack_bytes).unwrap();

        let non_strict = index_pack_file_to_entries(&pack_path, false, false, false).unwrap();
        assert!(non_strict.warnings.is_empty());

        let strict_res = index_pack_file_to_entries(&pack_path, false, true, false).unwrap();
        assert_eq!(strict_res.warnings.len(), 1);
        let w = &strict_res.warnings[0];
        assert!(w.starts_with("warning: object "), "unexpected warning: {}", w);
        assert!(w.contains(&tag_oid.to_hex()), "missing oid in warning: {}", w);
        assert!(w.contains("missingTaggerEntry"), "missing tagger code: {}", w);
        assert!(w.contains("expected 'tagger' line"), "missing detail: {}", w);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn index_pack_distinguishes_corrupt_local_object_from_sha1_collision() {
        let dir = temp_dir("corrupt_vs_collision");
        let blob_data = b"content\n";
        let blob_oid = rgit_object::hash_object(ObjectKind::Blob, blob_data);
        let (pack_bytes, _, _) = build_minimal_pack(&[(ObjectKind::Blob, blob_data)]);
        let pack_path = dir.join("sample.pack");
        fs::write(&pack_path, &pack_bytes).unwrap();

        // Case 1: valid pre-existing local object with different bytes -> SHA1 COLLISION FOUND.
        let collision_err = index_pack_file_to_entries_checked(
            &pack_path,
            true,
            false,
            false,
            Some(|oid: &ObjectId| {
                if *oid == blob_oid {
                    Ok(Some((ObjectKind::Blob, b"different bytes\n".to_vec())))
                } else {
                    Ok(None)
                }
            }),
        )
        .expect_err("different valid local bytes must trigger SHA1 collision");
        assert!(
            collision_err.message.contains("SHA1 COLLISION FOUND"),
            "expected SHA1 COLLISION FOUND, got: {}",
            collision_err.message
        );

        // Case 2: corrupt pre-existing local object -> propagate corrupt error WITHOUT "collision".
        let corrupt_err = index_pack_file_to_entries_checked(
            &pack_path,
            true,
            false,
            false,
            Some(|oid: &ObjectId| {
                if *oid == blob_oid {
                    Err(CliError::fatal(format!(
                        "corrupt zlib stream in loose object {}",
                        oid
                    )))
                } else {
                    Ok(None)
                }
            }),
        )
        .expect_err("corrupt local object must fail");
        assert!(
            !corrupt_err.message.to_ascii_lowercase().contains("collision"),
            "corrupt local object must NOT mention collision, got: {}",
            corrupt_err.message
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
