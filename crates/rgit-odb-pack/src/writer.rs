//! Packfile v2 writing with sliding-window delta compression and `.idx` v2 generation.
//!
//! Hidden invariants:
//! - Entries are grouped by [`ObjectKind`] in Git's canonical pack order (`Commit`, `Tree`,
//!   `Blob`, `Tag`) and ordered by `(path_hash, size desc, oid)` so versions of the same file
//!   sit adjacent in the sliding delta window.
//! - Each sliding-window slot caches its [`DeltaIndex`] lazily so a candidate base is indexed
//!   at most once across all targets that inspect it.
//! - Delta trees are emitted in iterative base-before-delta pre-order so every `OFS_DELTA`
//!   encodes a strictly positive backward byte distance (`cur_offset - base_offset`).
//! - `.pack` and `.idx` files are streamed through buffered temp files, synced, and atomically
//!   renamed into `out_dir` (`.pack` first, then `.idx`), cleaning up temp files on any error.

use crate::delta::DeltaIndex;
use crate::error::{Error, Result};
use crate::odb::Odb;
use rgit_hash_zlib::{CompressionLevel, Crc32, DeflateStream, Sha1};
use rgit_object::{ObjectId, ObjectKind};
use std::collections::{HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Packfile v2 magic bytes.
const PACK_MAGIC: [u8; 4] = *b"PACK";
/// Packfile v2 version number.
const PACK_VERSION: u32 = 2;

/// Pack index v2 magic bytes (`\xfftOc`).
const IDX_V2_MAGIC: [u8; 4] = [0xff, b't', b'O', b'c'];
/// Pack index v2 version number.
const IDX_V2_VERSION: u32 = 2;

/// Pack entry object type codes (3 bits).
const OBJ_COMMIT: u8 = 1;
const OBJ_TREE: u8 = 2;
const OBJ_BLOB: u8 = 3;
const OBJ_TAG: u8 = 4;
const OBJ_OFS_DELTA: u8 = 6;
const OBJ_REF_DELTA: u8 = 7;

/// Streaming deflate chunk size (16 KiB).
const DEFLATE_CHUNK_SIZE: usize = 16 * 1024;
/// File write buffer size (64 KiB).
const WRITE_BUF_SIZE: usize = 64 * 1024;

static TMP_PACK_SEQ: AtomicU64 = AtomicU64::new(0);

/// Tunables for pack writing.
#[derive(Clone, Debug)]
pub struct PackWriterOptions {
    /// Number of candidate base objects kept in the sliding delta window.
    pub window: usize,
    /// Maximum delta chain depth.
    pub depth: usize,
    /// Minimum object size worth delta-compressing.
    pub min_delta_size: usize,
    /// zlib level used for object payloads.
    pub compression_level: CompressionLevel,
    /// Emit `OFS_DELTA` (true) or `REF_DELTA` (false) entries.
    pub use_ofs_delta: bool,
}

impl Default for PackWriterOptions {
    fn default() -> Self {
        PackWriterOptions {
            window: 10,
            depth: 50,
            min_delta_size: 64,
            compression_level: CompressionLevel::Default,
            use_ofs_delta: true,
        }
    }
}

/// Result of finishing a pack.
#[derive(Clone, Debug)]
pub struct PackWriteResult {
    /// Path of the generated `.pack`.
    pub pack_path: PathBuf,
    /// Path of the generated `.idx`.
    pub idx_path: PathBuf,
    /// Number of objects written.
    pub object_count: u32,
    /// Total `.pack` size in bytes.
    pub pack_bytes: u64,
}

/// Index record describing one object written into a `.pack` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PackIndexEntry {
    /// 20-byte object SHA-1.
    pub id: ObjectId,
    /// Byte offset of the entry inside the `.pack` file.
    pub offset: u64,
    /// IEEE CRC32 over the raw bytes of the entry in the `.pack` file.
    pub crc32: u32,
}

/// An object staged inside [`PackWriter`] awaiting delta selection and emission.
#[derive(Debug)]
struct StagedObject {
    kind: ObjectKind,
    id: ObjectId,
    payload: Vec<u8>,
    path_hash: u32,
}

/// Planned representation of one staged object after sliding-window delta compression.
struct DeltaChoice {
    /// Index of the chosen base inside the `objects` slice (`None` means store as full base).
    base_idx: Option<usize>,
    /// Encoded delta bytes when `base_idx` is `Some`.
    delta: Option<Vec<u8>>,
    /// Depth in the delta chain (`0` for base objects).
    depth: usize,
}

/// Sliding-window slot holding a candidate base index and lazily constructed [`DeltaIndex`].
struct WindowSlot<'a> {
    obj_idx: usize,
    payload: &'a [u8],
    depth: usize,
    index: Option<DeltaIndex<'a>>,
}

/// Streaming packfile v2 writer.
#[derive(Debug)]
pub struct PackWriter {
    options: PackWriterOptions,
    out_dir: PathBuf,
    staged: Vec<StagedObject>,
    seen: HashSet<ObjectId>,
}

impl PackWriter {
    /// Creates a writer that will place `<name>.pack` / `<name>.idx` inside `out_dir`.
    pub fn new(out_dir: impl Into<PathBuf>, options: PackWriterOptions) -> Self {
        PackWriter {
            options,
            out_dir: out_dir.into(),
            staged: Vec::new(),
            seen: HashSet::new(),
        }
    }

    /// Writer options.
    pub fn options(&self) -> &PackWriterOptions {
        &self.options
    }

    /// Target directory.
    pub fn out_dir(&self) -> &Path {
        &self.out_dir
    }

    /// Number of unique objects staged so far.
    pub fn len(&self) -> usize {
        self.staged.len()
    }

    /// True when no objects have been staged yet.
    pub fn is_empty(&self) -> bool {
        self.staged.is_empty()
    }

    /// Stages one object; duplicates by `id` are ignored.
    pub fn add(&mut self, kind: ObjectKind, id: ObjectId, payload: &[u8]) -> Result<()> {
        self.add_with_path_hint(kind, id, payload, None)
    }

    /// Stages one object with an optional repository-relative path hint (e.g. `"src/main.rs"`).
    ///
    /// Path hints are hashed in Git's basename-preserving style so historical versions of the
    /// same file sort adjacent to each other in the sliding delta window.
    pub fn add_with_path_hint(
        &mut self,
        kind: ObjectKind,
        id: ObjectId,
        payload: &[u8],
        path_hint: Option<&[u8]>,
    ) -> Result<()> {
        if !self.seen.insert(id) {
            return Ok(());
        }
        if self.staged.len() >= u32::MAX as usize {
            return Err(Error::Unsupported(
                "packfile v2 cannot store more than 2^32 - 1 objects".into(),
            ));
        }
        let path_hash = path_hint.map(compute_path_hash).unwrap_or(0);
        self.staged.push(StagedObject {
            kind,
            id,
            payload: payload.to_vec(),
            path_hash,
        });
        Ok(())
    }

    /// Stages every object listed in `ids` from `odb` (skipping duplicates).
    pub fn add_from_odb(&mut self, odb: &Odb, ids: &[ObjectId]) -> Result<()> {
        for &id in ids {
            if self.seen.contains(&id) {
                continue;
            }
            let obj = odb
                .read(&id)?
                .ok_or_else(|| Error::NotFound(id.to_hex()))?;
            self.add(obj.kind(), id, obj.data())?;
        }
        Ok(())
    }

    /// Writes the pack + index atomically and returns the resulting paths.
    pub fn finish(mut self) -> Result<PackWriteResult> {
        fs::create_dir_all(&self.out_dir)?;

        let object_count = u32::try_from(self.staged.len()).map_err(|_| {
            Error::Unsupported("packfile v2 object count exceeds u32::MAX".into())
        })?;

        // Step 1: Sort staged objects into Git pack-order groups:
        //   (kind_rank, path_hash, payload.len() descending, id)
        // Keeping similar files and decreasing sizes adjacent maximizes delta window hits.
        self.staged.sort_by(|a, b| {
            kind_order(a.kind)
                .cmp(&kind_order(b.kind))
                .then_with(|| a.path_hash.cmp(&b.path_hash))
                .then_with(|| b.payload.len().cmp(&a.payload.len()))
                .then_with(|| a.id.cmp(&b.id))
        });

        // Step 2: Sliding-window delta compression per kind group.
        let choices = select_deltas(&self.staged, &self.options);

        // Step 3: Compute base-before-delta emission order (iterative DFS pre-order over delta
        // trees, preserving kind/pack order among roots).
        let emit_order = compute_emission_order(&choices);
        debug_assert_eq!(emit_order.len(), self.staged.len());

        // Step 4: Stream the `.pack` v2 file to a temporary file inside `out_dir`.
        let (tmp_pack_file, tmp_pack_path) = create_unique_temp(&self.out_dir, "tmp_pack")?;
        let pack_write_res = write_pack_stream(
            tmp_pack_file,
            &self.staged,
            &choices,
            &emit_order,
            &self.options,
        );

        let (mut index_entries, pack_checksum, pack_bytes) = match pack_write_res {
            Ok(v) => v,
            Err(err) => {
                let _ = fs::remove_file(&tmp_pack_path);
                return Err(err);
            }
        };

        // Step 5: Sort index records by 20-byte OID, compute canonical pack stem
        // `pack-<sha1-of-sorted-oids>` (matching Git's `pack-objects`), and emit `.idx` v2 to a
        // temp file.
        index_entries.sort_unstable_by_key(|e| e.id);
        let stem = compute_pack_stem(&index_entries);

        let (tmp_idx_file, tmp_idx_path) = match create_unique_temp(&self.out_dir, "tmp_idx") {
            Ok(pair) => pair,
            Err(err) => {
                let _ = fs::remove_file(&tmp_pack_path);
                return Err(err);
            }
        };

        if let Err(err) = write_idx_v2_to_file(tmp_idx_file, &index_entries, pack_checksum) {
            let _ = fs::remove_file(&tmp_idx_path);
            let _ = fs::remove_file(&tmp_pack_path);
            return Err(err);
        }

        // Step 6: Atomically install `.pack` first, then `.idx`, so no reader can ever observe an
        // `.idx` whose `.pack` does not yet exist.
        let final_pack_path = self.out_dir.join(format!("{}.pack", stem));
        let final_idx_path = self.out_dir.join(format!("{}.idx", stem));

        if let Err(err) = fs::rename(&tmp_pack_path, &final_pack_path) {
            let _ = fs::remove_file(&tmp_pack_path);
            let _ = fs::remove_file(&tmp_idx_path);
            return Err(Error::Io(err));
        }

        if let Err(err) = fs::rename(&tmp_idx_path, &final_idx_path) {
            let _ = fs::remove_file(&tmp_idx_path);
            return Err(Error::Io(err));
        }

        Ok(PackWriteResult {
            pack_path: final_pack_path,
            idx_path: final_idx_path,
            object_count,
            pack_bytes,
        })
    }
}

/// Git's pack ordering for object types: Commit -> Tree -> Blob -> Tag.
#[inline]
fn kind_order(kind: ObjectKind) -> u8 {
    match kind {
        ObjectKind::Commit => 0,
        ObjectKind::Tree => 1,
        ObjectKind::Blob => 2,
        ObjectKind::Tag => 3,
    }
}

/// Maps `ObjectKind` to its 3-bit pack entry type code.
#[inline]
fn pack_type_code(kind: ObjectKind) -> u8 {
    match kind {
        ObjectKind::Commit => OBJ_COMMIT,
        ObjectKind::Tree => OBJ_TREE,
        ObjectKind::Blob => OBJ_BLOB,
        ObjectKind::Tag => OBJ_TAG,
    }
}

/// Computes a Git-inspired path hash that prioritizes the basename/extension so similarly named
/// files cluster together in the delta sliding window.
///
/// Always returns a non-zero hash for non-empty paths so hinted objects sort cleanly apart from
/// unhinted (`0`) ones.
pub(crate) fn compute_path_hash(path: &[u8]) -> u32 {
    if path.is_empty() {
        return 0;
    }
    // Hash trailing basename bytes (up to 16 chars from the end) strongly, mixed with full path.
    let mut hash: u32 = 0x811c_9dc5;
    let tail_start = path.len().saturating_sub(16);
    for &b in &path[tail_start..] {
        if !b.is_ascii_whitespace() {
            hash ^= b as u32;
            hash = hash.wrapping_mul(0x0100_0193);
        }
    }
    // Mix directory prefix lightly into lower bits so same-directory files stay adjacent.
    let mut dir_hash: u32 = 0;
    for &b in &path[..tail_start] {
        dir_hash = dir_hash.wrapping_mul(31).wrapping_add(b as u32);
    }
    let combined = (hash & 0xffff_ff00) | (dir_hash & 0x0000_00ff);
    if combined == 0 {
        1
    } else {
        combined
    }
}

/// Runs Git-style sliding-window delta selection over `staged` (which must already be grouped by
/// `ObjectKind`).
fn select_deltas(staged: &[StagedObject], options: &PackWriterOptions) -> Vec<DeltaChoice> {
    let n = staged.len();
    let mut choices: Vec<DeltaChoice> = (0..n)
        .map(|_| DeltaChoice {
            base_idx: None,
            delta: None,
            depth: 0,
        })
        .collect();

    if options.window == 0 || options.depth == 0 || n < 2 {
        return choices;
    }

    let mut window: VecDeque<WindowSlot<'_>> = VecDeque::with_capacity(options.window + 1);
    let mut current_kind: Option<ObjectKind> = None;

    for (i, obj) in staged.iter().enumerate() {
        if current_kind != Some(obj.kind) {
            window.clear();
            current_kind = Some(obj.kind);
        }

        let target = obj.payload.as_slice();
        let target_len = target.len();

        let mut best_base: Option<usize> = None;
        let mut best_delta: Option<Vec<u8>> = None;
        let mut best_depth: usize = 0;

        if target_len >= options.min_delta_size {
            // Maximum raw delta size worth accepting: strictly smaller than target payload,
            // reserving overhead for the delta descriptor (OFS varint or 20-byte REF base OID).
            let delta_overhead = if options.use_ofs_delta { 4 } else { 20 };
            let base_max_size = if target_len > delta_overhead {
                target_len - delta_overhead
            } else {
                target_len.saturating_sub(1)
            };
            let mut max_size = base_max_size;

            for slot in window.iter_mut() {
                // Respect chain depth limit.
                if slot.depth >= options.depth {
                    continue;
                }

                // Tighten budget proportionally to chain depth (matching Git's `try_delta`
                // heuristic so shallower bases are preferred when delta sizes are close).
                // Note: `depth_adjusted_max` is computed from `max_size` before we have a hit;
                // once a delta is found, `max_size` tracks the best delta length found so far.
                let depth_adjusted_max = if options.depth > 1 && best_delta.is_some() {
                    let remaining = options.depth - slot.depth;
                    let scaled = (max_size as u128 * remaining as u128) / (options.depth as u128);
                    (scaled as usize).min(max_size)
                } else {
                    max_size
                };

                if depth_adjusted_max == 0 {
                    continue;
                }

                // Size-difference pruning:
                // - If target is larger than base by >= budget, even copying the whole base still
                //   requires at least `target_len - base_len` literal bytes.
                // - If base is wildly larger (> 32x) than target, skip to avoid wasteful indexing.
                let base_len = slot.payload.len();
                if target_len > base_len && (target_len - base_len) >= depth_adjusted_max {
                    continue;
                }
                if base_len < options.min_delta_size / 2 {
                    continue;
                }
                if base_len > target_len.saturating_mul(32).max(1024) {
                    continue;
                }

                // Lazily construct and cache `DeltaIndex` for this window slot so each candidate
                // base is indexed at most once across all targets that inspect it.
                let index = slot.index.get_or_insert_with(|| DeltaIndex::new(slot.payload));

                if let Some(delta_bytes) = index.create_delta(target, Some(depth_adjusted_max)) {
                    // Strictly accept only deltas smaller than our current best (or equal only if
                    // strictly shallower).
                    let is_better = match &best_delta {
                        None => delta_bytes.len() < target_len,
                        Some(prev) => {
                            delta_bytes.len() < prev.len()
                                || (delta_bytes.len() == prev.len() && slot.depth + 1 < best_depth)
                        }
                    };
                    if is_better {
                        let new_len = delta_bytes.len();
                        best_base = Some(slot.obj_idx);
                        best_depth = slot.depth + 1;
                        best_delta = Some(delta_bytes);
                        // Tighten cap for remaining candidates in the window.
                        max_size = new_len;
                        if max_size <= 16 {
                            break;
                        }
                    }
                }
            }
        }

        choices[i] = DeltaChoice {
            base_idx: best_base,
            delta: best_delta,
            depth: best_depth,
        };

        // Insert this object into the sliding window if it can legally serve as a base for later
        // objects (i.e. `depth < options.depth` and non-empty).
        if best_depth < options.depth && !target.is_empty() {
            if window.len() == options.window {
                window.pop_front();
            }
            window.push_back(WindowSlot {
                obj_idx: i,
                payload: target,
                depth: best_depth,
                index: None,
            });
        }
    }

    choices
}

/// Computes an iterative base-before-delta topological emission order over `choices`.
///
/// Every root object (`base_idx.is_none()`) is emitted in its original sorted order, followed
/// immediately by its delta subtree in pre-order (parent strictly before every descendant).
/// This guarantees:
/// 1. Every `OFS_DELTA` points strictly backwards to an already-emitted base offset.
/// 2. Deltas sit physically close to their bases in the `.pack` file (good read locality and
///    compact `OFS_DELTA` varints).
fn compute_emission_order(choices: &[DeltaChoice]) -> Vec<usize> {
    let n = choices.len();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut roots: Vec<usize> = Vec::new();

    for (idx, choice) in choices.iter().enumerate() {
        match choice.base_idx {
            Some(base) => children[base].push(idx),
            None => roots.push(idx),
        }
    }

    let mut order = Vec::with_capacity(n);
    let mut stack = Vec::new();

    for root in roots {
        stack.push(root);
        while let Some(node) = stack.pop() {
            order.push(node);
            // Push children in reverse so lower-indexed children are popped/emitted first.
            for &child in children[node].iter().rev() {
                stack.push(child);
            }
        }
    }

    order
}

/// Buffered sink wrapping a `File` that simultaneously tracks total bytes written, a running
/// pack-wide SHA-1, and an optional per-entry IEEE CRC32.
struct PackSink {
    writer: BufWriter<File>,
    sha1: Sha1,
    bytes_written: u64,
}

impl PackSink {
    fn new(file: File) -> Self {
        PackSink {
            writer: BufWriter::with_capacity(WRITE_BUF_SIZE, file),
            sha1: Sha1::new(),
            bytes_written: 0,
        }
    }

    fn position(&self) -> u64 {
        self.bytes_written
    }

    /// Writes raw bytes updating pack SHA-1 and byte counter (used for pack header).
    fn write_pack_bytes(&mut self, data: &[u8]) -> Result<()> {
        self.writer.write_all(data)?;
        self.sha1.update(data);
        self.bytes_written += data.len() as u64;
        Ok(())
    }

    /// Writes entry bytes updating pack SHA-1, entry CRC32, and byte counter.
    fn write_entry_bytes(&mut self, data: &[u8], crc: &mut Crc32) -> Result<()> {
        self.writer.write_all(data)?;
        self.sha1.update(data);
        crc.update(data);
        self.bytes_written += data.len() as u64;
        Ok(())
    }

    /// Finalizes the pack SHA-1, appends the 20-byte trailer, flushes, and fsyncs the file.
    fn finish(mut self) -> Result<([u8; 20], u64)> {
        let checksum = self.sha1.finish();
        self.writer.write_all(&checksum)?;
        self.bytes_written += 20;
        self.writer.flush()?;
        let file = self.writer.into_inner().map_err(|e| Error::Io(e.into_error()))?;
        if rgit_refs_config::lockfile::fsync_enabled() {
            file.sync_all()?;
        }
        Ok((checksum, self.bytes_written))
    }
}

/// Streams a complete `.pack` v2 file to `file` and returns `(index_entries, pack_sha1, pack_len)`.
fn write_pack_stream(
    file: File,
    staged: &[StagedObject],
    choices: &[DeltaChoice],
    emit_order: &[usize],
    options: &PackWriterOptions,
) -> Result<(Vec<PackIndexEntry>, [u8; 20], u64)> {
    let mut sink = PackSink::new(file);

    // 12-byte pack header: "PACK", version 2, big-endian object count.
    let mut header = [0u8; 12];
    header[0..4].copy_from_slice(&PACK_MAGIC);
    header[4..8].copy_from_slice(&PACK_VERSION.to_be_bytes());
    header[8..12].copy_from_slice(&(staged.len() as u32).to_be_bytes());
    sink.write_pack_bytes(&header)?;

    let mut written_offsets: Vec<Option<u64>> = vec![None; staged.len()];
    let mut index_entries: Vec<PackIndexEntry> = Vec::with_capacity(staged.len());
    let mut entry_hdr_buf = Vec::with_capacity(32);

    for &idx in emit_order {
        let obj = &staged[idx];
        let choice = &choices[idx];
        let entry_offset = sink.position();
        written_offsets[idx] = Some(entry_offset);

        let mut entry_crc = Crc32::new();
        entry_hdr_buf.clear();

        let raw_payload: &[u8] = match (choice.base_idx, choice.delta.as_deref()) {
            (Some(base_idx), Some(delta_bytes)) => {
                if options.use_ofs_delta {
                    let base_offset = written_offsets[base_idx].ok_or_else(|| {
                        Error::Corrupt(format!(
                            "internal error: delta base {} not emitted before {}",
                            staged[base_idx].id, obj.id
                        ))
                    })?;
                    if entry_offset <= base_offset {
                        return Err(Error::Corrupt(format!(
                            "internal error: invalid OFS_DELTA ordering ({} <= {})",
                            entry_offset, base_offset
                        )));
                    }
                    let dist = entry_offset - base_offset;
                    encode_pack_entry_header(
                        OBJ_OFS_DELTA,
                        delta_bytes.len() as u64,
                        &mut entry_hdr_buf,
                    );
                    encode_ofs_delta_distance(dist, &mut entry_hdr_buf);
                } else {
                    encode_pack_entry_header(
                        OBJ_REF_DELTA,
                        delta_bytes.len() as u64,
                        &mut entry_hdr_buf,
                    );
                    entry_hdr_buf.extend_from_slice(staged[base_idx].id.as_bytes());
                }
                delta_bytes
            }
            _ => {
                encode_pack_entry_header(
                    pack_type_code(obj.kind),
                    obj.payload.len() as u64,
                    &mut entry_hdr_buf,
                );
                obj.payload.as_slice()
            }
        };

        sink.write_entry_bytes(&entry_hdr_buf, &mut entry_crc)?;

        // Stream zlib-compressed payload in bounded chunks.
        let mut deflate = DeflateStream::new(options.compression_level);
        for chunk in raw_payload.chunks(DEFLATE_CHUNK_SIZE) {
            let compressed = deflate.update(chunk)?;
            if !compressed.is_empty() {
                sink.write_entry_bytes(&compressed, &mut entry_crc)?;
            }
        }
        let tail = deflate.finish()?;
        if !tail.is_empty() {
            sink.write_entry_bytes(&tail, &mut entry_crc)?;
        }

        index_entries.push(PackIndexEntry {
            id: obj.id,
            offset: entry_offset,
            crc32: entry_crc.finish(),
        });
    }

    let (pack_checksum, pack_bytes) = sink.finish()?;
    Ok((index_entries, pack_checksum, pack_bytes))
}

/// Encodes a Git pack entry header: 3-bit object type + variable-length inflated size.
#[inline]
pub(crate) fn encode_pack_entry_header(obj_type: u8, mut size: u64, out: &mut Vec<u8>) {
    let mut byte = ((obj_type & 0x07) << 4) | ((size & 0x0f) as u8);
    size >>= 4;
    while size > 0 {
        out.push(byte | 0x80);
        byte = (size & 0x7f) as u8;
        size >>= 7;
    }
    out.push(byte);
}

/// Encodes an `OFS_DELTA` positive backward distance (`cur_offset - base_offset`) using Git's
/// biased big-endian base-128 encoding.
#[inline]
pub(crate) fn encode_ofs_delta_distance(mut dist: u64, out: &mut Vec<u8>) {
    debug_assert!(dist > 0);
    let mut buf = [0u8; 10];
    let mut len = 0usize;
    buf[len] = (dist & 0x7f) as u8;
    len += 1;
    dist >>= 7;
    while dist > 0 {
        dist -= 1;
        buf[len] = ((dist & 0x7f) as u8) | 0x80;
        len += 1;
        dist >>= 7;
    }
    for i in (0..len).rev() {
        out.push(buf[i]);
    }
}

/// Computes the canonical Git pack filename stem `pack-<40hex>` as the SHA-1 of the sorted
/// 20-byte object IDs (matching `git pack-objects`).
pub(crate) fn compute_pack_stem(sorted_entries: &[PackIndexEntry]) -> String {
    let mut hasher = Sha1::new();
    for entry in sorted_entries {
        hasher.update(entry.id.as_bytes());
    }
    let digest = ObjectId::from_bytes(hasher.finish());
    format!("pack-{}", digest.to_hex())
}

/// Writes an `.idx` v2 file atomically to `idx_path` from `entries` (sorted internally by OID)
/// and `pack_checksum`.
///
/// Exposed as `pub(crate)` so `ops::index_pack` can reuse the exact same `.idx` v2 serializer
/// without duplicating format logic.
pub(crate) fn write_idx_v2(
    idx_path: &Path,
    entries: &[PackIndexEntry],
    pack_checksum: [u8; 20],
) -> Result<()> {
    let parent = idx_path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;

    let mut sorted = entries.to_vec();
    sorted.sort_unstable_by_key(|e| e.id);

    let (tmp_file, tmp_path) = create_unique_temp(parent, "tmp_idx")?;
    if let Err(err) = write_idx_v2_to_file(tmp_file, &sorted, pack_checksum) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, idx_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(Error::Io(err));
    }

    Ok(())
}

/// Streams a `.idx` v2 file into an open `File`, fsyncs it, and verifies strict OID ordering.
///
/// `sorted_entries` MUST already be sorted in strictly ascending `ObjectId` order.
fn write_idx_v2_to_file(
    file: File,
    sorted_entries: &[PackIndexEntry],
    pack_checksum: [u8; 20],
) -> Result<()> {
    let mut writer = BufWriter::with_capacity(WRITE_BUF_SIZE, file);
    let mut sha1 = Sha1::new();

    let mut write_hashed = |data: &[u8]| -> Result<()> {
        writer.write_all(data)?;
        sha1.update(data);
        Ok(())
    };

    // Validate strict ascending order & build 256-entry cumulative fanout table.
    let mut fanout = [0u32; 256];
    let mut prev_id: Option<ObjectId> = None;
    for entry in sorted_entries {
        if let Some(prev) = prev_id {
            if entry.id <= prev {
                return Err(Error::Corrupt(format!(
                    "duplicate or unsorted OID {} while writing .idx v2",
                    entry.id
                )));
            }
        }
        prev_id = Some(entry.id);
        fanout[entry.id.as_bytes()[0] as usize] += 1;
    }
    let mut cumulative = 0u32;
    for slot in &mut fanout {
        cumulative = cumulative
            .checked_add(*slot)
            .ok_or_else(|| Error::Unsupported("pack index object count exceeds u32::MAX".into()))?;
        *slot = cumulative;
    }

    // 1. Magic + version (8 bytes).
    write_hashed(&IDX_V2_MAGIC)?;
    write_hashed(&IDX_V2_VERSION.to_be_bytes())?;

    // 2. 256-entry big-endian fanout table (1024 bytes).
    for &count in &fanout {
        write_hashed(&count.to_be_bytes())?;
    }

    // 3. Sorted 20-byte OID table.
    for entry in sorted_entries {
        write_hashed(entry.id.as_bytes())?;
    }

    // 4. CRC32 table (4 bytes per entry, big-endian).
    for entry in sorted_entries {
        write_hashed(&entry.crc32.to_be_bytes())?;
    }

    // 5. 32-bit offset table (+ collect 64-bit offsets when `offset >= 0x8000_0000`).
    let mut large_offsets: Vec<u64> = Vec::new();
    for entry in sorted_entries {
        if entry.offset < 0x8000_0000 {
            write_hashed(&(entry.offset as u32).to_be_bytes())?;
        } else {
            let large_idx = u32::try_from(large_offsets.len()).map_err(|_| {
                Error::Unsupported("pack index 64-bit offset table overflow".into())
            })?;
            if large_idx & 0x8000_0000 != 0 {
                return Err(Error::Unsupported(
                    "pack index 64-bit offset index exceeds 2^31 - 1".into(),
                ));
            }
            large_offsets.push(entry.offset);
            let encoded = 0x8000_0000u32 | large_idx;
            write_hashed(&encoded.to_be_bytes())?;
        }
    }

    // 6. 64-bit large offset table (8 bytes per entry, big-endian).
    for &off64 in &large_offsets {
        write_hashed(&off64.to_be_bytes())?;
    }

    // 7. 20-byte companion `.pack` SHA-1 checksum (included in the `.idx` SHA-1).
    write_hashed(&pack_checksum)?;

    // 8. 20-byte `.idx` trailing SHA-1 checksum.
    let idx_checksum = sha1.finish();
    writer.write_all(&idx_checksum)?;
    writer.flush()?;

    let file = writer.into_inner().map_err(|e| Error::Io(e.into_error()))?;
    if rgit_refs_config::lockfile::fsync_enabled() {
        file.sync_all()?;
    }
    Ok(())
}

/// Creates a uniquely named temporary file (`<prefix>_<pid>_<seq>`) inside `dir` using
/// `create_new(true)` so concurrent writers never collide.
fn create_unique_temp(dir: &Path, prefix: &str) -> Result<(File, PathBuf)> {
    let pid = std::process::id();
    for _ in 0..128 {
        let seq = TMP_PACK_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("{}_{}_{}", prefix, pid, seq));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(file) => return Ok((file, path)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(Error::Io(e)),
        }
    }
    Err(Error::Io(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!("could not allocate unique temp file in {}", dir.display()),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::{PackFile, PackIndex};
    use rgit_hash_zlib::{crc32, sha1};
    use rgit_object::{Commit, FileMode, Signature, Tag, Timestamp, Tree, TreeEntry};
    use std::collections::BTreeMap;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "rgit_writer_test_{}_{}_{}",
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

    /// Independently verifies:
    /// 1. `.idx` checksum & fanout via `PackIndex::verify_checksum`.
    /// 2. `.pack` trailing SHA-1 matches `sha1(pack_body)` and matches `idx.pack_checksum()`.
    /// 3. Every entry's recorded `crc32_of(offset)` matches `crc32(raw_pack_entry_bytes)`.
    /// 4. Every object reads back byte-for-byte identical via `PackFile::open`.
    fn verify_pack_completely(
        result: &PackWriteResult,
        expected: &BTreeMap<ObjectId, (ObjectKind, Vec<u8>)>,
    ) -> PackFile {
        assert!(result.pack_path.is_file(), "pack file must exist");
        assert!(result.idx_path.is_file(), "idx file must exist");
        assert_eq!(result.object_count as usize, expected.len());

        let pack_bytes = fs::read(&result.pack_path).expect("read raw pack");
        assert_eq!(pack_bytes.len() as u64, result.pack_bytes);
        assert!(pack_bytes.len() >= 32, "pack must contain header + trailer");
        assert_eq!(&pack_bytes[0..4], b"PACK");
        assert_eq!(
            u32::from_be_bytes([pack_bytes[4], pack_bytes[5], pack_bytes[6], pack_bytes[7]]),
            2
        );
        assert_eq!(
            u32::from_be_bytes([pack_bytes[8], pack_bytes[9], pack_bytes[10], pack_bytes[11]]),
            result.object_count
        );

        // Verify pack trailing SHA-1.
        let body_len = pack_bytes.len() - 20;
        let computed_pack_sha1 = sha1(&pack_bytes[..body_len]);
        assert_eq!(
            &pack_bytes[body_len..],
            &computed_pack_sha1[..],
            "pack trailing SHA-1 mismatch"
        );

        // Open and verify `.idx` + `.pack`.
        let pack = PackFile::open(&result.pack_path).expect("PackFile::open");
        let idx = pack.index();
        idx.verify_checksum().expect("PackIndex::verify_checksum");
        assert_eq!(idx.pack_checksum(), computed_pack_sha1);
        assert_eq!(idx.object_count(), result.object_count);

        // Verify canonical stem `pack-<sha1-of-sorted-oids>`.
        let mut oid_hasher = Sha1::new();
        for id in expected.keys() {
            oid_hasher.update(id.as_bytes());
        }
        let expected_stem = format!("pack-{}", ObjectId::from_bytes(oid_hasher.finish()).to_hex());
        assert_eq!(
            result.pack_path.file_stem().and_then(|s| s.to_str()),
            Some(expected_stem.as_str())
        );
        assert_eq!(
            result.idx_path.file_stem().and_then(|s| s.to_str()),
            Some(expected_stem.as_str())
        );

        // Collect all offsets sorted ascending so each entry's exact raw byte range is
        // `[offset_k .. offset_{k+1}]` (or `[offset_last .. body_len]`).
        let mut offsets: Vec<(u64, ObjectId)> = Vec::with_capacity(expected.len());
        for i in 0..idx.object_count() {
            let id = idx.id_at(i).expect("id_at");
            let off = idx.offset_at(i).expect("offset_at");
            offsets.push((off, id));
        }
        offsets.sort_unstable_by_key(|&(off, _)| off);

        for (pos, &(off, id)) in offsets.iter().enumerate() {
            let end = if pos + 1 < offsets.len() {
                offsets[pos + 1].0 as usize
            } else {
                body_len
            };
            let raw_entry = &pack_bytes[off as usize..end];
            let actual_crc = crc32(raw_entry);
            let recorded_crc = idx.crc32_of(off).expect("crc32_of");
            assert_eq!(
                recorded_crc, actual_crc,
                "CRC32 mismatch for object {} at offset {}",
                id, off
            );
        }

        // Verify every object reads back identically (both full read and header-only read).
        for (&id, (exp_kind, exp_payload)) in expected {
            let (kind, data) = pack
                .read(&id)
                .expect("pack.read")
                .expect("object must exist in pack");
            assert_eq!(kind, *exp_kind, "kind mismatch for {}", id);
            assert_eq!(data, *exp_payload, "payload mismatch for {}", id);

            let (hdr_kind, hdr_size) = pack
                .read_header(&id)
                .expect("pack.read_header")
                .expect("header must exist");
            assert_eq!(hdr_kind, *exp_kind);
            assert_eq!(hdr_size, exp_payload.len() as u64);
        }

        // Verify no leftover temp files exist in out_dir.
        let dir = result.pack_path.parent().unwrap();
        for entry in fs::read_dir(dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(
                !name.starts_with("tmp_pack_") && !name.starts_with("tmp_idx_"),
                "temp file leaked: {}",
                name
            );
        }

        pack
    }

    fn make_sig(name: &str, secs: i64) -> Signature {
        Signature::new(name, "dev@example.com", Timestamp::new(secs, 0))
    }

    #[test]
    fn default_options_are_bounded() {
        let o = PackWriterOptions::default();
        assert!(o.window > 0 && o.window <= 64);
        assert!(o.depth > 0 && o.depth <= 128);
        assert!(o.use_ofs_delta);
    }

    #[test]
    fn writer_reports_target_dir() {
        let w = PackWriter::new("/tmp/out", PackWriterOptions::default());
        assert_eq!(w.out_dir(), Path::new("/tmp/out"));
        assert_eq!(w.options().depth, PackWriterOptions::default().depth);
        assert!(w.is_empty());
    }

    #[test]
    fn empty_pack_round_trip() {
        let tmp = TempDir::new("empty");
        let out_dir = tmp.path.join("objects/pack"); // non-existent dir: must be created
        let writer = PackWriter::new(&out_dir, PackWriterOptions::default());
        let res = writer.finish().expect("finish empty pack");
        assert_eq!(res.object_count, 0);
        assert_eq!(res.pack_bytes, 32); // 12-byte header + 20-byte SHA-1 trailer
        verify_pack_completely(&res, &BTreeMap::new());
    }

    #[test]
    fn all_four_object_kinds_and_deduplication_round_trip() {
        let tmp = TempDir::new("all_kinds");
        let out_dir = tmp.path.join("pack");
        let mut expected = BTreeMap::new();
        let mut writer = PackWriter::new(&out_dir, PackWriterOptions::default());

        // Blob (including empty blob and regular blob).
        for payload in [&b""[..], &b"hello pack writer\n"[..], &b"second file content\n"[..]] {
            let id = rgit_object::hash_object(ObjectKind::Blob, payload);
            writer.add(ObjectKind::Blob, id, payload).unwrap();
            // Adding duplicate must be ignored.
            writer.add(ObjectKind::Blob, id, payload).unwrap();
            expected.insert(id, (ObjectKind::Blob, payload.to_vec()));
        }

        let blob_id = rgit_object::hash_object(ObjectKind::Blob, b"hello pack writer\n");
        let mut tree = Tree::new();
        tree.insert(TreeEntry::new(FileMode::Regular, b"README.md".to_vec(), blob_id));
        let tree_bytes = tree.serialize();
        let tree_id = rgit_object::hash_object(ObjectKind::Tree, &tree_bytes);
        writer.add(ObjectKind::Tree, tree_id, &tree_bytes).unwrap();
        expected.insert(tree_id, (ObjectKind::Tree, tree_bytes));

        let commit = Commit::new(
            tree_id,
            vec![],
            make_sig("Alice", 1_700_000_000),
            make_sig("Alice", 1_700_000_000),
            vec![],
            "initial commit\n",
        );
        let commit_bytes = commit.serialize();
        let commit_id = rgit_object::hash_object(ObjectKind::Commit, &commit_bytes);
        writer
            .add(ObjectKind::Commit, commit_id, &commit_bytes)
            .unwrap();
        expected.insert(commit_id, (ObjectKind::Commit, commit_bytes));

        let tag = Tag::new(
            commit_id,
            ObjectKind::Commit,
            "v1.0.0",
            Some(make_sig("Alice", 1_700_000_100)),
            "Release 1.0.0\n",
        );
        let tag_bytes = tag.serialize();
        let tag_id = rgit_object::hash_object(ObjectKind::Tag, &tag_bytes);
        writer.add(ObjectKind::Tag, tag_id, &tag_bytes).unwrap();
        expected.insert(tag_id, (ObjectKind::Tag, tag_bytes));

        assert_eq!(writer.len(), expected.len());
        let res = writer.finish().expect("finish all kinds");
        verify_pack_completely(&res, &expected);
    }

    #[test]
    fn sliding_window_delta_compression_effectiveness_ofs_and_ref_delta() {
        // Generate 60 incrementally edited versions of a ~12 KiB source file.
        let mut versions: Vec<(ObjectId, Vec<u8>)> = Vec::with_capacity(60);
        let mut base = Vec::with_capacity(12_000);
        for line in 0..240 {
            base.extend_from_slice(
                format!(
                    "pub fn handler_{:04}(input: u64, acc: u64) -> u64 {{ input.wrapping_mul({}) ^ acc }}\n",
                    line,
                    line * 37 + 13
                )
                .as_bytes(),
            );
        }

        let mut cur = base;
        for rev in 0..60 {
            // Make a small localized edit each revision (insert/modify ~100 bytes).
            let mut next = cur.clone();
            let marker = format!("// revision {:03}: incremental tweak {}\n", rev, rev * 17);
            let insert_at = (rev * 173) % next.len();
            next.splice(insert_at..insert_at, marker.bytes());
            let id = rgit_object::hash_object(ObjectKind::Blob, &next);
            versions.push((id, next.clone()));
            cur = next;
        }

        let mut expected = BTreeMap::new();
        for (id, data) in &versions {
            expected.insert(*id, (ObjectKind::Blob, data.clone()));
        }

        // 1. Pack with NO delta compression (window = 0).
        let tmp_nodelta = TempDir::new("nodelta");
        let mut w_no = PackWriter::new(
            &tmp_nodelta.path,
            PackWriterOptions {
                window: 0,
                depth: 0,
                ..PackWriterOptions::default()
            },
        );
        for (id, data) in &versions {
            w_no.add_with_path_hint(ObjectKind::Blob, *id, data, Some(b"src/handlers.rs"))
                .unwrap();
        }
        let res_no = w_no.finish().expect("finish nodelta");
        verify_pack_completely(&res_no, &expected);

        // 2. Pack with OFS_DELTA compression (default window=10, depth=50).
        let tmp_ofs = TempDir::new("ofs_delta");
        let mut w_ofs = PackWriter::new(
            &tmp_ofs.path,
            PackWriterOptions {
                window: 10,
                depth: 50,
                min_delta_size: 64,
                compression_level: CompressionLevel::Default,
                use_ofs_delta: true,
            },
        );
        for (id, data) in &versions {
            w_ofs
                .add_with_path_hint(ObjectKind::Blob, *id, data, Some(b"src/handlers.rs"))
                .unwrap();
        }
        let res_ofs = w_ofs.finish().expect("finish ofs_delta");
        verify_pack_completely(&res_ofs, &expected);

        // 3. Pack with REF_DELTA compression (use_ofs_delta = false).
        let tmp_ref = TempDir::new("ref_delta");
        let mut w_ref = PackWriter::new(
            &tmp_ref.path,
            PackWriterOptions {
                window: 10,
                depth: 50,
                min_delta_size: 64,
                compression_level: CompressionLevel::Default,
                use_ofs_delta: false,
            },
        );
        for (id, data) in &versions {
            w_ref
                .add_with_path_hint(ObjectKind::Blob, *id, data, Some(b"src/handlers.rs"))
                .unwrap();
        }
        let res_ref = w_ref.finish().expect("finish ref_delta");
        verify_pack_completely(&res_ref, &expected);

        // Delta-compressed packs must be dramatically smaller than the undelta'd pack!
        assert!(
            res_ofs.pack_bytes * 4 < res_no.pack_bytes,
            "expected OFS_DELTA pack ({} B) to be < 25% of undelta'd pack ({} B)",
            res_ofs.pack_bytes,
            res_no.pack_bytes
        );
        assert!(
            res_ref.pack_bytes * 4 < res_no.pack_bytes,
            "expected REF_DELTA pack ({} B) to be < 25% of undelta'd pack ({} B)",
            res_ref.pack_bytes,
            res_no.pack_bytes
        );
        // OFS_DELTA avoids 20-byte OID per delta so it should be smaller than REF_DELTA.
        assert!(
            res_ofs.pack_bytes < res_ref.pack_bytes,
            "expected OFS_DELTA ({} B) < REF_DELTA ({} B)",
            res_ofs.pack_bytes,
            res_ref.pack_bytes
        );

        // Also test without path hints (grouping purely by kind + size descending):
        // 60 versions of the same file still compress cleanly via size-sorted sliding window.
        let tmp_unhinted = TempDir::new("unhinted_delta");
        let mut w_unhinted = PackWriter::new(&tmp_unhinted.path, PackWriterOptions::default());
        for (id, data) in &versions {
            w_unhinted.add(ObjectKind::Blob, *id, data).unwrap();
        }
        let res_unhinted = w_unhinted.finish().expect("finish unhinted");
        verify_pack_completely(&res_unhinted, &expected);
        assert!(
            res_unhinted.pack_bytes * 4 < res_no.pack_bytes,
            "expected unhinted OFS_DELTA pack ({} B) to be < 25% of undelta'd pack ({} B)",
            res_unhinted.pack_bytes,
            res_no.pack_bytes
        );

        // Verify entry type codes in raw pack bytes actually used OBJ_OFS_DELTA (6) and
        // OBJ_REF_DELTA (7) respectively.
        let ofs_raw = fs::read(&res_ofs.pack_path).unwrap();
        let ofs_idx = PackIndex::open(&res_ofs.idx_path).unwrap();
        let mut ofs_delta_count = 0usize;
        for i in 0..ofs_idx.object_count() {
            let off = ofs_idx.offset_at(i).unwrap() as usize;
            let ty = (ofs_raw[off] >> 4) & 0x07;
            if ty == OBJ_OFS_DELTA {
                ofs_delta_count += 1;
            }
            assert_ne!(ty, OBJ_REF_DELTA, "OFS mode must not emit REF_DELTA");
        }
        assert!(
            ofs_delta_count >= 50,
            "expected >= 50 OFS_DELTA entries out of 60 versions, got {}",
            ofs_delta_count
        );

        let ref_raw = fs::read(&res_ref.pack_path).unwrap();
        let ref_idx = PackIndex::open(&res_ref.idx_path).unwrap();
        let mut ref_delta_count = 0usize;
        for i in 0..ref_idx.object_count() {
            let off = ref_idx.offset_at(i).unwrap() as usize;
            let ty = (ref_raw[off] >> 4) & 0x07;
            if ty == OBJ_REF_DELTA {
                ref_delta_count += 1;
            }
            assert_ne!(ty, OBJ_OFS_DELTA, "REF mode must not emit OFS_DELTA");
        }
        assert!(
            ref_delta_count >= 50,
            "expected >= 50 REF_DELTA entries out of 60 versions, got {}",
            ref_delta_count
        );
    }

    #[test]
    fn options_window_depth_and_min_delta_size_are_enforced() {
        // Build 25 similar 2 KiB blobs.
        let mut base = Vec::new();
        for i in 0..80 {
            base.extend_from_slice(format!("common_record_{:03} = value_{:04};\n", i, i).as_bytes());
        }
        let mut blobs = Vec::new();
        for rev in 0..25 {
            let mut b = base.clone();
            b.extend_from_slice(format!("tail_revision_{:03}\n", rev).as_bytes());
            let id = rgit_object::hash_object(ObjectKind::Blob, &b);
            blobs.push((id, b));
        }

        // 1. min_delta_size above all blob sizes -> zero deltas emitted.
        let tmp_min = TempDir::new("min_delta");
        let mut w_min = PackWriter::new(
            &tmp_min.path,
            PackWriterOptions {
                window: 10,
                depth: 50,
                min_delta_size: 100_000,
                ..PackWriterOptions::default()
            },
        );
        let mut expected = BTreeMap::new();
        for (id, data) in &blobs {
            w_min.add(ObjectKind::Blob, *id, data).unwrap();
            expected.insert(*id, (ObjectKind::Blob, data.clone()));
        }
        let res_min = w_min.finish().unwrap();
        verify_pack_completely(&res_min, &expected);

        let raw_min = fs::read(&res_min.pack_path).unwrap();
        let idx_min = PackIndex::open(&res_min.idx_path).unwrap();
        for i in 0..idx_min.object_count() {
            let off = idx_min.offset_at(i).unwrap() as usize;
            let ty = (raw_min[off] >> 4) & 0x07;
            assert_eq!(ty, OBJ_BLOB, "min_delta_size should prevent deltas");
        }

        // 2. depth = 2 -> verify every delta chain depth in the selection is <= 2.
        let mut staged: Vec<StagedObject> = blobs
            .iter()
            .map(|(id, data)| StagedObject {
                kind: ObjectKind::Blob,
                id: *id,
                payload: data.clone(),
                path_hash: 0,
            })
            .collect();
        staged.sort_by(|a, b| b.payload.len().cmp(&a.payload.len()).then_with(|| a.id.cmp(&b.id)));
        let opts = PackWriterOptions {
            window: 5,
            depth: 2,
            min_delta_size: 64,
            ..PackWriterOptions::default()
        };
        let choices = select_deltas(&staged, &opts);
        let max_depth = choices.iter().map(|c| c.depth).max().unwrap_or(0);
        assert!(max_depth <= 2, "chain depth {} exceeded limit 2", max_depth);
        assert!(max_depth >= 1, "expected at least depth-1 deltas");

        // Also verify round-trip with depth=2 and Store compression level.
        let tmp_d2 = TempDir::new("depth2");
        let mut w_d2 = PackWriter::new(
            &tmp_d2.path,
            PackWriterOptions {
                window: 5,
                depth: 2,
                min_delta_size: 64,
                compression_level: CompressionLevel::Store,
                use_ofs_delta: true,
            },
        );
        for (id, data) in &blobs {
            w_d2.add(ObjectKind::Blob, *id, data).unwrap();
        }
        let res_d2 = w_d2.finish().unwrap();
        verify_pack_completely(&res_d2, &expected);
    }

    #[test]
    fn multi_generation_trees_and_add_from_odb_round_trip() {
        let tmp = TempDir::new("odb_and_trees");
        let objects_dir = tmp.path.join("objects");
        fs::create_dir_all(&objects_dir).unwrap();
        let odb = Odb::open(&objects_dir).expect("open odb");

        // Build 30 evolving trees sharing 40 entries with 1 changed file per commit,
        // staged via `add_from_odb`.
        let mut expected = BTreeMap::new();
        let mut ids = Vec::new();

        let mut base_entries: Vec<(Vec<u8>, ObjectId)> = Vec::new();
        for i in 0..40 {
            let content = format!("static file {:02} payload with padding bytes....\n", i);
            let bid = odb.write(ObjectKind::Blob, content.as_bytes()).unwrap();
            expected.insert(bid, (ObjectKind::Blob, content.into_bytes()));
            ids.push(bid);
            base_entries.push((format!("file_{:02}.txt", i).into_bytes(), bid));
        }

        let mut prev_commit: Option<ObjectId> = None;
        for rev in 0..30 {
            let mut tree = Tree::new();
            for (j, (name, oid)) in base_entries.iter().enumerate() {
                let entry_oid = if j == rev % 40 {
                    let changed = format!("updated file {:02} at rev {:02} padding......\n", j, rev);
                    let bid = odb.write(ObjectKind::Blob, changed.as_bytes()).unwrap();
                    expected.insert(bid, (ObjectKind::Blob, changed.into_bytes()));
                    ids.push(bid);
                    bid
                } else {
                    *oid
                };
                tree.insert(TreeEntry::new(FileMode::Regular, name.clone(), entry_oid));
            }
            let tree_bytes = tree.serialize();
            let tid = odb.write(ObjectKind::Tree, &tree_bytes).unwrap();
            expected.insert(tid, (ObjectKind::Tree, tree_bytes));
            ids.push(tid);

            let parents = prev_commit.into_iter().collect();
            let commit = Commit::new(
                tid,
                parents,
                make_sig("Bob", 1_700_000_000 + rev as i64 * 60),
                make_sig("Bob", 1_700_000_000 + rev as i64 * 60),
                vec![],
                format!("commit revision {}\n", rev),
            );
            let commit_bytes = commit.serialize();
            let cid = odb.write(ObjectKind::Commit, &commit_bytes).unwrap();
            expected.insert(cid, (ObjectKind::Commit, commit_bytes));
            ids.push(cid);
            prev_commit = Some(cid);
        }

        // Duplicate some IDs to confirm `add_from_odb` deduplicates cleanly.
        let mut ids_with_dups = ids.clone();
        ids_with_dups.extend_from_slice(&ids[..10]);

        let out_dir = objects_dir.join("pack");
        let mut writer = PackWriter::new(&out_dir, PackWriterOptions::default());
        writer.add_from_odb(&odb, &ids_with_dups).expect("add_from_odb");
        let res = writer.finish().expect("finish from odb");
        let pack = verify_pack_completely(&res, &expected);

        // Verify `PackFile::iter` yields every object cleanly.
        let mut iterated = BTreeMap::new();
        for item in pack.iter() {
            let (id, kind, data) = item.expect("iter entry");
            iterated.insert(id, (kind, data));
        }
        assert_eq!(iterated, expected);

        // Missing OID in `add_from_odb` returns Error::NotFound.
        let mut w_missing = PackWriter::new(&out_dir, PackWriterOptions::default());
        let bogus = ObjectId::from_hex("1234567890abcdef1234567890abcdef12345678").unwrap();
        assert!(matches!(
            w_missing.add_from_odb(&odb, &[bogus]),
            Err(Error::NotFound(_))
        ));
    }

    #[test]
    fn write_idx_v2_handles_64bit_large_offsets() {
        let tmp = TempDir::new("large_offsets");
        let idx_path = tmp.path.join("pack-large.idx");

        let id1 = ObjectId::from_hex("0101010101010101010101010101010101010101").unwrap();
        let id2 = ObjectId::from_hex("7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f").unwrap();
        let id3 = ObjectId::from_hex("fefefefefefefefefefefefefefefefefefefefe").unwrap();

        let off1 = 12u64;
        let off2 = 0x0000_0001_0000_0042u64; // > 2 GiB (requires 64-bit table!)
        let off3 = 0x0000_0002_1234_5678u64; // > 8 GiB (second 64-bit entry!)
        let pack_sha1 = [0xab; 20];

        // Pass unsorted to verify `write_idx_v2` sorts properly.
        let entries = vec![
            PackIndexEntry {
                id: id3,
                offset: off3,
                crc32: 0x3333_3333,
            },
            PackIndexEntry {
                id: id1,
                offset: off1,
                crc32: 0x1111_1111,
            },
            PackIndexEntry {
                id: id2,
                offset: off2,
                crc32: 0x2222_2222,
            },
        ];

        write_idx_v2(&idx_path, &entries, pack_sha1).expect("write_idx_v2");
        let idx = PackIndex::open(&idx_path).expect("open idx");
        idx.verify_checksum().expect("verify large-offset idx checksum");
        assert_eq!(idx.object_count(), 3);
        assert_eq!(idx.pack_checksum(), pack_sha1);
        assert_eq!(idx.offset_of(&id1).unwrap(), Some(off1));
        assert_eq!(idx.offset_of(&id2).unwrap(), Some(off2));
        assert_eq!(idx.offset_of(&id3).unwrap(), Some(off3));
        assert_eq!(idx.crc32_of(off1).unwrap(), 0x1111_1111);
        assert_eq!(idx.crc32_of(off2).unwrap(), 0x2222_2222);
        assert_eq!(idx.crc32_of(off3).unwrap(), 0x3333_3333);
    }

    #[test]
    fn encode_ofs_delta_distance_round_trip_edge_values() {
        // Verify encoding matches Git's decoding formula across boundary values.
        let cases = [
            1u64,
            2,
            127,
            128,
            129,
            255,
            256,
            16_384,
            16_511,
            16_512,
            65_535,
            65_536,
            1_000_000,
            0x7fff_ffff,
            0x8000_0000,
            0x0001_2345_6789_abcd,
        ];
        for &dist in &cases {
            let mut enc = Vec::new();
            encode_ofs_delta_distance(dist, &mut enc);

            // Decode with Git's algorithm.
            let mut pos = 0usize;
            let mut c = enc[pos];
            pos += 1;
            let mut val = (c & 0x7f) as u64;
            while c & 0x80 != 0 {
                val = (val + 1) << 7;
                c = enc[pos];
                pos += 1;
                val |= (c & 0x7f) as u64;
            }
            assert_eq!(pos, enc.len(), "leftover bytes for dist {}", dist);
            assert_eq!(val, dist, "OFS_DELTA varint round-trip failed for {}", dist);
        }
    }
}
