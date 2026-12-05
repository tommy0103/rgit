//! The `.git/index` file: DIRC v2/v3/v4 binary codec, extensions, racy-Git detection,
//! `write_tree`, `read_tree` (empty/1-way/2-way/3-way), and `apply_updates`.

use crate::cache_tree::{CacheTree, CacheTreeEntry};
use crate::entry::{canonical_mode_from_metadata, EntryFlags, IndexEntry, StatData};
use crate::error::{Error, Result};
use rgit_hash_zlib::Sha1;
use rgit_object::{hash_object, FileMode, ObjectId, ObjectKind, Tree, TreeEntry};
use rgit_odb_pack::Odb;
use rgit_refs_config::LockFile;
use rgit_revwalk_diff::{IndexEntryView, IndexUpdate, IndexView};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

/// Magic header bytes for `.git/index` files.
const DIRC_MAGIC: &[u8; 4] = b"DIRC";

/// Minimum valid index file size: 12-byte header + 20-byte SHA-1 trailer.
const MIN_INDEX_SIZE: usize = 32;

/// Canonical SHA-1 object ID of the empty blob (`blob 0\0`, `e69de29bb2d1d6434b8b29ae775ad8c2e48c5391`).
pub(crate) const EMPTY_BLOB_OID: ObjectId = ObjectId::from_bytes([
    0xe6, 0x9d, 0xe2, 0x9b, 0xb2, 0xd1, 0xd6, 0x43, 0x4b, 0x8b, 0x29, 0xae, 0x77, 0x5a, 0xd8,
    0xc2, 0xe4, 0x8c, 0x53, 0x91,
]);

/// Options controlling how an index is written back.
#[derive(Clone, Debug, Default)]
pub struct IndexWriteOptions {
    /// Write even when nothing changed (used by `update-index --really-refresh`).
    pub force: bool,
    /// Drop the `CACHE_TREE` extension instead of refreshing it.
    pub drop_cache_tree: bool,
    /// Preserve unknown extensions verbatim (always true in practice; kept for clarity).
    pub preserve_unknown_extensions: bool,
}

/// Options for `read-tree`.
#[derive(Clone, Debug, Default)]
pub struct ReadTreeOptions {
    /// Merge with the current index instead of replacing it (`-m`).
    pub merge: bool,
    /// Keep the current index content for unmerged paths (`--reset` inverts).
    pub reset: bool,
    /// Perform aggressive 3-way trivial merge resolution (`--aggressive`), resolving
    /// deletion cases (both deleted, or one side deleted while the other is unchanged from base)
    /// directly instead of leaving unmerged stages.
    pub aggressive: bool,
    /// Read into the index under this prefix (`--prefix=<dir>`).
    pub prefix: Option<String>,
    /// Update the worktree to match (`-u`).
    pub update_worktree: bool,
    /// Trees to read:
    /// - 0 trees: empty the index
    /// - 1 tree: 1-way read (or 1-way merge/reset)
    /// - 2 trees (`<old> <new>`): 2-way fast-forward merge preserving untouched local edits
    /// - 3 trees (`<base> <ours> <theirs>`): 3-way merge recording conflict stages 1/2/3
    pub trees: Vec<ObjectId>,
}

/// Options for `update-index --refresh` / status stat refresh.
#[derive(Clone, Debug, Default)]
pub struct RefreshOptions {
    /// Only report, do not write the index back.
    pub dry_run: bool,
    /// Ignore missing worktree files (`--ignore-missing`).
    pub ignore_missing: bool,
    /// Ignore files that are not up to date (`--ignore-submodules`-like behaviour).
    pub ignore_unmerged: bool,
    /// Re-stat entries whose cached data is racy.
    pub fix_racy: bool,
}

/// What a refresh pass found.
#[derive(Clone, Debug, Default)]
pub struct RefreshReport {
    /// Paths whose stat cache was updated.
    pub updated: Vec<Vec<u8>>,
    /// Paths that need a content comparison (stat changed or racy).
    pub needs_content_check: Vec<Vec<u8>>,
    /// Paths missing from the worktree.
    pub missing: Vec<Vec<u8>>,
}

/// An in-memory `.git/index`.
///
/// Entries are always kept sorted by `(path, stage)`; unknown extensions are preserved.
#[derive(Clone, Debug)]
pub struct Index {
    entries: Vec<IndexEntry>,
    cache_tree: Option<CacheTree>,
    extensions: Vec<(Vec<u8>, Vec<u8>)>,
    version: u32,
    mtime_secs: Option<i64>,
    mtime_nsecs: Option<u32>,
}

impl Default for Index {
    fn default() -> Self {
        Self::new()
    }
}

impl Index {
    /// An empty index (version 2).
    pub fn new() -> Self {
        Index {
            entries: Vec::new(),
            cache_tree: None,
            extensions: Vec::new(),
            version: 2,
            mtime_secs: None,
            mtime_nsecs: None,
        }
    }

    /// Parses an index file from disk (DIRC v2, v3, or v4), verifying the trailing 20-byte SHA-1
    /// checksum and recording the index file's mtime for racy-Git detection.
    pub fn read(path: &Path) -> Result<Self> {
        let meta = fs::metadata(path)?;
        let (mtime_secs, mtime_nsecs) = extract_mtime(&meta);
        let data = fs::read(path)?;
        let mut index = Self::parse_bytes(&data)?;
        index.mtime_secs = Some(mtime_secs);
        index.mtime_nsecs = Some(mtime_nsecs);
        Ok(index)
    }

    /// Parses an index directly from raw bytes (DIRC v2, v3, or v4), verifying the trailing
    /// 20-byte SHA-1 checksum.
    pub fn parse_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < MIN_INDEX_SIZE {
            return Err(Error::Corrupt(format!(
                "index too short ({} bytes, minimum {})",
                data.len(),
                MIN_INDEX_SIZE
            )));
        }

        if &data[0..4] != DIRC_MAGIC {
            return Err(Error::Corrupt(format!(
                "bad index signature: {:?}",
                &data[0..4]
            )));
        }

        let content_len = data.len() - 20;
        let expected_sha = &data[content_len..];
        let mut hasher = Sha1::new();
        hasher.update(&data[..content_len]);
        let computed_sha = hasher.finish();
        if computed_sha.as_slice() != expected_sha {
            return Err(Error::Corrupt("index SHA-1 checksum mismatch".into()));
        }

        let version = read_be_u32(data, 4)?;
        if !(2..=4).contains(&version) {
            return Err(Error::Corrupt(format!(
                "unsupported index version {}",
                version
            )));
        }

        let entry_count = read_be_u32(data, 8)? as usize;
        // Each entry takes at least 62 bytes on disk (v4) or 64 bytes (v2/v3).
        let max_possible = content_len.saturating_sub(12) / 62;
        if entry_count > max_possible {
            return Err(Error::Corrupt(format!(
                "index entry count {} exceeds payload capacity",
                entry_count
            )));
        }

        let mut cursor = 12usize;
        let mut entries = Vec::with_capacity(entry_count);
        let mut prev_path: Vec<u8> = Vec::new();

        for idx in 0..entry_count {
            let entry_start = cursor;
            if cursor + 62 > content_len {
                return Err(Error::Corrupt(format!(
                    "truncated index entry {} of {}",
                    idx, entry_count
                )));
            }

            let ctime_secs = read_be_u32(data, cursor)? as i32 as i64;
            let ctime_nsecs = read_be_u32(data, cursor + 4)?;
            let mtime_secs = read_be_u32(data, cursor + 8)? as i32 as i64;
            let mtime_nsecs = read_be_u32(data, cursor + 12)?;
            let dev = read_be_u32(data, cursor + 16)?;
            let ino = read_be_u32(data, cursor + 20)?;
            let mode = read_be_u32(data, cursor + 24)?;
            let uid = read_be_u32(data, cursor + 28)?;
            let gid = read_be_u32(data, cursor + 32)?;
            let size = read_be_u32(data, cursor + 36)?;

            let oid = ObjectId::from_slice(&data[cursor + 40..cursor + 60])
                .map_err(|e| Error::Corrupt(format!("bad entry oid: {}", e)))?;
            let raw_flags = read_be_u16(data, cursor + 60)?;
            cursor += 62;

            let stage = ((raw_flags >> 12) & 0x03) as u8;
            let has_extended = (raw_flags & 0x4000) != 0;
            let name_len_hint = (raw_flags & 0x0fff) as usize;

            let extended_flags = if has_extended {
                if version < 3 {
                    return Err(Error::Corrupt(format!(
                        "extended flag set in v{} index entry {}",
                        version, idx
                    )));
                }
                if cursor + 2 > content_len {
                    return Err(Error::Corrupt(format!(
                        "truncated extended flags in entry {}",
                        idx
                    )));
                }
                let ext = read_be_u16(data, cursor)?;
                cursor += 2;
                Some(ext)
            } else {
                None
            };

            let flags = EntryFlags::from_raw(raw_flags, extended_flags);

            let path = if version == 4 {
                let strip_len = decode_v4_varint(data, &mut cursor, content_len)? as usize;
                if strip_len > prev_path.len() {
                    return Err(Error::Corrupt(format!(
                        "v4 prefix strip length {} exceeds previous path length {} at entry {}",
                        strip_len,
                        prev_path.len(),
                        idx
                    )));
                }
                let nul_rel = data[cursor..content_len]
                    .iter()
                    .position(|&b| b == 0)
                    .ok_or_else(|| {
                        Error::Corrupt(format!("unterminated v4 path at entry {}", idx))
                    })?;
                let suffix = &data[cursor..cursor + nul_rel];
                cursor += nul_rel + 1;

                let keep = prev_path.len() - strip_len;
                let mut full_path = Vec::with_capacity(keep + suffix.len());
                full_path.extend_from_slice(&prev_path[..keep]);
                full_path.extend_from_slice(suffix);
                prev_path = full_path.clone();
                full_path
            } else {
                // v2 / v3: NUL-terminated path + 1..=8 NUL padding bytes to 8-byte boundary from entry_start.
                let path_end = if name_len_hint < 0x0fff {
                    let expected_end = cursor + name_len_hint;
                    if expected_end >= content_len || data[expected_end] != 0 {
                        return Err(Error::Corrupt(format!(
                            "missing NUL terminator at declared path length {} for entry {}",
                            name_len_hint, idx
                        )));
                    }
                    expected_end
                } else {
                    let nul_rel = data[cursor..content_len]
                        .iter()
                        .position(|&b| b == 0)
                        .ok_or_else(|| {
                            Error::Corrupt(format!("unterminated long path at entry {}", idx))
                        })?;
                    cursor + nul_rel
                };
                let p = data[cursor..path_end].to_vec();
                // Advance past the NUL byte, then pad to multiple of 8 bytes from entry_start.
                let used = (path_end + 1) - entry_start;
                let padded = (used + 7) & !7;
                let next_cursor = entry_start + padded;
                if next_cursor > content_len {
                    return Err(Error::Corrupt(format!(
                        "truncated entry padding at entry {}",
                        idx
                    )));
                }
                cursor = next_cursor;
                p
            };

            let stat = StatData::new(
                mtime_secs,
                mtime_nsecs,
                ctime_secs,
                ctime_nsecs,
                dev,
                ino,
                uid,
                gid,
                size,
            );
            entries.push(IndexEntry::new(stat, mode, oid, stage, path, flags));
        }

        // Parse trailing extensions until `content_len`.
        let mut cache_tree: Option<CacheTree> = None;
        let mut extensions: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();

        while cursor < content_len {
            if cursor + 8 > content_len {
                return Err(Error::Corrupt(format!(
                    "truncated extension header at offset {}",
                    cursor
                )));
            }
            let sig = &data[cursor..cursor + 4];
            let ext_len = read_be_u32(data, cursor + 4)? as usize;
            cursor += 8;
            if cursor.checked_add(ext_len).map_or(true, |end| end > content_len) {
                return Err(Error::Corrupt(format!(
                    "truncated extension {:?} payload (declared {} bytes)",
                    String::from_utf8_lossy(sig),
                    ext_len
                )));
            }
            let payload = &data[cursor..cursor + ext_len];
            cursor += ext_len;

            if sig == b"TREE" {
                // Invalid/corrupt cache-tree extension is ignored if unparseable, or stored when valid.
                cache_tree = CacheTree::parse(payload);
            } else {
                // Unknown mandatory extension (lowercase first byte): Git rejects unknown mandatory
                // extensions when not understood (all standard optional extensions start with uppercase
                // A-Z, e.g. TREE, REUC, UNTR, FSMN, EOIE, IEOT, link).
                if sig[0].is_ascii_lowercase() && sig != b"link" {
                    return Err(Error::Corrupt(format!(
                        "unsupported mandatory index extension {:?}",
                        String::from_utf8_lossy(sig)
                    )));
                }
                extensions.push((sig.to_vec(), payload.to_vec()));
            }
        }

        // Ensure canonical sort order (fast linear check first).
        let already_sorted = entries.windows(2).all(|w| {
            w[0].path()
                .cmp(w[1].path())
                .then_with(|| w[0].stage().cmp(&w[1].stage()))
                .is_le()
        });
        if !already_sorted {
            entries.sort_by(|a, b| {
                a.path()
                    .cmp(b.path())
                    .then_with(|| a.stage().cmp(&b.stage()))
            });
        }

        Ok(Index {
            entries,
            cache_tree,
            extensions,
            version,
            mtime_secs: None,
            mtime_nsecs: None,
        })
    }

    /// Serializes this index into its canonical on-disk binary representation (including the
    /// trailing 20-byte SHA-1 checksum).
    pub fn serialize(&self, options: &IndexWriteOptions) -> Result<Vec<u8>> {
        let mut buf = Vec::with_capacity(12 + self.entries.len() * 80 + 20);
        self.write_to_writer(&mut buf, options)?;
        Ok(buf)
    }

    /// Writes the index atomically to `path` via `<path>.lock` + fsync + rename.
    ///
    /// Never steals a stale `.lock` file and leaves the original index untouched on error.
    pub fn write(&self, path: &Path, options: &IndexWriteOptions) -> Result<()> {
        let mut lock = LockFile::acquire(path)?;
        self.write_to_writer(&mut lock, options)?;
        lock.commit()?;
        Ok(())
    }

    /// Writes the index atomically to `path` and updates `self`'s tracked index file mtime from
    /// the newly committed file.
    pub fn write_and_update_mtime(&mut self, path: &Path, options: &IndexWriteOptions) -> Result<()> {
        let prev_secs = self.mtime_secs;
        let prev_nsecs = self.mtime_nsecs;
        self.write(path, options)?;
        for entry in &mut self.entries {
            if should_smudge_on_write(entry, prev_secs, prev_nsecs) {
                entry.smudge_size();
            }
            entry.clear_up_to_date();
        }
        if let Ok(meta) = fs::metadata(path) {
            let (secs, nsecs) = extract_mtime(&meta);
            self.mtime_secs = Some(secs);
            self.mtime_nsecs = Some(nsecs);
        }
        Ok(())
    }

    /// Streams header, entries, extensions, and trailing SHA-1 into `writer` using a streaming
    /// `Sha1` hasher.
    fn write_to_writer<W: Write>(&self, writer: &mut W, options: &IndexWriteOptions) -> Result<()> {
        let has_extended_entries = self
            .entries
            .iter()
            .any(|e| e.flags().needs_extended_format());

        // Auto-select write version:
        // - Preserve v4 if requested on this index.
        // - Upgrade to v3 if any entry uses extended flags (skip-worktree, intent-to-add, etc.).
        // - Otherwise write v2 (or v3 if explicitly set to 3).
        let write_version: u32 = if self.version == 4 {
            4
        } else if has_extended_entries || self.version == 3 {
            3
        } else {
            2
        };

        let entry_count = u32::try_from(self.entries.len())
            .map_err(|_| Error::Corrupt("index entry count exceeds u32::MAX".into()))?;

        let mut hw = HashingWriter::new(writer);

        // 12-byte header.
        hw.write_all(DIRC_MAGIC)?;
        hw.write_all(&write_version.to_be_bytes())?;
        hw.write_all(&entry_count.to_be_bytes())?;

        // Entries in canonical order.
        let mut prev_path: &[u8] = &[];
        let mut entry_buf: Vec<u8> = Vec::with_capacity(256);

        for entry in &self.entries {
            entry_buf.clear();
            let st = entry.stat();
            let write_size = if should_smudge_on_write(entry, self.mtime_secs, self.mtime_nsecs) {
                0u32
            } else {
                st.size()
            };
            entry_buf.extend_from_slice(&(st.ctime_secs() as u32).to_be_bytes());
            entry_buf.extend_from_slice(&st.ctime_nsecs().to_be_bytes());
            entry_buf.extend_from_slice(&(st.mtime_secs() as u32).to_be_bytes());
            entry_buf.extend_from_slice(&st.mtime_nsecs().to_be_bytes());
            entry_buf.extend_from_slice(&st.dev().to_be_bytes());
            entry_buf.extend_from_slice(&st.ino().to_be_bytes());
            entry_buf.extend_from_slice(&entry.mode().to_be_bytes());
            entry_buf.extend_from_slice(&st.uid().to_be_bytes());
            entry_buf.extend_from_slice(&st.gid().to_be_bytes());
            entry_buf.extend_from_slice(&write_size.to_be_bytes());
            entry_buf.extend_from_slice(entry.id().as_bytes());

            let path = entry.path();
            let name_len = path.len().min(0x0fff) as u16;
            let use_extended = write_version >= 3 && entry.flags().needs_extended_format();

            let mut raw_flags: u16 = name_len;
            raw_flags |= (u16::from(entry.stage()) & 0x03) << 12;
            if entry.flags().assume_unchanged() {
                raw_flags |= 0x8000;
            }
            if use_extended {
                raw_flags |= 0x4000;
            }
            entry_buf.extend_from_slice(&raw_flags.to_be_bytes());

            if use_extended {
                let ext_bits = entry.flags().raw_extended_bits();
                entry_buf.extend_from_slice(&ext_bits.to_be_bytes());
            }

            if write_version == 4 {
                let common = common_prefix_len(prev_path, path);
                let strip_len = (prev_path.len() - common) as u64;
                encode_v4_varint(strip_len, &mut entry_buf);
                entry_buf.extend_from_slice(&path[common..]);
                entry_buf.push(0);
                prev_path = path;
            } else {
                entry_buf.extend_from_slice(path);
                entry_buf.push(0);
                let rem = entry_buf.len() & 7;
                if rem != 0 {
                    let pad = 8 - rem;
                    entry_buf.resize(entry_buf.len() + pad, 0);
                }
            }

            hw.write_all(&entry_buf)?;
        }

        // Write `TREE` extension unless dropped or empty.
        if !options.drop_cache_tree {
            if let Some(ref ct) = self.cache_tree {
                if !ct.is_empty() {
                    let payload = ct.serialize();
                    if !payload.is_empty() {
                        write_extension(&mut hw, b"TREE", &payload)?;
                    }
                }
            }
        }

        // Preserve non-offset extensions (`REUC`, `UNTR`, `FSMN`, unknown).
        // Always drop stale offset index extensions (`EOIE`, `IEOT`) because offsets change on rewrite.
        for (sig, payload) in &self.extensions {
            if sig.len() != 4 {
                continue;
            }
            if sig.as_slice() == b"EOIE" || sig.as_slice() == b"IEOT" || sig.as_slice() == b"TREE" {
                continue;
            }
            write_extension(&mut hw, sig, payload)?;
        }

        // Trailing 20-byte SHA-1 checksum over all preceding bytes.
        let digest = hw.finish_checksum();
        writer.write_all(&digest)?;
        Ok(())
    }

    /// On-disk format version (2, 3, or 4).
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Sets the preferred on-disk format version (2, 3, or 4).
    ///
    /// Note that writing an index containing entries with extended flags will automatically
    /// upgrade v2 to v3 so no flag bits are lost.
    pub fn set_version(&mut self, version: u32) -> Result<()> {
        if !(2..=4).contains(&version) {
            return Err(Error::Corrupt(format!(
                "unsupported index version {}",
                version
            )));
        }
        self.version = version;
        Ok(())
    }

    /// Tracked index file mtime (seconds since Unix epoch), populated by [`Index::read`].
    pub fn mtime_secs(&self) -> Option<i64> {
        self.mtime_secs
    }

    /// Tracked index file mtime subsecond nanoseconds, populated by [`Index::read`].
    pub fn mtime_nsecs(&self) -> Option<u32> {
        self.mtime_nsecs
    }

    /// Updates the tracked index file mtime (useful for testing or after out-of-band writes).
    pub fn set_mtime(&mut self, secs: i64, nsecs: u32) {
        self.mtime_secs = Some(secs);
        self.mtime_nsecs = Some(nsecs);
    }

    /// All entries in canonical `(path, stage)` order.
    pub fn entries(&self) -> &[IndexEntry] {
        &self.entries
    }

    /// Mutable access to entries (callers must re-sort with [`Index::sort`]).
    pub fn entries_mut(&mut self) -> &mut Vec<IndexEntry> {
        &mut self.entries
    }

    /// Sorts entries into canonical `(path, stage)` order.
    pub fn sort(&mut self) {
        self.entries.sort_by(|a, b| {
            a.path()
                .cmp(b.path())
                .then_with(|| a.stage().cmp(&b.stage()))
        });
    }

    /// Entry for `path` at `stage`, using O(log N) binary search.
    pub fn get(&self, path: &[u8], stage: u8) -> Option<&IndexEntry> {
        self.entries
            .binary_search_by(|e| e.path().cmp(path).then_with(|| e.stage().cmp(&stage)))
            .ok()
            .map(|i| &self.entries[i])
    }

    /// Mutable entry for `path` at `stage`, using O(log N) binary search.
    pub fn get_mut(&mut self, path: &[u8], stage: u8) -> Option<&mut IndexEntry> {
        self.entries
            .binary_search_by(|e| e.path().cmp(path).then_with(|| e.stage().cmp(&stage)))
            .ok()
            .map(|i| &mut self.entries[i])
    }

    /// Inserts or replaces an entry, keeping canonical order and invalidating affected
    /// `CacheTree` ancestors.
    pub fn insert(&mut self, entry: IndexEntry) {
        if let Some(ref mut ct) = self.cache_tree {
            ct.invalidate_path(entry.path());
        }
        match self.entries.binary_search_by(|e| {
            e.path()
                .cmp(entry.path())
                .then_with(|| e.stage().cmp(&entry.stage()))
        }) {
            Ok(i) => self.entries[i] = entry,
            Err(i) => self.entries.insert(i, entry),
        }
    }

    /// Removes every entry for `path` (all stages) or only one stage; returns removals and
    /// invalidates affected `CacheTree` ancestors when anything was removed.
    pub fn remove(&mut self, path: &[u8], stage: Option<u8>) -> usize {
        let before = self.entries.len();
        self.entries
            .retain(|e| !(e.path() == path && stage.map_or(true, |s| e.stage() == s)));
        let removed = before - self.entries.len();
        if removed > 0 {
            if let Some(ref mut ct) = self.cache_tree {
                ct.invalidate_path(path);
            }
        }
        removed
    }

    /// True when any entry has a non-zero stage.
    pub fn has_conflicts(&self) -> bool {
        self.entries.iter().any(|e| e.stage() != 0)
    }

    /// Paths that currently have conflict stages (deduplicated, sorted).
    pub fn unmerged_paths(&self) -> Vec<Vec<u8>> {
        let mut out: Vec<Vec<u8>> = self
            .entries
            .iter()
            .filter(|e| e.stage() != 0)
            .map(|e| e.path().to_vec())
            .collect();
        out.sort();
        out.dedup();
        out
    }

    /// Cached tree extension, when present.
    pub fn cache_tree(&self) -> Option<&CacheTree> {
        self.cache_tree.as_ref()
    }

    /// Replaces the cached tree extension.
    pub fn set_cache_tree(&mut self, tree: Option<CacheTree>) {
        self.cache_tree = tree;
    }

    /// Unknown (and non-`TREE`) extensions preserved from disk as `(signature, payload)` pairs.
    pub fn extensions(&self) -> &[(Vec<u8>, Vec<u8>)] {
        &self.extensions
    }

    /// Mutable access to preserved extensions.
    pub fn extensions_mut(&mut self) -> &mut Vec<(Vec<u8>, Vec<u8>)> {
        &mut self.extensions
    }

    /// Sets or replaces a non-`TREE` extension by its 4-byte signature.
    pub fn set_extension(&mut self, signature: [u8; 4], payload: Vec<u8>) {
        if let Some(existing) = self
            .extensions
            .iter_mut()
            .find(|(sig, _)| sig.as_slice() == &signature)
        {
            existing.1 = payload;
        } else {
            self.extensions.push((signature.to_vec(), payload));
        }
    }

    /// Builds the tree object for the current stage-0 content and writes it to `odb`.
    ///
    /// Refuses indexes containing unmerged conflict stages or `intent-to-add` entries.
    /// Reuses valid `CacheTree` entries when their subtree objects already exist in `odb`.
    pub fn write_tree(&self, odb: &Odb) -> Result<ObjectId> {
        let (root_id, _cache_tree) = self.build_tree_and_cache(odb)?;
        Ok(root_id)
    }

    /// Builds the tree object, writes it to `odb`, and populates `self.cache_tree` with the
    /// resulting valid [`CacheTree`].
    pub fn write_tree_and_cache(&mut self, odb: &Odb) -> Result<ObjectId> {
        let (root_id, cache_tree) = self.build_tree_and_cache(odb)?;
        self.cache_tree = Some(cache_tree);
        Ok(root_id)
    }

    fn build_tree_and_cache(&self, odb: &Odb) -> Result<(ObjectId, CacheTree)> {
        // Validate no unmerged entries or intent-to-add entries.
        for entry in &self.entries {
            if entry.stage() != 0 {
                return Err(Error::Other(format!(
                    "cannot write tree: unmerged path '{}'",
                    entry.path_lossy()
                )));
            }
            if entry.flags().intent_to_add() {
                return Err(Error::Other(format!(
                    "cannot write tree: intent-to-add entry '{}'",
                    entry.path_lossy()
                )));
            }
        }

        let existing_root = self.cache_tree.as_ref().and_then(|ct| ct.root());
        let (root_id, root_node) = write_tree_range(
            odb,
            &self.entries,
            b"",
            b"",
            existing_root,
        )?;
        Ok((root_id, CacheTree::from_root(root_node)))
    }

    /// Reads tree(s) into the index according to `options`:
    /// - 0 trees (`options.trees.is_empty()`): empties the index (or removes entries under `prefix`).
    /// - 1 tree: 1-way read; supports `--prefix=<dir>` and `--reset` / `-m`.
    /// - 2 trees (`<old> <new>`): 2-way merge preserving unchanged local index entries & stat cache.
    /// - 3 trees (`<base> <ours> <theirs>`): 3-way merge recording conflict stages 1/2/3 and handling
    ///   directory/file (D/F) transitions.
    pub fn read_tree(&mut self, odb: &Odb, options: &ReadTreeOptions) -> Result<()> {
        let prefix = normalize_prefix(options.prefix.as_deref())?;

        match options.trees.len() {
            0 => {
                if prefix.is_empty() {
                    self.entries.clear();
                    self.cache_tree = None;
                } else {
                    self.entries.retain(|e| !e.path().starts_with(&prefix));
                    self.cache_tree = None;
                }
                Ok(())
            }
            1 => {
                let tree_id = options.trees[0];
                let tree_entries = flatten_tree(odb, &tree_id, &prefix)?;

                if !prefix.is_empty() {
                    // `--prefix=<dir>` merges the tree under `<prefix>` into the existing index.
                    // Reject if any existing entry already lives under `<prefix>` (unless `--reset`
                    // clears them) or causes a D/F collision.
                    if !options.reset {
                        for existing in &self.entries {
                            if existing.path().starts_with(&prefix) {
                                return Err(Error::ProtectedPath(existing.path_lossy()));
                            }
                        }
                        // Also check D/F collision with prefix path itself (e.g. file `sub` vs prefix `sub/`).
                        let prefix_no_slash = &prefix[..prefix.len() - 1];
                        if self.entries.iter().any(|e| e.path() == prefix_no_slash) {
                            return Err(Error::ProtectedPath(
                                String::from_utf8_lossy(prefix_no_slash).into_owned(),
                            ));
                        }
                    } else {
                        let prefix_no_slash = &prefix[..prefix.len() - 1];
                        self.entries.retain(|e| {
                            !e.path().starts_with(&prefix) && e.path() != prefix_no_slash
                        });
                    }

                    for te in tree_entries {
                        self.insert(IndexEntry::new(
                            StatData::default(),
                            te.mode.to_octal(),
                            te.id,
                            0,
                            te.path,
                            EntryFlags::new(),
                        ));
                    }
                    self.cache_tree = None;
                    return Ok(());
                }

                if options.merge && !options.reset {
                    // 1-way merge (`read-tree -m <tree>`): carry over stat cache for paths whose
                    // OID and mode match the current stage-0 index entry.
                    let mut existing_by_path: BTreeMap<Vec<u8>, IndexEntry> = BTreeMap::new();
                    for e in self.entries.drain(..) {
                        if e.stage() == 0 {
                            existing_by_path.insert(e.path().to_vec(), e);
                        }
                    }
                    let mut new_entries = Vec::with_capacity(tree_entries.len());
                    for te in tree_entries {
                        let mode_octal = te.mode.to_octal();
                        let entry = match existing_by_path.get(&te.path) {
                            Some(cur) if *cur.id() == te.id && cur.mode() == mode_octal => {
                                cur.clone()
                            }
                            _ => IndexEntry::new(
                                StatData::default(),
                                mode_octal,
                                te.id,
                                0,
                                te.path,
                                EntryFlags::new(),
                            ),
                        };
                        new_entries.push(entry);
                    }
                    self.entries = new_entries;
                    self.sort();
                    self.cache_tree = None;
                } else {
                    // Plain 1-way read or `--reset`: replace index completely with tree contents.
                    self.entries = tree_entries
                        .into_iter()
                        .map(|te| {
                            IndexEntry::new(
                                StatData::default(),
                                te.mode.to_octal(),
                                te.id,
                                0,
                                te.path,
                                EntryFlags::new(),
                            )
                        })
                        .collect();
                    self.sort();
                    // Populate a fresh CacheTree directly from the loaded tree.
                    self.cache_tree = build_cache_tree_from_odb(odb, &tree_id).ok();
                }
                Ok(())
            }
            2 => {
                if !prefix.is_empty() {
                    return Err(Error::Other(
                        "read-tree: --prefix is only supported with a single tree".into(),
                    ));
                }
                let old_id = options.trees[0];
                let new_id = options.trees[1];
                self.read_tree_two_way(odb, &old_id, &new_id, options.reset)
            }
            3 => {
                if !prefix.is_empty() {
                    return Err(Error::Other(
                        "read-tree: --prefix is only supported with a single tree".into(),
                    ));
                }
                let base_id = options.trees[0];
                let ours_id = options.trees[1];
                let theirs_id = options.trees[2];
                self.read_tree_three_way(
                    odb,
                    &base_id,
                    &ours_id,
                    &theirs_id,
                    options.reset,
                    options.aggressive,
                )
            }
            n => Err(Error::Other(format!(
                "read-tree: expected 0..=3 trees, got {}",
                n
            ))),
        }
    }

    /// Standard Git 2-way merge (`read-tree -m <old> <new>`), following `Documentation/git-read-tree.txt`:
    /// - Preserves local index additions/modifications when `old == new` (or path unchanged between trees).
    /// - Updates paths changed from `old` to `new` when the current index matches `old` (or already matches `new`).
    /// - Rejects dirty paths (unless `reset` is true) where index differs from both `old` and `new` and `old != new`.
    fn read_tree_two_way(
        &mut self,
        odb: &Odb,
        old_id: &ObjectId,
        new_id: &ObjectId,
        reset: bool,
    ) -> Result<()> {
        if !reset && self.has_conflicts() {
            return Err(Error::Other(
                "cannot perform 2-way read-tree with unmerged index entries".into(),
            ));
        }

        let old_map = flatten_tree_map(odb, old_id)?;
        let new_map = flatten_tree_map(odb, new_id)?;
        let mut idx_map: BTreeMap<Vec<u8>, IndexEntry> = BTreeMap::new();
        for e in &self.entries {
            if e.stage() == 0 {
                idx_map.insert(e.path().to_vec(), e.clone());
            }
        }

        let mut all_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
        all_paths.extend(old_map.keys().cloned());
        all_paths.extend(new_map.keys().cloned());
        all_paths.extend(idx_map.keys().cloned());

        let mut result_entries: Vec<IndexEntry> = Vec::new();

        for path in all_paths {
            let old = old_map.get(&path);
            let new = new_map.get(&path);
            let cur = idx_map.get(&path);

            let same_old_new = flat_opt_eq(old, new);
            let same_cur_old = index_matches_flat(cur, old);
            let same_cur_new = index_matches_flat(cur, new);

            match (cur, old, new) {
                // Case 1: Nothing in index, nothing in old, nothing in new -> impossible.
                (None, None, None) => {}
                // Case 2/3: Added in new, absent in old and index -> take new.
                (None, None, Some(n)) => {
                    result_entries.push(entry_from_flat(&path, n, 0));
                }
                // Case 4/5: Absent in index, present in old, absent in new -> stays deleted.
                (None, Some(_), None) => {}
                // Case 6/7: Absent in index, present in old & new:
                // - If old == new, keep local deletion (unless reset).
                // - If old != new, conflict unless reset (take new).
                (None, Some(_), Some(n)) => {
                    if reset {
                        result_entries.push(entry_from_flat(&path, n, 0));
                    } else if same_old_new {
                        // Local removal kept.
                    } else {
                        return Err(Error::ProtectedPath(
                            String::from_utf8_lossy(&path).into_owned(),
                        ));
                    }
                }
                // Case 8/9: Present in index, absent in old and new -> keep local untracked/staged addition (unless reset).
                (Some(c), None, None) => {
                    if !reset {
                        result_entries.push(c.clone());
                    }
                }
                // Case 10/11: Present in index, absent in old, present in new:
                // - If index == new, keep index (with stat cache!).
                // - Else if reset, take new; else error (would overwrite staged addition).
                (Some(c), None, Some(n)) => {
                    if same_cur_new {
                        result_entries.push(c.clone());
                    } else if reset {
                        result_entries.push(entry_from_flat(&path, n, 0));
                    } else {
                        return Err(Error::ProtectedPath(
                            String::from_utf8_lossy(&path).into_owned(),
                        ));
                    }
                }
                // Case 12/13: Present in index, present in old, absent in new:
                // - If index == old (or reset), delete.
                // - Else error (local modification would be lost).
                (Some(_), Some(_), None) => {
                    if same_cur_old || reset {
                        // Delete from index.
                    } else {
                        return Err(Error::ProtectedPath(
                            String::from_utf8_lossy(&path).into_owned(),
                        ));
                    }
                }
                // Case 14..21: Present in index, old, and new:
                // - If index == new -> keep index (with stat cache).
                // - Else if old == new -> keep index (preserves local staged edit!).
                // - Else if index == old -> fast-forward to new.
                // - Else -> if reset take new, else error.
                (Some(c), Some(_), Some(n)) => {
                    if same_cur_new || (same_old_new && !reset) {
                        result_entries.push(c.clone());
                    } else if same_cur_old || reset {
                        result_entries.push(entry_from_flat(&path, n, 0));
                    } else {
                        return Err(Error::ProtectedPath(
                            String::from_utf8_lossy(&path).into_owned(),
                        ));
                    }
                }
            }
        }

        // Check for D/F collisions in the resulting stage-0 entries.
        if !reset {
            check_df_collisions(&result_entries)?;
        }

        self.entries = result_entries;
        self.sort();
        self.cache_tree = None;
        Ok(())
    }

    /// Standard Git 3-way merge (`read-tree -m [--aggressive] <base> <ours> <theirs>`),
    /// matching upstream Git's `threeway_merge` trivial merge table (`unpack-trees.c`):
    /// - Rejects dirty stage-0 index entries that differ from `ours` (unless `reset` is true, or
    ///   the path resolves trivially to `theirs` with `base == ours` and the index already
    ///   matches `theirs`).
    /// - Non-aggressive (`aggressive == false`): preserves conflict stages for deletion cases
    ///   (both deleted -> stage 1; ours deleted with `base == theirs` -> stages 1 & 3;
    ///   theirs deleted with `base == ours` -> stages 1 & 2).
    /// - Aggressive (`aggressive == true`): cleanly resolves those three deletion cases by
    ///   dropping the path from the index.
    /// - Resolves trivial non-deletion cases cleanly at stage 0 (preserving local index stat
    ///   cache when the resolved result matches the current index entry).
    /// - Records non-trivial conflicts and directory/file (D/F) conflicts with stage 1 (base),
    ///   stage 2 (ours), stage 3 (theirs).
    fn read_tree_three_way(
        &mut self,
        odb: &Odb,
        base_id: &ObjectId,
        ours_id: &ObjectId,
        theirs_id: &ObjectId,
        reset: bool,
        aggressive: bool,
    ) -> Result<()> {
        if !reset && self.has_conflicts() {
            return Err(Error::Other(
                "cannot perform 3-way read-tree with unmerged index entries".into(),
            ));
        }

        let base_map = flatten_tree_map(odb, base_id)?;
        let ours_map = flatten_tree_map(odb, ours_id)?;
        let theirs_map = flatten_tree_map(odb, theirs_id)?;

        let mut idx_map: BTreeMap<Vec<u8>, IndexEntry> = BTreeMap::new();
        for e in &self.entries {
            if e.stage() == 0 {
                idx_map.insert(e.path().to_vec(), e.clone());
            }
        }

        // Collect all directory prefixes present in ours and theirs so we detect D/F conflicts.
        let ours_dirs = collect_dir_prefixes(&ours_map);
        let theirs_dirs = collect_dir_prefixes(&theirs_map);

        let mut all_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
        all_paths.extend(base_map.keys().cloned());
        all_paths.extend(ours_map.keys().cloned());
        all_paths.extend(theirs_map.keys().cloned());

        let mut result_entries: Vec<IndexEntry> = Vec::new();

        for path in &all_paths {
            let base = base_map.get(path);
            let ours = ours_map.get(path);
            let theirs = theirs_map.get(path);
            let cur = idx_map.get(path);

            // Detect D/F conflict:
            // 1. This path is a file in one side while a directory at the same path exists in the other side.
            // 2. Any ancestor prefix of this path is a file in the other side.
            let df_conflict = (ours.is_some() && theirs_dirs.contains(path))
                || (theirs.is_some() && ours_dirs.contains(path))
                || has_ancestor_file(path, &ours_map, &theirs_map);

            let b_eq_o = flat_opt_eq(base, ours);
            let b_eq_t = flat_opt_eq(base, theirs);
            let o_eq_t = flat_opt_eq(ours, theirs);

            // Dirty stage-0 index check (upstream Git `threeway_merge` / `verify_uptodate`):
            // When `!reset`, an existing stage-0 index entry that differs from `ours` is rejected
            // EXCEPT when the merge trivially fast-forwards to `theirs` (`!df_conflict && b_eq_o`)
            // and the index entry already matches `theirs` (`theirs.is_some()`).
            if !reset {
                if let Some(c) = cur {
                    let matches_ours = index_matches_flat(Some(c), ours);
                    if !matches_ours {
                        let already_matches_theirs = !df_conflict
                            && b_eq_o
                            && theirs.is_some()
                            && index_matches_flat(Some(c), theirs);
                        if !already_matches_theirs {
                            return Err(Error::ProtectedPath(
                                String::from_utf8_lossy(path).into_owned(),
                            ));
                        }
                    }
                }
            }

            if !df_conflict {
                // Trivial resolution rules (Git's `threeway_merge` in `unpack-trees.c`):
                // - Deletion cases (`winner == None`):
                //   * Both deleted (`base.is_some(), ours == None, theirs == None`)
                //   * Ours deleted, theirs unchanged (`base == theirs, ours == None`)
                //   * Theirs deleted, ours unchanged (`base == ours, theirs == None`)
                //   In non-aggressive mode (`!aggressive`), upstream Git leaves conflict stages
                //   in the index (stage 1; stages 1+3; stages 1+2). With `aggressive == true`,
                //   these three deletion cases resolve cleanly to deletion (no entry).
                // - Non-deletion trivial cases:
                //   * `ours == theirs` (`Some(x), Some(x)`): take `ours` at stage 0.
                //   * `base == theirs` (`ours` changed/added): take `ours` at stage 0.
                //   * `base == ours` (`theirs` changed/added): take `theirs` at stage 0.
                let resolved: Option<Option<&FlatTreeEntry>> = if o_eq_t {
                    match ours {
                        Some(w) => Some(Some(w)),
                        None => {
                            // Both deleted from base.
                            if aggressive {
                                Some(None)
                            } else {
                                None
                            }
                        }
                    }
                } else if b_eq_t {
                    match ours {
                        Some(w) => Some(Some(w)),
                        None => {
                            // Ours deleted, theirs unchanged from base.
                            if aggressive {
                                Some(None)
                            } else {
                                None
                            }
                        }
                    }
                } else if b_eq_o {
                    match theirs {
                        Some(w) => Some(Some(w)),
                        None => {
                            // Theirs deleted, ours unchanged from base.
                            if aggressive {
                                Some(None)
                            } else {
                                None
                            }
                        }
                    }
                } else {
                    None
                };

                if let Some(winner) = resolved {
                    if let Some(w) = winner {
                        if index_matches_flat(cur, Some(w)) {
                            result_entries.push(cur.unwrap().clone());
                        } else {
                            result_entries.push(entry_from_flat(path, w, 0));
                        }
                    }
                    continue;
                }
            }

            // Non-trivial conflict (or non-aggressive deletion, or D/F conflict):
            // emit stages 1 (base), 2 (ours), 3 (theirs).
            if let Some(b) = base {
                result_entries.push(entry_from_flat(path, b, 1));
            }
            if let Some(o) = ours {
                result_entries.push(entry_from_flat(path, o, 2));
            }
            if let Some(t) = theirs {
                result_entries.push(entry_from_flat(path, t, 3));
            }
        }

        // Handle extra stage-0 index entries not present in any of the three trees:
        // In upstream Git's 3-way merge (`!reset`), an extra staged entry differs from `ours`
        // (which is None), so it is a dirty index entry and must be rejected unless `reset`.
        if !reset {
            for path in idx_map.keys() {
                if !all_paths.contains(path) {
                    return Err(Error::ProtectedPath(
                        String::from_utf8_lossy(path).into_owned(),
                    ));
                }
            }
        }

        self.entries = result_entries;
        self.sort();
        self.cache_tree = None;
        Ok(())
    }

    /// Refreshes the stat cache from the worktree in a single O(N) pass with at most one
    /// `lstat` per entry.
    ///
    /// Hard zero-redundant-read invariant:
    /// - Entries whose cached `lstat` matches the worktree and are not racy are left completely
    ///   untouched without reading file content.
    /// - Only stat-mismatched or racy entries have their worktree bytes hashed via
    ///   `hash_object(ObjectKind::Blob, &bytes)` (never opening loose objects in ODB).
    /// - When the content hash matches `entry.id()` and the canonical mode matches `entry.mode()`,
    ///   the cached `StatData` is updated (unless `options.dry_run` is set) and the path is
    ///   recorded in `RefreshReport::updated`.
    /// - When the content hash or mode differs (or when a file type changed), the path is
    ///   recorded in `RefreshReport::needs_content_check`.
    /// - Honours `options.dry_run`, `options.ignore_missing`, `options.ignore_unmerged`,
    ///   `options.fix_racy`, `assume-unchanged`, `skip-worktree`, symlinks, and passive `160000`
    ///   gitlinks.
    pub fn refresh(&mut self, work_tree: &Path, options: &RefreshOptions) -> Result<RefreshReport> {
        let mut report = RefreshReport::default();
        let index_mtime = self.mtime_secs;
        let index_mtime_nsecs = self.mtime_nsecs;

        let mut i = 0;
        while i < self.entries.len() {
            // Skip unmerged entries (stages 1/2/3).
            if self.entries[i].stage() != 0 {
                if !options.ignore_unmerged {
                    let path = self.entries[i].path().to_vec();
                    // Deduplicate across stages 1/2/3 for the same path.
                    if report.needs_content_check.last().map(|p| p.as_slice())
                        != Some(path.as_slice())
                    {
                        report.needs_content_check.push(path);
                    }
                }
                i += 1;
                continue;
            }

            // Honour assume-unchanged and skip-worktree: never lstat or read worktree.
            if self.entries[i].flags().assume_unchanged()
                || self.entries[i].flags().skip_worktree()
            {
                i += 1;
                continue;
            }

            // Intent-to-add entries are always dirty until staged; do not update their stat cache.
            if self.entries[i].flags().intent_to_add() {
                let fs_path = join_repo_path(work_tree, self.entries[i].path());
                match fs::symlink_metadata(&fs_path) {
                    Ok(_) => report
                        .needs_content_check
                        .push(self.entries[i].path().to_vec()),
                    Err(e) if is_missing_io_error(&e) => {
                        if !options.ignore_missing {
                            report.missing.push(self.entries[i].path().to_vec());
                        }
                    }
                    Err(e) => return Err(Error::Io(e)),
                }
                i += 1;
                continue;
            }

            let fs_path = join_repo_path(work_tree, self.entries[i].path());
            let meta = match fs::symlink_metadata(&fs_path) {
                Ok(m) => m,
                Err(e) if is_missing_io_error(&e) => {
                    if !options.ignore_missing {
                        report.missing.push(self.entries[i].path().to_vec());
                    }
                    i += 1;
                    continue;
                }
                Err(e) => return Err(Error::Io(e)),
            };

            let entry_mode = self.entries[i].mode();

            // Passive 160000 gitlinks: a directory on disk matches cleanly without reading inside.
            if entry_mode == 0o160000 {
                if meta.is_dir() {
                    // Clean passive gitlink.
                } else {
                    report
                        .needs_content_check
                        .push(self.entries[i].path().to_vec());
                }
                i += 1;
                continue;
            }

            let Some(disk_mode) = canonical_mode_from_metadata(&meta) else {
                report
                    .needs_content_check
                    .push(self.entries[i].path().to_vec());
                i += 1;
                continue;
            };

            // Type change (e.g. file <-> symlink <-> dir) or mode bit change (100644 <-> 100755):
            if disk_mode != entry_mode {
                report
                    .needs_content_check
                    .push(self.entries[i].path().to_vec());
                i += 1;
                continue;
            }

            let disk_stat = StatData::from_metadata(&meta);
            let cached_stat = *self.entries[i].stat();
            let entry_id = *self.entries[i].id();
            let stat_matches =
                stat_matches_for_entry(&cached_stat, &disk_stat, entry_mode, &entry_id);
            let is_racy = is_stat_racy(
                &cached_stat,
                entry_mode,
                &entry_id,
                index_mtime,
                index_mtime_nsecs,
            );

            // Fast zero-read path:
            // - Always skip reading when stat matches AND entry is not racy.
            // - When `options.fix_racy == false`, also skip reading stat-matching racy entries
            //   (unless the entry is smudged, which never matches `stat_matches`).
            if stat_matches && (!is_racy || !options.fix_racy) {
                i += 1;
                continue;
            }

            // Slow path: stat differs or entry is racy/smudged -> hash worktree bytes directly.
            let content_matches = match worktree_content_matches_oid(
                &fs_path,
                entry_mode,
                self.entries[i].id(),
            ) {
                Ok(matched) => matched,
                Err(e) if is_missing_io_error(&e) => {
                    if !options.ignore_missing {
                        report.missing.push(self.entries[i].path().to_vec());
                    }
                    i += 1;
                    continue;
                }
                Err(e) => return Err(Error::Io(e)),
            };

            if content_matches {
                // Content and mode match the index OID: refresh the cached stat data if it changed,
                // or if this entry was racy and `fix_racy` is enabled so callers know to rewrite
                // `.git/index` and advance its mtime past the racy file.
                if cached_stat != disk_stat || (is_racy && options.fix_racy) {
                    if !options.dry_run {
                        self.entries[i].set_stat(disk_stat);
                        self.entries[i].mark_up_to_date();
                    }
                    report.updated.push(self.entries[i].path().to_vec());
                }
            } else {
                report
                    .needs_content_check
                    .push(self.entries[i].path().to_vec());
            }

            i += 1;
        }

        Ok(report)
    }

    /// Checks a single stage-0 index entry against the worktree with zero redundant reads.
    ///
    /// Returns `(state, stat_updated)` where `stat_updated` is true only if `allow_stat_update`
    /// is true and `entry`'s cached `StatData` was updated after verifying its content hash.
    /// Never opens loose objects in ODB (computes `hash_object(ObjectKind::Blob, &bytes)` directly).
    pub(crate) fn check_entry_worktree(
        entry: &mut IndexEntry,
        work_tree: &Path,
        index_mtime_secs: Option<i64>,
        index_mtime_nsecs: Option<u32>,
        allow_stat_update: bool,
        submodule_summary: bool,
    ) -> Result<(WorktreeEntryChange, bool)> {
        if entry.flags().assume_unchanged() || entry.flags().skip_worktree() {
            return Ok((WorktreeEntryChange::Clean, false));
        }

        let fs_path = join_repo_path(work_tree, entry.path());
        let meta = match fs::symlink_metadata(&fs_path) {
            Ok(m) => m,
            Err(e) if is_missing_io_error(&e) => {
                return Ok((WorktreeEntryChange::Deleted, false));
            }
            Err(e) => return Err(Error::Io(e)),
        };

        // Intent-to-add entries appear as Added in worktree if present on disk (or Deleted above).
        if entry.flags().intent_to_add() {
            return Ok((WorktreeEntryChange::IntentToAddPresent, false));
        }

        let entry_mode = entry.mode();

        // Passive 160000 gitlink handling:
        if entry_mode == 0o160000 {
            if !meta.is_dir() {
                return Ok((WorktreeEntryChange::TypeChanged, false));
            }
            if submodule_summary {
                if let Some(sub_head) = read_gitlink_head(&fs_path) {
                    if &sub_head != entry.id() {
                        return Ok((WorktreeEntryChange::Modified, false));
                    }
                }
            }
            return Ok((WorktreeEntryChange::Clean, false));
        }

        // Regular file or symlink entry replaced by a directory on disk:
        // Git reports a tracked file replaced by a directory as Deleted in worktree (` D path`).
        if meta.is_dir() {
            return Ok((WorktreeEntryChange::Deleted, false));
        }

        let Some(disk_mode) = canonical_mode_from_metadata(&meta) else {
            return Ok((WorktreeEntryChange::TypeChanged, false));
        };

        // File <-> symlink type change (different S_IFMT).
        if (disk_mode & 0o170000) != (entry_mode & 0o170000) {
            return Ok((WorktreeEntryChange::TypeChanged, false));
        }

        // Executable bit changed (100644 <-> 100755): modified without needing to read file!
        if disk_mode != entry_mode {
            return Ok((WorktreeEntryChange::Modified, false));
        }

        let disk_stat = StatData::from_metadata(&meta);
        let cached_stat = *entry.stat();
        let entry_id = *entry.id();
        let stat_matches =
            stat_matches_for_entry(&cached_stat, &disk_stat, entry_mode, &entry_id);
        let is_racy = is_stat_racy(
            &cached_stat,
            entry_mode,
            &entry_id,
            index_mtime_secs,
            index_mtime_nsecs,
        );

        // Zero-read fast path!
        if stat_matches && !is_racy {
            return Ok((WorktreeEntryChange::Clean, false));
        }

        // Stat differs or entry is racy/smudged: hash worktree content directly.
        // Fast-reject size mismatch for regular files when disk size != cached size?
        // Careful: cached size might be 0 (smudged), or truncated to 32-bit, so only trust
        // full content hash comparison against `entry.id()`.
        let content_matches = match worktree_content_matches_oid(&fs_path, entry_mode, entry.id()) {
            Ok(m) => m,
            Err(e) if is_missing_io_error(&e) => {
                return Ok((WorktreeEntryChange::Deleted, false));
            }
            Err(e) => return Err(Error::Io(e)),
        };

        if content_matches {
            if allow_stat_update && (cached_stat != disk_stat || is_racy) {
                entry.set_stat(disk_stat);
                entry.mark_up_to_date();
                return Ok((WorktreeEntryChange::Clean, true));
            }
            return Ok((WorktreeEntryChange::Clean, false));
        }

        Ok((WorktreeEntryChange::Modified, false))
    }

    /// True when `entry`'s cached timestamps are racy relative to `index_mtime_secs` (or when
    /// the entry is smudged — either all-zero stat metadata or `size == 0` for a non-gitlink,
    /// non-empty-blob entry).
    ///
    /// Following Git's `ce_smudged` / `ie_match_stat` racy-Git rule:
    /// - Any smudged entry (all-zero stat, or `size == 0` with `id != EMPTY_BLOB_OID` and
    ///   `mode != 160000`) is always racy and must be content-verified.
    /// - Any entry with `mtime_secs >= index_mtime_secs` is racy because a subsequent edit
    ///   within the same timestamp tick could leave `mtime` identical.
    /// - If the index also tracks nanosecond precision (`self.mtime_nsecs`) and
    ///   `index_mtime_secs` matches `self.mtime_secs`, subsecond nanoseconds are compared when
    ///   both sides carry non-zero nanoseconds; otherwise second granularity (`>=`) is used
    ///   conservatively so racy edits are never missed.
    pub fn is_racy(&self, entry: &IndexEntry, index_mtime_secs: i64) -> bool {
        let stat = entry.stat();
        // Smudged / unpopulated stat entries (including size==0 non-empty blobs) must always be
        // content-verified.
        if is_smudged_stat(stat, entry.mode(), entry.id()) {
            return true;
        }
        if stat.mtime_secs() > index_mtime_secs {
            return true;
        }
        if stat.mtime_secs() == index_mtime_secs {
            // If both index and entry have non-zero subsecond timestamps and the caller passed
            // this index's own mtime_secs, we can refine to nanosecond comparison (`>=`).
            // If either side has 0 nsecs (coarse FS or second-only comparison), treat equal
            // seconds conservatively as racy.
            if let (Some(self_secs), Some(self_nsecs)) = (self.mtime_secs, self.mtime_nsecs) {
                if self_secs == index_mtime_secs && self_nsecs != 0 && stat.mtime_nsecs() != 0 {
                    return stat.mtime_nsecs() >= self_nsecs;
                }
            }
            return true;
        }
        false
    }

    /// Convenience helper checking racy status against the index's own tracked `mtime_secs`.
    /// Returns `true` if `entry` is smudged or if `self.mtime_secs` is present and
    /// `self.is_racy(entry, mtime_secs)` holds.
    pub fn is_entry_racy(&self, entry: &IndexEntry) -> bool {
        if is_smudged_stat(entry.stat(), entry.mode(), entry.id()) {
            return true;
        }
        match self.mtime_secs {
            Some(secs) => self.is_racy(entry, secs),
            None => false,
        }
    }

    /// Applies index updates produced by `git apply --index` / `--cached`.
    ///
    /// Clears any conflict stages on updated paths, updates or creates stage-0 entries,
    /// removes deleted paths, keeps canonical `(path, stage)` ordering, and invalidates
    /// affected `CacheTree` nodes.
    pub fn apply_updates(&mut self, updates: &[IndexUpdate]) -> Result<()> {
        for upd in updates {
            if upd.path.is_empty() {
                return Err(Error::Corrupt("IndexUpdate has empty path".into()));
            }
            if upd.remove {
                self.remove(&upd.path, None);
                continue;
            }

            // Preserve existing entry metadata where the update only specifies a subset of fields
            // (e.g. mode-only change or content-only change).
            let prev = self.get(&upd.path, 0).cloned();

            let new_mode = match (upd.mode, prev.as_ref()) {
                (Some(m), _) => m,
                (None, Some(e)) => e.mode(),
                (None, None) => 0o100644,
            };
            let new_id = match (upd.id, prev.as_ref()) {
                (Some(id), _) => id,
                (None, Some(e)) => *e.id(),
                (None, None) => {
                    return Err(Error::Other(format!(
                        "IndexUpdate for new path '{}' is missing object id",
                        String::from_utf8_lossy(&upd.path)
                    )));
                }
            };

            // Clear any conflict stages (1, 2, 3) for this path before inserting stage 0.
            self.remove(&upd.path, None);

            // Reset stat cache to smudged default when content/mode changed so a subsequent
            // refresh/status re-validates against the worktree.
            let stat = match prev.as_ref() {
                Some(e) if *e.id() == new_id && e.mode() == new_mode => *e.stat(),
                _ => StatData::default(),
            };
            let flags = prev
                .as_ref()
                .map(|e| {
                    let mut f = *e.flags();
                    f.set_intent_to_add(false);
                    f
                })
                .unwrap_or_else(EntryFlags::new);

            let entry = IndexEntry::new(stat, new_mode, new_id, 0, upd.path.clone(), flags);
            self.insert(entry);
        }
        Ok(())
    }
}

impl IndexView for Index {
    fn len(&self) -> usize {
        self.entries.len()
    }

    fn entry(&self, n: usize) -> Option<IndexEntryView<'_>> {
        self.entries.get(n).map(|e| IndexEntryView {
            path: e.path(),
            stage: e.stage(),
            mode: e.mode(),
            id: e.id(),
            size: u64::from(e.stat().size()),
            assume_unchanged: e.flags().assume_unchanged(),
            skip_worktree: e.flags().skip_worktree(),
        })
    }

    fn find(&self, path: &[u8], stage: u8) -> Option<IndexEntryView<'_>> {
        self.get(path, stage).map(|e| IndexEntryView {
            path: e.path(),
            stage: e.stage(),
            mode: e.mode(),
            id: e.id(),
            size: u64::from(e.stat().size()),
            assume_unchanged: e.flags().assume_unchanged(),
            skip_worktree: e.flags().skip_worktree(),
        })
    }

    fn has_conflicts(&self) -> bool {
        Index::has_conflicts(self)
    }
}

// ---------------------------------------------------------------------------
// Binary codec helpers
// ---------------------------------------------------------------------------

struct HashingWriter<'a, W: Write> {
    inner: &'a mut W,
    hasher: Sha1,
}

impl<'a, W: Write> HashingWriter<'a, W> {
    fn new(inner: &'a mut W) -> Self {
        HashingWriter {
            inner,
            hasher: Sha1::new(),
        }
    }

    fn write_all(&mut self, data: &[u8]) -> Result<()> {
        self.hasher.update(data);
        self.inner.write_all(data)?;
        Ok(())
    }

    fn finish_checksum(self) -> [u8; 20] {
        self.hasher.finish()
    }
}

fn write_extension<W: Write>(
    hw: &mut HashingWriter<'_, W>,
    sig: &[u8],
    payload: &[u8],
) -> Result<()> {
    let len = u32::try_from(payload.len())
        .map_err(|_| Error::Corrupt("extension payload exceeds u32::MAX".into()))?;
    hw.write_all(sig)?;
    hw.write_all(&len.to_be_bytes())?;
    hw.write_all(payload)?;
    Ok(())
}

fn read_be_u16(data: &[u8], offset: usize) -> Result<u16> {
    let slice = data
        .get(offset..offset + 2)
        .ok_or_else(|| Error::Corrupt("unexpected EOF reading u16".into()))?;
    Ok(u16::from_be_bytes([slice[0], slice[1]]))
}

fn read_be_u32(data: &[u8], offset: usize) -> Result<u32> {
    let slice = data
        .get(offset..offset + 4)
        .ok_or_else(|| Error::Corrupt("unexpected EOF reading u32".into()))?;
    Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Decodes Git's big-endian continuation varint (used by pack OFS_DELTA and index v4 path prefix
/// strip length): `c & 0x7f`, while `(c & 0x80) != 0` do `val = ((val + 1) << 7) | (next & 0x7f)`.
fn decode_v4_varint(data: &[u8], cursor: &mut usize, limit: usize) -> Result<u64> {
    if *cursor >= limit {
        return Err(Error::Corrupt("truncated v4 path varint".into()));
    }
    let mut b = data[*cursor];
    *cursor += 1;
    let mut val = u64::from(b & 0x7f);
    while (b & 0x80) != 0 {
        if *cursor >= limit {
            return Err(Error::Corrupt("truncated v4 path varint continuation".into()));
        }
        b = data[*cursor];
        *cursor += 1;
        val = val
            .checked_add(1)
            .and_then(|v| v.checked_shl(7))
            .ok_or_else(|| Error::Corrupt("v4 path varint overflow".into()))?;
        val |= u64::from(b & 0x7f);
    }
    Ok(val)
}

/// Encodes Git's big-endian continuation varint (inverse of [`decode_v4_varint`]).
fn encode_v4_varint(mut val: u64, out: &mut Vec<u8>) {
    let mut tmp = [0u8; 10];
    let mut pos = tmp.len() - 1;
    tmp[pos] = (val & 0x7f) as u8;
    val >>= 7;
    while val > 0 {
        val -= 1;
        pos -= 1;
        tmp[pos] = 0x80 | ((val & 0x7f) as u8);
        val >>= 7;
    }
    out.extend_from_slice(&tmp[pos..]);
}

fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn extract_mtime(meta: &fs::Metadata) -> (i64, u32) {
    #[cfg(unix)]
    {
        (meta.mtime(), meta.mtime_nsec() as u32)
    }
    #[cfg(not(unix))]
    {
        meta.modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| (d.as_secs() as i64, d.subsec_nanos()))
            .unwrap_or((0, 0))
    }
}

// ---------------------------------------------------------------------------
// write_tree helpers (O(N) hierarchical builder with CacheTree reuse)
// ---------------------------------------------------------------------------

/// Recursively builds a `Tree` object from the contiguous sorted slice `entries`, where every
/// entry in `entries` starts with `prefix` (empty for root, or `"dir/"` for a subdirectory).
///
/// Runs in O(N) total time across the entire index because each entry is scanned once per
/// directory depth level and directly partitioned into contiguous subdirectory ranges.
fn write_tree_range(
    odb: &Odb,
    entries: &[IndexEntry],
    dir_name: &[u8],
    prefix: &[u8],
    cached: Option<&CacheTreeEntry>,
) -> Result<(ObjectId, CacheTreeEntry)> {
    // Fast path: reuse valid cached tree node if entry count matches and the tree object exists in ODB.
    if let Some(node) = cached {
        if node.is_valid() && node.entry_count() as usize == entries.len() {
            if let Some(&id) = node.id() {
                if odb.exists(&id)? {
                    return Ok((id, node.clone()));
                }
            }
        }
    }

    let mut tree = Tree::new();
    let mut subtrees_cache: Vec<CacheTreeEntry> = Vec::new();

    let mut i = 0usize;
    while i < entries.len() {
        let full_path = entries[i].path();
        debug_assert!(full_path.starts_with(prefix));
        let rel = &full_path[prefix.len()..];

        if let Some(slash) = rel.iter().position(|&b| b == b'/') {
            // Subdirectory group: gather all contiguous entries sharing `<prefix><sub_name>/`.
            let sub_name = &rel[..slash];
            let sub_prefix_len = prefix.len() + slash + 1;
            let sub_prefix = &full_path[..sub_prefix_len];

            let start = i;
            i += 1;
            while i < entries.len() && entries[i].path().starts_with(sub_prefix) {
                i += 1;
            }

            let child_cached = cached.and_then(|c| c.child(sub_name));
            let (sub_id, sub_cache) =
                write_tree_range(odb, &entries[start..i], sub_name, sub_prefix, child_cached)?;

            tree.insert(TreeEntry::new(FileMode::Tree, sub_name.to_vec(), sub_id));
            subtrees_cache.push(sub_cache);
        } else {
            // Direct leaf entry in this directory.
            let entry = &entries[i];
            let mode = FileMode::from_tree_octal(entry.mode()).ok_or_else(|| {
                Error::Corrupt(format!(
                    "invalid index mode {:o} for '{}'",
                    entry.mode(),
                    entry.path_lossy()
                ))
            })?;
            if mode == FileMode::Tree {
                return Err(Error::Corrupt(format!(
                    "unexpected tree mode 040000 in index entry '{}'",
                    entry.path_lossy()
                )));
            }
            tree.insert(TreeEntry::new(mode, rel.to_vec(), *entry.id()));
            i += 1;
        }
    }

    let payload = tree.serialize();
    let tree_id = odb.write(ObjectKind::Tree, &payload)?;
    let entry_count = i32::try_from(entries.len()).unwrap_or(i32::MAX);
    let cache_node = CacheTreeEntry::valid(dir_name.to_vec(), entry_count, tree_id, subtrees_cache);
    Ok((tree_id, cache_node))
}

// ---------------------------------------------------------------------------
// read_tree helpers (flattening, 2-way, 3-way, D/F detection)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct FlatTreeEntry {
    path: Vec<u8>,
    mode: FileMode,
    id: ObjectId,
}

fn normalize_prefix(prefix: Option<&str>) -> Result<Vec<u8>> {
    let Some(raw) = prefix else {
        return Ok(Vec::new());
    };
    let trimmed = raw.trim_start_matches('/').trim_end_matches('/');
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    for comp in trimmed.split('/') {
        if comp.is_empty() || comp == "." || comp == ".." {
            return Err(Error::Other(format!("invalid read-tree prefix '{}'", raw)));
        }
    }
    let mut out = trimmed.as_bytes().to_vec();
    out.push(b'/');
    Ok(out)
}

fn read_tree_object(odb: &Odb, id: &ObjectId) -> Result<Tree> {
    let obj = odb
        .read(id)?
        .ok_or_else(|| Error::Other(format!("tree object not found: {}", id)))?;
    if obj.kind() != ObjectKind::Tree {
        return Err(Error::Other(format!(
            "expected tree object for {}, got {:?}",
            id,
            obj.kind()
        )));
    }
    Ok(Tree::parse(obj.data())?)
}

fn flatten_tree(odb: &Odb, tree_id: &ObjectId, prefix: &[u8]) -> Result<Vec<FlatTreeEntry>> {
    let mut out = Vec::new();
    let mut stack: Vec<(ObjectId, Vec<u8>)> = vec![(*tree_id, prefix.to_vec())];

    while let Some((cur_id, cur_prefix)) = stack.pop() {
        let tree = read_tree_object(odb, &cur_id)?;
        // Push subtrees in reverse so iterative pop visits in order; final output is sorted anyway.
        let mut sub_dirs: Vec<(ObjectId, Vec<u8>)> = Vec::new();
        for entry in tree.entries() {
            let mut full_path = Vec::with_capacity(cur_prefix.len() + entry.name().len() + 1);
            full_path.extend_from_slice(&cur_prefix);
            full_path.extend_from_slice(entry.name());
            if entry.mode() == FileMode::Tree {
                full_path.push(b'/');
                sub_dirs.push((*entry.id(), full_path));
            } else {
                out.push(FlatTreeEntry {
                    path: full_path,
                    mode: entry.mode(),
                    id: *entry.id(),
                });
            }
        }
        for sub in sub_dirs.into_iter().rev() {
            stack.push(sub);
        }
    }

    out.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(out)
}

fn flatten_tree_map(odb: &Odb, tree_id: &ObjectId) -> Result<BTreeMap<Vec<u8>, FlatTreeEntry>> {
    let list = flatten_tree(odb, tree_id, b"")?;
    let mut map = BTreeMap::new();
    for item in list {
        map.insert(item.path.clone(), item);
    }
    Ok(map)
}

fn build_cache_tree_from_odb(odb: &Odb, root_tree_id: &ObjectId) -> Result<CacheTree> {
    fn build_node(odb: &Odb, name: Vec<u8>, tree_id: &ObjectId) -> Result<(CacheTreeEntry, i32)> {
        let tree = read_tree_object(odb, tree_id)?;
        let mut total_entries: i32 = 0;
        let mut subtrees = Vec::new();
        for entry in tree.entries() {
            if entry.mode() == FileMode::Tree {
                let (sub_node, sub_count) = build_node(odb, entry.name().to_vec(), entry.id())?;
                total_entries = total_entries.saturating_add(sub_count);
                subtrees.push(sub_node);
            } else {
                total_entries = total_entries.saturating_add(1);
            }
        }
        let node = CacheTreeEntry::valid(name, total_entries, *tree_id, subtrees);
        Ok((node, total_entries))
    }

    let (root, _) = build_node(odb, Vec::new(), root_tree_id)?;
    Ok(CacheTree::from_root(root))
}

fn flat_opt_eq(a: Option<&FlatTreeEntry>, b: Option<&FlatTreeEntry>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => x.mode == y.mode && x.id == y.id,
        _ => false,
    }
}

fn index_matches_flat(cur: Option<&IndexEntry>, flat: Option<&FlatTreeEntry>) -> bool {
    match (cur, flat) {
        (None, None) => true,
        (Some(c), Some(f)) => *c.id() == f.id && c.mode() == f.mode.to_octal(),
        _ => false,
    }
}

fn entry_from_flat(path: &[u8], flat: &FlatTreeEntry, stage: u8) -> IndexEntry {
    IndexEntry::new(
        StatData::default(),
        flat.mode.to_octal(),
        flat.id,
        stage,
        path.to_vec(),
        EntryFlags::new(),
    )
}

fn collect_dir_prefixes(map: &BTreeMap<Vec<u8>, FlatTreeEntry>) -> BTreeSet<Vec<u8>> {
    let mut dirs = BTreeSet::new();
    for path in map.keys() {
        let mut pos = 0;
        while let Some(rel) = path[pos..].iter().position(|&b| b == b'/') {
            let slash_idx = pos + rel;
            dirs.insert(path[..slash_idx].to_vec());
            pos = slash_idx + 1;
        }
    }
    dirs
}

fn has_ancestor_file(
    path: &[u8],
    ours_map: &BTreeMap<Vec<u8>, FlatTreeEntry>,
    theirs_map: &BTreeMap<Vec<u8>, FlatTreeEntry>,
) -> bool {
    let mut pos = 0;
    while let Some(rel) = path[pos..].iter().position(|&b| b == b'/') {
        let ancestor = &path[..pos + rel];
        if ours_map.contains_key(ancestor) || theirs_map.contains_key(ancestor) {
            return true;
        }
        pos += rel + 1;
    }
    false
}

fn check_df_collisions(entries: &[IndexEntry]) -> Result<()> {
    let mut paths: Vec<&[u8]> = entries.iter().map(|e| e.path()).collect();
    paths.sort_unstable();
    for pair in paths.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if b.len() > a.len() && b.starts_with(a) && b[a.len()] == b'/' {
            return Err(Error::ProtectedPath(
                String::from_utf8_lossy(a).into_owned(),
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Stat comparison, racy check, and worktree content hashing helpers
// ---------------------------------------------------------------------------

/// Worktree-side change classification for a single stage-0 index entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorktreeEntryChange {
    Clean,
    Modified,
    Deleted,
    TypeChanged,
    IntentToAddPresent,
}

/// Joins a repository-relative byte path onto `work_tree`.
pub(crate) fn join_repo_path(work_tree: &Path, rel_path: &[u8]) -> PathBuf {
    #[cfg(unix)]
    {
        work_tree.join(std::ffi::OsStr::from_bytes(rel_path))
    }
    #[cfg(not(unix))]
    {
        work_tree.join(String::from_utf8_lossy(rel_path).as_ref())
    }
}

/// Returns true when an I/O error indicates the target path does not exist on disk
/// (including `ENOTDIR` when a parent component was replaced by a regular file).
pub(crate) fn is_missing_io_error(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
    ) || err.raw_os_error() == Some(20) // ENOTDIR fallback
}

/// Returns true when a cached stat record is smudged:
/// - All stat fields are zeroed (e.g., created from a tree without worktree metadata), OR
/// - `size == 0` for a non-gitlink entry whose OID is not the empty blob (`e69de29b...`),
///   matching Git's racily-clean `sd_size == 0` smudging marker.
pub(crate) fn is_smudged_stat(stat: &StatData, mode: u32, id: &ObjectId) -> bool {
    stat.is_zero() || (mode != 0o160000 && stat.size() == 0 && *id != EMPTY_BLOB_OID)
}

/// Returns true when `entry` must be written with `size = 0` (racily-clean smudging, matching
/// Git's `ce_smudge_racily_clean_entry` in `do_write_index`):
/// - Only applies when rewriting an index with a tracked previous on-disk mtime
///   (`index_mtime_secs.is_some()`), leaving pure in-memory `parse_bytes` -> `serialize`
///   byte-exact round-trips untouched.
/// - Skips entries already verified/synced in this session (`entry.is_up_to_date()`), gitlinks,
///   empty blobs, and entries whose cached `size` is already `0`.
/// - Smudges unverified entries whose cached `mtime` is racy relative to the previous index mtime
///   so advancing `.git/index`'s mtime never hides a same-tick same-size modification.
fn should_smudge_on_write(
    entry: &IndexEntry,
    index_mtime_secs: Option<i64>,
    index_mtime_nsecs: Option<u32>,
) -> bool {
    if entry.is_up_to_date() || entry.mode() == 0o160000 || *entry.id() == EMPTY_BLOB_OID {
        return false;
    }
    let st = entry.stat();
    if st.is_zero() || st.size() == 0 {
        return false;
    }
    let Some(idx_secs) = index_mtime_secs else {
        return false;
    };
    if st.mtime_secs() > idx_secs {
        return true;
    }
    if st.mtime_secs() == idx_secs {
        if let Some(idx_nsecs) = index_mtime_nsecs {
            if idx_nsecs != 0 && st.mtime_nsecs() != 0 {
                return st.mtime_nsecs() >= idx_nsecs;
            }
        }
        return true;
    }
    false
}

/// Compares cached index `StatData` against freshly `lstat`'d `StatData` following Git's
/// `match_stat_data` rules (with `trust_ctime = true` and `check_stat = true`).
///
/// Key details:
/// - Smudged entries (all-zero stat or `size == 0` non-gitlink non-empty-blob) never match.
/// - Subsecond nanoseconds are compared when both cached and disk timestamps carry non-zero
///   nanoseconds (matching Git's `USE_NSEC` behavior where coarse/zero nsecs fall back to
///   second granularity).
/// - `size`, `mtime`, `ctime`, `ino`, `dev`, `uid`, `gid` are checked.
pub(crate) fn stat_matches_for_entry(
    cached: &StatData,
    disk: &StatData,
    mode: u32,
    id: &ObjectId,
) -> bool {
    if is_smudged_stat(cached, mode, id) {
        return false;
    }
    if cached.size() != disk.size() {
        return false;
    }
    if cached.mtime_secs() != disk.mtime_secs() {
        return false;
    }
    if cached.mtime_nsecs() != 0
        && disk.mtime_nsecs() != 0
        && cached.mtime_nsecs() != disk.mtime_nsecs()
    {
        return false;
    }
    if cached.ctime_secs() != disk.ctime_secs() {
        return false;
    }
    if cached.ctime_nsecs() != 0
        && disk.ctime_nsecs() != 0
        && cached.ctime_nsecs() != disk.ctime_nsecs()
    {
        return false;
    }
    if cached.ino() != disk.ino()
        || cached.dev() != disk.dev()
        || cached.uid() != disk.uid()
        || cached.gid() != disk.gid()
    {
        return false;
    }
    true
}

/// Returns true when `cached` is smudged or racy relative to the index file's mtime.
pub(crate) fn is_stat_racy(
    cached: &StatData,
    mode: u32,
    id: &ObjectId,
    index_mtime_secs: Option<i64>,
    index_mtime_nsecs: Option<u32>,
) -> bool {
    if is_smudged_stat(cached, mode, id) {
        return true;
    }
    let Some(idx_secs) = index_mtime_secs else {
        return false;
    };
    if cached.mtime_secs() > idx_secs {
        return true;
    }
    if cached.mtime_secs() == idx_secs {
        if let Some(idx_nsecs) = index_mtime_nsecs {
            if idx_nsecs != 0 && cached.mtime_nsecs() != 0 {
                return cached.mtime_nsecs() >= idx_nsecs;
            }
        }
        return true;
    }
    false
}

/// Computes the Git blob OID of a worktree entry (regular file or symlink target) directly
/// using `hash_object(ObjectKind::Blob, &bytes)` and compares it to `expected_id`.
///
/// Never touches the object database (0 loose objects opened).
pub(crate) fn worktree_content_matches_oid(
    fs_path: &Path,
    entry_mode: u32,
    expected_id: &ObjectId,
) -> std::io::Result<bool> {
    let bytes = if entry_mode == 0o120000 {
        let target = fs::read_link(fs_path)?;
        #[cfg(unix)]
        {
            target.as_os_str().as_bytes().to_vec()
        }
        #[cfg(not(unix))]
        {
            target.to_string_lossy().as_bytes().to_vec()
        }
    } else {
        fs::read(fs_path)?
    };
    let actual_id = hash_object(ObjectKind::Blob, &bytes);
    Ok(actual_id == *expected_id)
}

/// Attempts to resolve a nested submodule/gitlink's `HEAD` OID from `<dir>/.git`.
/// Returns `None` for uninitialized gitlink directories (no `.git` file/dir) or unborn HEAD.
pub(crate) fn read_gitlink_head(dir: &Path) -> Option<ObjectId> {
    let dot_git = dir.join(".git");
    let meta = fs::symlink_metadata(&dot_git).ok()?;
    let git_dir = if meta.is_file() {
        rgit_refs_config::repo::parse_gitfile(&dot_git).ok()?
    } else if meta.is_dir() {
        dot_git
    } else {
        return None;
    };
    let paths = rgit_refs_config::RepoPaths::from_git_dir(git_dir, Some(dir.to_path_buf())).ok()?;
    let refs = rgit_refs_config::RefStore::open(&paths).ok()?;
    refs.resolve("HEAD").ok().flatten()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entry::{EntryFlags, StatData};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit-index-test-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    fn make_entry(path: &str, stage: u8, oid_byte: u8) -> IndexEntry {
        IndexEntry::new(
            StatData::new(1_700_000_000, 123_456_789, 1_700_000_000, 100, 1, 42, 501, 20, 17),
            0o100644,
            ObjectId::from_bytes([oid_byte; 20]),
            stage,
            path.as_bytes().to_vec(),
            EntryFlags::new(),
        )
    }

    fn make_odb(dir: &Path) -> Odb {
        let obj_dir = dir.join("objects");
        fs::create_dir_all(&obj_dir).unwrap();
        Odb::open(&obj_dir).expect("open odb")
    }

    #[test]
    fn insert_keeps_canonical_order() {
        let mut idx = Index::new();
        idx.insert(make_entry("b", 0, 1));
        idx.insert(make_entry("a", 1, 2));
        idx.insert(make_entry("a", 0, 3));
        let order: Vec<(String, u8)> = idx
            .entries()
            .iter()
            .map(|e| (e.path_lossy(), e.stage()))
            .collect();
        assert_eq!(
            order,
            vec![
                ("a".to_string(), 0),
                ("a".to_string(), 1),
                ("b".to_string(), 0)
            ]
        );
        assert!(idx.has_conflicts());
        assert_eq!(idx.unmerged_paths(), vec![b"a".to_vec()]);
        assert_eq!(idx.get(b"a", 1).unwrap().id(), &ObjectId::from_bytes([2; 20]));
        assert!(idx.get(b"missing", 0).is_none());
    }

    #[test]
    fn replace_and_remove() {
        let mut idx = Index::new();
        idx.insert(make_entry("a", 0, 1));
        idx.insert(make_entry("a", 0, 2));
        assert_eq!(idx.entries().len(), 1);
        assert_eq!(idx.get(b"a", 0).unwrap().id(), &ObjectId::from_bytes([2; 20]));
        assert_eq!(idx.remove(b"a", None), 1);
        assert!(idx.entries().is_empty());
        assert!(!idx.has_conflicts());
    }

    #[test]
    fn index_view_round_trip() {
        let mut idx = Index::new();
        idx.insert(make_entry("a", 0, 5));
        idx.insert(make_entry("b/c", 2, 6));
        let view: &dyn IndexView = &idx;
        assert_eq!(view.len(), 2);
        assert!(!view.is_empty());
        assert!(view.has_conflicts());
        let e = view.find(b"a", 0).expect("entry");
        assert_eq!(e.path, b"a");
        assert_eq!(e.stage, 0);
        assert_eq!(e.mode, 0o100644);
        assert_eq!(e.size, 17);
        assert_eq!(view.iter().count(), 2);
    }

    #[test]
    fn binary_round_trip_v2_v3_v4_long_paths_stages_and_extensions() {
        let tmp = temp_dir("roundtrip_versions");
        let opts = IndexWriteOptions {
            force: false,
            drop_cache_tree: false,
            preserve_unknown_extensions: true,
        };

        // 1. Plain v2 index (multiple modes, stages 0..3, assume-unchanged, >= 4095 byte path).
        let long_path = format!("dir/{}.txt", "x".repeat(4200));
        let mut v2 = Index::new();
        let mut e_exec = make_entry("bin/run.sh", 0, 10);
        e_exec.set_mode(0o100755);
        e_exec.flags_mut().set_assume_unchanged(true);
        v2.insert(e_exec);
        let mut e_sym = make_entry("link", 0, 11);
        e_sym.set_mode(0o120000);
        v2.insert(e_sym);
        let mut e_gitlink = make_entry("submod", 0, 12);
        e_gitlink.set_mode(0o160000);
        v2.insert(e_gitlink);
        v2.insert(make_entry("conflict.txt", 1, 13));
        v2.insert(make_entry("conflict.txt", 2, 14));
        v2.insert(make_entry("conflict.txt", 3, 15));
        v2.insert(make_entry(&long_path, 0, 16));

        // Add CacheTree + REUC + UNTR + unknown extension + EOIE (which should be dropped on rewrite).
        let ct = CacheTree::from_root(CacheTreeEntry::valid(
            b"",
            3,
            ObjectId::from_bytes([0xaa; 20]),
            vec![CacheTreeEntry::valid(
                b"bin",
                1,
                ObjectId::from_bytes([0xbb; 20]),
                vec![],
            )],
        ));
        v2.set_cache_tree(Some(ct.clone()));
        v2.set_extension(*b"REUC", b"reuc-payload".to_vec());
        v2.set_extension(*b"UNTR", b"untr-payload".to_vec());
        v2.set_extension(*b"XFOO", b"custom-ext".to_vec());
        v2.set_extension(*b"EOIE", b"stale-offset".to_vec());

        let v2_path = tmp.join("index.v2");
        v2.write(&v2_path, &opts).expect("write v2");
        let v2_read = Index::read(&v2_path).expect("read v2");
        assert_eq!(v2_read.version(), 2);
        assert_eq!(v2_read.entries(), v2.entries());
        assert_eq!(v2_read.cache_tree(), Some(&ct));
        assert!(v2_read.mtime_secs().is_some());
        // REUC, UNTR, XFOO preserved verbatim; EOIE dropped.
        assert_eq!(v2_read.extensions().len(), 3);
        assert_eq!(v2_read.extensions()[0], (b"REUC".to_vec(), b"reuc-payload".to_vec()));
        assert_eq!(v2_read.extensions()[1], (b"UNTR".to_vec(), b"untr-payload".to_vec()));
        assert_eq!(v2_read.extensions()[2], (b"XFOO".to_vec(), b"custom-ext".to_vec()));

        // Verify drop_cache_tree removes TREE while preserving other extensions.
        let drop_opts = IndexWriteOptions {
            force: false,
            drop_cache_tree: true,
            preserve_unknown_extensions: true,
        };
        let v2_drop_path = tmp.join("index.v2.drop");
        v2_read.write(&v2_drop_path, &drop_opts).expect("write drop ct");
        let v2_dropped = Index::read(&v2_drop_path).expect("read drop ct");
        assert!(v2_dropped.cache_tree().is_none());
        assert_eq!(v2_dropped.extensions().len(), 3);

        // 2. Auto-upgraded v3 index (extended flags: skip-worktree, intent-to-add, unknown ext bit).
        let mut v3 = Index::new();
        let mut e_sw = make_entry("sparse/a.txt", 0, 21);
        e_sw.flags_mut().set_skip_worktree(true);
        v3.insert(e_sw);
        let mut e_ita = make_entry("sparse/b.txt", 0, 22);
        e_ita.flags_mut().set_intent_to_add(true);
        v3.insert(e_ita);
        let e_unk = IndexEntry::new(
            StatData::default(),
            0o100644,
            ObjectId::from_bytes([23; 20]),
            0,
            b"sparse/c.txt".to_vec(),
            EntryFlags::from_raw(0xC000, Some(0x4003)),
        );
        v3.insert(e_unk);
        v3.insert(make_entry(&long_path, 0, 24));

        let v3_path = tmp.join("index.v3");
        v3.write(&v3_path, &opts).expect("write v3");
        let v3_read = Index::read(&v3_path).expect("read v3");
        assert_eq!(v3_read.version(), 3);
        assert_eq!(v3_read.entries(), v3.entries());
        assert!(v3_read.get(b"sparse/a.txt", 0).unwrap().flags().skip_worktree());
        assert!(v3_read.get(b"sparse/b.txt", 0).unwrap().flags().intent_to_add());
        assert_eq!(
            v3_read
                .get(b"sparse/c.txt", 0)
                .unwrap()
                .flags()
                .extra_extended_bits(),
            0x0003
        );

        // 3. v4 prefix-compressed index (including paths with long shared prefixes, complete
        //    replacement, and multi-byte varint strip lengths > 127).
        let mut v4 = v3.clone();
        v4.set_version(4).unwrap();
        let deep_a = format!("{}/alpha.rs", "segment/".repeat(30));
        let deep_b = format!("{}/beta.rs", "segment/".repeat(30));
        let short_z = "z.rs".to_string(); // strips > 240 bytes -> multi-byte varint!
        v4.insert(make_entry(&deep_a, 0, 31));
        v4.insert(make_entry(&deep_b, 0, 32));
        v4.insert(make_entry(&short_z, 0, 33));

        let v4_path = tmp.join("index.v4");
        v4.write(&v4_path, &opts).expect("write v4");
        let v4_bytes = fs::read(&v4_path).unwrap();
        let v3_bytes_for_v4 = {
            let mut tmp_v3 = v4.clone();
            tmp_v3.set_version(3).unwrap();
            tmp_v3.serialize(&opts).unwrap()
        };
        // v4 must actually compress shared prefixes compared to v3!
        assert!(v4_bytes.len() < v3_bytes_for_v4.len());
        let v4_read = Index::read(&v4_path).expect("read v4");
        assert_eq!(v4_read.version(), 4);
        assert_eq!(v4_read.entries(), v4.entries());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn parse_rejects_corrupt_truncated_and_bad_checksum() {
        let mut idx = Index::new();
        idx.insert(make_entry("hello.txt", 0, 7));
        let valid = idx.serialize(&IndexWriteOptions::default()).unwrap();
        assert!(Index::parse_bytes(&valid).is_ok());

        // Too short.
        assert!(Index::parse_bytes(b"DIRC").is_err());

        // Bad magic.
        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert!(Index::parse_bytes(&bad_magic).is_err());

        // Corrupted checksum byte.
        let mut bad_sha = valid.clone();
        let last = bad_sha.len() - 1;
        bad_sha[last] ^= 0xff;
        assert!(Index::parse_bytes(&bad_sha).is_err());

        // Truncated payload with recomputed SHA-1 -> fails structural validation.
        let mut trunc = valid[..valid.len() - 25].to_vec();
        let sha = rgit_hash_zlib::sha1(&trunc);
        trunc.extend_from_slice(&sha);
        assert!(Index::parse_bytes(&trunc).is_err());

        // Unsupported version 5 with valid SHA-1.
        let mut v5 = valid[..valid.len() - 20].to_vec();
        v5[4..8].copy_from_slice(&5u32.to_be_bytes());
        let sha5 = rgit_hash_zlib::sha1(&v5);
        v5.extend_from_slice(&sha5);
        assert!(Index::parse_bytes(&v5).is_err());
    }

    #[test]
    fn atomic_lockfile_write_refuses_stale_lock_and_preserves_original() {
        let tmp = temp_dir("lockfile");
        let index_path = tmp.join("index");
        let opts = IndexWriteOptions::default();

        let mut original = Index::new();
        original.insert(make_entry("orig.txt", 0, 1));
        original.write(&index_path, &opts).expect("initial write");

        // Plant a stale .lock file.
        let lock_path = LockFile::lock_path_for(&index_path);
        fs::write(&lock_path, b"stale lock").unwrap();

        let mut updated = Index::new();
        updated.insert(make_entry("new.txt", 0, 2));
        let err = updated.write(&index_path, &opts).expect_err("must refuse stale lock");
        assert!(err.to_string().contains("unable to lock"));

        // Original index and stale lock must both remain intact.
        assert_eq!(fs::read(&lock_path).unwrap(), b"stale lock");
        let reloaded = Index::read(&index_path).expect("original intact");
        assert_eq!(reloaded.entries(), original.entries());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn racy_entry_detection_handles_timestamps_and_smudged_entries() {
        let mut idx = Index::new();
        idx.set_mtime(1_700_000_100, 500_000_000);

        // Older than index mtime -> not racy.
        let old = IndexEntry::new(
            StatData::new(1_700_000_099, 999_999_999, 1_700_000_099, 0, 1, 2, 3, 4, 10),
            0o100644,
            ObjectId::from_bytes([1; 20]),
            0,
            b"old.txt".to_vec(),
            EntryFlags::new(),
        );
        assert!(!idx.is_racy(&old, 1_700_000_100));
        assert!(!idx.is_entry_racy(&old));

        // Same second, earlier nanosecond -> not racy when both have nsecs.
        let same_sec_earlier_ns = IndexEntry::new(
            StatData::new(1_700_000_100, 100_000_000, 1_700_000_100, 0, 1, 2, 3, 4, 10),
            0o100644,
            ObjectId::from_bytes([2; 20]),
            0,
            b"earlier_ns.txt".to_vec(),
            EntryFlags::new(),
        );
        assert!(!idx.is_racy(&same_sec_earlier_ns, 1_700_000_100));

        // Same second, same or later nanosecond -> racy.
        let same_ns = IndexEntry::new(
            StatData::new(1_700_000_100, 500_000_000, 1_700_000_100, 0, 1, 2, 3, 4, 10),
            0o100644,
            ObjectId::from_bytes([3; 20]),
            0,
            b"same_ns.txt".to_vec(),
            EntryFlags::new(),
        );
        assert!(idx.is_racy(&same_ns, 1_700_000_100));

        // Same second with zero nsecs (coarse FS) -> conservatively racy.
        let coarse_same_sec = IndexEntry::new(
            StatData::new(1_700_000_100, 0, 1_700_000_100, 0, 1, 2, 3, 4, 10),
            0o100644,
            ObjectId::from_bytes([4; 20]),
            0,
            b"coarse.txt".to_vec(),
            EntryFlags::new(),
        );
        assert!(idx.is_racy(&coarse_same_sec, 1_700_000_100));

        // Newer than index mtime -> racy.
        let future = IndexEntry::new(
            StatData::new(1_700_000_105, 0, 1_700_000_105, 0, 1, 2, 3, 4, 10),
            0o100644,
            ObjectId::from_bytes([5; 20]),
            0,
            b"future.txt".to_vec(),
            EntryFlags::new(),
        );
        assert!(idx.is_racy(&future, 1_700_000_100));

        // Smudged (zeroed) stat -> always racy regardless of index mtime.
        let smudged = IndexEntry::new(
            StatData::default(),
            0o100644,
            ObjectId::from_bytes([6; 20]),
            0,
            b"smudged.txt".to_vec(),
            EntryFlags::new(),
        );
        assert!(idx.is_racy(&smudged, 1_700_000_100));
        assert!(idx.is_entry_racy(&smudged));
    }

    #[test]
    fn write_tree_nested_sort_order_modes_cache_tree_and_rejections() {
        let tmp = temp_dir("write_tree");
        let odb = make_odb(&tmp);

        let b1 = odb.write(ObjectKind::Blob, b"alpha\n").unwrap();
        let b2 = odb.write(ObjectKind::Blob, b"beta\n").unwrap();
        let b3 = odb.write(ObjectKind::Blob, b"gamma\n").unwrap();
        let gitlink_oid = ObjectId::from_hex("0123456789abcdef0123456789abcdef01234567").unwrap();

        // Tricky Git sort order: file "a-b", file "a.b", directory "a/", file "a0", symlink "s", gitlink "sub".
        let mut idx = Index::new();
        idx.insert(IndexEntry::new(StatData::default(), 0o100644, b1, 0, b"a-b".to_vec(), EntryFlags::new()));
        idx.insert(IndexEntry::new(StatData::default(), 0o100644, b2, 0, b"a.b".to_vec(), EntryFlags::new()));
        idx.insert(IndexEntry::new(StatData::default(), 0o100755, b3, 0, b"a/deep/run.sh".to_vec(), EntryFlags::new()));
        idx.insert(IndexEntry::new(StatData::default(), 0o100644, b1, 0, b"a0".to_vec(), EntryFlags::new()));
        idx.insert(IndexEntry::new(StatData::default(), 0o120000, b2, 0, b"s".to_vec(), EntryFlags::new()));
        idx.insert(IndexEntry::new(StatData::default(), 0o160000, gitlink_oid, 0, b"sub".to_vec(), EntryFlags::new()));

        let root_id = idx.write_tree_and_cache(&odb).expect("write_tree_and_cache");
        let root_obj = odb.read(&root_id).unwrap().expect("root tree in odb");
        assert_eq!(root_obj.kind(), ObjectKind::Tree);
        let root_tree = Tree::parse(root_obj.data()).unwrap();
        let names: Vec<String> = root_tree.entries().iter().map(|e| e.name_lossy()).collect();
        assert_eq!(names, vec!["a-b", "a.b", "a", "a0", "s", "sub"]);
        assert_eq!(root_tree.get(b"s").unwrap().mode(), FileMode::Symlink);
        assert_eq!(root_tree.get(b"sub").unwrap().mode(), FileMode::Gitlink);
        assert_eq!(root_tree.get(b"sub").unwrap().id(), &gitlink_oid);

        // CacheTree populated accurately.
        let ct = idx.cache_tree().expect("cache tree populated");
        assert_eq!(ct.valid_id(b""), Some(&root_id));
        assert_eq!(ct.root().unwrap().entry_count(), 6);
        assert_eq!(ct.valid_id(b"a"), Some(root_tree.get(b"a").unwrap().id()));
        assert!(ct.valid_id(b"a/deep").is_some());

        // Calling write_tree again reuses valid CacheTree and returns identical root OID.
        assert_eq!(idx.write_tree(&odb).unwrap(), root_id);

        // Mutating an entry inside `a/deep/run.sh` invalidates root, `a`, `a/deep`.
        idx.insert(IndexEntry::new(StatData::default(), 0o100644, b1, 0, b"a/deep/run.sh".to_vec(), EntryFlags::new()));
        assert_eq!(idx.cache_tree().unwrap().valid_id(b""), None);
        assert_eq!(idx.cache_tree().unwrap().valid_id(b"a"), None);
        assert_eq!(idx.cache_tree().unwrap().valid_id(b"a/deep"), None);

        // Rejects conflict stage != 0.
        let mut conflict_idx = idx.clone();
        conflict_idx.insert(IndexEntry::new(StatData::default(), 0o100644, b1, 2, b"x".to_vec(), EntryFlags::new()));
        assert!(conflict_idx.write_tree(&odb).is_err());

        // Rejects intent-to-add entry.
        let mut ita_idx = idx.clone();
        let mut f = EntryFlags::new();
        f.set_intent_to_add(true);
        ita_idx.insert(IndexEntry::new(StatData::default(), 0o100644, b1, 0, b"ita.txt".to_vec(), f));
        assert!(ita_idx.write_tree(&odb).is_err());

        // Empty index produces canonical empty tree OID `4b825dc642cb6eb9a060e54bf8d69288fbee4904`.
        let empty_tree_id = Index::new().write_tree(&odb).unwrap();
        assert_eq!(
            empty_tree_id.to_hex(),
            "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    fn build_tree(odb: &Odb, entries: &[(&str, u32, ObjectId)]) -> ObjectId {
        let mut idx = Index::new();
        for &(path, mode, id) in entries {
            idx.insert(IndexEntry::new(
                StatData::default(),
                mode,
                id,
                0,
                path.as_bytes().to_vec(),
                EntryFlags::new(),
            ));
        }
        idx.write_tree(odb).expect("build tree")
    }

    #[test]
    fn read_tree_one_way_prefix_two_way_and_three_way_conflicts() {
        let tmp = temp_dir("read_tree");
        let odb = make_odb(&tmp);

        let b_v1 = odb.write(ObjectKind::Blob, b"v1\n").unwrap();
        let b_v2 = odb.write(ObjectKind::Blob, b"v2\n").unwrap();
        let b_v3 = odb.write(ObjectKind::Blob, b"v3\n").unwrap();
        let b_local = odb.write(ObjectKind::Blob, b"local\n").unwrap();

        let t_base = build_tree(
            &odb,
            &[
                ("common.txt", 0o100644, b_v1),
                ("ours_only.txt", 0o100644, b_v1),
                ("theirs_only.txt", 0o100644, b_v1),
                ("both_diff.txt", 0o100644, b_v1),
                ("df_path", 0o100644, b_v1),
            ],
        );
        let t_ours = build_tree(
            &odb,
            &[
                ("common.txt", 0o100644, b_v1),
                ("ours_only.txt", 0o100644, b_v2),
                ("theirs_only.txt", 0o100644, b_v1),
                ("both_diff.txt", 0o100644, b_v2),
                ("df_path", 0o100644, b_v2), // remains file in ours
            ],
        );
        let t_theirs = build_tree(
            &odb,
            &[
                ("common.txt", 0o100644, b_v1),
                ("ours_only.txt", 0o100644, b_v1),
                ("theirs_only.txt", 0o100644, b_v3),
                ("both_diff.txt", 0o100644, b_v3),
                ("df_path/nested.txt", 0o100644, b_v3), // directory in theirs!
            ],
        );

        // 1. 1-way read + `--prefix`.
        let mut idx = Index::new();
        idx.read_tree(
            &odb,
            &ReadTreeOptions {
                trees: vec![t_base],
                ..Default::default()
            },
        )
        .expect("1-way read");
        assert_eq!(idx.entries().len(), 5);
        assert!(idx.cache_tree().is_some());

        let sub_tree = build_tree(&odb, &[("file.txt", 0o100644, b_v2)]);
        idx.read_tree(
            &odb,
            &ReadTreeOptions {
                prefix: Some("vendor/pkg".into()),
                trees: vec![sub_tree],
                ..Default::default()
            },
        )
        .expect("prefix read");
        assert_eq!(idx.get(b"vendor/pkg/file.txt", 0).unwrap().id(), &b_v2);

        // Empty read clears index.
        idx.read_tree(&odb, &ReadTreeOptions::default()).expect("empty");
        assert!(idx.entries().is_empty());

        // 2. 2-way merge (`-m <old> <new>`): preserves untouched local edit and stat cache.
        let t_old = build_tree(
            &odb,
            &[
                ("unchanged.txt", 0o100644, b_v1),
                ("updated.txt", 0o100644, b_v1),
                ("deleted.txt", 0o100644, b_v1),
            ],
        );
        let t_new = build_tree(
            &odb,
            &[
                ("unchanged.txt", 0o100644, b_v1),
                ("updated.txt", 0o100644, b_v2),
                ("added.txt", 0o100644, b_v3),
            ],
        );
        let mut idx2 = Index::new();
        let saved_stat = StatData::new(111, 222, 333, 444, 5, 6, 7, 8, 9);
        idx2.insert(IndexEntry::new(saved_stat, 0o100644, b_local, 0, b"unchanged.txt".to_vec(), EntryFlags::new()));
        idx2.insert(IndexEntry::new(saved_stat, 0o100644, b_v1, 0, b"updated.txt".to_vec(), EntryFlags::new()));
        idx2.insert(IndexEntry::new(saved_stat, 0o100644, b_v1, 0, b"deleted.txt".to_vec(), EntryFlags::new()));
        idx2.insert(IndexEntry::new(saved_stat, 0o100644, b_local, 0, b"staged_extra.txt".to_vec(), EntryFlags::new()));

        idx2.read_tree(
            &odb,
            &ReadTreeOptions {
                merge: true,
                trees: vec![t_old, t_new],
                ..Default::default()
            },
        )
        .expect("2-way merge");

        assert_eq!(idx2.get(b"unchanged.txt", 0).unwrap().id(), &b_local);
        assert_eq!(idx2.get(b"unchanged.txt", 0).unwrap().stat(), &saved_stat);
        assert_eq!(idx2.get(b"updated.txt", 0).unwrap().id(), &b_v2);
        assert_eq!(idx2.get(b"added.txt", 0).unwrap().id(), &b_v3);
        assert!(idx2.get(b"deleted.txt", 0).is_none());
        assert_eq!(idx2.get(b"staged_extra.txt", 0).unwrap().id(), &b_local);

        // 2-way merge refuses overwriting a dirty entry when old != new (unless reset).
        let mut dirty_idx = Index::new();
        dirty_idx.insert(IndexEntry::new(saved_stat, 0o100644, b_local, 0, b"updated.txt".to_vec(), EntryFlags::new()));
        assert!(dirty_idx
            .read_tree(
                &odb,
                &ReadTreeOptions {
                    merge: true,
                    trees: vec![t_old, t_new],
                    ..Default::default()
                },
            )
            .is_err());

        // 3. 3-way merge (`-m <base> <ours> <theirs>`): trivial resolutions + stages 1/2/3 + D/F.
        let mut idx3 = Index::new();
        idx3.read_tree(
            &odb,
            &ReadTreeOptions {
                merge: true,
                trees: vec![t_base, t_ours, t_theirs],
                ..Default::default()
            },
        )
        .expect("3-way merge");

        // Clean resolutions at stage 0.
        assert_eq!(idx3.get(b"common.txt", 0).unwrap().id(), &b_v1);
        assert_eq!(idx3.get(b"ours_only.txt", 0).unwrap().id(), &b_v2);
        assert_eq!(idx3.get(b"theirs_only.txt", 0).unwrap().id(), &b_v3);

        // Content conflict at stages 1, 2, 3.
        assert!(idx3.get(b"both_diff.txt", 0).is_none());
        assert_eq!(idx3.get(b"both_diff.txt", 1).unwrap().id(), &b_v1);
        assert_eq!(idx3.get(b"both_diff.txt", 2).unwrap().id(), &b_v2);
        assert_eq!(idx3.get(b"both_diff.txt", 3).unwrap().id(), &b_v3);

        // D/F conflict: `df_path` has stage 1 (base) & stage 2 (ours), while `df_path/nested.txt` has stage 3 (theirs).
        assert!(idx3.get(b"df_path", 0).is_none());
        assert_eq!(idx3.get(b"df_path", 1).unwrap().id(), &b_v1);
        assert_eq!(idx3.get(b"df_path", 2).unwrap().id(), &b_v2);
        assert!(idx3.get(b"df_path/nested.txt", 0).is_none());
        assert_eq!(idx3.get(b"df_path/nested.txt", 3).unwrap().id(), &b_v3);
        assert!(idx3.has_conflicts());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn apply_updates_adds_modifies_removes_clears_conflicts_and_invalidates_cache_tree() {
        let mut idx = Index::new();
        let id1 = ObjectId::from_bytes([1; 20]);
        let id2 = ObjectId::from_bytes([2; 20]);
        let id3 = ObjectId::from_bytes([3; 20]);

        idx.insert(make_entry("keep.txt", 0, 1));
        idx.insert(make_entry("dir/mod.txt", 0, 1));
        idx.insert(make_entry("rm.txt", 0, 1));
        idx.insert(make_entry("conflict.txt", 1, 1));
        idx.insert(make_entry("conflict.txt", 2, 2));
        idx.insert(make_entry("conflict.txt", 3, 3));

        idx.set_cache_tree(Some(CacheTree::from_root(CacheTreeEntry::valid(
            b"",
            3,
            ObjectId::from_bytes([9; 20]),
            vec![CacheTreeEntry::valid(
                b"dir",
                1,
                ObjectId::from_bytes([8; 20]),
                vec![],
            )],
        ))));

        let updates = vec![
            IndexUpdate {
                path: b"dir/mod.txt".to_vec(),
                mode: Some(0o100755),
                id: Some(id2),
                remove: false,
            },
            IndexUpdate {
                path: b"new.txt".to_vec(),
                mode: Some(0o100644),
                id: Some(id3),
                remove: false,
            },
            IndexUpdate {
                path: b"rm.txt".to_vec(),
                mode: None,
                id: None,
                remove: true,
            },
            IndexUpdate {
                path: b"conflict.txt".to_vec(),
                mode: None,
                id: Some(id2),
                remove: false,
            },
        ];

        idx.apply_updates(&updates).expect("apply_updates");

        assert_eq!(idx.get(b"keep.txt", 0).unwrap().id(), &id1);
        assert_eq!(idx.get(b"dir/mod.txt", 0).unwrap().id(), &id2);
        assert_eq!(idx.get(b"dir/mod.txt", 0).unwrap().mode(), 0o100755);
        assert!(idx.get(b"dir/mod.txt", 0).unwrap().stat().is_zero());
        assert_eq!(idx.get(b"new.txt", 0).unwrap().id(), &id3);
        assert!(idx.get(b"rm.txt", 0).is_none());
        assert!(!idx.has_conflicts());
        assert_eq!(idx.get(b"conflict.txt", 0).unwrap().id(), &id2);
        assert_eq!(idx.cache_tree().unwrap().valid_id(b""), None);
        assert_eq!(idx.cache_tree().unwrap().valid_id(b"dir"), None);
    }

    fn from_hex_bytes(hex: &str) -> Vec<u8> {
        let b = hex.as_bytes();
        assert_eq!(b.len() % 2, 0);
        let mut out = Vec::with_capacity(b.len() / 2);
        for chunk in b.chunks_exact(2) {
            let s = std::str::from_utf8(chunk).unwrap();
            out.push(u8::from_str_radix(s, 16).unwrap());
        }
        out
    }

    #[test]
    fn host_git_2_39_5_v3_and_v4_byte_exact_round_trip() {
        // Real `.git/index` fixtures generated by upstream `/usr/bin/git` containing:
        // regular file, executable file, symlink, 160000 gitlink, skip-worktree, intent-to-add,
        // and a partially invalidated TREE extension (root=-1, a=valid, a/deep=valid).
        const HOST_V3_HEX: &str = "4449524300000003000000076b1390951eeb5efa6b1390951eeb5efa0100000e07af4cb7000081a4000001f500000014000000064a58007052a65fbc2fc3f910f2855f45a4058e740003612d62000000000000006b1390951eed5cc06b1390951eed5cc00100000e07af4cb8000081a4000001f5000000140000000565b2df87f7df3aeedef04be96703e55ac19c2cfb0003612e62000000000000006b1390951eef615b6b1390951eeef25a0100000e07af4cb9000081ed000001f50000001400000006af17f6cc87e4d5e4adec0018cbb73d3e2bd008c8000d612f646565702f72756e2e736800000000006b1390951ef093d76b1390951ef093d70100000e07af4cba000081a4000001f500000014000000064a58007052a65fbc2fc3f910f2855f45a4058e74400240006130000000000000000000000000000000000000000000000000000000000000000081a4000000000000000000000000e69de29bb2d1d6434b8b29ae775ad8c2e48c5391400720006974612e747874006b1390951ef17e8b6b1390951ef130be0100000e07af4cbb0000a000000001f500000014000000061de565933b05f74c75ff9a6520af5f9f8a5a2f1d000173000000000000000000000000000000000000000000000000000000e0000000000000000000000000000123456789abcdef0123456789abcdef01234567000373756200000000000000545245450000003d002d3120310a61003120310ae20e2f5bcc26f5014454a1cb773664470b29016764656570003120300a53d96d4d341f6d19354d014c3da4532c181efc77f4bbeed29fe6b1c403e41b07701bdf21d2fa841a";
        const HOST_V4_HEX: &str = "4449524300000004000000076b1390951eeb5efa6b1390951eeb5efa0100000e07af4cb7000081a4000001f500000014000000064a58007052a65fbc2fc3f910f2855f45a4058e74000300612d62006b1390951eed5cc06b1390951eed5cc00100000e07af4cb8000081a4000001f5000000140000000565b2df87f7df3aeedef04be96703e55ac19c2cfb0003022e62006b1390951eef615b6b1390951eeef25a0100000e07af4cb9000081ed000001f50000001400000006af17f6cc87e4d5e4adec0018cbb73d3e2bd008c8000d022f646565702f72756e2e7368006b1390951ef093d76b1390951ef093d70100000e07af4cba000081a4000001f500000014000000064a58007052a65fbc2fc3f910f2855f45a4058e74400240000c3000000000000000000000000000000000000000000000000000000081a4000000000000000000000000e69de29bb2d1d6434b8b29ae775ad8c2e48c539140072000026974612e747874006b1390951ef17e8b6b1390951ef130be0100000e07af4cbb0000a000000001f500000014000000061de565933b05f74c75ff9a6520af5f9f8a5a2f1d00010773000000000000000000000000000000000000000000000000000000e0000000000000000000000000000123456789abcdef0123456789abcdef01234567000300756200545245450000003d002d3120310a61003120310ae20e2f5bcc26f5014454a1cb773664470b29016764656570003120300a53d96d4d341f6d19354d014c3da4532c181efc7761d15dfe7ee16fe5f7ede45f6537a726e5be88a3";

        let host_v3 = from_hex_bytes(HOST_V3_HEX);
        let host_v4 = from_hex_bytes(HOST_V4_HEX);

        let parsed_v3 = Index::parse_bytes(&host_v3).expect("parse host v3");
        let parsed_v4 = Index::parse_bytes(&host_v4).expect("parse host v4");

        assert_eq!(parsed_v3.version(), 3);
        assert_eq!(parsed_v4.version(), 4);
        assert_eq!(parsed_v3.entries(), parsed_v4.entries());
        assert_eq!(parsed_v3.cache_tree(), parsed_v4.cache_tree());
        assert_eq!(parsed_v3.entries().len(), 7);
        assert!(parsed_v3.get(b"a0", 0).unwrap().flags().skip_worktree());
        assert!(parsed_v3.get(b"ita.txt", 0).unwrap().flags().intent_to_add());
        assert!(parsed_v3.get(b"s", 0).unwrap().is_symlink());
        assert!(parsed_v3.get(b"sub", 0).unwrap().is_gitlink());
        assert_eq!(parsed_v3.cache_tree().unwrap().valid_id(b""), None);
        assert!(parsed_v3.cache_tree().unwrap().valid_id(b"a").is_some());
        assert!(parsed_v3.cache_tree().unwrap().valid_id(b"a/deep").is_some());

        let opts = IndexWriteOptions::default();
        let reserialized_v3 = parsed_v3.serialize(&opts).expect("serialize v3");
        let reserialized_v4 = parsed_v4.serialize(&opts).expect("serialize v4");
        assert_eq!(reserialized_v3, host_v3, "v3 serialization must match host git byte-for-byte");
        assert_eq!(reserialized_v4, host_v4, "v4 serialization must match host git byte-for-byte");
    }

    #[cfg(unix)]
    #[test]
    fn refresh_honours_dry_run_ignore_missing_ignore_unmerged_symlinks_gitlinks_and_flags() {
        use std::os::unix::fs::symlink;
        let dir = temp_dir("refresh-options");

        // Regular file (clean, stat-matched)
        let f_clean = dir.join("clean.txt");
        fs::write(&f_clean, b"clean\n").unwrap();
        let clean_meta = fs::symlink_metadata(&f_clean).unwrap();
        let clean_oid = hash_object(ObjectKind::Blob, b"clean\n");

        // Regular file (smudged stat, matching content -> should update stat cache)
        let f_smudged = dir.join("smudged.txt");
        fs::write(&f_smudged, b"same\n").unwrap();
        let smudged_oid = hash_object(ObjectKind::Blob, b"same\n");

        // Regular file (modified content -> needs_content_check)
        let f_mod = dir.join("mod.txt");
        fs::write(&f_mod, b"modified!\n").unwrap();
        let mod_oid = hash_object(ObjectKind::Blob, b"original\n");

        // Symlink (smudged stat, matching target -> updates stat cache)
        let f_link = dir.join("link");
        symlink("target_a", &f_link).unwrap();
        let link_oid = hash_object(ObjectKind::Blob, b"target_a");

        // Passive gitlink (directory present -> clean)
        fs::create_dir_all(dir.join("submod")).unwrap();

        // Missing file
        let missing_oid = hash_object(ObjectKind::Blob, b"gone");

        // assume-unchanged and skip-worktree files (missing on disk, must be skipped)
        let mut f_assume = EntryFlags::new();
        f_assume.set_assume_unchanged(true);
        let mut f_skip = EntryFlags::new();
        f_skip.set_skip_worktree(true);

        let mut idx = Index::new();
        idx.insert(IndexEntry::new(
            StatData::from_metadata(&clean_meta),
            0o100644,
            clean_oid,
            0,
            b"clean.txt".to_vec(),
            EntryFlags::new(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            smudged_oid,
            0,
            b"smudged.txt".to_vec(),
            EntryFlags::new(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            mod_oid,
            0,
            b"mod.txt".to_vec(),
            EntryFlags::new(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o120000,
            link_oid,
            0,
            b"link".to_vec(),
            EntryFlags::new(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o160000,
            ObjectId::from_bytes([0x77; 20]),
            0,
            b"submod".to_vec(),
            EntryFlags::new(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            missing_oid,
            0,
            b"missing.txt".to_vec(),
            EntryFlags::new(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            missing_oid,
            0,
            b"assume_missing.txt".to_vec(),
            f_assume,
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            missing_oid,
            0,
            b"skip_missing.txt".to_vec(),
            f_skip,
        ));
        // Unmerged entry (stages 2 and 3)
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            clean_oid,
            2,
            b"conflict.txt".to_vec(),
            EntryFlags::new(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            mod_oid,
            3,
            b"conflict.txt".to_vec(),
            EntryFlags::new(),
        ));
        // Set index mtime strictly ahead so clean.txt is non-racy.
        idx.set_mtime(clean_meta.mtime() + 10, 0);

        // 1. dry_run = true: reports updates without mutating cached StatData.
        let rep_dry = idx
            .refresh(
                &dir,
                &RefreshOptions {
                    dry_run: true,
                    ignore_missing: false,
                    ignore_unmerged: false,
                    fix_racy: true,
                },
            )
            .unwrap();
        assert_eq!(
            rep_dry.updated,
            vec![b"link".to_vec(), b"smudged.txt".to_vec()]
        );
        assert_eq!(
            rep_dry.needs_content_check,
            vec![b"conflict.txt".to_vec(), b"mod.txt".to_vec()]
        );
        assert_eq!(rep_dry.missing, vec![b"missing.txt".to_vec()]);
        // Stat caches still zeroed because dry_run == true.
        assert!(idx.get(b"smudged.txt", 0).unwrap().stat().is_zero());
        assert!(idx.get(b"link", 0).unwrap().stat().is_zero());

        // 2. dry_run = false, ignore_missing = true, ignore_unmerged = true:
        let rep_real = idx
            .refresh(
                &dir,
                &RefreshOptions {
                    dry_run: false,
                    ignore_missing: true,
                    ignore_unmerged: true,
                    fix_racy: true,
                },
            )
            .unwrap();
        assert_eq!(
            rep_real.updated,
            vec![b"link".to_vec(), b"smudged.txt".to_vec()]
        );
        assert_eq!(rep_real.needs_content_check, vec![b"mod.txt".to_vec()]);
        assert!(rep_real.missing.is_empty());
        // Stat caches are now populated!
        assert!(!idx.get(b"smudged.txt", 0).unwrap().stat().is_zero());
        assert!(!idx.get(b"link", 0).unwrap().stat().is_zero());

        // 3. Second refresh after stat caches populated -> updated is empty!
        idx.set_mtime(clean_meta.mtime() + 100, 0);
        let rep_second = idx
            .refresh(
                &dir,
                &RefreshOptions {
                    dry_run: false,
                    ignore_missing: true,
                    ignore_unmerged: true,
                    fix_racy: true,
                },
            )
            .unwrap();
        assert!(rep_second.updated.is_empty());
        assert_eq!(rep_second.needs_content_check, vec![b"mod.txt".to_vec()]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_tree_three_way_non_aggressive_vs_aggressive_and_dirty_index_rejection() {
        let tmp = temp_dir("read-tree-3way-conformance");
        let odb = make_odb(&tmp);

        let b_v1 = odb.write(ObjectKind::Blob, b"v1\n").unwrap();
        let b_v2 = odb.write(ObjectKind::Blob, b"v2\n").unwrap();
        let b_v3 = odb.write(ObjectKind::Blob, b"v3\n").unwrap();
        let b_dirty = odb.write(ObjectKind::Blob, b"dirty\n").unwrap();

        let mk_tree = |entries: &[(&str, ObjectId)]| -> ObjectId {
            let mut idx = Index::new();
            for &(p, id) in entries {
                idx.insert(IndexEntry::new(
                    StatData::default(),
                    0o100644,
                    id,
                    0,
                    p.as_bytes().to_vec(),
                    EntryFlags::new(),
                ));
            }
            idx.write_tree(&odb).unwrap()
        };

        // 1. Deletion cases:
        //    - `both_del`: in base only (both sides deleted)
        //    - `ours_del`: in base & theirs unchanged, deleted in ours
        //    - `theirs_del`: in base & ours unchanged, deleted in theirs
        //    - `mod_del`: modified in ours, deleted in theirs (ALWAYS conflict even under --aggressive)
        let t_base = mk_tree(&[
            ("both_del.txt", b_v1),
            ("ours_del.txt", b_v1),
            ("theirs_del.txt", b_v1),
            ("mod_del.txt", b_v1),
            ("keep.txt", b_v1),
        ]);
        let t_ours = mk_tree(&[
            ("theirs_del.txt", b_v1),
            ("mod_del.txt", b_v2),
            ("keep.txt", b_v1),
        ]);
        let t_theirs = mk_tree(&[
            ("ours_del.txt", b_v1),
            ("keep.txt", b_v2),
        ]);

        // Start from an index matching `ours` (clean stage-0).
        let mut idx_non_aggr = Index::new();
        idx_non_aggr
            .read_tree(
                &odb,
                &ReadTreeOptions {
                    trees: vec![t_ours],
                    ..Default::default()
                },
            )
            .unwrap();

        // Non-aggressive (`aggressive == false`): preserves conflict stages for all three deletion cases.
        idx_non_aggr
            .read_tree(
                &odb,
                &ReadTreeOptions {
                    merge: true,
                    aggressive: false,
                    trees: vec![t_base, t_ours, t_theirs],
                    ..Default::default()
                },
            )
            .expect("non-aggressive 3-way merge");

        // `keep.txt` cleanly fast-forwarded to theirs (`b_v2`).
        assert_eq!(idx_non_aggr.get(b"keep.txt", 0).unwrap().id(), &b_v2);
        // `both_del.txt`: stage 1 only.
        assert!(idx_non_aggr.get(b"both_del.txt", 0).is_none());
        assert_eq!(idx_non_aggr.get(b"both_del.txt", 1).unwrap().id(), &b_v1);
        assert!(idx_non_aggr.get(b"both_del.txt", 2).is_none());
        assert!(idx_non_aggr.get(b"both_del.txt", 3).is_none());
        // `ours_del.txt`: stages 1 and 3.
        assert!(idx_non_aggr.get(b"ours_del.txt", 0).is_none());
        assert_eq!(idx_non_aggr.get(b"ours_del.txt", 1).unwrap().id(), &b_v1);
        assert!(idx_non_aggr.get(b"ours_del.txt", 2).is_none());
        assert_eq!(idx_non_aggr.get(b"ours_del.txt", 3).unwrap().id(), &b_v1);
        // `theirs_del.txt`: stages 1 and 2.
        assert!(idx_non_aggr.get(b"theirs_del.txt", 0).is_none());
        assert_eq!(idx_non_aggr.get(b"theirs_del.txt", 1).unwrap().id(), &b_v1);
        assert_eq!(idx_non_aggr.get(b"theirs_del.txt", 2).unwrap().id(), &b_v1);
        assert!(idx_non_aggr.get(b"theirs_del.txt", 3).is_none());
        // `mod_del.txt`: stages 1 and 2.
        assert_eq!(idx_non_aggr.get(b"mod_del.txt", 1).unwrap().id(), &b_v1);
        assert_eq!(idx_non_aggr.get(b"mod_del.txt", 2).unwrap().id(), &b_v2);

        // Aggressive (`aggressive == true`): resolves the three trivial deletion cases cleanly,
        // while keeping genuine modify/delete conflict (`mod_del.txt`) as stages 1+2.
        let mut idx_aggr = Index::new();
        idx_aggr
            .read_tree(
                &odb,
                &ReadTreeOptions {
                    trees: vec![t_ours],
                    ..Default::default()
                },
            )
            .unwrap();
        idx_aggr
            .read_tree(
                &odb,
                &ReadTreeOptions {
                    merge: true,
                    aggressive: true,
                    trees: vec![t_base, t_ours, t_theirs],
                    ..Default::default()
                },
            )
            .expect("aggressive 3-way merge");

        assert_eq!(idx_aggr.get(b"keep.txt", 0).unwrap().id(), &b_v2);
        assert!(idx_aggr.entries().iter().all(|e| e.path() != b"both_del.txt"));
        assert!(idx_aggr.entries().iter().all(|e| e.path() != b"ours_del.txt"));
        assert!(idx_aggr.entries().iter().all(|e| e.path() != b"theirs_del.txt"));
        assert_eq!(idx_aggr.get(b"mod_del.txt", 1).unwrap().id(), &b_v1);
        assert_eq!(idx_aggr.get(b"mod_del.txt", 2).unwrap().id(), &b_v2);

        // 2. Dirty stage-0 index rejection (differs from `ours`):
        let tb = mk_tree(&[("a.txt", b_v1), ("b.txt", b_v1)]);
        let to = mk_tree(&[("a.txt", b_v1), ("b.txt", b_v2)]);
        let tt = mk_tree(&[("a.txt", b_v3), ("b.txt", b_v1)]);

        // Dirty `b.txt` in index (differs from `ours` = b_v2) -> MUST fail without `reset`.
        let mut idx_dirty = Index::new();
        idx_dirty.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            b_v1,
            0,
            b"a.txt".to_vec(),
            EntryFlags::new(),
        ));
        idx_dirty.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            b_dirty,
            0,
            b"b.txt".to_vec(),
            EntryFlags::new(),
        ));
        let err = idx_dirty
            .read_tree(
                &odb,
                &ReadTreeOptions {
                    merge: true,
                    reset: false,
                    trees: vec![tb, to, tt],
                    ..Default::default()
                },
            )
            .expect_err("dirty stage-0 entry differing from ours must be rejected");
        assert!(matches!(err, Error::ProtectedPath(_)));

        // Extra staged file not in `ours` -> also rejected without `reset`.
        let mut idx_extra = Index::new();
        idx_extra.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            b_v1,
            0,
            b"a.txt".to_vec(),
            EntryFlags::new(),
        ));
        idx_extra.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            b_v2,
            0,
            b"b.txt".to_vec(),
            EntryFlags::new(),
        ));
        idx_extra.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            b_dirty,
            0,
            b"extra.txt".to_vec(),
            EntryFlags::new(),
        ));
        assert!(matches!(
            idx_extra.read_tree(
                &odb,
                &ReadTreeOptions {
                    merge: true,
                    reset: false,
                    trees: vec![tb, to, tt],
                    ..Default::default()
                },
            ),
            Err(Error::ProtectedPath(_))
        ));

        // Same dirty index with `reset: true` succeeds and resolves cleanly.
        idx_dirty
            .read_tree(
                &odb,
                &ReadTreeOptions {
                    merge: true,
                    reset: true,
                    trees: vec![tb, to, tt],
                    ..Default::default()
                },
            )
            .expect("reset overrides dirty index rejection");
        assert_eq!(idx_dirty.get(b"a.txt", 0).unwrap().id(), &b_v3);
        assert_eq!(idx_dirty.get(b"b.txt", 0).unwrap().id(), &b_v2);

        // Index entry that ALREADY matches `theirs` when `base == ours` is allowed (fast-forward).
        let mut idx_already_theirs = Index::new();
        idx_already_theirs.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            b_v3, // already matches theirs!
            0,
            b"a.txt".to_vec(),
            EntryFlags::new(),
        ));
        idx_already_theirs.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            b_v2,
            0,
            b"b.txt".to_vec(),
            EntryFlags::new(),
        ));
        idx_already_theirs
            .read_tree(
                &odb,
                &ReadTreeOptions {
                    merge: true,
                    reset: false,
                    trees: vec![tb, to, tt],
                    ..Default::default()
                },
            )
            .expect("index already matching theirs on fast-forward is accepted");
        assert_eq!(idx_already_theirs.get(b"a.txt", 0).unwrap().id(), &b_v3);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn racy_git_refresh_fix_racy_smudged_size_zero_and_rewrite_smudging() {
        let tmp = temp_dir("racy_full");
        let work_tree = tmp.join("wt");
        let idx_path = tmp.join("index");
        fs::create_dir_all(&work_tree).unwrap();

        // 1. Smudged `size == 0` detection:
        //    - non-empty blob with size==0 & old mtime -> racy/smudged
        //    - genuine empty blob with size==0 & old mtime -> NOT racy
        //    - passive 160000 gitlink with size==0 & old mtime -> NOT racy
        let mut idx = Index::new();
        idx.set_mtime(1_700_000_200, 0);
        let old_zero_size_stat =
            StatData::new(1_700_000_100, 123, 1_700_000_100, 123, 1, 2, 501, 20, 0);
        let smudged_non_empty = IndexEntry::new(
            old_zero_size_stat,
            0o100644,
            hash_object(ObjectKind::Blob, b"hello"),
            0,
            b"smudged.txt".to_vec(),
            EntryFlags::new(),
        );
        let real_empty = IndexEntry::new(
            old_zero_size_stat,
            0o100644,
            EMPTY_BLOB_OID,
            0,
            b"empty.txt".to_vec(),
            EntryFlags::new(),
        );
        let gitlink = IndexEntry::new(
            old_zero_size_stat,
            0o160000,
            ObjectId::from_bytes([0xab; 20]),
            0,
            b"sub".to_vec(),
            EntryFlags::new(),
        );
        assert!(idx.is_racy(&smudged_non_empty, 1_700_000_200));
        assert!(idx.is_entry_racy(&smudged_non_empty));
        assert!(!idx.is_racy(&real_empty, 1_700_000_200));
        assert!(!idx.is_entry_racy(&real_empty));
        assert!(!idx.is_racy(&gitlink, 1_700_000_200));
        assert!(!idx.is_entry_racy(&gitlink));

        // 2. `Index::refresh` with `fix_racy: true` on a clean racy entry where
        //    `cached_stat == disk_stat` MUST report the entry in `report.updated` and mark it
        //    up-to-date so rewriting the index preserves its real size instead of smudging it.
        fs::write(work_tree.join("racy.txt"), b"hello").unwrap();
        let meta = fs::symlink_metadata(work_tree.join("racy.txt")).unwrap();
        let disk_stat = StatData::from_metadata(&meta);
        assert_eq!(disk_stat.size(), 5);

        let mut ridx = Index::new();
        ridx.insert(IndexEntry::new(
            disk_stat,
            0o100644,
            hash_object(ObjectKind::Blob, b"hello"),
            0,
            b"racy.txt".to_vec(),
            EntryFlags::new(),
        ));
        // Force index mtime equal to entry mtime (racy!).
        ridx.set_mtime(disk_stat.mtime_secs(), disk_stat.mtime_nsecs());
        assert!(ridx.is_entry_racy(ridx.get(b"racy.txt", 0).unwrap()));

        // `fix_racy: false` skips stat-matching racy entries.
        let rep_no_fix = ridx
            .refresh(
                &work_tree,
                &RefreshOptions {
                    dry_run: false,
                    fix_racy: false,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(rep_no_fix.updated.is_empty());

        // `dry_run: true, fix_racy: true` reports updated without marking up-to-date.
        let rep_dry = ridx
            .refresh(
                &work_tree,
                &RefreshOptions {
                    dry_run: true,
                    fix_racy: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(rep_dry.updated, vec![b"racy.txt".to_vec()]);
        assert!(!ridx.get(b"racy.txt", 0).unwrap().is_up_to_date());

        // `dry_run: false, fix_racy: true` reports updated and marks up-to-date.
        let rep_fix = ridx
            .refresh(
                &work_tree,
                &RefreshOptions {
                    dry_run: false,
                    fix_racy: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(rep_fix.updated, vec![b"racy.txt".to_vec()]);
        assert!(rep_fix.needs_content_check.is_empty());
        assert!(ridx.get(b"racy.txt", 0).unwrap().is_up_to_date());

        // Writing this refreshed index preserves `size == 5` (NOT smudged!).
        ridx.write_and_update_mtime(&idx_path, &IndexWriteOptions::default())
            .unwrap();
        let reloaded_refreshed = Index::read(&idx_path).unwrap();
        assert_eq!(
            reloaded_refreshed.get(b"racy.txt", 0).unwrap().stat().size(),
            5
        );

        // 3. Rewriting an index loaded from disk smudges UNVERIFIED racy entries (`size = 0`)
        //    while preserving freshly verified/staged entries (`up_to_date == true`), and
        //    pure in-memory `parse_bytes` -> `serialize` (`mtime_secs == None`) writes verbatim.
        let mut racy_disk = Index::read(&idx_path).unwrap();
        // Force `racy_disk`'s tracked previous mtime equal to `racy.txt`'s mtime so `racy.txt`
        // is unverified & racy.
        racy_disk.set_mtime(disk_stat.mtime_secs(), disk_stat.mtime_nsecs());
        // Add a freshly staged entry `other.txt` (marked up_to_date).
        let mut other = IndexEntry::new(
            StatData::new(
                disk_stat.mtime_secs() + 2,
                0,
                disk_stat.mtime_secs() + 2,
                0,
                disk_stat.dev(),
                disk_stat.ino().wrapping_add(1),
                disk_stat.uid(),
                disk_stat.gid(),
                7,
            ),
            0o100644,
            hash_object(ObjectKind::Blob, b"1234567"),
            0,
            b"other.txt".to_vec(),
            EntryFlags::new(),
        );
        other.mark_up_to_date();
        racy_disk.insert(other);

        racy_disk
            .write_and_update_mtime(&idx_path, &IndexWriteOptions::default())
            .unwrap();
        // Both in-memory and on-disk `racy.txt` MUST be smudged to `size == 0`, while `other.txt`
        // keeps `size == 7`.
        assert_eq!(racy_disk.get(b"racy.txt", 0).unwrap().stat().size(), 0);
        assert_eq!(racy_disk.get(b"other.txt", 0).unwrap().stat().size(), 7);
        let raw = fs::read(&idx_path).unwrap();
        let parsed_mem = Index::parse_bytes(&raw).unwrap();
        assert_eq!(parsed_mem.get(b"racy.txt", 0).unwrap().stat().size(), 0);
        assert_eq!(parsed_mem.get(b"other.txt", 0).unwrap().stat().size(), 7);
        // Pure in-memory `parse_bytes` -> `serialize` round-trip stays byte-exact.
        assert_eq!(
            parsed_mem.serialize(&IndexWriteOptions::default()).unwrap(),
            raw
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
