//! Index entries and the stat cache.

use rgit_object::ObjectId;
use std::fs::Metadata;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;

/// Cached `lstat` metadata for one index entry.
///
/// Git compares these fields against a fresh `lstat` to decide whether the worktree file may
/// have changed without reading its content.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StatData {
    mtime_secs: i64,
    mtime_nsecs: u32,
    ctime_secs: i64,
    ctime_nsecs: u32,
    dev: u32,
    ino: u32,
    uid: u32,
    gid: u32,
    size: u32,
}

impl StatData {
    /// Builds a stat record.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mtime_secs: i64,
        mtime_nsecs: u32,
        ctime_secs: i64,
        ctime_nsecs: u32,
        dev: u32,
        ino: u32,
        uid: u32,
        gid: u32,
        size: u32,
    ) -> Self {
        StatData {
            mtime_secs,
            mtime_nsecs,
            ctime_secs,
            ctime_nsecs,
            dev,
            ino,
            uid,
            gid,
            size,
        }
    }

    /// Modification time (seconds).
    pub fn mtime_secs(&self) -> i64 {
        self.mtime_secs
    }

    /// Modification time (nanoseconds).
    pub fn mtime_nsecs(&self) -> u32 {
        self.mtime_nsecs
    }

    /// Inode change time (seconds).
    pub fn ctime_secs(&self) -> i64 {
        self.ctime_secs
    }

    /// Inode change time (nanoseconds).
    pub fn ctime_nsecs(&self) -> u32 {
        self.ctime_nsecs
    }

    /// Device id.
    pub fn dev(&self) -> u32 {
        self.dev
    }

    /// Inode number.
    pub fn ino(&self) -> u32 {
        self.ino
    }

    /// Owner uid.
    pub fn uid(&self) -> u32 {
        self.uid
    }

    /// Owner gid.
    pub fn gid(&self) -> u32 {
        self.gid
    }

    /// File size in bytes (truncated to 32 bits as in the on-disk format).
    pub fn size(&self) -> u32 {
        self.size
    }

    /// Replaces the cached 32-bit file size (used for racily-clean smudging to `0`).
    pub(crate) fn set_size(&mut self, size: u32) {
        self.size = size;
    }

    /// True when every cached field equals `other`.
    pub fn matches(&self, other: &StatData) -> bool {
        self == other
    }

    /// True when this stat record is zeroed / smudged (all time and size fields zero,
    /// or `size == 0 && mtime == 0 && ctime == 0 && ino == 0`).
    ///
    /// Git zeroes the stat fields (or `size` + timestamps) on smudged/racy entries or entries
    /// created from trees without worktree stats so they are always re-validated by content.
    pub fn is_zero(&self) -> bool {
        self.mtime_secs == 0
            && self.mtime_nsecs == 0
            && self.ctime_secs == 0
            && self.ctime_nsecs == 0
            && self.dev == 0
            && self.ino == 0
            && self.uid == 0
            && self.gid == 0
            && self.size == 0
    }

    /// Extracts cached stat metadata from a `std::fs::Metadata` obtained via `symlink_metadata`
    /// (`lstat`).
    ///
    /// On Unix, populates `ctime`, `mtime` (with nanosecond subseconds), `dev`, `ino`, `uid`,
    /// `gid`, and 32-bit truncated `size`. For symlinks and regular files, `size` is `meta.len() as u32`.
    pub fn from_metadata(meta: &Metadata) -> Self {
        #[cfg(unix)]
        {
            StatData {
                mtime_secs: meta.mtime(),
                mtime_nsecs: meta.mtime_nsec() as u32,
                ctime_secs: meta.ctime(),
                ctime_nsecs: meta.ctime_nsec() as u32,
                dev: meta.dev() as u32,
                ino: meta.ino() as u32,
                uid: meta.uid(),
                gid: meta.gid(),
                size: meta.size() as u32,
            }
        }
        #[cfg(not(unix))]
        {
            let (mtime_secs, mtime_nsecs) = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| (d.as_secs() as i64, d.subsec_nanos()))
                .unwrap_or((0, 0));
            StatData {
                mtime_secs,
                mtime_nsecs,
                ctime_secs: mtime_secs,
                ctime_nsecs: mtime_nsecs,
                dev: 0,
                ino: 0,
                uid: 0,
                gid: 0,
                size: meta.len() as u32,
            }
        }
    }
}

/// Maps a raw POSIX `st_mode` (or Git mode) to the canonical Git index mode:
/// - `S_IFLNK` (`0o120000`) -> `0o120000` (symlink)
/// - `S_IFDIR` (`0o040000`) or `0o160000` -> `0o160000` (gitlink)
/// - `S_IFREG` (`0o100000`) -> `0o100755` if user execute bit (`0o100`) is set, else `0o100644`.
///
/// Returns `None` for unsupported file types (FIFOs, sockets, device nodes, etc.).
pub fn canonical_mode_from_posix(raw_mode: u32) -> Option<u32> {
    match raw_mode & 0o170000 {
        0o120000 => Some(0o120000),
        0o160000 | 0o040000 => Some(0o160000),
        0o100000 => {
            if raw_mode & 0o100 != 0 {
                Some(0o100755)
            } else {
                Some(0o100644)
            }
        }
        _ => None,
    }
}

/// Maps a `std::fs::Metadata` (from `lstat`) to the canonical Git index mode
/// (`0o100644`, `0o100755`, `0o120000`, or `0o160000` for directories/gitlinks).
pub fn canonical_mode_from_metadata(meta: &Metadata) -> Option<u32> {
    #[cfg(unix)]
    {
        canonical_mode_from_posix(meta.mode())
    }
    #[cfg(not(unix))]
    {
        let ft = meta.file_type();
        if ft.is_symlink() {
            Some(0o120000)
        } else if ft.is_dir() {
            Some(0o160000)
        } else if ft.is_file() {
            Some(0o100644)
        } else {
            None
        }
    }
}

/// Bitmask for `skip-worktree` in the 16-bit on-disk extended flags field (bit 14).
pub(crate) const EXT_FLAG_SKIP_WORKTREE: u16 = 0x4000;
/// Bitmask for `intent-to-add` in the 16-bit on-disk extended flags field (bit 13).
pub(crate) const EXT_FLAG_INTENT_TO_ADD: u16 = 0x2000;
/// Known bits in the 16-bit on-disk extended flags field.
const EXT_FLAG_KNOWN_MASK: u16 = EXT_FLAG_SKIP_WORKTREE | EXT_FLAG_INTENT_TO_ADD;

/// Per-entry flag bits (`assume-unchanged`, `skip-worktree`, `intent-to-add`, plus any unknown
/// extended flag bits preserved verbatim from disk).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EntryFlags {
    assume_unchanged: bool,
    skip_worktree: bool,
    intent_to_add: bool,
    extended: bool,
    extra_extended_bits: u16,
}

impl EntryFlags {
    /// No flags set.
    pub fn new() -> Self {
        EntryFlags::default()
    }

    /// Reconstructs flags from on-disk `flags` (bit 15 = assume-unchanged, bit 14 = extended)
    /// and optional 16-bit `extended_flags` (present in v3/v4 when bit 14 is set).
    pub(crate) fn from_raw(flags: u16, extended_flags: Option<u16>) -> Self {
        let assume_unchanged = (flags & 0x8000) != 0;
        let has_ext = (flags & 0x4000) != 0;
        let ext = extended_flags.unwrap_or(0);
        let skip_worktree = (ext & EXT_FLAG_SKIP_WORKTREE) != 0;
        let intent_to_add = (ext & EXT_FLAG_INTENT_TO_ADD) != 0;
        let extra_extended_bits = ext & !EXT_FLAG_KNOWN_MASK;
        EntryFlags {
            assume_unchanged,
            skip_worktree,
            intent_to_add,
            extended: has_ext || skip_worktree || intent_to_add || extra_extended_bits != 0,
            extra_extended_bits,
        }
    }

    /// Encodes the 16-bit on-disk extended flags field (preserving any unknown bits).
    pub(crate) fn raw_extended_bits(&self) -> u16 {
        let mut bits = self.extra_extended_bits & !EXT_FLAG_KNOWN_MASK;
        if self.skip_worktree {
            bits |= EXT_FLAG_SKIP_WORKTREE;
        }
        if self.intent_to_add {
            bits |= EXT_FLAG_INTENT_TO_ADD;
        }
        bits
    }

    /// True when this entry requires the v3/v4 extended flags word on disk.
    pub(crate) fn needs_extended_format(&self) -> bool {
        self.skip_worktree || self.intent_to_add || self.extra_extended_bits != 0
    }

    /// `assume-unchanged` bit.
    pub fn assume_unchanged(&self) -> bool {
        self.assume_unchanged
    }

    /// Sets `assume-unchanged`.
    pub fn set_assume_unchanged(&mut self, on: bool) {
        self.assume_unchanged = on;
    }

    /// `skip-worktree` bit.
    pub fn skip_worktree(&self) -> bool {
        self.skip_worktree
    }

    /// Sets `skip-worktree` (and marks the entry as requiring extended flags when enabled).
    pub fn set_skip_worktree(&mut self, on: bool) {
        self.skip_worktree = on;
        if on {
            self.extended = true;
        } else {
            self.extended = self.needs_extended_format();
        }
    }

    /// `intent-to-add` bit (only meaningful with the extended flag).
    pub fn intent_to_add(&self) -> bool {
        self.intent_to_add
    }

    /// Sets `intent-to-add` (and marks the entry as requiring extended flags when enabled).
    pub fn set_intent_to_add(&mut self, on: bool) {
        self.intent_to_add = on;
        if on {
            self.extended = true;
        } else {
            self.extended = self.needs_extended_format();
        }
    }

    /// True when the on-disk entry uses the extended flag layout.
    pub fn is_extended(&self) -> bool {
        self.extended || self.needs_extended_format()
    }

    /// Unknown extended flag bits preserved verbatim across read/write cycles.
    pub fn extra_extended_bits(&self) -> u16 {
        self.extra_extended_bits
    }
}

/// One index entry (a path at a specific conflict stage).
#[derive(Clone, Debug)]
pub struct IndexEntry {
    ctime: StatData,
    mode: u32,
    id: ObjectId,
    stage: u8,
    path: Vec<u8>,
    flags: EntryFlags,
    /// In-memory-only flag mirroring Git's `CE_UPTODATE`: set when this entry's content was
    /// verified against or freshly written to the worktree in this session so rewriting the
    /// index preserves its real cached size instead of smudging it to `0`.
    up_to_date: bool,
}

impl PartialEq for IndexEntry {
    fn eq(&self, other: &Self) -> bool {
        self.ctime == other.ctime
            && self.mode == other.mode
            && self.id == other.id
            && self.stage == other.stage
            && self.path == other.path
            && self.flags == other.flags
    }
}

impl Eq for IndexEntry {}

impl IndexEntry {
    /// Builds an entry.
    pub fn new(
        stat: StatData,
        mode: u32,
        id: ObjectId,
        stage: u8,
        path: impl Into<Vec<u8>>,
        flags: EntryFlags,
    ) -> Self {
        IndexEntry {
            ctime: stat,
            mode,
            id,
            stage: stage.min(3),
            path: path.into(),
            flags,
            up_to_date: false,
        }
    }

    /// True when this entry has been verified or freshly staged against the worktree in this
    /// session (`CE_UPTODATE`).
    pub(crate) fn is_up_to_date(&self) -> bool {
        self.up_to_date
    }

    /// Marks this entry as verified/freshly synced with the worktree (`CE_UPTODATE`).
    pub(crate) fn mark_up_to_date(&mut self) {
        self.up_to_date = true;
    }

    /// Clears the in-memory `CE_UPTODATE` bit (e.g. after persisting the index to disk).
    pub(crate) fn clear_up_to_date(&mut self) {
        self.up_to_date = false;
    }

    /// Smudges the cached `size` field to `0` while preserving all other stat fields.
    pub(crate) fn smudge_size(&mut self) {
        self.ctime.set_size(0);
    }

    /// Cached stat data.
    pub fn stat(&self) -> &StatData {
        &self.ctime
    }

    /// Replaces the cached stat data.
    pub fn set_stat(&mut self, stat: StatData) {
        self.ctime = stat;
    }

    /// Octal file mode (`100644`, `100755`, `120000`, `160000`).
    pub fn mode(&self) -> u32 {
        self.mode
    }

    /// Sets the file mode.
    pub fn set_mode(&mut self, mode: u32) {
        self.mode = mode;
    }

    /// Blob (or gitlink) id.
    pub fn id(&self) -> &ObjectId {
        &self.id
    }

    /// Sets the object id.
    pub fn set_id(&mut self, id: ObjectId) {
        self.id = id;
    }

    /// Conflict stage (0 = merged, 1 = base, 2 = ours, 3 = theirs).
    pub fn stage(&self) -> u8 {
        self.stage
    }

    /// Sets the conflict stage.
    pub fn set_stage(&mut self, stage: u8) {
        self.stage = stage.min(3);
    }

    /// Repository-relative path bytes.
    pub fn path(&self) -> &[u8] {
        &self.path
    }

    /// Path as lossy UTF-8.
    pub fn path_lossy(&self) -> String {
        String::from_utf8_lossy(&self.path).into_owned()
    }

    /// Entry flags.
    pub fn flags(&self) -> &EntryFlags {
        &self.flags
    }

    /// Mutable entry flags.
    pub fn flags_mut(&mut self) -> &mut EntryFlags {
        &mut self.flags
    }

    /// True when the entry is a submodule gitlink.
    pub fn is_gitlink(&self) -> bool {
        self.mode == 0o160000
    }

    /// True when the entry is a symlink.
    pub fn is_symlink(&self) -> bool {
        self.mode == 0o120000
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(path: &str, stage: u8) -> IndexEntry {
        IndexEntry::new(
            StatData::new(1, 2, 3, 4, 5, 6, 7, 8, 9),
            0o100644,
            ObjectId::from_bytes([1u8; 20]),
            stage,
            path.as_bytes().to_vec(),
            EntryFlags::new(),
        )
    }

    #[test]
    fn entry_accessors() {
        let e = entry("a/b.txt", 2);
        assert_eq!(e.path(), b"a/b.txt");
        assert_eq!(e.path_lossy(), "a/b.txt");
        assert_eq!(e.stage(), 2);
        assert_eq!(e.mode(), 0o100644);
        assert!(!e.is_symlink());
        assert!(!e.is_gitlink());
        assert_eq!(e.stat().size(), 9);
        assert_eq!(e.stat().mtime_nsecs(), 2);
    }

    #[test]
    fn stage_is_clamped() {
        let e = entry("x", 9);
        assert_eq!(e.stage(), 3);
    }

    #[test]
    fn flag_mutation() {
        let mut e = entry("x", 0);
        e.flags_mut().set_skip_worktree(true);
        assert!(e.flags().skip_worktree());
        e.flags_mut().set_intent_to_add(true);
        assert!(e.flags().intent_to_add());
        assert!(e.flags().is_extended());
    }

    #[test]
    fn stat_matching() {
        let a = StatData::new(1, 2, 3, 4, 5, 6, 7, 8, 9);
        let b = StatData::new(1, 2, 3, 4, 5, 6, 7, 8, 9);
        let c = StatData::new(1, 2, 3, 4, 5, 6, 7, 8, 10);
        assert!(a.matches(&b));
        assert!(!a.matches(&c));
        assert!(StatData::default().is_zero());
        assert!(!a.is_zero());
    }

    #[test]
    fn canonical_mode_mapping_and_metadata() {
        assert_eq!(canonical_mode_from_posix(0o100644), Some(0o100644));
        assert_eq!(canonical_mode_from_posix(0o100600), Some(0o100644));
        assert_eq!(canonical_mode_from_posix(0o100664), Some(0o100644));
        assert_eq!(canonical_mode_from_posix(0o100755), Some(0o100755));
        assert_eq!(canonical_mode_from_posix(0o100700), Some(0o100755));
        assert_eq!(canonical_mode_from_posix(0o100775), Some(0o100755));
        assert_eq!(canonical_mode_from_posix(0o120777), Some(0o120000));
        assert_eq!(canonical_mode_from_posix(0o040755), Some(0o160000));
        assert_eq!(canonical_mode_from_posix(0o160000), Some(0o160000));
        assert_eq!(canonical_mode_from_posix(0o010644), None); // FIFO

        // Test StatData::from_metadata against a real temp file.
        let p = std::env::temp_dir().join(format!("rgit-entry-stat-test-{}", std::process::id()));
        std::fs::write(&p, b"hello stat").unwrap();
        let meta = std::fs::symlink_metadata(&p).unwrap();
        let stat = StatData::from_metadata(&meta);
        assert_eq!(stat.size(), 10);
        assert!(!stat.is_zero());
        assert_eq!(canonical_mode_from_metadata(&meta), Some(0o100644));
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn extended_flags_preserve_unknown_bits() {
        let f = EntryFlags::from_raw(0xC000, Some(0x6005));
        assert!(f.assume_unchanged());
        assert!(f.skip_worktree());
        assert!(f.intent_to_add());
        assert!(f.is_extended());
        assert_eq!(f.extra_extended_bits(), 0x0005);
        assert_eq!(f.raw_extended_bits(), 0x6005);
    }
}
