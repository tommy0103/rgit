//! Index entries and the stat cache.

use rgit_object::ObjectId;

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

    /// True when every cached field equals `other`.
    pub fn matches(&self, other: &StatData) -> bool {
        self == other
    }
}

/// Per-entry flag bits (`assume-unchanged`, `skip-worktree`, `intent-to-add`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EntryFlags {
    assume_unchanged: bool,
    skip_worktree: bool,
    intent_to_add: bool,
    extended: bool,
}

impl EntryFlags {
    /// No flags set.
    pub fn new() -> Self {
        EntryFlags::default()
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

    /// Sets `skip-worktree`.
    pub fn set_skip_worktree(&mut self, on: bool) {
        self.skip_worktree = on;
    }

    /// `intent-to-add` bit (only meaningful with the extended flag).
    pub fn intent_to_add(&self) -> bool {
        self.intent_to_add
    }

    /// Sets `intent-to-add`.
    pub fn set_intent_to_add(&mut self, on: bool) {
        self.intent_to_add = on;
        self.extended = on || self.extended;
    }

    /// True when the on-disk entry used the extended flag layout.
    pub fn is_extended(&self) -> bool {
        self.extended
    }
}

/// One index entry (a path at a specific conflict stage).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexEntry {
    ctime: StatData,
    mode: u32,
    id: ObjectId,
    stage: u8,
    path: Vec<u8>,
    flags: EntryFlags,
}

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
        }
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
    }
}
