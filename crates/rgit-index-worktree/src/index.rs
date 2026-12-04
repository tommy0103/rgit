//! The `.git/index` file: v2 parse/serialize, extensions and in-memory mutation.

use crate::cache_tree::CacheTree;
use crate::entry::IndexEntry;
use crate::error::{Error, Result};
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;
use rgit_revwalk_diff::{IndexEntryView, IndexView};
use std::path::Path;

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
    /// Read into the index under this prefix (`--prefix=<dir>`).
    pub prefix: Option<String>,
    /// Update the worktree to match (`-u`).
    pub update_worktree: bool,
    /// Second tree for 2-way merges, third for 3-way (`read-tree -m <base> <ours> <theirs>`).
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
#[derive(Clone, Debug, Default)]
pub struct Index {
    entries: Vec<IndexEntry>,
    cache_tree: Option<CacheTree>,
    extensions: Vec<(Vec<u8>, Vec<u8>)>,
    version: u32,
}

impl Index {
    /// An empty index.
    pub fn new() -> Self {
        Index {
            entries: Vec::new(),
            cache_tree: None,
            extensions: Vec::new(),
            version: 2,
        }
    }

    /// Parses an index file.
    pub fn read(_path: &Path) -> Result<Self> {
        Err(Error::Unimplemented("Index::read"))
    }

    /// Writes the index atomically (lock + rename).
    pub fn write(&self, _path: &Path, _options: &IndexWriteOptions) -> Result<()> {
        Err(Error::Unimplemented("Index::write"))
    }

    /// On-disk format version.
    pub fn version(&self) -> u32 {
        self.version
    }

    /// All entries in canonical `(path, stage)` order.
    pub fn entries(&self) -> &[IndexEntry] {
        &self.entries
    }

    /// Mutable access to entries (callers must re-sort with [`Index::sort`]).
    pub fn entries_mut(&mut self) -> &mut Vec<IndexEntry> {
        &mut self.entries
    }

    /// Sorts entries into canonical order.
    pub fn sort(&mut self) {
        self.entries.sort_by(|a, b| {
            a.path()
                .cmp(b.path())
                .then_with(|| a.stage().cmp(&b.stage()))
        });
    }

    /// Entry for `path` at `stage`.
    pub fn get(&self, path: &[u8], stage: u8) -> Option<&IndexEntry> {
        self.entries
            .iter()
            .find(|e| e.path() == path && e.stage() == stage)
    }

    /// Mutable entry for `path` at `stage`.
    pub fn get_mut(&mut self, path: &[u8], stage: u8) -> Option<&mut IndexEntry> {
        self.entries
            .iter_mut()
            .find(|e| e.path() == path && e.stage() == stage)
    }

    /// Inserts or replaces an entry, keeping canonical order.
    pub fn insert(&mut self, entry: IndexEntry) {
        match self
            .entries
            .binary_search_by(|e| e.path().cmp(entry.path()).then_with(|| e.stage().cmp(&entry.stage())))
        {
            Ok(i) => self.entries[i] = entry,
            Err(i) => self.entries.insert(i, entry),
        }
    }

    /// Removes every entry for `path` (all stages) or only one stage; returns removals.
    pub fn remove(&mut self, path: &[u8], stage: Option<u8>) -> usize {
        let before = self.entries.len();
        self.entries
            .retain(|e| !(e.path() == path && stage.map_or(true, |s| e.stage() == s)));
        before - self.entries.len()
    }

    /// True when any entry has a non-zero stage.
    pub fn has_conflicts(&self) -> bool {
        self.entries.iter().any(|e| e.stage() != 0)
    }

    /// Paths that currently have conflict stages.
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

    /// Unknown extensions preserved from disk as `(signature, payload)` pairs.
    pub fn extensions(&self) -> &[(Vec<u8>, Vec<u8>)] {
        &self.extensions
    }

    /// Builds the tree object for the current stage-0 content and writes it to `odb`.
    pub fn write_tree(&self, _odb: &Odb) -> Result<ObjectId> {
        Err(Error::Unimplemented("Index::write_tree"))
    }

    /// Reads `tree` into the index according to `options`.
    pub fn read_tree(&mut self, _odb: &Odb, _options: &ReadTreeOptions) -> Result<()> {
        Err(Error::Unimplemented("Index::read_tree"))
    }

    /// Refreshes the stat cache from the worktree.
    ///
    /// Must not read file contents for entries whose cached `lstat` data still matches.
    pub fn refresh(&mut self, _work_tree: &Path, _options: &RefreshOptions) -> Result<RefreshReport> {
        Err(Error::Unimplemented("Index::refresh"))
    }

    /// True when `entry`'s cached timestamps are racy relative to the index file mtime.
    pub fn is_racy(&self, _entry: &IndexEntry, _index_mtime_secs: i64) -> bool {
        false
    }

    /// Applies index updates produced by `git apply --index` / `--cached`.
    pub fn apply_updates(&mut self, _updates: &[rgit_revwalk_diff::IndexUpdate]) -> Result<()> {
        Err(Error::Unimplemented("Index::apply_updates"))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entry::{EntryFlags, StatData};

    fn entry(path: &str, stage: u8) -> IndexEntry {
        IndexEntry::new(
            StatData::default(),
            0o100644,
            ObjectId::from_bytes([stage as u8; 20]),
            stage,
            path.as_bytes().to_vec(),
            EntryFlags::new(),
        )
    }

    #[test]
    fn insert_keeps_canonical_order() {
        let mut idx = Index::new();
        idx.insert(entry("b", 0));
        idx.insert(entry("a", 1));
        idx.insert(entry("a", 0));
        let order: Vec<(String, u8)> = idx
            .entries()
            .iter()
            .map(|e| (e.path_lossy(), e.stage()))
            .collect();
        assert_eq!(
            order,
            vec![("a".to_string(), 0), ("a".to_string(), 1), ("b".to_string(), 0)]
        );
        assert!(idx.has_conflicts());
        assert_eq!(idx.unmerged_paths(), vec![b"a".to_vec()]);
    }

    #[test]
    fn replace_and_remove() {
        let mut idx = Index::new();
        idx.insert(entry("a", 0));
        idx.insert(entry("a", 0));
        assert_eq!(idx.entries().len(), 1);
        assert_eq!(idx.remove(b"a", None), 1);
        assert!(idx.entries().is_empty());
        assert!(!idx.has_conflicts());
    }

    #[test]
    fn index_view_round_trip() {
        let mut idx = Index::new();
        idx.insert(entry("a", 0));
        let view: &dyn IndexView = &idx;
        assert_eq!(view.len(), 1);
        assert!(!view.is_empty());
        let e = view.find(b"a", 0).expect("entry");
        assert_eq!(e.path, b"a");
        assert_eq!(e.stage, 0);
        assert_eq!(e.mode, 0o100644);
        assert_eq!(view.iter().count(), 1);
    }
}
