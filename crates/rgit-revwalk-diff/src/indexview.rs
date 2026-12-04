//! Read-only index abstraction.
//!
//! The revision/diff layer must be able to answer "what does the index say about this path?"
//! without depending on the index crate (which depends on this crate for diffing). The index
//! crate implements [`IndexView`] for its index type; callers pass `&dyn IndexView`.

use rgit_object::ObjectId;

/// A borrowed view of one index entry.
#[derive(Clone, Copy, Debug)]
pub struct IndexEntryView<'a> {
    /// Repository-relative path (`/`-separated, no leading `/`).
    pub path: &'a [u8],
    /// Conflict stage: 0 = merged, 1 = base, 2 = ours, 3 = theirs.
    pub stage: u8,
    /// Octal file mode as stored in the index.
    pub mode: u32,
    /// Blob (or gitlink) object id.
    pub id: &'a ObjectId,
    /// Cached worktree size from the stat cache.
    pub size: u64,
    /// True when the entry is marked `assume-unchanged`.
    pub assume_unchanged: bool,
    /// True when the entry is marked `skip-worktree`.
    pub skip_worktree: bool,
}

/// Read-only access to an index.
pub trait IndexView {
    /// Number of entries (all stages).
    fn len(&self) -> usize;

    /// True when the index has no entries.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Entry at position `n` in canonical (path, stage) order.
    fn entry(&self, n: usize) -> Option<IndexEntryView<'_>>;

    /// Entry for `path` at `stage`, if present.
    fn find(&self, path: &[u8], stage: u8) -> Option<IndexEntryView<'_>>;

    /// True when any entry has a non-zero stage.
    fn has_conflicts(&self) -> bool;

    /// Iterates every entry in canonical order.
    fn iter(&self) -> Box<dyn Iterator<Item = IndexEntryView<'_>> + '_> {
        Box::new((0..self.len()).filter_map(move |i| self.entry(i)))
    }
}
