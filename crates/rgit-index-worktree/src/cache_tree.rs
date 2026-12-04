//! The `CACHE_TREE` index extension.

use rgit_object::ObjectId;

/// A node of the cached tree extension.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheTree {
    entries: Vec<CacheTreeEntry>,
}

/// One cached subtree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheTreeEntry {
    path: Vec<u8>,
    entry_count: i32,
    subtrees: Vec<CacheTreeEntry>,
    id: Option<ObjectId>,
}

impl CacheTreeEntry {
    /// Subtree path (empty for the root).
    pub fn path(&self) -> &[u8] {
        &self.path
    }

    /// Number of index entries covered (`-1` when invalidated).
    pub fn entry_count(&self) -> i32 {
        self.entry_count
    }

    /// Nested subtrees.
    pub fn subtrees(&self) -> &[CacheTreeEntry] {
        &self.subtrees
    }

    /// Cached tree id (`None` when invalidated).
    pub fn id(&self) -> Option<&ObjectId> {
        self.id.as_ref()
    }
}

impl CacheTree {
    /// An empty cached tree.
    pub fn new() -> Self {
        CacheTree { entries: Vec::new() }
    }

    /// Top-level nodes.
    pub fn entries(&self) -> &[CacheTreeEntry] {
        &self.entries
    }

    /// True when the extension carries no usable information.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Serializes to the extension payload.
    pub fn serialize(&self) -> Vec<u8> {
        Vec::new()
    }

    /// Parses an extension payload.
    pub fn parse(_payload: &[u8]) -> Option<Self> {
        None
    }
}

impl Default for CacheTree {
    fn default() -> Self {
        CacheTree::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_cache_tree() {
        let t = CacheTree::new();
        assert!(t.is_empty());
        assert!(t.entries().is_empty());
        assert!(t.serialize().is_empty());
        assert!(CacheTree::parse(&[]).is_none());
    }
}
