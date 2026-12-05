//! The `CACHE_TREE` (`TREE`) index extension.
//!
//! Format (from Git's `Documentation/technical/index-format.txt`):
//! A `TREE` extension payload is a preorder traversal of tree nodes:
//! - NUL-terminated path component (empty string `""` for the root node)
//! - ASCII decimal `entry_count` (`-1` when invalidated), single space `' '`
//! - ASCII decimal `subtree_count`, newline `'\n'`
//! - If `entry_count >= 0`: 20 raw SHA-1 bytes of the tree object id
//! - Immediately followed by `subtree_count` serialized child nodes (sorted by component name).

use rgit_object::ObjectId;

/// A node collection representing the `TREE` (`CACHE_TREE`) index extension.
///
/// For any non-empty parsed or constructed `CacheTree`, `entries[0]` is the root subtree
/// (whose `path()` is `b""`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheTree {
    entries: Vec<CacheTreeEntry>,
}

/// One cached subtree node in the `TREE` extension.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheTreeEntry {
    path: Vec<u8>,
    entry_count: i32,
    subtrees: Vec<CacheTreeEntry>,
    id: Option<ObjectId>,
}

impl CacheTreeEntry {
    /// Constructs a new `CacheTreeEntry`.
    ///
    /// When `entry_count < 0`, `id` is normalized to `None` (invalidated node).
    pub fn new(
        path: impl Into<Vec<u8>>,
        entry_count: i32,
        id: Option<ObjectId>,
        mut subtrees: Vec<CacheTreeEntry>,
    ) -> Self {
        subtrees.sort_by(|a, b| a.path.cmp(&b.path));
        CacheTreeEntry {
            path: path.into(),
            entry_count,
            subtrees,
            id: if entry_count < 0 { None } else { id },
        }
    }

    /// Creates a valid (populated) subtree entry.
    pub fn valid(
        path: impl Into<Vec<u8>>,
        entry_count: i32,
        id: ObjectId,
        subtrees: Vec<CacheTreeEntry>,
    ) -> Self {
        Self::new(path, entry_count.max(0), Some(id), subtrees)
    }

    /// Creates an invalidated subtree entry (`entry_count = -1`, `id = None`).
    pub fn invalidated(path: impl Into<Vec<u8>>, subtrees: Vec<CacheTreeEntry>) -> Self {
        Self::new(path, -1, None, subtrees)
    }

    /// Subtree path component (empty for the root).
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

    /// Mutable access to nested subtrees.
    pub fn subtrees_mut(&mut self) -> &mut Vec<CacheTreeEntry> {
        &mut self.subtrees
    }

    /// Cached tree id (`None` when invalidated).
    pub fn id(&self) -> Option<&ObjectId> {
        self.id.as_ref()
    }

    /// True when this node holds a valid cached tree id (`entry_count >= 0` and `id.is_some()`).
    pub fn is_valid(&self) -> bool {
        self.entry_count >= 0 && self.id.is_some()
    }

    /// Marks this node as invalidated (`entry_count = -1`, `id = None`).
    pub fn invalidate_self(&mut self) {
        self.entry_count = -1;
        self.id = None;
    }

    /// Sets this node as valid with the given entry count and tree id.
    pub fn set_valid(&mut self, entry_count: i32, id: ObjectId) {
        self.entry_count = entry_count.max(0);
        self.id = Some(id);
    }

    /// Looks up a direct child subtree by single path component.
    pub fn child(&self, name: &[u8]) -> Option<&CacheTreeEntry> {
        self.subtrees
            .binary_search_by(|s| s.path.as_slice().cmp(name))
            .ok()
            .map(|i| &self.subtrees[i])
    }

    /// Looks up a nested subtree by slash-separated path relative to this node.
    /// An empty slice returns `self`.
    pub fn find(&self, rel_dir: &[u8]) -> Option<&CacheTreeEntry> {
        if rel_dir.is_empty() {
            return Some(self);
        }
        let mut cur = self;
        for component in rel_dir.split(|&b| b == b'/') {
            if component.is_empty() {
                continue;
            }
            cur = cur.child(component)?;
        }
        Some(cur)
    }

    /// Invalidates this node and every ancestor along `rel_path` (a repository-relative file or
    /// directory path).
    pub fn invalidate_path(&mut self, rel_path: &[u8]) {
        self.invalidate_self();
        // Walk directory components of `rel_path`. For a file `a/b/c.txt`, invalidate root, `a`, `a/b`.
        // Also if `rel_path` itself names a subtree (e.g. directory replaced by file), invalidate that subtree too.
        let mut cur = self;
        for component in rel_path.split(|&b| b == b'/') {
            if component.is_empty() {
                continue;
            }
            match cur
                .subtrees
                .binary_search_by(|s| s.path.as_slice().cmp(component))
            {
                Ok(idx) => {
                    cur = &mut cur.subtrees[idx];
                    cur.invalidate_self();
                }
                Err(_) => break,
            }
        }
    }

    fn serialize_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.path);
        out.push(0);
        let (ec, maybe_id) = match (self.entry_count, self.id) {
            (n, Some(id)) if n >= 0 => (n, Some(id)),
            _ => (-1, None),
        };
        let header = format!("{} {}\n", ec, self.subtrees.len());
        out.extend_from_slice(header.as_bytes());
        if let Some(id) = maybe_id {
            out.extend_from_slice(id.as_bytes());
        }
        for sub in &self.subtrees {
            sub.serialize_into(out);
        }
    }

    fn parse_from(data: &[u8], cursor: &mut usize) -> Option<Self> {
        let rest = data.get(*cursor..)?;
        let nul = rest.iter().position(|&b| b == 0)?;
        let path = rest[..nul].to_vec();
        *cursor += nul + 1;

        let after_nul = data.get(*cursor..)?;
        let lf = after_nul.iter().position(|&b| b == b'\n')?;
        let line = std::str::from_utf8(&after_nul[..lf]).ok()?;
        let (ec_str, sc_str) = line.split_once(' ')?;
        let entry_count: i32 = ec_str.parse().ok()?;
        if entry_count < -1 {
            return None;
        }
        let subtree_count: usize = sc_str.parse().ok()?;
        *cursor += lf + 1;

        let id = if entry_count >= 0 {
            let oid_bytes = data.get(*cursor..*cursor + 20)?;
            let oid = ObjectId::from_slice(oid_bytes).ok()?;
            *cursor += 20;
            Some(oid)
        } else {
            None
        };

        // Guard against bogus huge subtree counts causing OOM before reading children.
        // Every child occupies at least 5 bytes (`\0` + `0 0\n`).
        let remaining = data.len().saturating_sub(*cursor);
        if subtree_count > remaining / 5 {
            return None;
        }

        let mut subtrees = Vec::with_capacity(subtree_count);
        for _ in 0..subtree_count {
            let child = Self::parse_from(data, cursor)?;
            subtrees.push(child);
        }
        // Keep subtrees sorted by component name for O(log N) child lookup.
        if !subtrees.windows(2).all(|w| w[0].path <= w[1].path) {
            subtrees.sort_by(|a, b| a.path.cmp(&b.path));
        }

        Some(CacheTreeEntry {
            path,
            entry_count,
            subtrees,
            id,
        })
    }
}

impl CacheTree {
    /// An empty cached tree.
    pub fn new() -> Self {
        CacheTree {
            entries: Vec::new(),
        }
    }

    /// Constructs a `CacheTree` from its root node.
    pub fn from_root(root: CacheTreeEntry) -> Self {
        CacheTree {
            entries: vec![root],
        }
    }

    /// Root node, when present.
    pub fn root(&self) -> Option<&CacheTreeEntry> {
        self.entries.first()
    }

    /// Mutable root node, when present.
    pub fn root_mut(&mut self) -> Option<&mut CacheTreeEntry> {
        self.entries.first_mut()
    }

    /// Top-level nodes (in standard Git `TREE` extensions, a single root node with `path == b""`).
    pub fn entries(&self) -> &[CacheTreeEntry] {
        &self.entries
    }

    /// True when the extension carries no usable information.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up a cached subtree node by repository-relative directory path
    /// (`b""` for the root tree, `b"a/b"` for subdirectory `a/b`).
    pub fn find(&self, dir_path: &[u8]) -> Option<&CacheTreeEntry> {
        let root = self.root()?;
        if !root.path.is_empty() {
            // Unconventional multi-entry top level fallback.
            if dir_path.is_empty() {
                return None;
            }
            for entry in &self.entries {
                if entry.path == dir_path {
                    return Some(entry);
                }
            }
            return None;
        }
        root.find(dir_path)
    }

    /// Returns the valid cached tree OID for `dir_path` (`b""` for root) if present and valid.
    pub fn valid_id(&self, dir_path: &[u8]) -> Option<&ObjectId> {
        let node = self.find(dir_path)?;
        if node.is_valid() {
            node.id()
        } else {
            None
        }
    }

    /// Invalidates the root and every ancestor subtree containing `path`.
    pub fn invalidate_path(&mut self, path: &[u8]) {
        if let Some(root) = self.entries.first_mut() {
            root.invalidate_path(path);
        }
    }

    /// Invalidates the entire cache tree.
    pub fn invalidate_all(&mut self) {
        for entry in &mut self.entries {
            invalidate_recursive(entry);
        }
    }

    /// Serializes to the `TREE` extension payload bytes.
    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for entry in &self.entries {
            entry.serialize_into(&mut out);
        }
        out
    }

    /// Parses a `TREE` extension payload.
    ///
    /// Returns `None` for empty or malformed/truncated payloads.
    pub fn parse(payload: &[u8]) -> Option<Self> {
        if payload.is_empty() {
            return None;
        }
        let mut cursor = 0usize;
        let mut entries = Vec::new();
        while cursor < payload.len() {
            let node = CacheTreeEntry::parse_from(payload, &mut cursor)?;
            entries.push(node);
        }
        if entries.is_empty() {
            return None;
        }
        Some(CacheTree { entries })
    }
}

fn invalidate_recursive(node: &mut CacheTreeEntry) {
    node.invalidate_self();
    for sub in &mut node.subtrees {
        invalidate_recursive(sub);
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

    fn oid(b: u8) -> ObjectId {
        ObjectId::from_bytes([b; 20])
    }

    #[test]
    fn empty_cache_tree() {
        let t = CacheTree::new();
        assert!(t.is_empty());
        assert!(t.entries().is_empty());
        assert!(t.serialize().is_empty());
        assert!(CacheTree::parse(&[]).is_none());
    }

    #[test]
    fn round_trip_nested_and_invalidated_nodes() {
        let leaf_c = CacheTreeEntry::valid(b"c", 2, oid(3), vec![]);
        let mid_b = CacheTreeEntry::invalidated(b"b", vec![leaf_c]);
        let dir_a = CacheTreeEntry::valid(b"a", 5, oid(2), vec![mid_b]);
        let dir_d = CacheTreeEntry::valid(b"d", 1, oid(4), vec![]);
        let root = CacheTreeEntry::valid(b"", 10, oid(1), vec![dir_d, dir_a]);

        let ct = CacheTree::from_root(root);
        let bytes = ct.serialize();
        let parsed = CacheTree::parse(&bytes).expect("parse cache tree");
        assert_eq!(parsed, ct);

        // Verify subtree lookups and valid_id checks.
        assert_eq!(parsed.valid_id(b""), Some(&oid(1)));
        assert_eq!(parsed.valid_id(b"a"), Some(&oid(2)));
        assert_eq!(parsed.valid_id(b"a/b"), None); // invalidated
        assert_eq!(parsed.find(b"a/b").unwrap().entry_count(), -1);
        assert_eq!(parsed.valid_id(b"a/b/c"), Some(&oid(3)));
        assert_eq!(parsed.valid_id(b"d"), Some(&oid(4)));
        assert_eq!(parsed.find(b"nonexistent"), None);
    }

    #[test]
    fn invalidate_path_only_invalidates_ancestors() {
        let leaf_c = CacheTreeEntry::valid(b"c", 2, oid(3), vec![]);
        let dir_a = CacheTreeEntry::valid(b"a", 4, oid(2), vec![leaf_c]);
        let dir_other = CacheTreeEntry::valid(b"other", 1, oid(4), vec![]);
        let root = CacheTreeEntry::valid(b"", 5, oid(1), vec![dir_a, dir_other]);

        let mut ct = CacheTree::from_root(root);
        ct.invalidate_path(b"a/c/file.txt");

        assert_eq!(ct.valid_id(b""), None);
        assert_eq!(ct.valid_id(b"a"), None);
        assert_eq!(ct.valid_id(b"a/c"), None);
        // Sibling subtree remains valid!
        assert_eq!(ct.valid_id(b"other"), Some(&oid(4)));

        // Re-serialize and re-parse preserves partial invalidation.
        let bytes = ct.serialize();
        let reparsed = CacheTree::parse(&bytes).expect("reparse");
        assert_eq!(reparsed, ct);
        assert_eq!(reparsed.valid_id(b"other"), Some(&oid(4)));
    }

    #[test]
    fn parse_rejects_malformed_payloads() {
        // Missing NUL
        assert!(CacheTree::parse(b"root").is_none());
        // Missing newline
        assert!(CacheTree::parse(b"\0 1 0").is_none());
        // Truncated OID (only 10 bytes instead of 20)
        let mut trunc = b"\01 0\n".to_vec();
        trunc.extend_from_slice(&[1u8; 10]);
        assert!(CacheTree::parse(&trunc).is_none());
        // Bogus negative entry_count < -1
        assert!(CacheTree::parse(b"\0-2 0\n").is_none());
        // Subtree count mismatch (claims 1 child, none present)
        assert!(CacheTree::parse(b"\0-1 1\n").is_none());
    }
}
