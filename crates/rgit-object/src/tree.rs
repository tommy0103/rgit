//! Tree objects: entries, file modes and Git's directory-aware sort order.

use crate::error::{Error, Result};
use crate::oid::ObjectId;

/// The five mode values that appear in tree entries and index entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FileMode {
    /// `100644` regular file.
    Regular,
    /// `100755` executable file.
    Executable,
    /// `120000` symbolic link.
    Symlink,
    /// `160000` submodule gitlink (passive: parsed and preserved, never operated on).
    Gitlink,
    /// `040000` subdirectory (serialized as `40000`).
    Tree,
}

impl FileMode {
    /// Parses an octal mode value (`0o100644`, `0o40000`, ...).
    pub fn from_octal(mode: u32) -> Option<Self> {
        match mode {
            0o100644 => Some(FileMode::Regular),
            0o100755 => Some(FileMode::Executable),
            0o120000 => Some(FileMode::Symlink),
            0o160000 => Some(FileMode::Gitlink),
            0o040000 => Some(FileMode::Tree),
            _ => None,
        }
    }

    /// Parses the octal ASCII mode spelling used inside tree payloads.
    pub fn from_octal_str(text: &str) -> Option<Self> {
        u32::from_str_radix(text, 8).ok().and_then(FileMode::from_octal)
    }

    /// Numeric octal mode value.
    pub fn to_octal(self) -> u32 {
        match self {
            FileMode::Regular => 0o100644,
            FileMode::Executable => 0o100755,
            FileMode::Symlink => 0o120000,
            FileMode::Gitlink => 0o160000,
            FileMode::Tree => 0o040000,
        }
    }

    /// Canonical ASCII spelling used in tree payloads (`40000` for directories, 6 digits else).
    pub fn canonical_str(self) -> &'static str {
        match self {
            FileMode::Regular => "100644",
            FileMode::Executable => "100755",
            FileMode::Symlink => "120000",
            FileMode::Gitlink => "160000",
            FileMode::Tree => "40000",
        }
    }

    /// True for directory entries.
    pub fn is_tree(self) -> bool {
        matches!(self, FileMode::Tree)
    }

    /// True for submodule gitlink entries.
    pub fn is_gitlink(self) -> bool {
        matches!(self, FileMode::Gitlink)
    }
}

/// A single tree entry. Fields are private; use the accessors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeEntry {
    mode: FileMode,
    name: Vec<u8>,
    id: ObjectId,
}

impl TreeEntry {
    /// Builds an entry.
    pub fn new(mode: FileMode, name: impl Into<Vec<u8>>, id: ObjectId) -> Self {
        TreeEntry {
            mode,
            name: name.into(),
            id,
        }
    }

    /// Entry mode.
    pub fn mode(&self) -> FileMode {
        self.mode
    }

    /// Raw entry name (no path separators; Git allows arbitrary bytes except `/` and NUL).
    pub fn name(&self) -> &[u8] {
        &self.name
    }

    /// Name as lossy UTF-8, for display paths.
    pub fn name_lossy(&self) -> String {
        String::from_utf8_lossy(&self.name).into_owned()
    }

    /// Referenced object id.
    pub fn id(&self) -> &ObjectId {
        &self.id
    }

    /// Sort key implementing Git's directory rule: a tree entry sorts as `name + "/"`.
    pub fn sort_key(&self) -> Vec<u8> {
        Tree::sort_key(&self.name, self.mode.is_tree())
    }
}

/// A parsed tree object, always kept in canonical sorted order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tree {
    entries: Vec<TreeEntry>,
}

impl Tree {
    /// Creates an empty tree.
    pub fn new() -> Self {
        Tree { entries: Vec::new() }
    }

    /// Sort key for an entry name: directories compare as if they ended with `/`.
    pub fn sort_key(name: &[u8], is_dir: bool) -> Vec<u8> {
        let mut key = Vec::with_capacity(name.len() + 1);
        key.extend_from_slice(name);
        if is_dir {
            key.push(b'/');
        }
        key
    }

    /// Parses a tree payload (the bytes after the object header).
    pub fn parse(_payload: &[u8]) -> Result<Self> {
        Err(Error::Unimplemented("Tree::parse"))
    }

    /// Serializes to the canonical tree payload.
    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for e in &self.entries {
            out.extend_from_slice(e.mode.canonical_str().as_bytes());
            out.push(b' ');
            out.extend_from_slice(&e.name);
            out.push(0);
            out.extend_from_slice(e.id.as_bytes());
        }
        out
    }

    /// Entries in canonical order.
    pub fn entries(&self) -> &[TreeEntry] {
        &self.entries
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when the tree has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up an entry by exact name.
    pub fn get(&self, name: &[u8]) -> Option<&TreeEntry> {
        self.entries
            .binary_search_by(|e| e.sort_key().as_slice().cmp(Tree::sort_key(name, false).as_slice()))
            .ok()
            .map(|i| &self.entries[i])
            .or_else(|| self.entries.iter().find(|e| e.name == name))
    }

    /// Inserts (or replaces) an entry, keeping canonical order.
    pub fn insert(&mut self, entry: TreeEntry) {
        let key = entry.sort_key();
        match self.entries.binary_search_by(|e| e.sort_key().cmp(&key)) {
            Ok(i) => self.entries[i] = entry,
            Err(i) => self.entries.insert(i, entry),
        }
    }

    /// Removes an entry by name, returning it when present.
    pub fn remove(&mut self, name: &[u8]) -> Option<TreeEntry> {
        if let Some(pos) = self.entries.iter().position(|e| e.name == name) {
            Some(self.entries.remove(pos))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(n: u8) -> ObjectId {
        ObjectId::from_bytes([n; 20])
    }

    #[test]
    fn directory_sort_rule() {
        // Upstream compares a directory entry as if its name ended with '/':
        // "a/" (0x2F) sorts after "a.b" (0x2E), so the file comes first.
        let mut t = Tree::new();
        t.insert(TreeEntry::new(FileMode::Regular, "a.b".as_bytes().to_vec(), id(1)));
        t.insert(TreeEntry::new(FileMode::Tree, "a".as_bytes().to_vec(), id(2)));
        let names: Vec<String> = t.entries().iter().map(|e| e.name_lossy()).collect();
        assert_eq!(names, vec!["a.b".to_string(), "a".to_string()]);
        // ... while a plain prefix still sorts before its longer siblings.
        let mut t2 = Tree::new();
        t2.insert(TreeEntry::new(FileMode::Regular, "ab".as_bytes().to_vec(), id(1)));
        t2.insert(TreeEntry::new(FileMode::Tree, "a".as_bytes().to_vec(), id(2)));
        let names2: Vec<String> = t2.entries().iter().map(|e| e.name_lossy()).collect();
        assert_eq!(names2, vec!["a".to_string(), "ab".to_string()]);
    }

    #[test]
    fn serialize_uses_canonical_modes() {
        let mut t = Tree::new();
        t.insert(TreeEntry::new(FileMode::Tree, "dir".as_bytes().to_vec(), id(3)));
        let bytes = t.serialize();
        assert!(bytes.starts_with(b"40000 dir\0"));
        assert_eq!(bytes.len(), "40000 dir\0".len() + 20);
    }

    #[test]
    fn mode_round_trip() {
        for m in [
            FileMode::Regular,
            FileMode::Executable,
            FileMode::Symlink,
            FileMode::Gitlink,
            FileMode::Tree,
        ] {
            assert_eq!(FileMode::from_octal(m.to_octal()), Some(m));
            assert_eq!(FileMode::from_octal_str(m.canonical_str()), Some(m));
        }
        assert!(FileMode::from_octal(0o100664).is_none());
    }

    #[test]
    fn lookup_and_remove() {
        let mut t = Tree::new();
        t.insert(TreeEntry::new(FileMode::Regular, "x".as_bytes().to_vec(), id(9)));
        assert_eq!(t.get(b"x").map(|e| *e.id()), Some(id(9)));
        assert!(t.remove(b"x").is_some());
        assert!(t.is_empty());
    }
}
