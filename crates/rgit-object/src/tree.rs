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
    ///
    /// Strictly accepts only the five canonical Git tree/index modes. For parsing historical
    /// on-disk tree entries that may contain non-canonical regular file modes like `100664`,
    /// see [`FileMode::from_tree_octal`].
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

    /// Parses an octal mode value from a tree entry, normalizing historical non-canonical
    /// regular file modes (`100664`, etc., matching upstream Git's `canon_mode` for `S_IFREG`
    /// with valid group/other permission bits, while rejecting non-regular/nonsensical modes).
    pub fn from_tree_octal(mode: u32) -> Option<Self> {
        match mode {
            0o100644 | 0o100664 => Some(FileMode::Regular),
            0o100755 | 0o100775 => Some(FileMode::Executable),
            0o120000 => Some(FileMode::Symlink),
            0o160000 => Some(FileMode::Gitlink),
            0o040000 => Some(FileMode::Tree),
            _ => None,
        }
    }

    /// Parses the octal ASCII mode spelling used inside tree payloads (canonical modes only).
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
    ///
    /// Accepts Git's on-disk tree entry format (`"<octal-mode> <name>\0<20-byte-oid>"`),
    /// including `160000` gitlinks, legacy `040000` directory modes (normalized to `FileMode::Tree`),
    /// and historical group-writable regular-file modes such as `100664` (normalized to
    /// `FileMode::Regular`, matching upstream Git's `canon_mode`).
    /// Rejects truncated entries, non-octal or unsupported modes, empty names, names containing
    /// `/` or equal to `.` / `..`. Preserves canonical Git sort order.
    pub fn parse(payload: &[u8]) -> Result<Self> {
        let mut entries = Vec::new();
        let mut cursor = 0usize;

        while cursor < payload.len() {
            let rest = &payload[cursor..];
            let space = rest
                .iter()
                .position(|&b| b == b' ')
                .ok_or_else(|| Error::Corrupt("tree entry missing space after mode".into()))?;
            let mode_bytes = &rest[..space];
            if mode_bytes.is_empty()
                || mode_bytes.len() > 7
                || !mode_bytes.iter().all(|&b| (b'0'..=b'7').contains(&b))
            {
                return Err(Error::Corrupt(format!(
                    "invalid octal mode in tree entry: {:?}",
                    String::from_utf8_lossy(mode_bytes)
                )));
            }
            let mode_str = std::str::from_utf8(mode_bytes)
                .map_err(|_| Error::Corrupt("non-ASCII tree mode".into()))?;
            let mode_val = u32::from_str_radix(mode_str, 8)
                .map_err(|_| Error::Corrupt(format!("invalid octal mode: {}", mode_str)))?;
            let mode = FileMode::from_tree_octal(mode_val).ok_or_else(|| {
                Error::Corrupt(format!("unsupported tree entry mode: {}", mode_str))
            })?;

            let after_space = &rest[space + 1..];
            let nul = after_space
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| Error::Corrupt("tree entry missing NUL after name".into()))?;
            let name = &after_space[..nul];
            if name.is_empty() {
                return Err(Error::Corrupt("tree entry has empty name".into()));
            }
            if name.contains(&b'/') {
                return Err(Error::Corrupt(format!(
                    "tree entry name contains '/': {}",
                    String::from_utf8_lossy(name)
                )));
            }
            if name == b"." || name == b".." {
                return Err(Error::Corrupt(format!(
                    "tree entry has forbidden name: {}",
                    String::from_utf8_lossy(name)
                )));
            }

            let oid_start = space + 1 + nul + 1;
            let oid_end = oid_start + 20;
            if rest.len() < oid_end {
                return Err(Error::Corrupt("truncated object id in tree entry".into()));
            }
            let id = ObjectId::from_slice(&rest[oid_start..oid_end])?;
            entries.push(TreeEntry {
                mode,
                name: name.to_vec(),
                id,
            });
            cursor += oid_end;
        }

        // Keep entries in canonical Git sort order (avoiding work if already sorted).
        let already_sorted = entries
            .windows(2)
            .all(|w| compare_tree_entries(&w[0], &w[1]).is_le());
        if !already_sorted {
            entries.sort_by(compare_tree_entries);
        }

        Ok(Tree { entries })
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
        // Because directories sort as `name + "/"` and non-directories as `name`,
        // binary search for both keys in O(log n).
        if let Ok(i) = self
            .entries
            .binary_search_by(|e| compare_entry_to_key(e, name, false))
        {
            return Some(&self.entries[i]);
        }
        if let Ok(i) = self
            .entries
            .binary_search_by(|e| compare_entry_to_key(e, name, true))
        {
            return Some(&self.entries[i]);
        }
        None
    }

    /// Inserts (or replaces) an entry, keeping canonical order.
    ///
    /// If an entry with the same name already exists (even with a different mode, e.g. changing
    /// between file and directory), it is replaced so a tree never contains duplicate names.
    pub fn insert(&mut self, entry: TreeEntry) {
        if let Some(pos) = self.entries.iter().position(|e| e.name == entry.name) {
            if self.entries[pos].mode.is_tree() == entry.mode.is_tree() {
                self.entries[pos] = entry;
                return;
            }
            self.entries.remove(pos);
        }
        match self
            .entries
            .binary_search_by(|e| compare_tree_entries(e, &entry))
        {
            Ok(i) => self.entries[i] = entry,
            Err(i) => self.entries.insert(i, entry),
        }
    }

    /// Removes an entry by name, returning it when present.
    pub fn remove(&mut self, name: &[u8]) -> Option<TreeEntry> {
        if let Ok(i) = self
            .entries
            .binary_search_by(|e| compare_entry_to_key(e, name, false))
        {
            return Some(self.entries.remove(i));
        }
        if let Ok(i) = self
            .entries
            .binary_search_by(|e| compare_entry_to_key(e, name, true))
        {
            return Some(self.entries.remove(i));
        }
        None
    }
}

/// Allocation-free Git tree entry comparator implementing the directory trailing-`/` rule.
pub fn compare_tree_names(a: &[u8], a_is_dir: bool, b: &[u8], b_is_dir: bool) -> std::cmp::Ordering {
    let min_len = a.len().min(b.len());
    match a[..min_len].cmp(&b[..min_len]) {
        std::cmp::Ordering::Equal => {}
        ord => return ord,
    }
    let a_next = a.get(min_len).copied().or(if a_is_dir && a.len() == min_len {
        Some(b'/')
    } else {
        None
    });
    let b_next = b.get(min_len).copied().or(if b_is_dir && b.len() == min_len {
        Some(b'/')
    } else {
        None
    });
    match (a_next, b_next) {
        (Some(x), Some(y)) => match x.cmp(&y) {
            std::cmp::Ordering::Equal => {
                // One side may have reached its virtual '/' while the other has a literal '/'
                // (never valid in tree names, but handle cleanly by length).
                a.len().cmp(&b.len())
            }
            ord => ord,
        },
        (None, None) => std::cmp::Ordering::Equal,
        (None, Some(_)) => std::cmp::Ordering::Less,
        (Some(_), None) => std::cmp::Ordering::Greater,
    }
}

fn compare_tree_entries(a: &TreeEntry, b: &TreeEntry) -> std::cmp::Ordering {
    compare_tree_names(&a.name, a.mode.is_tree(), &b.name, b.mode.is_tree())
}

fn compare_entry_to_key(e: &TreeEntry, name: &[u8], is_dir: bool) -> std::cmp::Ordering {
    compare_tree_names(&e.name, e.mode.is_tree(), name, is_dir)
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
        t.insert(TreeEntry::new(FileMode::Tree, "dir".as_bytes().to_vec(), id(10)));
        assert_eq!(t.get(b"x").map(|e| *e.id()), Some(id(9)));
        assert_eq!(t.get(b"dir").map(|e| *e.id()), Some(id(10)));
        assert!(t.remove(b"x").is_some());
        assert!(t.remove(b"dir").is_some());
        assert!(t.is_empty());
    }

    #[test]
    fn parse_and_round_trip_with_sort_and_gitlink() {
        let oid1 = ObjectId::from_hex("e69de29bb2d1d6434b8b29ae775ad8c2e48c5391").unwrap();
        let oid2 = ObjectId::from_hex("ce013625030ba8dba906f756967f9e9ca394464a").unwrap();
        let oid3 = ObjectId::from_hex("4b825dc642cb6eb9a060e54bf8d69288fbee4904").unwrap();
        let oid4 = ObjectId::from_hex("0123456789abcdef0123456789abcdef01234567").unwrap();

        let mut payload = Vec::new();
        for (mode, name, oid) in [
            ("100644", "a-b", oid1),
            ("100644", "a.b", oid2),
            ("40000", "a", oid3),
            ("100644", "a0", oid1),
            ("120000", "b", oid2),
            ("100755", "c", oid1),
            ("160000", "sub", oid4),
        ] {
            payload.extend_from_slice(mode.as_bytes());
            payload.push(b' ');
            payload.extend_from_slice(name.as_bytes());
            payload.push(0);
            payload.extend_from_slice(oid.as_bytes());
        }

        let parsed = Tree::parse(&payload).expect("parse tricky tree");
        assert_eq!(parsed.len(), 7);
        let names: Vec<String> = parsed.entries().iter().map(|e| e.name_lossy()).collect();
        assert_eq!(names, vec!["a-b", "a.b", "a", "a0", "b", "c", "sub"]);
        assert_eq!(parsed.get(b"sub").unwrap().mode(), FileMode::Gitlink);
        assert!(parsed.get(b"sub").unwrap().mode().is_gitlink());
        assert_eq!(parsed.get(b"a").unwrap().mode(), FileMode::Tree);
        assert_eq!(parsed.serialize(), payload);

        // Matches host git hash-object -t tree
        let oid = crate::hash_object(crate::ObjectKind::Tree, &parsed.serialize());
        assert_eq!(oid.to_hex(), "9d8fcc653d4e61abaff3dbf4dcfd2f7312758472");

        // Inserting out of order produces identical canonical payload
        let mut built = Tree::new();
        built.insert(TreeEntry::new(FileMode::Gitlink, b"sub".to_vec(), oid4));
        built.insert(TreeEntry::new(FileMode::Tree, b"a".to_vec(), oid3));
        built.insert(TreeEntry::new(FileMode::Regular, b"a0".to_vec(), oid1));
        built.insert(TreeEntry::new(FileMode::Regular, b"a.b".to_vec(), oid2));
        built.insert(TreeEntry::new(FileMode::Regular, b"a-b".to_vec(), oid1));
        built.insert(TreeEntry::new(FileMode::Executable, b"c".to_vec(), oid1));
        built.insert(TreeEntry::new(FileMode::Symlink, b"b".to_vec(), oid2));
        assert_eq!(built.serialize(), payload);
        assert_eq!(built, parsed);
    }

    #[test]
    fn parse_empty_and_legacy_zero_padded_dir_mode() {
        let empty = Tree::parse(b"").expect("empty tree");
        assert!(empty.is_empty());
        assert_eq!(empty.serialize(), b"");

        // Legacy 040000 mode parses cleanly and serializes canonically as 40000
        let mut legacy = b"040000 sub\0".to_vec();
        legacy.extend_from_slice(&[5u8; 20]);
        let t = Tree::parse(&legacy).expect("legacy 040000");
        assert_eq!(t.entries()[0].mode(), FileMode::Tree);
        assert!(t.serialize().starts_with(b"40000 sub\0"));

        // Historical 100664 / 100775 modes (present in early git.git history) normalize cleanly
        let mut hist = b"100664 Makefile\0".to_vec();
        hist.extend_from_slice(&[6u8; 20]);
        hist.extend_from_slice(b"100775 run.sh\0");
        hist.extend_from_slice(&[7u8; 20]);
        let t_hist = Tree::parse(&hist).expect("historical 100664/100775");
        assert_eq!(t_hist.len(), 2);
        assert_eq!(t_hist.entries()[0].mode(), FileMode::Regular);
        assert_eq!(t_hist.entries()[0].name(), b"Makefile");
        assert_eq!(t_hist.entries()[1].mode(), FileMode::Executable);
        assert_eq!(t_hist.entries()[1].name(), b"run.sh");
        assert!(t_hist.serialize().starts_with(b"100644 Makefile\0"));
    }

    #[test]
    fn insert_replaces_same_name_across_file_and_dir_modes() {
        let mut t = Tree::new();
        t.insert(TreeEntry::new(FileMode::Regular, b"a".to_vec(), id(1)));
        t.insert(TreeEntry::new(FileMode::Regular, b"a.b".to_vec(), id(2)));
        assert_eq!(
            t.entries().iter().map(|e| e.name_lossy()).collect::<Vec<_>>(),
            vec!["a", "a.b"]
        );
        // Replace file "a" with directory "a" -> should not duplicate and should re-sort after "a.b"
        t.insert(TreeEntry::new(FileMode::Tree, b"a".to_vec(), id(3)));
        assert_eq!(t.len(), 2);
        assert_eq!(
            t.entries().iter().map(|e| e.name_lossy()).collect::<Vec<_>>(),
            vec!["a.b", "a"]
        );
        assert_eq!(t.get(b"a").unwrap().mode(), FileMode::Tree);
    }

    #[test]
    fn parse_rejects_malformed_trees() {
        // Missing space
        assert!(Tree::parse(b"100644").is_err());
        // Non-octal mode
        let mut bad_mode = b"100899 foo\0".to_vec();
        bad_mode.extend_from_slice(&[0u8; 20]);
        assert!(Tree::parse(&bad_mode).is_err());
        // Unsupported / invalid octal modes
        let mut unsupported_reg = b"100123 foo\0".to_vec();
        unsupported_reg.extend_from_slice(&[0u8; 20]);
        assert!(Tree::parse(&unsupported_reg).is_err());
        let mut unsupported_kind = b"070000 foo\0".to_vec();
        unsupported_kind.extend_from_slice(&[0u8; 20]);
        assert!(Tree::parse(&unsupported_kind).is_err());
        // Missing NUL
        assert!(Tree::parse(b"100644 foo").is_err());
        // Empty name
        let mut empty_name = b"100644 \0".to_vec();
        empty_name.extend_from_slice(&[0u8; 20]);
        assert!(Tree::parse(&empty_name).is_err());
        // Name containing '/'
        let mut slash_name = b"100644 a/b\0".to_vec();
        slash_name.extend_from_slice(&[0u8; 20]);
        assert!(Tree::parse(&slash_name).is_err());
        // Forbidden names "." and ".."
        let mut dot = b"40000 .\0".to_vec();
        dot.extend_from_slice(&[0u8; 20]);
        assert!(Tree::parse(&dot).is_err());
        let mut dotdot = b"40000 ..\0".to_vec();
        dotdot.extend_from_slice(&[0u8; 20]);
        assert!(Tree::parse(&dotdot).is_err());
        // Truncated 20-byte OID
        let mut trunc = b"100644 foo\0".to_vec();
        trunc.extend_from_slice(&[1u8; 19]);
        assert!(Tree::parse(&trunc).is_err());
    }
}
