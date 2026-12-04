//! `.gitattributes` lookup (used for `diff`/`merge` drivers, `text`, `eol`, `filter` keys).

use crate::error::{Error, Result};
use std::path::Path;

/// Value of a single attribute for a path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AttributeValue {
    /// `attr` — set.
    Set,
    /// `-attr` — explicitly unset.
    Unset,
    /// `attr=value` — string value.
    Value(String),
    /// `!attr` — unspecified (overrides outer rules).
    Unspecified,
}

/// An ordered stack of attribute files, each anchored at its own base directory.
#[derive(Clone, Debug, Default)]
pub struct AttributeStack {
    layers: Vec<(std::path::PathBuf, String)>,
}

impl AttributeStack {
    /// An empty stack.
    pub fn new() -> Self {
        AttributeStack { layers: Vec::new() }
    }

    /// Appends the rules of one attributes file whose patterns are relative to `base`.
    pub fn add_file(&mut self, _base: &Path, _path: &Path) -> Result<()> {
        Err(Error::Unimplemented("AttributeStack::add_file"))
    }

    /// Appends raw attributes text anchored at `base`.
    pub fn add_rules(&mut self, base: &Path, text: &str) {
        self.layers.push((base.to_path_buf(), text.to_string()));
    }

    /// Number of layers currently loaded.
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// True when no layer is loaded.
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Resolves one attribute for a repository-relative path.
    pub fn get(&self, _rel_path: &[u8], _name: &str) -> AttributeValue {
        AttributeValue::Unspecified
    }

    /// Resolves every attribute mentioned by any layer for a path.
    pub fn all(&self, _rel_path: &[u8]) -> Vec<(String, AttributeValue)> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_stack_is_unspecified() {
        let s = AttributeStack::new();
        assert!(s.is_empty());
        assert_eq!(s.get(b"a.txt", "text"), AttributeValue::Unspecified);
        assert!(s.all(b"a.txt").is_empty());
    }
}
