//! `.gitignore` / `.git/info/exclude` / `core.excludesFile` rule stacks.

use crate::error::{Error, Result};
use std::path::Path;

/// Outcome of testing a path against an ignore stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchResult {
    /// A matching rule with no negation: the path is ignored.
    Ignored,
    /// A matching negated rule (`!pattern`): the path is explicitly not ignored.
    NotIgnored,
    /// No rule matched; the caller decides (e.g. directory traversal continues).
    Undecided,
}

/// An ordered stack of ignore files, each anchored at its own base directory.
#[derive(Clone, Debug, Default)]
pub struct IgnoreStack {
    layers: Vec<(std::path::PathBuf, String)>,
}

impl IgnoreStack {
    /// An empty stack.
    pub fn new() -> Self {
        IgnoreStack { layers: Vec::new() }
    }

    /// Appends the rules of one ignore file whose patterns are relative to `base`.
    pub fn add_file(&mut self, _base: &Path, _path: &Path) -> Result<()> {
        Err(Error::Unimplemented("IgnoreStack::add_file"))
    }

    /// Appends raw ignore-file text anchored at `base`.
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

    /// Tests a repository-relative path (`/`-separated, no leading `/`).
    ///
    /// Deeper layers win over shallower ones; within a layer the last matching rule wins.
    pub fn check(&self, _rel_path: &[u8], _is_dir: bool) -> MatchResult {
        MatchResult::Undecided
    }

    /// Convenience wrapper: true when [`IgnoreStack::check`] returns [`MatchResult::Ignored`].
    pub fn is_ignored(&self, rel_path: &[u8], is_dir: bool) -> bool {
        matches!(self.check(rel_path, is_dir), MatchResult::Ignored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_stack_is_undecided() {
        let s = IgnoreStack::new();
        assert!(s.is_empty());
        assert_eq!(s.check(b"a/b.txt", false), MatchResult::Undecided);
        assert!(!s.is_ignored(b"a/b.txt", false));
    }

    #[test]
    fn layers_are_recorded() {
        let mut s = IgnoreStack::new();
        s.add_rules(Path::new("."), "*.o\n");
        assert_eq!(s.len(), 1);
    }
}
