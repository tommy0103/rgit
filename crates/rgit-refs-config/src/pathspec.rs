//! Pathspec parsing and matching (`git` pathspec magic: `:(literal)`, `:(glob)`, `:(icase)`,
//! `:(exclude)`, `:(attr:...)`, `:/`, `^`).

use crate::error::{Error, Result};
use std::path::Path;

/// Parsing options that mirror command-line pathspec flags.
#[derive(Clone, Debug, Default)]
pub struct PathspecOptions {
    /// Treat all patterns literally (`--literal-pathspecs` / `GIT_LITERAL_PATHSPECS`).
    pub literal: bool,
    /// Force glob interpretation (`--glob-pathspecs`).
    pub glob: bool,
    /// Case-insensitive matching (`--icase-pathspecs`).
    pub icase: bool,
    /// Patterns are relative to this prefix (already applied by the caller).
    pub prefix: Option<String>,
    /// Global pathspec magic from `GIT_GLOB_PATHSPECS` / `GIT_NOGLOB_PATHSPECS`.
    pub noglob: bool,
}

/// A compiled set of include/exclude pathspec patterns.
#[derive(Clone, Debug, Default)]
pub struct Pathspec {
    patterns: Vec<String>,
    options: PathspecOptions,
}

impl Pathspec {
    /// Compiles `patterns` (each may carry pathspec magic).
    pub fn parse(_patterns: &[String], _options: &PathspecOptions, _cwd_prefix: &Path) -> Result<Self> {
        Err(Error::Unimplemented("Pathspec::parse"))
    }

    /// Compiles from raw patterns, using default (wildmatch) semantics.
    pub fn from_patterns(patterns: &[String]) -> Result<Self> {
        Pathspec::parse(patterns, &PathspecOptions::default(), Path::new(""))
    }

    /// True when no include pattern is present (matches everything).
    pub fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }

    /// Number of compiled patterns (including `:(exclude)` entries).
    pub fn len(&self) -> usize {
        self.patterns.len()
    }

    /// Original pattern strings, in order.
    pub fn patterns(&self) -> &[String] {
        &self.patterns
    }

    /// Tests a repository-relative path (`/`-separated, no leading `/`).
    pub fn matches(&self, _rel_path: &[u8], _is_dir: bool) -> bool {
        true
    }

    /// True when `rel_path` could be an ancestor directory of a matching path, so directory
    /// traversal may descend into it.
    pub fn matches_prefix(&self, _rel_path: &[u8]) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_pathspec_matches_everything() {
        let ps = Pathspec::default();
        assert!(ps.is_empty());
        assert!(ps.matches(b"a/b", false));
        assert!(ps.matches_prefix(b"a"));
        assert!(ps.patterns().is_empty());
    }
}
