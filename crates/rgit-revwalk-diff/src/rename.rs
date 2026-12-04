//! Rename and copy detection over a set of diff entries.

use crate::diff::DiffFile;
use crate::error::{Error, Result};

/// Rename/copy detection configuration.
#[derive(Clone, Debug)]
pub struct RenameOptions {
    /// Minimum similarity percentage for a rename (0-100).
    pub rename_threshold: u8,
    /// Minimum similarity percentage for a copy (0-100).
    pub copy_threshold: u8,
    /// Also consider unmodified files as copy sources (`-C --find-copies-harder`).
    pub find_copies_harder: bool,
    /// Cap on candidate pairs examined (rename matrix size).
    pub max_candidates: usize,
}

impl Default for RenameOptions {
    fn default() -> Self {
        RenameOptions {
            rename_threshold: 50,
            copy_threshold: 50,
            find_copies_harder: false,
            max_candidates: 1000,
        }
    }
}

/// Rewrites `files` in place, pairing deletions with additions into renames (and, when
/// enabled, copies), and filling in `status`/`similarity`.
pub fn detect_renames(_files: &mut Vec<DiffFile>, _options: &RenameOptions) -> Result<()> {
    Err(Error::Unimplemented("detect_renames"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_sane() {
        let o = RenameOptions::default();
        assert_eq!(o.rename_threshold, 50);
        assert!(!o.find_copies_harder);
        assert!(o.max_candidates > 0);
    }
}
