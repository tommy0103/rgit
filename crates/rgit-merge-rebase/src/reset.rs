//! `git reset` (soft/mixed/hard/merge/keep, plus pathspec form).

use crate::error::{Error, Result};
use rgit_index_worktree::Index;
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;
use rgit_refs_config::{Pathspec, RefStore, RepoPaths};

/// Which reset mode to apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetKind {
    /// Move `HEAD` only.
    Soft,
    /// Move `HEAD` and reset the index.
    Mixed,
    /// Move `HEAD`, reset the index and the worktree.
    Hard,
    /// Like `hard` but keeps unmerged entries that still match the target.
    Merge,
    /// Like `merge` but refuses to lose local worktree changes.
    Keep,
}

/// Reset configuration.
#[derive(Clone, Debug)]
pub struct ResetOptions {
    /// Mode.
    pub kind: ResetKind,
    /// Target commit (defaults to `HEAD`).
    pub target: Option<ObjectId>,
    /// Pathspec form: only reset these paths in the index.
    pub pathspec: Option<Pathspec>,
    /// Record the previous `HEAD` in `ORIG_HEAD`.
    pub record_orig_head: bool,
}

impl Default for ResetOptions {
    fn default() -> Self {
        ResetOptions {
            kind: ResetKind::Mixed,
            target: None,
            pathspec: None,
            record_orig_head: true,
        }
    }
}

/// Applies a reset.
pub fn reset(
    _repo: &RepoPaths,
    _odb: &Odb,
    _refs: &RefStore,
    _index: &mut Index,
    _options: &ResetOptions,
) -> Result<()> {
    Err(Error::Unimplemented("reset"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_mixed() {
        let o = ResetOptions::default();
        assert_eq!(o.kind, ResetKind::Mixed);
        assert!(o.record_orig_head);
        assert!(o.target.is_none());
    }
}
