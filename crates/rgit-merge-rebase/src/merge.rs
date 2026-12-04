//! The three-way merge engine.

use crate::conflict::ConflictPath;
use crate::error::{Error, Result};
use rgit_index_worktree::Index;
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;

/// Merge configuration.
#[derive(Clone, Debug)]
pub struct MergeOptions {
    /// Emit `diff3`-style conflict markers including the base (`conflict=diff3`).
    pub diff3: bool,
    /// Emit both `ours` and `theirs` labels in markers.
    pub marker_size: usize,
    /// Detect renames (`merge.renames`).
    pub detect_renames: bool,
    /// Rename similarity threshold.
    pub rename_threshold: u8,
    /// Allow merging unrelated histories (`--allow-unrelated-histories`).
    pub allow_unrelated: bool,
    /// Strategy name requested on the command line (`ort`, `recursive`, `resolve`, `ours`).
    pub strategy: String,
    /// `ours` strategy shortcut.
    pub favor_ours: bool,
    /// `theirs` strategy shortcut.
    pub favor_theirs: bool,
    /// Ignore whitespace when merging (`-Xignore-space-change`).
    pub ignore_whitespace: bool,
    /// Use the `ours`/`theirs` driver for attributes-driven merges.
    pub attribute_drivers: bool,
    /// Output label for the "ours" side in conflict markers.
    pub ours_label: String,
    /// Output label for the "theirs" side in conflict markers.
    pub theirs_label: String,
}

impl Default for MergeOptions {
    fn default() -> Self {
        MergeOptions {
            diff3: false,
            marker_size: 7,
            detect_renames: true,
            rename_threshold: 50,
            allow_unrelated: false,
            strategy: "ort".to_string(),
            favor_ours: false,
            favor_theirs: false,
            ignore_whitespace: false,
            attribute_drivers: true,
            ours_label: "ours".to_string(),
            theirs_label: "theirs".to_string(),
        }
    }
}

/// Outcome classification of a merge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeStatus {
    /// The other side is already an ancestor: nothing to do.
    UpToDate,
    /// The other side is a descendant: fast-forward possible.
    FastForward,
    /// A real three-way merge produced a clean tree.
    Clean,
    /// A three-way merge produced conflicts.
    Conflicts,
    /// Histories are unrelated and `--allow-unrelated-histories` was not given.
    Unrelated,
}

/// Result of merging.
#[derive(Clone, Debug)]
pub struct MergeResult {
    /// Classification.
    pub status: MergeStatus,
    /// Resulting tree id, when a merge was performed.
    pub tree: Option<ObjectId>,
    /// Index reflecting the merge result (including conflict stages).
    pub index: Index,
    /// Conflicted paths (empty for a clean merge).
    pub conflicts: Vec<ConflictPath>,
    /// Messages to print (in order), matching upstream wording.
    pub messages: Vec<String>,
}

/// Computes merge bases for `a` and `b`, merging multiple bases into a virtual base when the
/// history is criss-crossed.
pub fn find_merge_bases(_odb: &Odb, _a: &ObjectId, _b: &ObjectId) -> Result<Vec<ObjectId>> {
    Err(Error::Unimplemented("find_merge_bases"))
}

/// Merges two trees with an explicit base (`None` base means "empty tree").
pub fn merge_trees(
    _odb: &Odb,
    _base: Option<&ObjectId>,
    _ours: &ObjectId,
    _theirs: &ObjectId,
    _options: &MergeOptions,
) -> Result<MergeResult> {
    Err(Error::Unimplemented("merge_trees"))
}

/// Merges two commits, computing bases, detecting fast-forwards and writing the result index.
pub fn merge_commits(
    _odb: &Odb,
    _ours: &ObjectId,
    _theirs: &ObjectId,
    _options: &MergeOptions,
) -> Result<MergeResult> {
    Err(Error::Unimplemented("merge_commits"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_strategy_is_ort() {
        let o = MergeOptions::default();
        assert_eq!(o.strategy, "ort");
        assert_eq!(o.marker_size, 7);
        assert!(o.detect_renames);
        assert!(!o.diff3);
    }
}
