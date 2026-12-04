//! Diff engines (Myers, Patience, Histogram) and tree/blob diffing.

use crate::error::{Error, Result};
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;
use rgit_refs_config::Pathspec;

/// Which diff algorithm to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffAlgorithm {
    /// Classic Myers O(ND).
    Myers,
    /// Patience diff (unique-line anchors).
    Patience,
    /// Histogram diff (lowest-occurrence anchors).
    Histogram,
    /// Myers with the minimal-variant cost model.
    Minimal,
}

/// How a path changed between two trees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffStatus {
    /// Added.
    Added,
    /// Deleted.
    Deleted,
    /// Modified in place.
    Modified,
    /// Renamed.
    Renamed,
    /// Copied.
    Copied,
    /// Type changed (file <-> symlink <-> gitlink).
    TypeChanged,
    /// Unmerged (index conflict stage present).
    Unmerged,
}

/// Kind of a single diff line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineKind {
    /// Context line.
    Context,
    /// Removed line.
    Removed,
    /// Added line.
    Added,
}

/// One line inside a hunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line {
    /// Line kind.
    pub kind: LineKind,
    /// Line content without the trailing newline.
    pub content: Vec<u8>,
}

/// One hunk of a unified diff.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hunk {
    /// 1-based start line in the old file.
    pub old_start: usize,
    /// Number of old-file lines covered.
    pub old_count: usize,
    /// 1-based start line in the new file.
    pub new_start: usize,
    /// Number of new-file lines covered.
    pub new_count: usize,
    /// Optional `@@ ... @@ <function context>` suffix.
    pub funcname: Option<String>,
    /// Hunk lines in order.
    pub lines: Vec<Line>,
}

/// One changed path between two trees (or a tree and the index/worktree).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiffFile {
    /// Path in the old side (`None` for additions).
    pub old_path: Option<Vec<u8>>,
    /// Path in the new side (`None` for deletions).
    pub new_path: Option<Vec<u8>>,
    /// Old mode (`None` when absent).
    pub old_mode: Option<u32>,
    /// New mode (`None` when absent).
    pub new_mode: Option<u32>,
    /// Old blob id (`None` when absent).
    pub old_id: Option<ObjectId>,
    /// New blob id (`None` when absent).
    pub new_id: Option<ObjectId>,
    /// Change status.
    pub status: DiffStatus,
    /// Similarity percentage for renames/copies.
    pub similarity: Option<u8>,
    /// Hunks; empty when the file is binary or when hunk generation was suppressed.
    pub hunks: Vec<Hunk>,
    /// True when either side is binary.
    pub binary: bool,
}

/// Diff configuration.
#[derive(Clone, Debug)]
pub struct DiffOptions {
    /// Algorithm selection.
    pub algorithm: DiffAlgorithm,
    /// Number of context lines (`-U<n>`).
    pub context: usize,
    /// Extra context between hunks (`--inter-hunk-context`).
    pub inter_hunk_context: usize,
    /// Emit function context in hunk headers (`-p --function-context` / funcname detection).
    pub function_context: bool,
    /// Treat all files as text (`-a`).
    pub text: bool,
    /// Ignore whitespace changes (`-w` / `--ignore-all-space`).
    pub ignore_all_space: bool,
    /// Ignore whitespace amount (`-b`).
    pub ignore_space_change: bool,
    /// Ignore blank lines (`--ignore-blank-lines`).
    pub ignore_blank_lines: bool,
    /// Ignore case (`-i`).
    pub ignore_case: bool,
    /// Detect renames (`-M`).
    pub detect_renames: bool,
    /// Detect copies (`-C`).
    pub detect_copies: bool,
    /// Rename similarity threshold (percentage).
    pub rename_threshold: u8,
    /// Copy similarity threshold (percentage).
    pub copy_threshold: u8,
    /// Restrict output to matching paths.
    pub pathspec: Option<Pathspec>,
    /// Report unmerged entries instead of failing.
    pub include_unmerged: bool,
}

impl Default for DiffOptions {
    fn default() -> Self {
        DiffOptions {
            algorithm: DiffAlgorithm::Myers,
            context: 3,
            inter_hunk_context: 0,
            function_context: false,
            text: false,
            ignore_all_space: false,
            ignore_space_change: false,
            ignore_blank_lines: false,
            ignore_case: false,
            detect_renames: false,
            detect_copies: false,
            rename_threshold: 50,
            copy_threshold: 50,
            pathspec: None,
            include_unmerged: false,
        }
    }
}

/// Diffs two blob payloads into hunks.
pub fn diff_blobs(_old: &[u8], _new: &[u8], _options: &DiffOptions) -> Result<Vec<Hunk>> {
    Err(Error::Unimplemented("diff_blobs"))
}

/// Diffs two trees (either side may be `None` for "empty tree").
///
/// Must read only object-database data: a tree-to-tree diff must never touch the worktree.
pub fn diff_trees(
    _odb: &Odb,
    _old: Option<&ObjectId>,
    _new: Option<&ObjectId>,
    _options: &DiffOptions,
) -> Result<Vec<DiffFile>> {
    Err(Error::Unimplemented("diff_trees"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_upstream() {
        let o = DiffOptions::default();
        assert_eq!(o.context, 3);
        assert_eq!(o.algorithm, DiffAlgorithm::Myers);
        assert!(!o.detect_renames);
        assert_eq!(o.rename_threshold, 50);
    }

    #[test]
    fn hunk_shape_is_constructible() {
        let h = Hunk {
            old_start: 1,
            old_count: 1,
            new_start: 1,
            new_count: 1,
            funcname: None,
            lines: vec![Line {
                kind: LineKind::Context,
                content: b"x".to_vec(),
            }],
        };
        assert_eq!(h.lines.len(), 1);
    }
}
