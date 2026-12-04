//! Patch parsing and application (`git apply`).

use crate::error::{Error, Result};
use rgit_object::ObjectId;
use std::path::{Path, PathBuf};

/// One parsed patch (a single `diff --git` / `---`/`+++` file section).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Patch {
    /// Old path as written in the patch (`None` for creation).
    pub old_path: Option<Vec<u8>>,
    /// New path as written in the patch (`None` for deletion).
    pub new_path: Option<Vec<u8>>,
    /// Old mode, when the patch declares one.
    pub old_mode: Option<u32>,
    /// New mode, when the patch declares one.
    pub new_mode: Option<u32>,
    /// Old blob id from the `index` line.
    pub old_id: Option<ObjectId>,
    /// New blob id from the `index` line.
    pub new_id: Option<ObjectId>,
    /// True when the patch is a pure rename with no content change.
    pub rename_only: bool,
    /// True when the patch carries binary content (`GIT binary patch` / `Binary files ...`).
    pub binary: bool,
    /// Raw unified-diff hunks.
    pub hunks: Vec<crate::diff::Hunk>,
}

/// Options controlling patch application.
#[derive(Clone, Debug, Default)]
pub struct ApplyOptions {
    /// Only check whether the patch applies (`--check`).
    pub check_only: bool,
    /// Apply to the index instead of the worktree (`--cached`).
    pub cached: bool,
    /// Apply to both worktree and index (`--index`).
    pub index: bool,
    /// Allow fuzzy line matching (`-C<n>` / default fuzz).
    pub fuzz: usize,
    /// Ignore whitespace when matching context (`--ignore-whitespace`).
    pub ignore_whitespace: bool,
    /// Strip `n` leading path components (`-p<n>`).
    pub strip: usize,
    /// Directory to apply inside (`--directory`).
    pub directory: Option<PathBuf>,
    /// Apply in reverse (`-R`).
    pub reverse: bool,
    /// Reject instead of writing `.rej` files (`--reject` inverts).
    pub reject: bool,
}

/// An index mutation produced by applying a patch with `--index` / `--cached`.
///
/// The revision/diff layer never writes the index itself; the caller (index crate or CLI)
/// applies these updates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexUpdate {
    /// Repository-relative path.
    pub path: Vec<u8>,
    /// New mode, when changed.
    pub mode: Option<u32>,
    /// New blob id, when content changed.
    pub id: Option<ObjectId>,
    /// True when the path must be removed from the index.
    pub remove: bool,
}

/// Outcome of applying patches.
#[derive(Clone, Debug, Default)]
pub struct ApplyResult {
    /// Paths successfully applied.
    pub applied: Vec<PathBuf>,
    /// Index updates the caller must commit (empty unless `--index`/`--cached`).
    pub index_updates: Vec<IndexUpdate>,
    /// Paths that failed to apply, with rejection details.
    pub rejected: Vec<(PathBuf, String)>,
}

impl ApplyResult {
    /// True when every patch applied cleanly.
    pub fn is_clean(&self) -> bool {
        self.rejected.is_empty()
    }
}

/// Parses a unified diff (possibly containing several file sections).
pub fn parse_patch(_text: &[u8]) -> Result<Vec<Patch>> {
    Err(Error::Unimplemented("parse_patch"))
}

/// Applies `patches` to `work_tree`, returning the mutations performed.
pub fn apply_patch(
    _work_tree: &Path,
    _patches: &[Patch],
    _options: &ApplyOptions,
) -> Result<ApplyResult> {
    Err(Error::Unimplemented("apply_patch"))
}
