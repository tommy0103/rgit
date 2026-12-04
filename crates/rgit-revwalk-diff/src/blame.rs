//! `blame` / `annotate`.

use crate::error::{Error, Result};
use rgit_object::{ObjectId, Signature};
use rgit_odb_pack::Odb;
use rgit_refs_config::RepoPaths;
use std::path::Path;

/// Blame configuration.
#[derive(Clone, Debug, Default)]
pub struct BlameOptions {
    /// Restrict to a 1-based inclusive line range (`-L`).
    pub line_range: Option<(usize, usize)>,
    /// Follow renames across history (`-M`).
    pub follow_renames: bool,
    /// Detect copies (`-C`).
    pub detect_copies: bool,
    /// Commits whose changes must be ignored (`--ignore-rev`).
    pub ignore_revs: Vec<ObjectId>,
    /// Ignore whitespace-only changes (`-w`).
    pub ignore_whitespace: bool,
    /// Reverse blame direction (`--reverse`).
    pub reverse: bool,
}

/// One blamed line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlameLine {
    /// Commit that introduced the line.
    pub commit: ObjectId,
    /// 1-based line number in the blamed file.
    pub line_number: usize,
    /// 1-based line number in the originating commit's file.
    pub original_line_number: usize,
    /// Path the line came from in the originating commit.
    pub original_path: Vec<u8>,
    /// Author of the originating commit.
    pub author: Signature,
    /// Committer of the originating commit.
    pub committer: Signature,
    /// Commit summary.
    pub summary: String,
    /// Line content without the trailing newline.
    pub content: Vec<u8>,
}

/// Result of a blame run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BlameResult {
    /// Blamed lines in file order.
    pub lines: Vec<BlameLine>,
}

/// Blames `path` (repository-relative) as of `rev` (or the worktree file when `rev` is `None`).
pub fn blame(
    _odb: &Odb,
    _repo: &RepoPaths,
    _path: &Path,
    _rev: Option<&ObjectId>,
    _options: &BlameOptions,
) -> Result<BlameResult> {
    Err(Error::Unimplemented("blame"))
}
