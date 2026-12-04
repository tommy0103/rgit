//! Content search (`grep`).

use crate::error::{Error, Result};
use rgit_object::ObjectId;

/// Grep configuration.
#[derive(Clone, Debug, Default)]
pub struct GrepOptions {
    /// Fixed-string matching (`-F`).
    pub fixed_strings: bool,
    /// Case-insensitive matching (`-i`).
    pub ignore_case: bool,
    /// Invert match (`-v`).
    pub invert: bool,
    /// Match whole words only (`-w`).
    pub word_regexp: bool,
    /// Print line numbers (`-n`).
    pub line_numbers: bool,
    /// Treat binary files as text (`-a`).
    pub text: bool,
    /// Maximum matches per file.
    pub max_count: Option<usize>,
}

/// One matching line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrepMatch {
    /// Path (or `<tree>:<path>` for tree searches).
    pub path: String,
    /// 1-based line number.
    pub line_number: usize,
    /// Matching line content without the trailing newline.
    pub line: Vec<u8>,
}

/// Searches `blobs` (path, object id pairs) for `pattern`.
pub fn grep_blobs(
    _odb: &rgit_odb_pack::Odb,
    _blobs: &[(String, ObjectId)],
    _pattern: &str,
    _options: &GrepOptions,
) -> Result<Vec<GrepMatch>> {
    Err(Error::Unimplemented("grep_blobs"))
}
