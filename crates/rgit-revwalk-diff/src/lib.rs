//! Revision parsing and walking, merge bases, diff engines (Myers/Patience/Histogram), rename
//! and copy detection, blame, grep, patch application, bisect and pretty-printing.
//!
//! Hidden invariants:
//! - Revision walking is **lazy**: commits are pulled from the object database through a
//!   bounded priority queue so `log -n 200` on a 120k-commit DAG never walks the whole history
//!   and never reads more than a few MiB of pack data.
//! - `merge-base` handles criss-cross histories by constructing virtual merge bases.
//! - The diff engines must reproduce upstream hunk splitting and `--function-context` /
//!   `--inter-hunk-context` behaviour byte-for-byte.
//! - This crate never mutates the index; index access happens through [`indexview::IndexView`]
//!   (implemented by the index crate) and patch application returns index updates instead of
//!   writing them.

#![forbid(unsafe_code)]
#![allow(dead_code)]

pub mod apply;
pub mod bisect;
pub mod blame;
pub mod diff;
pub mod error;
pub mod grep;
pub mod indexview;
pub mod mergebase;
pub mod pretty;
pub mod rename;
pub mod revparse;
pub mod walk;

pub use apply::{apply_patch, parse_patch, ApplyOptions, ApplyResult, IndexUpdate, Patch};
pub use bisect::{Bisect, BisectState};
pub use blame::{blame, BlameLine, BlameOptions, BlameResult};
pub use diff::{
    diff_blobs, diff_trees, DiffAlgorithm, DiffFile, DiffOptions, DiffStatus, Hunk, Line,
    LineKind,
};
pub use error::{Error, Result};
pub use grep::{grep_blobs, GrepMatch, GrepOptions};
pub use indexview::{IndexEntryView, IndexView};
pub use mergebase::{merge_base, merge_base_all, merge_base_octopus};
pub use pretty::{format_commit, PrettyOptions};
pub use rename::{detect_renames, RenameOptions};
pub use revparse::{parse_revision, RevSpec};
pub use walk::{Order, RevWalk};
