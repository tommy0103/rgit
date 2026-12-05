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

pub use apply::{
    apply_patch, apply_patch_with_index, parse_patch, ApplyOptions, ApplyResult, IndexUpdate,
    Patch, ThreeWayHook,
};
pub use bisect::{Bisect, BisectState, BisectStep};
pub use blame::{
    blame, blame_detailed, blame_range_detailed, format_blame_porcelain, format_line_porcelain,
    format_porcelain, BlameCommitMeta, BlameLine, BlameOptions, BlameResult, DetailedBlameResult,
};
pub use diff::{
    diff_blobs, diff_tree_to_index, diff_trees, diff_trees_with_rename_options, format_numstat,
    format_raw, format_raw_with_abbrev, format_rename_path, format_shortstat, format_stat,
    format_stat_width, format_unified, format_unified_with_abbrev, is_binary_blob, DiffAlgorithm,
    DiffFile, DiffOptions, DiffStatus, Hunk, Line, LineKind,
};
pub use error::{Error, Result};
pub use grep::{grep_blobs, grep_bytes, GrepMatch, GrepOptions};
pub use indexview::{IndexEntryView, IndexView};
pub use mergebase::{
    fork_point, independent, is_ancestor, merge_base, merge_base_all, merge_base_octopus,
    merge_bases_many, synthesize_virtual_base_tree, virtual_merge_base_tree, VirtualMergeBase,
};
pub use pretty::{
    format_commit, format_commit_with_context, format_relative_date, format_tag,
    format_tag_with_context, format_timestamp, timestamp_to_civil, CivilDateTime, PrettyContext,
    PrettyOptions,
};
pub use rename::{
    detect_renames, detect_renames_with_odb, similarity_score, RenameOptions, UnmodifiedSource,
};
pub use revparse::{
    parse_revision, parse_revision_with_index, parse_revisions_batch, parse_revisions_stdin, peel,
    peel_to_non_tag, resolve_single_object, RevSpec,
};
pub use walk::{Order, RevWalk};
