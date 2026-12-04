//! Three-way `ort` merge engine (including virtual merge bases for criss-cross histories),
//! conflict representation, the sequencer state machine (`cherry-pick`, `revert`, `rebase`,
//! including interactive todo/autosquash/onto), plus `reset`, `branch`, `tag` and `stash`.
//!
//! Hidden invariants:
//! - Merge bases are computed with the recursive/ort strategy: multiple bases are merged into
//!   a virtual base, so criss-cross histories resolve like upstream.
//! - Directory/file conflicts, rename/rename and rename/delete conflicts must produce the same
//!   conflict stages (`1`/`2`/`3`), conflict markers (including `diff3` style) and messages as
//!   upstream, because tests assert on them byte-for-byte.
//! - The sequencer persists its todo list and `HEAD`/`ORIG_HEAD` bookkeeping under
//!   `.git/sequencer`, `.git/rebase-merge` or `.git/rebase-apply`, and `--abort`/`--quit`
//!   restore the pre-operation state exactly.

#![forbid(unsafe_code)]
#![allow(dead_code)]

pub mod branch;
pub mod conflict;
pub mod error;
pub mod merge;
pub mod rebase;
pub mod reset;
pub mod sequencer;
pub mod stash;
pub mod tag;

pub use branch::{create_branch, delete_branch, list_branches, BranchInfo, BranchOptions};
pub use conflict::{ConflictKind, ConflictPath};
pub use error::{Error, Result};
pub use merge::{
    find_merge_bases, merge_commits, merge_trees, MergeOptions, MergeResult, MergeStatus,
};
pub use rebase::{rebase, RebaseOptions, RebaseResult};
pub use reset::{reset, ResetKind, ResetOptions};
pub use sequencer::{Sequencer, TodoCommand, TodoItem};
pub use stash::{stash_apply, stash_drop, stash_list, stash_pop, stash_push, StashEntry};
pub use tag::{create_tag, delete_tag, list_tags, TagInfo, TagOptions};
