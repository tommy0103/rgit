//! `.git/index` v2 parsing/writing, the stat cache with racy-Git handling, index extensions
//! (`CACHE_TREE`, `REUC`, `UNTR`, `FSMONITOR` pass-through), and every worktree-facing
//! operation (`update-index`, `read-tree`, `ls-files`, `checkout`/`switch`/`restore`, `add`,
//! `rm`, `mv`, `clean`, `status`, linked `worktree`).
//!
//! Hidden invariants:
//! - **Zero redundant reads.** When the cached `lstat` data matches the worktree, `status`
//!   must not read a single byte of any worktree file and must not open any loose object; it
//!   decides cleanliness from `lstat` metadata plus a `HEAD`-tree comparison.
//! - Under `--no-optional-locks` (and whenever nothing changed) the index file must not be
//!   rewritten.
//! - Index writes are atomic (lock file + rename) and preserve unknown extensions verbatim.
//! - Racy entries (index timestamp >= index file mtime) must be re-validated by content hash
//!   only for those entries, never for the whole index.

#![forbid(unsafe_code)]
#![allow(dead_code)]

pub mod cache_tree;
pub mod entry;
pub mod error;
pub mod index;
pub mod ops;
pub mod status;
pub mod worktree;

pub use cache_tree::CacheTree;
pub use entry::{EntryFlags, IndexEntry, StatData};
pub use error::{Error, Result};
pub use index::{Index, IndexWriteOptions, ReadTreeOptions, RefreshOptions, RefreshReport};
pub use ops::{
    add_paths, clean_paths, ls_files, move_paths, read_tree_into, read_tree_into_worktree,
    remove_paths, update_index_entries, AddOptions, CleanOptions, LsFilesOptions, MoveOptions,
    RemoveOptions, UpdateIndexOptions,
};
pub use status::{
    quote_porcelain_path, status, StatusEntry, StatusOptions, StatusReport, StatusState,
};
pub use worktree::{
    checkout_index, checkout_tree, restore_paths, update_head, CheckoutIndexOptions,
    CheckoutTreeOptions, CheckoutTreeReport, ConflictSide, HeadTarget, RestoreOptions,
    RestoreReport, WorktreeAddOptions, WorktreeInfo, WorktreeList, WorktreeOps,
    WorktreeRemoveOptions,
};
