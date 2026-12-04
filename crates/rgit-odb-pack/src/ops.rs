//! Whole-database operations: `index-pack`, `unpack-objects`, `repack`, `gc`, `prune`, `fsck`.

use crate::error::{Error, Result};
use crate::odb::Odb;
use rgit_object::ObjectId;
use rgit_refs_config::{RefStore, RepoPaths};
use std::path::{Path, PathBuf};

/// Options for `index-pack`.
#[derive(Clone, Debug, Default)]
pub struct IndexPackOptions {
    /// Verify the pack instead of installing it (`--verify`).
    pub verify_only: bool,
    /// Write the pack into `objects/pack` (`--stdin` without a target dir).
    pub install: bool,
    /// Keep the pack file where it is instead of moving it.
    pub keep_pack: bool,
}

/// Options for `unpack-objects`.
#[derive(Clone, Debug, Default)]
pub struct UnpackObjectsOptions {
    /// Write loose objects instead of a pack (`-r` inverts).
    pub dry_run: bool,
    /// Maximum accepted delta chain depth.
    pub max_depth: Option<usize>,
}

/// Options for `repack`.
#[derive(Clone, Debug)]
pub struct RepackOptions {
    /// Repack every reachable object (`-a`).
    pub all: bool,
    /// Delete redundant packs afterwards (`-d`).
    pub delete_redundant: bool,
    /// Pass through to the pack writer.
    pub writer: crate::writer::PackWriterOptions,
    /// Also repack unreachable objects (`-A`/`--unpack-unreachable` handling).
    pub keep_unreachable: bool,
}

impl Default for RepackOptions {
    fn default() -> Self {
        RepackOptions {
            all: false,
            delete_redundant: false,
            writer: crate::writer::PackWriterOptions::default(),
            keep_unreachable: false,
        }
    }
}

/// Options for `gc`.
#[derive(Clone, Debug, Default)]
pub struct GcOptions {
    /// Aggressive repacking (`--aggressive`).
    pub aggressive: bool,
    /// Prune unreachable objects older than this many seconds (`--prune=<n>`).
    pub prune_expire: Option<u64>,
    /// Do not prune at all.
    pub no_prune: bool,
}

/// Options for `prune`.
#[derive(Clone, Debug, Default)]
pub struct PruneOptions {
    /// Only report what would be removed (`-n`).
    pub dry_run: bool,
    /// Remove objects older than this many seconds.
    pub expire: Option<u64>,
    /// Extra object ids to treat as roots.
    pub extra_roots: Vec<ObjectId>,
}

/// Options for `fsck`.
#[derive(Clone, Debug, Default)]
pub struct FsckOptions {
    /// Check every object, not just reachable ones (`--full`).
    pub full: bool,
    /// Enable strict mode (`--strict`).
    pub strict: bool,
    /// Report unreachable objects (`--unreachable`).
    pub unreachable: bool,
    /// Suppress progress output.
    pub quiet: bool,
}

/// Result of an `fsck` run.
#[derive(Clone, Debug, Default)]
pub struct FsckReport {
    /// Human-readable problems; empty means the database is clean.
    pub problems: Vec<String>,
    /// Number of objects checked.
    pub checked: u64,
}

impl FsckReport {
    /// True when no problems were found.
    pub fn is_clean(&self) -> bool {
        self.problems.is_empty()
    }
}

/// Validates a `.pack` file (optionally installing it and writing its `.idx`).
pub fn index_pack(_pack_path: &Path, _options: &IndexPackOptions) -> Result<PathBuf> {
    Err(Error::Unimplemented("index_pack"))
}

/// Reads a pack stream and writes its objects out (loose by default).
pub fn unpack_objects(_odb: &Odb, _pack_path: &Path, _options: &UnpackObjectsOptions) -> Result<u32> {
    Err(Error::Unimplemented("unpack_objects"))
}

/// Repacks objects into a new pack, optionally deleting redundant packs.
pub fn repack(_repo: &RepoPaths, _odb: &Odb, _refs: &RefStore, _options: &RepackOptions) -> Result<Vec<PathBuf>> {
    Err(Error::Unimplemented("repack"))
}

/// Runs repack + prune + reflog expiry.
pub fn gc(_repo: &RepoPaths, _odb: &Odb, _refs: &RefStore, _options: &GcOptions) -> Result<()> {
    Err(Error::Unimplemented("gc"))
}

/// Removes unreachable loose objects.
pub fn prune(_repo: &RepoPaths, _odb: &Odb, _refs: &RefStore, _options: &PruneOptions) -> Result<Vec<ObjectId>> {
    Err(Error::Unimplemented("prune"))
}

/// Validates object connectivity and formatting.
pub fn fsck(_repo: &RepoPaths, _odb: &Odb, _refs: &RefStore, _options: &FsckOptions) -> Result<FsckReport> {
    Err(Error::Unimplemented("fsck"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_report_has_no_problems() {
        let r = FsckReport::default();
        assert!(r.is_clean());
        assert_eq!(r.checked, 0);
    }

    #[test]
    fn repack_defaults_do_not_delete() {
        let o = RepackOptions::default();
        assert!(!o.all && !o.delete_redundant && !o.keep_unreachable);
    }
}
