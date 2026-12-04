//! `git branch` operations.

use crate::error::{Error, Result};
use rgit_object::ObjectId;
use rgit_refs_config::{RefStore, RepoPaths};

/// One branch as reported by `branch --list`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchInfo {
    /// Short name (`main`).
    pub name: String,
    /// Fully-qualified ref name.
    pub refname: String,
    /// Commit the branch points at.
    pub id: ObjectId,
    /// Upstream tracking branch, when configured.
    pub upstream: Option<String>,
    /// True when this is the current branch.
    pub is_head: bool,
}

/// Branch creation/deletion options.
#[derive(Clone, Debug, Default)]
pub struct BranchOptions {
    /// Force creation/move (`-f`).
    pub force: bool,
    /// Create a tracking branch (`-t` / `--track`).
    pub track: bool,
    /// Set upstream explicitly (`-u <ref>`).
    pub upstream: Option<String>,
    /// Create the branch without switching (`branch <name>`), or switch (`checkout -b`).
    pub switch: bool,
    /// Copy the reflog when moving.
    pub copy_reflog: bool,
}

/// Lists branches.
pub fn list_branches(_refs: &RefStore, _pattern: Option<&str>) -> Result<Vec<BranchInfo>> {
    Err(Error::Unimplemented("list_branches"))
}

/// Creates a branch at `target` (defaults to `HEAD`).
pub fn create_branch(
    _repo: &RepoPaths,
    _refs: &RefStore,
    _name: &str,
    _target: Option<ObjectId>,
    _options: &BranchOptions,
) -> Result<()> {
    Err(Error::Unimplemented("create_branch"))
}

/// Deletes a branch (`-D` when `force`).
pub fn delete_branch(_repo: &RepoPaths, _refs: &RefStore, _name: &str, _force: bool) -> Result<()> {
    Err(Error::Unimplemented("delete_branch"))
}
