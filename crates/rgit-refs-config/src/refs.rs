//! Reference storage: loose refs, `packed-refs`, symbolic refs, reflogs and atomic updates.

use crate::error::{Error, Result};
use crate::lockfile::LockFile;
use crate::refname::RefName;
use crate::repo::RepoPaths;
use rgit_object::{ObjectId, Signature};

/// The value a reference currently holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RefValue {
    /// A direct object id.
    Direct(ObjectId),
    /// A symbolic reference (`ref: refs/heads/main`).
    Symbolic(String),
}

/// One entry from a reference listing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefEntry {
    name: RefName,
    value: RefValue,
    peeled: Option<ObjectId>,
}

impl RefEntry {
    /// Builds a listing entry.
    pub fn new(name: RefName, value: RefValue, peeled: Option<ObjectId>) -> Self {
        RefEntry { name, value, peeled }
    }

    /// Fully-qualified name.
    pub fn name(&self) -> &RefName {
        &self.name
    }

    /// Stored value (direct or symbolic).
    pub fn value(&self) -> &RefValue {
        &self.value
    }

    /// Peeled id from `packed-refs` (`^<oid>` line), when present.
    pub fn peeled(&self) -> Option<&ObjectId> {
        self.peeled.as_ref()
    }
}

/// One reflog line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReflogEntry {
    old: ObjectId,
    new: ObjectId,
    who: Signature,
    message: String,
}

impl ReflogEntry {
    /// Builds a reflog entry.
    pub fn new(old: ObjectId, new: ObjectId, who: Signature, message: impl Into<String>) -> Self {
        ReflogEntry {
            old,
            new,
            who,
            message: message.into(),
        }
    }

    /// Previous value (all-zero id for creation).
    pub fn old(&self) -> &ObjectId {
        &self.old
    }

    /// New value.
    pub fn new_id(&self) -> &ObjectId {
        &self.new
    }

    /// Who performed the update.
    pub fn who(&self) -> &Signature {
        &self.who
    }

    /// Free-form message (may be empty).
    pub fn message(&self) -> &str {
        &self.message
    }
}

/// Interpreted `HEAD`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Head {
    /// `HEAD` points at an unborn branch.
    Unborn {
        /// Branch name `HEAD` refers to.
        refname: String,
    },
    /// `HEAD` is attached to a branch that resolves to an id.
    Attached {
        /// Branch name.
        refname: String,
        /// Commit id.
        id: ObjectId,
    },
    /// `HEAD` holds a detached commit id.
    Detached {
        /// Commit id.
        id: ObjectId,
    },
}

impl Head {
    /// Commit id when `HEAD` resolves to one.
    pub fn id(&self) -> Option<ObjectId> {
        match self {
            Head::Unborn { .. } => None,
            Head::Attached { id, .. } | Head::Detached { id } => Some(*id),
        }
    }

    /// Branch name when `HEAD` is attached or unborn.
    pub fn refname(&self) -> Option<&str> {
        match self {
            Head::Unborn { refname } | Head::Attached { refname, .. } => Some(refname),
            Head::Detached { .. } => None,
        }
    }
}

/// Options for `pack-refs`.
#[derive(Clone, Debug, Default)]
pub struct PackRefsOptions {
    /// Pack everything (`--all`), including `refs/remotes` and `refs/tags`.
    pub all: bool,
    /// Also prune reflogs of deleted refs (`--prune`).
    pub prune: bool,
    /// Keep unreachable loose refs (`--no-prune` inverse).
    pub keep_unreachable: bool,
}

/// Reference database for one repository (or one linked worktree plus its common dir).
#[derive(Debug)]
pub struct RefStore {
    git_dir: std::path::PathBuf,
    common_dir: std::path::PathBuf,
}

impl RefStore {
    /// Opens the ref store for `repo`.
    pub fn open(repo: &RepoPaths) -> Result<Self> {
        Ok(RefStore {
            git_dir: repo.git_dir().to_path_buf(),
            common_dir: repo.common_dir().to_path_buf(),
        })
    }

    /// Per-worktree administrative directory.
    pub fn git_dir(&self) -> &std::path::Path {
        &self.git_dir
    }

    /// Shared administrative directory.
    pub fn common_dir(&self) -> &std::path::Path {
        &self.common_dir
    }

    /// Reads the raw stored value of `name` without following symbolic refs.
    pub fn read(&self, _name: &str) -> Result<Option<RefValue>> {
        Err(Error::Unimplemented("RefStore::read"))
    }

    /// Resolves `name` to an object id, following symbolic refs (no peeling).
    pub fn resolve(&self, _name: &str) -> Result<Option<ObjectId>> {
        Err(Error::Unimplemented("RefStore::resolve"))
    }

    /// Resolves a symbolic chain to its final non-symbolic reference name.
    pub fn resolve_symbolic(&self, _name: &str) -> Result<Option<RefName>> {
        Err(Error::Unimplemented("RefStore::resolve_symbolic"))
    }

    /// Interprets `HEAD`.
    pub fn read_head(&self) -> Result<Head> {
        Err(Error::Unimplemented("RefStore::read_head"))
    }

    /// Lists references under `prefix` (`""` for everything), sorted by name.
    pub fn list(&self, _prefix: &str) -> Result<Vec<RefEntry>> {
        Err(Error::Unimplemented("RefStore::list"))
    }

    /// Atomically updates `name` to `new`, optionally requiring `expected` as the old value.
    pub fn update(
        &self,
        _name: &RefName,
        _new: &ObjectId,
        _expected: Option<&ObjectId>,
        _log_message: Option<&str>,
    ) -> Result<()> {
        Err(Error::Unimplemented("RefStore::update"))
    }

    /// Atomically deletes `name`, optionally requiring `expected` as the old value.
    pub fn delete(&self, _name: &RefName, _expected: Option<&ObjectId>) -> Result<()> {
        Err(Error::Unimplemented("RefStore::delete"))
    }

    /// Makes `name` a symbolic reference to `target`.
    pub fn set_symbolic(&self, _name: &RefName, _target: &str, _log_message: Option<&str>) -> Result<()> {
        Err(Error::Unimplemented("RefStore::set_symbolic"))
    }

    /// Appends a reflog entry for `name`.
    pub fn append_reflog(
        &self,
        _name: &str,
        _old: &ObjectId,
        _new: &ObjectId,
        _who: &Signature,
        _message: &str,
    ) -> Result<()> {
        Err(Error::Unimplemented("RefStore::append_reflog"))
    }

    /// Reads the reflog of `name`, oldest first.
    pub fn reflog(&self, _name: &str) -> Result<Vec<ReflogEntry>> {
        Err(Error::Unimplemented("RefStore::reflog"))
    }

    /// True when a reflog exists for `name`.
    pub fn reflog_exists(&self, _name: &str) -> bool {
        false
    }

    /// Removes the reflog of `name`.
    pub fn delete_reflog(&self, _name: &str) -> Result<()> {
        Err(Error::Unimplemented("RefStore::delete_reflog"))
    }

    /// Rewrites `packed-refs` from loose refs according to `opts`.
    pub fn pack_refs(&self, _opts: &PackRefsOptions) -> Result<()> {
        Err(Error::Unimplemented("RefStore::pack_refs"))
    }

    /// Acquires the lock file protecting `name`.
    pub fn lock(&self, _name: &RefName) -> Result<LockFile> {
        Err(Error::Unimplemented("RefStore::lock"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_accessors() {
        let id = ObjectId::from_bytes([3u8; 20]);
        assert_eq!(Head::Detached { id }.id(), Some(id));
        assert_eq!(Head::Detached { id }.refname(), None);
        let attached = Head::Attached {
            refname: "refs/heads/main".into(),
            id,
        };
        assert_eq!(attached.id(), Some(id));
        assert_eq!(attached.refname(), Some("refs/heads/main"));
        assert_eq!(Head::Unborn { refname: "refs/heads/main".into() }.id(), None);
    }
}
