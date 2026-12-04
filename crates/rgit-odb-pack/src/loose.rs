//! Loose object storage (`objects/xx/yyyy...`).

use crate::error::{Error, Result};
use rgit_object::{ObjectId, ObjectKind};
use std::path::{Path, PathBuf};

/// The loose object store rooted at `<git-dir>/objects`.
#[derive(Clone, Debug)]
pub struct LooseStore {
    root: PathBuf,
}

impl LooseStore {
    /// Opens (does not create) a loose object store.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        LooseStore { root: root.into() }
    }

    /// Root directory (`.../objects`).
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Path of the loose file for `id` (`objects/ab/cdef...`).
    pub fn path_for(&self, id: &ObjectId) -> PathBuf {
        let hex = id.to_hex();
        self.root.join(&hex[..2]).join(&hex[2..])
    }

    /// True when a loose file exists for `id`.
    pub fn exists(&self, id: &ObjectId) -> bool {
        self.path_for(id).is_file()
    }

    /// Reads and inflates a loose object, returning its kind and payload.
    pub fn read(&self, _id: &ObjectId) -> Result<Option<(ObjectKind, Vec<u8>)>> {
        Err(Error::Unimplemented("LooseStore::read"))
    }

    /// Writes a loose object (idempotent when the object already exists).
    pub fn write(&self, _kind: ObjectKind, _payload: &[u8]) -> Result<ObjectId> {
        Err(Error::Unimplemented("LooseStore::write"))
    }

    /// Visits every loose object id in the store.
    pub fn for_each_id(&self, _visit: &mut dyn FnMut(ObjectId) -> Result<()>) -> Result<()> {
        Err(Error::Unimplemented("LooseStore::for_each_id"))
    }

    /// Removes the loose file for `id` if present.
    pub fn remove(&self, _id: &ObjectId) -> Result<bool> {
        Err(Error::Unimplemented("LooseStore::remove"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fanout_path_layout() {
        let store = LooseStore::new("/tmp/objects");
        let id = ObjectId::from_hex("0123456789abcdef0123456789abcdef01234567").expect("hex");
        assert_eq!(
            store.path_for(&id),
            PathBuf::from("/tmp/objects/01/23456789abcdef0123456789abcdef01234567")
        );
        assert_eq!(store.root(), Path::new("/tmp/objects"));
        assert!(!store.exists(&id));
    }
}
