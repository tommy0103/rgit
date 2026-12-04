//! The unified object database facade used by every higher layer.

use crate::error::{Error, Result};
use crate::loose::LooseStore;
use crate::pack::PackFile;
use rgit_object::{ObjectId, ObjectKind};
use rgit_refs_config::RepoPaths;
use std::path::{Path, PathBuf};

/// Where an object was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectSource {
    /// Loose file under `objects/xx/...`.
    Loose,
    /// Packfile entry.
    Pack,
    /// Reconstructed from an alternate object store.
    Alternate,
}

/// A fully inflated object: kind plus payload bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectData {
    kind: ObjectKind,
    data: Vec<u8>,
}

impl ObjectData {
    /// Wraps kind + payload.
    pub fn new(kind: ObjectKind, data: Vec<u8>) -> Self {
        ObjectData { kind, data }
    }

    /// Object kind.
    pub fn kind(&self) -> ObjectKind {
        self.kind
    }

    /// Payload bytes (no object header).
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Consumes and returns the payload.
    pub fn into_data(self) -> Vec<u8> {
        self.data
    }

    /// Payload length.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// True when the payload is empty.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

/// Object database: loose objects plus every discovered pack, with bounded caches.
#[derive(Debug)]
pub struct Odb {
    objects_dir: PathBuf,
    loose: LooseStore,
    packs: Vec<PackFile>,
}

impl Odb {
    /// Opens the object database rooted at `objects_dir` (no packs loaded yet).
    pub fn open(objects_dir: impl Into<PathBuf>) -> Result<Self> {
        let objects_dir = objects_dir.into();
        let loose = LooseStore::new(objects_dir.clone());
        Ok(Odb {
            objects_dir,
            loose,
            packs: Vec::new(),
        })
    }

    /// Opens the object database for a discovered repository, honouring `objects` /
    /// `objects/info/alternates` configuration supplied by the caller.
    pub fn open_repo(repo: &RepoPaths) -> Result<Self> {
        Odb::open(repo.object_dir())
    }

    /// Root objects directory.
    pub fn objects_dir(&self) -> &Path {
        &self.objects_dir
    }

    /// Loose store accessor.
    pub fn loose(&self) -> &LooseStore {
        &self.loose
    }

    /// Currently loaded packs.
    pub fn packs(&self) -> &[PackFile] {
        &self.packs
    }

    /// Rescans `objects/pack` for new or removed packs.
    pub fn refresh(&mut self) -> Result<()> {
        Err(Error::Unimplemented("Odb::refresh"))
    }

    /// Reads an object, or `None` when absent.
    pub fn read(&self, _id: &ObjectId) -> Result<Option<ObjectData>> {
        Err(Error::Unimplemented("Odb::read"))
    }

    /// Reads only kind + size, avoiding full inflation where possible.
    pub fn read_header(&self, _id: &ObjectId) -> Result<Option<(ObjectKind, u64)>> {
        Err(Error::Unimplemented("Odb::read_header"))
    }

    /// True when the object exists (loose or packed).
    pub fn exists(&self, _id: &ObjectId) -> Result<bool> {
        Err(Error::Unimplemented("Odb::exists"))
    }

    /// Writes an object as a loose file and returns its id.
    pub fn write(&self, _kind: ObjectKind, _payload: &[u8]) -> Result<ObjectId> {
        Err(Error::Unimplemented("Odb::write"))
    }

    /// Visits every object id known to the database (loose + packed).
    pub fn for_each_id(&self, _visit: &mut dyn FnMut(ObjectId) -> Result<()>) -> Result<()> {
        Err(Error::Unimplemented("Odb::for_each_id"))
    }

    /// Visits every object id reachable from `tips` (commit/tree/blob/tag closure).
    pub fn for_each_reachable(
        &self,
        _tips: &[ObjectId],
        _visit: &mut dyn FnMut(ObjectId, ObjectKind) -> Result<()>,
    ) -> Result<()> {
        Err(Error::Unimplemented("Odb::for_each_reachable"))
    }
}
