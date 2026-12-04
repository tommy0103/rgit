//! Packfile v2 reading: `.idx` v2 index and `.pack` object access with bounded delta chains.

use crate::error::{Error, Result};
use rgit_object::{ObjectId, ObjectKind};
use std::path::{Path, PathBuf};

/// A parsed pack index (`.idx` v2) supporting fanout-accelerated binary search.
///
/// The index keeps only the 256-entry fanout table plus file offsets in memory; object names
/// and CRC32s are read from the mapped/streamed file on demand.
#[derive(Clone, Debug)]
pub struct PackIndex {
    path: PathBuf,
    object_count: u32,
}

impl PackIndex {
    /// Opens and validates the header + trailer of an `.idx` v2 file.
    pub fn open(_path: &Path) -> Result<Self> {
        Err(Error::Unimplemented("PackIndex::open"))
    }

    /// Path of the `.idx` file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Total number of indexed objects.
    pub fn object_count(&self) -> u32 {
        self.object_count
    }

    /// Byte offset of `id` inside the pack, or `None` when absent.
    pub fn offset_of(&self, _id: &ObjectId) -> Result<Option<u64>> {
        Err(Error::Unimplemented("PackIndex::offset_of"))
    }

    /// True when `id` is present.
    pub fn contains(&self, id: &ObjectId) -> Result<bool> {
        Ok(self.offset_of(id)?.is_some())
    }

    /// Object id at index position `n` (0-based, in sorted-name order).
    pub fn id_at(&self, _n: u32) -> Result<ObjectId> {
        Err(Error::Unimplemented("PackIndex::id_at"))
    }

    /// CRC32 recorded for the object at `offset`.
    pub fn crc32_of(&self, _offset: u64) -> Result<u32> {
        Err(Error::Unimplemented("PackIndex::crc32_of"))
    }
}

/// A packfile paired with its index.
#[derive(Clone, Debug)]
pub struct PackFile {
    pack_path: PathBuf,
    index: PackIndex,
}

impl PackFile {
    /// Opens `<pack>.pack` together with `<pack>.idx`.
    pub fn open(_pack_path: &Path) -> Result<Self> {
        Err(Error::Unimplemented("PackFile::open"))
    }

    /// Path of the `.pack` file.
    pub fn pack_path(&self) -> &Path {
        &self.pack_path
    }

    /// Companion index.
    pub fn index(&self) -> &PackIndex {
        &self.index
    }

    /// Number of objects in the pack.
    pub fn object_count(&self) -> u32 {
        self.index.object_count()
    }

    /// Reads the object stored at `offset`, resolving `OFS_DELTA`/`REF_DELTA` chains with a
    /// bounded cache. Only the bytes of the requested chain are read from disk.
    pub fn read_at(&self, _offset: u64) -> Result<(ObjectKind, Vec<u8>)> {
        Err(Error::Unimplemented("PackFile::read_at"))
    }

    /// Reads the object with the given id, if present in this pack.
    pub fn read(&self, id: &ObjectId) -> Result<Option<(ObjectKind, Vec<u8>)>> {
        match self.index.offset_of(id)? {
            Some(off) => Ok(Some(self.read_at(off)?)),
            None => Ok(None),
        }
    }

    /// Reads only the object header (kind + inflated size) at `offset`.
    pub fn read_header_at(&self, _offset: u64) -> Result<(ObjectKind, u64)> {
        Err(Error::Unimplemented("PackFile::read_header_at"))
    }

    /// Iterates every object in pack-offset order.
    pub fn iter(&self) -> PackObjectIter {
        PackObjectIter {
            pack: self.clone(),
            next: 0,
            count: self.object_count(),
        }
    }
}

/// Iterator over pack entries in offset order.
#[derive(Clone, Debug)]
pub struct PackObjectIter {
    pack: PackFile,
    next: u32,
    count: u32,
}

impl Iterator for PackObjectIter {
    type Item = Result<(ObjectId, ObjectKind, Vec<u8>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.count {
            return None;
        }
        let n = self.next;
        self.next += 1;
        Some((|| {
            let id = self.pack.index().id_at(n)?;
            let off = self
                .pack
                .index()
                .offset_of(&id)?
                .ok_or_else(|| Error::Corrupt(format!("index entry {} has no offset", n)))?;
            let (kind, data) = self.pack.read_at(off)?;
            Ok((id, kind, data))
        })())
    }
}
