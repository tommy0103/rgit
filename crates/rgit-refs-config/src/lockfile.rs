//! The `.lock` file protocol used for atomic ref/index/config updates.

use crate::error::{Error, Result};
use std::path::{Path, PathBuf};

/// An exclusive lock held on `<path>.lock`.
///
/// The lock file is created with `O_EXCL` semantics; `commit` fsyncs and renames it over the
/// target, `rollback` (or dropping without committing) removes it.
#[derive(Debug)]
pub struct LockFile {
    target: PathBuf,
    lock_path: PathBuf,
    file: Option<std::fs::File>,
    committed: bool,
}

impl LockFile {
    /// Attempts to acquire `<path>.lock`.
    pub fn acquire(_path: &Path) -> Result<Self> {
        Err(Error::Unimplemented("LockFile::acquire"))
    }

    /// Path being protected.
    pub fn target(&self) -> &Path {
        &self.target
    }

    /// Path of the lock file itself.
    pub fn lock_path(&self) -> &Path {
        &self.lock_path
    }

    /// Appends bytes to the lock file.
    pub fn write_all(&mut self, _data: &[u8]) -> Result<()> {
        Err(Error::Unimplemented("LockFile::write_all"))
    }

    /// Flushes, fsyncs and renames the lock file over the target.
    pub fn commit(mut self) -> Result<()> {
        self.committed = true;
        Err(Error::Unimplemented("LockFile::commit"))
    }

    /// Explicitly discards the lock file.
    pub fn rollback(mut self) {
        self.file = None;
        let _ = std::fs::remove_file(&self.lock_path);
    }
}

impl Drop for LockFile {
    fn drop(&mut self) {
        if !self.committed {
            if let Some(f) = self.file.take() {
                drop(f);
                let _ = std::fs::remove_file(&self.lock_path);
            }
        }
    }
}
