//! The `.lock` file protocol used for atomic ref/index/config updates.

use crate::error::{Error, Result};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

/// An exclusive lock held on `<path>.lock`.
///
/// The lock file is created with `O_CREAT | O_EXCL` semantics so a stale lock is never
/// silently stolen; `commit` flushes, fsyncs, and atomically renames it over the target;
/// `rollback` (or dropping without committing) removes the `.lock` file.
#[derive(Debug)]
pub struct LockFile {
    target: PathBuf,
    lock_path: PathBuf,
    file: Option<File>,
    committed: bool,
}

impl LockFile {
    /// Computes `<path>.lock` by appending `.lock` to the target's OS string representation.
    pub fn lock_path_for(path: &Path) -> PathBuf {
        let mut os = path.as_os_str().to_os_string();
        os.push(".lock");
        PathBuf::from(os)
    }

    /// Attempts to acquire `<path>.lock` exclusively.
    ///
    /// Returns [`Error::LockContention`] if the lock file already exists (stale locks are
    /// never stolen). Parent directories of `<path>` are created if needed.
    pub fn acquire(path: &Path) -> Result<Self> {
        let lock_path = Self::lock_path_for(path);
        if let Some(parent) = lock_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(file) => Ok(LockFile {
                target: path.to_path_buf(),
                lock_path,
                file: Some(file),
                committed: false,
            }),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                Err(Error::LockContention(lock_path.display().to_string()))
            }
            Err(e) => Err(Error::Io(e)),
        }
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
    pub fn write_all(&mut self, data: &[u8]) -> Result<()> {
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| Error::LockContention(self.lock_path.display().to_string()))?;
        file.write_all(data)?;
        Ok(())
    }

    /// Flushes and fsyncs the underlying file without renaming yet (useful for multi-lock
    /// transactions).
    pub fn sync(&mut self) -> Result<()> {
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| Error::LockContention(self.lock_path.display().to_string()))?;
        file.flush()?;
        file.sync_all()?;
        Ok(())
    }

    /// Flushes, fsyncs, and atomically renames the lock file over the target.
    pub fn commit(mut self) -> Result<()> {
        if let Some(mut file) = self.file.take() {
            file.flush()?;
            file.sync_all()?;
            drop(file);
            if let Err(e) = fs::rename(&self.lock_path, &self.target) {
                let _ = fs::remove_file(&self.lock_path);
                self.committed = true;
                return Err(Error::Io(e));
            }
            self.committed = true;
            Ok(())
        } else {
            Err(Error::LockContention(self.lock_path.display().to_string()))
        }
    }

    /// Explicitly discards the lock file.
    pub fn rollback(mut self) {
        self.file = None;
        self.committed = true;
        let _ = fs::remove_file(&self.lock_path);
    }
}

impl Write for LockFile {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let file = self.file.as_mut().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::BrokenPipe, "lock file closed")
        })?;
        file.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        let file = self.file.as_mut().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::BrokenPipe, "lock file closed")
        })?;
        file.flush()
    }
}

impl Drop for LockFile {
    fn drop(&mut self) {
        if !self.committed {
            self.file = None;
            let _ = fs::remove_file(&self.lock_path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit-lockfile-test-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn acquire_write_commit_replaces_target_atomically() {
        let dir = temp_dir("commit");
        let target = dir.join("nested").join("config");
        let mut lock = LockFile::acquire(&target).expect("acquire");
        assert!(lock.lock_path().exists());
        assert!(!target.exists());
        lock.write_all(b"[core]\n\tbare = false\n").expect("write");
        lock.commit().expect("commit");
        assert!(!LockFile::lock_path_for(&target).exists());
        assert_eq!(
            fs::read_to_string(&target).expect("read"),
            "[core]\n\tbare = false\n"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_lock_is_never_stolen() {
        let dir = temp_dir("stale");
        let target = dir.join("HEAD");
        let lock_path = LockFile::lock_path_for(&target);
        fs::write(&lock_path, b"stale").expect("create stale");

        let err = LockFile::acquire(&target).expect_err("must refuse stale lock");
        assert!(matches!(err, Error::LockContention(_)));
        // Stale lock file must still exist untouched.
        assert_eq!(fs::read(&lock_path).expect("read stale"), b"stale");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn drop_and_rollback_clean_up_lock_file() {
        let dir = temp_dir("drop");
        let target = dir.join("index");
        fs::write(&target, b"original").expect("seed");

        {
            let mut lock = LockFile::acquire(&target).expect("acquire 1");
            lock.write_all(b"partial").expect("write");
            // dropped without commit
        }
        assert!(!LockFile::lock_path_for(&target).exists());
        assert_eq!(fs::read(&target).expect("read"), b"original");

        let mut lock = LockFile::acquire(&target).expect("acquire 2");
        lock.write_all(b"aborted").expect("write");
        lock.rollback();
        assert!(!LockFile::lock_path_for(&target).exists());
        assert_eq!(fs::read(&target).expect("read"), b"original");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_second_acquire_fails() {
        let dir = temp_dir("contention");
        let target = dir.join("packed-refs");
        let lock1 = LockFile::acquire(&target).expect("acquire 1");
        let err = LockFile::acquire(&target).expect_err("second acquire must fail");
        assert!(matches!(err, Error::LockContention(_)));
        lock1.rollback();
        // After rollback, acquire succeeds again.
        let lock2 = LockFile::acquire(&target).expect("acquire 2");
        lock2.commit().expect("commit");
        let _ = fs::remove_dir_all(&dir);
    }
}
