//! Repository layout discovery (`GIT_DIR`, `GIT_WORK_TREE`, `.git` files, ceiling dirs, bare).

use crate::error::{Error, Result};
use std::path::{Path, PathBuf};

/// Command-line / environment overrides consulted before filesystem discovery.
#[derive(Clone, Debug, Default)]
pub struct RepoOverrides {
    /// `--git-dir=<path>` / `GIT_DIR`.
    pub git_dir: Option<PathBuf>,
    /// `--work-tree=<path>` / `GIT_WORK_TREE`.
    pub work_tree: Option<PathBuf>,
    /// `--bare` (forces a bare repository interpretation).
    pub bare: bool,
    /// Directories discovery must not ascend above (`GIT_CEILING_DIRECTORIES`).
    pub ceiling_dirs: Vec<PathBuf>,
}

/// Resolved locations of a repository's administrative and working directories.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepoPaths {
    git_dir: PathBuf,
    common_dir: PathBuf,
    work_tree: Option<PathBuf>,
    bare: bool,
}

impl RepoPaths {
    /// Discovers the repository containing `start`, honouring `overrides`.
    ///
    /// Handles: an explicit `git_dir`, a `.git` directory, a `.git` *file* pointing at a
    /// linked worktree's administrative dir, `core.bare`, and ceiling directories.
    pub fn discover(_start: &Path, _overrides: &RepoOverrides) -> Result<Self> {
        Err(Error::Unimplemented("RepoPaths::discover"))
    }

    /// Builds paths from an already-known git dir (used by `init` and by server-side commands).
    pub fn from_git_dir(git_dir: impl Into<PathBuf>, work_tree: Option<PathBuf>) -> Result<Self> {
        let git_dir = git_dir.into();
        let common_dir = git_dir.clone();
        Ok(RepoPaths {
            git_dir,
            common_dir,
            work_tree,
            bare: false,
        })
    }

    /// Per-worktree administrative directory (`.git`, or `.git/worktrees/<name>`).
    pub fn git_dir(&self) -> &Path {
        &self.git_dir
    }

    /// Shared administrative directory (`commondir`); equals `git_dir` outside linked worktrees.
    pub fn common_dir(&self) -> &Path {
        &self.common_dir
    }

    /// Working tree root, or `None` for a bare repository.
    pub fn work_tree(&self) -> Option<&Path> {
        self.work_tree.as_deref()
    }

    /// True when the repository has no working tree.
    pub fn is_bare(&self) -> bool {
        self.bare
    }

    /// `<common>/objects` (honouring `objects` / alternates is the caller's concern).
    pub fn object_dir(&self) -> PathBuf {
        self.common_dir.join("objects")
    }

    /// Path of the index file for this worktree.
    pub fn index_path(&self) -> PathBuf {
        self.git_dir.join("index")
    }

    /// `<common>/refs` directory.
    pub fn refs_dir(&self) -> PathBuf {
        self.common_dir.join("refs")
    }

    /// `<common>/packed-refs`.
    pub fn packed_refs_path(&self) -> PathBuf {
        self.common_dir.join("packed-refs")
    }

    /// Per-worktree `config` (falling back to `<common>/config`).
    pub fn config_path(&self) -> PathBuf {
        self.common_dir.join("config")
    }

    /// `<git_dir>/HEAD`.
    pub fn head_path(&self) -> PathBuf {
        self.git_dir.join("HEAD")
    }

    /// `<common>/logs`.
    pub fn logs_dir(&self) -> PathBuf {
        self.common_dir.join("logs")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derived_paths_are_under_git_dir() {
        let p = RepoPaths::from_git_dir("/tmp/x/.git", Some(PathBuf::from("/tmp/x"))).expect("paths");
        assert_eq!(p.git_dir(), Path::new("/tmp/x/.git"));
        assert_eq!(p.common_dir(), Path::new("/tmp/x/.git"));
        assert_eq!(p.object_dir(), PathBuf::from("/tmp/x/.git/objects"));
        assert_eq!(p.index_path(), PathBuf::from("/tmp/x/.git/index"));
        assert_eq!(p.head_path(), PathBuf::from("/tmp/x/.git/HEAD"));
        assert_eq!(p.logs_dir(), PathBuf::from("/tmp/x/.git/logs"));
        assert_eq!(p.work_tree(), Some(Path::new("/tmp/x")));
        assert!(!p.is_bare());
    }
}
