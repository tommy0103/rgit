//! Repository layout discovery (`GIT_DIR`, `GIT_WORK_TREE`, `.git` files, ceiling dirs,
//! linked worktrees + `commondir`, `core.bare`, `core.worktree`).

use crate::config::Config;
use crate::error::{Error, Result};
use std::fs;
use std::path::{Component, Path, PathBuf};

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
    /// Handles:
    /// - Explicit `overrides.git_dir` (`--git-dir` / `GIT_DIR`) and `overrides.work_tree`
    /// - Ascending from `start` until a `.git` directory, a `.git` file (`gitdir: <path>`),
    ///   or a bare repository directory is found
    /// - Linked worktrees via `<git_dir>/commondir` (falling back to `git_dir`)
    /// - `core.bare` and `core.worktree` from `<common_dir>/config`
    /// - `overrides.ceiling_dirs` (`GIT_CEILING_DIRECTORIES` — stops before ascending into
    ///   or past any matching ceiling directory; `start` itself is still checked if it is
    ///   strictly below the ceiling, matching upstream Git's longest-matching-ceiling rule).
    pub fn discover(start: &Path, overrides: &RepoOverrides) -> Result<Self> {
        let abs_start = absolutize(start)?;

        // Case 1: Explicit --git-dir / GIT_DIR override.
        if let Some(ref explicit_gd) = overrides.git_dir {
            let gd_raw = if explicit_gd.is_absolute() {
                explicit_gd.clone()
            } else {
                abs_start.join(explicit_gd)
            };
            let gd = resolve_gitfile_if_file(&gd_raw)?;
            if !is_git_directory(&gd) {
                return Err(Error::Config(format!(
                    "not a git repository: '{}'",
                    explicit_gd.display()
                )));
            }
            let common_dir = resolve_common_dir(&gd)?;
            return finalize_repo_paths(gd, common_dir, None, &abs_start, overrides, true);
        }

        // Case 2: `--bare` without `--git-dir`: treat `start` itself as the bare repo if valid.
        if overrides.bare {
            if is_git_directory(&abs_start) {
                let common_dir = resolve_common_dir(&abs_start)?;
                return Ok(RepoPaths {
                    git_dir: abs_start,
                    common_dir,
                    work_tree: None,
                    bare: true,
                });
            }
            return Err(Error::Config(format!(
                "not a git repository: '{}'",
                abs_start.display()
            )));
        }

        // Case 3: Ascend from `abs_start`, respecting ceiling directories.
        let ceiling_len = longest_matching_ceiling(&abs_start, &overrides.ceiling_dirs);
        let mut cur = abs_start.as_path();

        loop {
            // 3a. Check `<cur>/.git` (directory or gitfile).
            let dot_git = cur.join(".git");
            if let Ok(meta) = fs::symlink_metadata(&dot_git) {
                if meta.is_file() {
                    let gd = parse_gitfile(&dot_git)?;
                    if !is_git_directory(&gd) {
                        return Err(Error::Config(format!(
                            "not a git repository: '{}'",
                            gd.display()
                        )));
                    }
                    let common_dir = resolve_common_dir(&gd)?;
                    return finalize_repo_paths(
                        gd,
                        common_dir,
                        Some(cur.to_path_buf()),
                        &abs_start,
                        overrides,
                        false,
                    );
                } else if meta.is_dir() || (meta.file_type().is_symlink() && dot_git.is_dir()) {
                    if is_git_directory(&dot_git) {
                        let common_dir = resolve_common_dir(&dot_git)?;
                        return finalize_repo_paths(
                            dot_git,
                            common_dir,
                            Some(cur.to_path_buf()),
                            &abs_start,
                            overrides,
                            false,
                        );
                    }
                }
            }

            // 3b. Check if `<cur>` itself is a git directory (bare repo or inside `.git`).
            if is_git_directory(cur) {
                let gd = cur.to_path_buf();
                let common_dir = resolve_common_dir(&gd)?;
                return finalize_repo_paths(gd, common_dir, None, &abs_start, overrides, false);
            }

            // Ascend to parent unless hitting ceiling or filesystem root.
            let Some(parent) = cur.parent() else {
                break;
            };
            if parent == cur {
                break;
            }
            if let Some(ceil_len) = ceiling_len {
                if path_len_str(parent) <= ceil_len {
                    break;
                }
            }
            cur = parent;
        }

        Err(Error::Config(format!(
            "not a git repository (or any of the parent directories): '{}'",
            start.display()
        )))
    }

    /// Builds paths from an already-known git dir (used by `init` and by server-side commands).
    pub fn from_git_dir(git_dir: impl Into<PathBuf>, work_tree: Option<PathBuf>) -> Result<Self> {
        let git_dir = git_dir.into();
        let common_dir = resolve_common_dir(&git_dir).unwrap_or_else(|_| git_dir.clone());
        let bare = work_tree.is_none() && read_core_bare(&common_dir).unwrap_or(false);
        Ok(RepoPaths {
            git_dir,
            common_dir,
            work_tree,
            bare,
        })
    }

    /// Builds paths with explicit `git_dir`, `common_dir`, `work_tree`, and `bare` flag.
    pub fn from_parts(
        git_dir: impl Into<PathBuf>,
        common_dir: impl Into<PathBuf>,
        work_tree: Option<PathBuf>,
        bare: bool,
    ) -> Self {
        RepoPaths {
            git_dir: git_dir.into(),
            common_dir: common_dir.into(),
            work_tree,
            bare,
        }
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

    /// `<common>/config`.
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

    /// Computes the repository-relative prefix of `cwd` inside `work_tree`, with a trailing `/`
    /// if non-empty (matching `git rev-parse --show-prefix`). Returns `None` if bare or outside
    /// the work tree.
    pub fn prefix_for(&self, cwd: &Path) -> Option<String> {
        let wt = self.work_tree.as_deref()?;
        let abs_cwd = absolutize(cwd).ok()?;
        let abs_wt = absolutize(wt).ok()?;
        if let Ok(rel) = abs_cwd.strip_prefix(&abs_wt) {
            if rel.as_os_str().is_empty() {
                return Some(String::new());
            }
            return Some(format!("{}/", path_to_slash(rel)));
        }
        // Fallback through canonicalize when symlink differences prevent lexical strip_prefix.
        let c_cwd = fs::canonicalize(&abs_cwd).ok()?;
        let c_wt = fs::canonicalize(&abs_wt).ok()?;
        let crel = c_cwd.strip_prefix(&c_wt).ok()?;
        if crel.as_os_str().is_empty() {
            return Some(String::new());
        }
        Some(format!("{}/", path_to_slash(crel)))
    }
}

fn path_to_slash(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

/// Checks whether `dir` looks like a Git administrative directory (matches Git's `is_git_directory`):
/// - Has a readable `HEAD` (file or symlink whose target looks like `ref: ...` or a 40-hex oid),
/// - Has an `objects` directory (or `GIT_OBJECT_DIRECTORY` env set) and a `refs` directory
///   (or `commondir` pointing to a dir with `objects` and `refs`).
pub fn is_git_directory(dir: &Path) -> bool {
    let head_path = dir.join("HEAD");
    if !validate_head_file(&head_path) {
        return false;
    }

    // Determine effective common dir for objects/refs check (handles linked worktrees).
    let common = resolve_common_dir(dir).unwrap_or_else(|_| dir.to_path_buf());
    let has_objects = std::env::var_os("GIT_OBJECT_DIRECTORY")
        .map(|v| PathBuf::from(v).is_dir())
        .unwrap_or(false)
        || common.join("objects").is_dir();
    let has_refs = common.join("refs").is_dir();
    has_objects && has_refs
}

fn validate_head_file(head_path: &Path) -> bool {
    let Ok(bytes) = fs::read(head_path) else {
        return false;
    };
    let text = String::from_utf8_lossy(&bytes);
    let trimmed = text.trim();
    if let Some(rest) = trimmed.strip_prefix("ref:") {
        return !rest.trim().is_empty();
    }
    // Detached HEAD: 40-char hex SHA-1 (or 64-char SHA-256).
    (trimmed.len() == 40 || trimmed.len() == 64)
        && trimmed.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Parses a `.git` file containing `gitdir: <path>`.
pub fn parse_gitfile(path: &Path) -> Result<PathBuf> {
    let content = fs::read_to_string(path)?;
    let first_line = content.lines().next().unwrap_or("").trim_end_matches('\r');
    let Some(rest) = first_line.strip_prefix("gitdir:") else {
        return Err(Error::Config(format!(
            "invalid gitfile format: {}",
            path.display()
        )));
    };
    let target = rest.trim();
    if target.is_empty() {
        return Err(Error::Config(format!(
            "empty gitdir in gitfile: {}",
            path.display()
        )));
    }
    let target_path = Path::new(target);
    let resolved = if target_path.is_absolute() {
        normalize_lexical(target_path)
    } else {
        let base = path.parent().unwrap_or_else(|| Path::new("."));
        normalize_lexical(&base.join(target_path))
    };
    Ok(resolved)
}

fn resolve_gitfile_if_file(path: &Path) -> Result<PathBuf> {
    if path.is_file() {
        parse_gitfile(path)
    } else {
        Ok(normalize_lexical(path))
    }
}

/// Resolves `<git_dir>/commondir` (if present) or returns `git_dir`.
pub fn resolve_common_dir(git_dir: &Path) -> Result<PathBuf> {
    let commondir_path = git_dir.join("commondir");
    if commondir_path.is_file() {
        let raw = fs::read_to_string(&commondir_path)?;
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let p = Path::new(trimmed);
            let joined = if p.is_absolute() {
                p.to_path_buf()
            } else {
                git_dir.join(p)
            };
            return Ok(normalize_lexical(&joined));
        }
    }
    Ok(normalize_lexical(git_dir))
}

fn finalize_repo_paths(
    git_dir: PathBuf,
    common_dir: PathBuf,
    discovered_work_tree: Option<PathBuf>,
    abs_start: &Path,
    overrides: &RepoOverrides,
    explicit_git_dir: bool,
) -> Result<RepoPaths> {
    let config_bare = read_core_bare(&common_dir);
    let config_worktree = read_core_worktree(&common_dir, &git_dir);

    // Explicit `--bare` conflicts with `--work-tree` in upstream, otherwise forces bare.
    if overrides.bare {
        if overrides.work_tree.is_some() {
            return Err(Error::Config(
                "cannot specify both --bare and --work-tree".into(),
            ));
        }
        return Ok(RepoPaths {
            git_dir,
            common_dir,
            work_tree: None,
            bare: true,
        });
    }

    // Explicit `--work-tree` / `GIT_WORK_TREE` takes top precedence for work_tree.
    if let Some(ref wt) = overrides.work_tree {
        let abs_wt = if wt.is_absolute() {
            normalize_lexical(wt)
        } else {
            normalize_lexical(&abs_start.join(wt))
        };
        return Ok(RepoPaths {
            git_dir,
            common_dir,
            work_tree: Some(abs_wt),
            bare: false,
        });
    }

    // `core.worktree` config setting (when not overridden by --bare).
    if let Some(wt) = config_worktree {
        return Ok(RepoPaths {
            git_dir,
            common_dir,
            work_tree: Some(wt),
            bare: false,
        });
    }

    // If `core.bare = true` in config, the repo is bare (unless explicit work_tree was given above).
    if config_bare == Some(true) {
        return Ok(RepoPaths {
            git_dir,
            common_dir,
            work_tree: None,
            bare: true,
        });
    }

    // If we found a `.git` dir/file inside a directory, that directory is the work tree.
    if let Some(wt) = discovered_work_tree {
        return Ok(RepoPaths {
            git_dir,
            common_dir,
            work_tree: Some(wt),
            bare: false,
        });
    }

    // Explicit GIT_DIR with core.bare = false (or unset) and no GIT_WORK_TREE:
    // Git treats the current working directory (`abs_start`) as the work tree when
    // GIT_DIR is set explicitly and the repo is not marked bare.
    if explicit_git_dir {
        return Ok(RepoPaths {
            git_dir,
            common_dir,
            work_tree: Some(abs_start.to_path_buf()),
            bare: false,
        });
    }

    // We landed directly inside a git directory (either a bare repo, or `.git` itself).
    // If core.bare is explicitly false and the dir is named `.git`, the parent is the work tree;
    // otherwise it's bare (or we're inside `.git` with no active worktree if bare).
    if config_bare == Some(false) {
        if git_dir.file_name().and_then(|n| n.to_str()) == Some(".git") {
            if let Some(parent) = git_dir.parent().map(Path::to_path_buf) {
                return Ok(RepoPaths {
                    git_dir,
                    common_dir,
                    work_tree: Some(parent),
                    bare: false,
                });
            }
        }
        return Ok(RepoPaths {
            git_dir,
            common_dir,
            work_tree: None,
            bare: false,
        });
    }

    // Default when discovered directly as a git dir without a `.git` subdir: bare.
    Ok(RepoPaths {
        git_dir,
        common_dir,
        work_tree: None,
        bare: true,
    })
}

fn read_core_bare(common_dir: &Path) -> Option<bool> {
    let cfg_path = common_dir.join("config");
    if !cfg_path.is_file() {
        return None;
    }
    let cfg = Config::from_file(&cfg_path).ok()?;
    cfg.get_bool("core.bare")?.ok()
}

fn read_core_worktree(common_dir: &Path, git_dir: &Path) -> Option<PathBuf> {
    let cfg_path = common_dir.join("config");
    if !cfg_path.is_file() {
        return None;
    }
    let cfg = Config::from_file(&cfg_path).ok()?;
    let raw = cfg.get("core.worktree")?;
    let p = Path::new(&raw);
    if p.is_absolute() {
        Some(normalize_lexical(p))
    } else {
        // Relative `core.worktree` is resolved relative to `git_dir`.
        Some(normalize_lexical(&git_dir.join(p)))
    }
}

/// Returns the string length of the longest ceiling directory that is a strict ancestor of
/// `abs_start` (matching Git's `longest_ancestor_length`).
fn longest_matching_ceiling(abs_start: &Path, ceilings: &[PathBuf]) -> Option<usize> {
    let start_str = abs_start.to_string_lossy();
    let mut best: Option<usize> = None;

    for raw_ceil in ceilings {
        if !raw_ceil.is_absolute() {
            continue;
        }
        let norm = normalize_lexical(raw_ceil);
        let ceil_str = norm.to_string_lossy();
        let ceil_trimmed = ceil_str.trim_end_matches('/');

        let is_strict_ancestor = if ceil_trimmed.is_empty() {
            // Root `/` is a strict ancestor of every non-root absolute path.
            start_str.len() > 1 && start_str.starts_with('/')
        } else {
            start_str.len() > ceil_trimmed.len()
                && start_str.starts_with(ceil_trimmed)
                && start_str.as_bytes()[ceil_trimmed.len()] == b'/'
        };

        if is_strict_ancestor {
            let eff_len = if ceil_trimmed.is_empty() {
                1
            } else {
                ceil_trimmed.len()
            };
            best = Some(best.map_or(eff_len, |b| b.max(eff_len)));
        }
    }
    best
}

fn path_len_str(p: &Path) -> usize {
    let s = p.to_string_lossy();
    let t = s.trim_end_matches('/');
    if t.is_empty() {
        1
    } else {
        t.len()
    }
}

fn absolutize(path: &Path) -> Result<PathBuf> {
    if path.is_absolute() {
        Ok(normalize_lexical(path))
    } else {
        let cwd = std::env::current_dir()?;
        Ok(normalize_lexical(&cwd.join(path)))
    }
}

/// Lexically normalizes `.` and `..` components without touching symlinks on disk.
pub(crate) fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(Component::ParentDir);
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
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
            "rgit-repo-test-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    fn init_fake_git_dir(gd: &Path, bare: bool) {
        fs::create_dir_all(gd.join("objects")).expect("objects");
        fs::create_dir_all(gd.join("refs/heads")).expect("refs");
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").expect("HEAD");
        fs::write(
            gd.join("config"),
            format!("[core]\n\trepositoryformatversion = 0\n\tbare = {}\n", bare),
        )
        .expect("config");
    }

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

    #[test]
    fn prefix_for_nonexistent_worktree_returns_empty_string_when_equal() {
        let wt = PathBuf::from("/nonexistent-rgit-wt-root-for-prefix-test");
        let p = RepoPaths::from_parts(wt.join(".git"), wt.join(".git"), Some(wt.clone()), false);
        assert_eq!(p.prefix_for(&wt).as_deref(), Some(""));
        assert_eq!(p.prefix_for(&wt.join("sub/dir")).as_deref(), Some("sub/dir/"));
        assert_eq!(p.prefix_for(Path::new("/somewhere-else")), None);
    }

    #[test]
    fn discovers_normal_repo_from_subdirectory() {
        let root = temp_dir("normal");
        let gd = root.join(".git");
        init_fake_git_dir(&gd, false);
        let sub = root.join("a/b/c");
        fs::create_dir_all(&sub).expect("sub");

        let discovered = RepoPaths::discover(&sub, &RepoOverrides::default()).expect("discover");
        assert_eq!(discovered.git_dir(), gd);
        assert_eq!(discovered.common_dir(), gd);
        assert_eq!(discovered.work_tree(), Some(root.as_path()));
        assert!(!discovered.is_bare());
        assert_eq!(discovered.prefix_for(&sub).as_deref(), Some("a/b/c/"));
        assert_eq!(discovered.prefix_for(&root).as_deref(), Some(""));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn discovers_linked_worktree_gitfile_and_commondir() {
        let root = temp_dir("worktree");
        let main_gd = root.join("main/.git");
        init_fake_git_dir(&main_gd, false);

        let wt_gd = main_gd.join("worktrees/feat");
        fs::create_dir_all(&wt_gd).expect("wt_gd");
        fs::write(wt_gd.join("HEAD"), "ref: refs/heads/feat\n").expect("wt HEAD");
        fs::write(wt_gd.join("commondir"), "../..\n").expect("commondir");

        let wt_dir = root.join("wt-feat");
        let wt_sub = wt_dir.join("src");
        fs::create_dir_all(&wt_sub).expect("wt_sub");
        fs::write(
            wt_dir.join(".git"),
            format!("gitdir: {}\n", wt_gd.display()),
        )
        .expect("gitfile");

        let discovered = RepoPaths::discover(&wt_sub, &RepoOverrides::default()).expect("discover");
        assert_eq!(discovered.git_dir(), wt_gd);
        assert_eq!(discovered.common_dir(), main_gd);
        assert_eq!(discovered.work_tree(), Some(wt_dir.as_path()));
        assert!(!discovered.is_bare());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn respects_ceiling_directories() {
        let root = temp_dir("ceiling");
        init_fake_git_dir(&root.join(".git"), false);
        let mid = root.join("mid");
        let deep = mid.join("deep");
        fs::create_dir_all(&deep).expect("deep");

        let overrides = RepoOverrides {
            ceiling_dirs: vec![mid.clone()],
            ..Default::default()
        };
        assert!(RepoPaths::discover(&deep, &overrides).is_err());

        // Without ceiling, discovery succeeds:
        assert!(RepoPaths::discover(&deep, &RepoOverrides::default()).is_ok());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn discovers_bare_and_explicit_overrides() {
        let root = temp_dir("bare");
        let bare_dir = root.join("repo.git");
        init_fake_git_dir(&bare_dir, true);

        let discovered = RepoPaths::discover(&bare_dir, &RepoOverrides::default()).expect("bare");
        assert!(discovered.is_bare());
        assert_eq!(discovered.work_tree(), None);
        assert_eq!(discovered.git_dir(), bare_dir);

        // Explicit --git-dir and --work-tree overrides:
        let wt = root.join("custom-wt");
        fs::create_dir_all(&wt).expect("wt");
        let overrides = RepoOverrides {
            git_dir: Some(bare_dir.clone()),
            work_tree: Some(wt.clone()),
            ..Default::default()
        };
        let disc2 = RepoPaths::discover(&root, &overrides).expect("override");
        assert!(!disc2.is_bare());
        assert_eq!(disc2.git_dir(), bare_dir);
        assert_eq!(disc2.work_tree(), Some(wt.as_path()));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn real_repo_compat_when_env_provided() {
        // Optional external real-repo validation hook (avoids embedding external paths in source).
        let Ok(repo_env) = std::env::var("RGIT_TEST_REAL_REPO") else {
            return;
        };
        let repo_root = Path::new(&repo_env);
        if !repo_root.join(".git").is_dir() {
            return;
        }
        let paths = RepoPaths::discover(repo_root, &RepoOverrides::default()).expect("discover");
        assert_eq!(paths.git_dir(), repo_root.join(".git"));
        let cfg = Config::from_file(&paths.config_path()).expect("config");
        assert!(cfg.contains("core.repositoryformatversion"));
        let store = crate::RefStore::open(&paths).expect("open refs");
        let head = store.read_head().expect("read head");
        assert!(head.id().is_some());
        let all_refs = store.list("refs/").expect("list refs");
        assert!(!all_refs.is_empty());
    }
}
