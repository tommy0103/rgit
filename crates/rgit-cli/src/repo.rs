//! Repository aggregate: opens every subsystem the CLI needs for one invocation.
//!
//! The CLI is the only place that knows about all crates; each library crate only sees the
//! pieces it needs. Nothing in this module holds global state.

use crate::cli_util::{adjust_path_for_prefix, CliError};
use crate::global::{env_bool, GlobalOpts};
use rgit_index_worktree::Index;
use rgit_odb_pack::Odb;
use rgit_refs_config::config::expand_tilde;
use rgit_refs_config::{Config, RefStore, RepoOverrides, RepoPaths};
use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};

/// A discovered repository plus its opened subsystems and invocation context.
#[derive(Debug)]
pub struct Repo {
    paths: RepoPaths,
    config: Config,
    odb: Odb,
    refs: RefStore,
    cwd: PathBuf,
    prefix: String,
    index_path: PathBuf,
    object_dir: PathBuf,
    no_optional_locks: bool,
}

impl Repo {
    /// Applies `-C <dir>` occurrences to the process working directory, in order.
    pub fn apply_chdirs(opts: &GlobalOpts) -> Result<(), CliError> {
        for dir in &opts.chdirs {
            if dir.as_os_str().is_empty() {
                continue;
            }
            env::set_current_dir(dir).map_err(|e| {
                CliError::fatal(format!("cannot change to '{}': {}", dir.display(), e))
            })?;
        }
        Ok(())
    }

    /// Builds the discovery overrides from CLI flags and environment variables
    /// (`GIT_DIR`, `GIT_WORK_TREE`, `GIT_CEILING_DIRECTORIES`).
    pub fn overrides(opts: &GlobalOpts) -> RepoOverrides {
        let git_dir = opts
            .git_dir
            .clone()
            .or_else(|| env::var_os("GIT_DIR").filter(|v| !v.is_empty()).map(PathBuf::from));
        let work_tree = opts.work_tree.clone().or_else(|| {
            env::var_os("GIT_WORK_TREE")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        });
        let ceiling_dirs = env::var("GIT_CEILING_DIRECTORIES")
            .map(|v| {
                v.split(':')
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        RepoOverrides {
            git_dir,
            work_tree,
            bare: opts.bare,
            ceiling_dirs,
        }
    }

    /// Parses `GIT_ALTERNATE_OBJECT_DIRECTORIES` (colon-separated paths, supporting Git's
    /// optional double-quoted entries for paths containing colons).
    pub fn alternate_object_dirs() -> Vec<PathBuf> {
        let Ok(raw) = env::var("GIT_ALTERNATE_OBJECT_DIRECTORIES") else {
            return Vec::new();
        };
        parse_alternate_dirs(&raw)
    }

    /// Discovers the repository from the current directory (after applying `-C`) and opens every
    /// subsystem.
    pub fn open(opts: &GlobalOpts) -> Result<Repo, CliError> {
        Self::apply_chdirs(opts)?;
        let cwd = env::current_dir()?;
        Self::open_from_dir(opts, &cwd)
    }

    /// Discovers and opens a repository starting at `start` without mutating the process cwd.
    /// Applies `opts.chdirs` relative to `start`.
    pub fn open_at(opts: &GlobalOpts, start: &Path) -> Result<Repo, CliError> {
        let mut cur = start.to_path_buf();
        for dir in &opts.chdirs {
            if dir.as_os_str().is_empty() {
                continue;
            }
            cur = if dir.is_absolute() {
                dir.clone()
            } else {
                cur.join(dir)
            };
            if !cur.is_dir() {
                return Err(CliError::fatal(format!(
                    "cannot change to '{}': No such file or directory",
                    dir.display()
                )));
            }
        }
        Self::open_from_dir(opts, &cur)
    }

    /// Applies `-C`, then attempts repository discovery without failing if not inside a Git
    /// repository.
    ///
    /// Returns `Ok(None)` when no repository is found and no explicit `--git-dir`/`GIT_DIR` was
    /// specified. Returns `Err` if an explicit `--git-dir`/`GIT_DIR` is invalid or if safety
    /// checks fail.
    pub fn discover_optional(opts: &GlobalOpts) -> Result<Option<Repo>, CliError> {
        Self::apply_chdirs(opts)?;
        let cwd = env::current_dir()?;
        let overrides = Self::overrides(opts);
        let explicit_git_dir = overrides.git_dir.is_some();

        match RepoPaths::discover(&cwd, &overrides) {
            Ok(paths) => Ok(Some(Self::finish_open(
                opts,
                paths,
                cwd,
                explicit_git_dir,
            )?)),
            Err(err) => {
                if explicit_git_dir || opts.bare {
                    Err(CliError::fatal(err.to_string()))
                } else {
                    Ok(None)
                }
            }
        }
    }

    /// Loads layered configuration (including repo local/worktree config if inside a repo, or
    /// system+global+env config if outside any repo) with all `-c` / `--config-env` overrides
    /// applied. Never fails merely because cwd is not inside a Git repository.
    pub fn open_with_config_only(opts: &GlobalOpts) -> Result<Config, CliError> {
        // Compute effective start directory without failing if chdir target doesn't exist
        // unless actually specified; for normal CLI invocations, resolve chdirs relative to cwd.
        let mut start = env::current_dir()?;
        for dir in &opts.chdirs {
            if dir.as_os_str().is_empty() {
                continue;
            }
            start = if dir.is_absolute() {
                dir.clone()
            } else {
                start.join(dir)
            };
        }
        let overrides = Self::overrides(opts);
        let mut config = if start.is_dir() {
            match RepoPaths::discover(&start, &overrides) {
                Ok(mut paths) => {
                    paths = apply_common_dir_override(paths, &start, overrides.git_dir.is_some());
                    Config::load(paths.git_dir())?
                }
                Err(_) => Config::load_without_repo()?,
            }
        } else {
            Config::load_without_repo()?
        };
        for (key, value) in &opts.config_overrides {
            config.add_command_override(key, value.as_deref());
        }
        Ok(config)
    }

    fn open_from_dir(opts: &GlobalOpts, cwd: &Path) -> Result<Repo, CliError> {
        let overrides = Self::overrides(opts);
        let explicit_git_dir = overrides.git_dir.is_some();
        let paths = RepoPaths::discover(cwd, &overrides)
            .map_err(|e| CliError::fatal(e.to_string()))?;
        Self::finish_open(opts, paths, cwd.to_path_buf(), explicit_git_dir)
    }

    fn finish_open(
        opts: &GlobalOpts,
        paths: RepoPaths,
        cwd: PathBuf,
        explicit_git_dir: bool,
    ) -> Result<Repo, CliError> {
        let paths = apply_common_dir_override(paths, &cwd, explicit_git_dir);

        // Load global+system config first to check safe.directory / safe.bareRepository before
        // trusting repository-local config, then load full layered config.
        let mut pre_config = Config::load_without_repo()?;
        for (key, value) in &opts.config_overrides {
            pre_config.add_command_override(key, value.as_deref());
        }
        let repo_root_for_safe = paths
            .work_tree()
            .unwrap_or_else(|| paths.git_dir());
        check_safe_directory(&pre_config, repo_root_for_safe)?;
        check_safe_bare_repository(&pre_config, &paths, explicit_git_dir)?;

        let mut config = Config::load(paths.git_dir())?;
        for (key, value) in &opts.config_overrides {
            config.add_command_override(key, value.as_deref());
        }

        // Honour GIT_OBJECT_DIRECTORY if set and non-empty.
        let object_dir = match env::var_os("GIT_OBJECT_DIRECTORY").filter(|v| !v.is_empty()) {
            Some(v) => resolve_rel(&cwd, Path::new(&v)),
            None => paths.object_dir(),
        };
        let odb = Odb::open(&object_dir)?;
        let refs = RefStore::open(&paths)?;

        // Honour GIT_INDEX_FILE if set and non-empty.
        let index_path = match env::var_os("GIT_INDEX_FILE").filter(|v| !v.is_empty()) {
            Some(v) => resolve_rel(&cwd, Path::new(&v)),
            None => paths.index_path(),
        };

        let prefix = paths.prefix_for(&cwd).unwrap_or_default();
        let no_optional_locks = opts.effective_no_optional_locks();

        Ok(Repo {
            paths,
            config,
            odb,
            refs,
            cwd,
            prefix,
            index_path,
            object_dir,
            no_optional_locks,
        })
    }

    /// Repository layout.
    pub fn paths(&self) -> &RepoPaths {
        &self.paths
    }

    /// Working directory when the repository was opened.
    pub fn cwd(&self) -> &Path {
        &self.cwd
    }

    /// Repository-relative prefix of the working directory (`""` at root or bare, `"sub/dir/"`
    /// inside a subdirectory, matching `git rev-parse --show-prefix`).
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// Whether optional lockfiles (such as opportunistic index refresh writes) are disabled via
    /// `--no-optional-locks` or `GIT_OPTIONAL_LOCKS=0`.
    pub fn no_optional_locks(&self) -> bool {
        self.no_optional_locks
    }

    /// Effective index file path (honouring `GIT_INDEX_FILE`).
    pub fn index_path(&self) -> &Path {
        &self.index_path
    }

    /// Effective objects directory (honouring `GIT_OBJECT_DIRECTORY`).
    pub fn object_dir(&self) -> &Path {
        &self.object_dir
    }

    /// Layered configuration with command-line overrides applied.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Mutable configuration (for `config --set` style commands).
    pub fn config_mut(&mut self) -> &mut Config {
        &mut self.config
    }

    /// Object database.
    pub fn odb(&self) -> &Odb {
        &self.odb
    }

    /// Mutable object database (for `refresh` after receiving a pack).
    pub fn odb_mut(&mut self) -> &mut Odb {
        &mut self.odb
    }

    /// Reference store.
    pub fn refs(&self) -> &RefStore {
        &self.refs
    }

    /// Reads the index for this worktree (honouring `GIT_INDEX_FILE`).
    pub fn index(&self) -> Result<Index, CliError> {
        Index::read(&self.index_path).map_err(CliError::from)
    }

    /// Working tree root, or a fatal error for a bare repository.
    pub fn work_tree(&self) -> Result<&Path, CliError> {
        self.paths
            .work_tree()
            .ok_or_else(|| CliError::fatal("this operation must be run in a work tree"))
    }

    /// Converts a user-supplied path (relative to `cwd` or absolute inside the work tree) into a
    /// normalized repository-relative `/`-separated path without leading or trailing `/`.
    pub fn rel_path(&self, path: impl AsRef<Path>) -> Result<String, CliError> {
        let p = path.as_ref();
        if p.is_absolute() {
            let wt = self.work_tree()?;
            let norm_p = normalize_lexical(p);
            let norm_wt = normalize_lexical(wt);
            if let Ok(stripped) = norm_p.strip_prefix(&norm_wt) {
                return Ok(path_to_repo_slash(stripped));
            }
            if let (Ok(cp), Ok(cwt)) = (fs::canonicalize(&norm_p), fs::canonicalize(&norm_wt)) {
                if let Ok(stripped) = cp.strip_prefix(&cwt) {
                    return Ok(path_to_repo_slash(stripped));
                }
            }
            return Err(CliError::fatal(format!(
                "'{}' is outside repository at '{}'",
                p.display(),
                wt.display()
            )));
        }
        let s = p.to_string_lossy();
        adjust_path_for_prefix(&self.prefix, &s)
    }

    /// Formats a repository-relative path relative to the current `prefix` (for display in
    /// `status`, `diff`, `ls-files`, etc.).
    pub fn display_path(&self, repo_rel: &str) -> String {
        relative_to_prefix(&self.prefix, repo_rel)
    }
}

/// Converts a repository-relative path `repo_rel` into a path relative to `prefix`
/// (`""` or `"a/b/"`).
pub fn relative_to_prefix(prefix: &str, repo_rel: &str) -> String {
    let clean_prefix = prefix.trim_matches('/');
    let clean_rel = repo_rel.trim_matches('/');
    if clean_prefix.is_empty() {
        return clean_rel.to_string();
    }
    if clean_rel == clean_prefix {
        return ".".to_string();
    }
    let p_parts: Vec<&str> = clean_prefix.split('/').collect();
    let r_parts: Vec<&str> = if clean_rel.is_empty() {
        Vec::new()
    } else {
        clean_rel.split('/').collect()
    };
    let mut common = 0;
    while common < p_parts.len() && common < r_parts.len() && p_parts[common] == r_parts[common] {
        common += 1;
    }
    let mut out: Vec<&str> = Vec::new();
    for _ in common..p_parts.len() {
        out.push("..");
    }
    for part in &r_parts[common..] {
        out.push(part);
    }
    if out.is_empty() {
        ".".to_string()
    } else {
        out.join("/")
    }
}

// ---------------------------------------------------------------------------
// `safe.directory` & `safe.bareRepository` helpers
// ---------------------------------------------------------------------------

/// Checks whether `repo_path` is explicitly allowed by `safe.directory` config entries.
///
/// Follows upstream Git rules:
/// - Entries are evaluated in order; an empty entry (`""`) resets all prior entries.
/// - `"*"` matches every directory.
/// - Leading `~/` is expanded, and trailing `/` is normalized before comparison.
pub fn is_safe_directory_listed(config: &Config, repo_path: &Path) -> bool {
    let entries = config.get_all("safe.directory");
    if entries.is_empty() {
        return false;
    }
    let norm_repo = normalize_lexical(repo_path);
    let canon_repo = fs::canonicalize(&norm_repo).ok();

    let mut effective: Vec<String> = Vec::new();
    for val in entries {
        if val.is_empty() {
            effective.clear();
        } else {
            effective.push(val);
        }
    }

    for entry in effective {
        if entry == "*" {
            return true;
        }
        let expanded = expand_tilde(&entry);
        let norm_entry = normalize_lexical(&expanded);
        if norm_entry == norm_repo {
            return true;
        }
        if let Some(ref cr) = canon_repo {
            if let Ok(ce) = fs::canonicalize(&norm_entry) {
                if &ce == cr {
                    return true;
                }
            }
        }
    }
    false
}

/// Enforces `safe.directory` when dubious ownership is simulated via
/// `GIT_TEST_ASSUME_DIFFERENT_OWNER`.
pub fn check_safe_directory(config: &Config, repo_path: &Path) -> Result<(), CliError> {
    if !matches!(env_bool("GIT_TEST_ASSUME_DIFFERENT_OWNER"), Some(true)) {
        return Ok(());
    }
    if is_safe_directory_listed(config, repo_path) {
        return Ok(());
    }
    Err(CliError::fatal(format!(
        "detected dubious ownership in repository at '{}'\n\
         To add an exception for this directory, call:\n\n\
         \tgit config --global --add safe.directory {}",
        repo_path.display(),
        repo_path.display()
    )))
}

/// Enforces `safe.bareRepository` (`all` vs `explicit`).
///
/// When `safe.bareRepository = explicit`, implicitly discovered bare repositories (without
/// `--git-dir` or `GIT_DIR`) are rejected with exit code `128`.
pub fn check_safe_bare_repository(
    config: &Config,
    paths: &RepoPaths,
    explicit_git_dir: bool,
) -> Result<(), CliError> {
    let Some(val) = config.get("safe.barerepository") else {
        return Ok(());
    };
    match val.trim() {
        "all" | "" => Ok(()),
        "explicit" => {
            if paths.is_bare() && !explicit_git_dir {
                Err(CliError::fatal(format!(
                    "cannot use bare repository '{}' (safe.bareRepository is 'explicit')",
                    paths.git_dir().display()
                )))
            } else {
                Ok(())
            }
        }
        other => Err(CliError::fatal(format!(
            "invalid value for safe.bareRepository: '{}'",
            other
        ))),
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn apply_common_dir_override(
    paths: RepoPaths,
    cwd: &Path,
    explicit_git_dir: bool,
) -> RepoPaths {
    if !explicit_git_dir {
        return paths;
    }
    let Some(raw) = env::var_os("GIT_COMMON_DIR").filter(|v| !v.is_empty()) else {
        return paths;
    };
    let common = resolve_rel(cwd, Path::new(&raw));
    RepoPaths::from_parts(
        paths.git_dir().to_path_buf(),
        common,
        paths.work_tree().map(Path::to_path_buf),
        paths.is_bare(),
    )
}

fn resolve_rel(base: &Path, p: &Path) -> PathBuf {
    if p.is_absolute() {
        normalize_lexical(p)
    } else {
        normalize_lexical(&base.join(p))
    }
}

fn path_to_repo_slash(p: &Path) -> String {
    let s = p.to_string_lossy().replace('\\', "/");
    s.trim_matches('/').to_string()
}

fn normalize_lexical(path: &Path) -> PathBuf {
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

fn parse_alternate_dirs(raw: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            i += 1;
            let mut cur = String::new();
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                }
                cur.push(bytes[i] as char);
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'"' {
                i += 1;
            }
            if !cur.is_empty() {
                out.push(PathBuf::from(cur));
            }
            if i < bytes.len() && bytes[i] == b':' {
                i += 1;
            }
        } else {
            let start = i;
            while i < bytes.len() && bytes[i] != b':' {
                i += 1;
            }
            let part = &raw[start..i];
            if !part.is_empty() {
                out.push(PathBuf::from(part));
            }
            if i < bytes.len() && bytes[i] == b':' {
                i += 1;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_repo(tag: &str, bare: bool) -> (PathBuf, PathBuf) {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = env::temp_dir().join(format!(
            "rgit-cli-repo-test-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&root);
        let gd = if bare { root.clone() } else { root.join(".git") };
        fs::create_dir_all(gd.join("objects")).unwrap();
        fs::create_dir_all(gd.join("refs/heads")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            gd.join("config"),
            format!("[core]\n\trepositoryformatversion = 0\n\tbare = {}\n", bare),
        )
        .unwrap();
        (root, gd)
    }

    #[test]
    fn open_at_tracks_prefix_rel_path_and_display_path() {
        let (root, _gd) = temp_repo("prefix", false);
        let sub = root.join("crates/core");
        fs::create_dir_all(&sub).unwrap();

        let opts = GlobalOpts {
            no_optional_locks: true,
            ..GlobalOpts::default()
        };
        let repo = Repo::open_at(&opts, &sub).expect("open_at");
        assert_eq!(repo.prefix(), "crates/core/");
        assert!(repo.no_optional_locks());
        assert_eq!(repo.rel_path("src/lib.rs").unwrap(), "crates/core/src/lib.rs");
        assert_eq!(repo.rel_path("../other/a.rs").unwrap(), "crates/other/a.rs");
        assert_eq!(repo.rel_path(root.join("Cargo.toml")).unwrap(), "Cargo.toml");
        assert!(repo.rel_path("../../../outside").is_err());

        assert_eq!(repo.display_path("crates/core/src/lib.rs"), "src/lib.rs");
        assert_eq!(repo.display_path("crates/other/a.rs"), "../other/a.rs");
        assert_eq!(repo.display_path("Cargo.toml"), "../../Cargo.toml");
        assert_eq!(repo.display_path("crates/core"), ".");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn safe_directory_and_safe_bare_repository_checks() {
        let p = Path::new("/tmp/my/repo");
        let cfg_star = Config::parse("[safe]\n\tdirectory = *\n").unwrap();
        assert!(is_safe_directory_listed(&cfg_star, p));

        let cfg_reset = Config::parse(
            "[safe]\n\tdirectory = *\n\tdirectory = \n\tdirectory = /other/path\n",
        )
        .unwrap();
        assert!(!is_safe_directory_listed(&cfg_reset, p));
        assert!(is_safe_directory_listed(&cfg_reset, Path::new("/other/path")));

        let cfg_exact = Config::parse("[safe]\n\tdirectory = /tmp/my/repo/\n").unwrap();
        assert!(is_safe_directory_listed(&cfg_exact, p));

        let bare_paths = RepoPaths::from_parts("/tmp/bare.git", "/tmp/bare.git", None, true);
        let cfg_explicit = Config::parse("[safe]\n\tbareRepository = explicit\n").unwrap();
        assert!(check_safe_bare_repository(&cfg_explicit, &bare_paths, false).is_err());
        assert!(check_safe_bare_repository(&cfg_explicit, &bare_paths, true).is_ok());

        let cfg_all = Config::parse("[safe]\n\tbareRepository = all\n").unwrap();
        assert!(check_safe_bare_repository(&cfg_all, &bare_paths, false).is_ok());

        let cfg_bad = Config::parse("[safe]\n\tbareRepository = bogus\n").unwrap();
        assert!(check_safe_bare_repository(&cfg_bad, &bare_paths, false).is_err());
    }

    #[test]
    fn parses_alternate_object_dirs_with_quotes() {
        let dirs = parse_alternate_dirs("/a/b:\"/c:d/e\"::/f");
        assert_eq!(
            dirs,
            vec![
                PathBuf::from("/a/b"),
                PathBuf::from("/c:d/e"),
                PathBuf::from("/f"),
            ]
        );
    }

    #[test]
    fn open_with_config_only_works_outside_and_inside_repo() {
        let (root, _gd) = temp_repo("cfg_only", false);
        fs::write(
            root.join(".git/config"),
            "[core]\n\trepositoryformatversion = 0\n\tbare = false\n[demo]\n\tkey = from-local\n",
        )
        .unwrap();

        let opts_in = GlobalOpts {
            chdirs: vec![root.clone()],
            config_overrides: vec![("demo.cli".into(), Some("from-cli".into()))],
            ..GlobalOpts::default()
        };
        let cfg_in = Repo::open_with_config_only(&opts_in).expect("open_with_config_only in repo");
        assert_eq!(cfg_in.get("demo.key").as_deref(), Some("from-local"));
        assert_eq!(cfg_in.get("demo.cli").as_deref(), Some("from-cli"));

        // Non-repo directory still loads config + `-c` overrides cleanly.
        let non_repo = env::temp_dir().join(format!(
            "rgit-cli-non-repo-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&non_repo);
        fs::create_dir_all(&non_repo).unwrap();
        let opts_out = GlobalOpts {
            chdirs: vec![non_repo.clone()],
            config_overrides: vec![("demo.only".into(), Some("yes".into()))],
            ..GlobalOpts::default()
        };
        let cfg_out =
            Repo::open_with_config_only(&opts_out).expect("open_with_config_only outside repo");
        assert_eq!(cfg_out.get("demo.only").as_deref(), Some("yes"));

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&non_repo);
    }
}
