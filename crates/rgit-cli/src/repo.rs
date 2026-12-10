//! Repository aggregate: opens every subsystem the CLI needs for one invocation.
//!
//! The CLI is the only place that knows about all crates; each library crate only sees the
//! pieces it needs. Nothing in this module holds global state.

use crate::cli_util::{adjust_path_for_prefix, CliError};
use crate::global::{env_bool, GlobalOpts};
use rgit_index_worktree::Index;
use rgit_odb_pack::Odb;
use rgit_refs_config::config::expand_tilde;
use rgit_refs_config::repo::{is_git_directory, parse_gitfile, resolve_common_dir};
use rgit_refs_config::{Config, IncludeContext, RefStore, RepoOverrides, RepoPaths};
use std::env;
use std::fs;
use std::io::Write;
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
    bare_worktree_conflict: bool,
    git_dir_was_gitfile: bool,
    explicit_git_dir_raw: Option<String>,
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
            .map(|v| parse_ceiling_dirs(&v))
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
        Self::open_at_with_safety(opts, start, true)
    }

    /// Opens a repository that the current process just created, skipping the
    /// `safe.directory` ownership check.
    ///
    /// Clone creates the destination itself and then needs the normal [`Repo`] facade only to
    /// run checkout/prefetch. Refusing that fresh directory because of an ambient ownership
    /// policy (or `GIT_TEST_ASSUME_DIFFERENT_OWNER`) would make a local clone fail after the
    /// repository was already initialised (t0033). Callers must never use this for a directory
    /// supplied by the user as an existing repository.
    pub fn open_at_created(opts: &GlobalOpts, start: &Path) -> Result<Repo, CliError> {
        Self::open_at_with_safety(opts, start, false)
    }

    fn open_at_with_safety(
        opts: &GlobalOpts,
        start: &Path,
        enforce_safe_directory: bool,
    ) -> Result<Repo, CliError> {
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
        Self::open_from_dir_with_safety(opts, &cur, enforce_safe_directory)
    }

    /// Applies `-C`, then attempts repository discovery without failing if not inside a Git
    /// repository.
    ///
    /// Returns `Ok(None)` when no repository is found and no explicit `--git-dir`/`GIT_DIR` was
    /// specified. Returns `Err` if an explicit `--git-dir`/`GIT_DIR` is invalid, if a `.git`
    /// gitfile is malformed/invalid, if `GIT_WORK_TREE` is invalid, or if safety checks fail.
    pub fn discover_optional(opts: &GlobalOpts) -> Result<Option<Repo>, CliError> {
        Self::apply_chdirs(opts)?;
        let cwd = env::current_dir()?;
        let overrides = Self::overrides(opts);
        let explicit_git_dir = overrides.git_dir.is_some();

        match discover_repo_layout(opts, &cwd, &overrides) {
            Ok(layout) => Ok(Some(Self::finish_open(opts, layout, cwd, true, true)?)),
            Err(DiscoverError::NotFound(msg)) => {
                if explicit_git_dir || opts.bare {
                    Err(CliError::fatal(msg))
                } else {
                    Ok(None)
                }
            }
            Err(DiscoverError::Fatal(err)) => Err(err),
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
            match discover_repo_layout(opts, &start, &overrides) {
                Ok(layout) => {
                    let gd = layout.paths.git_dir();
                    let cd = layout.paths.common_dir();
                    let ctx = build_include_context(gd, opts);
                    Config::load_with_context(Some(gd), Some(cd), &ctx)?
                }
                Err(_) => Config::load_without_repo()?,
            }
        } else {
            Config::load_without_repo()?
        };
        apply_env_config_parameters(&mut config)?;
        for (key, value) in &opts.config_overrides {
            config.add_command_override(key, value.as_deref());
        }
        Ok(config)
    }

    /// Discovers repository paths and object directory without eagerly opening every packfile
    /// (used by diagnostic commands like `count-objects` that must tolerate corrupt `.idx` files).
    pub fn open_paths_for_inspection(
        opts: &GlobalOpts,
    ) -> Result<(RepoPaths, PathBuf, PathBuf), CliError> {
        Self::apply_chdirs(opts)?;
        let cwd = env::current_dir()?;
        let overrides = Self::overrides(opts);
        let layout = discover_repo_layout(opts, &cwd, &overrides).map_err(|e| match e {
            DiscoverError::NotFound(msg) => CliError::fatal(msg),
            DiscoverError::Fatal(err) => err,
        })?;
        let paths = layout.paths;
        let explicit_git_dir = layout.explicit_git_dir_raw.is_some();

        let mut pre_config = Config::load_without_repo()?;
        apply_env_config_parameters(&mut pre_config)?;
        for (key, value) in &opts.config_overrides {
            pre_config.add_command_override(key, value.as_deref());
        }
        let repo_root_for_safe = paths.work_tree().unwrap_or_else(|| paths.git_dir());
        check_safe_directory(&pre_config, repo_root_for_safe)?;
        check_safe_bare_repository(&pre_config, &paths, explicit_git_dir)?;

        let object_dir = match env::var_os("GIT_OBJECT_DIRECTORY").filter(|v| !v.is_empty()) {
            Some(v) => resolve_rel(&cwd, Path::new(&v)),
            None => paths.object_dir(),
        };
        Ok((paths, cwd, object_dir))
    }

    /// Discovers the repository, enforces `safe.directory` / `safe.bareRepository`, emits
    /// `GIT_TRACE_SETUP` when enabled, and opens only the `RefStore` without eagerly scanning
    /// packfiles (`Odb::open`) or re-reading layered config a second time.
    pub fn open_refs_only(opts: &GlobalOpts) -> Result<(RepoPaths, RefStore), CliError> {
        Self::apply_chdirs(opts)?;
        let cwd = env::current_dir()?;
        let overrides = Self::overrides(opts);
        let layout = discover_repo_layout(opts, &cwd, &overrides).map_err(|e| match e {
            DiscoverError::NotFound(msg) => CliError::fatal(msg),
            DiscoverError::Fatal(err) => err,
        })?;
        let paths = layout.paths;
        let explicit_git_dir = layout.explicit_git_dir_raw.is_some();

        let mut pre_config = Config::load_without_repo()?;
        apply_env_config_parameters(&mut pre_config)?;
        for (key, value) in &opts.config_overrides {
            pre_config.add_command_override(key, value.as_deref());
        }
        let repo_root_for_safe = paths.work_tree().unwrap_or_else(|| paths.git_dir());
        check_safe_directory(&pre_config, repo_root_for_safe)?;
        check_safe_bare_repository(&pre_config, &paths, explicit_git_dir)?;

        let refs = RefStore::open(&paths)?;

        if env::var_os("GIT_TRACE_SETUP").is_some() {
            let prefix = paths.prefix_for(&cwd).unwrap_or_default();
            let trace_str = build_trace_setup_output(
                &paths,
                &cwd,
                &prefix,
                layout.git_dir_was_gitfile,
                layout.discovered_from_dot_git,
                layout.discovered_inside_git_dir,
                layout.has_explicit_or_config_worktree,
                layout.explicit_git_dir_raw.as_deref(),
            );
            write_git_trace("GIT_TRACE_SETUP", &trace_str);
        }

        Ok((paths, refs))
    }

    fn open_from_dir(opts: &GlobalOpts, cwd: &Path) -> Result<Repo, CliError> {
        Self::open_from_dir_with_safety(opts, cwd, true)
    }

    fn open_from_dir_with_safety(
        opts: &GlobalOpts,
        cwd: &Path,
        enforce_safe_directory: bool,
    ) -> Result<Repo, CliError> {
        let overrides = Self::overrides(opts);
        let layout = discover_repo_layout(opts, cwd, &overrides).map_err(|e| match e {
            DiscoverError::NotFound(msg) => CliError::fatal(msg),
            DiscoverError::Fatal(err) => err,
        })?;
        Self::finish_open(
            opts,
            layout,
            cwd.to_path_buf(),
            true,
            enforce_safe_directory,
        )
    }

    fn finish_open(
        opts: &GlobalOpts,
        layout: DiscoveredLayout,
        cwd: PathBuf,
        emit_trace: bool,
        enforce_safe_directory: bool,
    ) -> Result<Repo, CliError> {
        let paths = layout.paths;
        let explicit_git_dir = layout.explicit_git_dir_raw.is_some();

        // Load global+system config first to check safe.directory / safe.bareRepository before
        // trusting repository-local config, then load full layered config.
        let mut pre_config = Config::load_without_repo()?;
        apply_env_config_parameters(&mut pre_config)?;
        for (key, value) in &opts.config_overrides {
            pre_config.add_command_override(key, value.as_deref());
        }
        let repo_root_for_safe = paths.work_tree().unwrap_or_else(|| paths.git_dir());
        if enforce_safe_directory {
            check_safe_directory(&pre_config, repo_root_for_safe)?;
            check_safe_bare_repository(&pre_config, &paths, explicit_git_dir)?;
        }

        let ctx = build_include_context(paths.git_dir(), opts);
        let mut config =
            Config::load_with_context(Some(paths.git_dir()), Some(paths.common_dir()), &ctx)?;
        apply_env_config_parameters(&mut config)?;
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

        if emit_trace && env::var_os("GIT_TRACE_SETUP").is_some() {
            let trace_str = build_trace_setup_output(
                &paths,
                &cwd,
                &prefix,
                layout.git_dir_was_gitfile,
                layout.discovered_from_dot_git,
                layout.discovered_inside_git_dir,
                layout.has_explicit_or_config_worktree,
                layout.explicit_git_dir_raw.as_deref(),
            );
            write_git_trace("GIT_TRACE_SETUP", &trace_str);
        }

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
            bare_worktree_conflict: layout.bare_worktree_conflict,
            git_dir_was_gitfile: layout.git_dir_was_gitfile,
            explicit_git_dir_raw: layout.explicit_git_dir_raw,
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

    /// Reads the index for this worktree (honouring `GIT_INDEX_FILE`). A missing index is
    /// indistinguishable from an empty index in Git, so callers get a fresh `Index::new()`.
    pub fn index(&self) -> Result<Index, CliError> {
        match Index::read(&self.index_path) {
            Ok(index) => Ok(index),
            Err(rgit_index_worktree::Error::Io(err))
                if err.kind() == std::io::ErrorKind::NotFound =>
            {
                Ok(Index::new())
            }
            Err(err) => Err(CliError::from(err)),
        }
    }

    /// Working tree root, or a fatal error for a bare repository (or when `core.bare` and
    /// `core.worktree` conflict).
    pub fn work_tree(&self) -> Result<&Path, CliError> {
        if self.bare_worktree_conflict {
            return Err(CliError::fatal(
                "core.bare and core.worktree do not make sense",
            ));
        }
        self.paths
            .work_tree()
            .ok_or_else(|| CliError::fatal("this operation must be run in a work tree"))
    }

    /// True if `git_dir` was resolved via a `.git` gitfile.
    pub fn git_dir_was_gitfile(&self) -> bool {
        self.git_dir_was_gitfile
    }

    /// Raw `--git-dir` / `GIT_DIR` string if explicitly provided.
    pub fn explicit_git_dir_raw(&self) -> Option<&str> {
        self.explicit_git_dir_raw.as_deref()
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
/// (`""` or `"a/b/"`), preserving any trailing `'/'` directory marker (`t2205.3`).
pub fn relative_to_prefix(prefix: &str, repo_rel: &str) -> String {
    let trailing_slash = repo_rel.ends_with('/');
    let clean_prefix = prefix.trim_matches('/');
    let clean_rel = repo_rel.trim_matches('/');
    let mut result = if clean_prefix.is_empty() {
        clean_rel.to_string()
    } else if clean_rel == clean_prefix {
        ".".to_string()
    } else {
        let p_parts: Vec<&str> = clean_prefix.split('/').collect();
        let r_parts: Vec<&str> = if clean_rel.is_empty() {
            Vec::new()
        } else {
            clean_rel.split('/').collect()
        };
        let mut common = 0;
        while common < p_parts.len() && common < r_parts.len() && p_parts[common] == r_parts[common]
        {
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
    };
    if trailing_slash && !result.is_empty() && !result.ends_with('/') {
        result.push('/');
    }
    result
}

// ---------------------------------------------------------------------------
// Conditional include (`includeIf`) context with logical `$PWD` / `$HOME` parity
// ---------------------------------------------------------------------------

/// Builds an [`IncludeContext`] for `git_dir` using the logical `$PWD`-derived (or `$HOME`-aligned)
/// path alongside the current `HEAD` branch name (including unborn branches), so `includeIf`
/// conditions (`gitdir:`, `gitdir/i:`, `gitdir:~/`, `onbranch:`) evaluate accurately across
/// symlinked directories and macOS `/var` -> `/private/var`.
pub fn build_include_context(git_dir: &Path, opts: &GlobalOpts) -> IncludeContext {
    let logical_gd = compute_logical_git_dir(git_dir, opts);
    let branch = read_head_branch_name(git_dir);
    IncludeContext {
        git_dir: Some(logical_gd),
        branch,
    }
}

fn read_head_branch_name(git_dir: &Path) -> Option<String> {
    let head = fs::read_to_string(git_dir.join("HEAD")).ok()?;
    let target = head.trim().strip_prefix("ref:")?.trim();
    target.strip_prefix("refs/heads/").map(str::to_string)
}

fn apply_chdirs_lexical(base: &Path, chdirs: &[PathBuf]) -> PathBuf {
    let mut cur = base.to_path_buf();
    for dir in chdirs {
        if dir.as_os_str().is_empty() {
            continue;
        }
        cur = if dir.is_absolute() {
            dir.clone()
        } else {
            cur.join(dir)
        };
    }
    normalize_lexical(&cur)
}

fn logical_cwd_for_opts(opts: &GlobalOpts) -> Option<PathBuf> {
    let pwd_os = env::var_os("PWD")?;
    let pwd = PathBuf::from(pwd_os);
    if !pwd.is_absolute() {
        return None;
    }
    let cur_dir = env::current_dir().ok()?;
    let cur_canon = fs::canonicalize(&cur_dir).ok()?;

    let pwd_after = apply_chdirs_lexical(&pwd, &opts.chdirs);
    if let Ok(c) = fs::canonicalize(&pwd_after) {
        if c == cur_canon {
            return Some(pwd_after);
        }
        let cur_after = apply_chdirs_lexical(&cur_dir, &opts.chdirs);
        if let Ok(ca) = fs::canonicalize(&cur_after) {
            if c == ca {
                return Some(pwd_after);
            }
        }
    }

    if let Ok(pwd_canon) = fs::canonicalize(&pwd) {
        if let Ok(rel) = cur_canon.strip_prefix(&pwd_canon) {
            let cand = if rel.as_os_str().is_empty() {
                normalize_lexical(&pwd)
            } else {
                normalize_lexical(&pwd.join(rel))
            };
            if fs::canonicalize(&cand).ok().as_deref() == Some(cur_canon.as_path()) {
                return Some(cand);
            }
        }
    }

    None
}

fn compute_logical_git_dir(git_dir: &Path, opts: &GlobalOpts) -> PathBuf {
    let norm_gd = normalize_lexical(git_dir);
    let canon_gd = fs::canonicalize(&norm_gd).unwrap_or_else(|_| norm_gd.clone());

    // If `git_dir` already preserves an uncanonicalized symlink path (e.g. explicit `GIT_DIR`),
    // keep it so `match_gitdir` sees both the raw symlink path and the canonicalized path.
    if norm_gd != canon_gd {
        return norm_gd;
    }

    if let Some(lcwd) = logical_cwd_for_opts(opts) {
        for anc in lcwd.ancestors() {
            if anc == Path::new("/") || anc.as_os_str().is_empty() {
                break;
            }
            if let Ok(canon_anc) = fs::canonicalize(anc) {
                if let Ok(rel) = canon_gd.strip_prefix(&canon_anc) {
                    let cand = if rel.as_os_str().is_empty() {
                        anc.to_path_buf()
                    } else {
                        anc.join(rel)
                    };
                    let cand = normalize_lexical(&cand);
                    if cand != canon_gd
                        && fs::canonicalize(&cand).ok().as_deref() == Some(canon_gd.as_path())
                    {
                        return cand;
                    }
                }
            }
        }
    }

    // Fallback: if `git_dir` sits under `$HOME` and `$HOME` contains symlinks (such as macOS
    // `/var` -> `/private/var`), rewrite the canonical `$HOME` prefix back to `$HOME`.
    if let Some(home_os) = env::var_os("HOME") {
        let home = normalize_lexical(Path::new(&home_os));
        if home.is_absolute() {
            if let Ok(canon_home) = fs::canonicalize(&home) {
                if canon_home != home {
                    if let Ok(rel) = canon_gd.strip_prefix(&canon_home) {
                        let cand = if rel.as_os_str().is_empty() {
                            home
                        } else {
                            home.join(rel)
                        };
                        if fs::canonicalize(&cand).ok().as_deref() == Some(canon_gd.as_path()) {
                            return normalize_lexical(&cand);
                        }
                    }
                }
            }
        }
    }

    norm_gd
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
// Trace output (`GIT_TRACE`, `GIT_TRACE_SETUP`), ceiling dirs, config params,
// and upstream-faithful repository discovery
// ---------------------------------------------------------------------------

/// Parses `GIT_CEILING_DIRECTORIES` matching upstream Git's symlink resolution rule:
/// entries before the first empty `:` entry are canonicalized (resolving symlinks);
/// entries after the first empty `:` entry are kept lexically without resolving symlinks.
pub fn parse_ceiling_dirs(raw: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut resolve_symlinks = true;
    for entry in raw.split(':') {
        if entry.is_empty() {
            resolve_symlinks = false;
            continue;
        }
        let p = Path::new(entry);
        if !p.is_absolute() {
            continue;
        }
        if resolve_symlinks {
            let resolved = fs::canonicalize(p).unwrap_or_else(|_| normalize_lexical(p));
            out.push(resolved);
        } else {
            out.push(normalize_lexical(p));
        }
    }
    out
}

/// Parses `GIT_CONFIG_PARAMETERS` using shell-style word splitting where adjacent
/// single-quoted and unquoted segments concatenate into a single word (e.g.
/// `'safe.directory'='/path/to/repo'` -> `("safe.directory", Some("/path/to/repo"))`).
pub fn parse_git_config_parameters(raw: &str) -> Result<Vec<(String, Option<String>)>, CliError> {
    let mut out = Vec::new();
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let mut word = String::new();
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            if bytes[i] == b'\'' {
                i += 1;
                let mut closed = false;
                while i < bytes.len() {
                    if bytes[i] == b'\'' {
                        i += 1;
                        closed = true;
                        break;
                    }
                    let ch = raw[i..].chars().next().unwrap();
                    word.push(ch);
                    i += ch.len_utf8();
                }
                if !closed {
                    return Err(CliError::fatal("bogus format in GIT_CONFIG_PARAMETERS"));
                }
            } else if bytes[i] == b'\\' && i + 1 < bytes.len() {
                i += 1;
                let ch = raw[i..].chars().next().unwrap();
                word.push(ch);
                i += ch.len_utf8();
            } else {
                let ch = raw[i..].chars().next().unwrap();
                word.push(ch);
                i += ch.len_utf8();
            }
        }
        if let Some((k, v)) = word.split_once('=') {
            if !k.is_empty() {
                out.push((k.to_string(), Some(v.to_string())));
            }
        } else if !word.is_empty() {
            out.push((word, None));
        }
    }
    Ok(out)
}

/// Applies properly shell-unquoted `GIT_CONFIG_PARAMETERS` onto `config`.
pub fn apply_env_config_parameters(config: &mut Config) -> Result<(), CliError> {
    let Ok(raw) = env::var("GIT_CONFIG_PARAMETERS") else {
        return Ok(());
    };
    if raw.trim().is_empty() {
        return Ok(());
    }
    for (k, v) in parse_git_config_parameters(&raw)? {
        config.add_command_override(&k, v.as_deref());
    }
    Ok(())
}

/// Writes `content` to the trace target specified by environment variable `env_var`
/// (`GIT_TRACE`, `GIT_TRACE_SETUP`, etc.):
/// - unset, empty, `0`, `false`, `off`, `no`: disabled;
/// - `1`, `2`, `true`, `yes`, `on`: writes to stderr;
/// - any path string (e.g. `/tmp/trace`): appends to that file.
pub fn write_git_trace(env_var: &str, content: &str) {
    let Ok(val) = env::var(env_var) else {
        return;
    };
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return;
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "no" => {}
        "1" | "2" | "true" | "yes" | "on" => {
            eprint!("{}", content);
        }
        _ => {
            if let Ok(mut file) = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(trimmed)
            {
                let _ = file.write_all(content.as_bytes());
            }
        }
    }
}

/// Formats the five `setup:` lines emitted by `GIT_TRACE_SETUP` matching Git 2.39.5.
pub fn format_trace_setup(
    git_dir: &str,
    git_common_dir: &str,
    worktree: Option<&str>,
    cwd: &str,
    prefix: Option<&str>,
) -> String {
    format!(
        "setup: git_dir: {}\n\
         setup: git_common_dir: {}\n\
         setup: worktree: {}\n\
         setup: cwd: {}\n\
         setup: prefix: {}\n",
        git_dir,
        git_common_dir,
        worktree.unwrap_or("(null)"),
        cwd,
        prefix.filter(|p| !p.is_empty()).unwrap_or("(null)"),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_trace_setup_output(
    paths: &RepoPaths,
    orig_cwd: &Path,
    prefix: &str,
    git_dir_was_gitfile: bool,
    discovered_from_dot_git: bool,
    discovered_inside_git_dir: bool,
    has_explicit_or_config_worktree: bool,
    explicit_git_dir_raw: Option<&str>,
) -> String {
    let norm_cwd = normalize_lexical(orig_cwd);
    let norm_gd = normalize_lexical(paths.git_dir());
    let norm_cd = normalize_lexical(paths.common_dir());

    let inside_work_tree = paths
        .work_tree()
        .map(|wt| is_same_or_child(&norm_cwd, &normalize_lexical(wt)))
        .unwrap_or(false);

    let (effective_cwd, trace_prefix) = if inside_work_tree {
        let wt = normalize_lexical(paths.work_tree().unwrap());
        let pfx = if prefix.is_empty() { None } else { Some(prefix) };
        (wt, pfx)
    } else {
        (norm_cwd.clone(), None)
    };

    let chdir_happened = effective_cwd != norm_cwd;
    let trace_git_dir = if git_dir_was_gitfile {
        norm_gd.to_string_lossy().into_owned()
    } else if chdir_happened {
        if discovered_from_dot_git
            && !has_explicit_or_config_worktree
            && norm_gd == effective_cwd.join(".git")
        {
            ".git".to_string()
        } else {
            norm_gd.to_string_lossy().into_owned()
        }
    } else if let Some(raw) = explicit_git_dir_raw {
        raw.to_string()
    } else if discovered_inside_git_dir && norm_gd == norm_cwd {
        ".".to_string()
    } else if discovered_from_dot_git && norm_gd == norm_cwd.join(".git") {
        ".git".to_string()
    } else {
        norm_gd.to_string_lossy().into_owned()
    };

    let trace_common_dir = if norm_cd == norm_gd {
        trace_git_dir.clone()
    } else {
        norm_cd.to_string_lossy().into_owned()
    };

    let wt_owned = paths
        .work_tree()
        .map(|w| normalize_lexical(w).to_string_lossy().into_owned());
    let cwd_str = effective_cwd.to_string_lossy().into_owned();

    format_trace_setup(
        &trace_git_dir,
        &trace_common_dir,
        wt_owned.as_deref(),
        &cwd_str,
        trace_prefix,
    )
}

fn is_same_or_child(child: &Path, parent: &Path) -> bool {
    if child == parent || child.starts_with(parent) {
        return true;
    }
    if let (Ok(cc), Ok(cp)) = (fs::canonicalize(child), fs::canonicalize(parent)) {
        return cc == cp || cc.starts_with(&cp);
    }
    false
}

enum DiscoverError {
    NotFound(String),
    Fatal(CliError),
}

struct DiscoveredLayout {
    paths: RepoPaths,
    git_dir_was_gitfile: bool,
    discovered_from_dot_git: bool,
    discovered_inside_git_dir: bool,
    has_explicit_or_config_worktree: bool,
    bare_worktree_conflict: bool,
    explicit_git_dir_raw: Option<String>,
}

fn discover_repo_layout(
    opts: &GlobalOpts,
    cwd: &Path,
    overrides: &RepoOverrides,
) -> Result<DiscoveredLayout, DiscoverError> {
    let abs_start = if cwd.is_absolute() {
        normalize_lexical(cwd)
    } else {
        let cur = env::current_dir().map_err(|e| DiscoverError::Fatal(CliError::from(e)))?;
        normalize_lexical(&cur.join(cwd))
    };

    let explicit_git_dir_raw = overrides
        .git_dir
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned());

    let mut git_dir_was_gitfile = false;
    let mut discovered_from_dot_git = false;
    let mut discovered_inside_git_dir = false;
    let mut discovered_work_tree: Option<PathBuf> = None;

    let git_dir: PathBuf = if let Some(ref explicit_gd) = overrides.git_dir {
        let raw_path = if explicit_gd.is_absolute() {
            normalize_lexical(explicit_gd)
        } else {
            normalize_lexical(&abs_start.join(explicit_gd))
        };
        let gd = if raw_path.is_file() {
            git_dir_was_gitfile = true;
            parse_gitfile(&raw_path).map_err(|e| DiscoverError::Fatal(CliError::fatal(e.to_string())))?
        } else {
            raw_path
        };
        if !is_git_directory(&gd) {
            return Err(DiscoverError::Fatal(CliError::fatal(format!(
                "not a git repository: '{}'",
                explicit_gd.display()
            ))));
        }
        gd
    } else if overrides.bare {
        if overrides.work_tree.is_some() {
            return Err(DiscoverError::Fatal(CliError::fatal(
                "cannot specify both --bare and --work-tree",
            )));
        }
        if !is_git_directory(&abs_start) {
            return Err(DiscoverError::Fatal(CliError::fatal(format!(
                "not a git repository: '{}'",
                abs_start.display()
            ))));
        }
        discovered_inside_git_dir = true;
        abs_start.clone()
    } else {
        let ceiling_len = longest_matching_ceiling(&abs_start, &overrides.ceiling_dirs);
        let mut cur = abs_start.as_path();
        let mut found: Option<PathBuf> = None;

        loop {
            let dot_git = cur.join(".git");
            if let Ok(meta) = fs::symlink_metadata(&dot_git) {
                let is_file = meta.is_file() || (meta.file_type().is_symlink() && dot_git.is_file());
                let is_dir = meta.is_dir() || (meta.file_type().is_symlink() && dot_git.is_dir());
                if is_file {
                    let gd = parse_gitfile(&dot_git)
                        .map_err(|e| DiscoverError::Fatal(CliError::fatal(e.to_string())))?;
                    if !is_git_directory(&gd) {
                        return Err(DiscoverError::Fatal(CliError::fatal(format!(
                            "not a git repository: {}",
                            gd.display()
                        ))));
                    }
                    git_dir_was_gitfile = true;
                    discovered_from_dot_git = true;
                    discovered_work_tree = Some(cur.to_path_buf());
                    found = Some(gd);
                    break;
                } else if is_dir && is_git_directory(&dot_git) {
                    discovered_from_dot_git = true;
                    discovered_work_tree = Some(cur.to_path_buf());
                    found = Some(dot_git);
                    break;
                }
            }

            if is_git_directory(cur) {
                discovered_inside_git_dir = true;
                found = Some(cur.to_path_buf());
                break;
            }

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

        match found {
            Some(gd) => gd,
            None => {
                return Err(DiscoverError::NotFound(
                    "not a git repository (or any of the parent directories): .git".to_string(),
                ));
            }
        }
    };

    let is_linked_worktree = git_dir.join("commondir").is_file();
    let mut common_dir = resolve_common_dir(&git_dir)
        .map_err(|e| DiscoverError::Fatal(CliError::fatal(e.to_string())))?;
    if explicit_git_dir_raw.is_some() {
        if let Some(raw_cd) = env::var_os("GIT_COMMON_DIR").filter(|v| !v.is_empty()) {
            common_dir = resolve_rel(&abs_start, Path::new(&raw_cd));
        }
    }

    // Read core.bare and core.worktree from <common_dir>/config (plus <git_dir>/config.worktree
    // when extensions.worktreeConfig = true, plus CLI/env overrides).
    let (config_bare, effective_config_worktree) =
        read_repo_layout_config(&git_dir, &common_dir, is_linked_worktree, opts);

    let mut bare_worktree_conflict = false;
    let has_explicit_or_config_worktree =
        overrides.work_tree.is_some() || effective_config_worktree.is_some();

    let (work_tree, is_bare) = if overrides.bare {
        if overrides.work_tree.is_some() {
            return Err(DiscoverError::Fatal(CliError::fatal(
                "cannot specify both --bare and --work-tree",
            )));
        }
        (None, true)
    } else if let Some(ref wt_raw) = overrides.work_tree {
        let wt = realpath_allow_missing_leaf(&abs_start, wt_raw)
            .map_err(DiscoverError::Fatal)?;
        (Some(wt), false)
    } else if config_bare == Some(true) && effective_config_worktree.is_some() {
        // Defer error until a command actually requests a work tree (`t1510 #20b/c` vs `#20d`).
        bare_worktree_conflict = true;
        (None, true)
    } else if let Some(ref raw_wt) = effective_config_worktree {
        let p = Path::new(raw_wt);
        let joined = if p.is_absolute() {
            normalize_lexical(p)
        } else {
            normalize_lexical(&git_dir.join(p))
        };
        let resolved = fs::canonicalize(&joined).unwrap_or(joined);
        (Some(resolved), false)
    } else if config_bare == Some(true) {
        (None, true)
    } else if let Some(wt) = discovered_work_tree {
        (Some(wt), false)
    } else if explicit_git_dir_raw.is_some() {
        (Some(abs_start.clone()), false)
    } else {
        // Discovered directly inside a git directory (bare repo or inside `.git` itself):
        // no work tree is active (`t1510 #16a`, `#16b`, `#16d`, `#16e`).
        (None, config_bare.unwrap_or(true))
    };

    let paths = RepoPaths::from_parts(git_dir, common_dir, work_tree, is_bare);
    Ok(DiscoveredLayout {
        paths,
        git_dir_was_gitfile,
        discovered_from_dot_git,
        discovered_inside_git_dir,
        has_explicit_or_config_worktree,
        bare_worktree_conflict,
        explicit_git_dir_raw,
    })
}

fn read_repo_layout_config(
    git_dir: &Path,
    common_dir: &Path,
    is_linked_worktree: bool,
    opts: &GlobalOpts,
) -> (Option<bool>, Option<String>) {
    let cfg_path = common_dir.join("config");
    let local_cfg = if cfg_path.is_file() {
        Config::from_file(&cfg_path).unwrap_or_default()
    } else {
        Config::new()
    };
    let wt_enabled = local_cfg
        .get_bool("extensions.worktreeconfig")
        .and_then(|r| r.ok())
        .unwrap_or(false);

    let wt_cfg = if wt_enabled {
        let wt_path = git_dir.join("config.worktree");
        if wt_path.is_file() {
            Config::from_file(&wt_path).ok()
        } else {
            None
        }
    } else {
        None
    };

    let mut ov_cfg = Config::new();
    let _ = apply_env_config_parameters(&mut ov_cfg);
    for (k, v) in &opts.config_overrides {
        ov_cfg.add_command_override(k, v.as_deref());
    }

    // In a linked worktree without `extensions.worktreeConfig`, `core.bare` in shared
    // `<common_dir>/config` applies to the main repository only (so linked worktrees of a
    // bare main repo still have a working tree, `t2402.19-21`). Once
    // `extensions.worktreeConfig` is enabled, shared `core.bare` applies to all worktrees
    // unless overridden in `<git_dir>/config.worktree` (`t2404.10-11`).
    let local_bare = if !is_linked_worktree || wt_enabled {
        local_cfg.get_bool("core.bare").and_then(|r| r.ok())
    } else {
        None
    };
    let wt_bare = wt_cfg
        .as_ref()
        .and_then(|c| c.get_bool("core.bare"))
        .and_then(|r| r.ok());
    let ov_bare = ov_cfg.get_bool("core.bare").and_then(|r| r.ok());
    let bare = ov_bare.or(wt_bare).or(local_bare);

    // In a linked worktree (`<git_dir>/commondir` exists), `core.worktree` in the shared
    // common config applies to the main worktree, not this linked checkout (`t1501.36`),
    // while per-worktree `config.worktree` or CLI/env overrides apply to the active worktree.
    let local_wt = local_cfg.get("core.worktree").filter(|s| !s.is_empty());
    let wt_wt = wt_cfg
        .as_ref()
        .and_then(|c| c.get("core.worktree"))
        .filter(|s| !s.is_empty());
    let ov_wt = ov_cfg.get("core.worktree").filter(|s| !s.is_empty());
    let effective_wt = if ov_wt.is_some() {
        ov_wt
    } else if wt_wt.is_some() {
        wt_wt
    } else if !is_linked_worktree {
        local_wt
    } else {
        None
    };

    (bare, effective_wt)
}

/// Resolves `raw` relative to `base` following Git's `strbuf_realpath` semantics:
/// if `raw` itself exists, canonicalizes it; otherwise its parent directory MUST exist
/// (matching `t1501.38` for `/.invalid/work/tree` and `t1510 #13` for `non-existent-too`).
fn realpath_allow_missing_leaf(base: &Path, raw: &Path) -> Result<PathBuf, CliError> {
    let joined = if raw.is_absolute() {
        normalize_lexical(raw)
    } else {
        normalize_lexical(&base.join(raw))
    };
    if let Ok(canon) = fs::canonicalize(&joined) {
        return Ok(canon);
    }
    if let (Some(parent), Some(leaf)) = (joined.parent(), joined.file_name()) {
        if let Ok(canon_parent) = fs::canonicalize(parent) {
            return Ok(canon_parent.join(leaf));
        }
    }
    Err(CliError::fatal(format!(
        "Invalid path '{}': No such file or directory",
        raw.display()
    )))
}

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

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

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
        assert_eq!(repo.display_path("crates/core/"), "./");
        assert_eq!(repo.display_path("crates/other/"), "../other/");
        assert_eq!(relative_to_prefix("", "repo/"), "repo/");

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

    #[test]
    fn ceiling_dirs_canonicalizes_before_empty_colon_and_preserves_after() {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let base = env::temp_dir().join(format!(
            "rgit-cli-ceiling-test-{}-{}",
            std::process::id(),
            n
        ));
        let _ = fs::remove_dir_all(&base);
        let real_a = base.join("real_a");
        let real_b = base.join("real_b");
        fs::create_dir_all(&real_a).unwrap();
        fs::create_dir_all(&real_b).unwrap();

        let link_a = base.join("link_a");
        let link_b = base.join("link_b");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&real_a, &link_a).unwrap();
            std::os::unix::fs::symlink(&real_b, &link_b).unwrap();
        }

        let raw = format!(
            "{}:relative/skip::{}:relative2",
            link_a.display(),
            link_b.display()
        );
        let parsed = parse_ceiling_dirs(&raw);
        let canon_real_a = fs::canonicalize(&real_a).unwrap();
        let lexical_link_b = normalize_lexical(&link_b);

        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0], canon_real_a, "before empty `:` must resolve symlinks");
        assert_eq!(parsed[1], lexical_link_b, "after empty `:` must keep symlink unresolved");
        assert_ne!(parsed[1], fs::canonicalize(&real_b).unwrap());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn git_config_parameters_shell_quoting_and_concatenation() {
        let parsed = parse_git_config_parameters(
            "'safe.directory'='/path/to/repo' 'user.name'='O'\\''Brien' core.bare=true 'flag.only'",
        )
        .expect("parse valid params");
        assert_eq!(
            parsed,
            vec![
                ("safe.directory".to_string(), Some("/path/to/repo".to_string())),
                ("user.name".to_string(), Some("O'Brien".to_string())),
                ("core.bare".to_string(), Some("true".to_string())),
                ("flag.only".to_string(), None),
            ]
        );

        let err = parse_git_config_parameters("'unterminated=val").expect_err("must reject");
        assert_eq!(err.code, 128);
    }

    #[test]
    fn trace_setup_formatting_matches_upstream_fields() {
        let with_wt = format_trace_setup(
            ".git",
            ".git",
            Some("/tmp/repo"),
            "/tmp/repo",
            Some("sub/dir/"),
        );
        assert_eq!(
            with_wt,
            "setup: git_dir: .git\n\
             setup: git_common_dir: .git\n\
             setup: worktree: /tmp/repo\n\
             setup: cwd: /tmp/repo\n\
             setup: prefix: sub/dir/\n"
        );

        let bare = format_trace_setup(".", ".", None, "/tmp/bare.git", Some(""));
        assert_eq!(
            bare,
            "setup: git_dir: .\n\
             setup: git_common_dir: .\n\
             setup: worktree: (null)\n\
             setup: cwd: /tmp/bare.git\n\
             setup: prefix: (null)\n"
        );
    }

    #[test]
    fn discovery_defers_bare_worktree_conflict_and_rejects_invalid_worktree() {
        let (root, gd) = temp_repo("bare_wt_conflict", false);
        fs::write(
            gd.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tbare = true\n\tworktree = ../wt\n",
        )
        .unwrap();

        let opts = GlobalOpts::default();
        let repo = Repo::open_at(&opts, &root).expect("discovery defers bare+worktree conflict");
        assert!(repo.paths().is_bare());
        let wt_err = repo.work_tree().expect_err("work_tree() must surface conflict");
        assert_eq!(wt_err.code, 128);
        assert!(wt_err.message.contains("core.bare and core.worktree"));

        let bad_wt_opts = GlobalOpts {
            work_tree: Some(PathBuf::from("/.invalid/work/tree")),
            ..GlobalOpts::default()
        };
        let err = Repo::open_at(&bad_wt_opts, &root).expect_err("invalid GIT_WORK_TREE must fail");
        assert_eq!(err.code, 128);

        let _ = fs::remove_dir_all(&root);
    }
}
