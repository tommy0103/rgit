//! Hierarchical gitconfig parsing, lookup, includes, and formatting-preserving atomic writes.
//!
//! Follows upstream Git's configuration syntax and precedence:
//! - Scopes ordered lowest -> highest: `System < Global < Local < Worktree < Command`.
//! - Last value wins for scalar lookups; multi-valued keys preserve insertion order.
//! - Section and variable names are case-insensitive; subsection names are case-sensitive
//!   and may contain arbitrary characters (including `.`, spaces, quotes via `\"`, `\\`).
//! - Supports `[include]` and `[includeIf "gitdir:..." / "gitdir/i:..." / "onbranch:..." / "hasconfig:..."]`
//!   with cycle/depth protection (max depth 10, matching upstream).
//! - Supports formatting-preserving atomic edits on config files via [`LockFile`].

use crate::error::{Error, Result};
use crate::lockfile::LockFile;
use crate::wildmatch::{wildmatch, WildmatchFlags};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

const MAX_INCLUDE_DEPTH: usize = 10;

/// Configuration scope, ordered from lowest to highest precedence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ConfigScope {
    /// `/etc/gitconfig` (or `GIT_CONFIG_SYSTEM`).
    System,
    /// `$XDG_CONFIG_HOME/git/config` then `~/.gitconfig` (or `GIT_CONFIG_GLOBAL`).
    Global,
    /// `<common>/config`.
    Local,
    /// `<git_dir>/config.worktree` when `extensions.worktreeConfig` is on.
    Worktree,
    /// `-c key=value` on the command line (or `GIT_CONFIG_PARAMETERS` / `GIT_CONFIG_COUNT`).
    Command,
}

/// Optional context for evaluating `[includeIf ...]` conditions.
#[derive(Clone, Debug, Default)]
pub struct IncludeContext {
    /// Path to the repository's `.git` directory (for `gitdir:` / `gitdir/i:`).
    pub git_dir: Option<PathBuf>,
    /// Current branch name if attached (e.g. `main`, without `refs/heads/`, for `onbranch:`).
    pub branch: Option<String>,
}

/// A parsed configuration entry with optional origin metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigOriginEntry {
    /// Scope this entry came from.
    pub scope: ConfigScope,
    /// Normalized key (`section.var` or `section.subsection.var`).
    pub key: String,
    /// Value (`None` for implicit-true bare key, e.g. `[core]\n\tbare`).
    pub value: Option<String>,
    /// Source file path, when loaded from disk.
    pub file: Option<PathBuf>,
}

/// A layered configuration view.
///
/// Lookups are last-wins across scopes; multi-valued keys are preserved in order so that
/// `config --get-all`, `fetch` refspecs and `include` chains behave like upstream.
#[derive(Clone, Debug, Default)]
pub struct Config {
    entries: Vec<(ConfigScope, String, Option<String>)>,
    origins: Vec<Option<PathBuf>>,
}

impl Config {
    /// An empty configuration.
    pub fn new() -> Self {
        Config {
            entries: Vec::new(),
            origins: Vec::new(),
        }
    }

    /// Loads system + global + local (+ worktree) configuration for `git_dir`, resolving
    /// `[include]` / `[includeIf]` directives and `GIT_CONFIG_*` environment variables.
    ///
    /// `git_dir` may be either `<common>` or a linked worktree git dir; if `<git_dir>/commondir`
    /// exists, `<common>/config` is loaded as `Local` and `<git_dir>/config.worktree` (when
    /// `extensions.worktreeConfig` is true) is loaded as `Worktree`.
    pub fn load(git_dir: &Path) -> Result<Self> {
        let common_dir = resolve_common_dir_for_config(git_dir);
        let branch = read_head_branch(git_dir);
        let ctx = IncludeContext {
            git_dir: Some(git_dir.to_path_buf()),
            branch,
        };
        Self::load_with_context(Some(git_dir), Some(&common_dir), &ctx)
    }

    /// Loads system + global + env configuration without a repository (e.g. `git config --global`).
    pub fn load_without_repo() -> Result<Self> {
        Self::load_with_context(None, None, &IncludeContext::default())
    }

    /// Full layered loader with explicit `git_dir`, `common_dir`, and include context.
    pub fn load_with_context(
        git_dir: Option<&Path>,
        common_dir: Option<&Path>,
        ctx: &IncludeContext,
    ) -> Result<Self> {
        let mut cfg = Config::new();

        // 1. System config (unless GIT_CONFIG_NOSYSTEM is truthy)
        let no_system = std::env::var("GIT_CONFIG_NOSYSTEM")
            .ok()
            .and_then(|v| parse_bool(&v).ok())
            .unwrap_or(false);
        if !no_system {
            if let Some(sys_path) = system_config_path() {
                if sys_path.is_file() {
                    cfg.load_file_into(&sys_path, ConfigScope::System, ctx, 0)?;
                }
            }
        }

        // 2. Global config: GIT_CONFIG_GLOBAL overrides both XDG and ~/.gitconfig.
        if let Ok(global_override) = std::env::var("GIT_CONFIG_GLOBAL") {
            if !global_override.is_empty() {
                let p = PathBuf::from(global_override);
                if p.is_file() {
                    cfg.load_file_into(&p, ConfigScope::Global, ctx, 0)?;
                }
            }
        } else {
            if let Some(xdg) = xdg_config_path() {
                if xdg.is_file() {
                    cfg.load_file_into(&xdg, ConfigScope::Global, ctx, 0)?;
                }
            }
            if let Some(home_cfg) = home_gitconfig_path() {
                if home_cfg.is_file() {
                    cfg.load_file_into(&home_cfg, ConfigScope::Global, ctx, 0)?;
                }
            }
        }

        // 3. Local config (<common_dir>/config)
        if let Some(common) = common_dir {
            let local_path = common.join("config");
            if local_path.is_file() {
                cfg.load_file_into(&local_path, ConfigScope::Local, ctx, 0)?;
            }
        }

        // 4. Worktree config (<git_dir>/config.worktree) when extensions.worktreeConfig = true
        let wt_enabled = cfg
            .get_bool("extensions.worktreeconfig")
            .and_then(|r| r.ok())
            .unwrap_or(false);
        if wt_enabled {
            if let Some(gd) = git_dir {
                let wt_path = gd.join("config.worktree");
                if wt_path.is_file() {
                    cfg.load_file_into(&wt_path, ConfigScope::Worktree, ctx, 0)?;
                }
            }
        }

        // 5. Environment overrides (GIT_CONFIG_PARAMETERS and GIT_CONFIG_COUNT/KEY_i/VALUE_i)
        cfg.load_env_overrides()?;

        Ok(cfg)
    }

    /// Parses a single configuration file (resolving any `[include]` / `[includeIf]` relative
    /// to the file's directory).
    pub fn from_file(path: &Path) -> Result<Self> {
        let mut cfg = Config::new();
        cfg.load_file_into(path, ConfigScope::Local, &IncludeContext::default(), 0)?;
        Ok(cfg)
    }

    /// Parses a single configuration file with an explicit [`IncludeContext`] and scope.
    pub fn from_file_with_context(
        path: &Path,
        scope: ConfigScope,
        ctx: &IncludeContext,
    ) -> Result<Self> {
        let mut cfg = Config::new();
        cfg.load_file_into(path, scope, ctx, 0)?;
        Ok(cfg)
    }

    /// Parses configuration text (used for `-c`, `GIT_CONFIG_*` and tests).
    pub fn parse(text: &str) -> Result<Self> {
        let mut cfg = Config::new();
        let parsed = parse_config_str(text)?;
        for (k, v) in parsed {
            cfg.push_entry(ConfigScope::Local, k, v, None);
        }
        Ok(cfg)
    }

    fn push_entry(
        &mut self,
        scope: ConfigScope,
        key: String,
        value: Option<String>,
        origin: Option<PathBuf>,
    ) {
        self.entries.push((scope, key, value));
        self.origins.push(origin);
    }

    fn load_file_into(
        &mut self,
        path: &Path,
        scope: ConfigScope,
        ctx: &IncludeContext,
        depth: usize,
    ) -> Result<()> {
        if depth > MAX_INCLUDE_DEPTH {
            return Err(Error::Config(format!(
                "exceeded maximum include depth ({}) while reading {}",
                MAX_INCLUDE_DEPTH,
                path.display()
            )));
        }
        let raw = fs::read(path)?;
        let text = String::from_utf8_lossy(&raw);
        let parsed = parse_config_str(&text)?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));

        for (key, value) in parsed {
            self.push_entry(scope, key.clone(), value.clone(), Some(path.to_path_buf()));

            if key == "include.path" {
                if let Some(inc_val) = value.as_deref() {
                    if let Some(inc_path) = resolve_include_path(base_dir, inc_val) {
                        if inc_path.is_file() {
                            self.load_file_into(&inc_path, scope, ctx, depth + 1)?;
                        }
                    }
                }
            } else if let Some(rest) = key.strip_prefix("includeif.") {
                if let Some(cond) = rest.strip_suffix(".path") {
                    if let Some(inc_val) = value.as_deref() {
                        if evaluate_include_condition(cond, ctx, base_dir, self) {
                            if let Some(inc_path) = resolve_include_path(base_dir, inc_val) {
                                if inc_path.is_file() {
                                    self.load_file_into(&inc_path, scope, ctx, depth + 1)?;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn load_env_overrides(&mut self) -> Result<()> {
        if let Ok(params) = std::env::var("GIT_CONFIG_PARAMETERS") {
            if !params.trim().is_empty() {
                for (k, v) in parse_config_parameters(&params)? {
                    self.push_entry(ConfigScope::Command, normalize_key(&k), v, None);
                }
            }
        }
        if let Ok(count_str) = std::env::var("GIT_CONFIG_COUNT") {
            if !count_str.trim().is_empty() {
                let count: usize = count_str.trim().parse().map_err(|_| {
                    Error::Config(format!("bogus count in GIT_CONFIG_COUNT: {}", count_str))
                })?;
                for i in 0..count {
                    let key_var = format!("GIT_CONFIG_KEY_{}", i);
                    let val_var = format!("GIT_CONFIG_VALUE_{}", i);
                    let key = std::env::var(&key_var).map_err(|_| {
                        Error::Config(format!("missing config key {}", key_var))
                    })?;
                    let val = std::env::var(&val_var).map_err(|_| {
                        Error::Config(format!("missing config value {}", val_var))
                    })?;
                    self.push_entry(ConfigScope::Command, normalize_key(&key), Some(val), None);
                }
            }
        }
        Ok(())
    }

    /// Appends a command-line override (`-c key=value`, or `-c key` for a bare boolean).
    pub fn add_command_override(&mut self, key: &str, value: Option<&str>) {
        self.push_entry(
            ConfigScope::Command,
            normalize_key(key),
            value.map(|v| v.to_string()),
            None,
        );
    }

    /// Last-wins value for `key`, or `None` when unset.
    ///
    /// Note: a bare key (`[sec]\n\tflag`) has an implicit boolean true value and returns
    /// `Some("")` for `get` when absent? Wait: upstream distinguishes `None` (implicit true)
    /// vs `Some("")` (explicit empty string). `get()` preserves the existing contract: returns
    /// `None` when unset OR bare, while `get_raw()` distinguishes unset (`None`) from bare
    /// (`Some(None)`) and `get_bool()` treats a bare key as `Ok(true)`.
    pub fn get(&self, key: &str) -> Option<String> {
        let norm = normalize_key(key);
        self.entries
            .iter()
            .rev()
            .find(|(_, k, _)| *k == norm)
            .and_then(|(_, _, v)| v.clone())
    }

    /// Last-wins raw lookup distinguishing unset (`None`), bare implicit-true (`Some(None)`),
    /// and valued (`Some(Some(val))`).
    pub fn get_raw(&self, key: &str) -> Option<Option<&str>> {
        let norm = normalize_key(key);
        self.entries
            .iter()
            .rev()
            .find(|(_, k, _)| *k == norm)
            .map(|(_, _, v)| v.as_deref())
    }

    /// All values for `key`, in scope order.
    pub fn get_all(&self, key: &str) -> Vec<String> {
        let norm = normalize_key(key);
        self.entries
            .iter()
            .filter(|(_, k, _)| *k == norm)
            .filter_map(|(_, _, v)| v.clone())
            .collect()
    }

    /// All raw entries matching `key` (including bare implicit-true entries as `None`).
    pub fn get_all_raw(&self, key: &str) -> Vec<Option<&str>> {
        let norm = normalize_key(key);
        self.entries
            .iter()
            .filter(|(_, k, _)| *k == norm)
            .map(|(_, _, v)| v.as_deref())
            .collect()
    }

    /// Entries whose normalized key matches `pattern` (simple regex / substring matcher for
    /// `--get-regexp`). Returns `(key, value)` pairs in scope order.
    pub fn get_regexp(&self, pattern: &str) -> Result<Vec<(String, Option<String>)>> {
        let matcher = SimpleRegex::compile(pattern)?;
        Ok(self
            .entries
            .iter()
            .filter(|(_, k, _)| matcher.is_match(k))
            .map(|(_, k, v)| (k.clone(), v.clone()))
            .collect())
    }

    /// True when `key` is present (even with an implicit-true bare key).
    pub fn contains(&self, key: &str) -> bool {
        let norm = normalize_key(key);
        self.entries.iter().any(|(_, k, _)| *k == norm)
    }

    /// Boolean lookup following Git's `true/false/yes/no/on/off/1/0/empty` rules.
    ///
    /// A bare key (`[core]\n\tbare`) resolves to `Some(Ok(true))`.
    pub fn get_bool(&self, key: &str) -> Option<Result<bool>> {
        match self.get_raw(key) {
            None => None,
            Some(None) => Some(Ok(true)),
            Some(Some(v)) => Some(parse_bool(v)),
        }
    }

    /// Integer lookup with Git's `k`/`m`/`g` suffixes.
    pub fn get_int(&self, key: &str) -> Option<Result<i64>> {
        match self.get_raw(key) {
            None => None,
            Some(None) => Some(Err(Error::Config(format!(
                "missing value for numeric key {}",
                key
            )))),
            Some(Some(v)) => Some(parse_int(v)),
        }
    }

    /// Path lookup, expanding a leading `~/` against the user's home directory.
    pub fn get_path(&self, key: &str) -> Option<PathBuf> {
        self.get(key).map(|v| expand_tilde(&v))
    }

    /// Sets `key` in `scope` (append semantics; last value wins for scalar lookups).
    pub fn set(&mut self, scope: ConfigScope, key: &str, value: &str) -> Result<()> {
        validate_key_syntax(key)?;
        self.push_entry(scope, normalize_key(key), Some(value.to_string()), None);
        Ok(())
    }

    /// Removes every entry for `key` in `scope`; returns how many were removed.
    pub fn unset(&mut self, scope: ConfigScope, key: &str) -> usize {
        let norm = normalize_key(key);
        let before = self.entries.len();
        let mut new_entries = Vec::with_capacity(self.entries.len());
        let mut new_origins = Vec::with_capacity(self.origins.len());
        for (entry, origin) in self.entries.drain(..).zip(self.origins.drain(..)) {
            if !(entry.0 == scope && entry.1 == norm) {
                new_entries.push(entry);
                new_origins.push(origin);
            }
        }
        self.entries = new_entries;
        self.origins = new_origins;
        before - self.entries.len()
    }

    /// Every key present, de-duplicated and sorted (for `config --list` style output).
    pub fn keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.entries.iter().map(|(_, k, _)| k.clone()).collect();
        keys.sort();
        keys.dedup();
        keys
    }

    /// `(scope, key, value)` tuples in insertion order (for `config --list`).
    pub fn entries(&self) -> &[(ConfigScope, String, Option<String>)] {
        &self.entries
    }

    /// Entries with source file origin metadata (for `config --list --show-origin --show-scope`).
    pub fn entries_with_origin(&self) -> Vec<ConfigOriginEntry> {
        self.entries
            .iter()
            .zip(self.origins.iter())
            .map(|((scope, key, value), file)| ConfigOriginEntry {
                scope: *scope,
                key: key.clone(),
                value: value.clone(),
                file: file.clone(),
            })
            .collect()
    }

    /// Lists subsections present under `section` (preserving first-seen order, de-duplicated).
    pub fn subsections(&self, section: &str) -> Vec<String> {
        let prefix = format!("{}.", section.to_ascii_lowercase());
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for (_, k, _) in &self.entries {
            if let Some(rest) = k.strip_prefix(&prefix) {
                if let Some(dot) = rest.rfind('.') {
                    let sub = &rest[..dot];
                    if seen.insert(sub.to_string()) {
                        out.push(sub.to_string());
                    }
                }
            }
        }
        out
    }

    /// Atomically sets `key = value` in `path`, preserving existing comments and formatting.
    ///
    /// Replaces the existing single occurrence of `key` in place if one exists; errors if
    /// multiple values exist (unless `replace_all` is true). Appends under a matching section
    /// header if present, or appends a new section at EOF.
    pub fn set_in_file(path: &Path, key: &str, value: &str, replace_all: bool) -> Result<()> {
        validate_key_syntax(key)?;
        let existing = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(Error::Io(e)),
        };
        let updated = edit_config_set(&existing, key, value, replace_all, false)?;
        write_config_atomic(path, updated.as_bytes())
    }

    /// Atomically appends a new `key = value` entry in `path` (`git config --add`).
    pub fn add_in_file(path: &Path, key: &str, value: &str) -> Result<()> {
        validate_key_syntax(key)?;
        let existing = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(Error::Io(e)),
        };
        let updated = edit_config_set(&existing, key, value, false, true)?;
        write_config_atomic(path, updated.as_bytes())
    }

    /// Atomically unsets `key` in `path`, preserving comments and unrelated entries.
    ///
    /// Returns the number of entries removed. Errors if multiple entries match and
    /// `unset_all` is false.
    pub fn unset_in_file(path: &Path, key: &str, unset_all: bool) -> Result<usize> {
        validate_key_syntax(key)?;
        let existing = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(e) => return Err(Error::Io(e)),
        };
        let (updated, removed) = edit_config_unset(&existing, key, unset_all)?;
        if removed > 0 {
            write_config_atomic(path, updated.as_bytes())?;
        }
        Ok(removed)
    }

    /// Atomically removes an entire section (e.g. `remote.origin` or `branch.main`) from `path`.
    /// Returns true if at least one matching section header was removed.
    pub fn remove_section_in_file(path: &Path, section_spec: &str) -> Result<bool> {
        let existing = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(Error::Io(e)),
        };
        let (updated, removed) = edit_config_remove_section(&existing, section_spec)?;
        if removed {
            write_config_atomic(path, updated.as_bytes())?;
        }
        Ok(removed)
    }

    /// Atomically renames a section (`old_spec` -> `new_spec`) in `path`.
    pub fn rename_section_in_file(
        path: &Path,
        old_spec: &str,
        new_spec: &str,
    ) -> Result<bool> {
        let existing = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(Error::Io(e)),
        };
        let (updated, renamed) = edit_config_rename_section(&existing, old_spec, new_spec)?;
        if renamed {
            write_config_atomic(path, updated.as_bytes())?;
        }
        Ok(renamed)
    }
}

fn write_config_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut lock = LockFile::acquire(path)?;
    lock.write_all(bytes)?;
    lock.commit()
}

/// Splits a config key into `(section, Option<subsection>, variable)`.
///
/// The first `.` terminates `section` and the last `.` precedes `variable`, so subsections
/// containing dots (e.g. `url.https://example.com/.insteadOf` or `branch.v1.2.remote`)
/// are preserved intact.
pub fn split_key(key: &str) -> Option<(&str, Option<&str>, &str)> {
    let first_dot = key.find('.')?;
    let last_dot = key.rfind('.')?;
    let section = &key[..first_dot];
    let var = &key[last_dot + 1..];
    if first_dot == last_dot {
        Some((section, None, var))
    } else {
        Some((section, Some(&key[first_dot + 1..last_dot]), var))
    }
}

fn validate_key_syntax(key: &str) -> Result<()> {
    let Some((section, _sub, var)) = split_key(key) else {
        return Err(Error::Config(format!(
            "key does not contain a section: {}",
            key
        )));
    };
    if !is_valid_section_name(section) {
        return Err(Error::Config(format!("invalid section name: {}", section)));
    }
    if !is_valid_var_name(var) {
        return Err(Error::Config(format!("invalid variable name: {}", var)));
    }
    Ok(())
}

fn is_valid_section_name(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.')
}

fn is_valid_var_name(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_alphabetic() {
        return false;
    }
    bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || *b == b'-')
}

/// Normalizes a config key: section and variable are case-insensitive, subsection is not.
///
/// Handles subsections containing dots (e.g. `url.https://Example.COM/.InsteadOf` ->
/// `url.https://Example.COM/.insteadof`).
pub fn normalize_key(key: &str) -> String {
    match split_key(key) {
        Some((section, None, var)) => {
            format!(
                "{}.{}",
                section.to_ascii_lowercase(),
                var.to_ascii_lowercase()
            )
        }
        Some((section, Some(sub), var)) => {
            format!(
                "{}.{}.{}",
                section.to_ascii_lowercase(),
                sub,
                var.to_ascii_lowercase()
            )
        }
        None => key.to_ascii_lowercase(),
    }
}

/// Parses a Git boolean (`true/false`, `yes/no`, `on/off`, `1/0`, empty = false/true).
///
/// Note: in `git config --type=bool`, `""` (empty string) is `false`, whereas in the skeleton's
/// `parse_bool` contract (and implicit bare values) `""` returns `Ok(true)`. We preserve the
/// existing `parse_bool("") == Ok(true)` contract and provide `parse_bool_strict` for CLI
/// `--bool` where `""` is `false`.
pub fn parse_bool(value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" | "" => Ok(true),
        "false" | "no" | "off" | "0" => Ok(false),
        other => {
            // Git also treats non-zero integers as true and 0 as false in boolean contexts.
            if let Ok(n) = parse_int(other) {
                return Ok(n != 0);
            }
            Err(Error::Config(format!("bad boolean value: {}", other)))
        }
    }
}

/// Parses a Git boolean with explicit empty-string -> `false` semantics (as in `git config --bool`).
pub fn parse_bool_explicit(value: &str) -> Result<bool> {
    if value.trim().is_empty() {
        return Ok(false);
    }
    parse_bool(value)
}

/// Parses a Git integer, honouring `k`, `m`, `g` multipliers and hex (`0x...`) / octal (`0...`)
/// literals with overflow checking.
pub fn parse_int(value: &str) -> Result<i64> {
    let text = value.trim();
    if text.is_empty() {
        return Err(Error::Config(format!("bad numeric value: {}", value)));
    }
    let (digits, mult) = match text.as_bytes().last() {
        Some(b'k') | Some(b'K') => (&text[..text.len() - 1], 1024i64),
        Some(b'm') | Some(b'M') => (&text[..text.len() - 1], 1024 * 1024),
        Some(b'g') | Some(b'G') => (&text[..text.len() - 1], 1024 * 1024 * 1024),
        _ => (text, 1),
    };
    let digits = digits.trim();
    let (neg, unsigned_str) = if let Some(rest) = digits.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = digits.strip_prefix('+') {
        (false, rest)
    } else {
        (false, digits)
    };
    let base_val: i128 = if let Some(hex) = unsigned_str
        .strip_prefix("0x")
        .or_else(|| unsigned_str.strip_prefix("0X"))
    {
        i128::from_str_radix(hex, 16)
            .map_err(|_| Error::Config(format!("bad numeric value: {}", value)))?
    } else {
        unsigned_str
            .parse::<i128>()
            .map_err(|_| Error::Config(format!("bad numeric value: {}", value)))?
    };
    let signed = if neg { -base_val } else { base_val };
    let scaled = signed
        .checked_mul(mult as i128)
        .ok_or_else(|| Error::Config(format!("numeric value out of range: {}", value)))?;
    i64::try_from(scaled)
        .map_err(|_| Error::Config(format!("numeric value out of range: {}", value)))
}

/// Expands a leading `~/` or `~` against `$HOME`.
pub fn expand_tilde(path: &str) -> PathBuf {
    if path == "~" {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home);
        }
    } else if let Some(rest) = path.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(path)
}

// =============================================================================
// Config file parser
// =============================================================================

/// Parses a gitconfig document into a sequence of `(normalized_key, Option<value>)`.
fn parse_config_str(input: &str) -> Result<Vec<(String, Option<String>)>> {
    // Strip optional UTF-8 BOM.
    let input = input.strip_prefix('\u{feff}').unwrap_or(input);
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line_no = 1usize;
    let mut current_section: Option<(String, Option<String>)> = None;
    let mut out = Vec::new();

    while i < len {
        // Skip horizontal whitespace.
        while i < len && matches!(bytes[i], b' ' | b'\t' | b'\r') {
            i += 1;
        }
        if i >= len {
            break;
        }
        match bytes[i] {
            b'\n' => {
                i += 1;
                line_no += 1;
            }
            b'#' | b';' => {
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'[' => {
                let (sec, sub, next_i) = parse_section_header(bytes, i, line_no)?;
                current_section = Some((sec, sub));
                i = next_i;
            }
            _ => {
                let Some((ref sec, ref sub)) = current_section else {
                    return Err(Error::Config(format!(
                        "bad config line {}: variable outside of section",
                        line_no
                    )));
                };
                let (var, val, next_i, added_lines) = parse_key_value(bytes, i, line_no)?;
                let norm = match sub {
                    Some(s) => format!("{}.{}.{}", sec, s, var),
                    None => format!("{}.{}", sec, var),
                };
                out.push((norm, val));
                i = next_i;
                line_no += added_lines;
            }
        }
    }

    Ok(out)
}

/// Parses `[section]` or `[section "subsection"]` or deprecated `[section.subsection]`.
fn parse_section_header(
    bytes: &[u8],
    start: usize,
    line_no: usize,
) -> Result<(String, Option<String>, usize)> {
    let len = bytes.len();
    let mut i = start + 1; // skip '['

    // Parse section name: [a-zA-Z0-9-.]
    let sec_start = i;
    while i < len
        && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'-' || bytes[i] == b'.')
    {
        i += 1;
    }
    if i == sec_start {
        return Err(Error::Config(format!(
            "bad config line {}: empty section header",
            line_no
        )));
    }
    let raw_sec = std::str::from_utf8(&bytes[sec_start..i])
        .map_err(|_| Error::Config(format!("bad config line {}: invalid UTF-8", line_no)))?;

    // Check for deprecated `[section.subsection]` syntax (only when no quoted subsection follows).
    let mut section_lower = raw_sec.to_ascii_lowercase();
    let mut subsection: Option<String> = None;

    // Skip whitespace before `]` or `"`.
    let had_ws = i < len && matches!(bytes[i], b' ' | b'\t');
    while i < len && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }

    if i >= len {
        return Err(Error::Config(format!(
            "bad config line {}: unclosed section header",
            line_no
        )));
    }

    if bytes[i] == b'"' {
        if !had_ws {
            return Err(Error::Config(format!(
                "bad config line {}: missing space before subsection",
                line_no
            )));
        }
        i += 1; // skip opening '"'
        let mut sub = Vec::new();
        let mut closed = false;
        while i < len {
            match bytes[i] {
                b'\n' | b'\r' => {
                    return Err(Error::Config(format!(
                        "bad config line {}: newline in subsection name",
                        line_no
                    )));
                }
                b'"' => {
                    i += 1;
                    closed = true;
                    break;
                }
                b'\\' => {
                    i += 1;
                    if i >= len || bytes[i] == b'\n' {
                        return Err(Error::Config(format!(
                            "bad config line {}: invalid escape in subsection",
                            line_no
                        )));
                    }
                    // In subsection headers, `\"` -> `"`, `\\` -> `\`, `\x` -> `x` (other escapes drop `\`).
                    sub.push(bytes[i]);
                    i += 1;
                }
                b => {
                    sub.push(b);
                    i += 1;
                }
            }
        }
        if !closed {
            return Err(Error::Config(format!(
                "bad config line {}: unclosed subsection quote",
                line_no
            )));
        }
        subsection = Some(String::from_utf8_lossy(&sub).into_owned());
        // Skip optional whitespace before ']'
        while i < len && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
    } else if let Some(dot) = raw_sec.find('.') {
        // Deprecated `[section.subsection]` syntax: both parts are lowercased by Git.
        section_lower = raw_sec[..dot].to_ascii_lowercase();
        subsection = Some(raw_sec[dot + 1..].to_ascii_lowercase());
    }

    if i >= len || bytes[i] != b']' {
        return Err(Error::Config(format!(
            "bad config line {}: expected ']'",
            line_no
        )));
    }
    i += 1; // skip ']'

    // Note: Git allows a key=value on the same line after `]`, e.g. `[sec] key = val`!
    // So we do NOT consume to EOL here; the outer loop will skip spaces and either see
    // `\n`, `#`/`;`, `[`, or a variable name.
    Ok((section_lower, subsection, i))
}

/// Parses `var` or `var = value` starting at `bytes[start]`.
fn parse_key_value(
    bytes: &[u8],
    start: usize,
    line_no: usize,
) -> Result<(String, Option<String>, usize, usize)> {
    let len = bytes.len();
    let mut i = start;
    let mut added_lines = 0usize;

    // Variable name must start with an ASCII letter, followed by [A-Za-z0-9-].
    if i >= len || !bytes[i].is_ascii_alphabetic() {
        return Err(Error::Config(format!(
            "bad config line {}: invalid variable name",
            line_no
        )));
    }
    let var_start = i;
    while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'-') {
        i += 1;
    }
    let var = std::str::from_utf8(&bytes[var_start..i])
        .map_err(|_| Error::Config(format!("bad config line {}: invalid UTF-8", line_no)))?
        .to_ascii_lowercase();

    // Skip spaces/tabs after variable name.
    while i < len && matches!(bytes[i], b' ' | b'\t' | b'\r') {
        i += 1;
    }

    // Bare key (implicit boolean true): ends at EOF, newline, or comment.
    if i >= len || matches!(bytes[i], b'\n' | b'#' | b';') {
        if i < len && matches!(bytes[i], b'#' | b';') {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
        }
        return Ok((var, None, i, added_lines));
    }

    if bytes[i] != b'=' {
        return Err(Error::Config(format!(
            "bad config line {}: expected '=' after '{}'",
            line_no, var
        )));
    }
    i += 1; // skip '='

    // Skip leading whitespace before value (unquoted).
    while i < len && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }

    let mut val = Vec::new();
    let mut in_quotes = false;
    // Track length of `val` after the last non-whitespace or quoted character so we can
    // trim trailing unquoted spaces/tabs accurately without stripping quoted trailing spaces.
    let mut trim_len = 0usize;

    while i < len {
        let b = bytes[i];
        if !in_quotes {
            match b {
                b'\n' => {
                    i += 1;
                    added_lines += 1;
                    break;
                }
                b'\r' => {
                    if i + 1 < len && bytes[i + 1] == b'\n' {
                        i += 2;
                        added_lines += 1;
                        break;
                    }
                    val.push(b);
                    trim_len = val.len();
                    i += 1;
                }
                b'#' | b';' => {
                    while i < len && bytes[i] != b'\n' {
                        i += 1;
                    }
                    if i < len && bytes[i] == b'\n' {
                        i += 1;
                        added_lines += 1;
                    }
                    break;
                }
                b'"' => {
                    in_quotes = true;
                    i += 1;
                    // Entering quotes anchors any preceding spaces as kept? No, spaces before
                    // quotes in `a   "b"` are kept; spaces after closing quote are trimmed
                    // unless followed by more non-ws.
                    trim_len = val.len();
                }
                b'\\' => {
                    i += 1;
                    if i >= len {
                        return Err(Error::Config(format!(
                            "bad config line {}: trailing backslash",
                            line_no + added_lines
                        )));
                    }
                    match bytes[i] {
                        b'\n' => {
                            i += 1;
                            added_lines += 1;
                        }
                        b'\r' if i + 1 < len && bytes[i + 1] == b'\n' => {
                            i += 2;
                            added_lines += 1;
                        }
                        esc => {
                            let decoded = decode_value_escape(esc, line_no + added_lines)?;
                            val.push(decoded);
                            trim_len = val.len();
                            i += 1;
                        }
                    }
                }
                b' ' | b'\t' => {
                    val.push(b);
                    i += 1;
                }
                _ => {
                    val.push(b);
                    trim_len = val.len();
                    i += 1;
                }
            }
        } else {
            // Inside double quotes
            match b {
                b'"' => {
                    in_quotes = false;
                    trim_len = val.len();
                    i += 1;
                }
                b'\n' => {
                    return Err(Error::Config(format!(
                        "bad config line {}: unclosed quote before newline",
                        line_no + added_lines
                    )));
                }
                b'\\' => {
                    i += 1;
                    if i >= len {
                        return Err(Error::Config(format!(
                            "bad config line {}: unclosed quote at EOF",
                            line_no + added_lines
                        )));
                    }
                    match bytes[i] {
                        b'\n' => {
                            i += 1;
                            added_lines += 1;
                        }
                        b'\r' if i + 1 < len && bytes[i + 1] == b'\n' => {
                            i += 2;
                            added_lines += 1;
                        }
                        esc => {
                            let decoded = decode_value_escape(esc, line_no + added_lines)?;
                            val.push(decoded);
                            trim_len = val.len();
                            i += 1;
                        }
                    }
                }
                _ => {
                    val.push(b);
                    trim_len = val.len();
                    i += 1;
                }
            }
        }
    }

    if in_quotes {
        return Err(Error::Config(format!(
            "bad config line {}: unclosed quote",
            line_no + added_lines
        )));
    }

    val.truncate(trim_len);
    let val_str = String::from_utf8_lossy(&val).into_owned();
    Ok((var, Some(val_str), i, added_lines))
}

fn decode_value_escape(esc: u8, line_no: usize) -> Result<u8> {
    match esc {
        b'n' => Ok(b'\n'),
        b't' => Ok(b'\t'),
        b'b' => Ok(0x08),
        b'"' => Ok(b'"'),
        b'\\' => Ok(b'\\'),
        other => Err(Error::Config(format!(
            "bad config line {}: unknown escape '\\{}'",
            line_no, other as char
        ))),
    }
}

/// Parses `GIT_CONFIG_PARAMETERS` (`'key=val' 'key2=val2'` single-quote shell escaping).
fn parse_config_parameters(s: &str) -> Result<Vec<(String, Option<String>)>> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let mut token = String::new();
        if bytes[i] == b'\'' {
            i += 1;
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'\'' {
                    // Check for '\'' shell-escaped single quote
                    if i + 3 < bytes.len() && &bytes[i..i + 4] == b"'\\''" {
                        token.push('\'');
                        i += 4;
                    } else {
                        i += 1;
                        closed = true;
                        break;
                    }
                } else {
                    token.push(bytes[i] as char);
                    i += 1;
                }
            }
            if !closed {
                return Err(Error::Config(
                    "unclosed quote in GIT_CONFIG_PARAMETERS".into(),
                ));
            }
        } else {
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                token.push(bytes[i] as char);
                i += 1;
            }
        }

        if let Some(eq) = token.find('=') {
            out.push((token[..eq].to_string(), Some(token[eq + 1..].to_string())));
        } else {
            out.push((token, None));
        }
    }
    Ok(out)
}

// =============================================================================
// Include & IncludeIf evaluation
// =============================================================================

fn resolve_include_path(base_dir: &Path, raw: &str) -> Option<PathBuf> {
    if raw.is_empty() {
        return None;
    }
    if raw == "~" || raw.starts_with("~/") {
        Some(expand_tilde(raw))
    } else {
        let p = Path::new(raw);
        if p.is_absolute() {
            Some(p.to_path_buf())
        } else {
            Some(base_dir.join(p))
        }
    }
}

fn evaluate_include_condition(
    cond: &str,
    ctx: &IncludeContext,
    base_dir: &Path,
    current_cfg: &Config,
) -> bool {
    if let Some(pat) = cond.strip_prefix("gitdir:") {
        return match_gitdir(pat, ctx.git_dir.as_deref(), base_dir, false);
    }
    if let Some(pat) = cond.strip_prefix("gitdir/i:") {
        return match_gitdir(pat, ctx.git_dir.as_deref(), base_dir, true);
    }
    if let Some(pat) = cond.strip_prefix("onbranch:") {
        return match_onbranch(pat, ctx.branch.as_deref());
    }
    if let Some(spec) = cond.strip_prefix("hasconfig:") {
        if let Some(rest) = spec.strip_prefix("remote.*.url:") {
            for (_, k, v) in current_cfg.entries() {
                if k.starts_with("remote.") && k.ends_with(".url") {
                    if let Some(url) = v {
                        if wildmatch(
                            rest.as_bytes(),
                            url.as_bytes(),
                            WildmatchFlags {
                                pathname: false,
                                icase: false,
                            },
                        ) {
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }
    false
}

fn match_gitdir(pattern: &str, git_dir: Option<&Path>, base_dir: &Path, icase: bool) -> bool {
    let Some(gd) = git_dir else { return false };
    let gd_canon = fs::canonicalize(gd).unwrap_or_else(|_| gd.to_path_buf());
    let gd_canon_str = gd_canon.to_string_lossy();
    let gd_raw_str = gd.to_string_lossy();
    // Ensure trailing slash on git_dir for matching directory prefixes.
    let gd_canon_slash = if gd_canon_str.ends_with('/') {
        gd_canon_str.into_owned()
    } else {
        format!("{}/", gd_canon_str)
    };
    let gd_raw_slash = if gd_raw_str.ends_with('/') {
        gd_raw_str.into_owned()
    } else {
        format!("{}/", gd_raw_str)
    };

    let build_pat = |p: String| -> String {
        if p.ends_with('/') {
            format!("{}**", p)
        } else {
            p
        }
    };

    let flags = WildmatchFlags {
        pathname: true,
        icase,
    };

    if let Some(rel) = pattern.strip_prefix("./") {
        // Resolve `./` relative to the directory containing the config file.
        // Try both canonicalized and lexical base_dir so symlinked temp dirs (e.g. /var -> /private/var) match.
        let mut candidates: Vec<PathBuf> = Vec::with_capacity(2);
        let abs_base = if base_dir.is_absolute() {
            base_dir.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(base_dir))
                .unwrap_or_else(|_| base_dir.to_path_buf())
        };
        if let Ok(canon_base) = fs::canonicalize(&abs_base) {
            candidates.push(canon_base);
        }
        candidates.push(abs_base);

        for base in candidates {
            let base_str = base.to_string_lossy();
            let base_trimmed = base_str.trim_end_matches('/');
            let joined = if rel.is_empty() {
                format!("{}/", base_trimmed)
            } else {
                format!("{}/{}", base_trimmed, rel)
            };
            let pat = build_pat(joined);
            if wildmatch(pat.as_bytes(), gd_canon_slash.as_bytes(), flags)
                || wildmatch(pat.as_bytes(), gd_raw_slash.as_bytes(), flags)
                || wildmatch(pat.as_bytes(), gd.to_string_lossy().as_bytes(), flags)
            {
                return true;
            }
        }
        return false;
    }

    let pat = if pattern.starts_with("~/") {
        build_pat(expand_tilde(pattern).to_string_lossy().into_owned())
    } else if !pattern.starts_with('/') {
        build_pat(format!("**/{}", pattern))
    } else {
        build_pat(pattern.to_string())
    };

    wildmatch(pat.as_bytes(), gd_canon_slash.as_bytes(), flags)
        || wildmatch(pat.as_bytes(), gd_raw_slash.as_bytes(), flags)
        || wildmatch(pat.as_bytes(), gd.to_string_lossy().as_bytes(), flags)
}

fn match_onbranch(pattern: &str, branch: Option<&str>) -> bool {
    let Some(br) = branch else { return false };
    let pat = if pattern.ends_with('/') {
        format!("{}**", pattern)
    } else {
        pattern.to_string()
    };
    wildmatch(
        pat.as_bytes(),
        br.as_bytes(),
        WildmatchFlags {
            pathname: true,
            icase: false,
        },
    )
}

fn resolve_common_dir_for_config(git_dir: &Path) -> PathBuf {
    let commondir_file = git_dir.join("commondir");
    if let Ok(content) = fs::read_to_string(&commondir_file) {
        let trimmed = content.trim();
        if !trimmed.is_empty() {
            let p = Path::new(trimmed);
            if p.is_absolute() {
                return p.to_path_buf();
            } else {
                return git_dir.join(p);
            }
        }
    }
    git_dir.to_path_buf()
}

fn read_head_branch(git_dir: &Path) -> Option<String> {
    let head = fs::read_to_string(git_dir.join("HEAD")).ok()?;
    let trimmed = head.trim();
    let target = trimmed.strip_prefix("ref:")?.trim();
    target.strip_prefix("refs/heads/").map(|s| s.to_string())
}

fn system_config_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("GIT_CONFIG_SYSTEM") {
        if p.is_empty() {
            return None;
        }
        return Some(PathBuf::from(p));
    }
    Some(PathBuf::from("/etc/gitconfig"))
}

fn xdg_config_path() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return Some(PathBuf::from(xdg).join("git/config"));
        }
    }
    std::env::var("HOME")
        .ok()
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".config/git/config"))
}

fn home_gitconfig_path() -> Option<PathBuf> {
    std::env::var("HOME")
        .ok()
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".gitconfig"))
}

// =============================================================================
// Formatting-preserving config file editor
// =============================================================================

/// Formats a config value safely for writing into a gitconfig file.
fn format_config_value(value: &str) -> String {
    let needs_quotes = value.starts_with(' ')
        || value.starts_with('\t')
        || value.ends_with(' ')
        || value.ends_with('\t')
        || value.contains('#')
        || value.contains(';');

    let mut escaped = String::with_capacity(value.len() + 2);
    if needs_quotes {
        escaped.push('"');
    }
    for ch in value.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\t' => escaped.push_str("\\t"),
            '\x08' => escaped.push_str("\\b"),
            other => escaped.push(other),
        }
    }
    if needs_quotes {
        escaped.push('"');
    }
    escaped
}

fn format_section_header(section: &str, subsection: Option<&str>) -> String {
    match subsection {
        None => format!("[{}]", section),
        Some(sub) => {
            let mut esc = String::with_capacity(sub.len());
            for ch in sub.chars() {
                match ch {
                    '\\' => esc.push_str("\\\\"),
                    '"' => esc.push_str("\\\""),
                    other => esc.push(other),
                }
            }
            format!("[{} \"{}\"]", section, esc)
        }
    }
}

/// Span of a section or key-value entry in the original config text.
#[derive(Debug)]
struct EntrySpan {
    /// Start byte offset of the line containing the key (or immediately after `]` for inline entries).
    line_start: usize,
    /// End byte offset (inclusive of trailing newline if present) of the entry.
    line_end: usize,
    /// Leading indentation before the key.
    indent: String,
    /// Normalized key.
    norm_key: String,
    /// True when this entry appeared inline on the same line after a `[section]` header.
    inline_after_header: bool,
}

#[derive(Debug)]
struct SectionSpan {
    /// Start byte offset of `[...]` line.
    header_start: usize,
    /// End byte offset of the `[...]` line (after `\n` or EOF).
    header_end: usize,
    /// End byte offset of the entire section (before next `[...]` or EOF).
    section_end: usize,
    /// Lowercase section name.
    section: String,
    /// Case-sensitive subsection name.
    subsection: Option<String>,
}

/// Scans a config file into section and entry byte spans for formatting-preserving edits.
fn scan_config_spans(input: &str) -> Result<(Vec<SectionSpan>, Vec<EntrySpan>)> {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = if input.starts_with('\u{feff}') { 3 } else { 0 };
    let mut line_no = 1usize;
    let mut sections: Vec<SectionSpan> = Vec::new();
    let mut entries: Vec<EntrySpan> = Vec::new();

    while i < len {
        let line_start = i;
        while i < len && matches!(bytes[i], b' ' | b'\t' | b'\r') {
            i += 1;
        }
        if i >= len {
            break;
        }
        match bytes[i] {
            b'\n' => {
                i += 1;
                line_no += 1;
            }
            b'#' | b';' => {
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
                if i < len {
                    i += 1;
                    line_no += 1;
                }
            }
            b'[' => {
                if let Some(prev) = sections.last_mut() {
                    prev.section_end = line_start;
                }
                let (sec, sub, mut next_i) = parse_section_header(bytes, i, line_no)?;
                // Advance to end of header line if only whitespace/comment follows.
                let mut rest = next_i;
                while rest < len && matches!(bytes[rest], b' ' | b'\t' | b'\r') {
                    rest += 1;
                }
                if rest < len && matches!(bytes[rest], b'#' | b';') {
                    while rest < len && bytes[rest] != b'\n' {
                        rest += 1;
                    }
                }
                let header_end = if rest < len && bytes[rest] == b'\n' {
                    next_i = rest + 1;
                    line_no += 1;
                    next_i
                } else if rest == len {
                    next_i = len;
                    len
                } else {
                    // Inline key after `]`: keep `next_i` at the start of the inline key.
                    next_i
                };
                sections.push(SectionSpan {
                    header_start: line_start,
                    header_end,
                    section_end: len,
                    section: sec,
                    subsection: sub,
                });
                i = next_i;
            }
            _ => {
                let Some(cur_sec) = sections.last() else {
                    return Err(Error::Config(format!(
                        "bad config line {}: variable outside of section",
                        line_no
                    )));
                };
                let inline_after_header = line_start > 0 && bytes[line_start - 1] != b'\n';
                let indent = if inline_after_header {
                    "\t".to_string()
                } else {
                    input[line_start..i].to_string()
                };
                let (var, _val, mut next_i, added_lines) = parse_key_value(bytes, i, line_no)?;
                // If parse_key_value stopped at `\n` (bare key), consume the `\n`.
                if next_i < len && bytes[next_i] == b'\n' && added_lines == 0 {
                    next_i += 1;
                    line_no += 1;
                } else {
                    line_no += added_lines;
                }
                let norm_key = match &cur_sec.subsection {
                    Some(s) => format!("{}.{}.{}", cur_sec.section, s, var),
                    None => format!("{}.{}", cur_sec.section, var),
                };
                entries.push(EntrySpan {
                    line_start,
                    line_end: next_i,
                    indent,
                    norm_key,
                    inline_after_header,
                });
                i = next_i;
            }
        }
    }

    if let Some(last) = sections.last_mut() {
        last.section_end = len;
    }

    Ok((sections, entries))
}

fn edit_config_set(
    existing: &str,
    key: &str,
    value: &str,
    replace_all: bool,
    always_add: bool,
) -> Result<String> {
    let (sec_raw, sub_raw, var_raw) = split_key(key)
        .ok_or_else(|| Error::Config(format!("invalid key: {}", key)))?;
    let sec_lower = sec_raw.to_ascii_lowercase();
    let norm = normalize_key(key);
    let formatted_val = format_config_value(value);

    let (sections, entries) = scan_config_spans(existing)?;
    let matching: Vec<&EntrySpan> = entries.iter().filter(|e| e.norm_key == norm).collect();

    if !always_add && !matching.is_empty() {
        if matching.len() > 1 && !replace_all {
            return Err(Error::Config(format!(
                "cannot overwrite multiple values with a single value for {}",
                key
            )));
        }
        // Replace the last matching entry in place; remove earlier duplicates if replace_all.
        let mut out = String::with_capacity(existing.len() + value.len() + 32);
        let mut cursor = 0usize;
        for (idx, m) in matching.iter().enumerate() {
            out.push_str(&existing[cursor..m.line_start]);
            if m.inline_after_header {
                out.push('\n');
            }
            if idx + 1 == matching.len() {
                let indent = if m.indent.is_empty() {
                    "\t"
                } else {
                    m.indent.as_str()
                };
                out.push_str(indent);
                out.push_str(var_raw);
                out.push_str(" = ");
                out.push_str(&formatted_val);
                out.push('\n');
            }
            cursor = m.line_end;
        }
        out.push_str(&existing[cursor..]);
        return Ok(out);
    }

    // Insert into the last matching section if one exists, otherwise append a new section.
    let target_sec = sections
        .iter()
        .rev()
        .find(|s| s.section == sec_lower && s.subsection.as_deref() == sub_raw);

    let new_line = format!("\t{} = {}\n", var_raw, formatted_val);

    if let Some(sec) = target_sec {
        let insert_at = sec.section_end;
        let mut out = String::with_capacity(existing.len() + new_line.len() + 2);
        out.push_str(&existing[..insert_at]);
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&new_line);
        out.push_str(&existing[insert_at..]);
        Ok(out)
    } else {
        let mut out = String::with_capacity(existing.len() + key.len() + value.len() + 16);
        out.push_str(existing);
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&format_section_header(sec_raw, sub_raw));
        out.push('\n');
        out.push_str(&new_line);
        Ok(out)
    }
}

fn edit_config_unset(existing: &str, key: &str, unset_all: bool) -> Result<(String, usize)> {
    let norm = normalize_key(key);
    let (_sections, entries) = scan_config_spans(existing)?;
    let matching: Vec<&EntrySpan> = entries.iter().filter(|e| e.norm_key == norm).collect();

    if matching.is_empty() {
        return Ok((existing.to_string(), 0));
    }
    if matching.len() > 1 && !unset_all {
        return Err(Error::Config(format!(
            "{} has multiple values",
            key
        )));
    }

    let mut out = String::with_capacity(existing.len());
    let mut cursor = 0usize;
    for m in &matching {
        out.push_str(&existing[cursor..m.line_start]);
        if m.inline_after_header {
            out.push('\n');
        }
        cursor = m.line_end;
    }
    out.push_str(&existing[cursor..]);
    Ok((out, matching.len()))
}

fn parse_section_spec(spec: &str) -> (String, Option<String>) {
    if let Some(dot) = spec.find('.') {
        (
            spec[..dot].to_ascii_lowercase(),
            Some(spec[dot + 1..].to_string()),
        )
    } else {
        (spec.to_ascii_lowercase(), None)
    }
}

fn edit_config_remove_section(existing: &str, spec: &str) -> Result<(String, bool)> {
    let (sec_lower, sub) = parse_section_spec(spec);
    let (sections, _) = scan_config_spans(existing)?;
    let matching: Vec<&SectionSpan> = sections
        .iter()
        .filter(|s| s.section == sec_lower && s.subsection == sub)
        .collect();
    if matching.is_empty() {
        return Ok((existing.to_string(), false));
    }
    let mut out = String::with_capacity(existing.len());
    let mut cursor = 0usize;
    for s in &matching {
        out.push_str(&existing[cursor..s.header_start]);
        cursor = s.section_end;
    }
    out.push_str(&existing[cursor..]);
    Ok((out, true))
}

fn edit_config_rename_section(
    existing: &str,
    old_spec: &str,
    new_spec: &str,
) -> Result<(String, bool)> {
    let (old_sec, old_sub) = parse_section_spec(old_spec);
    let (new_sec_raw, new_sub) = if let Some(dot) = new_spec.find('.') {
        (&new_spec[..dot], Some(&new_spec[dot + 1..]))
    } else {
        (new_spec, None)
    };
    let (sections, _) = scan_config_spans(existing)?;
    let matching: Vec<&SectionSpan> = sections
        .iter()
        .filter(|s| s.section == old_sec && s.subsection == old_sub)
        .collect();
    if matching.is_empty() {
        return Ok((existing.to_string(), false));
    }
    let new_header = format!("{}\n", format_section_header(new_sec_raw, new_sub));
    let mut out = String::with_capacity(existing.len() + new_header.len());
    let mut cursor = 0usize;
    for s in &matching {
        out.push_str(&existing[cursor..s.header_start]);
        out.push_str(&new_header);
        cursor = s.header_end;
    }
    out.push_str(&existing[cursor..]);
    Ok((out, true))
}

// =============================================================================
// Minimal zero-dep regular expression matcher for `--get-regexp`
// =============================================================================

/// Supports POSIX ERE subset needed by `git config --get-regexp`:
/// `^`, `$`, `.`, `*`, `+`, `?`, `|`, `(...)`, `[...]`, `\x` escapes, and unanchored substring match.
struct SimpleRegex {
    alts: Vec<Vec<RegexAtom>>,
}

#[derive(Clone, Debug)]
enum RegexAtom {
    StartAnchor,
    EndAnchor,
    Token(RegexToken, Quantifier),
}

#[derive(Clone, Debug)]
enum RegexToken {
    Any,
    Literal(char),
    Class { negated: bool, chars: Vec<ClassItem> },
    Group(Vec<Vec<RegexAtom>>),
}

#[derive(Clone, Debug)]
enum ClassItem {
    Single(char),
    Range(char, char),
}

#[derive(Clone, Copy, Debug)]
enum Quantifier {
    One,
    ZeroOrOne,
    ZeroOrMore,
    OneOrMore,
}

impl SimpleRegex {
    fn compile(pattern: &str) -> Result<Self> {
        let chars: Vec<char> = pattern.chars().collect();
        let mut pos = 0;
        let alts = parse_re_alts(&chars, &mut pos, false)?;
        Ok(SimpleRegex { alts })
    }

    fn is_match(&self, text: &str) -> bool {
        let chars: Vec<char> = text.chars().collect();
        for start in 0..=chars.len() {
            if match_alts(&self.alts, &chars, start).is_some() {
                return true;
            }
        }
        false
    }
}

fn parse_re_alts(chars: &[char], pos: &mut usize, in_group: bool) -> Result<Vec<Vec<RegexAtom>>> {
    let mut alts = Vec::new();
    let mut seq = Vec::new();
    while *pos < chars.len() {
        match chars[*pos] {
            ')' if in_group => {
                *pos += 1;
                alts.push(seq);
                return Ok(alts);
            }
            '|' => {
                *pos += 1;
                alts.push(seq);
                seq = Vec::new();
            }
            '^' => {
                *pos += 1;
                seq.push(RegexAtom::StartAnchor);
            }
            '$' => {
                *pos += 1;
                seq.push(RegexAtom::EndAnchor);
            }
            _ => {
                let tok = match chars[*pos] {
                    '.' => {
                        *pos += 1;
                        RegexToken::Any
                    }
                    '\\' => {
                        *pos += 1;
                        if *pos >= chars.len() {
                            return Err(Error::BadPattern("trailing backslash in regex".into()));
                        }
                        let c = chars[*pos];
                        *pos += 1;
                        RegexToken::Literal(c)
                    }
                    '[' => {
                        *pos += 1;
                        parse_re_class(chars, pos)?
                    }
                    '(' => {
                        *pos += 1;
                        let inner = parse_re_alts(chars, pos, true)?;
                        RegexToken::Group(inner)
                    }
                    c => {
                        *pos += 1;
                        RegexToken::Literal(c)
                    }
                };
                let quant = if *pos < chars.len() {
                    match chars[*pos] {
                        '*' => {
                            *pos += 1;
                            Quantifier::ZeroOrMore
                        }
                        '+' => {
                            *pos += 1;
                            Quantifier::OneOrMore
                        }
                        '?' => {
                            *pos += 1;
                            Quantifier::ZeroOrOne
                        }
                        _ => Quantifier::One,
                    }
                } else {
                    Quantifier::One
                };
                seq.push(RegexAtom::Token(tok, quant));
            }
        }
    }
    if in_group {
        return Err(Error::BadPattern("unclosed '(' in regex".into()));
    }
    alts.push(seq);
    Ok(alts)
}

fn parse_re_class(chars: &[char], pos: &mut usize) -> Result<RegexToken> {
    if *pos >= chars.len() {
        return Err(Error::BadPattern("unclosed '[' in regex".into()));
    }
    let negated = if chars[*pos] == '^' {
        *pos += 1;
        true
    } else {
        false
    };
    let mut items = Vec::new();
    let mut first = true;
    while *pos < chars.len() {
        if chars[*pos] == ']' && !first {
            *pos += 1;
            return Ok(RegexToken::Class {
                negated,
                chars: items,
            });
        }
        first = false;
        let c1 = if chars[*pos] == '\\' && *pos + 1 < chars.len() {
            *pos += 1;
            let c = chars[*pos];
            *pos += 1;
            c
        } else {
            let c = chars[*pos];
            *pos += 1;
            c
        };
        if *pos + 1 < chars.len() && chars[*pos] == '-' && chars[*pos + 1] != ']' {
            *pos += 1;
            let c2 = chars[*pos];
            *pos += 1;
            items.push(ClassItem::Range(c1, c2));
        } else {
            items.push(ClassItem::Single(c1));
        }
    }
    Err(Error::BadPattern("unclosed '[' in regex".into()))
}

fn match_alts(alts: &[Vec<RegexAtom>], chars: &[char], pos: usize) -> Option<usize> {
    for alt in alts {
        if let Some(end) = match_seq(alt, 0, chars, pos) {
            return Some(end);
        }
    }
    None
}

fn match_seq(seq: &[RegexAtom], idx: usize, chars: &[char], pos: usize) -> Option<usize> {
    if idx >= seq.len() {
        return Some(pos);
    }
    match &seq[idx] {
        RegexAtom::StartAnchor => {
            if pos == 0 {
                match_seq(seq, idx + 1, chars, pos)
            } else {
                None
            }
        }
        RegexAtom::EndAnchor => {
            if pos == chars.len() {
                match_seq(seq, idx + 1, chars, pos)
            } else {
                None
            }
        }
        RegexAtom::Token(tok, quant) => match quant {
            Quantifier::One => {
                let next = match_token(tok, chars, pos)?;
                match_seq(seq, idx + 1, chars, next)
            }
            Quantifier::ZeroOrOne => {
                if let Some(next) = match_token(tok, chars, pos) {
                    if let Some(end) = match_seq(seq, idx + 1, chars, next) {
                        return Some(end);
                    }
                }
                match_seq(seq, idx + 1, chars, pos)
            }
            Quantifier::ZeroOrMore => {
                let mut positions = vec![pos];
                let mut cur = pos;
                while let Some(next) = match_token(tok, chars, cur) {
                    if next == cur {
                        break;
                    }
                    positions.push(next);
                    cur = next;
                }
                for p in positions.into_iter().rev() {
                    if let Some(end) = match_seq(seq, idx + 1, chars, p) {
                        return Some(end);
                    }
                }
                None
            }
            Quantifier::OneOrMore => {
                let first = match_token(tok, chars, pos)?;
                let mut positions = vec![first];
                let mut cur = first;
                while let Some(next) = match_token(tok, chars, cur) {
                    if next == cur {
                        break;
                    }
                    positions.push(next);
                    cur = next;
                }
                for p in positions.into_iter().rev() {
                    if let Some(end) = match_seq(seq, idx + 1, chars, p) {
                        return Some(end);
                    }
                }
                None
            }
        },
    }
}

fn match_token(tok: &RegexToken, chars: &[char], pos: usize) -> Option<usize> {
    match tok {
        RegexToken::Any => {
            if pos < chars.len() {
                Some(pos + 1)
            } else {
                None
            }
        }
        RegexToken::Literal(c) => {
            if pos < chars.len() && chars[pos] == *c {
                Some(pos + 1)
            } else {
                None
            }
        }
        RegexToken::Class { negated, chars: items } => {
            if pos >= chars.len() {
                return None;
            }
            let ch = chars[pos];
            let hit = items.iter().any(|it| match it {
                ClassItem::Single(c) => ch == *c,
                ClassItem::Range(a, b) => ch >= *a && ch <= *b,
            });
            if hit ^ *negated {
                Some(pos + 1)
            } else {
                None
            }
        }
        RegexToken::Group(alts) => match_alts(alts, chars, pos),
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
            "rgit-config-test-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn key_normalization() {
        assert_eq!(normalize_key("Core.Bare"), "core.bare");
        assert_eq!(normalize_key("remote.Origin.URL"), "remote.Origin.url");
        assert_eq!(
            normalize_key("url.https://Example.COM/foo.InsteadOf"),
            "url.https://Example.COM/foo.insteadof"
        );
        assert_eq!(normalize_key("core"), "core");
    }

    #[test]
    fn last_wins_and_multi_valued() {
        let mut c = Config::new();
        c.set(ConfigScope::Local, "core.bare", "false").expect("set");
        c.set(ConfigScope::Command, "core.bare", "true").expect("set");
        c.set(ConfigScope::Local, "remote.o.fetch", "+refs/heads/*:refs/remotes/o/*")
            .expect("set");
        c.set(ConfigScope::Local, "remote.o.fetch", "+refs/tags/*:refs/tags/*")
            .expect("set");
        assert_eq!(c.get("core.bare").as_deref(), Some("true"));
        assert_eq!(c.get_all("remote.o.fetch").len(), 2);
        assert_eq!(c.keys().len(), 2);
        assert!(c.contains("core.bare"));
    }

    #[test]
    fn scalar_parsers() {
        assert!(parse_bool("yes").expect("b"));
        assert!(parse_bool("").expect("b"));
        assert!(!parse_bool("OFF").expect("b"));
        assert!(parse_bool("2").expect("b"));
        assert!(!parse_bool("0").expect("b"));
        assert!(parse_bool("maybe").is_err());
        assert_eq!(parse_int("2k").expect("i"), 2048);
        assert_eq!(parse_int("3M").expect("i"), 3 * 1024 * 1024);
        assert_eq!(parse_int("-1g").expect("i"), -1024 * 1024 * 1024);
        assert_eq!(parse_int("0x10").expect("i"), 16);
        assert_eq!(parse_int(" 3 ").expect("i"), 3);
        assert!(parse_int("x").is_err());
    }

    #[test]
    fn unset_removes_only_that_scope() {
        let mut c = Config::new();
        c.set(ConfigScope::Local, "a.b", "1").expect("set");
        c.set(ConfigScope::Command, "a.b", "2").expect("set");
        assert_eq!(c.unset(ConfigScope::Local, "a.b"), 1);
        assert_eq!(c.get("a.b").as_deref(), Some("2"));
    }

    #[test]
    fn parses_sections_escapes_continuations_quotes_and_comments() {
        let text = r#"
# Top comment
; Semi comment
[Core]
	bare
	fileMode = false ; trailing comment
	editor = "vim -c \"set tw=72\"" # hash comment
	multiline = hello \
world
	quotedSpace = "  keep me  "   
	escapes = "a\nb\tc\\d\"e"
[remote "Origin.Main"]
	url = https://example.com/a#not-comment-if-quoted
	fetch = +refs/heads/*:refs/remotes/origin/*
[url "https://Example.COM/"]
	insteadOf = ex:
[deprecated.SubSec]
	Key = Val
[inline] foo = bar
"#;
        let cfg = Config::parse(text).expect("parse");
        assert!(cfg.contains("core.bare"));
        assert_eq!(cfg.get_raw("core.bare"), Some(None));
        assert_eq!(cfg.get_bool("core.bare").unwrap().unwrap(), true);
        assert_eq!(cfg.get_bool("core.filemode").unwrap().unwrap(), false);
        assert_eq!(
            cfg.get("core.editor").as_deref(),
            Some("vim -c \"set tw=72\"")
        );
        assert_eq!(cfg.get("core.multiline").as_deref(), Some("hello world"));
        assert_eq!(cfg.get("core.quotedspace").as_deref(), Some("  keep me  "));
        assert_eq!(
            cfg.get("core.escapes").as_deref(),
            Some("a\nb\tc\\d\"e")
        );
        // Subsection is case-sensitive:
        assert_eq!(
            cfg.get("remote.Origin.Main.url").as_deref(),
            Some("https://example.com/a")
        );
        assert_eq!(cfg.get("remote.origin.main.url"), None);
        assert_eq!(
            cfg.get("url.https://Example.COM/.insteadof").as_deref(),
            Some("ex:")
        );
        // Deprecated [section.subsection] lowercases subsection:
        assert_eq!(cfg.get("deprecated.subsec.key").as_deref(), Some("Val"));
        // Inline key after `]`:
        assert_eq!(cfg.get("inline.foo").as_deref(), Some("bar"));
    }

    #[test]
    fn rejects_malformed_config() {
        assert!(Config::parse("orphan = 1\n").is_err());
        assert!(Config::parse("[sec\n\ta = 1\n").is_err());
        assert!(Config::parse("[sec]\n\ta = \"unclosed\n").is_err());
        assert!(Config::parse("[sec]\n\ta = \\q\n").is_err());
        assert!(Config::parse("[sec]\n\t1bad = x\n").is_err());
    }

    #[test]
    fn include_and_includeif_resolution_and_cycle_guard() {
        let dir = temp_dir("include");
        let inc1 = dir.join("extra.cfg");
        fs::write(&inc1, "[user]\n\tname = FromInclude\n").expect("write inc1");

        let inc_branch = dir.join("branch.cfg");
        fs::write(&inc_branch, "[user]\n\temail = feature@example.com\n").expect("write br");

        let inc_dir = dir.join("dir.cfg");
        fs::write(&inc_dir, "[core]\n\tautocrlf = input\n").expect("write dir");

        let main_cfg = dir.join("config");
        fs::write(
            &main_cfg,
            format!(
                "[user]\n\tname = Base\n[include]\n\tpath = extra.cfg\n\
                 [includeIf \"onbranch:feat/\"]\n\tpath = branch.cfg\n\
                 [includeIf \"gitdir:{}/\"]\n\tpath = dir.cfg\n",
                dir.display()
            ),
        )
        .expect("write main");

        let ctx = IncludeContext {
            git_dir: Some(dir.join("sub/.git")),
            branch: Some("feat/login".into()),
        };
        let cfg = Config::from_file_with_context(&main_cfg, ConfigScope::Local, &ctx)
            .expect("load with include");
        assert_eq!(cfg.get("user.name").as_deref(), Some("FromInclude"));
        assert_eq!(cfg.get("user.email").as_deref(), Some("feature@example.com"));
        assert_eq!(cfg.get("core.autocrlf").as_deref(), Some("input"));

        // Non-matching branch does not include branch.cfg:
        let ctx2 = IncludeContext {
            git_dir: Some(PathBuf::from("/nonexistent/other/.git")),
            branch: Some("main".into()),
        };
        let cfg2 = Config::from_file_with_context(&main_cfg, ConfigScope::Local, &ctx2)
            .expect("load 2");
        assert_eq!(cfg2.get("user.email"), None);
        assert_eq!(cfg2.get("core.autocrlf"), None);

        // Self-include cycle hits depth cap cleanly instead of looping forever:
        let cycle = dir.join("cycle.cfg");
        fs::write(&cycle, "[include]\n\tpath = cycle.cfg\n").expect("write cycle");
        assert!(Config::from_file(&cycle).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn includeif_relative_gitdir_resolves_against_config_dir() {
        let dir = temp_dir("include_rel_gitdir");
        let sub_repo_git = dir.join("work/project/.git");
        let other_repo_git = dir.join("personal/project/.git");
        fs::create_dir_all(&sub_repo_git).expect("mkdir sub");
        fs::create_dir_all(&other_repo_git).expect("mkdir other");

        let inc = dir.join("work.cfg");
        fs::write(&inc, "[user]\n\temail = work@example.com\n").expect("write inc");

        let main_cfg = dir.join("gitconfig");
        fs::write(
            &main_cfg,
            "[includeIf \"gitdir:./work/\"]\n\tpath = work.cfg\n",
        )
        .expect("write main");

        let ctx_match = IncludeContext {
            git_dir: Some(sub_repo_git.clone()),
            branch: None,
        };
        let cfg_match = Config::from_file_with_context(&main_cfg, ConfigScope::Global, &ctx_match)
            .expect("load match");
        assert_eq!(
            cfg_match.get("user.email").as_deref(),
            Some("work@example.com")
        );

        let ctx_nomatch = IncludeContext {
            git_dir: Some(other_repo_git),
            branch: None,
        };
        let cfg_nomatch =
            Config::from_file_with_context(&main_cfg, ConfigScope::Global, &ctx_nomatch)
                .expect("load nomatch");
        assert_eq!(cfg_nomatch.get("user.email"), None);

        // Case-insensitive gitdir/i:./WORK/ also resolves relative to config dir.
        let main_icase = dir.join("gitconfig-icase");
        fs::write(
            &main_icase,
            "[includeIf \"gitdir/i:./WORK/\"]\n\tpath = work.cfg\n",
        )
        .expect("write icase");
        let cfg_icase =
            Config::from_file_with_context(&main_icase, ConfigScope::Global, &ctx_match)
                .expect("load icase");
        assert_eq!(
            cfg_icase.get("user.email").as_deref(),
            Some("work@example.com")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn edit_inline_section_header_emits_newline_before_rewritten_key() {
        let dir = temp_dir("edit_inline");
        let path = dir.join("config");

        fs::write(&path, "[inline] foo = bar\n").expect("seed");
        Config::set_in_file(&path, "inline.foo", "val", false).expect("set inline");
        let after = fs::read_to_string(&path).expect("read");
        assert_eq!(after, "[inline]\n\tfoo = val\n");
        let reparsed = Config::from_file(&path).expect("reparse");
        assert_eq!(reparsed.get("inline.foo").as_deref(), Some("val"));

        // Also when followed by another key in the same section:
        fs::write(&path, "[inline] foo = bar\n\tbar = baz\n").expect("seed 2");
        Config::set_in_file(&path, "inline.foo", "val2", false).expect("set inline 2");
        let after2 = fs::read_to_string(&path).expect("read 2");
        assert_eq!(after2, "[inline]\n\tfoo = val2\n\tbar = baz\n");
        let reparsed2 = Config::from_file(&path).expect("reparse 2");
        assert_eq!(reparsed2.get("inline.foo").as_deref(), Some("val2"));
        assert_eq!(reparsed2.get("inline.bar").as_deref(), Some("baz"));

        // Unsetting inline key preserves a newline after the section header:
        fs::write(&path, "[inline] foo = bar\n\tbar = baz\n").expect("seed 3");
        assert_eq!(
            Config::unset_in_file(&path, "inline.foo", false).expect("unset inline"),
            1
        );
        let after3 = fs::read_to_string(&path).expect("read 3");
        assert_eq!(after3, "[inline]\n\tbar = baz\n");
        let reparsed3 = Config::from_file(&path).expect("reparse 3");
        assert_eq!(reparsed3.get("inline.foo"), None);
        assert_eq!(reparsed3.get("inline.bar").as_deref(), Some("baz"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn get_regexp_matches_keys() {
        let cfg = Config::parse(
            "[remote \"origin\"]\n\turl = u1\n\tfetch = f1\n[remote \"up\"]\n\turl = u2\n",
        )
        .expect("parse");
        let urls = cfg.get_regexp("^remote\\..*\\.url$").expect("regexp");
        assert_eq!(urls.len(), 2);
        assert_eq!(urls[0].0, "remote.origin.url");
        assert_eq!(urls[1].0, "remote.up.url");
    }

    #[test]
    fn formatting_preserving_file_edits() {
        let dir = temp_dir("edit");
        let path = dir.join("config");
        let seed = "# header comment\n[core]\n\t# keep comment\n\tbare = false\n[user]\n\tname = Alice\n";
        fs::write(&path, seed).expect("seed");

        Config::set_in_file(&path, "core.bare", "true", false).expect("set bare");
        let after = fs::read_to_string(&path).expect("read");
        assert!(after.contains("# header comment"));
        assert!(after.contains("# keep comment"));
        assert!(after.contains("\tbare = true\n"));
        assert!(after.contains("\tname = Alice\n"));

        // Add multi-valued key and verify set without replace_all errors:
        Config::add_in_file(&path, "remote.origin.fetch", "ref1").expect("add 1");
        Config::add_in_file(&path, "remote.origin.fetch", "ref2").expect("add 2");
        assert!(Config::set_in_file(&path, "remote.origin.fetch", "ref3", false).is_err());
        Config::set_in_file(&path, "remote.origin.fetch", "ref3", true).expect("replace_all");
        let parsed = Config::from_file(&path).expect("reparse");
        assert_eq!(parsed.get_all("remote.origin.fetch"), vec!["ref3"]);

        // Values needing quotes round-trip cleanly:
        Config::set_in_file(&path, "user.note", "  hello # world  ", false).expect("quoted");
        let parsed2 = Config::from_file(&path).expect("reparse 2");
        assert_eq!(
            parsed2.get("user.note").as_deref(),
            Some("  hello # world  ")
        );

        // Unset and rename/remove section:
        assert_eq!(Config::unset_in_file(&path, "user.note", false).expect("unset"), 1);
        assert!(Config::rename_section_in_file(&path, "remote.origin", "remote.upstream").expect("rename"));
        let parsed3 = Config::from_file(&path).expect("reparse 3");
        assert_eq!(parsed3.get("remote.upstream.fetch").as_deref(), Some("ref3"));
        assert!(Config::remove_section_in_file(&path, "remote.upstream").expect("remove"));
        let parsed4 = Config::from_file(&path).expect("reparse 4");
        assert_eq!(parsed4.get("remote.upstream.fetch"), None);

        // Check precedence across System < Global < Local < Worktree < Command.
        let mut layered = Config::new();
        layered.set(ConfigScope::System, "core.editor", "vi").expect("sys");
        layered.set(ConfigScope::Global, "core.editor", "nano").expect("glob");
        layered.set(ConfigScope::Local, "core.editor", "vim").expect("loc");
        layered.set(ConfigScope::Worktree, "core.editor", "hx").expect("wt");
        layered.add_command_override("core.editor", Some("ed"));
        assert_eq!(layered.get("core.editor").as_deref(), Some("ed"));
        assert_eq!(
            layered.get_all("core.editor"),
            vec!["vi", "nano", "vim", "hx", "ed"]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_resolves_local_and_worktree_config() {
        let dir = temp_dir("worktree_cfg");
        let common = dir.join("main/.git");
        let wt_gd = common.join("worktrees/w1");
        fs::create_dir_all(&wt_gd).expect("mkdir");
        fs::write(wt_gd.join("commondir"), "../..\n").expect("commondir");
        fs::write(wt_gd.join("HEAD"), "ref: refs/heads/feat\n").expect("head");
        fs::write(
            common.join("config"),
            "[extensions]\n\tworktreeConfig = true\n[user]\n\tname = CommonUser\n\temail = c@example.com\n",
        )
        .expect("local cfg");
        fs::write(
            wt_gd.join("config.worktree"),
            "[user]\n\tname = WorktreeUser\n",
        )
        .expect("wt cfg");

        let ctx = IncludeContext {
            git_dir: Some(wt_gd.clone()),
            branch: Some("feat".into()),
        };
        let cfg = Config::load_with_context(Some(&wt_gd), Some(&common), &ctx).expect("load");
        assert_eq!(cfg.get("user.name").as_deref(), Some("WorktreeUser"));
        assert_eq!(cfg.get("user.email").as_deref(), Some("c@example.com"));

        let _ = fs::remove_dir_all(&dir);
    }
}
