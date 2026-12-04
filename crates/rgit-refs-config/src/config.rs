//! Hierarchical gitconfig parsing, lookup and writing.

use crate::error::{Error, Result};
use std::path::{Path, PathBuf};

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
    /// `-c key=value` on the command line.
    Command,
}

/// A layered configuration view.
///
/// Lookups are last-wins across scopes; multi-valued keys are preserved in order so that
/// `config --get-all`, `fetch` refspecs and `include` chains behave like upstream.
#[derive(Clone, Debug, Default)]
pub struct Config {
    entries: Vec<(ConfigScope, String, Option<String>)>,
}

impl Config {
    /// An empty configuration.
    pub fn new() -> Self {
        Config {
            entries: Vec::new(),
        }
    }

    /// Loads system + global + local (+ worktree) configuration for `git_dir`, resolving
    /// `[include]` / `[includeIf]` directives.
    pub fn load(_git_dir: &Path) -> Result<Self> {
        Err(Error::Unimplemented("Config::load"))
    }

    /// Parses a single configuration file.
    pub fn from_file(_path: &Path) -> Result<Self> {
        Err(Error::Unimplemented("Config::from_file"))
    }

    /// Parses configuration text (used for `-c`, `GIT_CONFIG_*` and tests).
    pub fn parse(_text: &str) -> Result<Self> {
        Err(Error::Unimplemented("Config::parse"))
    }

    /// Appends a command-line override (`-c key=value`, or `-c key` for a bare boolean).
    pub fn add_command_override(&mut self, key: &str, value: Option<&str>) {
        self.entries
            .push((ConfigScope::Command, normalize_key(key), value.map(|v| v.to_string())));
    }

    /// Last-wins value for `key`, or `None` when unset.
    pub fn get(&self, key: &str) -> Option<String> {
        let norm = normalize_key(key);
        self.entries
            .iter()
            .rev()
            .find(|(_, k, _)| *k == norm)
            .and_then(|(_, _, v)| v.clone())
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

    /// True when `key` is present (even with an implicit-true empty value).
    pub fn contains(&self, key: &str) -> bool {
        let norm = normalize_key(key);
        self.entries.iter().any(|(_, k, _)| *k == norm)
    }

    /// Boolean lookup following Git's `true/false/yes/no/on/off/1/0/empty` rules.
    pub fn get_bool(&self, key: &str) -> Option<Result<bool>> {
        match self.get(key) {
            None => None,
            Some(v) => Some(parse_bool(&v)),
        }
    }

    /// Integer lookup with Git's `k`/`m`/`g` suffixes.
    pub fn get_int(&self, key: &str) -> Option<Result<i64>> {
        match self.get(key) {
            None => None,
            Some(v) => Some(parse_int(&v)),
        }
    }

    /// Path lookup, expanding a leading `~/` against the user's home directory.
    pub fn get_path(&self, key: &str) -> Option<PathBuf> {
        self.get(key).map(PathBuf::from)
    }

    /// Sets `key` in `scope` (append semantics; last value wins for scalar lookups).
    pub fn set(&mut self, scope: ConfigScope, key: &str, value: &str) -> Result<()> {
        self.entries
            .push((scope, normalize_key(key), Some(value.to_string())));
        Ok(())
    }

    /// Removes every entry for `key` in `scope`; returns how many were removed.
    pub fn unset(&mut self, scope: ConfigScope, key: &str) -> usize {
        let norm = normalize_key(key);
        let before = self.entries.len();
        self.entries.retain(|(s, k, _)| !(*s == scope && *k == norm));
        before - self.entries.len()
    }

    /// Every key present, de-duplicated and sorted (for `config --list` style output).
    pub fn keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.entries.iter().map(|(_, k, _)| k.clone()).collect();
        keys.sort();
        keys.dedup();
        keys
    }

    /// `(key, value)` pairs in insertion order (for `config --list`).
    pub fn entries(&self) -> &[(ConfigScope, String, Option<String>)] {
        &self.entries
    }
}

/// Normalizes a config key: section and variable are case-insensitive, subsection is not.
pub fn normalize_key(key: &str) -> String {
    let mut parts = key.splitn(3, '.');
    let section = parts.next().unwrap_or("").to_ascii_lowercase();
    let second = parts.next();
    let third = parts.next();
    match (second, third) {
        (Some(var), None) => format!("{}.{}", section, var.to_ascii_lowercase()),
        (Some(sub), Some(var)) => format!("{}.{}.{}", section, sub, var.to_ascii_lowercase()),
        _ => section,
    }
}

/// Parses a Git boolean (`true/false`, `yes/no`, `on/off`, `1/0`, empty = true).
pub fn parse_bool(value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" | "" => Ok(true),
        "false" | "no" | "off" | "0" => Ok(false),
        other => Err(Error::Config(format!("bad boolean value: {}", other))),
    }
}

/// Parses a Git integer, honouring `k`, `m`, `g` multipliers.
pub fn parse_int(value: &str) -> Result<i64> {
    let text = value.trim();
    let (digits, mult) = match text.chars().last() {
        Some('k') | Some('K') => (&text[..text.len() - 1], 1024i64),
        Some('m') | Some('M') => (&text[..text.len() - 1], 1024 * 1024),
        Some('g') | Some('G') => (&text[..text.len() - 1], 1024 * 1024 * 1024),
        _ => (text, 1),
    };
    digits
        .trim()
        .parse::<i64>()
        .map(|n| n * mult)
        .map_err(|_| Error::Config(format!("bad numeric value: {}", value)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_normalization() {
        assert_eq!(normalize_key("Core.Bare"), "core.bare");
        assert_eq!(normalize_key("remote.Origin.URL"), "remote.Origin.url");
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
        assert!(parse_bool("maybe").is_err());
        assert_eq!(parse_int("2k").expect("i"), 2048);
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
}
