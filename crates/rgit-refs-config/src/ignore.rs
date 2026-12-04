//! `.gitignore` / `.git/info/exclude` / `core.excludesFile` rule stacks.
//!
//! Implements upstream Git's `gitignore(5)` semantics:
//! - Blank lines and `#` comments are ignored (unless `\#` is escaped).
//! - Unescaped trailing spaces are stripped (`\ ` preserves a trailing space).
//! - Leading `!` negates the pattern (unless `\!` is escaped).
//! - Trailing `/` restricts the pattern to directories only.
//! - Patterns containing a `/` (other than a trailing `/`) are anchored relative to the
//!   layer's `base` directory; leading `/` is stripped after setting the anchored flag.
//! - Patterns without a `/` match against the basename at any depth under `base`.
//! - Globbing uses Git's `wildmatch` (`*`, `?`, `[...]`, `**`).
//! - Precedence: layers are ordered from lowest precedence (e.g. `core.excludesFile`,
//!   `.git/info/exclude`, root `.gitignore`) to highest precedence (deeper `.gitignore`);
//!   within each layer, later rules override earlier rules.
//! - Matches against parent directories are checked only by the caller during traversal
//!   (or via [`IgnoreStack::check_with_parents`]), matching Git's rule that a negated
//!   pattern cannot re-include a file if a parent directory was excluded.

use crate::config::Config;
use crate::error::Result;
use crate::repo::RepoPaths;
use crate::wildmatch::{has_glob_meta, wildmatch, WildmatchFlags};
use std::fs;
use std::path::{Path, PathBuf};

/// Outcome of testing a path against an ignore stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchResult {
    /// A matching rule with no negation: the path is ignored.
    Ignored,
    /// A matching negated rule (`!pattern`): the path is explicitly not ignored.
    NotIgnored,
    /// No rule matched; the caller decides (e.g. directory traversal continues).
    Undecided,
}

/// Metadata for a matching rule (for `git check-ignore -v`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IgnoreMatch {
    /// Whether the match ignored or un-ignored the path.
    pub result: MatchResult,
    /// Source file path (if loaded from disk), else empty.
    pub source: PathBuf,
    /// 1-based line number in the source file.
    pub line_number: usize,
    /// Original pattern line (without trailing newline).
    pub pattern: String,
}

#[derive(Clone, Debug)]
struct IgnoreRule {
    pattern: Vec<u8>,
    raw_pattern: String,
    line_number: usize,
    negated: bool,
    dir_only: bool,
    /// True if pattern contains a `/` (other than a trailing `/`), so it matches relative
    /// to the layer's `base` rather than matching any basename.
    anchored: bool,
    /// Fast path: true if pattern contains no glob metacharacters (`*`, `?`, `[`, `\`).
    is_literal: bool,
}

#[derive(Clone, Debug)]
struct IgnoreLayer {
    /// Normalized repo-relative base prefix with no leading or trailing `/` (empty for repo root).
    base_prefix: Vec<u8>,
    source: PathBuf,
    rules: Vec<IgnoreRule>,
}

/// An ordered stack of ignore files, each anchored at its own base directory.
#[derive(Clone, Debug, Default)]
pub struct IgnoreStack {
    layers: Vec<IgnoreLayer>,
    ignore_case: bool,
}

impl IgnoreStack {
    /// An empty stack.
    pub fn new() -> Self {
        IgnoreStack {
            layers: Vec::new(),
            ignore_case: false,
        }
    }

    /// Loads standard repository-level ignore files (`core.excludesFile` or XDG default,
    /// plus `<common_dir>/info/exclude`) in upstream precedence order (lowest first), and
    /// sets `ignore_case` from `core.ignorecase`.
    ///
    /// Per-directory `.gitignore` files should be added on top via `add_file` as traversal
    /// descends.
    pub fn load_repo_defaults(repo: &RepoPaths, config: &Config) -> Result<Self> {
        let mut stack = IgnoreStack::new();
        if let Some(Ok(ic)) = config.get_bool("core.ignorecase") {
            stack.ignore_case = ic;
        }

        // 1. Lowest precedence: core.excludesFile (or $XDG_CONFIG_HOME/git/ignore or ~/.config/git/ignore)
        let global_excludes = if let Some(p) = config.get_path("core.excludesfile") {
            if p.as_os_str().is_empty() {
                None
            } else {
                Some(p)
            }
        } else {
            default_xdg_ignore_path()
        };
        if let Some(p) = global_excludes {
            if p.is_file() {
                stack.add_file(Path::new(""), &p)?;
            }
        }

        // 2. Repository-local `<common_dir>/info/exclude`
        let info_exclude = repo.common_dir().join("info/exclude");
        if info_exclude.is_file() {
            stack.add_file(Path::new(""), &info_exclude)?;
        }

        Ok(stack)
    }

    /// Appends the rules of one ignore file whose patterns are relative to `base`.
    pub fn add_file(&mut self, base: &Path, path: &Path) -> Result<()> {
        let bytes = fs::read(path)?;
        let text = String::from_utf8_lossy(&bytes);
        let rules = parse_ignore_rules(&text);
        self.layers.push(IgnoreLayer {
            base_prefix: normalize_base(base),
            source: path.to_path_buf(),
            rules,
        });
        Ok(())
    }

    /// Appends raw ignore-file text anchored at `base`.
    pub fn add_rules(&mut self, base: &Path, text: &str) {
        let rules = parse_ignore_rules(text);
        self.layers.push(IgnoreLayer {
            base_prefix: normalize_base(base),
            source: PathBuf::new(),
            rules,
        });
    }

    /// Enables or disables ASCII case-insensitive matching (for `core.ignorecase`).
    pub fn set_ignore_case(&mut self, icase: bool) {
        self.ignore_case = icase;
    }

    /// True when ASCII case-insensitive matching is enabled.
    pub fn ignore_case(&self) -> bool {
        self.ignore_case
    }

    /// Number of layers currently loaded.
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// True when no layer is loaded.
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Removes the last pushed layer (useful for stack-based directory traversal).
    pub fn pop_layer(&mut self) -> bool {
        self.layers.pop().is_some()
    }

    /// Tests a repository-relative path (`/`-separated, no leading `/`).
    ///
    /// Later (deeper) layers win over earlier (shallower) ones; within a layer, the last
    /// matching rule wins.
    pub fn check(&self, rel_path: &[u8], is_dir: bool) -> MatchResult {
        self.check_detailed(rel_path, is_dir)
            .map_or(MatchResult::Undecided, |m| m.result)
    }

    /// Like [`IgnoreStack::check`], returning detailed rule provenance (for `check-ignore -v`).
    pub fn check_detailed(&self, rel_path: &[u8], is_dir: bool) -> Option<IgnoreMatch> {
        let path = trim_slashes(rel_path);
        if path.is_empty() {
            return None;
        }
        // Evaluate layers from highest precedence (last pushed) to lowest, and rules in each
        // layer from last to first — the first matching rule decides.
        for layer in self.layers.iter().rev() {
            let Some(sub_path) = strip_base_prefix(path, &layer.base_prefix, self.ignore_case)
            else {
                continue;
            };
            let basename = match sub_path.iter().rposition(|&b| b == b'/') {
                Some(idx) => &sub_path[idx + 1..],
                None => sub_path,
            };
            for rule in layer.rules.iter().rev() {
                if rule_matches(rule, sub_path, basename, is_dir, self.ignore_case) {
                    return Some(IgnoreMatch {
                        result: if rule.negated {
                            MatchResult::NotIgnored
                        } else {
                            MatchResult::Ignored
                        },
                        source: layer.source.clone(),
                        line_number: rule.line_number,
                        pattern: rule.raw_pattern.clone(),
                    });
                }
            }
        }
        None
    }

    /// Checks a path and all of its ancestor directories (matching Git's rule that once an
    /// ancestor directory is ignored, files inside it cannot be re-included by `!pattern`).
    pub fn check_with_parents(&self, rel_path: &[u8], is_dir: bool) -> MatchResult {
        let path = trim_slashes(rel_path);
        if path.is_empty() {
            return MatchResult::Undecided;
        }
        // Check each ancestor directory top-down.
        for (idx, &b) in path.iter().enumerate() {
            if b == b'/' {
                if self.check(&path[..idx], true) == MatchResult::Ignored {
                    return MatchResult::Ignored;
                }
            }
        }
        self.check(path, is_dir)
    }

    /// Convenience wrapper: true when [`IgnoreStack::check`] returns [`MatchResult::Ignored`].
    pub fn is_ignored(&self, rel_path: &[u8], is_dir: bool) -> bool {
        matches!(self.check(rel_path, is_dir), MatchResult::Ignored)
    }
}

fn default_xdg_ignore_path() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return Some(PathBuf::from(xdg).join("git/ignore"));
        }
    }
    std::env::var("HOME")
        .ok()
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".config/git/ignore"))
}

pub(crate) fn normalize_base(base: &Path) -> Vec<u8> {
    let s = base.to_string_lossy().replace('\\', "/");
    let mut trimmed = s.trim_matches('/');
    if trimmed == "." {
        trimmed = "";
    } else if let Some(rest) = trimmed.strip_prefix("./") {
        trimmed = rest;
    }
    trimmed.as_bytes().to_vec()
}

pub(crate) fn trim_slashes(p: &[u8]) -> &[u8] {
    let mut s = p;
    while s.starts_with(b"/") {
        s = &s[1..];
    }
    while s.ends_with(b"/") {
        s = &s[..s.len() - 1];
    }
    s
}

pub(crate) fn strip_base_prefix<'a>(
    rel_path: &'a [u8],
    base_prefix: &[u8],
    icase: bool,
) -> Option<&'a [u8]> {
    if base_prefix.is_empty() {
        return Some(rel_path);
    }
    if rel_path.len() > base_prefix.len() && rel_path[base_prefix.len()] == b'/' {
        let head = &rel_path[..base_prefix.len()];
        let matches = if icase {
            head.iter()
                .zip(base_prefix.iter())
                .all(|(a, b)| a.to_ascii_lowercase() == b.to_ascii_lowercase())
        } else {
            head == base_prefix
        };
        if matches {
            return Some(&rel_path[base_prefix.len() + 1..]);
        }
    }
    None
}

fn parse_ignore_rules(text: &str) -> Vec<IgnoreRule> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut rules = Vec::new();
    for (idx, raw_line) in text.split('\n').enumerate() {
        let line_no = idx + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if let Some(rule) = parse_ignore_line(line, line_no) {
            rules.push(rule);
        }
    }
    rules
}

fn parse_ignore_line(raw: &str, line_number: usize) -> Option<IgnoreRule> {
    if raw.is_empty() {
        return None;
    }

    // Strip unescaped trailing spaces (tabs are NOT stripped by Git, only ASCII space ' ').
    let bytes = raw.as_bytes();
    let mut end = bytes.len();
    while end > 0 && bytes[end - 1] == b' ' {
        // Count preceding backslashes.
        let mut bs = 0;
        let mut j = end - 1;
        while j > 0 && bytes[j - 1] == b'\\' {
            bs += 1;
            j -= 1;
        }
        if bs % 2 == 1 {
            // The trailing space is escaped (`\ `): keep it.
            break;
        }
        end -= 1;
    }

    let trimmed = &bytes[..end];
    if trimmed.is_empty() || trimmed[0] == b'#' {
        return None;
    }

    let raw_pattern = String::from_utf8_lossy(trimmed).into_owned();
    let mut slice = trimmed;

    let negated = if slice[0] == b'!' {
        slice = &slice[1..];
        true
    } else {
        false
    };

    if slice.is_empty() {
        return None;
    }

    // Trailing `/` means directory-only.
    let dir_only = if slice.ends_with(b"/") {
        slice = &slice[..slice.len() - 1];
        true
    } else {
        false
    };

    if slice.is_empty() {
        return None;
    }

    // If the pattern (after stripping trailing `/`) contains any `/`, it is anchored to `base`.
    let anchored = slice.contains(&b'/');
    if slice.starts_with(b"/") {
        slice = &slice[1..];
    }

    if slice.is_empty() {
        return None;
    }

    // Check if pattern is purely literal (no glob metacharacters and no backslash escapes).
    let is_literal = !has_glob_meta(slice) && !slice.contains(&b'\\');

    Some(IgnoreRule {
        pattern: slice.to_vec(),
        raw_pattern,
        line_number,
        negated,
        dir_only,
        anchored,
        is_literal,
    })
}

fn rule_matches(
    rule: &IgnoreRule,
    sub_path: &[u8],
    basename: &[u8],
    is_dir: bool,
    icase: bool,
) -> bool {
    if rule.dir_only && !is_dir {
        return false;
    }
    let target = if rule.anchored { sub_path } else { basename };
    if rule.is_literal {
        return if icase {
            rule.pattern.len() == target.len()
                && rule
                    .pattern
                    .iter()
                    .zip(target.iter())
                    .all(|(a, b)| a.to_ascii_lowercase() == b.to_ascii_lowercase())
        } else {
            rule.pattern.as_slice() == target
        };
    }
    wildmatch(
        &rule.pattern,
        target,
        WildmatchFlags {
            pathname: true,
            icase,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_stack_is_undecided() {
        let s = IgnoreStack::new();
        assert!(s.is_empty());
        assert_eq!(s.check(b"a/b.txt", false), MatchResult::Undecided);
        assert!(!s.is_ignored(b"a/b.txt", false));
    }

    #[test]
    fn layers_are_recorded() {
        let mut s = IgnoreStack::new();
        s.add_rules(Path::new("."), "*.o\n");
        assert_eq!(s.len(), 1);
    }

    #[test]
    fn negation_directory_only_anchoring_and_doublestar() {
        let mut s = IgnoreStack::new();
        s.add_rules(
            Path::new(""),
            "\
# comment
*.log
!important.log
build/
/rootonly.txt
docs/**/*.pdf
a/**/b
\\#literalhash
\\!literalbang
trailing\\ 
",
        );

        assert_eq!(s.check(b"app.log", false), MatchResult::Ignored);
        assert_eq!(s.check(b"dir/app.log", false), MatchResult::Ignored);
        assert_eq!(s.check(b"important.log", false), MatchResult::NotIgnored);
        assert_eq!(s.check(b"sub/important.log", false), MatchResult::NotIgnored);

        // Directory-only `build/` matches dir `build` and `sub/build`, not file `build`.
        assert_eq!(s.check(b"build", true), MatchResult::Ignored);
        assert_eq!(s.check(b"sub/build", true), MatchResult::Ignored);
        assert_eq!(s.check(b"build", false), MatchResult::Undecided);
        assert_eq!(s.check_with_parents(b"build/out.o", false), MatchResult::Ignored);

        // Leading `/` anchors to base only.
        assert_eq!(s.check(b"rootonly.txt", false), MatchResult::Ignored);
        assert_eq!(s.check(b"sub/rootonly.txt", false), MatchResult::Undecided);

        // `**` across directories.
        assert_eq!(s.check(b"docs/a.pdf", false), MatchResult::Ignored);
        assert_eq!(s.check(b"docs/x/y/a.pdf", false), MatchResult::Ignored);
        assert_eq!(s.check(b"a/b", false), MatchResult::Ignored);
        assert_eq!(s.check(b"a/x/y/b", false), MatchResult::Ignored);

        // Escaped leading `#`, `!`, and trailing space.
        assert_eq!(s.check(b"#literalhash", false), MatchResult::Ignored);
        assert_eq!(s.check(b"!literalbang", false), MatchResult::Ignored);
        assert_eq!(s.check(b"trailing ", false), MatchResult::Ignored);
        assert_eq!(s.check(b"trailing", false), MatchResult::Undecided);
    }

    #[test]
    fn deeper_layer_overrides_outer_layer() {
        let mut s = IgnoreStack::new();
        s.add_rules(Path::new(""), "*.txt\n");
        s.add_rules(Path::new("sub"), "!keep.txt\n");

        assert_eq!(s.check(b"keep.txt", false), MatchResult::Ignored);
        assert_eq!(s.check(b"sub/keep.txt", false), MatchResult::NotIgnored);
        assert_eq!(s.check(b"sub/drop.txt", false), MatchResult::Ignored);
        assert_eq!(s.check(b"other/keep.txt", false), MatchResult::Ignored);
    }

    #[test]
    fn parent_exclusion_blocks_reinclude() {
        let mut s = IgnoreStack::new();
        s.add_rules(Path::new(""), "dir/\n!dir/file.txt\n");

        // Direct check on `dir/file.txt` matches `!dir/file.txt`,
        // while `check_with_parents` sees `dir` is ignored and refuses re-inclusion.
        assert_eq!(s.check(b"dir/file.txt", false), MatchResult::NotIgnored);
        assert_eq!(
            s.check_with_parents(b"dir/file.txt", false),
            MatchResult::Ignored
        );
    }

    #[test]
    fn case_insensitive_ignore_and_complex_gitignore_patterns() {
        let mut s = IgnoreStack::new();
        s.set_ignore_case(true);
        s.add_rules(
            Path::new(""),
            "\
*.pyc
core
!core/
Lib/site-packages/*
!Lib/site-packages/README.txt
/python
!/Python/
",
        );
        assert_eq!(s.check(b"foo.PYC", false), MatchResult::Ignored);
        assert_eq!(s.check(b"core", false), MatchResult::Ignored);
        assert_eq!(s.check(b"Tools/msi/core", true), MatchResult::NotIgnored);
        assert_eq!(
            s.check(b"Lib/site-packages/foo.py", false),
            MatchResult::Ignored
        );
        assert_eq!(
            s.check(b"Lib/site-packages/README.txt", false),
            MatchResult::NotIgnored
        );
        assert_eq!(s.check(b"python", false), MatchResult::Ignored);
        assert_eq!(s.check(b"Python", true), MatchResult::NotIgnored);
    }

    #[test]
    fn load_repo_defaults_respects_excludes_file_and_info_exclude() {
        let dir = std::env::temp_dir().join(format!(
            "rgit-ignore-defaults-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let gd = dir.join(".git");
        fs::create_dir_all(gd.join("info")).expect("mkdir info");
        let global_ex = dir.join("global.ignore");
        fs::write(&global_ex, "*.bak\n*.keep\n").expect("write global");
        fs::write(gd.join("info/exclude"), "!*.keep\n*.tmp\n").expect("write info/exclude");

        let repo = RepoPaths::from_parts(&gd, &gd, Some(dir.clone()), false);
        let mut cfg = Config::new();
        cfg.set(
            crate::ConfigScope::Global,
            "core.excludesfile",
            &global_ex.to_string_lossy(),
        )
        .expect("set");

        let mut stack = IgnoreStack::load_repo_defaults(&repo, &cfg).expect("load defaults");
        // info/exclude overrides core.excludesFile:
        assert_eq!(stack.check(b"a.bak", false), MatchResult::Ignored);
        assert_eq!(stack.check(b"a.keep", false), MatchResult::NotIgnored);
        assert_eq!(stack.check(b"a.tmp", false), MatchResult::Ignored);

        // .gitignore layer overrides info/exclude:
        stack.add_rules(Path::new(""), "!important.tmp\n");
        assert_eq!(
            stack.check(b"important.tmp", false),
            MatchResult::NotIgnored
        );
        assert_eq!(stack.check(b"other.tmp", false), MatchResult::Ignored);

        let _ = fs::remove_dir_all(&dir);
    }
}
