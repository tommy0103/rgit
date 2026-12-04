//! Pathspec parsing and matching (`git` pathspec magic: `:(literal)`, `:(glob)`, `:(icase)`,
//! `:(exclude)`, `:(top)`, `:(attr:...)`, `:/`, `:!`, `:^`).
//!
//! Semantics match upstream Git's `pathspec.c` / `dir.c`:
//! - Patterns without `:(top)` / `:/` are prefixed with `cwd_prefix` (or `options.prefix`)
//!   and normalized (handling `.` and `..`, rejecting paths escaping above the repository root).
//! - Default mode (neither `:(literal)` nor `:(glob)`): wildmatch with `pathname = false`
//!   (so `*` can match across `/`), plus directory-prefix matching (a pattern `dir` matches
//!   both `dir` and `dir/anything`).
//! - `:(glob)` mode: wildmatch with `pathname = true` (`*` does not match `/`, `**` crosses `/`),
//!   plus directory-prefix matching for trailing directory components.
//! - `:(literal)` mode: exact byte equality or directory-prefix equality (`pattern/` prefix).
//! - `:(icase)` mode: ASCII case-insensitive matching.
//! - `:(exclude)` / `:!` / `:^`: excludes matching paths; if ALL patterns are excludes, an
//!   implicit match-everything include applies first.
//! - `:(attr:...)`: attribute constraints (`attr`, `-attr`, `!attr`, `attr=val`) evaluated
//!   against an [`AttributeStack`] via [`Pathspec::matches_with_attrs`].

use crate::attributes::{AttributeStack, AttributeValue};
use crate::error::{Error, Result};
use crate::ignore::trim_slashes;
use crate::wildmatch::{has_glob_meta, wildmatch, WildmatchFlags};
use std::path::Path;

/// Parsing options that mirror command-line pathspec flags.
#[derive(Clone, Debug, Default)]
pub struct PathspecOptions {
    /// Treat all patterns literally (`--literal-pathspecs` / `GIT_LITERAL_PATHSPECS`).
    pub literal: bool,
    /// Force glob interpretation (`--glob-pathspecs` / `GIT_GLOB_PATHSPECS`).
    pub glob: bool,
    /// Case-insensitive matching (`--icase-pathspecs` / `GIT_ICASE_PATHSPECS`).
    pub icase: bool,
    /// Patterns are relative to this prefix (overrides `cwd_prefix` when `Some`).
    pub prefix: Option<String>,
    /// Global pathspec magic from `GIT_NOGLOB_PATHSPECS`.
    pub noglob: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AttrRequirement {
    name: String,
    expected: AttrExpected,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum AttrExpected {
    Set,
    Unset,
    Unspecified,
    Value(String),
}

#[derive(Clone, Debug)]
struct CompiledItem {
    /// Normalized repo-relative pattern (no leading or trailing `/`; empty means match everything).
    pattern: Vec<u8>,
    /// Leading literal directory/path prefix before any glob metacharacter (for fast prefix pruning).
    literal_prefix: Vec<u8>,
    literal: bool,
    glob: bool,
    icase: bool,
    exclude: bool,
    attrs: Vec<AttrRequirement>,
}

/// A compiled set of include/exclude pathspec patterns.
#[derive(Clone, Debug, Default)]
pub struct Pathspec {
    patterns: Vec<String>,
    options: PathspecOptions,
    items: Vec<CompiledItem>,
    has_positive: bool,
}

impl Pathspec {
    /// Compiles `patterns` (each may carry pathspec magic).
    pub fn parse(
        patterns: &[String],
        options: &PathspecOptions,
        cwd_prefix: &Path,
    ) -> Result<Self> {
        if options.literal && (options.glob || options.noglob) {
            return Err(Error::BadPattern(
                "literal pathspecs cannot be combined with glob/noglob".into(),
            ));
        }
        if options.glob && options.noglob {
            return Err(Error::BadPattern(
                "glob and noglob pathspecs are mutually exclusive".into(),
            ));
        }

        let effective_prefix = match &options.prefix {
            Some(p) => normalize_prefix_str(p),
            None => normalize_prefix_str(&cwd_prefix.to_string_lossy()),
        };

        let mut items = Vec::with_capacity(patterns.len());
        let mut has_positive = false;

        for raw in patterns {
            let item = compile_item(raw, options, &effective_prefix)?;
            if !item.exclude {
                has_positive = true;
            }
            items.push(item);
        }

        Ok(Pathspec {
            patterns: patterns.to_vec(),
            options: options.clone(),
            items,
            has_positive,
        })
    }

    /// Compiles from raw patterns, using default (wildmatch) semantics.
    pub fn from_patterns(patterns: &[String]) -> Result<Self> {
        Pathspec::parse(patterns, &PathspecOptions::default(), Path::new(""))
    }

    /// True when no pattern is present at all (matches everything).
    pub fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }

    /// Number of compiled patterns (including `:(exclude)` entries).
    pub fn len(&self) -> usize {
        self.patterns.len()
    }

    /// Original pattern strings, in order.
    pub fn patterns(&self) -> &[String] {
        &self.patterns
    }

    /// Tests a repository-relative path (`/`-separated, no leading `/`).
    pub fn matches(&self, rel_path: &[u8], is_dir: bool) -> bool {
        self.matches_with_attrs(rel_path, is_dir, None)
    }

    /// Tests a repository-relative path, evaluating any `:(attr:...)` constraints against
    /// `attrs` when provided.
    pub fn matches_with_attrs(
        &self,
        rel_path: &[u8],
        is_dir: bool,
        attrs: Option<&AttributeStack>,
    ) -> bool {
        if self.items.is_empty() {
            return true;
        }
        let path = trim_slashes(rel_path);

        // 1. Check positive (include) patterns. If there are no positive patterns (only excludes),
        //    everything is included unless excluded below.
        let included = if !self.has_positive {
            true
        } else {
            self.items
                .iter()
                .any(|it| !it.exclude && item_matches(it, path, is_dir, attrs))
        };
        if !included {
            return false;
        }

        // 2. Check negative (`:(exclude)`) patterns.
        for it in &self.items {
            if it.exclude && item_matches(it, path, is_dir, attrs) {
                return false;
            }
        }
        true
    }

    /// True when `rel_path` could be an ancestor directory of a matching path, so directory
    /// traversal may descend into it.
    pub fn matches_prefix(&self, rel_path: &[u8]) -> bool {
        if self.items.is_empty() || !self.has_positive {
            return true;
        }
        let dir = trim_slashes(rel_path);
        if dir.is_empty() {
            return true;
        }
        // If any exclude pattern unconditionally excludes this entire directory (without attr
        // constraints), we could prune, unless a literal match says otherwise — keep it safe
        // and only prune on positive items.
        self.items
            .iter()
            .any(|it| !it.exclude && item_could_match_under_dir(it, dir))
    }
}

fn normalize_prefix_str(s: &str) -> String {
    let slash = s.replace('\\', "/");
    let trimmed = slash.trim_matches('/');
    if trimmed.is_empty() || trimmed == "." {
        String::new()
    } else {
        trimmed.to_string()
    }
}

fn compile_item(
    raw: &str,
    opts: &PathspecOptions,
    prefix: &str,
) -> Result<CompiledItem> {
    let mut literal = opts.literal || opts.noglob;
    let mut glob = opts.glob;
    let mut icase = opts.icase;
    let mut exclude = false;
    let mut top = false;
    let mut attrs: Vec<AttrRequirement> = Vec::new();

    let rest: &str = if opts.literal {
        raw
    } else if let Some(after_colon) = raw.strip_prefix(':') {
        if let Some(after_paren) = after_colon.strip_prefix('(') {
            let Some(close) = after_paren.find(')') else {
                return Err(Error::BadPattern(format!(
                    "unclosed pathspec magic in '{}'",
                    raw
                )));
            };
            let magic_body = &after_paren[..close];
            if !magic_body.is_empty() {
                for tok in magic_body.split(',') {
                    match tok {
                        "top" => top = true,
                        "literal" => literal = true,
                        "glob" => glob = true,
                        "icase" => icase = true,
                        "exclude" => exclude = true,
                        "" => {}
                        other if other.starts_with("attr:") => {
                            let spec = &other["attr:".len()..];
                            parse_attr_magic(spec, &mut attrs)?;
                        }
                        other => {
                            return Err(Error::BadPattern(format!(
                                "invalid pathspec magic '{}' in '{}'",
                                other, raw
                            )));
                        }
                    }
                }
            }
            &after_paren[close + 1..]
        } else {
            // Short magic forms: any sequence of `/`, `!`, `^` terminated by optional `:`.
            let bytes = after_colon.as_bytes();
            let mut idx = 0;
            while idx < bytes.len() {
                match bytes[idx] {
                    b'/' => {
                        top = true;
                        idx += 1;
                    }
                    b'!' | b'^' => {
                        exclude = true;
                        idx += 1;
                    }
                    b':' => {
                        idx += 1;
                        break;
                    }
                    _ => break,
                }
            }
            if idx == 0 {
                // Plain path starting with `:` (not valid short magic).
                raw
            } else {
                &after_colon[idx..]
            }
        }
    } else {
        raw
    };

    if literal && glob {
        return Err(Error::BadPattern(format!(
            "global/per-item 'literal' and 'glob' are incompatible in '{}'",
            raw
        )));
    }

    // Apply prefix unless `:(top)` / `:/` was specified.
    let combined = if top || prefix.is_empty() {
        rest.to_string()
    } else if rest.is_empty() {
        prefix.to_string()
    } else {
        format!("{}/{}", prefix, rest)
    };

    let normalized = normalize_repo_rel_pattern(&combined, raw)?;
    let pattern = normalized.into_bytes();
    let literal_prefix = extract_literal_prefix(&pattern, literal);

    Ok(CompiledItem {
        pattern,
        literal_prefix,
        literal,
        glob,
        icase,
        exclude,
        attrs,
    })
}

fn parse_attr_magic(spec: &str, out: &mut Vec<AttrRequirement>) -> Result<()> {
    // Space-separated attribute requirements inside `attr:...`.
    for tok in spec.split_ascii_whitespace() {
        if tok.is_empty() {
            continue;
        }
        if let Some(name) = tok.strip_prefix('!') {
            if name.is_empty() {
                return Err(Error::BadPattern(format!("empty attr name in '{}'", spec)));
            }
            out.push(AttrRequirement {
                name: name.to_string(),
                expected: AttrExpected::Unspecified,
            });
        } else if let Some(name) = tok.strip_prefix('-') {
            if name.is_empty() {
                return Err(Error::BadPattern(format!("empty attr name in '{}'", spec)));
            }
            out.push(AttrRequirement {
                name: name.to_string(),
                expected: AttrExpected::Unset,
            });
        } else if let Some(eq) = tok.find('=') {
            let name = &tok[..eq];
            let val = &tok[eq + 1..];
            if name.is_empty() {
                return Err(Error::BadPattern(format!("empty attr name in '{}'", spec)));
            }
            out.push(AttrRequirement {
                name: name.to_string(),
                expected: AttrExpected::Value(val.to_string()),
            });
        } else {
            out.push(AttrRequirement {
                name: tok.to_string(),
                expected: AttrExpected::Set,
            });
        }
    }
    Ok(())
}

/// Normalizes a repo-relative pathspec pattern (collapsing `.` and `..`, stripping leading
/// and trailing `/`, and rejecting `..` that escapes above the repository root).
fn normalize_repo_rel_pattern(pat: &str, original: &str) -> Result<String> {
    let mut parts: Vec<&str> = Vec::new();
    for comp in pat.split('/') {
        match comp {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Err(Error::BadPattern(format!(
                        "'{}' is outside repository",
                        original
                    )));
                }
            }
            other => parts.push(other),
        }
    }
    Ok(parts.join("/"))
}

fn extract_literal_prefix(pattern: &[u8], literal: bool) -> Vec<u8> {
    if literal {
        return pattern.to_vec();
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i < pattern.len() {
        match pattern[i] {
            b'*' | b'?' | b'[' => break,
            b'\\' => {
                if i + 1 < pattern.len() {
                    out.push(pattern[i + 1]);
                    i += 2;
                } else {
                    break;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    out
}

fn eq_bytes(a: &[u8], b: &[u8], icase: bool) -> bool {
    if a.len() != b.len() {
        return false;
    }
    if icase {
        a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_ascii_lowercase() == y.to_ascii_lowercase())
    } else {
        a == b
    }
}

fn starts_with_bytes(haystack: &[u8], needle: &[u8], icase: bool) -> bool {
    if haystack.len() < needle.len() {
        return false;
    }
    eq_bytes(&haystack[..needle.len()], needle, icase)
}

fn item_matches(
    item: &CompiledItem,
    path: &[u8],
    _is_dir: bool,
    attrs: Option<&AttributeStack>,
) -> bool {
    // Evaluate attribute constraints first if present.
    if !item.attrs.is_empty() {
        let Some(stack) = attrs else {
            return false;
        };
        for req in &item.attrs {
            let actual = stack.get(path, &req.name);
            let ok = match (&req.expected, actual) {
                (AttrExpected::Set, AttributeValue::Set) => true,
                (AttrExpected::Unset, AttributeValue::Unset) => true,
                (AttrExpected::Unspecified, AttributeValue::Unspecified) => true,
                (AttrExpected::Value(exp), AttributeValue::Value(got)) => exp == &got,
                _ => false,
            };
            if !ok {
                return false;
            }
        }
    }

    let pat = item.pattern.as_slice();
    if pat.is_empty() {
        return true;
    }

    // Exact or directory-prefix match when literal (or pattern has no glob metacharacters).
    if item.literal || (!has_glob_meta(pat) && !pat.contains(&b'\\')) {
        if eq_bytes(path, pat, item.icase) {
            return true;
        }
        return path.len() > pat.len()
            && starts_with_bytes(path, pat, item.icase)
            && path[pat.len()] == b'/';
    }

    let flags = WildmatchFlags {
        pathname: item.glob,
        icase: item.icase,
    };

    if wildmatch(pat, path, flags) {
        return true;
    }

    // In Git pathspecs, a pattern matching a directory also matches everything inside it
    // (e.g., `src/*` matches `src/foo/bar.rs` because `src/*` matches `src/foo`).
    for (idx, &b) in path.iter().enumerate() {
        if b == b'/' && wildmatch(pat, &path[..idx], flags) {
            return true;
        }
    }

    false
}

fn item_could_match_under_dir(item: &CompiledItem, dir: &[u8]) -> bool {
    let pat = item.pattern.as_slice();
    if pat.is_empty() {
        return true;
    }

    // If `dir` already matches the item, everything inside `dir` matches too.
    if item_matches(item, dir, true, None) {
        return true;
    }

    // Check literal prefix relationship:
    // Either `dir` is a prefix of `literal_prefix` (we haven't reached the target dir yet),
    // OR `literal_prefix` is a prefix of `dir` (we are inside or past the literal prefix,
    // and wildcards take over).
    let lp = item.literal_prefix.as_slice();
    if lp.is_empty() {
        return true;
    }
    if eq_bytes(dir, lp, item.icase) {
        return true;
    }
    if lp.len() > dir.len()
        && starts_with_bytes(lp, dir, item.icase)
        && lp[dir.len()] == b'/'
    {
        return true;
    }
    if !item.literal && dir.len() > lp.len() && starts_with_bytes(dir, lp, item.icase) {
        return true;
    }
    if dir.len() > lp.len()
        && starts_with_bytes(dir, lp, item.icase)
        && dir[lp.len()] == b'/'
    {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_pathspec_matches_everything() {
        let ps = Pathspec::default();
        assert!(ps.is_empty());
        assert!(ps.matches(b"a/b", false));
        assert!(ps.matches_prefix(b"a"));
        assert!(ps.patterns().is_empty());
    }

    #[test]
    fn prefix_and_top_magic() {
        let ps = Pathspec::parse(
            &["foo.rs".into(), ":/Cargo.toml".into()],
            &PathspecOptions::default(),
            Path::new("crates/core"),
        )
        .expect("parse");

        assert!(ps.matches(b"crates/core/foo.rs", false));
        assert!(!ps.matches(b"foo.rs", false));
        assert!(ps.matches(b"Cargo.toml", false));
        assert!(!ps.matches(b"crates/core/Cargo.toml", false));

        assert!(ps.matches_prefix(b"crates"));
        assert!(ps.matches_prefix(b"crates/core"));
        assert!(!ps.matches_prefix(b"docs"));
    }

    #[test]
    fn literal_glob_icase_and_exclude_magic() {
        let ps = Pathspec::from_patterns(&[
            "src/*.rs".into(),
            ":(exclude)src/generated/*".into(),
            ":!src/skip.rs".into(),
        ])
        .expect("parse");

        assert!(ps.matches(b"src/lib.rs", false));
        assert!(ps.matches(b"src/sub/mod.rs", false)); // default non-glob `*` crosses `/`
        assert!(!ps.matches(b"src/skip.rs", false));
        assert!(!ps.matches(b"src/generated/a.rs", false));

        // `:(glob)` restricts `*` to a single path component.
        let glob_ps = Pathspec::from_patterns(&[":(glob)src/*.rs".into()]).expect("glob");
        assert!(glob_ps.matches(b"src/lib.rs", false));
        assert!(!glob_ps.matches(b"src/sub/mod.rs", false));

        // `:(literal)` does not expand `*`.
        let lit_ps = Pathspec::from_patterns(&[":(literal)a*.txt".into()]).expect("lit");
        assert!(lit_ps.matches(b"a*.txt", false));
        assert!(!lit_ps.matches(b"abc.txt", false));

        // `:(icase)` folds ASCII case.
        let ic_ps = Pathspec::from_patterns(&[":(icase)README.md".into()]).expect("icase");
        assert!(ic_ps.matches(b"readme.MD", false));

        // Exclude-only pathspec includes everything else.
        let ex_only = Pathspec::from_patterns(&[":^vendor/".into()]).expect("ex_only");
        assert!(ex_only.matches(b"src/main.rs", false));
        assert!(!ex_only.matches(b"vendor/dep.c", false));
    }

    #[test]
    fn attr_magic_evaluates_against_attribute_stack() {
        let mut attrs = AttributeStack::new();
        attrs.add_rules(Path::new(""), "*.rs text lang=rust\n*.png binary\n");

        let ps = Pathspec::from_patterns(&[":(attr:text lang=rust)".into()]).expect("attr ps");
        assert!(ps.matches_with_attrs(b"src/lib.rs", false, Some(&attrs)));
        assert!(!ps.matches_with_attrs(b"logo.png", false, Some(&attrs)));

        let ps_bin = Pathspec::from_patterns(&[":(attr:-text)".into()]).expect("bin ps");
        assert!(ps_bin.matches_with_attrs(b"logo.png", false, Some(&attrs)));
        assert!(!ps_bin.matches_with_attrs(b"src/lib.rs", false, Some(&attrs)));
    }

    #[test]
    fn rejects_escaping_repo_and_bad_magic() {
        assert!(Pathspec::from_patterns(&["../outside".into()]).is_err());
        assert!(Pathspec::from_patterns(&[":(unknown)foo".into()]).is_err());
        assert!(Pathspec::from_patterns(&[":(unclosed".into()]).is_err());
        assert!(Pathspec::from_patterns(&[":(literal,glob)foo".into()]).is_err());
    }
}
