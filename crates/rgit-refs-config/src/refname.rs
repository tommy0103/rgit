//! Reference-name validation and manipulation (`git check-ref-format` rules).

use crate::error::{Error, Result};

/// Options mirroring `git check-ref-format` flags.
#[derive(Clone, Copy, Debug, Default)]
pub struct CheckRefFormatOptions {
    /// Allow a single-component ref name (`--allow-onelevel`).
    pub allow_onelevel: bool,
    /// Allow a single `*` wildcard in the refname (`--refspec-pattern`).
    pub refspec_pattern: bool,
    /// Collapse multiple `/` and strip leading `/` before validating (`--normalize`).
    /// Trailing `/` is still rejected, matching upstream `git check-ref-format --normalize`.
    pub normalize: bool,
}

/// A validated fully-qualified reference name (`refs/heads/main`, `HEAD`, ...).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RefName {
    full: String,
}

impl RefName {
    /// Validates and wraps a reference name (`git check-ref-format --allow-onelevel` rules).
    pub fn new(name: &str) -> Result<Self> {
        if !Self::is_valid(name) {
            return Err(Error::BadRefName(name.to_string()));
        }
        Ok(RefName {
            full: name.to_string(),
        })
    }

    /// Validates a reference name with explicit `check-ref-format` options.
    ///
    /// When `opts.normalize` is true, returns the normalized ref name.
    pub fn check_format(name: &str, opts: CheckRefFormatOptions) -> Result<String> {
        let candidate = if opts.normalize {
            normalize_refname(name)
        } else {
            name.to_string()
        };

        if !validate_ref_format(&candidate, opts.allow_onelevel, opts.refspec_pattern) {
            return Err(Error::BadRefName(name.to_string()));
        }
        Ok(candidate)
    }

    /// Validates a branch name (`git check-ref-format --branch` semantics for bare names,
    /// rejecting names starting with `-` or equal to `HEAD`).
    pub fn is_valid_branch_name(name: &str) -> bool {
        if name.is_empty() || name.starts_with('-') || name == "HEAD" {
            return false;
        }
        let full = format!("refs/heads/{}", name);
        validate_ref_format(&full, false, false)
    }

    /// Wraps a name without validation (for names read back from disk or from the wire).
    pub fn from_raw(name: impl Into<String>) -> Self {
        RefName { full: name.into() }
    }

    /// Full name.
    pub fn as_str(&self) -> &str {
        &self.full
    }

    /// Name with a well-known prefix removed (`refs/heads/`, `refs/tags/`, `refs/remotes/`).
    pub fn short(&self) -> &str {
        for prefix in ["refs/heads/", "refs/tags/", "refs/remotes/"] {
            if let Some(rest) = self.full.strip_prefix(prefix) {
                return rest;
            }
        }
        &self.full
    }

    /// Appends a path component, validating the result.
    pub fn join(&self, component: &str) -> Result<RefName> {
        RefName::new(&format!("{}/{}", self.full, component))
    }

    /// True when `name` satisfies `git check-ref-format --allow-onelevel` rules.
    pub fn is_valid(name: &str) -> bool {
        validate_ref_format(name, true, false)
    }

    /// True when `name` satisfies strict multi-level `git check-ref-format` rules
    /// (at least one `/`).
    pub fn is_valid_strict(name: &str) -> bool {
        validate_ref_format(name, false, false)
    }

    /// True when the name lives under `refs/`.
    pub fn is_under_refs(&self) -> bool {
        self.full.starts_with("refs/")
    }

    /// True when this ref is per-worktree rather than shared in `commondir`.
    ///
    /// Matches Git's `is_per_worktree_ref`: `HEAD`, `refs/bisect/*`, `refs/worktree/*`,
    /// `refs/rewritten/*`, and any pseudoref (all-uppercase/underscore root name without `/`,
    /// such as `MERGE_HEAD`, `CHERRY_PICK_HEAD`, `ORIG_HEAD`, `FETCH_HEAD`, `REBASE_HEAD`,
    /// `BISECT_HEAD`, `AUTO_MERGE`).
    pub fn is_per_worktree(name: &str) -> bool {
        if name == "HEAD"
            || name.starts_with("refs/bisect/")
            || name.starts_with("refs/worktree/")
            || name.starts_with("refs/rewritten/")
        {
            return true;
        }
        // Any top-level ref not under refs/ (pseudorefs / special refs like ORIG_HEAD, FETCH_HEAD)
        // is per-worktree, except `refs/...` itself.
        !name.contains('/')
    }

    /// True when `name` is a Git pseudoref (all uppercase ASCII letters, digits, `_`, or `-`,
    /// with at least one uppercase letter, no `/`).
    pub fn is_pseudoref(name: &str) -> bool {
        if name.is_empty() || name.contains('/') {
            return false;
        }
        let mut has_upper = false;
        for b in name.bytes() {
            match b {
                b'A'..=b'Z' => has_upper = true,
                b'_' | b'-' | b'0'..=b'9' => {}
                _ => return false,
            }
        }
        has_upper
    }
}

/// Normalizes slashes as in `git check-ref-format --normalize`:
/// collapses consecutive `/` into one and strips leading `/`, while preserving
/// any trailing `/` so validation rejects it (matching upstream Git).
fn normalize_refname(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_slash = false;
    for ch in name.chars() {
        if ch == '/' {
            if !out.is_empty() && !prev_slash {
                out.push('/');
            }
            prev_slash = true;
        } else {
            out.push(ch);
            prev_slash = false;
        }
    }
    out
}

/// Exact port of Git's `check_refname_format` / `check_refname_component`.
fn validate_ref_format(name: &str, allow_onelevel: bool, refspec_pattern: bool) -> bool {
    if name.is_empty() || name == "@" {
        return false;
    }
    if name.starts_with('/') || name.ends_with('/') || name.ends_with('.') {
        return false;
    }

    let bytes = name.as_bytes();
    let mut component_count = 0usize;
    let mut star_count = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        let comp_start = i;
        let mut last = 0u8;
        while i < bytes.len() && bytes[i] != b'/' {
            let ch = bytes[i];
            // Control chars (< 0x20), DEL (0x7f), space, ~, ^, :, ?, [, \
            if ch <= 0x20 || ch == 0x7f {
                return false;
            }
            match ch {
                b'~' | b'^' | b':' | b'?' | b'[' | b'\\' => return false,
                b'*' => {
                    if !refspec_pattern {
                        return false;
                    }
                    star_count += 1;
                    if star_count > 1 {
                        return false;
                    }
                }
                b'.' => {
                    if last == b'.' {
                        return false; // ".."
                    }
                }
                b'{' => {
                    if last == b'@' {
                        return false; // "@{"
                    }
                }
                _ => {}
            }
            last = ch;
            i += 1;
        }

        let comp = &name[comp_start..i];
        if comp.is_empty() {
            return false; // "//"
        }
        if comp.starts_with('.') || comp.ends_with('.') || comp.ends_with(".lock") {
            return false;
        }
        component_count += 1;

        if i < bytes.len() {
            // Skip '/'
            i += 1;
            if i == bytes.len() {
                return false; // trailing '/'
            }
        }
    }

    if component_count < 2 && !allow_onelevel {
        return false;
    }
    true
}

impl std::fmt::Display for RefName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.full)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_normal_names() {
        for n in [
            "HEAD",
            "refs/heads/main",
            "refs/tags/v1.0",
            "refs/remotes/origin/main",
            "refs/heads/a@b",
            "refs/heads/foo.bar/baz",
            "refs/heads/lock.file",
            "refs/heads/@foo",
            "refs/heads/foo@",
            "refs/heads/a{b}",
        ] {
            assert!(RefName::is_valid(n), "{} should be valid", n);
        }
    }

    #[test]
    fn rejects_bad_names() {
        for n in [
            "",
            "/",
            "/refs/heads/main",
            "refs/heads/",
            "refs/heads/a..b",
            "refs/heads/a b",
            "refs/heads/a\tb",
            "refs/heads/a\x01b",
            "refs/heads/a\x7fb",
            "refs/heads/.hidden",
            "refs/heads/foo./bar",
            "refs/heads/x.lock",
            "refs/heads/x.lock/y",
            "refs/heads/a~1",
            "refs/heads/a^",
            "refs/heads/a:b",
            "refs/heads/a?",
            "refs/heads/a*",
            "refs/heads/a[",
            "refs/heads/a\\b",
            "refs/heads//a",
            "refs/heads/a.",
            "@",
            "refs/heads/a@{1}",
        ] {
            assert!(!RefName::is_valid(n), "{} should be invalid", n);
        }
    }

    #[test]
    fn check_format_options() {
        let strict = CheckRefFormatOptions::default();
        assert!(RefName::check_format("HEAD", strict).is_err());
        assert_eq!(
            RefName::check_format("refs/heads/main", strict).expect("ok"),
            "refs/heads/main"
        );

        let pat = CheckRefFormatOptions {
            refspec_pattern: true,
            ..Default::default()
        };
        assert!(RefName::check_format("refs/heads/*", pat).is_ok());
        assert!(RefName::check_format("refs/*/heads/*", pat).is_err()); // two '*'

        let norm = CheckRefFormatOptions {
            normalize: true,
            ..Default::default()
        };
        assert_eq!(
            RefName::check_format("/refs//heads///main", norm).expect("norm"),
            "refs/heads/main"
        );
        // Trailing slash must be rejected even with --normalize.
        assert!(RefName::check_format("/refs//heads///main/", norm).is_err());
        assert!(RefName::check_format("refs/heads/main/", norm).is_err());
    }

    #[test]
    fn branch_and_worktree_classification() {
        assert!(RefName::is_valid_branch_name("main"));
        assert!(RefName::is_valid_branch_name("feature/x"));
        assert!(!RefName::is_valid_branch_name("-bad"));
        assert!(!RefName::is_valid_branch_name("HEAD"));
        assert!(!RefName::is_valid_branch_name("a..b"));

        assert!(RefName::is_per_worktree("HEAD"));
        assert!(RefName::is_per_worktree("MERGE_HEAD"));
        assert!(RefName::is_per_worktree("refs/bisect/bad"));
        assert!(RefName::is_per_worktree("refs/worktree/x"));
        assert!(RefName::is_per_worktree("refs/rewritten/a"));
        assert!(!RefName::is_per_worktree("refs/heads/main"));
        assert!(!RefName::is_per_worktree("refs/tags/v1"));
    }

    #[test]
    fn short_and_join() {
        let r = RefName::new("refs/heads/topic/x").expect("valid");
        assert_eq!(r.short(), "topic/x");
        assert_eq!(r.join("y").expect("join").as_str(), "refs/heads/topic/x/y");
        assert!(r.is_under_refs());
        assert_eq!(RefName::new("HEAD").expect("valid").short(), "HEAD");
    }
}
