//! Reference-name validation and manipulation.

use crate::error::{Error, Result};

/// A validated fully-qualified reference name (`refs/heads/main`, `HEAD`, ...).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RefName {
    full: String,
}

impl RefName {
    /// Validates and wraps a reference name (`git check-ref-format` rules).
    pub fn new(name: &str) -> Result<Self> {
        if !Self::is_valid(name) {
            return Err(Error::BadRefName(name.to_string()));
        }
        Ok(RefName {
            full: name.to_string(),
        })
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

    /// True when `name` satisfies `git check-ref-format --allow-onelevel` style rules.
    pub fn is_valid(name: &str) -> bool {
        if name.is_empty() || name.ends_with('/') || name.ends_with('.') {
            return false;
        }
        if name.contains("..") || name.contains("//") || name.contains("~") || name.contains("^")
            || name.contains(':') || name.contains('?') || name.contains('*') || name.contains('[')
            || name.contains('\\') || name.contains(" ") || name.contains("@{")
        {
            return false;
        }
        if name.bytes().any(|b| b < 0x20 || b == 0x7f) {
            return false;
        }
        // A path component may not start with '.', and no component may end with ".lock".
        for comp in name.split('/') {
            if comp.is_empty() || comp.starts_with('.') || comp.ends_with(".lock") {
                return false;
            }
        }
        if name == "@" {
            return false;
        }
        true
    }

    /// True when the name lives under `refs/`.
    pub fn is_under_refs(&self) -> bool {
        self.full.starts_with("refs/")
    }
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
        for n in ["HEAD", "refs/heads/main", "refs/tags/v1.0", "refs/remotes/origin/main"] {
            assert!(RefName::is_valid(n), "{} should be valid", n);
        }
    }

    #[test]
    fn rejects_bad_names() {
        for n in [
            "",
            "refs/heads/",
            "refs/heads/a..b",
            "refs/heads/a b",
            "refs/heads/.hidden",
            "refs/heads/x.lock",
            "refs/heads/a~1",
            "refs/heads/a^",
            "refs/heads/a:b",
            "refs/heads/a?",
            "refs/heads/a*",
            "refs/heads/a[",
            "refs/heads//a",
            "refs/heads/a.",
            "@",
            "refs/heads/a@{1}",
        ] {
            assert!(!RefName::is_valid(n), "{} should be invalid", n);
        }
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
