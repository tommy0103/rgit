//! Revision expression parsing (`rev-parse` semantics).

use crate::error::{Error, Result};
use rgit_object::{ObjectId, ObjectKind};
use rgit_odb_pack::Odb;
use rgit_refs_config::RefStore;

/// A parsed revision expression.
///
/// Supports ref names, abbreviated ids, `^`, `~n`, `^@`, `^!`, `@{n}` reflog selectors,
/// `ref^{}`, `ref^{commit}`, `ref^{tree}`, `ref^{blob}`, `ref^{tag}`, `A..B`, `A...B`,
/// `:path`, `:n:path` index selectors and `--not`/`^` exclusions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RevSpec {
    /// Positive tips, in the order given.
    pub include: Vec<ObjectId>,
    /// Excluded tips (`^A`, `--not A`, left side of `A..B`).
    pub exclude: Vec<ObjectId>,
    /// When the expression was a range, the two endpoints for diagnostics.
    pub range: Option<(ObjectId, ObjectId)>,
    /// True when the expression used the symmetric `A...B` form.
    pub symmetric: bool,
    /// True when the expression came from stdin (`rev-list --stdin`).
    pub from_stdin: bool,
}

impl RevSpec {
    /// An empty specification.
    pub fn new() -> Self {
        RevSpec::default()
    }

    /// True when nothing was requested.
    pub fn is_empty(&self) -> bool {
        self.include.is_empty() && self.exclude.is_empty()
    }
}

/// Resolves one revision expression against refs and the object database.
///
/// `head_name` is the symbolic `HEAD` target used for `@`; pass `None` to treat `@` as an error.
pub fn parse_revision(
    _odb: &Odb,
    _refs: &RefStore,
    _expr: &str,
    _head_name: Option<&str>,
) -> Result<RevSpec> {
    Err(Error::Unimplemented("parse_revision"))
}

/// Peels an object to the requested kind (`^{commit}`, `^{tree}`, `^{blob}`, `^{tag}`).
pub fn peel(_odb: &Odb, _id: &ObjectId, _kind: ObjectKind) -> Result<Option<ObjectId>> {
    Err(Error::Unimplemented("peel"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_spec() {
        let s = RevSpec::new();
        assert!(s.is_empty());
        assert!(!s.symmetric);
        assert!(s.range.is_none());
    }
}
