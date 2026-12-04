//! `git tag` operations (lightweight and annotated).

use crate::error::{Error, Result};
use rgit_object::{ObjectId, Signature};
use rgit_odb_pack::Odb;
use rgit_refs_config::{RefStore, RepoPaths};

/// One tag as reported by `tag --list`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TagInfo {
    /// Tag name.
    pub name: String,
    /// Fully-qualified ref name.
    pub refname: String,
    /// Object the tag ref points at (the tag object for annotated tags).
    pub id: ObjectId,
    /// Peeled target for annotated tags.
    pub peeled: Option<ObjectId>,
    /// Tagger, when annotated.
    pub tagger: Option<Signature>,
    /// Message, when annotated.
    pub message: Option<String>,
}

/// Tag creation options.
#[derive(Clone, Debug, Default)]
pub struct TagOptions {
    /// Create an annotated tag (`-a`).
    pub annotated: bool,
    /// Force replacement (`-f`).
    pub force: bool,
    /// Message for annotated tags (`-m`).
    pub message: Option<String>,
    /// Tagger identity override.
    pub tagger: Option<Signature>,
    /// Sign the tag (unsupported; must be reported as unsupported when requested).
    pub sign: bool,
}

/// Lists tags, optionally filtered by `pattern`.
pub fn list_tags(_refs: &RefStore, _pattern: Option<&str>) -> Result<Vec<TagInfo>> {
    Err(Error::Unimplemented("list_tags"))
}

/// Creates a lightweight or annotated tag.
pub fn create_tag(
    _repo: &RepoPaths,
    _odb: &Odb,
    _refs: &RefStore,
    _name: &str,
    _target: Option<ObjectId>,
    _options: &TagOptions,
) -> Result<ObjectId> {
    Err(Error::Unimplemented("create_tag"))
}

/// Deletes a tag.
pub fn delete_tag(_repo: &RepoPaths, _refs: &RefStore, _name: &str) -> Result<()> {
    Err(Error::Unimplemented("delete_tag"))
}
