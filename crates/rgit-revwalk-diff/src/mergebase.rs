//! Merge-base computation, including virtual merge bases for criss-cross histories.

use crate::error::{Error, Result};
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;

/// Best common ancestor of `a` and `b` (first result of [`merge_base_all`]).
pub fn merge_base(_odb: &Odb, _a: &ObjectId, _b: &ObjectId) -> Result<Option<ObjectId>> {
    Err(Error::Unimplemented("merge_base"))
}

/// All best common ancestors of `a` and `b`, sorted by commit date (newest first).
pub fn merge_base_all(_odb: &Odb, _a: &ObjectId, _b: &ObjectId) -> Result<Vec<ObjectId>> {
    Err(Error::Unimplemented("merge_base_all"))
}

/// Best common ancestor of an arbitrary number of commits (`merge-base --octopus`).
pub fn merge_base_octopus(_odb: &Odb, _tips: &[ObjectId]) -> Result<Vec<ObjectId>> {
    Err(Error::Unimplemented("merge_base_octopus"))
}
