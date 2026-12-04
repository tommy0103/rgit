//! Canonical Git object model: object ids, kinds, header framing, trees, commits, tags and
//! identity/timestamp formatting.
//!
//! This crate owns the on-disk *wire format* of Git objects and is the single source of truth
//! for object identity. Everything above it (object database, refs, index, revision walking,
//! merge, transport) consumes these types and never re-implements serialization.
//!
//! Hidden invariants:
//! - [`ObjectId`] is an opaque 20-byte value; its representation never leaks.
//! - Canonical serialization is `"<kind> <decimal-size>\0<payload>"` and hashing is SHA-1 over
//!   exactly that byte string.
//! - Tree entries are sorted with Git's directory rule: a tree entry compares as if its name
//!   had a trailing `/` (see [`tree::Tree::sort_key`]).

#![forbid(unsafe_code)]
#![allow(dead_code)]

pub mod commit;
pub mod error;
pub mod ident;
pub mod kind;
pub mod object;
pub mod oid;
pub mod tag;
pub mod tree;

pub use commit::Commit;
pub use error::{Error, Result};
pub use ident::{sanitize_ident_field, Signature, Timestamp};
pub use kind::ObjectKind;
pub use object::{hash_object, parse_header, serialize_object, Object, ObjectHeader};
pub use oid::ObjectId;
pub use tag::Tag;
pub use tree::{compare_tree_names, FileMode, Tree, TreeEntry};
