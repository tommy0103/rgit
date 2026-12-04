//! Repository layout discovery, hierarchical configuration, reference storage (loose, packed,
//! symbolic, reflogs), the atomic `.lock` protocol, and path-matching rules
//! (`.gitignore`, `.gitattributes`, pathspecs).
//!
//! This crate deliberately does **not** depend on the object database: refs resolve to object
//! ids, and peeling (`^{}`) is performed by callers that own an object database.
//!
//! Hidden invariants:
//! - Configuration lookup is last-wins across system < global < local < worktree < command
//!   line (`-c`) < environment, with `[include]` / `[includeIf]` resolved lazily.
//! - Ref updates are atomic: write to `<ref>.lock`, fsync, then rename. A stale lock is never
//!   silently stolen.
//! - Reflog appends happen before the ref file is replaced, matching upstream ordering.

#![forbid(unsafe_code)]
#![allow(dead_code)]

pub mod attributes;
pub mod config;
pub mod error;
pub mod ignore;
pub mod lockfile;
pub mod pathspec;
pub mod refname;
pub mod refs;
pub mod repo;
mod wildmatch;

pub use attributes::{AttributeStack, AttributeValue};
pub use config::{Config, ConfigOriginEntry, ConfigScope, IncludeContext};
pub use error::{Error, Result};
pub use ignore::{IgnoreMatch, IgnoreStack, MatchResult};
pub use lockfile::LockFile;
pub use pathspec::{Pathspec, PathspecOptions};
pub use refname::{CheckRefFormatOptions, RefName};
pub use refs::{Head, PackRefsOptions, RefEntry, RefStore, RefValue, ReflogEntry};
pub use repo::{RepoOverrides, RepoPaths};
