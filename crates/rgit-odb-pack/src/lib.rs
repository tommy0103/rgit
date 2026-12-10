//! The object database: loose object store, packfile v2 reader (`.idx` v2 fanout binary search,
//! `OFS_DELTA`/`REF_DELTA` chain reconstruction with a bounded cache) and packfile v2 writer
//! (delta compression, `index-pack`, `unpack-objects`, `repack`, `gc`, `prune`, `fsck`).
//!
//! Hidden invariants every implementation must uphold:
//! - **Never buffer a whole `.pack` file.** Lookups binary-search the `.idx` v2 256-entry
//!   fanout table, seek to the entry offset, and inflate only the requested object chain.
//!   Peak footprint for a single-object read must stay far below the pack size.
//! - Delta chains are resolved with a bounded window / LRU cache; a 50-deep `OFS_DELTA` chain
//!   must not allocate 50 full copies of the base object simultaneously.
//! - Reads must be exact: `.pack` byte reads for one object stay within a few MiB even on
//!   250 MiB packs, and `fsck`-validated output must be accepted by the host toolchain.

#![forbid(unsafe_code)]
#![allow(dead_code)]

pub mod delta;
pub mod error;
pub mod loose;
pub mod odb;
pub mod ops;
pub mod pack;
pub mod writer;

pub use delta::{apply_delta, parse_delta_header, DeltaHeader};
pub use error::{Error, Result};
pub use loose::LooseStore;
pub use odb::{
    core_abbrev_len, ObjectData, ObjectSource, Odb, DEFAULT_ABBREV_LEN, MAX_ABBREV_LEN,
    MIN_ABBREV_LEN,
};
pub use ops::{
    fsck, gc, index_pack, prune, repack, unpack_objects, FsckOptions, FsckReport, GcOptions,
    IndexPackOptions, PruneOptions, RepackOptions, UnpackObjectsOptions,
};
pub use pack::{PackFile, PackIndex, PackObjectIter};
pub use writer::{PackWriteResult, PackWriter, PackWriterOptions};
