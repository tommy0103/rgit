//! Client-side remote operations: `ls-remote`, `clone`, `fetch`, `push`.

use crate::error::{Error, Result};
use crate::transports::RemoteRef;
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, RefStore, RepoPaths};
use std::path::Path;

/// Options for `git clone`.
#[derive(Clone, Debug, Default)]
pub struct CloneOptions {
    /// Checkout a specific branch (`-b`).
    pub branch: Option<String>,
    /// Clone without a working tree (`--bare` / `--mirror`).
    pub bare: bool,
    pub mirror: bool,
    /// Create a detached checkout at the given commit.
    pub detached: Option<ObjectId>,
    /// Do not check out after cloning (`-n`).
    pub no_checkout: bool,
    /// Depth limit (`--depth`); shallow clones are out of scope and must be refused.
    pub depth: Option<u32>,
    /// Reference repository (`--reference`).
    pub reference: Option<String>,
    /// Origin remote name (defaults to `origin`).
    pub origin: Option<String>,
    /// Use the local transport optimisation (`--local`).
    pub local: bool,
    /// Protocol version to request.
    pub protocol: Option<crate::protocol::ProtocolVersion>,
}

/// Options for `git fetch`.
#[derive(Clone, Debug, Default)]
pub struct FetchOptions {
    /// Refspecs to fetch (defaults to the remote's configured fetch refspecs).
    pub refspecs: Vec<String>,
    /// Fetch tags (`--tags`).
    pub tags: bool,
    /// Prune deleted remote refs (`--prune`).
    pub prune: bool,
    /// Force update of local refs (`-f`).
    pub force: bool,
    /// Dry run (`--dry-run`).
    pub dry_run: bool,
    /// Do not write FETCH_HEAD (`--no-write-fetch-head`).
    pub no_write_fetch_head: bool,
    /// Protocol version to request.
    pub protocol: Option<crate::protocol::ProtocolVersion>,
}

/// Options for `git push`.
#[derive(Clone, Debug, Default)]
pub struct PushOptions {
    /// Refspecs to push.
    pub refspecs: Vec<String>,
    /// Force update (`-f`).
    pub force: bool,
    /// Delete the destination refs (`--delete`).
    pub delete: bool,
    /// Push tags (`--tags`).
    pub tags: bool,
    /// Mirror all refs (`--mirror`).
    pub mirror: bool,
    /// Compare-and-swap old value (`--force-with-lease`).
    pub force_with_lease: bool,
    /// Dry run (`-n`).
    pub dry_run: bool,
    /// Set upstream tracking (`-u`).
    pub set_upstream: bool,
    /// Protocol version to request.
    pub protocol: Option<crate::protocol::ProtocolVersion>,
}

/// Lists references on `url` (`ls-remote`).
pub fn ls_remote(_url: &str, _options: &FetchOptions) -> Result<Vec<RemoteRef>> {
    Err(Error::Unimplemented("ls_remote"))
}

/// Clones `url` into `destination`.
pub fn clone(
    _url: &str,
    _destination: &Path,
    _options: &CloneOptions,
) -> Result<()> {
    Err(Error::Unimplemented("clone"))
}

/// Fetches from `remote` (a URL or a configured remote name) into the local repository.
pub fn fetch(
    _repo: &RepoPaths,
    _odb: &Odb,
    _refs: &RefStore,
    _config: &Config,
    _remote: &str,
    _options: &FetchOptions,
) -> Result<Vec<(String, ObjectId)>> {
    Err(Error::Unimplemented("fetch"))
}

/// Pushes `refspecs` to `remote`.
pub fn push(
    _repo: &RepoPaths,
    _odb: &Odb,
    _refs: &RefStore,
    _config: &Config,
    _remote: &str,
    _options: &PushOptions,
) -> Result<Vec<(String, String)>> {
    Err(Error::Unimplemented("push"))
}
