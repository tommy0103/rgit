//! Server side: `git-upload-pack`, `git-receive-pack`, `git-upload-archive`.

use crate::error::{Error, Result};
use rgit_odb_pack::Odb;
use rgit_refs_config::{RefStore, RepoPaths};
use std::io::{BufRead, Write};

/// Options for `upload-pack`.
#[derive(Clone, Debug, Default)]
pub struct UploadPackOptions {
    /// Advertise protocol v2 (`GIT_PROTOCOL=version=2`).
    pub protocol_v2: bool,
    /// Allow uploading from a repository with `uploadpack.allowReachableSHA1InWant`.
    pub allow_reachable_sha1_in_want: bool,
    /// Allow `filter` (partial clone) — out of scope, must be refused.
    pub allow_filter: bool,
    /// Enable sideband progress.
    pub sideband: bool,
    /// Statistics output.
    pub advertise_capabilities: bool,
}

/// Options for `receive-pack`.
#[derive(Clone, Debug, Default)]
pub struct ReceivePackOptions {
    /// Allow deleting refs.
    pub allow_delete: bool,
    /// Allow non-fast-forward updates.
    pub allow_non_fast_forward: bool,
    /// Allow updating the currently checked out branch.
    pub allow_update_current: bool,
    /// Advertise protocol v2.
    pub protocol_v2: bool,
}

/// Serves `git-upload-pack` over `input`/`output`.
pub fn upload_pack<R: BufRead, W: Write>(
    _repo: &RepoPaths,
    _odb: &Odb,
    _refs: &RefStore,
    _input: &mut R,
    _output: &mut W,
    _options: &UploadPackOptions,
) -> Result<()> {
    Err(Error::Unimplemented("upload_pack"))
}

/// Serves `git-receive-pack` over `input`/`output`.
pub fn receive_pack<R: BufRead, W: Write>(
    _repo: &RepoPaths,
    _odb: &Odb,
    _refs: &RefStore,
    _input: &mut R,
    _output: &mut W,
    _options: &ReceivePackOptions,
) -> Result<()> {
    Err(Error::Unimplemented("receive_pack"))
}
