//! Wire protocol and remote transport: pkt-line framing, sideband multiplexing, protocol v1
//! and v2 negotiation, `upload-pack` / `receive-pack` (client and server), local, `file://`,
//! Smart HTTP and SSH transports, refspecs and remotes.
//!
//! Hidden invariants:
//! - pkt-line framing is exact: 4 hex length bytes including themselves, `0000` flush,
//!   `0001` delim, `0002` response-end; oversized packets (`> 65520` bytes) must be rejected
//!   exactly like upstream.
//! - Sideband demultiplexing routes band 1 to stdout, band 2 to stderr and band 3 to a fatal
//!   error, in both directions.
//! - `pull` is **not** implemented here: fetching lives in this crate and merging in
//!   `rgit-merge-rebase`, so the CLI composes `pull`.
//! - The only place in the workspace allowed to spawn a process is [`ssh`], the workspace's
//!   single subprocess boundary: the inline SSH client plus the shared `run_program` /
//!   `run_shell` primitives used to execute user-configured Git extension programs (hooks,
//!   editors, `!alias`, external diff / merge drivers). It never spawns a `git` implementation.
//! - [`filter`] is pure: it parses and canonicalizes object-filter specs (`blob:none`,
//!   `blob:limit=<n>`, `tree:<depth>`, `object:type=<t>`) and answers object predicates
//!   without touching the repository, filesystem, or process table. The wire client and
//!   `upload-pack` server share it to negotiate a normalized `filter <spec>`; serving a
//!   filter is gated by [`UploadPackOptions::allow_filter`](server::UploadPackOptions::allow_filter)
//!   (`uploadpack.allowFilter`).
//! - [`promisor`] discovers a partial clone's promisor remote and performs narrow,
//!   exact-object lazy fetches. It preserves Git's two distinct `GIT_NO_LAZY_FETCH` policies:
//!   clients default to **allowed** (only truthy disables), while the server-side
//!   `upload-pack` default is **disabled** unless the variable is explicitly falsey (`0`).
//!   A configured `remote.<name>.uploadpack` runs through [`ssh`] only; otherwise the exact
//!   OIDs are fetched in-process and verified with the caller's [`rgit_odb_pack::Odb`] handle.

#![forbid(unsafe_code)]
#![allow(dead_code)]

pub mod error;
pub mod filter;
pub mod ops;
pub mod pktline;
pub mod promisor;
pub mod protocol;
pub mod remote;
pub mod server;
pub mod ssh;
pub mod transports;
pub mod url;

pub use error::{Error, Result};
pub use filter::{parse as parse_filter, ObjectFilter};
pub use ops::{
    clone, fetch, fetch_with_report, ls_remote, push, CloneOptions, FetchHeadEntry, FetchOptions,
    FetchReport, PushOptions,
};
pub use pktline::{Packet, PktLineReader, PktLineWriter, SidebandReader, SidebandWriter};
pub use promisor::{
    client_lazy_fetch_allowed, collect_missing_blobs, discover_promisor, discover_repo_promisor,
    lazy_fetch_objects, lazy_fetch_objects_with_policy, server_lazy_fetch_allowed, PromisorRemote,
    LAZY_FETCH_DISABLED_MESSAGE,
};
pub use protocol::{
    AdvertisedRef, Capabilities, Capability, LsRefsRequest, ProtocolVersion, V1Advertisement,
    V2Advertisement,
};
pub use remote::{
    is_excluded_by_negative, map_ref_with_specs, parse_refspec, resolve_refspecs, RefSpec, Remote,
};
pub use server::{
    is_empty_tree_oid, receive_pack, upload_archive, upload_pack, ReceivePackOptions,
    UploadArchiveOptions, UploadPackOptions,
};
pub use ssh::{
    build_invocation, build_invocation_from_env, posix_single_quote, run_program, run_shell,
    run_shell_capture, ProgramEnv, ProgramIo, ProgramOutput, SshChild, SshCommand, SshInvocation,
    DEFAULT_SSH,
};
pub use transports::{
    connect, connect_for_service, HttpTransport, LocalTransport, RemoteRef, Service, SshTransport,
    Transport,
};
pub use url::{default_clone_dir, parse_url, rewrite_url_with_config, HttpUrlParts, Url};
