//! Client-side remote operations: `ls-remote`, `clone`, `fetch`, `push`.

use crate::error::{Error, Result};
use crate::protocol::ProtocolVersion;
use crate::remote::{
    is_excluded_by_negative, map_ref_with_specs, parse_refspec, resolve_refspecs, RefSpec, Remote,
};
use crate::server::{
    build_pack_bytes, collect_objects_to_send, ingest_pack_bytes, is_ancestor, DEFAULT_UNPACK_LIMIT,
};
use crate::transports::{connect_for_service, RemoteRef, Service};
use crate::url::{parse_url, rewrite_url_with_config, Url};
use rgit_object::{ObjectId, ObjectKind, Tag};
use rgit_odb_pack::Odb;
use rgit_refs_config::repo::{is_git_directory, parse_gitfile};
use rgit_refs_config::{Config, Head, LockFile, RefName, RefStore, RefValue, RepoPaths};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Monotonic sequence for private temporary directories (e.g. dry-run ODB staging).
static OPS_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Maximum tag-peeling hops to protect against cyclic tag objects.
const MAX_TAG_PEEL_DEPTH: usize = 64;

/// Default repository description written by `clone`.
const DEFAULT_DESCRIPTION: &str =
    "Unnamed repository; edit this file 'description' to name the repository.\n";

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
    pub protocol: Option<ProtocolVersion>,
    /// Partial-clone object filter (`--filter=<spec>`), normalized by the transport.
    pub filter: Option<String>,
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
    /// Additional merge-head sources (fully-qualified `branch.<name>.merge` values)
    /// fetched into `FETCH_HEAD` only, even when no configured refspec maps them.
    pub merge_heads: Vec<String>,
    /// Protocol version to request.
    pub protocol: Option<ProtocolVersion>,
    /// Partial-clone/partial-fetch object filter (`--filter=<spec>`).
    pub filter: Option<String>,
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
    pub protocol: Option<ProtocolVersion>,
}

// ============================================================================
// ls-remote
// ============================================================================

/// Lists references on `url` (`ls-remote`).
///
/// Honors `options.protocol`, `options.tags` (filters to `refs/tags/*`), and optional
/// `options.refspecs` patterns.
pub fn ls_remote(url: &str, options: &FetchOptions) -> Result<Vec<RemoteRef>> {
    let parsed = parse_url(url)?;
    let mut transport = connect_for_service(&parsed, Service::UploadPack, options.protocol)?;
    let mut refs = transport.refs()?;

    if options.tags {
        refs.retain(|r| r.name.starts_with("refs/tags/"));
    }
    if !options.refspecs.is_empty() {
        refs.retain(|r| {
            options
                .refspecs
                .iter()
                .any(|pat| matches_ls_remote_pattern(&r.name, pat))
        });
    }

    Ok(refs)
}

/// Matches a refname against a `git ls-remote` pattern (exact match, tail segment match
/// after `/`, or glob with `*`).
fn matches_ls_remote_pattern(refname: &str, pattern: &str) -> bool {
    if pattern.is_empty() {
        return false;
    }
    if pattern.contains('*') {
        if wildcard_match(pattern, refname) {
            return true;
        }
        // Also allow unprefixed tail globs like `v*` matching `refs/tags/v1.0`.
        if !pattern.starts_with("refs/") && !pattern.starts_with("*/") {
            let tail_pat = format!("*/{}", pattern);
            return wildcard_match(&tail_pat, refname);
        }
        return false;
    }
    if refname == pattern {
        return true;
    }
    // Tail match on `/` boundary: `main` matches `refs/heads/main`.
    if let Some(prefix) = refname.strip_suffix(pattern) {
        if prefix.ends_with('/') {
            return true;
        }
    }
    false
}

/// Simple `*` wildcard matcher for `ls-remote` patterns.
fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<u8> = pattern.bytes().collect();
    let t: Vec<u8> = text.bytes().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

// ============================================================================
// clone
// ============================================================================

/// Clones `url` into `destination`.
///
/// Initializes the repository layout (bare, `--mirror`, or non-bare `.git`), writes
/// configuration (`[core]`, `[remote "<origin>"]`, `[branch "<name>"]`), configures
/// `objects/info/alternates` for `--reference`, transfers objects and refs over the
/// negotiated Git wire protocol, and configures `HEAD` and local refs.
///
/// Shallow clones (`options.depth.is_some()`) are explicitly out of scope and refused.
/// Working-tree checkout for non-bare clones is composed by the CLI layer on top of
/// `rgit-index-worktree`.
pub fn clone(url: &str, destination: &Path, options: &CloneOptions) -> Result<()> {
    if options.depth.is_some() {
        return Err(Error::Unsupported(
            "shallow clone (--depth) is not supported".into(),
        ));
    }
    if options.branch.is_some() && options.detached.is_some() {
        return Err(Error::Other(
            "cannot combine --branch with --detached in clone".into(),
        ));
    }

    let origin = options.origin.as_deref().unwrap_or("origin");
    if origin.is_empty() || origin.contains('/') || origin.contains('\0') {
        return Err(Error::Other(format!("invalid remote name '{}'", origin)));
    }

    let is_mirror = options.mirror;
    let is_bare = options.bare || is_mirror;

    // Validate reference repository (if requested) before creating destination files.
    let reference_objects = match options.reference.as_deref() {
        Some(ref_str) => Some(resolve_reference_objects_dir(Path::new(ref_str))?),
        None => None,
    };

    // Load global/system config so `url.<base>.insteadOf`, `protocol.version`, and
    // `init.defaultBranch` work consistently during clone.
    let global_config = Config::load_without_repo().unwrap_or_default();
    let effective_url = rewrite_url_with_config(url, &global_config, false);
    let parsed_url = parse_url(&effective_url)?;
    let protocol = effective_protocol(options.protocol, &global_config);

    // Compute the URL stored in `remote.<origin>.url`: absolutize local paths so subsequent
    // `fetch`/`push` works regardless of cwd, preserving non-local URLs verbatim.
    let stored_url = compute_stored_clone_url(url, &parsed_url)?;

    // Validate destination path before touching disk.
    let dest_existed = destination.exists();
    if dest_existed {
        if !destination.is_dir() {
            return Err(Error::Other(format!(
                "destination path '{}' already exists and is not a directory",
                destination.display()
            )));
        }
        let mut entries = fs::read_dir(destination)?;
        if entries.next().is_some() {
            return Err(Error::Other(format!(
                "destination path '{}' already exists and is not an empty directory",
                destination.display()
            )));
        }
    }

    // Connect and read remote advertisement BEFORE writing destination directories so
    // bad/unreachable URLs never leave partial directories behind.
    let mut transport = connect_for_service(&parsed_url, Service::UploadPack, protocol)?;
    let remote_refs = transport.refs()?;

    let concrete_refs: Vec<&RemoteRef> = remote_refs.iter().filter(|r| !r.id.is_null()).collect();

    // Validate `-b` / `--detached` early against remote advertisement when empty.
    if concrete_refs.is_empty() {
        if let Some(ref br) = options.branch {
            return Err(Error::Rejected(format!(
                "remote branch '{}' not found in upstream {}",
                br, origin
            )));
        }
        if let Some(oid) = options.detached {
            return Err(Error::Rejected(format!(
                "commit {} not found in empty upstream {}",
                oid.to_hex(),
                origin
            )));
        }
    } else if let Some(ref br) = options.branch {
        let head_ref = format!("refs/heads/{}", br);
        let tag_ref = format!("refs/tags/{}", br);
        let found = concrete_refs
            .iter()
            .any(|r| r.name == head_ref || r.name == tag_ref || r.name == *br);
        if !found {
            return Err(Error::Rejected(format!(
                "remote branch '{}' not found in upstream {}",
                br, origin
            )));
        }
    }

    // Create destination directory with automatic rollback cleanup on any error.
    let mut cleanup = CloneCleanupGuard::new(destination.to_path_buf(), !dest_existed);
    fs::create_dir_all(destination)?;

    let git_dir = if is_bare {
        destination.to_path_buf()
    } else {
        destination.join(".git")
    };

    init_repo_skeleton(&git_dir, is_bare, origin, &stored_url, is_mirror)?;

    // Configure `objects/info/alternates` if `--reference` was provided.
    if let Some(ref ref_obj_dir) = reference_objects {
        let info_dir = git_dir.join("objects").join("info");
        fs::create_dir_all(&info_dir)?;
        let alt_path = info_dir.join("alternates");
        let alt_line = format!("{}\n", ref_obj_dir.display());
        fs::write(&alt_path, alt_line.as_bytes())?;
    }

    let work_tree = if is_bare {
        None
    } else {
        Some(destination.to_path_buf())
    };
    let repo = RepoPaths::from_git_dir(&git_dir, work_tree)?;
    let odb = Odb::open_repo(&repo)?;
    let refs = RefStore::open(&repo)?;

    // Handle empty remote repository.
    if concrete_refs.is_empty() {
        let unborn_target = remote_refs
            .iter()
            .find(|r| r.name == "HEAD")
            .and_then(|r| r.symref_target.clone())
            .filter(|t| t.starts_with("refs/heads/"))
            .unwrap_or_else(|| {
                let default_br = global_config
                    .get("init.defaultbranch")
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "master".to_string());
                format!("refs/heads/{}", default_br)
            });

        let head_ref = RefName::from_raw("HEAD");
        refs.set_symbolic(&head_ref, &unborn_target, None)?;

        if !is_bare {
            if let Some(branch_short) = unborn_target.strip_prefix("refs/heads/") {
                Config::set_in_file(
                    &repo.config_path(),
                    &format!("branch.{}.remote", branch_short),
                    origin,
                    true,
                )?;
                Config::set_in_file(
                    &repo.config_path(),
                    &format!("branch.{}.merge", branch_short),
                    &unborn_target,
                    true,
                )?;
            }
        }

        cleanup.disarm();
        return Ok(());
    }

    // Build ref mapping and wants list for the clone mode.
    let mut ref_updates: Vec<(String, ObjectId)> = Vec::new();
    let mut wants: Vec<ObjectId> = Vec::new();

    if is_mirror {
        for r in &concrete_refs {
            if r.name.starts_with("refs/") {
                ref_updates.push((r.name.clone(), r.id));
                if !wants.contains(&r.id) {
                    wants.push(r.id);
                }
            }
        }
    } else if is_bare {
        for r in &concrete_refs {
            if r.name.starts_with("refs/heads/") || r.name.starts_with("refs/tags/") {
                ref_updates.push((r.name.clone(), r.id));
                if !wants.contains(&r.id) {
                    wants.push(r.id);
                }
            }
        }
    } else {
        let remote_prefix = format!("refs/remotes/{}/", origin);
        for r in &concrete_refs {
            if let Some(branch) = r.name.strip_prefix("refs/heads/") {
                ref_updates.push((format!("{}{}", remote_prefix, branch), r.id));
                if !wants.contains(&r.id) {
                    wants.push(r.id);
                }
            } else if r.name.starts_with("refs/tags/") {
                ref_updates.push((r.name.clone(), r.id));
                if !wants.contains(&r.id) {
                    wants.push(r.id);
                }
            }
        }
    }

    // Ensure remote HEAD's OID (for detached remote HEADs) is wanted.
    // Note: `options.detached` may point to a non-tip ancestor commit already reachable from
    // advertised tips, so we do NOT force it into `wants` (which strict servers reject if not
    // an advertised tip); its presence is verified in `fresh_odb` after pack ingest.
    if let Some(remote_head) = concrete_refs.iter().find(|r| r.name == "HEAD") {
        if !wants.contains(&remote_head.id) {
            wants.push(remote_head.id);
        }
    }

    // Collect `haves` from `--reference` alternate (if present) so shared objects need not
    // be transferred again.
    let mut haves: Vec<ObjectId> = Vec::new();
    if let Some(ref ref_obj_dir) = reference_objects {
        if let Some(ref_git_dir) = ref_obj_dir.parent() {
            if is_git_directory(ref_git_dir) {
                if let Ok(ref_repo) = RepoPaths::from_git_dir(ref_git_dir, None) {
                    if let Ok(ref_store) = RefStore::open(&ref_repo) {
                        if let Ok(alt_haves) = collect_local_haves(&odb, &ref_store) {
                            haves = alt_haves;
                        }
                    }
                }
            }
        }
    }

    // Only request objects not already present via alternates.
    let missing_wants: Vec<ObjectId> = wants
        .iter()
        .copied()
        .filter(|id| !odb.exists(id).unwrap_or(false))
        .collect();

    if !missing_wants.is_empty() {
        let pack_bytes =
            transport.fetch_pack_with_filter(&missing_wants, &haves, options.filter.as_deref())?;
        let unpack_limit = config_unpack_limit(&global_config);
        ingest_pack_bytes(&odb, &pack_bytes, unpack_limit)?;
    }

    // Open a fresh ODB handle so any newly installed `.pack`/`.idx` is immediately visible.
    let fresh_odb = Odb::open(odb.objects_dir())?;

    // Write fetched refs (`refs/remotes/<origin>/*`, `refs/tags/*`, or bare/mirror `refs/*`).
    let clone_log = format!("clone: from {}", stored_url);
    for (dst_ref, oid) in &ref_updates {
        let refname = RefName::new(dst_ref)?;
        refs.update_no_deref(&refname, oid, None, Some(&clone_log))?;
    }

    // Determine remote default branch (from `HEAD` symref or OID match against `refs/heads/*`).
    let remote_default_branch = resolve_remote_default_branch(&concrete_refs);

    // For non-bare clones, set `refs/remotes/<origin>/HEAD` when remote HEAD points to a branch.
    if !is_bare {
        if let Some(ref default_br_ref) = remote_default_branch {
            if let Some(short) = default_br_ref.strip_prefix("refs/heads/") {
                let remote_head_name = RefName::new(&format!("refs/remotes/{}/HEAD", origin))?;
                let remote_head_target = format!("refs/remotes/{}/{}", origin, short);
                refs.set_symbolic(&remote_head_name, &remote_head_target, None)?;
            }
        }
    }

    // Configure local `HEAD` and (for non-bare clones) initial local branch & tracking config.
    let head_ref = RefName::from_raw("HEAD");
    if let Some(detached_oid) = options.detached {
        if !fresh_odb.exists(&detached_oid)? {
            return Err(Error::Rejected(format!(
                "detached target object {} not found after clone",
                detached_oid.to_hex()
            )));
        }
        let target_oid = peel_to_commit_or_target(&fresh_odb, detached_oid)?;
        refs.update_no_deref(&head_ref, &target_oid, None, Some(&clone_log))?;
    } else if let Some(ref requested_br) = options.branch {
        let head_candidate = format!("refs/heads/{}", requested_br);
        let tag_candidate = format!("refs/tags/{}", requested_br);

        if let Some(br_ref) = concrete_refs
            .iter()
            .find(|r| r.name == head_candidate || r.name == *requested_br && r.name.starts_with("refs/heads/"))
        {
            let target_branch_ref = br_ref.name.as_str();
            let branch_short = target_branch_ref
                .strip_prefix("refs/heads/")
                .unwrap_or(requested_br.as_str());
            if !is_bare {
                let local_ref = RefName::new(target_branch_ref)?;
                refs.update_no_deref(&local_ref, &br_ref.id, None, Some(&clone_log))?;
                Config::set_in_file(
                    &repo.config_path(),
                    &format!("branch.{}.remote", branch_short),
                    origin,
                    true,
                )?;
                Config::set_in_file(
                    &repo.config_path(),
                    &format!("branch.{}.merge", branch_short),
                    target_branch_ref,
                    true,
                )?;
            }
            refs.set_symbolic(&head_ref, target_branch_ref, Some(&clone_log))?;
        } else if let Some(tag_ref) = concrete_refs
            .iter()
            .find(|r| r.name == tag_candidate || r.name == *requested_br && r.name.starts_with("refs/tags/"))
        {
            let target_oid = peel_to_commit_or_target(&fresh_odb, tag_ref.id)?;
            refs.update_no_deref(&head_ref, &target_oid, None, Some(&clone_log))?;
        } else {
            return Err(Error::Rejected(format!(
                "remote branch '{}' not found in upstream {}",
                requested_br, origin
            )));
        }
    } else if let Some(ref default_br_ref) = remote_default_branch {
        let default_oid = concrete_refs
            .iter()
            .find(|r| r.name == *default_br_ref)
            .map(|r| r.id);
        if let Some(oid) = default_oid {
            if !is_bare {
                let local_ref = RefName::new(default_br_ref)?;
                refs.update_no_deref(&local_ref, &oid, None, Some(&clone_log))?;
                if let Some(branch_short) = default_br_ref.strip_prefix("refs/heads/") {
                    Config::set_in_file(
                        &repo.config_path(),
                        &format!("branch.{}.remote", branch_short),
                        origin,
                        true,
                    )?;
                    Config::set_in_file(
                        &repo.config_path(),
                        &format!("branch.{}.merge", branch_short),
                        default_br_ref,
                        true,
                    )?;
                }
            }
            refs.set_symbolic(&head_ref, default_br_ref, Some(&clone_log))?;
        } else {
            refs.set_symbolic(&head_ref, default_br_ref, None)?;
        }
    } else if let Some(remote_head) = concrete_refs.iter().find(|r| r.name == "HEAD") {
        // Remote HEAD is detached and matches no remote branch.
        let target_oid = peel_to_commit_or_target(&fresh_odb, remote_head.id)?;
        refs.update_no_deref(&head_ref, &target_oid, None, Some(&clone_log))?;
    } else {
        // Fallback: no HEAD advertised at all; point to first `refs/heads/*` if any.
        if let Some(first_br) = concrete_refs
            .iter()
            .find(|r| r.name.starts_with("refs/heads/"))
        {
            if !is_bare {
                let local_ref = RefName::new(&first_br.name)?;
                refs.update_no_deref(&local_ref, &first_br.id, None, Some(&clone_log))?;
                if let Some(branch_short) = first_br.name.strip_prefix("refs/heads/") {
                    Config::set_in_file(
                        &repo.config_path(),
                        &format!("branch.{}.remote", branch_short),
                        origin,
                        true,
                    )?;
                    Config::set_in_file(
                        &repo.config_path(),
                        &format!("branch.{}.merge", branch_short),
                        &first_br.name,
                        true,
                    )?;
                }
            }
            refs.set_symbolic(&head_ref, &first_br.name, Some(&clone_log))?;
        }
    }

    cleanup.disarm();
    Ok(())
}

// ============================================================================
// fetch
// ============================================================================

/// Tag-fetching behaviour for one `fetch` invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TagMode {
    /// Follow tags pointing at fetched/existing objects (`--tags` not set, not `--no-tags`).
    Auto,
    /// Fetch all `refs/tags/*` (`--tags` or `remote.<name>.tagOpt = --tags`).
    All,
    /// Do not follow or fetch tags unless explicitly specified (`--no-tags`).
    None,
}

/// One planned fetch target before pack download and ref application.
#[derive(Clone, Debug)]
struct PlannedFetchRef {
    src_name: String,
    dst_ref: Option<String>,
    oid: ObjectId,
    force: bool,
    for_merge: bool,
}

/// One `FETCH_HEAD` entry as planned by the fetch engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FetchHeadEntry {
    /// Object ID recorded in the first column.
    pub oid: ObjectId,
    /// True when the entry is not an intended merge head.
    pub not_for_merge: bool,
    /// Advertised source ref name (`HEAD` for raw-URL fetches).
    pub src_name: String,
}

/// Result of one fetch: updated refs plus the planned `FETCH_HEAD` entries.
#[derive(Clone, Debug)]
pub struct FetchReport {
    /// `(refname, oid)` pairs created/updated (or fetched into `FETCH_HEAD` when no
    /// destination ref applies).
    pub updated: Vec<(String, ObjectId)>,
    /// Planned entries, before display-URL formatting.
    pub head_entries: Vec<FetchHeadEntry>,
}

/// Fetches from `remote` (a URL or a configured remote name) into the local repository.
///
/// Returns the list of `(refname, oid)` pairs created/updated (or fetched into `FETCH_HEAD`
/// when no destination ref applies).
pub fn fetch(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    config: &Config,
    remote: &str,
    options: &FetchOptions,
) -> Result<Vec<(String, ObjectId)>> {
    Ok(fetch_with_report(repo, odb, refs, config, remote, options)?.updated)
}

/// Like [`fetch`], but also reports the planned `FETCH_HEAD` entries so callers can
/// format and write the file themselves (the CLI's authoritative writer).
pub fn fetch_with_report(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    config: &Config,
    remote: &str,
    options: &FetchOptions,
) -> Result<FetchReport> {
    let (effective_url, configured_remote) = resolve_remote_fetch(config, remote)?;
    let parsed_url = parse_url(&effective_url)?;
    let protocol = effective_protocol(options.protocol, config);

    let effective_prune = options.prune
        || configured_remote.as_ref().is_some_and(|r| r.prune)
        || config_bool(config, "fetch.prune", false);

    let tag_mode = if options.tags {
        TagMode::All
    } else {
        match configured_remote
            .as_ref()
            .and_then(|r| r.tag_opt.as_deref())
        {
            Some("--tags") => TagMode::All,
            Some("--no-tags") => TagMode::None,
            _ => TagMode::Auto,
        }
    };

    let mut transport = connect_for_service(&parsed_url, Service::UploadPack, protocol)?;
    let remote_refs = transport.refs()?;
    let concrete_refs: Vec<&RemoteRef> = remote_refs.iter().filter(|r| !r.id.is_null()).collect();

    // Determine active refspecs and configured tracking refspecs (for opportunistic updates
    // and pruning).
    let configured_fetch_specs = match &configured_remote {
        Some(rem) => rem.fetch_specs()?,
        None => Vec::new(),
    };

    let explicit_mode = !options.refspecs.is_empty();
    let active_specs: Vec<RefSpec> = if explicit_mode {
        let mut parsed = Vec::with_capacity(options.refspecs.len());
        for s in &options.refspecs {
            parsed.push(parse_refspec(s)?);
        }
        parsed
    } else {
        configured_fetch_specs.clone()
    };

    // Determine upstream merge ref for current branch (for FETCH_HEAD merge marking when
    // using default refspecs).
    let current_branch_upstream: Option<String> = if !explicit_mode {
        current_branch_merge_ref(refs, config, remote, &effective_url)
    } else {
        None
    };

    // Git's default-refspec path enters the configured-refspec branch whenever the
    // remote has fetch refspecs *or* the current branch has a matching merge config.
    // Only when neither holds does it fall back to fetching `HEAD`. Transport mirrors
    // that: a branch merge list (explicit `merge_heads` from the CLI or the branch's
    // own matching upstream) suppresses the implicit HEAD fetch even when
    // `remote.<r>.fetch` is empty (t5515 case C).
    let has_branch_merge_config =
        !options.merge_heads.is_empty() || current_branch_upstream.is_some();

    // Plan primary ref updates from `active_specs`.
    let mut planned: Vec<PlannedFetchRef> = Vec::new();
    if explicit_mode {
        plan_explicit_fetch_refs(
            &active_specs,
            &configured_fetch_specs,
            &concrete_refs,
            &mut planned,
        )?;
    } else if !active_specs.is_empty() {
        let ref_names: Vec<&str> = concrete_refs.iter().map(|r| r.name.as_str()).collect();
        let ref_by_name: HashMap<&str, &RemoteRef> =
            concrete_refs.iter().map(|r| (r.name.as_str(), *r)).collect();
        for (src, dst, force) in resolve_refspecs(&active_specs, &ref_names) {
            if let Some(rr) = ref_by_name.get(src.as_str()) {
                let for_merge = current_branch_upstream
                    .as_deref()
                    .is_some_and(|u| u == src);
                planned.push(PlannedFetchRef {
                    src_name: src,
                    dst_ref: Some(dst),
                    oid: rr.id,
                    force,
                    for_merge,
                });
            }
        }
    } else if !has_branch_merge_config {
        if let Some(remote_head) = concrete_refs.iter().find(|r| r.name == "HEAD") {
            // Raw URL (or remote with no fetch refspecs) and no explicit refspecs:
            // fetch HEAD.
            planned.push(PlannedFetchRef {
                src_name: "HEAD".to_string(),
                dst_ref: None,
                oid: remote_head.id,
                force: options.force,
                for_merge: true,
            });
        }
    }

    // Branch merge heads are always fetched for merge, even when no configured refspec
    // maps them (`branch.<name>.merge` may name a ref outside `remote.<name>.fetch`).
    // Such extra heads land only in FETCH_HEAD (`dst_ref = None`), matching Git.
    if !explicit_mode {
        let ref_by_name: HashMap<&str, &RemoteRef> =
            concrete_refs.iter().map(|r| (r.name.as_str(), *r)).collect();
        let mut merge_sources: Vec<String> = options.merge_heads.clone();
        if let Some(upstream) = current_branch_upstream.as_ref() {
            if !merge_sources.iter().any(|src| src == upstream) {
                merge_sources.push(upstream.clone());
            }
        }
        for src in merge_sources {
            let Some(rr) = ref_by_name.get(src.as_str()) else {
                continue;
            };
            if let Some(existing) = planned.iter_mut().find(|p| p.src_name == src) {
                existing.for_merge = true;
            } else {
                planned.push(PlannedFetchRef {
                    src_name: src,
                    dst_ref: None,
                    oid: rr.id,
                    force: false,
                    for_merge: true,
                });
            }
        }
    }

    // Add all remote tags immediately when `TagMode::All` (`--tags`).
    if tag_mode == TagMode::All {
        let already_dst: HashSet<String> = planned
            .iter()
            .filter_map(|p| p.dst_ref.clone())
            .collect();
        for rr in &concrete_refs {
            if !rr.name.starts_with("refs/tags/") {
                continue;
            }
            if is_excluded_by_negative(&active_specs, &rr.name) {
                continue;
            }
            if already_dst.contains(&rr.name) {
                continue;
            }
            planned.push(PlannedFetchRef {
                src_name: rr.name.clone(),
                dst_ref: Some(rr.name.clone()),
                oid: rr.id,
                force: options.force,
                for_merge: false,
            });
        }
    }

    // Collect local `haves` and primary `wants` missing from `odb`.
    let haves = collect_local_haves(odb, refs)?;
    let mut wants: Vec<ObjectId> = Vec::new();
    for item in &planned {
        if !odb.exists(&item.oid)? && !wants.contains(&item.oid) {
            wants.push(item.oid);
        }
    }

    // On `--dry-run`, stage any downloaded pack into a private temporary ODB backed by
    // `odb` as an alternate so the real repository remains 100% untouched on disk while
    // preserving exact FF checks and auto-tag-following.
    let mut dry_run_guard: Option<DryRunOdbGuard> = None;
    let unpack_limit = config_unpack_limit(config);

    if !wants.is_empty() {
        let pack_bytes =
            transport.fetch_pack_with_filter(&wants, &haves, options.filter.as_deref())?;
        if options.dry_run {
            let guard = DryRunOdbGuard::create(odb.objects_dir())?;
            let staging_odb = Odb::open(guard.objects_dir())?;
            ingest_pack_bytes(&staging_odb, &pack_bytes, unpack_limit)?;
            dry_run_guard = Some(guard);
        } else {
            ingest_pack_bytes(odb, &pack_bytes, unpack_limit)?;
        }
    }

    // Open a fresh ODB handle that sees any newly installed packfiles (or dry-run staging).
    let mut check_odb = match &dry_run_guard {
        Some(guard) => Odb::open(guard.objects_dir())?,
        None => Odb::open(odb.objects_dir())?,
    };

    // Phase 2: Auto-tag-following (`TagMode::Auto`).
    if tag_mode == TagMode::Auto {
        let already_dst: HashSet<String> = planned
            .iter()
            .filter_map(|p| p.dst_ref.clone())
            .collect();
        let mut auto_tags: Vec<&RemoteRef> = Vec::new();
        let mut missing_tag_oids: Vec<ObjectId> = Vec::new();

        for rr in &concrete_refs {
            if !rr.name.starts_with("refs/tags/") {
                continue;
            }
            if is_excluded_by_negative(&active_specs, &rr.name) {
                continue;
            }
            if already_dst.contains(&rr.name) {
                continue;
            }
            // Do not overwrite an existing local tag during auto-tag-following.
            if refs.resolve(&rr.name)?.is_some() {
                continue;
            }
            // Follow this tag if its target object (peeled commit or lightweight target)
            // is present in the ODB (either pre-existing or just fetched).
            let target_oid = rr.peeled.unwrap_or(rr.id);
            if check_odb.exists(&target_oid)? {
                auto_tags.push(rr);
                if !check_odb.exists(&rr.id)? && !missing_tag_oids.contains(&rr.id) {
                    missing_tag_oids.push(rr.id);
                }
            }
        }

        if !missing_tag_oids.is_empty() {
            // Include phase-1 fetched wants in `haves` so the server only transmits the
            // missing annotated tag object(s) rather than re-sending already-fetched commits.
            let mut phase2_haves = haves.clone();
            for &w in &wants {
                if !phase2_haves.contains(&w) {
                    phase2_haves.push(w);
                }
            }
            let tag_pack = if transport.protocol_version() == ProtocolVersion::V2 {
                transport.fetch_pack_with_filter(
                    &missing_tag_oids,
                    &phase2_haves,
                    options.filter.as_deref(),
                )?
            } else {
                let mut t2 = connect_for_service(&parsed_url, Service::UploadPack, protocol)?;
                let _ = t2.refs()?;
                t2.fetch_pack_with_filter(
                    &missing_tag_oids,
                    &phase2_haves,
                    options.filter.as_deref(),
                )?
            };

            if options.dry_run {
                if dry_run_guard.is_none() {
                    dry_run_guard = Some(DryRunOdbGuard::create(odb.objects_dir())?);
                }
                let staging_odb = Odb::open(dry_run_guard.as_ref().unwrap().objects_dir())?;
                ingest_pack_bytes(&staging_odb, &tag_pack, unpack_limit)?;
                check_odb = Odb::open(dry_run_guard.as_ref().unwrap().objects_dir())?;
            } else {
                ingest_pack_bytes(odb, &tag_pack, unpack_limit)?;
                check_odb = Odb::open(odb.objects_dir())?;
            }
        }

        for rr in auto_tags {
            if check_odb.exists(&rr.id)? {
                planned.push(PlannedFetchRef {
                    src_name: rr.name.clone(),
                    dst_ref: Some(rr.name.clone()),
                    oid: rr.id,
                    force: false,
                    for_merge: false,
                });
            }
        }
    }

    // Validate all destination ref updates (fast-forward / tag clobber checks) BEFORE
    // mutating any local refs so a rejected non-FF fetch leaves refs consistent.
    struct VerifiedUpdate {
        dst_ref: String,
        old_oid: Option<ObjectId>,
        new_oid: ObjectId,
    }
    let mut verified_updates: Vec<VerifiedUpdate> = Vec::new();
    let mut returned: Vec<(String, ObjectId)> = Vec::new();
    let mut seen_dst: HashSet<String> = HashSet::new();

    for item in &planned {
        match &item.dst_ref {
            Some(dst) => {
                if !seen_dst.insert(dst.clone()) {
                    continue;
                }
                let old_oid = refs.resolve(dst)?;
                if old_oid == Some(item.oid) {
                    continue;
                }
                let effective_force = options.force || item.force;
                if let Some(old) = old_oid {
                    if dst.starts_with("refs/tags/") {
                        if !effective_force {
                            return Err(Error::Rejected(format!(
                                "would clobber existing tag '{}' (use --force to overwrite)",
                                dst
                            )));
                        }
                    } else if !effective_force && !check_fast_forward(&check_odb, old, item.oid)? {
                        return Err(Error::Rejected(format!(
                            "non-fast-forward update for '{}' (use --force to overwrite)",
                            dst
                        )));
                    }
                }
                verified_updates.push(VerifiedUpdate {
                    dst_ref: dst.clone(),
                    old_oid,
                    new_oid: item.oid,
                });
                returned.push((dst.clone(), item.oid));
            }
            None => {
                returned.push((item.src_name.clone(), item.oid));
            }
        }
    }

    // Compute refs to prune when `--prune` is active.
    let prune_targets = if effective_prune && !active_specs.is_empty() {
        compute_prune_targets(refs, &active_specs, &concrete_refs)?
    } else {
        Vec::new()
    };

    let fh_entries: Vec<FetchHeadEntry> = planned
        .iter()
        .map(|p| FetchHeadEntry {
            oid: p.oid,
            not_for_merge: !p.for_merge,
            src_name: p.src_name.clone(),
        })
        .collect();

    // Apply mutations unless `--dry-run`.
    if !options.dry_run {
        // Delete pruned refs BEFORE creating/updating new refs to avoid D/F conflicts.
        for prune_ref in &prune_targets {
            refs.delete(prune_ref, None)?;
        }

        let reflog_msg = format!("fetch {}: update", remote);
        for upd in &verified_updates {
            let refname = RefName::new(&upd.dst_ref)?;
            refs.update_no_deref(
                &refname,
                &upd.new_oid,
                upd.old_oid.as_ref(),
                Some(&reflog_msg),
            )?;
        }

        if !options.no_write_fetch_head {
            let display_remote = configured_remote
                .as_ref()
                .and_then(|r| r.url.as_deref())
                .unwrap_or(&effective_url);
            write_fetch_head(repo, &fh_entries, display_remote)?;
        }
    }

    Ok(FetchReport {
        updated: returned,
        head_entries: fh_entries,
    })
}

/// Plans fetch targets from explicit command-line refspecs, supporting shorthand branch/tag
/// names, 40-hex OIDs, wildcards, negative refspecs, and opportunistic remote-tracking updates.
fn plan_explicit_fetch_refs(
    explicit_specs: &[RefSpec],
    configured_fetch_specs: &[RefSpec],
    concrete_refs: &[&RemoteRef],
    planned: &mut Vec<PlannedFetchRef>,
) -> Result<()> {
    let ref_names: Vec<&str> = concrete_refs.iter().map(|r| r.name.as_str()).collect();
    let ref_by_name: HashMap<&str, &RemoteRef> =
        concrete_refs.iter().map(|r| (r.name.as_str(), *r)).collect();

    for spec in explicit_specs {
        if spec.negative {
            continue;
        }
        if spec.is_delete() {
            return Err(Error::BadRefSpec(format!(
                "delete refspec ':{}' is not valid for fetch",
                spec.dst
            )));
        }

        if spec.wildcard {
            for &rname in &ref_names {
                if is_excluded_by_negative(explicit_specs, rname) {
                    continue;
                }
                if !spec.matches_src(rname) {
                    continue;
                }
                if let Some(rr) = ref_by_name.get(rname) {
                    let dst = if spec.dst.is_empty() {
                        map_ref_with_specs(configured_fetch_specs, rname).map(|(d, _)| d)
                    } else {
                        spec.map(rname)
                    };
                    planned.push(PlannedFetchRef {
                        src_name: rname.to_string(),
                        dst_ref: dst,
                        oid: rr.id,
                        force: spec.force,
                        for_merge: true,
                    });
                }
            }
            continue;
        }

        // Exact refspec (or 40-hex OID, or shorthand branch/tag name).
        let (matched_src, matched_oid) =
            if let Some(rr) = ref_by_name.get(spec.src.as_str()) {
                (rr.name.clone(), rr.id)
            } else if spec.src.len() == 40 && spec.src.bytes().all(|b| b.is_ascii_hexdigit()) {
                let oid = ObjectId::from_hex(&spec.src)?;
                (spec.src.clone(), oid)
            } else if !spec.src.starts_with("refs/") && spec.src != "HEAD" {
                let head_cand = format!("refs/heads/{}", spec.src);
                let tag_cand = format!("refs/tags/{}", spec.src);
                if let Some(rr) = ref_by_name.get(head_cand.as_str()) {
                    (rr.name.clone(), rr.id)
                } else if let Some(rr) = ref_by_name.get(tag_cand.as_str()) {
                    (rr.name.clone(), rr.id)
                } else {
                    return Err(Error::Rejected(format!(
                        "couldn't find remote ref {}",
                        spec.src
                    )));
                }
            } else {
                return Err(Error::Rejected(format!(
                    "couldn't find remote ref {}",
                    spec.src
                )));
            };

        if is_excluded_by_negative(explicit_specs, &matched_src) {
            continue;
        }

        let (dst_ref, effective_force) = if spec.dst.is_empty() {
            // Opportunistically update the configured remote-tracking ref if one matches.
            match map_ref_with_specs(configured_fetch_specs, &matched_src) {
                Some((tracking_dst, tracking_force)) => {
                    (Some(tracking_dst), spec.force || tracking_force)
                }
                None => (None, spec.force),
            }
        } else {
            let qualified_dst = qualify_fetch_dst(&spec.dst, &matched_src);
            (Some(qualified_dst), spec.force)
        };

        planned.push(PlannedFetchRef {
            src_name: matched_src,
            dst_ref,
            oid: matched_oid,
            force: effective_force,
            for_merge: true,
        });
    }

    Ok(())
}

fn qualify_fetch_dst(dst: &str, matched_src: &str) -> String {
    if dst.starts_with("refs/") || dst == "HEAD" {
        dst.to_string()
    } else if matched_src.starts_with("refs/tags/") {
        format!("refs/tags/{}", dst)
    } else {
        format!("refs/heads/{}", dst)
    }
}

fn compute_prune_targets(
    refs: &RefStore,
    active_specs: &[RefSpec],
    concrete_refs: &[&RemoteRef],
) -> Result<Vec<RefName>> {
    let remote_present: HashSet<&str> = concrete_refs.iter().map(|r| r.name.as_str()).collect();
    let local_refs = refs.list("refs/")?;
    let mut to_delete = Vec::new();

    for entry in local_refs {
        // Never prune symbolic refs (such as `refs/remotes/origin/HEAD`).
        if matches!(entry.value(), RefValue::Symbolic(_)) {
            continue;
        }
        let local_name = entry.name().as_str();
        // Find if any positive fetch refspec maps some remote src -> this local ref.
        for spec in active_specs {
            if spec.negative || spec.is_delete() || spec.dst.is_empty() {
                continue;
            }
            if let Some(src_name) = spec.map_reverse(local_name) {
                if is_excluded_by_negative(active_specs, &src_name) {
                    continue;
                }
                if !remote_present.contains(src_name.as_str()) {
                    to_delete.push(entry.name().clone());
                }
                break;
            }
        }
    }

    Ok(to_delete)
}

// ============================================================================
// push
// ============================================================================

/// One resolved push update planned before wire transmission.
#[derive(Clone, Debug)]
struct PlannedPushRef {
    /// Local source ref (when known, e.g. `Some("refs/heads/main")` for `-u` tracking).
    src_ref: Option<String>,
    /// Remote destination ref (fully qualified, e.g. `refs/heads/main`).
    dst_ref: String,
    /// Target object ID (`ObjectId::null()` for delete).
    new_oid: ObjectId,
    /// Force flag from refspec `+` prefix or `--mirror`.
    refspec_force: bool,
}

/// Pushes `refspecs` to `remote`.
///
/// Returns per-ref `(refname, status)` pairs (`"ok"` on success, or the server's rejection
/// reason on `ng`).
pub fn push(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    config: &Config,
    remote: &str,
    options: &PushOptions,
) -> Result<Vec<(String, String)>> {
    let (effective_url, configured_remote) = resolve_remote_push(config, remote)?;
    let parsed_url = parse_url(&effective_url)?;
    let protocol = effective_protocol(options.protocol, config);

    let effective_mirror =
        options.mirror || configured_remote.as_ref().is_some_and(|r| r.mirror);

    if effective_mirror && !options.refspecs.is_empty() {
        return Err(Error::Other(
            "--mirror cannot be combined with explicit refspecs".into(),
        ));
    }
    if effective_mirror && options.delete {
        return Err(Error::Other(
            "--mirror cannot be combined with --delete".into(),
        ));
    }
    if options.delete && options.refspecs.is_empty() {
        return Err(Error::Other("--delete requires at least one refspec".into()));
    }

    let mut transport = connect_for_service(&parsed_url, Service::ReceivePack, protocol)?;
    let remote_refs = transport.refs()?;
    let remote_ref_map: HashMap<String, ObjectId> = remote_refs
        .iter()
        .filter(|r| !r.id.is_null())
        .map(|r| (r.name.clone(), r.id))
        .collect();

    let planned = plan_push_updates(
        odb,
        refs,
        config,
        remote,
        configured_remote.as_ref(),
        &remote_ref_map,
        options,
        effective_mirror,
    )?;

    // Fetch refspecs for the remote (used for `--force-with-lease` lookup and post-push
    // remote-tracking ref updates).
    let tracking_specs = match &configured_remote {
        Some(rem) => rem.fetch_specs()?,
        None => Vec::new(),
    };

    // Validate each planned update (CAS lease check, FF check) and split into changed wire
    // updates vs already-up-to-date entries (which still honour `-u`).
    let mut wire_updates: Vec<(String, ObjectId, ObjectId)> = Vec::new();
    let mut active_planned: Vec<PlannedPushRef> = Vec::new();
    let mut up_to_date_for_upstream: Vec<PlannedPushRef> = Vec::new();

    for item in planned {
        let old_remote_oid = remote_ref_map
            .get(&item.dst_ref)
            .copied()
            .unwrap_or_else(ObjectId::null);

        // No-op when remote already has the exact target OID.
        if old_remote_oid == item.new_oid {
            if !item.new_oid.is_null() {
                up_to_date_for_upstream.push(item);
            }
            continue;
        }

        // `--force-with-lease` compares remote's current OID against our local tracking ref.
        if options.force_with_lease {
            let expected_oid =
                expected_lease_oid(refs, &tracking_specs, &item.dst_ref)?;
            if expected_oid != old_remote_oid {
                return Err(Error::Rejected(format!(
                    "stale info for '{}' (expected {}, remote has {})",
                    item.dst_ref,
                    expected_oid.to_hex(),
                    old_remote_oid.to_hex()
                )));
            }
        }

        // Client-side fast-forward check for non-delete updates to an existing remote ref.
        if !item.new_oid.is_null() && !old_remote_oid.is_null() {
            let effective_force =
                options.force || item.refspec_force || options.force_with_lease;
            if !effective_force {
                if item.dst_ref.starts_with("refs/tags/") {
                    return Err(Error::Rejected(format!(
                        "tag '{}' already exists on remote (use --force to overwrite)",
                        item.dst_ref
                    )));
                }
                let is_ff = odb.exists(&old_remote_oid)?
                    && check_fast_forward(odb, old_remote_oid, item.new_oid)?;
                if !is_ff {
                    return Err(Error::Rejected(format!(
                        "non-fast-forward update for '{}' (fetch first or use --force)",
                        item.dst_ref
                    )));
                }
            }
        }

        wire_updates.push((item.dst_ref.clone(), old_remote_oid, item.new_oid));
        active_planned.push(item);
    }

    // Dry run: do not transmit pack, do not mutate remote refs, tracking refs, or config.
    if options.dry_run {
        return Ok(wire_updates
            .into_iter()
            .map(|(dst, _, _)| (dst, "ok".to_string()))
            .collect());
    }

    // Apply `-u` for already-up-to-date branches even when nothing needs to be transmitted.
    if options.set_upstream {
        let remote_cfg_val = if configured_remote.is_some() {
            remote
        } else {
            &effective_url
        };
        for item in &up_to_date_for_upstream {
            apply_push_upstream(repo, item, remote_cfg_val)?;
        }
    }

    if wire_updates.is_empty() {
        return Ok(Vec::new());
    }

    // Build minimal packfile when at least one update is a create/update (not delete-only).
    let needs_pack = wire_updates.iter().any(|(_, _, new_oid)| !new_oid.is_null());
    let pack_bytes = if needs_pack {
        let mut wants: Vec<ObjectId> = Vec::new();
        for (_, _, new_oid) in &wire_updates {
            if !new_oid.is_null() && !wants.contains(new_oid) {
                wants.push(*new_oid);
            }
        }
        let mut haves: Vec<ObjectId> = Vec::new();
        for r in &remote_refs {
            if !r.id.is_null() && !haves.contains(&r.id) {
                haves.push(r.id);
            }
            if let Some(p) = r.peeled {
                if !p.is_null() && !haves.contains(&p) {
                    haves.push(p);
                }
            }
        }
        let oids = collect_objects_to_send(odb, &wants, &haves)?;
        build_pack_bytes(odb, &oids, true)?
    } else {
        Vec::new()
    };

    let statuses = transport.push_pack(&wire_updates, &pack_bytes)?;

    // Post-push local updates for every ref accepted (`"ok"`) by the server.
    let remote_cfg_val = if configured_remote.is_some() {
        remote
    } else {
        &effective_url
    };
    let planned_by_dst: HashMap<&str, &PlannedPushRef> = active_planned
        .iter()
        .map(|p| (p.dst_ref.as_str(), p))
        .collect();

    for (refname, status) in &statuses {
        if status != "ok" {
            continue;
        }
        let Some(plan) = planned_by_dst.get(refname.as_str()) else {
            continue;
        };

        // Update local remote-tracking ref (strictly under `refs/remotes/`) when pushing
        // to a named remote with fetch refspecs.
        if configured_remote.is_some() && !tracking_specs.is_empty() {
            if let Some((tracking_ref, _)) = map_ref_with_specs(&tracking_specs, refname) {
                if tracking_ref.starts_with("refs/remotes/") {
                    let tr_name = RefName::new(&tracking_ref)?;
                    if plan.new_oid.is_null() {
                        // Ignore missing tracking ref on delete.
                        if refs.resolve(&tracking_ref)?.is_some() {
                            refs.delete(&tr_name, None)?;
                        }
                    } else {
                        refs.update_no_deref(&tr_name, &plan.new_oid, None, Some("update by push"))?;
                    }
                }
            }
        }

        // Record `-u` / `--set-upstream` tracking configuration.
        if options.set_upstream {
            apply_push_upstream(repo, plan, remote_cfg_val)?;
        }
    }

    Ok(statuses)
}

#[allow(clippy::too_many_arguments)]
fn plan_push_updates(
    odb: &Odb,
    refs: &RefStore,
    config: &Config,
    remote: &str,
    configured_remote: Option<&Remote>,
    remote_ref_map: &HashMap<String, ObjectId>,
    options: &PushOptions,
    effective_mirror: bool,
) -> Result<Vec<PlannedPushRef>> {
    let mut planned: Vec<PlannedPushRef> = Vec::new();
    let mut seen_dst: HashSet<String> = HashSet::new();

    // 1. `--mirror`: push every local `refs/*` with force and delete remote `refs/*` absent locally.
    if effective_mirror {
        let local_refs = refs.list("refs/")?;
        let mut local_names: HashSet<String> = HashSet::new();
        for entry in local_refs {
            if matches!(entry.value(), RefValue::Symbolic(_)) {
                continue;
            }
            let Some(oid) = refs.resolve(entry.name().as_str())? else {
                continue;
            };
            let name = entry.name().as_str().to_string();
            local_names.insert(name.clone());
            seen_dst.insert(name.clone());
            planned.push(PlannedPushRef {
                src_ref: Some(name.clone()),
                dst_ref: name,
                new_oid: oid,
                refspec_force: true,
            });
        }
        let mut remote_keys: Vec<&String> = remote_ref_map.keys().collect();
        remote_keys.sort();
        for rname in remote_keys {
            if !rname.starts_with("refs/") {
                continue;
            }
            if !local_names.contains(rname) && seen_dst.insert(rname.clone()) {
                planned.push(PlannedPushRef {
                    src_ref: None,
                    dst_ref: rname.clone(),
                    new_oid: ObjectId::null(),
                    refspec_force: true,
                });
            }
        }
        return Ok(planned);
    }

    // 2. `--delete`: delete each named ref on the remote.
    if options.delete {
        for raw in &options.refspecs {
            let trimmed = raw.strip_prefix(':').unwrap_or(raw.as_str());
            if trimmed.is_empty() || trimmed.contains(':') {
                return Err(Error::BadRefSpec(raw.clone()));
            }
            let dst_ref = resolve_remote_delete_target(trimmed, remote_ref_map)?;
            if seen_dst.insert(dst_ref.clone()) {
                planned.push(PlannedPushRef {
                    src_ref: None,
                    dst_ref,
                    new_oid: ObjectId::null(),
                    refspec_force: true,
                });
            }
        }
        return Ok(planned);
    }

    // 3. Explicit refspecs.
    if !options.refspecs.is_empty() {
        let mut specs = Vec::with_capacity(options.refspecs.len());
        for s in &options.refspecs {
            specs.push(parse_refspec(s)?);
        }
        resolve_push_specs_into(odb, refs, &specs, remote_ref_map, &mut seen_dst, &mut planned)?;
    }

    // 4. `--tags`: push all local `refs/tags/*`.
    if options.tags {
        let local_tags = refs.list("refs/tags/")?;
        for entry in local_tags {
            let Some(oid) = refs.resolve(entry.name().as_str())? else {
                continue;
            };
            let name = entry.name().as_str().to_string();
            if seen_dst.insert(name.clone()) {
                planned.push(PlannedPushRef {
                    src_ref: Some(name.clone()),
                    dst_ref: name,
                    new_oid: oid,
                    refspec_force: false,
                });
            }
        }
    }

    // 5. Default (no explicit refspecs and not `--tags`): configured `remote.<name>.push`
    //    refspecs, or current branch according to `push.default`.
    if options.refspecs.is_empty() && !options.tags {
        if let Some(rem) = configured_remote {
            if !rem.push.is_empty() {
                let mut specs = Vec::with_capacity(rem.push.len());
                for s in &rem.push {
                    specs.push(parse_refspec(s)?);
                }
                resolve_push_specs_into(
                    odb,
                    refs,
                    &specs,
                    remote_ref_map,
                    &mut seen_dst,
                    &mut planned,
                )?;
                return Ok(planned);
            }
        }

        let push_default = config
            .get("push.default")
            .unwrap_or_else(|| "simple".to_string())
            .to_ascii_lowercase();

        match push_default.as_str() {
            "nothing" => {
                return Err(Error::Rejected(
                    "push.default is set to 'nothing'; specify refspecs explicitly".into(),
                ));
            }
            "matching" => {
                let local_heads = refs.list("refs/heads/")?;
                for entry in local_heads {
                    let name = entry.name().as_str();
                    if remote_ref_map.contains_key(name) {
                        if let Some(oid) = refs.resolve(name)? {
                            if seen_dst.insert(name.to_string()) {
                                planned.push(PlannedPushRef {
                                    src_ref: Some(name.to_string()),
                                    dst_ref: name.to_string(),
                                    new_oid: oid,
                                    refspec_force: false,
                                });
                            }
                        }
                    }
                }
            }
            _ => {
                // `simple`, `current`, `upstream` / `tracking`: push current branch.
                match refs.read_head()? {
                    Head::Attached { refname, id: oid } => {
                        let src_full = refname;
                        let dst_full = if push_default == "current" {
                            src_full.clone()
                        } else if let Some(short) = src_full.strip_prefix("refs/heads/") {
                            let br_remote = config.get(&format!("branch.{}.remote", short));
                            let br_merge = config.get(&format!("branch.{}.merge", short));
                            if br_remote.as_deref() == Some(remote) {
                                if let Some(merge_ref) = br_merge {
                                    if push_default == "simple" && merge_ref != src_full {
                                        return Err(Error::Rejected(format!(
                                            "upstream branch '{}' does not match local branch '{}' under push.default=simple",
                                            merge_ref, src_full
                                        )));
                                    }
                                    merge_ref
                                } else {
                                    src_full.clone()
                                }
                            } else if push_default == "upstream" || push_default == "tracking" {
                                return Err(Error::Rejected(format!(
                                    "current branch '{}' has no upstream configured for remote '{}'",
                                    short, remote
                                )));
                            } else {
                                src_full.clone()
                            }
                        } else {
                            src_full.clone()
                        };

                        if seen_dst.insert(dst_full.clone()) {
                            planned.push(PlannedPushRef {
                                src_ref: Some(src_full),
                                dst_ref: dst_full,
                                new_oid: oid,
                                refspec_force: false,
                            });
                        }
                    }
                    Head::Unborn { .. } => {
                        return Err(Error::Rejected(
                            "cannot push from an unborn branch".into(),
                        ));
                    }
                    Head::Detached { .. } => {
                        return Err(Error::Rejected(
                            "cannot push from detached HEAD without explicit refspec".into(),
                        ));
                    }
                }
            }
        }
    }

    Ok(planned)
}

fn resolve_push_specs_into(
    odb: &Odb,
    refs: &RefStore,
    specs: &[RefSpec],
    remote_ref_map: &HashMap<String, ObjectId>,
    seen_dst: &mut HashSet<String>,
    planned: &mut Vec<PlannedPushRef>,
) -> Result<()> {
    for spec in specs {
        if spec.negative {
            continue;
        }
        if spec.is_delete() {
            let dst_ref = resolve_remote_delete_target(&spec.dst, remote_ref_map)?;
            if seen_dst.insert(dst_ref.clone()) {
                planned.push(PlannedPushRef {
                    src_ref: None,
                    dst_ref,
                    new_oid: ObjectId::null(),
                    refspec_force: true,
                });
            }
            continue;
        }
        if spec.wildcard {
            let local_refs = refs.list("refs/")?;
            for entry in local_refs {
                if matches!(entry.value(), RefValue::Symbolic(_)) {
                    continue;
                }
                let src_name = entry.name().as_str();
                if is_excluded_by_negative(specs, src_name) {
                    continue;
                }
                let dst_opt = if spec.dst.is_empty() {
                    if spec.matches_src(src_name) {
                        Some(src_name.to_string())
                    } else {
                        None
                    }
                } else {
                    spec.map(src_name)
                };
                if let Some(dst) = dst_opt {
                    if let Some(oid) = refs.resolve(src_name)? {
                        if seen_dst.insert(dst.clone()) {
                            planned.push(PlannedPushRef {
                                src_ref: Some(src_name.to_string()),
                                dst_ref: dst,
                                new_oid: oid,
                                refspec_force: spec.force,
                            });
                        }
                    }
                }
            }
            continue;
        }

        // Exact push refspec (`src` or `src:dst`).
        let (src_ref_opt, src_oid) = resolve_local_push_src(odb, refs, &spec.src)?;
        if let Some(ref sr) = src_ref_opt {
            if is_excluded_by_negative(specs, sr) {
                continue;
            }
        }

        let dst_ref = if spec.dst.is_empty() {
            match &src_ref_opt {
                Some(full_ref) => full_ref.clone(),
                None => {
                    return Err(Error::BadRefSpec(format!(
                        "cannot infer destination ref for '{}'; specify '<src>:<dst>'",
                        spec.src
                    )));
                }
            }
        } else {
            qualify_push_dst(&spec.dst, src_ref_opt.as_deref(), remote_ref_map)?
        };

        if seen_dst.insert(dst_ref.clone()) {
            planned.push(PlannedPushRef {
                src_ref: src_ref_opt,
                dst_ref,
                new_oid: src_oid,
                refspec_force: spec.force,
            });
        }
    }
    Ok(())
}

fn resolve_local_push_src(
    odb: &Odb,
    refs: &RefStore,
    src: &str,
) -> Result<(Option<String>, ObjectId)> {
    if src == "HEAD" {
        return match refs.read_head()? {
            Head::Attached { refname, id: oid } => Ok((Some(refname), oid)),
            Head::Detached { id: oid } => Ok((None, oid)),
            Head::Unborn { .. } => Err(Error::Rejected(
                "src refspec HEAD does not match any (unborn branch)".into(),
            )),
        };
    }

    if src.starts_with("refs/") {
        if let Some(oid) = refs.resolve(src)? {
            return Ok((Some(src.to_string()), oid));
        }
        return Err(Error::Rejected(format!(
            "src refspec '{}' does not match any",
            src
        )));
    }

    // Try exact shorthand matches under `refs/heads/`, `refs/tags/`, `refs/remotes/`.
    let mut matches: Vec<(String, ObjectId)> = Vec::new();
    for prefix in ["refs/heads/", "refs/tags/", "refs/remotes/"] {
        let candidate = format!("{}{}", prefix, src);
        if let Some(oid) = refs.resolve(&candidate)? {
            matches.push((candidate, oid));
        }
    }
    if matches.len() == 1 {
        let (name, oid) = matches.remove(0);
        return Ok((Some(name), oid));
    }
    if matches.len() > 1 {
        return Err(Error::Rejected(format!(
            "src refspec '{}' matches more than one local ref",
            src
        )));
    }

    // Fall back to full 40-hex OID if present in local ODB.
    if src.len() == 40 && src.bytes().all(|b| b.is_ascii_hexdigit()) {
        let oid = ObjectId::from_hex(src)?;
        if odb.exists(&oid)? {
            return Ok((None, oid));
        }
    }

    Err(Error::Rejected(format!(
        "src refspec '{}' does not match any",
        src
    )))
}

fn qualify_push_dst(
    dst: &str,
    src_ref: Option<&str>,
    remote_ref_map: &HashMap<String, ObjectId>,
) -> Result<String> {
    if dst.starts_with("refs/") {
        return Ok(dst.to_string());
    }
    if dst == "HEAD" {
        return Err(Error::BadRefSpec(
            "cannot push directly to unqualified HEAD".into(),
        ));
    }

    // Check if an unambiguous matching ref already exists on the remote.
    let head_cand = format!("refs/heads/{}", dst);
    let tag_cand = format!("refs/tags/{}", dst);
    let has_head = remote_ref_map.contains_key(&head_cand);
    let has_tag = remote_ref_map.contains_key(&tag_cand);
    if has_head && !has_tag {
        return Ok(head_cand);
    }
    if has_tag && !has_head {
        return Ok(tag_cand);
    }

    // Otherwise infer namespace from local source ref (tags -> refs/tags/, else refs/heads/).
    if src_ref.is_some_and(|s| s.starts_with("refs/tags/")) {
        Ok(tag_cand)
    } else {
        Ok(head_cand)
    }
}

fn resolve_remote_delete_target(
    dst: &str,
    remote_ref_map: &HashMap<String, ObjectId>,
) -> Result<String> {
    if dst.starts_with("refs/") {
        if remote_ref_map.contains_key(dst) {
            return Ok(dst.to_string());
        }
        return Err(Error::Rejected(format!(
            "unable to delete '{}': remote ref does not exist",
            dst
        )));
    }
    let head_cand = format!("refs/heads/{}", dst);
    let tag_cand = format!("refs/tags/{}", dst);
    let has_head = remote_ref_map.contains_key(&head_cand);
    let has_tag = remote_ref_map.contains_key(&tag_cand);
    match (has_head, has_tag) {
        (true, false) => Ok(head_cand),
        (false, true) => Ok(tag_cand),
        (true, true) => Err(Error::Rejected(format!(
            "dst refspec '{}' matches more than one remote ref",
            dst
        ))),
        (false, false) => Err(Error::Rejected(format!(
            "unable to delete '{}': remote ref does not exist",
            dst
        ))),
    }
}

fn expected_lease_oid(
    refs: &RefStore,
    tracking_specs: &[RefSpec],
    dst_ref: &str,
) -> Result<ObjectId> {
    if let Some((tracking_ref, _)) = map_ref_with_specs(tracking_specs, dst_ref) {
        return Ok(refs.resolve(&tracking_ref)?.unwrap_or_else(ObjectId::null));
    }
    // If pushing a tag or a ref without a tracking mapping, check local matching ref if tag,
    // otherwise expect the remote ref not to exist (`ObjectId::null()`).
    if dst_ref.starts_with("refs/tags/") {
        return Ok(refs.resolve(dst_ref)?.unwrap_or_else(ObjectId::null));
    }
    Ok(ObjectId::null())
}

fn apply_push_upstream(repo: &RepoPaths, plan: &PlannedPushRef, remote_val: &str) -> Result<()> {
    if plan.new_oid.is_null() {
        return Ok(());
    }
    let Some(ref src_ref) = plan.src_ref else {
        return Ok(());
    };
    let Some(branch_short) = src_ref.strip_prefix("refs/heads/") else {
        return Ok(());
    };
    Config::set_in_file(
        &repo.config_path(),
        &format!("branch.{}.remote", branch_short),
        remote_val,
        true,
    )?;
    Config::set_in_file(
        &repo.config_path(),
        &format!("branch.{}.merge", branch_short),
        &plan.dst_ref,
        true,
    )?;
    Ok(())
}

// ============================================================================
// Shared Private Helpers
// ============================================================================

fn config_bool(config: &Config, key: &str, default: bool) -> bool {
    config
        .get_bool(key)
        .and_then(|r| r.ok())
        .unwrap_or(default)
}

fn config_unpack_limit(config: &Config) -> usize {
    for key in ["fetch.unpacklimit", "transfer.unpacklimit"] {
        if let Some(Ok(v)) = config.get_int(key) {
            if v >= 0 {
                return v as usize;
            }
        }
    }
    DEFAULT_UNPACK_LIMIT
}

fn effective_protocol(
    opt: Option<ProtocolVersion>,
    config: &Config,
) -> Option<ProtocolVersion> {
    opt.or_else(|| {
        config
            .get("protocol.version")
            .and_then(|v| ProtocolVersion::parse(&v))
    })
}

fn resolve_remote_fetch(config: &Config, remote: &str) -> Result<(String, Option<Remote>)> {
    if let Some(rem) = Remote::from_config(config, remote)? {
        let url = rem.effective_fetch_url(config).ok_or_else(|| {
            Error::BadUrl(format!("remote '{}' has no configured url", remote))
        })?;
        Ok((url, Some(rem)))
    } else {
        Ok((rewrite_url_with_config(remote, config, false), None))
    }
}

fn resolve_remote_push(config: &Config, remote: &str) -> Result<(String, Option<Remote>)> {
    if let Some(rem) = Remote::from_config(config, remote)? {
        let url = rem.effective_push_url(config).ok_or_else(|| {
            Error::BadUrl(format!("remote '{}' has no configured push url", remote))
        })?;
        Ok((url, Some(rem)))
    } else {
        Ok((rewrite_url_with_config(remote, config, true), None))
    }
}

fn compute_stored_clone_url(raw_url: &str, parsed: &Url) -> Result<String> {
    match parsed {
        Url::Local { path } => {
            let p = Path::new(path);
            let abs = if p.is_absolute() {
                p.to_path_buf()
            } else {
                std::env::current_dir()?.join(p)
            };
            let canonical = fs::canonicalize(&abs).unwrap_or(abs);
            Ok(canonical.to_string_lossy().into_owned())
        }
        _ => Ok(raw_url.to_string()),
    }
}

fn resolve_reference_objects_dir(ref_path: &Path) -> Result<PathBuf> {
    if !ref_path.exists() {
        return Err(Error::Other(format!(
            "reference repository '{}' does not exist",
            ref_path.display()
        )));
    }
    // Check `<p>` directly if bare git dir, `<p>/.git` (dir or gitfile), `<p>.git`, or `<p>` if
    // already an `objects/` directory.
    let git_dir_opt = if is_git_directory(ref_path) {
        Some(ref_path.to_path_buf())
    } else {
        let dot_git = ref_path.join(".git");
        if dot_git.is_dir() && is_git_directory(&dot_git) {
            Some(dot_git)
        } else if dot_git.is_file() {
            let resolved = parse_gitfile(&dot_git)?;
            if is_git_directory(&resolved) {
                Some(resolved)
            } else {
                None
            }
        } else {
            None
        }
    };

    let objects_dir = if let Some(gd) = git_dir_opt {
        gd.join("objects")
    } else if ref_path.file_name().is_some_and(|n| n == "objects") && ref_path.is_dir() {
        ref_path.to_path_buf()
    } else {
        return Err(Error::Other(format!(
            "reference path '{}' is not a valid Git repository",
            ref_path.display()
        )));
    };

    if !objects_dir.is_dir() {
        return Err(Error::Other(format!(
            "reference repository '{}' has no objects directory",
            ref_path.display()
        )));
    }

    Ok(fs::canonicalize(&objects_dir).unwrap_or(objects_dir))
}

fn init_repo_skeleton(
    git_dir: &Path,
    bare: bool,
    origin: &str,
    stored_url: &str,
    mirror: bool,
) -> Result<()> {
    fs::create_dir_all(git_dir.join("objects").join("info"))?;
    fs::create_dir_all(git_dir.join("objects").join("pack"))?;
    fs::create_dir_all(git_dir.join("refs").join("heads"))?;
    fs::create_dir_all(git_dir.join("refs").join("tags"))?;

    fs::write(git_dir.join("description"), DEFAULT_DESCRIPTION.as_bytes())?;
    fs::write(git_dir.join("HEAD"), b"ref: refs/heads/master\n")?;

    let config_path = git_dir.join("config");
    Config::set_in_file(&config_path, "core.repositoryformatversion", "0", true)?;
    Config::set_in_file(&config_path, "core.filemode", "true", true)?;
    Config::set_in_file(
        &config_path,
        "core.bare",
        if bare { "true" } else { "false" },
        true,
    )?;
    if !bare {
        Config::set_in_file(&config_path, "core.logallrefupdates", "true", true)?;
    }

    Config::set_in_file(&config_path, &format!("remote.{}.url", origin), stored_url, true)?;
    if mirror {
        Config::set_in_file(
            &config_path,
            &format!("remote.{}.fetch", origin),
            "+refs/*:refs/*",
            true,
        )?;
        Config::set_in_file(&config_path, &format!("remote.{}.mirror", origin), "true", true)?;
    } else if !bare {
        Config::set_in_file(
            &config_path,
            &format!("remote.{}.fetch", origin),
            &format!("+refs/heads/*:refs/remotes/{}/*", origin),
            true,
        )?;
    }

    Ok(())
}

fn resolve_remote_default_branch(concrete_refs: &[&RemoteRef]) -> Option<String> {
    let remote_head = concrete_refs.iter().find(|r| r.name == "HEAD")?;
    if let Some(ref sym) = remote_head.symref_target {
        if sym.starts_with("refs/heads/") && concrete_refs.iter().any(|r| r.name == *sym) {
            return Some(sym.clone());
        }
    }

    // Guess remote HEAD by matching `HEAD` OID against `refs/heads/*`, preferring
    // `refs/heads/master` or `refs/heads/main`, else lexicographically first match.
    let mut matching: Vec<&str> = concrete_refs
        .iter()
        .filter(|r| r.name.starts_with("refs/heads/") && r.id == remote_head.id)
        .map(|r| r.name.as_str())
        .collect();
    if matching.is_empty() {
        return None;
    }
    if matching.contains(&"refs/heads/main") {
        return Some("refs/heads/main".to_string());
    }
    if matching.contains(&"refs/heads/master") {
        return Some("refs/heads/master".to_string());
    }
    matching.sort();
    Some(matching[0].to_string())
}

fn peel_to_commit_or_target(odb: &Odb, mut oid: ObjectId) -> Result<ObjectId> {
    for _ in 0..MAX_TAG_PEEL_DEPTH {
        let Some(obj) = odb.read(&oid)? else {
            return Ok(oid);
        };
        if obj.kind() != ObjectKind::Tag {
            return Ok(oid);
        }
        let tag = Tag::parse(obj.data())?;
        oid = *tag.object();
    }
    Err(Error::Protocol("tag peeling depth exceeded".into()))
}

fn check_fast_forward(odb: &Odb, old: ObjectId, new: ObjectId) -> Result<bool> {
    let Some((old_kind, _)) = odb.read_header(&old)? else {
        return Ok(false);
    };
    let Some((new_kind, _)) = odb.read_header(&new)? else {
        return Ok(false);
    };
    if old_kind != ObjectKind::Commit || new_kind != ObjectKind::Commit {
        return Ok(false);
    }
    is_ancestor(odb, old, new)
}

fn collect_local_haves(odb: &Odb, refs: &RefStore) -> Result<Vec<ObjectId>> {
    let mut seen: HashSet<ObjectId> = HashSet::new();
    let mut haves: Vec<ObjectId> = Vec::new();

    if let Some(head_oid) = refs.resolve("HEAD")? {
        if odb.exists(&head_oid)? && seen.insert(head_oid) {
            haves.push(head_oid);
        }
    }

    for entry in refs.list("refs/")? {
        if let Some(oid) = refs.resolve(entry.name().as_str())? {
            if odb.exists(&oid)? && seen.insert(oid) {
                haves.push(oid);
            }
            if let Some(peeled) = entry.peeled() {
                if odb.exists(peeled)? && seen.insert(*peeled) {
                    haves.push(*peeled);
                }
            }
        }
    }

    Ok(haves)
}

fn current_branch_merge_ref(
    refs: &RefStore,
    config: &Config,
    remote_arg: &str,
    effective_url: &str,
) -> Option<String> {
    let head = refs.read_head().ok()?;
    let refname = head.refname()?;
    let branch_short = refname.strip_prefix("refs/heads/")?;
    let cfg_remote = config.get(&format!("branch.{}.remote", branch_short))?;
    if cfg_remote != remote_arg && cfg_remote != effective_url {
        return None;
    }
    config.get(&format!("branch.{}.merge", branch_short))
}

fn write_fetch_head(
    repo: &RepoPaths,
    entries: &[FetchHeadEntry],
    remote_display: &str,
) -> Result<()> {
    let fh_path = repo.git_dir().join("FETCH_HEAD");
    let mut lock = LockFile::acquire(&fh_path)?;
    for e in entries {
        let merge_col = if e.not_for_merge { "not-for-merge" } else { "" };
        let desc = if e.src_name == "HEAD" {
            remote_display.to_string()
        } else if let Some(b) = e.src_name.strip_prefix("refs/heads/") {
            format!("branch '{}' of {}", b, remote_display)
        } else if let Some(t) = e.src_name.strip_prefix("refs/tags/") {
            format!("tag '{}' of {}", t, remote_display)
        } else if let Some(r) = e.src_name.strip_prefix("refs/remotes/") {
            format!("remote-tracking branch '{}' of {}", r, remote_display)
        } else {
            format!("'{}' of {}", e.src_name, remote_display)
        };
        let line = format!("{}\t{}\t{}\n", e.oid.to_hex(), merge_col, desc);
        lock.write_all(line.as_bytes())?;
    }
    lock.commit()?;
    Ok(())
}

/// RAII cleanup guard for `clone`: removes created destination directory if `clone` fails.
struct CloneCleanupGuard {
    dest: PathBuf,
    remove_dest_dir: bool,
    armed: bool,
}

impl CloneCleanupGuard {
    fn new(dest: PathBuf, remove_dest_dir: bool) -> Self {
        CloneCleanupGuard {
            dest,
            remove_dest_dir,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CloneCleanupGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if self.remove_dest_dir {
            let _ = fs::remove_dir_all(&self.dest);
        } else if let Ok(entries) = fs::read_dir(&self.dest) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    let _ = fs::remove_dir_all(&p);
                } else {
                    let _ = fs::remove_file(&p);
                }
            }
        }
    }
}

/// RAII temporary objects directory backed by the real ODB via `objects/info/alternates`
/// so `fetch --dry-run` never mutates the real repository.
struct DryRunOdbGuard {
    root: PathBuf,
    objects: PathBuf,
}

impl DryRunOdbGuard {
    fn create(real_objects_dir: &Path) -> Result<Self> {
        let seq = OPS_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rgit-dryrun-fetch-{}-{}",
            std::process::id(),
            seq
        ));
        let objects = root.join("objects");
        let info = objects.join("info");
        fs::create_dir_all(objects.join("pack"))?;
        fs::create_dir_all(&info)?;
        let real_abs = fs::canonicalize(real_objects_dir)
            .unwrap_or_else(|_| real_objects_dir.to_path_buf());
        fs::write(
            info.join("alternates"),
            format!("{}\n", real_abs.display()).as_bytes(),
        )?;
        Ok(DryRunOdbGuard { root, objects })
    }

    fn objects_dir(&self) -> &Path {
        &self.objects
    }
}

impl Drop for DryRunOdbGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pktline::PktLineWriter;
    use crate::server::{receive_pack, upload_pack, ReceivePackOptions, UploadPackOptions};
    use rgit_object::{Commit, FileMode, Signature, Timestamp, Tree, TreeEntry};
    use rgit_odb_pack::{fsck, FsckOptions};
    use std::io::{BufRead, BufReader, Cursor, Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
    use std::sync::Arc;
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(label: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "rgit-ops-test-{}-{}-{}",
                label,
                std::process::id(),
                seq
            ));
            fs::create_dir_all(&p).expect("create test dir");
            TestDir(p)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_bare_repo(dir: &Path, default_branch: &str) -> (RepoPaths, Odb, RefStore) {
        fs::create_dir_all(dir.join("objects/info")).unwrap();
        fs::create_dir_all(dir.join("objects/pack")).unwrap();
        fs::create_dir_all(dir.join("refs/heads")).unwrap();
        fs::create_dir_all(dir.join("refs/tags")).unwrap();
        fs::write(
            dir.join("HEAD"),
            format!("ref: refs/heads/{}\n", default_branch),
        )
        .unwrap();
        fs::write(
            dir.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = true\n",
        )
        .unwrap();
        let repo = RepoPaths::from_git_dir(dir, None).unwrap();
        let odb = Odb::open_repo(&repo).unwrap();
        let refs = RefStore::open(&repo).unwrap();
        (repo, odb, refs)
    }

    fn sig(secs: i64) -> Signature {
        Signature::new("Tester", "tester@example.com", Timestamp::new(secs, 0))
    }

    fn make_commit(
        odb: &Odb,
        parents: Vec<ObjectId>,
        files: &[(&str, &[u8])],
        msg: &str,
        secs: i64,
    ) -> ObjectId {
        let mut tree = Tree::new();
        for &(name, content) in files {
            let blob_id = odb.write(ObjectKind::Blob, content).unwrap();
            tree.insert(TreeEntry::new(
                FileMode::Regular,
                name.as_bytes().to_vec(),
                blob_id,
            ));
        }
        let tree_id = odb.write(ObjectKind::Tree, &tree.serialize()).unwrap();
        let commit = Commit::new(
            tree_id,
            parents,
            sig(secs),
            sig(secs),
            Vec::new(),
            format!("{}\n", msg),
        );
        odb.write(ObjectKind::Commit, &commit.serialize()).unwrap()
    }

    fn make_annotated_tag(
        odb: &Odb,
        target: ObjectId,
        tag_name: &str,
        msg: &str,
        secs: i64,
    ) -> ObjectId {
        let tag = Tag::new(
            target,
            ObjectKind::Commit,
            tag_name.to_string(),
            Some(sig(secs)),
            format!("{}\n", msg),
        );
        odb.write(ObjectKind::Tag, &tag.serialize()).unwrap()
    }

    fn assert_fsck_clean(git_dir: &Path) {
        let repo = RepoPaths::from_git_dir(git_dir, None).unwrap();
        let odb = Odb::open_repo(&repo).unwrap();
        let refs = RefStore::open(&repo).unwrap();
        let report = fsck(&repo, &odb, &refs, &FsckOptions::default()).unwrap();
        assert!(
            report.is_clean(),
            "fsck failed for {:?}: problems={:?} (checked={})",
            git_dir,
            report.problems,
            report.checked
        );
    }

    fn open_cloned_non_bare(dest: &Path) -> (RepoPaths, Odb, RefStore, Config) {
        let git_dir = dest.join(".git");
        let repo = RepoPaths::from_git_dir(&git_dir, Some(dest.to_path_buf())).unwrap();
        let odb = Odb::open_repo(&repo).unwrap();
        let refs = RefStore::open(&repo).unwrap();
        let config = Config::load(repo.common_dir()).unwrap();
        (repo, odb, refs, config)
    }

    fn open_bare(dest: &Path) -> (RepoPaths, Odb, RefStore, Config) {
        let repo = RepoPaths::from_git_dir(dest, None).unwrap();
        let odb = Odb::open_repo(&repo).unwrap();
        let refs = RefStore::open(&repo).unwrap();
        let config = Config::load(repo.common_dir()).unwrap();
        (repo, odb, refs, config)
    }

    /// Minimal zero-dep loopback Smart HTTP v1/v2 server backed directly by
    /// `crate::server::upload_pack` and `crate::server::receive_pack`.
    struct LoopbackSmartHttp {
        url: String,
        stop: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl LoopbackSmartHttp {
        fn start(repo_dir: PathBuf, allow_v2: bool) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            let addr = listener.local_addr().unwrap();
            listener.set_nonblocking(true).unwrap();

            let stop = Arc::new(AtomicBool::new(false));
            let stop_bg = Arc::clone(&stop);

            let handle = thread::spawn(move || {
                while !stop_bg.load(AtomicOrdering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = handle_http_conn(&mut stream, &repo_dir, allow_v2);
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });

            LoopbackSmartHttp {
                url: format!("http://127.0.0.1:{}/repo.git", addr.port()),
                stop,
                handle: Some(handle),
            }
        }

        fn url(&self) -> &str {
            &self.url
        }
    }

    impl Drop for LoopbackSmartHttp {
        fn drop(&mut self) {
            self.stop.store(true, AtomicOrdering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    fn handle_http_conn(
        stream: &mut std::net::TcpStream,
        repo_dir: &Path,
        allow_v2: bool,
    ) -> std::io::Result<()> {
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut req_line = String::new();
        if reader.read_line(&mut req_line)? == 0 {
            return Ok(());
        }
        let mut parts = req_line.trim_end().split_whitespace();
        let method = parts.next().unwrap_or("");
        let target = parts.next().unwrap_or("");

        let mut content_length: usize = 0;
        let mut git_protocol_v2 = false;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line)? == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                let vv = v.trim();
                if kl == "content-length" {
                    content_length = vv.parse().unwrap_or(0);
                } else if kl == "git-protocol" && vv.contains("version=2") {
                    git_protocol_v2 = true;
                }
            }
        }

        let mut body = vec![0u8; content_length];
        if content_length > 0 {
            reader.read_exact(&mut body)?;
        }

        let repo = RepoPaths::from_git_dir(repo_dir, None).unwrap();
        let odb = Odb::open_repo(&repo).unwrap();
        let refs = RefStore::open(&repo).unwrap();
        let use_v2 = allow_v2 && git_protocol_v2;

        let (content_type, resp_body) = match (method, target) {
            ("GET", t) if t.contains("/info/refs?service=git-upload-pack") => {
                let mut out = Vec::new();
                {
                    let mut pw = PktLineWriter::new(&mut out);
                    pw.write_text("# service=git-upload-pack").unwrap();
                    pw.write_flush().unwrap();
                }
                let opts = UploadPackOptions {
                    protocol_v2: use_v2,
                    sideband: true,
                    stateless_rpc: true,
                    advertise_refs: true,
                    ..UploadPackOptions::default()
                };
                upload_pack(
                    &repo,
                    &odb,
                    &refs,
                    &mut BufReader::new(Cursor::new(Vec::<u8>::new())),
                    &mut out,
                    &opts,
                )
                .unwrap();
                ("application/x-git-upload-pack-advertisement", out)
            }
            ("POST", t) if t.ends_with("/git-upload-pack") => {
                let mut out = Vec::new();
                let opts = UploadPackOptions {
                    protocol_v2: use_v2,
                    sideband: true,
                    stateless_rpc: true,
                    advertise_refs: false,
                    ..UploadPackOptions::default()
                };
                upload_pack(
                    &repo,
                    &odb,
                    &refs,
                    &mut BufReader::new(Cursor::new(body)),
                    &mut out,
                    &opts,
                )
                .unwrap();
                ("application/x-git-upload-pack-result", out)
            }
            ("GET", t) if t.contains("/info/refs?service=git-receive-pack") => {
                let mut out = Vec::new();
                {
                    let mut pw = PktLineWriter::new(&mut out);
                    pw.write_text("# service=git-receive-pack").unwrap();
                    pw.write_flush().unwrap();
                }
                let opts = ReceivePackOptions {
                    allow_delete: true,
                    allow_non_fast_forward: true,
                    allow_update_current: true,
                    stateless_rpc: true,
                    advertise_refs: true,
                    ..ReceivePackOptions::default()
                };
                receive_pack(
                    &repo,
                    &odb,
                    &refs,
                    &mut BufReader::new(Cursor::new(Vec::<u8>::new())),
                    &mut out,
                    &opts,
                )
                .unwrap();
                ("application/x-git-receive-pack-advertisement", out)
            }
            ("POST", t) if t.ends_with("/git-receive-pack") => {
                let mut out = Vec::new();
                let opts = ReceivePackOptions {
                    allow_delete: true,
                    allow_non_fast_forward: true,
                    allow_update_current: true,
                    stateless_rpc: true,
                    advertise_refs: false,
                    ..ReceivePackOptions::default()
                };
                receive_pack(
                    &repo,
                    &odb,
                    &refs,
                    &mut BufReader::new(Cursor::new(body)),
                    &mut out,
                    &opts,
                )
                .unwrap();
                ("application/x-git-receive-pack-result", out)
            }
            _ => {
                let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                stream.write_all(resp.as_bytes())?;
                return Ok(());
            }
        };

        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            content_type,
            resp_body.len()
        );
        stream.write_all(header.as_bytes())?;
        stream.write_all(&resp_body)?;
        stream.flush()?;
        Ok(())
    }

    #[test]
    fn ls_remote_local_file_tags_and_patterns() {
        let td = TestDir::new("ls-remote");
        let upstream = td.path().join("upstream.git");
        let (_repo, odb, refs) = make_bare_repo(&upstream, "main");

        let c1 = make_commit(&odb, vec![], &[("a.txt", b"one\n")], "c1", 1700000001);
        let c2 = make_commit(&odb, vec![c1], &[("a.txt", b"two\n")], "c2", 1700000002);
        let tag_v1 = make_annotated_tag(&odb, c1, "v1.0", "release 1.0", 1700000003);

        refs.update_no_deref(&RefName::new("refs/heads/main").unwrap(), &c2, None, None)
            .unwrap();
        refs.update_no_deref(&RefName::new("refs/heads/dev").unwrap(), &c1, None, None)
            .unwrap();
        refs.update_no_deref(&RefName::new("refs/tags/v1.0").unwrap(), &tag_v1, None, None)
            .unwrap();
        refs.update_no_deref(&RefName::new("refs/tags/light").unwrap(), &c2, None, None)
            .unwrap();

        // Full ls-remote (v2 default and v1 explicit) via local path and file:// URL.
        for (url_str, proto) in [
            (upstream.to_string_lossy().into_owned(), Some(ProtocolVersion::V2)),
            (format!("file://{}", upstream.display()), Some(ProtocolVersion::V1)),
        ] {
            let opts = FetchOptions {
                protocol: proto,
                ..FetchOptions::default()
            };
            let listed = ls_remote(&url_str, &opts).unwrap();
            let head = listed.iter().find(|r| r.name == "HEAD").unwrap();
            assert_eq!(head.id, c2);
            assert_eq!(head.symref_target.as_deref(), Some("refs/heads/main"));
            let main = listed.iter().find(|r| r.name == "refs/heads/main").unwrap();
            assert_eq!(main.id, c2);
            let t1 = listed.iter().find(|r| r.name == "refs/tags/v1.0").unwrap();
            assert_eq!(t1.id, tag_v1);
            assert_eq!(t1.peeled, Some(c1));
        }

        // `--tags` filter.
        let tags_only = ls_remote(
            upstream.to_str().unwrap(),
            &FetchOptions {
                tags: true,
                ..FetchOptions::default()
            },
        )
        .unwrap();
        assert_eq!(tags_only.len(), 2);
        assert!(tags_only.iter().all(|r| r.name.starts_with("refs/tags/")));

        // Pattern filtering (tail match & glob).
        let filtered = ls_remote(
            upstream.to_str().unwrap(),
            &FetchOptions {
                refspecs: vec!["dev".into(), "v*".into()],
                ..FetchOptions::default()
            },
        )
        .unwrap();
        let names: Vec<&str> = filtered.iter().map(|r| r.name.as_str()).collect();
        assert_eq!(names, vec!["refs/heads/dev", "refs/tags/v1.0"]);
    }

    #[test]
    fn clone_with_filter_omits_blobs_when_server_allows_filter() {
        let td = TestDir::new("clone-filter");
        let upstream = td.path().join("upstream.git");
        let (_repo, odb, refs) = make_bare_repo(&upstream, "main");
        Config::set_in_file(
            &upstream.join("config"),
            "uploadpack.allowFilter",
            "true",
            true,
        )
        .unwrap();

        let small = odb.write(ObjectKind::Blob, b"small\n").unwrap();
        let large = odb.write(ObjectKind::Blob, &vec![b'x'; 4096]).unwrap();
        let mut tree = Tree::new();
        tree.insert(TreeEntry::new(FileMode::Regular, b"small.txt", small));
        tree.insert(TreeEntry::new(FileMode::Regular, b"large.bin", large));
        let tree_id = odb.write(ObjectKind::Tree, &tree.serialize()).unwrap();
        let signature = sig(1700000300);
        let filtered_commit = Commit::new(
            tree_id,
            vec![],
            signature.clone(),
            signature,
            Vec::new(),
            "filtered\n".to_string(),
        );
        let commit_id = odb
            .write(ObjectKind::Commit, &filtered_commit.serialize())
            .unwrap();
        refs.update_no_deref(&RefName::new("refs/heads/main").unwrap(), &commit_id, None, None)
            .unwrap();

        let dest = td.path().join("limited");
        clone(
            upstream.to_str().unwrap(),
            &dest,
            &CloneOptions {
                filter: Some("blob:limit=1k".into()),
                ..CloneOptions::default()
            },
        )
        .unwrap();
        let (_r, cloned_odb, cloned_refs, _) = open_cloned_non_bare(&dest);
        assert_eq!(cloned_refs.resolve("refs/heads/main").unwrap(), Some(commit_id));
        assert!(cloned_odb.exists(&commit_id).unwrap());
        assert!(cloned_odb.exists(&tree_id).unwrap());
        assert!(cloned_odb.exists(&small).unwrap());
        assert!(!cloned_odb.exists(&large).unwrap());

        let none_dest = td.path().join("none");
        clone(
            upstream.to_str().unwrap(),
            &none_dest,
            &CloneOptions {
                filter: Some("blob:none".into()),
                ..CloneOptions::default()
            },
        )
        .unwrap();
        let (_r, none_odb, none_refs, _) = open_cloned_non_bare(&none_dest);
        assert_eq!(none_refs.resolve("refs/heads/main").unwrap(), Some(commit_id));
        assert!(none_odb.exists(&commit_id).unwrap());
        assert!(none_odb.exists(&tree_id).unwrap());
        assert!(!none_odb.exists(&small).unwrap());
        assert!(!none_odb.exists(&large).unwrap());
    }

    #[test]
    fn clone_bare_non_bare_mirror_branch_detached_reference_empty_and_depth_refusal() {
        let td = TestDir::new("clone-modes");
        let upstream = td.path().join("upstream.git");
        let (_repo, odb, refs) = make_bare_repo(&upstream, "main");

        let c1 = make_commit(&odb, vec![], &[("f.txt", b"v1\n")], "initial", 1700000100);
        let c2 = make_commit(&odb, vec![c1], &[("f.txt", b"v2\n")], "second", 1700000101);
        let c_feat = make_commit(&odb, vec![c1], &[("feat.txt", b"feat\n")], "feat", 1700000102);
        let tag_v1 = make_annotated_tag(&odb, c1, "v1.0", "tag v1", 1700000103);

        refs.update_no_deref(&RefName::new("refs/heads/main").unwrap(), &c2, None, None)
            .unwrap();
        refs.update_no_deref(
            &RefName::new("refs/heads/feature").unwrap(),
            &c_feat,
            None,
            None,
        )
        .unwrap();
        refs.update_no_deref(&RefName::new("refs/tags/v1.0").unwrap(), &tag_v1, None, None)
            .unwrap();
        refs.update_no_deref(
            &RefName::new("refs/notes/commits").unwrap(),
            &c1,
            None,
            None,
        )
        .unwrap();

        let up_str = upstream.to_str().unwrap();

        // 1. Explicit refusal of `--depth` (creates no files).
        let shallow_dest = td.path().join("shallow-refused");
        let err = clone(
            up_str,
            &shallow_dest,
            &CloneOptions {
                depth: Some(1),
                ..CloneOptions::default()
            },
        )
        .unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)));
        assert!(!shallow_dest.exists());

        // 2. Non-bare clone with custom `--origin`.
        let normal_dest = td.path().join("normal");
        clone(
            up_str,
            &normal_dest,
            &CloneOptions {
                origin: Some("up".into()),
                ..CloneOptions::default()
            },
        )
        .unwrap();
        let (_r, _o, nrefs, ncfg) = open_cloned_non_bare(&normal_dest);
        assert_eq!(ncfg.get_bool("core.bare").unwrap().unwrap(), false);
        assert_eq!(
            ncfg.get("remote.up.fetch").as_deref(),
            Some("+refs/heads/*:refs/remotes/up/*")
        );
        assert_eq!(ncfg.get("branch.main.remote").as_deref(), Some("up"));
        assert_eq!(
            ncfg.get("branch.main.merge").as_deref(),
            Some("refs/heads/main")
        );
        assert_eq!(
            nrefs.read_head().unwrap(),
            Head::Attached {
                refname: "refs/heads/main".into(),
                id: c2
            }
        );
        assert_eq!(nrefs.resolve("refs/remotes/up/main").unwrap(), Some(c2));
        assert_eq!(
            nrefs.resolve("refs/remotes/up/feature").unwrap(),
            Some(c_feat)
        );
        assert_eq!(
            nrefs.read("refs/remotes/up/HEAD").unwrap(),
            Some(RefValue::Symbolic("refs/remotes/up/main".into()))
        );
        assert_eq!(nrefs.resolve("refs/tags/v1.0").unwrap(), Some(tag_v1));
        assert_fsck_clean(&normal_dest.join(".git"));

        // 3. Bare clone.
        let bare_dest = td.path().join("bare.git");
        clone(
            up_str,
            &bare_dest,
            &CloneOptions {
                bare: true,
                ..CloneOptions::default()
            },
        )
        .unwrap();
        let (_r, _o, brefs, bcfg) = open_bare(&bare_dest);
        assert_eq!(bcfg.get_bool("core.bare").unwrap().unwrap(), true);
        assert_eq!(bcfg.get("remote.origin.fetch"), None);
        assert_eq!(brefs.resolve("refs/heads/main").unwrap(), Some(c2));
        assert_eq!(brefs.resolve("refs/heads/feature").unwrap(), Some(c_feat));
        assert_eq!(brefs.resolve("refs/tags/v1.0").unwrap(), Some(tag_v1));
        assert_eq!(brefs.resolve("refs/notes/commits").unwrap(), None);
        assert_fsck_clean(&bare_dest);

        // 4. Mirror clone.
        let mirror_dest = td.path().join("mirror.git");
        clone(
            up_str,
            &mirror_dest,
            &CloneOptions {
                mirror: true,
                ..CloneOptions::default()
            },
        )
        .unwrap();
        let (_r, _o, mrefs, mcfg) = open_bare(&mirror_dest);
        assert_eq!(mcfg.get_bool("core.bare").unwrap().unwrap(), true);
        assert_eq!(mcfg.get_bool("remote.origin.mirror").unwrap().unwrap(), true);
        assert_eq!(
            mcfg.get("remote.origin.fetch").as_deref(),
            Some("+refs/*:refs/*")
        );
        assert_eq!(mrefs.resolve("refs/notes/commits").unwrap(), Some(c1));
        assert_fsck_clean(&mirror_dest);

        // 5. Clone `-b feature` and `-b v1.0` (tag -> detached HEAD) and nonexistent `-b`.
        let br_dest = td.path().join("branch-feat");
        clone(
            up_str,
            &br_dest,
            &CloneOptions {
                branch: Some("feature".into()),
                ..CloneOptions::default()
            },
        )
        .unwrap();
        let (_r, _o, br_refs, br_cfg) = open_cloned_non_bare(&br_dest);
        assert_eq!(
            br_refs.read_head().unwrap(),
            Head::Attached {
                refname: "refs/heads/feature".into(),
                id: c_feat
            }
        );
        assert_eq!(
            br_cfg.get("branch.feature.merge").as_deref(),
            Some("refs/heads/feature")
        );
        assert_fsck_clean(&br_dest.join(".git"));

        let tag_dest = td.path().join("branch-tag");
        clone(
            up_str,
            &tag_dest,
            &CloneOptions {
                branch: Some("v1.0".into()),
                ..CloneOptions::default()
            },
        )
        .unwrap();
        let (_r, _o, tag_refs, _) = open_cloned_non_bare(&tag_dest);
        assert_eq!(tag_refs.read_head().unwrap(), Head::Detached { id: c1 });

        let missing_br_dest = td.path().join("missing-branch");
        assert!(matches!(
            clone(
                up_str,
                &missing_br_dest,
                &CloneOptions {
                    branch: Some("does-not-exist".into()),
                    ..CloneOptions::default()
                }
            ),
            Err(Error::Rejected(_))
        ));
        assert!(!missing_br_dest.exists());

        // 6. Clone `--detached <c1>` (non-tip ancestor commit!).
        let det_dest = td.path().join("detached");
        clone(
            up_str,
            &det_dest,
            &CloneOptions {
                detached: Some(c1),
                ..CloneOptions::default()
            },
        )
        .unwrap();
        let (_r, _o, det_refs, _) = open_cloned_non_bare(&det_dest);
        assert_eq!(det_refs.read_head().unwrap(), Head::Detached { id: c1 });
        assert_fsck_clean(&det_dest.join(".git"));

        // 7. Clone `--reference <bare_dest>` writes alternates and avoids object duplication.
        let ref_dest = td.path().join("with-reference");
        clone(
            up_str,
            &ref_dest,
            &CloneOptions {
                reference: Some(bare_dest.to_string_lossy().into_owned()),
                ..CloneOptions::default()
            },
        )
        .unwrap();
        let alt_file = ref_dest.join(".git/objects/info/alternates");
        assert!(alt_file.is_file());
        let alt_text = fs::read_to_string(&alt_file).unwrap();
        assert!(alt_text.trim().ends_with("bare.git/objects"));
        let (_r, ref_odb, ref_refs, _) = open_cloned_non_bare(&ref_dest);
        assert!(ref_odb.exists(&c2).unwrap());
        assert_eq!(ref_refs.resolve("refs/heads/main").unwrap(), Some(c2));
        // No objects had to be copied locally because all objects exist in the reference repo.
        let mut local_loose = 0usize;
        ref_odb
            .loose()
            .for_each_id(&mut |_| {
                local_loose += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(local_loose, 0);
        assert_eq!(ref_odb.packs().len(), 0);
        assert_fsck_clean(&ref_dest.join(".git"));

        // 8. Clone empty remote.
        let empty_remote = td.path().join("empty.git");
        let _ = make_bare_repo(&empty_remote, "main");
        let empty_clone = td.path().join("empty-clone");
        clone(
            empty_remote.to_str().unwrap(),
            &empty_clone,
            &CloneOptions::default(),
        )
        .unwrap();
        let (_r, _o, erefs, ecfg) = open_cloned_non_bare(&empty_clone);
        assert_eq!(
            erefs.read_head().unwrap(),
            Head::Unborn {
                refname: "refs/heads/main".into()
            }
        );
        assert_eq!(
            ecfg.get("branch.main.merge").as_deref(),
            Some("refs/heads/main")
        );
        assert_fsck_clean(&empty_clone.join(".git"));

        let empty_bad_br = td.path().join("empty-bad-br");
        assert!(matches!(
            clone(
                empty_remote.to_str().unwrap(),
                &empty_bad_br,
                &CloneOptions {
                    branch: Some("nope".into()),
                    ..CloneOptions::default()
                }
            ),
            Err(Error::Rejected(_))
        ));
        assert!(!empty_bad_br.exists());
    }

    #[test]
    fn fetch_ff_non_ff_force_plus_tags_auto_tags_prune_dry_run_fetch_head_and_instead_of() {
        let td = TestDir::new("fetch-ops");
        let upstream = td.path().join("upstream.git");
        let (_up_repo, up_odb, up_refs) = make_bare_repo(&upstream, "main");

        let c1 = make_commit(&up_odb, vec![], &[("a.txt", b"1\n")], "c1", 1700000200);
        let c_other = make_commit(&up_odb, vec![], &[("z.txt", b"z\n")], "other", 1700000201);
        up_refs
            .update_no_deref(&RefName::new("refs/heads/main").unwrap(), &c1, None, None)
            .unwrap();
        up_refs
            .update_no_deref(&RefName::new("refs/heads/stale").unwrap(), &c1, None, None)
            .unwrap();
        up_refs
            .update_no_deref(&RefName::new("refs/heads/other").unwrap(), &c_other, None, None)
            .unwrap();

        let client = td.path().join("client");
        clone(upstream.to_str().unwrap(), &client, &CloneOptions::default()).unwrap();

        // Advance `main` (FF), add annotated & lightweight tags on `main` AND an unreached tag on `other`,
        // and delete `stale` on upstream.
        let c2 = make_commit(&up_odb, vec![c1], &[("a.txt", b"2\n")], "c2", 1700000202);
        let tag_main_annot = make_annotated_tag(&up_odb, c2, "v2.0", "release 2", 1700000203);
        let tag_other = make_annotated_tag(&up_odb, c_other, "v-other", "other tag", 1700000204);
        up_refs
            .update_no_deref(&RefName::new("refs/heads/main").unwrap(), &c2, None, None)
            .unwrap();
        up_refs
            .delete(&RefName::new("refs/heads/stale").unwrap(), None)
            .unwrap();
        up_refs
            .update_no_deref(
                &RefName::new("refs/tags/v2.0").unwrap(),
                &tag_main_annot,
                None,
                None,
            )
            .unwrap();
        up_refs
            .update_no_deref(&RefName::new("refs/tags/light-c2").unwrap(), &c2, None, None)
            .unwrap();
        up_refs
            .update_no_deref(
                &RefName::new("refs/tags/v-other").unwrap(),
                &tag_other,
                None,
                None,
            )
            .unwrap();

        // 1. `--dry-run` with `--prune`: reports updates without mutating refs, FETCH_HEAD, or ODB.
        {
            let (repo, odb, refs, config) = open_cloned_non_bare(&client);
            let dry = fetch(
                &repo,
                &odb,
                &refs,
                &config,
                "origin",
                &FetchOptions {
                    prune: true,
                    dry_run: true,
                    ..FetchOptions::default()
                },
            )
            .unwrap();
            assert!(dry.iter().any(|(r, id)| r == "refs/remotes/origin/main" && *id == c2));
            // Nothing on disk was mutated.
            assert_eq!(refs.resolve("refs/remotes/origin/main").unwrap(), Some(c1));
            assert_eq!(refs.resolve("refs/remotes/origin/stale").unwrap(), Some(c1));
            assert_eq!(refs.resolve("refs/tags/v2.0").unwrap(), None);
            assert!(!repo.git_dir().join("FETCH_HEAD").exists());
            assert!(!odb.exists(&c2).unwrap());
        }

        // 2. Fetch explicit single branch `main` -> tests FF, opportunistic tracking update,
        //    auto-tag-following (follows `v2.0` & `light-c2` on `main`, NOT `v-other` on unfetched `c_other`?
        //    Wait: `c_other` was fetched during initial clone, so let's add a brand-new unfetched commit+tag!).
        let c_unfetched =
            make_commit(&up_odb, vec![], &[("u.txt", b"u\n")], "unfetched", 1700000205);
        let tag_unfetched =
            make_annotated_tag(&up_odb, c_unfetched, "v-unfetched", "unfetched", 1700000206);
        up_refs
            .update_no_deref(
                &RefName::new("refs/heads/secret").unwrap(),
                &c_unfetched,
                None,
                None,
            )
            .unwrap();
        up_refs
            .update_no_deref(
                &RefName::new("refs/tags/v-unfetched").unwrap(),
                &tag_unfetched,
                None,
                None,
            )
            .unwrap();

        {
            let (repo, odb, refs, config) = open_cloned_non_bare(&client);
            let fetched = fetch(
                &repo,
                &odb,
                &refs,
                &config,
                "origin",
                &FetchOptions {
                    refspecs: vec!["refs/heads/main:refs/remotes/origin/main".into()],
                    ..FetchOptions::default()
                },
            )
            .unwrap();
            assert!(fetched
                .iter()
                .any(|(r, id)| r == "refs/remotes/origin/main" && *id == c2));
            assert_eq!(refs.resolve("refs/remotes/origin/main").unwrap(), Some(c2));
            // Auto-tag-following picked up both annotated `v2.0` and lightweight `light-c2`.
            assert_eq!(refs.resolve("refs/tags/v2.0").unwrap(), Some(tag_main_annot));
            assert_eq!(refs.resolve("refs/tags/light-c2").unwrap(), Some(c2));
            // Unreached tag `v-unfetched` was NOT auto-followed.
            assert_eq!(refs.resolve("refs/tags/v-unfetched").unwrap(), None);
            // FETCH_HEAD was written.
            let fh = fs::read_to_string(repo.git_dir().join("FETCH_HEAD")).unwrap();
            assert!(fh.contains(&c2.to_hex()));
            assert!(fh.contains("branch 'main' of "));
        }

        // 3. `--tags` DOES fetch `v-unfetched` even without fetching `secret`, and `--no-write-fetch-head` leaves FETCH_HEAD unchanged.
        {
            let (repo, odb, refs, config) = open_cloned_non_bare(&client);
            let fh_before = fs::read_to_string(repo.git_dir().join("FETCH_HEAD")).unwrap();
            fetch(
                &repo,
                &odb,
                &refs,
                &config,
                "origin",
                &FetchOptions {
                    tags: true,
                    prune: true,
                    no_write_fetch_head: true,
                    ..FetchOptions::default()
                },
            )
            .unwrap();
            assert_eq!(
                refs.resolve("refs/tags/v-unfetched").unwrap(),
                Some(tag_unfetched)
            );
            // `--prune` deleted `refs/remotes/origin/stale` while keeping `refs/remotes/origin/HEAD`.
            assert_eq!(refs.resolve("refs/remotes/origin/stale").unwrap(), None);
            assert!(refs.read("refs/remotes/origin/HEAD").unwrap().is_some());
            assert_eq!(
                fs::read_to_string(repo.git_dir().join("FETCH_HEAD")).unwrap(),
                fh_before
            );
        }

        // 4. Non-FF refusal vs `-f` vs `+` refspec prefix.
        let c_rewritten = make_commit(&up_odb, vec![c1], &[("a.txt", b"div\n")], "div", 1700000210);
        up_refs
            .update_no_deref(
                &RefName::new("refs/heads/main").unwrap(),
                &c_rewritten,
                None,
                None,
            )
            .unwrap();

        {
            let (repo, odb, refs, config) = open_cloned_non_bare(&client);
            // Non-forced explicit refspec MUST reject non-FF update.
            let err = fetch(
                &repo,
                &odb,
                &refs,
                &config,
                "origin",
                &FetchOptions {
                    refspecs: vec!["refs/heads/main:refs/remotes/origin/main".into()],
                    ..FetchOptions::default()
                },
            )
            .unwrap_err();
            assert!(matches!(err, Error::Rejected(_)));
            assert_eq!(refs.resolve("refs/remotes/origin/main").unwrap(), Some(c2));

            // `-f` (`force: true`) allows the non-FF update.
            fetch(
                &repo,
                &odb,
                &refs,
                &config,
                "origin",
                &FetchOptions {
                    refspecs: vec!["refs/heads/main:refs/remotes/origin/main".into()],
                    force: true,
                    ..FetchOptions::default()
                },
            )
            .unwrap();
            assert_eq!(
                refs.resolve("refs/remotes/origin/main").unwrap(),
                Some(c_rewritten)
            );
        }

        // `+` refspec prefix also forces non-FF even when `options.force == false`.
        let c_rewritten2 = make_commit(&up_odb, vec![c1], &[("a.txt", b"div2\n")], "div2", 1700000211);
        up_refs
            .update_no_deref(
                &RefName::new("refs/heads/main").unwrap(),
                &c_rewritten2,
                None,
                None,
            )
            .unwrap();
        {
            let (repo, odb, refs, config) = open_cloned_non_bare(&client);
            fetch(
                &repo,
                &odb,
                &refs,
                &config,
                "origin",
                &FetchOptions {
                    refspecs: vec!["+refs/heads/main:refs/remotes/origin/main".into()],
                    ..FetchOptions::default()
                },
            )
            .unwrap();
            assert_eq!(
                refs.resolve("refs/remotes/origin/main").unwrap(),
                Some(c_rewritten2)
            );
        }

        // 5. `url.<base>.insteadOf` rewriting during `fetch`.
        {
            let (repo, odb, refs, mut config) = open_cloned_non_bare(&client);
            let parent_prefix = format!("{}/", td.path().display());
            config
                .set(
                    rgit_refs_config::ConfigScope::Local,
                    &format!("url.{}.insteadOf", parent_prefix),
                    "alias:",
                )
                .unwrap();
            let got = fetch(
                &repo,
                &odb,
                &refs,
                &config,
                "alias:upstream.git",
                &FetchOptions {
                    refspecs: vec!["refs/heads/main:refs/heads/via-alias".into()],
                    ..FetchOptions::default()
                },
            )
            .unwrap();
            assert!(got
                .iter()
                .any(|(r, id)| r == "refs/heads/via-alias" && *id == c_rewritten2));
            assert_eq!(
                refs.resolve("refs/heads/via-alias").unwrap(),
                Some(c_rewritten2)
            );
        }

        assert_fsck_clean(&client.join(".git"));
    }

    #[test]
    fn push_new_ff_non_ff_force_delete_tags_mirror_lease_dry_run_upstream_and_pushurl() {
        let td = TestDir::new("push-ops");
        let upstream = td.path().join("upstream.git");
        let (_up_repo, up_odb, up_refs) = make_bare_repo(&upstream, "main");
        let c1 = make_commit(&up_odb, vec![], &[("a.txt", b"1\n")], "c1", 1700000300);
        up_refs
            .update_no_deref(&RefName::new("refs/heads/main").unwrap(), &c1, None, None)
            .unwrap();

        let client = td.path().join("client");
        clone(upstream.to_str().unwrap(), &client, &CloneOptions::default()).unwrap();

        // 1. Push a brand-new branch with `-u` (`set_upstream`) and check remote-tracking ref
        //    + upstream config.
        let c_feat = {
            let (repo, odb, refs, config) = open_cloned_non_bare(&client);
            let cf = make_commit(&odb, vec![c1], &[("feat.txt", b"feat\n")], "feat", 1700000301);
            refs.update_no_deref(&RefName::new("refs/heads/feat").unwrap(), &cf, None, None)
                .unwrap();

            // Dry run first: remote and local tracking ref and config stay untouched.
            let dry = push(
                &repo,
                &odb,
                &refs,
                &config,
                "origin",
                &PushOptions {
                    refspecs: vec!["feat".into()],
                    dry_run: true,
                    set_upstream: true,
                    ..PushOptions::default()
                },
            )
            .unwrap();
            assert_eq!(dry, vec![("refs/heads/feat".to_string(), "ok".to_string())]);
            assert_eq!(up_refs.resolve("refs/heads/feat").unwrap(), None);
            assert_eq!(refs.resolve("refs/remotes/origin/feat").unwrap(), None);
            let cfg_after_dry = Config::load(repo.common_dir()).unwrap();
            assert_eq!(cfg_after_dry.get("branch.feat.remote"), None);

            // Real push with `-u`.
            let res = push(
                &repo,
                &odb,
                &refs,
                &config,
                "origin",
                &PushOptions {
                    refspecs: vec!["feat".into()],
                    set_upstream: true,
                    ..PushOptions::default()
                },
            )
            .unwrap();
            assert_eq!(res, vec![("refs/heads/feat".to_string(), "ok".to_string())]);
            assert_eq!(up_refs.resolve("refs/heads/feat").unwrap(), Some(cf));
            assert_eq!(refs.resolve("refs/remotes/origin/feat").unwrap(), Some(cf));
            let cfg_after = Config::load(repo.common_dir()).unwrap();
            assert_eq!(cfg_after.get("branch.feat.remote").as_deref(), Some("origin"));
            assert_eq!(
                cfg_after.get("branch.feat.merge").as_deref(),
                Some("refs/heads/feat")
            );
            cf
        };

        // 2. Fast-forward push on default branch (`main`, no explicit refspec -> push.default=simple).
        let c2 = {
            let (repo, odb, refs, config) = open_cloned_non_bare(&client);
            let c2 = make_commit(&odb, vec![c1], &[("a.txt", b"2\n")], "c2", 1700000302);
            refs.update_no_deref(&RefName::new("refs/heads/main").unwrap(), &c2, None, None)
                .unwrap();
            let res = push(&repo, &odb, &refs, &config, "origin", &PushOptions::default()).unwrap();
            assert_eq!(res, vec![("refs/heads/main".to_string(), "ok".to_string())]);
            assert_eq!(up_refs.resolve("refs/heads/main").unwrap(), Some(c2));
            assert_eq!(refs.resolve("refs/remotes/origin/main").unwrap(), Some(c2));
            c2
        };

        // 3. Non-FF refusal vs `-f` vs `+` refspec prefix.
        let c_div1 = {
            let (repo, odb, refs, config) = open_cloned_non_bare(&client);
            let c_div = make_commit(&odb, vec![c1], &[("a.txt", b"div1\n")], "div1", 1700000303);
            refs.update_no_deref(&RefName::new("refs/heads/main").unwrap(), &c_div, None, None)
                .unwrap();

            // Non-FF refused by default.
            let err = push(&repo, &odb, &refs, &config, "origin", &PushOptions::default())
                .unwrap_err();
            assert!(matches!(err, Error::Rejected(_)));
            assert_eq!(up_refs.resolve("refs/heads/main").unwrap(), Some(c2));

            // `-f` (`force: true`) succeeds.
            let res = push(
                &repo,
                &odb,
                &refs,
                &config,
                "origin",
                &PushOptions {
                    force: true,
                    ..PushOptions::default()
                },
            )
            .unwrap();
            assert_eq!(res, vec![("refs/heads/main".to_string(), "ok".to_string())]);
            assert_eq!(up_refs.resolve("refs/heads/main").unwrap(), Some(c_div));
            assert_eq!(refs.resolve("refs/remotes/origin/main").unwrap(), Some(c_div));
            c_div
        };

        // `+` refspec prefix also allows non-FF push.
        let _c_div2 = {
            let (repo, odb, refs, config) = open_cloned_non_bare(&client);
            let c_div2 = make_commit(&odb, vec![c1], &[("a.txt", b"div2\n")], "div2", 1700000304);
            refs.update_no_deref(&RefName::new("refs/heads/main").unwrap(), &c_div2, None, None)
                .unwrap();
            let res = push(
                &repo,
                &odb,
                &refs,
                &config,
                "origin",
                &PushOptions {
                    refspecs: vec!["+main:main".into()],
                    ..PushOptions::default()
                },
            )
            .unwrap();
            assert_eq!(res, vec![("refs/heads/main".to_string(), "ok".to_string())]);
            assert_eq!(up_refs.resolve("refs/heads/main").unwrap(), Some(c_div2));
            assert_eq!(refs.resolve("refs/remotes/origin/main").unwrap(), Some(c_div2));
            c_div2
        };

        // 4. `--force-with-lease`: succeeds when tracking ref matches remote, fails when stale.
        {
            let (repo, odb, refs, config) = open_cloned_non_bare(&client);
            let c_lease_ok =
                make_commit(&odb, vec![c1], &[("a.txt", b"lease-ok\n")], "lease-ok", 1700000305);
            refs.update_no_deref(
                &RefName::new("refs/heads/main").unwrap(),
                &c_lease_ok,
                None,
                None,
            )
            .unwrap();
            // Tracking ref `refs/remotes/origin/main` == `c_div2` == upstream `refs/heads/main`.
            let res = push(
                &repo,
                &odb,
                &refs,
                &config,
                "origin",
                &PushOptions {
                    force_with_lease: true,
                    ..PushOptions::default()
                },
            )
            .unwrap();
            assert_eq!(res, vec![("refs/heads/main".to_string(), "ok".to_string())]);
            assert_eq!(
                up_refs.resolve("refs/heads/main").unwrap(),
                Some(c_lease_ok)
            );

            // Now advance upstream behind the client's back -> tracking ref is stale!
            let up_odb_fresh = Odb::open(upstream.join("objects")).unwrap();
            let c_concurrent = make_commit(
                &up_odb_fresh,
                vec![c_lease_ok],
                &[("a.txt", b"concurrent\n")],
                "concurrent",
                1700000306,
            );
            up_refs
                .update_no_deref(
                    &RefName::new("refs/heads/main").unwrap(),
                    &c_concurrent,
                    None,
                    None,
                )
                .unwrap();

            let c_stale_attempt = make_commit(
                &odb,
                vec![c1],
                &[("a.txt", b"stale\n")],
                "stale",
                1700000307,
            );
            refs.update_no_deref(
                &RefName::new("refs/heads/main").unwrap(),
                &c_stale_attempt,
                None,
                None,
            )
            .unwrap();
            let err = push(
                &repo,
                &odb,
                &refs,
                &config,
                "origin",
                &PushOptions {
                    force_with_lease: true,
                    ..PushOptions::default()
                },
            )
            .unwrap_err();
            assert!(matches!(err, Error::Rejected(_)));
            assert_eq!(
                up_refs.resolve("refs/heads/main").unwrap(),
                Some(c_concurrent)
            );
        }

        // 5. `--tags`, `--delete`, and `:dst` delete refspec.
        {
            let (repo, odb, refs, config) = open_cloned_non_bare(&client);
            let tag_id = make_annotated_tag(&odb, c_feat, "v1.0", "tag v1", 1700000308);
            refs.update_no_deref(&RefName::new("refs/tags/v1.0").unwrap(), &tag_id, None, None)
                .unwrap();
            refs.update_no_deref(&RefName::new("refs/tags/lw").unwrap(), &c_div1, None, None)
                .unwrap();

            let res = push(
                &repo,
                &odb,
                &refs,
                &config,
                "origin",
                &PushOptions {
                    tags: true,
                    ..PushOptions::default()
                },
            )
            .unwrap();
            assert!(res.iter().any(|(r, s)| r == "refs/tags/v1.0" && s == "ok"));
            assert!(res.iter().any(|(r, s)| r == "refs/tags/lw" && s == "ok"));
            assert_eq!(up_refs.resolve("refs/tags/v1.0").unwrap(), Some(tag_id));
            assert_eq!(up_refs.resolve("refs/tags/lw").unwrap(), Some(c_div1));

            // Delete `feat` using `--delete`.
            let del = push(
                &repo,
                &odb,
                &refs,
                &config,
                "origin",
                &PushOptions {
                    delete: true,
                    refspecs: vec!["feat".into()],
                    ..PushOptions::default()
                },
            )
            .unwrap();
            assert_eq!(del, vec![("refs/heads/feat".to_string(), "ok".to_string())]);
            assert_eq!(up_refs.resolve("refs/heads/feat").unwrap(), None);
            assert_eq!(refs.resolve("refs/remotes/origin/feat").unwrap(), None);

            // Delete `lw` using `:refs/tags/lw` refspec.
            let del2 = push(
                &repo,
                &odb,
                &refs,
                &config,
                "origin",
                &PushOptions {
                    refspecs: vec![":refs/tags/lw".into()],
                    ..PushOptions::default()
                },
            )
            .unwrap();
            assert_eq!(del2, vec![("refs/tags/lw".to_string(), "ok".to_string())]);
            assert_eq!(up_refs.resolve("refs/tags/lw").unwrap(), None);
        }

        // 6. `--mirror`: pushes all local refs and deletes extra refs on target.
        {
            let mirror_target = td.path().join("mirror-target.git");
            let (_mt_repo, mt_odb, mt_refs) = make_bare_repo(&mirror_target, "main");
            let c_extra = make_commit(&mt_odb, vec![], &[("x.txt", b"x\n")], "extra", 1700000309);
            mt_refs
                .update_no_deref(
                    &RefName::new("refs/heads/extra-only-on-target").unwrap(),
                    &c_extra,
                    None,
                    None,
                )
                .unwrap();

            let (repo, odb, refs, config) = open_cloned_non_bare(&client);
            let res = push(
                &repo,
                &odb,
                &refs,
                &config,
                mirror_target.to_str().unwrap(),
                &PushOptions {
                    mirror: true,
                    ..PushOptions::default()
                },
            )
            .unwrap();
            assert!(res
                .iter()
                .any(|(r, s)| r == "refs/heads/extra-only-on-target" && s == "ok"));
            assert_eq!(
                mt_refs.resolve("refs/heads/extra-only-on-target").unwrap(),
                None
            );
            assert_eq!(
                mt_refs.resolve("refs/heads/feat").unwrap(),
                Some(c_feat)
            );
            assert_fsck_clean(&mirror_target);
        }

        // 7. `remote.<name>.pushurl` and `url.<base>.pushInsteadOf`.
        {
            let alt_push_target = td.path().join("alt-push.git");
            let (_ap_repo, _ap_odb, ap_refs) = make_bare_repo(&alt_push_target, "main");
            let (repo, odb, refs, mut config) = open_cloned_non_bare(&client);
            config
                .set(
                    rgit_refs_config::ConfigScope::Local,
                    "remote.origin.pushurl",
                    alt_push_target.to_str().unwrap(),
                )
                .unwrap();
            let res = push(
                &repo,
                &odb,
                &refs,
                &config,
                "origin",
                &PushOptions {
                    refspecs: vec!["feat:refs/heads/via-pushurl".into()],
                    ..PushOptions::default()
                },
            )
            .unwrap();
            assert_eq!(
                res,
                vec![("refs/heads/via-pushurl".to_string(), "ok".to_string())]
            );
            assert_eq!(
                ap_refs.resolve("refs/heads/via-pushurl").unwrap(),
                Some(c_feat)
            );
            // Upstream itself did NOT receive `via-pushurl`.
            assert_eq!(up_refs.resolve("refs/heads/via-pushurl").unwrap(), None);
            assert_fsck_clean(&alt_push_target);

            // `pushInsteadOf` rewrite on raw URL push.
            let parent_prefix = format!("{}/", td.path().display());
            config
                .set(
                    rgit_refs_config::ConfigScope::Local,
                    &format!("url.{}.pushInsteadOf", parent_prefix),
                    "pushalias:",
                )
                .unwrap();
            let res2 = push(
                &repo,
                &odb,
                &refs,
                &config,
                "pushalias:alt-push.git",
                &PushOptions {
                    refspecs: vec!["feat:refs/heads/via-pushinsteadof".into()],
                    ..PushOptions::default()
                },
            )
            .unwrap();
            assert_eq!(
                res2,
                vec![(
                    "refs/heads/via-pushinsteadof".to_string(),
                    "ok".to_string()
                )]
            );
            assert_eq!(
                ap_refs.resolve("refs/heads/via-pushinsteadof").unwrap(),
                Some(c_feat)
            );
            assert_fsck_clean(&alt_push_target);
        }

        assert_fsck_clean(&upstream);
        assert_fsck_clean(&client.join(".git"));
    }

    #[test]
    fn end_to_end_roundtrip_local_file_http_v1_and_http_v2_with_fsck() {
        let td = TestDir::new("e2e-roundtrip");

        for (label, mode) in [
            ("local", 0u8),
            ("file", 1u8),
            ("http-v1", 2u8),
            ("http-v2", 3u8),
        ] {
            let sub = td.path().join(label);
            fs::create_dir_all(&sub).unwrap();
            let server_repo = sub.join("server.git");
            let (_srepo, sodb, srefs) = make_bare_repo(&server_repo, "main");
            let c1 = make_commit(&sodb, vec![], &[("readme.md", b"hello\n")], "init", 1700000400);
            let t1 = make_annotated_tag(&sodb, c1, "v0.1", "initial tag", 1700000401);
            srefs
                .update_no_deref(&RefName::new("refs/heads/main").unwrap(), &c1, None, None)
                .unwrap();
            srefs
                .update_no_deref(&RefName::new("refs/tags/v0.1").unwrap(), &t1, None, None)
                .unwrap();

            let _http_guard;
            let (remote_url, proto) = match mode {
                0 => {
                    _http_guard = None;
                    (server_repo.to_string_lossy().into_owned(), Some(ProtocolVersion::V2))
                }
                1 => {
                    _http_guard = None;
                    (
                        format!("file://{}", server_repo.display()),
                        Some(ProtocolVersion::V1),
                    )
                }
                2 => {
                    let srv = LoopbackSmartHttp::start(server_repo.clone(), false);
                    let u = srv.url().to_string();
                    _http_guard = Some(srv);
                    (u, Some(ProtocolVersion::V1))
                }
                _ => {
                    let srv = LoopbackSmartHttp::start(server_repo.clone(), true);
                    let u = srv.url().to_string();
                    _http_guard = Some(srv);
                    (u, Some(ProtocolVersion::V2))
                }
            };

            // 1. ls-remote.
            let advertised = ls_remote(
                &remote_url,
                &FetchOptions {
                    protocol: proto,
                    ..FetchOptions::default()
                },
            )
            .unwrap();
            assert!(advertised.iter().any(|r| r.name == "refs/heads/main" && r.id == c1));
            assert!(advertised.iter().any(|r| r.name == "refs/tags/v0.1" && r.id == t1));

            // 2. Clone into client A and client B.
            let client_a = sub.join("client-a");
            let client_b = sub.join("client-b");
            let clone_opts = CloneOptions {
                protocol: proto,
                ..CloneOptions::default()
            };
            clone(&remote_url, &client_a, &clone_opts).unwrap();
            clone(&remote_url, &client_b, &clone_opts).unwrap();

            assert_fsck_clean(&client_a.join(".git"));
            assert_fsck_clean(&client_b.join(".git"));

            // 3. Client A creates a new commit + branch + annotated tag and pushes to server.
            let (c2, c_topic, t2) = {
                let (repo, odb, refs, config) = open_cloned_non_bare(&client_a);
                let c2 = make_commit(
                    &odb,
                    vec![c1],
                    &[("readme.md", b"hello v2\n"), ("extra.txt", b"data\n")],
                    "second commit",
                    1700000402,
                );
                let c_topic = make_commit(
                    &odb,
                    vec![c2],
                    &[("topic.txt", b"topic\n")],
                    "topic commit",
                    1700000403,
                );
                let t2 = make_annotated_tag(&odb, c2, "v0.2", "release 0.2", 1700000404);
                refs.update_no_deref(&RefName::new("refs/heads/main").unwrap(), &c2, None, None)
                    .unwrap();
                refs.update_no_deref(
                    &RefName::new("refs/heads/topic").unwrap(),
                    &c_topic,
                    None,
                    None,
                )
                .unwrap();
                refs.update_no_deref(&RefName::new("refs/tags/v0.2").unwrap(), &t2, None, None)
                    .unwrap();

                let statuses = push(
                    &repo,
                    &odb,
                    &refs,
                    &config,
                    "origin",
                    &PushOptions {
                        refspecs: vec!["main".into(), "topic".into()],
                        tags: true,
                        protocol: proto,
                        ..PushOptions::default()
                    },
                )
                .unwrap();
                assert!(statuses.iter().all(|(_, st)| st == "ok"));
                assert_eq!(statuses.len(), 3);
                (c2, c_topic, t2)
            };

            assert_eq!(srefs.resolve("refs/heads/main").unwrap(), Some(c2));
            assert_eq!(srefs.resolve("refs/heads/topic").unwrap(), Some(c_topic));
            assert_eq!(srefs.resolve("refs/tags/v0.2").unwrap(), Some(t2));
            assert_fsck_clean(&server_repo);

            // 4. Client B fetches from server (including auto-tag-following of `v0.2`).
            {
                let (repo, odb, refs, config) = open_cloned_non_bare(&client_b);
                let fetched = fetch(
                    &repo,
                    &odb,
                    &refs,
                    &config,
                    "origin",
                    &FetchOptions {
                        protocol: proto,
                        ..FetchOptions::default()
                    },
                )
                .unwrap();
                assert!(fetched
                    .iter()
                    .any(|(r, id)| r == "refs/remotes/origin/main" && *id == c2));
                assert!(fetched
                    .iter()
                    .any(|(r, id)| r == "refs/remotes/origin/topic" && *id == c_topic));
                assert_eq!(refs.resolve("refs/remotes/origin/main").unwrap(), Some(c2));
                assert_eq!(
                    refs.resolve("refs/remotes/origin/topic").unwrap(),
                    Some(c_topic)
                );
                assert_eq!(refs.resolve("refs/tags/v0.2").unwrap(), Some(t2));
            }

            // 5. Client A deletes `topic` on server; Client B fetches with `--prune`.
            {
                let (repo, odb, refs, config) = open_cloned_non_bare(&client_a);
                let del = push(
                    &repo,
                    &odb,
                    &refs,
                    &config,
                    "origin",
                    &PushOptions {
                        delete: true,
                        refspecs: vec!["topic".into()],
                        protocol: proto,
                        ..PushOptions::default()
                    },
                )
                .unwrap();
                assert_eq!(del, vec![("refs/heads/topic".to_string(), "ok".to_string())]);
            }
            {
                let (repo, odb, refs, config) = open_cloned_non_bare(&client_b);
                fetch(
                    &repo,
                    &odb,
                    &refs,
                    &config,
                    "origin",
                    &FetchOptions {
                        prune: true,
                        protocol: proto,
                        ..FetchOptions::default()
                    },
                )
                .unwrap();
                assert_eq!(refs.resolve("refs/remotes/origin/topic").unwrap(), None);
            }

            assert_fsck_clean(&server_repo);
            assert_fsck_clean(&client_a.join(".git"));
            assert_fsck_clean(&client_b.join(".git"));
        }
    }

    #[test]
    fn fetch_installs_pack_when_above_unpack_limit() {
        let td = TestDir::new("fetch-pack-limit");
        let upstream = td.path().join("upstream.git");
        let (_ur, uodb, urefs) = make_bare_repo(&upstream, "main");
        let c1 = make_commit(&uodb, vec![], &[("a.txt", b"a\n")], "c1", 1700000500);
        urefs
            .update_no_deref(&RefName::new("refs/heads/main").unwrap(), &c1, None, None)
            .unwrap();

        let client = td.path().join("client");
        clone(upstream.to_str().unwrap(), &client, &CloneOptions::default()).unwrap();

        // Add several objects on upstream and configure `fetch.unpackLimit = 1` on client.
        let c2 = make_commit(
            &uodb,
            vec![c1],
            &[("b.txt", b"b\n"), ("c.txt", b"c\n"), ("d.txt", b"d\n")],
            "c2",
            1700000501,
        );
        urefs
            .update_no_deref(&RefName::new("refs/heads/main").unwrap(), &c2, None, None)
            .unwrap();

        let (repo, odb, refs, mut config) = open_cloned_non_bare(&client);
        config
            .set(
                rgit_refs_config::ConfigScope::Local,
                "fetch.unpackLimit",
                "1",
            )
            .unwrap();
        fetch(&repo, &odb, &refs, &config, "origin", &FetchOptions::default()).unwrap();

        let fresh_odb = Odb::open(odb.objects_dir()).unwrap();
        assert!(
            !fresh_odb.packs().is_empty(),
            "expected packfile to be installed when object count exceeds unpackLimit"
        );
        assert!(fresh_odb.exists(&c2).unwrap());
        assert_fsck_clean(&client.join(".git"));
    }

    #[test]
    fn crate_root_reexports_are_complete() {
        // Compile-time smoke test verifying all public re-exports from `crates/rgit-transport/src/lib.rs`.
        let _svc = crate::Service::UploadPack;
        let _ua_opts = crate::UploadArchiveOptions::default();
        let _connect_fn: fn(
            &crate::Url,
            crate::Service,
            Option<crate::ProtocolVersion>,
        ) -> crate::Result<Box<dyn crate::Transport>> = crate::connect_for_service;
        let _ = (
            std::any::type_name::<crate::SshTransport>(),
            std::any::type_name::<crate::HttpTransport>(),
            std::any::type_name::<crate::LocalTransport>(),
            std::any::type_name::<crate::AdvertisedRef>(),
            std::any::type_name::<crate::Capabilities>(),
            std::any::type_name::<crate::LsRefsRequest>(),
            std::any::type_name::<crate::V1Advertisement>(),
            std::any::type_name::<crate::V2Advertisement>(),
            std::any::type_name::<crate::HttpUrlParts>(),
            std::any::type_name::<crate::SshChild>(),
        );
        let parsed = crate::parse_url("https://example.com/org/repo.git").unwrap();
        assert_eq!(crate::default_clone_dir(&parsed).as_deref(), Some("repo"));
        let _ = crate::posix_single_quote("repo.git");
        let _ua_fn = crate::upload_archive::<std::io::Cursor<Vec<u8>>, Vec<u8>>;
    }
}
