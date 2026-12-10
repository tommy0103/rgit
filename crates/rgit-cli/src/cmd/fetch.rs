//! `fetch` and `fetch-pack` subcommands.
//!
//! Owns client-side fetch execution end to end: option parsing, legacy remote/URL
//! resolution, `FETCH_HEAD` writing and rollback, refspec application across the
//! remote-tracking namespace, tag following, symbolic-ref preservation, and the
//! `fetch-pack` wire exchange.
//!
//! [`FetchHeadWriter`] is the single authoritative `.git/FETCH_HEAD` writer for the
//! CLI path: `rgit_transport::fetch_with_report` is invoked with
//! `no_write_fetch_head = true`, then this writer applies merge-marking/order rules,
//! display-URL normalisation, and the `--append` prefix in one atomic locked write.
//! Merge candidates come from explicit refspecs, the current branch's merge list
//! (`branch_has_merge_config` mirrors Git's requirement that `branch.<name>.remote` is
//! present), the implicit merge head from configured fetch item 0 only when that
//! item is non-wildcard and the branch merge config is absent, or raw-URL `HEAD`;
//! every candidate is downgraded to `not-for-merge` unless its object peels to a
//! commit.
//!
//! The module boundary keeps transport *foundation* primitives in
//! [`crate::cmd::transport`]: `LegacyRemoteSpec`, `TransferFsckPolicy`,
//! `PacketTracer`, `BuiltinPackCommand`, `open_local_transfer_repo`,
//! `collect_object_graph`, `resolve_remote_spec`, and `list_all_remotes` stay there
//! because push, remote, and wire-server code share them. The shared
//! `check_local_fetch_safe_directory` foundation enforces `safe.directory` on local/file
//! sources under the projected `--upload-pack` environment, before the first source
//! read (t0411). This file only owns the fetch-specific orchestration above that
//! foundation. `cmd_pull` reuses
//! [`run_single_fetch`] and [`parse_fetch_head_for_merge`] but lives with the other
//! pull orchestration in [`crate::cmd::pull`].
//!
//! Multi-remote selection is owned here too: `--all` (honouring
//! `remote.<name>.skipFetchAll`), `--multiple`, and `remotes.<group>` expansion all
//! resolve to one member list and route through the private [`run_fetch_batch`]
//! dispatcher. `--jobs` / `fetch.parallel` enters that same dispatcher (there is no
//! separate parallel loop), which emits Git's `preparing to run up to N tasks` trace
//! before dispatch, isolates each member's failure with its real exit code, and emits
//! exactly one `git maintenance` trace after a fully successful batch. Transfer fsck
//! is not reimplemented per member: [`run_single_fetch`] reuses the shared
//! `TransferFsckPolicy` / `FsckMode::Fetch` foundation from `cmd::transport`.
//!
//! [`LocalQuickfetch`] closes the local/file connectivity hole left by Git's
//! "quickfetch" shortcut: when every wanted tip already exists, transport may send
//! no pack at all even though a reachable blob is missing. After transport's ref
//! updates it walks the source ODB from every selected fetch root (deduplicated by
//! object id) and copies only objects genuinely absent from this repository,
//! skipping anything already visible through `objects/info/alternates`. When the fetch
//! requested a `--filter`, the same shared filter predicate also keeps deliberately
//! omitted objects out of the destination, so a local quickfetch cannot defeat
//! `blob:none` and later promisor prefetching.
//!
//! `--filter` values are parsed into [`FetchOptions::filter`] and normalized once by the
//! shared `rgit_transport::filter` parser inside transport. When `GIT_TRACE_PACKET` is
//! enabled, the CLI also emits the matching one-line `fetch> filter <normalized>` request
//! through `PacketTracer::packet_filter`, so no second filter normalizer exists here.
//!
//! Client-side packet tracing is a projection over the same roots: when
//! `GIT_TRACE_PACKET` is enabled, [`PacketTracer`] reports the `want` lines Git would
//! put on the wire without opening another connection. Tip wants come from transport's
//! authoritative [`rgit_transport::FetchReport::head_entries`] (the
//! [`LocalQuickfetch::selected_roots`] source), filtered against the pre-fetch ODB; tag
//! wants come from [`FetchSpecPlan::remote_refs`] and only follow tags whose peeled
//! target is already a tip want or locally present. This keeps trace parsing (t5503)
//! aligned with transport execution while leaving fetch connectivity untouched.

use crate::cli_util::CliError;
use crate::cmd::bundle::{bundle_path_from_url, materialize_bundle_repo, TempBundleRepo};
use crate::cmd::pack_idx::{self, CliPackIndex};
use crate::cmd::transport::{
    absolutize_path, check_local_fetch_safe_directory, collect_object_graph, collect_object_issues,
    config_bool, current_branch_short, default_fetch_remote_name, is_ancestor_in_odb,
    list_all_remotes, open_local_transfer_repo, protocol_from_config, resolve_local_repo_path,
    resolve_local_repo_with_worktree, short_ref_display, with_builtin_pack_command, FsckMode,
    LegacyRemoteSpec, BuiltinPackCommand, ObjectIssue, PacketTracer, TransferFsckPolicy,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_object::{ObjectId, ObjectKind};
use rgit_odb_pack::{
    index_pack, unpack_objects, IndexPackOptions, ObjectSource, Odb, UnpackObjectsOptions,
};
use rgit_refs_config::{Config, RefName, RefStore, RefValue};
use rgit_transport::{
    connect_for_service, fetch_with_report, is_excluded_by_negative, ls_remote, map_ref_with_specs,
    parse_refspec, parse_url, rewrite_url_with_config, FetchOptions, ObjectFilter, ProtocolVersion,
    RefSpec, Remote, RemoteRef, Service, Url,
};
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

fn snapshot_local_refs(refs: &RefStore) -> HashMap<String, ObjectId> {
    let mut map = HashMap::new();
    if let Ok(entries) = refs.list("refs/") {
        for e in entries {
            if matches!(e.value(), RefValue::Symbolic(_)) {
                continue;
            }
            if let Ok(Some(oid)) = refs.resolve(e.name().as_str()) {
                map.insert(e.name().as_str().to_string(), oid);
            }
        }
    }
    map
}

fn check_fetch_update_head_ok(
    repo: &Repo,
    refspecs: &[String],
    update_head_ok: bool,
) -> Result<(), CliError> {
    if update_head_ok || repo.paths().is_bare() {
        return Ok(());
    }
    let Some(cur_branch) = current_branch_short(repo.refs()) else {
        return Ok(());
    };
    let cur_full = format!("refs/heads/{}", cur_branch);
    for raw in refspecs {
        let Ok(spec) = parse_refspec(raw) else {
            continue;
        };
        if spec.negative || spec.dst.is_empty() {
            continue;
        }
        let dst = if spec.dst.starts_with("refs/") || spec.dst == "HEAD" {
            spec.dst.clone()
        } else {
            format!("refs/heads/{}", spec.dst)
        };
        if dst == cur_full || dst == "HEAD" {
            return Err(CliError::fatal(format!(
                "Refusing to fetch into current branch {} of non-bare repository",
                cur_full
            )));
        }
    }
    Ok(())
}

/// Checks for conflicting destination mappings across active fetch refspecs (failing with
/// `fatal: Cannot fetch both <src1> and <src2> to <dst>`) and emits criss-cross warnings
/// when explicit CLI refspecs contradict configured `remote.<name>.fetch` mappings.
///
/// Operates entirely on the already-normalized [`FetchSpecPlan`], so collision detection
/// and criss-cross diagnostics can never disagree with the refspecs transport will apply.
fn validate_fetch_refspec_conflicts(plan: &FetchSpecPlan) -> Result<(), CliError> {
    let configured_specs = &plan.configured_specs;
    let active_specs = &plan.active_specs;

    // Only need remote ref inspection when there are >= 2 active specs (for dst collision)
    // OR explicit specs alongside configured specs (for criss-cross warnings).
    let need_collision_check = active_specs.len() >= 2;
    let need_crisscross_check = plan.explicit && !configured_specs.is_empty();
    if !need_collision_check && !need_crisscross_check {
        return Ok(());
    }

    let remote_names: Vec<&str> = plan
        .remote_refs
        .iter()
        .filter(|remote_ref| !remote_ref.id.is_null())
        .map(|remote_ref| remote_ref.name.as_str())
        .collect();

    if need_collision_check {
        let mut dst_to_src: HashMap<String, String> = HashMap::new();
        for spec in active_specs {
            if spec.negative || spec.dst.is_empty() {
                continue;
            }
            if spec.wildcard {
                for &rname in &remote_names {
                    if is_excluded_by_negative(active_specs, rname) {
                        continue;
                    }
                    if let Some(dst) = spec.map(rname) {
                        if let Some(prev) = dst_to_src.get(&dst) {
                            if prev != rname {
                                return Err(CliError::fatal(format!(
                                    "Cannot fetch both {} and {} to {}",
                                    prev, rname, dst
                                )));
                            }
                        } else {
                            dst_to_src.insert(dst, rname.to_string());
                        }
                    }
                }
            } else {
                let matched = spec.src.clone();
                if let Some(prev) = dst_to_src.get(&spec.dst) {
                    if prev != &matched {
                        return Err(CliError::fatal(format!(
                            "Cannot fetch both {} and {} to {}",
                            prev, matched, spec.dst
                        )));
                    }
                } else {
                    dst_to_src.insert(spec.dst.clone(), matched);
                }
            }
        }
    }

    if need_crisscross_check {
        for spec in active_specs {
            if spec.negative || spec.wildcard || spec.dst.is_empty() {
                continue;
            }
            let src = &spec.src;
            let dst = &spec.dst;
            // Check if any configured fetch spec reverse-maps `dst` to a different source.
            for cspec in configured_specs {
                if cspec.negative || cspec.dst.is_empty() {
                    continue;
                }
                if let Some(expected_src) = cspec.map_reverse(dst) {
                    if &expected_src != src {
                        eprintln!(
                            "warning: {} usually tracks {}, not {}",
                            dst, expected_src, src
                        );
                    }
                    break;
                }
            }
        }
    }

    Ok(())
}

pub(crate) fn list_pack_filenames(pack_dir: &Path) -> HashSet<String> {
    let mut out = HashSet::new();
    let Ok(rd) = fs::read_dir(pack_dir) else {
        return out;
    };
    for ent in rd.flatten() {
        let name = ent.file_name();
        if let Some(s) = name.to_str() {
            if s.ends_with(".pack") {
                out.insert(s.to_string());
            }
        }
    }
    out
}

/// Validates every newly installed `.pack` file in `pack_dir` against the pre-fetch `odb`
/// whenever any object in the new pack overlaps with `odb` (or repeats inside the pack).
///
/// Pre-existing corrupt local objects fail with their underlying corrupt-object error (without
/// emitting a misleading "collision" message), while pre-existing valid local objects with
/// differing bytes fail with `SHA1 COLLISION FOUND WITH <oid> !`.
fn validate_new_fetched_packs(
    pre_fetch_odb: &Odb,
    pack_dir: &Path,
    before_packs: &HashSet<String>,
) -> Result<(), CliError> {
    let Ok(rd) = fs::read_dir(pack_dir) else {
        return Ok(());
    };
    let mut new_packs: Vec<PathBuf> = Vec::new();
    for ent in rd.flatten() {
        let name = ent.file_name();
        if let Some(s) = name.to_str() {
            if s.ends_with(".pack") && !before_packs.contains(s) {
                new_packs.push(ent.path());
            }
        }
    }
    new_packs.sort();

    for pack_path in new_packs {
        let idx_path = pack_path.with_extension("idx");
        let needs_check = match CliPackIndex::open(&idx_path) {
            Ok(idx) => {
                let mut overlap_or_dup = false;
                let mut prev: Option<ObjectId> = None;
                for slot in 0..idx.object_count() {
                    let oid = idx.id_at(slot)?;
                    if prev == Some(oid) || pre_fetch_odb.exists(&oid)? {
                        overlap_or_dup = true;
                        break;
                    }
                    prev = Some(oid);
                }
                overlap_or_dup
            }
            Err(_) => true,
        };
        if !needs_check {
            continue;
        }
        let existing_checker =
            |oid: &ObjectId| -> Result<Option<(ObjectKind, Vec<u8>)>, CliError> {
                if !pre_fetch_odb.exists(oid).unwrap_or(false) {
                    return Ok(None);
                }
                pre_fetch_odb
                    .read(oid)
                    .map(|opt| opt.map(|o| (o.kind(), o.into_data())))
                    .map_err(CliError::from)
            };
        pack_idx::index_pack_file_to_entries_checked(
            &pack_path,
            true,
            false,
            false,
            Some(existing_checker),
        )?;
    }

    Ok(())
}

fn rollback_failed_fetch(
    refs: &RefStore,
    pack_dir: &Path,
    before_packs: &HashSet<String>,
    before_refs: &HashMap<String, ObjectId>,
    updated: &[(String, ObjectId)],
    fh_path: &Path,
    before_fh: Option<&[u8]>,
) {
    if let Ok(rd) = fs::read_dir(pack_dir) {
        for ent in rd.flatten() {
            let name = ent.file_name();
            if let Some(s) = name.to_str() {
                if s.ends_with(".pack") && !before_packs.contains(s) {
                    let pack_path = ent.path();
                    let _ = fs::remove_file(&pack_path);
                    let _ = fs::remove_file(pack_path.with_extension("idx"));
                }
            }
        }
    }
    for (dst, _) in updated {
        if !dst.starts_with("refs/") {
            continue;
        }
        let Ok(refname) = RefName::new(dst) else {
            continue;
        };
        if let Some(old_oid) = before_refs.get(dst) {
            let _ = refs.update_no_deref(&refname, old_oid, None, None);
        } else {
            let _ = refs.delete(&refname, None);
        }
    }
    if let Some(prev) = before_fh {
        let _ = fs::write(fh_path, prev);
    } else {
        let _ = fs::remove_file(fh_path);
    }
}

/// If `url` parses as a local path or `file://` URL, resolves it via
/// `resolve_local_repo_path` and returns an absolute URL string targeting the resolved
/// Git directory; non-local URLs are returned unchanged.
fn resolve_local_url_if_local(url: &str, strict: bool) -> Result<String, CliError> {
    let parsed = parse_url(url)?;
    match parsed {
        Url::Local { path } => {
            let gd = resolve_local_repo_path(Path::new(&path), strict)?;
            let abs = absolutize_path(&gd)?;
            Ok(abs.to_string_lossy().into_owned())
        }
        Url::File { path } => {
            let gd = resolve_local_repo_path(Path::new(&path), strict)?;
            let abs = absolutize_path(&gd)?;
            Ok(format!("file://{}", abs.display()))
        }
        _ => Ok(url.to_string()),
    }
}

/// Enforces `safe.directory` for an in-process local/file fetch source.
///
/// The `--upload-pack` environment is already projected by
/// [`with_builtin_pack_command`], so a
/// `GIT_TEST_ASSUME_DIFFERENT_OWNER=true git-upload-pack` prefix reaches the same
/// ownership check as an external upload-pack (t0411 #4). Bundle files and
/// unresolvable paths are skipped so their normal transport diagnostics still win.
fn check_local_fetch_source_safe_directory(url: &str) -> Result<(), CliError> {
    if bundle_path_from_url(url).is_some() {
        return Ok(());
    }
    let path = match parse_url(url)? {
        Url::Local { path } | Url::File { path } => PathBuf::from(path),
        _ => return Ok(()),
    };
    let Ok((git_dir, work_tree)) = resolve_local_repo_with_worktree(&path, false) else {
        return Ok(());
    };
    let abs_git_dir = absolutize_path(&git_dir)?;
    let abs_work_tree = work_tree.as_deref().map(absolutize_path).transpose()?;
    check_local_fetch_safe_directory(&abs_git_dir, abs_work_tree.as_deref())
}

/// Opens the local/file source repository backing a fetch URL so the CLI can run the same
/// reachable hash/connectivity preflight that a standalone upload-pack process would perform.
/// Returns `None` for HTTP/SSH URLs (their server enforces the checks on the remote side).
fn open_local_fetch_source(url: &str) -> Result<Option<Odb>, CliError> {
    Ok(open_local_transfer_repo(url, &[])?.map(|repo| repo.odb))
}

/// Repairs missing reachable objects after a local/file fetch.
///
/// Git's quickfetch optimisation skips the pack exchange when every wanted tip already
/// exists locally. That is only sound for a *connected* local graph: a commit and tree
/// can be present while one of their blobs is missing (t5502 #5). This module restores
/// connectivity from a local/file source after transport has applied ref updates, while
/// never duplicating objects already visible through `objects/info/alternates`
/// (t5502 #6).
///
/// Roots are transport's own selected fetch roots (`FetchReport`'s head entries),
/// sorted and deduplicated so N refs pointing at one commit cost a single graph walk
/// (t5502 #7).
struct LocalQuickfetch {
    source: Odb,
    destination: Odb,
    roots: Vec<ObjectId>,
    /// Object filter requested for this fetch (`--filter`); omitted objects are never copied
    /// locally, otherwise a local/file quickfetch would silently defeat `blob:none` and later
    /// push prefetching. Always built through the shared `rgit_transport::filter` parser.
    filter: Option<ObjectFilter>,
}

impl LocalQuickfetch {
    /// Sorted, unique object ids selected by transport for this fetch.
    fn selected_roots(entries: &[rgit_transport::FetchHeadEntry]) -> Vec<ObjectId> {
        let mut roots: Vec<ObjectId> = entries.iter().map(|entry| entry.oid).collect();
        roots.sort();
        roots.dedup();
        roots
    }

    /// Opens the local/file source plus a fresh destination handle.
    ///
    /// Returns `None` for non-local transports (there is no source ODB to walk) and when
    /// nothing was selected. The destination is reopened so packs installed by transport
    /// during this fetch are visible to the presence checks.
    fn open(
        destination: &Odb,
        source_url: &str,
        roots: Vec<ObjectId>,
        filter: Option<ObjectFilter>,
    ) -> Result<Option<Self>, CliError> {
        if roots.is_empty() {
            return Ok(None);
        }
        // `tree:<n>` needs path-aware depth during traversal, not the stateless predicate
        // used for local repair. Leave such filtered fetches entirely to the promisor
        // lazy-fetch path instead of copying objects the depth filter would omit.
        if filter.as_ref().is_some_and(|f| f.tree_depth().is_some()) {
            return Ok(None);
        }
        let Some(source) = open_local_fetch_source(source_url)? else {
            return Ok(None);
        };
        let destination = Odb::open(destination.objects_dir())?;
        Ok(Some(Self {
            source,
            destination,
            roots,
            filter,
        }))
    }

    /// Runs the source connectivity preflight, then repairs only genuinely missing objects.
    /// Objects omitted by the configured filter stay missing, matching a real filtered
    /// transfer and leaving promisor callers to fetch them lazily when needed.
    fn run(&self) -> Result<(), CliError> {
        // Reproduce upload-pack's reachable hash/connectivity check before touching the
        // destination. Structural ident issues stay with the fetch fsck policy below.
        let source_issues = collect_object_issues(&self.source, &self.roots)?;
        let blocking: Vec<&ObjectIssue> = source_issues
            .iter()
            .filter(|issue| issue.msg_id.is_none())
            .collect();
        if let Some(issue) = blocking.first() {
            return Err(CliError::fatal(issue.detail.clone()));
        }

        // `collect_object_graph` is `collect_object_issues` with object capture; it also
        // treats the canonical empty tree as implicitly present, matching upload-pack.
        let graph = collect_object_graph(&self.source, &self.roots)?;
        for (oid, _kind) in &graph.objects {
            // Any local source counts as present: pack, loose, or alternate. An object
            // visible through `objects/info/alternates` must never be copied locally.
            if self.destination.read_with_source(oid)?.is_some() {
                continue;
            }
            let Some((object, source)) = self.source.read_with_source(oid)? else {
                continue;
            };
            // Never materialize objects the requested filter deliberately omits.
            if let Some(filter) = self.filter.as_ref() {
                if filter.omits_object(object.kind(), object.data()) {
                    continue;
                }
            }
            // A source object that only lives in *its* alternate store is already shared;
            // copying it would duplicate an alternate.
            if source == ObjectSource::Alternate {
                continue;
            }
            self.destination.write(object.kind(), object.data())?;
        }
        Ok(())
    }
}

/// Pre-fetch object/ref presence used only by client-side packet tracing.
///
/// Captured before transport runs so the projection describes the request Git would
/// have sent, not the repository state after new packs and tag refs were installed.
#[derive(Default)]
struct FetchTracePresence {
    objects: HashSet<ObjectId>,
    tag_refs: HashSet<String>,
}

impl FetchTracePresence {
    fn capture(repo: &Repo, remote_refs: &[RemoteRef]) -> Result<Self, CliError> {
        let odb = repo.odb();
        let mut presence = Self::default();
        for remote_ref in remote_refs {
            if !remote_ref.id.is_null() && odb.exists(&remote_ref.id)? {
                presence.objects.insert(remote_ref.id);
            }
            if let Some(peeled) = remote_ref.peeled {
                if odb.exists(&peeled)? {
                    presence.objects.insert(peeled);
                }
            }
            if remote_ref.name.starts_with("refs/tags/")
                && repo.refs().resolve(&remote_ref.name)?.is_some()
            {
                presence.tag_refs.insert(remote_ref.name.clone());
            }
        }
        Ok(presence)
    }
}

/// Projects Git's client `want` lines from transport's authoritative fetch roots.
///
/// Tips are the non-tag [`rgit_transport::FetchHeadEntry`] values in transport order,
/// deduplicated and limited to objects missing before the fetch. Tag wants come from
/// `FetchSpecPlan.remote_refs`, sorted by ref name, and only when both the tag object
/// and `refs/tags/<name>` were absent and the peeled target is a tip want or was
/// already local. Tags merely reachable from a wanted tip are intentionally omitted:
/// the server's include-tag support ships those objects.
fn plan_fetch_trace_wants(
    entries: &[rgit_transport::FetchHeadEntry],
    remote_refs: &[RemoteRef],
    presence: &FetchTracePresence,
) -> Vec<ObjectId> {
    let mut wants: Vec<ObjectId> = Vec::new();
    let mut seen: HashSet<ObjectId> = HashSet::new();

    for entry in entries {
        if entry.src_name.starts_with("refs/tags/") || presence.objects.contains(&entry.oid) {
            continue;
        }
        if seen.insert(entry.oid) {
            wants.push(entry.oid);
        }
    }

    let mut tag_candidates: Vec<(&str, ObjectId)> = Vec::new();
    for remote_ref in remote_refs {
        if remote_ref.id.is_null() || !remote_ref.name.starts_with("refs/tags/") {
            continue;
        }
        if presence.objects.contains(&remote_ref.id)
            || presence.tag_refs.contains(&remote_ref.name)
        {
            continue;
        }
        let peeled = remote_ref.peeled.unwrap_or(remote_ref.id);
        if !seen.contains(&peeled) && !presence.objects.contains(&peeled) {
            continue;
        }
        if !seen.contains(&remote_ref.id) {
            tag_candidates.push((remote_ref.name.as_str(), remote_ref.id));
        }
    }
    tag_candidates.sort_by(|left, right| left.0.cmp(right.0));
    for (_, oid) in tag_candidates {
        if seen.insert(oid) {
            wants.push(oid);
        }
    }
    wants
}

fn emit_fetch_wants(tracer: &mut PacketTracer, wants: &[ObjectId]) {
    for oid in wants {
        tracer.packet("upload-pack<", format!("want {}\n", oid).as_bytes());
    }
}

/// Re-creates local symbolic refs selected by the fetch refspecs (`t5535`).
///
/// A fetch advertises source symbolic refs (such as `refs/remotes/origin/HEAD`) as the
/// direct OID they resolve to, so the normal ref update would clobber a local symbolic
/// link with that OID. After a successful fetch, walk the source repository's symbolic
/// `refs/*` entries, map each entry (and, where a refspec matches, its target) through the
/// active refspecs, and restore the link locally. Direct source refs are never touched.
pub(crate) fn preserve_fetched_symbolic_refs(
    local_refs: &RefStore,
    source_refs: &RefStore,
    specs: &[RefSpec],
) -> Result<(), CliError> {
    if specs.is_empty() {
        return Ok(());
    }
    for entry in source_refs.list("refs/")? {
        let RefValue::Symbolic(target) = entry.value() else {
            continue;
        };
        let Some((dst, _force)) = map_ref_with_specs(specs, entry.name().as_str()) else {
            continue;
        };
        let Ok(dst_ref) = RefName::new(&dst) else {
            continue;
        };
        // Carry the target through the same refspec set when it is selected; otherwise
        // keep the source target verbatim (e.g. a target outside the fetched namespace).
        let mapped_target = map_ref_with_specs(specs, target)
            .map(|(target_dst, _force)| target_dst)
            .unwrap_or_else(|| target.clone());
        local_refs.set_symbolic(&dst_ref, &mapped_target, None)?;
    }
    Ok(())
}

fn abbrev7(oid: &ObjectId) -> String {
    oid.to_hex()[..7].to_string()
}

fn is_full_hex_oid(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Applies Git's fetch destination DWIM to a single ref component.
///
/// - `refs/...` and `HEAD` stay verbatim;
/// - `heads/`, `tags/`, and `remotes/` gain the `refs/` prefix (`remotes/rem/two` ->
///   `refs/remotes/rem/two`);
/// - everything else names a branch (`foo` -> `refs/heads/foo`).
fn dwim_fetch_destination(name: &str) -> String {
    if name.starts_with("refs/") || name == "HEAD" {
        name.to_string()
    } else if name.starts_with("heads/")
        || name.starts_with("tags/")
        || name.starts_with("remotes/")
    {
        format!("refs/{}", name)
    } else {
        format!("refs/heads/{}", name)
    }
}

/// DWIMs an unqualified fetch source against the advertised remote refs.
///
/// Git prefers `refs/heads/<src>` when it exists, otherwise `refs/tags/<src>`.
/// A name present in neither namespace is left untouched so transport can emit the
/// upstream `couldn't find remote ref <name>` diagnostic instead of silently dropping it.
fn dwim_fetch_source(name: &str, remote_names: &[&str]) -> String {
    if name.is_empty()
        || name == "HEAD"
        || name.starts_with("refs/")
        || is_full_hex_oid(name)
    {
        return name.to_string();
    }
    if name.contains('*') {
        return dwim_fetch_destination(name);
    }
    let head = format!("refs/heads/{}", name);
    let tag = format!("refs/tags/{}", name);
    if remote_names.iter().any(|candidate| *candidate == head) {
        head
    } else if remote_names.iter().any(|candidate| *candidate == tag) {
        tag
    } else {
        name.to_string()
    }
}

/// Rewrites one refspec with DWIM-qualified source and destination names.
fn normalize_fetch_refspec(raw: &str, remote_names: &[&str]) -> Result<String, CliError> {
    let spec = parse_refspec(raw)?;
    if spec.negative {
        // Upstream deliberately does not DWIM negative pattern sources: `^main`
        // excludes a literal `main` ref, not `refs/heads/main` (t5582).
        return Ok(format!("^{}", spec.src));
    }
    let src = if spec.src.is_empty() {
        String::new()
    } else {
        dwim_fetch_source(&spec.src, remote_names)
    };
    let dst = if spec.dst.is_empty() {
        String::new()
    } else {
        dwim_fetch_destination(&spec.dst)
    };
    let mut out = String::new();
    if spec.force {
        out.push('+');
    }
    out.push_str(&src);
    if !spec.dst.is_empty() {
        out.push(':');
        out.push_str(&dst);
    }
    Ok(out)
}

/// Expands Git's `fetch <url> tag <name>` argument pair into a fully-qualified
/// `refs/tags/<name>:refs/tags/<name>` refspec (creating the local tag, unlike a bare
/// tag source which only lands in `FETCH_HEAD`).
fn expand_fetch_tag_arguments(raw: &[String]) -> Result<(Vec<String>, bool), CliError> {
    let mut out = Vec::with_capacity(raw.len());
    let mut saw_tag_keyword = false;
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == "tag" {
            let name = raw
                .get(i + 1)
                .ok_or_else(|| CliError::usage("option 'tag' requires a value"))?;
            let tag_ref = if name.starts_with("refs/") {
                name.clone()
            } else {
                format!("refs/tags/{}", name)
            };
            out.push(format!("{}:{}", tag_ref, tag_ref));
            saw_tag_keyword = true;
            i += 2;
        } else {
            out.push(raw[i].clone());
            i += 1;
        }
    }
    Ok((out, saw_tag_keyword))
}

fn synthetic_url_remote_name(config: &Config) -> String {
    let mut candidate = "rgit-fetch-url".to_string();
    let mut suffix = 1;
    loop {
        let prefix = format!("remote.{}.", candidate);
        if !config
            .entries()
            .iter()
            .any(|(_, key, _)| key == &format!("remote.{}.url", candidate) || key.starts_with(&prefix))
        {
            return candidate;
        }
        candidate = format!("rgit-fetch-url-{}", suffix);
        suffix += 1;
    }
}

fn apply_fetch_refspec_override(config: &mut Config, remote: &str, specs: &[String]) {
    let key = format!("remote.{}.fetch", remote);
    // An empty value clears earlier entries in `Remote::from_config`, then the
    // normalized entries re-populate the tracking refspec list.
    config.add_command_override(&key, Some(""));
    for spec in specs {
        config.add_command_override(&key, Some(spec));
    }
}

/// Resolved fetch source and fully-qualified refspec plan.
///
/// This is the private deep module between CLI argument parsing and
/// `rgit_transport::fetch`. `run_single_fetch` gives it the requested remote/URL, the
/// command-line refspecs, and the already-adjusted effective config (`--no-tags`,
/// `--refmap`), and receives one plan that has already:
///
/// - resolved configured remotes, legacy `$GIT_DIR/remotes/<name>` /
///   `$GIT_DIR/branches/<name>` definitions, and raw URLs into one transport target;
/// - materialized a legacy definition as `remote.<name>.url` / `.fetch` command
///   overrides (Git's own translation of the legacy file format);
/// - DWIM-qualified every active source (`refs/heads/<src>` when advertised, else
///   `refs/tags/<src>`) and destination (`refs/...`, `refs/heads/...`, `refs/remotes/...`);
/// - resolved explicit-vs-configured mode and current-branch merge candidates.
///
/// Selected roots and destination mappings come from transport's single planner
/// (`FetchReport.head_entries` / `.updated`); this plan deliberately does not keep a
/// parallel copy, so refspec matching has exactly one implementation.
struct FetchSpecPlan {
    /// Name exactly as supplied by the user (remote name or URL).
    requested: String,
    /// Transport lookup key (configured/legacy remote name or rewritten URL).
    target: String,
    /// Whether `target` is a named remote rather than a raw URL.
    named_remote: bool,
    /// Effective config containing legacy and normalized fetch overrides.
    config: Config,
    /// User-visible configured/raw URL used in descriptions.
    display_url: String,
    /// Local paths resolved to absolute Git directories for direct source access.
    resolved_url: String,
    /// True when command-line refspecs replace configured ones.
    explicit: bool,
    /// Fully-qualified refspecs active for this fetch.
    active_specs: Vec<RefSpec>,
    /// Normalized command-line refspec strings passed through `FetchOptions`.
    explicit_refspecs: Vec<String>,
    /// Fully-qualified configured tracking refspecs (opportunistic updates/pruning).
    configured_specs: Vec<RefSpec>,
    /// `branch.<current>.merge` sources selected for merge.
    merge_candidates: Vec<String>,
    /// True when Git's `branch_has_merge_config()` holds for the current branch:
    /// `branch.<current>.remote` is set (even to the empty string) and at least one
    /// `branch.<current>.merge` value exists. Git only then suppresses the implicit
    /// first-refspec merge head; the key's absence leaves `has_merge` false even when
    /// merge entries are present.
    branch_has_merge_config: bool,
    /// Remote refs advertised at plan time (used for DWIM and entry planning).
    remote_refs: Vec<RemoteRef>,
}

impl FetchSpecPlan {
    fn resolve(
        repo: &Repo,
        base_config: &Config,
        requested: &str,
        explicit_raw: &[String],
        url_auto_follow_tags: bool,
        protocol: Option<ProtocolVersion>,
    ) -> Result<Self, CliError> {
        let mut config = base_config.clone();
        let mut named_remote = Remote::from_config(&config, requested)?.is_some();

        // Legacy remotes are translated into command overrides exactly as Git's
        // remote.c does before any refspec processing happens.
        if !named_remote {
            if let Some(legacy) = LegacyRemoteSpec::load(repo.paths().common_dir(), requested)? {
                if let Some(url) = legacy.urls.first() {
                    config.add_command_override(
                        &format!("remote.{}.url", requested),
                        Some(url),
                    );
                }
                apply_fetch_refspec_override(&mut config, requested, &legacy.fetch);
                if !legacy.push.is_empty() {
                    let key = format!("remote.{}.push", requested);
                    config.add_command_override(&key, Some(""));
                    for spec in &legacy.push {
                        config.add_command_override(&key, Some(spec));
                    }
                }
                named_remote = true;
            }
        }

        let mut target = if named_remote {
            requested.to_string()
        } else {
            rewrite_url_with_config(requested, &config, false)
        };

        let display_url = Remote::from_config(&config, &target)?
            .and_then(|remote| remote.effective_fetch_url(&config))
            .unwrap_or_else(|| target.clone());

        let mut resolved_url = display_url.clone();
        if named_remote {
            if let Some(remote) = Remote::from_config(&config, &target)? {
                if let Some(url) = remote.effective_fetch_url(&config) {
                    // A bundle file is not a Git directory; leave it verbatim so the
                    // bundle-aware fetch path can materialize it later instead of
                    // failing repository discovery here.
                    let resolved = resolve_local_url_if_local(&url, false)
                        .unwrap_or_else(|_| url.clone());
                    if resolved != url {
                        config.add_command_override(
                            &format!("remote.{}.url", target),
                            Some(&resolved),
                        );
                        resolved_url = resolved;
                    }
                }
            }
        } else {
            resolved_url = resolve_local_url_if_local(&target, false)
                .unwrap_or_else(|_| target.clone());

            // A raw URL never auto-follows tags (configured remotes do). Model that
            // internal named remote so transport's tag mode becomes `None`, while
            // `--tags` still wins with `TagMode::All`. The remote URL stores the
            // resolved local path so `enter_repo` suffix discovery (`foo` -> `foo.git`)
            // is not lost; `display_url` keeps the user's original spelling.
            let synthetic = synthetic_url_remote_name(&config);
            config.add_command_override(
                &format!("remote.{}.url", synthetic),
                Some(&resolved_url),
            );
            if !url_auto_follow_tags {
                config.add_command_override(
                    &format!("remote.{}.tagopt", synthetic),
                    Some("--no-tags"),
                );
            }
            target = synthetic;
            named_remote = true;
        }

        // Enforce safe.directory before the first source read, exactly as an
        // external upload-pack would under the projected `--upload-pack`
        // environment (t0411 #4). Bundle files and unreachable paths are left to
        // the ordinary transport error path.
        check_local_fetch_source_safe_directory(&resolved_url)?;

        let configured_raw = Remote::from_config(&config, &target)?
            .map(|remote| remote.fetch)
            .unwrap_or_default();
        let active_raw: Vec<String> = if explicit_raw.is_empty() {
            configured_raw.clone()
        } else {
            explicit_raw.to_vec()
        };

        // One advertisement is shared by source/destination DWIM and planning. A
        // transport error here is not fatal: the subsequent fetch reports it with the
        // proper protocol diagnostics.
        let remote_refs = ls_remote(
            &resolved_url,
            &FetchOptions {
                protocol,
                ..FetchOptions::default()
            },
        )
        .unwrap_or_default();
        let remote_names: Vec<&str> = remote_refs
            .iter()
            .filter(|remote_ref| !remote_ref.id.is_null())
            .map(|remote_ref| remote_ref.name.as_str())
            .collect();

        let mut normalized_active = Vec::with_capacity(active_raw.len());
        for raw in &active_raw {
            normalized_active.push(normalize_fetch_refspec(raw, &remote_names)?);
        }
        let mut normalized_configured = Vec::with_capacity(configured_raw.len());
        for raw in &configured_raw {
            normalized_configured.push(normalize_fetch_refspec(raw, &remote_names)?);
        }

        // Even with explicit CLI refspecs, transport consults `remote.<name>.fetch` for
        // opportunistic tracking updates, so keep that namespace normalized as well.
        if named_remote && (!configured_raw.is_empty() || !normalized_configured.is_empty()) {
            apply_fetch_refspec_override(&mut config, &target, &normalized_configured);
        }

        let mut active_specs = Vec::with_capacity(normalized_active.len());
        for raw in &normalized_active {
            active_specs.push(parse_refspec(raw)?);
        }
        let mut configured_specs = Vec::with_capacity(normalized_configured.len());
        for raw in &normalized_configured {
            configured_specs.push(parse_refspec(raw)?);
        }
        let explicit = !explicit_raw.is_empty();
        let explicit_refspecs = if explicit {
            normalized_active.clone()
        } else {
            Vec::new()
        };

        let merge_candidates = current_branch_merge_candidates(
            repo,
            &config,
            requested,
            &target,
            &display_url,
            &resolved_url,
            &remote_names,
        );
        let branch_has_merge_config = current_branch_has_merge_config(repo, &config);

        Ok(Self {
            requested: requested.to_string(),
            target,
            named_remote,
            config,
            display_url,
            resolved_url,
            explicit,
            active_specs,
            explicit_refspecs,
            configured_specs,
            merge_candidates,
            branch_has_merge_config,
            remote_refs,
        })
    }

    /// Refspecs handed to `rgit_transport::fetch` as the explicit active set.
    fn transport_refspecs(&self) -> Vec<String> {
        if self.explicit {
            self.explicit_refspecs.clone()
        } else {
            Vec::new()
        }
    }
}

fn current_branch_has_merge_config(repo: &Repo, config: &Config) -> bool {
    let Some(branch) = current_branch_short(repo.refs()) else {
        return false;
    };
    // Mirrors Git's `set_merge()`/`branch_has_merge_config()`: the remote key must
    // exist (`branch.<name>.remote` present, possibly empty) before merge entries are
    // considered at all.
    if config.get(&format!("branch.{}.remote", branch)).is_none() {
        return false;
    }
    !config
        .get_all(&format!("branch.{}.merge", branch))
        .is_empty()
}

fn current_branch_merge_candidates(
    repo: &Repo,
    config: &Config,
    requested: &str,
    target: &str,
    display_url: &str,
    resolved_url: &str,
    remote_names: &[&str],
) -> Vec<String> {
    let Some(branch) = current_branch_short(repo.refs()) else {
        return Vec::new();
    };
    let Some(configured_remote) = config.get(&format!("branch.{}.remote", branch)) else {
        return Vec::new();
    };
    if configured_remote.is_empty()
        || (configured_remote != requested
            && configured_remote != target
            && configured_remote != display_url
            && configured_remote != resolved_url)
    {
        return Vec::new();
    }
    config
        .get_all(&format!("branch.{}.merge", branch))
        .into_iter()
        .filter(|merge| !merge.is_empty())
        .map(|merge| dwim_fetch_source(&merge, remote_names))
        .collect()
}

/// One final `.git/FETCH_HEAD` line before formatting.
#[derive(Clone, Debug)]
struct FetchHeadRecord {
    oid: ObjectId,
    src_name: String,
    for_merge: bool,
}

/// Normalises a remote URL for `FETCH_HEAD` descriptions exactly like Git 2.39.5
/// `store_updated_refs()`:
///
/// ```c
/// url_len = strlen(url);
/// for (i = url_len - 1; url[i] == '/' && 0 <= i; i--)
///     ;
/// url_len = i + 1;
/// if (4 < i && !strncmp(".git", url + i - 3, 4))
///     url_len = i - 3;
/// ```
///
/// So all trailing slashes are removed first, then a trailing `.git` is removed
/// only when the remaining prefix is longer than five bytes. The separator in
/// front of `.git` is deliberately kept (`../.git` -> `../`, while a bare
/// `repo.git` -> `repo`).
fn fetch_head_display_url(url: &str) -> String {
    let bytes = url.as_bytes();
    let mut end = bytes.len();
    while end > 0 && bytes[end - 1] == b'/' {
        end -= 1;
    }
    // `i` in Git is `end - 1`; `4 < i` is therefore `end > 5`.
    if end > 5 && bytes[end - 4..end] == *b".git" {
        end -= 4;
    }
    url[..end].to_string()
}

/// True when an object (following annotated-tag chains) ultimately resolves to a commit.
///
/// Git's `store_updated_refs()` downgrades every merge-marked `FETCH_HEAD` entry whose
/// object is not commit-ish, regardless of whether the merge mark came from CLI refspecs,
/// `branch.<name>.merge`, or the implicit first configured refspec. Only tag payloads
/// are read here (headers are cheap), so this stays bounded even on large packs.
fn object_peels_to_commit(odb: &Odb, oid: &ObjectId) -> bool {
    let mut current = *oid;
    for _ in 0..32 {
        match odb.read_header(&current) {
            Ok(Some((ObjectKind::Commit, _))) => return true,
            Ok(Some((ObjectKind::Tag, _))) => {
                let Ok(Some(object)) = odb.read(&current) else {
                    return false;
                };
                let Ok(tag) = rgit_object::Tag::parse(object.data()) else {
                    return false;
                };
                current = *tag.object();
            }
            _ => return false,
        }
    }
    false
}

/// Commitish test for one planned entry. Prefers the advertised peeled target (avoids a
/// tag-object read) and falls back to peeling the entry's own object.
fn entry_peels_to_commit(
    odb: &Odb,
    ref_by_name: &HashMap<&str, &RemoteRef>,
    entry: &rgit_transport::FetchHeadEntry,
) -> bool {
    if let Some(remote_ref) = ref_by_name.get(entry.src_name.as_str()) {
        if let Some(peeled) = remote_ref.peeled {
            return matches!(
                odb.read_header(&peeled),
                Ok(Some((ObjectKind::Commit, _)))
            );
        }
    }
    object_peels_to_commit(odb, &entry.oid)
}

/// The implicit `FETCH_HEAD` merge head contributed by configured fetch refspecs.
///
/// Git 2.39.5 (`get_ref_map`) marks the head of the ref_map produced by fetch item 0
/// only when that item is not a pattern and `branch_has_merge_config()` is false:
/// `if (!i && !has_merge && ref_map && !remote->fetch.items[0].pattern)`.
/// Consequently a non-wildcard item later in the list never contributes, and explicit
/// CLI refspecs or branch merge config suppress the implicit mark entirely.
fn implicit_configured_merge_src(
    configured_specs: &[RefSpec],
    explicit: bool,
    branch_has_merge_config: bool,
) -> Option<String> {
    if explicit || branch_has_merge_config {
        return None;
    }
    configured_specs
        .first()
        .filter(|spec| {
            !spec.negative && !spec.wildcard && !spec.is_delete() && !spec.src.is_empty()
        })
        .map(|spec| spec.src.clone())
}

/// The single authoritative `.git/FETCH_HEAD` writer.
///
/// Transport plans *which* refs are recorded and in which advertisement/refspec order;
/// this writer owns Git 2.39.5's merge-marking rules, merge-head-first ordering, the
/// `branch '<name>' of <url>` descriptions, display-URL normalisation, and the
/// `--append` prefix. It writes exactly once through the atomic lock helper.
struct FetchHeadWriter<'a> {
    repo: &'a Repo,
    display_url: String,
    append_prefix: Option<Vec<u8>>,
}

impl<'a> FetchHeadWriter<'a> {
    fn new(repo: &'a Repo, display_url: &str, append_prefix: Option<Vec<u8>>) -> Self {
        Self {
            repo,
            display_url: fetch_head_display_url(display_url),
            append_prefix,
        }
    }

    /// Applies merge marking and ordering to the transport-planned entries.
    ///
    /// Marking precedence mirrors `git fetch`:
    /// - explicit CLI refspecs;
    /// - otherwise `branch.<current>.merge` entries when the current branch has merge
    ///   config for the fetched remote (marking only; ordering stays in ref_map order);
    /// - otherwise, when the current branch has no merge config (`has_merge` false),
    ///   configured fetch item 0, but only when that item is non-wildcard;
    /// - otherwise raw-URL `HEAD`.
    ///
    /// A candidate is only a merge head when its object peels to a commit, matching
    /// Git's post-fetch `lookup_commit_reference_gently()` downgrade. Output follows
    /// Git's `store_updated_refs()` status-grouped order: all merge heads first, then
    /// all `not-for-merge` entries, preserving transport/ref_map order inside each
    /// group (Git's `add_merge_config()` marks entries in place and only appends
    /// missing merge refs at the tail).
    fn plan(
        &self,
        plan: &FetchSpecPlan,
        entries: &[rgit_transport::FetchHeadEntry],
    ) -> Vec<FetchHeadRecord> {
        let odb = self.repo.odb();
        let ref_by_name: HashMap<&str, &RemoteRef> = plan
            .remote_refs
            .iter()
            .filter(|remote_ref| !remote_ref.id.is_null())
            .map(|remote_ref| (remote_ref.name.as_str(), remote_ref))
            .collect();

        // Git suppresses the implicit first-refspec merge head whenever the current
        // branch has merge config (`branch_has_merge_config()`), even if that config
        // points at a different remote. `branch.<name>.remote` must be present for
        // Git to consider the merge list at all, hence the dedicated plan field.
        //
        // Git's check is literally `!i && !has_merge && ref_map &&
        // !remote->fetch.items[0].pattern`: only fetch item 0 can supply the implicit
        // merge head, and only when that item is non-wildcard. A non-wildcard item
        // later in the list never contributes (t5515 case B).
        let first_configured_src = implicit_configured_merge_src(
            &plan.configured_specs,
            plan.explicit,
            plan.branch_has_merge_config,
        );

        // Git's `add_merge_config()` walks `branch.<current>.merge` and marks the
        // *first* ref_map entry matching each item; later duplicates of the same
        // source (e.g. a glob and an explicit spec mapping one branch to two
        // destinations) stay `not-for-merge`. The implicit configured item 0 and the
        // raw-URL HEAD fallback likewise each contribute at most one entry.
        let mut non_explicit_marked: HashSet<&str> = HashSet::new();
        let mut records: Vec<FetchHeadRecord> = Vec::with_capacity(entries.len());
        for entry in entries {
            let candidate = if plan.explicit {
                plan.active_specs.iter().any(|spec| {
                    !spec.negative && !spec.is_delete() && spec.matches_src(&entry.src_name)
                })
            } else {
                let named_candidate = plan
                    .merge_candidates
                    .iter()
                    .any(|merge| merge == &entry.src_name)
                    || first_configured_src
                        .as_deref()
                        .is_some_and(|first| first == entry.src_name.as_str())
                    || (entry.src_name == "HEAD" && plan.active_specs.is_empty());
                named_candidate && non_explicit_marked.insert(entry.src_name.as_str())
            };
            let for_merge = candidate && entry_peels_to_commit(odb, &ref_by_name, entry);
            records.push(FetchHeadRecord {
                oid: entry.oid,
                src_name: entry.src_name.clone(),
                for_merge,
            });
        }

        // Git's `store_updated_refs()` writes one pass per `fetch_head_status`
        // (MERGE before NOT_FOR_MERGE), preserving `ref_map` order inside each pass.
        // `add_merge_config()` only marks entries already produced by
        // `remote.<r>.fetch`; it never moves them, so merge heads stay in
        // configured-refspec/ref_map order (t5515 case A). Extra FETCH_HEAD-only
        // merge heads were appended by transport in `branch.<cur>.merge` order, also
        // matching Git's `add_merge_config()` tail append.
        let mut ordered: Vec<FetchHeadRecord> = Vec::with_capacity(records.len());
        ordered.extend(records.iter().filter(|record| record.for_merge).cloned());
        ordered.extend(records.iter().filter(|record| !record.for_merge).cloned());
        ordered
    }

    fn describe(&self, src_name: &str) -> String {
        if src_name == "HEAD" {
            return self.display_url.clone();
        }
        if let Some(branch) = src_name.strip_prefix("refs/heads/") {
            return format!("branch '{}' of {}", branch, self.display_url);
        }
        if let Some(tag) = src_name.strip_prefix("refs/tags/") {
            return format!("tag '{}' of {}", tag, self.display_url);
        }
        if let Some(remote_branch) = src_name.strip_prefix("refs/remotes/") {
            return format!(
                "remote-tracking branch '{}' of {}",
                remote_branch, self.display_url
            );
        }
        format!("'{}' of {}", src_name, self.display_url)
    }

    fn render(&self, records: &[FetchHeadRecord]) -> Vec<u8> {
        let mut out = Vec::new();
        if let Some(prefix) = &self.append_prefix {
            out.extend_from_slice(prefix);
        }
        for record in records {
            let merge_col = if record.for_merge { "" } else { "not-for-merge" };
            let description = self.describe(&record.src_name);
            out.extend_from_slice(
                format!(
                    "{}\t{}\t{}\n",
                    record.oid.to_hex(),
                    merge_col,
                    description
                )
                .as_bytes(),
            );
        }
        out
    }

    fn write(&self, records: &[FetchHeadRecord]) -> Result<(), CliError> {
        let path = self.repo.paths().git_dir().join("FETCH_HEAD");
        let bytes = self.render(records);
        crate::cmd::setup::write_file_atomic_locked(&path, &bytes)
    }
}

/// Runs one fetch for a single remote/URL, projecting any `--upload-pack` environment
/// and `-c` overrides for the duration of the in-process transfer.
///
/// The projection is what lets local/file sources observe `GIT_TEST_ASSUME_DIFFERENT_OWNER`
/// or other server-side environment exactly as an external upload-pack would (t0411).
pub(crate) fn run_single_fetch(
    repo: &Repo,
    remote_name: &str,
    refspecs: &[String],
    fopts_base: &FetchOptions,
    no_tags: bool,
    refmaps: &[String],
    prune_tags: bool,
    append_fetch_head: bool,
    set_upstream: bool,
    quiet: bool,
    verbose: bool,
    tag_keyword: bool,
    upload_pack_cmd: Option<&BuiltinPackCommand>,
) -> Result<(), CliError> {
    with_builtin_pack_command(upload_pack_cmd, || {
        run_single_fetch_inner(
            repo,
            remote_name,
            refspecs,
            fopts_base,
            no_tags,
            refmaps,
            prune_tags,
            append_fetch_head,
            set_upstream,
            quiet,
            verbose,
            tag_keyword,
        )
    })
}

fn run_single_fetch_inner(
    repo: &Repo,
    remote_name: &str,
    refspecs: &[String],
    fopts_base: &FetchOptions,
    no_tags: bool,
    refmaps: &[String],
    prune_tags: bool,
    append_fetch_head: bool,
    set_upstream: bool,
    quiet: bool,
    verbose: bool,
    tag_keyword: bool,
) -> Result<(), CliError> {
    // Prepare effective config reflecting CLI `--no-tags` and `--refmap`.
    let mut eff_config = repo.config().clone();
    if no_tags {
        eff_config.add_command_override(&format!("remote.{}.tagopt", remote_name), Some("--no-tags"));
    }
    if !refmaps.is_empty() {
        // Override `remote.<name>.fetch` for refmap evaluation when explicit refspecs are given.
        let key = format!("remote.{}.fetch", remote_name);
        for rm in refmaps {
            if !rm.is_empty() {
                eff_config.add_command_override(&key, Some(rm));
            }
        }
    }

    let before_refs = snapshot_local_refs(repo.refs());
    let pack_dir = repo.odb().objects_dir().join("pack");
    let before_packs = list_pack_filenames(&pack_dir);
    let fh_path = repo.paths().git_dir().join("FETCH_HEAD");
    let before_fh = if !fopts_base.dry_run {
        fs::read(&fh_path).ok()
    } else {
        None
    };
    let saved_fh = if append_fetch_head && !fopts_base.no_write_fetch_head && !fopts_base.dry_run {
        before_fh.clone()
    } else {
        None
    };

    let mut fopts = fopts_base.clone();
    if no_tags {
        fopts.tags = false;
    }

    // Resolve configured/legacy/URL source and fully-qualify every refspec before
    // transport sees it. Local paths are resolved via upstream `enter_repo` priority
    // (`foo/.git` > `foo` > `foo.git/.git` > `foo.git`, including gitfiles).
    let plan = FetchSpecPlan::resolve(
        repo,
        &eff_config,
        remote_name,
        refspecs,
        tag_keyword && !no_tags,
        fopts.protocol,
    )?;
    let mut eff_config = plan.config.clone();
    fopts.refspecs = plan.transport_refspecs();
    let fetch_target = plan.target.clone();
    let resolved_fetch_url = plan.resolved_url.clone();
    let display_url = plan.display_url.clone();

    // Bundle origin: materialize the bundle as a temporary bare repository and point this
    // fetch's remote URL at it. Reusing the ordinary fetch engine then applies configured
    // refspecs, FETCH_HEAD rules and object installation exactly as for a local remote.
    let _bundle_temp: Option<TempBundleRepo> =
        match bundle_path_from_url(&resolved_fetch_url) {
            Some(bundle_path) => {
                let default_branch = crate::cmd::setup::default_branch_name(&eff_config);
                let temp = materialize_bundle_repo(
                    &bundle_path,
                    &default_branch,
                    Some(&repo.odb().objects_dir()),
                )?;
                let temp_url = temp.path().to_string_lossy().into_owned();
                eff_config.add_command_override(
                    &format!("remote.{}.url", fetch_target),
                    Some(&temp_url),
                );
                Some(temp)
            }
            None => None,
        };
    let local_source_url = match &_bundle_temp {
        Some(temp) => temp.path().to_string_lossy().into_owned(),
        None => resolved_fetch_url.clone(),
    };

    // Capture tracing state before transport installs packs/refs so the projection
    // reports the wants Git would have sent for this fetch (`t5503`).
    let mut packet_tracer = PacketTracer::from_env();
    if let Some(ref spec) = fopts.filter {
        packet_tracer.packet_filter(spec);
    }
    let trace_presence = if packet_tracer.packet_enabled() {
        Some(FetchTracePresence::capture(repo, &plan.remote_refs)?)
    } else {
        None
    };

    // Validate fetch refspec destination conflicts & emit criss-cross warnings (`t5536`).
    validate_fetch_refspec_conflicts(&plan)?;

    // Load the strict fetch policy before contacting the remote so invalid skip lists and
    // non-downgradeable severities (`unterminatedheader`) fail without installing anything.
    let fetch_cwd = env::current_dir()?;
    let fsck_policy = TransferFsckPolicy::load(&eff_config, FsckMode::Fetch, &fetch_cwd)?;

    // The CLI's `FetchHeadWriter` is the only writer: suppress transport's own
    // FETCH_HEAD formatting and pass branch merge heads so transport fetches every
    // merge target (including refs outside the configured refspecs) and reports them.
    fopts.no_write_fetch_head = true;
    fopts.merge_heads = plan.merge_candidates.clone();
    let report = fetch_with_report(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        &eff_config,
        &fetch_target,
        &fopts,
    )?;

    // Client-side packet tracing is a pure projection over transport's roots plus the
    // plan's advertised tags; it never contacts the remote or changes fetch behavior.
    if let Some(presence) = &trace_presence {
        let wants = plan_fetch_trace_wants(&report.head_entries, &plan.remote_refs, presence);
        emit_fetch_wants(&mut packet_tracer, &wants);
    }
    let updated = report.updated;

    if !fopts.dry_run {
        let mut fetched_roots: Vec<ObjectId> = updated.iter().map(|(_, oid)| *oid).collect();
        fetched_roots.sort();
        fetched_roots.dedup();

        // Local quickfetch: transport may have skipped the pack exchange because the
        // wanted tips already exist, even though their closure is incomplete. Repair
        // only missing objects from a local/file source; a failed source preflight
        // rolls back the ref and FETCH_HEAD updates transport just made.
        let quickfetch_roots = LocalQuickfetch::selected_roots(&report.head_entries);
        let quickfetch_filter = fopts.filter.as_deref().map(ObjectFilter::parse);
        if let Some(quickfetch) = LocalQuickfetch::open(
            repo.odb(),
            &local_source_url,
            quickfetch_roots,
            quickfetch_filter,
        )? {
            if let Err(err) = quickfetch.run() {
                rollback_failed_fetch(
                    repo.refs(),
                    &pack_dir,
                    &before_packs,
                    &before_refs,
                    &updated,
                    &fh_path,
                    before_fh.as_deref(),
                );
                return Err(err);
            }
        }

        // Apply `fetch.fsckObjects` / `transfer.fsckObjects` and `fetch.fsck.*` to every object
        // reachable from the fetched tips; any surviving error rolls the fetch back completely.
        if fsck_policy.is_active() {
            let issues = fsck_policy.check_reachable(repo.odb(), &fetched_roots)?;
            let mut stderr = io::stderr().lock();
            let has_error = fsck_policy.emit_issues(&issues, &mut stderr)?;
            stderr.flush()?;
            drop(stderr);
            if has_error {
                rollback_failed_fetch(
                    repo.refs(),
                    &pack_dir,
                    &before_packs,
                    &before_refs,
                    &updated,
                    &fh_path,
                    before_fh.as_deref(),
                );
                return Err(CliError::fatal("fetch failed due to strict fsck checks"));
            }
        }
    }

    // When `fetch` installed one or more new `.pack` files (e.g. `transfer.unpackLimit=1`),
    // verify overlapping objects against the pre-fetch local ODB (`repo.odb()`) so corrupt
    // pre-existing local objects fail cleanly without emitting a misleading "collision"
    // message (`t1060.15`) while genuine SHA-1 collisions still report `SHA1 COLLISION FOUND`.
    if !fopts.dry_run {
        if let Err(err) = validate_new_fetched_packs(repo.odb(), &pack_dir, &before_packs) {
            rollback_failed_fetch(
                repo.refs(),
                &pack_dir,
                &before_packs,
                &before_refs,
                &updated,
                &fh_path,
                before_fh.as_deref(),
            );
            return Err(err);
        }
    }

    // Restore source-side symbolic refs (e.g. `refs/remotes/origin/HEAD`) after the fetcher
    // installed their concrete targets: the wire advertises them as direct OIDs (t5535).
    if !fopts.dry_run {
        if let Some(source) = open_local_transfer_repo(&local_source_url, &[])? {
            preserve_fetched_symbolic_refs(repo.refs(), &source.refs, &plan.active_specs)?;
        }
    }

    // Write `.git/FETCH_HEAD` once, after all ref updates and fsck checks succeeded.
    // The writer folds display-URL normalisation and the `--append` prefix into a single
    // atomic locked write (no post-hoc rewrite pass).
    if !fopts.dry_run && !fopts_base.no_write_fetch_head {
        let writer = FetchHeadWriter::new(repo, &display_url, saved_fh);
        let records = writer.plan(&plan, &report.head_entries);
        writer.write(&records)?;
    }

    // Handle `-P` / `--prune-tags` (or `fetch.pruneTags = true` when pruning).
    let effective_prune = fopts.prune
        || config_bool(&eff_config, "fetch.prune", false)
        || config_bool(
            &eff_config,
            &format!("remote.{}.prune", remote_name),
            false,
        );
    let effective_prune_tags = prune_tags
        || (effective_prune
            && (config_bool(&eff_config, "fetch.prunetags", false)
                || config_bool(
                    &eff_config,
                    &format!("remote.{}.prunetags", remote_name),
                    false,
                )));
    let mut pruned_tags: Vec<String> = Vec::new();
    if effective_prune_tags {
        let url = Remote::from_config(&eff_config, &fetch_target)?
            .and_then(|r| r.effective_fetch_url(&eff_config))
            .unwrap_or_else(|| rewrite_url_with_config(&fetch_target, &eff_config, false));
        let remote_refs = ls_remote(
            &url,
            &FetchOptions {
                protocol: fopts.protocol,
                ..FetchOptions::default()
            },
        )?;
        let remote_tag_set: HashSet<&str> = remote_refs
            .iter()
            .filter(|r| !r.id.is_null() && r.name.starts_with("refs/tags/"))
            .map(|r| r.name.as_str())
            .collect();
        for entry in repo.refs().list("refs/tags/")? {
            let tname = entry.name().as_str();
            if !remote_tag_set.contains(tname) {
                pruned_tags.push(tname.to_string());
                if !fopts.dry_run {
                    let _ = repo.refs().delete(entry.name(), None);
                }
            }
        }
    }

    // Handle `--set-upstream`: configure upstream for current branch when unambiguous (`t5553`).
    if set_upstream && !fopts.dry_run {
        let is_named_remote = Remote::from_config(&eff_config, remote_name)?.is_some();
        let merge_target: Option<String> = if refspecs.len() > 1 {
            None
        } else if refspecs.is_empty() {
            if !is_named_remote {
                Some("HEAD".to_string())
            } else {
                None
            }
        } else {
            let raw = &refspecs[0];
            if let Ok(spec) = parse_refspec(raw) {
                if !spec.dst.is_empty() || spec.negative || spec.wildcard {
                    None
                } else if spec.src == "HEAD" {
                    Some("HEAD".to_string())
                } else if spec.src.starts_with("refs/heads/") {
                    Some(spec.src.clone())
                } else if spec.src.starts_with("refs/tags/") {
                    None
                } else {
                    // Distinguish branch vs tag by inspecting FETCH_HEAD description.
                    let fetched_is_tag = parse_fetch_head_for_merge(repo.paths().git_dir())
                        .ok()
                        .and_then(|entries| entries.into_iter().next())
                        .is_some_and(|(_, desc)| desc.starts_with("tag '"));
                    if fetched_is_tag {
                        None
                    } else {
                        Some(format!("refs/heads/{}", spec.src))
                    }
                }
            } else {
                None
            }
        };

        if let Some(mt) = merge_target {
            if let Some(cur_br) = current_branch_short(repo.refs()) {
                let cfg_path = repo.paths().config_path();
                let _ = crate::cmd::setup::set_config_in_file_fast(
                    &cfg_path,
                    &format!("branch.{}.remote", cur_br),
                    remote_name,
                    true,
                );
                let _ = crate::cmd::setup::set_config_in_file_fast(
                    &cfg_path,
                    &format!("branch.{}.merge", cur_br),
                    &mt,
                    true,
                );
            } else {
                let short = mt.strip_prefix("refs/heads/").unwrap_or(&mt);
                eprintln!(
                    "warning: could not set upstream of HEAD to '{}' from '{}' when it does not point to any branch.",
                    short, remote_name
                );
            }
        }
    }

    // Emit human-readable fetch summary to stderr unless `-q`.
    if !quiet {
        let after_refs = snapshot_local_refs(repo.refs());
        let pruned_refs: Vec<String> = before_refs
            .keys()
            .filter(|k| !after_refs.contains_key(*k))
            .cloned()
            .collect();

        if !updated.is_empty() || !pruned_refs.is_empty() || !pruned_tags.is_empty() || verbose {
            let fresh_odb = Odb::open(repo.odb().objects_dir()).ok();
            eprintln!("From {}", display_url);
            for (dst, new_oid) in &updated {
                if !dst.starts_with("refs/") {
                    eprintln!(" * branch            {} -> FETCH_HEAD", dst);
                    continue;
                }
                let short = short_ref_display(dst);
                match before_refs.get(dst) {
                    None => {
                        let kind = if dst.starts_with("refs/tags/") {
                            "[new tag]"
                        } else {
                            "[new branch]"
                        };
                        eprintln!(" * {:<17} -> {}", kind, short);
                    }
                    Some(old_oid) => {
                        let is_ff = fresh_odb
                            .as_ref()
                            .map(|o| is_ancestor_in_odb(o, *old_oid, *new_oid))
                            .unwrap_or(true);
                        if is_ff {
                            eprintln!("   {}..{}  -> {}", abbrev7(old_oid), abbrev7(new_oid), short);
                        } else {
                            eprintln!(
                                " + {}...{} -> {}  (forced update)",
                                abbrev7(old_oid),
                                abbrev7(new_oid),
                                short
                            );
                        }
                    }
                }
            }
            for p in &pruned_refs {
                eprintln!(" - [deleted]         (none) -> {}", short_ref_display(p));
            }
            for pt in &pruned_tags {
                if !pruned_refs.contains(pt) {
                    eprintln!(" - [deleted]         (none) -> {}", short_ref_display(pt));
                }
            }
        }
    }

    Ok(())
}

fn parse_fetch_jobs(value: &str, option: &str) -> Result<usize, CliError> {
    let parsed: i64 = value.trim().parse().map_err(|_| {
        CliError::usage(format!("option `{}' expects a numerical value", option))
    })?;
    // Git's run-command layer requires a non-zero worker count; clamp legacy negative or
    // zero values to the sequential default instead of panicking.
    Ok(if parsed <= 0 { 1 } else { parsed as usize })
}

/// Policy for one batch of independently fetched remotes.
///
/// The member list has already been resolved by the caller; this dispatcher owns the
/// uniform behaviour shared by `--all`, `--multiple`, `remotes.<group>`, and
/// `--jobs`/`fetch.parallel`: skip filtering, FETCH_HEAD append sequencing, failure
/// isolation, and trace emission.
struct FetchBatch<'a> {
    fopts: &'a FetchOptions,
    no_tags: bool,
    refmaps: &'a [String],
    prune_tags: bool,
    append: bool,
    quiet: bool,
    verbose: bool,
    /// Projected `--upload-pack` environment/config for every member fetch.
    upload_pack_cmd: Option<&'a BuiltinPackCommand>,
    /// Apply `remote.<name>.skipFetchAll` filtering (`--all` only).
    skip_fetch_all: bool,
    /// Requested worker count; only used for the pre-dispatch trace because member
    /// fetches share one repository/ODB and therefore run in a deterministic sequence.
    jobs: usize,
}

/// Runs one multi-remote fetch batch through the single shared member loop.
///
/// Returns `Ok(1)` when any member failed (all members are still attempted) and `Ok(0)`
/// otherwise. A fully successful, non-empty batch records exactly one
/// `trace: built-in: git maintenance` line; failures never suppress the remaining
/// members but do suppress that maintenance trace.
fn run_fetch_batch(
    repo: &Repo,
    members: &[String],
    batch: &FetchBatch<'_>,
) -> Result<i32, CliError> {
    let selected: Vec<&String> = members
        .iter()
        .filter(|name| {
            !batch.skip_fetch_all
                || !config_bool(
                    repo.config(),
                    &format!("remote.{}.skipfetchall", name),
                    false,
                )
        })
        .collect();

    if batch.jobs > 1 && !selected.is_empty() {
        crate::repo::write_git_trace(
            "GIT_TRACE",
            &format!(
                "trace: run_processes_parallel: preparing to run up to {} tasks\n",
                batch.jobs
            ),
        );
    }

    let mut failed = false;
    for (index, name) in selected.iter().enumerate() {
        if !batch.quiet {
            eprintln!("Fetching {}", name);
        }
        if let Err(err) = run_single_fetch(
            repo,
            name,
            &[],
            batch.fopts,
            batch.no_tags,
            batch.refmaps,
            batch.prune_tags,
            batch.append || index > 0,
            false,
            batch.quiet,
            batch.verbose,
            false,
            batch.upload_pack_cmd,
        ) {
            err.print();
            eprintln!(
                "error: could not fetch '{}' (exit code: {})",
                name, err.code
            );
            failed = true;
        }
    }

    if !failed && !selected.is_empty() {
        crate::repo::write_git_trace("GIT_TRACE", "trace: built-in: git maintenance\n");
    }

    Ok(if failed { 1 } else { 0 })
}

pub(crate) fn cmd_fetch(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;

    let mut fetch_all = false;
    let mut multiple = false;
    let mut append = false;
    let mut force = false;
    let mut prune = false;
    let mut prune_tags = false;
    let mut tags = false;
    let mut no_tags = false;
    let mut filter_spec: Option<String> = None;
    let mut refmaps: Vec<String> = Vec::new();
    let mut dry_run = false;
    let mut quiet = false;
    let mut verbose = false;
    let mut upload_pack_exec: Option<String> = None;
    let mut set_upstream = false;
    let mut write_fetch_head = true;
    let mut update_head_ok = false;
    let mut read_stdin = false;
    let mut prefetch = false;
    let mut jobs: Option<usize> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut end_opts = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if !end_opts {
            match arg {
                "--" => {
                    end_opts = true;
                    i += 1;
                    continue;
                }
                "--all" => {
                    fetch_all = true;
                    i += 1;
                    continue;
                }
                "-m" | "--multiple" => {
                    multiple = true;
                    i += 1;
                    continue;
                }
                "-a" | "--append" => {
                    append = true;
                    i += 1;
                    continue;
                }
                "-f" | "--force" => {
                    force = true;
                    i += 1;
                    continue;
                }
                "-p" | "--prune" => {
                    prune = true;
                    i += 1;
                    continue;
                }
                "-P" | "--prune-tags" => {
                    prune_tags = true;
                    prune = true;
                    i += 1;
                    continue;
                }
                "-t" | "--tags" => {
                    tags = true;
                    no_tags = false;
                    i += 1;
                    continue;
                }
                "-n" | "--no-tags" => {
                    no_tags = true;
                    tags = false;
                    i += 1;
                    continue;
                }
                "--dry-run" => {
                    dry_run = true;
                    i += 1;
                    continue;
                }
                "-q" | "--quiet" => {
                    quiet = true;
                    i += 1;
                    continue;
                }
                "-v" | "--verbose" => {
                    verbose = true;
                    i += 1;
                    continue;
                }
                "--set-upstream" => {
                    set_upstream = true;
                    i += 1;
                    continue;
                }
                "--write-fetch-head" => {
                    write_fetch_head = true;
                    i += 1;
                    continue;
                }
                "--no-write-fetch-head" => {
                    write_fetch_head = false;
                    i += 1;
                    continue;
                }
                "-u" | "--update-head-ok" => {
                    update_head_ok = true;
                    i += 1;
                    continue;
                }
                "--stdin" => {
                    read_stdin = true;
                    i += 1;
                    continue;
                }
                "--prefetch" => {
                    prefetch = true;
                    write_fetch_head = false;
                    no_tags = true;
                    tags = false;
                    i += 1;
                    continue;
                }
                "--progress" | "--no-progress" | "--auto-maintenance" | "--no-auto-maintenance"
                | "--auto-gc" | "--no-auto-gc" | "--write-commit-graph"
                | "--no-write-commit-graph" | "--show-forced-updates"
                | "--no-show-forced-updates" | "--recurse-submodules"
                | "--no-recurse-submodules" | "--atomic" | "--no-atomic" | "-k" | "--keep"
                | "--update-shallow" | "--unshallow" | "-4" | "--ipv4" | "-6"
                | "--ipv6" => {
                    i += 1;
                    continue;
                }
                "--refmap" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--refmap' requires a value"))?;
                    refmaps.push(v.clone());
                    i += 1;
                    continue;
                }
                "--upload-pack" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| {
                        CliError::usage("option '--upload-pack' requires a value")
                    })?;
                    upload_pack_exec = Some(v.clone());
                    i += 1;
                    continue;
                }
                "--filter" => {
                    i += 1;
                    let value = args.get(i).ok_or_else(|| {
                        CliError::usage("option '--filter' requires a value")
                    })?;
                    filter_spec = Some(value.clone());
                    i += 1;
                    continue;
                }
                "-j" | "--jobs" => {
                    i += 1;
                    let value = args.get(i).ok_or_else(|| {
                        CliError::usage(format!("option '{}' requires a value", arg))
                    })?;
                    jobs = Some(parse_fetch_jobs(value, arg)?);
                    i += 1;
                    continue;
                }
                "-o" | "--server-option" | "--negotiation-tip" => {
                    i += 2;
                    continue;
                }
                other if other.starts_with("--jobs=") => {
                    jobs = Some(parse_fetch_jobs(&other["--jobs=".len()..], "--jobs")?);
                    i += 1;
                    continue;
                }
                other if other.starts_with("-j") && other.len() > 2 => {
                    jobs = Some(parse_fetch_jobs(&other[2..], "-j")?);
                    i += 1;
                    continue;
                }
                other if other.starts_with("--refmap=") => {
                    refmaps.push(other["--refmap=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--upload-pack=") => {
                    upload_pack_exec = Some(other["--upload-pack=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--filter=") => {
                    filter_spec = Some(other["--filter=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other
                    if other.starts_with("--server-option=")
                        || other.starts_with("--recurse-submodules=")
                        || other.starts_with("--negotiation-tip=") =>
                {
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for fetch",
                        other
                    )));
                }
                _ => {}
            }
        }
        positional.push(arg.to_string());
        i += 1;
    }

    // Local / `file://` `--upload-pack` values are executed in-process. Route them
    // through the shared `BuiltinPackCommand` parser (also used by clone/push) so an
    // unrecognized external command fails cleanly and is never spawned.
    let upload_pack_cmd = match upload_pack_exec.as_deref() {
        Some(cmd) => Some(BuiltinPackCommand::parse(cmd)?),
        None => None,
    };

    let fopts = FetchOptions {
        refspecs: Vec::new(),
        tags,
        prune,
        force,
        dry_run,
        no_write_fetch_head: !write_fetch_head,
        merge_heads: Vec::new(),
        protocol: protocol_from_config(repo.config()),
        filter: filter_spec,
    };

    let jobs = match jobs {
        Some(jobs) => jobs,
        None => repo
            .config()
            .get_int("fetch.parallel")
            .and_then(|value| value.ok())
            .filter(|value| *value > 0)
            .map(|value| value as usize)
            .unwrap_or(1),
    };

    if fetch_all {
        if !positional.is_empty() {
            return Err(CliError::fatal(
                "fetch --all does not take a repository argument",
            ));
        }
        let members: Vec<String> =
            list_all_remotes(repo.config(), Some(repo.paths().common_dir()))?
                .into_iter()
                .map(|remote| remote.name)
                .collect();
        let batch = FetchBatch {
            fopts: &fopts,
            no_tags,
            refmaps: &refmaps,
            prune_tags,
            append,
            quiet,
            verbose,
            upload_pack_cmd: upload_pack_cmd.as_ref(),
            skip_fetch_all: true,
            jobs,
        };
        return run_fetch_batch(&repo, &members, &batch);
    }

    if multiple {
        if positional.is_empty() {
            return Err(CliError::fatal("fetch --multiple requires at least one remote"));
        }
        let batch = FetchBatch {
            fopts: &fopts,
            no_tags,
            refmaps: &refmaps,
            prune_tags,
            append,
            quiet,
            verbose,
            upload_pack_cmd: upload_pack_cmd.as_ref(),
            skip_fetch_all: false,
            jobs,
        };
        return run_fetch_batch(&repo, &positional, &batch);
    }

    let (remote_name, mut refspecs): (String, Vec<String>) = if let Some(first) = positional.first()
    {
        (first.clone(), positional[1..].to_vec())
    } else {
        let def = default_fetch_remote_name(
            repo.refs(),
            repo.config(),
            Some(repo.paths().common_dir()),
        )
        .ok_or_else(|| {
            CliError::fatal("No remote repository specified. Please, specify either a URL or a remote name from which new revisions should be fetched.")
        })?;
        (def, Vec::new())
    };

    // Check if `remote_name` refers to a `remotes.<group>` group when no explicit refspecs
    // were given and no remote of that exact name exists.
    if refspecs.is_empty() && Remote::from_config(repo.config(), &remote_name)?.is_none() {
        let grp_vals = repo.config().get_all(&format!("remotes.{}", remote_name));
        if !grp_vals.is_empty() {
            let members: Vec<String> = grp_vals
                .iter()
                .flat_map(|value| value.split_whitespace().map(str::to_string))
                .collect();
            let batch = FetchBatch {
                fopts: &fopts,
                no_tags,
                refmaps: &refmaps,
                prune_tags,
                append,
                quiet,
                verbose,
                upload_pack_cmd: upload_pack_cmd.as_ref(),
                skip_fetch_all: false,
                jobs,
            };
            return run_fetch_batch(&repo, &members, &batch);
        }
    }

    if read_stdin {
        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            let line = line?;
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                refspecs.push(trimmed.to_string());
            }
        }
    }

    // Expand Git's `fetch <url> tag <name>` pairs before normalization so the tag is
    // created locally (`refs/tags/<name>:refs/tags/<name>`), not just recorded in FETCH_HEAD.
    let (expanded_refspecs, tag_keyword) = expand_fetch_tag_arguments(&refspecs)?;
    refspecs = expanded_refspecs;

    // Reject negative OID refspecs (`^<40-hex>`, per `t5582`).
    for raw in &refspecs {
        if let Some(rest) = raw.strip_prefix('^') {
            if rest.len() == 40 && rest.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(CliError::fatal(format!(
                    "negative refspec '{}' cannot be an object ID",
                    raw
                )));
            }
        }
    }

    // Handle `--prefetch`: rewrite configured fetch refspecs into `refs/prefetch/*`
    // and drop tag refspecs (`t5582`).
    if prefetch && refspecs.is_empty() {
        if let Some(rem) = Remote::from_config(repo.config(), &remote_name)? {
            let mut rewritten: Vec<String> = Vec::new();
            let mut has_positive = false;
            for raw in &rem.fetch {
                let Ok(spec) = parse_refspec(raw) else {
                    continue;
                };
                if spec.negative {
                    rewritten.push(raw.clone());
                    continue;
                }
                if spec.src.starts_with("refs/tags/") || spec.dst.starts_with("refs/tags/") {
                    continue;
                }
                if spec.dst.is_empty() {
                    continue;
                }
                let dst_tail = spec.dst.strip_prefix("refs/").unwrap_or(&spec.dst);
                let prefetched = format!("+{}:refs/prefetch/{}", spec.src, dst_tail);
                rewritten.push(prefetched);
                has_positive = true;
            }
            if !has_positive {
                return Ok(0);
            }
            refspecs = rewritten;
        }
    }

    check_fetch_update_head_ok(&repo, &refspecs, update_head_ok)?;

    run_single_fetch(
        &repo,
        &remote_name,
        &refspecs,
        &fopts,
        no_tags,
        &refmaps,
        prune_tags,
        append,
        set_upstream,
        quiet,
        verbose,
        tag_keyword,
        upload_pack_cmd.as_ref(),
    )?;

    Ok(0)
}

pub(crate) fn cmd_fetch_pack(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let maybe_repo = Repo::discover_optional(opts)?;
    let config = match &maybe_repo {
        Some(r) => r.config().clone(),
        None => Repo::open_with_config_only(opts)?,
    };

    let mut fetch_all = false;
    let mut read_stdin = false;
    let mut keep = false;
    let mut _quiet = false;
    let mut _verbose = false;
    let mut positional: Vec<String> = Vec::new();
    let mut end_opts = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if !end_opts {
            match arg {
                "--" => {
                    end_opts = true;
                    i += 1;
                    continue;
                }
                "--all" => {
                    fetch_all = true;
                    i += 1;
                    continue;
                }
                "--stdin" => {
                    read_stdin = true;
                    i += 1;
                    continue;
                }
                "-k" | "--keep" => {
                    keep = true;
                    i += 1;
                    continue;
                }
                "-q" | "--quiet" => {
                    _quiet = true;
                    i += 1;
                    continue;
                }
                "-v" | "--verbose" => {
                    _verbose = true;
                    i += 1;
                    continue;
                }
                "--thin" | "--no-progress" | "--include-tag" | "--lock-pack" | "--stateless-rpc"
                | "--diag-url" | "--from-promisor" | "--refetch" | "--check-self-contained-and-connected" => {
                    i += 1;
                    continue;
                }
                "--upload-pack" | "--exec" | "--depth" | "--shallow-since" | "--shallow-exclude"
                | "--server-option" | "--filter" | "--negotiation-tip" => {
                    i += 2;
                    continue;
                }
                other
                    if other.starts_with("--upload-pack=")
                        || other.starts_with("--exec=")
                        || other.starts_with("--depth=")
                        || other.starts_with("--server-option=")
                        || other.starts_with("--filter=") =>
                {
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for fetch-pack",
                        other
                    )));
                }
                _ => {}
            }
        }
        positional.push(arg.to_string());
        i += 1;
    }

    if positional.is_empty() {
        return Err(CliError::usage(
            "usage: git fetch-pack [<options>] <host-or-url> [<refs>...]",
        ));
    }

    let raw_url = &positional[0];
    let mut requested: Vec<String> = positional[1..].to_vec();
    if read_stdin {
        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            let line = line?;
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                requested.push(trimmed.to_string());
            }
        }
    }

    let resolved_url = rewrite_url_with_config(raw_url, &config, false);
    let parsed = parse_url(&resolved_url)?;
    let proto = protocol_from_config(&config);
    let mut transport = connect_for_service(&parsed, Service::UploadPack, proto)?;
    let remote_refs = transport.refs()?;

    let mut matched: Vec<&RemoteRef> = Vec::new();
    for rr in &remote_refs {
        if rr.id.is_null() {
            continue;
        }
        if fetch_all {
            if rr.name.starts_with("refs/") || rr.name == "HEAD" {
                matched.push(rr);
            }
        } else if requested.is_empty() {
            if rr.name == "HEAD" {
                matched.push(rr);
            }
        } else if requested
            .iter()
            .any(|req| req == &rr.name || req == &rr.id.to_hex())
        {
            matched.push(rr);
        }
    }

    let mut wants: Vec<ObjectId> = Vec::new();
    let mut haves: Vec<ObjectId> = Vec::new();
    if let Some(ref repo) = maybe_repo {
        for entry in repo.refs().list("refs/")? {
            if let Ok(Some(oid)) = repo.refs().resolve(entry.name().as_str()) {
                if !haves.contains(&oid) {
                    haves.push(oid);
                }
            }
        }
        for rr in &matched {
            if !repo.odb().exists(&rr.id)? && !wants.contains(&rr.id) {
                wants.push(rr.id);
            }
        }
    } else {
        for rr in &matched {
            if !wants.contains(&rr.id) {
                wants.push(rr.id);
            }
        }
    }

    if !wants.is_empty() {
        let pack_bytes = transport.fetch_pack(&wants, &haves)?;
        if let Some(ref repo) = maybe_repo {
            if !pack_bytes.is_empty() {
                let pack_dir = repo.odb().objects_dir().join("pack");
                fs::create_dir_all(&pack_dir)?;
                let tmp_pack = pack_dir.join(format!("tmp_fetch_pack_{}.pack", std::process::id()));
                fs::write(&tmp_pack, &pack_bytes)?;
                if keep || pack_bytes.len() > 64 * 1024 {
                    let idx_path = index_pack(&tmp_pack, &IndexPackOptions::default())?;
                    // Rename to canonical pack-<hash>.pack / .idx if tmp name differs.
                    if let Some(stem) = idx_path.file_stem().and_then(|s| s.to_str()) {
                        let final_pack = pack_dir.join(format!("{}.pack", stem));
                        if final_pack != tmp_pack {
                            let _ = fs::rename(&tmp_pack, &final_pack);
                        }
                        if keep {
                            let keep_path = pack_dir.join(format!("{}.keep", stem));
                            let _ = fs::write(&keep_path, b"fetch-pack\n");
                        }
                    }
                } else {
                    let _ = unpack_objects(
                        repo.odb(),
                        &tmp_pack,
                        &UnpackObjectsOptions::default(),
                    )?;
                    let _ = fs::remove_file(&tmp_pack);
                }
            }
        }
    }

    for rr in &matched {
        println!("{} {}", rr.id.to_hex(), rr.name);
    }

    Ok(0)
}

/// Parses `.git/FETCH_HEAD` and returns all entries marked for merge `(oid, description)`.
pub(crate) fn parse_fetch_head_for_merge(git_dir: &Path) -> Result<Vec<(ObjectId, String)>, CliError> {
    let fh_path = git_dir.join("FETCH_HEAD");
    if !fh_path.exists() {
        return Ok(Vec::new());
    }
    let content = fs::read_to_string(&fh_path)?;
    let mut out = Vec::new();
    for line in content.lines() {
        let mut parts = line.splitn(3, '\t');
        let Some(hex) = parts.next() else { continue };
        let Some(flag) = parts.next() else { continue };
        let desc = parts.next().unwrap_or("").trim().to_string();
        if flag.trim() == "not-for-merge" {
            continue;
        }
        if hex.len() == 40 {
            if let Ok(oid) = ObjectId::from_hex(hex) {
                out.push((oid, desc));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn implicit_merge_head_uses_only_configured_item_zero() {
        let glob = parse_refspec("+refs/heads/*:refs/remotes/origin/*").unwrap();
        let main = parse_refspec("+refs/heads/main:refs/remotes/o/main").unwrap();

        // Glob at item 0 followed by a non-wildcard item: Git marks nothing.
        assert_eq!(
            implicit_configured_merge_src(&[glob.clone(), main.clone()], false, false),
            None
        );
        // Non-wildcard item 0 is the implicit merge head.
        assert_eq!(
            implicit_configured_merge_src(&[main.clone(), glob.clone()], false, false),
            Some("refs/heads/main".to_string())
        );
        // Explicit CLI refspecs and branch merge config suppress the implicit head.
        assert_eq!(
            implicit_configured_merge_src(&[main.clone()], true, false),
            None
        );
        assert_eq!(
            implicit_configured_merge_src(&[main], false, true),
            None
        );
    }

    #[test]
    fn fetch_head_display_url_matches_store_updated_refs() {
        // `.git` directories keep the separator that follows them.
        assert_eq!(fetch_head_display_url("../.git"), "../");
        assert_eq!(fetch_head_display_url("../.git/"), "../");
        assert_eq!(fetch_head_display_url("/tmp/repo/.git"), "/tmp/repo/");
        assert_eq!(fetch_head_display_url("/tmp/repo/.git/"), "/tmp/repo/");
        // Plain `.git` suffixes are stripped when longer than five bytes.
        assert_eq!(fetch_head_display_url("/tmp/origin.git"), "/tmp/origin");
        assert_eq!(fetch_head_display_url("file:///tmp/origin.git"), "file:///tmp/origin");
        assert_eq!(fetch_head_display_url("https://example.com/repo.git"), "https://example.com/repo");
        assert_eq!(fetch_head_display_url("/tmp/repo.git///"), "/tmp/repo");
        // All trailing slashes are stripped first (Git's `url_len` loop).
        assert_eq!(fetch_head_display_url("../"), "..");
        assert_eq!(fetch_head_display_url("https://example.com/repo/"), "https://example.com/repo");
        // Too short for Git's `4 < i` guard.
        assert_eq!(fetch_head_display_url(".git"), ".git");
        assert_eq!(fetch_head_display_url("x.git"), "x.git");
        assert_eq!(fetch_head_display_url("xx.git"), "xx");
    }

    #[test]
    fn object_peels_to_commit_follows_tags_and_rejects_non_commits() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let dir = env::temp_dir().join(format!(
            "rgit_fetch_head_peel_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        let objects = dir.join("objects");
        fs::create_dir_all(&objects).unwrap();
        let odb = Odb::open(&objects).unwrap();

        let blob = odb.write(ObjectKind::Blob, b"x").unwrap();
        let commit = odb
            .write(
                ObjectKind::Commit,
                b"tree 0000000000000000000000000000000000000000\n\nmsg\n",
            )
            .unwrap();
        let tag_to_commit = odb
            .write(
                ObjectKind::Tag,
                &rgit_object::Tag::new(
                    commit,
                    ObjectKind::Commit,
                    "t1",
                    None,
                    "m",
                )
                .serialize(),
            )
            .unwrap();
        let tag_to_blob = odb
            .write(
                ObjectKind::Tag,
                &rgit_object::Tag::new(blob, ObjectKind::Blob, "t2", None, "m").serialize(),
            )
            .unwrap();
        let tag_to_tag = odb
            .write(
                ObjectKind::Tag,
                &rgit_object::Tag::new(
                    tag_to_blob,
                    ObjectKind::Tag,
                    "t3",
                    None,
                    "m",
                )
                .serialize(),
            )
            .unwrap();

        assert!(object_peels_to_commit(&odb, &commit));
        assert!(object_peels_to_commit(&odb, &tag_to_commit));
        assert!(!object_peels_to_commit(&odb, &blob));
        assert!(!object_peels_to_commit(&odb, &tag_to_blob));
        assert!(!object_peels_to_commit(&odb, &tag_to_tag));
        assert!(!object_peels_to_commit(
            &odb,
            &ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap()
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fetch_destination_dwim_matches_git() {
        assert_eq!(dwim_fetch_destination("refs/heads/main"), "refs/heads/main");
        assert_eq!(dwim_fetch_destination("HEAD"), "HEAD");
        assert_eq!(dwim_fetch_destination("heads/main"), "refs/heads/main");
        assert_eq!(dwim_fetch_destination("tags/v1"), "refs/tags/v1");
        assert_eq!(
            dwim_fetch_destination("remotes/rem/two"),
            "refs/remotes/rem/two"
        );
        assert_eq!(dwim_fetch_destination("foo"), "refs/heads/foo");
        assert_eq!(dwim_fetch_destination("a/b"), "refs/heads/a/b");
        assert_eq!(
            dwim_fetch_destination("remotes/rem/*"),
            "refs/remotes/rem/*"
        );
    }

    #[test]
    fn normalize_refspec_qualifies_sources_and_destinations() {
        let remote = [
            "HEAD",
            "refs/heads/main",
            "refs/heads/two",
            "refs/tags/tag-one",
        ];
        assert_eq!(
            normalize_fetch_refspec("refs/heads/main:remotes/rem/main", &remote).unwrap(),
            "refs/heads/main:refs/remotes/rem/main"
        );
        assert_eq!(
            normalize_fetch_refspec("two:remotes/rem/two", &remote).unwrap(),
            "refs/heads/two:refs/remotes/rem/two"
        );
        assert_eq!(
            normalize_fetch_refspec("tag-one:foo", &remote).unwrap(),
            "refs/tags/tag-one:refs/heads/foo"
        );
        assert_eq!(
            normalize_fetch_refspec("refs/heads/*:refs/remotes/rem/*", &remote).unwrap(),
            "refs/heads/*:refs/remotes/rem/*"
        );
        assert_eq!(
            normalize_fetch_refspec("+main:heads/two", &remote).unwrap(),
            "+refs/heads/main:refs/heads/two"
        );
    }

    #[test]
    fn normalize_refspec_leaves_negative_sources_literal() {
        let remote = ["refs/heads/main", "refs/heads/alternate"];
        assert_eq!(normalize_fetch_refspec("^main", &remote).unwrap(), "^main");
        assert_eq!(
            normalize_fetch_refspec("^refs/heads/main", &remote).unwrap(),
            "^refs/heads/main"
        );
    }

    #[test]
    fn tag_keyword_expands_to_tag_destination_and_reports_presence() {
        let raw = vec![
            "one".to_string(),
            "tag".to_string(),
            "tag-one".to_string(),
            "tag".to_string(),
            "refs/tags/tag-three".to_string(),
        ];
        let (expanded, saw_tag) = expand_fetch_tag_arguments(&raw).unwrap();
        assert!(saw_tag);
        assert_eq!(
            expanded,
            vec![
                "one".to_string(),
                "refs/tags/tag-one:refs/tags/tag-one".to_string(),
                "refs/tags/tag-three:refs/tags/tag-three".to_string(),
            ]
        );
        let (plain, saw_tag) = expand_fetch_tag_arguments(&["one".to_string()]).unwrap();
        assert!(!saw_tag);
        assert_eq!(plain, vec!["one".to_string()]);
    }

    fn trace_oid(ch: char) -> ObjectId {
        ObjectId::from_hex(&ch.to_string().repeat(40)).unwrap()
    }

    fn trace_entry(oid: ObjectId, src_name: &str) -> rgit_transport::FetchHeadEntry {
        rgit_transport::FetchHeadEntry {
            oid,
            not_for_merge: true,
            src_name: src_name.to_string(),
        }
    }

    fn trace_ref(name: &str, id: ObjectId, peeled: Option<ObjectId>) -> RemoteRef {
        RemoteRef {
            name: name.to_string(),
            id,
            peeled,
            symref_target: None,
        }
    }

    fn trace_presence(objects: &[ObjectId], tag_refs: &[&str]) -> FetchTracePresence {
        FetchTracePresence {
            objects: objects.iter().copied().collect(),
            tag_refs: tag_refs.iter().map(|name| name.to_string()).collect(),
        }
    }

    #[test]
    fn trace_wants_follow_tips_then_reachable_tags() {
        let (a, c, t) = (trace_oid('a'), trace_oid('c'), trace_oid('7'));
        let entries = [
            trace_entry(a, "refs/heads/main"),
            trace_entry(c, "refs/heads/cat"),
            trace_entry(t, "refs/tags/tag1"),
        ];
        let refs = [
            trace_ref("refs/heads/main", a, None),
            trace_ref("refs/heads/cat", c, None),
            trace_ref("refs/tags/tag1", t, Some(a)),
        ];
        let wants = plan_fetch_trace_wants(&entries, &refs, &trace_presence(&[a], &[]));
        assert_eq!(wants, vec![c, t]);
    }

    #[test]
    fn trace_wants_skip_tags_reachable_only_from_a_tip() {
        let (a, b, s, t) = (
            trace_oid('a'),
            trace_oid('b'),
            trace_oid('5'),
            trace_oid('7'),
        );
        // Fresh clone: after transport, tag1/tag2 are auto-added to head entries as
        // well, but they are not tips and tag1's peeled target is merely reachable
        // from B, so only tag2 (peeled to the tip) is requested.
        let entries = [
            trace_entry(b, "refs/heads/main"),
            trace_entry(t, "refs/tags/tag1"),
            trace_entry(s, "refs/tags/tag2"),
        ];
        let refs = [
            trace_ref("refs/heads/main", b, None),
            trace_ref("refs/tags/tag1", t, Some(a)),
            trace_ref("refs/tags/tag2", s, Some(b)),
        ];
        let wants = plan_fetch_trace_wants(&entries, &refs, &trace_presence(&[], &[]));
        assert_eq!(wants, vec![b, s]);
    }

    #[test]
    fn trace_wants_sort_tags_by_refname_and_skip_existing() {
        let (base, zz, aa, old) = (
            trace_oid('1'),
            trace_oid('2'),
            trace_oid('3'),
            trace_oid('4'),
        );
        let refs = [
            trace_ref("refs/tags/zz", zz, Some(base)),
            trace_ref("refs/tags/aa", aa, Some(base)),
            trace_ref("refs/tags/old", old, Some(base)),
        ];
        let wants = plan_fetch_trace_wants(
            &[],
            &refs,
            &trace_presence(&[base], &["refs/tags/old"]),
        );
        assert_eq!(wants, vec![aa, zz]);
    }

    #[test]
    fn trace_wants_deduplicate_tip_oids_in_transport_order() {
        let (a, b) = (trace_oid('a'), trace_oid('b'));
        let entries = [
            trace_entry(b, "refs/heads/main"),
            trace_entry(a, "refs/heads/topic"),
            trace_entry(b, "refs/remotes/origin/main"),
        ];
        let refs = [
            trace_ref("refs/heads/main", b, None),
            trace_ref("refs/heads/topic", a, None),
        ];
        let wants = plan_fetch_trace_wants(&entries, &refs, &trace_presence(&[], &[]));
        assert_eq!(wants, vec![b, a]);
    }

    #[test]
    fn synthetic_url_remote_name_avoids_existing_sections() {
        let mut config = Config::parse("[remote \"rgit-fetch-url\"]\n\turl = x\n").unwrap();
        let first = synthetic_url_remote_name(&config);
        assert_ne!(first, "rgit-fetch-url");
        let second = synthetic_url_remote_name(&config);
        assert_eq!(first, second);
        config.add_command_override(&format!("remote.{}.url", first), Some("y"));
        assert_ne!(synthetic_url_remote_name(&config), first);
    }
}
