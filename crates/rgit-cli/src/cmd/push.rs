//! `push` and `send-pack` subcommands: refspec planning, remote-tracking ref updates,
//! compare-and-swap (`--force-with-lease` / `--force-if-includes`), receive-pack command
//! overrides (config/env applied in-process), local `receive.denyDeleteCurrent` preflight,
//! minimal post-push auto-gc, and push-side packet tracing.
//!
//! Before transmission, `cmd_push` reuses `cli_util::prefetch_commit_tree_blobs` to batch
//! any blobs a partial-clone client omitted from the planned new tips' immediate trees.
//! Only a real fetch emits the synthetic `fetch> filter <normalized>` / `fetch> done`
//! trace pair; ordinary non-promisor pushes stay config-only no-ops. `cmd_send_pack`
//! deliberately has no prefetch or `fetch> done` of its own.

use crate::cli_util::{prefetch_commit_tree_blobs, resolve_rev, CliError};
use crate::cmd::transport::{
    config_bool, current_branch_short, default_fetch_remote_name, default_push_remote_name,
    is_ancestor_in_odb, open_local_transfer_repo, preflight_receive_objects, protocol_from_config,
    short_ref_display, with_builtin_pack_command, BuiltinPackCommand, FsckMode, FsckSeverity,
    LocalTransferRepo, ObjectGraph, PacketTracer, TransferFsckPolicy,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_object::{ObjectId, ObjectKind};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Head, RefName, RefValue};
use rgit_transport::{
    connect_for_service, discover_repo_promisor, is_excluded_by_negative, map_ref_with_specs,
    parse_refspec, parse_url, push, rewrite_url_with_config, PushOptions, RefSpec, Remote, Service,
    Url,
};
use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead};

// ============================================================================
// 6. `push` and `send-pack` subcommands
// ============================================================================

#[derive(Clone, Debug)]
enum LeaseSpec {
    Default,
    Explicit {
        refname: String,
        expected: Option<String>,
    },
}

fn qualify_push_ref_for_lease(name: &str) -> String {
    if name.starts_with("refs/") {
        name.to_string()
    } else {
        format!("refs/heads/{}", name)
    }
}

/// Enforces Git's unqualified `<dst>` refspec DWIM check & advice (`t5505` #110–#111):
/// when pushing `<src>:<dst>` with an unqualified `<dst>` that does not unambiguously
/// match an existing remote ref, `<src>` must be a ref under `refs/heads/` or
/// `refs/tags/`; otherwise fail with Git's `error: The destination you ...` diagnostic
/// and conditional `advice.pushUnqualifiedRefName` hint.
fn validate_unqualified_push_dsts(
    repo: &Repo,
    refspecs: &[String],
    remote_refs: &HashMap<String, ObjectId>,
) -> Result<(), CliError> {
    let show_advice = config_bool(repo.config(), "advice.pushunqualifiedrefname", true);
    for raw in refspecs {
        let Ok(spec) = parse_refspec(raw) else {
            continue;
        };
        if spec.negative || spec.is_delete() || spec.wildcard || spec.dst.is_empty() {
            continue;
        }
        if spec.dst.starts_with("refs/") || spec.dst == "HEAD" {
            continue;
        }
        let head_cand = format!("refs/heads/{}", spec.dst);
        let tag_cand = format!("refs/tags/{}", spec.dst);
        let has_head = remote_refs.contains_key(&head_cand);
        let has_tag = remote_refs.contains_key(&tag_cand);
        if has_head ^ has_tag {
            continue;
        }

        // Check if `<src>` unambiguously resolves to a local ref under `refs/heads/` or `refs/tags/`.
        let src_is_branch_or_tag = if spec.src == "HEAD" {
            matches!(
                repo.refs().read_head()?,
                Head::Attached { refname, .. } if refname.starts_with("refs/heads/")
            )
        } else if spec.src.starts_with("refs/heads/") || spec.src.starts_with("refs/tags/") {
            repo.refs().resolve(&spec.src)?.is_some()
        } else if spec.src.starts_with("refs/") {
            false
        } else {
            let local_head = repo
                .refs()
                .resolve(&format!("refs/heads/{}", spec.src))?
                .is_some();
            let local_tag = repo
                .refs()
                .resolve(&format!("refs/tags/{}", spec.src))?
                .is_some();
            local_head || local_tag
        };

        if src_is_branch_or_tag {
            continue;
        }

        // Resolve `<src>` object kind (if resolvable) for tailored hint text.
        let src_oid = repo
            .refs()
            .resolve(&spec.src)?
            .or_else(|| resolve_rev(repo, &spec.src).ok());
        let Some(oid) = src_oid else {
            // Let downstream `push()` emit `src refspec '...' does not match any`.
            continue;
        };

        let mut msg = format!(
            "error: The destination you provided is not a full refname (i.e.,\n\
             starting with \"refs/\"). We tried to guess what you meant by:\n\
             \n\
             - Looking for a ref that matches '{}' on the remote side.\n\
             - Checking if the <src> being pushed ('{}')\n\
               is a ref in \"refs/{{heads,tags}}/\". If so we add a corresponding\n\
               refs/{{heads,tags}}/ prefix on the remote side.\n\
             \n\
             Neither worked, so we gave up. You must fully qualify the ref.",
            spec.dst, spec.src
        );

        if show_advice {
            if let Ok(Some(obj)) = repo.odb().read(&oid) {
                let hint = match obj.kind() {
                    ObjectKind::Commit => format!(
                        "\nhint: The <src> part of the refspec is a commit object.\n\
                         hint: Did you mean to create a new branch by pushing to\n\
                         hint: '{}:refs/heads/{}'?",
                        spec.src, spec.dst
                    ),
                    ObjectKind::Tag => format!(
                        "\nhint: The <src> part of the refspec is a tag object.\n\
                         hint: Did you mean to create a new tag by pushing to\n\
                         hint: '{}:refs/tags/{}'?",
                        spec.src, spec.dst
                    ),
                    ObjectKind::Tree => format!(
                        "\nhint: The <src> part of the refspec is a tree object.\n\
                         hint: Did you mean to tag a new tree by pushing to\n\
                         hint: '{}:refs/tags/{}'?",
                        spec.src, spec.dst
                    ),
                    ObjectKind::Blob => format!(
                        "\nhint: The <src> part of the refspec is a blob object.\n\
                         hint: Did you mean to tag a new blob by pushing to\n\
                         hint: '{}:refs/tags/{}'?",
                        spec.src, spec.dst
                    ),
                };
                msg.push_str(&hint);
            }
        }
        return Err(CliError::new(1, msg));
    }
    Ok(())
}

/// One source -> destination ref update derived from the final push refspec list, used for
/// strict receive preflight and porcelain source-ref reporting.
#[derive(Clone, Debug)]
struct PlannedPushSource {
    src: String,
    dst: String,
    new_oid: ObjectId,
}

fn is_full_hex_oid(text: &str) -> bool {
    text.len() == 40 && text.bytes().all(|b| b.is_ascii_hexdigit())
}

/// A single planned source -> destination update before transmit-time validation.
#[derive(Clone, Debug)]
struct PlannedPushUpdate {
    /// Display name of the source (full refname where known, else the user spelling/OID).
    src: String,
    /// Full source refname when the source is a local ref (used for `-u` and reflog checks).
    src_ref: Option<String>,
    dst: String,
    new_oid: ObjectId,
    old_oid: Option<ObjectId>,
    /// Force requested by the refspec itself (`+` prefix).
    refspec_force: bool,
    deletion: bool,
    /// True when a successful update should print `(forced update)`.
    forced_display: bool,
    /// Effective force (CLI `--force`, refspec `+`, or a matching lease) used on the wire.
    effective_force: bool,
    /// Per-ref rejection reason, if the update must not be transmitted.
    rejection: Option<String>,
}

/// Resolves a push source spelling to its full local ref name (when it is a ref) and OID.
/// A source that cannot be resolved is returned as a rejection reason rather than aborting
/// the whole batch, so other accepted refspecs can still be pushed (mixed success).
fn resolve_push_source(
    repo: &Repo,
    src: &str,
) -> Result<Result<(Option<String>, ObjectId), String>, CliError> {
    if src == "HEAD" {
        return match repo.refs().read_head()? {
            Head::Attached { refname, id } => Ok(Ok((Some(refname), id))),
            Head::Detached { id } => Ok(Ok((None, id))),
            Head::Unborn { .. } => Ok(Err(
                "src refspec HEAD does not match any (unborn branch)".to_string(),
            )),
        };
    }
    if src.starts_with("refs/") {
        if let Some(oid) = repo.refs().resolve(src)? {
            return Ok(Ok((Some(src.to_string()), oid)));
        }
        return Ok(Err(format!("src refspec '{}' does not match any", src)));
    }

    let mut matches: Vec<(String, ObjectId)> = Vec::new();
    for prefix in ["refs/heads/", "refs/tags/", "refs/remotes/"] {
        let candidate = format!("{}{}", prefix, src);
        if let Some(oid) = repo.refs().resolve(&candidate)? {
            matches.push((candidate, oid));
        }
    }
    match matches.len() {
        1 => {
            let (name, oid) = matches.remove(0);
            Ok(Ok((Some(name), oid)))
        }
        n if n > 1 => Ok(Err(format!(
            "src refspec '{}' matches more than one local ref",
            src
        ))),
        _ => {
            if is_full_hex_oid(src) {
                let oid = ObjectId::from_hex(src).map_err(CliError::from)?;
                if repo.odb().exists(&oid)? {
                    return Ok(Ok((None, oid)));
                }
            }
            Ok(Err(format!("src refspec '{}' does not match any", src)))
        }
    }
}

/// Resolves a deletion destination against the advertised remote refs, returning Git's
/// disambiguation diagnostics when the name is absent or ambiguous.
fn resolve_push_delete_target(
    dst: &str,
    remote_refs: &HashMap<String, ObjectId>,
) -> Result<String, String> {
    if dst.starts_with("refs/") {
        if remote_refs.contains_key(dst) {
            return Ok(dst.to_string());
        }
        return Err(format!(
            "unable to delete '{}': remote ref does not exist",
            dst
        ));
    }
    let head_cand = format!("refs/heads/{}", dst);
    let tag_cand = format!("refs/tags/{}", dst);
    let has_head = remote_refs.contains_key(&head_cand);
    let has_tag = remote_refs.contains_key(&tag_cand);
    match (has_head, has_tag) {
        (true, false) => Ok(head_cand),
        (false, true) => Ok(tag_cand),
        (true, true) => Err(format!(
            "dst refspec '{}' matches more than one remote ref",
            dst
        )),
        (false, false) => Err(format!(
            "unable to delete '{}': remote ref does not exist",
            dst
        )),
    }
}

/// Qualifies an unqualified push destination exactly like the transport library: prefer an
/// unambiguous existing remote ref, else infer the namespace from the local source ref.
fn qualify_push_dst_for_plan(dst: &str, src_ref: Option<&str>, remote_refs: &HashMap<String, ObjectId>) -> String {
    if dst.starts_with("refs/") {
        return dst.to_string();
    }
    let head_cand = format!("refs/heads/{}", dst);
    let tag_cand = format!("refs/tags/{}", dst);
    let has_head = remote_refs.contains_key(&head_cand);
    let has_tag = remote_refs.contains_key(&tag_cand);
    if has_head && !has_tag {
        return head_cand;
    }
    if has_tag && !has_head {
        return tag_cand;
    }
    if src_ref.is_some_and(|s| s.starts_with("refs/tags/")) {
        tag_cand
    } else {
        head_cand
    }
}

/// Expands the final push refspec list into concrete ref updates. Wildcards are expanded
/// against local refs (honouring negative refspecs) and duplicate destinations keep the
/// first occurrence, matching `send-pack` planning.
fn plan_push_updates_cli(
    repo: &Repo,
    refspecs: &[String],
    remote_refs: &HashMap<String, ObjectId>,
) -> Result<Vec<PlannedPushUpdate>, CliError> {
    let specs: Vec<RefSpec> = refspecs
        .iter()
        .map(|spec| parse_refspec(spec).map_err(CliError::from))
        .collect::<Result<_, _>>()?;

    let mut local_refs: Vec<(String, ObjectId)> = Vec::new();
    for entry in repo.refs().list("refs/")? {
        if matches!(entry.value(), RefValue::Symbolic(_)) {
            continue;
        }
        if let Some(oid) = repo.refs().resolve(entry.name().as_str())? {
            local_refs.push((entry.name().as_str().to_string(), oid));
        }
    }

    let mut out: Vec<PlannedPushUpdate> = Vec::new();
    let mut seen_dst: HashSet<String> = HashSet::new();

    let push_update = |out: &mut Vec<PlannedPushUpdate>,
                           seen_dst: &mut HashSet<String>,
                           update: PlannedPushUpdate| {
        if seen_dst.insert(update.dst.clone()) {
            out.push(update);
        }
    };

    for spec in &specs {
        if spec.negative {
            continue;
        }

        if spec.is_delete() {
            let resolved = resolve_push_delete_target(&spec.dst, remote_refs);
            let dst = match &resolved {
                Ok(dst) => dst.clone(),
                Err(_) => spec.dst.clone(),
            };
            let old_oid = remote_refs.get(&dst).copied();
            let rejection = match resolved {
                Ok(_) if old_oid.is_none() => Some("remote ref does not exist".to_string()),
                Ok(_) => None,
                Err(reason) => Some(reason),
            };
            push_update(
                &mut out,
                &mut seen_dst,
                PlannedPushUpdate {
                    src: String::new(),
                    src_ref: None,
                    dst,
                    new_oid: ObjectId::null(),
                    old_oid,
                    refspec_force: spec.force,
                    deletion: true,
                    forced_display: false,
                    effective_force: spec.force,
                    rejection,
                },
            );
            continue;
        }

        if spec.wildcard {
            for (name, oid) in &local_refs {
                if is_excluded_by_negative(&specs, name) {
                    continue;
                }
                let dst = if spec.dst.is_empty() {
                    if spec.matches_src(name) {
                        name.clone()
                    } else {
                        continue;
                    }
                } else {
                    let Some(dst) = spec.map(name) else {
                        continue;
                    };
                    dst
                };
                let old_oid = remote_refs.get(&dst).copied();
                push_update(
                    &mut out,
                    &mut seen_dst,
                    PlannedPushUpdate {
                        src: name.clone(),
                        src_ref: Some(name.clone()),
                        dst,
                        new_oid: *oid,
                        old_oid,
                        refspec_force: spec.force,
                        deletion: false,
                        forced_display: false,
                        effective_force: spec.force,
                        rejection: None,
                    },
                );
            }
            continue;
        }

        // Exact push refspec (`src` or `src:dst`).
        let (src_ref_opt, new_oid, src_rejection) = match resolve_push_source(repo, &spec.src)? {
            Ok((src_ref, oid)) => (src_ref, oid, None),
            Err(reason) => (None, ObjectId::null(), Some(reason)),
        };
        if let Some(src_ref) = &src_ref_opt {
            if is_excluded_by_negative(&specs, src_ref) {
                continue;
            }
        }

        let dst = if spec.dst.is_empty() {
            match &src_ref_opt {
                Some(full_ref) => full_ref.clone(),
                None => {
                    // Keep a diagnostic entry so the failure is visible without aborting
                    // other accepted refspecs in the same push.
                    let dst = spec.src.clone();
                    if seen_dst.insert(dst.clone()) {
                        out.push(PlannedPushUpdate {
                            src: spec.src.clone(),
                            src_ref: None,
                            dst,
                            new_oid: ObjectId::null(),
                            old_oid: None,
                            refspec_force: spec.force,
                            deletion: false,
                            forced_display: false,
                            effective_force: spec.force,
                            rejection: src_rejection
                                .or_else(|| Some(format!(
                                    "cannot infer destination ref for '{}'; specify '<src>:<dst>'",
                                    spec.src
                                ))),
                        });
                    }
                    continue;
                }
            }
        } else {
            qualify_push_dst_for_plan(&spec.dst, src_ref_opt.as_deref(), remote_refs)
        };

        let old_oid = remote_refs.get(&dst).copied();
        let src = src_ref_opt
            .clone()
            .unwrap_or_else(|| spec.src.clone());
        push_update(
            &mut out,
            &mut seen_dst,
            PlannedPushUpdate {
                src,
                src_ref: src_ref_opt,
                dst,
                new_oid,
                old_oid,
                refspec_force: spec.force,
                deletion: false,
                forced_display: false,
                effective_force: spec.force,
                rejection: src_rejection,
            },
        );
    }

    Ok(out)
}

/// Combines `-c key=value` entries from a parsed `--receive-pack` command with the
/// repository-level `-c` overrides supplied on the rgit command line.
fn combined_local_overrides(
    base: &[(String, Option<String>)],
    receive_cmd: Option<&BuiltinPackCommand>,
) -> Vec<(String, Option<String>)> {
    let mut out = base.to_vec();
    if let Some(cmd) = receive_cmd {
        for entry in &cmd.config {
            match entry.split_once('=') {
                Some((key, value)) if !key.is_empty() => {
                    out.push((key.to_string(), Some(value.to_string())));
                }
                _ if !entry.is_empty() => out.push((entry.clone(), None)),
                _ => {}
            }
        }
    }
    out
}

fn tracking_oid_for(
    repo: &Repo,
    tracking_specs: &[rgit_transport::RefSpec],
    dst: &str,
) -> Option<ObjectId> {
    let (tracking_ref, _) = map_ref_with_specs(tracking_specs, dst)?;
    repo.refs().resolve(&tracking_ref).ok().flatten()
}

/// True when the remote-tracking tip was integrated into the local branch, either as a
/// direct ancestor or as an ancestor of one of the branch's reflog entries (which is how
/// a local rewrite after `pull --rebase`/`rebase` still counts as "seen").
fn tracking_tip_integrated(repo: &Repo, branch: &str, tip: ObjectId) -> bool {
    if tip.is_null() {
        return true;
    }
    let Some(local) = repo.refs().resolve(branch).ok().flatten() else {
        return false;
    };
    if local == tip || is_ancestor_in_odb(repo.odb(), tip, local) {
        return true;
    }
    let Ok(entries) = repo.refs().reflog(branch) else {
        return false;
    };
    for entry in entries {
        let new_id = *entry.new_id();
        let old_id = *entry.old();
        if !new_id.is_null() && is_ancestor_in_odb(repo.odb(), tip, new_id) {
            return true;
        }
        if !old_id.is_null() && is_ancestor_in_odb(repo.odb(), tip, old_id) {
            return true;
        }
    }
    false
}

/// Collects object ids advertised by alternate object stores (`.have` lines) that are not
/// already covered by the destination's own ref advertisement, deduplicating repeated tips.
fn alternate_have_oids(display_url: &str, advertised: &HashSet<ObjectId>) -> Vec<ObjectId> {
    let Ok(Some(dest)) = open_local_transfer_repo(display_url, &[]) else {
        return Vec::new();
    };
    let alt_path = dest.paths.object_dir().join("info").join("alternates");
    let Ok(contents) = std::fs::read_to_string(&alt_path) else {
        return Vec::new();
    };
    let mut out: Vec<ObjectId> = Vec::new();
    let mut seen: HashSet<ObjectId> = advertised.iter().copied().collect();
    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let alt_objects = if std::path::Path::new(line).is_absolute() {
            std::path::PathBuf::from(line)
        } else {
            dest.paths.object_dir().join(line)
        };
        let Some(parent) = alt_objects.parent() else {
            continue;
        };
        let repo_root = if parent.file_name().and_then(|name| name.to_str()) == Some(".git") {
            parent.parent().unwrap_or(parent)
        } else {
            parent
        };
        let Ok(Some(source)) =
            open_local_transfer_repo(&repo_root.to_string_lossy(), &[])
        else {
            continue;
        };
        let mut refs = source.refs.list("refs/").unwrap_or_default();
        if let Some(head) = source.refs.resolve("HEAD").ok().flatten() {
            if seen.insert(head) {
                out.push(head);
            }
        }
        refs.sort_by(|a, b| a.name().as_str().cmp(b.name().as_str()));
        for entry in refs {
            let Ok(Some(oid)) = source.refs.resolve(entry.name().as_str()) else {
                continue;
            };
            if !oid.is_null() && seen.insert(oid) {
                out.push(oid);
            }
        }
    }
    out
}

fn emit_push_advertisement_trace(
    tracer: &mut PacketTracer,
    remote_refs: &[rgit_transport::RemoteRef],
    have_oids: &[ObjectId],
) {
    if !tracer.is_enabled() {
        return;
    }
    for remote_ref in remote_refs {
        if remote_ref.id.is_null() {
            continue;
        }
        tracer.packet(
            "push<",
            format!("{} {}", remote_ref.id.to_hex(), remote_ref.name).as_bytes(),
        );
    }
    for oid in have_oids {
        tracer.packet("push<", format!("{} .have", oid.to_hex()).as_bytes());
    }
    tracer.packet_marker("push<", "0000");
}

/// Connects to a push destination's receive-pack advertisement, returns its refs, and emits
/// the client-side `push<` packet trace (refs plus deduplicated alternate `.have` tips).
fn capture_push_advertisement(
    display_url: &str,
    protocol: Option<rgit_transport::ProtocolVersion>,
    tracer: &mut PacketTracer,
) -> Vec<rgit_transport::RemoteRef> {
    let mut refs = Vec::new();
    if let Ok(parsed) = parse_url(display_url) {
        if let Ok(mut tr) = connect_for_service(&parsed, Service::ReceivePack, protocol) {
            if let Ok(rrefs) = tr.refs() {
                refs = rrefs;
            }
        }
    }
    if tracer.is_enabled() {
        let advertised: HashSet<ObjectId> = refs
            .iter()
            .flat_map(|r| std::iter::once(r.id).chain(r.peeled))
            .filter(|oid| !oid.is_null())
            .collect();
        let have_oids = alternate_have_oids(display_url, &advertised);
        emit_push_advertisement_trace(tracer, &refs, &have_oids);
    }
    refs
}

/// Minimal `gc --auto` maintenance performed on a local push destination: when the pack
/// count exceeds `gc.autoPackLimit`, prune stale `objects/tmp_*` temporary files older
/// than the standard two-week grace period.
fn maybe_auto_gc(dest: &LocalTransferRepo) {
    let limit = dest
        .config
        .get("gc.autopacklimit")
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(50);
    let objects_dir = dest.paths.object_dir();
    let pack_count = std::fs::read_dir(objects_dir.join("pack"))
        .map(|entries| {
            entries
                .flatten()
                .filter(|entry| entry.file_name().to_string_lossy().ends_with(".pack"))
                .count()
        })
        .unwrap_or(0);
    if pack_count <= limit {
        return;
    }
    let now = std::time::SystemTime::now();
    let grace = std::time::Duration::from_secs(14 * 24 * 60 * 60);
    let Ok(entries) = std::fs::read_dir(&objects_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("tmp_") {
            continue;
        }
        let expired = entry
            .metadata()
            .and_then(|meta| meta.modified())
            .ok()
            .and_then(|modified| now.duration_since(modified).ok())
            .is_some_and(|age| age > grace);
        if expired {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// True when `receive.denyDeleteCurrent` permits deleting the checked-out branch.
/// Upstream refuses by default, while `warn`, `ignore`, and `false` allow the deletion.
fn deny_delete_current_allows(dest: &LocalTransferRepo) -> bool {
    match dest.config.get("receive.denydeletecurrent") {
        Some(value) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "false" | "no" | "off" | "0" | "ignore" | "warn"
        ),
        None => false,
    }
}

/// Returns the checked-out branch of a local non-bare destination when deleting it is
/// prohibited by `receive.denyDeleteCurrent` (default: refuse).
fn deny_delete_current_branch(dest: &LocalTransferRepo) -> Option<String> {
    if dest.paths.is_bare() || deny_delete_current_allows(dest) {
        return None;
    }
    match dest.refs.read_head().ok()? {
        Head::Attached { refname, .. } => Some(refname),
        _ => None,
    }
}

/// Strict receive state retained across the library push so a warning-only structural defect
/// that the pack enumerator cannot serialize (`badFilemode`) can still complete locally.
struct StrictReceiveState {
    dest: LocalTransferRepo,
    graph: ObjectGraph,
    has_bad_filemode_warning: bool,
}

/// Copies a preflighted reachable graph into a local destination and applies the same ref
/// updates. Used only when strict receive policy accepts every issue as a warning but the
/// library's conservative pack enumerator rejects a structurally odd (yet warning-only) object.
fn install_local_receive_objects(
    source_odb: &Odb,
    dest: &LocalTransferRepo,
    graph: &ObjectGraph,
    updates: &[PlannedPushSource],
) -> Result<Vec<(String, String)>, CliError> {
    for (oid, kind) in &graph.objects {
        if rgit_transport::is_empty_tree_oid(oid) || dest.odb.exists(oid)? {
            continue;
        }
        let object = source_odb.read(oid)?.ok_or_else(|| {
            CliError::fatal(format!("unable to read {}", oid))
        })?;
        dest.odb.write(*kind, object.data())?;
    }
    for update in updates {
        if !update.dst.starts_with("refs/") {
            continue;
        }
        let name = RefName::new(&update.dst).map_err(|e| CliError::fatal(e.to_string()))?;
        dest.refs
            .update_no_deref(&name, &update.new_oid, None, Some("push"))?;
    }
    Ok(updates
        .iter()
        .map(|update| (update.dst.clone(), "ok".to_string()))
        .collect())
}

pub(crate) fn cmd_push(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;

    let mut push_all = false;
    let mut mirror = false;
    let mut tags = false;
    let mut follow_tags = false;
    let mut delete = false;
    let mut force = false;
    let mut lease_specs: Vec<LeaseSpec> = Vec::new();
    let mut force_if_includes_opt: Option<bool> = None;
    let mut dry_run = false;
    let mut porcelain = false;
    let mut set_upstream = false;
    let mut prune = false;
    let mut _atomic = false;
    let mut _no_verify = false;
    let mut quiet = false;
    let mut _verbose = false;
    let mut receive_pack_exec: Option<String> = None;
    let mut repo_opt: Option<String> = None;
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
                "--all" | "--branches" => {
                    push_all = true;
                    i += 1;
                    continue;
                }
                "--mirror" => {
                    mirror = true;
                    i += 1;
                    continue;
                }
                "--tags" => {
                    tags = true;
                    i += 1;
                    continue;
                }
                "--follow-tags" => {
                    follow_tags = true;
                    i += 1;
                    continue;
                }
                "--no-follow-tags" => {
                    follow_tags = false;
                    i += 1;
                    continue;
                }
                "-d" | "--delete" => {
                    delete = true;
                    i += 1;
                    continue;
                }
                "-f" | "--force" => {
                    force = true;
                    i += 1;
                    continue;
                }
                "--force-with-lease" => {
                    lease_specs.push(LeaseSpec::Default);
                    i += 1;
                    continue;
                }
                "--no-force-with-lease" => {
                    lease_specs.clear();
                    i += 1;
                    continue;
                }
                "--force-if-includes" => {
                    force_if_includes_opt = Some(true);
                    i += 1;
                    continue;
                }
                "--no-force-if-includes" => {
                    force_if_includes_opt = Some(false);
                    i += 1;
                    continue;
                }
                "-n" | "--dry-run" => {
                    dry_run = true;
                    i += 1;
                    continue;
                }
                "--porcelain" => {
                    porcelain = true;
                    i += 1;
                    continue;
                }
                "-u" | "--set-upstream" => {
                    set_upstream = true;
                    i += 1;
                    continue;
                }
                "--prune" => {
                    prune = true;
                    i += 1;
                    continue;
                }
                "--atomic" => {
                    _atomic = true;
                    i += 1;
                    continue;
                }
                "--no-atomic" => {
                    _atomic = false;
                    i += 1;
                    continue;
                }
                "--no-verify" => {
                    _no_verify = true;
                    i += 1;
                    continue;
                }
                "--verify" => {
                    _no_verify = false;
                    i += 1;
                    continue;
                }
                "-q" | "--quiet" => {
                    quiet = true;
                    i += 1;
                    continue;
                }
                "-v" | "--verbose" => {
                    _verbose = true;
                    i += 1;
                    continue;
                }
                "--progress" | "--no-progress" | "--thin" | "--no-thin" | "--signed"
                | "--no-signed" | "-4" | "--ipv4" | "-6" | "--ipv6" | "--no-recurse-submodules" => {
                    i += 1;
                    continue;
                }
                "--receive-pack" | "--exec" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| {
                        CliError::usage("option '--receive-pack' requires a value")
                    })?;
                    receive_pack_exec = Some(v.clone());
                    i += 1;
                    continue;
                }
                "--repo" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--repo' requires a value"))?;
                    repo_opt = Some(v.clone());
                    i += 1;
                    continue;
                }
                "-o" | "--push-option" | "--recurse-submodules" => {
                    i += 2;
                    continue;
                }
                other if other.starts_with("--force-with-lease=") => {
                    let val = &other["--force-with-lease=".len()..];
                    if let Some((r, exp)) = val.split_once(':') {
                        lease_specs.push(LeaseSpec::Explicit {
                            refname: qualify_push_ref_for_lease(r),
                            expected: Some(exp.to_string()),
                        });
                    } else if !val.is_empty() {
                        lease_specs.push(LeaseSpec::Explicit {
                            refname: qualify_push_ref_for_lease(val),
                            expected: None,
                        });
                    } else {
                        lease_specs.push(LeaseSpec::Default);
                    }
                    i += 1;
                    continue;
                }
                other if other.starts_with("--receive-pack=") => {
                    receive_pack_exec = Some(other["--receive-pack=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--exec=") => {
                    receive_pack_exec = Some(other["--exec=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--repo=") => {
                    repo_opt = Some(other["--repo=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other
                    if other.starts_with("--push-option=")
                        || other.starts_with("--signed=")
                        || other.starts_with("--recurse-submodules=") =>
                {
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for push",
                        other
                    )));
                }
                _ => {}
            }
        }
        positional.push(arg.to_string());
        i += 1;
    }

    if push_all && mirror {
        return Err(CliError::fatal("--all and --mirror are incompatible"));
    }
    if delete && (push_all || mirror) {
        return Err(CliError::fatal("--delete cannot be combined with --all or --mirror"));
    }

    let (remote_name, mut refspecs): (String, Vec<String>) = if let Some(first) = positional.first()
    {
        (first.clone(), positional[1..].to_vec())
    } else if let Some(r) = repo_opt {
        (r, Vec::new())
    } else {
        let def = default_push_remote_name(
            repo.refs(),
            repo.config(),
            Some(repo.paths().common_dir()),
        )
        .ok_or_else(|| {
            CliError::fatal("No configured push destination.")
        })?;
        (def, Vec::new())
    };

    if push_all && !refspecs.is_empty() {
        return Err(CliError::fatal(
            "--all can't be combined with refspecs",
        ));
    }
    if mirror && !refspecs.is_empty() {
        return Err(CliError::fatal(
            "--mirror can't be combined with refspecs",
        ));
    }

    // Resolve remote URL and snapshot remote refs for reporting / `--prune` / explicit lease checks.
    let configured_remote = Remote::from_config(repo.config(), &remote_name)?;
    let display_url = configured_remote
        .as_ref()
        .and_then(|r| r.effective_push_url(repo.config()))
        .unwrap_or_else(|| rewrite_url_with_config(&remote_name, repo.config(), true));

    let receive_pack_cmd = match receive_pack_exec.as_deref() {
        Some(cmd) => Some(BuiltinPackCommand::parse(cmd)?),
        None => None,
    };
    let local_overrides =
        combined_local_overrides(&opts.config_overrides, receive_pack_cmd.as_ref());
    let mut tracer = PacketTracer::from_env();

    let proto = protocol_from_config(repo.config());
    // Capture the receive-pack advertisement once for ref planning and client packet tracing.
    let before_remote_refs = capture_push_advertisement(&display_url, proto, &mut tracer);
    let before_remote_map: HashMap<String, ObjectId> = before_remote_refs
        .iter()
        .filter(|r| !r.id.is_null())
        .map(|r| (r.name.clone(), r.id))
        .collect();

    // If no explicit refspecs were provided and `remote.<name>.push` contains matching
    // refspec `:` / `+:` (possibly alongside negative refspecs), pull those into `refspecs`
    // so matching + negative filtering runs uniformly (`t5582`).
    if refspecs.is_empty() && !push_all && !mirror && !delete {
        if let Some(ref rem) = configured_remote {
            if rem.push.iter().any(|s| s == ":" || s == "+:") {
                refspecs = rem.push.clone();
            }
        }
    }

    // Expand matching refspec `:` or `+:` (push all local `refs/heads/*` that exist on remote),
    // honoring any negative refspecs (`^...`) in the same refspec list (`t5582`).
    if !delete && !mirror && refspecs.iter().any(|s| s == ":" || s == "+:") {
        let neg_specs: Vec<_> = refspecs
            .iter()
            .filter_map(|s| parse_refspec(s).ok())
            .filter(|sp| sp.negative)
            .collect();
        let has_negatives = !neg_specs.is_empty();
        let mut expanded = Vec::new();
        for s in refspecs {
            if s == ":" || s == "+:" {
                let prefix = if s.starts_with('+') { "+" } else { "" };
                let mut local_heads: Vec<String> = repo
                    .refs()
                    .list("refs/heads/")?
                    .into_iter()
                    .filter(|e| !matches!(e.value(), RefValue::Symbolic(_)))
                    .map(|e| e.name().as_str().to_string())
                    .collect();
                local_heads.sort();
                for name in local_heads {
                    if is_excluded_by_negative(&neg_specs, &name) {
                        continue;
                    }
                    if before_remote_map.contains_key(&name) {
                        expanded.push(format!("{}{}:{}", prefix, name, name));
                    }
                }
            } else if !s.starts_with('^') {
                expanded.push(s);
            }
        }
        if expanded.is_empty() {
            if has_negatives {
                if !quiet {
                    eprintln!("Everything up-to-date");
                }
                return Ok(0);
            }
            return Err(CliError::new(
                1,
                "error: No refs in common and none specified; doing nothing.\nPerhaps you should specify a branch.",
            ));
        }
        refspecs = expanded;
    }

    // Expand `--all` into local `refs/heads/*` refspecs.
    if push_all {
        for entry in repo.refs().list("refs/heads/")? {
            if matches!(entry.value(), RefValue::Symbolic(_)) {
                continue;
            }
            let name = entry.name().as_str();
            refspecs.push(format!("{}:{}", name, name));
        }
    }

    // Enforce Git 2.39.5 `push.default` semantics when no explicit refspecs / `--all` /
    // `--mirror` / `--tags` and no configured `remote.<name>.push` refspecs exist.
    let remote_has_mirror = configured_remote.as_ref().is_some_and(|r| r.mirror);
    let remote_has_push_specs = configured_remote
        .as_ref()
        .is_some_and(|r| !r.push.is_empty());
    if refspecs.is_empty() && !push_all && !mirror && !remote_has_mirror && !tags && !delete && !remote_has_push_specs {
        let push_default = repo
            .config()
            .get("push.default")
            .unwrap_or_else(|| "simple".to_string())
            .to_ascii_lowercase();
        let auto_setup = config_bool(repo.config(), "push.autosetupremote", false);

        match push_default.as_str() {
            "nothing" => {
                return Err(CliError::fatal(
                    "You didn't specify any refspecs to push, and push.default is \"nothing\".",
                ));
            }
            "matching" => {
                let mut matched = Vec::new();
                for entry in repo.refs().list("refs/heads/")? {
                    let name = entry.name().as_str();
                    if before_remote_map.contains_key(name) {
                        matched.push(format!("{}:{}", name, name));
                    }
                }
                if matched.is_empty() {
                    return Err(CliError::new(
                        1,
                        "error: No refs in common and none specified; doing nothing.\nPerhaps you should specify a branch.",
                    ));
                }
                refspecs = matched;
            }
            "current" => {
                let cur = current_branch_short(repo.refs()).ok_or_else(|| {
                    CliError::fatal("You are not currently on a branch.")
                })?;
                let full = format!("refs/heads/{}", cur);
                refspecs.push(format!("{}:{}", full, full));
            }
            "upstream" | "tracking" => {
                let cur = current_branch_short(repo.refs()).ok_or_else(|| {
                    CliError::fatal("You are not currently on a branch.")
                })?;
                let br_remote = repo.config().get(&format!("branch.{}.remote", cur));
                let br_merge = repo.config().get(&format!("branch.{}.merge", cur));
                if let Some(ref upstream_ref) = br_merge {
                    if let Some(ref br_rem) = br_remote {
                        if br_rem != &remote_name {
                            return Err(CliError::fatal(format!(
                                "You are pushing to remote '{}', which is not the upstream of your current branch '{}', without telling me what to push.",
                                remote_name, cur
                            )));
                        }
                    }
                    let dst = if upstream_ref.starts_with("refs/") {
                        upstream_ref.clone()
                    } else {
                        format!("refs/heads/{}", upstream_ref)
                    };
                    refspecs.push(format!("refs/heads/{}:{}", cur, dst));
                } else if auto_setup {
                    refspecs.push(format!("refs/heads/{}:refs/heads/{}", cur, cur));
                    set_upstream = true;
                } else {
                    return Err(CliError::fatal(format!(
                        "The current branch {} has no upstream branch.",
                        cur
                    )));
                }
            }
            "simple" => {
                let cur = current_branch_short(repo.refs()).ok_or_else(|| {
                    CliError::fatal("You are not currently on a branch.")
                })?;
                let br_remote = repo.config().get(&format!("branch.{}.remote", cur));
                let br_merge = repo.config().get(&format!("branch.{}.merge", cur));
                let is_triangular = match br_remote.as_deref() {
                    Some(br_rem) => br_rem != remote_name.as_str(),
                    None => {
                        let fetch_def = default_fetch_remote_name(
                            repo.refs(),
                            repo.config(),
                            Some(repo.paths().common_dir()),
                        );
                        fetch_def.as_deref().is_some_and(|f| f != remote_name.as_str())
                    }
                };
                if is_triangular {
                    refspecs.push(format!("refs/heads/{}:refs/heads/{}", cur, cur));
                } else if let Some(ref upstream_ref) = br_merge {
                    let expected = format!("refs/heads/{}", cur);
                    let qualified = if upstream_ref.starts_with("refs/") {
                        upstream_ref.clone()
                    } else {
                        format!("refs/heads/{}", upstream_ref)
                    };
                    if qualified != expected {
                        return Err(CliError::fatal(format!(
                            "The upstream branch of your current branch does not match the name of your current branch."
                        )));
                    }
                    refspecs.push(format!("{}:{}", expected, expected));
                } else if auto_setup {
                    refspecs.push(format!("refs/heads/{}:refs/heads/{}", cur, cur));
                    set_upstream = true;
                } else {
                    return Err(CliError::fatal(format!(
                        "The current branch {} has no upstream branch.",
                        cur
                    )));
                }
            }
            _ => {}
        }
    }

    // Handle `--prune`: delete remote branches absent locally, honoring explicit refspecs
    // and negative destination refspecs (`t5582`).
    if prune && !mirror && !delete {
        let local_refs_set: HashSet<String> = repo
            .refs()
            .list("refs/")?
            .into_iter()
            .filter(|e| !matches!(e.value(), RefValue::Symbolic(_)))
            .map(|e| e.name().as_str().to_string())
            .collect();
        let mut remote_keys: Vec<&String> = before_remote_map.keys().collect();
        remote_keys.sort();

        if push_all || refspecs.is_empty() {
            if refspecs.is_empty() {
                let mut local_heads: Vec<&String> = local_refs_set
                    .iter()
                    .filter(|r| r.starts_with("refs/heads/"))
                    .collect();
                local_heads.sort();
                for h in local_heads {
                    refspecs.push(format!("{}:{}", h, h));
                }
            }
            for rname in remote_keys {
                if rname.starts_with("refs/heads/") && !local_refs_set.contains(rname) {
                    refspecs.push(format!(":{}", rname));
                }
            }
        } else {
            let parsed_specs: Vec<_> = refspecs
                .iter()
                .filter_map(|s| parse_refspec(s).ok())
                .collect();
            let mut to_prune = Vec::new();
            for rname in remote_keys {
                if is_excluded_by_negative(&parsed_specs, rname) {
                    continue;
                }
                for sp in &parsed_specs {
                    if sp.negative || sp.is_delete() {
                        continue;
                    }
                    // For explicit push refspecs like `refs/heads/prune/*` (no `:dst`),
                    // destination pattern equals `src`.
                    let mapped_src = if sp.dst.is_empty() {
                        if sp.matches_src(rname) {
                            Some(rname.clone())
                        } else {
                            None
                        }
                    } else {
                        sp.map_reverse(rname)
                    };
                    if let Some(src_ref) = mapped_src {
                        if !local_refs_set.contains(&src_ref) {
                            to_prune.push(format!(":{}", rname));
                        }
                        break;
                    }
                }
            }
            refspecs.extend(to_prune);
        }
    }

    // Handle `--follow-tags` (or `push.followTags = true`): push annotated tags reachable from
    // local commits not already present on the remote.
    let eff_follow_tags = follow_tags || config_bool(repo.config(), "push.followtags", false);
    if eff_follow_tags && !tags && !mirror && !delete {
        for entry in repo.refs().list("refs/tags/")? {
            let tname = entry.name().as_str();
            if before_remote_map.contains_key(tname) {
                continue;
            }
            let Some(oid) = repo.refs().resolve(tname)? else {
                continue;
            };
            // Only annotated tags qualify for `--follow-tags`.
            if let Ok(Some(obj)) = repo.odb().read(&oid) {
                if obj.kind() == ObjectKind::Tag {
                    refspecs.push(format!("{}:{}", tname, tname));
                }
            }
        }
    }

    if !delete && !mirror {
        validate_unqualified_push_dsts(&repo, &refspecs, &before_remote_map)?;
    }

    // Build the exact set of updates to plan. Mirror/tags configuration is expanded here so
    // every ref can be validated and rejected independently (partial success).
    let effective_mirror = mirror || configured_remote.as_ref().is_some_and(|r| r.mirror);
    if effective_mirror && !refspecs.is_empty() {
        return Err(CliError::fatal(
            "--mirror cannot be combined with explicit refspecs",
        ));
    }
    let mut plan_specs = refspecs.clone();
    if plan_specs.is_empty() && !push_all && !effective_mirror && !delete && !tags {
        if let Some(rem) = &configured_remote {
            if !rem.push.is_empty() {
                plan_specs = rem.push.clone();
            }
        }
    }
    if effective_mirror {
        plan_specs.clear();
        let mut local_names: HashSet<String> = HashSet::new();
        for entry in repo.refs().list("refs/")? {
            if matches!(entry.value(), RefValue::Symbolic(_)) {
                continue;
            }
            let name = entry.name().as_str().to_string();
            local_names.insert(name.clone());
            plan_specs.push(format!("+{}:{}", name, name));
        }
        let mut remote_keys: Vec<&String> = before_remote_map.keys().collect();
        remote_keys.sort();
        for rname in remote_keys {
            if rname.starts_with("refs/") && !local_names.contains(rname) {
                plan_specs.push(format!(":{}", rname));
            }
        }
    }
    if delete {
        let mut delete_specs = Vec::new();
        for raw in &plan_specs {
            if let Some(rest) = raw.strip_prefix(':') {
                delete_specs.push(format!(":{}", rest));
            } else if raw.starts_with('+') {
                delete_specs.push(raw.clone());
            } else {
                delete_specs.push(format!(":{}", raw));
            }
        }
        plan_specs = delete_specs;
    }
    if tags && !effective_mirror {
        for entry in repo.refs().list("refs/tags/")? {
            if matches!(entry.value(), RefValue::Symbolic(_)) {
                continue;
            }
            let name = entry.name().as_str();
            plan_specs.push(format!("{}:{}", name, name));
        }
    }

    let mut updates = plan_push_updates_cli(&repo, &plan_specs, &before_remote_map)?;

    // A local non-bare destination refuses deleting its checked-out branch by default,
    // independently of `receive.denyCurrentBranch=warn` (`t5400`).
    if !dry_run {
        if let Some(dest) = open_local_transfer_repo(&display_url, &local_overrides)? {
            if let Some(branch) = deny_delete_current_branch(&dest) {
                for update in &mut updates {
                    if update.deletion
                        && update.rejection.is_none()
                        && update.dst == branch
                    {
                        update.rejection =
                            Some("deletion of the current branch prohibited".to_string());
                    }
                }
            }
        }
    }

    let tracking_specs: Vec<RefSpec> = match &configured_remote {
        Some(rem) => rem.fetch_specs().map_err(CliError::from)?,
        None => Vec::new(),
    };

    // Lease / fast-forward / tag validation is performed per ref so rejected refs can be
    // omitted from the wire while accepted refs still reach the server.
    let use_default_lease = !force && lease_specs.iter().any(|ls| matches!(ls, LeaseSpec::Default));
    let config_fi = config_bool(repo.config(), "push.useforceifincludes", false);
    let force_if_includes_enabled = !force && force_if_includes_opt.unwrap_or(config_fi);

    for update in &mut updates {
        if update.rejection.is_some() {
            continue;
        }
        let old_oid = update.old_oid.unwrap_or_else(ObjectId::null);
        let mut lease_covered = false;

        if !force {
            if use_default_lease {
                let expected = tracking_oid_for(&repo, &tracking_specs, &update.dst)
                    .unwrap_or_else(ObjectId::null);
                if expected != old_oid {
                    update.rejection = Some("stale info".to_string());
                    continue;
                }
                lease_covered = true;
            }
            for lease in &lease_specs {
                let LeaseSpec::Explicit { refname, expected } = lease else {
                    continue;
                };
                if refname != &update.dst {
                    continue;
                }
                lease_covered = true;
                match expected {
                    Some(exp) if exp.is_empty() => {
                        if !old_oid.is_null() {
                            update.rejection = Some("stale info".to_string());
                        }
                    }
                    Some(exp) => {
                        let exp_oid = resolve_rev(&repo, exp)?;
                        if old_oid != exp_oid {
                            update.rejection = Some("stale info".to_string());
                        }
                    }
                    None => {
                        let expected_oid =
                            tracking_oid_for(&repo, &tracking_specs, &update.dst)
                                .unwrap_or_else(ObjectId::null);
                        if old_oid != expected_oid {
                            update.rejection = Some("stale info".to_string());
                        }
                    }
                }
                if update.rejection.is_some() {
                    break;
                }
            }
        }
        if update.rejection.is_some() {
            continue;
        }

        let is_noop = !update.deletion && update.old_oid == Some(update.new_oid);
        let effective_force = force || update.refspec_force || lease_covered;
        if !is_noop && !update.deletion && !update.new_oid.is_null() && !old_oid.is_null()
            && !effective_force
        {
            if update.dst.starts_with("refs/tags/") {
                update.rejection = Some("already exists".to_string());
                continue;
            }
            let is_ff = repo.odb().exists(&old_oid)?
                && is_ancestor_in_odb(repo.odb(), old_oid, update.new_oid);
            if !is_ff {
                update.rejection = Some("non-fast-forward".to_string());
                continue;
            }
        }

        let non_ff = !update.deletion
            && !old_oid.is_null()
            && !update.new_oid.is_null()
            && !(repo.odb().exists(&old_oid)?
                && is_ancestor_in_odb(repo.odb(), old_oid, update.new_oid));
        update.effective_force = effective_force;
        update.forced_display = force || update.refspec_force || (lease_covered && non_ff);
    }

    // `--force-if-includes` / `push.useForceIfIncludes`: if a protected tracking tip was not
    // integrated into the local branch, reject the entire push *before* transmission.
    if force_if_includes_enabled {
        let mut fi_failures: Vec<usize> = Vec::new();
        for (idx, update) in updates.iter().enumerate() {
            if update.rejection.is_some() || update.deletion {
                continue;
            }
            // Explicit `<refname>:<expect>` leases opt out of `--force-if-includes`.
            if lease_specs.iter().any(|ls| {
                matches!(ls, LeaseSpec::Explicit { refname, expected: Some(_) } if refname == &update.dst)
            }) {
                continue;
            }
            let covered = use_default_lease
                || lease_specs.iter().any(|ls| {
                    matches!(ls, LeaseSpec::Explicit { refname, expected: None } if refname == &update.dst)
                });
            if !covered {
                continue;
            }
            let Some(src_ref) = update.src_ref.as_deref() else {
                continue;
            };
            if !src_ref.starts_with("refs/heads/") {
                continue;
            }
            if let Some(tip) = tracking_oid_for(&repo, &tracking_specs, &update.dst) {
                if !tracking_tip_integrated(&repo, src_ref, tip) {
                    fi_failures.push(idx);
                }
            }
        }
        if !fi_failures.is_empty() {
            if !quiet {
                eprintln!("To {}", display_url);
                for idx in &fi_failures {
                    let update = &updates[*idx];
                    eprintln!(
                        " ! [rejected]        {} -> {} (remote ref updated since checkout)",
                        short_ref_display(&update.src),
                        short_ref_display(&update.dst)
                    );
                }
            }
            return Ok(1);
        }
    }

    let planned_sources: Vec<PlannedPushSource> = updates
        .iter()
        .filter(|update| update.rejection.is_none() && !update.new_oid.is_null())
        .map(|update| PlannedPushSource {
            src: update.src.clone(),
            dst: update.dst.clone(),
            new_oid: update.new_oid,
        })
        .collect();

    // A partial-clone client may have omitted blobs that the push pack must contain. Prefetch
    // every missing blob reachable from the planned new tips in one batch before transmission
    // so the outgoing pack is complete. `prefetch_commit_tree_blobs` owns promisor discovery,
    // peels each tip to its immediate tree (never its parents), applies the configured
    // `partialclonefilter` inside the shared promisor batch fetch, and returns `true` only
    // when a real fetch ran. Ordinary non-promisor repositories stop at a config lookup.
    // Emit Git's synthetic trace pair only for that real fetch (`t5300.47`): the filter line
    // goes through the shared `PacketTracer::packet_filter` (the same formatter as clone and
    // fetch, which normalizes through `rgit_transport::filter`), and `fetch> done` is emitted
    // exactly once for the one real batch prefetch.
    if !dry_run {
        let mut prefetch_tips: Vec<ObjectId> = Vec::new();
        for update in &planned_sources {
            if !prefetch_tips.contains(&update.new_oid) {
                prefetch_tips.push(update.new_oid);
            }
        }
        if prefetch_commit_tree_blobs(&repo, &prefetch_tips)? {
            if let Some(promisor) = discover_repo_promisor(repo.paths())? {
                if let Some(filter) = promisor.partial_clone_filter.as_ref() {
                    tracer.packet_filter(&filter.normalized());
                }
            }
            tracer.packet("fetch>", b"done\n");
        }
    }

    // Local pushes bypass `cmd_receive_pack`, so load the destination's receive fsck policy
    // here before the library push and reject policy errors without touching destination refs.
    let mut strict_receive: Option<StrictReceiveState> = None;
    if !dry_run {
        if let Some(dest) = open_local_transfer_repo(&display_url, &local_overrides)? {
            let policy =
                TransferFsckPolicy::load(&dest.config, FsckMode::Receive, dest.paths.git_dir())?;
            if policy.is_active() {
                let mut roots: Vec<ObjectId> = Vec::new();
                for update in &planned_sources {
                    if !update.new_oid.is_null() && !roots.contains(&update.new_oid) {
                        roots.push(update.new_oid);
                    }
                }
                if !roots.is_empty() {
                    let preflight = {
                        let mut stderr = io::stderr().lock();
                        preflight_receive_objects(&policy, repo.odb(), &roots, &mut stderr)?
                    };
                    let graph = preflight.graph;
                    if preflight.has_error {
                        if porcelain {
                            println!("To {}", display_url);
                            let mut printed: HashSet<&str> = HashSet::new();
                            for update in &planned_sources {
                                if printed.insert(update.dst.as_str()) {
                                    println!(
                                        "!\t{}:{}\t[remote rejected] (unpacker error)",
                                        update.src, update.dst
                                    );
                                }
                            }
                        } else {
                            eprintln!("To {}", display_url);
                            let mut printed: HashSet<&str> = HashSet::new();
                            for update in &planned_sources {
                                if printed.insert(update.dst.as_str()) {
                                    eprintln!(
                                        " ! [remote rejected] {} -> {} (unpacker error)",
                                        short_ref_display(&update.src),
                                        short_ref_display(&update.dst)
                                    );
                                }
                            }
                        }
                        return Ok(1);
                    }
                    let has_bad_filemode_warning = graph.issues.iter().any(|issue| {
                        issue.msg_id.as_deref() == Some("badfilemode")
                            && policy.effective_severity(issue) == FsckSeverity::Warn
                    });
                    if has_bad_filemode_warning {
                        strict_receive = Some(StrictReceiveState {
                            dest,
                            graph,
                            has_bad_filemode_warning,
                        });
                    }
                }
            }
        }
    }

    // Encode effective force per refspec (`+`) and hand an already validated batch to the
    // library with all global force/lease switches disabled.
    let mut wire_refspecs: Vec<String> = Vec::new();
    for update in &updates {
        if update.rejection.is_some() {
            continue;
        }
        if update.deletion {
            wire_refspecs.push(format!(":{}", update.dst));
        } else {
            let wire_src = update
                .src_ref
                .clone()
                .unwrap_or_else(|| update.src.clone());
            if wire_src.is_empty() {
                continue;
            }
            let prefix = if update.effective_force { "+" } else { "" };
            wire_refspecs.push(format!("{}{}:{}", prefix, wire_src, update.dst));
        }
    }

    // A configured `remote.<name>.mirror` cannot be combined with explicit refspecs in the
    // transport library. When every mirror update validated cleanly, delegate the whole
    // mirror plan; otherwise fall back to the URL (which has no mirror flag) so accepted
    // refspecs can still be transmitted independently.
    let delegate_mirror =
        effective_mirror && updates.iter().all(|update| update.rejection.is_none());
    let library_remote = if effective_mirror && !delegate_mirror {
        display_url.as_str()
    } else {
        remote_name.as_str()
    };

    let popts = PushOptions {
        refspecs: if delegate_mirror {
            Vec::new()
        } else {
            wire_refspecs.clone()
        },
        force: false,
        delete: false,
        tags: false,
        mirror: delegate_mirror,
        force_with_lease: false,
        dry_run,
        set_upstream,
        protocol: proto,
    };

    let local_push = matches!(
        parse_url(&display_url),
        Ok(Url::Local { .. }) | Ok(Url::File { .. })
    );
    let receive_override = if local_push {
        receive_pack_cmd.as_ref()
    } else {
        None
    };

    let statuses = if wire_refspecs.is_empty() && !delegate_mirror {
        Vec::new()
    } else {
        match with_builtin_pack_command(receive_override, || {
            push(
                repo.paths(),
                repo.odb(),
                repo.refs(),
                repo.config(),
                library_remote,
                &popts,
            )
        }) {
            Ok(s) => s,
            Err(e) => {
                if let Some(state) = strict_receive
                    .as_ref()
                    .filter(|state| state.has_bad_filemode_warning)
                {
                    match install_local_receive_objects(
                        repo.odb(),
                        &state.dest,
                        &state.graph,
                        &planned_sources,
                    ) {
                        Ok(s) => s,
                        Err(fallback_err) => {
                            return Err(CliError::new(
                                1,
                                format!(
                                    "error: failed to push some refs to '{}'\n{}\n{}",
                                    display_url, e, fallback_err
                                ),
                            ));
                        }
                    }
                } else {
                    return Err(CliError::new(
                        1,
                        format!(
                            "error: failed to push some refs to '{}'\n{}",
                            display_url, e
                        ),
                    ));
                }
            }
        }
    };

    if !dry_run {
        if let Ok(Some(dest)) = open_local_transfer_repo(&display_url, &local_overrides) {
            maybe_auto_gc(&dest);
        }
    }

    let status_by_dst: HashMap<&str, &str> = statuses
        .iter()
        .map(|(dst, status)| (dst.as_str(), status.as_str()))
        .collect();

    let update_changes = |update: &PlannedPushUpdate| -> bool {
        update.rejection.is_some()
            || update.deletion
            || update.old_oid != Some(update.new_oid)
    };

    let mut any_failed = false;
    let has_output = updates.iter().any(&update_changes) || !statuses.is_empty();

    if porcelain {
        if has_output {
            println!("To {}", display_url);
            for update in &updates {
                if let Some(reason) = &update.rejection {
                    any_failed = true;
                    let src = if update.src.is_empty() {
                        &update.dst
                    } else {
                        &update.src
                    };
                    println!(
                        "!\t{}:{}\t[rejected] ({})",
                        src, update.dst, reason
                    );
                    continue;
                }
                if !update_changes(update) {
                    continue;
                }
                let status = status_by_dst
                    .get(update.dst.as_str())
                    .copied()
                    .unwrap_or("ok");
                if status != "ok" {
                    any_failed = true;
                    println!(
                        "!\t{}:{}\t[remote rejected] ({})",
                        update.src, update.dst, status
                    );
                } else if update.deletion {
                    println!("-\t:{}\t[deleted]", update.dst);
                } else if update.old_oid.is_none() {
                    let kind = if update.dst.starts_with("refs/tags/") {
                        "[new tag]"
                    } else {
                        "[new branch]"
                    };
                    println!("*\t{}:{}\t{}", update.src, update.dst, kind);
                } else if update.forced_display {
                    println!("+\t{}:{}\t[forced update]", update.src, update.dst);
                } else {
                    println!(" \t{}:{}\t[updated]", update.src, update.dst);
                }
            }
            println!("Done");
        }
    } else if !quiet {
        if !has_output {
            eprintln!("Everything up-to-date");
        } else {
            eprintln!("To {}", display_url);
            for update in &updates {
                let src = if update.src.is_empty() {
                    &update.dst
                } else {
                    &update.src
                };
                if let Some(reason) = &update.rejection {
                    any_failed = true;
                    eprintln!(
                        " ! [rejected]        {} -> {} ({})",
                        short_ref_display(src),
                        short_ref_display(&update.dst),
                        reason
                    );
                    continue;
                }
                if !update_changes(update) {
                    continue;
                }
                let status = status_by_dst
                    .get(update.dst.as_str())
                    .copied()
                    .unwrap_or("ok");
                if status != "ok" {
                    any_failed = true;
                    eprintln!(
                        " ! [remote rejected] {} -> {} ({})",
                        short_ref_display(src),
                        short_ref_display(&update.dst),
                        status
                    );
                } else if update.deletion {
                    eprintln!(" - [deleted]         {}", short_ref_display(&update.dst));
                } else if update.old_oid.is_none() {
                    let kind = if update.dst.starts_with("refs/tags/") {
                        "[new tag]"
                    } else {
                        "[new branch]"
                    };
                    eprintln!(
                        " * {:<17} {} -> {}",
                        kind,
                        short_ref_display(src),
                        short_ref_display(&update.dst)
                    );
                } else if update.forced_display {
                    eprintln!(
                        " + {} -> {} (forced update)",
                        short_ref_display(src),
                        short_ref_display(&update.dst)
                    );
                } else {
                    eprintln!(
                        "   {} -> {}",
                        short_ref_display(src),
                        short_ref_display(&update.dst)
                    );
                }
            }
        }
    } else {
        any_failed = updates.iter().any(|update| update.rejection.is_some())
            || statuses.iter().any(|(_, status)| status != "ok");
    }

    if any_failed {
        return Ok(1);
    }
    Ok(0)
}

pub(crate) fn cmd_send_pack(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;

    let mut push_all = false;
    let mut dry_run = false;
    let mut force = false;
    let mut read_stdin = false;
    let mut receive_pack_exec: Option<String> = None;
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
                    push_all = true;
                    i += 1;
                    continue;
                }
                "-n" | "--dry-run" => {
                    dry_run = true;
                    i += 1;
                    continue;
                }
                "-f" | "--force" => {
                    force = true;
                    i += 1;
                    continue;
                }
                "--stdin" => {
                    read_stdin = true;
                    i += 1;
                    continue;
                }
                "-v" | "--verbose" | "--thin" | "--atomic" | "--stateless-rpc" | "--helper-status"
                | "--signed" | "--no-signed" => {
                    i += 1;
                    continue;
                }
                "--receive-pack" | "--exec" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| {
                        CliError::usage("option '--receive-pack' requires a value")
                    })?;
                    receive_pack_exec = Some(v.clone());
                    i += 1;
                    continue;
                }
                "--push-option" | "--force-with-lease" => {
                    i += 2;
                    continue;
                }
                other if other.starts_with("--receive-pack=") => {
                    receive_pack_exec = Some(other["--receive-pack=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--exec=") => {
                    receive_pack_exec = Some(other["--exec=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other
                    if other.starts_with("--push-option=")
                        || other.starts_with("--force-with-lease=") =>
                {
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for send-pack",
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
            "usage: git send-pack [<options>] <host-or-url> [<ref>...]",
        ));
    }

    let remote_url = &positional[0];
    let mut refspecs: Vec<String> = positional[1..].to_vec();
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
    if push_all {
        for entry in repo.refs().list("refs/heads/")? {
            if matches!(entry.value(), RefValue::Symbolic(_)) {
                continue;
            }
            let name = entry.name().as_str();
            refspecs.push(format!("{}:{}", name, name));
        }
    }

    // Detect duplicate destinations in ordered refspecs (cmdline first, then `--stdin`):
    // Git's `send-pack` writes the first refspec for each destination and fails with an error
    // for duplicates (`t5408`).
    let mut deduped: Vec<String> = Vec::with_capacity(refspecs.len());
    let mut seen_dsts: HashSet<String> = HashSet::new();
    let mut had_duplicate_dst = false;
    for raw in &refspecs {
        let dst_key = match parse_refspec(raw) {
            Ok(spec) => {
                let d = if spec.dst.is_empty() {
                    spec.src.clone()
                } else {
                    spec.dst.clone()
                };
                if d.starts_with("refs/") {
                    d
                } else {
                    format!("refs/heads/{}", d)
                }
            }
            Err(_) => raw.clone(),
        };
        if seen_dsts.insert(dst_key) {
            deduped.push(raw.clone());
        } else {
            had_duplicate_dst = true;
            eprintln!("error: dst refspec matches more than one");
        }
    }

    let receive_pack_cmd = match receive_pack_exec.as_deref() {
        Some(cmd) => Some(BuiltinPackCommand::parse(cmd)?),
        None => None,
    };
    let local_overrides =
        combined_local_overrides(&opts.config_overrides, receive_pack_cmd.as_ref());
    let local_dest = open_local_transfer_repo(remote_url, &local_overrides)?;
    let protocol = protocol_from_config(repo.config());

    // Capture the advertisement for client packet tracing and deletion-target resolution.
    let mut tracer = PacketTracer::from_env();
    let mut remote_refs: Vec<rgit_transport::RemoteRef> = Vec::new();
    if tracer.is_enabled() || local_dest.is_some() {
        remote_refs = capture_push_advertisement(remote_url, protocol, &mut tracer);
    }
    let remote_ref_map: HashMap<String, ObjectId> = remote_refs
        .iter()
        .filter(|r| !r.id.is_null())
        .map(|r| (r.name.clone(), r.id))
        .collect();

    // A local non-bare destination refuses deleting its checked-out branch by default,
    // independently of `receive.denyCurrentBranch=warn` (`t5400`).
    if let Some(dest) = &local_dest {
        if let Some(branch) = deny_delete_current_branch(dest) {
            let deletes_branch = deduped.iter().any(|raw| {
                parse_refspec(raw).ok().is_some_and(|spec| {
                    spec.is_delete()
                        && resolve_push_delete_target(&spec.dst, &remote_ref_map)
                            .map(|dst| dst == branch)
                            .unwrap_or_else(|_| spec.dst == branch)
                })
            });
            if deletes_branch {
                eprintln!(
                    " ! [remote rejected] {} (deletion of the current branch prohibited)",
                    branch
                );
                return Ok(1);
            }
        }
    }

    let popts = PushOptions {
        refspecs: deduped,
        force,
        dry_run,
        protocol,
        ..PushOptions::default()
    };

    let receive_override = if local_dest.is_some() {
        receive_pack_cmd.as_ref()
    } else {
        None
    };
    let statuses = with_builtin_pack_command(receive_override, || {
        push(
            repo.paths(),
            repo.odb(),
            repo.refs(),
            repo.config(),
            remote_url,
            &popts,
        )
    })?;

    if !dry_run {
        if let Some(dest) = &local_dest {
            maybe_auto_gc(dest);
        }
    }

    if had_duplicate_dst || statuses.iter().any(|(_, s)| s != "ok") {
        return Ok(1);
    }
    Ok(0)
}
