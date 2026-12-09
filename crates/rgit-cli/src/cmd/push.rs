//! `push` and `send-pack` subcommands: refspec planning, remote-tracking ref updates,
//! compare-and-swap (`--force-with-lease` / `--force-if-includes`), receive-pack command
//! overrides, and push-side packet tracing.

use crate::cli_util::{resolve_rev, CliError};
use crate::cmd::transport::{
    config_bool, current_branch_short, default_fetch_remote_name, default_push_remote_name,
    is_ancestor_in_odb, open_local_transfer_repo, preflight_receive_objects, protocol_from_config,
    short_ref_display, BuiltinPackCommand, FsckMode, FsckSeverity, LocalTransferRepo, ObjectGraph,
    PacketTracer, TransferFsckPolicy,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_object::{ObjectId, ObjectKind};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Head, RefName, RefValue};
use rgit_transport::{
    connect_for_service, is_excluded_by_negative, map_ref_with_specs, parse_refspec, parse_url,
    push, rewrite_url_with_config, PushOptions, Remote, Service,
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

/// Expands a possibly-short push ref to the full refname Git displays (`main` ->
/// `refs/heads/main`, `v1` -> `refs/tags/v1`) while preserving full refs, `HEAD`, and OIDs.
fn qualify_push_display_ref(repo: &Repo, name: &str) -> Result<String, CliError> {
    if name.is_empty() || name == "HEAD" || name.starts_with("refs/") || is_full_hex_oid(name) {
        return Ok(name.to_string());
    }
    let heads = format!("refs/heads/{}", name);
    if repo.refs().resolve(&heads)?.is_some() {
        return Ok(heads);
    }
    let tags = format!("refs/tags/{}", name);
    if repo.refs().resolve(&tags)?.is_some() {
        return Ok(tags);
    }
    Ok(heads)
}

/// Maps the final push refspecs to concrete `(src, dst, oid)` updates. Wildcard refspecs are
/// expanded against the local refs; unresolved sources are left for the library push to report.
fn planned_push_sources(
    repo: &Repo,
    refspecs: &[String],
) -> Result<Vec<PlannedPushSource>, CliError> {
    let specs: Vec<_> = refspecs
        .iter()
        .filter_map(|spec| parse_refspec(spec).ok())
        .collect();
    let mut local_refs: Vec<(String, ObjectId)> = Vec::new();
    for entry in repo.refs().list("refs/")? {
        if matches!(entry.value(), RefValue::Symbolic(_)) {
            continue;
        }
        if let Some(oid) = repo.refs().resolve(entry.name().as_str())? {
            local_refs.push((entry.name().as_str().to_string(), oid));
        }
    }

    let mut out: Vec<PlannedPushSource> = Vec::new();
    for spec in &specs {
        if spec.negative || spec.is_delete() {
            continue;
        }
        if spec.wildcard {
            for (name, oid) in &local_refs {
                if is_excluded_by_negative(&specs, name) {
                    continue;
                }
                let Some(dst) = spec.map(name) else {
                    continue;
                };
                out.push(PlannedPushSource {
                    src: name.clone(),
                    dst,
                    new_oid: *oid,
                });
            }
            continue;
        }
        let Ok(new_oid) = resolve_rev(repo, &spec.src) else {
            continue;
        };
        let dst_raw = if spec.dst.is_empty() {
            spec.src.clone()
        } else {
            spec.dst.clone()
        };
        out.push(PlannedPushSource {
            src: qualify_push_display_ref(repo, &spec.src)?,
            dst: qualify_push_display_ref(repo, &dst_raw)?,
            new_oid,
        });
    }

    let mut seen = HashSet::new();
    out.retain(|update| seen.insert(update.dst.clone()));
    Ok(out)
}

/// Combines `-c key=value` entries from a parsed `--receive-pack` command with the
/// repository-level `-c` overrides supplied on the rgit command line.
#[allow(dead_code)] // Wired in follow-up push behavior children.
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

/// Applies the environment / `-c` overrides carried by a builtin `--receive-pack=`
/// command for the duration of one local push. The in-process local transport loads
/// its server config from `GIT_CONFIG_COUNT`, so this is how `git -c ... receive-pack`
/// reaches the receiving side without spawning a process.
#[allow(dead_code)] // Wired in follow-up push behavior children.
fn with_receive_pack_command<T>(cmd: Option<&BuiltinPackCommand>, f: impl FnOnce() -> T) -> T {
    let Some(cmd) = cmd else {
        return f();
    };
    let mut saved: Vec<(String, Option<std::ffi::OsString>)> = Vec::new();

    let mut set_var = |key: String, value: Option<String>| {
        saved.push((key.clone(), std::env::var_os(&key)));
        match value {
            Some(value) => std::env::set_var(key, value),
            None => std::env::remove_var(key),
        }
    };

    for (key, value) in &cmd.env {
        set_var(key.clone(), value.clone());
    }

    if !cmd.config.is_empty() {
        let base_count = std::env::var("GIT_CONFIG_COUNT")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        for (offset, entry) in cmd.config.iter().enumerate() {
            let (key, value) = entry.split_once('=').unwrap_or((entry.as_str(), "true"));
            set_var(
                format!("GIT_CONFIG_KEY_{}", base_count + offset),
                Some(key.to_string()),
            );
            set_var(
                format!("GIT_CONFIG_VALUE_{}", base_count + offset),
                Some(value.to_string()),
            );
        }
        set_var(
            "GIT_CONFIG_COUNT".to_string(),
            Some((base_count + cmd.config.len()).to_string()),
        );
    }

    let result = f();
    for (key, value) in saved.into_iter().rev() {
        match value {
            Some(value) => std::env::set_var(key, value),
            None => std::env::remove_var(key),
        }
    }
    result
}

#[allow(dead_code)] // Wired in follow-up push behavior children.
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
#[allow(dead_code)] // Wired in follow-up push behavior children.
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
#[allow(dead_code)] // Wired in follow-up push behavior children.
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

#[allow(dead_code)] // Wired in follow-up push behavior children.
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

/// Minimal `gc --auto` maintenance performed on a local push destination: when the pack
/// count exceeds `gc.autoPackLimit`, prune stale `objects/tmp_*` temporary files older
/// than the standard two-week grace period.
#[allow(dead_code)] // Wired in follow-up push behavior children.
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
    let mut force_if_includes = false;
    let mut dry_run = false;
    let mut porcelain = false;
    let mut set_upstream = false;
    let mut prune = false;
    let mut _atomic = false;
    let mut _no_verify = false;
    let mut quiet = false;
    let mut _verbose = false;
    let mut _receive_pack_exec: Option<String> = None;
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
                    force_if_includes = true;
                    i += 1;
                    continue;
                }
                "--no-force-if-includes" => {
                    force_if_includes = false;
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
                    _receive_pack_exec = Some(v.clone());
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
                    _receive_pack_exec = Some(other["--receive-pack=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--exec=") => {
                    _receive_pack_exec = Some(other["--exec=".len()..].to_string());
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

    let proto = protocol_from_config(repo.config());
    let before_remote_map: HashMap<String, ObjectId> = {
        if let Ok(parsed) = parse_url(&display_url) {
            if let Ok(mut tr) = connect_for_service(&parsed, Service::ReceivePack, proto) {
                if let Ok(rrefs) = tr.refs() {
                    rrefs
                        .into_iter()
                        .filter(|r| !r.id.is_null())
                        .map(|r| (r.name, r.id))
                        .collect()
                } else {
                    HashMap::new()
                }
            } else {
                HashMap::new()
            }
        } else {
            HashMap::new()
        }
    };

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

    // Validate explicit `--force-with-lease=<ref>[:<expect>]` entries against remote state.
    let mut use_default_lease = false;
    let mut lease_validated_force = false;
    for ls in &lease_specs {
        match ls {
            LeaseSpec::Default => {
                use_default_lease = true;
            }
            LeaseSpec::Explicit { refname, expected } => {
                let remote_oid = before_remote_map
                    .get(refname)
                    .copied()
                    .unwrap_or_else(ObjectId::null);
                match expected {
                    Some(exp) if exp.is_empty() => {
                        if !remote_oid.is_null() {
                            return Err(CliError::new(
                                1,
                                format!(
                                    " ! [rejected]        {} (stale info)",
                                    short_ref_display(refname)
                                ),
                            ));
                        }
                    }
                    Some(exp) => {
                        let exp_oid = resolve_rev(&repo, exp)?;
                        if remote_oid != exp_oid {
                            return Err(CliError::new(
                                1,
                                format!(
                                    " ! [rejected]        {} (stale info)",
                                    short_ref_display(refname)
                                ),
                            ));
                        }
                    }
                    None => {
                        // Look up remote tracking ref.
                        let tracking_specs = match &configured_remote {
                            Some(rem) => rem.fetch_specs().unwrap_or_default(),
                            None => Vec::new(),
                        };
                        let expected_oid = map_ref_with_specs(&tracking_specs, refname)
                            .and_then(|(tr, _)| repo.refs().resolve(&tr).ok().flatten())
                            .unwrap_or_else(ObjectId::null);
                        if remote_oid != expected_oid {
                            return Err(CliError::new(
                                1,
                                format!(
                                    " ! [rejected]        {} (stale info)",
                                    short_ref_display(refname)
                                ),
                            ));
                        }
                    }
                }
                lease_validated_force = true;
            }
        }
    }

    // Check `--force-if-includes` when force-with-lease is used.
    if force_if_includes && (use_default_lease || lease_validated_force) {
        if let Some(ref rem) = configured_remote {
            let tracking_specs = rem.fetch_specs().unwrap_or_default();
            if let Ok(Head::Attached { refname, id: local_oid }) = repo.refs().read_head() {
                if let Some((tr, _)) = map_ref_with_specs(&tracking_specs, &refname) {
                    if let Ok(Some(tr_oid)) = repo.refs().resolve(&tr) {
                        if !is_ancestor_in_odb(repo.odb(), tr_oid, local_oid) {
                            return Err(CliError::new(
                                1,
                                format!(
                                    " ! [rejected]        {} (remote ref updated since checkout)",
                                    short_ref_display(&refname)
                                ),
                            ));
                        }
                    }
                }
            }
        }
    }

    if !delete && !mirror {
        validate_unqualified_push_dsts(&repo, &refspecs, &before_remote_map)?;
    }

    // Derive source -> destination names from the final refspec list both for porcelain
    // reporting and for the shared receive-side strictness preflight.
    let planned_sources = planned_push_sources(&repo, &refspecs)?;
    let src_by_dst: HashMap<String, String> = planned_sources
        .iter()
        .map(|update| (update.dst.clone(), update.src.clone()))
        .collect();

    // Local pushes bypass `cmd_receive_pack`, so load the destination's receive fsck policy
    // here before the library push and reject policy errors without touching destination refs.
    let mut strict_receive: Option<StrictReceiveState> = None;
    if !dry_run {
        if let Some(dest) = open_local_transfer_repo(&display_url, &opts.config_overrides)? {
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

    let popts = PushOptions {
        refspecs,
        force: force || lease_validated_force,
        delete,
        tags,
        mirror,
        force_with_lease: use_default_lease,
        dry_run,
        set_upstream,
        protocol: proto,
    };

    let statuses = match push(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        repo.config(),
        &remote_name,
        &popts,
    ) {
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
                return Err(CliError::new(1, format!("error: failed to push some refs to '{}'\n{}", display_url, e)));
            }
        }
    };

    let mut any_failed = false;

    if porcelain {
        println!("To {}", display_url);
        for (dst, status) in &statuses {
            let old_oid = before_remote_map.get(dst).copied();
            if status != "ok" {
                any_failed = true;
                let src = src_by_dst.get(dst).map(String::as_str).unwrap_or(dst);
                println!("!\t{}:{}\t[remote rejected] ({})", src, dst, status);
            } else if delete {
                println!("-\t:{}\t[deleted]", dst);
            } else if old_oid.is_none() {
                let kind = if dst.starts_with("refs/tags/") {
                    "[new tag]"
                } else {
                    "[new branch]"
                };
                println!("*\t{}:{}\t{}", dst, dst, kind);
            } else {
                println!(" \t{}:{}\t[updated]", dst, dst);
            }
        }
        println!("Done");
    } else if !quiet {
        if statuses.is_empty() {
            eprintln!("Everything up-to-date");
        } else {
            eprintln!("To {}", display_url);
            for (dst, status) in &statuses {
                let short = short_ref_display(dst);
                if status != "ok" {
                    any_failed = true;
                    eprintln!(" ! [remote rejected] {} -> {} ({})", short, short, status);
                } else if delete {
                    eprintln!(" - [deleted]         {}", short);
                } else if !before_remote_map.contains_key(dst) {
                    let kind = if dst.starts_with("refs/tags/") {
                        "[new tag]"
                    } else {
                        "[new branch]"
                    };
                    eprintln!(" * {:<17} {} -> {}", kind, short, short);
                } else if force || use_default_lease || lease_validated_force {
                    eprintln!(" + {} -> {} (forced update)", short, short);
                } else {
                    eprintln!("   {} -> {}", short, short);
                }
            }
        }
    } else {
        any_failed = statuses.iter().any(|(_, s)| s != "ok");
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
                "--receive-pack" | "--exec" | "--push-option" | "--force-with-lease" => {
                    i += 2;
                    continue;
                }
                other
                    if other.starts_with("--receive-pack=")
                        || other.starts_with("--exec=")
                        || other.starts_with("--push-option=")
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

    let popts = PushOptions {
        refspecs: deduped,
        force,
        dry_run,
        protocol: protocol_from_config(repo.config()),
        ..PushOptions::default()
    };

    let statuses = push(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        repo.config(),
        remote_url,
        &popts,
    )?;

    if had_duplicate_dst || statuses.iter().any(|(_, s)| s != "ok") {
        return Ok(1);
    }
    Ok(0)
}

