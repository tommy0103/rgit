//! `fetch` and `fetch-pack` subcommands.
//!
//! Owns client-side fetch execution end to end: option parsing, legacy remote/URL
//! resolution, `FETCH_HEAD` writing and rollback, refspec application across the
//! remote-tracking namespace, tag following, symbolic-ref preservation, and the
//! `fetch-pack` wire exchange.
//!
//! The module boundary keeps transport *foundation* primitives in
//! [`crate::cmd::transport`]: `LegacyRemoteSpec`, `TransferFsckPolicy`,
//! `PacketTracer`, `BuiltinPackCommand`, `open_local_transfer_repo`,
//! `collect_object_graph`, `resolve_remote_spec`, and `list_all_remotes` stay there
//! because push, remote, and wire-server code share them. This file only owns the
//! fetch-specific orchestration above that foundation. `cmd_pull` reuses
//! [`run_single_fetch`] and [`parse_fetch_head_for_merge`] but lives with the other
//! pull orchestration in `transport`.

use crate::cli_util::CliError;
use crate::cmd::pack_idx::{self, CliPackIndex};
use crate::cmd::transport::{
    absolutize_path, collect_object_issues, config_bool, current_branch_short,
    default_fetch_remote_name, is_ancestor_in_odb, open_local_transfer_repo, protocol_from_config,
    resolve_local_repo_path, short_ref_display, FsckMode, ObjectIssue, TransferFsckPolicy,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_object::{ObjectId, ObjectKind};
use rgit_odb_pack::{index_pack, unpack_objects, IndexPackOptions, Odb, UnpackObjectsOptions};
use rgit_refs_config::{Config, RefName, RefStore, RefValue};
use rgit_transport::{
    connect_for_service, fetch, is_excluded_by_negative, ls_remote, map_ref_with_specs,
    parse_refspec, parse_url, rewrite_url_with_config, FetchOptions, ProtocolVersion, RefSpec,
    Remote, RemoteRef, Service, Url,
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
fn validate_fetch_refspec_conflicts(
    config: &Config,
    remote_name: &str,
    explicit_refspecs: &[String],
    protocol: Option<ProtocolVersion>,
) -> Result<(), CliError> {
    let configured = Remote::from_config(config, remote_name)?;
    let configured_specs = match &configured {
        Some(rem) => rem.fetch_specs()?,
        None => Vec::new(),
    };

    let active_specs = if !explicit_refspecs.is_empty() {
        let mut parsed = Vec::with_capacity(explicit_refspecs.len());
        for s in explicit_refspecs {
            parsed.push(parse_refspec(s)?);
        }
        parsed
    } else {
        configured_specs.clone()
    };

    // Only need remote ref inspection when there are >= 2 active specs (for dst collision)
    // OR explicit specs alongside configured specs (for criss-cross warnings).
    let need_collision_check = active_specs.len() >= 2;
    let need_crisscross_check = !explicit_refspecs.is_empty() && !configured_specs.is_empty();
    if !need_collision_check && !need_crisscross_check {
        return Ok(());
    }

    let url = configured
        .as_ref()
        .and_then(|r| r.effective_fetch_url(config))
        .unwrap_or_else(|| rewrite_url_with_config(remote_name, config, false));

    let Ok(remote_refs) = ls_remote(
        &url,
        &FetchOptions {
            protocol,
            ..FetchOptions::default()
        },
    ) else {
        return Ok(());
    };
    let remote_names: Vec<&str> = remote_refs
        .iter()
        .filter(|r| !r.id.is_null())
        .map(|r| r.name.as_str())
        .collect();

    if need_collision_check {
        let mut dst_to_src: HashMap<String, String> = HashMap::new();
        for spec in &active_specs {
            if spec.negative || spec.dst.is_empty() {
                continue;
            }
            if spec.wildcard {
                for &rname in &remote_names {
                    if is_excluded_by_negative(&active_specs, rname) {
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
                let matched = if remote_names.contains(&spec.src.as_str()) {
                    spec.src.clone()
                } else {
                    let h = format!("refs/heads/{}", spec.src);
                    let t = format!("refs/tags/{}", spec.src);
                    if remote_names.contains(&h.as_str()) {
                        h
                    } else if remote_names.contains(&t.as_str()) {
                        t
                    } else {
                        spec.src.clone()
                    }
                };
                let dst = if spec.dst.starts_with("refs/") || spec.dst == "HEAD" {
                    spec.dst.clone()
                } else if matched.starts_with("refs/tags/") {
                    format!("refs/tags/{}", spec.dst)
                } else {
                    format!("refs/heads/{}", spec.dst)
                };
                if let Some(prev) = dst_to_src.get(&dst) {
                    if prev != &matched {
                        return Err(CliError::fatal(format!(
                            "Cannot fetch both {} and {} to {}",
                            prev, matched, dst
                        )));
                    }
                } else {
                    dst_to_src.insert(dst, matched);
                }
            }
        }
    }

    if need_crisscross_check {
        for spec in &active_specs {
            if spec.negative || spec.wildcard || spec.dst.is_empty() {
                continue;
            }
            let src = if spec.src.starts_with("refs/") {
                spec.src.clone()
            } else {
                format!("refs/heads/{}", spec.src)
            };
            let dst = if spec.dst.starts_with("refs/") {
                spec.dst.clone()
            } else {
                format!("refs/heads/{}", spec.dst)
            };
            // Check if any configured fetch spec reverse-maps `dst` to a different source.
            for cspec in &configured_specs {
                if cspec.negative || cspec.dst.is_empty() {
                    continue;
                }
                if let Some(expected_src) = cspec.map_reverse(&dst) {
                    if expected_src != src {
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

/// Opens the local/file source repository backing a fetch URL so the CLI can run the same
/// reachable hash/connectivity preflight that a standalone upload-pack process would perform.
/// Returns `None` for HTTP/SSH URLs (their server enforces the checks on the remote side).
fn open_local_fetch_source(url: &str) -> Result<Option<Odb>, CliError> {
    Ok(open_local_transfer_repo(url, &[])?.map(|repo| repo.odb))
}

/// The positive/negative refspecs that select what a fetch updates: explicit command-line
/// refspecs when supplied, otherwise the remote's configured `remote.<name>.fetch` entries
/// from the already-overridden effective config (`--refmap`, `--no-tags`).
fn active_fetch_refspecs(
    config: &Config,
    remote_name: &str,
    explicit: &[String],
) -> Result<Vec<RefSpec>, CliError> {
    let raw: Vec<String> = if !explicit.is_empty() {
        explicit.to_vec()
    } else {
        Remote::from_config(config, remote_name)?
            .map(|remote| remote.fetch)
            .unwrap_or_default()
    };
    let mut specs = Vec::with_capacity(raw.len());
    for spec in &raw {
        specs.push(parse_refspec(spec)?);
    }
    Ok(specs)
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
    fopts.refspecs = refspecs.to_vec();
    if no_tags {
        fopts.tags = false;
    }

    let display_url = Remote::from_config(&eff_config, remote_name)?
        .and_then(|r| r.effective_fetch_url(&eff_config))
        .unwrap_or_else(|| remote_name.to_string());

    // Resolve local URLs/paths via upstream `enter_repo` priority (`foo/.git` > `foo` >
    // `foo.git/.git` > `foo.git`, including gitfiles).
    let (fetch_target, resolved_fetch_url) =
        if let Some(rem) = Remote::from_config(&eff_config, remote_name)? {
            let mut resolved_url = display_url.clone();
            if let Some(url) = rem.effective_fetch_url(&eff_config) {
                let resolved = resolve_local_url_if_local(&url, false)?;
                if resolved != url {
                    eff_config.add_command_override(
                        &format!("remote.{}.url", remote_name),
                        Some(&resolved),
                    );
                    resolved_url = resolved;
                }
            }
            (remote_name.to_string(), resolved_url)
        } else {
            let rewritten = rewrite_url_with_config(remote_name, &eff_config, false);
            let resolved = resolve_local_url_if_local(&rewritten, false)?;
            (resolved.clone(), resolved)
        };

    // Validate fetch refspec destination conflicts & emit criss-cross warnings (`t5536`).
    validate_fetch_refspec_conflicts(&eff_config, &fetch_target, refspecs, fopts.protocol)?;

    // Load the strict fetch policy before contacting the remote so invalid skip lists and
    // non-downgradeable severities (`unterminatedheader`) fail without installing anything.
    let fetch_cwd = env::current_dir()?;
    let fsck_policy = TransferFsckPolicy::load(&eff_config, FsckMode::Fetch, &fetch_cwd)?;

    let updated = fetch(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        &eff_config,
        &fetch_target,
        &fopts,
    )?;

    if !fopts.dry_run {
        let mut fetched_roots: Vec<ObjectId> = updated.iter().map(|(_, oid)| *oid).collect();
        fetched_roots.sort();
        fetched_roots.dedup();

        // Local transfers run upload-pack in-process, so reproduce the standalone server's
        // reachable hash/connectivity preflight here (structural ident issues are handled by
        // the fetch fsck policy below, not rejected unconditionally).
        if let Some(source_odb) = open_local_fetch_source(&resolved_fetch_url)? {
            let source_issues = collect_object_issues(&source_odb, &fetched_roots)?;
            let blocking: Vec<&ObjectIssue> = source_issues
                .iter()
                .filter(|issue| issue.msg_id.is_none())
                .collect();
            if let Some(issue) = blocking.first() {
                rollback_failed_fetch(
                    repo.refs(),
                    &pack_dir,
                    &before_packs,
                    &before_refs,
                    &updated,
                    &fh_path,
                    before_fh.as_deref(),
                );
                return Err(CliError::fatal(issue.detail.clone()));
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
        if let Some(source) = open_local_transfer_repo(&resolved_fetch_url, &[])? {
            let specs = active_fetch_refspecs(&eff_config, remote_name, refspecs)?;
            preserve_fetched_symbolic_refs(repo.refs(), &source.refs, &specs)?;
        }
    }

    // Preserve `display_url` (e.g. `.` instead of resolved `/.../.git`) in newly written
    // FETCH_HEAD entries so downstream `merge`/`pull` formats `branch 'side' of .` properly.
    if !fopts.dry_run && !fopts.no_write_fetch_head && display_url != resolved_fetch_url {
        if let Ok(fh_text) = fs::read_to_string(&fh_path) {
            let of_old = format!(" of {}", resolved_fetch_url);
            let mut rewritten = String::with_capacity(fh_text.len());
            let mut changed = false;
            for line in fh_text.split_inclusive('\n') {
                let (body, nl) = match line.strip_suffix('\n') {
                    Some(b) => (b, "\n"),
                    None => (line, ""),
                };
                let mut parts = body.splitn(3, '\t');
                if let (Some(oid_col), Some(merge_col), Some(desc_col)) =
                    (parts.next(), parts.next(), parts.next())
                {
                    if let Some(prefix) = desc_col.strip_suffix(&of_old) {
                        rewritten.push_str(oid_col);
                        rewritten.push('\t');
                        rewritten.push_str(merge_col);
                        rewritten.push('\t');
                        rewritten.push_str(prefix);
                        rewritten.push_str(" of ");
                        rewritten.push_str(&display_url);
                        rewritten.push_str(nl);
                        changed = true;
                        continue;
                    } else if desc_col == resolved_fetch_url {
                        rewritten.push_str(oid_col);
                        rewritten.push('\t');
                        rewritten.push_str(merge_col);
                        rewritten.push('\t');
                        rewritten.push_str(&display_url);
                        rewritten.push_str(nl);
                        changed = true;
                        continue;
                    }
                }
                rewritten.push_str(line);
            }
            if changed {
                crate::cmd::setup::write_file_atomic_locked(&fh_path, rewritten.as_bytes())?;
            }
        }
    }

    // Restore prepended FETCH_HEAD content when `-a` / `--append` is active.
    if let Some(prev) = saved_fh {
        if !prev.is_empty() {
            let new_bytes = fs::read(&fh_path).unwrap_or_default();
            let mut combined = Vec::with_capacity(prev.len() + new_bytes.len());
            combined.extend_from_slice(&prev);
            combined.extend_from_slice(&new_bytes);
            crate::cmd::setup::write_file_atomic_locked(&fh_path, &combined)?;
        }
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
    let mut refmaps: Vec<String> = Vec::new();
    let mut dry_run = false;
    let mut quiet = false;
    let mut verbose = false;
    let mut _upload_pack_exec: Option<String> = None;
    let mut set_upstream = false;
    let mut write_fetch_head = true;
    let mut update_head_ok = false;
    let mut read_stdin = false;
    let mut prefetch = false;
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
                    _upload_pack_exec = Some(v.clone());
                    i += 1;
                    continue;
                }
                "-j" | "--jobs" | "-o" | "--server-option" | "--negotiation-tip" => {
                    i += 2;
                    continue;
                }
                other if other.starts_with("--refmap=") => {
                    refmaps.push(other["--refmap=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--upload-pack=") => {
                    _upload_pack_exec = Some(other["--upload-pack=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other
                    if other.starts_with("--jobs=")
                        || other.starts_with("-j")
                        || other.starts_with("--server-option=")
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

    let fopts = FetchOptions {
        refspecs: Vec::new(),
        tags,
        prune,
        force,
        dry_run,
        no_write_fetch_head: !write_fetch_head,
        protocol: protocol_from_config(repo.config()),
    };

    if fetch_all {
        if !positional.is_empty() {
            return Err(CliError::fatal(
                "fetch --all does not take a repository argument",
            ));
        }
        let remotes = Remote::list_all(repo.config())?;
        let mut first = true;
        let mut failed = false;
        for rem in remotes {
            if config_bool(
                repo.config(),
                &format!("remote.{}.skipfetchall", rem.name),
                false,
            ) {
                continue;
            }
            if !quiet {
                eprintln!("Fetching {}", rem.name);
            }
            if let Err(err) = run_single_fetch(
                &repo,
                &rem.name,
                &[],
                &fopts,
                no_tags,
                &refmaps,
                prune_tags,
                append || !first,
                false,
                quiet,
                verbose,
            ) {
                err.print();
                eprintln!("error: could not fetch {}", rem.name);
                failed = true;
            }
            first = false;
        }
        return Ok(if failed { 1 } else { 0 });
    }

    if multiple {
        if positional.is_empty() {
            return Err(CliError::fatal("fetch --multiple requires at least one remote"));
        }
        let mut first = true;
        let mut failed = false;
        for rem_name in &positional {
            if !quiet {
                eprintln!("Fetching {}", rem_name);
            }
            if let Err(err) = run_single_fetch(
                &repo,
                rem_name,
                &[],
                &fopts,
                no_tags,
                &refmaps,
                prune_tags,
                append || !first,
                false,
                quiet,
                verbose,
            ) {
                err.print();
                eprintln!("error: could not fetch {}", rem_name);
                failed = true;
            }
            first = false;
        }
        return Ok(if failed { 1 } else { 0 });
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
            let mut members: Vec<String> = Vec::new();
            for val in grp_vals {
                for item in val.split_whitespace() {
                    members.push(item.to_string());
                }
            }
            let mut first = true;
            let mut failed = false;
            for member in members {
                if !quiet {
                    eprintln!("Fetching {}", member);
                }
                if let Err(err) = run_single_fetch(
                    &repo,
                    &member,
                    &[],
                    &fopts,
                    no_tags,
                    &refmaps,
                    prune_tags,
                    append || !first,
                    false,
                    quiet,
                    verbose,
                ) {
                    err.print();
                    eprintln!("error: could not fetch {}", member);
                    failed = true;
                }
                first = false;
            }
            return Ok(if failed { 1 } else { 0 });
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

