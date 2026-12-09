//! `remote` and `ls-remote` subcommands.
//!
//! Owns all `git remote` subcommands (`add`, `rename`, `remove`/`rm`, `set-head`,
//! `set-branches`, `get-url`, `set-url`, `show`, `prune`, `update`) as well as
//! `git ls-remote`, sharing [`HideRefsMatcher`], [`LegacyRemoteSpec`], and remote
//! resolution helpers from [`crate::cmd::transport`].

use crate::cli_util::CliError;
use crate::cmd::diff_userdiff::PosixRegex;
use crate::cmd::pack::Trace2ProgressGuard;
use crate::cmd::fetch::cmd_fetch;
use crate::cmd::transport::{
    absolutize_path, config_bool, default_fetch_remote_name, effective_client_protocol,
    is_ancestor_in_odb, is_remote_configured, list_all_remotes, matches_ls_remote_pattern,
    protocol_from_config, resolve_local_repo_path, resolve_remote_spec, short_ref_display,
    upload_pack_is_strict, version_cmp, HideRefsMatcher, LegacyRemoteSpec,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_object::ObjectId;
use rgit_refs_config::{CheckRefFormatOptions, Config, RefName, RefValue};
use rgit_transport::{
    connect_for_service, fetch, is_excluded_by_negative, ls_remote, map_ref_with_specs,
    parse_refspec, parse_url, rewrite_url_with_config, FetchOptions, ProtocolVersion, RefSpec,
    Remote, RemoteRef, Service, Url,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::Path;

// ============================================================================
// 1. `remote` subcommand
// ============================================================================

/// Entry point for `git remote`.
pub(crate) fn cmd_remote(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut repo = Repo::open(opts)?;

    let mut verbose = false;
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "-v" | "--verbose" => {
                verbose = true;
                idx += 1;
            }
            _ => break,
        }
    }

    if idx >= args.len() {
        return remote_list(&repo, verbose);
    }

    let sub = args[idx].as_str();
    let rest = &args[idx + 1..];
    match sub {
        "add" => remote_add(&mut repo, opts, rest),
        "rename" => remote_rename(&mut repo, rest),
        "remove" | "rm" => remote_remove(&mut repo, rest),
        "set-head" => remote_set_head(&repo, rest),
        "set-branches" => remote_set_branches(&repo, rest),
        "get-url" => remote_get_url(&repo, rest),
        "set-url" => remote_set_url(&repo, rest),
        "show" => remote_show(&repo, rest),
        "prune" => remote_prune(&repo, rest),
        "update" => remote_update(&mut repo, opts, rest),
        other if other.starts_with('-') => Err(CliError::usage(format!(
            "unknown option '{}' for remote",
            other
        ))),
        other => Err(CliError::usage(format!(
            "unknown subcommand: `{}`",
            other
        ))),
    }
}

/// Validates a remote name following Git's `valid_remote_name()` rule:
/// `refs/remotes/<name>/test` must be a valid refname (and `<name>` must be
/// non-empty with no leading/trailing slash).
pub(crate) fn valid_remote_name(name: &str) -> bool {
    if name.is_empty() || name.starts_with('/') || name.ends_with('/') {
        return false;
    }
    let probe = format!("refs/remotes/{}/test", name);
    RefName::check_format(&probe, CheckRefFormatOptions::default()).is_ok()
}

fn remote_fetch_urls(config: &Config, common_dir: &Path, name: &str) -> Vec<String> {
    let raw = config.get_all(&format!("remote.{}.url", name));
    if !raw.is_empty() {
        return raw
            .into_iter()
            .map(|u| rewrite_url_with_config(&u, config, false))
            .collect();
    }
    if let Ok(Some(legacy)) = LegacyRemoteSpec::load(common_dir, name) {
        return legacy
            .urls
            .into_iter()
            .map(|u| rewrite_url_with_config(&u, config, false))
            .collect();
    }
    Vec::new()
}

fn remote_push_urls(config: &Config, common_dir: &Path, name: &str) -> Vec<String> {
    let push_raw = config.get_all(&format!("remote.{}.pushurl", name));
    if !push_raw.is_empty() {
        return push_raw
            .into_iter()
            .map(|u| rewrite_url_with_config(&u, config, false))
            .collect();
    }
    let fetch_raw = config.get_all(&format!("remote.{}.url", name));
    if !fetch_raw.is_empty() {
        return fetch_raw
            .into_iter()
            .map(|u| rewrite_url_with_config(&u, config, true))
            .collect();
    }
    if let Ok(Some(legacy)) = LegacyRemoteSpec::load(common_dir, name) {
        return legacy
            .urls
            .into_iter()
            .map(|u| rewrite_url_with_config(&u, config, true))
            .collect();
    }
    Vec::new()
}

fn remote_promisor_filter(config: &Config, name: &str) -> Option<String> {
    let is_promisor = config_bool(config, &format!("remote.{}.promisor", name), false)
        || config
            .get("extensions.partialclone")
            .as_deref()
            == Some(name);
    if !is_promisor {
        return None;
    }
    config
        .get(&format!("remote.{}.partialclonefilter", name))
        .filter(|s| !s.is_empty())
}

fn remote_list(repo: &Repo, verbose: bool) -> Result<i32, CliError> {
    let common_dir = repo.paths().common_dir();
    let remotes = list_all_remotes(repo.config(), Some(common_dir))?;
    for rem in remotes {
        if !verbose {
            println!("{}", rem.name);
        } else {
            let fetch_urls = remote_fetch_urls(repo.config(), common_dir, &rem.name);
            let push_urls = remote_push_urls(repo.config(), common_dir, &rem.name);
            let promisor_filter = remote_promisor_filter(repo.config(), &rem.name);
            if fetch_urls.is_empty() && push_urls.is_empty() {
                println!("{}", rem.name);
            } else {
                for u in &fetch_urls {
                    if let Some(ref flt) = promisor_filter {
                        println!("{}\t{} (fetch) [{}]", rem.name, u, flt);
                    } else {
                        println!("{}\t{} (fetch)", rem.name, u);
                    }
                }
                for u in &push_urls {
                    println!("{}\t{} (push)", rem.name, u);
                }
            }
        }
    }
    Ok(0)
}

fn remote_add(repo: &mut Repo, opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut tracks: Vec<String> = Vec::new();
    let mut master: Option<String> = None;
    let mut do_fetch = false;
    let mut tag_opt: Option<&'static str> = None;
    let mut mirror_mode: Option<String> = None;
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
                "-f" | "--fetch" => {
                    do_fetch = true;
                    i += 1;
                    continue;
                }
                "--tags" => {
                    tag_opt = Some("--tags");
                    i += 1;
                    continue;
                }
                "--no-tags" => {
                    tag_opt = Some("--no-tags");
                    i += 1;
                    continue;
                }
                "-t" | "--track" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '-t' requires a value"))?;
                    tracks.push(v.clone());
                    i += 1;
                    continue;
                }
                "-m" | "--master" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '-m' requires a value"))?;
                    master = Some(v.clone());
                    i += 1;
                    continue;
                }
                "--mirror" => {
                    mirror_mode = Some("both".to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("-t") && other.len() > 2 => {
                    tracks.push(other[2..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--track=") => {
                    tracks.push(other["--track=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("-m") && other.len() > 2 => {
                    master = Some(other[2..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--master=") => {
                    master = Some(other["--master=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--mirror=") => {
                    let val = &other["--mirror=".len()..];
                    if val != "fetch" && val != "push" {
                        return Err(CliError::fatal(format!(
                            "unknown mirror argument: {}",
                            val
                        )));
                    }
                    mirror_mode = Some(val.to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for remote add",
                        other
                    )));
                }
                _ => {}
            }
        }
        positional.push(arg.to_string());
        i += 1;
    }

    if positional.len() != 2 {
        return Err(CliError::usage(
            "usage: git remote add [<options>] <name> <url>",
        ));
    }
    let name = &positional[0];
    let url = &positional[1];

    if !valid_remote_name(name) {
        return Err(CliError::fatal(format!(
            "'{}' is not a valid remote name",
            name
        )));
    }

    // `--mirror=fetch` allows `-t <branch>`; `--mirror` (both) and `--mirror=push` forbid `-t`.
    if matches!(mirror_mode.as_deref(), Some("both") | Some("push")) && !tracks.is_empty() {
        return Err(CliError::fatal(
            "specifying a track branch makes no sense with --mirror",
        ));
    }
    if mirror_mode.is_some() && master.is_some() {
        return Err(CliError::fatal(
            "specifying a master branch makes no sense with --mirror",
        ));
    }

    if is_remote_configured(repo.config(), Some(repo.paths().common_dir()), name) {
        return Err(CliError::new(
            3,
            format!("error: remote {} already exists.", name),
        ));
    }

    let cfg_path = repo.paths().config_path();
    crate::cmd::setup::set_config_in_file_fast(
        &cfg_path,
        &format!("remote.{}.url", name),
        url,
        false,
    )?;

    match mirror_mode.as_deref() {
        Some("both") => {
            crate::cmd::setup::add_config_in_file_fast(
                &cfg_path,
                &format!("remote.{}.fetch", name),
                "+refs/*:refs/*",
            )?;
            crate::cmd::setup::set_config_in_file_fast(
                &cfg_path,
                &format!("remote.{}.mirror", name),
                "true",
                true,
            )?;
        }
        Some("fetch") => {
            if tracks.is_empty() {
                crate::cmd::setup::add_config_in_file_fast(
                    &cfg_path,
                    &format!("remote.{}.fetch", name),
                    "+refs/*:refs/*",
                )?;
            } else {
                for br in &tracks {
                    let spec = format_mirror_fetch_track_spec(br);
                    crate::cmd::setup::add_config_in_file_fast(
                        &cfg_path,
                        &format!("remote.{}.fetch", name),
                        &spec,
                    )?;
                }
            }
        }
        Some("push") => {
            crate::cmd::setup::set_config_in_file_fast(
                &cfg_path,
                &format!("remote.{}.mirror", name),
                "true",
                true,
            )?;
        }
        _ => {
            if tracks.is_empty() {
                crate::cmd::setup::add_config_in_file_fast(
                    &cfg_path,
                    &format!("remote.{}.fetch", name),
                    &format!("+refs/heads/*:refs/remotes/{}/*", name),
                )?;
            } else {
                for br in &tracks {
                    crate::cmd::setup::add_config_in_file_fast(
                        &cfg_path,
                        &format!("remote.{}.fetch", name),
                        &format!("+refs/heads/{}:refs/remotes/{}/{}", br, name, br),
                    )?;
                }
            }
        }
    }

    if let Some(topt) = tag_opt {
        crate::cmd::setup::set_config_in_file_fast(
            &cfg_path,
            &format!("remote.{}.tagOpt", name),
            topt,
            true,
        )?;
    }

    if do_fetch {
        // Re-open repo config so newly added remote is visible to fetch.
        // Clear `-C` chdir entries since the process already changed directory when
        // opening `repo` above (`t3406` #32).
        let mut fresh_opts = opts.clone();
        fresh_opts.chdirs.clear();
        let fresh = Repo::open(&fresh_opts)?;
        let fopts = FetchOptions {
            protocol: protocol_from_config(fresh.config()),
            ..FetchOptions::default()
        };
        let _ = fetch(
            fresh.paths(),
            fresh.odb(),
            fresh.refs(),
            fresh.config(),
            name,
            &fopts,
        )?;
    }

    if let Some(m) = master {
        let head_ref = RefName::new(&format!("refs/remotes/{}/HEAD", name))?;
        let target = format!("refs/remotes/{}/{}", name, m);
        repo.refs().set_symbolic(&head_ref, &target, None)?;
    }

    Ok(0)
}

fn format_mirror_fetch_track_spec(br: &str) -> String {
    if br.starts_with("refs/") {
        format!("+{}:{}", br, br)
    } else {
        format!("+refs/{}:refs/{}", br, br)
    }
}

fn load_local_config(cfg_path: &Path) -> Result<Config, CliError> {
    if cfg_path.exists() {
        Ok(Config::from_file(cfg_path)?)
    } else {
        Ok(Config::new())
    }
}

fn remote_rename(repo: &mut Repo, args: &[String]) -> Result<i32, CliError> {
    let mut show_progress = false;
    let mut positional: Vec<String> = Vec::new();
    let mut end_opts = false;
    for arg in args {
        if !end_opts {
            match arg.as_str() {
                "--" => {
                    end_opts = true;
                    continue;
                }
                "--progress" => {
                    show_progress = true;
                    continue;
                }
                "--no-progress" => {
                    show_progress = false;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for remote rename",
                        other
                    )));
                }
                _ => {}
            }
        }
        positional.push(arg.clone());
    }

    if positional.len() != 2 {
        return Err(CliError::usage("usage: git remote rename <old> <new>"));
    }
    let old_name = &positional[0];
    let new_name = &positional[1];
    let common_dir = repo.paths().common_dir();

    let in_config = is_remote_configured(repo.config(), None, old_name);
    let legacy_spec = if in_config {
        None
    } else {
        LegacyRemoteSpec::load(common_dir, old_name)?
    };

    if !in_config && legacy_spec.is_none() {
        return Err(CliError::new(
            2,
            format!("error: No such remote: '{}'", old_name),
        ));
    }

    if !valid_remote_name(new_name) {
        return Err(CliError::fatal(format!(
            "'{}' is not a valid remote name",
            new_name
        )));
    }

    if old_name == new_name && legacy_spec.is_none() {
        return Ok(0);
    }

    if old_name != new_name && is_remote_configured(repo.config(), Some(common_dir), new_name) {
        return Err(CliError::new(
            3,
            format!("error: remote {} already exists.", new_name),
        ));
    }

    let cfg_path = repo.paths().config_path();
    let old_remote = if let Some(ref legacy) = legacy_spec {
        // Migrate legacy `$GIT_DIR/remotes/<old>` or `$GIT_DIR/branches/<old>` into config.
        for u in &legacy.urls {
            crate::cmd::setup::add_config_in_file_fast(
                &cfg_path,
                &format!("remote.{}.url", new_name),
                u,
            )?;
        }
        for f in &legacy.fetch {
            crate::cmd::setup::add_config_in_file_fast(
                &cfg_path,
                &format!("remote.{}.fetch", new_name),
                f,
            )?;
        }
        for p in &legacy.push {
            crate::cmd::setup::add_config_in_file_fast(
                &cfg_path,
                &format!("remote.{}.push", new_name),
                p,
            )?;
        }
        let _ = fs::remove_file(&legacy.path);
        if old_name == new_name {
            return Ok(0);
        }
        legacy.to_remote()
    } else {
        let old_sec = format!("remote.{}", old_name);
        let new_sec = format!("remote.{}", new_name);
        Config::rename_section_in_file(&cfg_path, &old_sec, &new_sec)?;
        Remote::from_config(repo.config(), old_name)?
            .unwrap_or_else(|| Remote {
                name: old_name.clone(),
                ..Remote::default()
            })
    };

    // Rewrite default tracking refspecs pointing to `refs/remotes/<old>/`.
    let old_prefix = format!("refs/remotes/{}/", old_name);
    let new_prefix = format!("refs/remotes/{}/", new_name);
    let updated_fetches: Vec<String> = old_remote
        .fetch
        .iter()
        .map(|spec| {
            if let Some((lhs, rhs)) = spec.split_once(':') {
                if let Some(tail) = rhs.strip_prefix(&old_prefix) {
                    return format!("{}:{}{}", lhs, new_prefix, tail);
                }
            }
            spec.clone()
        })
        .collect();
    if updated_fetches != old_remote.fetch {
        let key = format!("remote.{}.fetch", new_name);
        crate::cmd::setup::unset_config_in_file_fast(&cfg_path, &key, true)?;
        for f in &updated_fetches {
            crate::cmd::setup::add_config_in_file_fast(&cfg_path, &key, f)?;
        }
    }

    // Rewrite repo-local `branch.<br>.remote`, `branch.<br>.pushRemote`, and `remote.pushDefault`
    // without touching global config.
    let local_cfg = load_local_config(&cfg_path)?;
    if local_cfg.get("remote.pushdefault").as_deref() == Some(old_name.as_str()) {
        crate::cmd::setup::set_config_in_file_fast(
            &cfg_path,
            "remote.pushDefault",
            new_name,
            true,
        )?;
    }
    for br in local_cfg.subsections("branch") {
        let rkey = format!("branch.{}.remote", br);
        if local_cfg.get(&rkey).as_deref() == Some(old_name.as_str()) {
            crate::cmd::setup::set_config_in_file_fast(&cfg_path, &rkey, new_name, true)?;
        }
        let pkey_lookup = format!("branch.{}.pushremote", br);
        if local_cfg.get(&pkey_lookup).as_deref() == Some(old_name.as_str()) {
            let pkey_write = format!("branch.{}.pushRemote", br);
            crate::cmd::setup::set_config_in_file_fast(&cfg_path, &pkey_write, new_name, true)?;
        }
    }

    // Rename remote-tracking refs under `refs/remotes/<old>/` ONLY when `old_remote`
    // has fetch refspecs targeting `refs/remotes/<old>/` (preserves refs when the remote
    // used a non-default fetch refspec like `+refs/heads/*:refs/heads/origin/*`).
    let old_specs = old_remote.fetch_specs().unwrap_or_default();
    let has_default_tracking_spec = old_specs
        .iter()
        .any(|sp| !sp.negative && !sp.is_delete() && sp.dst.starts_with(&old_prefix));

    if has_default_tracking_spec {
        let _progress = Trace2ProgressGuard::enter(show_progress, "Renaming remote references");
        let tracking_refs = repo.refs().list(&old_prefix)?;
        let log_msg = format!("remote: renamed {} to {}", old_prefix, new_prefix);
        let mut to_delete = Vec::new();
        for entry in tracking_refs {
            let old_ref = entry.name().as_str();
            let Some(suffix) = old_ref.strip_prefix(&old_prefix) else {
                continue;
            };
            // Only rename refs matched by an old fetch refspec (plus `refs/remotes/<old>/HEAD`).
            let is_head = suffix == "HEAD";
            let matched = is_head
                || old_specs
                    .iter()
                    .any(|sp| !sp.negative && !sp.is_delete() && sp.map_reverse(old_ref).is_some());
            if !matched {
                continue;
            }
            let new_ref_str = format!("{}{}", new_prefix, suffix);
            let new_ref = RefName::new(&new_ref_str)?;
            match entry.value() {
                RefValue::Direct(oid) => {
                    repo.refs()
                        .update_no_deref(&new_ref, oid, None, Some(&log_msg))?;
                }
                RefValue::Symbolic(target) => {
                    let new_target = match target.strip_prefix(&old_prefix) {
                        Some(t) => format!("{}{}", new_prefix, t),
                        None => target.clone(),
                    };
                    repo.refs()
                        .set_symbolic(&new_ref, &new_target, Some(&log_msg))?;
                }
            }
            to_delete.push(entry.name().clone());
        }
        for old_r in to_delete {
            let _ = repo.refs().delete(&old_r, None);
        }
    }

    Ok(0)
}

fn remote_remove(repo: &mut Repo, args: &[String]) -> Result<i32, CliError> {
    if args.len() != 1 {
        return Err(CliError::usage("usage: git remote remove <name>"));
    }
    let name = &args[0];
    let common_dir = repo.paths().common_dir();
    let Some(target_remote) = resolve_remote_spec(repo.config(), Some(common_dir), name)? else {
        return Err(CliError::new(
            2,
            format!("error: No such remote: '{}'", name),
        ));
    };

    // Collect fetch refspecs of all OTHER configured remotes so we never delete tracking
    // refs owned by another remote (e.g. when removing a remote with `+refs/*:refs/*`).
    let all_remotes = list_all_remotes(repo.config(), Some(common_dir))?;
    let mut other_specs: Vec<(String, Vec<RefSpec>)> = Vec::new();
    for other in &all_remotes {
        if other.name == *name {
            continue;
        }
        let specs = other.fetch_specs().unwrap_or_default();
        other_specs.push((other.name.clone(), specs));
    }

    let target_specs = target_remote.fetch_specs().unwrap_or_default();
    let target_prefix = format!("refs/remotes/{}/", name);

    let mut refs_to_delete: Vec<RefName> = Vec::new();
    let mut skipped_branches: BTreeSet<String> = BTreeSet::new();

    for entry in repo.refs().list("refs/")? {
        let rname = entry.name().as_str();
        let tracked_by_target = rname.starts_with(&target_prefix)
            || target_specs
                .iter()
                .any(|sp| !sp.negative && !sp.is_delete() && sp.map_reverse(rname).is_some());
        if !tracked_by_target {
            continue;
        }
        let tracked_by_other = other_specs.iter().any(|(oname, ospecs)| {
            let oprefix = format!("refs/remotes/{}/", oname);
            rname.starts_with(&oprefix)
                || ospecs
                    .iter()
                    .any(|sp| !sp.negative && !sp.is_delete() && sp.map_reverse(rname).is_some())
        });
        if tracked_by_other {
            continue;
        }

        if rname.starts_with("refs/remotes/") {
            refs_to_delete.push(entry.name().clone());
        } else if let Some(br) = rname.strip_prefix("refs/heads/") {
            skipped_branches.insert(br.to_string());
        }
    }

    let cfg_path = repo.paths().config_path();
    let local_cfg = load_local_config(&cfg_path)?;

    if is_remote_configured(repo.config(), None, name) {
        Config::remove_section_in_file(&cfg_path, &format!("remote.{}", name))?;
    } else if let Some(legacy) = LegacyRemoteSpec::load(common_dir, name)? {
        let _ = fs::remove_file(&legacy.path);
    }

    // Remove repo-local `remote.pushDefault` only when it matches `name` (never touch global).
    if local_cfg.get("remote.pushdefault").as_deref() == Some(name.as_str()) {
        let _ = crate::cmd::setup::unset_config_in_file_fast(&cfg_path, "remote.pushDefault", true);
    }

    for br in local_cfg.subsections("branch") {
        let rkey = format!("branch.{}.remote", br);
        if local_cfg.get(&rkey).as_deref() == Some(name.as_str()) {
            let _ = crate::cmd::setup::unset_config_in_file_fast(&cfg_path, &rkey, true);
            let _ = crate::cmd::setup::unset_config_in_file_fast(
                &cfg_path,
                &format!("branch.{}.merge", br),
                true,
            );
        }
        let pkey = format!("branch.{}.pushremote", br);
        if local_cfg.get(&pkey).as_deref() == Some(name.as_str()) {
            let _ = crate::cmd::setup::unset_config_in_file_fast(
                &cfg_path,
                &format!("branch.{}.pushRemote", br),
                true,
            );
        }
    }

    for r in refs_to_delete {
        let _ = repo.refs().delete(&r, None);
    }

    if !skipped_branches.is_empty() {
        if skipped_branches.len() == 1 {
            eprintln!("Note: A branch outside the refs/remotes/ hierarchy was not removed;");
            eprintln!("to delete it, use:");
        } else {
            eprintln!("Note: Some branches outside the refs/remotes/ hierarchy were not removed;");
            eprintln!("to delete them, use:");
        }
        for br in skipped_branches {
            eprintln!("  git branch -d {}", br);
        }
    }

    Ok(0)
}

fn remote_set_head(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let mut opt_auto = false;
    let mut opt_delete = false;
    let mut positional: Vec<String> = Vec::new();
    let mut end_opts = false;

    for arg in args {
        if !end_opts {
            match arg.as_str() {
                "--" => {
                    end_opts = true;
                    continue;
                }
                "-a" | "--auto" => {
                    opt_auto = true;
                    continue;
                }
                "-d" | "--delete" => {
                    opt_delete = true;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for remote set-head",
                        other
                    )));
                }
                _ => {}
            }
        }
        positional.push(arg.clone());
    }

    if opt_auto && opt_delete {
        return Err(CliError::usage(
            "cannot specify both --auto and --delete",
        ));
    }
    let Some(name) = positional.first() else {
        return Err(CliError::usage(
            "usage: git remote set-head <name> (-a | --auto | -d | --delete | <branch>)",
        ));
    };
    let Some(rem) = resolve_remote_spec(repo.config(), Some(repo.paths().common_dir()), name)?
    else {
        return Err(CliError::new(
            2,
            format!("error: No such remote: '{}'", name),
        ));
    };

    let head_ref_name = format!("refs/remotes/{}/HEAD", name);
    let head_ref = RefName::new(&head_ref_name)?;

    if opt_delete {
        if positional.len() != 1 {
            return Err(CliError::usage("usage: git remote set-head <name> -d"));
        }
        if repo.refs().read(&head_ref_name)?.is_some() {
            repo.refs().delete(&head_ref, None)?;
        }
        return Ok(0);
    }

    if opt_auto {
        if positional.len() != 1 {
            return Err(CliError::usage("usage: git remote set-head <name> -a"));
        }
        let url = rem
            .effective_fetch_url(repo.config())
            .ok_or_else(|| CliError::fatal(format!("remote '{}' has no URL", name)))?;
        let fopts = FetchOptions {
            protocol: protocol_from_config(repo.config()),
            ..FetchOptions::default()
        };
        let remote_refs = ls_remote(&url, &fopts)?;
        let branch = resolve_head_branch_from_remote_refs(&remote_refs).ok_or_else(|| {
            CliError::fatal(format!("Cannot determine remote HEAD for '{}'", name))
        })?;
        let target = format!("refs/remotes/{}/{}", name, branch);
        repo.refs().set_symbolic(&head_ref, &target, None)?;
        println!("{}/HEAD set to {}", name, branch);
        return Ok(0);
    }

    if positional.len() != 2 {
        return Err(CliError::usage(
            "usage: git remote set-head <name> (-a | --auto | -d | --delete | <branch>)",
        ));
    }
    let branch = &positional[1];
    let target = format!("refs/remotes/{}/{}", name, branch);
    if repo.refs().resolve(&target)?.is_none() {
        return Err(CliError::fatal(format!("Not a valid ref: {}", target)));
    }
    repo.refs().set_symbolic(&head_ref, &target, None)?;
    Ok(0)
}

fn resolve_head_branch_from_remote_refs(remote_refs: &[RemoteRef]) -> Option<String> {
    if let Some(head) = remote_refs.iter().find(|r| r.name == "HEAD") {
        if let Some(ref sym) = head.symref_target {
            if let Some(br) = sym.strip_prefix("refs/heads/") {
                return Some(br.to_string());
            }
        }
        if !head.id.is_null() {
            if let Some(matched) = remote_refs
                .iter()
                .find(|r| r.name.starts_with("refs/heads/") && r.id == head.id)
            {
                return matched.name.strip_prefix("refs/heads/").map(str::to_string);
            }
        }
    }
    None
}

fn remote_set_branches(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let mut add_mode = false;
    let mut positional: Vec<String> = Vec::new();
    let mut end_opts = false;

    for arg in args {
        if !end_opts {
            match arg.as_str() {
                "--" => {
                    end_opts = true;
                    continue;
                }
                "--add" => {
                    add_mode = true;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for remote set-branches",
                        other
                    )));
                }
                _ => {}
            }
        }
        positional.push(arg.clone());
    }

    if positional.len() < 2 {
        return Err(CliError::usage(
            "usage: git remote set-branches [--add] <name> <branch>...",
        ));
    }
    let name = &positional[0];
    let Some(rem) = resolve_remote_spec(repo.config(), Some(repo.paths().common_dir()), name)?
    else {
        return Err(CliError::new(
            2,
            format!("error: No such remote: '{}'", name),
        ));
    };

    let is_mirror = rem.mirror
        || rem
            .fetch
            .iter()
            .any(|s| s == "+refs/*:refs/*" || s == "refs/*:refs/*");

    let cfg_path = repo.paths().config_path();
    let key = format!("remote.{}.fetch", name);
    if !add_mode {
        let _ = crate::cmd::setup::unset_config_in_file_fast(&cfg_path, &key, true)?;
    }
    for br in &positional[1..] {
        let spec = if is_mirror {
            format_mirror_fetch_track_spec(br)
        } else {
            format!("+refs/heads/{}:refs/remotes/{}/{}", br, name, br)
        };
        crate::cmd::setup::add_config_in_file_fast(&cfg_path, &key, &spec)?;
    }

    Ok(0)
}

fn remote_get_url(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let mut push_mode = false;
    let mut all_mode = false;
    let mut positional: Vec<String> = Vec::new();
    let mut end_opts = false;

    for arg in args {
        if !end_opts {
            match arg.as_str() {
                "--" => {
                    end_opts = true;
                    continue;
                }
                "--push" => {
                    push_mode = true;
                    continue;
                }
                "--all" => {
                    all_mode = true;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for remote get-url",
                        other
                    )));
                }
                _ => {}
            }
        }
        positional.push(arg.clone());
    }

    if positional.len() != 1 {
        return Err(CliError::usage(
            "usage: git remote get-url [--push] [--all] <name>",
        ));
    }
    let name = &positional[0];
    let common_dir = repo.paths().common_dir();
    if !is_remote_configured(repo.config(), Some(common_dir), name) {
        return Err(CliError::new(
            2,
            format!("error: No such remote '{}'", name),
        ));
    }

    let urls = if push_mode {
        remote_push_urls(repo.config(), common_dir, name)
    } else {
        remote_fetch_urls(repo.config(), common_dir, name)
    };
    if urls.is_empty() {
        return Err(CliError::fatal(format!(
            "no URL configured for remote '{}'",
            name
        )));
    }
    if all_mode {
        for u in urls {
            println!("{}", u);
        }
    } else {
        println!("{}", urls[0]);
    }
    Ok(0)
}

fn remote_set_url(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let mut push_mode = false;
    let mut add_mode = false;
    let mut delete_mode = false;
    let mut positional: Vec<String> = Vec::new();
    let mut end_opts = false;

    for arg in args {
        if !end_opts {
            match arg.as_str() {
                "--" => {
                    end_opts = true;
                    continue;
                }
                "--push" => {
                    push_mode = true;
                    continue;
                }
                "--add" => {
                    add_mode = true;
                    continue;
                }
                "--delete" => {
                    delete_mode = true;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for remote set-url",
                        other
                    )));
                }
                _ => {}
            }
        }
        positional.push(arg.clone());
    }

    if add_mode && delete_mode {
        return Err(CliError::usage("--add --delete doesn't make sense"));
    }

    if positional.len() < 2 || positional.len() > 3 {
        return Err(CliError::usage(
            "usage: git remote set-url [--push] <name> <newurl> [<oldurl>]",
        ));
    }

    let name = &positional[0];
    if !is_remote_configured(repo.config(), Some(repo.paths().common_dir()), name) {
        return Err(CliError::new(
            2,
            format!("error: No such remote '{}'", name),
        ));
    }

    let cfg_path = repo.paths().config_path();
    let key = if push_mode {
        format!("remote.{}.pushurl", name)
    } else {
        format!("remote.{}.url", name)
    };

    if add_mode {
        if positional.len() != 2 {
            return Err(CliError::usage(
                "usage: git remote set-url --add [--push] <name> <newurl>",
            ));
        }
        crate::cmd::setup::add_config_in_file_fast(&cfg_path, &key, &positional[1])?;
        return Ok(0);
    }

    let existing = repo.config().get_all(&key);

    if delete_mode {
        if positional.len() != 2 {
            return Err(CliError::usage(
                "usage: git remote set-url --delete [--push] <name> <url>",
            ));
        }
        let pat = &positional[1];
        let re = PosixRegex::compile(pat.as_bytes(), true, false)
            .map_err(|_| CliError::fatal(format!("Invalid URL regex: {}", pat)))?;
        let remaining: Vec<String> = existing
            .iter()
            .filter(|u| re.find(u.as_bytes()).is_none())
            .cloned()
            .collect();
        if remaining.len() == existing.len() {
            return Err(CliError::fatal(format!("No such URL found: {}", pat)));
        }
        if !push_mode && remaining.is_empty() {
            return Err(CliError::fatal("Will not delete all non-push URLs"));
        }
        crate::cmd::setup::unset_config_in_file_fast(&cfg_path, &key, true)?;
        for u in remaining {
            crate::cmd::setup::add_config_in_file_fast(&cfg_path, &key, &u)?;
        }
        return Ok(0);
    }

    let new_url = &positional[1];
    if let Some(old_pat) = positional.get(2) {
        let re = PosixRegex::compile(old_pat.as_bytes(), true, false)
            .map_err(|_| CliError::fatal(format!("Invalid URL regex: {}", old_pat)))?;
        let mut matched = false;
        let updated: Vec<String> = existing
            .iter()
            .map(|u| {
                if re.find(u.as_bytes()).is_some() {
                    matched = true;
                    new_url.clone()
                } else {
                    u.clone()
                }
            })
            .collect();
        if !matched {
            return Err(CliError::fatal(format!("No such URL found: {}", old_pat)));
        }
        crate::cmd::setup::unset_config_in_file_fast(&cfg_path, &key, true)?;
        for u in updated {
            crate::cmd::setup::add_config_in_file_fast(&cfg_path, &key, &u)?;
        }
    } else if existing.len() <= 1 {
        crate::cmd::setup::set_config_in_file_fast(&cfg_path, &key, new_url, true)?;
    } else {
        // Replace first URL, preserve remaining.
        let mut updated = existing;
        updated[0] = new_url.clone();
        crate::cmd::setup::unset_config_in_file_fast(&cfg_path, &key, true)?;
        for u in updated {
            crate::cmd::setup::add_config_in_file_fast(&cfg_path, &key, &u)?;
        }
    }

    Ok(0)
}

fn branch_is_rebase(config: &Config, branch: &str) -> bool {
    let key = format!("branch.{}.rebase", branch);
    match config.get(&key) {
        None => false,
        Some(v) => {
            let lower = v.trim().to_ascii_lowercase();
            !matches!(lower.as_str(), "" | "false" | "0" | "no" | "off")
        }
    }
}

/// Parses a single push refspec entry for `remote show`, supporting `:` / `+:` matching.
#[derive(Debug)]
enum ShowPushSpec {
    Matching { force: bool },
    Explicit { force: bool, src: String, dst: String },
}

fn parse_show_push_spec(raw: &str) -> Option<ShowPushSpec> {
    if raw.starts_with('^') {
        return None;
    }
    let (force, body) = match raw.strip_prefix('+') {
        Some(rest) => (true, rest),
        None => (false, raw),
    };
    if body == ":" {
        return Some(ShowPushSpec::Matching { force });
    }
    match body.split_once(':') {
        Some((src, dst)) => {
            if src.is_empty() {
                None
            } else {
                let eff_dst = if dst.is_empty() { src } else { dst };
                Some(ShowPushSpec::Explicit {
                    force,
                    src: src.to_string(),
                    dst: eff_dst.to_string(),
                })
            }
        }
        None => {
            if body.is_empty() {
                None
            } else {
                Some(ShowPushSpec::Explicit {
                    force,
                    src: body.to_string(),
                    dst: body.to_string(),
                })
            }
        }
    }
}

fn resolve_local_push_ref(repo: &Repo, spec: &str) -> Result<Option<(String, ObjectId)>, CliError> {
    if spec.starts_with("refs/") {
        if let Some(oid) = repo.refs().resolve(spec)? {
            return Ok(Some((spec.to_string(), oid)));
        }
        return Ok(None);
    }
    for prefix in ["refs/heads/", "refs/tags/", "refs/"] {
        let full = format!("{}{}", prefix, spec);
        if let Some(oid) = repo.refs().resolve(&full)? {
            return Ok(Some((full, oid)));
        }
    }
    Ok(None)
}

fn qualify_push_dst(dst: &str, resolved_src: &str) -> String {
    if dst.starts_with("refs/") {
        return dst.to_string();
    }
    if resolved_src.starts_with("refs/tags/") {
        format!("refs/tags/{}", dst)
    } else {
        format!("refs/heads/{}", dst)
    }
}

fn remote_show(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let mut no_query = false;
    let mut names: Vec<String> = Vec::new();
    let mut end_opts = false;

    for arg in args {
        if !end_opts {
            match arg.as_str() {
                "--" => {
                    end_opts = true;
                    continue;
                }
                "-n" => {
                    no_query = true;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for remote show",
                        other
                    )));
                }
                _ => {}
            }
        }
        names.push(arg.clone());
    }

    if names.is_empty() {
        return remote_list(repo, false);
    }

    let common_dir = repo.paths().common_dir();
    for name in &names {
        let Some(rem) = resolve_remote_spec(repo.config(), Some(common_dir), name)? else {
            return Err(CliError::fatal(format!(
                "'{}' does not appear to be a git repository",
                name
            )));
        };
        let fetch_url = rem
            .effective_fetch_url(repo.config())
            .unwrap_or_else(|| "(no URL)".to_string());
        let push_url = rem
            .effective_push_url(repo.config())
            .unwrap_or_else(|| fetch_url.clone());

        println!("* remote {}", name);
        println!("  Fetch URL: {}", fetch_url);
        println!("  Push  URL: {}", push_url);

        let specs = rem.fetch_specs()?;
        let mut queried_remote_refs: Option<Vec<RemoteRef>> = None;

        if no_query {
            println!("  HEAD branch: (not queried)");
            if !specs.is_empty() {
                let mut branches: BTreeSet<String> = BTreeSet::new();
                for entry in repo.refs().list("refs/")? {
                    if matches!(entry.value(), RefValue::Symbolic(_)) {
                        continue;
                    }
                    let local_name = entry.name().as_str();
                    for sp in &specs {
                        if sp.negative || sp.is_delete() || sp.dst.is_empty() {
                            continue;
                        }
                        if let Some(src) = sp.map_reverse(local_name) {
                            if let Some(br) = src.strip_prefix("refs/heads/") {
                                branches.insert(br.to_string());
                            }
                        }
                    }
                }
                if !branches.is_empty() {
                    if branches.len() == 1 {
                        println!("  Remote branch: (status not queried)");
                    } else {
                        println!("  Remote branches: (status not queried)");
                    }
                    for br in branches {
                        println!("    {}", br);
                    }
                }
            }
        } else {
            let fopts = FetchOptions {
                protocol: protocol_from_config(repo.config()),
                ..FetchOptions::default()
            };
            let remote_refs = ls_remote(&fetch_url, &fopts)?;
            let head_br = resolve_head_branch_from_remote_refs(&remote_refs)
                .unwrap_or_else(|| "(unknown)".to_string());
            println!("  HEAD branch: {}", head_br);

            if !specs.is_empty() {
                let remote_heads: BTreeSet<String> = remote_refs
                    .iter()
                    .filter(|r| !r.id.is_null())
                    .filter_map(|r| r.name.strip_prefix("refs/heads/").map(str::to_string))
                    .collect();

                let mut statuses: BTreeMap<String, String> = BTreeMap::new();
                for br in &remote_heads {
                    let full = format!("refs/heads/{}", br);
                    if is_excluded_by_negative(&specs, &full) {
                        statuses.insert(br.clone(), "skipped".to_string());
                    } else if let Some((dst, _)) = map_ref_with_specs(&specs, &full) {
                        if repo.refs().resolve(&dst)?.is_some() {
                            statuses.insert(br.clone(), "tracked".to_string());
                        } else {
                            statuses.insert(
                                br.clone(),
                                format!("new (next fetch will store in remotes/{})", name),
                            );
                        }
                    }
                }

                for entry in repo.refs().list("refs/")? {
                    if matches!(entry.value(), RefValue::Symbolic(_)) {
                        continue;
                    }
                    let local_name = entry.name().as_str();
                    for sp in &specs {
                        if sp.negative || sp.is_delete() || sp.dst.is_empty() {
                            continue;
                        }
                        if let Some(src) = sp.map_reverse(local_name) {
                            if let Some(br) = src.strip_prefix("refs/heads/") {
                                if !remote_heads.contains(br) && !statuses.contains_key(br) {
                                    statuses.insert(
                                        br.to_string(),
                                        "stale (use 'git remote prune' to remove)".to_string(),
                                    );
                                }
                            }
                            break;
                        }
                    }
                }

                if !statuses.is_empty() {
                    if statuses.len() == 1 {
                        println!("  Remote branch:");
                    } else {
                        println!("  Remote branches:");
                    }
                    let width = statuses.keys().map(|k| k.len()).max().unwrap_or(0);
                    for (br, st) in statuses {
                        println!("    {:<width$} {}", br, st, width = width);
                    }
                }
            }

            queried_remote_refs = Some(remote_refs);
        }

        // Local branches configured for `git pull`.
        struct PullBranchInfo {
            branch: String,
            targets: Vec<String>,
            rebase: bool,
        }
        let mut pull_branches: Vec<PullBranchInfo> = Vec::new();
        for br in repo.config().subsections("branch") {
            if repo
                .config()
                .get(&format!("branch.{}.remote", br))
                .as_deref()
                == Some(name.as_str())
            {
                let mut targets: Vec<String> = Vec::new();
                for raw in repo.config().get_all(&format!("branch.{}.merge", br)) {
                    for tok in raw.split_whitespace() {
                        targets.push(short_ref_display(tok).to_string());
                    }
                }
                if !targets.is_empty() {
                    pull_branches.push(PullBranchInfo {
                        rebase: branch_is_rebase(repo.config(), &br),
                        branch: br,
                        targets,
                    });
                }
            }
        }
        pull_branches.sort_by(|a, b| a.branch.cmp(&b.branch));

        if !pull_branches.is_empty() {
            if pull_branches.len() == 1 {
                println!("  Local branch configured for 'git pull':");
            } else {
                println!("  Local branches configured for 'git pull':");
            }
            let width = pull_branches
                .iter()
                .map(|p| p.branch.len())
                .max()
                .unwrap_or(0);
            let any_rebase = pull_branches.iter().any(|p| p.rebase);
            for item in &pull_branches {
                if item.rebase {
                    println!(
                        "    {:<width$} rebases onto remote {}",
                        item.branch,
                        item.targets[0],
                        width = width
                    );
                } else if any_rebase {
                    println!(
                        "    {:<width$}  merges with remote {}",
                        item.branch,
                        item.targets[0],
                        width = width
                    );
                } else {
                    println!(
                        "    {:<width$} merges with remote {}",
                        item.branch,
                        item.targets[0],
                        width = width
                    );
                }
                let extra_indent = if any_rebase { 5 } else { 4 };
                let pad = " ".repeat(4 + width + extra_indent);
                for extra in &item.targets[1..] {
                    println!("{}and with remote {}", pad, extra);
                }
            }
        }

        // Local refs configured for `git push`.
        if no_query {
            let mut push_rows: Vec<(String, &'static str, String)> = Vec::new();
            for raw in &rem.push {
                if let Some(sp) = parse_show_push_spec(raw) {
                    match sp {
                        ShowPushSpec::Matching { force } => {
                            let verb = if force { "forces to" } else { "pushes to" };
                            push_rows.push(("(matching)".to_string(), verb, "(matching)".to_string()));
                        }
                        ShowPushSpec::Explicit { force, src, dst } => {
                            let verb = if force { "forces to" } else { "pushes to" };
                            push_rows.push((src, verb, dst));
                        }
                    }
                }
            }
            if !push_rows.is_empty() {
                if push_rows.len() == 1 {
                    println!("  Local ref configured for 'git push' (status not queried):");
                } else {
                    println!("  Local refs configured for 'git push' (status not queried):");
                }
                let ws = push_rows.iter().map(|r| r.0.len()).max().unwrap_or(0);
                for (src, verb, dst) in push_rows {
                    println!("    {:<ws$} {} {}", src, verb, dst, ws = ws);
                }
            }
        } else if let Some(ref remote_refs) = queried_remote_refs {
            let remote_map: HashMap<&str, ObjectId> = remote_refs
                .iter()
                .filter(|r| !r.id.is_null())
                .map(|r| (r.name.as_str(), r.id))
                .collect();

            // Collect (short_src, short_dst, force, status) pairs.
            let mut push_items: Vec<(String, String, bool, &'static str)> = Vec::new();
            let mut seen_pairs: HashSet<(String, String)> = HashSet::new();

            let mut add_pair = |local_full: &str, local_oid: ObjectId, dst_full: &str, force: bool| {
                let s_src = short_ref_display(local_full).to_string();
                let s_dst = short_ref_display(dst_full).to_string();
                if !seen_pairs.insert((s_src.clone(), s_dst.clone())) {
                    return;
                }
                let status = match remote_map.get(dst_full).copied() {
                    None => "(create)",
                    Some(rem_oid) if rem_oid == local_oid => "(up to date)",
                    Some(rem_oid) if is_ancestor_in_odb(repo.odb(), rem_oid, local_oid) => {
                        "(fast-forwardable)"
                    }
                    Some(_) => "(local out of date)",
                };
                push_items.push((s_src, s_dst, force, status));
            };

            if !rem.push.is_empty() {
                for raw in &rem.push {
                    let Some(sp) = parse_show_push_spec(raw) else {
                        continue;
                    };
                    match sp {
                        ShowPushSpec::Matching { force } => {
                            for entry in repo.refs().list("refs/heads/")? {
                                if matches!(entry.value(), RefValue::Symbolic(_)) {
                                    continue;
                                }
                                let local_name = entry.name().as_str();
                                if remote_map.contains_key(local_name) {
                                    if let Some(oid) = repo.refs().resolve(local_name)? {
                                        add_pair(local_name, oid, local_name, force);
                                    }
                                }
                            }
                        }
                        ShowPushSpec::Explicit { force, src, dst } => {
                            if src.contains('*') && dst.contains('*') {
                                if let Ok(parsed) = parse_refspec(raw) {
                                    for entry in repo.refs().list("refs/")? {
                                        if matches!(entry.value(), RefValue::Symbolic(_)) {
                                            continue;
                                        }
                                        let lname = entry.name().as_str();
                                        if let Some(mapped) = parsed.map(lname) {
                                            if let Some(oid) = repo.refs().resolve(lname)? {
                                                add_pair(lname, oid, &mapped, force);
                                            }
                                        }
                                    }
                                }
                            } else if let Some((local_full, oid)) =
                                resolve_local_push_ref(repo, &src)?
                            {
                                let dst_full = qualify_push_dst(&dst, &local_full);
                                add_pair(&local_full, oid, &dst_full, force);
                            }
                        }
                    }
                }
            }

            push_items.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            if !push_items.is_empty() {
                if push_items.len() == 1 {
                    println!("  Local ref configured for 'git push':");
                } else {
                    println!("  Local refs configured for 'git push':");
                }
                let ws = push_items.iter().map(|i| i.0.len()).max().unwrap_or(0);
                let wd = push_items.iter().map(|i| i.1.len()).max().unwrap_or(0);
                for (src, dst, force, status) in push_items {
                    let verb = if force { "forces to" } else { "pushes to" };
                    println!(
                        "    {:<ws$} {} {:<wd$} {}",
                        src,
                        verb,
                        dst,
                        status,
                        ws = ws,
                        wd = wd
                    );
                }
            }
        }
    }

    Ok(0)
}

fn remote_prune(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let mut dry_run = false;
    let mut names: Vec<String> = Vec::new();
    let mut end_opts = false;

    for arg in args {
        if !end_opts {
            match arg.as_str() {
                "--" => {
                    end_opts = true;
                    continue;
                }
                "-n" | "--dry-run" => {
                    dry_run = true;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for remote prune",
                        other
                    )));
                }
                _ => {}
            }
        }
        names.push(arg.clone());
    }

    if names.is_empty() {
        return Err(CliError::usage(
            "usage: git remote prune [--dry-run] <name>...",
        ));
    }

    let common_dir = repo.paths().common_dir();
    for name in &names {
        let Some(rem) = resolve_remote_spec(repo.config(), Some(common_dir), name)? else {
            return Err(CliError::fatal(format!(
                "'{}' does not appear to be a git repository",
                name
            )));
        };
        let url = rem
            .effective_fetch_url(repo.config())
            .ok_or_else(|| CliError::fatal(format!("remote '{}' has no URL", name)))?;
        let fopts = FetchOptions {
            protocol: protocol_from_config(repo.config()),
            ..FetchOptions::default()
        };
        let remote_refs = ls_remote(&url, &fopts)?;
        let remote_set: HashSet<&str> = remote_refs
            .iter()
            .filter(|r| !r.id.is_null())
            .map(|r| r.name.as_str())
            .collect();

        let specs = rem.fetch_specs()?;
        let local_refs = repo.refs().list("refs/")?;
        let mut pruned: Vec<RefName> = Vec::new();

        for entry in local_refs {
            if matches!(entry.value(), RefValue::Symbolic(_)) {
                continue;
            }
            let local_name = entry.name().as_str();
            for spec in &specs {
                if spec.negative || spec.is_delete() || spec.dst.is_empty() {
                    continue;
                }
                if let Some(src) = spec.map_reverse(local_name) {
                    if !remote_set.contains(src.as_str()) {
                        pruned.push(entry.name().clone());
                    }
                    break;
                }
            }
        }

        if !pruned.is_empty() {
            println!("Pruning {}", name);
            println!("URL: {}", url);
            let pruned_names: HashSet<String> =
                pruned.iter().map(|r| r.as_str().to_string()).collect();

            for r in &pruned {
                let short = short_ref_display(r.as_str());
                if dry_run {
                    println!(" * [would prune] {}", short);
                } else {
                    repo.refs().delete(r, None)?;
                    println!(" * [pruned] {}", short);
                }
            }

            // Warn if any symbolic ref under `refs/remotes/<name>/` now points to a pruned ref.
            let sym_prefix = format!("refs/remotes/{}/", name);
            for entry in repo.refs().list(&sym_prefix)? {
                if let RefValue::Symbolic(target) = entry.value() {
                    if pruned_names.contains(target.as_str()) {
                        if dry_run {
                            eprintln!(
                                "warning: {} will become dangling!",
                                entry.name().as_str()
                            );
                        } else {
                            eprintln!(
                                "warning: {} has become dangling!",
                                entry.name().as_str()
                            );
                        }
                    }
                }
            }
        }
    }

    Ok(0)
}

fn remote_update(repo: &mut Repo, opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut prune = false;
    let mut targets: Vec<String> = Vec::new();
    let mut end_opts = false;

    for arg in args {
        if !end_opts {
            match arg.as_str() {
                "--" => {
                    end_opts = true;
                    continue;
                }
                "-p" | "--prune" => {
                    prune = true;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for remote update",
                        other
                    )));
                }
                _ => {}
            }
        }
        targets.push(arg.clone());
    }

    let common_dir = repo.paths().common_dir();
    let collect_default_group = |out: &mut Vec<String>| -> Result<(), CliError> {
        let default_vals = repo.config().get_all("remotes.default");
        if !default_vals.is_empty() {
            for val in default_vals {
                for item in val.split_whitespace() {
                    out.push(item.to_string());
                }
            }
        } else {
            for rem in list_all_remotes(repo.config(), Some(common_dir))? {
                let skip = config_bool(
                    repo.config(),
                    &format!("remote.{}.skipdefaultupdate", rem.name),
                    false,
                );
                if !skip {
                    out.push(rem.name);
                }
            }
        }
        Ok(())
    };

    let mut remotes_to_fetch: Vec<String> = Vec::new();
    if targets.is_empty() {
        collect_default_group(&mut remotes_to_fetch)?;
    } else {
        for t in targets {
            let grp_vals = repo.config().get_all(&format!("remotes.{}", t));
            if !grp_vals.is_empty() {
                for val in grp_vals {
                    for item in val.split_whitespace() {
                        remotes_to_fetch.push(item.to_string());
                    }
                }
            } else if t == "default"
                && !is_remote_configured(repo.config(), Some(common_dir), "default")
            {
                collect_default_group(&mut remotes_to_fetch)?;
            } else {
                remotes_to_fetch.push(t);
            }
        }
    }

    for rname in remotes_to_fetch {
        println!("Fetching {}", rname);
        let mut fargs = Vec::new();
        if prune {
            fargs.push("--prune".to_string());
        }
        fargs.push(rname);
        cmd_fetch(opts, &fargs)?;
    }

    Ok(0)
}

// ============================================================================
// 2. `ls-remote` subcommand
// ============================================================================

/// Returns `true` when an `ls-remote --sort=<key>` field does NOT require object data.
fn sort_field_is_ref_only(field: &str) -> bool {
    let base = field.split(':').next().unwrap_or(field);
    matches!(
        base,
        "refname" | "objectname" | "symref" | "flag" | "HEAD" | "version" | "v"
    )
}

fn remote_read_error(repo_err: CliError) -> CliError {
    let first = if repo_err.message.starts_with("fatal:") || repo_err.message.starts_with("error:")
    {
        repo_err.message
    } else {
        format!("fatal: {}", repo_err.message)
    };
    CliError::fatal(format!(
        "{}\nfatal: Could not read from remote repository.\n\nPlease make sure you have the correct access rights\nand the repository exists.",
        first
    ))
}

/// Entry point for `git ls-remote`.
pub(crate) fn cmd_ls_remote(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut heads_only = false;
    let mut tags_only = false;
    let mut refs_only = false;
    let mut show_symref = false;
    let mut get_url_only = false;
    let mut exit_code_mode = false;
    let mut sort_key: Option<String> = None;
    let mut upload_pack_exec: Option<String> = None;
    let mut quiet = false;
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
                "-h" | "--heads" => {
                    heads_only = true;
                    i += 1;
                    continue;
                }
                "-t" | "--tags" => {
                    tags_only = true;
                    i += 1;
                    continue;
                }
                "--refs" => {
                    refs_only = true;
                    i += 1;
                    continue;
                }
                "--symref" => {
                    show_symref = true;
                    i += 1;
                    continue;
                }
                "--get-url" => {
                    get_url_only = true;
                    i += 1;
                    continue;
                }
                "--exit-code" => {
                    exit_code_mode = true;
                    i += 1;
                    continue;
                }
                "-q" | "--quiet" => {
                    quiet = true;
                    i += 1;
                    continue;
                }
                "--sort" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--sort' requires a value"))?;
                    sort_key = Some(v.clone());
                    i += 1;
                    continue;
                }
                "--upload-pack" | "--exec" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--upload-pack' requires a value"))?;
                    upload_pack_exec = Some(v.clone());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--sort=") => {
                    sort_key = Some(other["--sort=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--upload-pack=") => {
                    upload_pack_exec = Some(other["--upload-pack=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--exec=") => {
                    upload_pack_exec = Some(other["--exec=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for ls-remote",
                        other
                    )));
                }
                _ => {}
            }
        }
        positional.push(arg.to_string());
        i += 1;
    }

    let maybe_repo = Repo::discover_optional(opts)?;
    let config = match &maybe_repo {
        Some(r) => r.config().clone(),
        None => Repo::open_with_config_only(opts)?,
    };

    // Fail gracefully when `--sort=<field>` needs object access outside a repository.
    if maybe_repo.is_none() {
        if let Some(ref key) = sort_key {
            let stripped = key.strip_prefix('-').unwrap_or(key.as_str());
            if !sort_field_is_ref_only(stripped) {
                return Err(CliError::fatal(format!(
                    "not a git repository, but the field '{}' requires access to object data",
                    stripped
                )));
            }
        }
    }

    let omitted_remote = positional.is_empty();
    let (remote_arg, patterns): (String, Vec<String>) = if let Some(first) = positional.first() {
        (first.clone(), positional[1..].to_vec())
    } else if let Some(ref r) = maybe_repo {
        let default_rem =
            default_fetch_remote_name(r.refs(), r.config(), Some(r.paths().common_dir()))
                .ok_or_else(|| CliError::fatal("No remote configured to list refs from."))?;
        (default_rem, Vec::new())
    } else {
        return Err(CliError::fatal("No remote configured to list refs from."));
    };

    let common_dir_opt = maybe_repo.as_ref().map(|r| r.paths().common_dir());
    let resolved_url = if let Some(rem) = resolve_remote_spec(&config, common_dir_opt, &remote_arg)?
    {
        rem.effective_fetch_url(&config)
            .unwrap_or_else(|| remote_arg.clone())
    } else {
        rewrite_url_with_config(&remote_arg, &config, false)
    };

    if get_url_only {
        println!("{}", resolved_url);
        return Ok(0);
    }

    let strict_upload_pack = upload_pack_is_strict(upload_pack_exec.as_deref());
    let mut local_target_git_dir: Option<std::path::PathBuf> = None;
    let parsed = match parse_url(&resolved_url)? {
        Url::Local { path } => {
            let gd = resolve_local_repo_path(Path::new(&path), strict_upload_pack)
                .map_err(remote_read_error)?;
            let abs = absolutize_path(&gd)?;
            local_target_git_dir = Some(abs.clone());
            Url::Local {
                path: abs.to_string_lossy().into_owned(),
            }
        }
        Url::File { path } => {
            let gd = resolve_local_repo_path(Path::new(&path), strict_upload_pack)
                .map_err(remote_read_error)?;
            let abs = absolutize_path(&gd)?;
            local_target_git_dir = Some(abs.clone());
            Url::File {
                path: abs.to_string_lossy().into_owned(),
            }
        }
        other => other,
    };

    if omitted_remote && !quiet {
        eprintln!("From {}", resolved_url);
    }

    let proto = effective_client_protocol(&config);
    let mut transport = connect_for_service(&parsed, Service::UploadPack, proto)?;
    let actual_proto = transport.protocol_version();
    let mut refs = transport.refs()?;

    // Apply `transfer.hiderefs` / `uploadpack.hiderefs` configured on the target repository
    // for local / `file://` transports (covering both protocol v0/v1 and v2).
    if let Some(ref target_gd) = local_target_git_dir {
        let mut target_cfg = Config::load(target_gd)?;
        for (k, v) in &opts.config_overrides {
            target_cfg.add_command_override(k, v.as_deref());
        }
        let hide_matcher = HideRefsMatcher::from_config(&target_cfg, "uploadpack");
        if !hide_matcher.is_empty() {
            refs.retain(|r| !hide_matcher.is_hidden(&r.name));
        }
    }

    // In protocol v0/v1, upload-pack only advertises `symref=HEAD:<target>` (not non-HEAD symrefs).
    if actual_proto != ProtocolVersion::V2 {
        for r in &mut refs {
            if r.name != "HEAD" {
                r.symref_target = None;
            }
        }
    }

    // Filter by `--heads`, `--tags`, `--refs`.
    refs.retain(|r| {
        if heads_only || tags_only {
            let is_head = r.name.starts_with("refs/heads/");
            let is_tag = r.name.starts_with("refs/tags/");
            (heads_only && is_head) || (tags_only && is_tag)
        } else if refs_only {
            r.name.starts_with("refs/")
        } else {
            true
        }
    });

    // Filter by patterns.
    if !patterns.is_empty() {
        refs.retain(|r| {
            patterns
                .iter()
                .any(|p| matches_ls_remote_pattern(&r.name, p))
        });
    }

    // Sort refs according to `--sort=<key>` (or default refname order with HEAD first).
    if let Some(ref key) = sort_key {
        let (desc, field) = match key.strip_prefix('-') {
            Some(f) => (true, f),
            None => (false, key.as_str()),
        };
        refs.sort_by(|a, b| {
            let ord = match field {
                "refname" => a.name.cmp(&b.name),
                "version:refname" | "v:refname" => version_cmp(&a.name, &b.name),
                "objectname" => a.id.to_hex().cmp(&b.id.to_hex()),
                _ => a.name.cmp(&b.name),
            };
            if desc {
                ord.reverse()
            } else {
                ord
            }
        });
    } else {
        refs.sort_by(|a, b| {
            let a_head = a.name == "HEAD";
            let b_head = b.name == "HEAD";
            match (a_head, b_head) {
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                _ => a.name.cmp(&b.name),
            }
        });
    }

    let mut emitted = 0usize;
    for r in &refs {
        if show_symref {
            if let Some(ref target) = r.symref_target {
                println!("ref: {}\t{}", target, r.name);
                emitted += 1;
            }
        }
        if !r.id.is_null() {
            println!("{}\t{}", r.id.to_hex(), r.name);
            emitted += 1;
            if !refs_only {
                if let Some(peeled) = r.peeled {
                    println!("{}\t{}^{{}}", peeled.to_hex(), r.name);
                    emitted += 1;
                }
            }
        }
    }

    if exit_code_mode && emitted == 0 {
        return Ok(2);
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::transport::LegacyRemoteKind;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TmpDir(PathBuf);
    impl TmpDir {
        fn new(label: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "rgit-remote-test-{}-{}-{}",
                label,
                std::process::id(),
                seq
            ));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            TmpDir(p)
        }
    }
    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn valid_remote_name_rejects_bad_refname_syntax() {
        assert!(valid_remote_name("origin"));
        assert!(valid_remote_name("my/remote"));
        assert!(!valid_remote_name(""));
        assert!(!valid_remote_name("invalid...name"));
        assert!(!valid_remote_name("some:url"));
        assert!(!valid_remote_name("/leading"));
        assert!(!valid_remote_name("trailing/"));
    }

    #[test]
    fn hide_refs_matcher_supports_negation_and_mixed_sections() {
        let cfg = Config::parse(
            "[uploadpack]\n\thiderefs = refs/tags\n[transfer]\n\thiderefs = !refs/tags/magic\n\thiderefs = refs/tags/magic/one\n",
        )
        .unwrap();
        let m = HideRefsMatcher::from_config(&cfg, "uploadpack");
        assert!(!m.is_hidden("refs/heads/main"));
        assert!(m.is_hidden("refs/tags/v1"));
        assert!(!m.is_hidden("refs/tags/magic/two"));
        assert!(m.is_hidden("refs/tags/magic/one"));
        assert!(!m.is_hidden("refs/tags/magic/one-extra"));
        assert!(m.is_hidden("refs/tags/magic/one/sub"));
    }

    #[test]
    fn legacy_remote_spec_loads_remotes_and_branches_files() {
        let tmp = TmpDir::new("legacy");
        let gd = tmp.0.join(".git");
        fs::create_dir_all(gd.join("remotes")).unwrap();
        fs::create_dir_all(gd.join("branches")).unwrap();

        fs::write(
            gd.join("remotes/origin"),
            "URL: /tmp/one\nPush: refs/heads/main:refs/heads/up\nPull: refs/heads/main:refs/heads/origin\n",
        )
        .unwrap();
        fs::write(gd.join("branches/br"), "quux#foom\n").unwrap();
        fs::write(gd.join("branches/br_default"), "../.git\n").unwrap();

        let rem = LegacyRemoteSpec::load(&gd, "origin").unwrap().unwrap();
        assert_eq!(rem.kind, LegacyRemoteKind::Remotes);
        assert_eq!(rem.urls, vec!["/tmp/one"]);
        assert_eq!(rem.fetch, vec!["refs/heads/main:refs/heads/origin"]);
        assert_eq!(rem.push, vec!["refs/heads/main:refs/heads/up"]);

        let br = LegacyRemoteSpec::load(&gd, "br").unwrap().unwrap();
        assert_eq!(br.kind, LegacyRemoteKind::Branches);
        assert_eq!(br.urls, vec!["quux"]);
        assert_eq!(br.fetch, vec!["refs/heads/foom:refs/heads/br"]);
        assert_eq!(br.push, vec!["HEAD:refs/heads/foom"]);

        let brd = LegacyRemoteSpec::load(&gd, "br_default").unwrap().unwrap();
        assert_eq!(brd.urls, vec!["../.git"]);
        // Git 2.39.5 fetches the hard-coded `refs/heads/main` for a fragment-less
        // `$GIT_DIR/branches/<name>` definition (not the remote HEAD).
        assert_eq!(brd.fetch, vec!["refs/heads/main:refs/heads/br_default"]);
        assert_eq!(brd.push, vec!["HEAD:refs/heads/master"]);

        let all = LegacyRemoteSpec::list_all(&gd).unwrap();
        assert_eq!(all.len(), 3);
    }

    #[test]
    fn sort_field_ref_only_distinguishes_object_fields() {
        assert!(sort_field_is_ref_only("refname"));
        assert!(sort_field_is_ref_only("version:refname"));
        assert!(sort_field_is_ref_only("v:refname"));
        assert!(sort_field_is_ref_only("objectname"));
        assert!(!sort_field_is_ref_only("authordate"));
        assert!(!sort_field_is_ref_only("committerdate"));
        assert!(!sort_field_is_ref_only("subject"));
    }
}
