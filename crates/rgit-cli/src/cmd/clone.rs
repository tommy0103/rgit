//! `git clone` orchestration: local/remote source resolution, destination
//! derivation, object seeding, config/refspec post-processing, and working-tree
//! checkout.
//!
//! This module owns the clone command surface end to end: [`cmd_clone`] plus the
//! clone-only helpers [`guess_clone_dir_name`], [`copy_local_alternates`],
//! [`verify_cloned_connectivity`], [`copy_missing_local_loose_objects`], and
//! [`validate_local_clone_source_refs`].
//! The shared transfer foundation (repository discovery, `safe.directory`
//! checks, protocol/config helpers, template copying, and the
//! `BuiltinPackCommand` / `with_builtin_pack_command` upload-pack parser) stays in
//! [`crate::cmd::transport`] and is imported here; nothing in this file is
//! re-exported for other subcommands. Local/file clone parses `-u`/`--upload-pack`
//! before creating the destination, so external commands fail without spawning and
//! corrupt source loose refs abort with Git's null-OID fatal; bundle-source
//! detection and reference/alternates hardening build on this module in sibling work.

use crate::cli_util::{empty_tree_oid, CliError};
use crate::cmd::bundle::{is_bundle_source, materialize_bundle_repo, TempBundleRepo};
use crate::cmd::transport::{
    absolutize_path, check_local_clone_safe_directory, copy_template_dir, is_valid_git_repo_path,
    protocol_from_config, resolve_local_repo_with_worktree, upload_pack_is_strict,
    with_builtin_pack_command, BuiltinPackCommand,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{checkout_tree, CheckoutTreeOptions, Index, IndexWriteOptions};
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tag, Tree};
use rgit_odb_pack::{repack, Odb, RepackOptions};
use rgit_refs_config::repo::resolve_common_dir;
use rgit_refs_config::{Head, RefName, RefStore, RefValue, RepoPaths};
use rgit_transport::{
    clone, default_clone_dir, parse_url, rewrite_url_with_config, CloneOptions, Url,
};
use std::collections::{HashSet, VecDeque};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// Derives the default clone destination directory name from a raw URL/path string,
/// matching Git's `builtin/clone.c:guess_dir_name` (including SCP auth stripping,
/// scheme host fallback, and `:` path-segment splitting).
fn guess_clone_dir_name(raw_url: &str, is_bare: bool) -> Option<String> {
    let mut s = raw_url.trim_end_matches('/');
    // Strip trailing `/.git` and repeated slashes.
    loop {
        if let Some(stripped) = s.strip_suffix("/.git") {
            s = stripped.trim_end_matches('/');
        } else if let Some(stripped) = s.strip_suffix(".git") {
            if !stripped.is_empty() && !stripped.ends_with('/') && !stripped.ends_with(':') {
                s = stripped.trim_end_matches('/');
            } else {
                break;
            }
        } else {
            break;
        }
    }

    // Separate scheme + authority from path to see if a path segment exists.
    let base_name = if let Some(scheme_pos) = s.find("://") {
        let after_scheme = &s[scheme_pos + 3..];
        if let Some(slash_pos) = after_scheme.find('/') {
            let path_part = after_scheme[slash_pos + 1..].trim_matches('/');
            if !path_part.is_empty() {
                // Take segment after last `/` or `:` (matching Git's `guess_dir_name`).
                let seg = path_part.rsplit(|c| c == '/' || c == ':').next().unwrap_or("");
                if !seg.is_empty() {
                    seg.to_string()
                } else {
                    extract_host_from_authority(&after_scheme[..slash_pos])
                }
            } else {
                extract_host_from_authority(&after_scheme[..slash_pos])
            }
        } else {
            extract_host_from_authority(after_scheme)
        }
    } else if let Some(colon_pos) = find_scp_colon(s) {
        let authority = &s[..colon_pos];
        let path_part = s[colon_pos + 1..].trim_matches('/');
        if !path_part.is_empty() {
            let seg = path_part.rsplit(|c| c == '/' || c == ':').next().unwrap_or("");
            if !seg.is_empty() {
                seg.to_string()
            } else {
                extract_host_from_authority(authority)
            }
        } else {
            extract_host_from_authority(authority)
        }
    } else {
        // Local filesystem path.
        let seg = s.rsplit('/').next().unwrap_or(s);
        if seg.is_empty() {
            return None;
        }
        seg.to_string()
    };

    if base_name.is_empty() {
        return None;
    }
    if is_bare && !base_name.ends_with(".git") {
        Some(format!("{}.git", base_name))
    } else {
        Some(base_name)
    }
}

fn find_scp_colon(s: &str) -> Option<usize> {
    // SCP syntax: `[user[:pass]@]host:path` where no `/` precedes the host separator `:`.
    // Handle `user:password@host:/path` where a `:` appears before `@` inside userinfo!
    let host_start = s.rfind('@').map(|pos| pos + 1).unwrap_or(0);
    let rest = &s[host_start..];
    let colon_rel = rest.find(':')?;
    let colon_pos = host_start + colon_rel;
    // If there is a `/` before the colon (outside userinfo), it's a local path, not SCP.
    if s[..colon_pos].contains('/') {
        return None;
    }
    Some(colon_pos)
}

/// Derives the default destination directory for a bundle source: Git strips a
/// trailing `.bundle` suffix (never the path used to open the bundle itself) and
/// appends `.git` for `--bare`.
fn guess_bundle_dir_name(path: &Path, is_bare: bool) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let base = name.strip_suffix(".bundle").unwrap_or(name);
    if base.is_empty() {
        return None;
    }
    if is_bare && !base.ends_with(".git") {
        Some(format!("{}.git", base))
    } else {
        Some(base.to_string())
    }
}

fn extract_host_from_authority(authority: &str) -> String {
    // Strip `user[:password]@` using the LAST `@` (passwords can contain `@`).
    let host_port = match authority.rfind('@') {
        Some(pos) => &authority[pos + 1..],
        None => authority,
    };
    // Strip optional `:port` (preserving IPv6 `[::1]`).
    if let Some(bracket_end) = host_port.find(']') {
        host_port[..=bracket_end].to_string()
    } else if let Some(colon) = host_port.find(':') {
        host_port[..colon].to_string()
    } else {
        host_port.to_string()
    }
}

/// Rejects a local clone source that has an unparseable loose ref.
///
/// Git's ref enumeration tolerates malformed loose refs by skipping them, but its
/// clone ref-update step turns them into a null-oid error. We detect the corruption
/// up front (before creating the destination) and report the same
/// `'<destination-ref>' has a null OID` fatal message, mapping source branch names
/// to their remote-tracking destination names for non-bare clones.
fn validate_local_clone_source_refs(
    git_dir: &Path,
    work_tree: Option<&Path>,
    dest_is_bare: bool,
    origin: &str,
) -> Result<(), CliError> {
    let paths = RepoPaths::from_git_dir(git_dir.to_path_buf(), work_tree.map(Path::to_path_buf))?;
    let refs = RefStore::open(&paths)?;
    let Some(name) = refs.find_corrupt_loose_ref("refs/")? else {
        return Ok(());
    };
    let dest_name = if dest_is_bare {
        name
    } else if let Some(rest) = name.strip_prefix("refs/heads/") {
        format!("refs/remotes/{}/{}", origin, rest)
    } else {
        name
    };
    Err(CliError::fatal(format!("'{}' has a null OID", dest_name)))
}

pub(crate) fn cmd_clone(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    Repo::apply_chdirs(opts)?;

    let mut bare = false;
    let mut mirror = false;
    let mut branch: Option<String> = None;
    let mut origin: Option<String> = None;
    let mut no_checkout = false;
    let mut quiet = false;
    let mut _verbose = false;
    let mut local = false;
    let mut no_local = false;
    let mut no_hardlinks = false;
    let mut shared = false;
    let mut reference: Option<String> = None;
    let mut reference_if_able: Option<String> = None;
    let mut dissociate = false;
    let mut separate_git_dir: Option<PathBuf> = None;
    let mut config_pairs: Vec<String> = Vec::new();
    let mut single_branch: Option<bool> = None;
    let mut no_tags = false;
    let mut template_dir: Option<PathBuf> = None;
    let mut upload_pack_exec: Option<String> = None;
    let mut depth: Option<u32> = None;
    let mut filter_spec: Option<String> = None;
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
                "--bare" => {
                    bare = true;
                    i += 1;
                    continue;
                }
                "--mirror" => {
                    mirror = true;
                    bare = true;
                    i += 1;
                    continue;
                }
                "-n" | "--no-checkout" => {
                    no_checkout = true;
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
                "--no-hardlinks" => {
                    no_hardlinks = true;
                    i += 1;
                    continue;
                }
                "--hardlinks" => {
                    no_hardlinks = false;
                    i += 1;
                    continue;
                }
                "--progress" | "--no-progress"
                | "--recurse-submodules" | "--no-recurse-submodules" | "--shallow-submodules"
                | "--no-shallow-submodules" | "--remote-submodules" | "--no-remote-submodules"
                | "--reject-shallow" | "--no-reject-shallow" | "-4" | "--ipv4" | "-6"
                | "--ipv6" | "--sparse" | "--no-sparse" => {
                    i += 1;
                    continue;
                }
                "-l" | "--local" => {
                    local = true;
                    no_local = false;
                    i += 1;
                    continue;
                }
                "--no-local" => {
                    no_local = true;
                    local = false;
                    i += 1;
                    continue;
                }
                "-s" | "--shared" => {
                    shared = true;
                    i += 1;
                    continue;
                }
                "--dissociate" => {
                    dissociate = true;
                    i += 1;
                    continue;
                }
                "--single-branch" => {
                    single_branch = Some(true);
                    i += 1;
                    continue;
                }
                "--no-single-branch" => {
                    single_branch = Some(false);
                    i += 1;
                    continue;
                }
                "--no-tags" => {
                    no_tags = true;
                    i += 1;
                    continue;
                }
                "--tags" => {
                    no_tags = false;
                    i += 1;
                    continue;
                }
                "-b" | "--branch" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--branch' requires a value"))?;
                    branch = Some(v.clone());
                    i += 1;
                    continue;
                }
                "-o" | "--origin" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--origin' requires a value"))?;
                    origin = Some(v.clone());
                    i += 1;
                    continue;
                }
                "--reference" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--reference' requires a value"))?;
                    reference = Some(v.clone());
                    i += 1;
                    continue;
                }
                "--reference-if-able" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| {
                        CliError::usage("option '--reference-if-able' requires a value")
                    })?;
                    reference_if_able = Some(v.clone());
                    i += 1;
                    continue;
                }
                "--separate-git-dir" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| {
                        CliError::usage("option '--separate-git-dir' requires a value")
                    })?;
                    separate_git_dir = Some(PathBuf::from(v));
                    i += 1;
                    continue;
                }
                "-c" | "--config" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--config' requires a value"))?;
                    config_pairs.push(v.clone());
                    i += 1;
                    continue;
                }
                "--template" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--template' requires a value"))?;
                    template_dir = Some(PathBuf::from(v));
                    i += 1;
                    continue;
                }
                "-u" | "--upload-pack" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| {
                        CliError::usage("option '--upload-pack' requires a value")
                    })?;
                    upload_pack_exec = Some(v.clone());
                    i += 1;
                    continue;
                }
                "--depth" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--depth' requires a value"))?;
                    let n: u32 = v
                        .parse()
                        .map_err(|_| CliError::fatal(format!("invalid depth '{}'", v)))?;
                    depth = Some(n);
                    i += 1;
                    continue;
                }
                "--filter" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--filter' requires a value"))?;
                    filter_spec = Some(v.clone());
                    i += 1;
                    continue;
                }
                "-j" | "--jobs" | "--server-option" | "--bundle-uri" => {
                    i += 2;
                    continue;
                }
                other if other.starts_with("-b") && other.len() > 2 => {
                    branch = Some(other[2..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--branch=") => {
                    branch = Some(other["--branch=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("-o") && other.len() > 2 => {
                    origin = Some(other[2..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--origin=") => {
                    origin = Some(other["--origin=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--reference=") => {
                    reference = Some(other["--reference=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--reference-if-able=") => {
                    reference_if_able = Some(other["--reference-if-able=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--separate-git-dir=") => {
                    separate_git_dir =
                        Some(PathBuf::from(&other["--separate-git-dir=".len()..]));
                    i += 1;
                    continue;
                }
                other if other.starts_with("-c") && other.len() > 2 => {
                    config_pairs.push(other[2..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--config=") => {
                    config_pairs.push(other["--config=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--template=") => {
                    template_dir = Some(PathBuf::from(&other["--template=".len()..]));
                    i += 1;
                    continue;
                }
                other if other.starts_with("-u") && other.len() > 2 => {
                    upload_pack_exec = Some(other[2..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--upload-pack=") => {
                    upload_pack_exec = Some(other["--upload-pack=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--depth=") => {
                    let v = &other["--depth=".len()..];
                    let n: u32 = v
                        .parse()
                        .map_err(|_| CliError::fatal(format!("invalid depth '{}'", v)))?;
                    depth = Some(n);
                    i += 1;
                    continue;
                }
                other if other.starts_with("--filter=") => {
                    filter_spec = Some(other["--filter=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other
                    if other.starts_with("--jobs=")
                        || other.starts_with("-j")
                        || other.starts_with("--server-option=")
                        || other.starts_with("--recurse-submodules=") =>
                {
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for clone",
                        other
                    )));
                }
                _ => {}
            }
        }
        positional.push(arg.to_string());
        i += 1;
    }

    if positional.is_empty() || positional.len() > 2 {
        return Err(CliError::usage(
            "usage: git clone [<options>] [--] <repo> [<dir>]",
        ));
    }

    if bare && separate_git_dir.is_some() {
        return Err(CliError::fatal(
            "--bare and --separate-git-dir are incompatible",
        ));
    }

    let raw_url = &positional[0];
    let mut cfg = Repo::open_with_config_only(opts)?;
    for pair in &config_pairs {
        if let Some((k, v)) = pair.split_once('=') {
            cfg.add_command_override(k, Some(v));
        } else {
            cfg.add_command_override(pair, Some("true"));
        }
    }

    let effective_url = rewrite_url_with_config(raw_url, &cfg, false);
    let parsed_url = parse_url(&effective_url)?;

    // Bundle sources are detected by file content, never by a `.bundle` suffix: both
    // `git clone dir/b3` and `git clone b4` resolve to the same reader path.
    let bundle_path = match &parsed_url {
        Url::Local { path } | Url::File { path } => {
            let p = PathBuf::from(path);
            if is_bundle_source(&p) {
                Some(p)
            } else {
                None
            }
        }
        _ => None,
    };

    let origin_name = origin.clone().unwrap_or_else(|| "origin".to_string());

    // Local / `file://` upload-pack commands are interpreted in-process, never spawned.
    // Validate the shell prefix through the shared `BuiltinPackCommand` parser before any
    // destination exists so external commands (`false`, shell functions, ...) fail with
    // full cleanup. The same parse also feeds `ENV=VAL` / `git -c k=v` prefixes to the
    // local source validation below (e.g. `GIT_TEST_ASSUME_DIFFERENT_OWNER=true`).
    let upload_pack_cmd = match (&parsed_url, upload_pack_exec.as_deref()) {
        (Url::Local { .. } | Url::File { .. }, Some(cmd)) if bundle_path.is_none() => {
            Some(BuiltinPackCommand::parse(cmd)?)
        }
        _ => None,
    };

    let dest_str = if let Some(d) = positional.get(1) {
        d.clone()
    } else {
        bundle_path
            .as_deref()
            .and_then(|p| guess_bundle_dir_name(p, bare))
            .or_else(|| guess_clone_dir_name(raw_url, bare))
            .or_else(|| {
                let base = default_clone_dir(&parsed_url)?;
                if bare && !base.ends_with(".git") {
                    Some(format!("{}.git", base))
                } else {
                    Some(base)
                }
            })
            .ok_or_else(|| {
                CliError::fatal(format!("cannot derive clone directory from '{}'", raw_url))
            })?
    };
    let dest_path = PathBuf::from(&dest_str);

    // Pre-validate `--separate-git-dir` target so we fail before touching destination.
    if let Some(ref sep) = separate_git_dir {
        if sep.exists() {
            if !sep.is_dir() {
                return Err(CliError::fatal(format!(
                    "separate git dir '{}' already exists and is not a directory",
                    sep.display()
                )));
            }
            if fs::read_dir(sep)?.next().is_some() {
                return Err(CliError::fatal(format!(
                    "destination path '{}' already exists and is not an empty directory",
                    sep.display()
                )));
            }
        }
    }

    // Resolve local source repository via upstream `enter_repo` priority and enforce
    // `safe.directory` ownership checks BEFORE creating the destination directory.
    let strict_upload_pack = upload_pack_is_strict(upload_pack_exec.as_deref());
    let default_branch = crate::cmd::setup::default_branch_name(&cfg);
    let bundle_source: Option<TempBundleRepo> = match bundle_path.as_deref() {
        Some(bp) => Some(materialize_bundle_repo(bp, &default_branch, None)?),
        None => None,
    };
    let (clone_source_url, desired_stored_url, resolved_local_git_dir) =
        with_builtin_pack_command(upload_pack_cmd.as_ref(), || -> Result<_, CliError> {
            if let Some(ref bsrc) = bundle_source {
                let temp_str = bsrc.path().to_string_lossy().into_owned();
                let stored = bundle_path
                    .as_deref()
                    .map(absolutize_path)
                    .transpose()?
                    .map(|p| p.to_string_lossy().into_owned());
                Ok((temp_str.clone(), stored, Some(temp_str)))
            } else {
                match &parsed_url {
                    Url::Local { path } => {
                        let (gd, wt) =
                            resolve_local_repo_with_worktree(Path::new(path), strict_upload_pack)?;
                        let abs_gd = absolutize_path(&gd)?;
                        let abs_wt = wt.as_deref().map(absolutize_path).transpose()?;
                        check_local_clone_safe_directory(opts, &abs_gd, abs_wt.as_deref())?;
                        validate_local_clone_source_refs(
                            &abs_gd,
                            abs_wt.as_deref(),
                            bare || mirror,
                            &origin_name,
                        )?;

                        let abs_raw = absolutize_path(Path::new(path))?;
                        let stored = fs::canonicalize(&abs_raw).unwrap_or(abs_raw);
                        let source_str = abs_gd.to_string_lossy().into_owned();
                        Ok((
                            source_str.clone(),
                            Some(stored.to_string_lossy().into_owned()),
                            Some(source_str),
                        ))
                    }
                    Url::File { path } => {
                        let (gd, wt) =
                            resolve_local_repo_with_worktree(Path::new(path), strict_upload_pack)?;
                        let abs_gd = absolutize_path(&gd)?;
                        let abs_wt = wt.as_deref().map(absolutize_path).transpose()?;
                        check_local_clone_safe_directory(opts, &abs_gd, abs_wt.as_deref())?;
                        validate_local_clone_source_refs(
                            &abs_gd,
                            abs_wt.as_deref(),
                            bare || mirror,
                            &origin_name,
                        )?;

                        let source_str = format!("file://{}", abs_gd.display());
                        Ok((
                            source_str,
                            Some(raw_url.to_string()),
                            Some(abs_gd.to_string_lossy().into_owned()),
                        ))
                    }
                    _ => Ok((raw_url.to_string(), None, None)),
                }
            }
        })?;

    // Resolve `--shared` / `--reference` / `--reference-if-able`.
    let mut effective_reference = reference;
    if effective_reference.is_none() {
        if let Some(ref ref_cand) = reference_if_able {
            let p = Path::new(ref_cand);
            if is_valid_git_repo_path(p) {
                effective_reference = Some(ref_cand.clone());
            } else if !quiet {
                eprintln!(
                    "warning: reference repository '{}' is not a local repository.",
                    ref_cand
                );
            }
        }
    }
    if shared {
        match &parsed_url {
            Url::Local { path } | Url::File { path } => {
                if effective_reference.is_none() {
                    effective_reference =
                        resolved_local_git_dir.clone().or_else(|| Some(path.clone()));
                }
            }
            _ => {
                return Err(CliError::fatal(
                    "--shared can only be used with local repositories",
                ));
            }
        }
    }

    let dest_existed = dest_path.exists();
    if !quiet {
        if bare {
            eprintln!("Cloning into bare repository '{}'...", dest_str);
        } else {
            eprintln!("Cloning into '{}'...", dest_str);
        }
    }

    // Upstream `git clone <local-path>` (without `--no-local`, `--shared`, `--depth`,
    // `--reference`, `--upload-pack`, or `--filter`) copies/hardlinks source objects directly
    // instead of repacking through upload-pack. Point `rgit_transport::clone` temporarily at
    // the source ODB via `reference` so ref cloning skips `fetch_pack`, then materialize the
    // hardlinked/copied objects in `post_result` and remove the temporary alternate.
    let use_local_copy = matches!(parsed_url, Url::Local { .. })
        && !no_local
        && !shared
        && depth.is_none()
        && effective_reference.is_none()
        && upload_pack_exec.is_none()
        && filter_spec.is_none();
    let effective_ref_for_clone = if use_local_copy {
        resolved_local_git_dir.clone()
    } else {
        effective_reference.clone()
    };

    let clone_opts = CloneOptions {
        branch: branch.clone(),
        bare,
        mirror,
        detached: None,
        no_checkout,
        depth,
        reference: effective_ref_for_clone,
        origin: Some(origin_name.clone()),
        local: local && !no_local,
        protocol: protocol_from_config(&cfg),
    };

    with_builtin_pack_command(upload_pack_cmd.as_ref(), || {
        clone(&clone_source_url, &dest_path, &clone_opts)
    })?;

    // Post-clone steps wrapped in cleanup closure so any failure rolls back cleanly.
    let post_result: Result<(RepoPaths, RefStore), CliError> = (|| {
        let initial_git_dir = if bare {
            dest_path.clone()
        } else {
            dest_path.join(".git")
        };

        // Upstream `git clone <local-path>` (without `--no-local`, `--shared`, or `--depth`)
        // hardlinks/copies objects directly from the source repository's ODB, including staged
        // loose objects in empty/unborn repositories (needed by `t0003.23`).
        if use_local_copy {
            let alt_path = initial_git_dir
                .join("objects")
                .join("info")
                .join("alternates");
            if alt_path.exists() {
                let _ = fs::remove_file(&alt_path);
            }
            if let Some(ref src_gd) = resolved_local_git_dir {
                copy_missing_local_loose_objects(
                    Path::new(src_gd),
                    &initial_git_dir,
                    no_hardlinks,
                )?;
                copy_local_alternates(Path::new(src_gd), &initial_git_dir)?;
            }
        } else if matches!(parsed_url, Url::Local { .. }) && !no_local && !shared && depth.is_none() {
            if let Some(ref src_gd) = resolved_local_git_dir {
                copy_missing_local_loose_objects(
                    Path::new(src_gd),
                    &initial_git_dir,
                    no_hardlinks,
                )?;
            }
        }

        // Template selection mirrors `git init`: explicit `--template` wins, then
        // `GIT_TEMPLATE_DIR`, then `init.templateDir`. Only when none is configured do we
        // materialize the built-in default template (`branches/`, `hooks/`, `info/`,
        // `description`, `info/exclude`) so hooks and excludes work in fresh clones.
        let effective_template = match template_dir.as_ref() {
            Some(tpl) => Some(tpl.clone()),
            None => env::var_os("GIT_TEMPLATE_DIR")
                .map(PathBuf::from)
                .or_else(|| cfg.get("init.templatedir").map(PathBuf::from)),
        };
        match effective_template {
            Some(ref tpl) if !tpl.as_os_str().is_empty() => {
                copy_template_dir(tpl, &initial_git_dir)?;
            }
            Some(_) => {}
            None => crate::cmd::setup::create_default_repo_template(&initial_git_dir)?,
        }

        let cfg_path = initial_git_dir.join("config");

        if let Some(ref stored) = desired_stored_url {
            crate::cmd::setup::set_config_in_file_fast(
                &cfg_path,
                &format!("remote.{}.url", origin_name),
                stored,
                true,
            )?;
        }

        if let Some(ref up) = upload_pack_exec {
            crate::cmd::setup::set_config_in_file_fast(
                &cfg_path,
                &format!("remote.{}.uploadpack", origin_name),
                up,
                true,
            )?;
        }

        // Apply `clone -c <key>=<val>` into the cloned repository's config.
        for pair in &config_pairs {
            if let Some((k, v)) = pair.split_once('=') {
                crate::cmd::setup::set_config_in_file_fast(&cfg_path, k, v, false)?;
            } else {
                crate::cmd::setup::set_config_in_file_fast(&cfg_path, pair, "true", false)?;
            }
        }

        // Handle `--separate-git-dir`.
        let actual_git_dir = if let Some(ref sep_dir) = separate_git_dir {
            if let Some(parent) = sep_dir.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            if sep_dir.exists() {
                fs::remove_dir(sep_dir)?;
            }
            fs::rename(&initial_git_dir, sep_dir)?;
            let abs_sep = fs::canonicalize(sep_dir).unwrap_or_else(|_| sep_dir.clone());
            fs::write(&initial_git_dir, format!("gitdir: {}\n", abs_sep.display()))?;
            abs_sep
        } else {
            initial_git_dir
        };

        let work_tree = if bare { None } else { Some(dest_path.clone()) };
        let paths = RepoPaths::from_git_dir(&actual_git_dir, work_tree)?;
        let odb = Odb::open_repo(&paths)?;
        let refs = RefStore::open(&paths)?;

        // Handle `--single-branch`.
        let mut single_branch_kept_tag: Option<String> = None;
        if single_branch == Some(true) && !mirror && !bare {
            let fetch_key = format!("remote.{}.fetch", origin_name);
            let prefix = format!("refs/remotes/{}/", origin_name);
            let head_ref = format!("refs/remotes/{}/HEAD", origin_name);
            match refs.read_head()? {
                Head::Attached { refname, .. } | Head::Unborn { refname } => {
                    if let Some(br) = refname.strip_prefix("refs/heads/") {
                        crate::cmd::setup::unset_config_in_file_fast(&paths.config_path(), &fetch_key, true)?;
                        crate::cmd::setup::add_config_in_file_fast(
                            &paths.config_path(),
                            &fetch_key,
                            &format!("+refs/heads/{}:refs/remotes/{}/{}", br, origin_name, br),
                        )?;
                        let keep_ref = format!("refs/remotes/{}/{}", origin_name, br);
                        for entry in refs.list(&prefix)? {
                            let rname = entry.name().as_str();
                            if rname != keep_ref && rname != head_ref {
                                let _ = refs.delete(entry.name(), None);
                            }
                        }
                    }
                }
                Head::Detached { .. } => {
                    crate::cmd::setup::unset_config_in_file_fast(&paths.config_path(), &fetch_key, true)?;
                    // Delete all remote-tracking branch refs.
                    for entry in refs.list(&prefix)? {
                        let _ = refs.delete(entry.name(), None);
                    }
                    // If `-b <tag>` pointed at a tag, keep a single fetch refspec for that tag.
                    if let Some(ref b) = branch {
                        let tag_full = if b.starts_with("refs/tags/") {
                            b.clone()
                        } else {
                            format!("refs/tags/{}", b)
                        };
                        if refs.resolve(&tag_full)?.is_some() {
                            crate::cmd::setup::add_config_in_file_fast(
                                &paths.config_path(),
                                &fetch_key,
                                &format!("+{}:{}", tag_full, tag_full),
                            )?;
                            single_branch_kept_tag = Some(tag_full);
                        }
                    }
                }
            }
        }

        // Handle `--no-tags`.
        if no_tags {
            crate::cmd::setup::set_config_in_file_fast(
                &paths.config_path(),
                &format!("remote.{}.tagOpt", origin_name),
                "--no-tags",
                true,
            )?;
            for entry in refs.list("refs/tags/")? {
                if single_branch_kept_tag.as_deref() == Some(entry.name().as_str()) {
                    continue;
                }
                let _ = refs.delete(entry.name(), None);
            }
        }

        // Handle `--dissociate`: repack all objects locally and drop `objects/info/alternates`.
        if dissociate && effective_reference.is_some() {
            let _ = repack(
                &paths,
                &odb,
                &refs,
                &RepackOptions {
                    all: true,
                    delete_redundant: true,
                    ..RepackOptions::default()
                },
            )?;
            let alt_path = paths.object_dir().join("info").join("alternates");
            if alt_path.exists() {
                fs::remove_file(&alt_path)?;
            }
        }

        // Handle `--filter=<spec>`: record promisor + partialCloneFilter config on origin.
        if let Some(ref filter) = filter_spec {
            crate::cmd::setup::set_config_in_file_fast(
                &paths.config_path(),
                &format!("remote.{}.promisor", origin_name),
                "true",
                true,
            )?;
            crate::cmd::setup::set_config_in_file_fast(
                &paths.config_path(),
                &format!("remote.{}.partialclonefilter", origin_name),
                filter,
                true,
            )?;
        }

        // Verify transport-cloned object connectivity (catches misnamed/missing objects sent
        // over `--no-local` / remote transports without interfering with `--filter=blob:none`
        // partial clones or `--local` direct-copy clones).
        if !use_local_copy && filter_spec.is_none() {
            let check_odb = Odb::open_repo(&paths)?;
            verify_cloned_connectivity(&check_odb, &refs, depth.is_some())?;
        }

        Ok((paths, refs))
    })();

    let (paths, refs) = match post_result {
        Ok(res) => res,
        Err(err) => {
            if !dest_existed {
                let _ = fs::remove_dir_all(&dest_path);
            }
            if let Some(ref sep) = separate_git_dir {
                let _ = fs::remove_dir_all(sep);
            }
            return Err(err);
        }
    };

    // Bundle clone: `rgit_transport::clone` sees a temporary bare repository, so when the
    // chosen default branch is absent from the bundle it may have attached `HEAD` to the
    // first concrete branch. Restore the contract: an unborn default branch and no local
    // branches copied from the bundle's non-default heads.
    if let Some(ref bsrc) = bundle_source {
        if !bsrc.head_exists {
            if let Ok(local_heads) = refs.list("refs/heads/") {
                for entry in local_heads {
                    let _ = refs.delete(entry.name(), None);
                }
            }
        }
        refs.set_symbolic(&RefName::from_raw("HEAD"), &bsrc.head_ref, None)?;
    }

    // Populate working tree and index for non-bare clones unless `-n` / `--no-checkout`.
    // Matches upstream Git's `JUNK_LEAVE_REPO`: once repository cloning has succeeded,
    // an error during post-clone checkout leaves `<dest>/.git` intact (`t1060.12`).
    if !bare {
        match refs.read_head()? {
            Head::Attached { id: oid, .. } | Head::Detached { id: oid } => {
                if !no_checkout {
                    let fresh_odb = Odb::open_repo(&paths)?;
                    let mut index = Index::new();
                    checkout_tree(
                        &paths,
                        &fresh_odb,
                        &mut index,
                        None,
                        &oid,
                        &CheckoutTreeOptions::forced(),
                    )?;
                    index.write(&paths.index_path(), &IndexWriteOptions::default())?;
                }
            }
            Head::Unborn { .. } => {
                if !quiet {
                    eprintln!("warning: You appear to have cloned an empty repository.");
                }
            }
        }
    }

    Ok(0)
}

/// Copies any `objects/info/alternates` entries from `src_git_dir` into `dst_git_dir`,
/// resolving relative alternate paths against `src_git_dir`'s object directory.
fn copy_local_alternates(src_git_dir: &Path, dst_git_dir: &Path) -> Result<(), CliError> {
    let src_common = resolve_common_dir(src_git_dir).unwrap_or_else(|_| src_git_dir.to_path_buf());
    let src_objects = src_common.join("objects");
    let src_alt = src_objects.join("info").join("alternates");
    if !src_alt.is_file() {
        return Ok(());
    }
    let content = fs::read_to_string(&src_alt)?;
    let mut resolved_lines = String::new();
    for raw in content.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let p = Path::new(trimmed);
        let abs = if p.is_absolute() {
            p.to_path_buf()
        } else {
            let joined = src_objects.join(p);
            fs::canonicalize(&joined).unwrap_or(joined)
        };
        resolved_lines.push_str(&abs.to_string_lossy());
        resolved_lines.push('\n');
    }
    if !resolved_lines.is_empty() {
        let dst_info = dst_git_dir.join("objects").join("info");
        fs::create_dir_all(&dst_info)?;
        fs::write(dst_info.join("alternates"), resolved_lines.as_bytes())?;
    }
    Ok(())
}

/// Verifies that all objects reachable from refs in a freshly transport-cloned repository
/// exist in `odb` and that commits/trees/tags hash to their expected OIDs.
fn verify_cloned_connectivity(
    odb: &Odb,
    refs: &RefStore,
    is_shallow: bool,
) -> Result<(), CliError> {
    let empty_tree = empty_tree_oid();
    let mut queue: VecDeque<ObjectId> = VecDeque::new();
    let mut visited: HashSet<ObjectId> = HashSet::new();

    if let Ok(entries) = refs.list("refs/") {
        for e in entries {
            if matches!(e.value(), RefValue::Symbolic(_)) {
                continue;
            }
            if let Ok(Some(oid)) = refs.resolve(e.name().as_str()) {
                if visited.insert(oid) {
                    queue.push_back(oid);
                }
            }
        }
    }
    if let Ok(Head::Detached { id }) = refs.read_head() {
        if visited.insert(id) {
            queue.push_back(id);
        }
    }

    let mut checked_blobs: HashSet<ObjectId> = HashSet::new();
    while let Some(oid) = queue.pop_front() {
        if oid == empty_tree {
            continue;
        }
        let Some(obj) = odb.read(&oid)? else {
            return Err(CliError::fatal(format!(
                "remote did not send all necessary objects (missing {})",
                oid
            )));
        };
        let actual_oid = rgit_object::hash_object(obj.kind(), obj.data());
        if actual_oid != oid {
            return Err(CliError::fatal(format!(
                "corrupt object {}: hash mismatch (got {})",
                oid, actual_oid
            )));
        }
        match obj.kind() {
            ObjectKind::Commit => {
                let commit = Commit::parse(obj.data())?;
                let tree_id = *commit.tree();
                if tree_id != empty_tree && visited.insert(tree_id) {
                    queue.push_back(tree_id);
                }
                if !is_shallow {
                    for &p in commit.parents() {
                        if visited.insert(p) {
                            queue.push_back(p);
                        }
                    }
                }
            }
            ObjectKind::Tree => {
                let tree = Tree::parse(obj.data())?;
                for ent in tree.entries() {
                    if ent.mode() == FileMode::Gitlink {
                        continue;
                    }
                    let child_id = *ent.id();
                    if ent.mode() == FileMode::Tree {
                        if child_id != empty_tree && visited.insert(child_id) {
                            queue.push_back(child_id);
                        }
                    } else if checked_blobs.insert(child_id) && !odb.exists(&child_id)? {
                        return Err(CliError::fatal(format!(
                            "remote did not send all necessary objects (missing blob {})",
                            child_id
                        )));
                    }
                }
            }
            ObjectKind::Tag => {
                let tag = Tag::parse(obj.data())?;
                let target = *tag.object();
                if visited.insert(target) {
                    queue.push_back(target);
                }
            }
            ObjectKind::Blob => {}
        }
    }

    Ok(())
}

// ============================================================================
// 5. Shared local-transfer foundations (clone source seeding + local repo handles)
// ============================================================================

/// Hardlinks (or copies if `no_hardlinks` is set or hardlinking fails, preserving mtimes) any
/// valid packfiles and loose objects from `src_git_dir`'s object directory into `dst_git_dir`.
fn copy_missing_local_loose_objects(
    src_git_dir: &Path,
    dst_git_dir: &Path,
    no_hardlinks: bool,
) -> Result<(), CliError> {
    let src_common = resolve_common_dir(src_git_dir).unwrap_or_else(|_| src_git_dir.to_path_buf());
    let src_objects = src_common.join("objects");
    if !src_objects.is_dir() {
        return Ok(());
    }
    let dst_objects = dst_git_dir.join("objects");

    let link_or_copy = |src: &Path, dst: &Path| -> Result<(), CliError> {
        if dst.exists() {
            return Ok(());
        }
        if no_hardlinks || fs::hard_link(src, dst).is_err() {
            fs::copy(src, dst)?;
            if let Ok(meta) = fs::metadata(src) {
                if let Ok(mtime) = meta.modified() {
                    let _ = crate::cli_util::set_file_mtime(dst, mtime);
                }
            }
        }
        Ok(())
    };

    // 1. Hardlink/copy valid `.pack` + `.idx` pairs from `<src>/objects/pack/`.
    let src_pack_dir = src_objects.join("pack");
    let mut copied_any_pack = false;
    if src_pack_dir.is_dir() {
        let dst_pack_dir = dst_objects.join("pack");
        if let Ok(rd) = fs::read_dir(&src_pack_dir) {
            for ent in rd.flatten() {
                let name = ent.file_name();
                let Some(name_str) = name.to_str() else {
                    continue;
                };
                let Some(stem) = name_str.strip_suffix(".pack") else {
                    continue;
                };
                let src_pack = ent.path();
                let src_idx = src_pack_dir.join(format!("{}.idx", stem));
                if !src_pack.is_file() || !src_idx.is_file() {
                    continue;
                }
                fs::create_dir_all(&dst_pack_dir)?;
                link_or_copy(&src_idx, &dst_pack_dir.join(format!("{}.idx", stem)))?;
                link_or_copy(&src_pack, &dst_pack_dir.join(name_str))?;
                copied_any_pack = true;
            }
        }
    }

    // 2. Collect loose objects present in source and copy/hardlink any missing in destination.
    let dst_odb = Odb::open(&dst_objects)?;
    let mut src_loose_oids: HashSet<ObjectId> = HashSet::new();

    if let Ok(entries) = fs::read_dir(&src_objects) {
        for ent in entries.flatten() {
            let name = ent.file_name();
            let Some(fanout) = name.to_str() else {
                continue;
            };
            if fanout.len() != 2 || !fanout.bytes().all(|b| b.is_ascii_hexdigit()) {
                continue;
            }
            let fanout_dir = ent.path();
            if !fanout_dir.is_dir() {
                continue;
            }
            let Ok(obj_entries) = fs::read_dir(&fanout_dir) else {
                continue;
            };
            for obj_ent in obj_entries.flatten() {
                let obj_name = obj_ent.file_name();
                let Some(rest) = obj_name.to_str() else {
                    continue;
                };
                if rest.len() != 38 || !rest.bytes().all(|b| b.is_ascii_hexdigit()) {
                    continue;
                }
                let hex = format!("{}{}", fanout, rest);
                let Ok(oid) = ObjectId::from_hex(&hex) else {
                    continue;
                };
                src_loose_oids.insert(oid);
                if dst_odb.exists(&oid)? {
                    continue;
                }
                let dst_fanout = dst_objects.join(fanout);
                fs::create_dir_all(&dst_fanout)?;
                let dst_file = dst_fanout.join(rest);
                link_or_copy(&obj_ent.path(), &dst_file)?;
            }
        }
    }

    // 3. Prune redundant loose objects created by `clone()` that are now covered by the
    //    copied source packs and were not loose in source.
    if copied_any_pack {
        let mut packed_oids: HashSet<ObjectId> = HashSet::new();
        for pack in dst_odb.packs() {
            let idx = pack.index();
            for n in 0..idx.object_count() {
                if let Ok(oid) = idx.id_at(n) {
                    packed_oids.insert(oid);
                }
            }
        }
        let mut to_remove: Vec<ObjectId> = Vec::new();
        let _ = dst_odb.loose().for_each_id(&mut |oid| {
            if packed_oids.contains(&oid) && !src_loose_oids.contains(&oid) {
                to_remove.push(oid);
            }
            Ok(())
        });
        let mut touched_dirs = HashSet::new();
        for oid in &to_remove {
            let p = dst_odb.loose().path_for(oid);
            if dst_odb.loose().remove(oid).unwrap_or(false) {
                if let Some(parent) = p.parent() {
                    touched_dirs.insert(parent.to_path_buf());
                }
            }
        }
        for dir in touched_dirs {
            let _ = fs::remove_dir(&dir);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_guess_clone_dir_name_cases() {
        assert_eq!(guess_clone_dir_name("host:foo", false).as_deref(), Some("foo"));
        assert_eq!(guess_clone_dir_name("host:foo", true).as_deref(), Some("foo.git"));
        assert_eq!(guess_clone_dir_name("host:foo.git", false).as_deref(), Some("foo"));
        assert_eq!(guess_clone_dir_name("host:foo/.git/", false).as_deref(), Some("foo"));
        assert_eq!(
            guess_clone_dir_name("user:passw@rd@host:/", false).as_deref(),
            Some("host")
        );
        assert_eq!(
            guess_clone_dir_name("ssh://user:password@host/test:1234.git", false).as_deref(),
            Some("1234")
        );
        assert_eq!(
            guess_clone_dir_name("ssh://user:passw@rd@host:1234/", false).as_deref(),
            Some("host")
        );
    }
}
