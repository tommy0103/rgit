//! `git clone` orchestration: local/remote source resolution, destination
//! derivation, object seeding, config/refspec post-processing, and working-tree
//! checkout.
//!
//! This module owns the clone command surface end to end: [`cmd_clone`] plus the
//! clone-only helpers [`guess_clone_dir_name`], [`copy_local_alternates`],
//! [`verify_cloned_connectivity`], [`copy_missing_local_loose_objects`],
//! [`resolve_reference_object_dir`], and [`validate_local_clone_source_refs`].
//! The shared transfer foundation (repository discovery, `safe.directory`
//! checks, protocol/config helpers, template copying, and the
//! `BuiltinPackCommand` / `with_builtin_pack_command` upload-pack parser) stays in
//! [`crate::cmd::transport`] and is imported here; nothing in this file is
//! re-exported for other subcommands. Local/file clone parses `-u`/`--upload-pack`
//! before creating the destination, so external commands fail without spawning and
//! corrupt source loose refs abort with Git's null-OID fatal. A local source with a
//! `shallow` marker or promisor configuration is treated as non-local: the transfer
//! runs through in-process `upload-pack` so its `GIT_NO_LAZY_FETCH` policy decides
//! whether a lazy fetch may run (t0411).
//!
//! Reference clones are orchestrated here, not in `rgit-transport`: every `--shared`
//! source and repeated `--reference` / `--reference-if-able` is resolved to a canonical
//! absolute object directory, deduped in first-seen order, and written as the complete
//! `objects/info/alternates` list after the single-reference transport clone.
//! `--dissociate` repacks the alternate closure and drops that file. Copying clones
//! (`--local`, `--no-hardlinks`, `--dissociate`) reject symlinks below `objects/` and
//! preserve unknown garbage entries verbatim, matching host Git's clone/fsck tolerance.

use crate::cli_util::{checkout_tree_case_aware, empty_tree_oid, CliError};
use crate::cmd::bundle::{is_bundle_source, materialize_bundle_repo, TempBundleRepo};
use crate::cmd::transport::{
    absolutize_path, check_local_clone_safe_directory, copy_template_dir,
    protocol_from_config, resolve_local_repo_with_worktree, upload_pack_is_strict,
    with_builtin_pack_command, BuiltinPackCommand, PacketTracer,
};
use crate::global::{parse_bool_str, GlobalOpts};
use crate::repo::Repo;
use rgit_index_worktree::{CheckoutTreeOptions, Index, IndexWriteOptions};
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tag, Tree};
use rgit_odb_pack::{repack, Odb, RepackOptions};
use rgit_refs_config::repo::resolve_common_dir;
use rgit_refs_config::{Config, Head, RefName, RefStore, RefValue, RepoPaths};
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

/// True when a local clone source must go through `upload-pack` instead of the direct
/// local-copy shortcut.
///
/// Git disables the local optimisation when the source has a `<git-dir>/shallow` marker, and
/// partial-clone sources must be treated the same way because their reachable object closure
/// may only be completed by the source's server-side lazy-fetch policy. This predicate only
/// decides *how* to transfer; the client `GIT_NO_LAZY_FETCH` policy belongs to the
/// upload-pack server, which is why it is deliberately not consulted here.
fn source_requires_remote_transfer(git_dir: &Path) -> Result<bool, CliError> {
    if git_dir.join("shallow").exists() {
        return Ok(true);
    }
    let paths = RepoPaths::from_git_dir(git_dir.to_path_buf(), None)?;
    let config = Config::load(paths.common_dir())?;
    if config
        .get("extensions.partialclone")
        .is_some_and(|name| !name.trim().is_empty())
    {
        return Ok(true);
    }
    Ok(config.entries().iter().any(|(_, key, value)| {
        let key = key.to_ascii_lowercase();
        if !key.starts_with("remote.") {
            return false;
        }
        if key.ends_with(".promisor") {
            return value
                .as_deref()
                .and_then(parse_bool_str)
                .unwrap_or(true);
        }
        key.ends_with(".partialclonefilter")
            && value
                .as_deref()
                .map(|v| !v.trim().is_empty())
                .unwrap_or(false)
    }))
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
    let mut references: Vec<String> = Vec::new();
    let mut reference_if_able: Vec<String> = Vec::new();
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
                    references.push(v.clone());
                    i += 1;
                    continue;
                }
                "--reference-if-able" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| {
                        CliError::usage("option '--reference-if-able' requires a value")
                    })?;
                    reference_if_able.push(v.clone());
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
                    references.push(other["--reference=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--reference-if-able=") => {
                    reference_if_able.push(other["--reference-if-able=".len()..].to_string());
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
    let mut source_forces_remote = false;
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
                        source_forces_remote = source_requires_remote_transfer(&abs_gd)?;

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
                        source_forces_remote = source_requires_remote_transfer(&abs_gd)?;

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

    // Resolve every `--shared` source and `--reference` / `--reference-if-able` to a
    // canonical absolute object directory. The transport crate accepts only one
    // reference, so the CLI owns the full multi-alternates list and dedups by object dir.
    let mut reference_object_dirs: Vec<PathBuf> = Vec::new();
    let mut seen_reference_dirs: HashSet<PathBuf> = HashSet::new();
    let mut push_reference_dir = |dir: PathBuf| {
        push_unique_object_dir(&mut reference_object_dirs, &mut seen_reference_dirs, dir);
    };

    if shared {
        match &parsed_url {
            Url::Local { path } | Url::File { path } => {
                let source_gd = resolved_local_git_dir
                    .as_deref()
                    .map(Path::new)
                    .unwrap_or_else(|| Path::new(path));
                match resolve_reference_object_dir(source_gd)? {
                    Some(dir) => push_reference_dir(dir),
                    None => {
                        return Err(CliError::fatal(format!(
                            "--shared source '{}' has no objects directory",
                            source_gd.display()
                        )))
                    }
                }
            }
            _ => {
                return Err(CliError::fatal(
                    "--shared can only be used with local repositories",
                ));
            }
        }
    }

    for cand in &references {
        match resolve_reference_object_dir(Path::new(cand))? {
            Some(dir) => push_reference_dir(dir),
            None => {
                return Err(CliError::fatal(format!(
                    "reference repository '{}' does not exist",
                    cand
                )))
            }
        }
    }
    for cand in &reference_if_able {
        match resolve_reference_object_dir(Path::new(cand))? {
            Some(dir) => push_reference_dir(dir),
            None if !quiet => eprintln!(
                "warning: reference repository '{}' is not a local repository.",
                cand
            ),
            None => {}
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
        && !source_forces_remote
        && !shared
        && depth.is_none()
        && reference_object_dirs.is_empty()
        && upload_pack_exec.is_none()
        && filter_spec.is_none();
    let effective_ref_for_clone = if use_local_copy {
        resolved_local_git_dir.clone()
    } else {
        reference_object_dirs
            .first()
            .map(|p| p.to_string_lossy().into_owned())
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
        filter: filter_spec.clone(),
    };

    with_builtin_pack_command(upload_pack_cmd.as_ref(), || {
        clone(&clone_source_url, &dest_path, &clone_opts)
    })?;

    // Client-side packet tracing uses the shared `PacketTracer` (the same logger as
    // fetch/push). A reference-backed clone negotiates no object wants when every tip is
    // already visible through alternates, so the trace records the completed exchange
    // without synthetic `want` lines.
    let mut packet_tracer = PacketTracer::from_env();
    if packet_tracer.packet_enabled() {
        if let Some(ref spec) = filter_spec {
            packet_tracer.packet_filter(spec);
        }
        packet_tracer.packet("fetch>", b"done\n");
    }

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
                    true,
                )?;
                copy_local_alternates(Path::new(src_gd), &initial_git_dir)?;
            }
        } else if matches!(parsed_url, Url::Local { .. }) && !no_local && !shared && depth.is_none() {
            if let Some(ref src_gd) = resolved_local_git_dir {
                copy_missing_local_loose_objects(
                    Path::new(src_gd),
                    &initial_git_dir,
                    no_hardlinks,
                    dissociate,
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

        if !use_local_copy && !reference_object_dirs.is_empty() {
            write_alternates_file(&actual_git_dir, &reference_object_dirs)?;
        }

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

        // Handle `--dissociate`: repack all objects locally (including every alternate's
        // reachable closure) and drop `objects/info/alternates`. This also covers a local
        // clone whose *source* uses alternates, where the transport reference was implicit.
        let alt_path = paths.object_dir().join("info").join("alternates");
        if dissociate && (!reference_object_dirs.is_empty() || alt_path.is_file()) {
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

    let (_paths, refs) = match post_result {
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
    //
    // A filtered / partial clone omits blobs server-side; `checkout_tree_case_aware`
    // prefetches exactly the target tree's missing blobs before materializing it, so
    // `git clone --filter=...` still produces a usable worktree.
    if !bare {
        match refs.read_head()? {
            Head::Attached { id: oid, .. } | Head::Detached { id: oid } => {
                if !no_checkout {
                    let mut checkout_opts = opts.clone();
                    checkout_opts.chdirs.clear();
                    checkout_opts.git_dir = None;
                    checkout_opts.work_tree = None;
                    checkout_opts.bare = false;
                    let checkout_repo = Repo::open_at_created(&checkout_opts, &dest_path)?;
                    let mut index = Index::new();
                    checkout_tree_case_aware(
                        &checkout_repo,
                        &mut index,
                        None,
                        &oid,
                        &CheckoutTreeOptions::forced(),
                    )?;
                    index.write(
                        &checkout_repo.paths().index_path(),
                        &IndexWriteOptions::default(),
                    )?;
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

/// Appends `dir` to `dirs` only when it has not been seen, preserving first-seen order.
fn push_unique_object_dir(
    dirs: &mut Vec<PathBuf>,
    seen: &mut HashSet<PathBuf>,
    dir: PathBuf,
) {
    if seen.insert(dir.clone()) {
        dirs.push(dir);
    }
}

/// Resolves a `--reference` / `--shared` path to its canonical absolute object directory.
///
/// Accepts a bare git directory, a work tree (whose `.git` may be a directory or a
/// gitfile), a gitfile path itself, or an `objects/` directory. Returns `None` when the
/// path does not name a usable local repository (used by `--reference-if-able`).
fn resolve_reference_object_dir(path: &Path) -> Result<Option<PathBuf>, CliError> {
    if !path.exists() {
        return Ok(None);
    }
    if path.file_name().and_then(|n| n.to_str()) == Some("objects") && path.is_dir() {
        let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        return Ok(Some(canonical));
    }
    let Ok((git_dir, _work_tree)) = resolve_local_repo_with_worktree(path, false) else {
        return Ok(None);
    };
    let common_dir = resolve_common_dir(&git_dir).unwrap_or(git_dir);
    let objects_dir = common_dir.join("objects");
    if !objects_dir.is_dir() {
        return Ok(None);
    }
    Ok(Some(
        fs::canonicalize(&objects_dir).unwrap_or(objects_dir),
    ))
}

/// Rewrites `<git_dir>/objects/info/alternates` with one canonical object directory per
/// line, preserving caller order. The transport clone may have written only its single
/// reference; this is the CLI-owned multi-alternates view.
fn write_alternates_file(git_dir: &Path, object_dirs: &[PathBuf]) -> Result<(), CliError> {
    let info_dir = git_dir.join("objects").join("info");
    fs::create_dir_all(&info_dir)?;
    let mut content = String::new();
    for dir in object_dirs {
        content.push_str(&dir.to_string_lossy());
        content.push('\n');
    }
    fs::write(info_dir.join("alternates"), content.as_bytes())?;
    Ok(())
}

/// Rejects symlinked entries anywhere below `objects/` before a copying clone
/// (`--local`, `--no-hardlinks`, `--dissociate`) materializes the source store.
///
/// Host Git fails with `symlink '<path>' exists` for entries inside `objects/`, and with
/// `failed to start iterator over` when the `objects/` directory itself is a symlink.
/// `--shared` never calls this: it records alternates and copies no objects.
fn reject_symlinked_objects(src_objects: &Path) -> Result<(), CliError> {
    let meta = match fs::symlink_metadata(src_objects) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(CliError::from(e)),
    };
    if meta.file_type().is_symlink() {
        return Err(CliError::fatal(format!(
            "failed to start iterator over '{}'",
            src_objects.display()
        )));
    }
    if !meta.is_dir() {
        return Ok(());
    }
    let mut stack = vec![src_objects.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = fs::read_dir(&dir)?;
        for entry in entries {
            let entry = entry?;
            let file_type = entry.file_type()?;
            if file_type.is_symlink() {
                return Err(CliError::fatal(format!(
                    "symlink '{}' exists",
                    entry.path().display()
                )));
            }
            if file_type.is_dir() {
                stack.push(entry.path());
            }
        }
    }
    Ok(())
}

fn is_object_fanout_name(name: &str) -> bool {
    name.len() == 2 && name.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Copies one non-object garbage entry from a source `objects/` directory verbatim.
fn copy_garbage_entry(src: &Path, dst: &Path) -> Result<(), CliError> {
    let meta = fs::symlink_metadata(src)?;
    if meta.file_type().is_symlink() {
        return Err(CliError::fatal(format!(
            "symlink '{}' exists",
            src.display()
        )));
    }
    if meta.is_dir() {
        fs::create_dir_all(dst)?;
        for entry in fs::read_dir(src)? {
            let entry = entry?;
            copy_garbage_entry(&entry.path(), &dst.join(entry.file_name()))?;
        }
    } else if meta.is_file() && !dst.exists() {
        fs::copy(src, dst)?;
    }
    Ok(())
}

/// Preserves non-object files and directories under `objects/` for copying clones.
///
/// Object fanout directories, `pack/`, and `info/` have dedicated handling, so only the
/// remaining (unknown) entries are copied verbatim. Git accepts such garbage files while
/// `fsck` ignores them.
fn copy_objects_garbage(src_objects: &Path, dst_objects: &Path) -> Result<(), CliError> {
    let entries = fs::read_dir(src_objects)?;
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name == "pack" || name == "info" || is_object_fanout_name(name) {
            continue;
        }
        copy_garbage_entry(&entry.path(), &dst_objects.join(name))?;
    }
    Ok(())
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
    copy_garbage: bool,
) -> Result<(), CliError> {
    let src_common = resolve_common_dir(src_git_dir).unwrap_or_else(|_| src_git_dir.to_path_buf());
    let src_objects = src_common.join("objects");
    if !src_objects.exists() {
        return Ok(());
    }
    reject_symlinked_objects(&src_objects)?;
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

    if copy_garbage {
        copy_objects_garbage(&src_objects, &dst_objects)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!(
                "rgit-clone-{}-{}-{}",
                label,
                std::process::id(),
                seq
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            TempDir(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_git_dir(path: &Path) {
        fs::create_dir_all(path.join("objects")).expect("objects");
        fs::create_dir_all(path.join("refs")).expect("refs");
        fs::write(path.join("HEAD"), b"ref: refs/heads/main\n").expect("HEAD");
    }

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

    #[test]
    fn test_multi_alternates_dedup_preserves_first_seen_order() {
        let mut dirs = Vec::new();
        let mut seen = HashSet::new();
        push_unique_object_dir(&mut dirs, &mut seen, PathBuf::from("/refs/a/objects"));
        push_unique_object_dir(&mut dirs, &mut seen, PathBuf::from("/refs/b/objects"));
        push_unique_object_dir(&mut dirs, &mut seen, PathBuf::from("/refs/a/objects"));
        push_unique_object_dir(&mut dirs, &mut seen, PathBuf::from("/refs/b/objects"));
        assert_eq!(
            dirs,
            vec![
                PathBuf::from("/refs/a/objects"),
                PathBuf::from("/refs/b/objects")
            ]
        );
    }

    #[test]
    fn test_resolve_reference_gitfile_to_common_objects() {
        let td = TempDir::new("gitfile");
        let common = td.path().join("L");
        make_git_dir(&common);
        let worktree = td.path().join("M");
        fs::create_dir_all(&worktree).expect("worktree");
        fs::write(
            worktree.join(".git"),
            format!("gitdir: {}\n", common.display()),
        )
        .expect("gitfile");

        let expected = fs::canonicalize(common.join("objects")).expect("canonical objects");
        let via_worktree = resolve_reference_object_dir(&worktree)
            .expect("resolve worktree")
            .expect("worktree reference");
        let via_gitfile = resolve_reference_object_dir(&worktree.join(".git"))
            .expect("resolve gitfile")
            .expect("gitfile reference");
        assert_eq!(via_worktree, expected);
        assert_eq!(via_gitfile, expected);
    }

    #[test]
    fn test_copy_objects_garbage_preserves_unknown_files_and_dirs() {
        let td = TempDir::new("garbage");
        let src = td.path().join("src").join("objects");
        let dst = td.path().join("dst").join("objects");
        fs::create_dir_all(&src).expect("src objects");
        fs::create_dir_all(&dst).expect("dst objects");
        fs::create_dir_all(src.join("ab")).expect("fanout");
        fs::create_dir_all(src.join("some-dir")).expect("garbage dir");
        fs::create_dir_all(src.join(".some-hidden-dir")).expect("hidden dir");
        fs::write(src.join("ab").join("cdef"), b"object").expect("fake object");
        fs::write(src.join("some-file"), b"garbage").expect("garbage file");
        fs::write(src.join(".some-hidden-file"), b"hidden").expect("hidden file");
        fs::write(src.join("some-dir").join("child"), b"child").expect("child");
        fs::write(
            src.join(".some-hidden-dir").join(".some-dot-file"),
            b"dot",
        )
        .expect("dot file");

        copy_objects_garbage(&src, &dst).expect("copy garbage");
        assert!(dst.join("some-file").is_file());
        assert!(dst.join(".some-hidden-file").is_file());
        assert!(dst.join("some-dir").join("child").is_file());
        assert!(dst.join(".some-hidden-dir").join(".some-dot-file").is_file());
        assert!(!dst.join("ab").exists(), "fanout directories are object data");
    }

    #[test]
    fn test_reject_symlinked_objects_dir_and_nested_entries() {
        use std::os::unix::fs::symlink;

        let td = TempDir::new("symlink");
        let real = td.path().join("real-objects");
        fs::create_dir_all(real.join("info")).expect("real objects");
        let linked = td.path().join("linked-objects");
        symlink(&real, &linked).expect("objects symlink");
        let err = reject_symlinked_objects(&linked).expect_err("symlinked objects dir");
        assert!(err.to_string().contains("failed to start iterator over"));

        let nested = td.path().join("nested");
        fs::create_dir_all(nested.join("d9")).expect("nested fanout");
        fs::write(nested.join("target"), b"object").expect("target");
        symlink(nested.join("target"), nested.join("d9").join("object"))
            .expect("nested symlink");
        let err = reject_symlinked_objects(&nested).expect_err("nested symlink");
        let message = err.to_string();
        assert!(message.contains("symlink") && message.contains("exists"));
    }
}
