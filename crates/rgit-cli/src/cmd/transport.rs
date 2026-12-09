//! Remote transport, wire server, archive, pull, and dashed-binary subcommands:
//! `ls-remote`, `remote`, `clone`, `fetch`, `fetch-pack`, `send-pack`, `push`, `pull`,
//! `upload-pack`, `receive-pack`, `upload-archive`, `archive`, `shell`, plus `run_dashed`
//! for `git-{upload-pack,receive-pack,upload-archive,shell}` symlinks.

use crate::cli_util::{empty_tree_oid, peel_to_tree, resolve_rev, CliError};
use crate::cmd::merge::{merge_after_fetch, PullMergeOpts};
use crate::cmd::pack_idx::{self, CliPackIndex};
use crate::cmd::pathspec::{
    load_repo_attributes_for_pathspec, CliPathspec, CliPathspecFlags,
};
use crate::cmd::sequencer::{rebase_after_fetch, PullRebaseOpts};
use crate::dispatch::split_cmdline;
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{checkout_tree, CheckoutTreeOptions, Index, IndexWriteOptions};
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tag, Tree};
use rgit_odb_pack::{
    index_pack, repack, unpack_objects, IndexPackOptions, Odb, RepackOptions, UnpackObjectsOptions,
};
use rgit_refs_config::repo::{is_git_directory, parse_gitfile, resolve_common_dir};
use rgit_refs_config::{Config, Head, RefName, RefStore, RefValue, RepoPaths};
use rgit_transport::{
    build_invocation_from_env, clone, connect_for_service, default_clone_dir, fetch,
    is_excluded_by_negative, ls_remote, map_ref_with_specs, parse_refspec, parse_url, push,
    receive_pack, rewrite_url_with_config, upload_archive, upload_pack, CloneOptions,
    FetchOptions, Packet, PktLineReader, PktLineWriter, ProtocolVersion, PushOptions,
    ReceivePackOptions, Remote, RemoteRef, Service, SidebandReader, SshChild,
    UploadArchiveOptions, UploadPackOptions, Url,
};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, BufRead, BufReader, Cursor, Write};
use std::path::{Path, PathBuf};

/// Entry point when invoked via dashed `argv[0]` symlinks (`git-upload-pack`,
/// `git-receive-pack`, `git-upload-archive`, `git-shell`).
pub fn run_dashed(service: &str, args: &[String]) -> i32 {
    let normalized = service.strip_prefix("git-").unwrap_or(service);
    let opts = GlobalOpts::default();
    match run(&opts, normalized, args) {
        Ok(code) => code,
        Err(err) => {
            err.print();
            err.code
        }
    }
}

/// Dispatches transport, remote, wire-server, archive, and `pull` subcommands.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "upload-pack" => cmd_upload_pack(opts, args),
        "receive-pack" => cmd_receive_pack(opts, args),
        "upload-archive" => cmd_upload_archive(opts, args),
        "archive" => cmd_archive(opts, args),
        "shell" => cmd_shell(opts, args),
        "remote" => crate::cmd::remote::cmd_remote(opts, args),
        "ls-remote" => crate::cmd::remote::cmd_ls_remote(opts, args),
        "clone" => cmd_clone(opts, args),
        "fetch" => cmd_fetch(opts, args),
        "fetch-pack" => cmd_fetch_pack(opts, args),
        "push" => cmd_push(opts, args),
        "send-pack" => cmd_send_pack(opts, args),
        "pull" => cmd_pull(opts, args),
        _ => Err(CliError::usage(format!(
            "fatal: unknown transport command '{}'",
            command
        ))),
    }
}

// ============================================================================
// Shared helpers
// ============================================================================

pub(crate) fn config_bool(config: &Config, key: &str, default: bool) -> bool {
    config
        .get_bool(key)
        .and_then(|r| r.ok())
        .unwrap_or(default)
}

pub(crate) fn protocol_from_config(config: &Config) -> Option<ProtocolVersion> {
    config
        .get("protocol.version")
        .and_then(|v| ProtocolVersion::parse(v.trim()))
}

/// Resolves the effective client protocol version from `protocol.version` config or
/// `GIT_TEST_PROTOCOL_VERSION` environment override.
pub(crate) fn effective_client_protocol(config: &Config) -> Option<ProtocolVersion> {
    if let Some(proto) = protocol_from_config(config) {
        return Some(proto);
    }
    if let Ok(val) = env::var("GIT_TEST_PROTOCOL_VERSION") {
        if let Some(proto) = ProtocolVersion::parse(val.trim()) {
            return Some(proto);
        }
    }
    None
}

// ============================================================================
// Shared `hideRefs` & Legacy Remote Foundation (reused across remote/fetch/wire)
// ============================================================================

/// Matcher for `transfer.hiderefs` + `<section>.hiderefs` (`uploadpack` / `receive`),
/// preserving encounter order across mixed sections and supporting `!` negation and
/// directory/exact prefix matching.
#[derive(Clone, Debug, Default)]
pub(crate) struct HideRefsMatcher {
    /// `(negated, pattern_without_trailing_slash)` in config encounter order.
    rules: Vec<(bool, String)>,
}

impl HideRefsMatcher {
    /// Builds a matcher for `section` (e.g. `"uploadpack"` or `"receive"`), combining
    /// `transfer.hiderefs` and `<section>.hiderefs` entries in encounter order.
    pub(crate) fn from_config(config: &Config, section: &str) -> Self {
        let section_key = format!("{}.hiderefs", section.to_ascii_lowercase());
        let mut rules = Vec::new();
        for (_scope, key, val_opt) in config.entries() {
            if key != "transfer.hiderefs" && key != &section_key {
                continue;
            }
            let Some(raw) = val_opt.as_deref() else {
                continue;
            };
            if raw.is_empty() {
                rules.clear();
                continue;
            }
            let (negated, rest) = if let Some(stripped) = raw.strip_prefix('!') {
                (true, stripped)
            } else {
                (false, raw)
            };
            let rest = rest.strip_prefix('^').unwrap_or(rest);
            let pattern = rest.trim_end_matches('/').to_string();
            if !pattern.is_empty() {
                rules.push((negated, pattern));
            }
        }
        HideRefsMatcher { rules }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Evaluates whether `refname` is hidden by the configured rules (last matching rule wins).
    pub(crate) fn is_hidden(&self, refname: &str) -> bool {
        for (negated, pattern) in self.rules.iter().rev() {
            if refname == pattern
                || (refname.starts_with(pattern.as_str())
                    && refname.as_bytes().get(pattern.len()) == Some(&b'/'))
            {
                return !*negated;
            }
        }
        false
    }
}

/// Origin directory of a legacy remote definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LegacyRemoteKind {
    /// `$GIT_DIR/remotes/<name>` (`URL:`, `Pull:`, `Push:` lines).
    Remotes,
    /// `$GIT_DIR/branches/<name>` (`<url>[#<branch>]`).
    Branches,
}

/// Parsed legacy remote definition from `$GIT_DIR/remotes/<name>` or `$GIT_DIR/branches/<name>`.
#[derive(Clone, Debug)]
pub(crate) struct LegacyRemoteSpec {
    pub(crate) name: String,
    pub(crate) kind: LegacyRemoteKind,
    pub(crate) path: PathBuf,
    pub(crate) urls: Vec<String>,
    pub(crate) fetch: Vec<String>,
    pub(crate) push: Vec<String>,
}

impl LegacyRemoteSpec {
    /// Loads a legacy remote named `name` from `$common_dir/remotes/<name>` (preferred)
    /// or `$common_dir/branches/<name>`.
    pub(crate) fn load(common_dir: &Path, name: &str) -> Result<Option<Self>, CliError> {
        if name.is_empty()
            || name.starts_with('/')
            || name.ends_with('/')
            || name.split('/').any(|seg| seg.is_empty() || seg == "." || seg == "..")
        {
            return Ok(None);
        }

        let rem_path = common_dir.join("remotes").join(name);
        if rem_path.is_file() {
            let text = fs::read_to_string(&rem_path)?;
            let mut urls = Vec::new();
            let mut fetch = Vec::new();
            let mut push = Vec::new();
            for raw_line in text.lines() {
                let line = raw_line.trim_end_matches('\r');
                if let Some(rest) = line.strip_prefix("URL:") {
                    let v = rest.trim();
                    if !v.is_empty() {
                        urls.push(v.to_string());
                    }
                } else if let Some(rest) = line.strip_prefix("Pull:") {
                    let v = rest.trim();
                    if !v.is_empty() {
                        fetch.push(v.to_string());
                    }
                } else if let Some(rest) = line.strip_prefix("Push:") {
                    let v = rest.trim();
                    if !v.is_empty() {
                        push.push(v.to_string());
                    }
                }
            }
            return Ok(Some(LegacyRemoteSpec {
                name: name.to_string(),
                kind: LegacyRemoteKind::Remotes,
                path: rem_path,
                urls,
                fetch,
                push,
            }));
        }

        let br_path = common_dir.join("branches").join(name);
        if br_path.is_file() {
            let text = fs::read_to_string(&br_path)?;
            let first = text.lines().next().unwrap_or("").trim();
            if first.is_empty() {
                return Ok(None);
            }
            let (url, fetch_spec, push_spec) = match first.split_once('#') {
                Some((u, frag)) if !frag.is_empty() => (
                    u.to_string(),
                    format!("refs/heads/{}:refs/heads/{}", frag, name),
                    format!("HEAD:refs/heads/{}", frag),
                ),
                Some((u, _)) => (
                    u.to_string(),
                    format!("HEAD:refs/heads/{}", name),
                    "HEAD:refs/heads/master".to_string(),
                ),
                None => (
                    first.to_string(),
                    format!("HEAD:refs/heads/{}", name),
                    "HEAD:refs/heads/master".to_string(),
                ),
            };
            return Ok(Some(LegacyRemoteSpec {
                name: name.to_string(),
                kind: LegacyRemoteKind::Branches,
                path: br_path,
                urls: vec![url],
                fetch: vec![fetch_spec],
                push: vec![push_spec],
            }));
        }

        Ok(None)
    }

    /// Lists all legacy remotes under `$common_dir/remotes` and `$common_dir/branches`,
    /// preferring `remotes/` over `branches/` on name collision.
    pub(crate) fn list_all(common_dir: &Path) -> Result<Vec<Self>, CliError> {
        let mut names: BTreeSet<String> = BTreeSet::new();
        for dir_name in ["remotes", "branches"] {
            let root = common_dir.join(dir_name);
            if root.is_dir() {
                collect_legacy_remote_names(&root, "", &mut names)?;
            }
        }
        let mut out = Vec::new();
        for name in names {
            if let Some(spec) = Self::load(common_dir, &name)? {
                out.push(spec);
            }
        }
        Ok(out)
    }

    /// Converts this legacy specification into a `rgit_transport::Remote`.
    pub(crate) fn to_remote(&self) -> Remote {
        Remote {
            name: self.name.clone(),
            url: self.urls.first().cloned(),
            push_url: None,
            fetch: self.fetch.clone(),
            push: self.push.clone(),
            mirror: false,
            tag_opt: None,
            prune: false,
        }
    }
}

fn collect_legacy_remote_names(
    dir: &Path,
    prefix: &str,
    out: &mut BTreeSet<String>,
) -> Result<(), CliError> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let fname = entry.file_name();
        let Some(name_str) = fname.to_str() else {
            continue;
        };
        let rel = if prefix.is_empty() {
            name_str.to_string()
        } else {
            format!("{}/{}", prefix, name_str)
        };
        let path = entry.path();
        if path.is_dir() {
            collect_legacy_remote_names(&path, &rel, out)?;
        } else if path.is_file() {
            out.insert(rel);
        }
    }
    Ok(())
}

/// Checks whether `name` is a configured remote in `config` (having at least one of `url`,
/// `pushurl`, `fetch`, `push`, or `vcs` — matching Git's `remote_is_configured()`) or in
/// legacy `$common_dir/{remotes,branches}/<name>`.
pub(crate) fn is_remote_configured(
    config: &Config,
    common_dir: Option<&Path>,
    name: &str,
) -> bool {
    let prefix = format!("remote.{}.", name);
    for (_scope, key, _val) in config.entries() {
        if let Some(var) = key.strip_prefix(&prefix) {
            if !var.contains('.')
                && matches!(var, "url" | "pushurl" | "fetch" | "push" | "vcs")
            {
                return true;
            }
        }
    }
    if let Some(gd) = common_dir {
        if let Ok(Some(_)) = LegacyRemoteSpec::load(gd, name) {
            return true;
        }
    }
    false
}

/// Resolves a configured remote by name from `config` (checking `is_remote_configured` so
/// stray keys like `remote.<name>.prune` alone do not count) or legacy `$common_dir`.
pub(crate) fn resolve_remote_spec(
    config: &Config,
    common_dir: Option<&Path>,
    name: &str,
) -> Result<Option<Remote>, CliError> {
    if is_remote_configured(config, None, name) {
        return Ok(Remote::from_config(config, name)?);
    }
    if let Some(gd) = common_dir {
        if let Some(legacy) = LegacyRemoteSpec::load(gd, name)? {
            return Ok(Some(legacy.to_remote()));
        }
    }
    Ok(None)
}

/// Lists all configured remotes from `config` (ignoring sections with only non-configuring
/// keys like `remote.<name>.prune`) merged with legacy `$common_dir/{remotes,branches}`.
pub(crate) fn list_all_remotes(
    config: &Config,
    common_dir: Option<&Path>,
) -> Result<Vec<Remote>, CliError> {
    let mut names: BTreeSet<String> = BTreeSet::new();
    for (_scope, key, _val) in config.entries() {
        if let Some(rest) = key.strip_prefix("remote.") {
            if let Some((sub, var)) = rest.rsplit_once('.') {
                if !sub.is_empty() && matches!(var, "url" | "pushurl" | "fetch" | "push" | "vcs") {
                    names.insert(sub.to_string());
                }
            }
        }
    }
    if let Some(gd) = common_dir {
        for legacy in LegacyRemoteSpec::list_all(gd)? {
            names.insert(legacy.name);
        }
    }
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        if let Some(rem) = resolve_remote_spec(config, common_dir, &name)? {
            out.push(rem);
        }
    }
    Ok(out)
}

pub(crate) fn env_protocol_version() -> Option<ProtocolVersion> {
    env::var("GIT_PROTOCOL")
        .ok()
        .and_then(|v| ProtocolVersion::parse_env(&v))
}

/// Resolves a server-side repository directory (matching Git's `enter_repo`).
///
/// When `strict` is `false`: tries `<dir>/.git`, `<dir>`, and `<dir>.git`.
/// When `strict` is `true`: tries `<dir>` directly only.
pub(crate) fn open_server_repo(
    opts: &GlobalOpts,
    dir: &Path,
    strict: bool,
) -> Result<(RepoPaths, Odb, RefStore, Config), CliError> {
    let paths = resolve_server_repo_paths(dir, strict)?;
    let mut config = Config::load(paths.common_dir())?;
    for (k, v) in &opts.config_overrides {
        config.add_command_override(k, v.as_deref());
    }
    let odb = Odb::open_repo(&paths)?;
    let refs = RefStore::open(&paths)?;
    Ok((paths, odb, refs, config))
}

fn strip_trailing_slashes(path: &Path) -> PathBuf {
    use std::os::unix::ffi::OsStrExt;
    let bytes = path.as_os_str().as_bytes();
    let mut end = bytes.len();
    while end > 1 && bytes[end - 1] == b'/' {
        end -= 1;
    }
    PathBuf::from(std::ffi::OsStr::from_bytes(&bytes[..end]))
}

fn probe_git_dir_candidate(cand: &Path) -> Option<PathBuf> {
    if cand.is_file() {
        let resolved = parse_gitfile(cand).ok()?;
        if is_git_directory(&resolved) {
            return Some(resolved);
        }
        return None;
    }
    if cand.is_dir() && is_git_directory(cand) {
        return Some(cand.to_path_buf());
    }
    None
}

/// Resolves a local repository path following upstream Git's `enter_repo` priority,
/// returning `(git_dir, optional_work_tree)`:
/// - In strict mode (`strict == true`): probes only `path` itself (resolving a gitfile
///   if `path` is a file, and verifying `is_git_directory`).
/// - In non-strict mode (`strict == false`): probes in exact priority order:
///   `path/.git` > `path` > `path.git/.git` > `path.git` (resolving gitfiles at every
///   step, ignoring non-git directories, and preferring inner `.git` over outer bare).
fn resolve_local_repo_with_worktree(
    path: &Path,
    strict: bool,
) -> Result<(PathBuf, Option<PathBuf>), CliError> {
    let base = strip_trailing_slashes(path);

    if strict {
        if let Some(gd) = probe_git_dir_candidate(&base) {
            return Ok((gd, None));
        }
        return Err(CliError::fatal(format!(
            "'{}' does not appear to be a git repository",
            path.display()
        )));
    }

    // 1. `<path>/.git`
    let dot_git = base.join(".git");
    if let Some(gd) = probe_git_dir_candidate(&dot_git) {
        return Ok((gd, Some(base)));
    }

    // 2. `<path>`
    if let Some(gd) = probe_git_dir_candidate(&base) {
        return Ok((gd, None));
    }

    // 3. `<path>.git/.git`
    let mut with_git = OsString::from(base.as_os_str());
    with_git.push(".git");
    let suffixed = PathBuf::from(with_git);
    let suffixed_dot_git = suffixed.join(".git");
    if let Some(gd) = probe_git_dir_candidate(&suffixed_dot_git) {
        return Ok((gd, Some(suffixed)));
    }

    // 4. `<path>.git`
    if let Some(gd) = probe_git_dir_candidate(&suffixed) {
        return Ok((gd, None));
    }

    Err(CliError::fatal(format!(
        "'{}' does not appear to be a git repository",
        path.display()
    )))
}

/// Resolves a local repository path to its Git directory following upstream `enter_repo`
/// priority (`path/.git` > `path` > `path.git/.git` > `path.git` in non-strict mode, or
/// only `path` in strict mode, resolving gitfiles at each step).
pub fn resolve_local_repo_path(path: &Path, strict: bool) -> Result<PathBuf, CliError> {
    resolve_local_repo_with_worktree(path, strict).map(|(gd, _)| gd)
}

pub(crate) fn upload_pack_is_strict(upload_pack_cmd: Option<&str>) -> bool {
    let Some(cmd) = upload_pack_cmd else {
        return false;
    };
    if let Ok(parsed) = BuiltinPackCommand::parse(cmd) {
        return parsed.args.iter().any(|t| t == "--strict");
    }
    cmd.split_whitespace().any(|t| t == "--strict")
}

pub(crate) fn absolutize_path(path: &Path) -> Result<PathBuf, CliError> {
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        Ok(env::current_dir()?.join(path))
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

fn check_local_clone_safe_directory(
    opts: &GlobalOpts,
    abs_git_dir: &Path,
    abs_work_tree: Option<&Path>,
) -> Result<(), CliError> {
    let mut safe_cfg = Config::load_without_repo()?;
    crate::repo::apply_env_config_parameters(&mut safe_cfg)?;
    for (k, v) in &opts.config_overrides {
        safe_cfg.add_command_override(k, v.as_deref());
    }

    let git_dir_err = match crate::repo::check_safe_directory(&safe_cfg, abs_git_dir) {
        Ok(()) => return Ok(()),
        Err(err) => err,
    };

    if abs_git_dir.file_name().and_then(|n| n.to_str()) == Some(".git") {
        if let Some(parent) = abs_git_dir.parent() {
            if crate::repo::check_safe_directory(&safe_cfg, parent).is_ok() {
                return Ok(());
            }
        }
    }

    if let Some(wt) = abs_work_tree {
        if crate::repo::check_safe_directory(&safe_cfg, wt).is_ok() {
            return Ok(());
        }
    }

    Err(git_dir_err)
}

fn resolve_server_repo_paths(path: &Path, strict: bool) -> Result<RepoPaths, CliError> {
    let (git_dir, work_tree) = resolve_local_repo_with_worktree(path, strict)?;
    if let Some(wt) = work_tree {
        Ok(RepoPaths::from_git_dir(git_dir, Some(wt))?)
    } else {
        open_direct_git_dir(&git_dir)
    }
}

fn open_direct_git_dir(git_dir: &Path) -> Result<RepoPaths, CliError> {
    let common_dir = resolve_common_dir(git_dir).unwrap_or_else(|_| git_dir.to_path_buf());
    let is_dot_git = git_dir.file_name().and_then(|n| n.to_str()) == Some(".git");
    let cfg_bare = Config::load(&common_dir)
        .ok()
        .and_then(|cfg| cfg.get_bool("core.bare").and_then(|r| r.ok()));

    if is_dot_git && cfg_bare != Some(true) {
        let work_tree = git_dir.parent().map(Path::to_path_buf);
        return Ok(RepoPaths::from_git_dir(git_dir, work_tree)?);
    }

    let bare = cfg_bare.unwrap_or(true);
    Ok(RepoPaths::from_parts(git_dir, common_dir, None, bare))
}

fn current_branch_short(refs: &RefStore) -> Option<String> {
    match refs.read_head().ok()? {
        Head::Attached { refname, .. } | Head::Unborn { refname } => {
            refname.strip_prefix("refs/heads/").map(str::to_string)
        }
        Head::Detached { .. } => None,
    }
}

pub(crate) fn default_fetch_remote_name(
    refs: &RefStore,
    config: &Config,
    common_dir: Option<&Path>,
) -> Option<String> {
    if let Some(br) = current_branch_short(refs) {
        if let Some(rem) = config.get(&format!("branch.{}.remote", br)) {
            if !rem.is_empty() {
                return Some(rem);
            }
        }
    }
    if let Ok(all) = list_all_remotes(config, common_dir) {
        if all.len() == 1 {
            return Some(all[0].name.clone());
        }
    }
    if is_remote_configured(config, common_dir, "origin") {
        return Some("origin".to_string());
    }
    None
}

fn default_push_remote_name(
    refs: &RefStore,
    config: &Config,
    common_dir: Option<&Path>,
) -> Option<String> {
    if let Some(br) = current_branch_short(refs) {
        if let Some(rem) = config.get(&format!("branch.{}.pushremote", br)) {
            if !rem.is_empty() {
                return Some(rem);
            }
        }
    }
    if let Some(rem) = config.get("remote.pushdefault") {
        if !rem.is_empty() {
            return Some(rem);
        }
    }
    if let Some(rem) = default_fetch_remote_name(refs, config, common_dir) {
        return Some(rem);
    }
    None
}

pub(crate) fn short_ref_display(refname: &str) -> &str {
    refname
        .strip_prefix("refs/heads/")
        .or_else(|| refname.strip_prefix("refs/tags/"))
        .or_else(|| refname.strip_prefix("refs/remotes/"))
        .unwrap_or(refname)
}

fn abbrev7(oid: &ObjectId) -> String {
    oid.to_hex()[..7].to_string()
}

pub(crate) fn is_ancestor_in_odb(odb: &Odb, ancestor: ObjectId, descendant: ObjectId) -> bool {
    if ancestor == descendant {
        return true;
    }
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    visited.insert(descendant);
    queue.push_back(descendant);
    while let Some(cur) = queue.pop_front() {
        let Ok(Some(obj)) = odb.read(&cur) else {
            continue;
        };
        if obj.kind() != ObjectKind::Commit {
            continue;
        }
        let Ok(commit) = Commit::parse(obj.data()) else {
            continue;
        };
        for &p in commit.parents() {
            if p == ancestor {
                return true;
            }
            if visited.insert(p) {
                queue.push_back(p);
            }
        }
    }
    false
}

/// Checks if a refname matches a `git ls-remote` pattern (exact, `/` tail segment, or `*` glob).
pub(crate) fn matches_ls_remote_pattern(refname: &str, pattern: &str) -> bool {
    if pattern.is_empty() {
        return false;
    }
    if pattern.contains('*') {
        if wildcard_match(pattern, refname) {
            return true;
        }
        if !pattern.starts_with("refs/") && !pattern.starts_with("*/") {
            let tail = format!("*/{}", pattern);
            return wildcard_match(&tail, refname);
        }
        return false;
    }
    if refname == pattern {
        return true;
    }
    if let Some(prefix) = refname.strip_suffix(pattern) {
        if prefix.ends_with('/') {
            return true;
        }
    }
    false
}

fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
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

/// Natural version comparison (`version:refname` / `v:refname`).
pub(crate) fn version_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let (mut i, mut j) = (0usize, 0usize);
    while i < ab.len() && j < bb.len() {
        if ab[i].is_ascii_digit() && bb[j].is_ascii_digit() {
            let mut ai = i;
            while ai < ab.len() && ab[ai] == b'0' {
                ai += 1;
            }
            let mut bj = j;
            while bj < bb.len() && bb[bj] == b'0' {
                bj += 1;
            }
            let mut a_end = ai;
            while a_end < ab.len() && ab[a_end].is_ascii_digit() {
                a_end += 1;
            }
            let mut b_end = bj;
            while b_end < bb.len() && bb[b_end].is_ascii_digit() {
                b_end += 1;
            }
            let a_len = a_end - ai;
            let b_len = b_end - bj;
            if a_len != b_len {
                return a_len.cmp(&b_len);
            }
            let ord = ab[ai..a_end].cmp(&bb[bj..b_end]);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
            if (a_end - i) != (b_end - j) {
                return (a_end - i).cmp(&(b_end - j));
            }
            i = a_end;
            j = b_end;
        } else {
            if ab[i] != bb[j] {
                return ab[i].cmp(&bb[j]);
            }
            i += 1;
            j += 1;
        }
    }
    ab.len().cmp(&bb.len())
}

// ============================================================================
// 1. Wire Server Commands: upload-pack, receive-pack, upload-archive, archive, shell
// ============================================================================

fn cmd_upload_pack(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    Repo::apply_chdirs(opts)?;

    let mut stateless_rpc = false;
    let mut advertise_refs = false;
    let mut strict = false;
    let mut _timeout: Option<u64> = None;
    let mut dir: Option<String> = None;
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
                "--stateless-rpc" => {
                    stateless_rpc = true;
                    i += 1;
                    continue;
                }
                "--advertise-refs" | "--http-backend-info-refs" => {
                    advertise_refs = true;
                    i += 1;
                    continue;
                }
                "--strict" => {
                    strict = true;
                    i += 1;
                    continue;
                }
                "--timeout" => {
                    i += 1;
                    let val = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--timeout' requires a value"))?;
                    _timeout = Some(
                        val.parse::<u64>()
                            .map_err(|_| CliError::usage(format!("invalid timeout '{}'", val)))?,
                    );
                    i += 1;
                    continue;
                }
                other if other.starts_with("--timeout=") => {
                    let val = &other["--timeout=".len()..];
                    _timeout = Some(
                        val.parse::<u64>()
                            .map_err(|_| CliError::usage(format!("invalid timeout '{}'", val)))?,
                    );
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for upload-pack",
                        other
                    )));
                }
                _ => {}
            }
        }
        if dir.is_some() {
            return Err(CliError::usage("usage: git upload-pack [<options>] <dir>"));
        }
        dir = Some(arg.to_string());
        i += 1;
    }

    let dir = dir.ok_or_else(|| CliError::usage("usage: git upload-pack [<options>] <dir>"))?;
    let (paths, odb, refs, config) = open_server_repo(opts, Path::new(&dir), strict)?;

    let env_proto = env_protocol_version();
    let cfg_proto = protocol_from_config(&config);
    let protocol_v2 =
        env_proto == Some(ProtocolVersion::V2) && cfg_proto != Some(ProtocolVersion::V1);

    let allow_reachable = config_bool(&config, "uploadpack.allowreachablesha1inwant", false)
        || config_bool(&config, "uploadpack.allowanysha1inwant", false);

    let up_opts = UploadPackOptions {
        protocol_v2,
        allow_reachable_sha1_in_want: allow_reachable,
        allow_filter: false,
        sideband: true,
        advertise_capabilities: true,
        stateless_rpc,
        advertise_refs,
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    upload_pack(&paths, &odb, &refs, &mut reader, &mut writer, &up_opts)?;
    writer.flush()?;
    Ok(0)
}

fn cmd_receive_pack(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    Repo::apply_chdirs(opts)?;

    let mut stateless_rpc = false;
    let mut advertise_refs = false;
    let mut _quiet = false;
    let mut dir: Option<String> = None;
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
                "--stateless-rpc" => {
                    stateless_rpc = true;
                    i += 1;
                    continue;
                }
                "--advertise-refs" | "--http-backend-info-refs" => {
                    advertise_refs = true;
                    i += 1;
                    continue;
                }
                "-q" | "--quiet" => {
                    _quiet = true;
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for receive-pack",
                        other
                    )));
                }
                _ => {}
            }
        }
        if dir.is_some() {
            return Err(CliError::usage("usage: git receive-pack [<options>] <dir>"));
        }
        dir = Some(arg.to_string());
        i += 1;
    }

    let dir = dir.ok_or_else(|| CliError::usage("usage: git receive-pack [<options>] <dir>"))?;
    let (paths, odb, refs, config) = open_server_repo(opts, Path::new(&dir), false)?;

    let deny_deletes = config_bool(&config, "receive.denydeletes", false);
    let deny_non_ff = config_bool(&config, "receive.denynonfastforwards", false);
    let allow_update_current = match config.get("receive.denycurrentbranch") {
        Some(v) => matches!(v.to_ascii_lowercase().as_str(), "ignore" | "false" | "warn"),
        None => false,
    };

    let rp_opts = ReceivePackOptions {
        allow_delete: !deny_deletes,
        allow_non_fast_forward: !deny_non_ff,
        allow_update_current,
        protocol_v2: false,
        stateless_rpc,
        advertise_refs,
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    receive_pack(&paths, &odb, &refs, &mut reader, &mut writer, &rp_opts)?;
    writer.flush()?;
    Ok(0)
}

fn cmd_upload_archive(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    Repo::apply_chdirs(opts)?;

    let mut dir: Option<String> = None;
    let mut end_opts = false;
    for arg in args {
        if !end_opts && arg == "--" {
            end_opts = true;
            continue;
        }
        if !end_opts && arg.starts_with('-') {
            return Err(CliError::usage(format!(
                "unknown option '{}' for upload-archive",
                arg
            )));
        }
        if dir.is_some() {
            return Err(CliError::usage("usage: git upload-archive <repo>"));
        }
        dir = Some(arg.clone());
    }

    let dir = dir.ok_or_else(|| CliError::usage("usage: git upload-archive <repo>"))?;
    let (paths, odb, refs, _config) = open_server_repo(opts, Path::new(&dir), false)?;

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    upload_archive(
        &paths,
        &odb,
        &refs,
        &mut reader,
        &mut writer,
        &UploadArchiveOptions::default(),
    )?;
    writer.flush()?;
    Ok(0)
}

fn cmd_shell(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    if args.is_empty() {
        return Err(CliError::fatal("Interactive git shell is not enabled."));
    }
    if args.len() != 2 || args[0] != "-c" {
        return Err(CliError::fatal(
            "Run with no arguments or with -c cmd",
        ));
    }
    let raw_cmd = args[1].trim();
    let tokens = split_cmdline(raw_cmd)
        .map_err(|e| CliError::fatal(format!("bad git-shell command: {}", e)))?;
    if tokens.is_empty() {
        return Err(CliError::fatal("unrecognized command ''"));
    }

    let (service, rest): (&str, &[String]) = match tokens[0].as_str() {
        "git-upload-pack" => ("upload-pack", &tokens[1..]),
        "git-receive-pack" => ("receive-pack", &tokens[1..]),
        "git-upload-archive" => ("upload-archive", &tokens[1..]),
        "git" if tokens.len() >= 2 => match tokens[1].as_str() {
            "upload-pack" => ("upload-pack", &tokens[2..]),
            "receive-pack" => ("receive-pack", &tokens[2..]),
            "upload-archive" => ("upload-archive", &tokens[2..]),
            _ => {
                return Err(CliError::fatal(format!(
                    "unrecognized command '{}'",
                    raw_cmd
                )));
            }
        },
        _ => {
            return Err(CliError::fatal(format!(
                "unrecognized command '{}'",
                raw_cmd
            )));
        }
    };

    match service {
        "upload-pack" => cmd_upload_pack(opts, rest),
        "receive-pack" => cmd_receive_pack(opts, rest),
        "upload-archive" => cmd_upload_archive(opts, rest),
        _ => unreachable!(),
    }
}

fn cmd_archive(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut format: Option<String> = None;
    let mut prefix = String::new();
    let mut output_path: Option<PathBuf> = None;
    let mut remote: Option<String> = None;
    let mut exec_path: Option<String> = None;
    let mut list_formats = false;
    let mut verbose = false;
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
                "-l" | "--list" => {
                    list_formats = true;
                    i += 1;
                    continue;
                }
                "-v" | "--verbose" => {
                    verbose = true;
                    i += 1;
                    continue;
                }
                "--worktree-attributes" => {
                    i += 1;
                    continue;
                }
                "--format" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--format' requires a value"))?;
                    format = Some(v.clone());
                    i += 1;
                    continue;
                }
                "--prefix" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--prefix' requires a value"))?;
                    prefix = v.clone();
                    i += 1;
                    continue;
                }
                "-o" | "--output" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--output' requires a value"))?;
                    output_path = Some(PathBuf::from(v));
                    i += 1;
                    continue;
                }
                "--remote" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--remote' requires a value"))?;
                    remote = Some(v.clone());
                    i += 1;
                    continue;
                }
                "--exec" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--exec' requires a value"))?;
                    exec_path = Some(v.clone());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--format=") => {
                    format = Some(other["--format=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--prefix=") => {
                    prefix = other["--prefix=".len()..].to_string();
                    i += 1;
                    continue;
                }
                other if other.starts_with("--output=") => {
                    output_path = Some(PathBuf::from(&other["--output=".len()..]));
                    i += 1;
                    continue;
                }
                other if other.starts_with("-o") && other.len() > 2 => {
                    output_path = Some(PathBuf::from(&other[2..]));
                    i += 1;
                    continue;
                }
                other if other.starts_with("--remote=") => {
                    remote = Some(other["--remote=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--exec=") => {
                    exec_path = Some(other["--exec=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other
                    if other.len() == 2
                        && other.starts_with('-')
                        && other.as_bytes()[1].is_ascii_digit() =>
                {
                    // Compression level `-0`..`-9`
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for archive",
                        other
                    )));
                }
                _ => {}
            }
        }
        positional.push(arg.to_string());
        i += 1;
    }

    if list_formats {
        println!("tar");
        println!("tar.gz");
        println!("tgz");
        return Ok(0);
    }

    let treeish = positional
        .first()
        .cloned()
        .ok_or_else(|| CliError::usage("usage: git archive [<options>] <tree-ish> [<path>...]"))?;
    let paths: Vec<String> = positional[1..].to_vec();

    // Infer format from output filename when `--format` is omitted.
    let effective_format = match format {
        Some(f) => f,
        None => {
            if let Some(ref out) = output_path {
                let s = out.to_string_lossy();
                if s.ends_with(".tar.gz") {
                    "tar.gz".to_string()
                } else if s.ends_with(".tgz") {
                    "tgz".to_string()
                } else {
                    "tar".to_string()
                }
            } else {
                "tar".to_string()
            }
        }
    };

    if effective_format != "tar" && effective_format != "tar.gz" && effective_format != "tgz" {
        return Err(CliError::fatal(format!(
            "Unknown archive format '{}'",
            effective_format
        )));
    }

    let archive_bytes = if let Some(remote_spec) = remote {
        Repo::apply_chdirs(opts)?;
        let config = Repo::open_with_config_only(opts)?;
        let effective_url = if let Some(rem) = Remote::from_config(&config, &remote_spec)? {
            rem.effective_fetch_url(&config).unwrap_or(remote_spec)
        } else {
            rewrite_url_with_config(&remote_spec, &config, false)
        };
        let parsed_url = parse_url(&effective_url)?;
        fetch_remote_archive(
            opts,
            &parsed_url,
            &effective_format,
            &prefix,
            &treeish,
            &paths,
            exec_path.as_deref(),
        )?
    } else {
        let repo = Repo::open(opts)?;
        // Resolve <tree-ish> locally so full rev-parse syntax (`HEAD~1`, `HEAD:sub`, tags, abbrevs) works.
        let resolved_oid = resolve_rev(&repo, &treeish)?;
        let root_tree_id = peel_to_tree(repo.odb(), &resolved_oid)?;
        let repo_prefix = repo.prefix().trim_matches('/');
        let (base_tree_id, archive_treeish, strip_prefix) = if repo_prefix.is_empty() {
            (root_tree_id, resolved_oid.to_hex(), String::new())
        } else {
            let sub_tid = lookup_archive_subtree(repo.odb(), &root_tree_id, repo_prefix)?;
            (sub_tid, sub_tid.to_hex(), format!("{}/", repo_prefix))
        };

        let rel_paths: Vec<String> = if paths.is_empty() {
            Vec::new()
        } else {
            let cli_ps = CliPathspec::parse(
                opts,
                repo.prefix(),
                &paths,
                CliPathspecFlags::prefer_cwd(),
            )?;
            let attr_stack = if cli_ps.has_attrs() {
                Some(load_repo_attributes_for_pathspec(
                    &repo,
                    None,
                    Some(&root_tree_id),
                )?)
            } else {
                None
            };
            let mut matched = Vec::new();
            collect_matching_archive_paths(
                repo.odb(),
                &base_tree_id,
                &strip_prefix,
                "",
                &cli_ps,
                attr_stack.as_ref(),
                &mut matched,
            )?;
            if matched.is_empty() {
                if !cli_ps.is_all_negative() {
                    return Err(CliError::fatal(format!(
                        "pathspec '{}' did not match any files",
                        paths[0]
                    )));
                }
                // Pass a filter that never matches any tree entry so `upload_archive`
                // produces an empty archive instead of archiving the whole tree.
                vec![".".to_string()]
            } else {
                matched
            }
        };
        run_local_upload_archive(
            repo.paths(),
            repo.odb(),
            repo.refs(),
            &effective_format,
            &prefix,
            &archive_treeish,
            &rel_paths,
        )?
    };

    if let Some(ref out_file) = output_path {
        fs::write(out_file, &archive_bytes)?;
    } else {
        let stdout = io::stdout();
        let mut lock = stdout.lock();
        lock.write_all(&archive_bytes)?;
        lock.flush()?;
    }

    if verbose {
        eprintln!("archive generated ({} bytes)", archive_bytes.len());
    }

    Ok(0)
}

fn lookup_archive_subtree(
    odb: &Odb,
    root_tree_id: &ObjectId,
    rel_dir: &str,
) -> Result<ObjectId, CliError> {
    let mut cur = *root_tree_id;
    for comp in rel_dir.split('/').filter(|c| !c.is_empty()) {
        let obj = odb
            .read(&cur)?
            .ok_or_else(|| CliError::fatal(format!("missing tree {}", cur.to_hex())))?;
        let tree = Tree::parse(obj.data())?;
        let Some(entry) = tree.entries().iter().find(|e| e.name() == comp.as_bytes()) else {
            return Err(CliError::fatal("current working directory is untracked"));
        };
        if entry.mode() != FileMode::Tree {
            return Err(CliError::fatal("current working directory is untracked"));
        }
        cur = *entry.id();
    }
    Ok(cur)
}

fn collect_matching_archive_paths(
    odb: &Odb,
    tree_id: &ObjectId,
    strip_prefix: &str,
    rel_dir: &str,
    cli_ps: &CliPathspec,
    attrs: Option<&rgit_refs_config::AttributeStack>,
    out: &mut Vec<String>,
) -> Result<(), CliError> {
    let obj = odb
        .read(tree_id)?
        .ok_or_else(|| CliError::fatal(format!("missing tree {}", tree_id.to_hex())))?;
    let tree = Tree::parse(obj.data())?;
    for entry in tree.entries() {
        let name = String::from_utf8_lossy(entry.name());
        let archive_rel = if rel_dir.is_empty() {
            name.into_owned()
        } else {
            format!("{}/{}", rel_dir, name)
        };
        let repo_rel = if strip_prefix.is_empty() {
            archive_rel.clone()
        } else {
            format!("{}{}", strip_prefix, archive_rel)
        };
        if entry.mode() == FileMode::Tree {
            if cli_ps.matches_prefix(repo_rel.as_bytes()) || cli_ps.matches(repo_rel.as_bytes(), true)
            {
                collect_matching_archive_paths(
                    odb,
                    entry.id(),
                    strip_prefix,
                    &archive_rel,
                    cli_ps,
                    attrs,
                    out,
                )?;
            }
        } else {
            let is_dir = entry.mode() == FileMode::Gitlink;
            if cli_ps.matches_with_attrs(repo_rel.as_bytes(), is_dir, attrs) {
                out.push(archive_rel);
            }
        }
    }
    Ok(())
}

fn build_upload_archive_request(
    format: &str,
    prefix: &str,
    treeish: &str,
    paths: &[String],
) -> Result<Vec<u8>, CliError> {
    let mut req = Vec::new();
    let mut w = PktLineWriter::new(&mut req);
    w.write_text(&format!("argument --format={}", format))?;
    if !prefix.is_empty() {
        w.write_text(&format!("argument --prefix={}", prefix))?;
    }
    w.write_text(&format!("argument {}", treeish))?;
    for p in paths {
        w.write_text(&format!("argument {}", p))?;
    }
    w.write_flush()?;
    w.flush()?;
    Ok(req)
}

fn decode_upload_archive_response<R: BufRead>(input: &mut R) -> Result<Vec<u8>, CliError> {
    let mut reader = PktLineReader::new(input);
    match reader.read_packet()? {
        Packet::Data(raw) => {
            let text = std::str::from_utf8(raw.strip_suffix(b"\n").unwrap_or(&raw))
                .unwrap_or("");
            if text == "ACK" {
                match reader.read_packet()? {
                    Packet::Flush => {}
                    _ => {
                        return Err(CliError::fatal(
                            "expected flush after upload-archive ACK",
                        ));
                    }
                }
            } else if let Some(msg) = text.strip_prefix("NACK ") {
                return Err(CliError::fatal(format!(
                    "remote error from upload-archive: {}",
                    msg
                )));
            } else {
                return Err(CliError::fatal(format!(
                    "unexpected upload-archive response: {}",
                    text
                )));
            }
        }
        _ => {
            return Err(CliError::fatal(
                "unexpected packet from upload-archive server",
            ));
        }
    }

    let mut out = Vec::new();
    let mut stderr = io::stderr();
    let mut sb = SidebandReader::new(reader);
    sb.demux_to(&mut out, &mut stderr)?;
    Ok(out)
}

fn run_local_upload_archive(
    paths: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    format: &str,
    prefix: &str,
    treeish: &str,
    path_filters: &[String],
) -> Result<Vec<u8>, CliError> {
    let req = build_upload_archive_request(format, prefix, treeish, path_filters)?;
    let mut req_cur = Cursor::new(req);
    let mut resp = Vec::new();
    upload_archive(
        paths,
        odb,
        refs,
        &mut req_cur,
        &mut resp,
        &UploadArchiveOptions {
            default_format: Some(format.to_string()),
        },
    )?;
    let mut resp_cur = Cursor::new(resp);
    decode_upload_archive_response(&mut resp_cur)
}

fn fetch_remote_archive(
    opts: &GlobalOpts,
    url: &Url,
    format: &str,
    prefix: &str,
    treeish: &str,
    paths: &[String],
    exec_path: Option<&str>,
) -> Result<Vec<u8>, CliError> {
    match url {
        Url::Local { path } | Url::File { path } => {
            let (rpaths, odb, refs, _cfg) = open_server_repo(opts, Path::new(path), false)?;
            run_local_upload_archive(&rpaths, &odb, &refs, format, prefix, treeish, paths)
        }
        Url::Ssh { .. } | Url::Scp { .. } => {
            let service = exec_path.unwrap_or("git-upload-archive");
            let inv = build_invocation_from_env(url, service, None)?;
            let mut child = SshChild::spawn(&inv, None)?;
            let req = build_upload_archive_request(format, prefix, treeish, paths)?;
            if let Some(mut stdin) = child.take_writer() {
                stdin.write_all(&req)?;
                stdin.flush()?;
            }
            let mut reader = child
                .take_reader()
                .ok_or_else(|| CliError::fatal("failed to capture upload-archive stdout"))?;
            let data = decode_upload_archive_response(&mut reader)?;
            drop(reader);
            child.finish()?;
            Ok(data)
        }
        Url::Http { .. } => Err(CliError::fatal(
            "Operation not supported by protocol (archive --remote over HTTP)",
        )),
    }
}

// ============================================================================
// 4. `clone` subcommand
// ============================================================================

fn copy_template_dir(src: &Path, dst: &Path) -> Result<(), CliError> {
    if !src.is_dir() {
        return Ok(());
    }
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        let src_path = entry.path();
        let dst_path = dst.join(&name);
        let ft = entry.file_type()?;
        if ft.is_dir() {
            copy_template_dir(&src_path, &dst_path)?;
        } else if ft.is_file() && !dst_path.exists() {
            fs::copy(&src_path, &dst_path)?;
            if let Ok(meta) = fs::metadata(&src_path) {
                let _ = fs::set_permissions(&dst_path, meta.permissions());
            }
        }
    }
    Ok(())
}

fn is_valid_git_repo_path(p: &Path) -> bool {
    if is_git_directory(p) {
        return true;
    }
    let dot_git = p.join(".git");
    if dot_git.is_dir() && is_git_directory(&dot_git) {
        return true;
    }
    if dot_git.is_file() {
        if let Ok(resolved) = parse_gitfile(&dot_git) {
            return is_git_directory(&resolved);
        }
    }
    false
}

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

fn cmd_clone(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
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

    let dest_str = if let Some(d) = positional.get(1) {
        d.clone()
    } else {
        guess_clone_dir_name(raw_url, bare)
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
    let (clone_source_url, desired_stored_url, resolved_local_git_dir) = match &parsed_url {
        Url::Local { path } => {
            let (gd, wt) = resolve_local_repo_with_worktree(Path::new(path), strict_upload_pack)?;
            let abs_gd = absolutize_path(&gd)?;
            let abs_wt = wt.as_deref().map(absolutize_path).transpose()?;
            check_local_clone_safe_directory(opts, &abs_gd, abs_wt.as_deref())?;

            let abs_raw = absolutize_path(Path::new(path))?;
            let stored = fs::canonicalize(&abs_raw).unwrap_or(abs_raw);
            let source_str = abs_gd.to_string_lossy().into_owned();
            (
                source_str.clone(),
                Some(stored.to_string_lossy().into_owned()),
                Some(source_str),
            )
        }
        Url::File { path } => {
            let (gd, wt) = resolve_local_repo_with_worktree(Path::new(path), strict_upload_pack)?;
            let abs_gd = absolutize_path(&gd)?;
            let abs_wt = wt.as_deref().map(absolutize_path).transpose()?;
            check_local_clone_safe_directory(opts, &abs_gd, abs_wt.as_deref())?;

            let source_str = format!("file://{}", abs_gd.display());
            (
                source_str,
                Some(raw_url.to_string()),
                Some(abs_gd.to_string_lossy().into_owned()),
            )
        }
        _ => (raw_url.to_string(), None, None),
    };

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

    let origin_name = origin.clone().unwrap_or_else(|| "origin".to_string());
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

    clone(&clone_source_url, &dest_path, &clone_opts)?;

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

        if let Some(ref tpl) = template_dir {
            copy_template_dir(tpl, &initial_git_dir)?;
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
// 5. `fetch` and `fetch-pack` subcommands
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

fn list_pack_filenames(pack_dir: &Path) -> HashSet<String> {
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

fn run_single_fetch(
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

    let updated = fetch(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        &eff_config,
        &fetch_target,
        &fopts,
    )?;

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

fn cmd_fetch_pack(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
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

fn cmd_push(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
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
            return Err(CliError::new(1, format!("error: failed to push some refs to '{}'\n{}", display_url, e)));
        }
    };

    let mut any_failed = false;

    if porcelain {
        println!("To {}", display_url);
        for (dst, status) in &statuses {
            let old_oid = before_remote_map.get(dst).copied();
            if status != "ok" {
                any_failed = true;
                println!("!\t:{}\t[remote rejected] ({})", dst, status);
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

fn cmd_send_pack(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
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

// ============================================================================
// 7. `pull` subcommand (composed from `fetch` + `merge_after_fetch` / `rebase_after_fetch`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PullRebaseMode {
    False,
    True,
    Merges,
    Interactive,
}

fn parse_rebase_mode(val: &str) -> Result<PullRebaseMode, CliError> {
    match val.trim().to_ascii_lowercase().as_str() {
        "false" | "no" | "off" | "0" => Ok(PullRebaseMode::False),
        "true" | "yes" | "on" | "1" => Ok(PullRebaseMode::True),
        "merges" | "m" | "preserve" | "p" => Ok(PullRebaseMode::Merges),
        "interactive" | "i" => Ok(PullRebaseMode::Interactive),
        other => Err(CliError::fatal(format!(
            "Invalid value for pull.rebase: {}",
            other
        ))),
    }
}

/// Parses `.git/FETCH_HEAD` and returns all entries marked for merge `(oid, description)`.
fn parse_fetch_head_for_merge(git_dir: &Path) -> Result<Vec<(ObjectId, String)>, CliError> {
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

fn cmd_pull(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut repo = Repo::open(opts)?;

    if repo.paths().is_bare() {
        return Err(CliError::fatal("this operation must be run in a work tree"));
    }

    // Refuse pull if an unfinished merge or cherry-pick is active.
    if repo.paths().git_dir().join("MERGE_HEAD").exists() {
        return Err(CliError::fatal(
            "You have not concluded your merge (MERGE_HEAD exists).",
        ));
    }

    let mut opt_ff: Option<bool> = None; // Some(true) = --ff, Some(false) = --no-ff
    let mut opt_ff_only = false;
    let mut opt_rebase: Option<PullRebaseMode> = None;
    let mut squash = false;
    let mut no_commit = false;
    let mut allow_unrelated = false;
    let mut strategy: Option<String> = None;
    let mut strategy_opts: Vec<String> = Vec::new();
    let mut message: Option<String> = None;
    let mut opt_autostash: Option<bool> = None;
    let mut tags = false;
    let mut no_tags = false;
    let mut prune = false;
    let mut force = false;
    let mut append = false;
    let mut fetch_all = false;
    let mut quiet = false;
    let mut verbose = false;
    let mut set_upstream = false;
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
                "--ff" => {
                    opt_ff = Some(true);
                    opt_ff_only = false;
                    i += 1;
                    continue;
                }
                "--no-ff" => {
                    opt_ff = Some(false);
                    opt_ff_only = false;
                    i += 1;
                    continue;
                }
                "--ff-only" => {
                    opt_ff_only = true;
                    opt_ff = None;
                    i += 1;
                    continue;
                }
                "-r" | "--rebase" => {
                    opt_rebase = Some(PullRebaseMode::True);
                    i += 1;
                    continue;
                }
                "--no-rebase" => {
                    opt_rebase = Some(PullRebaseMode::False);
                    i += 1;
                    continue;
                }
                "--squash" => {
                    squash = true;
                    i += 1;
                    continue;
                }
                "--no-squash" => {
                    squash = false;
                    i += 1;
                    continue;
                }
                "--no-commit" => {
                    no_commit = true;
                    i += 1;
                    continue;
                }
                "--commit" => {
                    no_commit = false;
                    i += 1;
                    continue;
                }
                "--allow-unrelated-histories" => {
                    allow_unrelated = true;
                    i += 1;
                    continue;
                }
                "--autostash" => {
                    opt_autostash = Some(true);
                    i += 1;
                    continue;
                }
                "--no-autostash" => {
                    opt_autostash = Some(false);
                    i += 1;
                    continue;
                }
                "-t" | "--tags" => {
                    tags = true;
                    no_tags = false;
                    i += 1;
                    continue;
                }
                "--no-tags" => {
                    no_tags = true;
                    tags = false;
                    i += 1;
                    continue;
                }
                "-p" | "--prune" => {
                    prune = true;
                    i += 1;
                    continue;
                }
                "-f" | "--force" => {
                    force = true;
                    i += 1;
                    continue;
                }
                "-a" | "--append" => {
                    append = true;
                    i += 1;
                    continue;
                }
                "--all" => {
                    fetch_all = true;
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
                "--edit" | "-e" | "--no-edit" | "--stat" | "-n" | "--no-stat" | "--log"
                | "--no-log" | "--signoff" | "--no-signoff" | "--verify-signatures"
                | "--no-verify-signatures" | "--progress" | "--no-progress" | "--update-shallow"
                | "--recurse-submodules" | "--no-recurse-submodules" | "-4" | "--ipv4" | "-6"
                | "--ipv6" | "--verify" | "--no-verify" => {
                    i += 1;
                    continue;
                }
                "-s" | "--strategy" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--strategy' requires a value"))?;
                    strategy = Some(v.clone());
                    i += 1;
                    continue;
                }
                "-X" | "--strategy-option" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| {
                        CliError::usage("option '--strategy-option' requires a value")
                    })?;
                    strategy_opts.push(v.clone());
                    i += 1;
                    continue;
                }
                "-m" | "--message" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--message' requires a value"))?;
                    message = Some(v.clone());
                    i += 1;
                    continue;
                }
                "--upload-pack" | "-j" | "--jobs" | "-o" | "--server-option" | "--cleanup" => {
                    i += 2;
                    continue;
                }
                other if other.starts_with("--rebase=") => {
                    opt_rebase = Some(parse_rebase_mode(&other["--rebase=".len()..])?);
                    i += 1;
                    continue;
                }
                other if other.starts_with("-s") && other.len() > 2 => {
                    strategy = Some(other[2..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--strategy=") => {
                    strategy = Some(other["--strategy=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("-X") && other.len() > 2 => {
                    strategy_opts.push(other[2..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--strategy-option=") => {
                    strategy_opts.push(other["--strategy-option=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--message=") => {
                    message = Some(other["--message=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other
                    if other.starts_with("--upload-pack=")
                        || other.starts_with("--jobs=")
                        || other.starts_with("-j")
                        || other.starts_with("--server-option=")
                        || other.starts_with("--cleanup=")
                        || other.starts_with("--log=")
                        || other.starts_with("--recurse-submodules=") =>
                {
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for pull",
                        other
                    )));
                }
                _ => {}
            }
        }
        positional.push(arg.to_string());
        i += 1;
    }

    // Resolve rebase mode from CLI > `branch.<cur>.rebase` > `pull.rebase` > False.
    let cur_branch = current_branch_short(repo.refs());
    let cfg_rebase_val = cur_branch
        .as_ref()
        .and_then(|br| repo.config().get(&format!("branch.{}.rebase", br)))
        .or_else(|| repo.config().get("pull.rebase"));
    let rebase_mode = match opt_rebase {
        Some(m) => m,
        None => match cfg_rebase_val {
            Some(ref v) => parse_rebase_mode(v)?,
            None => PullRebaseMode::False,
        },
    };

    if rebase_mode != PullRebaseMode::False && squash {
        return Err(CliError::fatal(
            "Cannot rebase onto multiple branches / --squash is incompatible with --rebase",
        ));
    }

    // Resolve FF policy from CLI > `pull.ff`.
    let pull_ff_cfg = repo.config().get("pull.ff");
    let (ff_only, no_ff) = if opt_ff_only {
        (true, false)
    } else if let Some(ff) = opt_ff {
        (false, !ff)
    } else if let Some(ref val) = pull_ff_cfg {
        match val.trim().to_ascii_lowercase().as_str() {
            "only" => (true, false),
            "false" | "no" | "0" => (false, true),
            _ => (false, false),
        }
    } else {
        (false, false)
    };
    let reconcile_specified = opt_rebase.is_some()
        || cfg_rebase_val.is_some()
        || opt_ff_only
        || opt_ff.is_some()
        || pull_ff_cfg.is_some();

    // Determine remote & fetch refspecs.
    let (remote_name, refspecs): (String, Vec<String>) = if let Some(first) = positional.first() {
        (first.clone(), positional[1..].to_vec())
    } else {
        let Some(ref br) = cur_branch else {
            return Err(CliError::fatal(
                "You are not currently on a branch.\nPlease specify which branch you want to merge with.",
            ));
        };
        let branch_remote = repo.config().get(&format!("branch.{}.remote", br));
        let branch_merge = repo.config().get(&format!("branch.{}.merge", br));
        if branch_remote.is_none() || branch_merge.is_none() {
            return Err(CliError::new(
                1,
                format!(
                    "There is no tracking information for the current branch.\nPlease specify which branch you want to merge with."
                ),
            ));
        }
        (branch_remote.unwrap(), Vec::new())
    };

    // Step 1: Perform fetch.
    let fopts = FetchOptions {
        refspecs: Vec::new(),
        tags,
        prune,
        force,
        dry_run: false,
        no_write_fetch_head: false,
        protocol: protocol_from_config(repo.config()),
    };

    if fetch_all {
        let remotes = Remote::list_all(repo.config())?;
        let mut first = true;
        for rem in remotes {
            run_single_fetch(
                &repo,
                &rem.name,
                &[],
                &fopts,
                no_tags,
                &[],
                false,
                append || !first,
                false,
                quiet,
                verbose,
            )?;
            first = false;
        }
    } else {
        run_single_fetch(
            &repo,
            &remote_name,
            &refspecs,
            &fopts,
            no_tags,
            &[],
            false,
            append,
            set_upstream,
            quiet,
            verbose,
        )?;
    }

    // Refresh ODB so newly fetched packfiles are immediately readable.
    repo.odb_mut().refresh()?;

    // Step 2: Determine merge target from FETCH_HEAD.
    let merge_entries = parse_fetch_head_for_merge(repo.paths().git_dir())?;
    let Some((fetch_head_oid, fetch_desc)) = merge_entries.first().cloned() else {
        return Err(CliError::new(
            1,
            "Your configuration specifies to merge with a ref from the remote, but no such ref was fetched.",
        ));
    };

    // Special case: Unborn HEAD (pulling into an empty repository) fast-forwards directly.
    if let Head::Unborn { refname } = repo.refs().read_head()? {
        let r = RefName::new(&refname)?;
        repo.refs()
            .update_no_deref(&r, &fetch_head_oid, None, Some("pull: Fast-forward"))?;
        let mut index = Index::new();
        checkout_tree(
            repo.paths(),
            repo.odb(),
            &mut index,
            None,
            &fetch_head_oid,
            &CheckoutTreeOptions::forced(),
        )?;
        index.write(repo.index_path(), &IndexWriteOptions::default())?;
        return Ok(0);
    }

    // Git 2.39.5 requires an explicit reconcile mode (`--rebase`/`--no-rebase`/`--ff`/
    // `--no-ff`/`--ff-only`/`pull.rebase`/`branch.<cur>.rebase`/`pull.ff`) whenever `HEAD`
    // and `FETCH_HEAD` have diverged (`t6402` #9). Fast-forward and already-up-to-date pulls
    // continue cleanly without requiring a reconcile option.
    if !reconcile_specified {
        if let Some(head_oid) = repo.refs().read_head()?.id() {
            let head_commit =
                rgit_revwalk_diff::peel_to_non_tag(repo.odb(), &head_oid).unwrap_or(head_oid);
            let fetch_commit = rgit_revwalk_diff::peel_to_non_tag(repo.odb(), &fetch_head_oid)
                .unwrap_or(fetch_head_oid);
            let head_is_anc =
                rgit_revwalk_diff::is_ancestor(repo.odb(), &head_commit, &fetch_commit)
                    .unwrap_or(false);
            let fetch_is_anc =
                rgit_revwalk_diff::is_ancestor(repo.odb(), &fetch_commit, &head_commit)
                    .unwrap_or(false);
            if !head_is_anc && !fetch_is_anc {
                return Err(CliError::fatal(
                    "Need to specify how to reconcile divergent branches.",
                ));
            }
        }
    }

    // Step 3: Compose with `rebase_after_fetch` or `merge_after_fetch`.
    let autostash = opt_autostash.unwrap_or(false);
    match rebase_mode {
        PullRebaseMode::False => {
            let label = if fetch_desc.is_empty() {
                fetch_head_oid.to_hex()
            } else {
                fetch_desc
            };
            let mopts = PullMergeOpts {
                ff_only,
                no_ff,
                squash,
                no_commit,
                allow_unrelated_histories: allow_unrelated,
                strategy,
                strategy_opts,
                message,
                autostash,
                quiet,
                verbose,
            };
            merge_after_fetch(&mut repo, &fetch_head_oid, &label, &mopts)
        }
        PullRebaseMode::True | PullRebaseMode::Merges | PullRebaseMode::Interactive => {
            let ropts = PullRebaseOpts {
                rebase_merges: rebase_mode == PullRebaseMode::Merges,
                interactive: rebase_mode == PullRebaseMode::Interactive,
                autostash,
                onto: None,
                quiet,
                verbose,
                strategy,
                strategy_options: strategy_opts,
            };
            rebase_after_fetch(&mut repo, &fetch_head_oid, &ropts)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{FileMode, Signature, Timestamp, Tree, TreeEntry};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(prefix: &str) -> PathBuf {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "rgit_cli_transport_{}_{}_{}",
            prefix,
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn repo_opts(work_tree: &Path) -> GlobalOpts {
        GlobalOpts {
            git_dir: Some(work_tree.join(".git")),
            work_tree: Some(work_tree.to_path_buf()),
            config_overrides: vec![
                ("user.name".to_string(), Some("Transport Test".to_string())),
                ("user.email".to_string(), Some("transport@test.local".to_string())),
            ],
            ..GlobalOpts::default()
        }
    }

    fn bare_opts(git_dir: &Path) -> GlobalOpts {
        GlobalOpts {
            git_dir: Some(git_dir.to_path_buf()),
            bare: true,
            ..GlobalOpts::default()
        }
    }

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    /// Initializes a clean non-bare repository with one initial commit on `refs/heads/main`.
    fn init_seed_repo(dir: &Path, files: &[(&str, &[u8])]) -> ObjectId {
        let git_dir = dir.join(".git");
        fs::create_dir_all(git_dir.join("objects")).unwrap();
        fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
        fs::create_dir_all(git_dir.join("refs/tags")).unwrap();
        fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();
        fs::write(
            git_dir.join("config"),
            b"[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n[user]\n\tname = Seed\n\temail = seed@test.local\n",
        )
        .unwrap();

        let paths = RepoPaths::from_git_dir(&git_dir, Some(dir.to_path_buf())).unwrap();
        let odb = Odb::open_repo(&paths).unwrap();
        let refs = RefStore::open(&paths).unwrap();

        let oid = write_commit(&paths, &odb, &refs, "refs/heads/main", &[], files, "initial commit", 1_700_000_000);
        // Populate working tree + index so merge/rebase/pull work immediately.
        let mut idx = Index::new();
        checkout_tree(&paths, &odb, &mut idx, None, &oid, &CheckoutTreeOptions::forced()).unwrap();
        idx.write(&paths.index_path(), &IndexWriteOptions::default()).unwrap();
        oid
    }

    fn init_bare_repo(dir: &Path) {
        fs::create_dir_all(dir.join("objects")).unwrap();
        fs::create_dir_all(dir.join("refs/heads")).unwrap();
        fs::create_dir_all(dir.join("refs/tags")).unwrap();
        fs::write(dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();
        fs::write(
            dir.join("config"),
            b"[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = true\n",
        )
        .unwrap();
    }

    fn write_commit(
        _paths: &RepoPaths,
        odb: &Odb,
        refs: &RefStore,
        branch_ref: &str,
        parents: &[ObjectId],
        files: &[(&str, &[u8])],
        msg: &str,
        ts: i64,
    ) -> ObjectId {
        let mut tree = Tree::new();
        for (name, content) in files {
            let blob_id = odb.write(ObjectKind::Blob, content).unwrap();
            tree.insert(TreeEntry::new(FileMode::Regular, name.as_bytes().to_vec(), blob_id));
        }
        let tree_id = odb.write(ObjectKind::Tree, &tree.serialize()).unwrap();

        let sig = Signature::new(
            "Test User",
            "test@example.com",
            Timestamp::new(ts, 0),
        );
        let commit = Commit::new(
            tree_id,
            parents.to_vec(),
            sig.clone(),
            sig,
            Vec::new(),
            format!("{}\n", msg),
        );
        let commit_id = odb.write(ObjectKind::Commit, &commit.serialize()).unwrap();
        let rname = RefName::new(branch_ref).unwrap();
        refs.update_no_deref(&rname, &commit_id, None, Some(msg)).unwrap();
        commit_id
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
    fn test_remote_lifecycle_commands() {
        let root = temp_dir("remote");
        let upstream = root.join("upstream");
        let work = root.join("work");
        init_seed_repo(&upstream, &[("a.txt", b"hello\n")]);
        init_seed_repo(&work, &[("a.txt", b"hello\n")]);

        let opts = repo_opts(&work);
        let up_str = upstream.to_string_lossy().into_owned();

        // add + get-url + set-url
        assert_eq!(run(&opts, "remote", &s(&["add", "up", &up_str])).unwrap(), 0);
        assert_eq!(run(&opts, "remote", &s(&["-v"])).unwrap(), 0);
        assert_eq!(run(&opts, "remote", &s(&["get-url", "up"])).unwrap(), 0);
        assert_eq!(
            run(&opts, "remote", &s(&["set-url", "up", &up_str])).unwrap(),
            0
        );
        // set-branches + set-head + show
        assert_eq!(
            run(&opts, "remote", &s(&["set-branches", "up", "main"])).unwrap(),
            0
        );
        assert_eq!(
            run(&opts, "remote", &s(&["set-head", "up", "-a"])).unwrap(),
            0
        );
        assert_eq!(run(&opts, "remote", &s(&["show", "up"])).unwrap(), 0);
        // rename + remove
        assert_eq!(
            run(&opts, "remote", &s(&["rename", "up", "origin"])).unwrap(),
            0
        );
        let cfg = Config::load(&work.join(".git")).unwrap();
        assert!(Remote::from_config(&cfg, "up").unwrap().is_none());
        assert!(Remote::from_config(&cfg, "origin").unwrap().is_some());

        assert_eq!(run(&opts, "remote", &s(&["rm", "origin"])).unwrap(), 0);
        let cfg2 = Config::load(&work.join(".git")).unwrap();
        assert!(Remote::from_config(&cfg2, "origin").unwrap().is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_ls_remote_flags_and_exit_code() {
        let root = temp_dir("ls_remote");
        let repo_dir = root.join("repo");
        let c1 = init_seed_repo(&repo_dir, &[("hello.txt", b"hi\n")]);
        let paths = RepoPaths::from_git_dir(&repo_dir.join(".git"), Some(repo_dir.clone())).unwrap();
        let refs = RefStore::open(&paths).unwrap();
        refs.update_no_deref(&RefName::new("refs/tags/v1.0").unwrap(), &c1, None, None)
            .unwrap();

        let opts = GlobalOpts::default();
        let url = repo_dir.to_string_lossy().into_owned();
        assert_eq!(run(&opts, "ls-remote", &s(&["--heads", "--symref", &url])).unwrap(), 0);
        assert_eq!(run(&opts, "ls-remote", &s(&["--tags", "--sort=-v:refname", &url])).unwrap(), 0);
        assert_eq!(run(&opts, "ls-remote", &s(&["--get-url", &url])).unwrap(), 0);
        assert_eq!(
            run(&opts, "ls-remote", &s(&["--exit-code", &url, "refs/heads/nonexistent"])).unwrap(),
            2
        );
        assert_eq!(
            run(&opts, "ls-remote", &s(&["--exit-code", &url, "main"])).unwrap(),
            0
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_clone_variants_and_cleanup() {
        let root = temp_dir("clone");
        let src = root.join("src");
        let c1 = init_seed_repo(&src, &[("README.md", b"clone payload\n")]);
        let src_paths = RepoPaths::from_git_dir(&src.join(".git"), Some(src.clone())).unwrap();
        let src_refs = RefStore::open(&src_paths).unwrap();
        src_refs
            .update_no_deref(&RefName::new("refs/heads/side").unwrap(), &c1, None, None)
            .unwrap();
        src_refs
            .update_no_deref(&RefName::new("refs/tags/v1").unwrap(), &c1, None, None)
            .unwrap();

        let opts = GlobalOpts::default();
        let src_url = src.to_string_lossy().into_owned();

        // Standard non-bare clone populates worktree and index.
        let wt = root.join("wt");
        assert_eq!(
            run(&opts, "clone", &s(&["-q", "-c", "core.autocrlf=false", &src_url, wt.to_str().unwrap()])).unwrap(),
            0
        );
        assert_eq!(fs::read_to_string(wt.join("README.md")).unwrap(), "clone payload\n");
        assert!(wt.join(".git/index").exists());

        // Bare clone + separate-git-dir clone + single-branch --no-tags clone.
        let bare = root.join("bare.git");
        assert_eq!(
            run(&opts, "clone", &s(&["-q", "--bare", &src_url, bare.to_str().unwrap()])).unwrap(),
            0
        );
        assert!(bare.join("HEAD").exists());
        assert!(!bare.join("README.md").exists());

        let sep_wt = root.join("sep_wt");
        let sep_git = root.join("sep_git");
        assert_eq!(
            run(
                &opts,
                "clone",
                &s(&[
                    "-q",
                    "--separate-git-dir",
                    sep_git.to_str().unwrap(),
                    "--single-branch",
                    "--no-tags",
                    "-b",
                    "side",
                    &src_url,
                    sep_wt.to_str().unwrap()
                ])
            )
            .unwrap(),
            0
        );
        assert!(sep_wt.join(".git").is_file());
        assert!(sep_git.join("HEAD").exists());
        assert_eq!(fs::read_to_string(sep_wt.join("README.md")).unwrap(), "clone payload\n");
        let sep_paths = RepoPaths::from_git_dir(&sep_git, Some(sep_wt.clone())).unwrap();
        let sep_refs = RefStore::open(&sep_paths).unwrap();
        assert!(sep_refs.list("refs/tags/").unwrap().is_empty());
        assert!(sep_refs.resolve("refs/remotes/origin/main").unwrap().is_none());
        assert!(sep_refs.resolve("refs/remotes/origin/side").unwrap().is_some());

        // Failed clone cleans up destination.
        let missing_dst = root.join("should_not_exist");
        assert!(run(
            &opts,
            "clone",
            &s(&["-q", root.join("does_not_exist").to_str().unwrap(), missing_dst.to_str().unwrap()])
        )
        .is_err());
        assert!(!missing_dst.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_fetch_push_and_pull_roundtrip() {
        let root = temp_dir("roundtrip");
        let bare = root.join("origin.git");
        let seed = root.join("seed");
        init_bare_repo(&bare);
        let c1 = init_seed_repo(&seed, &[("file.txt", b"v1\n")]);

        // Push seed -> bare via `cmd_push` with `-u`.
        let seed_opts = repo_opts(&seed);
        let bare_str = bare.to_string_lossy().into_owned();
        assert_eq!(
            run(&seed_opts, "remote", &s(&["add", "origin", &bare_str])).unwrap(),
            0
        );
        assert_eq!(
            run(&seed_opts, "push", &s(&["-q", "-u", "origin", "main"])).unwrap(),
            0
        );

        // Clone bare -> clone_a and clone_b.
        let gopts = GlobalOpts::default();
        let clone_a = root.join("clone_a");
        let clone_b = root.join("clone_b");
        assert_eq!(
            run(&gopts, "clone", &s(&["-q", &bare_str, clone_a.to_str().unwrap()])).unwrap(),
            0
        );
        assert_eq!(
            run(&gopts, "clone", &s(&["-q", &bare_str, clone_b.to_str().unwrap()])).unwrap(),
            0
        );

        // Advance clone_a with commit c2 and push with `--porcelain`.
        let a_paths = RepoPaths::from_git_dir(&clone_a.join(".git"), Some(clone_a.clone())).unwrap();
        let a_odb = Odb::open_repo(&a_paths).unwrap();
        let a_refs = RefStore::open(&a_paths).unwrap();
        let c2 = write_commit(
            &a_paths,
            &a_odb,
            &a_refs,
            "refs/heads/main",
            &[c1],
            &[("file.txt", b"v2\n")],
            "second commit",
            1_700_000_100,
        );
        let a_opts = repo_opts(&clone_a);
        assert_eq!(
            run(&a_opts, "push", &s(&["--porcelain", "origin", "main"])).unwrap(),
            0
        );

        // Fetch in clone_b with `--dry-run` first (must not move origin/main), then real fetch.
        let b_opts = repo_opts(&clone_b);
        assert_eq!(run(&b_opts, "fetch", &s(&["-q", "--dry-run", "origin"])).unwrap(), 0);
        let b_paths = RepoPaths::from_git_dir(&clone_b.join(".git"), Some(clone_b.clone())).unwrap();
        let b_refs = RefStore::open(&b_paths).unwrap();
        assert_eq!(b_refs.resolve("refs/remotes/origin/main").unwrap(), Some(c1));

        // Pull (fast-forward) in clone_b brings HEAD and worktree to c2.
        assert_eq!(run(&b_opts, "pull", &s(&["-q", "--ff-only"])).unwrap(), 0);
        assert_eq!(b_refs.resolve("HEAD").unwrap(), Some(c2));
        assert_eq!(fs::read_to_string(clone_b.join("file.txt")).unwrap(), "v2\n");

        // Advance clone_a to c3, advance clone_b locally to c4 on another file, then pull --rebase.
        let c3 = write_commit(
            &a_paths,
            &a_odb,
            &a_refs,
            "refs/heads/main",
            &[c2],
            &[("file.txt", b"v2\n"), ("from_a.txt", b"a\n")],
            "commit from a",
            1_700_000_200,
        );
        assert_eq!(run(&a_opts, "push", &s(&["-q", "origin", "main"])).unwrap(), 0);

        let b_odb = Odb::open_repo(&b_paths).unwrap();
        let _c4 = write_commit(
            &b_paths,
            &b_odb,
            &b_refs,
            "refs/heads/main",
            &[c2],
            &[("file.txt", b"v2\n"), ("from_b.txt", b"b\n")],
            "commit from b",
            1_700_000_300,
        );
        let mut b_idx = Index::new();
        checkout_tree(&b_paths, &b_odb, &mut b_idx, None, &_c4, &CheckoutTreeOptions::forced()).unwrap();
        b_idx.write(&b_paths.index_path(), &IndexWriteOptions::default()).unwrap();

        assert_eq!(run(&b_opts, "pull", &s(&["-q", "--rebase"])).unwrap(), 0);
        let rebased_head = b_refs.resolve("HEAD").unwrap().unwrap();
        let b_odb_after = Odb::open_repo(&b_paths).unwrap();
        let head_obj = b_odb_after.read(&rebased_head).unwrap().unwrap();
        let head_commit = Commit::parse(head_obj.data()).unwrap();
        assert_eq!(head_commit.parents(), &[c3]);
        assert_eq!(fs::read_to_string(clone_b.join("from_a.txt")).unwrap(), "a\n");
        assert_eq!(fs::read_to_string(clone_b.join("from_b.txt")).unwrap(), "b\n");

        // Bare repo check via `bare_opts`
        assert_eq!(run(&bare_opts(&bare), "remote", &s(&[])).unwrap(), 0);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_archive_local_and_remote() {
        let root = temp_dir("archive");
        let repo_dir = root.join("repo");
        init_seed_repo(&repo_dir, &[("hello.txt", b"archive content\n")]);

        let opts = repo_opts(&repo_dir);
        let out_tar = root.join("out.tar");
        assert_eq!(
            run(
                &opts,
                "archive",
                &s(&[
                    "--format=tar",
                    "--prefix=proj/",
                    "-o",
                    out_tar.to_str().unwrap(),
                    "HEAD"
                ])
            )
            .unwrap(),
            0
        );
        let tar_bytes = fs::read(&out_tar).unwrap();
        assert!(tar_bytes.len() >= 1024);
        assert!(tar_bytes.windows(14).any(|w| w == b"proj/hello.txt"));
        assert!(tar_bytes.windows(16).any(|w| w == b"archive content\n"));

        // Archive via `--remote=<local_path>`.
        let remote_tar = root.join("remote.tar");
        let gopts = GlobalOpts::default();
        assert_eq!(
            run(
                &gopts,
                "archive",
                &s(&[
                    "--format=tar",
                    "--remote",
                    repo_dir.to_str().unwrap(),
                    "-o",
                    remote_tar.to_str().unwrap(),
                    "HEAD"
                ])
            )
            .unwrap(),
            0
        );
        let remote_bytes = fs::read(&remote_tar).unwrap();
        assert!(remote_bytes.windows(9).any(|w| w == b"hello.txt"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_run_dashed_routing_and_shell() {
        let root = temp_dir("dashed");
        let repo_dir = root.join("repo");
        init_seed_repo(&repo_dir, &[("x.txt", b"x\n")]);

        // `git-upload-pack --advertise-refs <dir>` succeeds with exit 0.
        assert_eq!(
            run_dashed(
                "git-upload-pack",
                &s(&["--advertise-refs", repo_dir.to_str().unwrap()])
            ),
            0
        );
        // `git-receive-pack --advertise-refs <dir>` succeeds with exit 0.
        assert_eq!(
            run_dashed(
                "git-receive-pack",
                &s(&["--advertise-refs", repo_dir.to_str().unwrap()])
            ),
            0
        );
        // `git-shell -c "git-upload-pack --advertise-refs '<dir>'"` routes cleanly.
        let shell_cmd = format!(
            "git-upload-pack --advertise-refs '{}'",
            repo_dir.display()
        );
        assert_eq!(run_dashed("git-shell", &s(&["-c", &shell_cmd])), 0);
        // Disallowed command under `git-shell -c` is rejected with non-zero code.
        assert_ne!(run_dashed("git-shell", &s(&["-c", "rm -rf /tmp"])), 0);
        // Unknown dashed service returns non-zero code.
        assert_ne!(run_dashed("git-unknown-service", &s(&[])), 0);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_resolve_local_repo_path_priority_and_strict_gitfile() {
        let root = temp_dir("local_repo_priority");

        let make_bare_skeleton = |dir: &Path| {
            fs::create_dir_all(dir.join("objects")).unwrap();
            fs::create_dir_all(dir.join("refs/heads")).unwrap();
            fs::write(dir.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        };

        // 1. `foo.git` bare only -> `foo` resolves to `foo.git`.
        let case1 = root.join("c1");
        make_bare_skeleton(&case1.join("foo.git"));
        assert_eq!(
            resolve_local_repo_path(&case1.join("foo"), false).unwrap(),
            case1.join("foo.git")
        );
        // Strict mode rejects suffix fallback.
        assert!(resolve_local_repo_path(&case1.join("foo"), true).is_err());

        // 2. `foo.git` worktree (`foo.git/.git`) -> `foo` resolves to `foo.git/.git`.
        let case2 = root.join("c2");
        make_bare_skeleton(&case2.join("foo.git/.git"));
        assert_eq!(
            resolve_local_repo_path(&case2.join("foo"), false).unwrap(),
            case2.join("foo.git/.git")
        );

        // 3. `foo` (bare) beats `foo.git/.git` and `foo.git`.
        let case3 = root.join("c3");
        make_bare_skeleton(&case3.join("foo"));
        make_bare_skeleton(&case3.join("foo.git/.git"));
        make_bare_skeleton(&case3.join("foo.git"));
        assert_eq!(
            resolve_local_repo_path(&case3.join("foo"), false).unwrap(),
            case3.join("foo")
        );

        // 4. `foo/.git` beats `foo` (inner `.git` over outer bare) and `foo.git`.
        let case4 = root.join("c4");
        make_bare_skeleton(&case4.join("foo"));
        make_bare_skeleton(&case4.join("foo/.git"));
        make_bare_skeleton(&case4.join("foo.git"));
        assert_eq!(
            resolve_local_repo_path(&case4.join("foo"), false).unwrap(),
            case4.join("foo/.git")
        );

        // 5. Non-git `foo/` directory is ignored in favor of `foo.git`.
        let case5 = root.join("c5");
        fs::create_dir_all(case5.join("foo")).unwrap();
        make_bare_skeleton(&case5.join("foo.git"));
        assert_eq!(
            resolve_local_repo_path(&case5.join("foo"), false).unwrap(),
            case5.join("foo.git")
        );

        // 6. Strict mode accepts a direct gitfile (`wt/.git` -> real git dir) and rejects `wt`.
        let case6 = root.join("c6");
        let real_gd = case6.join("real.git");
        make_bare_skeleton(&real_gd);
        let wt = case6.join("wt");
        fs::create_dir_all(&wt).unwrap();
        fs::write(wt.join(".git"), format!("gitdir: {}\n", real_gd.display())).unwrap();
        assert_eq!(
            resolve_local_repo_path(&wt.join(".git"), true).unwrap(),
            real_gd
        );
        assert!(resolve_local_repo_path(&wt, true).is_err());
        // Non-strict mode resolves `wt` via `wt/.git` gitfile.
        assert_eq!(resolve_local_repo_path(&wt, false).unwrap(), real_gd);

        // 7. `upload_pack_is_strict` parses `--strict` from `--upload-pack` command strings.
        assert!(upload_pack_is_strict(Some("git upload-pack --strict")));
        assert!(upload_pack_is_strict(Some("git-upload-pack --strict")));
        assert!(!upload_pack_is_strict(Some("git upload-pack")));
        assert!(!upload_pack_is_strict(None));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_t1060_object_corruption_clone_and_fetch_invariants() {
        let root = temp_dir("t1060_corruption");

        // 1. Setup `bit-error` (corrupt loose blob), `no-bit-error` (distinct commit, healthy same blob),
        //    and `misnamed` (valid loose object for different bytes stored under expected blob OID).
        let bit_error = root.join("bit-error");
        let _c_bit = init_seed_repo(&bit_error, &[("content.t", b"content\n")]);
        let blob_oid = rgit_object::hash_object(ObjectKind::Blob, b"content\n");
        let hex = blob_oid.to_hex();
        let corrupt_path = bit_error
            .join(".git/objects")
            .join(&hex[..2])
            .join(&hex[2..]);
        let mut raw = fs::read(&corrupt_path).unwrap();
        let mut perms = fs::metadata(&corrupt_path).unwrap().permissions();
        perms.set_readonly(false);
        fs::set_permissions(&corrupt_path, perms).unwrap();
        raw[10] = 0;
        fs::write(&corrupt_path, &raw).unwrap();

        let no_bit_error = root.join("no-bit-error");
        let no_bit_gd = no_bit_error.join(".git");
        init_bare_repo(&no_bit_gd);
        let nb_paths = RepoPaths::from_git_dir(&no_bit_gd, Some(no_bit_error.clone())).unwrap();
        Config::set_in_file(&nb_paths.config_path(), "core.bare", "false", true).unwrap();
        let nb_odb = Odb::open_repo(&nb_paths).unwrap();
        let nb_refs = RefStore::open(&nb_paths).unwrap();
        let _c_clean = write_commit(
            &nb_paths,
            &nb_odb,
            &nb_refs,
            "refs/heads/main",
            &[],
            &[("content.t", b"content\n")],
            "content",
            1_700_000_050,
        );
        nb_refs
            .set_symbolic(&RefName::from_raw("HEAD"), "refs/heads/main", None)
            .unwrap();

        let misnamed = root.join("misnamed");
        let _c_mis = init_seed_repo(&misnamed, &[("content.t", b"content\n")]);
        let mis_paths =
            RepoPaths::from_git_dir(&misnamed.join(".git"), Some(misnamed.clone())).unwrap();
        let mis_odb = Odb::open_repo(&mis_paths).unwrap();
        let bad_oid = mis_odb.write(ObjectKind::Blob, b"corrupt\n").unwrap();
        let bad_hex = bad_oid.to_hex();
        let good_path = misnamed
            .join(".git/objects")
            .join(&hex[..2])
            .join(&hex[2..]);
        let bad_path = misnamed
            .join(".git/objects")
            .join(&bad_hex[..2])
            .join(&bad_hex[2..]);
        let _ = fs::remove_file(&good_path);
        fs::rename(&bad_path, &good_path).unwrap();

        let gopts = GlobalOpts::default();

        // t1060.10: `clone --no-local --bare` detects misnamed object and cleans up dest.
        let misnamed_dst = root.join("misnamed-transport");
        assert!(run(
            &gopts,
            "clone",
            &s(&[
                "-q",
                "--no-local",
                "--bare",
                misnamed.to_str().unwrap(),
                misnamed_dst.to_str().unwrap()
            ])
        )
        .is_err());
        assert!(!misnamed_dst.exists());

        // t1060.11 + t1060.12: `clone --local` detects corruption on checkout and leaves `<dest>/.git` intact.
        let local_dst = root.join("corrupt-checkout");
        assert!(run(
            &gopts,
            "clone",
            &s(&[
                "-q",
                "--local",
                bit_error.to_str().unwrap(),
                local_dst.to_str().unwrap()
            ])
        )
        .is_err());
        assert!(
            local_dst.join(".git").is_dir(),
            "post-clone checkout failure must leave <dest>/.git intact"
        );

        // t1060.15: `fetch` with `transfer.unpackLimit=1` fails on corrupt existing local object
        // without emitting a misleading "collision" message, and rolls back the new pack.
        let mut fetch_opts = repo_opts(&bit_error);
        fetch_opts
            .config_overrides
            .push(("transfer.unpackLimit".to_string(), Some("1".to_string())));
        let err = run(
            &fetch_opts,
            "fetch",
            &s(&["-q", no_bit_error.to_str().unwrap()]),
        )
        .expect_err("fetch into corrupt repo with unpackLimit=1 must fail");
        assert!(
            !err.message.to_ascii_lowercase().contains("collision"),
            "fetch error must not mention collision, got: {}",
            err.message
        );
        assert!(
            list_pack_filenames(&bit_error.join(".git/objects/pack")).is_empty(),
            "failed fetch must roll back newly installed pack"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_pull_divergent_requires_reconcile_mode() {
        let root = temp_dir("pull_divergent");
        let repo_dir = root.join("repo");
        let c1 = init_seed_repo(&repo_dir, &[("M", b"base\n")]);
        let paths =
            RepoPaths::from_git_dir(&repo_dir.join(".git"), Some(repo_dir.clone())).unwrap();
        let odb = Odb::open_repo(&paths).unwrap();
        let refs = RefStore::open(&paths).unwrap();

        // Advance `main` to c2 and `side` to c3 (divergent histories).
        let _c2 = write_commit(
            &paths,
            &odb,
            &refs,
            "refs/heads/main",
            &[c1],
            &[("M", b"main-change\n")],
            "main change",
            1_700_000_100,
        );
        let c3 = write_commit(
            &paths,
            &odb,
            &refs,
            "refs/heads/side",
            &[c1],
            &[("M", b"side-change\n")],
            "side change",
            1_700_000_200,
        );
        let mut idx = Index::new();
        checkout_tree(
            &paths,
            &odb,
            &mut idx,
            None,
            &_c2,
            &CheckoutTreeOptions::forced(),
        )
        .unwrap();
        idx.write(&paths.index_path(), &IndexWriteOptions::default())
            .unwrap();

        // Dirty `M` in worktree and verify unspecified divergent pull exits 128 without touching `M`.
        fs::write(repo_dir.join("M"), b"main-change\nextra\n").unwrap();
        let opts = repo_opts(&repo_dir);
        let remote_url = repo_dir.to_string_lossy().into_owned();
        let err = run(&opts, "pull", &s(&[&remote_url, "side"]))
            .expect_err("divergent pull without reconcile mode must fail");
        assert_eq!(err.code, 128);
        assert!(
            err.message
                .contains("Need to specify how to reconcile divergent branches."),
            "unexpected error message: {}",
            err.message
        );
        assert_eq!(
            fs::read_to_string(repo_dir.join("M")).unwrap(),
            "main-change\nextra\n"
        );

        // Already-up-to-date pull without reconcile mode still succeeds.
        fs::write(repo_dir.join("M"), b"main-change\n").unwrap();
        assert_eq!(run(&opts, "pull", &s(&[&remote_url, "main"])).unwrap(), 0);

        // Fast-forward pull without reconcile mode still succeeds.
        refs.update_no_deref(&RefName::new("refs/heads/ff_base").unwrap(), &c1, None, None)
            .unwrap();
        refs.set_symbolic(&RefName::from_raw("HEAD"), "refs/heads/ff_base", None)
            .unwrap();
        let mut idx2 = Index::new();
        checkout_tree(
            &paths,
            &odb,
            &mut idx2,
            None,
            &c1,
            &CheckoutTreeOptions::forced(),
        )
        .unwrap();
        idx2.write(&paths.index_path(), &IndexWriteOptions::default())
            .unwrap();
        assert_eq!(run(&opts, "pull", &s(&[&remote_url, "side"])).unwrap(), 0);
        assert_eq!(refs.resolve("HEAD").unwrap(), Some(c3));

        let _ = fs::remove_dir_all(&root);
    }
}

// ============================================================================
// Shared strict-transfer fsck policy, object defect walker, packet tracer, and
// builtin upload-pack/receive-pack command parser.
// ============================================================================

/// Message IDs understood by Git 2.39.5's `fsck.<msg-id>` configuration.
const KNOWN_FSCK_MSG_IDS: &[&str] = &[
    "badDate",
    "badDateOverflow",
    "badEmail",
    "badFilemode",
    "badName",
    "badObjectSha1",
    "badParentSha1",
    "badTagName",
    "badTimezone",
    "badTree",
    "badTreeSha1",
    "badType",
    "duplicateEntries",
    "emptyName",
    "extraHeaderEntry",
    "fullPathname",
    "gitattributesBlob",
    "gitattributesLarge",
    "gitattributesLineLength",
    "gitattributesMissing",
    "gitattributesSymlink",
    "gitignoreSymlink",
    "gitmodulesBlob",
    "gitmodulesLarge",
    "gitmodulesMissing",
    "gitmodulesName",
    "gitmodulesParse",
    "gitmodulesPath",
    "gitmodulesSymlink",
    "gitmodulesUpdate",
    "gitmodulesUrl",
    "hasDot",
    "hasDotdot",
    "hasDotgit",
    "mailmapSymlink",
    "missingAuthor",
    "missingCommitter",
    "missingEmail",
    "missingNameBeforeEmail",
    "missingObject",
    "missingSpaceBeforeDate",
    "missingSpaceBeforeEmail",
    "missingTag",
    "missingTagEntry",
    "missingTaggerEntry",
    "missingTree",
    "missingType",
    "missingTypeEntry",
    "multipleAuthors",
    "nulInCommit",
    "nulInHeader",
    "nullSha1",
    "treeNotSorted",
    "unknownType",
    "unterminatedHeader",
    "zeroPaddedDate",
    "zeroPaddedFilemode",
];

fn known_fsck_msg_id(id: &str) -> bool {
    let lower = id.to_ascii_lowercase();
    KNOWN_FSCK_MSG_IDS
        .iter()
        .any(|known| known.eq_ignore_ascii_case(&lower))
}

/// Which fsck configuration family a policy is loaded for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FsckMode {
    /// `git fsck` itself: `fsck.*` only.
    Fsck,
    /// Fetching: `fetch.fsck.*`, falling back to `transfer.fsckObjects`.
    Fetch,
    /// Receiving/pushing: `receive.fsck.*`, falling back to `transfer.fsckObjects`.
    Receive,
}

impl FsckMode {
    fn section(self) -> &'static str {
        match self {
            FsckMode::Fsck => "fsck",
            FsckMode::Fetch => "fetch.fsck",
            FsckMode::Receive => "receive.fsck",
        }
    }

    fn specific_objects_key(self) -> Option<&'static str> {
        match self {
            FsckMode::Fsck => None,
            FsckMode::Fetch => Some("fetch.fsckobjects"),
            FsckMode::Receive => Some("receive.fsckobjects"),
        }
    }

    fn unknown_msg_warning(self, id: &str) -> Option<String> {
        match self {
            FsckMode::Fsck => None,
            FsckMode::Fetch => Some(format!("warning: Skipping unknown msg id '{}'", id)),
            FsckMode::Receive => Some(format!("warning: skipping unknown msg id '{}'", id)),
        }
    }
}

/// Severity assigned to one fsck message ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FsckSeverity {
    Ignore,
    Warn,
    Error,
}

impl FsckSeverity {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "ignore" => Some(FsckSeverity::Ignore),
            "warn" => Some(FsckSeverity::Warn),
            "error" => Some(FsckSeverity::Error),
            _ => None,
        }
    }

    fn label(self) -> &'static str {
        match self {
            FsckSeverity::Ignore => "ignore",
            FsckSeverity::Warn => "warning",
            FsckSeverity::Error => "error",
        }
    }
}

/// One structural/object defect found while walking an object graph.
#[derive(Clone, Debug)]
pub(crate) struct ObjectIssue {
    pub(crate) oid: ObjectId,
    pub(crate) kind: Option<ObjectKind>,
    pub(crate) msg_id: Option<String>,
    pub(crate) detail: String,
    pub(crate) default_severity: FsckSeverity,
}

impl ObjectIssue {
    /// Formats this issue as `warning/error in <kind> <oid>: <detail>`.
    pub(crate) fn line(&self, severity: FsckSeverity) -> String {
        match self.kind {
            Some(kind) => format!(
                "{} in {} {}: {}",
                severity.label(),
                kind.as_str(),
                self.oid,
                self.detail
            ),
            None => format!("{}: {}", severity.label(), self.detail),
        }
    }
}

/// Unified parser for `transfer.fsckObjects`, `fetch/receive.fsckObjects`,
/// `*.fsck.skipList`, and `*.fsck.<msg-id>` severity overrides.
#[derive(Clone, Debug, Default)]
pub(crate) struct TransferFsckPolicy {
    mode: Option<FsckMode>,
    active: bool,
    skip: HashSet<ObjectId>,
    severities: std::collections::HashMap<String, FsckSeverity>,
}

impl TransferFsckPolicy {
    /// Loads the policy for `mode`. `skip_base` is the directory against which relative
    /// skip-list paths are resolved (`cwd` for fsck/fetch, `$GIT_DIR` for receive-pack).
    pub(crate) fn load(
        config: &Config,
        mode: FsckMode,
        skip_base: &Path,
    ) -> Result<Self, CliError> {
        let active = match mode {
            FsckMode::Fsck => true,
            FsckMode::Fetch | FsckMode::Receive => {
                let specific = mode
                    .specific_objects_key()
                    .and_then(|key| config.get_bool(key))
                    .and_then(|r| r.ok());
                let transfer = config
                    .get_bool("transfer.fsckobjects")
                    .and_then(|r| r.ok());
                specific.or(transfer).unwrap_or(false)
            }
        };

        let mut policy = TransferFsckPolicy {
            mode: Some(mode),
            active,
            skip: HashSet::new(),
            severities: std::collections::HashMap::new(),
        };

        let prefix = format!("{}.", mode.section());
        for (_scope, key, value) in config.entries() {
            let Some(raw_id) = key.strip_prefix(&prefix) else {
                continue;
            };
            if raw_id.contains('.') || raw_id == "skiplist" || raw_id == "fsckobjects" {
                continue;
            }
            let id = raw_id.to_ascii_lowercase();
            if !known_fsck_msg_id(&id) {
                if let Some(msg) = mode.unknown_msg_warning(&id) {
                    eprintln!("{}", msg);
                    continue;
                }
                return Err(CliError::fatal(format!("Unhandled message id: {}", id)));
            }
            let Some(raw_value) = value.as_deref() else {
                continue;
            };
            let Some(severity) = FsckSeverity::parse(raw_value) else {
                return Err(CliError::fatal(format!(
                    "Unknown fsck message type: '{}'",
                    raw_value
                )));
            };
            if id == "unterminatedheader" && severity != FsckSeverity::Error {
                return Err(CliError::fatal(format!("Cannot demote {}", id)));
            }
            policy.severities.insert(id, severity);
        }

        if active {
            let skip_key = format!("{}.skiplist", mode.section());
            for raw_path in config.get_all(&skip_key) {
                let path = Path::new(&raw_path);
                let resolved = if path.is_absolute() {
                    path.to_path_buf()
                } else {
                    skip_base.join(path)
                };
                let text = match fs::read_to_string(&resolved) {
                    Ok(text) => text,
                    Err(_) => {
                        return Err(CliError::fatal(format!(
                            "could not open object name list: {}",
                            raw_path
                        )));
                    }
                };
                for raw_line in text.lines() {
                    let line = raw_line.trim();
                    if line.is_empty() || line.starts_with('#') {
                        continue;
                    }
                    let token = line.split_whitespace().next().unwrap_or("");
                    if token.len() != 40 || !token.bytes().all(|b| b.is_ascii_hexdigit()) {
                        return Err(CliError::fatal(format!(
                            "invalid object name: {}",
                            token
                        )));
                    }
                    let oid = ObjectId::from_hex(token)
                        .map_err(|_| CliError::fatal(format!("invalid object name: {}", token)))?;
                    policy.skip.insert(oid);
                }
            }
        }

        Ok(policy)
    }

    pub(crate) fn is_active(&self) -> bool {
        self.active
    }

    pub(crate) fn is_skipped(&self, oid: &ObjectId) -> bool {
        self.skip.contains(oid)
    }

    pub(crate) fn severity_for(&self, msg_id: &str) -> FsckSeverity {
        self.severities
            .get(&msg_id.to_ascii_lowercase())
            .copied()
            .unwrap_or(FsckSeverity::Error)
    }

    /// Effective severity for an issue, honoring skip-list and `<msg-id>` overrides.
    pub(crate) fn effective_severity(&self, issue: &ObjectIssue) -> FsckSeverity {
        if self.skip.contains(&issue.oid) {
            return FsckSeverity::Ignore;
        }
        match &issue.msg_id {
            Some(id) => self
                .severities
                .get(&id.to_ascii_lowercase())
                .copied()
                .unwrap_or(issue.default_severity),
            None => issue.default_severity,
        }
    }

    /// Writes all non-ignored issues. Returns `true` when at least one error was emitted.
    pub(crate) fn emit_issues<E: Write>(
        &self,
        issues: &[ObjectIssue],
        err: &mut E,
    ) -> io::Result<bool> {
        let mut has_error = false;
        for issue in issues {
            let severity = self.effective_severity(issue);
            match severity {
                FsckSeverity::Ignore => {}
                FsckSeverity::Warn => writeln!(err, "{}", issue.line(severity))?,
                FsckSeverity::Error => {
                    has_error = true;
                    writeln!(err, "{}", issue.line(severity))?;
                }
            }
        }
        Ok(has_error)
    }

    /// Walks every object reachable from `roots`, collecting missing, corrupt, and
    /// structurally invalid objects.
    pub(crate) fn check_reachable(
        &self,
        odb: &Odb,
        roots: &[ObjectId],
    ) -> Result<Vec<ObjectIssue>, CliError> {
        if !self.active {
            return Ok(Vec::new());
        }
        collect_object_issues(odb, roots)
    }
}

/// Extracts a known fsck message ID from a diagnostic string.
pub(crate) fn extract_fsck_msg_id(text: &str) -> Option<String> {
    for part in text.split(": ") {
        let token = part.split_whitespace().next().unwrap_or("");
        if known_fsck_msg_id(token) {
            return Some(token.to_ascii_lowercase());
        }
    }
    None
}

fn missing_object_issue(oid: ObjectId, expected: Option<ObjectKind>) -> ObjectIssue {
    let detail = match expected {
        Some(ObjectKind::Tree) => format!("bad tree object {}", oid),
        Some(ObjectKind::Commit) => format!("bad commit object {}", oid),
        _ => format!("unable to read {}", oid),
    };
    ObjectIssue {
        oid,
        kind: expected,
        msg_id: None,
        detail,
        default_severity: FsckSeverity::Error,
    }
}

fn parse_lenient_tree_entries(payload: &[u8]) -> Result<(Vec<(u32, ObjectId)>, bool), String> {
    let mut entries = Vec::new();
    let mut bad_mode = false;
    let mut cursor = 0usize;
    while cursor < payload.len() {
        let rest = &payload[cursor..];
        let space = rest
            .iter()
            .position(|&b| b == b' ')
            .ok_or_else(|| "tree entry missing space after mode".to_string())?;
        let mode_bytes = &rest[..space];
        let mode_str = std::str::from_utf8(mode_bytes)
            .map_err(|_| "non-ASCII tree mode".to_string())?;
        let mode = u32::from_str_radix(mode_str, 8)
            .map_err(|_| format!("invalid octal mode: {}", mode_str))?;
        if FileMode::from_tree_octal(mode).is_none() {
            bad_mode = true;
        }
        let after_space = &rest[space + 1..];
        let nul = after_space
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| "tree entry missing NUL after name".to_string())?;
        let oid_start = space + 1 + nul + 1;
        if rest.len() < oid_start + 20 {
            return Err("truncated object id in tree entry".to_string());
        }
        let oid = ObjectId::from_bytes(rest[oid_start..oid_start + 20].try_into().unwrap());
        entries.push((mode, oid));
        cursor += oid_start + 20;
    }
    Ok((entries, bad_mode))
}

/// Walks `roots` and reports missing/corrupt/structurally invalid objects.
pub(crate) fn collect_object_issues(
    odb: &Odb,
    roots: &[ObjectId],
) -> Result<Vec<ObjectIssue>, CliError> {
    let mut issues = Vec::new();
    let mut seen: HashSet<ObjectId> = HashSet::new();
    let mut stack: Vec<(ObjectId, Option<ObjectKind>)> =
        roots.iter().map(|&oid| (oid, None)).collect();

    while let Some((oid, expected)) = stack.pop() {
        if !seen.insert(oid) {
            continue;
        }
        let Some(obj) = odb.read(&oid)? else {
            issues.push(missing_object_issue(oid, expected));
            continue;
        };
        let kind = obj.kind();
        let data = obj.data().to_vec();
        if rgit_object::hash_object(kind, &data) != oid {
            let detail = if kind == ObjectKind::Tree {
                format!("bad tree object {}", oid)
            } else {
                format!("unable to read {}", oid)
            };
            issues.push(ObjectIssue {
                oid,
                kind: Some(kind),
                msg_id: None,
                detail,
                default_severity: FsckSeverity::Error,
            });
        }

        match kind {
            ObjectKind::Blob => {}
            ObjectKind::Commit => {
                match Commit::parse(&data) {
                    Ok(commit) => {
                        stack.push((*commit.tree(), Some(ObjectKind::Tree)));
                        for &parent in commit.parents() {
                            stack.push((parent, Some(ObjectKind::Commit)));
                        }
                    }
                    Err(_) => {
                        issues.push(ObjectIssue {
                            oid,
                            kind: Some(kind),
                            msg_id: None,
                            detail: format!("bad commit object {}", oid),
                            default_severity: FsckSeverity::Error,
                        });
                        let lc = crate::cmd::pretty::LenientCommit::parse(&data);
                        if let Some(tree) = lc.tree {
                            stack.push((tree, Some(ObjectKind::Tree)));
                        }
                        for parent in lc.parents {
                            stack.push((parent, Some(ObjectKind::Commit)));
                        }
                    }
                }
                for ident_err in crate::cmd::pretty::validate_commit_ident_headers_fsck(&oid, &data)
                {
                    let detail = ident_err
                        .split_once(": ")
                        .map(|(_, rest)| rest.to_string())
                        .unwrap_or(ident_err.clone());
                    let msg_id = extract_fsck_msg_id(&ident_err);
                    let default_severity = if msg_id.as_deref() == Some("missingtaggerentry") {
                        FsckSeverity::Warn
                    } else {
                        FsckSeverity::Error
                    };
                    issues.push(ObjectIssue {
                        oid,
                        kind: Some(kind),
                        msg_id,
                        detail,
                        default_severity,
                    });
                }
            }
            ObjectKind::Tree => match parse_lenient_tree_entries(&data) {
                Ok((entries, bad_mode)) => {
                    if bad_mode {
                        issues.push(ObjectIssue {
                            oid,
                            kind: Some(kind),
                            msg_id: Some("badfilemode".to_string()),
                            detail: "badFilemode: contains bad file modes".to_string(),
                            default_severity: FsckSeverity::Warn,
                        });
                    }
                    for (mode, entry_oid) in entries {
                        match FileMode::from_tree_octal(mode) {
                            Some(FileMode::Tree) => {
                                stack.push((entry_oid, Some(ObjectKind::Tree)));
                            }
                            Some(FileMode::Gitlink) => {}
                            _ => stack.push((entry_oid, Some(ObjectKind::Blob))),
                        }
                    }
                }
                Err(_) => issues.push(ObjectIssue {
                    oid,
                    kind: Some(kind),
                    msg_id: None,
                    detail: format!("bad tree object {}", oid),
                    default_severity: FsckSeverity::Error,
                }),
            },
            ObjectKind::Tag => match Tag::parse(&data) {
                Ok(tag) => {
                    stack.push((*tag.object(), Some(tag.target_kind())));
                    if tag.tagger().is_none() {
                        issues.push(ObjectIssue {
                            oid,
                            kind: Some(kind),
                            msg_id: Some("missingtaggerentry".to_string()),
                            detail:
                                "missingTaggerEntry: invalid format - expected 'tagger' line"
                                    .to_string(),
                            default_severity: FsckSeverity::Warn,
                        });
                    }
                }
                Err(_) => issues.push(ObjectIssue {
                    oid,
                    kind: Some(kind),
                    msg_id: None,
                    detail: format!("bad tag object {}", oid),
                    default_severity: FsckSeverity::Error,
                }),
            },
        }
    }

    Ok(issues)
}

#[derive(Clone, Debug)]
enum TraceTarget {
    Stderr,
    File(PathBuf),
    Fd(i32),
}

impl TraceTarget {
    fn from_env(key: &str) -> Option<Self> {
        let value = env::var_os(key)?;
        TraceTarget::from_value(&value.to_string_lossy())
    }

    /// Decodes a `GIT_TRACE*` target value: disabled (`0`/false/off/no/empty),
    /// stderr (`1`/`2`/true/yes/on), a file path, or an integer file descriptor.
    fn from_value(value: &str) -> Option<Self> {
        let trimmed = value.trim();
        match trimmed.to_ascii_lowercase().as_str() {
            "" | "0" | "false" | "off" | "no" => None,
            "1" | "2" | "true" | "yes" | "on" => Some(TraceTarget::Stderr),
            other => {
                if let Ok(fd) = other.parse::<i32>() {
                    if fd >= 0 {
                        return Some(TraceTarget::Fd(fd));
                    }
                }
                Some(TraceTarget::File(PathBuf::from(trimmed)))
            }
        }
    }

    fn write(&mut self, text: &str) {
        match self {
            TraceTarget::Stderr => eprint!("{}", text),
            TraceTarget::File(path) => {
                if let Ok(mut file) = fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    let _ = file.write_all(text.as_bytes());
                }
            }
            TraceTarget::Fd(fd) => {
                let fd_path = if cfg!(target_os = "linux") {
                    format!("/proc/self/fd/{}", fd)
                } else {
                    format!("/dev/fd/{}", fd)
                };
                if let Ok(mut file) = fs::OpenOptions::new().write(true).open(fd_path) {
                    let _ = file.write_all(text.as_bytes());
                }
            }
        }
    }
}

/// Lightweight `GIT_TRACE_PACKET` / `GIT_TRACE` logger with zero overhead when unset.
#[derive(Clone, Debug, Default)]
pub(crate) struct PacketTracer {
    packet: Option<TraceTarget>,
    trace: Option<TraceTarget>,
}

impl PacketTracer {
    pub(crate) fn from_env() -> Self {
        PacketTracer {
            packet: TraceTarget::from_env("GIT_TRACE_PACKET"),
            trace: TraceTarget::from_env("GIT_TRACE"),
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.packet.is_some() || self.trace.is_some()
    }

    /// Traces one decoded pkt-line payload (`direction` is e.g. `upload-pack<`).
    pub(crate) fn packet(&mut self, direction: &str, payload: &[u8]) {
        let Some(target) = self.packet.as_mut() else {
            return;
        };
        let text = String::from_utf8_lossy(payload);
        let text = text.strip_suffix('\n').unwrap_or(&text);
        target.write(&format!("packet:          {} {}\n", direction, text));
    }

    /// Traces one flush/delim/response-end marker.
    pub(crate) fn packet_marker(&mut self, direction: &str, marker: &str) {
        let Some(target) = self.packet.as_mut() else {
            return;
        };
        target.write(&format!("packet:          {} {}\n", direction, marker));
    }

    /// Emits a generic `GIT_TRACE` line (e.g. `run_command` or builtin dispatch).
    pub(crate) fn trace(&mut self, line: &str) {
        let Some(target) = self.trace.as_mut() else {
            return;
        };
        target.write(&format!("trace: {}\n", line));
    }
}

/// Parsed builtin `git upload-pack` / `git receive-pack` invocation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct BuiltinPackCommand {
    pub(crate) env: Vec<(String, Option<String>)>,
    pub(crate) config: Vec<String>,
    pub(crate) service: String,
    pub(crate) args: Vec<String>,
}

impl BuiltinPackCommand {
    /// Parses `--upload-pack` / `--receive-pack` strings such as
    /// `git -c k=v upload-pack`, `ENV=VAL git-upload-pack`, or
    /// `unset VAR; git-receive-pack`. External commands are rejected cleanly.
    pub(crate) fn parse(command: &str) -> Result<Self, CliError> {
        let tokens = split_cmdline(command)
            .map_err(|e| CliError::fatal(format!("bad transport command '{}': {}", command, e)))?;
        let mut parsed = BuiltinPackCommand::default();
        let mut idx = 0usize;
        while idx < tokens.len() {
            let token = tokens[idx].as_str();
            if token == "unset" {
                idx += 1;
                let Some(name) = tokens.get(idx) else {
                    return Err(CliError::fatal("bad 'unset' in transport command"));
                };
                let name = name.trim_end_matches(';').trim();
                if !name.is_empty() {
                    parsed.env.push((name.to_string(), None));
                }
                idx += 1;
                continue;
            }
            if let Some((name, value)) = token.split_once('=') {
                if !name.is_empty()
                    && name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                {
                    parsed.env.push((name.to_string(), Some(value.to_string())));
                    idx += 1;
                    continue;
                }
            }
            break;
        }

        let Some(command_token) = tokens.get(idx) else {
            return Err(CliError::fatal("empty transport command"));
        };
        let basename = command_token.rsplit('/').next().unwrap_or(command_token);
        idx += 1;
        let service = if basename == "git" {
            while let Some(arg) = tokens.get(idx) {
                if arg == "-c" {
                    let Some(value) = tokens.get(idx + 1) else {
                        return Err(CliError::fatal("'-c' requires a value in transport command"));
                    };
                    parsed.config.push(value.clone());
                    idx += 2;
                } else if let Some(value) = arg.strip_prefix("-c") {
                    if !value.is_empty() {
                        parsed.config.push(value.to_string());
                        idx += 1;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            let Some(sub) = tokens.get(idx) else {
                return Err(CliError::fatal("missing subcommand in transport command"));
            };
            idx += 1;
            sub.clone()
        } else if let Some(stripped) = basename.strip_prefix("git-") {
            stripped.to_string()
        } else {
            return Err(CliError::fatal(format!(
                "transport: cannot execute '{}'",
                command_token
            )));
        };

        if !matches!(
            service.as_str(),
            "upload-pack" | "receive-pack" | "upload-archive"
        ) {
            return Err(CliError::fatal(format!(
                "transport: cannot execute '{}'",
                service
            )));
        }

        parsed.service = service;
        parsed.args = tokens[idx..].to_vec();
        Ok(parsed)
    }
}

#[cfg(test)]
mod transfer_foundation_tests {
    use super::*;
    use rgit_refs_config::ConfigScope;
    use std::sync::atomic::{AtomicU64, Ordering};

    static FOUNDATION_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_root(prefix: &str) -> PathBuf {
        let seq = FOUNDATION_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "rgit_cli_transport_foundation_{}_{}_{}",
            prefix,
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn oid(byte: u8) -> ObjectId {
        ObjectId::from_bytes([byte; 20])
    }

    fn config_with(entries: &[(&str, &str)]) -> Config {
        let mut config = Config::new();
        for (key, value) in entries {
            config.set(ConfigScope::Command, key, value).unwrap();
        }
        config
    }

    #[test]
    fn skip_list_accepts_comments_whitespace_and_arbitrary_order() {
        let root = temp_root("skiplist_ok");
        let first = oid(0x11);
        let second = oid(0x22);
        let third = oid(0x33);
        let list_a = root.join("SKIP.unsorted");
        let list_b = root.join("SKIP.extra");
        fs::write(
            &list_a,
            format!(
                "# a comment\n\n   \n  # indented comment\n{} # trailing comment\n\t{}\n",
                second, first
            ),
        )
        .unwrap();
        fs::write(&list_b, format!("{}\n", third)).unwrap();
        let config = config_with(&[
            ("fsck.skipList", list_a.to_str().unwrap()),
            ("fsck.skipList", list_b.to_str().unwrap()),
            ("fsck.missingEmail", "warn"),
        ]);

        let policy = TransferFsckPolicy::load(&config, FsckMode::Fsck, &root).unwrap();
        assert!(policy.is_active());
        assert!(policy.is_skipped(&first));
        assert!(policy.is_skipped(&second));
        assert!(policy.is_skipped(&third));
        assert!(!policy.is_skipped(&oid(0x44)));
        assert_eq!(policy.severity_for("missingEmail"), FsckSeverity::Warn);
        assert_eq!(policy.severity_for("MISSINGEMAIL"), FsckSeverity::Warn);
        assert_eq!(policy.severity_for("unknownId"), FsckSeverity::Error);

        let skipped_issue = ObjectIssue {
            oid: second,
            kind: Some(ObjectKind::Commit),
            msg_id: Some("missingemail".to_string()),
            detail: "missingEmail: invalid author/committer line".to_string(),
            default_severity: FsckSeverity::Error,
        };
        assert_eq!(
            policy.effective_severity(&skipped_issue),
            FsckSeverity::Ignore
        );
        let mut sink = Vec::new();
        assert!(!policy.emit_issues(&[skipped_issue], &mut sink).unwrap());
        assert!(sink.is_empty());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn skip_list_errors_match_upstream_messages() {
        let root = temp_root("skiplist_errors");

        let missing = config_with(&[("fsck.skipList", "does-not-exist")]);
        let err = TransferFsckPolicy::load(&missing, FsckMode::Fsck, &root).unwrap_err();
        assert_eq!(err.code, 128);
        assert_eq!(err.message, "could not open object name list: does-not-exist");

        let invalid_path = root.join("SKIP.invalid");
        fs::write(&invalid_path, "[core]\n").unwrap();
        let invalid = config_with(&[("fsck.skipList", invalid_path.to_str().unwrap())]);
        let err = TransferFsckPolicy::load(&invalid, FsckMode::Fsck, &root).unwrap_err();
        assert_eq!(err.code, 128);
        assert_eq!(err.message, "invalid object name: [core]");

        let abbreviated_path = root.join("SKIP.abbreviated");
        let full = oid(0xAB).to_hex();
        fs::write(&abbreviated_path, &full[..20]).unwrap();
        let abbreviated = config_with(&[(
            "fsck.skipList",
            abbreviated_path.to_str().unwrap(),
        )]);
        let err = TransferFsckPolicy::load(&abbreviated, FsckMode::Fsck, &root).unwrap_err();
        assert_eq!(err.code, 128);
        assert_eq!(
            err.message,
            format!("invalid object name: {}", &full[..20])
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn fsck_modes_resolve_active_keys_and_unknown_ids() {
        let root = temp_root("fsck_mode");
        assert!(TransferFsckPolicy::load(&Config::new(), FsckMode::Fsck, &root)
            .unwrap()
            .is_active());

        let transfer_only = config_with(&[("transfer.fsckObjects", "true")]);
        assert!(TransferFsckPolicy::load(&transfer_only, FsckMode::Fetch, &root)
            .unwrap()
            .is_active());
        assert!(TransferFsckPolicy::load(&transfer_only, FsckMode::Receive, &root)
            .unwrap()
            .is_active());

        let specific_off = config_with(&[
            ("transfer.fsckObjects", "true"),
            ("fetch.fsckObjects", "false"),
        ]);
        assert!(!TransferFsckPolicy::load(&specific_off, FsckMode::Fetch, &root)
            .unwrap()
            .is_active());
        assert!(TransferFsckPolicy::load(&specific_off, FsckMode::Receive, &root)
            .unwrap()
            .is_active());

        let receive_off = config_with(&[
            ("transfer.fsckObjects", "true"),
            ("receive.fsckObjects", "false"),
        ]);
        assert!(!TransferFsckPolicy::load(&receive_off, FsckMode::Receive, &root)
            .unwrap()
            .is_active());

        // The known-id set matches Git 2.39.5 exactly.
        let bad_tree = config_with(&[("fsck.badTree", "ignore")]);
        assert_eq!(
            TransferFsckPolicy::load(&bad_tree, FsckMode::Fsck, &root)
                .unwrap()
                .severity_for("badTree"),
            FsckSeverity::Ignore
        );
        let extra_header = config_with(&[("fsck.extraHeaderEntry", "warn")]);
        assert_eq!(
            TransferFsckPolicy::load(&extra_header, FsckMode::Fsck, &root)
                .unwrap()
                .severity_for("extraHeaderEntry"),
            FsckSeverity::Warn
        );

        // `git fsck` rejects ids that only exist in newer Git releases (e.g. 2.43).
        for retired in ["gitignoreBlob", "largePathname", "symlinkTargetBlob"] {
            let unknown = config_with(&[(format!("fsck.{}", retired).as_str(), "ignore")]);
            let err = TransferFsckPolicy::load(&unknown, FsckMode::Fsck, &root).unwrap_err();
            assert_eq!(err.code, 128);
            assert_eq!(
                err.message,
                format!("Unhandled message id: {}", retired.to_ascii_lowercase())
            );
        }

        // Invalid severity spellings are fatal (case-sensitive, matching Git).
        for bogus in ["bogus", "WARN", "Ignore", ""] {
            let invalid = config_with(&[("fsck.missingEmail", bogus)]);
            let err = TransferFsckPolicy::load(&invalid, FsckMode::Fsck, &root).unwrap_err();
            assert_eq!(err.code, 128);
            assert_eq!(
                err.message,
                format!("Unknown fsck message type: '{}'", bogus)
            );
        }

        // `git fsck` rejects unknown ids outright.
        let unknown = config_with(&[("fsck.whatEver", "ignore")]);
        let err = TransferFsckPolicy::load(&unknown, FsckMode::Fsck, &root).unwrap_err();
        assert_eq!(err.code, 128);
        assert_eq!(err.message, "Unhandled message id: whatever");

        // Fetch/receive warn and skip unknown ids, using upstream's exact spelling.
        assert_eq!(
            FsckMode::Fetch.unknown_msg_warning("whatever").as_deref(),
            Some("warning: Skipping unknown msg id 'whatever'")
        );
        assert_eq!(
            FsckMode::Receive.unknown_msg_warning("whatever").as_deref(),
            Some("warning: skipping unknown msg id 'whatever'")
        );
        assert_eq!(FsckMode::Fsck.unknown_msg_warning("whatever"), None);

        let fetch_unknown = config_with(&[("fetch.fsck.whatEver", "error")]);
        let policy = TransferFsckPolicy::load(&fetch_unknown, FsckMode::Fetch, &root).unwrap();
        assert_eq!(policy.severity_for("whatever"), FsckSeverity::Error);

        // Known ids keep their configured severity regardless of spelling.
        let known = config_with(&[("fetch.fsck.missingEmail", "warn")]);
        let policy = TransferFsckPolicy::load(&known, FsckMode::Fetch, &root).unwrap();
        assert_eq!(policy.severity_for("missingEmail"), FsckSeverity::Warn);
        assert_eq!(policy.severity_for("MISSINGEMAIL"), FsckSeverity::Warn);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn unterminated_header_cannot_be_demoted() {
        let root = temp_root("unterminated");
        for severity in ["warn", "ignore"] {
            let config = config_with(&[("fsck.unterminatedHeader", severity)]);
            let err = TransferFsckPolicy::load(&config, FsckMode::Fsck, &root).unwrap_err();
            assert_eq!(err.code, 128);
            assert_eq!(err.message, "Cannot demote unterminatedheader");
        }
        let config = config_with(&[("receive.fsck.unterminatedheader", "warn")]);
        let err = TransferFsckPolicy::load(&config, FsckMode::Receive, &root).unwrap_err();
        assert_eq!(err.message, "Cannot demote unterminatedheader");

        let promoted = config_with(&[("fsck.unterminatedHeader", "error")]);
        let policy = TransferFsckPolicy::load(&promoted, FsckMode::Fsck, &root).unwrap();
        assert_eq!(
            policy.severity_for("unterminatedHeader"),
            FsckSeverity::Error
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn bad_filemode_is_a_warning_by_default() {
        let root = temp_root("badfilemode");
        let objects = root.join("objects");
        fs::create_dir_all(&objects).unwrap();
        let odb = Odb::open(&objects).unwrap();
        let blob = odb.write(ObjectKind::Blob, b"blob\n").unwrap();
        let mut payload = b"123456 bad-mode\0".to_vec();
        payload.extend_from_slice(blob.as_bytes());
        let tree = odb.write(ObjectKind::Tree, &payload).unwrap();

        let issues = collect_object_issues(&odb, &[tree]).unwrap();
        let bad_mode = issues
            .iter()
            .find(|issue| issue.msg_id.as_deref() == Some("badfilemode"))
            .expect("badFilemode issue");
        assert_eq!(bad_mode.oid, tree);
        assert_eq!(bad_mode.kind, Some(ObjectKind::Tree));
        assert_eq!(bad_mode.default_severity, FsckSeverity::Warn);

        let policy = TransferFsckPolicy::load(
            &config_with(&[("transfer.fsckObjects", "true")]),
            FsckMode::Fetch,
            &root,
        )
        .unwrap();
        assert_eq!(policy.effective_severity(bad_mode), FsckSeverity::Warn);
        let mut sink = Vec::new();
        assert!(!policy.emit_issues(&[bad_mode.clone()], &mut sink).unwrap());
        let line = String::from_utf8(sink).unwrap();
        assert!(line.contains(&format!("warning in tree {}", tree)));
        assert!(line.contains("badFilemode: contains bad file modes"));

        let strict = TransferFsckPolicy::load(
            &config_with(&[
                ("transfer.fsckObjects", "true"),
                ("fetch.fsck.badFilemode", "error"),
            ]),
            FsckMode::Fetch,
            &root,
        )
        .unwrap();
        let mut sink = Vec::new();
        assert!(strict.emit_issues(&[bad_mode.clone()], &mut sink).unwrap());
        assert!(String::from_utf8(sink)
            .unwrap()
            .starts_with(&format!("error in tree {}:", tree)));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn missing_objects_are_reported_as_unreadable() {
        let root = temp_root("missing_objects");
        let objects = root.join("objects");
        fs::create_dir_all(&objects).unwrap();
        let odb = Odb::open(&objects).unwrap();
        let missing = oid(0x77);
        let issues = collect_object_issues(&odb, &[missing]).unwrap();
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].oid, missing);
        assert_eq!(issues[0].detail, format!("unable to read {}", missing));
        assert_eq!(issues[0].default_severity, FsckSeverity::Error);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn builtin_pack_command_parses_git_config_env_and_unset_prefixes() {
        let parsed = BuiltinPackCommand::parse(
            "git -c uploadpack.hiderefs=refs/heads/private -cfoo.bar=baz upload-pack --strict --stateless-rpc /repo",
        )
        .unwrap();
        assert_eq!(parsed.service, "upload-pack");
        assert_eq!(
            parsed.config,
            vec![
                "uploadpack.hiderefs=refs/heads/private".to_string(),
                "foo.bar=baz".to_string()
            ]
        );
        assert_eq!(
            parsed.args,
            vec!["--strict", "--stateless-rpc", "/repo"]
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>()
        );
        assert!(parsed.env.is_empty());

        let parsed =
            BuiltinPackCommand::parse("unset GIT_DIR; FOO=bar git-upload-pack --strict /x")
                .unwrap();
        assert_eq!(parsed.service, "upload-pack");
        assert_eq!(
            parsed.env,
            vec![
                ("GIT_DIR".to_string(), None),
                ("FOO".to_string(), Some("bar".to_string()))
            ]
        );
        assert_eq!(parsed.args, vec!["--strict", "/x"]);

        let parsed = BuiltinPackCommand::parse("/usr/bin/git-receive-pack --stateless-rpc").unwrap();
        assert_eq!(parsed.service, "receive-pack");
        assert_eq!(parsed.args, vec!["--stateless-rpc"]);

        let parsed = BuiltinPackCommand::parse("git receive-pack --advertise-refs").unwrap();
        assert_eq!(parsed.service, "receive-pack");

        let err = BuiltinPackCommand::parse("/usr/bin/rsync --server").unwrap_err();
        assert_eq!(err.code, 128);
        assert_eq!(err.message, "transport: cannot execute '/usr/bin/rsync'");
        let err = BuiltinPackCommand::parse("git archive --format=tar").unwrap_err();
        assert_eq!(err.message, "transport: cannot execute 'archive'");
        let err = BuiltinPackCommand::parse("git upload-pack 'unclosed").unwrap_err();
        assert!(err.message.starts_with("bad transport command"));
        assert_eq!(
            upload_pack_is_strict(Some("git -c foo=bar upload-pack --strict")),
            true
        );
        assert_eq!(
            upload_pack_is_strict(Some("TRACE=1 git-upload-pack --stateless-rpc")),
            false
        );
    }

    #[test]
    fn packet_tracer_targets_and_formatting() {
        assert!(matches!(TraceTarget::from_value(""), None));
        assert!(matches!(TraceTarget::from_value("0"), None));
        assert!(matches!(TraceTarget::from_value("false"), None));
        assert!(matches!(
            TraceTarget::from_value("1"),
            Some(TraceTarget::Stderr)
        ));
        assert!(matches!(
            TraceTarget::from_value("true"),
            Some(TraceTarget::Stderr)
        ));
        assert!(matches!(
            TraceTarget::from_value("7"),
            Some(TraceTarget::Fd(7))
        ));
        assert!(matches!(
            TraceTarget::from_value("/tmp/trace.log"),
            Some(TraceTarget::File(_))
        ));

        let mut disabled = PacketTracer::default();
        assert!(!disabled.is_enabled());
        disabled.packet("upload-pack<", b"want ignored\n");
        disabled.packet_marker("upload-pack<", "0000");
        disabled.trace("ignored");

        let root = temp_root("trace");
        let path = root.join("trace.log");
        let mut tracer = PacketTracer {
            packet: Some(TraceTarget::File(path.clone())),
            trace: Some(TraceTarget::File(path.clone())),
        };
        assert!(tracer.is_enabled());
        tracer.packet("upload-pack<", b"want abc\n");
        tracer.packet_marker("upload-pack<", "0000");
        tracer.trace("builtin: upload-pack");
        let text = fs::read_to_string(&path).unwrap();
        assert_eq!(
            text,
            "packet:          upload-pack< want abc\n\
             packet:          upload-pack< 0000\n\
             trace: builtin: upload-pack\n"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
