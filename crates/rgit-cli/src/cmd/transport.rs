//! Remote transport foundation plus `run_dashed` dispatch for
//! `git-{upload-pack,receive-pack,upload-archive,shell}` symlinks.
//!
//! This module owns only the transfer primitives shared by every client/server
//! command: [`LegacyRemoteSpec`], [`TransferFsckPolicy`], [`PacketTracer`],
//! [`BuiltinPackCommand`] and [`with_builtin_pack_command`], [`open_local_transfer_repo`],
//! [`collect_object_graph`], [`resolve_remote_spec`], and [`list_all_remotes`], together
//! with the shared repository-discovery / `safe.directory` / protocol / template helpers that
//! individual commands import (`check_local_clone_safe_directory` and
//! `check_local_fetch_safe_directory` own the clone/fetch ownership checks). `clone`
//! orchestration lives in
//! [`crate::cmd::clone`], `fetch` / `fetch-pack` in [`crate::cmd::fetch`], remote
//! management and `ls-remote` in [`crate::cmd::remote`], push in
//! [`crate::cmd::push`], `pull` composition in [`crate::cmd::pull`], bundle v2
//! creation/consumption in [`crate::cmd::bundle`], and the server-side wire
//! commands plus archive helpers in [`crate::cmd::wire_server`]. The [`run`] dispatcher below only delegates
//! command names to those owners.

use crate::cli_util::CliError;
use crate::dispatch::split_cmdline;
use crate::global::GlobalOpts;
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tag};
use rgit_odb_pack::Odb;
use rgit_refs_config::repo::{is_git_directory, parse_gitfile, resolve_common_dir};
use rgit_refs_config::{Config, Head, RefStore, RepoOverrides, RepoPaths};
use rgit_transport::{parse_url, ProtocolVersion, Remote, Url};
use std::collections::{BTreeSet, HashSet, VecDeque};
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Write};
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

/// Dispatches transport, clone, remote, wire-server, archive, fetch and `pull` subcommands.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "upload-pack" => crate::cmd::wire_server::cmd_upload_pack(opts, args),
        "receive-pack" => crate::cmd::wire_server::cmd_receive_pack(opts, args),
        "upload-archive" => crate::cmd::wire_server::cmd_upload_archive(opts, args),
        "archive" => crate::cmd::wire_server::cmd_archive(opts, args),
        "shell" => crate::cmd::wire_server::cmd_shell(opts, args),
        "remote" => crate::cmd::remote::cmd_remote(opts, args),
        "ls-remote" => crate::cmd::remote::cmd_ls_remote(opts, args),
        "clone" => crate::cmd::clone::cmd_clone(opts, args),
        "fetch" => crate::cmd::fetch::cmd_fetch(opts, args),
        "fetch-pack" => crate::cmd::fetch::cmd_fetch_pack(opts, args),
        "push" => crate::cmd::push::cmd_push(opts, args),
        "send-pack" => crate::cmd::push::cmd_send_pack(opts, args),
        "pull" => crate::cmd::pull::cmd_pull(opts, args),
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
                    format!("refs/heads/main:refs/heads/{}", name),
                    "HEAD:refs/heads/master".to_string(),
                ),
                None => (
                    first.to_string(),
                    format!("refs/heads/main:refs/heads/{}", name),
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
pub(crate) fn resolve_local_repo_with_worktree(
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

pub(crate) fn check_local_clone_safe_directory(
    opts: &GlobalOpts,
    abs_git_dir: &Path,
    abs_work_tree: Option<&Path>,
) -> Result<(), CliError> {
    let mut safe_cfg = Config::load_without_repo()?;
    crate::repo::apply_env_config_parameters(&mut safe_cfg)?;
    for (k, v) in &opts.config_overrides {
        safe_cfg.add_command_override(k, v.as_deref());
    }
    check_local_safe_directory_with_config(&safe_cfg, abs_git_dir, abs_work_tree)
}

/// Enforces `safe.directory` for an in-process local/file fetch source.
///
/// The caller has already projected the `--upload-pack` environment through
/// [`with_builtin_pack_command`], so `GIT_TEST_ASSUME_DIFFERENT_OWNER` and
/// `GIT_CONFIG_COUNT` overrides reach this check exactly as they would reach an
/// external upload-pack (t0411 #4). Only trusted system/global/env config is used;
/// the source repository's own config is never consulted for this decision.
pub(crate) fn check_local_fetch_safe_directory(
    abs_git_dir: &Path,
    abs_work_tree: Option<&Path>,
) -> Result<(), CliError> {
    let mut safe_cfg = Config::load_without_repo()?;
    crate::repo::apply_env_config_parameters(&mut safe_cfg)?;
    check_local_safe_directory_with_config(&safe_cfg, abs_git_dir, abs_work_tree)
}

/// Shared body of the local clone/fetch ownership checks: try the Git directory,
/// then its `.git` parent, then the work tree, mirroring Git's `enter_repo`.
fn check_local_safe_directory_with_config(
    safe_cfg: &Config,
    abs_git_dir: &Path,
    abs_work_tree: Option<&Path>,
) -> Result<(), CliError> {
    let git_dir_err = match crate::repo::check_safe_directory(safe_cfg, abs_git_dir) {
        Ok(()) => return Ok(()),
        Err(err) => err,
    };

    if abs_git_dir.file_name().and_then(|n| n.to_str()) == Some(".git") {
        if let Some(parent) = abs_git_dir.parent() {
            if crate::repo::check_safe_directory(safe_cfg, parent).is_ok() {
                return Ok(());
            }
        }
    }

    if let Some(wt) = abs_work_tree {
        if crate::repo::check_safe_directory(safe_cfg, wt).is_ok() {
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

pub(crate) fn current_branch_short(refs: &RefStore) -> Option<String> {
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

pub(crate) fn default_push_remote_name(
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
// 4. Shared template and repository-path helpers
// ============================================================================

pub(crate) fn copy_template_dir(src: &Path, dst: &Path) -> Result<(), CliError> {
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

pub(crate) fn is_valid_git_repo_path(p: &Path) -> bool {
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

/// A local/file transfer repository opened once for both fetch source validation and
/// receive-side strictness preflight.
pub(crate) struct LocalTransferRepo {
    pub(crate) paths: RepoPaths,
    pub(crate) odb: Odb,
    pub(crate) refs: RefStore,
    pub(crate) config: Config,
}

/// Resolves a local-path or `file://` URL to one repository handle (paths, ODB, refs and
/// config). Returns `None` for HTTP/SSH URLs, whose remote server owns the checks.
pub(crate) fn open_local_transfer_repo(
    url: &str,
    config_overrides: &[(String, Option<String>)],
) -> Result<Option<LocalTransferRepo>, CliError> {
    let path = match parse_url(url)? {
        Url::Local { path } | Url::File { path } => path,
        _ => return Ok(None),
    };
    let git_dir = absolutize_path(&resolve_local_repo_path(Path::new(&path), false)?)?;
    let overrides = RepoOverrides {
        git_dir: Some(git_dir.clone()),
        ..RepoOverrides::default()
    };
    let paths = RepoPaths::discover(&git_dir, &overrides)?;
    let mut config = Config::load(paths.common_dir())?;
    for (key, value) in config_overrides {
        config.add_command_override(key, value.as_deref());
    }
    let odb = Odb::open_repo(&paths)?;
    let refs = RefStore::open(&paths)?;
    Ok(Some(LocalTransferRepo {
        paths,
        odb,
        refs,
        config,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::fetch::{list_pack_filenames, preserve_fetched_symbolic_refs};
    use rgit_index_worktree::{checkout_tree, CheckoutTreeOptions, Index, IndexWriteOptions};
    use rgit_object::{FileMode, Signature, Timestamp, Tree, TreeEntry};
    use rgit_refs_config::{RefName, RefValue};
    use rgit_transport::parse_refspec;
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
        // A no-template clone materializes the built-in repository template so hooks,
        // excludes, and ancillary metadata work out of the box (t5521 #21).
        assert!(wt.join(".git/branches").is_dir());
        assert!(wt.join(".git/hooks").is_dir());
        assert!(wt.join(".git/info").is_dir());
        assert!(wt.join(".git/description").is_file());
        assert!(wt.join(".git/info/exclude").is_file());

        // Explicit `--template` keeps its historical behavior: only template contents are
        // copied, with no built-in defaults layered on top.
        let tpl = root.join("template-src");
        fs::create_dir_all(tpl.join("hooks")).unwrap();
        fs::write(tpl.join("hooks/custom-hook"), "# custom\n").unwrap();
        let tpl_wt = root.join("tpl_wt");
        assert_eq!(
            run(
                &opts,
                "clone",
                &s(&[
                    "-q",
                    "--template",
                    tpl.to_str().unwrap(),
                    &src_url,
                    tpl_wt.to_str().unwrap()
                ])
            )
            .unwrap(),
            0
        );
        assert!(tpl_wt.join(".git/hooks/custom-hook").is_file());
        assert!(!tpl_wt.join(".git/branches").exists());
        assert!(!tpl_wt.join(".git/info/exclude").exists());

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
    fn test_preserve_fetched_symbolic_refs_maps_source_symrefs() {
        let root = temp_dir("fetch_symrefs");
        let src_gd = root.join("src.git");
        init_bare_repo(&src_gd);
        let src_paths = RepoPaths::from_git_dir(&src_gd, None).unwrap();
        let src_refs = RefStore::open(&src_paths).unwrap();
        let dst_gd = root.join("dst.git");
        init_bare_repo(&dst_gd);
        let dst_paths = RepoPaths::from_git_dir(&dst_gd, None).unwrap();
        let dst_refs = RefStore::open(&dst_paths).unwrap();

        let oid = ObjectId::from_hex(&"1".repeat(40)).unwrap();
        let origin_main = RefName::new("refs/remotes/origin/main").unwrap();
        let origin_head = RefName::new("refs/remotes/origin/HEAD").unwrap();
        src_refs
            .update_no_deref(&origin_main, &oid, None, None)
            .unwrap();
        src_refs
            .set_symbolic(&origin_head, "refs/remotes/origin/main", None)
            .unwrap();

        // Simulate a fetch that clobbered the local symref with the advertised direct OID.
        dst_refs
            .update_no_deref(&origin_head, &oid, None, None)
            .unwrap();
        dst_refs
            .update_no_deref(&origin_main, &oid, None, None)
            .unwrap();

        let specs = vec![parse_refspec("refs/remotes/*:refs/remotes/*").unwrap()];
        preserve_fetched_symbolic_refs(&dst_refs, &src_refs, &specs).unwrap();

        assert_eq!(
            dst_refs.read("refs/remotes/origin/HEAD").unwrap(),
            Some(RefValue::Symbolic(
                "refs/remotes/origin/main".to_string()
            ))
        );
        assert_eq!(dst_refs.resolve("refs/remotes/origin/HEAD").unwrap(), Some(oid));
        // The direct source entry maps to a concrete ref and must stay concrete.
        assert!(matches!(
            dst_refs.read("refs/remotes/origin/main").unwrap(),
            Some(RefValue::Direct(_))
        ));

        // A negative refspec excludes the symbolic source entry from being re-created.
        dst_refs
            .update_no_deref(&origin_head, &oid, None, None)
            .unwrap();
        let negative = vec![
            parse_refspec("refs/remotes/*:refs/remotes/*").unwrap(),
            parse_refspec("^refs/remotes/origin/HEAD").unwrap(),
        ];
        preserve_fetched_symbolic_refs(&dst_refs, &src_refs, &negative).unwrap();
        assert!(matches!(
            dst_refs.read("refs/remotes/origin/HEAD").unwrap(),
            Some(RefValue::Direct(_))
        ));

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

/// Result of the shared receive-side reachable-object strictness preflight.
#[derive(Clone, Debug, Default)]
pub(crate) struct ReceivePreflight {
    pub(crate) graph: ObjectGraph,
    pub(crate) has_error: bool,
}

/// Shared receive strictness preflight used by local `push` and standalone `receive-pack`.
///
/// Walks the reachable graph once (`collect_object_graph`), emits every warning/error through
/// the active policy, and reports whether at least one issue is fatal. The returned graph lets
/// local push complete a warning-only `badFilemode` push without re-walking the graph.
pub(crate) fn preflight_receive_objects<E: Write>(
    policy: &TransferFsckPolicy,
    odb: &Odb,
    roots: &[ObjectId],
    err: &mut E,
) -> Result<ReceivePreflight, CliError> {
    if !policy.is_active() || roots.is_empty() {
        return Ok(ReceivePreflight::default());
    }
    let graph = collect_object_graph(odb, roots)?;
    let has_error = policy.emit_issues(&graph.issues, err)?;
    Ok(ReceivePreflight { graph, has_error })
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

/// Result of one lenient reachable-graph scan: every issue found and, when requested,
/// the identity of every structurally valid object that was visited.
#[derive(Clone, Debug, Default)]
pub(crate) struct ObjectGraph {
    pub(crate) issues: Vec<ObjectIssue>,
    pub(crate) objects: Vec<(ObjectId, ObjectKind)>,
}

/// Walks `roots` and reports missing/corrupt/structurally invalid objects.
pub(crate) fn collect_object_issues(
    odb: &Odb,
    roots: &[ObjectId],
) -> Result<Vec<ObjectIssue>, CliError> {
    Ok(collect_object_graph_internal(odb, roots, false)?.issues)
}

/// Walks `roots` once, reporting issues and capturing every valid reachable object so local
/// receive-push fallback can copy exactly the same graph without a second traversal.
pub(crate) fn collect_object_graph(
    odb: &Odb,
    roots: &[ObjectId],
) -> Result<ObjectGraph, CliError> {
    collect_object_graph_internal(odb, roots, true)
}

fn collect_object_graph_internal(
    odb: &Odb,
    roots: &[ObjectId],
    capture_objects: bool,
) -> Result<ObjectGraph, CliError> {
    let mut issues = Vec::new();
    let mut objects = Vec::new();
    let mut seen: HashSet<ObjectId> = HashSet::new();
    let mut stack: Vec<(ObjectId, Option<ObjectKind>)> =
        roots.iter().map(|&oid| (oid, None)).collect();

    while let Some((oid, expected)) = stack.pop() {
        if !seen.insert(oid) {
            continue;
        }
        let Some(obj) = odb.read(&oid)? else {
            // Git treats the canonical empty tree as implicitly present; do not flag it as a
            // missing object or attempt to read it (upstream pack-objects omits it too).
            if rgit_transport::is_empty_tree_oid(&oid) {
                continue;
            }
            issues.push(missing_object_issue(oid, expected));
            continue;
        };
        let kind = obj.kind();
        let data = obj.data().to_vec();
        let hash_ok = rgit_object::hash_object(kind, &data) == oid;
        if !hash_ok {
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
        } else if capture_objects {
            objects.push((oid, kind));
        }

        match kind {
            ObjectKind::Blob => {}
            ObjectKind::Commit => {
                let parse_failed = match Commit::parse(&data) {
                    Ok(commit) => {
                        stack.push((*commit.tree(), Some(ObjectKind::Tree)));
                        for &parent in commit.parents() {
                            stack.push((parent, Some(ObjectKind::Commit)));
                        }
                        false
                    }
                    Err(_) => {
                        let lc = crate::cmd::pretty::LenientCommit::parse(&data);
                        if let Some(tree) = lc.tree {
                            stack.push((tree, Some(ObjectKind::Tree)));
                        }
                        for parent in lc.parents {
                            stack.push((parent, Some(ObjectKind::Commit)));
                        }
                        true
                    }
                };
                let mut ident_issues = Vec::new();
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
                    ident_issues.push(ObjectIssue {
                        oid,
                        kind: Some(kind),
                        msg_id,
                        detail,
                        default_severity,
                    });
                }
                // A detailed ident diagnostic replaces the generic parse failure line;
                // otherwise a `missingEmail=warn` policy would still see a hard parse error.
                if parse_failed && ident_issues.is_empty() {
                    issues.push(ObjectIssue {
                        oid,
                        kind: Some(kind),
                        msg_id: None,
                        detail: format!("bad commit object {}", oid),
                        default_severity: FsckSeverity::Error,
                    });
                }
                issues.extend(ident_issues);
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

    Ok(ObjectGraph { issues, objects })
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

    /// True only when `GIT_TRACE_PACKET` (not just `GIT_TRACE`) is active.
    pub(crate) fn packet_enabled(&self) -> bool {
        self.packet.is_some()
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

    /// Emits the client's `filter <normalized-spec>` request line when packet tracing is
    /// active. Normalization always goes through the single shared `rgit_transport::filter`
    /// parser, so `blob:limit=1k` is traced as `blob:limit=1024` (`t6112.54`).
    pub(crate) fn packet_filter(&mut self, spec: &str) {
        if !self.packet_enabled() {
            return;
        }
        let normalized = rgit_transport::filter::parse(spec).normalized();
        self.packet("fetch>", format!("filter {}\n", normalized).as_bytes());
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

/// Applies the environment / `-c` overrides carried by a builtin pack command
/// (`--upload-pack` / `--receive-pack`) for the duration of one in-process local
/// transfer, restoring the previous environment afterwards.
///
/// This is the single owner of the `ENV=VAL` / `git -c k=v <service>` command
/// semantics: the shell-prefixed command is never spawned, only its environment
/// and config entries are projected onto the current process so the in-process
/// local transport sees exactly what an external server would have seen
/// (`GIT_CONFIG_COUNT` is how `-c` reaches the server config loader).
pub(crate) fn with_builtin_pack_command<T>(
    cmd: Option<&BuiltinPackCommand>,
    f: impl FnOnce() -> T,
) -> T {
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
