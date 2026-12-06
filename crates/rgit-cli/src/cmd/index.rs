//! Index plumbing subcommands:
//! `update-index`, `read-tree`, `ls-files`, `checkout-index`.

use crate::cli_util::{
    abbrev_oid, adjust_path_for_prefix, adjust_shared_perm_repo, emit_odb_permission_denied,
    freshen_object, has_symlink_leading_path, is_odb_permission_denied_odb, peel_to_tree,
    quote_path_for_config, resolve_rev_with_index, unquote_c_style, CliError,
};
use crate::global::GlobalOpts;
use crate::repo::{relative_to_prefix, Repo};
use rgit_index_worktree::entry::canonical_mode_from_metadata;
use rgit_index_worktree::{
    read_tree_into_worktree, EntryFlags, Index, IndexEntry, IndexWriteOptions, ReadTreeOptions,
    StatData,
};
use rgit_object::{hash_object, FileMode, ObjectId, ObjectKind, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::repo::parse_gitfile;
use rgit_refs_config::{
    AttributeStack, AttributeValue, Config, IgnoreStack, MatchResult, Pathspec, RefStore, RepoPaths,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const ZERO_OID: ObjectId = ObjectId::from_bytes([0u8; 20]);

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Dispatches index plumbing subcommands.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "update-index" => cmd_update_index(opts, args),
        "read-tree" => cmd_read_tree(opts, args),
        "ls-files" => cmd_ls_files(opts, args),
        "checkout-index" => cmd_checkout_index(opts, args),
        _ => Err(CliError::usage(format!(
            "git: '{}' is not a git command. See 'git --help'.",
            command
        ))),
    }
}

// ============================================================================
// Shared helpers
// ============================================================================

fn config_bool(config: &Config, key: &str, default: bool) -> bool {
    config
        .get_bool(key)
        .and_then(|r| r.ok())
        .unwrap_or(default)
}

fn core_symlinks(config: &Config) -> bool {
    config_bool(config, "core.symlinks", true)
}

fn core_filemode(config: &Config) -> bool {
    config_bool(config, "core.filemode", true)
}

fn core_trustctime(config: &Config) -> bool {
    config_bool(config, "core.trustctime", true)
}

fn is_missing_err(e: &io::Error) -> bool {
    e.kind() == io::ErrorKind::NotFound || e.raw_os_error() == Some(20) // ENOTDIR
}

fn os_bytes(s: &std::ffi::OsStr) -> &[u8] {
    s.as_bytes()
}

fn bytes_to_path(b: &[u8]) -> PathBuf {
    PathBuf::from(std::ffi::OsString::from_vec(b.to_vec()))
}

fn join_wt(wt: &Path, rel: &[u8]) -> PathBuf {
    if rel.is_empty() {
        wt.to_path_buf()
    } else {
        wt.join(bytes_to_path(rel))
    }
}

fn is_strict_descendant(path: &[u8], dir: &[u8]) -> bool {
    if dir.is_empty() {
        return !path.is_empty();
    }
    path.len() > dir.len() && path.starts_with(dir) && path[dir.len()] == b'/'
}

/// Validates a repository-relative index path (rejects `.git`, `.`, `..`, empty components,
/// leading/trailing `/`).
fn validate_index_path(path: &[u8]) -> Result<(), CliError> {
    if path.is_empty() || path[0] == b'/' || path[path.len() - 1] == b'/' {
        return Err(CliError::fatal(format!(
            "invalid path '{}'",
            String::from_utf8_lossy(path)
        )));
    }
    for comp in path.split(|&b| b == b'/') {
        if comp.is_empty() || comp == b"." || comp == b".." || comp.eq_ignore_ascii_case(b".git") {
            return Err(CliError::fatal(format!(
                "invalid path '{}'",
                String::from_utf8_lossy(path)
            )));
        }
    }
    Ok(())
}

/// Normalizes a user path relative to `repo.prefix()`, stripping optional trailing slashes when
/// `strip_trailing_slash` is true.
fn normalize_cli_path(repo: &Repo, raw: &str, strip_trailing_slash: bool) -> Result<Vec<u8>, CliError> {
    let trimmed = if strip_trailing_slash {
        raw.trim_end_matches('/')
    } else {
        raw
    };
    if trimmed.is_empty() {
        if repo.prefix().is_empty() {
            return Ok(Vec::new());
        }
        return Ok(repo.prefix().trim_end_matches('/').as_bytes().to_vec());
    }
    if Path::new(trimmed).is_absolute() {
        let rel = repo.rel_path(trimmed)?;
        return Ok(rel.into_bytes());
    }
    let rel = adjust_path_for_prefix(repo.prefix(), trimmed)?;
    Ok(rel.into_bytes())
}

/// Determines the default version for a freshly initialized index, honouring
/// `GIT_INDEX_VERSION`, `index.version`, and `feature.manyFiles`.
fn default_fresh_index_version(config: &Config) -> u32 {
    if let Ok(env_v) = env::var("GIT_INDEX_VERSION") {
        let t = env_v.trim();
        if let Ok(v) = t.parse::<u32>() {
            if (2..=4).contains(&v) {
                return if v == 3 { 2 } else { v };
            } else {
                eprintln!(
                    "warning: GIT_INDEX_VERSION set, but the value is invalid.\nUsing version 2"
                );
                return 2;
            }
        } else if !t.is_empty() {
            eprintln!(
                "warning: GIT_INDEX_VERSION set, but the value is invalid.\nUsing version 2"
            );
            return 2;
        }
    }
    if let Some(cfg_v) = config.get("index.version") {
        let t = cfg_v.trim();
        if let Ok(v) = t.parse::<u32>() {
            if (2..=4).contains(&v) {
                return if v == 3 { 2 } else { v };
            } else {
                eprintln!(
                    "warning: index.version set, but the value is invalid.\nUsing version 2"
                );
                return 2;
            }
        } else if !t.is_empty() {
            eprintln!(
                "warning: index.version set, but the value is invalid.\nUsing version 2"
            );
            return 2;
        }
    }
    if config_bool(config, "feature.manyfiles", false) {
        return 4;
    }
    2
}

/// Reads the index from `path` (or returns an empty index with configured default version if the
/// file does not exist or is 0 bytes). Returns `(index, existed_nonempty)`.
fn load_index_at(path: &Path, config: &Config) -> Result<(Index, bool), CliError> {
    match fs::metadata(path) {
        Ok(meta) if meta.len() == 0 => {
            let mut idx = Index::new();
            let v = default_fresh_index_version(config);
            let _ = idx.set_version(v);
            Ok((idx, false))
        }
        Ok(_) => {
            let idx = Index::read(path).map_err(CliError::from)?;
            Ok((idx, true))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let mut idx = Index::new();
            let v = default_fresh_index_version(config);
            let _ = idx.set_version(v);
            Ok((idx, false))
        }
        Err(e) => Err(CliError::from(e)),
    }
}

/// Normalizes an index's version before writing: if version is 3 and no entry needs extended
/// flags, downgrade to 2 so `Index::write` matches Git's auto-version behavior unless v4 is set.
fn normalize_index_version_for_write(index: &mut Index, forced_version: Option<u32>) {
    if let Some(v) = forced_version {
        let _ = index.set_version(v);
        return;
    }
    if index.version() == 3 {
        let needs_ext = index
            .entries()
            .iter()
            .any(|e| e.flags().skip_worktree() || e.flags().intent_to_add() || e.flags().extra_extended_bits() != 0);
        if !needs_ext {
            let _ = index.set_version(2);
        }
    }
}

/// Writes `index` to `path`, creating parent directories if needed.
fn save_index(
    index: &mut Index,
    path: &Path,
    opts: &IndexWriteOptions,
    forced_version: Option<u32>,
) -> Result<(), CliError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    normalize_index_version_for_write(index, forced_version);
    index
        .write_and_update_mtime(path, opts)
        .map_err(CliError::from)
}

/// Formats a repo-relative path for stdout, respecting `full_name`, `repo.prefix()`, `-z`, and
/// `core.quotePath`.
fn format_output_path(
    repo: &Repo,
    rel: &[u8],
    full_name: bool,
    nul_terminated: bool,
) -> Vec<u8> {
    let display_bytes: Vec<u8> = if full_name || repo.prefix().is_empty() {
        rel.to_vec()
    } else {
        let rel_str = String::from_utf8_lossy(rel);
        relative_to_prefix(repo.prefix(), &rel_str).into_bytes()
    };
    if nul_terminated {
        display_bytes
    } else {
        quote_path_for_config(&display_bytes, repo.config()).into_bytes()
    }
}

/// Reads NUL-delimited or newline-delimited path lines from stdin.
fn read_stdin_lines(nul_terminated: bool, unquote: bool) -> Result<Vec<Vec<u8>>, CliError> {
    let mut raw = Vec::new();
    io::stdin().read_to_end(&mut raw)?;
    let mut out = Vec::new();
    if nul_terminated {
        for chunk in raw.split(|&b| b == 0) {
            if chunk.is_empty() {
                continue;
            }
            out.push(chunk.to_vec());
        }
    } else {
        for line in raw.split(|&b| b == b'\n') {
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            if line.is_empty() {
                continue;
            }
            if unquote && line.first() == Some(&b'"') {
                let s = String::from_utf8_lossy(line);
                out.push(unquote_c_style(&s)?);
            } else {
                out.push(line.to_vec());
            }
        }
    }
    Ok(out)
}

/// Returns `Some(head_oid)` if `dir` is a nested git repository (has `.git` directory or valid
/// gitfile) whose `HEAD` resolves to a valid object ID.
fn read_submodule_head(dir: &Path) -> Option<ObjectId> {
    let dot_git = dir.join(".git");
    let meta = fs::symlink_metadata(&dot_git).ok()?;
    let git_dir = if meta.is_dir() {
        dot_git
    } else if meta.is_file() {
        parse_gitfile(&dot_git).ok()?
    } else {
        return None;
    };
    let common_dir = fs::read_to_string(git_dir.join("commondir"))
        .ok()
        .map(|s| {
            let p = Path::new(s.trim());
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                git_dir.join(p)
            }
        })
        .unwrap_or_else(|| git_dir.clone());
    let paths = RepoPaths::from_parts(git_dir, common_dir, Some(dir.to_path_buf()), false);
    let refs = RefStore::open(&paths).ok()?;
    refs.resolve("HEAD").ok().flatten()
}

fn is_nested_git_repo(dir: &Path) -> bool {
    let dot_git = dir.join(".git");
    match fs::symlink_metadata(&dot_git) {
        Ok(m) if m.is_dir() => true,
        Ok(m) if m.is_file() => parse_gitfile(&dot_git).is_ok(),
        _ => false,
    }
}

/// Removes directory/file conflicts from `index` before inserting a stage-0 file at `rel`.
fn clear_df_conflicts_for_file(index: &mut Index, rel: &[u8]) {
    // 1. Remove any ancestor file entries (e.g. `a` or `a/b` when inserting `a/b/c`).
    let mut pos = 0;
    while pos < rel.len() {
        if rel[pos] == b'/' {
            index.remove(&rel[..pos], None);
        }
        pos += 1;
    }
    // 2. Remove any descendant entries under `rel/` (e.g. `a/b` when inserting `a`).
    let mut prefix = Vec::with_capacity(rel.len() + 1);
    prefix.extend_from_slice(rel);
    prefix.push(b'/');
    index.entries_mut().retain(|e| !e.path().starts_with(&prefix));
}

/// Checks whether `index` has any file/dir conflict with `rel`.
fn has_df_conflict(index: &Index, rel: &[u8]) -> Option<Vec<u8>> {
    let mut pos = 0;
    while pos < rel.len() {
        if rel[pos] == b'/' {
            let anc = &rel[..pos];
            if index.entries().iter().any(|e| e.path() == anc) {
                return Some(anc.to_vec());
            }
        }
        pos += 1;
    }
    let mut prefix = Vec::with_capacity(rel.len() + 1);
    prefix.extend_from_slice(rel);
    prefix.push(b'/');
    if let Some(e) = index.entries().iter().find(|e| e.path().starts_with(&prefix)) {
        return Some(e.path().to_vec());
    }
    None
}

/// Hashes a worktree file or symlink into `odb` (when `write_odb` is true) or computes its blob
/// OID only (`info_only`).
fn hash_worktree_path(
    repo: &Repo,
    raw_path: &str,
    fs_path: &Path,
    meta: &fs::Metadata,
    write_odb: bool,
) -> Result<ObjectId, CliError> {
    let bytes = if meta.file_type().is_symlink() {
        let target = fs::read_link(fs_path)?;
        target.as_os_str().as_bytes().to_vec()
    } else {
        fs::read(fs_path)?
    };
    if write_odb {
        match repo.odb().write(ObjectKind::Blob, &bytes) {
            Ok(oid) => {
                freshen_object(repo.odb(), &oid);
                Ok(oid)
            }
            Err(e) if is_odb_permission_denied_odb(&e) => {
                emit_odb_permission_denied(repo);
                eprintln!("error: {}: failed to insert into database", raw_path);
                Err(CliError::fatal(format!(
                    "Unable to process path {}",
                    raw_path
                )))
            }
            Err(e) => Err(CliError::from(e)),
        }
    } else {
        Ok(hash_object(ObjectKind::Blob, &bytes))
    }
}

/// Checks if a single worktree entry is clean relative to its index entry, honouring
/// `core.filemode`, `core.trustctime`, `core.symlinks`, `ignore_submodules`, and racy-Git.
///
/// Returns:
/// - `Ok(EntryStatus::UpToDate)` if stat matched and not racy (0 file reads!)
/// - `Ok(EntryStatus::StatRefreshed(new_stat))` if stat/racy changed but content matches
/// - `Ok(EntryStatus::Modified)` if content/mode/type/gitlink HEAD differs
/// - `Ok(EntryStatus::Missing)` if file does not exist on disk
#[derive(Debug, PartialEq, Eq)]
enum WorktreeCheck {
    UpToDate,
    StatRefreshed(StatData),
    Modified,
    Missing,
}

fn check_worktree_entry(
    entry: &IndexEntry,
    wt: &Path,
    index_mtime: Option<(i64, u32)>,
    filemode: bool,
    trustctime: bool,
    symlinks: bool,
    ignore_submodules: bool,
) -> Result<WorktreeCheck, CliError> {
    let fs_path = join_wt(wt, entry.path());
    let meta = match fs::symlink_metadata(&fs_path) {
        Ok(m) => m,
        Err(e) if is_missing_err(&e) => return Ok(WorktreeCheck::Missing),
        Err(e) => return Err(CliError::from(e)),
    };

    if entry.is_gitlink() {
        if !meta.is_dir() {
            return Ok(WorktreeCheck::Modified);
        }
        if ignore_submodules {
            return Ok(WorktreeCheck::UpToDate);
        }
        if let Some(sub_head) = read_submodule_head(&fs_path) {
            if &sub_head != entry.id() {
                return Ok(WorktreeCheck::Modified);
            }
        }
        return Ok(WorktreeCheck::UpToDate);
    }

    // Check file type & mode.
    let actual_mode = match canonical_mode_from_metadata(&meta) {
        Some(m) => m,
        None => return Ok(WorktreeCheck::Modified),
    };

    if entry.is_symlink() {
        if symlinks {
            if actual_mode != 0o120000 {
                return Ok(WorktreeCheck::Modified);
            }
        } else {
            // When core.symlinks = false, a symlink entry is stored as a regular file on disk.
            if actual_mode != 0o100644 && actual_mode != 0o100755 && actual_mode != 0o120000 {
                return Ok(WorktreeCheck::Modified);
            }
        }
    } else {
        if actual_mode == 0o120000 || actual_mode == 0o160000 {
            return Ok(WorktreeCheck::Modified);
        }
        if filemode && actual_mode != entry.mode() {
            return Ok(WorktreeCheck::Modified);
        }
    }

    let cur_stat = StatData::from_metadata(&meta);
    let cached = entry.stat();

    let stat_matches = !cached.is_zero()
        && cached.mtime_secs() == cur_stat.mtime_secs()
        && cached.mtime_nsecs() == cur_stat.mtime_nsecs()
        && cached.dev() == cur_stat.dev()
        && cached.ino() == cur_stat.ino()
        && cached.uid() == cur_stat.uid()
        && cached.gid() == cur_stat.gid()
        && cached.size() == cur_stat.size()
        && (!trustctime
            || (cached.ctime_secs() == cur_stat.ctime_secs()
                && cached.ctime_nsecs() == cur_stat.ctime_nsecs()));

    let is_racy = match index_mtime {
        Some((im_s, im_ns)) => {
            cur_stat.mtime_secs() > im_s
                || (cur_stat.mtime_secs() == im_s && cur_stat.mtime_nsecs() >= im_ns)
        }
        None => false,
    };

    if stat_matches && !is_racy {
        return Ok(WorktreeCheck::UpToDate);
    }

    // Re-hash worktree content.
    let content = if meta.file_type().is_symlink() {
        fs::read_link(&fs_path)?.as_os_str().as_bytes().to_vec()
    } else {
        fs::read(&fs_path)?
    };
    let actual_oid = hash_object(ObjectKind::Blob, &content);
    if &actual_oid == entry.id() {
        Ok(WorktreeCheck::StatRefreshed(cur_stat))
    } else {
        Ok(WorktreeCheck::Modified)
    }
}

// ============================================================================
// REUC (resolve-undo) extension codec
// ============================================================================

#[derive(Clone, Debug)]
struct ReucEntry {
    path: Vec<u8>,
    modes: [u32; 3],
    oids: [Option<ObjectId>; 3],
}

fn parse_reuc_extension(index: &Index) -> Vec<ReucEntry> {
    let Some((_, payload)) = index.extensions().iter().find(|(s, _)| s.as_slice() == b"REUC") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < payload.len() {
        let Some(nul) = payload[i..].iter().position(|&b| b == 0) else {
            break;
        };
        let path = payload[i..i + nul].to_vec();
        i += nul + 1;
        let mut modes = [0u32; 3];
        let mut ok = true;
        for m in &mut modes {
            let Some(mnul) = payload[i..].iter().position(|&b| b == 0) else {
                ok = false;
                break;
            };
            let s = String::from_utf8_lossy(&payload[i..i + mnul]);
            *m = u32::from_str_radix(s.trim(), 8).unwrap_or(0);
            i += mnul + 1;
        }
        if !ok {
            break;
        }
        let mut oids = [None, None, None];
        for stage_idx in 0..3 {
            if modes[stage_idx] != 0 {
                if i + 20 > payload.len() {
                    ok = false;
                    break;
                }
                if let Ok(oid) = ObjectId::from_slice(&payload[i..i + 20]) {
                    oids[stage_idx] = Some(oid);
                }
                i += 20;
            }
        }
        if !ok {
            break;
        }
        out.push(ReucEntry { path, modes, oids });
    }
    out
}

fn encode_reuc_extension(entries: &[ReucEntry]) -> Vec<u8> {
    let mut buf = Vec::new();
    for e in entries {
        buf.extend_from_slice(&e.path);
        buf.push(0);
        for m in &e.modes {
            if *m == 0 {
                buf.extend_from_slice(b"0");
            } else {
                buf.extend_from_slice(format!("{:o}", m).as_bytes());
            }
            buf.push(0);
        }
        for stage_idx in 0..3 {
            if e.modes[stage_idx] != 0 {
                if let Some(oid) = e.oids[stage_idx] {
                    buf.extend_from_slice(oid.as_bytes());
                } else {
                    buf.extend_from_slice(&[0u8; 20]);
                }
            }
        }
    }
    buf
}

fn set_reuc_extension(index: &mut Index, entries: &[ReucEntry]) {
    index
        .extensions_mut()
        .retain(|(sig, _)| sig.as_slice() != b"REUC");
    if !entries.is_empty() {
        let mut sorted = entries.to_vec();
        sorted.sort_by(|a, b| a.path.cmp(&b.path));
        index.set_extension(*b"REUC", encode_reuc_extension(&sorted));
    }
}

/// Records any unmerged stages for `path` into the index's `REUC` extension before resolving.
fn record_reuc_before_resolve(index: &mut Index, path: &[u8]) {
    let mut modes = [0u32; 3];
    let mut oids = [None, None, None];
    let mut any = false;
    for stage in 1u8..=3 {
        if let Some(e) = index.get(path, stage) {
            modes[(stage - 1) as usize] = e.mode();
            oids[(stage - 1) as usize] = Some(*e.id());
            any = true;
        }
    }
    if !any {
        return;
    }
    let mut reuc = parse_reuc_extension(index);
    reuc.retain(|r| r.path != path);
    reuc.push(ReucEntry {
        path: path.to_vec(),
        modes,
        oids,
    });
    set_reuc_extension(index, &reuc);
}

// ============================================================================
// 1. `git update-index`
// ============================================================================

const UPDATE_INDEX_USAGE: &str = "usage: git update-index [<options>] [--] [<file>...]";

#[derive(Clone, Debug)]
enum UpdateIndexAction {
    AddPath(String),
    ForceRemove(String),
    CacheInfo {
        mode: u32,
        oid: ObjectId,
        path: String,
    },
    Chmod(bool, String),
    AssumeUnchanged(bool, String),
    SkipWorktree(bool, String),
    Refresh {
        really: bool,
        quiet: bool,
        allow_unmerged: bool,
        ignore_missing: bool,
        ignore_submodules: bool,
    },
    IndexInfo,
    Stdin,
    Again,
    Unresolve,
    ClearResolveUndo,
    SetIndexVersion(u32),
}

#[derive(Clone, Debug, Default)]
struct UpdateIndexState {
    allow_add: bool,
    allow_remove: bool,
    allow_replace: bool,
    info_only: bool,
    quiet: bool,
    allow_unmerged: bool,
    ignore_missing: bool,
    ignore_submodules: bool,
    nul_terminated: bool,
    chmod_mode: Option<bool>,
    mark_valid: Option<bool>,
    mark_skip_worktree: Option<bool>,
    force_remove_mode: bool,
    verbose: bool,
}

fn parse_mode_octal(s: &str) -> Result<u32, CliError> {
    let mode = u32::from_str_radix(s.trim(), 8)
        .map_err(|_| CliError::fatal(format!("invalid mode '{}'", s)))?;
    match mode {
        0 | 0o100644 | 0o100755 | 0o120000 | 0o160000 | 0o040000 | 0o100664 | 0o100775 => Ok(mode),
        _ => {
            // Canonicalize regular modes like 100640 -> 100644 / 100755 matching Git's canon_mode
            match mode & 0o170000 {
                0o100000 => Ok(if mode & 0o100 != 0 { 0o100755 } else { 0o100644 }),
                0o120000 => Ok(0o120000),
                0o160000 => Ok(0o160000),
                _ => Err(CliError::fatal(format!("invalid mode '{}'", s))),
            }
        }
    }
}

fn parse_cacheinfo_triple(mode_s: &str, oid_s: &str, path_s: &str) -> Result<(u32, ObjectId, String), CliError> {
    let mode = parse_mode_octal(mode_s)?;
    if mode == 0 || mode == 0o040000 {
        return Err(CliError::fatal(format!(
            "git update-index: --cacheinfo cannot add {}",
            path_s
        )));
    }
    let oid = ObjectId::from_hex(oid_s.trim())
        .map_err(|_| CliError::fatal(format!("invalid object name '{}'", oid_s)))?;
    Ok((mode, oid, path_s.to_string()))
}

fn cmd_update_index(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    // Pass 1: parse all arguments sequentially left-to-right BEFORE reading `.git/index`
    // so `-h` / unknown options always exit 129 cleanly even on corrupt/missing repos.
    let mut state = UpdateIndexState::default();
    let mut actions: Vec<(UpdateIndexState, UpdateIndexAction)> = Vec::new();
    let mut end_of_opts = false;
    let mut explicit_version: Option<u32> = None;
    let mut show_index_version = false;
    let mut force_write_index = false;
    let mut did_refresh = false;
    let mut unresolve_paths: Vec<String> = Vec::new();
    let mut in_unresolve = false;
    let mut again_paths: Vec<String> = Vec::new();
    let mut in_again = false;
    let mut i = 0;

    while i < args.len() {
        let arg = &args[i];
        if !end_of_opts && arg == "--" {
            end_of_opts = true;
            i += 1;
            continue;
        }
        if !end_of_opts && arg.starts_with('-') && arg.len() > 1 {
            match arg.as_str() {
                "-h" | "--help" => {
                    return Err(CliError::usage(UPDATE_INDEX_USAGE));
                }
                "--add" => state.allow_add = true,
                "--no-add" => state.allow_add = false,
                "--remove" => state.allow_remove = true,
                "--no-remove" => state.allow_remove = false,
                "--replace" => state.allow_replace = true,
                "--no-replace" => state.allow_replace = false,
                "--info-only" => state.info_only = true,
                "--force-remove" => state.force_remove_mode = true,
                "-q" => state.quiet = true,
                "--unmerged" => state.allow_unmerged = true,
                "--ignore-missing" => state.ignore_missing = true,
                "--ignore-submodules" => state.ignore_submodules = true,
                "-z" => state.nul_terminated = true,
                "--verbose" => state.verbose = true,
                "--no-verbose" => state.verbose = false,
                "--refresh" => {
                    did_refresh = true;
                    actions.push((
                        state.clone(),
                        UpdateIndexAction::Refresh {
                            really: false,
                            quiet: state.quiet,
                            allow_unmerged: state.allow_unmerged,
                            ignore_missing: state.ignore_missing,
                            ignore_submodules: state.ignore_submodules,
                        },
                    ));
                }
                "--really-refresh" => {
                    did_refresh = true;
                    actions.push((
                        state.clone(),
                        UpdateIndexAction::Refresh {
                            really: true,
                            quiet: state.quiet,
                            allow_unmerged: state.allow_unmerged,
                            ignore_missing: state.ignore_missing,
                            ignore_submodules: state.ignore_submodules,
                        },
                    ));
                }
                "--assume-unchanged" => state.mark_valid = Some(true),
                "--no-assume-unchanged" => state.mark_valid = Some(false),
                "--skip-worktree" => state.mark_skip_worktree = Some(true),
                "--no-skip-worktree" => state.mark_skip_worktree = Some(false),
                "--index-info" => {
                    actions.push((state.clone(), UpdateIndexAction::IndexInfo));
                }
                "--stdin" => {
                    actions.push((state.clone(), UpdateIndexAction::Stdin));
                }
                "-g" | "--again" => {
                    in_again = true;
                    actions.push((state.clone(), UpdateIndexAction::Again));
                }
                "--unresolve" => {
                    in_unresolve = true;
                    actions.push((state.clone(), UpdateIndexAction::Unresolve));
                }
                "--clear-resolve-undo" => {
                    actions.push((state.clone(), UpdateIndexAction::ClearResolveUndo));
                }
                "--show-index-version" => {
                    show_index_version = true;
                }
                "--force-write-index" => {
                    force_write_index = true;
                }
                "--cacheinfo" => {
                    if i + 1 >= args.len() {
                        return Err(CliError::usage(
                            "option '--cacheinfo' requires a value",
                        ));
                    }
                    let next = &args[i + 1];
                    if next.contains(',') {
                        let parts: Vec<&str> = next.splitn(3, ',').collect();
                        if parts.len() != 3 {
                            return Err(CliError::fatal(format!(
                                "invalid --cacheinfo format: '{}'",
                                next
                            )));
                        }
                        let (mode, oid, path) =
                            parse_cacheinfo_triple(parts[0], parts[1], parts[2])?;
                        actions.push((
                            state.clone(),
                            UpdateIndexAction::CacheInfo { mode, oid, path },
                        ));
                        i += 1;
                    } else {
                        if i + 3 >= args.len() {
                            return Err(CliError::usage(
                                "option '--cacheinfo' expects <mode>,<sha1>,<path> or <mode> <sha1> <path>",
                            ));
                        }
                        let (mode, oid, path) =
                            parse_cacheinfo_triple(&args[i + 1], &args[i + 2], &args[i + 3])?;
                        actions.push((
                            state.clone(),
                            UpdateIndexAction::CacheInfo { mode, oid, path },
                        ));
                        i += 3;
                    }
                }
                "--chmod" => {
                    let val = args
                        .get(i + 1)
                        .ok_or_else(|| CliError::usage("option '--chmod' requires a value"))?;
                    i += 1;
                    state.chmod_mode = match val.as_str() {
                        "+x" => Some(true),
                        "-x" => Some(false),
                        _ => {
                            return Err(CliError::usage(format!(
                                "option '--chmod' expects \"+x\" or \"-x\", got '{}'",
                                val
                            )));
                        }
                    };
                }
                "--index-version" => {
                    let val = args.get(i + 1).ok_or_else(|| {
                        CliError::usage("option '--index-version' requires a value")
                    })?;
                    i += 1;
                    let v: u32 = val.parse().map_err(|_| {
                        CliError::usage(format!("invalid index version '{}'", val))
                    })?;
                    if !(2..=4).contains(&v) {
                        return Err(CliError::fatal(format!(
                            "index version {} not supported",
                            v
                        )));
                    }
                    explicit_version = Some(v);
                    actions.push((state.clone(), UpdateIndexAction::SetIndexVersion(v)));
                }
                "--split-index" | "--no-split-index" | "--untracked-cache"
                | "--no-untracked-cache" | "--force-untracked-cache" | "--fsmonitor"
                | "--no-fsmonitor" | "--fsmonitor-valid" | "--no-fsmonitor-valid"
                | "--test-untracked-cache" => {
                    // Recognized optional extensions (no-op / unsupported in clean-slate scope).
                }
                s if s.starts_with("--cacheinfo=") => {
                    let val = &s["--cacheinfo=".len()..];
                    let parts: Vec<&str> = val.splitn(3, ',').collect();
                    if parts.len() != 3 {
                        return Err(CliError::fatal(format!(
                            "invalid --cacheinfo format: '{}'",
                            val
                        )));
                    }
                    let (mode, oid, path) =
                        parse_cacheinfo_triple(parts[0], parts[1], parts[2])?;
                    actions.push((
                        state.clone(),
                        UpdateIndexAction::CacheInfo { mode, oid, path },
                    ));
                }
                s if s.starts_with("--chmod=") => {
                    let val = &s["--chmod=".len()..];
                    state.chmod_mode = match val {
                        "+x" => Some(true),
                        "-x" => Some(false),
                        _ => {
                            return Err(CliError::usage(format!(
                                "option '--chmod' expects \"+x\" or \"-x\", got '{}'",
                                val
                            )));
                        }
                    };
                }
                s if s.starts_with("--index-version=") => {
                    let val = &s["--index-version=".len()..];
                    let v: u32 = val.parse().map_err(|_| {
                        CliError::usage(format!("invalid index version '{}'", val))
                    })?;
                    if !(2..=4).contains(&v) {
                        return Err(CliError::fatal(format!(
                            "index version {} not supported",
                            v
                        )));
                    }
                    explicit_version = Some(v);
                    actions.push((state.clone(), UpdateIndexAction::SetIndexVersion(v)));
                }
                other => {
                    return Err(CliError::usage(format!(
                        "error: unknown option `{}`\n{}",
                        other.trim_start_matches('-'),
                        UPDATE_INDEX_USAGE
                    )));
                }
            }
            i += 1;
            continue;
        }

        // Positional path argument.
        if in_unresolve {
            unresolve_paths.push(arg.clone());
        } else if in_again {
            again_paths.push(arg.clone());
        } else if state.force_remove_mode {
            actions.push((state.clone(), UpdateIndexAction::ForceRemove(arg.clone())));
        } else if let Some(valid) = state.mark_valid {
            actions.push((
                state.clone(),
                UpdateIndexAction::AssumeUnchanged(valid, arg.clone()),
            ));
        } else if let Some(skip) = state.mark_skip_worktree {
            actions.push((
                state.clone(),
                UpdateIndexAction::SkipWorktree(skip, arg.clone()),
            ));
        } else if let Some(exec) = state.chmod_mode {
            actions.push((state.clone(), UpdateIndexAction::Chmod(exec, arg.clone())));
        } else {
            actions.push((state.clone(), UpdateIndexAction::AddPath(arg.clone())));
        }
        i += 1;
    }

    let repo = Repo::open(opts)?;
    let (mut index, _existed) = load_index_at(repo.index_path(), repo.config())?;

    if show_index_version {
        println!("{}", index.version());
        if actions.is_empty() && !force_write_index {
            return Ok(0);
        }
    }

    let mut dirty = force_write_index;
    let mut exit_code = 0i32;

    for (st, action) in actions {
        match action {
            UpdateIndexAction::SetIndexVersion(v) => {
                if index.version() != v {
                    index.set_version(v).map_err(CliError::from)?;
                    dirty = true;
                }
            }
            UpdateIndexAction::ClearResolveUndo => {
                let had = index
                    .extensions()
                    .iter()
                    .any(|(s, _)| s.as_slice() == b"REUC");
                if had {
                    index
                        .extensions_mut()
                        .retain(|(s, _)| s.as_slice() != b"REUC");
                    dirty = true;
                }
            }
            UpdateIndexAction::ForceRemove(raw_path) => {
                let rel = normalize_cli_path(&repo, &raw_path, false)?;
                if index.remove(&rel, None) > 0 {
                    if st.verbose {
                        println!("remove '{}'", String::from_utf8_lossy(&rel));
                    }
                    dirty = true;
                }
            }
            UpdateIndexAction::AssumeUnchanged(on, raw_path) => {
                let rel = normalize_cli_path(&repo, &raw_path, false)?;
                let mut found = false;
                for e in index.entries_mut() {
                    if e.path() == rel.as_slice() {
                        e.flags_mut().set_assume_unchanged(on);
                        found = true;
                        dirty = true;
                    }
                }
                if !found {
                    return Err(CliError::fatal(format!(
                        "Unable to mark file {}",
                        raw_path
                    )));
                }
            }
            UpdateIndexAction::SkipWorktree(on, raw_path) => {
                let rel = normalize_cli_path(&repo, &raw_path, false)?;
                let mut found = false;
                for e in index.entries_mut() {
                    if e.path() == rel.as_slice() {
                        e.flags_mut().set_skip_worktree(on);
                        found = true;
                        dirty = true;
                    }
                }
                if !found {
                    return Err(CliError::fatal(format!(
                        "Unable to mark file {}",
                        raw_path
                    )));
                }
            }
            UpdateIndexAction::Chmod(exec, raw_path) => {
                // First, if the path exists in the worktree, update it from disk (just like a
                // normal positional path, including `--verbose` `add '<path>'`), then apply chmod.
                let rel = normalize_cli_path(&repo, &raw_path, false)?;
                if let Some(wt) = repo.paths().work_tree() {
                    let fs_path = join_wt(wt, &rel);
                    if fs::symlink_metadata(&fs_path).is_ok() {
                        let mut add_st = st.clone();
                        add_st.chmod_mode = None;
                        if update_single_rel_path(&repo, &mut index, &add_st, rel.clone(), &raw_path)? {
                            dirty = true;
                        }
                    }
                }
                let entry = index.get_mut(&rel, 0).ok_or_else(|| {
                    CliError::fatal(format!(
                        "chmod param '{}': not in the index",
                        raw_path
                    ))
                })?;
                if entry.mode() != 0o100644 && entry.mode() != 0o100755 {
                    return Err(CliError::fatal(format!(
                        "cannot chmod {} '{}'",
                        if exec { "+x" } else { "-x" },
                        raw_path
                    )));
                }
                let new_mode = if exec { 0o100755 } else { 0o100644 };
                if entry.mode() != new_mode {
                    entry.set_mode(new_mode);
                    dirty = true;
                }
                if st.verbose {
                    println!(
                        "chmod {} '{}'",
                        if exec { "+x" } else { "-x" },
                        String::from_utf8_lossy(&rel)
                    );
                }
            }
            UpdateIndexAction::CacheInfo { mode, oid, path } => {
                let rel = path.as_bytes().to_vec();
                validate_index_path(&rel)?;
                if !st.allow_add && index.get(&rel, 0).is_none() && !index.entries().iter().any(|e| e.path() == rel.as_slice()) {
                    return Err(CliError::fatal(format!(
                        "error: {}: cannot add to the index - missing --add option?",
                        path
                    )));
                }
                if st.verbose {
                    println!("add '{}'", path);
                }
                if oid == ZERO_OID && env::var("GIT_ALLOW_NULL_SHA1").ok().as_deref() != Some("1") {
                    return Err(CliError::fatal(format!(
                        "git update-index: --cacheinfo cannot add {} with null sha1",
                        path
                    )));
                }
                if !st.allow_replace {
                    if let Some(conflict) = has_df_conflict(&index, &rel) {
                        return Err(CliError::fatal(format!(
                            "error: '{}' appears as both a file and as a directory",
                            String::from_utf8_lossy(&conflict)
                        )));
                    }
                } else {
                    clear_df_conflicts_for_file(&mut index, &rel);
                }
                record_reuc_before_resolve(&mut index, &rel);
                index.remove(&rel, None);
                index.insert(IndexEntry::new(
                    StatData::default(),
                    mode,
                    oid,
                    0,
                    rel,
                    EntryFlags::new(),
                ));
                dirty = true;
            }
            UpdateIndexAction::AddPath(raw_path) => {
                if update_single_path(&repo, &mut index, &st, &raw_path)? {
                    dirty = true;
                }
            }
            UpdateIndexAction::Stdin => {
                let lines = read_stdin_lines(st.nul_terminated, !st.nul_terminated)?;
                for line in lines {
                    let s = String::from_utf8_lossy(&line).into_owned();
                    if st.force_remove_mode {
                        let rel = normalize_cli_path(&repo, &s, false)?;
                        if index.remove(&rel, None) > 0 {
                            dirty = true;
                        }
                    } else if let Some(valid) = st.mark_valid {
                        let rel = normalize_cli_path(&repo, &s, false)?;
                        for e in index.entries_mut() {
                            if e.path() == rel.as_slice() {
                                e.flags_mut().set_assume_unchanged(valid);
                                dirty = true;
                            }
                        }
                    } else if let Some(skip) = st.mark_skip_worktree {
                        let rel = normalize_cli_path(&repo, &s, false)?;
                        for e in index.entries_mut() {
                            if e.path() == rel.as_slice() {
                                e.flags_mut().set_skip_worktree(skip);
                                dirty = true;
                            }
                        }
                    } else if update_single_path(&repo, &mut index, &st, &s)? {
                        dirty = true;
                    }
                }
            }
            UpdateIndexAction::IndexInfo => {
                let lines = read_stdin_lines(st.nul_terminated, false)?;
                for line in lines {
                    if apply_index_info_line(&mut index, &line, st.nul_terminated)? {
                        dirty = true;
                    }
                }
            }
            UpdateIndexAction::Refresh {
                really,
                quiet,
                allow_unmerged,
                ignore_missing,
                ignore_submodules,
            } => {
                let wt = repo.work_tree()?;
                let (changed, needs_update) = refresh_index(
                    &repo,
                    wt,
                    &mut index,
                    really,
                    quiet,
                    allow_unmerged,
                    ignore_missing,
                    ignore_submodules,
                )?;
                if changed {
                    dirty = true;
                }
                if needs_update && !quiet {
                    exit_code = 1;
                }
            }
            UpdateIndexAction::Again => {
                let wt = repo.work_tree()?;
                if run_update_index_again(opts, &repo, wt, &mut index, &st, &again_paths)? {
                    dirty = true;
                }
            }
            UpdateIndexAction::Unresolve => {
                if run_update_index_unresolve(&repo, &mut index, &unresolve_paths)? {
                    dirty = true;
                }
            }
        }
    }

    // Write back the index if dirty (respecting `--no-optional-locks` only for pure refresh
    // operations; explicit mutating update-index commands always write).
    let only_refresh = did_refresh && !force_write_index && explicit_version.is_none();
    let skip_optional = repo.no_optional_locks() && only_refresh;
    if dirty && !skip_optional {
        let write_opts = IndexWriteOptions {
            force: force_write_index,
            drop_cache_tree: false,
            preserve_unknown_extensions: true,
        };
        save_index(&mut index, repo.index_path(), &write_opts, explicit_version)?;
        adjust_shared_perm_repo(&repo)?;
    }

    Ok(exit_code)
}

fn update_single_path(
    repo: &Repo,
    index: &mut Index,
    st: &UpdateIndexState,
    raw_path: &str,
) -> Result<bool, CliError> {
    let rel = normalize_cli_path(repo, raw_path, true)?;
    update_single_rel_path(repo, index, st, rel, raw_path)
}

fn update_single_rel_path(
    repo: &Repo,
    index: &mut Index,
    st: &UpdateIndexState,
    rel: Vec<u8>,
    raw_path: &str,
) -> Result<bool, CliError> {
    let wt = repo.work_tree()?;
    validate_index_path(&rel)?;

    let check_rel: Vec<u8> = if raw_path.ends_with('/') && !rel.is_empty() {
        let mut v = rel.clone();
        v.push(b'/');
        v
    } else {
        rel.clone()
    };
    if has_symlink_leading_path(wt, &check_rel) {
        eprintln!("error: '{}' is beyond a symbolic link", raw_path);
        return Err(CliError::fatal(format!(
            "Unable to process path {}",
            raw_path
        )));
    }

    let fs_path = join_wt(wt, &rel);
    match fs::symlink_metadata(&fs_path) {
        Ok(meta) => {
            if meta.is_dir() {
                // Check if this is a submodule (nested git repo with valid HEAD).
                if let Some(sub_head) = read_submodule_head(&fs_path) {
                    let exists = index.entries().iter().any(|e| e.path() == rel.as_slice());
                    if !exists && !st.allow_add {
                        return Err(CliError::fatal(format!(
                            "error: {}: cannot add to the index - missing --add option?",
                            raw_path
                        )));
                    }
                    if !st.allow_replace {
                        if let Some(conflict) = has_df_conflict(index, &rel) {
                            return Err(CliError::fatal(format!(
                                "error: '{}' appears as both a file and as a directory",
                                String::from_utf8_lossy(&conflict)
                            )));
                        }
                    } else {
                        clear_df_conflicts_for_file(index, &rel);
                    }
                    if st.verbose {
                        println!("add '{}'", String::from_utf8_lossy(&rel));
                    }
                    record_reuc_before_resolve(index, &rel);
                    index.remove(&rel, None);
                    let entry = IndexEntry::new(
                        StatData::from_metadata(&meta),
                        0o160000,
                        sub_head,
                        0,
                        rel,
                        EntryFlags::new(),
                    );
                    index.insert(entry);
                    return Ok(true);
                }
                return Err(CliError::fatal(format!(
                    "error: {}: is a directory - add individual files instead",
                    raw_path
                )));
            }

            let existing = index.get(&rel, 0).cloned();
            let any_existing = index.entries().iter().any(|e| e.path() == rel.as_slice());
            if !any_existing && !st.allow_add {
                return Err(CliError::fatal(format!(
                    "error: {}: cannot add to the index - missing --add option?",
                    raw_path
                )));
            }
            if !st.allow_replace {
                if let Some(conflict) = has_df_conflict(index, &rel) {
                    return Err(CliError::fatal(format!(
                        "error: '{}' appears as both a file and as a directory",
                        String::from_utf8_lossy(&conflict)
                    )));
                }
            } else {
                clear_df_conflicts_for_file(index, &rel);
            }

            let symlinks = core_symlinks(repo.config());
            let filemode = core_filemode(repo.config());

            let mut mode = canonical_mode_from_metadata(&meta)
                .ok_or_else(|| CliError::fatal(format!("error: {}: unsupported file type", raw_path)))?;

            // Preserve `120000` mode when `core.symlinks = false` and existing entry is a symlink.
            if !symlinks {
                if let Some(ref ex) = existing {
                    if ex.is_symlink() && !meta.file_type().is_symlink() {
                        mode = 0o120000;
                    }
                }
            }
            // Preserve executable bit from existing entry when `core.filemode = false`.
            if !filemode && (mode == 0o100644 || mode == 0o100755) {
                if let Some(ref ex) = existing {
                    if ex.mode() == 0o100644 || ex.mode() == 0o100755 {
                        mode = ex.mode();
                    }
                }
            }
            if let Some(exec) = st.chmod_mode {
                if mode == 0o100644 || mode == 0o100755 {
                    mode = if exec { 0o100755 } else { 0o100644 };
                }
            }

            let oid = match hash_worktree_path(repo, raw_path, &fs_path, &meta, !st.info_only) {
                Ok(oid) => oid,
                Err(e) => return Err(e),
            };
            let flags = existing.as_ref().map(|e| *e.flags()).unwrap_or_default();

            if st.verbose {
                println!("add '{}'", String::from_utf8_lossy(&rel));
            }
            record_reuc_before_resolve(index, &rel);
            index.remove(&rel, None);
            let entry = IndexEntry::new(
                StatData::from_metadata(&meta),
                mode,
                oid,
                0,
                rel,
                flags,
            );
            index.insert(entry);
            Ok(true)
        }
        Err(e) if is_missing_err(&e) => {
            if st.allow_remove {
                if index.remove(&rel, None) > 0 {
                    if st.verbose {
                        println!("remove '{}'", String::from_utf8_lossy(&rel));
                    }
                    Ok(true)
                } else {
                    Ok(false)
                }
            } else {
                Err(CliError::fatal(format!(
                    "error: {}: does not exist and --remove not passed",
                    raw_path
                )))
            }
        }
        Err(e) => Err(CliError::from(e)),
    }
}

/// Applies one line of `git update-index --index-info`.
///
/// Supported formats:
/// - `<mode> SP <sha1> TAB <path>` (stage 0; mode 0 removes)
/// - `<mode> SP <type> SP <sha1> TAB <path>`
/// - `<mode> SP <sha1> SP <stage> TAB <path>`
/// - `0 TAB <path>` (removes all stages for `<path>`)
fn apply_index_info_line(
    index: &mut Index,
    line: &[u8],
    nul_terminated: bool,
) -> Result<bool, CliError> {
    if line.is_empty() {
        return Ok(false);
    }
    let tab_pos = line.iter().position(|&b| b == b'\t').ok_or_else(|| {
        CliError::fatal(format!(
            "malformed index info {}",
            String::from_utf8_lossy(line)
        ))
    })?;
    let meta_str = String::from_utf8_lossy(&line[..tab_pos]);
    let raw_path = &line[tab_pos + 1..];
    let path_bytes = if !nul_terminated && raw_path.first() == Some(&b'"') {
        let s = String::from_utf8_lossy(raw_path);
        unquote_c_style(&s)?
    } else {
        raw_path.to_vec()
    };

    let parts: Vec<&str> = meta_str.split_whitespace().collect();
    if parts.is_empty() {
        return Err(CliError::fatal(format!(
            "malformed index info {}",
            String::from_utf8_lossy(line)
        )));
    }
    let mode = parse_mode_octal(parts[0])?;

    if mode == 0 {
        let removed = index.remove(&path_bytes, None);
        return Ok(removed > 0);
    }

    validate_index_path(&path_bytes)?;

    let (oid_str, stage) = match parts.len() {
        2 => (parts[1], 0u8),
        3 => {
            // Either `<mode> <type> <sha1>` or `<mode> <sha1> <stage>`
            if let Ok(st) = parts[2].parse::<u8>() {
                if st <= 3 {
                    (parts[1], st)
                } else {
                    return Err(CliError::fatal(format!(
                        "invalid stage '{}' in index info",
                        parts[2]
                    )));
                }
            } else {
                (parts[2], 0u8)
            }
        }
        _ => {
            return Err(CliError::fatal(format!(
                "malformed index info {}",
                String::from_utf8_lossy(line)
            )));
        }
    };

    let oid = ObjectId::from_hex(oid_str)
        .map_err(|_| CliError::fatal(format!("invalid object name '{}'", oid_str)))?;
    if oid == ZERO_OID && env::var("GIT_ALLOW_NULL_SHA1").ok().as_deref() != Some("1") {
        return Err(CliError::fatal(format!(
            "cannot add {} with null sha1",
            String::from_utf8_lossy(&path_bytes)
        )));
    }

    if stage == 0 {
        clear_df_conflicts_for_file(index, &path_bytes);
        index.remove(&path_bytes, None);
    } else {
        // Adding a conflict stage removes stage 0 if present and replaces same stage.
        index.remove(&path_bytes, Some(0));
        index.remove(&path_bytes, Some(stage));
    }

    index.insert(IndexEntry::new(
        StatData::default(),
        mode,
        oid,
        stage,
        path_bytes,
        EntryFlags::new(),
    ));
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn refresh_index(
    repo: &Repo,
    wt: &Path,
    index: &mut Index,
    really: bool,
    quiet: bool,
    allow_unmerged: bool,
    ignore_missing: bool,
    ignore_submodules: bool,
) -> Result<(bool, bool), CliError> {
    let filemode = core_filemode(repo.config());
    let trustctime = core_trustctime(repo.config());
    let symlinks = core_symlinks(repo.config());
    let index_mtime = index
        .mtime_secs()
        .map(|s| (s, index.mtime_nsecs().unwrap_or(0)));

    let mut changed = false;
    let mut needs_update = false;
    let mut seen_unmerged: HashSet<Vec<u8>> = HashSet::new();

    for entry in index.entries_mut() {
        if entry.stage() != 0 {
            if seen_unmerged.insert(entry.path().to_vec()) {
                if !allow_unmerged {
                    needs_update = true;
                }
                if !quiet {
                    let disp = String::from_utf8_lossy(entry.path());
                    println!("{}: needs merge", disp);
                }
            }
            continue;
        }

        if entry.flags().skip_worktree() {
            continue;
        }
        if !really && entry.flags().assume_unchanged() {
            continue;
        }

        match check_worktree_entry(
            entry,
            wt,
            index_mtime,
            filemode,
            trustctime,
            symlinks,
            ignore_submodules,
        )? {
            WorktreeCheck::UpToDate => {}
            WorktreeCheck::StatRefreshed(new_stat) => {
                entry.set_stat(new_stat);
                changed = true;
            }
            WorktreeCheck::Missing => {
                if !ignore_missing {
                    needs_update = true;
                    if !quiet {
                        let disp = String::from_utf8_lossy(entry.path());
                        println!("{}: needs update", disp);
                    }
                }
            }
            WorktreeCheck::Modified => {
                needs_update = true;
                if !quiet {
                    let disp = String::from_utf8_lossy(entry.path());
                    println!("{}: needs update", disp);
                }
            }
        }
    }

    Ok((changed, needs_update))
}

/// Implements `git update-index --again` / `-g`: re-updates all index entries whose index state
/// differs from `HEAD`.
fn run_update_index_again(
    opts: &GlobalOpts,
    repo: &Repo,
    wt: &Path,
    index: &mut Index,
    st: &UpdateIndexState,
    again_paths: &[String],
) -> Result<bool, CliError> {
    let head_map: BTreeMap<Vec<u8>, (u32, ObjectId)> = match repo.refs().resolve("HEAD")? {
        Some(head_oid) => {
            let tree_id = peel_to_tree(repo.odb(), &head_oid)?;
            flatten_tree(repo.odb(), &tree_id)?
        }
        None => BTreeMap::new(),
    };

    let ps_opts = opts.effective_pathspec_options(None);
    let prefix_path = Path::new(repo.prefix());
    let pathspec: Option<Pathspec> = if !again_paths.is_empty() {
        Some(Pathspec::parse(again_paths, &ps_opts, prefix_path)?)
    } else if !repo.prefix().is_empty() {
        Some(Pathspec::parse(&[".".to_string()], &ps_opts, prefix_path)?)
    } else {
        None
    };

    let mut targets: Vec<Vec<u8>> = Vec::new();
    let mut seen: HashSet<Vec<u8>> = HashSet::new();
    for e in index.entries() {
        if !seen.insert(e.path().to_vec()) {
            continue;
        }
        if !matches_opt_ps(&pathspec, e.path(), false) {
            continue;
        }
        let differs = if e.stage() != 0 {
            true
        } else {
            match head_map.get(e.path()) {
                Some((hm, hoid)) => *hm != e.mode() || hoid != e.id(),
                None => true,
            }
        };
        if differs {
            targets.push(e.path().to_vec());
        }
    }

    let mut changed = false;
    let mut again_state = st.clone();
    again_state.allow_add = true;
    for rel in targets {
        let fs_path = join_wt(wt, &rel);
        let rel_str = String::from_utf8_lossy(&rel).into_owned();
        if fs::symlink_metadata(&fs_path).is_err() {
            if again_state.allow_remove {
                if index.remove(&rel, None) > 0 {
                    if again_state.verbose {
                        println!("remove '{}'", rel_str);
                    }
                    changed = true;
                }
            } else {
                return Err(CliError::fatal(format!(
                    "error: {}: does not exist and --remove not passed",
                    rel_str
                )));
            }
            continue;
        }
        if update_single_rel_path(repo, index, &again_state, rel, &rel_str)? {
            changed = true;
        }
    }
    Ok(changed)
}

/// Implements `git update-index --unresolve`: restores conflict stages from the `REUC` extension.
fn run_update_index_unresolve(
    repo: &Repo,
    index: &mut Index,
    paths: &[String],
) -> Result<bool, CliError> {
    let mut reuc = parse_reuc_extension(index);
    if reuc.is_empty() {
        return Ok(false);
    }

    let filter: Option<HashSet<Vec<u8>>> = if paths.is_empty() {
        None
    } else {
        let mut set = HashSet::new();
        for p in paths {
            set.insert(normalize_cli_path(repo, p, true)?);
        }
        Some(set)
    };

    let mut remaining = Vec::new();
    let mut changed = false;
    for r in reuc.drain(..) {
        let matched = match &filter {
            None => true,
            Some(set) => set.contains(&r.path),
        };
        if matched {
            index.remove(&r.path, None);
            for stage_idx in 0..3 {
                if r.modes[stage_idx] != 0 {
                    if let Some(oid) = r.oids[stage_idx] {
                        index.insert(IndexEntry::new(
                            StatData::default(),
                            r.modes[stage_idx],
                            oid,
                            (stage_idx + 1) as u8,
                            r.path.clone(),
                            EntryFlags::new(),
                        ));
                    }
                }
            }
            changed = true;
        } else {
            remaining.push(r);
        }
    }

    if changed {
        set_reuc_extension(index, &remaining);
    }
    Ok(changed)
}

fn flatten_tree(odb: &Odb, tree_id: &ObjectId) -> Result<BTreeMap<Vec<u8>, (u32, ObjectId)>, CliError> {
    let mut out = BTreeMap::new();
    flatten_tree_rec(odb, tree_id, b"", &mut out)?;
    Ok(out)
}

fn flatten_tree_rec(
    odb: &Odb,
    tree_id: &ObjectId,
    prefix: &[u8],
    out: &mut BTreeMap<Vec<u8>, (u32, ObjectId)>,
) -> Result<(), CliError> {
    let obj = repo_read_object(odb, tree_id)?;
    if obj.kind() != ObjectKind::Tree {
        return Err(CliError::fatal(format!("{} is not a tree", tree_id)));
    }
    let tree = Tree::parse(obj.data())?;
    for entry in tree.entries() {
        let mut full = Vec::with_capacity(prefix.len() + 1 + entry.name().len());
        if !prefix.is_empty() {
            full.extend_from_slice(prefix);
            full.push(b'/');
        }
        full.extend_from_slice(entry.name());
        if entry.mode() == FileMode::Tree {
            flatten_tree_rec(odb, entry.id(), &full, out)?;
        } else {
            out.insert(full, (entry.mode().to_octal(), *entry.id()));
        }
    }
    Ok(())
}

fn repo_read_object(odb: &Odb, id: &ObjectId) -> Result<rgit_odb_pack::ObjectData, CliError> {
    odb.read(id)?
        .ok_or_else(|| CliError::fatal(format!("object {} not found", id)))
}

// ============================================================================
// 2. `git read-tree`
// ============================================================================

const READ_TREE_USAGE: &str = "usage: git read-tree [(-m [--trivial] [--aggressive] | --reset | --prefix=<prefix>) [-u | -i]] [--index-output=<file>] [--no-sparse-checkout] (--empty | <tree-ish1> [<tree-ish2> [<tree-ish3>]])";

fn check_no_null_sha1_in_tree(odb: &Odb, tree_id: &ObjectId) -> Result<(), CliError> {
    if env::var("GIT_ALLOW_NULL_SHA1").ok().as_deref() == Some("1") {
        return Ok(());
    }
    let map = flatten_tree(odb, tree_id)?;
    for (path, (_, oid)) in map {
        if oid == ZERO_OID {
            return Err(CliError::fatal(format!(
                "corrupt tree: null sha1 for '{}'",
                String::from_utf8_lossy(&path)
            )));
        }
    }
    Ok(())
}

fn cmd_read_tree(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut merge = false;
    let mut update_worktree = false;
    let mut index_only = false;
    let mut reset = false;
    let mut empty = false;
    let mut trivial = false;
    let mut aggressive = false;
    let mut dry_run = false;
    let mut prefix: Option<String> = None;
    let mut index_output: Option<PathBuf> = None;
    let mut exclude_per_dir: Option<String> = None;
    let mut tree_args: Vec<String> = Vec::new();
    let mut end_of_opts = false;

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if !end_of_opts && arg == "--" {
            end_of_opts = true;
            i += 1;
            continue;
        }
        if !end_of_opts && arg.starts_with('-') && arg.len() > 1 {
            match arg.as_str() {
                "-h" | "--help" => return Err(CliError::usage(READ_TREE_USAGE)),
                "-m" => merge = true,
                "-u" => update_worktree = true,
                "-i" => index_only = true,
                "-n" | "--dry-run" => dry_run = true,
                "-v" | "--verbose" | "-q" | "--quiet" | "--no-sparse-checkout"
                | "--debug-unpack" | "--recurse-submodules" | "--no-recurse-submodules" => {}
                "--reset" => reset = true,
                "--empty" => empty = true,
                "--trivial" => trivial = true,
                "--aggressive" => aggressive = true,
                "--prefix" => {
                    let val = args
                        .get(i + 1)
                        .ok_or_else(|| CliError::usage("option '--prefix' requires a value"))?;
                    i += 1;
                    prefix = Some(val.clone());
                }
                "--index-output" => {
                    let val = args.get(i + 1).ok_or_else(|| {
                        CliError::usage("option '--index-output' requires a value")
                    })?;
                    i += 1;
                    index_output = Some(PathBuf::from(val));
                }
                "--exclude-per-directory" => {
                    let val = args.get(i + 1).ok_or_else(|| {
                        CliError::usage("option '--exclude-per-directory' requires a value")
                    })?;
                    i += 1;
                    exclude_per_dir = Some(val.clone());
                }
                s if s.starts_with("--prefix=") => {
                    prefix = Some(s["--prefix=".len()..].to_string());
                }
                s if s.starts_with("--index-output=") => {
                    index_output = Some(PathBuf::from(&s["--index-output=".len()..]));
                }
                s if s.starts_with("--exclude-per-directory=") => {
                    exclude_per_dir = Some(s["--exclude-per-directory=".len()..].to_string());
                }
                s if !s.starts_with("--") && s.len() > 2 => {
                    // Combined short flags like `-mu`, `-um`, `-mi`, `-mun`, `-im`
                    for ch in s[1..].chars() {
                        match ch {
                            'm' => merge = true,
                            'u' => update_worktree = true,
                            'i' => index_only = true,
                            'n' => dry_run = true,
                            'v' | 'q' => {}
                            other => {
                                return Err(CliError::usage(format!(
                                    "error: unknown switch `{}`\n{}",
                                    other, READ_TREE_USAGE
                                )));
                            }
                        }
                    }
                }
                other => {
                    return Err(CliError::usage(format!(
                        "error: unknown option `{}`\n{}",
                        other.trim_start_matches('-'),
                        READ_TREE_USAGE
                    )));
                }
            }
            i += 1;
            continue;
        }
        tree_args.push(arg.clone());
        i += 1;
    }

    // Validate option combinations before opening/reading the index.
    if merge && reset {
        return Err(CliError::usage(
            "which one? -m, --reset, or --prefix?",
        ));
    }
    if prefix.is_some() && (merge || reset) {
        return Err(CliError::usage(
            "which one? -m, --reset, or --prefix?",
        ));
    }
    if let Some(ref p) = prefix {
        if p.starts_with('/') {
            return Err(CliError::fatal(format!(
                "invalid prefix '{}' (must not start with '/')",
                p
            )));
        }
        if !p.is_empty() && !p.ends_with('/') {
            return Err(CliError::fatal(format!(
                "invalid prefix '{}' (must end with '/')",
                p
            )));
        }
        // Validate prefix path components.
        if !p.is_empty() {
            for comp in p.trim_end_matches('/').split('/') {
                if comp.is_empty() || comp == "." || comp == ".." || comp.eq_ignore_ascii_case(".git") {
                    return Err(CliError::fatal(format!("invalid prefix '{}'", p)));
                }
            }
        }
    }
    if update_worktree && index_only {
        return Err(CliError::usage("-u and -i are incompatible"));
    }
    if update_worktree && !merge && !reset && prefix.is_none() {
        return Err(CliError::usage(
            "You need to specify -m, --reset, or --prefix with -u",
        ));
    }
    if empty && !tree_args.is_empty() {
        return Err(CliError::usage(
            "passing trees as arguments contradicts --empty",
        ));
    }
    if !empty && tree_args.is_empty() && !merge && !reset && prefix.is_none() {
        // Legacy `git read-tree` with no trees empties the index if no options, or fails?
        // Upstream Git 2.39.5 requires `--empty` or at least one tree-ish.
        return Err(CliError::usage(READ_TREE_USAGE));
    }
    if (trivial || aggressive) && !merge {
        return Err(CliError::usage(
            "--trivial and --aggressive require -m",
        ));
    }
    if exclude_per_dir.is_some() && !update_worktree {
        return Err(CliError::usage(
            "--exclude-per-directory requires -u",
        ));
    }

    let repo = Repo::open(opts)?;
    let (mut index, _existed) = load_index_at(repo.index_path(), repo.config())?;

    // Resolve all tree-ishes first.
    let mut tree_ids = Vec::with_capacity(tree_args.len());
    for arg in &tree_args {
        let oid = resolve_rev_with_index(&repo, Some(&index), arg)?;
        let tid = peel_to_tree(repo.odb(), &oid)?;
        check_no_null_sha1_in_tree(repo.odb(), &tid)?;
        tree_ids.push(tid);
    }

    // Handle `--empty`
    if empty {
        let rt_opts = ReadTreeOptions {
            merge: false,
            reset: false,
            aggressive: false,
            prefix: prefix.clone(),
            update_worktree: false,
            trees: Vec::new(),
        };
        index.read_tree(repo.odb(), &rt_opts).map_err(CliError::from)?;
    } else if !merge && !reset && prefix.is_none() && tree_ids.len() > 1 {
        // Multi-tree overlay without `-m` (`t1008-read-tree-overlay.sh`):
        // read trees sequentially, later trees overwrite earlier entries with D/F replacement.
        index.entries_mut().clear();
        index.set_cache_tree(None);
        for tid in &tree_ids {
            let flat = flatten_tree(repo.odb(), tid)?;
            for (path, (mode, oid)) in flat {
                clear_df_conflicts_for_file(&mut index, &path);
                index.remove(&path, None);
                index.insert(IndexEntry::new(
                    StatData::default(),
                    mode,
                    oid,
                    0,
                    path,
                    EntryFlags::new(),
                ));
            }
        }
    } else if merge && tree_ids.len() >= 4 {
        // Multi-base 3-way merge: `read-tree -m <base1> ... <baseK> <A> <B>` (`t1000` test 16).
        if tree_ids.len() > 8 {
            return Err(CliError::fatal(format!(
                "I cannot read more than 8 trees ({} given)",
                tree_ids.len()
            )));
        }
        let mut candidate = index.clone();
        read_tree_multi_base(&repo, &mut candidate, &tree_ids, reset)?;
        if trivial && candidate.has_conflicts() {
            return Err(CliError::fail("trivial merge failed"));
        }
        if !index_only && !reset {
            if let Some(wt) = repo.paths().work_tree() {
                check_read_tree_worktree_uptodate(&repo, wt, &index, &candidate)?;
                if update_worktree {
                    check_read_tree_worktree_safety(
                        &repo,
                        wt,
                        &index,
                        &candidate,
                        reset,
                        exclude_per_dir.as_deref(),
                    )?;
                }
            }
        }
        if dry_run {
            return Ok(0);
        }
        index = candidate;
    } else {
        // 1-, 2-, or 3-way read-tree (or --prefix).
        if (merge || reset) && tree_ids.len() > 3 {
            return Err(CliError::fatal(format!(
                "I cannot read more than 3 trees ({} given)",
                tree_ids.len()
            )));
        }

        // If `--exclude-per-directory` is provided with `-u`, remove ignored untracked files that
        // would obstruct new/updated files before calling `read_tree_into_worktree`.
        let mut candidate_index = index.clone();
        let rt_opts = ReadTreeOptions {
            merge,
            reset,
            aggressive,
            prefix: prefix.clone(),
            update_worktree: update_worktree && !dry_run,
            trees: tree_ids.clone(),
        };

        if dry_run {
            // Simulate index merge and, if `-u`, verify worktree safety without mutating disk.
            let dry_opts = ReadTreeOptions {
                update_worktree: false,
                ..rt_opts.clone()
            };
            candidate_index
                .read_tree(repo.odb(), &dry_opts)
                .map_err(CliError::from)?;
            if trivial && candidate_index.has_conflicts() {
                return Err(CliError::fail("trivial merge failed"));
            }
            if update_worktree {
                let wt = repo.work_tree()?;
                check_read_tree_worktree_safety(
                    &repo,
                    wt,
                    &index,
                    &candidate_index,
                    reset,
                    exclude_per_dir.as_deref(),
                )?;
            } else if merge && !index_only && !reset && tree_ids.len() >= 2 {
                if let Some(wt) = repo.paths().work_tree() {
                    check_read_tree_worktree_uptodate(&repo, wt, &index, &candidate_index)?;
                }
            }
            return Ok(0);
        }

        if update_worktree && !index_only {
            // First test index merge & trivial check on candidate so we never touch worktree on failure.
            let dry_opts = ReadTreeOptions {
                update_worktree: false,
                ..rt_opts.clone()
            };
            let mut probe_idx = index.clone();
            probe_idx
                .read_tree(repo.odb(), &dry_opts)
                .map_err(CliError::from)?;
            if trivial && probe_idx.has_conflicts() {
                return Err(CliError::fail("trivial merge failed"));
            }

            // If `--exclude-per-directory` is set, remove ignored untracked files that would
            // otherwise be reported as obstructing untracked files by `read_tree_into_worktree`.
            if let Some(ref epd) = exclude_per_dir {
                let wt = repo.work_tree()?;
                remove_obstructing_ignored_files(wt, &index, &probe_idx, epd)?;
            }

            read_tree_into_worktree(repo.paths(), repo.odb(), &mut index, &rt_opts)
                .map_err(CliError::from)?;
        } else {
            // Index-only or non-`-u` read-tree.
            // When `-m` is used WITHOUT `-i` and WITHOUT `--reset` on >= 2 trees in a repo with a
            // worktree, Git still verifies that modified/deleted/conflicted old stage-0 entries are
            // up-to-date in the worktree (`verify_uptodate`, tested by `t1000`).
            let mut probe_idx = index.clone();
            probe_idx
                .read_tree(repo.odb(), &rt_opts)
                .map_err(CliError::from)?;
            if trivial && probe_idx.has_conflicts() {
                return Err(CliError::fail("trivial merge failed"));
            }
            if merge && !index_only && !reset && tree_ids.len() >= 2 {
                if let Some(wt) = repo.paths().work_tree() {
                    check_read_tree_worktree_uptodate(&repo, wt, &index, &probe_idx)?;
                }
            }
            index = probe_idx;
        }
    }

    // Write output index.
    let out_path = match index_output {
        Some(p) => {
            if p.is_absolute() {
                p
            } else {
                repo.cwd().join(p)
            }
        }
        None => repo.index_path().to_path_buf(),
    };
    let write_opts = IndexWriteOptions {
        force: true,
        drop_cache_tree: false,
        preserve_unknown_extensions: true,
    };
    save_index(&mut index, &out_path, &write_opts, None)?;
    Ok(0)
}

/// Builds an [`IgnoreStack`] rooted at `wt` loading all `<exclude_file>` files along the
/// ancestor chain of `rel_path`.
fn ignore_stack_with_per_dir(wt: &Path, rel_path: &[u8], exclude_file: &str) -> IgnoreStack {
    let mut stack = IgnoreStack::new();
    let root_ex = wt.join(exclude_file);
    if root_ex.is_file() {
        let _ = stack.add_file(Path::new(""), &root_ex);
    }
    let rel_str = String::from_utf8_lossy(rel_path);
    let mut cur_rel = PathBuf::new();
    let parts: Vec<&str> = rel_str.split('/').collect();
    if parts.len() > 1 {
        for part in &parts[..parts.len() - 1] {
            cur_rel.push(part);
            let ex = wt.join(&cur_rel).join(exclude_file);
            if ex.is_file() {
                let _ = stack.add_file(&cur_rel, &ex);
            }
        }
    }
    stack
}

/// Removes untracked files matched by `exclude_per_dir` that obstruct paths being added or
/// replaced by `next_index` during `read-tree -u --exclude-per-directory=<file>`.
fn remove_obstructing_ignored_files(
    wt: &Path,
    old_index: &Index,
    next_index: &Index,
    exclude_file: &str,
) -> Result<(), CliError> {
    let old_set: HashSet<&[u8]> = old_index.entries().iter().map(|e| e.path()).collect();
    for e in next_index.entries() {
        if e.stage() != 0 {
            continue;
        }
        let rel = e.path();
        if old_set.contains(rel) {
            continue;
        }
        let fs_path = join_wt(wt, rel);
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if !meta.is_dir() {
                let stack = ignore_stack_with_per_dir(wt, rel, exclude_file);
                if stack.check_with_parents(rel, false) == MatchResult::Ignored {
                    let _ = fs::remove_file(&fs_path);
                }
            }
        }
        // Also check ancestor file obstructing directory creation (e.g. ignored file `a` when
        // creating `a/b`).
        let mut pos = 0;
        while pos < rel.len() {
            if rel[pos] == b'/' {
                let anc = &rel[..pos];
                if !old_set.contains(anc) {
                    let anc_fs = join_wt(wt, anc);
                    if let Ok(meta) = fs::symlink_metadata(&anc_fs) {
                        if !meta.is_dir() {
                            let stack = ignore_stack_with_per_dir(wt, anc, exclude_file);
                            if stack.check_with_parents(anc, false) == MatchResult::Ignored {
                                let _ = fs::remove_file(&anc_fs);
                            }
                        }
                    }
                }
            }
            pos += 1;
        }
    }
    Ok(())
}

/// Performs a multi-base 3-way index merge `read-tree -m <O1> <O2>... <A> <B>` (`tree_ids.len() >= 4`).
fn read_tree_multi_base(
    repo: &Repo,
    index: &mut Index,
    tree_ids: &[ObjectId],
    reset: bool,
) -> Result<(), CliError> {
    let n = tree_ids.len();
    let mut base_maps = Vec::with_capacity(n - 2);
    for tid in &tree_ids[..n - 2] {
        base_maps.push(flatten_tree(repo.odb(), tid)?);
    }
    let head_map = flatten_tree(repo.odb(), &tree_ids[n - 2])?;
    let remote_map = flatten_tree(repo.odb(), &tree_ids[n - 1])?;

    let old_stage0: HashMap<Vec<u8>, IndexEntry> = index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| (e.path().to_vec(), e.clone()))
        .collect();

    let mut all_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    for p in old_stage0.keys() {
        all_paths.insert(p.clone());
    }
    for m in &base_maps {
        for p in m.keys() {
            all_paths.insert(p.clone());
        }
    }
    for p in head_map.keys() {
        all_paths.insert(p.clone());
    }
    for p in remote_map.keys() {
        all_paths.insert(p.clone());
    }

    let mut new_entries: Vec<IndexEntry> = Vec::new();
    for path in all_paths {
        let idx = old_stage0.get(&path);
        let idx_pair = idx.map(|e| (e.mode(), *e.id()));
        let a = head_map.get(&path).copied();
        let b = remote_map.get(&path).copied();
        let any_base_eq_a = base_maps.iter().any(|m| m.get(&path).copied() == a);
        let any_base_eq_b = base_maps.iter().any(|m| m.get(&path).copied() == b);
        let any_base_present = base_maps.iter().any(|m| m.contains_key(&path));

        if a == b {
            if let Some((m, oid)) = a {
                if let Some(old_e) = idx {
                    if !reset && (old_e.mode(), *old_e.id()) != (m, oid) {
                        return Err(CliError::fatal(format!(
                            "Entry '{}' would be overwritten by merge. Cannot merge.",
                            String::from_utf8_lossy(&path)
                        )));
                    }
                    if (old_e.mode(), *old_e.id()) == (m, oid) {
                        new_entries.push(old_e.clone());
                        continue;
                    }
                }
                new_entries.push(IndexEntry::new(
                    StatData::default(),
                    m,
                    oid,
                    0,
                    path,
                    EntryFlags::new(),
                ));
            } else if let Some(old_e) = idx {
                if !any_base_present {
                    new_entries.push(old_e.clone());
                } else if !reset {
                    return Err(CliError::fatal(format!(
                        "Entry '{}' would be overwritten by merge. Cannot merge.",
                        String::from_utf8_lossy(&path)
                    )));
                }
            }
        } else if any_base_eq_a && !any_base_eq_b {
            if let Some(old_e) = idx {
                let pair = (old_e.mode(), *old_e.id());
                if !reset && Some(pair) != a && Some(pair) != b {
                    return Err(CliError::fatal(format!(
                        "Entry '{}' would be overwritten by merge. Cannot merge.",
                        String::from_utf8_lossy(&path)
                    )));
                }
                if Some(pair) == b {
                    new_entries.push(old_e.clone());
                    continue;
                }
            }
            if let Some((m, oid)) = b {
                new_entries.push(IndexEntry::new(
                    StatData::default(),
                    m,
                    oid,
                    0,
                    path,
                    EntryFlags::new(),
                ));
            }
        } else if !any_base_eq_a && any_base_eq_b {
            if let Some(old_e) = idx {
                let pair = (old_e.mode(), *old_e.id());
                if !reset && Some(pair) != a {
                    return Err(CliError::fatal(format!(
                        "Entry '{}' would be overwritten by merge. Cannot merge.",
                        String::from_utf8_lossy(&path)
                    )));
                }
                if Some(pair) == a {
                    new_entries.push(old_e.clone());
                    continue;
                }
            }
            if let Some((m, oid)) = a {
                new_entries.push(IndexEntry::new(
                    StatData::default(),
                    m,
                    oid,
                    0,
                    path,
                    EntryFlags::new(),
                ));
            }
        } else {
            // Conflict: either `any_base_eq_a && any_base_eq_b` (no stage 1) or neither matches.
            if idx.is_some() {
                if !reset && idx_pair != a {
                    return Err(CliError::fatal(format!(
                        "Entry '{}' would be overwritten by merge. Cannot merge.",
                        String::from_utf8_lossy(&path)
                    )));
                }
            }
            if !(any_base_eq_a && any_base_eq_b) {
                if let Some((m, oid)) = base_maps.iter().find_map(|m| m.get(&path).copied()) {
                    new_entries.push(IndexEntry::new(
                        StatData::default(),
                        m,
                        oid,
                        1,
                        path.clone(),
                        EntryFlags::new(),
                    ));
                }
            }
            if let Some((m, oid)) = a {
                new_entries.push(IndexEntry::new(
                    StatData::default(),
                    m,
                    oid,
                    2,
                    path.clone(),
                    EntryFlags::new(),
                ));
            }
            if let Some((m, oid)) = b {
                new_entries.push(IndexEntry::new(
                    StatData::default(),
                    m,
                    oid,
                    3,
                    path,
                    EntryFlags::new(),
                ));
            }
        }
    }

    index.entries_mut().clear();
    index.set_cache_tree(None);
    for e in new_entries {
        index.insert(e);
    }
    Ok(())
}

/// Verifies that every old stage-0 entry that is modified, deleted, or turned into unmerged
/// stages in `next_index` is up-to-date with the worktree (`verify_uptodate` in Git's
/// `unpack-trees.c`, required even when `-m` is invoked without `-u`).
fn check_read_tree_worktree_uptodate(
    repo: &Repo,
    wt: &Path,
    old_index: &Index,
    next_index: &Index,
) -> Result<(), CliError> {
    let filemode = core_filemode(repo.config());
    let trustctime = core_trustctime(repo.config());
    let symlinks = core_symlinks(repo.config());
    let index_mtime = old_index
        .mtime_secs()
        .map(|s| (s, old_index.mtime_nsecs().unwrap_or(0)));

    let new_map: HashMap<&[u8], &IndexEntry> = next_index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| (e.path(), e))
        .collect();

    for old_e in old_index.entries() {
        if old_e.stage() != 0 {
            continue;
        }
        let path = old_e.path();
        let unchanged = new_map
            .get(path)
            .map_or(false, |ne| ne.id() == old_e.id() && ne.mode() == old_e.mode());
        if !unchanged {
            if matches!(
                check_worktree_entry(old_e, wt, index_mtime, filemode, trustctime, symlinks, false)?,
                WorktreeCheck::Modified
            ) {
                return Err(CliError::fatal(format!(
                    "Entry '{}' not uptodate. Cannot merge.",
                    String::from_utf8_lossy(path)
                )));
            }
        }
    }
    Ok(())
}

/// Verifies worktree safety for `read-tree -u -n` (dry-run) without modifying disk.
fn check_read_tree_worktree_safety(
    repo: &Repo,
    wt: &Path,
    old_index: &Index,
    next_index: &Index,
    reset: bool,
    exclude_file: Option<&str>,
) -> Result<(), CliError> {
    if reset {
        return Ok(());
    }
    let filemode = core_filemode(repo.config());
    let trustctime = core_trustctime(repo.config());
    let symlinks = core_symlinks(repo.config());
    let index_mtime = old_index
        .mtime_secs()
        .map(|s| (s, old_index.mtime_nsecs().unwrap_or(0)));

    let old_map: HashMap<&[u8], &IndexEntry> = old_index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| (e.path(), e))
        .collect();
    let new_map: HashMap<&[u8], &IndexEntry> = next_index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| (e.path(), e))
        .collect();

    // Check modified tracked files that are being updated or removed.
    for (&path, &old_e) in &old_map {
        let unchanged = new_map
            .get(path)
            .map_or(false, |ne| ne.id() == old_e.id() && ne.mode() == old_e.mode());
        if !unchanged {
            if matches!(
                check_worktree_entry(old_e, wt, index_mtime, filemode, trustctime, symlinks, false)?,
                WorktreeCheck::Modified
            ) {
                return Err(CliError::fatal(format!(
                    "Entry '{}' not uptodate. Cannot merge.",
                    String::from_utf8_lossy(path)
                )));
            }
        }
    }

    // Check untracked files that would be overwritten.
    for (&path, _) in &new_map {
        if old_map.contains_key(path) {
            continue;
        }
        let fs_path = join_wt(wt, path);
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if !meta.is_dir() {
                let ignored = exclude_file.map_or(false, |ef| {
                    ignore_stack_with_per_dir(wt, path, ef).check_with_parents(path, false)
                        == MatchResult::Ignored
                });
                if !ignored {
                    return Err(CliError::fatal(format!(
                        "Untracked working tree file '{}' would be overwritten by merge.",
                        String::from_utf8_lossy(path)
                    )));
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// 3. `git ls-files`
// ============================================================================

const LS_FILES_USAGE: &str = "usage: git ls-files [<options>] [<file>...]";

#[derive(Clone, Debug, Default)]
struct LsFilesOpts {
    show_cached: bool,
    show_deleted: bool,
    show_modified: bool,
    show_others: bool,
    show_ignored: bool,
    show_stage: bool,
    show_unmerged: bool,
    show_killed: bool,
    show_resolve_undo: bool,
    directory: bool,
    no_empty_directory: bool,
    error_unmatch: bool,
    full_name: bool,
    nul_terminated: bool,
    deduplicate: bool,
    debug: bool,
    eol: bool,
    sparse: bool,
    tag_mode: Option<TagMode>,
    abbrev: Option<usize>,
    with_tree: Option<String>,
    format: Option<String>,
    excludes: Vec<String>,
    exclude_from: Vec<PathBuf>,
    exclude_per_directory: Vec<String>,
    exclude_standard: bool,
    pathspecs: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TagMode {
    T,
    V,
    F,
}

fn cmd_ls_files(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut ls = LsFilesOpts::default();
    let mut end_of_opts = false;
    let mut i = 0;

    while i < args.len() {
        let arg = &args[i];
        if !end_of_opts && arg == "--" {
            end_of_opts = true;
            i += 1;
            continue;
        }
        if !end_of_opts && arg.starts_with('-') && arg.len() > 1 {
            match arg.as_str() {
                "-h" | "--help" => return Err(CliError::usage(LS_FILES_USAGE)),
                "-c" | "--cached" => ls.show_cached = true,
                "-d" | "--deleted" => ls.show_deleted = true,
                "-m" | "--modified" => ls.show_modified = true,
                "-o" | "--others" => ls.show_others = true,
                "-i" | "--ignored" => ls.show_ignored = true,
                "-s" | "--stage" => ls.show_stage = true,
                "-u" | "--unmerged" => {
                    ls.show_unmerged = true;
                    ls.show_stage = true;
                }
                "-k" | "--killed" => ls.show_killed = true,
                "--resolve-undo" => ls.show_resolve_undo = true,
                "--directory" => ls.directory = true,
                "--no-empty-directory" => ls.no_empty_directory = true,
                "--error-unmatch" => ls.error_unmatch = true,
                "--full-name" => ls.full_name = true,
                "--no-full-name" => ls.full_name = false,
                "-z" => ls.nul_terminated = true,
                "--deduplicate" => ls.deduplicate = true,
                "--debug" => ls.debug = true,
                "--eol" => ls.eol = true,
                "--sparse" => ls.sparse = true,
                "--exclude-standard" => ls.exclude_standard = true,
                "-t" => ls.tag_mode = Some(TagMode::T),
                "-v" => ls.tag_mode = Some(TagMode::V),
                "-f" => ls.tag_mode = Some(TagMode::F),
                "--abbrev" => ls.abbrev = Some(7),
                "--no-abbrev" => ls.abbrev = Some(40),
                "-x" | "--exclude" => {
                    let val = args
                        .get(i + 1)
                        .ok_or_else(|| CliError::usage("option '--exclude' requires a value"))?;
                    i += 1;
                    ls.excludes.push(val.clone());
                }
                "-X" | "--exclude-from" => {
                    let val = args.get(i + 1).ok_or_else(|| {
                        CliError::usage("option '--exclude-from' requires a value")
                    })?;
                    i += 1;
                    ls.exclude_from.push(PathBuf::from(val));
                }
                "--exclude-per-directory" => {
                    let val = args.get(i + 1).ok_or_else(|| {
                        CliError::usage("option '--exclude-per-directory' requires a value")
                    })?;
                    i += 1;
                    ls.exclude_per_directory.push(val.clone());
                }
                "--with-tree" => {
                    let val = args.get(i + 1).ok_or_else(|| {
                        CliError::usage("option '--with-tree' requires a value")
                    })?;
                    i += 1;
                    ls.with_tree = Some(val.clone());
                }
                "--format" => {
                    let val = args
                        .get(i + 1)
                        .ok_or_else(|| CliError::usage("option '--format' requires a value"))?;
                    i += 1;
                    ls.format = Some(val.clone());
                }
                "--recurse-submodules" | "--no-recurse-submodules" => {}
                s if s.starts_with("--exclude=") => {
                    ls.excludes.push(s["--exclude=".len()..].to_string());
                }
                s if s.starts_with("-x") && s.len() > 2 => {
                    ls.excludes.push(s[2..].to_string());
                }
                s if s.starts_with("--exclude-from=") => {
                    ls.exclude_from
                        .push(PathBuf::from(&s["--exclude-from=".len()..]));
                }
                s if s.starts_with("-X") && s.len() > 2 => {
                    ls.exclude_from.push(PathBuf::from(&s[2..]));
                }
                s if s.starts_with("--exclude-per-directory=") => {
                    ls.exclude_per_directory
                        .push(s["--exclude-per-directory=".len()..].to_string());
                }
                s if s.starts_with("--with-tree=") => {
                    ls.with_tree = Some(s["--with-tree=".len()..].to_string());
                }
                s if s.starts_with("--format=") => {
                    ls.format = Some(s["--format=".len()..].to_string());
                }
                s if s.starts_with("--abbrev=") => {
                    let val = &s["--abbrev=".len()..];
                    let n: usize = val.parse().map_err(|_| {
                        CliError::usage(format!("invalid --abbrev value '{}'", val))
                    })?;
                    ls.abbrev = Some(n);
                }
                s if !s.starts_with("--") && s.len() > 2 => {
                    // Combined short flags like `-co`, `-oi`, `-su`, `-cz`, `-td`, `-mo`, etc.
                    let chars: Vec<char> = s[1..].chars().collect();
                    let mut k = 0;
                    while k < chars.len() {
                        match chars[k] {
                            'c' => ls.show_cached = true,
                            'd' => ls.show_deleted = true,
                            'm' => ls.show_modified = true,
                            'o' => ls.show_others = true,
                            'i' => ls.show_ignored = true,
                            's' => ls.show_stage = true,
                            'u' => {
                                ls.show_unmerged = true;
                                ls.show_stage = true;
                            }
                            'k' => ls.show_killed = true,
                            'z' => ls.nul_terminated = true,
                            't' => ls.tag_mode = Some(TagMode::T),
                            'v' => ls.tag_mode = Some(TagMode::V),
                            'f' => ls.tag_mode = Some(TagMode::F),
                            'x' => {
                                let rest: String = chars[k + 1..].iter().collect();
                                if !rest.is_empty() {
                                    ls.excludes.push(rest);
                                } else {
                                    let val = args.get(i + 1).ok_or_else(|| {
                                        CliError::usage("option '-x' requires a value")
                                    })?;
                                    i += 1;
                                    ls.excludes.push(val.clone());
                                }
                                break;
                            }
                            'X' => {
                                let rest: String = chars[k + 1..].iter().collect();
                                if !rest.is_empty() {
                                    ls.exclude_from.push(PathBuf::from(rest));
                                } else {
                                    let val = args.get(i + 1).ok_or_else(|| {
                                        CliError::usage("option '-X' requires a value")
                                    })?;
                                    i += 1;
                                    ls.exclude_from.push(PathBuf::from(val));
                                }
                                break;
                            }
                            other => {
                                return Err(CliError::usage(format!(
                                    "error: unknown switch `{}`\n{}",
                                    other, LS_FILES_USAGE
                                )));
                            }
                        }
                        k += 1;
                    }
                }
                other => {
                    return Err(CliError::usage(format!(
                        "error: unknown option `{}`\n{}",
                        other.trim_start_matches('-'),
                        LS_FILES_USAGE
                    )));
                }
            }
            i += 1;
            continue;
        }
        ls.pathspecs.push(arg.clone());
        i += 1;
    }

    // Validate option incompatibilities BEFORE touching the index (`t3013`, `t3001`, etc.).
    if ls.format.is_some() {
        if ls.show_stage
            || ls.show_others
            || ls.show_killed
            || ls.tag_mode.is_some()
            || ls.show_resolve_undo
            || ls.deduplicate
            || ls.eol
        {
            return Err(CliError::usage(
                "cannot use --format with -s, -o, -k, -t, -v, -f, --resolve-undo, --deduplicate, or --eol",
            ));
        }
    }

    if ls.show_ignored
        && ls.excludes.is_empty()
        && ls.exclude_from.is_empty()
        && ls.exclude_per_directory.is_empty()
        && !ls.exclude_standard
    {
        return Err(CliError::usage(
            "ls-files --ignored needs some exclude pattern",
        ));
    }

    if ls.show_unmerged {
        // `--unmerged` implies `--cached` in upstream Git when filtering unmerged entries.
        ls.show_cached = true;
    }

    if !ls.show_cached
        && !ls.show_deleted
        && !ls.show_modified
        && !ls.show_others
        && !ls.show_killed
        && !ls.show_unmerged
        && !ls.show_resolve_undo
    {
        ls.show_cached = true;
    }

    let repo = Repo::open(opts)?;
    let (mut index, _existed) = load_index_at(repo.index_path(), repo.config())?;

    // Handle `--with-tree=<tree-ish>`: overlay entries from `<tree-ish>` that aren't in index.
    if let Some(ref tree_spec) = ls.with_tree {
        let oid = resolve_rev_with_index(&repo, Some(&index), tree_spec)?;
        let tid = peel_to_tree(repo.odb(), &oid)?;
        let flat = flatten_tree(repo.odb(), &tid)?;
        let existing: HashSet<Vec<u8>> = index.entries().iter().map(|e| e.path().to_vec()).collect();
        for (path, (mode, boid)) in flat {
            if !existing.contains(&path) {
                index.insert(IndexEntry::new(
                    StatData::default(),
                    mode,
                    boid,
                    0,
                    path,
                    EntryFlags::new(),
                ));
            }
        }
    }

    // Build pathspecs: one combined pathspec plus individual pathspecs for `--error-unmatch`.
    let ps_opts = opts.effective_pathspec_options(None);
    let prefix_path = Path::new(repo.prefix());
    let preprocessed_specs: Vec<String> = ls
        .pathspecs
        .iter()
        .map(|raw| preprocess_ls_pathspec(&repo, raw))
        .collect::<Result<Vec<_>, _>>()?;
    let pathspec: Option<Pathspec> = if preprocessed_specs.is_empty() {
        // When invoked inside a subdirectory with no explicit pathspecs, upstream `git ls-files`
        // scopes output to files under `repo.prefix()`!
        if !repo.prefix().is_empty() {
            Some(Pathspec::parse(&[".".to_string()], &ps_opts, prefix_path)?)
        } else {
            None
        }
    } else {
        Some(Pathspec::parse(&preprocessed_specs, &ps_opts, prefix_path)?)
    };

    let mut per_arg_specs: Vec<(String, Pathspec, bool)> = Vec::new();
    if ls.error_unmatch {
        for (raw, pre) in ls.pathspecs.iter().zip(preprocessed_specs.iter()) {
            let sp = Pathspec::parse(&[pre.clone()], &ps_opts, prefix_path)?;
            per_arg_specs.push((raw.clone(), sp, false));
        }
    }

    // Build layered ignore stacks following Git's `dir.c` precedence (`EXC_CMDL` > `EXC_DIRS` > `EXC_FILE`):
    // - `cmdl_ignore`: `--exclude` / `-x` (highest precedence, overrides per-dir `.gitignore`)
    // - `file_ignore`: `--exclude-standard` (`core.excludesfile` + `.git/info/exclude`) and `--exclude-from` / `-X`
    //   (lowest precedence; per-dir `--exclude-per-directory` / `.gitignore` rules are pushed on top during walk).
    let mut cmdl_ignore = IgnoreStack::new();
    if !ls.excludes.is_empty() {
        let joined = ls.excludes.join("\n") + "\n";
        cmdl_ignore.add_rules(Path::new(""), &joined);
    }

    let mut base_ignore = if ls.exclude_standard {
        IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?
    } else {
        IgnoreStack::new()
    };
    let mut per_dir_files: Vec<String> = Vec::new();
    if ls.exclude_standard {
        per_dir_files.push(".gitignore".to_string());
    }
    for epd in &ls.exclude_per_directory {
        if !per_dir_files.contains(epd) {
            per_dir_files.push(epd.clone());
        }
    }
    for ef in &ls.exclude_from {
        let resolved = if ef.is_absolute() {
            ef.clone()
        } else {
            repo.cwd().join(ef)
        };
        if !resolved.exists() {
            return Err(CliError::fatal(format!(
                "cannot use {} as an exclude file",
                ef.display()
            )));
        }
        base_ignore.add_file(Path::new(""), &resolved)?;
    }

    // Load AttributeStack if `--eol` or `--format` uses `%(eolattr)`.
    let need_attrs = ls.eol
        || ls
            .format
            .as_deref()
            .map_or(false, |f| f.contains("%(eolattr)"));
    let attr_stack = if need_attrs {
        Some(load_repo_attributes(&repo)?)
    } else {
        None
    };

    let wt_opt = repo.paths().work_tree().map(Path::to_path_buf);
    let filemode = core_filemode(repo.config());
    let trustctime = core_trustctime(repo.config());
    let symlinks = core_symlinks(repo.config());
    let index_mtime = index
        .mtime_secs()
        .map(|s| (s, index.mtime_nsecs().unwrap_or(0)));

    let mut out = BufWriter::new(io::stdout().lock());
    let mut dedup_seen: HashSet<Vec<u8>> = HashSet::new();

    let mut mark_matched = |rel: &[u8], is_dir: bool| {
        for (_, sp, matched) in &mut per_arg_specs {
            if !*matched && sp.matches(rel, is_dir) {
                *matched = true;
            }
        }
    };

    // -----------------------------------------------------------------------
    // 1. `--resolve-undo` entries
    // -----------------------------------------------------------------------
    if ls.show_resolve_undo {
        let reuc = parse_reuc_extension(&index);
        for r in reuc {
            if !matches_opt_ps(&pathspec, &r.path, false) {
                continue;
            }
            mark_matched(&r.path, false);
            for stage_idx in 0..3 {
                if r.modes[stage_idx] != 0 {
                    if let Some(oid) = r.oids[stage_idx] {
                        let oid_s = format_ls_oid(&repo, &oid, ls.abbrev);
                        let disp = format_output_path(&repo, &r.path, ls.full_name, ls.nul_terminated);
                        write!(out, "{:06o} {} {}\t", r.modes[stage_idx], oid_s, stage_idx + 1)?;
                        out.write_all(&disp)?;
                        out.write_all(if ls.nul_terminated { b"\0" } else { b"\n" })?;
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. Index-based modes: `-c`, `-d`, `-m`, `-u`
    // -----------------------------------------------------------------------
    if ls.show_cached || ls.show_deleted || ls.show_modified || ls.show_unmerged {
        // Pre-compute tracked-path status if `-d` or `-m` requested.
        let wt_ref = wt_opt.as_deref();
        for entry in index.entries() {
            let rel = entry.path();
            if !matches_opt_ps(&pathspec, rel, false) {
                continue;
            }
            if ls.show_unmerged && entry.stage() == 0 {
                continue;
            }

            let mut emit_tags: Vec<char> = Vec::new();

            if ls.show_cached {
                // When `-i` is combined with `-c`, only show ignored cached files.
                let include_cached = if ls.show_ignored {
                    if let Some(wt) = wt_ref {
                        is_path_ignored_with_per_dir(
                            wt,
                            rel,
                            false,
                            &cmdl_ignore,
                            &base_ignore,
                            &per_dir_files,
                        )
                    } else {
                        check_ignore_with_parents(&cmdl_ignore, &base_ignore, rel, false)
                            == MatchResult::Ignored
                    }
                } else {
                    true
                };
                if include_cached {
                    let tag = if entry.stage() != 0 {
                        'M'
                    } else if entry.flags().skip_worktree() {
                        'S'
                    } else {
                        'H'
                    };
                    emit_tags.push(tag);
                }
            }

            if (ls.show_deleted || ls.show_modified) && entry.stage() == 0 {
                if let Some(wt) = wt_ref {
                    if !entry.flags().skip_worktree() && !entry.flags().assume_unchanged() {
                        let chk = check_worktree_entry(
                            entry,
                            wt,
                            index_mtime,
                            filemode,
                            trustctime,
                            symlinks,
                            false,
                        )?;
                        match chk {
                            WorktreeCheck::Missing => {
                                if ls.show_deleted {
                                    emit_tags.push('R');
                                }
                                if ls.show_modified {
                                    emit_tags.push('C');
                                }
                            }
                            WorktreeCheck::Modified => {
                                if ls.show_modified {
                                    emit_tags.push('C');
                                }
                            }
                            WorktreeCheck::UpToDate | WorktreeCheck::StatRefreshed(_) => {}
                        }
                    }
                }
            }

            if emit_tags.is_empty() {
                continue;
            }

            mark_matched(rel, false);

            for tag in emit_tags {
                if ls.deduplicate && !dedup_seen.insert(rel.to_vec()) {
                    continue;
                }
                emit_index_entry(
                    &mut out,
                    &repo,
                    wt_ref,
                    entry,
                    tag,
                    &ls,
                    attr_stack.as_ref(),
                )?;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 3. `-k` / `--killed` (filesystem paths obstructing checkout-index)
    // -----------------------------------------------------------------------
    if ls.show_killed {
        let wt = repo.work_tree()?;
        let killed = collect_killed_paths(wt, &index, &pathspec)?;
        for rel in killed {
            mark_matched(&rel, false);
            if ls.deduplicate && !dedup_seen.insert(rel.clone()) {
                continue;
            }
            if ls.tag_mode.is_some() {
                out.write_all(b"K ")?;
            }
            if ls.eol {
                let weol = compute_worktree_eol(wt, &rel);
                let attr = format_eol_attr(attr_stack.as_ref(), &rel);
                write!(out, "i/      w/{:<6} attr/{:<20}\t", weol, attr)?;
            }
            let disp = format_output_path(&repo, &rel, ls.full_name, ls.nul_terminated);
            out.write_all(&disp)?;
            out.write_all(if ls.nul_terminated { b"\0" } else { b"\n" })?;
        }
    }

    // -----------------------------------------------------------------------
    // 4. `-o` / `--others` (untracked files, optionally filtered by `-i`)
    // -----------------------------------------------------------------------
    if ls.show_others {
        let wt = repo.work_tree()?;
        let mut stack = base_ignore.clone();
        let mut others: Vec<(Vec<u8>, bool)> = Vec::new();
        let tracked_files: HashSet<&[u8]> = index.entries().iter().map(|e| e.path()).collect();
        let tracked_dirs = collect_tracked_dirs(&index);
        let gitlink_dirs: HashSet<&[u8]> = index
            .entries()
            .iter()
            .filter(|e| e.is_gitlink())
            .map(|e| e.path())
            .collect();

        collect_other_paths(
            &repo,
            &index,
            wt,
            wt,
            b"",
            &tracked_files,
            &tracked_dirs,
            &gitlink_dirs,
            &cmdl_ignore,
            &mut stack,
            &per_dir_files,
            &pathspec,
            &ls,
            false,
            &mut others,
        )?;
        // Sort lexicographically by full byte path so e.g. `path2-junk` precedes `path2/` and `path2/file2`.
        others.sort_by(|a, b| a.0.cmp(&b.0));

        for (rel, is_dir) in others {
            let mut match_rel = rel.clone();
            if is_dir && match_rel.last() == Some(&b'/') {
                match_rel.pop();
            }
            mark_matched(&match_rel, is_dir);
            if ls.deduplicate && !dedup_seen.insert(rel.clone()) {
                continue;
            }
            if ls.tag_mode.is_some() {
                out.write_all(b"? ")?;
            }
            if ls.eol {
                let weol = if is_dir {
                    "".to_string()
                } else {
                    compute_worktree_eol(wt, &match_rel)
                };
                let attr = format_eol_attr(attr_stack.as_ref(), &match_rel);
                write!(out, "i/      w/{:<6} attr/{:<20}\t", weol, attr)?;
            }
            let disp = format_output_path(&repo, &rel, ls.full_name, ls.nul_terminated);
            out.write_all(&disp)?;
            out.write_all(if ls.nul_terminated { b"\0" } else { b"\n" })?;
        }
    }

    out.flush()?;

    if ls.error_unmatch {
        let mut any_unmatched = false;
        for (raw, _, matched) in &per_arg_specs {
            if !*matched {
                eprintln!(
                    "error: pathspec '{}' did not match any file(s) known to git",
                    raw
                );
                any_unmatched = true;
            }
        }
        if any_unmatched {
            eprintln!("Did you forget to 'git add'?");
            return Ok(1);
        }
    }

    Ok(0)
}

fn matches_opt_ps(ps: &Option<Pathspec>, rel: &[u8], is_dir: bool) -> bool {
    match ps {
        None => true,
        Some(p) => p.matches(rel, is_dir),
    }
}

fn format_ls_oid(repo: &Repo, oid: &ObjectId, abbrev: Option<usize>) -> String {
    match abbrev {
        None => oid.to_hex(),
        Some(n) => abbrev_oid(repo.odb(), repo.config(), oid, Some(n)),
    }
}

fn emit_index_entry<W: Write>(
    out: &mut W,
    repo: &Repo,
    wt: Option<&Path>,
    entry: &IndexEntry,
    tag: char,
    ls: &LsFilesOpts,
    attr_stack: Option<&AttributeStack>,
) -> Result<(), CliError> {
    let rel = entry.path();
    if let Some(ref fmt) = ls.format {
        let formatted = format_ls_files_custom(repo, wt, entry, fmt, ls, attr_stack)?;
        out.write_all(&formatted)?;
        out.write_all(if ls.nul_terminated { b"\0" } else { b"\n" })?;
    } else {
        if let Some(tm) = ls.tag_mode {
            let ch = match tm {
                TagMode::T => tag,
                TagMode::V | TagMode::F => {
                    if entry.flags().assume_unchanged() {
                        tag.to_ascii_lowercase()
                    } else {
                        tag
                    }
                }
            };
            write!(out, "{} ", ch)?;
        }

        if ls.show_stage {
            let oid_s = format_ls_oid(repo, entry.id(), ls.abbrev);
            write!(out, "{:06o} {} {}\t", entry.mode(), oid_s, entry.stage())?;
        }

        if ls.eol {
            let ieol = compute_index_eol(repo.odb(), entry);
            let weol = wt
                .map(|w| compute_worktree_eol(w, rel))
                .unwrap_or_default();
            let attr = format_eol_attr(attr_stack, rel);
            write!(out, "i/{:<6} w/{:<6} attr/{:<20}\t", ieol, weol, attr)?;
        }

        let disp = format_output_path(repo, rel, ls.full_name, ls.nul_terminated);
        out.write_all(&disp)?;
        out.write_all(if ls.nul_terminated { b"\0" } else { b"\n" })?;
    }

    if ls.debug {
        let st = entry.stat();
        writeln!(out, "  ctime: {}:{}", st.ctime_secs(), st.ctime_nsecs())?;
        writeln!(out, "  mtime: {}:{}", st.mtime_secs(), st.mtime_nsecs())?;
        writeln!(out, "  dev: {}\tino: {}", st.dev(), st.ino())?;
        writeln!(out, "  uid: {}\tgid: {}", st.uid(), st.gid())?;
        let mut raw_flags: u16 = (entry.path().len().min(0x0fff)) as u16;
        raw_flags |= (u16::from(entry.stage()) & 0x03) << 12;
        if entry.flags().assume_unchanged() {
            raw_flags |= 0x8000;
        }
        if entry.flags().is_extended() {
            raw_flags |= 0x4000;
        }
        writeln!(out, "  size: {}\tflags: {:x}", st.size(), raw_flags)?;
    }

    Ok(())
}

fn format_ls_files_custom(
    repo: &Repo,
    wt: Option<&Path>,
    entry: &IndexEntry,
    fmt: &str,
    ls: &LsFilesOpts,
    attr_stack: Option<&AttributeStack>,
) -> Result<Vec<u8>, CliError> {
    let mut out = Vec::new();
    let bytes = fmt.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            out.push(bytes[i]);
            i += 1;
            continue;
        }
        if i + 1 >= bytes.len() {
            out.push(b'%');
            break;
        }
        match bytes[i + 1] {
            b'%' => {
                out.push(b'%');
                i += 2;
            }
            b'x' if i + 3 < bytes.len() => {
                let hex = &fmt[i + 2..i + 4];
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    out.push(val);
                    i += 4;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b'(' => {
                let Some(close_rel) = fmt[i + 2..].find(')') else {
                    return Err(CliError::fatal(format!(
                        "unclosed placeholder in --format: '{}'",
                        fmt
                    )));
                };
                let atom = &fmt[i + 2..i + 2 + close_rel];
                i = i + 2 + close_rel + 1;
                match atom {
                    "objectmode" => {
                        out.extend_from_slice(format!("{:06o}", entry.mode()).as_bytes());
                    }
                    "objecttype" => {
                        let ty = if entry.is_gitlink() {
                            "commit"
                        } else if entry.mode() == 0o040000 {
                            "tree"
                        } else {
                            "blob"
                        };
                        out.extend_from_slice(ty.as_bytes());
                    }
                    "objectname" => {
                        let s = format_ls_oid(repo, entry.id(), ls.abbrev);
                        out.extend_from_slice(s.as_bytes());
                    }
                    "objectsize" | "objectsize:padded" => {
                        let padded = atom == "objectsize:padded";
                        let s = if entry.is_gitlink() {
                            if padded {
                                format!("{:>7}", "-")
                            } else {
                                "-".to_string()
                            }
                        } else {
                            let (_, sz) = repo
                                .odb()
                                .read_header(entry.id())?
                                .ok_or_else(|| {
                                    CliError::fatal(format!("object {} not found", entry.id()))
                                })?;
                            if padded {
                                format!("{:>7}", sz)
                            } else {
                                sz.to_string()
                            }
                        };
                        out.extend_from_slice(s.as_bytes());
                    }
                    "stage" => {
                        out.extend_from_slice(entry.stage().to_string().as_bytes());
                    }
                    "eolinfo:index" => {
                        out.extend_from_slice(compute_index_eol(repo.odb(), entry).as_bytes());
                    }
                    "eolinfo:worktree" => {
                        let w = wt
                            .map(|w| compute_worktree_eol(w, entry.path()))
                            .unwrap_or_default();
                        out.extend_from_slice(w.as_bytes());
                    }
                    "eolattr" => {
                        out.extend_from_slice(format_eol_attr(attr_stack, entry.path()).as_bytes());
                    }
                    "path" => {
                        let disp = format_output_path(
                            repo,
                            entry.path(),
                            ls.full_name,
                            ls.nul_terminated,
                        );
                        out.extend_from_slice(&disp);
                    }
                    other => {
                        return Err(CliError::fatal(format!(
                            "bad ls-files format: element '{}' does not exist",
                            other
                        )));
                    }
                }
            }
            _ => {
                out.push(b'%');
                i += 1;
            }
        }
    }
    Ok(out)
}

fn load_repo_attributes(repo: &Repo) -> Result<AttributeStack, CliError> {
    let mut stack = AttributeStack::new();
    let _ = stack.load_global(repo.config());
    let _ = stack.add_info_attributes(repo.paths());
    if let Some(wt) = repo.paths().work_tree() {
        let root_attr = wt.join(".gitattributes");
        if root_attr.is_file() {
            let _ = stack.add_file(Path::new(""), &root_attr);
        }
    }
    Ok(stack)
}

fn classify_eol_bytes(data: &[u8]) -> &'static str {
    if data.is_empty() {
        return "none";
    }
    // Binary heuristic matching Git: NUL byte in first 8000 bytes.
    let check_len = data.len().min(8000);
    if data[..check_len].contains(&0) {
        return "-text";
    }
    let mut crlf = false;
    let mut lf = false;
    let mut i = 0;
    while i < data.len() {
        if data[i] == b'\n' {
            if i > 0 && data[i - 1] == b'\r' {
                crlf = true;
            } else {
                lf = true;
            }
        }
        i += 1;
    }
    match (lf, crlf) {
        (true, true) => "mixed",
        (false, true) => "crlf",
        (true, false) => "lf",
        (false, false) => "none",
    }
}

fn compute_index_eol(odb: &Odb, entry: &IndexEntry) -> String {
    if entry.is_gitlink() || entry.is_symlink() {
        return String::new();
    }
    match odb.read(entry.id()) {
        Ok(Some(obj)) => classify_eol_bytes(obj.data()).to_string(),
        _ => String::new(),
    }
}

fn compute_worktree_eol(wt: &Path, rel: &[u8]) -> String {
    let fs_path = join_wt(wt, rel);
    let Ok(meta) = fs::symlink_metadata(&fs_path) else {
        return String::new();
    };
    if !meta.is_file() {
        return String::new();
    }
    match fs::read(&fs_path) {
        Ok(data) => classify_eol_bytes(&data).to_string(),
        Err(_) => String::new(),
    }
}

fn format_eol_attr(stack: Option<&AttributeStack>, rel: &[u8]) -> String {
    let Some(st) = stack else {
        return String::new();
    };
    let mut parts = Vec::new();
    match st.get(rel, "text") {
        AttributeValue::Set => parts.push("text".to_string()),
        AttributeValue::Unset => parts.push("-text".to_string()),
        AttributeValue::Value(v) => parts.push(format!("text={}", v)),
        AttributeValue::Unspecified => {}
    }
    match st.get(rel, "eol") {
        AttributeValue::Value(v) => parts.push(format!("eol={}", v)),
        AttributeValue::Set => parts.push("eol".to_string()),
        AttributeValue::Unset => parts.push("-eol".to_string()),
        AttributeValue::Unspecified => {}
    }
    parts.join(" ")
}

/// Converts absolute filesystem paths (including dangling symlinks inside the worktree on
/// macOS where `/var` symlinks to `/private/var`) into `:(top)<repo-rel>` pathspecs.
fn preprocess_ls_pathspec(repo: &Repo, raw: &str) -> Result<String, CliError> {
    if raw.starts_with(':') || !Path::new(raw).is_absolute() {
        return Ok(raw.to_string());
    }
    let wt = repo.work_tree()?;
    let p = Path::new(raw);
    if let Ok(rel) = repo.rel_path(p) {
        return Ok(format!(":(top){}", rel));
    }
    // Handle dangling symlinks by canonicalizing the parent directory and re-attaching the leaf name.
    if let (Some(parent), Some(fname)) = (p.parent(), p.file_name()) {
        if let (Ok(cp), Ok(cwt)) = (fs::canonicalize(parent), fs::canonicalize(wt)) {
            let full = cp.join(fname);
            if let Ok(stripped) = full.strip_prefix(&cwt) {
                let s = stripped
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                return Ok(format!(":(top){}", s));
            }
        }
    }
    Err(CliError::fatal(format!(
        "'{}' is outside repository at '{}'",
        raw,
        wt.display()
    )))
}

fn check_ignore_entry(
    cmdl: &IgnoreStack,
    dir_file: &IgnoreStack,
    rel: &[u8],
    is_dir: bool,
) -> MatchResult {
    match cmdl.check(rel, is_dir) {
        MatchResult::Undecided => dir_file.check(rel, is_dir),
        res => res,
    }
}

fn check_ignore_with_parents(
    cmdl: &IgnoreStack,
    dir_file: &IgnoreStack,
    rel: &[u8],
    is_dir: bool,
) -> MatchResult {
    for (idx, &b) in rel.iter().enumerate() {
        if b == b'/' {
            if check_ignore_entry(cmdl, dir_file, &rel[..idx], true) == MatchResult::Ignored {
                return MatchResult::Ignored;
            }
        }
    }
    check_ignore_entry(cmdl, dir_file, rel, is_dir)
}

fn is_path_ignored_with_per_dir(
    wt: &Path,
    rel: &[u8],
    is_dir: bool,
    cmdl: &IgnoreStack,
    base: &IgnoreStack,
    per_dir_files: &[String],
) -> bool {
    if per_dir_files.is_empty() {
        return check_ignore_with_parents(cmdl, base, rel, is_dir) == MatchResult::Ignored;
    }
    let mut stack = base.clone();
    for fname in per_dir_files {
        let root_f = wt.join(fname);
        if root_f.is_file() {
            let _ = stack.add_file(Path::new(""), &root_f);
        }
    }
    let rel_str = String::from_utf8_lossy(rel);
    let parts: Vec<&str> = rel_str.split('/').collect();
    if parts.len() > 1 {
        let mut cur = PathBuf::new();
        for part in &parts[..parts.len() - 1] {
            cur.push(part);
            let cur_str = cur.to_string_lossy();
            if check_ignore_entry(cmdl, &stack, cur_str.as_bytes(), true) == MatchResult::Ignored {
                return true;
            }
            for fname in per_dir_files {
                let f = wt.join(&cur).join(fname);
                if f.is_file() {
                    let _ = stack.add_file(&cur, &f);
                }
            }
        }
    }
    check_ignore_entry(cmdl, &stack, rel, is_dir) == MatchResult::Ignored
}

fn collect_tracked_dirs(index: &Index) -> HashSet<Vec<u8>> {
    let mut dirs = HashSet::new();
    for e in index.entries() {
        let p = e.path();
        for (idx, &b) in p.iter().enumerate() {
            if b == b'/' {
                dirs.insert(p[..idx].to_vec());
            }
        }
    }
    dirs
}

/// Collects `--killed` (`-k`) filesystem paths that obstruct index entries due to D/F conflicts
/// (`t3010`).
///
/// Specifically:
/// 1. If index has `a/b`, and on disk `a` is a regular file or symlink -> `a` is killed.
/// 2. If index has file `a`, and on disk `a` is a directory -> every file inside `a/` on disk
///    is killed.
fn collect_killed_paths(
    wt: &Path,
    index: &Index,
    pathspec: &Option<Pathspec>,
) -> Result<Vec<Vec<u8>>, CliError> {
    let mut killed: BTreeSet<Vec<u8>> = BTreeSet::new();
    let tracked_dirs = collect_tracked_dirs(index);

    // Case 1: ancestor of an index path is a non-directory file on disk.
    for dir in &tracked_dirs {
        let fs_path = join_wt(wt, dir);
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if !meta.is_dir() && matches_opt_ps(pathspec, dir, false) {
                killed.insert(dir.clone());
            }
        }
    }

    // Case 2: index has a non-gitlink entry at `p`, and on disk `p` is a directory.
    for entry in index.entries() {
        if entry.is_gitlink() {
            continue;
        }
        let rel = entry.path();
        let fs_path = join_wt(wt, rel);
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if meta.is_dir() {
                collect_all_files_under_dir(&fs_path, rel, pathspec, &mut killed)?;
            }
        }
    }

    Ok(killed.into_iter().collect())
}

fn collect_all_files_under_dir(
    dir_fs: &Path,
    rel_dir: &[u8],
    pathspec: &Option<Pathspec>,
    out: &mut BTreeSet<Vec<u8>>,
) -> Result<(), CliError> {
    let rd = match fs::read_dir(dir_fs) {
        Ok(r) => r,
        Err(e) if is_missing_err(&e) => return Ok(()),
        Err(e) => return Err(CliError::from(e)),
    };
    let mut entries = Vec::new();
    for ent in rd {
        let ent = ent?;
        let name = os_bytes(&ent.file_name()).to_vec();
        if name == b".git" || name == b"." || name == b".." {
            continue;
        }
        entries.push((name, ent.path(), ent.file_type()?));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, child_fs, ft) in entries {
        let mut child_rel = Vec::with_capacity(rel_dir.len() + 1 + name.len());
        child_rel.extend_from_slice(rel_dir);
        child_rel.push(b'/');
        child_rel.extend_from_slice(&name);

        if ft.is_dir() {
            if is_nested_git_repo(&child_fs) {
                let mut with_slash = child_rel.clone();
                with_slash.push(b'/');
                if matches_opt_ps(pathspec, &child_rel, true) {
                    out.insert(with_slash);
                }
            } else {
                collect_all_files_under_dir(&child_fs, &child_rel, pathspec, out)?;
            }
        } else if matches_opt_ps(pathspec, &child_rel, false) {
            out.insert(child_rel);
        }
    }
    Ok(())
}

fn pathspec_could_match_under(ps: &Option<Pathspec>, rel_dir: &[u8]) -> bool {
    let Some(p) = ps else {
        return true;
    };
    p.matches(rel_dir, true) || p.matches_prefix(rel_dir)
}

fn dir_has_any_non_empty_file(dir_fs: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir_fs) else {
        return false;
    };
    for ent in rd.flatten() {
        let fname = ent.file_name();
        let name = os_bytes(&fname);
        if name == b".git" || name == b"." || name == b".." {
            continue;
        }
        if let Ok(ft) = ent.file_type() {
            if !ft.is_dir() {
                return true;
            }
            if dir_has_any_non_empty_file(&ent.path()) {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn collect_other_paths(
    repo: &Repo,
    index: &Index,
    wt: &Path,
    dir_fs: &Path,
    rel_dir: &[u8],
    tracked_files: &HashSet<&[u8]>,
    tracked_dirs: &HashSet<Vec<u8>>,
    gitlink_dirs: &HashSet<&[u8]>,
    cmdl_ignore: &IgnoreStack,
    ignore: &mut IgnoreStack,
    per_dir_files: &[String],
    pathspec: &Option<Pathspec>,
    ls: &LsFilesOpts,
    parent_ignored: bool,
    out: &mut Vec<(Vec<u8>, bool)>,
) -> Result<(), CliError> {
    let rd = match fs::read_dir(dir_fs) {
        Ok(r) => r,
        Err(e) if is_missing_err(&e) => return Ok(()),
        Err(e) => return Err(CliError::from(e)),
    };

    let mut entries = Vec::new();
    for ent in rd {
        let ent = ent?;
        let name = os_bytes(&ent.file_name()).to_vec();
        if name == b".git" || name == b"." || name == b".." {
            continue;
        }
        entries.push((name, ent.path(), ent.file_type()?));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut pushed = 0usize;
    let base_rel = Path::new(std::str::from_utf8(rel_dir).unwrap_or(""));
    for fname in per_dir_files {
        let fpath = dir_fs.join(fname);
        if fpath.is_file() {
            if ignore.add_file(base_rel, &fpath).is_ok() {
                pushed += 1;
            }
        } else {
            // Support skip-worktree per-directory ignore files read from the index (`t3001`).
            let idx_rel = if rel_dir.is_empty() {
                fname.as_bytes().to_vec()
            } else {
                let mut v = Vec::with_capacity(rel_dir.len() + 1 + fname.len());
                v.extend_from_slice(rel_dir);
                v.push(b'/');
                v.extend_from_slice(fname.as_bytes());
                v
            };
            if let Some(entry) = index.get(&idx_rel, 0) {
                if entry.flags().skip_worktree() {
                    if let Ok(Some(obj)) = repo.odb().read(entry.id()) {
                        let text = String::from_utf8_lossy(obj.data());
                        ignore.add_rules(base_rel, &text);
                        pushed += 1;
                    }
                }
            }
        }
    }

    let walk_res = (|| -> Result<(), CliError> {
        for (name, child_fs, ft) in entries {
            let child_rel = if rel_dir.is_empty() {
                name
            } else {
                let mut v = Vec::with_capacity(rel_dir.len() + 1 + name.len());
                v.extend_from_slice(rel_dir);
                v.push(b'/');
                v.extend_from_slice(&name);
                v
            };

            if ft.is_dir() {
                if gitlink_dirs.contains(child_rel.as_slice()) {
                    continue;
                }
                if !pathspec_could_match_under(pathspec, &child_rel) {
                    continue;
                }

                let has_tracked = tracked_dirs.contains(&child_rel);
                let is_ignored = parent_ignored
                    || check_ignore_entry(cmdl_ignore, ignore, &child_rel, true)
                        == MatchResult::Ignored;

                // Nested git repository (untracked): Git treats it as an untracked dir with trailing `/`
                if !has_tracked && is_nested_git_repo(&child_fs) {
                    let want = if ls.show_ignored {
                        is_ignored
                    } else {
                        !is_ignored
                    };
                    if want && matches_opt_ps(pathspec, &child_rel, true) {
                        let mut with_slash = child_rel.clone();
                        with_slash.push(b'/');
                        out.push((with_slash, true));
                    }
                    continue;
                }

                if !has_tracked && is_ignored && !ls.show_ignored {
                    continue;
                }

                if ls.directory && !has_tracked {
                    let want_dir = if ls.show_ignored {
                        is_ignored
                    } else {
                        !is_ignored
                    };
                    if want_dir && matches_opt_ps(pathspec, &child_rel, true) {
                        if !ls.no_empty_directory || dir_has_any_non_empty_file(&child_fs) {
                            let mut with_slash = child_rel.clone();
                            with_slash.push(b'/');
                            out.push((with_slash, true));
                        }
                        continue;
                    }
                }

                // When `-o -i` and a directory itself is ignored (and has no tracked files),
                // `--directory` already handled above; without `--directory`, recurse to list
                // files inside it as ignored.
                collect_other_paths(
                    repo,
                    index,
                    wt,
                    &child_fs,
                    &child_rel,
                    tracked_files,
                    tracked_dirs,
                    gitlink_dirs,
                    cmdl_ignore,
                    ignore,
                    per_dir_files,
                    pathspec,
                    ls,
                    is_ignored,
                    out,
                )?;
            } else {
                if tracked_files.contains(child_rel.as_slice()) {
                    continue;
                }
                if !matches_opt_ps(pathspec, &child_rel, false) {
                    continue;
                }
                let is_ignored = parent_ignored
                    || check_ignore_entry(cmdl_ignore, ignore, &child_rel, false)
                        == MatchResult::Ignored;
                let want = if ls.show_ignored {
                    is_ignored
                } else {
                    !is_ignored
                };
                if want {
                    out.push((child_rel, false));
                }
            }
        }
        Ok(())
    })();

    for _ in 0..pushed {
        ignore.pop_layer();
    }
    walk_res
}

// ============================================================================
// 4. `git checkout-index`
// ============================================================================

const CHECKOUT_INDEX_USAGE: &str = "usage: git checkout-index [<options>] [--] [<file>...]";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CheckoutStage {
    Default,
    Specific(u8),
    All,
}

#[derive(Clone, Debug)]
struct CheckoutIndexOpts {
    all: bool,
    force: bool,
    no_create: bool,
    update_stat: bool,
    quiet: bool,
    temp: bool,
    stdin: bool,
    nul_terminated: bool,
    ignore_skip_worktree: bool,
    stage: CheckoutStage,
    prefix: Option<String>,
    paths: Vec<String>,
}

impl Default for CheckoutIndexOpts {
    fn default() -> Self {
        CheckoutIndexOpts {
            all: false,
            force: false,
            no_create: false,
            update_stat: false,
            quiet: false,
            temp: false,
            stdin: false,
            nul_terminated: false,
            ignore_skip_worktree: false,
            stage: CheckoutStage::Default,
            prefix: None,
            paths: Vec::new(),
        }
    }
}

fn cmd_checkout_index(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut co = CheckoutIndexOpts::default();
    let mut end_of_opts = false;
    let mut i = 0;

    while i < args.len() {
        let arg = &args[i];
        if !end_of_opts && arg == "--" {
            end_of_opts = true;
            i += 1;
            continue;
        }
        if !end_of_opts && arg.starts_with('-') && arg.len() > 1 {
            match arg.as_str() {
                "-h" | "--help" => return Err(CliError::usage(CHECKOUT_INDEX_USAGE)),
                "-a" | "--all" => co.all = true,
                "-f" | "--force" => co.force = true,
                "-n" | "--no-create" => co.no_create = true,
                "-u" | "--index" => co.update_stat = true,
                "-q" | "--quiet" => co.quiet = true,
                "--temp" => co.temp = true,
                "--stdin" => co.stdin = true,
                "-z" => co.nul_terminated = true,
                "--ignore-skip-worktree-bits" => co.ignore_skip_worktree = true,
                "--prefix" => {
                    let val = args
                        .get(i + 1)
                        .ok_or_else(|| CliError::usage("option '--prefix' requires a value"))?;
                    i += 1;
                    co.prefix = Some(val.clone());
                }
                "--stage" => {
                    let val = args
                        .get(i + 1)
                        .ok_or_else(|| CliError::usage("option '--stage' requires a value"))?;
                    i += 1;
                    co.stage = parse_checkout_stage(val)?;
                }
                s if s.starts_with("--prefix=") => {
                    co.prefix = Some(s["--prefix=".len()..].to_string());
                }
                s if s.starts_with("--stage=") => {
                    co.stage = parse_checkout_stage(&s["--stage=".len()..])?;
                }
                s if !s.starts_with("--") && s.len() > 2 => {
                    for ch in s[1..].chars() {
                        match ch {
                            'a' => co.all = true,
                            'f' => co.force = true,
                            'n' => co.no_create = true,
                            'u' => co.update_stat = true,
                            'q' => co.quiet = true,
                            'z' => co.nul_terminated = true,
                            other => {
                                return Err(CliError::usage(format!(
                                    "error: unknown switch `{}`\n{}",
                                    other, CHECKOUT_INDEX_USAGE
                                )));
                            }
                        }
                    }
                }
                other => {
                    return Err(CliError::usage(format!(
                        "error: unknown option `{}`\n{}",
                        other.trim_start_matches('-'),
                        CHECKOUT_INDEX_USAGE
                    )));
                }
            }
            i += 1;
            continue;
        }
        co.paths.push(arg.clone());
        i += 1;
    }

    if co.stage == CheckoutStage::All {
        co.temp = true;
    }
    if co.temp && co.prefix.is_some() {
        return Err(CliError::usage(
            "options '--stage=all' or '--temp' and '--prefix' cannot be used together",
        ));
    }
    if co.all && !co.paths.is_empty() {
        return Err(CliError::usage(
            "git checkout-index: don't mix '--all' and explicit filenames",
        ));
    }
    if co.stdin && !co.paths.is_empty() {
        return Err(CliError::usage(
            "git checkout-index: don't mix '--stdin' and explicit filenames",
        ));
    }
    if co.stdin && co.all {
        return Err(CliError::usage(
            "git checkout-index: don't mix '--all' and '--stdin'",
        ));
    }

    let repo = Repo::open(opts)?;
    let wt = repo.work_tree()?;
    let (mut index, _existed) = load_index_at(repo.index_path(), repo.config())?;

    let symlinks = core_symlinks(repo.config());
    let filemode = core_filemode(repo.config());

    let mut req_paths: Vec<Vec<u8>> = Vec::new();
    if co.stdin {
        let lines = read_stdin_lines(co.nul_terminated, !co.nul_terminated)?;
        for line in lines {
            let s = String::from_utf8_lossy(&line);
            req_paths.push(normalize_cli_path(&repo, &s, false)?);
        }
    } else {
        for p in &co.paths {
            req_paths.push(normalize_cli_path(&repo, p, false)?);
        }
    }

    let mut index_dirty = false;
    let mut exit_code = 0i32;
    let mut out = BufWriter::new(io::stdout().lock());

    let repo_prefix = repo.prefix().as_bytes();

    if co.temp {
        // `--temp` (including `--stage=all`) writes `.merge_file_XXXXXX` into the worktree root `wt`
        // and prints `<tmp>\t<display_path>` or `<s1> <s2> <s3>\t<display_path>`.
        let target_paths: Vec<Vec<u8>> = if co.all {
            let mut seen = BTreeSet::new();
            let mut list = Vec::new();
            for e in index.entries() {
                if !co.ignore_skip_worktree && e.flags().skip_worktree() {
                    continue;
                }
                if !repo_prefix.is_empty() && !e.path().starts_with(repo_prefix) {
                    continue;
                }
                let matches_stage = match co.stage {
                    CheckoutStage::Default => e.stage() == 0,
                    CheckoutStage::Specific(s) => e.stage() == s,
                    CheckoutStage::All => e.stage() != 0,
                };
                if matches_stage && seen.insert(e.path().to_vec()) {
                    list.push(e.path().to_vec());
                }
            }
            list
        } else {
            req_paths
        };

        for rel in target_paths {
            match co.stage {
                CheckoutStage::All => {
                    let mut names: [String; 3] = [
                        ".".to_string(),
                        ".".to_string(),
                        ".".to_string(),
                    ];
                    let mut any = false;
                    for stage in 1u8..=3 {
                        if let Some(entry) = index.get(&rel, stage) {
                            let tmp_name = write_temp_merge_file(repo.odb(), wt, entry)?;
                            names[(stage - 1) as usize] = tmp_name;
                            any = true;
                        }
                    }
                    if !any {
                        // In Git, `--stage=all` on a path that exists at stage 0 (not unmerged)
                        // emits 0 lines and exits 0; only fail if absent from all stages 0..=3.
                        if index.get(&rel, 0).is_some() {
                            continue;
                        }
                        if !co.quiet {
                            eprintln!(
                                "git checkout-index: {} is not in the cache",
                                String::from_utf8_lossy(&rel)
                            );
                        }
                        exit_code = 1;
                        continue;
                    }
                    let disp = format_output_path(&repo, &rel, false, co.nul_terminated);
                    write!(out, "{} {} {}\t", names[0], names[1], names[2])?;
                    out.write_all(&disp)?;
                    out.write_all(if co.nul_terminated { b"\0" } else { b"\n" })?;
                }
                CheckoutStage::Default | CheckoutStage::Specific(_) => {
                    let want_stage = match co.stage {
                        CheckoutStage::Specific(s) => s,
                        _ => 0,
                    };
                    let Some(entry) = index.get(&rel, want_stage) else {
                        if !co.quiet {
                            let has_other = index.entries().iter().any(|e| e.path() == rel.as_slice());
                            if has_other && want_stage == 0 {
                                eprintln!(
                                    "git checkout-index: {} is unmerged",
                                    String::from_utf8_lossy(&rel)
                                );
                            } else {
                                eprintln!(
                                    "git checkout-index: {} is not in the cache",
                                    String::from_utf8_lossy(&rel)
                                );
                            }
                        }
                        exit_code = 1;
                        continue;
                    };
                    let tmp_name = write_temp_merge_file(repo.odb(), wt, entry)?;
                    let disp = format_output_path(&repo, &rel, false, co.nul_terminated);
                    write!(out, "{}\t", tmp_name)?;
                    out.write_all(&disp)?;
                    out.write_all(if co.nul_terminated { b"\0" } else { b"\n" })?;
                }
            }
        }
        out.flush()?;
        return Ok(exit_code);
    }

    // Standard checkout (non-`--temp`).
    let want_stage = match co.stage {
        CheckoutStage::Specific(s) => s,
        _ => 0,
    };

    let selected: Vec<Vec<u8>> = if co.all {
        index
            .entries()
            .iter()
            .filter(|e| {
                e.stage() == want_stage
                    && (co.ignore_skip_worktree || !e.flags().skip_worktree())
                    && (repo_prefix.is_empty() || e.path().starts_with(repo_prefix))
            })
            .map(|e| e.path().to_vec())
            .collect()
    } else {
        req_paths
    };

    let attr_stack = load_repo_attributes(&repo)?;

    let prefix_str = co.prefix.as_deref().unwrap_or("");
    let can_update_stat =
        co.update_stat && want_stage == 0 && prefix_str.is_empty();

    for rel in selected {
        let Some(entry) = index.get(&rel, want_stage).cloned() else {
            if !co.quiet {
                let has_any = index.entries().iter().any(|e| e.path() == rel.as_slice());
                if has_any && want_stage == 0 {
                    eprintln!(
                        "git checkout-index: {} is unmerged",
                        String::from_utf8_lossy(&rel)
                    );
                } else {
                    eprintln!(
                        "git checkout-index: {} is not in the cache",
                        String::from_utf8_lossy(&rel)
                    );
                }
            }
            if !co.all {
                exit_code = 1;
            }
            continue;
        };

        // Resolve destination path and safe prefix directory boundary (`t2003`).
        let (base_dir, safe_prefix_dir, controlled_rel) =
            resolve_checkout_dest(wt, repo.cwd(), prefix_str, &rel);
        let dest_path = base_dir.join(bytes_to_path(&controlled_rel));

        // `-n` / `--no-create`: do not create new files; skip if destination does not exist.
        let dest_meta = fs::symlink_metadata(&dest_path).ok();
        if co.no_create && dest_meta.is_none() {
            continue;
        }

        if let Some(ref meta) = dest_meta {
            if !co.force {
                if !co.quiet && !entry.is_gitlink() {
                    eprintln!(
                        "git checkout-index: {} already exists",
                        String::from_utf8_lossy(&rel)
                    );
                }
                if !entry.is_gitlink() {
                    if !co.all && !co.quiet {
                        // Upstream `git checkout-index` returns 0 when `-q`, or prints error and returns 0/1?
                        // Wait: upstream `git checkout-index foo` when `foo` exists prints
                        // `foo already exists, no checkout` and exits 0 (or 1 on D/F obstruction)!
                        // Let's distinguish D/F obstruction (dir vs file) which fails with non-zero.
                        if meta.is_dir() {
                            exit_code = 1;
                        }
                    } else if meta.is_dir() {
                        exit_code = 1;
                    }
                    continue;
                }
            }
        }

        // Prepare parent directories, preserving symlinks inside `safe_prefix_dir` while
        // refusing/replacing symlinks and files in `controlled_rel` ancestors (`t2000`, `t2003`).
        if let Err(err) = prepare_checkout_parents(
            &safe_prefix_dir,
            &base_dir,
            &controlled_rel,
            co.force,
        ) {
            if !co.quiet {
                eprintln!("git checkout-index: unable to create file {} ({})", String::from_utf8_lossy(&rel), err);
            }
            exit_code = 1;
            continue;
        }

        if let Err(err) = write_checkout_entry(
            repo.odb(),
            wt,
            &attr_stack,
            &dest_path,
            &entry,
            co.force,
            symlinks,
            filemode,
        ) {
            if !co.quiet {
                eprintln!(
                    "git checkout-index: unable to create file {} ({})",
                    String::from_utf8_lossy(&rel),
                    err
                );
            }
            exit_code = 1;
            continue;
        }

        if can_update_stat {
            if let Ok(meta) = fs::symlink_metadata(&dest_path) {
                if let Some(e) = index.get_mut(&rel, 0) {
                    e.set_stat(StatData::from_metadata(&meta));
                    index_dirty = true;
                }
            }
        }
    }

    if index_dirty && !repo.no_optional_locks() {
        let write_opts = IndexWriteOptions {
            force: false,
            drop_cache_tree: false,
            preserve_unknown_extensions: true,
        };
        save_index(&mut index, repo.index_path(), &write_opts, None)?;
    }

    Ok(exit_code)
}

fn parse_checkout_stage(val: &str) -> Result<CheckoutStage, CliError> {
    match val {
        "all" => Ok(CheckoutStage::All),
        "1" => Ok(CheckoutStage::Specific(1)),
        "2" => Ok(CheckoutStage::Specific(2)),
        "3" => Ok(CheckoutStage::Specific(3)),
        other => Err(CliError::usage(format!(
            "stage should be between 1 and 3 or all, got '{}'",
            other
        ))),
    }
}

/// Splits `prefix + rel` into `(base_dir, safe_prefix_dir, controlled_rel)` so symlinks inside
/// the directory portion of `prefix` are preserved while any symlinks/files in git-controlled
/// path components are replaced under `-f` (or rejected without `-f`).
fn resolve_checkout_dest(
    wt: &Path,
    cwd: &Path,
    prefix: &str,
    rel: &[u8],
) -> (PathBuf, PathBuf, Vec<u8>) {
    if prefix.is_empty() {
        return (wt.to_path_buf(), wt.to_path_buf(), rel.to_vec());
    }
    let root = if Path::new(prefix).is_absolute() {
        PathBuf::from("/")
    } else {
        // `--prefix` is relative to cwd (normally worktree root; `t2003` runs at repo root).
        cwd.to_path_buf()
    };
    let trimmed_prefix = prefix.strip_prefix('/').unwrap_or(prefix);
    if let Some(last_slash) = trimmed_prefix.rfind('/') {
        let dir_part = &trimmed_prefix[..=last_slash];
        let name_part = &trimmed_prefix[last_slash + 1..];
        let safe_dir = root.join(dir_part);
        let mut controlled = Vec::with_capacity(name_part.len() + rel.len());
        controlled.extend_from_slice(name_part.as_bytes());
        controlled.extend_from_slice(rel);
        (safe_dir.clone(), safe_dir, controlled)
    } else {
        let mut controlled = Vec::with_capacity(trimmed_prefix.len() + rel.len());
        controlled.extend_from_slice(trimmed_prefix.as_bytes());
        controlled.extend_from_slice(rel);
        (root.clone(), root, controlled)
    }
}

fn prepare_checkout_parents(
    safe_prefix_dir: &Path,
    base_dir: &Path,
    controlled_rel: &[u8],
    force: bool,
) -> Result<(), CliError> {
    // Ensure safe_prefix_dir exists (following symlinks inside it if present!).
    if !safe_prefix_dir.exists() {
        fs::create_dir_all(safe_prefix_dir)?;
    }

    // Walk every parent component of `controlled_rel` strictly without traversing symlinks.
    let mut cur = base_dir.to_path_buf();
    let comps: Vec<&[u8]> = controlled_rel.split(|&b| b == b'/').collect();
    if comps.len() <= 1 {
        return Ok(());
    }
    for comp in &comps[..comps.len() - 1] {
        if comp.is_empty() {
            continue;
        }
        cur.push(bytes_to_path(comp));
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    if force {
                        fs::remove_file(&cur)?;
                        fs::create_dir(&cur)?;
                    } else {
                        return Err(CliError::fatal(format!(
                            "'{}' exists and is not a directory",
                            cur.display()
                        )));
                    }
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                fs::create_dir(&cur)?;
            }
            Err(e) => return Err(CliError::from(e)),
        }
    }
    Ok(())
}

fn checkout_wants_crlf(wt: &Path, base_attrs: &AttributeStack, rel: &[u8]) -> bool {
    let mut stack = base_attrs.clone();
    let root_attr = wt.join(".gitattributes");
    if root_attr.is_file() {
        let _ = stack.add_file(Path::new(""), &root_attr);
    }
    let rel_str = String::from_utf8_lossy(rel);
    let parts: Vec<&str> = rel_str.split('/').collect();
    if parts.len() > 1 {
        let mut cur = PathBuf::new();
        for part in &parts[..parts.len() - 1] {
            cur.push(part);
            let f = wt.join(&cur).join(".gitattributes");
            if f.is_file() {
                let _ = stack.add_file(&cur, &f);
            }
        }
    }
    matches!(stack.get(rel, "eol"), AttributeValue::Value(ref v) if v == "crlf")
}

fn lf_to_crlf(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + data.len() / 16);
    for (idx, &b) in data.iter().enumerate() {
        if b == b'\n' && (idx == 0 || data[idx - 1] != b'\r') {
            out.push(b'\r');
        }
        out.push(b);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn write_checkout_entry(
    odb: &Odb,
    wt: &Path,
    base_attrs: &AttributeStack,
    dest: &Path,
    entry: &IndexEntry,
    force: bool,
    symlinks: bool,
    filemode: bool,
) -> Result<(), CliError> {
    if entry.is_gitlink() {
        match fs::symlink_metadata(dest) {
            Ok(meta) if meta.is_dir() => return Ok(()),
            Ok(_) if force => {
                fs::remove_file(dest)?;
            }
            Ok(_) => {
                return Err(CliError::fatal(format!(
                    "'{}' already exists and is not a directory",
                    dest.display()
                )));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(CliError::from(e)),
        }
        fs::create_dir_all(dest)?;
        return Ok(());
    }

    // Remove existing target under `-f` (including directories!).
    if let Ok(meta) = fs::symlink_metadata(dest) {
        if !force {
            return Err(CliError::fatal(format!(
                "'{}' already exists",
                dest.display()
            )));
        }
        if meta.is_dir() && !meta.file_type().is_symlink() {
            fs::remove_dir_all(dest)?;
        } else {
            fs::remove_file(dest)?;
        }
    }

    let obj = repo_read_object(odb, entry.id())?;
    if entry.is_symlink() && symlinks {
        let target = bytes_to_path(obj.data());
        symlink(&target, dest)?;
        return Ok(());
    }

    // Regular file (or symlink when `core.symlinks = false`).
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dest)?;
    let data = obj.data();
    if !entry.is_symlink()
        && !data.contains(&0)
        && checkout_wants_crlf(wt, base_attrs, entry.path())
    {
        let converted = lf_to_crlf(data);
        f.write_all(&converted)?;
    } else {
        f.write_all(data)?;
    }
    drop(f);

    if filemode && entry.mode() == 0o100755 {
        let mut perms = fs::metadata(dest)?.permissions();
        perms.set_mode(perms.mode() | 0o111);
        fs::set_permissions(dest, perms)?;
    }

    Ok(())
}

fn write_temp_merge_file(odb: &Odb, dir: &Path, entry: &IndexEntry) -> Result<String, CliError> {
    let obj = repo_read_object(odb, entry.id())?;
    let pid = std::process::id();
    for attempt in 0u64..1000 {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let suffix = encode_base36_6((pid as u64).wrapping_mul(31) ^ seq ^ (attempt << 12));
        let name = format!(".merge_file_{}", suffix);
        let full = dir.join(&name);
        match OpenOptions::new().write(true).create_new(true).open(&full) {
            Ok(mut f) => {
                f.write_all(obj.data())?;
                return Ok(name);
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(CliError::from(e)),
        }
    }
    Err(CliError::fatal("unable to create temporary merge file"))
}

fn encode_base36_6(mut v: u64) -> String {
    const ALPHABET: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    let mut buf = [b'a'; 6];
    for slot in &mut buf {
        *slot = ALPHABET[(v % (ALPHABET.len() as u64)) as usize];
        v /= ALPHABET.len() as u64;
    }
    String::from_utf8_lossy(&buf).into_owned()
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn make_temp_repo(tag: &str) -> PathBuf {
        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = env::temp_dir().join(format!(
            "rgit-cli-index-test-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&root);
        let gd = root.join(".git");
        fs::create_dir_all(gd.join("objects")).unwrap();
        fs::create_dir_all(gd.join("refs/heads")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            gd.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tbare = false\n\tfilemode = true\n",
        )
        .unwrap();
        root
    }

    fn opts_for(dir: &Path) -> GlobalOpts {
        GlobalOpts {
            git_dir: Some(dir.join(".git")),
            work_tree: Some(dir.to_path_buf()),
            ..GlobalOpts::default()
        }
    }

    #[test]
    fn update_index_add_chmod_cacheinfo_and_remove() {
        let root = make_temp_repo("update_index");
        fs::write(root.join("a.txt"), "hello\n").unwrap();
        fs::write(root.join("b.txt"), "world\n").unwrap();

        let opts = opts_for(&root);
        let code = cmd_update_index(
            &opts,
            &[
                "--add".into(),
                "a.txt".into(),
                "--chmod=+x".into(),
                "b.txt".into(),
            ],
        )
        .expect("update-index --add");
        assert_eq!(code, 0);

        let idx = Index::read(&root.join(".git/index")).expect("read index");
        assert_eq!(idx.entries().len(), 2);
        assert_eq!(idx.get(b"a.txt", 0).unwrap().mode(), 0o100644);
        assert_eq!(idx.get(b"b.txt", 0).unwrap().mode(), 0o100755);

        // --cacheinfo 1-arg and 3-arg forms
        let blob_hex = idx.get(b"a.txt", 0).unwrap().id().to_hex();
        let code = cmd_update_index(
            &opts,
            &[
                "--add".into(),
                "--cacheinfo".into(),
                format!("100644,{},c.txt", blob_hex),
                "--cacheinfo".into(),
                "100755".into(),
                blob_hex,
                "d.txt".into(),
            ],
        )
        .expect("cacheinfo");
        assert_eq!(code, 0);

        let idx = Index::read(&root.join(".git/index")).unwrap();
        assert_eq!(idx.entries().len(), 4);
        assert_eq!(idx.get(b"c.txt", 0).unwrap().mode(), 0o100644);
        assert_eq!(idx.get(b"d.txt", 0).unwrap().mode(), 0o100755);

        // --force-remove
        let code = cmd_update_index(&opts, &["--force-remove".into(), "c.txt".into()]).unwrap();
        assert_eq!(code, 0);
        let idx = Index::read(&root.join(".git/index")).unwrap();
        assert!(idx.get(b"c.txt", 0).is_none());

        // --assume-unchanged / --skip-worktree
        cmd_update_index(&opts, &["--assume-unchanged".into(), "a.txt".into()]).unwrap();
        cmd_update_index(&opts, &["--skip-worktree".into(), "b.txt".into()]).unwrap();
        let idx = Index::read(&root.join(".git/index")).unwrap();
        assert!(idx.get(b"a.txt", 0).unwrap().flags().assume_unchanged());
        assert!(idx.get(b"b.txt", 0).unwrap().flags().skip_worktree());

        // -h exits 129
        let err = cmd_update_index(&opts, &["-h".into()]).unwrap_err();
        assert_eq!(err.code, 129);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn read_tree_overlay_prefix_empty_and_checkout_index() {
        let root = make_temp_repo("read_tree_co");
        let opts = opts_for(&root);

        // Build two trees using ODB directly.
        let repo = Repo::open_at(&opts, &root).unwrap();
        let b1 = repo.odb().write(ObjectKind::Blob, b"one\n").unwrap();
        let b2 = repo.odb().write(ObjectKind::Blob, b"two\n").unwrap();

        cmd_update_index(
            &opts,
            &[
                "--add".into(),
                "--cacheinfo".into(),
                format!("100644,{},file1", b1.to_hex()),
            ],
        )
        .unwrap();
        let idx1 = Index::read(&root.join(".git/index")).unwrap();
        let t1 = idx1.write_tree(repo.odb()).unwrap();

        cmd_read_tree(&opts, &["--empty".into()]).unwrap();
        let idx_empty = Index::read(&root.join(".git/index")).unwrap();
        assert!(idx_empty.entries().is_empty());

        cmd_update_index(
            &opts,
            &[
                "--add".into(),
                "--cacheinfo".into(),
                format!("100644,{},file2", b2.to_hex()),
            ],
        )
        .unwrap();
        let idx2 = Index::read(&root.join(".git/index")).unwrap();
        let t2 = idx2.write_tree(repo.odb()).unwrap();

        // Multi-tree overlay without -m
        cmd_read_tree(&opts, &[t1.to_hex(), t2.to_hex()]).unwrap();
        let idx_ov = Index::read(&root.join(".git/index")).unwrap();
        assert!(idx_ov.get(b"file1", 0).is_some());
        assert!(idx_ov.get(b"file2", 0).is_some());

        // --prefix starting with / must fail
        let err = cmd_read_tree(&opts, &["--prefix=/bad/".into(), t1.to_hex()]).unwrap_err();
        assert_eq!(err.code, 128);

        // Valid --prefix=sub/
        cmd_read_tree(&opts, &["--prefix=sub/".into(), t1.to_hex()]).unwrap();
        let idx_pref = Index::read(&root.join(".git/index")).unwrap();
        assert!(idx_pref.get(b"sub/file1", 0).is_some());

        // checkout-index -a -f --prefix=<root>/out-
        cmd_checkout_index(
            &opts,
            &[
                "-a".into(),
                "-f".into(),
                format!("--prefix={}/out-", root.display()),
            ],
        )
        .unwrap();
        assert_eq!(fs::read_to_string(root.join("out-file1")).unwrap(), "one\n");
        assert_eq!(fs::read_to_string(root.join("out-file2")).unwrap(), "two\n");
        assert_eq!(
            fs::read_to_string(root.join("out-sub/file1")).unwrap(),
            "one\n"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ls_files_validation_and_reuc_roundtrip() {
        let root = make_temp_repo("ls_files");
        let opts = opts_for(&root);

        // --format incompatible with -s -> exit 129
        let err = cmd_ls_files(&opts, &["-s".into(), "--format=%(path)".into()]).unwrap_err();
        assert_eq!(err.code, 129);

        // --ignored without exclude -> exit 129
        let err = cmd_ls_files(&opts, &["-i".into()]).unwrap_err();
        assert_eq!(err.code, 129);

        // REUC encode/decode roundtrip
        let oid1 = ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap();
        let oid2 = ObjectId::from_hex("2222222222222222222222222222222222222222").unwrap();
        let mut idx = Index::new();
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            oid1,
            1,
            b"conflict.txt".to_vec(),
            EntryFlags::new(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100755,
            oid2,
            2,
            b"conflict.txt".to_vec(),
            EntryFlags::new(),
        ));
        record_reuc_before_resolve(&mut idx, b"conflict.txt");
        let parsed = parse_reuc_extension(&idx);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].path, b"conflict.txt");
        assert_eq!(parsed[0].modes, [0o100644, 0o100755, 0]);
        assert_eq!(parsed[0].oids, [Some(oid1), Some(oid2), None]);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn read_tree_multi_base_uptodate_and_update_index_again_and_no_optional_locks() {
        let root = make_temp_repo("multibase_again");
        let opts = opts_for(&root);

        fs::write(root.join("f.txt"), "v0\n").unwrap();
        cmd_update_index(&opts, &["--add".into(), "f.txt".into()]).unwrap();
        let repo = Repo::open_at(&opts, &root).unwrap();
        let t0 = Index::read(&root.join(".git/index"))
            .unwrap()
            .write_tree(repo.odb())
            .unwrap();

        fs::write(root.join("f.txt"), "v1\n").unwrap();
        cmd_update_index(&opts, &["f.txt".into()]).unwrap();
        let t1 = Index::read(&root.join(".git/index"))
            .unwrap()
            .write_tree(repo.odb())
            .unwrap();

        // 4-tree multi-base merge where A matches one base and B matches another -> stage 2 & 3
        cmd_read_tree(
            &opts,
            &["-m".into(), t0.to_hex(), t1.to_hex(), t1.to_hex(), t0.to_hex()],
        )
        .unwrap();
        let idx = Index::read(&root.join(".git/index")).unwrap();
        assert!(idx.get(b"f.txt", 1).is_none());
        assert!(idx.get(b"f.txt", 2).is_some());
        assert!(idx.get(b"f.txt", 3).is_some());

        // read-tree -m without -i must reject dirty worktree file when merging O==A && O!=B
        cmd_read_tree(&opts, &[t0.to_hex()]).unwrap();
        fs::write(root.join("f.txt"), "v0\n").unwrap();
        cmd_update_index(&opts, &["f.txt".into()]).unwrap();
        fs::write(root.join("f.txt"), "dirty\n").unwrap();
        let err = cmd_read_tree(
            &opts,
            &["-m".into(), t0.to_hex(), t0.to_hex(), t1.to_hex()],
        )
        .unwrap_err();
        assert_eq!(err.code, 128);

        // --prefix= (empty) must succeed
        cmd_read_tree(&opts, &["--empty".into()]).unwrap();
        cmd_read_tree(&opts, &["--prefix=".into(), t0.to_hex()]).unwrap();
        assert!(Index::read(&root.join(".git/index"))
            .unwrap()
            .get(b"f.txt", 0)
            .is_some());

        // --cacheinfo rejects ZERO_OID
        let err = cmd_update_index(
            &opts,
            &[
                "--cacheinfo".into(),
                "100644".into(),
                ZERO_OID.to_hex(),
                "f.txt".into(),
            ],
        )
        .unwrap_err();
        assert_eq!(err.code, 128);

        // --again without --remove fails atomically when tracked file is deleted
        fs::remove_file(root.join("f.txt")).unwrap();
        assert!(cmd_update_index(&opts, &["--again".into()]).is_err());
        assert!(Index::read(&root.join(".git/index"))
            .unwrap()
            .get(b"f.txt", 0)
            .is_some());

        // --remove --again removes deleted tracked file
        cmd_update_index(&opts, &["--remove".into(), "--again".into()]).unwrap();
        assert!(Index::read(&root.join(".git/index"))
            .unwrap()
            .get(b"f.txt", 0)
            .is_none());

        // --no-optional-locks skips writing index on pure --refresh
        fs::write(root.join("g.txt"), "hello\n").unwrap();
        cmd_update_index(&opts, &["--add".into(), "g.txt".into()]).unwrap();
        let idx_before = fs::read(root.join(".git/index")).unwrap();
        let mut nol_opts = opts.clone();
        nol_opts.no_optional_locks = true;
        assert_eq!(
            cmd_update_index(&nol_opts, &["--refresh".into()]).unwrap(),
            0
        );
        let idx_after = fs::read(root.join(".git/index")).unwrap();
        assert_eq!(idx_before, idx_after);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn checkout_index_eol_crlf_and_ls_files_format_debug_and_ignore_precedence() {
        let root = make_temp_repo("crlf_ls_files");
        let opts = opts_for(&root);

        fs::create_dir_all(root.join("sub")).unwrap();
        fs::write(root.join("sub/doc.txt"), "line1\nline2\n").unwrap();
        cmd_update_index(&opts, &["--add".into(), "sub/doc.txt".into()]).unwrap();

        // checkout-index applies eol=crlf from working tree .gitattributes with --prefix
        fs::write(root.join("sub/.gitattributes"), "doc.txt eol=crlf\n").unwrap();
        cmd_checkout_index(
            &opts,
            &[
                format!("--prefix={}/out/", root.display()),
                "-f".into(),
                "-a".into(),
            ],
        )
        .unwrap();
        assert_eq!(
            fs::read(root.join("out/sub/doc.txt")).unwrap(),
            b"line1\r\nline2\r\n"
        );

        // --format combined with --debug is allowed (t3013)
        assert_eq!(
            cmd_ls_files(&opts, &["--format=%(path)".into(), "--debug".into()]).unwrap(),
            0
        );

        // EXC_CMDL (--exclude) overrides EXC_DIRS (.gitignore), which overrides EXC_FILE
        let mut cmdl = IgnoreStack::new();
        cmdl.add_rules(Path::new(""), "*.6\n");
        let mut dir_file = IgnoreStack::new();
        dir_file.add_rules(Path::new(""), "*.7\n!*.8\n");
        dir_file.add_rules(Path::new(""), "!*.6\n");
        dir_file.add_rules(Path::new("one"), "!*.7\n*.8\n");
        assert_eq!(
            check_ignore_entry(&cmdl, &dir_file, b"a.6", false),
            MatchResult::Ignored
        );
        assert_eq!(
            check_ignore_entry(&cmdl, &dir_file, b"one/a.7", false),
            MatchResult::NotIgnored
        );
        assert_eq!(
            check_ignore_entry(&cmdl, &dir_file, b"one/a.8", false),
            MatchResult::Ignored
        );

        let _ = fs::remove_dir_all(&root);
    }
}
