//! Worktree porcelain subcommands:
//! `add`, `rm`, `mv`, `clean`, `status`, `checkout`, `switch`, `restore`, `worktree`, `commit`.

use crate::cli_util::{
    abbrev_oid, adjust_shared_perm_repo, build_pathspec, canonicalize_dir_case_for_index,
    checkout_tree_case_aware, core_ignorecase, emit_odb_permission_denied, freshen_object,
    freshen_tree_objects, has_symlink_leading_path, is_odb_permission_denied_idx,
    is_odb_permission_denied_odb, load_repo_ignore_defaults, parse_git_date_now, peel_to_commit,
    peel_to_tree, quote_path_for_config, resolve_reflog_signature, resolve_rev,
    resolve_rev_with_index, should_log_ref, write_object_and_freshen, CliError, IdentResolver,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{
    add_paths, clean_paths, move_paths, remove_paths, restore_paths, status, update_head,
    AddOptions, CheckoutTreeOptions, CleanOptions, ConflictSide, EntryFlags, HeadTarget, Index,
    IndexEntry, IndexWriteOptions, MoveOptions, RefreshOptions, RemoveOptions, RestoreOptions,
    StatData, StatusEntry, StatusOptions, StatusReport, StatusState, WorktreeAddOptions,
    WorktreeOps, WorktreeRemoveOptions,
};
use rgit_merge_rebase::{merge_blobs, BlobMergeOptions, ConflictStyle};
use rgit_object::{hash_object, Commit, FileMode, ObjectId, ObjectKind, Signature, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::repo::parse_gitfile;
use rgit_refs_config::{
    AttributeStack, AttributeValue, Config, Head, IgnoreStack, MatchResult, Pathspec, RefName,
};
use rgit_revwalk_diff::{
    detect_renames_with_odb, DiffFile, DiffOptions, DiffStatus, IndexView, RenameOptions,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const ZERO_OID_HEX: &str = "0000000000000000000000000000000000000000";

/// Dispatches worktree porcelain subcommands.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "add" => cmd_add(opts, args),
        "rm" => cmd_rm(opts, args),
        "mv" => cmd_mv(opts, args),
        "clean" => cmd_clean(opts, args),
        "status" => cmd_status(opts, args),
        "checkout" => cmd_checkout(opts, args),
        "switch" => cmd_switch(opts, args),
        "restore" => cmd_restore(opts, args),
        "sparse-checkout" => cmd_sparse_checkout(opts, args),
        "worktree" => cmd_worktree(opts, args),
        "commit" => cmd_commit(opts, args),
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

fn is_missing_err(e: &io::Error) -> bool {
    e.kind() == io::ErrorKind::NotFound || e.raw_os_error() == Some(20)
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

fn has_pathspec_magic_or_glob(s: &str) -> bool {
    s.starts_with(":(")
        || s.starts_with(":/")
        || s.starts_with(":!")
        || s.starts_with(":^")
        || s.contains('*')
        || s.contains('?')
        || s.contains('[')
}

fn read_or_empty_index(repo: &Repo) -> Result<Index, CliError> {
    Ok(crate::cmd::index::load_index_at(repo.index_path(), repo.config())?.0)
}

fn write_index(repo: &Repo, index: &mut Index) -> Result<(), CliError> {
    crate::cmd::index::normalize_index_version_for_write(index, None);
    index
        .write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())
        .map_err(CliError::from)
}

fn format_display_path(repo: &Repo, rel: &[u8], relative: bool, quote: bool) -> String {
    let raw = if relative {
        let s = String::from_utf8_lossy(rel);
        repo.display_path(&s).into_bytes()
    } else {
        rel.to_vec()
    };
    if quote {
        quote_path_for_config(&raw, repo.config())
    } else {
        String::from_utf8_lossy(&raw).into_owned()
    }
}

fn read_head_commit_oid(repo: &Repo) -> Result<Option<ObjectId>, CliError> {
    match repo.refs().read_head() {
        Ok(Head::Attached { id, .. }) | Ok(Head::Detached { id }) => Ok(Some(id)),
        Ok(Head::Unborn { .. }) => Ok(None),
        Err(rgit_refs_config::Error::RefNotFound(_)) => Ok(None),
        Err(e) => Err(CliError::from(e)),
    }
}

fn read_head_tree_oid(repo: &Repo) -> Result<Option<ObjectId>, CliError> {
    match read_head_commit_oid(repo)? {
        Some(cid) => Ok(Some(peel_to_tree(repo.odb(), &cid)?)),
        None => Ok(None),
    }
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
    let obj = odb
        .read(tree_id)?
        .ok_or_else(|| CliError::fatal(format!("missing tree {}", tree_id)))?;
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

fn read_blob_bytes(odb: &Odb, oid: &ObjectId) -> Result<Vec<u8>, CliError> {
    let obj = odb
        .read(oid)?
        .ok_or_else(|| CliError::fatal(format!("missing object {}", oid)))?;
    Ok(obj.into_data())
}

fn materialize_blob_to_wt(
    odb: &Odb,
    wt: &Path,
    rel: &[u8],
    mode: u32,
    oid: &ObjectId,
) -> Result<(), CliError> {
    let dest = join_wt(wt, rel);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    // Clear any obstructing file/symlink at dest or ancestor.
    if let Ok(meta) = fs::symlink_metadata(&dest) {
        if meta.is_dir() && mode != 0o160000 {
            fs::remove_dir_all(&dest)?;
        } else if !meta.is_dir() {
            let _ = fs::remove_file(&dest);
        }
    }
    if mode == 0o160000 {
        fs::create_dir_all(&dest)?;
        return Ok(());
    }
    let data = read_blob_bytes(odb, oid)?;
    if mode == 0o120000 {
        let target = std::ffi::OsString::from_vec(data);
        symlink(&target, &dest)?;
    } else {
        fs::write(&dest, &data)?;
        let perm = if mode == 0o100755 { 0o755 } else { 0o644 };
        let _ = fs::set_permissions(&dest, fs::Permissions::from_mode(perm));
    }
    Ok(())
}

/// Checks whether a worktree file is modified or type-changed relative to its index entry
/// (missing files return `false`, matching `git rm` safety where already-deleted files don't
/// block removal).
fn is_index_entry_modified_in_wt(entry: &IndexEntry, wt: &Path) -> Result<bool, CliError> {
    let fs_path = join_wt(wt, entry.path());
    let meta = match fs::symlink_metadata(&fs_path) {
        Ok(m) => m,
        Err(e) if is_missing_err(&e) => return Ok(false),
        Err(e) => return Err(CliError::from(e)),
    };
    if entry.mode() == 0o160000 {
        return Ok(!meta.is_dir());
    }
    if meta.is_dir() {
        return Ok(true);
    }
    let ft = meta.file_type();
    if entry.mode() == 0o120000 {
        if !ft.is_symlink() {
            return Ok(true);
        }
        let target = fs::read_link(&fs_path)?;
        let oid = hash_object(ObjectKind::Blob, target.as_os_str().as_bytes());
        return Ok(&oid != entry.id());
    }
    if ft.is_symlink() {
        return Ok(true);
    }
    let fs_mode = if (meta.permissions().mode() & 0o111) != 0 {
        0o100755u32
    } else {
        0o100644u32
    };
    if fs_mode != entry.mode() {
        return Ok(true);
    }
    let data = fs::read(&fs_path)?;
    let oid = hash_object(ObjectKind::Blob, &data);
    Ok(&oid != entry.id())
}

/// Checks whether a worktree file differs from its index entry in any way (including deletion).
fn is_index_entry_dirty_in_wt(entry: &IndexEntry, wt: &Path) -> Result<bool, CliError> {
    let fs_path = join_wt(wt, entry.path());
    if fs::symlink_metadata(&fs_path).is_err() {
        return Ok(true);
    }
    is_index_entry_modified_in_wt(entry, wt)
}

fn prune_empty_parents(wt: &Path, path: &Path) {
    let mut cur = path.parent();
    while let Some(dir) = cur {
        if dir == wt || !dir.starts_with(wt) {
            break;
        }
        if fs::remove_dir(dir).is_err() {
            break;
        }
        cur = dir.parent();
    }
}

/// Resolves `-` or `@{-N}` by scanning `HEAD` reflog checkout entries (`checkout: moving from X to Y`).
fn resolve_nth_prior_checkout(repo: &Repo, n: usize) -> Option<String> {
    if n == 0 {
        return None;
    }
    let entries = repo.refs().reflog("HEAD").ok()?;
    let mut count = 0usize;
    for entry in entries.iter().rev() {
        let msg = entry.message();
        if let Some(rest) = msg.strip_prefix("checkout: moving from ") {
            if let Some((from, _to)) = rest.split_once(" to ") {
                count += 1;
                if count == n {
                    return Some(from.to_string());
                }
            }
        }
    }
    None
}

fn resolve_at_minus_syntax(repo: &Repo, arg: &str) -> Option<String> {
    if arg == "-" {
        return resolve_nth_prior_checkout(repo, 1);
    }
    if let Some(inner) = arg.strip_prefix("@{-").and_then(|s| s.strip_suffix('}')) {
        if let Ok(n) = inner.parse::<usize>() {
            return resolve_nth_prior_checkout(repo, n);
        }
    }
    None
}

fn current_head_label(repo: &Repo) -> String {
    match repo.refs().read_head() {
        Ok(Head::Attached { refname, .. }) | Ok(Head::Unborn { refname }) => refname
            .strip_prefix("refs/heads/")
            .unwrap_or(&refname)
            .to_string(),
        Ok(Head::Detached { id }) => id.to_hex(),
        Err(_) => "HEAD".to_string(),
    }
}

fn resolve_conflict_style(config: &Config, explicit: Option<&str>) -> Result<ConflictStyle, CliError> {
    let raw = explicit
        .map(str::to_string)
        .or_else(|| config.get("merge.conflictstyle"))
        .unwrap_or_else(|| "merge".to_string());
    match raw.trim().to_ascii_lowercase().as_str() {
        "merge" | "" => Ok(ConflictStyle::Merge),
        "diff3" => Ok(ConflictStyle::Diff3),
        "zdiff3" => Ok(ConflictStyle::ZDiff3),
        other => Err(CliError::fatal(format!(
            "unknown conflict style '{}'",
            other
        ))),
    }
}

fn parse_pathspec_flag(
    args: &[String],
    i: &mut usize,
    from_file: &mut Option<PathBuf>,
    file_nul: &mut bool,
) -> Result<bool, CliError> {
    let arg = args[*i].as_str();
    if arg == "--pathspec-from-file" {
        let p = args
            .get(*i + 1)
            .ok_or_else(|| CliError::usage("option '--pathspec-from-file' requires a value"))?;
        *from_file = Some(PathBuf::from(p));
        *i += 2;
        return Ok(true);
    }
    if let Some(val) = arg.strip_prefix("--pathspec-from-file=") {
        *from_file = Some(PathBuf::from(val));
        *i += 1;
        return Ok(true);
    }
    if arg == "--pathspec-file-nul" {
        *file_nul = true;
        *i += 1;
        return Ok(true);
    }
    Ok(false)
}

/// Converts absolute pathspec arguments inside the worktree into repo-root `:/...` pathspecs
/// so `Pathspec::parse` matches them accurately (e.g. `git commit "$(pwd)/a/b"`).
fn normalize_pathspecs_for_repo(repo: &Repo, raw: &[String]) -> Result<Vec<String>, CliError> {
    let mut out = Vec::with_capacity(raw.len());
    for s in raw {
        if s.starts_with('/') && !s.starts_with(':') {
            let rel = repo.rel_path(s)?;
            if rel.is_empty() {
                out.push(":/".to_string());
            } else {
                out.push(format!(":/{}", rel));
            }
        } else {
            out.push(s.clone());
        }
    }
    Ok(out)
}

fn is_nested_git_dir(dir: &Path) -> bool {
    let dot_git = dir.join(".git");
    dot_git.is_dir() || dot_git.is_file()
}

fn commit_subject(odb: &Odb, oid: &ObjectId) -> String {
    odb.read(oid)
        .ok()
        .flatten()
        .and_then(|obj| Commit::parse(obj.data()).ok())
        .map(|c| c.subject().to_string())
        .unwrap_or_default()
}

// ============================================================================
// 1. `git add`
// ============================================================================

fn cmd_add(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut all = false;
    let mut no_all = false;
    let mut update = false;
    let mut force = false;
    let mut dry_run = false;
    let mut verbose = false;
    let mut intent_to_add = false;
    let mut refresh = false;
    let mut ignore_errors = false;
    let mut ignore_missing = false;
    let mut renormalize = false;
    let mut chmod_exec: Option<bool> = None;
    let mut pathspec_from_file: Option<PathBuf> = None;
    let mut pathspec_file_nul = false;
    let mut positionals: Vec<String> = Vec::new();

    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        if after_dd {
            positionals.push(args[i].clone());
            i += 1;
            continue;
        }
        let arg = args[i].as_str();
        if arg == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        if parse_pathspec_flag(args, &mut i, &mut pathspec_from_file, &mut pathspec_file_nul)? {
            continue;
        }
        match arg {
            "-A" | "--all" | "--no-ignore-removal" => {
                all = true;
                no_all = false;
            }
            "--no-all" | "--ignore-removal" => {
                no_all = true;
                all = false;
            }
            "-u" | "--update" => update = true,
            "-f" | "--force" => force = true,
            "-n" | "--dry-run" => dry_run = true,
            "-v" | "--verbose" => verbose = true,
            "-N" | "--intent-to-add" => intent_to_add = true,
            "--refresh" => refresh = true,
            "--ignore-errors" => ignore_errors = true,
            "--ignore-missing" => ignore_missing = true,
            "--renormalize" => renormalize = true,
            "--sparse" | "--no-warn-embedded-repo" => {}
            "--chmod" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--chmod' requires a value"))?;
                chmod_exec = Some(parse_chmod_val(v)?);
                i += 1;
            }
            s if s.starts_with("--chmod=") => {
                chmod_exec = Some(parse_chmod_val(&s["--chmod=".len()..])?);
            }
            s if s.starts_with('-') && s.len() > 1 && !s.starts_with("--") => {
                for ch in s[1..].chars() {
                    match ch {
                        'A' => {
                            all = true;
                            no_all = false;
                        }
                        'u' => update = true,
                        'f' => force = true,
                        'n' => dry_run = true,
                        'v' => verbose = true,
                        'N' => intent_to_add = true,
                        _ => {
                            return Err(CliError::usage(format!("unknown switch '{}'", ch)));
                        }
                    }
                }
            }
            s if s.starts_with("--") => {
                return Err(CliError::usage(format!("unknown option '{}'", s)));
            }
            _ => positionals.push(arg.to_string()),
        }
        i += 1;
    }

    if all && update {
        return Err(CliError::usage(
            "option '--all' cannot be used together with '--update'",
        ));
    }
    if ignore_missing && !dry_run {
        return Err(CliError::usage(
            "option '--ignore-missing' can only be used together with '--dry-run'",
        ));
    }
    if pathspec_file_nul && pathspec_from_file.is_none() {
        return Err(CliError::usage(
            "the option '--pathspec-file-nul' requires '--pathspec-from-file'",
        ));
    }
    if pathspec_from_file.is_some() && !positionals.is_empty() {
        return Err(CliError::fatal(
            "'--pathspec-from-file' and pathspec arguments cannot be used together",
        ));
    }
    if (all || update) && pathspec_from_file.is_some() {
        return Err(CliError::fatal(
            "options '--all' and '--update' cannot be used with '--pathspec-from-file'",
        ));
    }

    let repo = Repo::open(opts)?;
    let work_tree = repo.work_tree()?.to_path_buf();

    if !all
        && !update
        && !refresh
        && !renormalize
        && positionals.is_empty()
        && pathspec_from_file.is_none()
    {
        eprintln!("Nothing specified, nothing added.");
        eprintln!("hint: Maybe you wanted to say 'git add .'?");
        return Ok(0);
    }

    let mut index = read_or_empty_index(&repo)?;
    let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;

    // Handle `--refresh`
    if refresh {
        let mut r_opts = RefreshOptions::default();
        r_opts.fix_racy = true;
        r_opts.ignore_missing = false;
        let report = index.refresh(&work_tree, &r_opts)?;
        if !dry_run && !repo.no_optional_locks() && !report.updated.is_empty() {
            write_index(&repo, &mut index)?;
            adjust_shared_perm_repo(&repo)?;
        }
        if !report.needs_content_check.is_empty() || !report.missing.is_empty() {
            for p in &report.needs_content_check {
                println!("{}: needs update", format_display_path(&repo, p, true, true));
            }
            for p in &report.missing {
                println!("{}: needs update", format_display_path(&repo, p, true, true));
            }
            if !ignore_errors {
                return Ok(1);
            }
        }
        return Ok(0);
    }

    // Build pathspec / explicit paths.
    // A path containing glob metacharacters (e.g. `a[a]/three`) without pathspec magic
    // matches literally when that exact path exists in the worktree or index (unless
    // `--glob-pathspecs` forces globbing).
    let ps_opts_eff = opts.effective_pathspec_options(None);
    let has_magic = |p: &str| {
        p.starts_with(":(") || p.starts_with(":/") || p.starts_with(":!") || p.starts_with(":^")
    };
    let exists_literally = |p: &str| -> bool {
        if has_magic(p) || ps_opts_eff.glob {
            return false;
        }
        if let Ok(rel) = repo.rel_path(p) {
            let rel_b = rel.as_bytes();
            return index.get(rel_b, 0).is_some()
                || fs::symlink_metadata(join_wt(&work_tree, rel_b)).is_ok();
        }
        false
    };
    let needs_pathspec = !positionals.is_empty()
        && positionals
            .iter()
            .any(|p| has_pathspec_magic_or_glob(p) && !exists_literally(p));

    let ps_opt: Option<Pathspec> = if let Some(ref pf) = pathspec_from_file {
        Some(build_pathspec(opts, repo.prefix(), &[], Some(pf), pathspec_file_nul)?)
    } else if needs_pathspec {
        let adjusted: Vec<String> = positionals
            .iter()
            .map(|p| {
                if has_pathspec_magic_or_glob(p) && exists_literally(p) {
                    format!(":(literal){}", p)
                } else {
                    p.clone()
                }
            })
            .collect();
        let norm = normalize_pathspecs_for_repo(&repo, &adjusted)?;
        Some(build_pathspec(opts, repo.prefix(), &norm, None, false)?)
    } else {
        None
    };

    let ignorecase = core_ignorecase(repo.config());
    let explicit_paths: Vec<PathBuf> = if ps_opt.is_some() {
        for p in &positionals {
            if !p.starts_with(":(") && !p.starts_with(":/") && !p.starts_with(":!") {
                if let Ok(rel) = repo.rel_path(p) {
                    let check_rel: Vec<u8> = if p.ends_with('/') && !rel.is_empty() {
                        let mut v = rel.as_bytes().to_vec();
                        v.push(b'/');
                        v
                    } else {
                        rel.as_bytes().to_vec()
                    };
                    if has_symlink_leading_path(&work_tree, &check_rel) {
                        return Err(CliError::fatal(format!(
                            "pathspec '{}' is beyond a symbolic link",
                            p
                        )));
                    }
                }
            }
        }
        Vec::new()
    } else {
        let mut out = Vec::with_capacity(positionals.len());
        for p in &positionals {
            let rel = repo.rel_path(p)?;
            let check_rel: Vec<u8> = if p.ends_with('/') && !rel.is_empty() {
                let mut v = rel.as_bytes().to_vec();
                v.push(b'/');
                v
            } else {
                rel.as_bytes().to_vec()
            };
            if has_symlink_leading_path(&work_tree, &check_rel) {
                return Err(CliError::fatal(format!(
                    "pathspec '{}' is beyond a symbolic link",
                    p
                )));
            }
            let pb = PathBuf::from(&rel);
            let pb = if ignorecase {
                canonicalize_dir_case_for_index(&work_tree, &index, &pb)
            } else {
                pb
            };
            out.push(pb);
        }
        out
    };

    // Snapshot pre-add tracked paths to distinguish add vs remove for verbose/dry-run output.
    let before_entries: BTreeMap<Vec<u8>, (u32, ObjectId)> = index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| (e.path().to_vec(), (e.mode(), *e.id())))
        .collect();

    // Handle `--renormalize` (re-hash all tracked files with CRLF normalization if text attr/autocrlf).
    if renormalize {
        let filter_ps = if let Some(ps) = ps_opt {
            Some(ps)
        } else if !positionals.is_empty() {
            Some(build_pathspec(opts, repo.prefix(), &positionals, None, false)?)
        } else {
            None
        };
        let mut attrs = AttributeStack::new();
        let _ = attrs.load_global(repo.config());
        let root_attr = work_tree.join(".gitattributes");
        if root_attr.is_file() {
            let _ = attrs.add_file(Path::new(""), &root_attr);
        }
        let _ = attrs.add_info_attributes(repo.paths());
        let autocrlf = repo.config().get("core.autocrlf").unwrap_or_default();
        let auto_crlf_on = matches!(
            autocrlf.trim().to_ascii_lowercase().as_str(),
            "true" | "input"
        );
        let tracked: Vec<Vec<u8>> = index
            .entries()
            .iter()
            .filter(|e| e.stage() == 0 && (e.mode() == 0o100644 || e.mode() == 0o100755))
            .map(|e| e.path().to_vec())
            .collect();
        let mut changed_paths = Vec::new();
        for rel in tracked {
            if let Some(ref ps) = filter_ps {
                if !ps.matches(&rel, false) {
                    continue;
                }
            }
            let fs_path = join_wt(&work_tree, &rel);
            let Ok(meta) = fs::symlink_metadata(&fs_path) else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            let mut data = fs::read(&fs_path)?;
            let is_text = match attrs.get(&rel, "text") {
                AttributeValue::Set => true,
                AttributeValue::Unset => false,
                _ => auto_crlf_on && !data.iter().take(8000).any(|&b| b == 0),
            };
            if is_text && data.windows(2).any(|w| w == b"\r\n") {
                let mut norm = Vec::with_capacity(data.len());
                let mut idx_b = 0;
                while idx_b < data.len() {
                    if idx_b + 1 < data.len() && data[idx_b] == b'\r' && data[idx_b + 1] == b'\n' {
                        norm.push(b'\n');
                        idx_b += 2;
                    } else {
                        norm.push(data[idx_b]);
                        idx_b += 1;
                    }
                }
                data = norm;
            }
            let new_oid = if dry_run {
                hash_object(ObjectKind::Blob, &data)
            } else {
                write_object_and_freshen(repo.odb(), ObjectKind::Blob, &data)?
            };
            if let Some(entry) = index.get_mut(&rel, 0) {
                if entry.id() != &new_oid {
                    entry.set_id(new_oid);
                    entry.set_stat(StatData::from_metadata(&meta));
                    changed_paths.push(rel);
                }
            }
        }
        if !dry_run && !changed_paths.is_empty() {
            write_index(&repo, &mut index)?;
            adjust_shared_perm_repo(&repo)?;
        }
        if verbose || dry_run {
            for p in &changed_paths {
                println!("add '{}'", format_display_path(&repo, p, false, true));
            }
        }
        return Ok(0);
    }

    // For `--dry-run`, work on a cloned index (and avoid writing to disk).
    let mut work_index = if dry_run { index.clone() } else { index };

    // If `--ignore-missing` with `--dry-run`, check missing & ignored paths explicitly first.
    let mut missing_or_ignored_exit = 0;
    if dry_run && ignore_missing && !explicit_paths.is_empty() {
        let mut ignored_found = Vec::new();
        for p in &explicit_paths {
            let rel = p.as_os_str().as_bytes();
            let fs_path = join_wt(&work_tree, rel);
            let is_dir = fs::symlink_metadata(&fs_path).map(|m| m.is_dir()).unwrap_or(false);
            if !force && !before_entries.contains_key(rel) {
                let mut st = ignore.clone();
                // Load ancestor .gitignore files
                load_ancestor_gitignores(&work_tree, rel, &mut st);
                if st.check_with_parents(rel, is_dir) == MatchResult::Ignored {
                    ignored_found.push(rel.to_vec());
                }
            }
        }
        if !ignored_found.is_empty() {
            eprintln!("The following paths are ignored by one of your .gitignore files:");
            for p in &ignored_found {
                eprintln!("{}", format_display_path(&repo, p, true, false));
            }
            eprintln!("hint: Use -f if you really want to add them.");
            return Ok(1);
        }
        // Filter out non-existent untracked paths when `--ignore-missing` is set.
        let filtered: Vec<PathBuf> = explicit_paths
            .iter()
            .filter(|p| {
                let rel = p.as_os_str().as_bytes();
                before_entries.contains_key(rel)
                    || fs::symlink_metadata(join_wt(&work_tree, rel)).is_ok()
            })
            .cloned()
            .collect();
        if filtered.is_empty() {
            return Ok(0);
        }
        let add_opts = AddOptions {
            all,
            update_only: update,
            intent_to_add,
            ignore_removal: no_all,
            force,
            no_content: false,
            refresh_only: false,
            pathspec: None,
        };
        let affected = add_paths(
            repo.paths(),
            repo.odb(),
            &mut work_index,
            &ignore,
            &filtered,
            &add_opts,
        )?;
        for p in &affected {
            if work_index.get(p, 0).is_some() {
                println!("add '{}'", format_display_path(&repo, p, false, true));
            } else {
                println!("remove '{}'", format_display_path(&repo, p, false, true));
            }
        }
        return Ok(0);
    }

    let add_opts = AddOptions {
        all: all || (ps_opt.is_some() && !update),
        update_only: update,
        intent_to_add,
        ignore_removal: no_all,
        force,
        no_content: false,
        refresh_only: false,
        pathspec: ps_opt.clone(),
    };

    let res = add_paths(
        repo.paths(),
        repo.odb(),
        &mut work_index,
        &ignore,
        &explicit_paths,
        &add_opts,
    );

    let mut affected = match res {
        Ok(paths) => paths,
        Err(rgit_index_worktree::Error::ProtectedPath(msg)) => {
            if let Some(rest) = msg.strip_prefix("ignored path(s) refused without -f: ") {
                eprintln!("The following paths are ignored by one of your .gitignore files:");
                for item in rest.split(", ") {
                    eprintln!("{}", format_display_path(&repo, item.as_bytes(), true, false));
                }
                eprintln!("hint: Use -f if you really want to add them.");
                return Ok(1);
            }
            if ignore_errors {
                eprintln!("error: {}", msg);
                missing_or_ignored_exit = 1;
                Vec::new()
            } else {
                return Err(CliError::fatal(msg));
            }
        }
        Err(rgit_index_worktree::Error::PathNotFound(p)) => {
            if ignore_errors {
                eprintln!("fatal: pathspec '{}' did not match any files", p);
                missing_or_ignored_exit = 1;
                Vec::new()
            } else {
                return Err(CliError::fatal(format!(
                    "pathspec '{}' did not match any files",
                    p
                )));
            }
        }
        Err(e) if is_odb_permission_denied_idx(&e) => {
            emit_odb_permission_denied(&repo);
            let mut failing: Option<String> = None;
            for p in &explicit_paths {
                let rel = p.as_os_str().as_bytes();
                let fs_path = join_wt(&work_tree, rel);
                if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                    if !meta.is_dir() {
                        let blob_bytes = if meta.file_type().is_symlink() {
                            fs::read_link(&fs_path)
                                .ok()
                                .map(|t| t.as_os_str().as_bytes().to_vec())
                        } else {
                            fs::read(&fs_path).ok()
                        };
                        if let Some(bytes) = blob_bytes {
                            let oid = hash_object(ObjectKind::Blob, &bytes);
                            if !repo.odb().exists(&oid).unwrap_or(false) {
                                failing = Some(format_display_path(&repo, rel, true, false));
                                break;
                            }
                        }
                    }
                }
            }
            if failing.is_none() && explicit_paths.len() == 1 {
                failing = Some(format_display_path(
                    &repo,
                    explicit_paths[0].as_os_str().as_bytes(),
                    true,
                    false,
                ));
            }
            if let Some(p) = failing {
                eprintln!("error: {}: failed to insert into database", p);
                eprintln!("error: unable to index file '{}'", p);
            }
            return Err(CliError::fatal("updating files failed"));
        }
        Err(e) => return Err(CliError::from(e)),
    };

    if !dry_run {
        for p in &affected {
            if let Some(entry) = work_index.get(p, 0) {
                freshen_object(repo.odb(), entry.id());
            }
        }
    }

    // If a glob pathspec matched nothing (not even already-tracked files), fail like Git.
    if let Some(ref ps) = ps_opt {
        if affected.is_empty() && !all && !update {
            let any_tracked = work_index.entries().iter().any(|e| ps.matches(e.path(), false));
            if !any_tracked {
                return Err(CliError::fatal(format!(
                    "pathspec '{}' did not match any files",
                    positionals.first().map(String::as_str).unwrap_or("")
                )));
            }
        }
    }

    // Apply `--chmod=(+|-)x` to matched regular files in the index.
    if let Some(make_exec) = chmod_exec {
        let target_mode = if make_exec { 0o100755 } else { 0o100644 };
        let chmod_targets: Vec<Vec<u8>> = if !affected.is_empty() {
            affected.clone()
        } else if !explicit_paths.is_empty() {
            explicit_paths
                .iter()
                .map(|p| p.as_os_str().as_bytes().to_vec())
                .collect()
        } else if let Some(ref ps) = ps_opt {
            work_index
                .entries()
                .iter()
                .filter(|e| e.stage() == 0 && ps.matches(e.path(), false))
                .map(|e| e.path().to_vec())
                .collect()
        } else {
            work_index
                .entries()
                .iter()
                .filter(|e| e.stage() == 0)
                .map(|e| e.path().to_vec())
                .collect()
        };
        let mut affected_set: BTreeSet<Vec<u8>> = affected.into_iter().collect();
        for rel in chmod_targets {
            if let Some(entry) = work_index.get_mut(&rel, 0) {
                if entry.mode() == 0o100644 || entry.mode() == 0o100755 {
                    if entry.mode() != target_mode {
                        entry.set_mode(target_mode);
                        affected_set.insert(rel);
                    }
                }
            }
        }
        affected = affected_set.into_iter().collect();
    }

    if verbose || dry_run {
        for p in &affected {
            if work_index.get(p, 0).is_some() {
                println!("add '{}'", format_display_path(&repo, p, false, true));
            } else if before_entries.contains_key(p) {
                println!("remove '{}'", format_display_path(&repo, p, false, true));
            }
        }
    }

    if !dry_run {
        write_index(&repo, &mut work_index)?;
        adjust_shared_perm_repo(&repo)?;
    }

    Ok(missing_or_ignored_exit)
}

fn parse_chmod_val(v: &str) -> Result<bool, CliError> {
    match v {
        "+x" => Ok(true),
        "-x" => Ok(false),
        other => Err(CliError::usage(format!(
            "--chmod param '{}' must be either -x or +x",
            other
        ))),
    }
}

fn load_ancestor_gitignores(wt: &Path, rel: &[u8], stack: &mut IgnoreStack) {
    let root_gi = wt.join(".gitignore");
    if root_gi.is_file() {
        let _ = stack.add_file(Path::new(""), &root_gi);
    }
    let rel_str = String::from_utf8_lossy(rel);
    let mut cur = PathBuf::new();
    let parts: Vec<&str> = rel_str.split('/').collect();
    if parts.len() > 1 {
        for part in &parts[..parts.len() - 1] {
            cur.push(part);
            let gi = wt.join(&cur).join(".gitignore");
            if gi.is_file() {
                let _ = stack.add_file(&cur, &gi);
            }
        }
    }
}

// ============================================================================
// 2. `git rm`
// ============================================================================

fn cmd_rm(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut force = false;
    let mut dry_run = false;
    let mut recursive = false;
    let mut cached = false;
    let mut ignore_unmatch = false;
    let mut quiet = false;
    let mut pathspec_from_file: Option<PathBuf> = None;
    let mut pathspec_file_nul = false;
    let mut positionals: Vec<String> = Vec::new();

    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        if after_dd {
            positionals.push(args[i].clone());
            i += 1;
            continue;
        }
        let arg = args[i].as_str();
        if arg == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        if parse_pathspec_flag(args, &mut i, &mut pathspec_from_file, &mut pathspec_file_nul)? {
            continue;
        }
        match arg {
            "-f" | "--force" => force = true,
            "-n" | "--dry-run" => dry_run = true,
            "-r" => recursive = true,
            "--cached" => cached = true,
            "--ignore-unmatch" => ignore_unmatch = true,
            "-q" | "--quiet" => quiet = true,
            "--sparse" => {}
            s if s.starts_with('-') && s.len() > 1 && !s.starts_with("--") => {
                for ch in s[1..].chars() {
                    match ch {
                        'f' => force = true,
                        'n' => dry_run = true,
                        'r' => recursive = true,
                        'q' => quiet = true,
                        _ => return Err(CliError::usage(format!("unknown switch '{}'", ch))),
                    }
                }
            }
            s if s.starts_with("--") => {
                return Err(CliError::usage(format!("unknown option '{}'", s)));
            }
            _ => positionals.push(arg.to_string()),
        }
        i += 1;
    }

    if pathspec_file_nul && pathspec_from_file.is_none() {
        return Err(CliError::usage(
            "the option '--pathspec-file-nul' requires '--pathspec-from-file'",
        ));
    }
    if pathspec_from_file.is_some() && !positionals.is_empty() {
        return Err(CliError::fatal(
            "'--pathspec-from-file' and pathspec arguments cannot be used together",
        ));
    }
    if positionals.is_empty() && pathspec_from_file.is_none() {
        return Err(CliError::usage("No pathspec was given. Which files should I remove?"));
    }

    let repo = Repo::open(opts)?;
    if !cached {
        let _ = repo.work_tree()?;
    }
    let mut index = read_or_empty_index(&repo)?;

    let ps_opt = if let Some(ref pf) = pathspec_from_file {
        let ps = build_pathspec(opts, repo.prefix(), &[], Some(pf), pathspec_file_nul)?;
        if ps.is_empty() {
            return Err(CliError::usage("No pathspec was given. Which files should I remove?"));
        }
        Some(ps)
    } else if positionals.iter().any(|p| has_pathspec_magic_or_glob(p)) {
        let norm = normalize_pathspecs_for_repo(&repo, &positionals)?;
        Some(build_pathspec(opts, repo.prefix(), &norm, None, false)?)
    } else {
        None
    };

    let explicit_paths: Vec<PathBuf> = if ps_opt.is_some() {
        Vec::new()
    } else {
        let mut out = Vec::with_capacity(positionals.len());
        for p in &positionals {
            let rel = repo.rel_path(p)?;
            out.push(PathBuf::from(rel));
        }
        out
    };

    if dry_run {
        // Validate & compute what would be removed without touching disk or index file.
        let mut probe_index = index.clone();
        let rm_opts = RemoveOptions {
            keep_worktree: force,
            recursive,
            ignore_unmatch,
            cached: true, // do not unlink worktree files in dry-run!
            pathspec: ps_opt,
        };
        // Also check non-cached safety if !cached && !force!
        if !cached && !force {
            check_rm_safety_dry_run(&repo, &index, &explicit_paths, &rm_opts)?;
        }
        let removed = map_rm_result(remove_paths(
            repo.paths(),
            &mut probe_index,
            &explicit_paths,
            &rm_opts,
        ))?;
        if !quiet {
            for p in &removed {
                println!("rm '{}'", format_display_path(&repo, p, true, true));
            }
        }
        return Ok(0);
    }

    let rm_opts = RemoveOptions {
        keep_worktree: force,
        recursive,
        ignore_unmatch,
        cached,
        pathspec: ps_opt,
    };

    let removed = map_rm_result(remove_paths(
        repo.paths(),
        &mut index,
        &explicit_paths,
        &rm_opts,
    ))?;

    if !removed.is_empty() {
        write_index(&repo, &mut index)?;
        if !quiet {
            for p in &removed {
                println!("rm '{}'", format_display_path(&repo, p, true, true));
            }
        }
    }

    Ok(0)
}

fn check_rm_safety_dry_run(
    repo: &Repo,
    index: &Index,
    explicit_paths: &[PathBuf],
    rm_opts: &RemoveOptions,
) -> Result<(), CliError> {
    let wt = repo.work_tree()?;
    let head_map = match read_head_tree_oid(repo)? {
        Some(tid) => flatten_tree(repo.odb(), &tid)?,
        None => BTreeMap::new(),
    };
    let mut probe = index.clone();
    let matched = map_rm_result(remove_paths(
        repo.paths(),
        &mut probe,
        explicit_paths,
        &RemoveOptions {
            keep_worktree: true,
            recursive: rm_opts.recursive,
            ignore_unmatch: rm_opts.ignore_unmatch,
            cached: true,
            pathspec: rm_opts.pathspec.clone(),
        },
    ))?;
    let mut dirty = Vec::new();
    let mut staged = Vec::new();
    for rel in &matched {
        let Some(entry) = index.get(rel, 0) else {
            continue;
        };
        if entry.flags().intent_to_add() {
            continue;
        }
        let wt_dirty = is_index_entry_modified_in_wt(entry, wt)?;
        let idx_diff = match head_map.get(rel) {
            Some((hm, hoid)) => *hm != entry.mode() || hoid != entry.id(),
            None => true,
        };
        if wt_dirty {
            dirty.push(String::from_utf8_lossy(rel).into_owned());
        } else if idx_diff {
            staged.push(String::from_utf8_lossy(rel).into_owned());
        }
    }
    if !dirty.is_empty() {
        return Err(CliError::fail(format!(
            "error: the following file has local modifications:\n    {}\n(use --cached to keep the file, or -f to force removal)",
            dirty.join("\n    ")
        )));
    }
    if !staged.is_empty() {
        return Err(CliError::fail(format!(
            "error: the following file has changes staged in the index:\n    {}\n(use --cached to keep the file, or -f to force removal)",
            staged.join("\n    ")
        )));
    }
    Ok(())
}

fn map_rm_result(
    res: rgit_index_worktree::Result<Vec<Vec<u8>>>,
) -> Result<Vec<Vec<u8>>, CliError> {
    match res {
        Ok(v) => Ok(v),
        Err(rgit_index_worktree::Error::PathNotFound(p)) => Err(CliError::fatal(format!(
            "pathspec '{}' did not match any files",
            p
        ))),
        Err(rgit_index_worktree::Error::ProtectedPath(msg)) => {
            if let Some(files) = msg.strip_prefix("local modifications in worktree for: ") {
                return Err(CliError::fail(format!(
                    "error: the following file has local modifications:\n    {}\n(use --cached to keep the file, or -f to force removal)",
                    files.replace(", ", "\n    ")
                )));
            }
            if let Some(files) = msg.strip_prefix("staged changes different from HEAD for: ") {
                return Err(CliError::fail(format!(
                    "error: the following file has changes staged in the index:\n    {}\n(use --cached to keep the file, or -f to force removal)",
                    files.replace(", ", "\n    ")
                )));
            }
            Err(CliError::fatal(msg))
        }
        Err(e) => Err(CliError::from(e)),
    }
}

// ============================================================================
// 3. `git mv`
// ============================================================================

fn cmd_mv(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut force = false;
    let mut skip_errors = false;
    let mut dry_run = false;
    let mut verbose = false;
    let mut positionals: Vec<String> = Vec::new();

    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        if after_dd {
            positionals.push(args[i].clone());
            i += 1;
            continue;
        }
        let arg = args[i].as_str();
        if arg == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        match arg {
            "-f" | "--force" => force = true,
            "-k" => skip_errors = true,
            "-n" | "--dry-run" => dry_run = true,
            "-v" | "--verbose" => verbose = true,
            "--sparse" => {}
            s if s.starts_with('-') && s.len() > 1 && !s.starts_with("--") => {
                for ch in s[1..].chars() {
                    match ch {
                        'f' => force = true,
                        'k' => skip_errors = true,
                        'n' => dry_run = true,
                        'v' => verbose = true,
                        _ => return Err(CliError::usage(format!("unknown switch '{}'", ch))),
                    }
                }
            }
            s if s.starts_with("--") => {
                return Err(CliError::usage(format!("unknown option '{}'", s)));
            }
            _ => positionals.push(arg.to_string()),
        }
        i += 1;
    }

    if positionals.len() < 2 {
        return Err(CliError::usage(
            "usage: git mv [<options>] <source>... <destination>",
        ));
    }

    let repo = Repo::open(opts)?;
    let work_tree = repo.work_tree()?.to_path_buf();
    let mut index = read_or_empty_index(&repo)?;

    let dst_raw = positionals.pop().unwrap();
    let dst_rel = repo.rel_path(&dst_raw)?;
    let dst_path = PathBuf::from(&dst_rel);

    let mut src_paths = Vec::with_capacity(positionals.len());
    for s in &positionals {
        let rel = repo.rel_path(s)?;
        src_paths.push(PathBuf::from(rel));
    }

    // Handle case-only renames on case-insensitive filesystems (`core.ignorecase = true`),
    // for both files and directories (`t0050.4`: `git mv camelcase CamelCase`).
    if core_ignorecase(repo.config()) && src_paths.len() == 1 {
        let src_bytes = src_paths[0].as_os_str().as_bytes();
        let dst_bytes = dst_rel.as_bytes();
        if !src_bytes.is_empty()
            && src_bytes.eq_ignore_ascii_case(dst_bytes)
            && src_bytes != dst_bytes
        {
            let src_fs = join_wt(&work_tree, src_bytes);
            let dst_fs = join_wt(&work_tree, dst_bytes);
            let src_meta = match fs::symlink_metadata(&src_fs) {
                Ok(m) => m,
                Err(_) => {
                    if skip_errors {
                        return Ok(0);
                    }
                    return Err(CliError::fatal(format!(
                        "bad source, source={}, destination={}",
                        format_display_path(&repo, src_bytes, true, false),
                        dst_raw
                    )));
                }
            };
            let is_file_tracked = index.entries().iter().any(|e| e.path() == src_bytes);
            let is_dir_tracked = src_meta.is_dir()
                && index
                    .entries()
                    .iter()
                    .any(|e| is_strict_descendant(e.path(), src_bytes));
            if !is_file_tracked && !is_dir_tracked {
                if skip_errors {
                    return Ok(0);
                }
                return Err(CliError::fatal(format!(
                    "not under version control, source={}, destination={}",
                    format_display_path(&repo, src_bytes, true, false),
                    dst_raw
                )));
            }
            let dst_in_index = index
                .entries()
                .iter()
                .any(|e| e.path() == dst_bytes || is_strict_descendant(e.path(), dst_bytes));
            if dst_in_index && !force {
                if skip_errors {
                    return Ok(0);
                }
                return Err(CliError::fatal(format!(
                    "destination exists, source={}, destination={}",
                    format_display_path(&repo, src_bytes, true, false),
                    format_display_path(&repo, dst_bytes, true, false)
                )));
            }
            if dry_run {
                println!(
                    "Checking rename of '{}' to '{}'",
                    format_display_path(&repo, src_bytes, true, false),
                    format_display_path(&repo, dst_bytes, true, false)
                );
                println!(
                    "Renaming {} to {}",
                    format_display_path(&repo, src_bytes, true, false),
                    format_display_path(&repo, dst_bytes, true, false)
                );
                return Ok(0);
            }

            fs::rename(&src_fs, &dst_fs)?;

            if dst_in_index && force {
                let to_drop: Vec<Vec<u8>> = index
                    .entries()
                    .iter()
                    .filter(|e| e.path() == dst_bytes || is_strict_descendant(e.path(), dst_bytes))
                    .map(|e| e.path().to_vec())
                    .collect();
                for p in to_drop {
                    index.remove(&p, None);
                }
            }

            if is_dir_tracked && src_meta.is_dir() {
                let old_entries: Vec<IndexEntry> = index
                    .entries()
                    .iter()
                    .filter(|e| is_strict_descendant(e.path(), src_bytes))
                    .cloned()
                    .collect();
                for oe in &old_entries {
                    index.remove(oe.path(), Some(oe.stage()));
                }
                for oe in old_entries {
                    let mut new_path = Vec::with_capacity(oe.path().len());
                    new_path.extend_from_slice(dst_bytes);
                    new_path.extend_from_slice(&oe.path()[src_bytes.len()..]);
                    let new_fs = join_wt(&work_tree, &new_path);
                    let stat = fs::symlink_metadata(&new_fs)
                        .map(|m| StatData::from_metadata(&m))
                        .unwrap_or_else(|_| *oe.stat());
                    index.insert(IndexEntry::new(
                        stat,
                        oe.mode(),
                        *oe.id(),
                        oe.stage(),
                        new_path,
                        *oe.flags(),
                    ));
                }
            } else {
                let old_entries: Vec<IndexEntry> = index
                    .entries()
                    .iter()
                    .filter(|e| e.path() == src_bytes)
                    .cloned()
                    .collect();
                index.remove(src_bytes, None);
                let new_stat = fs::symlink_metadata(&dst_fs)
                    .map(|m| StatData::from_metadata(&m))
                    .ok();
                for oe in old_entries {
                    let stat = new_stat.unwrap_or_else(|| *oe.stat());
                    index.insert(IndexEntry::new(
                        stat,
                        oe.mode(),
                        *oe.id(),
                        oe.stage(),
                        dst_bytes.to_vec(),
                        *oe.flags(),
                    ));
                }
            }

            write_index(&repo, &mut index)?;
            if verbose {
                println!(
                    "Renaming {} to {}",
                    format_display_path(&repo, src_bytes, true, false),
                    format_display_path(&repo, dst_bytes, true, false)
                );
            }
            return Ok(0);
        }
    }

    if dry_run {
        // Plan dry-run without touching filesystem or index.
        let dst_fs = if dst_rel.is_empty() {
            work_tree.clone()
        } else {
            work_tree.join(&dst_path)
        };
        let dst_is_dir = dst_rel.is_empty()
            || fs::symlink_metadata(&dst_fs)
                .map(|m| m.is_dir())
                .unwrap_or(false);
        if src_paths.len() > 1 && !dst_is_dir {
            return Err(CliError::fatal(format!(
                "destination '{}' is not a directory",
                dst_raw
            )));
        }
        for src in &src_paths {
            let src_bytes = src.as_os_str().as_bytes();
            let src_fs = join_wt(&work_tree, src_bytes);
            if fs::symlink_metadata(&src_fs).is_err() {
                if skip_errors {
                    continue;
                }
                return Err(CliError::fatal(format!(
                    "bad source, source={}, destination={}",
                    format_display_path(&repo, src_bytes, true, false),
                    dst_raw
                )));
            }
            let tracked = index.get(src_bytes, 0).is_some()
                || index
                    .entries()
                    .iter()
                    .any(|e| is_strict_descendant(e.path(), src_bytes));
            if !tracked {
                if skip_errors {
                    continue;
                }
                return Err(CliError::fatal(format!(
                    "not under version control, source={}, destination={}",
                    format_display_path(&repo, src_bytes, true, false),
                    dst_raw
                )));
            }
            let target_rel = if dst_is_dir {
                let base = src.file_name().unwrap_or_default().to_string_lossy();
                if dst_rel.is_empty() {
                    base.into_owned()
                } else {
                    format!("{}/{}", dst_rel, base)
                }
            } else {
                dst_rel.clone()
            };
            let target_fs = join_wt(&work_tree, target_rel.as_bytes());
            if fs::symlink_metadata(&target_fs).is_ok() && !force {
                if skip_errors {
                    continue;
                }
                return Err(CliError::fatal(format!(
                    "destination exists, source={}, destination={}",
                    format_display_path(&repo, src_bytes, true, false),
                    format_display_path(&repo, target_rel.as_bytes(), true, false)
                )));
            }
            println!(
                "Checking rename of '{}' to '{}'",
                format_display_path(&repo, src_bytes, true, false),
                format_display_path(&repo, target_rel.as_bytes(), true, false)
            );
            println!(
                "Renaming {} to {}",
                format_display_path(&repo, src_bytes, true, false),
                format_display_path(&repo, target_rel.as_bytes(), true, false)
            );
        }
        return Ok(0);
    }

    let mv_opts = MoveOptions { force, skip_errors };
    let moved = move_paths(repo.paths(), &mut index, &src_paths, &dst_path, &mv_opts)?;
    if !moved.is_empty() {
        write_index(&repo, &mut index)?;
        if verbose {
            for (old, new) in &moved {
                println!(
                    "Renaming {} to {}",
                    format_display_path(&repo, old, true, false),
                    format_display_path(&repo, new, true, false)
                );
            }
        }
    }

    Ok(0)
}

// ============================================================================
// 4. `git clean`
// ============================================================================

fn cmd_clean(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut force_count: usize = 0;
    let mut directories = false;
    let mut remove_ignored = false;
    let mut only_ignored = false;
    let mut dry_run = false;
    let mut quiet = false;
    let mut excludes: Vec<String> = Vec::new();
    let mut positionals: Vec<String> = Vec::new();

    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        if after_dd {
            positionals.push(args[i].clone());
            i += 1;
            continue;
        }
        let arg = args[i].as_str();
        if arg == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        match arg {
            "-f" | "--force" => force_count += 1,
            "-d" => directories = true,
            "-x" => remove_ignored = true,
            "-X" => only_ignored = true,
            "-n" | "--dry-run" => dry_run = true,
            "-q" | "--quiet" => quiet = true,
            "-e" | "--exclude" => {
                let pat = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '-e' requires a value"))?;
                excludes.push(pat.clone());
                i += 1;
            }
            s if s.starts_with("--exclude=") => {
                excludes.push(s["--exclude=".len()..].to_string());
            }
            s if s.starts_with("-e") && s.len() > 2 => {
                excludes.push(s[2..].to_string());
            }
            s if s.starts_with('-') && s.len() > 1 && !s.starts_with("--") => {
                let chars: Vec<char> = s[1..].chars().collect();
                let mut j = 0;
                while j < chars.len() {
                    match chars[j] {
                        'f' => force_count += 1,
                        'd' => directories = true,
                        'x' => remove_ignored = true,
                        'X' => only_ignored = true,
                        'n' => dry_run = true,
                        'q' => quiet = true,
                        'e' => {
                            let rest: String = chars[j + 1..].iter().collect();
                            if !rest.is_empty() {
                                excludes.push(rest);
                            } else {
                                let pat = args.get(i + 1).ok_or_else(|| {
                                    CliError::usage("option '-e' requires a value")
                                })?;
                                excludes.push(pat.clone());
                                i += 1;
                            }
                            break;
                        }
                        other => return Err(CliError::usage(format!("unknown switch '{}'", other))),
                    }
                    j += 1;
                }
            }
            s if s.starts_with("--") => {
                return Err(CliError::usage(format!("unknown option '{}'", s)));
            }
            _ => positionals.push(arg.to_string()),
        }
        i += 1;
    }

    if remove_ignored && only_ignored {
        return Err(CliError::fatal("-x and -X cannot be used together"));
    }

    let repo = Repo::open(opts)?;
    let work_tree = repo.work_tree()?.to_path_buf();
    let require_force = config_bool(repo.config(), "clean.requireforce", true);

    if !dry_run && force_count == 0 && require_force {
        return Err(CliError::fatal(
            "clean.requireForce defaults to true and neither -i, -n, nor -f given; refusing to clean",
        ));
    }

    let index = read_or_empty_index(&repo)?;
    let mut ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;
    for pat in &excludes {
        ignore.add_rules(Path::new(""), pat);
    }

    // Default scope when invoked in a subdirectory with no pathspecs is the current subdir.
    let ps_opt = if !positionals.is_empty() {
        let norm = normalize_pathspecs_for_repo(&repo, &positionals)?;
        Some(build_pathspec(opts, repo.prefix(), &norm, None, false)?)
    } else if !repo.prefix().is_empty() {
        Some(build_pathspec(
            opts,
            repo.prefix(),
            &[".".to_string()],
            None,
            false,
        )?)
    } else {
        None
    };

    // First collect candidates via dry_run so we can inspect directory status before deletion.
    let probe_opts = CleanOptions {
        directories,
        remove_ignored,
        only_ignored,
        dry_run: true,
        force: true,
        quiet,
        pathspec: ps_opt.clone(),
    };
    let mut candidates: Vec<(Vec<u8>, bool)> = clean_paths(repo.paths(), &index, &ignore, &probe_opts)?
        .into_iter()
        .map(|p| {
            let rel = p.as_os_str().as_bytes().to_vec();
            let is_dir = fs::symlink_metadata(join_wt(&work_tree, &rel))
                .map(|m| m.is_dir())
                .unwrap_or(false);
            (rel, is_dir)
        })
        .collect();

    // With `-ff` and `-d`, also clean untracked nested git repositories!
    if force_count >= 2 && directories {
        let mut nested = Vec::new();
        find_untracked_nested_repos(
            &work_tree,
            b"",
            &index,
            &ignore,
            &ps_opt,
            remove_ignored,
            only_ignored,
            &mut nested,
        )?;
        let existing: BTreeSet<Vec<u8>> = candidates.iter().map(|(p, _)| p.clone()).collect();
        for nr in nested {
            if !existing.contains(&nr) {
                candidates.push((nr, true));
            }
        }
        candidates.sort_by(|a, b| a.0.cmp(&b.0));
    }

    for (rel, is_dir) in &candidates {
        let fs_path = join_wt(&work_tree, rel);
        let mut disp = format_display_path(&repo, rel, true, true);
        if *is_dir && !disp.ends_with('/') {
            disp.push('/');
        }
        if dry_run {
            if !quiet {
                println!("Would remove {}", disp);
            }
        } else {
            if !quiet {
                println!("Removing {}", disp);
            }
            let is_symlink = fs::symlink_metadata(&fs_path)
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(false);
            if *is_dir && !is_symlink {
                fs::remove_dir_all(&fs_path)?;
            } else {
                match fs::remove_file(&fs_path) {
                    Ok(()) => {}
                    Err(e) if is_missing_err(&e) => {}
                    Err(e) => return Err(CliError::from(e)),
                }
            }
        }
    }

    Ok(0)
}

fn find_untracked_nested_repos(
    wt: &Path,
    rel_dir: &[u8],
    index: &Index,
    ignore: &IgnoreStack,
    ps: &Option<Pathspec>,
    remove_ignored: bool,
    only_ignored: bool,
    out: &mut Vec<Vec<u8>>,
) -> Result<(), CliError> {
    let dir_fs = join_wt(wt, rel_dir);
    let Ok(rd) = fs::read_dir(&dir_fs) else {
        return Ok(());
    };
    for ent in rd {
        let ent = ent?;
        let name = ent.file_name();
        let nb = name.as_bytes();
        if nb == b".git" || nb == b"." || nb == b".." {
            continue;
        }
        let ft = ent.file_type()?;
        if !ft.is_dir() {
            continue;
        }
        let mut child_rel = Vec::with_capacity(rel_dir.len() + 1 + nb.len());
        if !rel_dir.is_empty() {
            child_rel.extend_from_slice(rel_dir);
            child_rel.push(b'/');
        }
        child_rel.extend_from_slice(nb);

        // Skip tracked gitlinks or directories containing tracked files.
        if index.get(&child_rel, 0).is_some()
            || index
                .entries()
                .iter()
                .any(|e| is_strict_descendant(e.path(), &child_rel))
        {
            if !is_nested_git_dir(&ent.path()) {
                find_untracked_nested_repos(
                    wt,
                    &child_rel,
                    index,
                    ignore,
                    ps,
                    remove_ignored,
                    only_ignored,
                    out,
                )?;
            }
            continue;
        }

        if is_nested_git_dir(&ent.path()) {
            let matches_ps = ps.as_ref().map(|p| p.matches(&child_rel, true)).unwrap_or(true);
            if !matches_ps {
                continue;
            }
            let ignored = ignore.check_with_parents(&child_rel, true) == MatchResult::Ignored;
            if (only_ignored && !ignored) || (!remove_ignored && !only_ignored && ignored) {
                continue;
            }
            out.push(child_rel);
        } else {
            find_untracked_nested_repos(
                wt,
                &child_rel,
                index,
                ignore,
                ps,
                remove_ignored,
                only_ignored,
                out,
            )?;
        }
    }
    Ok(())
}

// ============================================================================
// 5. `git status`
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StatusFormat {
    Long,
    Short,
    PorcelainV1,
    PorcelainV2,
}

fn cmd_status(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut format_explicit: Option<StatusFormat> = None;
    let mut show_branch_explicit: Option<bool> = None;
    let mut untracked_explicit: Option<Option<u8>> = None;
    let mut show_ignored = false;
    let mut nul_terminated = false;
    let mut ahead_behind_explicit: Option<bool> = None;
    let mut renames_explicit: Option<(bool, u8)> = None;
    let mut show_stash_explicit: Option<bool> = None;
    let mut ignore_submodules: Option<String> = None;
    let mut _column: Option<String> = None;
    let mut _verbose_count: usize = 0;
    let mut positionals: Vec<String> = Vec::new();

    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        if after_dd {
            positionals.push(args[i].clone());
            i += 1;
            continue;
        }
        let arg = args[i].as_str();
        if arg == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        match arg {
            "-s" | "--short" => format_explicit = Some(StatusFormat::Short),
            "--long" => format_explicit = Some(StatusFormat::Long),
            "--porcelain" => format_explicit = Some(StatusFormat::PorcelainV1),
            s if s.starts_with("--porcelain=") => {
                let ver = &s["--porcelain=".len()..];
                format_explicit = Some(match ver {
                    "1" | "v1" => StatusFormat::PorcelainV1,
                    "2" | "v2" => StatusFormat::PorcelainV2,
                    other => {
                        return Err(CliError::fatal(format!(
                            "unsupported porcelain version '{}'",
                            other
                        )));
                    }
                });
            }
            "-b" | "--branch" => show_branch_explicit = Some(true),
            "--no-branch" => show_branch_explicit = Some(false),
            "-z" => nul_terminated = true,
            "-u" | "--untracked-files" => untracked_explicit = Some(Some(1)),
            "-uno" | "--untracked-files=no" => untracked_explicit = Some(None),
            "-unormal" | "--untracked-files=normal" => untracked_explicit = Some(Some(0)),
            "-uall" | "--untracked-files=all" => untracked_explicit = Some(Some(1)),
            s if s.starts_with("--untracked-files=") => {
                let m = &s["--untracked-files=".len()..];
                untracked_explicit = Some(parse_untracked_mode(m)?);
            }
            s if s.starts_with("-u") && s.len() > 2 => {
                untracked_explicit = Some(parse_untracked_mode(&s[2..])?);
            }
            "--ignored" | "--ignored=traditional" | "--ignored=matching" => show_ignored = true,
            "--ignored=no" => show_ignored = false,
            s if s.starts_with("--ignored=") => {
                return Err(CliError::fatal(format!(
                    "Invalid ignored mode '{}'",
                    &s["--ignored=".len()..]
                )));
            }
            "--ahead-behind" => ahead_behind_explicit = Some(true),
            "--no-ahead-behind" => ahead_behind_explicit = Some(false),
            "--renames" => renames_explicit = Some((true, 50)),
            "--no-renames" => renames_explicit = Some((false, 0)),
            "-M" | "--find-renames" => renames_explicit = Some((true, 50)),
            s if s.starts_with("--find-renames=") => {
                let pct = parse_rename_threshold(&s["--find-renames=".len()..])?;
                renames_explicit = Some((true, pct));
            }
            s if s.starts_with("-M") && s.len() > 2 => {
                let pct = parse_rename_threshold(&s[2..])?;
                renames_explicit = Some((true, pct));
            }
            "--show-stash" => show_stash_explicit = Some(true),
            "--no-show-stash" => show_stash_explicit = Some(false),
            "--column" => _column = Some("always".to_string()),
            "--no-column" => _column = Some("never".to_string()),
            s if s.starts_with("--column=") => _column = Some(s["--column=".len()..].to_string()),
            "--ignore-submodules" => ignore_submodules = Some("all".to_string()),
            s if s.starts_with("--ignore-submodules=") => {
                ignore_submodules = Some(s["--ignore-submodules=".len()..].to_string());
            }
            "-v" | "--verbose" => _verbose_count += 1,
            "--no-lock-index" => {}
            s if s.starts_with('-') && s.len() > 1 && !s.starts_with("--") => {
                for ch in s[1..].chars() {
                    match ch {
                        's' => format_explicit = Some(StatusFormat::Short),
                        'b' => show_branch_explicit = Some(true),
                        'z' => nul_terminated = true,
                        'v' => _verbose_count += 1,
                        'u' => untracked_explicit = Some(Some(1)),
                        _ => return Err(CliError::usage(format!("unknown switch '{}'", ch))),
                    }
                }
            }
            s if s.starts_with("--") => {
                return Err(CliError::usage(format!("unknown option '{}'", s)));
            }
            _ => positionals.push(arg.to_string()),
        }
        i += 1;
    }

    let repo = Repo::open(opts)?;
    let _ = repo.work_tree()?;

    let format = match format_explicit {
        Some(f) => f,
        None if nul_terminated => StatusFormat::PorcelainV1,
        None if config_bool(repo.config(), "status.short", false) => StatusFormat::Short,
        None => StatusFormat::Long,
    };

    let is_porcelain = matches!(format, StatusFormat::PorcelainV1 | StatusFormat::PorcelainV2);

    let show_branch = match show_branch_explicit {
        Some(b) => b,
        None if is_porcelain => false,
        None if format == StatusFormat::Short => config_bool(repo.config(), "status.branch", false),
        None => true,
    };

    let ahead_behind = match ahead_behind_explicit {
        Some(b) => b,
        None if is_porcelain => true,
        None => config_bool(repo.config(), "status.aheadbehind", true),
    };

    let untracked = match untracked_explicit {
        Some(u) => u,
        None if is_porcelain => Some(0),
        None => match repo.config().get("status.showuntrackedfiles").as_deref() {
            Some("no") => None,
            Some("all") => Some(1),
            _ => Some(0),
        },
    };

    let (cfg_renames, cfg_copies, cfg_thr) = resolve_status_rename_config(repo.config());
    let (detect_renames, detect_copies, rename_threshold) = match renames_explicit {
        Some((false, _)) => (false, false, 0),
        Some((true, thr)) => (true, cfg_copies, thr),
        None => (cfg_renames, cfg_copies, cfg_thr),
    };

    let show_stash = match show_stash_explicit {
        Some(b) => b,
        None if is_porcelain => false,
        None => config_bool(repo.config(), "status.showstash", false),
    };

    let relative_paths = if is_porcelain {
        false
    } else {
        config_bool(repo.config(), "status.relativepaths", true)
    };

    let pathspec = if !positionals.is_empty() {
        let norm = normalize_pathspecs_for_repo(&repo, &positionals)?;
        Some(build_pathspec(opts, repo.prefix(), &norm, None, false)?)
    } else {
        None
    };

    // Preserve strict zero-write invariant under `--no-optional-locks` or custom `GIT_INDEX_FILE`.
    let using_default_index = repo.index_path() == repo.paths().index_path();
    let may_write_index = !repo.no_optional_locks() && using_default_index;

    let submodule_summary = !matches!(ignore_submodules.as_deref(), Some("all" | "dirty"));

    let mut index = read_or_empty_index(&repo)?;
    let ignore = load_repo_ignore_defaults(&repo)?;

    let status_opts = StatusOptions {
        untracked,
        show_ignored,
        detect_renames: detect_renames && !detect_copies,
        rename_threshold,
        pathspec,
        may_write_index,
        show_branch: show_branch && ahead_behind,
        submodule_summary,
    };

    let mut report = status(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        &mut index,
        &ignore,
        &status_opts,
    )?;

    if detect_copies {
        apply_staged_renames_and_copies(&repo, &index, &mut report, rename_threshold)?;
    }

    // If show_branch was requested with --no-ahead-behind, populate upstream name without ahead/behind counts.
    if show_branch && !ahead_behind {
        populate_upstream_name_only(&repo, &mut report);
    }

    let mut out = io::BufWriter::new(io::stdout().lock());
    match format {
        StatusFormat::PorcelainV1 => {
            let bytes = report.format_porcelain(show_branch, nul_terminated);
            out.write_all(&bytes)?;
        }
        StatusFormat::Short => {
            write_status_short(&mut out, &repo, &report, show_branch, nul_terminated, relative_paths)?;
        }
        StatusFormat::PorcelainV2 => {
            write_status_porcelain_v2(
                &mut out,
                &repo,
                &index,
                &report,
                show_branch,
                ahead_behind,
                show_stash,
                nul_terminated,
            )?;
        }
        StatusFormat::Long => {
            write_status_long(&mut out, &repo, &report, show_stash, relative_paths)?;
        }
    }
    out.flush()?;
    Ok(0)
}

fn parse_untracked_mode(m: &str) -> Result<Option<u8>, CliError> {
    match m {
        "no" => Ok(None),
        "normal" => Ok(Some(0)),
        "all" => Ok(Some(1)),
        other => Err(CliError::fatal(format!(
            "Invalid untracked files mode '{}'",
            other
        ))),
    }
}

fn parse_rename_threshold(s: &str) -> Result<u8, CliError> {
    let trimmed = s.trim();
    let trimmed = trimmed.strip_prefix('=').unwrap_or(trimmed).trim_end_matches('%');
    if trimmed.is_empty() {
        return Ok(50);
    }
    let n = trimmed
        .parse::<u8>()
        .map_err(|_| CliError::usage(format!("invalid rename threshold '{}'", s)))?;
    Ok(n.min(100))
}

fn resolve_status_rename_config(config: &Config) -> (bool, bool, u8) {
    let cfg_val = config
        .get("status.renames")
        .or_else(|| config.get("diff.renames"));
    match cfg_val
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("false" | "no" | "off" | "0") => (false, false, 0),
        Some("copy" | "copies") => (true, true, 50),
        _ => (true, false, 50),
    }
}

/// Applies staged rename + copy detection (`status.renames=copies` / `diff.renames=copies`)
/// ONLY when the report already contains staged `Added` entries (zero I/O on clean repos).
fn apply_staged_renames_and_copies(
    repo: &Repo,
    index: &Index,
    report: &mut StatusReport,
    threshold: u8,
) -> Result<(), CliError> {
    if !report
        .entries
        .iter()
        .any(|e| e.index_state == StatusState::Added)
    {
        return Ok(());
    }

    let head_map = match read_head_tree_oid(repo)? {
        Some(tid) => flatten_tree(repo.odb(), &tid)?,
        None => BTreeMap::new(),
    };
    if head_map.is_empty() {
        return Ok(());
    }

    let mut idx_map: BTreeMap<Vec<u8>, (u32, ObjectId)> = BTreeMap::new();
    for e in index.entries() {
        if e.stage() == 0 {
            idx_map.insert(e.path().to_vec(), (e.mode(), *e.id()));
        }
    }

    let mut raw_files: Vec<DiffFile> = Vec::new();
    let mut all_paths: BTreeSet<&[u8]> = BTreeSet::new();
    for k in head_map.keys() {
        all_paths.insert(k.as_slice());
    }
    for k in idx_map.keys() {
        all_paths.insert(k.as_slice());
    }
    for p in all_paths {
        match (head_map.get(p), idx_map.get(p)) {
            (Some(&(om, oid)), None) => {
                raw_files.push(DiffFile {
                    old_path: Some(p.to_vec()),
                    new_path: None,
                    old_mode: Some(om),
                    new_mode: None,
                    old_id: Some(oid),
                    new_id: None,
                    status: DiffStatus::Deleted,
                    similarity: None,
                    hunks: Vec::new(),
                    binary: false,
                });
            }
            (None, Some(&(nm, nid))) => {
                raw_files.push(DiffFile {
                    old_path: None,
                    new_path: Some(p.to_vec()),
                    old_mode: None,
                    new_mode: Some(nm),
                    old_id: None,
                    new_id: Some(nid),
                    status: DiffStatus::Added,
                    similarity: None,
                    hunks: Vec::new(),
                    binary: false,
                });
            }
            (Some(&(om, oid)), Some(&(nm, nid))) if om != nm || oid != nid => {
                let st = if (om & 0o170000) != (nm & 0o170000) {
                    DiffStatus::TypeChanged
                } else {
                    DiffStatus::Modified
                };
                raw_files.push(DiffFile {
                    old_path: Some(p.to_vec()),
                    new_path: Some(p.to_vec()),
                    old_mode: Some(om),
                    new_mode: Some(nm),
                    old_id: Some(oid),
                    new_id: Some(nid),
                    status: st,
                    similarity: None,
                    hunks: Vec::new(),
                    binary: false,
                });
            }
            _ => {}
        }
    }

    if raw_files.is_empty() {
        return Ok(());
    }

    let thr = if threshold == 0 {
        50
    } else {
        threshold.min(100)
    };
    let rename_opts = RenameOptions {
        rename_threshold: thr,
        copy_threshold: thr,
        find_copies_harder: false,
        max_candidates: 1000,
    };
    let mut diff_opts = DiffOptions::default();
    diff_opts.detect_renames = true;
    diff_opts.detect_copies = true;
    diff_opts.rename_threshold = thr;
    diff_opts.copy_threshold = thr;
    detect_renames_with_odb(
        repo.odb(),
        &mut raw_files,
        &[],
        &rename_opts,
        true,
        &diff_opts,
    )?;

    let mut staged_map: BTreeMap<Vec<u8>, (StatusState, Option<Vec<u8>>)> = BTreeMap::new();
    for df in raw_files {
        match df.status {
            DiffStatus::Renamed => {
                if let Some(p) = df.new_path {
                    staged_map.insert(p, (StatusState::Renamed, df.old_path));
                }
            }
            DiffStatus::Copied => {
                if let Some(p) = df.new_path {
                    staged_map.insert(p, (StatusState::Copied, df.old_path));
                }
            }
            DiffStatus::Added => {
                if let Some(p) = df.new_path {
                    staged_map.insert(p, (StatusState::Added, None));
                }
            }
            DiffStatus::Deleted => {
                if let Some(p) = df.old_path {
                    staged_map.insert(p, (StatusState::Deleted, None));
                }
            }
            DiffStatus::Modified => {
                if let Some(p) = df.new_path.or(df.old_path) {
                    staged_map.insert(p, (StatusState::Modified, None));
                }
            }
            DiffStatus::TypeChanged => {
                if let Some(p) = df.new_path.or(df.old_path) {
                    staged_map.insert(p, (StatusState::TypeChanged, None));
                }
            }
            _ => {}
        }
    }

    report.entries.retain_mut(|entry| {
        if entry.is_unmerged()
            || entry.index_state == StatusState::Untracked
            || entry.index_state == StatusState::Ignored
        {
            return true;
        }
        if let Some((st, orig)) = staged_map.get(&entry.path) {
            entry.index_state = *st;
            entry.orig_path = orig.clone();
            true
        } else if entry.index_state == StatusState::Deleted {
            if entry.worktree_state == StatusState::Unmodified {
                false
            } else {
                entry.index_state = StatusState::Unmodified;
                entry.orig_path = None;
                true
            }
        } else {
            true
        }
    });

    Ok(())
}

fn populate_upstream_name_only(repo: &Repo, report: &mut StatusReport) {
    let Some(ref branch) = report.branch else {
        return;
    };
    let remote = repo.config().get(&format!("branch.{}.remote", branch));
    let merge = repo.config().get(&format!("branch.{}.merge", branch));
    if let (Some(rem), Some(mrg)) = (remote, merge) {
        let short_merge = mrg.strip_prefix("refs/heads/").unwrap_or(&mrg);
        let upstream = if rem == "." {
            short_merge.to_string()
        } else {
            format!("{}/{}", rem, short_merge)
        };
        report.upstream = Some(upstream);
        report.ahead_behind = None;
    }
}

fn count_stash_entries(repo: &Repo) -> usize {
    repo.refs()
        .reflog("refs/stash")
        .map(|v| v.len())
        .unwrap_or(0)
}

fn write_status_short<W: Write>(
    out: &mut W,
    repo: &Repo,
    report: &StatusReport,
    show_branch: bool,
    nul_terminated: bool,
    relative_paths: bool,
) -> Result<(), CliError> {
    if show_branch {
        out.write_all(report.format_branch_header().as_bytes())?;
        out.write_all(if nul_terminated { b"\0" } else { b"\n" })?;
    }
    for entry in &report.entries {
        let (x, y) = entry.xy();
        out.write_all(&[x as u8, y as u8, b' '])?;
        let fmt = |p: &[u8], is_dir: bool| -> Vec<u8> {
            let mut disp = format_display_path(repo, p, relative_paths, !nul_terminated);
            if is_dir && !disp.ends_with('/') {
                if disp.ends_with('"') {
                    disp.insert(disp.len() - 1, '/');
                } else {
                    disp.push('/');
                }
            }
            disp.into_bytes()
        };
        if let Some(ref orig) = entry.orig_path {
            if nul_terminated {
                out.write_all(&fmt(&entry.path, entry.is_dir))?;
                out.write_all(b"\0")?;
                out.write_all(&fmt(orig, false))?;
                out.write_all(b"\0")?;
            } else {
                out.write_all(&fmt(orig, false))?;
                out.write_all(b" -> ")?;
                out.write_all(&fmt(&entry.path, entry.is_dir))?;
                out.write_all(b"\n")?;
            }
        } else {
            out.write_all(&fmt(&entry.path, entry.is_dir))?;
            out.write_all(if nul_terminated { b"\0" } else { b"\n" })?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_status_porcelain_v2<W: Write>(
    out: &mut W,
    repo: &Repo,
    index: &Index,
    report: &StatusReport,
    show_branch: bool,
    ahead_behind: bool,
    show_stash: bool,
    nul_terminated: bool,
) -> Result<(), CliError> {
    let term: &[u8] = if nul_terminated { b"\0" } else { b"\n" };

    if show_branch {
        match report.head {
            Some(oid) => write!(out, "# branch.oid {}", oid)?,
            None => write!(out, "# branch.oid (initial)")?,
        }
        out.write_all(term)?;

        match &report.branch {
            Some(b) => write!(out, "# branch.head {}", b)?,
            None => write!(out, "# branch.head (detached)")?,
        }
        out.write_all(term)?;

        if let Some(ref up) = report.upstream {
            write!(out, "# branch.upstream {}", up)?;
            out.write_all(term)?;
            if ahead_behind {
                if let Some((ahead, behind)) = report.ahead_behind {
                    write!(out, "# branch.ab +{} -{}", ahead, behind)?;
                    out.write_all(term)?;
                }
            }
        }
    }

    if show_stash {
        let n = count_stash_entries(repo);
        if n > 0 {
            write!(out, "# stash {}", n)?;
            out.write_all(term)?;
        }
    }

    if report.entries.is_empty() {
        return Ok(());
    }

    // Only flatten HEAD tree if there are tracked entries to report (0 work on clean repos!).
    let has_tracked = report.entries.iter().any(|e| {
        !matches!(
            (e.index_state, e.worktree_state),
            (StatusState::Untracked, StatusState::Untracked)
                | (StatusState::Ignored, StatusState::Ignored)
        )
    });
    let head_map = if has_tracked {
        match read_head_tree_oid(repo)? {
            Some(tid) => flatten_tree(repo.odb(), &tid)?,
            None => BTreeMap::new(),
        }
    } else {
        BTreeMap::new()
    };
    let wt = repo.work_tree()?;

    for entry in &report.entries {
        if entry.index_state == StatusState::Untracked
            && entry.worktree_state == StatusState::Untracked
        {
            out.write_all(b"? ")?;
            write_v2_path(out, repo, &entry.path, entry.is_dir, nul_terminated)?;
            out.write_all(term)?;
            continue;
        }
        if entry.index_state == StatusState::Ignored
            && entry.worktree_state == StatusState::Ignored
        {
            out.write_all(b"! ")?;
            write_v2_path(out, repo, &entry.path, entry.is_dir, nul_terminated)?;
            out.write_all(term)?;
            continue;
        }

        let xy_char = |s: StatusState| -> char {
            match s {
                StatusState::Unmodified => '.',
                other => other.code(),
            }
        };
        let x = xy_char(entry.index_state);
        let y = xy_char(entry.worktree_state);

        let wt_mode = fs::symlink_metadata(join_wt(wt, &entry.path))
            .ok()
            .map(|m| {
                if m.file_type().is_symlink() {
                    0o120000u32
                } else if m.is_dir() {
                    0o160000u32
                } else if (m.permissions().mode() & 0o111) != 0 {
                    0o100755u32
                } else {
                    0o100644u32
                }
            })
            .unwrap_or(0);

        if entry.is_unmerged() {
            let s1 = index.get(&entry.path, 1);
            let s2 = index.get(&entry.path, 2);
            let s3 = index.get(&entry.path, 3);
            let (m1, h1) = s1
                .map(|e| (e.mode(), e.id().to_hex()))
                .unwrap_or((0, ZERO_OID_HEX.to_string()));
            let (m2, h2) = s2
                .map(|e| (e.mode(), e.id().to_hex()))
                .unwrap_or((0, ZERO_OID_HEX.to_string()));
            let (m3, h3) = s3
                .map(|e| (e.mode(), e.id().to_hex()))
                .unwrap_or((0, ZERO_OID_HEX.to_string()));
            let sub = if m1 == 0o160000 || m2 == 0o160000 || m3 == 0o160000 {
                "S..."
            } else {
                "N..."
            };
            write!(
                out,
                "u {}{} {} {:06o} {:06o} {:06o} {:06o} {} {} {} ",
                x, y, sub, m1, m2, m3, wt_mode, h1, h2, h3
            )?;
            write_v2_path(out, repo, &entry.path, false, nul_terminated)?;
            out.write_all(term)?;
            continue;
        }

        let head_key = entry.orig_path.as_deref().unwrap_or(&entry.path);
        let (mh, hh) = head_map
            .get(head_key)
            .map(|(m, id)| (*m, id.to_hex()))
            .unwrap_or((0, ZERO_OID_HEX.to_string()));
        let (mi, hi) = index
            .get(&entry.path, 0)
            .map(|e| (e.mode(), e.id().to_hex()))
            .unwrap_or((0, ZERO_OID_HEX.to_string()));
        let sub = if mh == 0o160000 || mi == 0o160000 {
            "S..."
        } else {
            "N..."
        };

        if let Some(ref orig) = entry.orig_path {
            let score = if entry.index_state == StatusState::Copied {
                "C100"
            } else {
                "R100"
            };
            write!(
                out,
                "2 {}{} {} {:06o} {:06o} {:06o} {} {} {} ",
                x, y, sub, mh, mi, wt_mode, hh, hi, score
            )?;
            write_v2_path(out, repo, &entry.path, false, nul_terminated)?;
            out.write_all(if nul_terminated { b"\0" } else { b"\t" })?;
            write_v2_path(out, repo, orig, false, nul_terminated)?;
            out.write_all(term)?;
        } else {
            write!(
                out,
                "1 {}{} {} {:06o} {:06o} {:06o} {} {} ",
                x, y, sub, mh, mi, wt_mode, hh, hi
            )?;
            write_v2_path(out, repo, &entry.path, false, nul_terminated)?;
            out.write_all(term)?;
        }
    }

    Ok(())
}

fn write_v2_path<W: Write>(
    out: &mut W,
    repo: &Repo,
    rel: &[u8],
    is_dir: bool,
    nul_terminated: bool,
) -> Result<(), CliError> {
    let mut full = rel.to_vec();
    if is_dir && !full.ends_with(b"/") {
        full.push(b'/');
    }
    if nul_terminated {
        out.write_all(&full)?;
    } else {
        out.write_all(quote_path_for_config(&full, repo.config()).as_bytes())?;
    }
    Ok(())
}

fn write_status_long<W: Write>(
    out: &mut W,
    repo: &Repo,
    report: &StatusReport,
    show_stash: bool,
    relative_paths: bool,
) -> Result<(), CliError> {
    let display_comment_prefix = config_bool(repo.config(), "status.displaycommentprefix", false);
    if display_comment_prefix {
        let comment_char = repo
            .config()
            .get("core.commentchar")
            .and_then(|s| {
                if s.is_empty() || s.eq_ignore_ascii_case("auto") {
                    None
                } else {
                    s.chars().next()
                }
            })
            .unwrap_or('#');
        let mut body: Vec<u8> = Vec::new();
        let mut trailer: Vec<u8> = Vec::new();
        write_status_long_inner(
            &mut body,
            &mut trailer,
            repo,
            report,
            show_stash,
            relative_paths,
        )?;
        let text = String::from_utf8_lossy(&body);
        for line in text.split('\n') {
            if line.is_empty() {
                writeln!(out, "{}", comment_char)?;
            } else if line.starts_with('\t') {
                writeln!(out, "{}{}", comment_char, line)?;
            } else {
                writeln!(out, "{} {}", comment_char, line)?;
            }
        }
        out.write_all(&trailer)?;
        return Ok(());
    }
    let mut trailer: Vec<u8> = Vec::new();
    write_status_long_inner(out, &mut trailer, repo, report, show_stash, relative_paths)?;
    out.write_all(&trailer)?;
    Ok(())
}

fn write_status_long_inner<W: Write>(
    out: &mut W,
    trailer: &mut Vec<u8>,
    repo: &Repo,
    report: &StatusReport,
    show_stash: bool,
    relative_paths: bool,
) -> Result<(), CliError> {
    match &report.branch {
        Some(branch) => writeln!(out, "On branch {}", branch)?,
        None => {
            if let Some(oid) = report.head {
                let short = abbrev_oid(repo.odb(), repo.config(), &oid, None);
                writeln!(out, "HEAD detached at {}", short)?;
            } else {
                writeln!(out, "Not currently on any branch.")?;
            }
        }
    }

    if let Some(ref up) = report.upstream {
        match report.ahead_behind {
            None => writeln!(
                out,
                "Your branch is based on '{}', but the upstream is gone.\n  (use \"git branch --unset-upstream\" to fixup)",
                up
            )?,
            Some((0, 0)) => writeln!(out, "Your branch is up to date with '{}'.", up)?,
            Some((a, 0)) => writeln!(
                out,
                "Your branch is ahead of '{}' by {} commit{}.\n  (use \"git push\" to publish your local commits)",
                up,
                a,
                if a == 1 { "" } else { "s" }
            )?,
            Some((0, b)) => writeln!(
                out,
                "Your branch is behind '{}' by {} commit{}, and can be fast-forwarded.\n  (use \"git pull\" to update your local branch)",
                up,
                b,
                if b == 1 { "" } else { "s" }
            )?,
            Some((a, b)) => writeln!(
                out,
                "Your branch and '{}' have diverged,\nand have {} and {} different commits each, respectively.\n  (use \"git pull\" to merge the remote branch into yours)",
                up, a, b
            )?,
        }
    }

    if report.head.is_none() {
        writeln!(out, "\nNo commits yet")?;
    }

    // In-progress repository states.
    let gd = repo.paths().git_dir();
    if gd.join("MERGE_HEAD").exists() {
        writeln!(out, "You have unmerged paths.\n  (fix conflicts and run \"git commit\")")?;
    } else if gd.join("CHERRY_PICK_HEAD").exists() {
        writeln!(out, "You are currently cherry-picking.")?;
    } else if gd.join("REVERT_HEAD").exists() {
        writeln!(out, "You are currently reverting.")?;
    } else if gd.join("rebase-merge").is_dir() || gd.join("rebase-apply").is_dir() {
        writeln!(out, "You are currently rebasing.")?;
    }

    let mut staged: Vec<&StatusEntry> = Vec::new();
    let mut unmerged: Vec<&StatusEntry> = Vec::new();
    let mut unstaged: Vec<&StatusEntry> = Vec::new();
    let mut untracked: Vec<&StatusEntry> = Vec::new();
    let mut ignored: Vec<&StatusEntry> = Vec::new();

    for e in &report.entries {
        if e.index_state == StatusState::Untracked && e.worktree_state == StatusState::Untracked {
            untracked.push(e);
        } else if e.index_state == StatusState::Ignored && e.worktree_state == StatusState::Ignored {
            ignored.push(e);
        } else if e.is_unmerged() {
            unmerged.push(e);
        } else {
            if e.index_state != StatusState::Unmodified {
                staged.push(e);
            }
            if e.worktree_state != StatusState::Unmodified {
                unstaged.push(e);
            }
        }
    }

    if !staged.is_empty() {
        writeln!(out, "\nChanges to be committed:")?;
        for e in &staged {
            let label = match e.index_state {
                StatusState::Added => "new file:",
                StatusState::Modified => "modified:",
                StatusState::Deleted => "deleted:",
                StatusState::Renamed => "renamed:",
                StatusState::Copied => "copied:",
                StatusState::TypeChanged => "typechange:",
                _ => "modified:",
            };
            if let Some(ref orig) = e.orig_path {
                writeln!(
                    out,
                    "\t{:<12}{} -> {}",
                    label,
                    format_display_path(repo, orig, relative_paths, true),
                    format_display_path(repo, &e.path, relative_paths, true)
                )?;
            } else {
                writeln!(
                    out,
                    "\t{:<12}{}",
                    label,
                    format_display_path(repo, &e.path, relative_paths, true)
                )?;
            }
        }
    }

    if !unmerged.is_empty() {
        writeln!(out, "\nUnmerged paths:")?;
        for e in &unmerged {
            let label = match (e.index_state, e.worktree_state) {
                (StatusState::Deleted, StatusState::Deleted) => "both deleted:",
                (StatusState::Added, StatusState::Unmerged) => "added by us:",
                (StatusState::Unmerged, StatusState::Deleted) => "deleted by them:",
                (StatusState::Unmerged, StatusState::Added) => "added by them:",
                (StatusState::Deleted, StatusState::Unmerged) => "deleted by us:",
                (StatusState::Added, StatusState::Added) => "both added:",
                _ => "both modified:",
            };
            writeln!(
                out,
                "\t{:<17}{}",
                label,
                format_display_path(repo, &e.path, relative_paths, true)
            )?;
        }
    }

    if !unstaged.is_empty() {
        writeln!(out, "\nChanges not staged for commit:")?;
        for e in &unstaged {
            let label = match e.worktree_state {
                StatusState::Modified => "modified:",
                StatusState::Deleted => "deleted:",
                StatusState::TypeChanged => "typechange:",
                StatusState::Added => "new file:",
                _ => "modified:",
            };
            writeln!(
                out,
                "\t{:<12}{}",
                label,
                format_display_path(repo, &e.path, relative_paths, true)
            )?;
        }
    }

    if !untracked.is_empty() {
        writeln!(out, "\nUntracked files:")?;
        for e in &untracked {
            let mut disp = format_display_path(repo, &e.path, relative_paths, true);
            if e.is_dir && !disp.ends_with('/') {
                disp.push('/');
            }
            writeln!(out, "\t{}", disp)?;
        }
    }

    if !ignored.is_empty() {
        writeln!(out, "\nIgnored files:")?;
        for e in &ignored {
            let mut disp = format_display_path(repo, &e.path, relative_paths, true);
            if e.is_dir && !disp.ends_with('/') {
                disp.push('/');
            }
            writeln!(out, "\t{}", disp)?;
        }
    }

    if show_stash {
        let n = count_stash_entries(repo);
        if n > 0 {
            writeln!(
                out,
                "\nYour stash currently has {} entr{}",
                n,
                if n == 1 { "y" } else { "ies" }
            )?;
        }
    }

    if staged.is_empty() && unmerged.is_empty() {
        if !unstaged.is_empty() {
            writeln!(
                trailer,
                "\nno changes added to commit (use \"git add\" and/or \"git commit -a\")"
            )?;
        } else if !untracked.is_empty() {
            writeln!(
                trailer,
                "\nnothing added to commit but untracked files present (use \"git add\" to track)"
            )?;
        } else if report.head.is_none() {
            writeln!(
                trailer,
                "nothing to commit (create/copy files and use \"git add\" to track)"
            )?;
        } else {
            writeln!(trailer, "nothing to commit, working tree clean")?;
        }
    }

    Ok(())
}

// ============================================================================
// 6 & 7. `git checkout` and `git switch`
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrackMode {
    Auto,
    Direct,
    Inherit,
    None,
}

fn find_dwim_remote_branch(repo: &Repo, branch: &str) -> Option<(String, String, ObjectId)> {
    let refs = repo.refs().list("refs/remotes/").ok()?;
    let mut matches: Vec<(String, String, ObjectId)> = Vec::new();
    for entry in refs {
        let full = entry.name().as_str();
        let Some(rest) = full.strip_prefix("refs/remotes/") else {
            continue;
        };
        let Some((remote, rem_branch)) = rest.split_once('/') else {
            continue;
        };
        if rem_branch == "HEAD" {
            continue;
        }
        if rem_branch == branch {
            if let Ok(Some(oid)) = repo.refs().resolve(full) {
                matches.push((remote.to_string(), rem_branch.to_string(), oid));
            }
        }
    }
    if matches.len() == 1 {
        Some(matches.remove(0))
    } else {
        None
    }
}

fn check_branch_checked_out_elsewhere(repo: &Repo, branch: &str) -> Result<(), CliError> {
    let full = format!("refs/heads/{}", branch);
    let current_wt = repo
        .paths()
        .work_tree()
        .and_then(|p| fs::canonicalize(p).ok());
    let list = WorktreeOps::new(repo.paths()).list()?;
    for info in list.worktrees {
        if info.branch.as_deref() == Some(full.as_str()) {
            let other = fs::canonicalize(&info.path).unwrap_or_else(|_| info.path.clone());
            if current_wt.as_ref() != Some(&other) {
                return Err(CliError::fatal(format!(
                    "'{}' is already checked out at '{}'",
                    branch,
                    info.path.display()
                )));
            }
        }
    }
    Ok(())
}

fn setup_branch_tracking(
    repo: &Repo,
    new_branch: &str,
    start_point_str: Option<&str>,
    track: TrackMode,
    quiet: bool,
) -> Result<(), CliError> {
    if track == TrackMode::None {
        return Ok(());
    }
    let Some(sp) = start_point_str else {
        return Ok(());
    };
    let auto_merge = repo
        .config()
        .get("branch.autosetupmerge")
        .unwrap_or_else(|| "true".to_string());
    let auto_lower = auto_merge.trim().to_ascii_lowercase();

    // Check if start_point is a remote-tracking branch `refs/remotes/<remote>/<branch>` or `<remote>/<branch>`.
    let remote_ref = if sp.starts_with("refs/remotes/") {
        if repo.refs().resolve(sp)?.is_some() {
            Some(sp.to_string())
        } else {
            None
        }
    } else {
        let cand = format!("refs/remotes/{}", sp);
        if repo.refs().resolve(&cand)?.is_some() {
            Some(cand)
        } else {
            None
        }
    };

    let cfg_path = repo.paths().common_dir().join("config");
    if let Some(ref full_remote) = remote_ref {
        if track == TrackMode::Auto && matches!(auto_lower.as_str(), "false" | "no" | "off" | "0") {
            return Ok(());
        }
        if let Some(rest) = full_remote.strip_prefix("refs/remotes/") {
            if let Some((remote, rem_branch)) = rest.split_once('/') {
                Config::set_in_file(&cfg_path, &format!("branch.{}.remote", new_branch), remote, true)?;
                Config::set_in_file(
                    &cfg_path,
                    &format!("branch.{}.merge", new_branch),
                    &format!("refs/heads/{}", rem_branch),
                    true,
                )?;
                if !quiet {
                    println!(
                        "branch '{}' set up to track '{}/{}'.",
                        new_branch, remote, rem_branch
                    );
                }
            }
        }
        return Ok(());
    }

    // Local branch tracking if explicitly `--track` or `branch.autoSetupMerge = always`.
    let local_ref = if sp.starts_with("refs/heads/") {
        sp.to_string()
    } else {
        format!("refs/heads/{}", sp)
    };
    if repo.refs().resolve(&local_ref)?.is_some() {
        let should_track = matches!(track, TrackMode::Direct | TrackMode::Inherit)
            || auto_lower == "always";
        if should_track {
            let short_src = local_ref.strip_prefix("refs/heads/").unwrap_or(&local_ref);
            if track == TrackMode::Inherit {
                if let (Some(r), Some(m)) = (
                    repo.config().get(&format!("branch.{}.remote", short_src)),
                    repo.config().get(&format!("branch.{}.merge", short_src)),
                ) {
                    Config::set_in_file(&cfg_path, &format!("branch.{}.remote", new_branch), &r, true)?;
                    Config::set_in_file(&cfg_path, &format!("branch.{}.merge", new_branch), &m, true)?;
                    if !quiet {
                        println!("branch '{}' set up to track '{}'.", new_branch, m);
                    }
                    return Ok(());
                }
            }
            Config::set_in_file(&cfg_path, &format!("branch.{}.remote", new_branch), ".", true)?;
            Config::set_in_file(&cfg_path, &format!("branch.{}.merge", new_branch), &local_ref, true)?;
            if !quiet {
                println!("branch '{}' set up to track '{}'.", new_branch, short_src);
            }
        }
    }
    Ok(())
}

/// Performs a 3-way merge checkout (`git checkout -m` / `git switch -m`) when switching trees
/// with dirty local changes that would otherwise conflict with the target tree.
fn checkout_tree_with_merge(
    repo: &Repo,
    index: &mut Index,
    old_tree_id: Option<&ObjectId>,
    target_tree_id: &ObjectId,
    target_label: &str,
    conflict_style: ConflictStyle,
) -> Result<(), CliError> {
    let wt = repo.work_tree()?;
    let old_map = match old_tree_id {
        Some(tid) => flatten_tree(repo.odb(), tid)?,
        None => BTreeMap::new(),
    };
    let target_map = flatten_tree(repo.odb(), target_tree_id)?;

    let mut dirty_paths: BTreeMap<Vec<u8>, (Vec<u8>, u32)> = BTreeMap::new();

    let mut all_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    for k in old_map.keys() {
        all_paths.insert(k.clone());
    }
    for k in target_map.keys() {
        all_paths.insert(k.clone());
    }
    for e in index.entries() {
        all_paths.insert(e.path().to_vec());
    }

    for rel in &all_paths {
        let old_e = old_map.get(rel).copied();
        let tgt_e = target_map.get(rel).copied();
        if old_e == tgt_e {
            continue;
        }
        // Check if worktree/index has local changes compared to old_e.
        let fs_path = join_wt(wt, rel);
        let idx_e = index.get(rel, 0).cloned();
        let is_locally_dirty = match (&idx_e, &old_e) {
            (Some(ie), Some((om, ooid))) => {
                if ie.mode() != *om || ie.id() != ooid {
                    true
                } else {
                    is_index_entry_dirty_in_wt(ie, wt)?
                }
            }
            (Some(_), None) | (None, Some(_)) => true,
            (None, None) => fs::symlink_metadata(&fs_path).is_ok(),
        };
        if is_locally_dirty {
            if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                if meta.is_file() {
                    let bytes = fs::read(&fs_path)?;
                    let mode = if (meta.permissions().mode() & 0o111) != 0 {
                        0o100755
                    } else {
                        0o100644
                    };
                    dirty_paths.insert(rel.clone(), (bytes, mode));
                }
            }
        }
    }

    // First try normal safe checkout_tree if no conflicting dirty files.
    if dirty_paths.is_empty() {
        checkout_tree_case_aware(
            repo,
            index,
            old_tree_id,
            target_tree_id,
            &CheckoutTreeOptions::safe(),
        )?;
        return Ok(());
    }

    // Force-switch tree first, then replay 3-way blob merges on dirty paths.
    checkout_tree_case_aware(
        repo,
        index,
        old_tree_id,
        target_tree_id,
        &CheckoutTreeOptions::forced(),
    )?;

    for (rel, (ours_bytes, ours_mode)) in dirty_paths {
        let base_entry = old_map.get(&rel).copied();
        let theirs_entry = target_map.get(&rel).copied();
        let base_bytes = match base_entry {
            Some((_, oid)) => read_blob_bytes(repo.odb(), &oid)?,
            None => Vec::new(),
        };
        let theirs_bytes = match theirs_entry {
            Some((_, oid)) => read_blob_bytes(repo.odb(), &oid)?,
            None => Vec::new(),
        };
        let mut m_opts = BlobMergeOptions::default();
        m_opts.style = conflict_style;
        m_opts.ours_label = "local".to_string();
        m_opts.base_label = "base".to_string();
        m_opts.theirs_label = target_label.to_string();

        let merged = merge_blobs(&base_bytes, &ours_bytes, &theirs_bytes, &m_opts)?;
        let dest = join_wt(wt, &rel);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&dest, &merged.content)?;
        let _ = fs::set_permissions(&dest, fs::Permissions::from_mode(if ours_mode == 0o100755 { 0o755 } else { 0o644 }));

        if merged.conflicts > 0 {
            index.remove(&rel, None);
            if let Some((bm, boid)) = base_entry {
                index.insert(IndexEntry::new(
                    StatData::default(),
                    bm,
                    boid,
                    1,
                    rel.clone(),
                    EntryFlags::new(),
                ));
            }
            let ours_oid = repo.odb().write(ObjectKind::Blob, &ours_bytes)?;
            index.insert(IndexEntry::new(
                StatData::default(),
                ours_mode,
                ours_oid,
                2,
                rel.clone(),
                EntryFlags::new(),
            ));
            if let Some((tm, toid)) = theirs_entry {
                index.insert(IndexEntry::new(
                    StatData::default(),
                    tm,
                    toid,
                    3,
                    rel.clone(),
                    EntryFlags::new(),
                ));
            }
        }
    }

    Ok(())
}

/// Recreates conflict markers from index stages 1/2/3 (`git checkout -m -- <paths>` / `git restore -m <paths>`).
fn recreate_conflicts_from_index(
    repo: &Repo,
    index: &Index,
    filter: &Pathspec,
    conflict_style: ConflictStyle,
) -> Result<usize, CliError> {
    let wt = repo.work_tree()?;
    let mut paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    for e in index.entries() {
        if e.stage() > 0 && filter.matches(e.path(), false) {
            paths.insert(e.path().to_vec());
        }
    }
    let mut count = 0usize;
    for rel in paths {
        let base_bytes = match index.get(&rel, 1) {
            Some(e) => read_blob_bytes(repo.odb(), e.id())?,
            None => Vec::new(),
        };
        let ours_bytes = match index.get(&rel, 2) {
            Some(e) => read_blob_bytes(repo.odb(), e.id())?,
            None => Vec::new(),
        };
        let theirs_bytes = match index.get(&rel, 3) {
            Some(e) => read_blob_bytes(repo.odb(), e.id())?,
            None => Vec::new(),
        };
        let mut m_opts = BlobMergeOptions::default();
        m_opts.style = conflict_style;
        m_opts.ours_label = "ours".to_string();
        m_opts.base_label = "base".to_string();
        m_opts.theirs_label = "theirs".to_string();
        let merged = merge_blobs(&base_bytes, &ours_bytes, &theirs_bytes, &m_opts)?;
        let dest = join_wt(wt, &rel);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&dest, &merged.content)?;
        count += 1;
    }
    Ok(count)
}

/// Performs overlay path restoration from a source tree (updating only paths present in `source_tree`
/// without deleting paths absent in `source_tree`).
fn restore_paths_overlay(
    repo: &Repo,
    index: &mut Index,
    source_tree: &ObjectId,
    filter: &Pathspec,
    staged: bool,
    worktree: bool,
) -> Result<usize, CliError> {
    let wt = repo.work_tree()?;
    let tree_map = flatten_tree(repo.odb(), source_tree)?;
    let mut matched = Vec::new();
    for (path, (mode, oid)) in tree_map {
        if filter.matches(&path, false) {
            matched.push((path, mode, oid));
        }
    }
    if matched.is_empty() {
        return Err(CliError::fatal("pathspec did not match any file(s) known to git"));
    }
    for (path, mode, oid) in &matched {
        if worktree {
            materialize_blob_to_wt(repo.odb(), wt, path, *mode, oid)?;
        }
        if staged {
            let stat = if worktree {
                fs::symlink_metadata(join_wt(wt, path))
                    .map(|m| StatData::from_metadata(&m))
                    .unwrap_or_default()
            } else {
                StatData::default()
            };
            index.remove(path, None);
            let ent = IndexEntry::new(stat, *mode, *oid, 0, path.clone(), EntryFlags::new());
            index.insert(ent);
        }
    }
    Ok(matched.len())
}

#[allow(clippy::too_many_arguments)]
fn perform_branch_switch(
    repo: &Repo,
    target_arg: Option<&str>,
    create_branch: Option<&str>,
    force_create_branch: bool,
    orphan_branch: Option<&str>,
    detach: bool,
    force: bool,
    merge_local: bool,
    track: TrackMode,
    guess: bool,
    ignore_other_worktrees: bool,
    conflict_style: ConflictStyle,
    quiet: bool,
    is_switch_cmd: bool,
) -> Result<i32, CliError> {
    let wt = repo.work_tree()?.to_path_buf();
    let mut index = read_or_empty_index(repo)?;
    let old_head_label = current_head_label(repo);
    let old_head_oid = read_head_commit_oid(repo)?.unwrap_or_else(ObjectId::null);
    let old_tree_id = read_head_tree_oid(repo)?;

    // 1. Handle `--orphan <new-branch> [<start-point>]`
    if let Some(orphan_name) = orphan_branch {
        if !RefName::is_valid_branch_name(orphan_name) {
            return Err(CliError::fatal(format!(
                "'{}' is not a valid branch name",
                orphan_name
            )));
        }
        let full_ref = format!("refs/heads/{}", orphan_name);
        if repo.refs().resolve(&full_ref)?.is_some() {
            return Err(CliError::fatal(format!(
                "a branch named '{}' already exists",
                orphan_name
            )));
        }
        if is_switch_cmd {
            // `git switch --orphan`: remove all tracked files from index and worktree.
            if !force && index.has_conflicts() {
                return Err(CliError::fatal("cannot switch branch with unmerged files"));
            }
            let tracked: Vec<Vec<u8>> = index.entries().iter().map(|e| e.path().to_vec()).collect();
            for rel in &tracked {
                let fs_path = join_wt(&wt, rel);
                if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                    if !meta.is_dir() {
                        let _ = fs::remove_file(&fs_path);
                        prune_empty_parents(&wt, &fs_path);
                    }
                }
            }
            index = Index::new();
            let _ = index.set_version(crate::cmd::index::default_fresh_index_version(repo.config()));
            write_index(repo, &mut index)?;
        } else if let Some(sp) = target_arg {
            let sp_resolved = resolve_at_minus_syntax(repo, sp).unwrap_or_else(|| sp.to_string());
            let sp_oid = resolve_rev(repo, &sp_resolved)?;
            let target_tree = peel_to_tree(repo.odb(), &sp_oid)?;
            let co_opts = if force {
                CheckoutTreeOptions::forced()
            } else {
                CheckoutTreeOptions::safe()
            };
            checkout_tree_case_aware(
                repo,
                &mut index,
                old_tree_id.as_ref(),
                &target_tree,
                &co_opts,
            )?;
            write_index(repo, &mut index)?;
        }
        let log_msg = format!("checkout: moving from {} to {}", old_head_label, orphan_name);
        update_head(
            repo.paths(),
            &HeadTarget::Orphan(orphan_name.to_string()),
            Some(&log_msg),
        )?;
        if !quiet {
            eprintln!("Switched to a new branch '{}'", orphan_name);
        }
        return Ok(0);
    }

    // 2. Handle `-b`/`-B` (or `switch -c`/`-C`)
    if let Some(new_branch) = create_branch {
        if !RefName::is_valid_branch_name(new_branch) {
            return Err(CliError::fatal(format!(
                "'{}' is not a valid branch name",
                new_branch
            )));
        }
        let full_ref = format!("refs/heads/{}", new_branch);
        let already_exists = repo.refs().resolve(&full_ref)?.is_some();
        if already_exists && !force_create_branch {
            return Err(CliError::fatal(format!(
                "a branch named '{}' already exists",
                new_branch
            )));
        }
        if already_exists && !ignore_other_worktrees {
            check_branch_checked_out_elsewhere(repo, new_branch)?;
        }

        let sp_resolved = target_arg
            .map(|s| resolve_at_minus_syntax(repo, s).unwrap_or_else(|| s.to_string()));
        if sp_resolved.is_none() && read_head_commit_oid(repo)?.is_none() {
            if already_exists {
                return Err(CliError::fatal("You are on a branch yet to be born"));
            }
            let log_msg = format!("checkout: moving from {} to {}", old_head_label, new_branch);
            update_head(
                repo.paths(),
                &HeadTarget::Orphan(new_branch.to_string()),
                Some(&log_msg),
            )?;
            if !quiet {
                eprintln!("Switched to a new branch '{}'", new_branch);
            }
            return Ok(0);
        }
        let start_oid = match sp_resolved.as_deref() {
            Some(sp) => {
                let raw = resolve_rev(repo, sp)?;
                peel_to_commit(repo.odb(), &raw)?
            }
            None => read_head_commit_oid(repo)?
                .ok_or_else(|| CliError::fatal("You are on a branch yet to be born"))?,
        };
        let target_tree = peel_to_tree(repo.odb(), &start_oid)?;

        if merge_local && !force {
            checkout_tree_with_merge(
                repo,
                &mut index,
                old_tree_id.as_ref(),
                &target_tree,
                new_branch,
                conflict_style,
            )?;
        } else {
            let co_opts = if force {
                CheckoutTreeOptions::forced()
            } else {
                CheckoutTreeOptions::safe()
            };
            checkout_tree_case_aware(
                repo,
                &mut index,
                old_tree_id.as_ref(),
                &target_tree,
                &co_opts,
            )?;
        }
        write_index(repo, &mut index)?;

        let start_label = target_arg.unwrap_or("HEAD");
        let branch_log_msg = if already_exists && force_create_branch {
            format!("branch: Reset to {}", start_label)
        } else {
            format!("branch: Created from {}", start_label)
        };
        let branch_ref = RefName::new(&full_ref)?;
        let old_branch_oid = repo.refs().resolve(&full_ref)?.unwrap_or_else(ObjectId::null);
        let expected = if force_create_branch {
            None
        } else {
            Some(ObjectId::null())
        };
        let who = resolve_reflog_signature(repo);
        repo.refs()
            .update(&branch_ref, &start_oid, expected.as_ref(), None)?;
        if should_log_ref(repo, &full_ref, false) {
            repo.refs().append_reflog(
                &full_ref,
                &old_branch_oid,
                &start_oid,
                &who,
                &branch_log_msg,
            )?;
        }
        let head_log_msg = format!("checkout: moving from {} to {}", old_head_label, new_branch);
        update_head(
            repo.paths(),
            &HeadTarget::Branch(new_branch.to_string()),
            None,
        )?;
        if should_log_ref(repo, "HEAD", false) {
            repo.refs()
                .append_reflog("HEAD", &old_head_oid, &start_oid, &who, &head_log_msg)?;
        }
        setup_branch_tracking(repo, new_branch, sp_resolved.as_deref(), track, quiet)?;
        if !quiet {
            if already_exists && force_create_branch {
                eprintln!("Switched to and reset branch '{}'", new_branch);
            } else {
                eprintln!("Switched to a new branch '{}'", new_branch);
            }
        }
        return Ok(0);
    }

    // 3. Handle switching to existing branch / DWIM remote branch / detached commit
    let raw_target = match target_arg {
        Some(t) => t,
        None => {
            if detach {
                "HEAD"
            } else if force {
                // `git checkout -f` with no target resets worktree to HEAD.
                let head_oid = read_head_commit_oid(repo)?
                    .ok_or_else(|| CliError::fatal("You are on a branch yet to be born"))?;
                let target_tree = peel_to_tree(repo.odb(), &head_oid)?;
                checkout_tree_case_aware(
                    repo,
                    &mut index,
                    old_tree_id.as_ref(),
                    &target_tree,
                    &CheckoutTreeOptions::forced(),
                )?;
                write_index(repo, &mut index)?;
                return Ok(0);
            } else {
                // `git checkout` with no args prints nothing (or local mods) and exits 0.
                return Ok(0);
            }
        }
    };

    let resolved_target = if raw_target == "-" || raw_target.starts_with("@{-") {
        resolve_at_minus_syntax(repo, raw_target).ok_or_else(|| {
            CliError::fatal(format!("invalid reference: {}", raw_target))
        })?
    } else {
        raw_target.to_string()
    };

    let local_branch_ref = format!("refs/heads/{}", resolved_target);
    let is_local_branch = !detach && repo.refs().resolve(&local_branch_ref)?.is_some();

    if is_local_branch {
        if !ignore_other_worktrees {
            check_branch_checked_out_elsewhere(repo, &resolved_target)?;
        }
        let target_oid = repo.refs().resolve(&local_branch_ref)?.unwrap();
        let target_tree = peel_to_tree(repo.odb(), &target_oid)?;
        let already_on = matches!(
            repo.refs().read_head()?,
            Head::Attached { ref refname, .. } if refname == &local_branch_ref
        );

        if merge_local && !force {
            checkout_tree_with_merge(
                repo,
                &mut index,
                old_tree_id.as_ref(),
                &target_tree,
                &resolved_target,
                conflict_style,
            )?;
        } else {
            let co_opts = if force {
                CheckoutTreeOptions::forced()
            } else {
                CheckoutTreeOptions::safe()
            };
            checkout_tree_case_aware(
                repo,
                &mut index,
                old_tree_id.as_ref(),
                &target_tree,
                &co_opts,
            )?;
        }
        write_index(repo, &mut index)?;

        if !already_on {
            let log_msg = format!(
                "checkout: moving from {} to {}",
                old_head_label, resolved_target
            );
            update_head(
                repo.paths(),
                &HeadTarget::Branch(resolved_target.clone()),
                None,
            )?;
            if should_log_ref(repo, "HEAD", false) {
                let who = resolve_reflog_signature(repo);
                repo.refs()
                    .append_reflog("HEAD", &old_head_oid, &target_oid, &who, &log_msg)?;
            }
        }
        if !quiet {
            if already_on {
                eprintln!("Already on '{}'", resolved_target);
            } else {
                eprintln!("Switched to branch '{}'", resolved_target);
            }
        }
        return Ok(0);
    }

    // Check DWIM remote tracking branch if not detached and `--guess` enabled.
    let mut dwim_hit = None;
    if !detach && guess && resolve_rev(repo, &resolved_target).is_err() {
        dwim_hit = find_dwim_remote_branch(repo, &resolved_target);
    }
    if let Some((remote, rem_branch, rem_oid)) = dwim_hit {
        let target_commit = peel_to_commit(repo.odb(), &rem_oid)?;
        let target_tree = peel_to_tree(repo.odb(), &target_commit)?;
        if merge_local && !force {
            checkout_tree_with_merge(
                repo,
                &mut index,
                old_tree_id.as_ref(),
                &target_tree,
                &resolved_target,
                conflict_style,
            )?;
        } else {
            let co_opts = if force {
                CheckoutTreeOptions::forced()
            } else {
                CheckoutTreeOptions::safe()
            };
            checkout_tree_case_aware(
                repo,
                &mut index,
                old_tree_id.as_ref(),
                &target_tree,
                &co_opts,
            )?;
        }
        write_index(repo, &mut index)?;
        let remote_spec = format!("refs/remotes/{}/{}", remote, rem_branch);
        let branch_full = format!("refs/heads/{}", resolved_target);
        let branch_ref = RefName::new(&branch_full)?;
        let branch_log_msg = format!("branch: Created from {}", remote_spec);
        let head_log_msg = format!(
            "checkout: moving from {} to {}",
            old_head_label, resolved_target
        );
        let who = resolve_reflog_signature(repo);
        repo.refs()
            .update(&branch_ref, &target_commit, Some(&ObjectId::null()), None)?;
        if should_log_ref(repo, &branch_full, false) {
            repo.refs().append_reflog(
                &branch_full,
                &ObjectId::null(),
                &target_commit,
                &who,
                &branch_log_msg,
            )?;
        }
        update_head(
            repo.paths(),
            &HeadTarget::Branch(resolved_target.clone()),
            None,
        )?;
        if should_log_ref(repo, "HEAD", false) {
            repo.refs()
                .append_reflog("HEAD", &old_head_oid, &target_commit, &who, &head_log_msg)?;
        }
        setup_branch_tracking(repo, &resolved_target, Some(&remote_spec), track, quiet)?;
        if !quiet {
            eprintln!("Switched to a new branch '{}'", resolved_target);
        }
        return Ok(0);
    }

    // Otherwise resolve as commit-ish for detached HEAD.
    if is_switch_cmd && !detach {
        return Err(CliError::fatal(format!(
            "a branch is expected, got commit '{}'\nhint: If you want to detach HEAD at the named commit, try again with the --detach option.",
            resolved_target
        )));
    }

    let raw_oid = resolve_rev(repo, &resolved_target)
        .map_err(|_| CliError::fatal(format!("invalid reference: {}", resolved_target)))?;
    let target_commit = peel_to_commit(repo.odb(), &raw_oid)?;
    let target_tree = peel_to_tree(repo.odb(), &target_commit)?;

    if merge_local && !force {
        checkout_tree_with_merge(
            repo,
            &mut index,
            old_tree_id.as_ref(),
            &target_tree,
            &resolved_target,
            conflict_style,
        )?;
    } else {
        let co_opts = if force {
            CheckoutTreeOptions::forced()
        } else {
            CheckoutTreeOptions::safe()
        };
        checkout_tree_case_aware(
            repo,
            &mut index,
            old_tree_id.as_ref(),
            &target_tree,
            &co_opts,
        )?;
    }
    write_index(repo, &mut index)?;

    let log_msg = format!(
        "checkout: moving from {} to {}",
        old_head_label, resolved_target
    );
    update_head(repo.paths(), &HeadTarget::Detach(target_commit), None)?;
    if should_log_ref(repo, "HEAD", false) {
        let who = resolve_reflog_signature(repo);
        repo.refs()
            .append_reflog("HEAD", &old_head_oid, &target_commit, &who, &log_msg)?;
    }
    if !quiet {
        let short = abbrev_oid(repo.odb(), repo.config(), &target_commit, None);
        let subj = commit_subject(repo.odb(), &target_commit);
        eprintln!("Note: switching to '{}'.", resolved_target);
        eprintln!("HEAD is now at {} {}", short, subj);
    }
    Ok(0)
}

fn cmd_checkout(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut create_branch: Option<String> = None;
    let mut force_create_branch = false;
    let mut orphan_branch: Option<String> = None;
    let mut detach = false;
    let mut force = false;
    let mut merge_flag = false;
    let mut ours = false;
    let mut theirs = false;
    let mut conflict_style_arg: Option<String> = None;
    let mut track = TrackMode::Auto;
    let mut guess_explicit: Option<bool> = None;
    let mut overlay_explicit: Option<bool> = None;
    let mut ignore_other_worktrees = false;
    let mut ignore_skip_worktree_bits = false;
    let mut quiet = false;
    let mut pathspec_from_file: Option<PathBuf> = None;
    let mut pathspec_file_nul = false;

    let mut before_dd: Vec<String> = Vec::new();
    let mut after_dd_paths: Vec<String> = Vec::new();
    let mut saw_dd = false;

    let mut i = 0;
    while i < args.len() {
        if saw_dd {
            after_dd_paths.push(args[i].clone());
            i += 1;
            continue;
        }
        let arg = args[i].as_str();
        if arg == "--" {
            saw_dd = true;
            i += 1;
            continue;
        }
        if parse_pathspec_flag(args, &mut i, &mut pathspec_from_file, &mut pathspec_file_nul)? {
            continue;
        }
        match arg {
            "-b" => {
                let name = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("switch 'b' requires a value"))?;
                create_branch = Some(name.clone());
                force_create_branch = false;
                i += 1;
            }
            "-B" => {
                let name = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("switch 'B' requires a value"))?;
                create_branch = Some(name.clone());
                force_create_branch = true;
                i += 1;
            }
            "--orphan" => {
                let name = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--orphan' requires a value"))?;
                orphan_branch = Some(name.clone());
                i += 1;
            }
            s if s.starts_with("--orphan=") => {
                orphan_branch = Some(s["--orphan=".len()..].to_string());
            }
            "-d" | "--detach" => detach = true,
            "-f" | "--force" => force = true,
            "-m" | "--merge" => merge_flag = true,
            "--ours" => ours = true,
            "--theirs" => theirs = true,
            "--conflict" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--conflict' requires a value"))?;
                conflict_style_arg = Some(v.clone());
                merge_flag = true;
                i += 1;
            }
            s if s.starts_with("--conflict=") => {
                conflict_style_arg = Some(s["--conflict=".len()..].to_string());
                merge_flag = true;
            }
            "-t" | "--track" | "--track=direct" => track = TrackMode::Direct,
            "--track=inherit" => track = TrackMode::Inherit,
            "--no-track" => track = TrackMode::None,
            "--guess" => guess_explicit = Some(true),
            "--no-guess" => guess_explicit = Some(false),
            "--overlay" => overlay_explicit = Some(true),
            "--no-overlay" => overlay_explicit = Some(false),
            "--ignore-other-worktrees" => ignore_other_worktrees = true,
            "--ignore-skip-worktree-bits" => ignore_skip_worktree_bits = true,
            "--no-ignore-skip-worktree-bits" => ignore_skip_worktree_bits = false,
            "-q" | "--quiet" => quiet = true,
            "-l" | "--recurse-submodules" | "--no-recurse-submodules" | "--progress" | "--no-progress" => {}
            "-" => before_dd.push("-".to_string()),
            s if s.starts_with("-b") && s.len() > 2 => {
                create_branch = Some(s[2..].to_string());
                force_create_branch = false;
            }
            s if s.starts_with("-B") && s.len() > 2 => {
                create_branch = Some(s[2..].to_string());
                force_create_branch = true;
            }
            s if s.starts_with('-') && s.len() > 1 && !s.starts_with("--") => {
                for ch in s[1..].chars() {
                    match ch {
                        'f' => force = true,
                        'm' => merge_flag = true,
                        'q' => quiet = true,
                        't' => track = TrackMode::Direct,
                        'd' => detach = true,
                        'l' => {}
                        _ => return Err(CliError::usage(format!("unknown switch '{}'", ch))),
                    }
                }
            }
            s if s.starts_with("--") => {
                return Err(CliError::usage(format!("unknown option '{}'", s)));
            }
            _ => before_dd.push(arg.to_string()),
        }
        i += 1;
    }

    if ours && theirs {
        return Err(CliError::usage("--ours and --theirs cannot be used together"));
    }
    if pathspec_file_nul && pathspec_from_file.is_none() {
        return Err(CliError::usage(
            "the option '--pathspec-file-nul' requires '--pathspec-from-file'",
        ));
    }

    let repo = Repo::open(opts)?;
    let _ = repo.work_tree()?;
    let conflict_style = resolve_conflict_style(repo.config(), conflict_style_arg.as_deref())?;
    let guess = guess_explicit.unwrap_or_else(|| config_bool(repo.config(), "checkout.guess", true));
    let overlay = overlay_explicit.unwrap_or(true);

    // Determine whether this is path-checkout mode vs branch-switch mode.
    let explicit_branch_op = create_branch.is_some() || orphan_branch.is_some() || detach;
    let is_path_mode = saw_dd
        || ours
        || theirs
        || pathspec_from_file.is_some()
        || overlay_explicit.is_some();

    if explicit_branch_op && is_path_mode {
        return Err(CliError::fatal(
            "cannot combine branch creation/detach with path checkout",
        ));
    }

    if is_path_mode {
        let tree_ish = if before_dd.len() == 1 {
            Some(before_dd[0].as_str())
        } else if before_dd.len() > 1 {
            return Err(CliError::fatal("only one tree-ish may be specified before '--'"));
        } else {
            None
        };
        return run_checkout_paths(
            opts,
            &repo,
            tree_ish,
            &after_dd_paths,
            pathspec_from_file.as_deref(),
            pathspec_file_nul,
            ours,
            theirs,
            merge_flag,
            conflict_style,
            overlay,
            ignore_skip_worktree_bits,
        );
    }

    if explicit_branch_op {
        if before_dd.len() > 1 {
            return Err(CliError::fatal("too many arguments for branch switch"));
        }
        return perform_branch_switch(
            &repo,
            before_dd.first().map(String::as_str),
            create_branch.as_deref(),
            force_create_branch,
            orphan_branch.as_deref(),
            detach,
            force,
            merge_flag,
            track,
            guess,
            ignore_other_worktrees,
            conflict_style,
            quiet,
            false,
        );
    }

    // Disambiguate positional arguments without `--`.
    if before_dd.is_empty() {
        return perform_branch_switch(
            &repo,
            None,
            None,
            false,
            None,
            false,
            force,
            merge_flag,
            track,
            guess,
            ignore_other_worktrees,
            conflict_style,
            quiet,
            false,
        );
    }

    if before_dd.len() == 1 {
        let arg = &before_dd[0];
        let is_rev_or_branch = arg == "-"
            || arg.starts_with("@{-")
            || repo.refs().resolve(&format!("refs/heads/{}", arg))?.is_some()
            || resolve_rev(&repo, arg).is_ok()
            || (guess && find_dwim_remote_branch(&repo, arg).is_some());

        if is_rev_or_branch {
            return perform_branch_switch(
                &repo,
                Some(arg.as_str()),
                None,
                false,
                None,
                false,
                force,
                merge_flag,
                track,
                guess,
                ignore_other_worktrees,
                conflict_style,
                quiet,
                false,
            );
        }
        // Not a branch/rev -> try path checkout from index.
        return run_checkout_paths(
            opts,
            &repo,
            None,
            &before_dd,
            None,
            false,
            false,
            false,
            merge_flag,
            conflict_style,
            overlay,
            ignore_skip_worktree_bits,
        );
    }

    // Multiple positional args without `--`: check if first arg is a tree-ish.
    let first = &before_dd[0];
    let first_is_treeish = resolve_rev(&repo, first)
        .ok()
        .and_then(|oid| peel_to_tree(repo.odb(), &oid).ok())
        .is_some();
    if first_is_treeish {
        return run_checkout_paths(
            opts,
            &repo,
            Some(first.as_str()),
            &before_dd[1..],
            None,
            false,
            false,
            false,
            merge_flag,
            conflict_style,
            overlay,
            ignore_skip_worktree_bits,
        );
    }

    // Otherwise treat all args as paths from index.
    run_checkout_paths(
        opts,
        &repo,
        None,
        &before_dd,
        None,
        false,
        false,
        false,
        merge_flag,
        conflict_style,
        overlay,
        ignore_skip_worktree_bits,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_checkout_paths(
    opts: &GlobalOpts,
    repo: &Repo,
    tree_ish: Option<&str>,
    path_args: &[String],
    pathspec_from_file: Option<&Path>,
    pathspec_file_nul: bool,
    ours: bool,
    theirs: bool,
    recreate_merge: bool,
    conflict_style: ConflictStyle,
    overlay: bool,
    ignore_skip_worktree_bits: bool,
) -> Result<i32, CliError> {
    let mut index = read_or_empty_index(repo)?;
    let norm_paths = normalize_pathspecs_for_repo(repo, path_args)?;
    let ps = build_pathspec(
        opts,
        repo.prefix(),
        &norm_paths,
        pathspec_from_file,
        pathspec_file_nul,
    )?;

    if ignore_skip_worktree_bits {
        for e in index.entries_mut() {
            if ps.matches(e.path(), false) && e.flags().skip_worktree() {
                e.flags_mut().set_skip_worktree(false);
            }
        }
    }

    if tree_ish.is_none() && recreate_merge && !ours && !theirs {
        let n = recreate_conflicts_from_index(repo, &index, &ps, conflict_style)?;
        if n == 0 {
            // Fall through to normal index restore if no unmerged entries matched.
            let r_opts = RestoreOptions {
                staged: false,
                worktree: true,
                source: None,
                conflict_side: None,
                pathspec: Some(ps),
            };
            restore_paths(repo.paths(), repo.odb(), &mut index, &[], &r_opts)?;
            write_index(repo, &mut index)?;
        }
        return Ok(0);
    }

    let source_tree = match tree_ish {
        Some(spec) => {
            let oid = resolve_rev_with_index(repo, Some(&index as &dyn IndexView), spec)?;
            Some(peel_to_tree(repo.odb(), &oid)?)
        }
        None => None,
    };

    if let Some(ref tid) = source_tree {
        if overlay {
            restore_paths_overlay(repo, &mut index, tid, &ps, true, true)?;
        } else {
            let r_opts = RestoreOptions {
                staged: true,
                worktree: true,
                source: Some(*tid),
                conflict_side: None,
                pathspec: Some(ps),
            };
            restore_paths(repo.paths(), repo.odb(), &mut index, &[], &r_opts)?;
        }
        write_index(repo, &mut index)?;
        return Ok(0);
    }

    let conflict_side = if ours {
        Some(ConflictSide::Ours)
    } else if theirs {
        Some(ConflictSide::Theirs)
    } else {
        None
    };

    let r_opts = RestoreOptions {
        staged: false,
        worktree: true,
        source: None,
        conflict_side,
        pathspec: Some(ps),
    };
    restore_paths(repo.paths(), repo.odb(), &mut index, &[], &r_opts)?;
    write_index(repo, &mut index)?;
    Ok(0)
}

fn cmd_switch(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut create_branch: Option<String> = None;
    let mut force_create_branch = false;
    let mut orphan_branch: Option<String> = None;
    let mut detach = false;
    let mut force = false;
    let mut merge_flag = false;
    let mut conflict_style_arg: Option<String> = None;
    let mut track = TrackMode::Auto;
    let mut guess_explicit: Option<bool> = None;
    let mut ignore_other_worktrees = false;
    let mut quiet = false;
    let mut positionals: Vec<String> = Vec::new();

    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        if after_dd {
            positionals.push(args[i].clone());
            i += 1;
            continue;
        }
        let arg = args[i].as_str();
        if arg == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        match arg {
            "-c" | "--create" => {
                let name = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '-c' requires a value"))?;
                create_branch = Some(name.clone());
                force_create_branch = false;
                i += 1;
            }
            s if s.starts_with("--create=") => {
                create_branch = Some(s["--create=".len()..].to_string());
                force_create_branch = false;
            }
            "-C" | "--force-create" => {
                let name = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '-C' requires a value"))?;
                create_branch = Some(name.clone());
                force_create_branch = true;
                i += 1;
            }
            s if s.starts_with("--force-create=") => {
                create_branch = Some(s["--force-create=".len()..].to_string());
                force_create_branch = true;
            }
            "--orphan" => {
                let name = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--orphan' requires a value"))?;
                orphan_branch = Some(name.clone());
                i += 1;
            }
            s if s.starts_with("--orphan=") => {
                orphan_branch = Some(s["--orphan=".len()..].to_string());
            }
            "-d" | "--detach" => detach = true,
            "-f" | "--force" | "--discard-changes" => force = true,
            "-m" | "--merge" => merge_flag = true,
            "--conflict" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--conflict' requires a value"))?;
                conflict_style_arg = Some(v.clone());
                merge_flag = true;
                i += 1;
            }
            s if s.starts_with("--conflict=") => {
                conflict_style_arg = Some(s["--conflict=".len()..].to_string());
                merge_flag = true;
            }
            "-t" | "--track" | "--track=direct" => track = TrackMode::Direct,
            "--track=inherit" => track = TrackMode::Inherit,
            "--no-track" => track = TrackMode::None,
            "--guess" => guess_explicit = Some(true),
            "--no-guess" => guess_explicit = Some(false),
            "--ignore-other-worktrees" => ignore_other_worktrees = true,
            "-q" | "--quiet" => quiet = true,
            "--recurse-submodules" | "--no-recurse-submodules" | "--progress" | "--no-progress" => {}
            "-" => positionals.push("-".to_string()),
            s if s.starts_with('-') && s.len() > 1 && !s.starts_with("--") => {
                for ch in s[1..].chars() {
                    match ch {
                        'd' => detach = true,
                        'f' => force = true,
                        'm' => merge_flag = true,
                        't' => track = TrackMode::Direct,
                        'q' => quiet = true,
                        _ => return Err(CliError::usage(format!("unknown switch '{}'", ch))),
                    }
                }
            }
            s if s.starts_with("--") => {
                return Err(CliError::usage(format!("unknown option '{}'", s)));
            }
            _ => positionals.push(arg.to_string()),
        }
        i += 1;
    }

    if create_branch.is_some() && orphan_branch.is_some() {
        return Err(CliError::usage("options '-c/-C' and '--orphan' cannot be used together"));
    }
    if orphan_branch.is_some() && !positionals.is_empty() {
        return Err(CliError::fatal(
            "option '--orphan' does not accept a start-point",
        ));
    }
    if positionals.len() > 1 {
        return Err(CliError::fatal("only one reference expected"));
    }
    if positionals.is_empty() && create_branch.is_none() && orphan_branch.is_none() && !detach {
        return Err(CliError::fatal("missing branch or commit argument"));
    }

    let repo = Repo::open(opts)?;
    let _ = repo.work_tree()?;
    let conflict_style = resolve_conflict_style(repo.config(), conflict_style_arg.as_deref())?;
    let guess = guess_explicit.unwrap_or_else(|| config_bool(repo.config(), "checkout.guess", true));

    perform_branch_switch(
        &repo,
        positionals.first().map(String::as_str),
        create_branch.as_deref(),
        force_create_branch,
        orphan_branch.as_deref(),
        detach,
        force,
        merge_flag,
        track,
        guess,
        ignore_other_worktrees,
        conflict_style,
        quiet,
        true,
    )
}

// ============================================================================
// 8. `git restore`
// ============================================================================

fn cmd_restore(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut source_arg: Option<String> = None;
    let mut staged = false;
    let mut worktree = false;
    let mut ours = false;
    let mut theirs = false;
    let mut merge_flag = false;
    let mut conflict_style_arg: Option<String> = None;
    let mut overlay = false;
    let mut _quiet = false;
    let mut _ignore_unmerged = false;
    let mut pathspec_from_file: Option<PathBuf> = None;
    let mut pathspec_file_nul = false;
    let mut positionals: Vec<String> = Vec::new();

    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        if after_dd {
            positionals.push(args[i].clone());
            i += 1;
            continue;
        }
        let arg = args[i].as_str();
        if arg == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        if parse_pathspec_flag(args, &mut i, &mut pathspec_from_file, &mut pathspec_file_nul)? {
            continue;
        }
        match arg {
            "-s" | "--source" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--source' requires a value"))?;
                source_arg = Some(v.clone());
                i += 1;
            }
            s if s.starts_with("--source=") => {
                source_arg = Some(s["--source=".len()..].to_string());
            }
            "-S" | "--staged" => staged = true,
            "-W" | "--worktree" => worktree = true,
            "--ours" => ours = true,
            "--theirs" => theirs = true,
            "-m" | "--merge" => merge_flag = true,
            "--conflict" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--conflict' requires a value"))?;
                conflict_style_arg = Some(v.clone());
                merge_flag = true;
                i += 1;
            }
            s if s.starts_with("--conflict=") => {
                conflict_style_arg = Some(s["--conflict=".len()..].to_string());
                merge_flag = true;
            }
            "--overlay" => overlay = true,
            "--no-overlay" => overlay = false,
            "-q" | "--quiet" => _quiet = true,
            "--ignore-unmerged" => _ignore_unmerged = true,
            "--recurse-submodules" | "--no-recurse-submodules" | "--progress" | "--no-progress" => {}
            s if s.starts_with('-') && s.len() > 1 && !s.starts_with("--") => {
                for ch in s[1..].chars() {
                    match ch {
                        'S' => staged = true,
                        'W' => worktree = true,
                        'm' => merge_flag = true,
                        'q' => _quiet = true,
                        _ => return Err(CliError::usage(format!("unknown switch '{}'", ch))),
                    }
                }
            }
            s if s.starts_with("--") => {
                return Err(CliError::usage(format!("unknown option '{}'", s)));
            }
            _ => positionals.push(arg.to_string()),
        }
        i += 1;
    }

    if ours && theirs {
        return Err(CliError::usage("--ours and --theirs cannot be used together"));
    }
    if pathspec_file_nul && pathspec_from_file.is_none() {
        return Err(CliError::usage(
            "the option '--pathspec-file-nul' requires '--pathspec-from-file'",
        ));
    }
    if positionals.is_empty() && pathspec_from_file.is_none() {
        return Err(CliError::fatal("you must specify path(s) to restore"));
    }

    // Default target: worktree when neither -S nor -W specified.
    if !staged && !worktree {
        worktree = true;
    }

    if (ours || theirs) && (source_arg.is_some() || staged) {
        return Err(CliError::fatal(
            "--ours/--theirs cannot be used with --source or --staged",
        ));
    }
    if merge_flag && (source_arg.is_some() || staged) {
        return Err(CliError::fatal(
            "--merge cannot be used with --source or --staged",
        ));
    }

    let repo = Repo::open(opts)?;
    let _ = repo.work_tree()?;
    let mut index = read_or_empty_index(&repo)?;
    let conflict_style = resolve_conflict_style(repo.config(), conflict_style_arg.as_deref())?;

    let norm_pos = normalize_pathspecs_for_repo(&repo, &positionals)?;
    let ps = build_pathspec(
        opts,
        repo.prefix(),
        &norm_pos,
        pathspec_from_file.as_deref(),
        pathspec_file_nul,
    )?;

    if merge_flag {
        let n = recreate_conflicts_from_index(&repo, &index, &ps, conflict_style)?;
        if n > 0 {
            return Ok(0);
        }
    }

    let source_oid = match source_arg.as_deref() {
        Some(spec) => {
            let oid = resolve_rev_with_index(&repo, Some(&index as &dyn IndexView), spec)?;
            Some(peel_to_tree(repo.odb(), &oid)?)
        }
        None => None,
    };

    if overlay {
        let tree_id = match source_oid {
            Some(t) => t,
            None => read_head_tree_oid(&repo)?
                .ok_or_else(|| CliError::fatal("could not resolve HEAD"))?,
        };
        restore_paths_overlay(&repo, &mut index, &tree_id, &ps, staged, worktree)?;
        write_index(&repo, &mut index)?;
        return Ok(0);
    }

    let conflict_side = if ours {
        Some(ConflictSide::Ours)
    } else if theirs {
        Some(ConflictSide::Theirs)
    } else {
        None
    };

    let r_opts = RestoreOptions {
        staged,
        worktree,
        source: source_oid,
        conflict_side,
        pathspec: Some(ps),
    };
    restore_paths(repo.paths(), repo.odb(), &mut index, &[], &r_opts)?;
    write_index(&repo, &mut index)?;
    Ok(0)
}

// ============================================================================
// 8b. `git sparse-checkout`
// ============================================================================

fn sparse_path_included(stack: &IgnoreStack, rel: &[u8]) -> bool {
    let mut included = false;
    for (idx, &b) in rel.iter().enumerate() {
        if b == b'/' {
            match stack.check(&rel[..idx], true) {
                MatchResult::Ignored => included = true,
                MatchResult::NotIgnored => included = false,
                MatchResult::Undecided => {}
            }
        }
    }
    match stack.check(rel, false) {
        MatchResult::Ignored => true,
        MatchResult::NotIgnored => false,
        MatchResult::Undecided => included,
    }
}

fn build_cone_patterns(dirs: &[String]) -> Vec<String> {
    let mut patterns = vec!["/*".to_string(), "!/*/".to_string()];
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for raw in dirs {
        let trimmed = raw.trim_matches('/');
        if trimmed.is_empty() || trimmed == "." {
            continue;
        }
        let parts: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
        let mut prefix = String::new();
        for (idx, part) in parts.iter().enumerate() {
            if !prefix.is_empty() {
                prefix.push('/');
            }
            prefix.push_str(part);
            if idx + 1 < parts.len() {
                let inc = format!("/{}/", prefix);
                let exc = format!("!/{}/*/", prefix);
                if seen.insert(inc.clone()) {
                    patterns.push(inc);
                }
                if seen.insert(exc.clone()) {
                    patterns.push(exc);
                }
            } else {
                let inc = format!("/{}/", prefix);
                if seen.insert(inc.clone()) {
                    patterns.push(inc);
                }
            }
        }
    }
    patterns
}

fn apply_sparse_checkout_to_worktree(
    repo: &Repo,
    patterns_text: Option<&str>,
) -> Result<(), CliError> {
    let wt = repo.work_tree()?;
    let mut index = read_or_empty_index(repo)?;
    let filemode = super::index::core_filemode(repo.config());
    let trustctime = super::index::core_trustctime(repo.config());
    let symlinks = super::index::core_symlinks(repo.config());
    let index_mtime = index
        .mtime_secs()
        .map(|s| (s, index.mtime_nsecs().unwrap_or(0)));

    let stack_opt = patterns_text.map(|text| {
        let mut s = IgnoreStack::new();
        if let Some(Ok(ic)) = repo.config().get_bool("core.ignorecase") {
            s.set_ignore_case(ic);
        }
        s.add_rules(Path::new(""), text);
        s
    });

    for entry in index.entries_mut() {
        if entry.stage() != 0 {
            continue;
        }
        let rel = entry.path().to_vec();
        let want_present = match &stack_opt {
            None => true,
            Some(stack) => sparse_path_included(stack, &rel),
        };
        let fs_path = join_wt(wt, &rel);

        if want_present {
            entry.flags_mut().set_skip_worktree(false);
            if fs::symlink_metadata(&fs_path).is_err() {
                if let Some(parent) = fs_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                if entry.is_gitlink() {
                    fs::create_dir_all(&fs_path)?;
                } else {
                    let obj = super::index::repo_read_object(repo.odb(), entry.id())?;
                    if entry.is_symlink() && symlinks {
                        let target = bytes_to_path(obj.data());
                        symlink(&target, &fs_path)?;
                    } else {
                        fs::write(&fs_path, obj.data())?;
                        if entry.mode() == 0o100755 {
                            let _ = fs::set_permissions(&fs_path, fs::Permissions::from_mode(0o755));
                        }
                    }
                    if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                        entry.set_stat(StatData::from_metadata(&meta));
                    }
                }
            }
        } else {
            match fs::symlink_metadata(&fs_path) {
                Ok(_) => {
                    let chk = super::index::check_worktree_entry(
                        entry,
                        wt,
                        index_mtime,
                        filemode,
                        trustctime,
                        symlinks,
                        false,
                    )?;
                    match chk {
                        super::index::WorktreeCheck::UpToDate
                        | super::index::WorktreeCheck::StatRefreshed(_) => {
                            let _ = fs::remove_file(&fs_path);
                            let mut cur = fs_path.parent();
                            while let Some(dir) = cur {
                                if dir == wt || !dir.starts_with(wt) {
                                    break;
                                }
                                if fs::remove_dir(dir).is_err() {
                                    break;
                                }
                                cur = dir.parent();
                            }
                            entry.flags_mut().set_skip_worktree(true);
                        }
                        super::index::WorktreeCheck::Missing => {
                            entry.flags_mut().set_skip_worktree(true);
                        }
                        super::index::WorktreeCheck::Modified => {
                            // Keep dirty worktree file on disk; do not mark skip-worktree.
                            entry.flags_mut().set_skip_worktree(false);
                        }
                    }
                }
                Err(e) if is_missing_err(&e) => {
                    entry.flags_mut().set_skip_worktree(true);
                }
                Err(e) => return Err(CliError::from(e)),
            }
        }
    }

    write_index(repo, &mut index)?;
    Ok(())
}

fn cmd_sparse_checkout(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    if args.is_empty() {
        return Err(CliError::usage(
            "usage: git sparse-checkout (init | list | set | add | reapply | disable) [<options>]",
        ));
    }
    let sub = args[0].as_str();
    let rest = &args[1..];
    let repo = Repo::open(opts)?;
    let _ = repo.work_tree()?;
    let cfg_path = repo.paths().common_dir().join("config");
    let info_dir = repo.paths().git_dir().join("info");
    let sparse_file = info_dir.join("sparse-checkout");

    match sub {
        "list" => {
            if sparse_file.is_file() {
                let text = fs::read_to_string(&sparse_file)?;
                print!("{}", text);
            }
            Ok(0)
        }
        "disable" => {
            Config::set_in_file(&cfg_path, "core.sparseCheckout", "false", true)?;
            apply_sparse_checkout_to_worktree(&repo, None)?;
            Ok(0)
        }
        "reapply" => {
            if config_bool(repo.config(), "core.sparsecheckout", false) && sparse_file.is_file() {
                let text = fs::read_to_string(&sparse_file)?;
                apply_sparse_checkout_to_worktree(&repo, Some(&text))?;
            }
            Ok(0)
        }
        "init" | "set" | "add" => {
            let mut cone: Option<bool> = None;
            let mut use_stdin = false;
            let mut patterns: Vec<String> = Vec::new();
            let mut end_of_opts = false;
            for arg in rest {
                if !end_of_opts && arg == "--" {
                    end_of_opts = true;
                    continue;
                }
                if !end_of_opts && arg.starts_with('-') {
                    match arg.as_str() {
                        "--cone" => cone = Some(true),
                        "--no-cone" => cone = Some(false),
                        "--stdin" => use_stdin = true,
                        "--skip-checks" | "--sparse-index" | "--no-sparse-index" => {}
                        other => {
                            return Err(CliError::usage(format!("unknown option `{}`", other)));
                        }
                    }
                } else {
                    patterns.push(arg.clone());
                }
            }
            if use_stdin {
                let mut buf = String::new();
                io::stdin().read_to_string(&mut buf)?;
                for line in buf.lines() {
                    if !line.is_empty() {
                        patterns.push(line.to_string());
                    }
                }
            }
            let effective_cone = cone.unwrap_or_else(|| {
                if sub == "add" {
                    config_bool(repo.config(), "core.sparsecheckoutcone", true)
                } else {
                    true
                }
            });

            Config::set_in_file(&cfg_path, "core.sparseCheckout", "true", true)?;
            Config::set_in_file(
                &cfg_path,
                "core.sparseCheckoutCone",
                if effective_cone { "true" } else { "false" },
                true,
            )?;

            fs::create_dir_all(&info_dir)?;
            let final_text = if sub == "init" {
                if sparse_file.is_file() {
                    fs::read_to_string(&sparse_file)?
                } else {
                    let text = "/*\n!/*/\n".to_string();
                    fs::write(&sparse_file, &text)?;
                    text
                }
            } else if sub == "add" {
                let mut existing = if sparse_file.is_file() {
                    fs::read_to_string(&sparse_file)?
                } else if effective_cone {
                    "/*\n!/*/\n".to_string()
                } else {
                    String::new()
                };
                if !existing.is_empty() && !existing.ends_with('\n') {
                    existing.push('\n');
                }
                let added = if effective_cone {
                    build_cone_patterns(&patterns)
                        .into_iter()
                        .skip(2)
                        .collect::<Vec<_>>()
                } else {
                    patterns
                };
                for p in added {
                    existing.push_str(&p);
                    existing.push('\n');
                }
                fs::write(&sparse_file, &existing)?;
                existing
            } else {
                // `set`
                let lines = if effective_cone {
                    build_cone_patterns(&patterns)
                } else {
                    patterns
                };
                let mut text = lines.join("\n");
                if !text.is_empty() {
                    text.push('\n');
                }
                fs::write(&sparse_file, &text)?;
                text
            };

            apply_sparse_checkout_to_worktree(&repo, Some(&final_text))?;
            Ok(0)
        }
        other => Err(CliError::usage(format!(
            "unknown subcommand: `{}`",
            other
        ))),
    }
}

// ============================================================================
// 9. `git worktree`
// ============================================================================

fn cmd_worktree(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    if args.is_empty() {
        return Err(CliError::usage(
            "usage: git worktree add [<options>] <path> [<commit-ish>]\n   or: git worktree list [<options>]\n   or: git worktree lock [<options>] <path>\n   or: git worktree move <worktree> <new-path>\n   or: git worktree prune [<options>]\n   or: git worktree remove [<options>] <worktree>\n   or: git worktree repair [<path>...]\n   or: git worktree unlock <path>",
        ));
    }
    let sub = args[0].as_str();
    let rest = &args[1..];
    match sub {
        "add" => cmd_worktree_add(opts, rest),
        "list" => cmd_worktree_list(opts, rest),
        "lock" => cmd_worktree_lock(opts, rest),
        "unlock" => cmd_worktree_unlock(opts, rest),
        "move" => cmd_worktree_move(opts, rest),
        "prune" => cmd_worktree_prune(opts, rest),
        "remove" => cmd_worktree_remove(opts, rest),
        "repair" => cmd_worktree_repair(opts, rest),
        other => Err(CliError::usage(format!(
            "unknown subcommand: {}",
            other
        ))),
    }
}

fn resolve_worktree_arg_path(repo: &Repo, raw: &str) -> PathBuf {
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        p
    } else {
        repo.cwd().join(p)
    }
}

fn cmd_worktree_add(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut force = false;
    let mut detach = false;
    let mut no_checkout = false;
    let mut lock = false;
    let mut lock_reason: Option<String> = None;
    let mut create_branch = false;
    let mut force_create_branch = false;
    let mut branch_name: Option<String> = None;
    let mut quiet = false;
    let mut track = TrackMode::Auto;
    let mut guess_remote = true;
    let mut positionals: Vec<String> = Vec::new();

    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        if after_dd {
            positionals.push(args[i].clone());
            i += 1;
            continue;
        }
        let arg = args[i].as_str();
        if arg == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        match arg {
            "-f" | "--force" => force = true,
            "-d" | "--detach" => detach = true,
            "--checkout" => no_checkout = false,
            "--no-checkout" => no_checkout = true,
            "--lock" => lock = true,
            "--reason" => {
                let r = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--reason' requires a value"))?;
                lock_reason = Some(r.clone());
                i += 1;
            }
            s if s.starts_with("--reason=") => {
                lock_reason = Some(s["--reason=".len()..].to_string());
            }
            "-b" => {
                let b = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '-b' requires a value"))?;
                branch_name = Some(b.clone());
                create_branch = true;
                force_create_branch = false;
                i += 1;
            }
            "-B" => {
                let b = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '-B' requires a value"))?;
                branch_name = Some(b.clone());
                create_branch = true;
                force_create_branch = true;
                i += 1;
            }
            "--track" => track = TrackMode::Direct,
            "--no-track" => track = TrackMode::None,
            "--guess-remote" => guess_remote = true,
            "--no-guess-remote" => guess_remote = false,
            "-q" | "--quiet" => quiet = true,
            s if s.starts_with("--") => {
                return Err(CliError::usage(format!("unknown option '{}'", s)));
            }
            s if s.starts_with('-') && s.len() > 1 => {
                for ch in s[1..].chars() {
                    match ch {
                        'f' => force = true,
                        'd' => detach = true,
                        'q' => quiet = true,
                        _ => return Err(CliError::usage(format!("unknown switch '{}'", ch))),
                    }
                }
            }
            _ => positionals.push(arg.to_string()),
        }
        i += 1;
    }

    if positionals.is_empty() || positionals.len() > 2 {
        return Err(CliError::usage(
            "usage: git worktree add [<options>] <path> [<commit-ish>]",
        ));
    }
    if lock_reason.is_some() && !lock {
        return Err(CliError::usage("--reason requires --lock"));
    }
    if detach && create_branch {
        return Err(CliError::usage("-b/-B and --detach are mutually exclusive"));
    }

    let repo = Repo::open(opts)?;
    let wt_path = resolve_worktree_arg_path(&repo, &positionals[0]);
    let commit_ish_str = positionals.get(1).map(String::as_str);

    let mut commit_oid: Option<ObjectId> = None;
    let mut effective_branch = branch_name.clone();
    let mut track_source: Option<String> = None;

    if let Some(spec) = commit_ish_str {
        if create_branch || detach {
            let oid = resolve_rev(&repo, spec)?;
            commit_oid = Some(peel_to_commit(repo.odb(), &oid)?);
            if create_branch {
                track_source = Some(spec.to_string());
            }
        } else {
            let local_ref = format!("refs/heads/{}", spec);
            if repo.refs().resolve(&local_ref)?.is_some() {
                effective_branch = Some(spec.to_string());
            } else if guess_remote && resolve_rev(&repo, spec).is_err() {
                if let Some((rem, rem_br, rem_oid)) = find_dwim_remote_branch(&repo, spec) {
                    effective_branch = Some(spec.to_string());
                    create_branch = true;
                    commit_oid = Some(peel_to_commit(repo.odb(), &rem_oid)?);
                    track_source = Some(format!("refs/remotes/{}/{}", rem, rem_br));
                } else {
                    return Err(CliError::fatal(format!("invalid reference: {}", spec)));
                }
            } else {
                // Non-branch commit-ish -> detach at that commit.
                let oid = resolve_rev(&repo, spec)?;
                commit_oid = Some(peel_to_commit(repo.odb(), &oid)?);
                detach = true;
            }
        }
    }

    let add_opts = WorktreeAddOptions {
        branch: effective_branch.clone(),
        create_branch,
        force_create_branch,
        detach,
        commit_ish: commit_oid,
        force,
        lock,
        lock_reason,
        no_checkout,
    };

    WorktreeOps::new(repo.paths()).add_with_options(&wt_path, &add_opts)?;

    if create_branch {
        if let Some(ref br) = effective_branch {
            setup_branch_tracking(&repo, br, track_source.as_deref(), track, quiet)?;
        }
    }

    if !quiet {
        let head_oid = commit_oid
            .or_else(|| {
                effective_branch
                    .as_deref()
                    .and_then(|b| repo.refs().resolve(&format!("refs/heads/{}", b)).ok().flatten())
            })
            .or_else(|| read_head_commit_oid(&repo).ok().flatten());
        if let Some(oid) = head_oid {
            let short = abbrev_oid(repo.odb(), repo.config(), &oid, None);
            let subj = commit_subject(repo.odb(), &oid);
            if detach {
                eprintln!("Preparing worktree (detached HEAD {})", short);
            } else if let Some(ref b) = effective_branch {
                if create_branch {
                    eprintln!("Preparing worktree (new branch '{}')", b);
                } else {
                    eprintln!("Preparing worktree (checking out '{}')", b);
                }
            }
            eprintln!("HEAD is now at {} {}", short, subj);
        }
    }

    Ok(0)
}

fn cmd_worktree_list(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut porcelain = false;
    let mut nul_terminated = false;
    let mut verbose = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--porcelain" => porcelain = true,
            "-z" => nul_terminated = true,
            "-v" | "--verbose" => verbose = true,
            "--expire" => {
                i += 1;
            }
            s if s.starts_with("--expire=") => {}
            other => return Err(CliError::usage(format!("unknown option '{}'", other))),
        }
        i += 1;
    }

    if nul_terminated && !porcelain {
        return Err(CliError::usage("-z requires --porcelain"));
    }

    let repo = Repo::open(opts)?;
    let list = WorktreeOps::new(repo.paths()).list()?;
    let mut out = io::BufWriter::new(io::stdout().lock());

    if porcelain {
        let sep: &[u8] = if nul_terminated { b"\0" } else { b"\n" };
        for wt in &list.worktrees {
            write!(out, "worktree {}", wt.path.display())?;
            out.write_all(sep)?;
            if wt.is_main && repo.paths().is_bare() {
                out.write_all(b"bare")?;
                out.write_all(sep)?;
            } else {
                if let Some(oid) = wt.head {
                    write!(out, "HEAD {}", oid)?;
                    out.write_all(sep)?;
                }
                match &wt.branch {
                    Some(br) => {
                        write!(out, "branch {}", br)?;
                        out.write_all(sep)?;
                    }
                    None => {
                        out.write_all(b"detached")?;
                        out.write_all(sep)?;
                    }
                }
            }
            if wt.locked {
                out.write_all(b"locked")?;
                out.write_all(sep)?;
            }
            if wt.prunable {
                out.write_all(b"prunable")?;
                out.write_all(sep)?;
            }
            out.write_all(sep)?;
        }
    } else {
        let max_path = list
            .worktrees
            .iter()
            .map(|w| w.path.display().to_string().len())
            .max()
            .unwrap_or(0);
        for wt in &list.worktrees {
            let p_str = wt.path.display().to_string();
            let pad = max_path.saturating_sub(p_str.len()) + 2;
            write!(out, "{}{}", p_str, " ".repeat(pad))?;
            if wt.is_main && repo.paths().is_bare() {
                write!(out, "(bare)")?;
            } else {
                let short = wt
                    .head
                    .map(|oid| abbrev_oid(repo.odb(), repo.config(), &oid, None))
                    .unwrap_or_else(|| "0000000".to_string());
                let label = match &wt.branch {
                    Some(br) => {
                        let s = br.strip_prefix("refs/heads/").unwrap_or(br);
                        format!("[{}]", s)
                    }
                    None => "(detached HEAD)".to_string(),
                };
                write!(out, "{} {}", short, label)?;
            }
            if verbose {
                if wt.locked {
                    write!(out, " locked")?;
                }
                if wt.prunable {
                    write!(out, " prunable")?;
                }
            }
            writeln!(out)?;
        }
    }
    out.flush()?;
    Ok(0)
}

fn cmd_worktree_lock(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut reason: Option<String> = None;
    let mut positionals: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--reason" => {
                let r = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--reason' requires a value"))?;
                reason = Some(r.clone());
                i += 1;
            }
            s if s.starts_with("--reason=") => {
                reason = Some(s["--reason=".len()..].to_string());
            }
            "--" => {
                positionals.extend(args[i + 1..].iter().cloned());
                break;
            }
            s if s.starts_with('-') => {
                return Err(CliError::usage(format!("unknown option '{}'", s)));
            }
            other => positionals.push(other.to_string()),
        }
        i += 1;
    }
    if positionals.len() != 1 {
        return Err(CliError::usage("usage: git worktree lock [--reason <string>] <worktree>"));
    }
    let repo = Repo::open(opts)?;
    let p = resolve_worktree_arg_path(&repo, &positionals[0]);
    WorktreeOps::new(repo.paths()).lock(&p, reason.as_deref())?;
    Ok(0)
}

fn cmd_worktree_unlock(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    if args.len() != 1 {
        return Err(CliError::usage("usage: git worktree unlock <worktree>"));
    }
    let repo = Repo::open(opts)?;
    let p = resolve_worktree_arg_path(&repo, &args[0]);
    WorktreeOps::new(repo.paths()).unlock(&p)?;
    Ok(0)
}

fn cmd_worktree_move(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut force_count = 0usize;
    let mut positionals: Vec<String> = Vec::new();
    for arg in args {
        match arg.as_str() {
            "-f" | "--force" => force_count += 1,
            "--" => {}
            s if s.starts_with('-') => {
                return Err(CliError::usage(format!("unknown option '{}'", s)));
            }
            other => positionals.push(other.to_string()),
        }
    }
    if positionals.len() != 2 {
        return Err(CliError::usage("usage: git worktree move <worktree> <new-path>"));
    }

    let repo = Repo::open(opts)?;
    let src_path = resolve_worktree_arg_path(&repo, &positionals[0]);
    let dst_raw = resolve_worktree_arg_path(&repo, &positionals[1]);

    let canon_src = fs::canonicalize(&src_path).map_err(|_| {
        CliError::fatal(format!("'{}' is not a working tree", positionals[0]))
    })?;

    // Locate matching admin directory under `<common_dir>/worktrees/*`.
    let admin_root = repo.paths().common_dir().join("worktrees");
    let mut found_admin: Option<PathBuf> = None;
    if admin_root.is_dir() {
        for ent in fs::read_dir(&admin_root)? {
            let ent = ent?;
            let admin_dir = ent.path();
            if !admin_dir.is_dir() {
                continue;
            }
            let gitdir_file = admin_dir.join("gitdir");
            if let Ok(raw) = fs::read_to_string(&gitdir_file) {
                let recorded = PathBuf::from(raw.trim());
                let wt_dir = recorded.parent().unwrap_or(&recorded);
                let canon_wt = fs::canonicalize(wt_dir).unwrap_or_else(|_| wt_dir.to_path_buf());
                if canon_wt == canon_src {
                    found_admin = Some(admin_dir);
                    break;
                }
            }
        }
    }
    let Some(admin_dir) = found_admin else {
        return Err(CliError::fatal(format!(
            "'{}' is not a linked working tree (cannot move main worktree)",
            positionals[0]
        )));
    };

    if admin_dir.join("locked").exists() && force_count < 2 {
        return Err(CliError::fatal(format!(
            "cannot move a locked working tree, lock reason: {}",
            fs::read_to_string(admin_dir.join("locked"))
                .unwrap_or_default()
                .trim()
        )));
    }

    let final_dst = if dst_raw.is_dir() {
        let base = canon_src
            .file_name()
            .ok_or_else(|| CliError::fatal("invalid source worktree path"))?;
        dst_raw.join(base)
    } else {
        dst_raw
    };
    if final_dst.exists() {
        return Err(CliError::fatal(format!(
            "destination '{}' already exists",
            final_dst.display()
        )));
    }
    if let Some(parent) = final_dst.parent() {
        fs::create_dir_all(parent)?;
    }

    fs::rename(&canon_src, &final_dst)?;
    let canon_dst = fs::canonicalize(&final_dst).unwrap_or_else(|_| final_dst.clone());
    let new_dot_git = canon_dst.join(".git");
    fs::write(
        admin_dir.join("gitdir"),
        format!("{}\n", new_dot_git.display()),
    )?;
    let canon_admin = fs::canonicalize(&admin_dir).unwrap_or(admin_dir);
    fs::write(&new_dot_git, format!("gitdir: {}\n", canon_admin.display()))?;
    // Verify gitfile parses cleanly.
    let _ = parse_gitfile(&new_dot_git);
    Ok(0)
}

fn cmd_worktree_prune(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut dry_run = false;
    let mut verbose = false;
    let mut expire: Option<u64> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-n" | "--dry-run" => dry_run = true,
            "-v" | "--verbose" => verbose = true,
            "--expire" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--expire' requires a value"))?;
                expire = parse_expire_secs(v)?;
                i += 1;
            }
            s if s.starts_with("--expire=") => {
                expire = parse_expire_secs(&s["--expire=".len()..])?;
            }
            other => return Err(CliError::usage(format!("unknown option '{}'", other))),
        }
        i += 1;
    }

    let repo = Repo::open(opts)?;
    let wt_admin_root = repo.paths().common_dir().join("worktrees");
    if !wt_admin_root.is_dir() {
        return Ok(0);
    }

    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    for ent in fs::read_dir(&wt_admin_root)? {
        let ent = ent?;
        let name = ent.file_name().to_string_lossy().into_owned();
        entries.push((name, ent.path()));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let main_dot_git: Option<PathBuf> = repo
        .paths()
        .common_dir()
        .canonicalize()
        .ok()
        .or_else(|| Some(repo.paths().common_dir().to_path_buf()));
    let mut seen_gitdirs: BTreeSet<PathBuf> = BTreeSet::new();

    for (name, path) in entries {
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if !meta.is_dir() {
            if verbose || dry_run {
                eprintln!("Removing worktrees/{}: not a valid directory", name);
            }
            if !dry_run {
                let _ = fs::remove_file(&path);
            }
            continue;
        }
        if path.join("locked").exists() {
            continue;
        }

        let gitdir_file = path.join("gitdir");
        let reason: Option<&'static str> = if fs::symlink_metadata(&gitdir_file).is_err() {
            Some("gitdir file does not exist")
        } else {
            match fs::read_to_string(&gitdir_file) {
                Err(_) => Some("unable to read gitdir file"),
                Ok(raw) => {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        Some("invalid gitdir file")
                    } else {
                        let target = PathBuf::from(trimmed);
                        if fs::symlink_metadata(&target).is_err() {
                            let mut skip_recent = false;
                            if let Some(cutoff_secs) = expire {
                                if let Ok(gm) = fs::metadata(&gitdir_file) {
                                    if let Ok(mtime) = gm.modified() {
                                        if let Ok(dur) = mtime.duration_since(UNIX_EPOCH) {
                                            if dur.as_secs() > cutoff_secs {
                                                skip_recent = true;
                                            }
                                        }
                                    }
                                }
                            }
                            if skip_recent {
                                None
                            } else {
                                Some("gitdir file points to non-existent location")
                            }
                        } else {
                            let canon = fs::canonicalize(&target).unwrap_or(target);
                            if main_dot_git.as_ref() == Some(&canon)
                                || !seen_gitdirs.insert(canon)
                            {
                                Some("duplicate entry")
                            } else {
                                None
                            }
                        }
                    }
                }
            }
        };

        if let Some(why) = reason {
            if verbose || dry_run {
                eprintln!("Removing worktrees/{}: {}", name, why);
            }
            if !dry_run {
                fs::remove_dir_all(&path)?;
            }
        }
    }

    if !dry_run && wt_admin_root.is_dir() {
        if fs::read_dir(&wt_admin_root)?.next().is_none() {
            let _ = fs::remove_dir(&wt_admin_root);
        }
    }
    Ok(0)
}

fn parse_expire_secs(raw: &str) -> Result<Option<u64>, CliError> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("never") {
        return Ok(Some(0));
    }
    if trimmed.eq_ignore_ascii_case("now") {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        return Ok(Some(now + 1));
    }
    let ts = parse_git_date_now(trimmed)?;
    Ok(Some(ts.seconds().max(0) as u64))
}

fn cmd_worktree_remove(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut force_count = 0usize;
    let mut positionals: Vec<String> = Vec::new();
    for arg in args {
        match arg.as_str() {
            "-f" | "--force" => force_count += 1,
            "--" => {}
            s if s.starts_with("-ff") => force_count += s.len() - 1,
            s if s.starts_with('-') => {
                return Err(CliError::usage(format!("unknown option '{}'", s)));
            }
            other => positionals.push(other.to_string()),
        }
    }
    if positionals.len() != 1 {
        return Err(CliError::usage("usage: git worktree remove [-f] <worktree>"));
    }
    let repo = Repo::open(opts)?;
    let p = resolve_worktree_arg_path(&repo, &positionals[0]);
    let rm_opts = WorktreeRemoveOptions {
        force: force_count >= 1,
        force_locked: force_count >= 2,
    };
    WorktreeOps::new(repo.paths()).remove(&p, &rm_opts)?;
    Ok(0)
}

fn cmd_worktree_repair(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let paths: Vec<PathBuf> = args
        .iter()
        .filter(|a| a.as_str() != "--")
        .map(|a| resolve_worktree_arg_path(&repo, a))
        .collect();
    WorktreeOps::new(repo.paths()).repair(&paths)?;
    Ok(0)
}

// ============================================================================
// 10. `git commit`
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CleanupMode {
    Default,
    Strip,
    Whitespace,
    Verbatim,
    Scissors,
}

fn cmd_commit(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut messages: Vec<String> = Vec::new();
    let mut file_arg: Option<String> = None;
    let mut reuse_commit: Option<String> = None;
    let mut reedit_commit: Option<String> = None;
    let mut amend = false;
    let mut all_tracked = false;
    let mut signoff = false;
    let mut allow_empty = false;
    let mut allow_empty_message = false;
    let mut _no_edit = false;
    let mut author_override: Option<String> = None;
    let mut date_override: Option<String> = None;
    let mut reset_author = false;
    let mut cleanup_arg: Option<String> = None;
    let mut fixup_arg: Option<String> = None;
    let mut squash_arg: Option<String> = None;
    let mut only_paths = false;
    let mut include_paths = false;
    let mut dry_run = false;
    let mut dry_format: Option<StatusFormat> = None;
    let mut nul_terminated = false;
    let mut show_branch = false;
    let mut template_arg: Option<String> = None;
    let mut quiet = false;
    let mut _verbose = false;
    let mut _status_opt: Option<bool> = None;
    let mut _untracked_opt: Option<Option<u8>> = None;
    let mut trailers: Vec<String> = Vec::new();
    let mut pathspec_from_file: Option<PathBuf> = None;
    let mut pathspec_file_nul = false;
    let mut positionals: Vec<String> = Vec::new();

    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        if after_dd {
            positionals.push(args[i].clone());
            i += 1;
            continue;
        }
        let arg = args[i].as_str();
        if arg == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        if parse_pathspec_flag(args, &mut i, &mut pathspec_from_file, &mut pathspec_file_nul)? {
            continue;
        }
        match arg {
            "-m" | "--message" => {
                let m = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("switch 'm' requires a value"))?;
                messages.push(m.clone());
                i += 1;
            }
            s if s.starts_with("--message=") => {
                messages.push(s["--message=".len()..].to_string());
            }
            s if s.starts_with("-m") && s.len() > 2 => {
                messages.push(s[2..].to_string());
            }
            "-F" | "--file" => {
                let f = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '-F' requires a value"))?;
                file_arg = Some(f.clone());
                i += 1;
            }
            s if s.starts_with("--file=") => {
                file_arg = Some(s["--file=".len()..].to_string());
            }
            s if s.starts_with("-F") && s.len() > 2 => {
                file_arg = Some(s[2..].to_string());
            }
            "-C" | "--reuse-message" => {
                let c = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '-C' requires a value"))?;
                reuse_commit = Some(c.clone());
                i += 1;
            }
            s if s.starts_with("--reuse-message=") => {
                reuse_commit = Some(s["--reuse-message=".len()..].to_string());
            }
            s if s.starts_with("-C") && s.len() > 2 => {
                reuse_commit = Some(s[2..].to_string());
            }
            "-c" | "--reedit-message" => {
                let c = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '-c' requires a value"))?;
                reedit_commit = Some(c.clone());
                i += 1;
            }
            s if s.starts_with("--reedit-message=") => {
                reedit_commit = Some(s["--reedit-message=".len()..].to_string());
            }
            "--amend" => amend = true,
            "-a" | "--all" => all_tracked = true,
            "-s" | "--signoff" => signoff = true,
            "--no-signoff" => signoff = false,
            "--allow-empty" => allow_empty = true,
            "--allow-empty-message" => allow_empty_message = true,
            "--no-edit" => _no_edit = true,
            "-e" | "--edit" => _no_edit = false,
            "--author" => {
                let a = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--author' requires a value"))?;
                author_override = Some(a.clone());
                i += 1;
            }
            s if s.starts_with("--author=") => {
                author_override = Some(s["--author=".len()..].to_string());
            }
            "--date" => {
                let d = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--date' requires a value"))?;
                date_override = Some(d.clone());
                i += 1;
            }
            s if s.starts_with("--date=") => {
                date_override = Some(s["--date=".len()..].to_string());
            }
            "--reset-author" => reset_author = true,
            "--cleanup" => {
                let c = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--cleanup' requires a value"))?;
                cleanup_arg = Some(c.clone());
                i += 1;
            }
            s if s.starts_with("--cleanup=") => {
                cleanup_arg = Some(s["--cleanup=".len()..].to_string());
            }
            "--fixup" => {
                let f = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--fixup' requires a value"))?;
                fixup_arg = Some(f.clone());
                i += 1;
            }
            s if s.starts_with("--fixup=") => {
                fixup_arg = Some(s["--fixup=".len()..].to_string());
            }
            "--squash" => {
                let sq = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--squash' requires a value"))?;
                squash_arg = Some(sq.clone());
                i += 1;
            }
            s if s.starts_with("--squash=") => {
                squash_arg = Some(s["--squash=".len()..].to_string());
            }
            "-o" | "--only" => only_paths = true,
            "-i" | "--include" => include_paths = true,
            "--dry-run" => dry_run = true,
            "--short" => {
                dry_run = true;
                dry_format = Some(StatusFormat::Short);
            }
            "--porcelain" => {
                dry_run = true;
                dry_format = Some(StatusFormat::PorcelainV1);
            }
            "--long" => {
                dry_run = true;
                dry_format = Some(StatusFormat::Long);
            }
            "-z" | "--null" => nul_terminated = true,
            "--branch" => show_branch = true,
            "--status" => _status_opt = Some(true),
            "--no-status" => _status_opt = Some(false),
            "-t" | "--template" => {
                let t = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--template' requires a value"))?;
                template_arg = Some(t.clone());
                i += 1;
            }
            s if s.starts_with("--template=") => {
                template_arg = Some(s["--template=".len()..].to_string());
            }
            "-q" | "--quiet" => quiet = true,
            "-v" | "--verbose" => _verbose = true,
            "-n" | "--no-verify" | "--verify" | "--no-post-rewrite" | "--no-gpg-sign" => {}
            "-u" | "--untracked-files" => _untracked_opt = Some(Some(1)),
            s if s.starts_with("--untracked-files=") => {
                _untracked_opt = Some(parse_untracked_mode(&s["--untracked-files=".len()..])?);
            }
            s if s.starts_with("-u") && s.len() > 2 => {
                _untracked_opt = Some(parse_untracked_mode(&s[2..])?);
            }
            "--trailer" => {
                let tr = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--trailer' requires a value"))?;
                trailers.push(tr.clone());
                i += 1;
            }
            s if s.starts_with("--trailer=") => {
                trailers.push(s["--trailer=".len()..].to_string());
            }
            s if s.starts_with('-') && s.len() > 1 && !s.starts_with("--") => {
                let chars: Vec<char> = s[1..].chars().collect();
                let mut j = 0;
                while j < chars.len() {
                    match chars[j] {
                        'a' => all_tracked = true,
                        's' => signoff = true,
                        'q' => quiet = true,
                        'v' => _verbose = true,
                        'n' | 'e' => {}
                        'o' => only_paths = true,
                        'i' => include_paths = true,
                        'z' => nul_terminated = true,
                        'm' => {
                            let rest: String = chars[j + 1..].iter().collect();
                            if !rest.is_empty() {
                                messages.push(rest);
                            } else {
                                let m = args.get(i + 1).ok_or_else(|| {
                                    CliError::usage("switch 'm' requires a value")
                                })?;
                                messages.push(m.clone());
                                i += 1;
                            }
                            break;
                        }
                        'F' => {
                            let rest: String = chars[j + 1..].iter().collect();
                            if !rest.is_empty() {
                                file_arg = Some(rest);
                            } else {
                                let f = args.get(i + 1).ok_or_else(|| {
                                    CliError::usage("switch 'F' requires a value")
                                })?;
                                file_arg = Some(f.clone());
                                i += 1;
                            }
                            break;
                        }
                        other => {
                            return Err(CliError::usage(format!("unknown switch '{}'", other)));
                        }
                    }
                    j += 1;
                }
            }
            s if s.starts_with("--") => {
                return Err(CliError::usage(format!("unknown option '{}'", s)));
            }
            _ => positionals.push(arg.to_string()),
        }
        i += 1;
    }

    if only_paths && include_paths {
        return Err(CliError::fatal("Only one of --include/--only can be used."));
    }
    if all_tracked && (!positionals.is_empty() || pathspec_from_file.is_some()) {
        return Err(CliError::fatal("paths '...' with -a does not make sense"));
    }
    if all_tracked && (only_paths || include_paths) {
        return Err(CliError::fatal("cannot combine -a with -o or -i"));
    }
    if pathspec_file_nul && pathspec_from_file.is_none() {
        return Err(CliError::usage(
            "the option '--pathspec-file-nul' requires '--pathspec-from-file'",
        ));
    }
    if pathspec_from_file.is_some() && !positionals.is_empty() {
        return Err(CliError::fatal(
            "'--pathspec-from-file' and pathspec arguments cannot be used together",
        ));
    }

    let repo = Repo::open(opts)?;
    let wt = repo.work_tree()?.to_path_buf();
    let gd = repo.paths().git_dir().to_path_buf();
    let mut real_index = read_or_empty_index(&repo)?;

    // Check unmerged index entries.
    if real_index.has_conflicts() {
        return Err(CliError::fatal(
            "Committing is not possible because you have unmerged files.\nhint: Fix them up in the work tree, and then use 'git add/rm <file>'\nhint: as appropriate to mark resolution and make a commit.",
        ));
    }

    // Read merge / cherry-pick / revert state.
    let merge_head_path = gd.join("MERGE_HEAD");
    let cherry_pick_head_path = gd.join("CHERRY_PICK_HEAD");
    let _revert_head_path = gd.join("REVERT_HEAD");
    let merge_msg_path = gd.join("MERGE_MSG");
    let squash_msg_path = gd.join("SQUASH_MSG");

    let mut merge_parents: Vec<ObjectId> = Vec::new();
    let in_merge = merge_head_path.exists();
    if in_merge {
        let raw = fs::read_to_string(&merge_head_path)?;
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let oid = ObjectId::from_hex(trimmed)
                .map_err(|_| CliError::fatal(format!("invalid MERGE_HEAD entry '{}'", trimmed)))?;
            merge_parents.push(oid);
        }
    }

    let has_pathspecs = !positionals.is_empty() || pathspec_from_file.is_some();
    if in_merge && amend {
        return Err(CliError::fatal(
            "You are in the middle of a merge -- cannot amend.",
        ));
    }
    if in_merge && has_pathspecs && !include_paths {
        return Err(CliError::fatal(
            "cannot do a partial commit during a merge.",
        ));
    }
    if (only_paths || include_paths) && !has_pathspecs {
        return Err(CliError::fatal(
            "No paths with --include/--only does not make sense.",
        ));
    }

    let head_commit_oid = read_head_commit_oid(&repo)?;
    let head_commit: Option<Commit> = match head_commit_oid {
        Some(oid) => {
            let obj = repo
                .odb()
                .read(&oid)?
                .ok_or_else(|| CliError::fatal(format!("missing HEAD commit {}", oid)))?;
            Some(Commit::parse(obj.data())?)
        }
        None => None,
    };

    if amend && head_commit.is_none() {
        return Err(CliError::fatal(
            "You have nothing to amend.",
        ));
    }

    let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;

    // Determine commit index (either real_index or temporary index for `-o` partial commit).
    let mut commit_index = if all_tracked {
        let mut idx = if dry_run {
            real_index.clone()
        } else {
            real_index.clone()
        };
        let add_opts = AddOptions {
            update_only: true,
            ..AddOptions::default()
        };
        let added = add_paths(repo.paths(), repo.odb(), &mut idx, &ignore, &[], &add_opts)?;
        if !dry_run {
            for p in &added {
                if let Some(entry) = idx.get(p, 0) {
                    freshen_object(repo.odb(), entry.id());
                }
            }
            real_index = idx.clone();
        }
        idx
    } else if has_pathspecs {
        let norm_pos = normalize_pathspecs_for_repo(&repo, &positionals)?;
        let ps = build_pathspec(
            opts,
            repo.prefix(),
            &norm_pos,
            pathspec_from_file.as_deref(),
            pathspec_file_nul,
        )?;
        // Collect matching tracked paths (or files on disk for `-i` / `-o`).
        let mut matched_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
        for e in real_index.entries() {
            if e.stage() == 0 && ps.matches(e.path(), false) {
                matched_paths.insert(e.path().to_vec());
            }
        }
        if matched_paths.is_empty() {
            return Err(CliError::fail(format!(
                "error: pathspec '{}' did not match any file(s) known to git",
                positionals.first().map(String::as_str).unwrap_or("")
            )));
        }

        if include_paths {
            let mut idx = real_index.clone();
            for rel in &matched_paths {
                if real_index
                    .get(rel, 0)
                    .map_or(false, |e| e.flags().skip_worktree())
                {
                    continue;
                }
                stage_or_remove_single_path(&wt, repo.odb(), &mut idx, rel, dry_run)?;
            }
            if !dry_run {
                real_index = idx.clone();
            }
            idx
        } else {
            // `--only` (default for `git commit <paths>...`): start temp index from HEAD tree.
            let mut temp_idx = Index::new();
            if let Some(ref hc) = head_commit {
                let flat = flatten_tree(repo.odb(), hc.tree())?;
                for (path, (mode, oid)) in flat {
                    temp_idx.insert(IndexEntry::new(
                        StatData::default(),
                        mode,
                        oid,
                        0,
                        path,
                        EntryFlags::new(),
                    ));
                }
            }
            for rel in &matched_paths {
                if real_index
                    .get(rel, 0)
                    .map_or(false, |e| e.flags().skip_worktree())
                {
                    continue;
                }
                stage_or_remove_single_path(&wt, repo.odb(), &mut temp_idx, rel, dry_run)?;
                if !dry_run {
                    stage_or_remove_single_path(&wt, repo.odb(), &mut real_index, rel, false)?;
                }
            }
            temp_idx
        }
    } else {
        real_index.clone()
    };

    // Determine parents.
    let parents: Vec<ObjectId> = if amend {
        head_commit
            .as_ref()
            .map(|c| c.parents().to_vec())
            .unwrap_or_default()
    } else if let Some(hoid) = head_commit_oid {
        let mut ps = vec![hoid];
        ps.extend(merge_parents.iter().copied());
        ps
    } else {
        Vec::new()
    };

    // Baseline tree for empty-commit detection.
    let compare_tree_oid: Option<ObjectId> = if amend {
        parents
            .first()
            .and_then(|p| peel_to_tree(repo.odb(), p).ok())
    } else {
        head_commit.as_ref().map(|c| *c.tree())
    };

    // Dry-run mode: show status of what would be committed and exit 0 if commitable, 1 if empty.
    if dry_run {
        let (detect_renames, detect_copies, rename_threshold) =
            resolve_status_rename_config(repo.config());
        let st_opts = StatusOptions {
            untracked: _untracked_opt.unwrap_or(Some(0)),
            show_ignored: false,
            detect_renames: detect_renames && !detect_copies,
            rename_threshold,
            pathspec: None,
            may_write_index: false,
            show_branch,
            submodule_summary: false,
        };
        let mut report = status(
            repo.paths(),
            repo.odb(),
            repo.refs(),
            &mut commit_index,
            &ignore,
            &st_opts,
        )?;
        if detect_copies {
            apply_staged_renames_and_copies(&repo, &commit_index, &mut report, rename_threshold)?;
        }
        let fmt = dry_format.unwrap_or(StatusFormat::Long);
        let mut out = io::BufWriter::new(io::stdout().lock());
        match fmt {
            StatusFormat::PorcelainV1 => {
                out.write_all(&report.format_porcelain(show_branch, nul_terminated))?;
            }
            StatusFormat::Short => {
                write_status_short(&mut out, &repo, &report, show_branch, nul_terminated, true)?;
            }
            _ => {
                write_status_long(&mut out, &repo, &report, false, true)?;
            }
        }
        out.flush()?;
        let has_staged = report
            .entries
            .iter()
            .any(|e| e.index_state != StatusState::Unmodified && e.index_state != StatusState::Untracked && e.index_state != StatusState::Ignored);
        return Ok(if has_staged || allow_empty || in_merge { 0 } else { 1 });
    }

    // Write tree object and check for empty commit.
    let new_tree_oid = match commit_index.write_tree_and_cache(repo.odb()) {
        Ok(oid) => oid,
        Err(e) if is_odb_permission_denied_idx(&e) => {
            emit_odb_permission_denied(&repo);
            return Err(CliError::fail("Error building trees"));
        }
        Err(e) => return Err(CliError::from(e)),
    };
    freshen_tree_objects(repo.odb(), &new_tree_oid);
    let is_empty_change = match compare_tree_oid {
        Some(ref prev_tree) => *prev_tree == new_tree_oid,
        None => commit_index.entries().is_empty(),
    };
    if is_empty_change && !allow_empty && !in_merge {
        let mut st_idx = real_index.clone();
        let (detect_renames, detect_copies, rename_threshold) =
            resolve_status_rename_config(repo.config());
        let st_opts = StatusOptions {
            untracked: Some(0),
            detect_renames: detect_renames && !detect_copies,
            rename_threshold,
            may_write_index: false,
            show_branch: true,
            ..StatusOptions::default()
        };
        if let Ok(mut report) = status(
            repo.paths(),
            repo.odb(),
            repo.refs(),
            &mut st_idx,
            &ignore,
            &st_opts,
        ) {
            if detect_copies {
                let _ = apply_staged_renames_and_copies(
                    &repo,
                    &st_idx,
                    &mut report,
                    rename_threshold,
                );
            }
            let mut out = io::BufWriter::new(io::stdout().lock());
            let _ = write_status_long(&mut out, &repo, &report, false, true);
            let _ = out.flush();
        }
        return Ok(1);
    }

    // Resolve committer & author signatures.
    let resolver = IdentResolver::new(repo.config());
    let committer = resolve_commit_ident(&repo, &resolver, false, None, None)?;

    let reuse_ref = reuse_commit.as_deref().or(reedit_commit.as_deref());
    let reused_commit_obj: Option<Commit> = match reuse_ref {
        Some(spec) => {
            let oid = resolve_rev(&repo, spec)?;
            let cid = peel_to_commit(repo.odb(), &oid)?;
            let obj = repo
                .odb()
                .read(&cid)?
                .ok_or_else(|| CliError::fatal(format!("missing commit {}", cid)))?;
            Some(Commit::parse(obj.data())?)
        }
        None => None,
    };

    let cherry_pick_commit: Option<Commit> = if cherry_pick_head_path.exists() {
        let hex = fs::read_to_string(&cherry_pick_head_path)?;
        ObjectId::from_hex(hex.trim())
            .ok()
            .and_then(|oid| repo.odb().read(&oid).ok().flatten())
            .and_then(|obj| Commit::parse(obj.data()).ok())
    } else {
        None
    };

    let author: Signature = if let Some(ref auth_str) = author_override {
        let resolved_auth = if auth_str.contains('<') && auth_str.contains('>') {
            auth_str.clone()
        } else {
            // Search existing commits for matching author substring.
            find_author_in_history(&repo, auth_str)?.ok_or_else(|| {
                CliError::fatal(format!(
                    "No existing author found with '{}'",
                    auth_str
                ))
            })?
        };
        resolve_commit_ident(&repo, &resolver, true, Some(&resolved_auth), date_override.as_deref())?
    } else if reset_author {
        resolve_commit_ident(&repo, &resolver, true, None, date_override.as_deref())?
    } else if let Some(ref rc) = reused_commit_obj {
        let base = rc.author().clone();
        if let Some(ref d) = date_override {
            let when = parse_git_date_now(d)?;
            Signature::new(base.name().to_string(), base.email().to_string(), when)
        } else {
            base
        }
    } else if amend {
        let base = head_commit.as_ref().unwrap().author().clone();
        if let Some(ref d) = date_override {
            let when = parse_git_date_now(d)?;
            Signature::new(base.name().to_string(), base.email().to_string(), when)
        } else {
            base
        }
    } else if let Some(ref cpc) = cherry_pick_commit {
        let base = cpc.author().clone();
        if let Some(ref d) = date_override {
            let when = parse_git_date_now(d)?;
            Signature::new(base.name().to_string(), base.email().to_string(), when)
        } else {
            base
        }
    } else {
        resolve_commit_ident(&repo, &resolver, true, None, date_override.as_deref())?
    };

    // Assemble commit message.
    let (raw_message, from_explicit_non_editor) = assemble_commit_message(
        &repo,
        &messages,
        file_arg.as_deref(),
        reused_commit_obj.as_ref(),
        fixup_arg.as_deref(),
        squash_arg.as_deref(),
        template_arg.as_deref(),
        amend,
        head_commit.as_ref(),
        &merge_msg_path,
        &squash_msg_path,
        cherry_pick_commit.as_ref(),
    )?;

    let cleanup_mode = resolve_cleanup_mode(repo.config(), cleanup_arg.as_deref())?;
    let comment_char = repo
        .config()
        .get("core.commentchar")
        .and_then(|s| s.chars().next())
        .unwrap_or('#');
    let mut final_msg = clean_commit_message(
        &raw_message,
        cleanup_mode,
        from_explicit_non_editor,
        comment_char,
    );

    // Append `--trailer` entries.
    for tr in &trailers {
        if !final_msg.ends_with('\n') && !final_msg.is_empty() {
            final_msg.push('\n');
        }
        if !final_msg.ends_with("\n\n") && !final_msg.is_empty() {
            // Check if last paragraph already looks like trailers.
            let last_para = final_msg.trim_end_matches('\n').rsplit("\n\n").next().unwrap_or("");
            let is_trailer_para = last_para
                .lines()
                .all(|l| l.contains(": ") || l.contains("= "));
            if !is_trailer_para {
                final_msg.push('\n');
            }
        }
        let formatted = if let Some((k, v)) = tr.split_once('=') {
            format!("{}: {}", k.trim(), v.trim())
        } else if let Some((k, v)) = tr.split_once(':') {
            format!("{}: {}", k.trim(), v.trim())
        } else {
            tr.clone()
        };
        final_msg.push_str(&formatted);
        final_msg.push('\n');
    }

    // Append `Signed-off-by:` if `-s` / `--signoff`.
    if signoff {
        let sob = format!("Signed-off-by: {} <{}>", committer.name(), committer.email());
        let already_present = final_msg.lines().any(|l| l.trim() == sob);
        if !already_present {
            if !final_msg.is_empty() && !final_msg.ends_with('\n') {
                final_msg.push('\n');
            }
            if !final_msg.is_empty() {
                let last_para = final_msg.trim_end_matches('\n').rsplit("\n\n").next().unwrap_or("");
                let is_trailer_para = !last_para.is_empty()
                    && last_para.lines().all(|l| {
                        l.split_once(": ")
                            .map(|(k, _)| !k.is_empty() && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'))
                            .unwrap_or(false)
                    });
                if !is_trailer_para {
                    final_msg.push('\n');
                }
            }
            final_msg.push_str(&sob);
            final_msg.push('\n');
        }
    }

    if final_msg.trim().is_empty() && !allow_empty_message {
        return Err(CliError::fail("Aborting commit due to empty commit message."));
    }

    // Write COMMIT_EDITMSG.
    let _ = fs::write(gd.join("COMMIT_EDITMSG"), final_msg.as_bytes());

    // Create & write commit object.
    let commit = Commit::new(
        new_tree_oid,
        parents.clone(),
        author,
        committer,
        Vec::new(),
        final_msg.clone(),
    );
    let new_commit_oid = match repo.odb().write(ObjectKind::Commit, &commit.serialize()) {
        Ok(oid) => {
            freshen_object(repo.odb(), &oid);
            oid
        }
        Err(e) if is_odb_permission_denied_odb(&e) => {
            emit_odb_permission_denied(&repo);
            return Err(CliError::fail("failed to write commit object"));
        }
        Err(e) => return Err(CliError::from(e)),
    };

    // Save index (with updated CACHE_TREE when committing full real index).
    if !has_pathspecs || include_paths {
        write_index(&repo, &mut commit_index)?;
    } else {
        write_index(&repo, &mut real_index)?;
    }

    // Update HEAD (following symref if attached, or direct if detached) + reflog.
    let subject = commit.subject().to_string();
    let reflog_prefix = if head_commit.is_none() {
        "commit (initial)"
    } else if amend {
        "commit (amend)"
    } else if in_merge {
        "commit (merge)"
    } else {
        "commit"
    };
    let reflog_msg = format!("{}: {}", reflog_prefix, subject);
    let head_ref = RefName::new("HEAD")?;
    let target_ref_name = match repo.refs().read_head()? {
        Head::Attached { refname, .. } | Head::Unborn { refname } => refname,
        Head::Detached { .. } => "HEAD".to_string(),
    };
    let log_head = crate::cli_util::should_log_ref(&repo, "HEAD", false);
    let log_target = if target_ref_name == "HEAD" {
        log_head
    } else {
        crate::cli_util::should_log_ref(&repo, &target_ref_name, false)
    };
    let old_oid = head_commit_oid.unwrap_or_else(ObjectId::null);
    repo.refs()
        .update(&head_ref, &new_commit_oid, head_commit_oid.as_ref(), None)?;
    if log_head {
        repo.refs().append_reflog(
            "HEAD",
            &old_oid,
            &new_commit_oid,
            commit.committer(),
            &reflog_msg,
        )?;
    }
    if target_ref_name != "HEAD" && log_target {
        repo.refs().append_reflog(
            &target_ref_name,
            &old_oid,
            &new_commit_oid,
            commit.committer(),
            &reflog_msg,
        )?;
    }

    // Clear in-progress merge / cherry-pick / revert / squash state files.
    for state_file in [
        "MERGE_HEAD",
        "MERGE_MSG",
        "MERGE_MODE",
        "MERGE_RR",
        "AUTO_MERGE",
        "CHERRY_PICK_HEAD",
        "REVERT_HEAD",
        "SQUASH_MSG",
    ] {
        let p = gd.join(state_file);
        if p.exists() {
            let _ = fs::remove_file(&p);
        }
    }

    adjust_shared_perm_repo(&repo)?;

    // Print commit summary unless `-q`.
    if !quiet {
        let branch_display = match repo.refs().read_head()? {
            Head::Attached { refname, .. } => refname
                .strip_prefix("refs/heads/")
                .unwrap_or(&refname)
                .to_string(),
            Head::Detached { .. } => "detached HEAD".to_string(),
            Head::Unborn { refname } => refname
                .strip_prefix("refs/heads/")
                .unwrap_or(&refname)
                .to_string(),
        };
        let short = abbrev_oid(repo.odb(), repo.config(), &new_commit_oid, None);
        if head_commit.is_none() {
            println!("[{} (root-commit) {}] {}", branch_display, short, subject);
        } else {
            println!("[{} {}] {}", branch_display, short, subject);
        }
        print_commit_summary_changes(&repo, compare_tree_oid.as_ref(), &new_tree_oid)?;
    }

    Ok(0)
}

fn stage_or_remove_single_path(
    wt: &Path,
    odb: &Odb,
    index: &mut Index,
    rel: &[u8],
    dry_run: bool,
) -> Result<(), CliError> {
    let fs_path = join_wt(wt, rel);
    match fs::symlink_metadata(&fs_path) {
        Ok(meta) if !meta.is_dir() => {
            let (mode, data) = if meta.file_type().is_symlink() {
                let target = fs::read_link(&fs_path)?;
                (0o120000u32, target.as_os_str().as_bytes().to_vec())
            } else {
                let mode = if (meta.permissions().mode() & 0o111) != 0 {
                    0o100755u32
                } else {
                    0o100644u32
                };
                (mode, fs::read(&fs_path)?)
            };
            let oid = if dry_run {
                hash_object(ObjectKind::Blob, &data)
            } else {
                odb.write(ObjectKind::Blob, &data)?
            };
            index.remove(rel, None);
            let ent = IndexEntry::new(
                StatData::from_metadata(&meta),
                mode,
                oid,
                0,
                rel.to_vec(),
                EntryFlags::new(),
            );
            index.insert(ent);
        }
        Ok(_) => {}
        Err(e) if is_missing_err(&e) => {
            index.remove(rel, None);
        }
        Err(e) => return Err(CliError::from(e)),
    }
    Ok(())
}

fn resolve_commit_ident(
    repo: &Repo,
    resolver: &IdentResolver<'_>,
    is_author: bool,
    explicit_override: Option<&str>,
    date_override: Option<&str>,
) -> Result<Signature, CliError> {
    let (name_env, email_env, role_section, role_label) = if is_author {
        ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "author", "Author")
    } else {
        ("GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL", "committer", "Committer")
    };

    if explicit_override.is_none() {
        // Explicit empty env var (`GIT_AUTHOR_NAME=` or `GIT_COMMITTER_NAME=`) must NOT fall back
        // to config or OS username; fail immediately like upstream Git's `fmt_ident`.
        if let Ok(val) = std::env::var(name_env) {
            if val.is_empty() {
                let email = std::env::var(email_env)
                    .ok()
                    .filter(|s| !s.is_empty())
                    .or_else(|| repo.config().get(&format!("{}.email", role_section)))
                    .or_else(|| repo.config().get("user.email"))
                    .or_else(|| std::env::var("EMAIL").ok().filter(|s| !s.is_empty()))
                    .unwrap_or_default();
                return Err(CliError::fatal(format!(
                    "empty ident name (for <{}>) not allowed",
                    email
                )));
            }
        }
    }

    let res = if is_author {
        resolver.resolve_author(explicit_override, date_override)
    } else {
        resolver.resolve_committer(date_override)
    };

    match res {
        Ok(sig) => Ok(sig),
        Err(err) => {
            if explicit_override.is_none()
                && err.message.contains("empty ident name")
                && std::env::var_os(name_env).is_none()
            {
                eprintln!(
                    "{} identity unknown\n\n*** Please tell me who you are.\n\nRun\n\n  git config --global user.email \"you@example.com\"\n  git config --global user.name \"Your Name\"\n\nto set your account's default identity.\nOmit --global to set the identity only in this repository.\n",
                    role_label
                );
            }
            Err(err)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_commit_message(
    repo: &Repo,
    messages: &[String],
    file_arg: Option<&str>,
    reused_commit: Option<&Commit>,
    fixup_arg: Option<&str>,
    squash_arg: Option<&str>,
    template_arg: Option<&str>,
    amend: bool,
    head_commit: Option<&Commit>,
    merge_msg_path: &Path,
    squash_msg_path: &Path,
    cherry_pick_commit: Option<&Commit>,
) -> Result<(String, bool), CliError> {
    let mut parts: Vec<String> = Vec::new();
    let mut explicit_non_editor = false;

    if let Some(fix) = fixup_arg {
        let (prefix, target_spec) = if let Some(rest) = fix.strip_prefix("amend:") {
            ("amend! ", rest)
        } else if let Some(rest) = fix.strip_prefix("reword:") {
            ("amend! ", rest)
        } else {
            ("fixup! ", fix)
        };
        let oid = resolve_rev(repo, target_spec)?;
        let cid = peel_to_commit(repo.odb(), &oid)?;
        let subj = commit_subject(repo.odb(), &cid);
        parts.push(format!("{}{}", prefix, subj));
        explicit_non_editor = true;
    }

    if let Some(sq) = squash_arg {
        let oid = resolve_rev(repo, sq)?;
        let cid = peel_to_commit(repo.odb(), &oid)?;
        let subj = commit_subject(repo.odb(), &cid);
        parts.push(format!("squash! {}", subj));
        explicit_non_editor = true;
    }

    if !messages.is_empty() {
        for m in messages {
            parts.push(m.clone());
        }
        explicit_non_editor = true;
    } else if let Some(f) = file_arg {
        let content = if f == "-" {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            buf
        } else {
            let p = resolve_worktree_arg_path(repo, f);
            fs::read_to_string(&p)
                .map_err(|e| CliError::fatal(format!("could not read log file '{}': {}", f, e)))?
        };
        parts.push(content);
        explicit_non_editor = true;
    } else if let Some(rc) = reused_commit {
        parts.push(rc.message().to_string());
        explicit_non_editor = true;
    } else if parts.is_empty() {
        if merge_msg_path.exists() {
            parts.push(fs::read_to_string(merge_msg_path)?);
        } else if squash_msg_path.exists() {
            parts.push(fs::read_to_string(squash_msg_path)?);
        } else if let Some(cpc) = cherry_pick_commit {
            parts.push(cpc.message().to_string());
        } else if amend {
            if let Some(hc) = head_commit {
                parts.push(hc.message().to_string());
                explicit_non_editor = true;
            }
        } else if let Some(tpl) = template_arg
            .map(str::to_string)
            .or_else(|| repo.config().get("commit.template"))
        {
            let p = resolve_worktree_arg_path(repo, &tpl);
            parts.push(fs::read_to_string(&p).map_err(|e| {
                CliError::fatal(format!("could not read '{}': {}", tpl, e))
            })?);
        } else {
            return Err(CliError::fail(
                "Aborting commit due to empty commit message.",
            ));
        }
    }

    Ok((parts.join("\n\n"), explicit_non_editor))
}

fn resolve_cleanup_mode(config: &Config, explicit: Option<&str>) -> Result<CleanupMode, CliError> {
    let raw = explicit
        .map(str::to_string)
        .or_else(|| config.get("commit.cleanup"))
        .unwrap_or_else(|| "default".to_string());
    match raw.trim().to_ascii_lowercase().as_str() {
        "default" | "" => Ok(CleanupMode::Default),
        "strip" => Ok(CleanupMode::Strip),
        "whitespace" => Ok(CleanupMode::Whitespace),
        "verbatim" => Ok(CleanupMode::Verbatim),
        "scissors" => Ok(CleanupMode::Scissors),
        other => Err(CliError::fatal(format!("Invalid cleanup mode {}", other))),
    }
}

fn clean_commit_message(
    raw: &str,
    mode: CleanupMode,
    from_explicit_non_editor: bool,
    comment_char: char,
) -> String {
    let effective = match mode {
        CleanupMode::Default => {
            if from_explicit_non_editor {
                CleanupMode::Whitespace
            } else {
                CleanupMode::Strip
            }
        }
        other => other,
    };

    if effective == CleanupMode::Verbatim {
        return raw.to_string();
    }

    let mut text = raw.replace("\r\n", "\n");
    if effective == CleanupMode::Scissors {
        let scissor_marker = format!("{} ------------------------ >8 ------------------------", comment_char);
        if let Some(idx) = text.find(&scissor_marker) {
            text.truncate(idx);
        }
    }

    let strip_comments = matches!(effective, CleanupMode::Strip | CleanupMode::Scissors);
    let mut lines: Vec<&str> = Vec::new();
    let mut prev_blank = true;
    for line in text.lines() {
        if strip_comments && line.starts_with(comment_char) {
            continue;
        }
        let trimmed_end = line.trim_end_matches(|c: char| c == ' ' || c == '\t');
        if trimmed_end.is_empty() {
            if !prev_blank {
                lines.push("");
                prev_blank = true;
            }
        } else {
            lines.push(trimmed_end);
            prev_blank = false;
        }
    }
    while lines.last() == Some(&"") {
        lines.pop();
    }
    if lines.is_empty() {
        String::new()
    } else {
        let mut out = lines.join("\n");
        out.push('\n');
        out
    }
}

fn find_author_in_history(repo: &Repo, pattern: &str) -> Result<Option<String>, CliError> {
    let Some(head_oid) = read_head_commit_oid(repo)? else {
        return Ok(None);
    };
    let mut queue = std::collections::VecDeque::new();
    let mut seen = BTreeSet::new();
    queue.push_back(head_oid);
    let lower_pat = pattern.to_ascii_lowercase();
    while let Some(cid) = queue.pop_front() {
        if !seen.insert(cid) {
            continue;
        }
        let Some(obj) = repo.odb().read(&cid)? else {
            continue;
        };
        let Ok(c) = Commit::parse(obj.data()) else {
            continue;
        };
        let ident = format!("{} <{}>", c.author().name(), c.author().email());
        if ident.to_ascii_lowercase().contains(&lower_pat) {
            return Ok(Some(ident));
        }
        for p in c.parents() {
            queue.push_back(*p);
        }
    }
    Ok(None)
}

fn print_commit_summary_changes(
    repo: &Repo,
    old_tree: Option<&ObjectId>,
    new_tree: &ObjectId,
) -> Result<(), CliError> {
    let old_map = match old_tree {
        Some(t) => flatten_tree(repo.odb(), t)?,
        None => BTreeMap::new(),
    };
    let new_map = flatten_tree(repo.odb(), new_tree)?;

    let mut changed_files = 0usize;
    let mut created: Vec<(u32, Vec<u8>)> = Vec::new();
    let mut deleted: Vec<(u32, Vec<u8>)> = Vec::new();

    for (path, (nm, noid)) in &new_map {
        match old_map.get(path) {
            None => {
                changed_files += 1;
                created.push((*nm, path.clone()));
            }
            Some((om, ooid)) if om != nm || ooid != noid => {
                changed_files += 1;
            }
            _ => {}
        }
    }
    for (path, (om, _)) in &old_map {
        if !new_map.contains_key(path) {
            changed_files += 1;
            deleted.push((*om, path.clone()));
        }
    }

    if changed_files > 0 {
        println!(
            " {} file{} changed",
            changed_files,
            if changed_files == 1 { "" } else { "s" }
        );
        for (m, p) in &created {
            println!(" create mode {:06o} {}", m, String::from_utf8_lossy(p));
        }
        for (m, p) in &deleted {
            println!(" delete mode {:06o} {}", m, String::from_utf8_lossy(p));
        }
    }
    Ok(())
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn make_test_repo(tag: &str) -> PathBuf {
        let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rgit-cli-wt-test-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&root);
        let gd = root.join(".git");
        fs::create_dir_all(gd.join("objects/pack")).unwrap();
        fs::create_dir_all(gd.join("refs/heads")).unwrap();
        fs::create_dir_all(gd.join("refs/tags")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            gd.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n[user]\n\tname = Test User\n\temail = test@example.com\n",
        )
        .unwrap();
        root
    }

    fn opts_for(root: &Path) -> GlobalOpts {
        GlobalOpts {
            git_dir: Some(root.join(".git")),
            work_tree: Some(root.to_path_buf()),
            ..GlobalOpts::default()
        }
    }

    fn v(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn add_commit_status_rm_mv_clean_lifecycle() {
        let root = make_test_repo("lifecycle");
        let opts = opts_for(&root);

        fs::write(root.join("a.txt"), "hello\n").unwrap();
        fs::write(root.join("b.txt"), "world\n").unwrap();
        fs::write(root.join(".gitignore"), "*.tmp\n").unwrap();
        fs::write(root.join("scratch.tmp"), "ignored\n").unwrap();

        // Add ignored without -f fails with exit 1.
        assert_eq!(run(&opts, "add", &v(&["scratch.tmp"])).unwrap(), 1);
        // Add normal files + --chmod=+x.
        assert_eq!(run(&opts, "add", &v(&["a.txt", "b.txt", ".gitignore"])).unwrap(), 0);
        assert_eq!(run(&opts, "add", &v(&["--chmod=+x", "a.txt"])).unwrap(), 0);

        let idx = Index::read(&root.join(".git/index")).unwrap();
        assert_eq!(idx.get(b"a.txt", 0).unwrap().mode(), 0o100755);

        // Commit initial.
        assert_eq!(run(&opts, "commit", &v(&["-m", "initial", "-s"])).unwrap(), 0);

        // Clean status with --no-optional-locks succeeds and does not rewrite index.
        let mtime_before = fs::metadata(root.join(".git/index")).unwrap().modified().unwrap();
        let mut nol_opts = opts.clone();
        nol_opts.no_optional_locks = true;
        assert_eq!(run(&nol_opts, "status", &v(&["--porcelain"])).unwrap(), 0);
        assert_eq!(run(&nol_opts, "status", &v(&["--porcelain=v2", "-b"])).unwrap(), 0);
        let mtime_after = fs::metadata(root.join(".git/index")).unwrap().modified().unwrap();
        assert_eq!(mtime_before, mtime_after);

        // mv b.txt -> c.txt
        assert_eq!(run(&opts, "mv", &v(&["b.txt", "c.txt"])).unwrap(), 0);
        assert!(!root.join("b.txt").exists());
        assert!(root.join("c.txt").exists());
        assert_eq!(run(&opts, "commit", &v(&["-m", "rename b to c"])).unwrap(), 0);

        // rm c.txt
        assert_eq!(run(&opts, "rm", &v(&["c.txt"])).unwrap(), 0);
        assert!(!root.join("c.txt").exists());
        assert_eq!(run(&opts, "commit", &v(&["-m", "remove c"])).unwrap(), 0);

        // clean: requires -f by default, removes untracked files and -x ignored.
        fs::write(root.join("junk.txt"), "junk\n").unwrap();
        assert!(run(&opts, "clean", &v(&[])).is_err());
        assert_eq!(run(&opts, "clean", &v(&["-n"])).unwrap(), 0);
        assert!(root.join("junk.txt").exists());
        assert_eq!(run(&opts, "clean", &v(&["-f"])).unwrap(), 0);
        assert!(!root.join("junk.txt").exists());
        assert!(root.join("scratch.tmp").exists());
        assert_eq!(run(&opts, "clean", &v(&["-f", "-X"])).unwrap(), 0);
        assert!(!root.join("scratch.tmp").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn checkout_switch_restore_and_linked_worktree() {
        let root = make_test_repo("co_switch_wt");
        let opts = opts_for(&root);

        fs::write(root.join("file.txt"), "v1\n").unwrap();
        assert_eq!(run(&opts, "add", &v(&["file.txt"])).unwrap(), 0);
        assert_eq!(run(&opts, "commit", &v(&["-m", "v1"])).unwrap(), 0);

        // Switch -c topic and modify file.txt.
        assert_eq!(run(&opts, "switch", &v(&["-c", "topic"])).unwrap(), 0);
        fs::write(root.join("file.txt"), "v2\n").unwrap();
        assert_eq!(run(&opts, "commit", &v(&["-a", "-m", "v2"])).unwrap(), 0);

        // Checkout back to main using `-`!
        assert_eq!(run(&opts, "checkout", &v(&["-"])).unwrap(), 0);
        assert_eq!(fs::read_to_string(root.join("file.txt")).unwrap(), "v1\n");

        // Dirty file.txt and restore it from HEAD.
        fs::write(root.join("file.txt"), "dirty\n").unwrap();
        assert_eq!(run(&opts, "restore", &v(&["file.txt"])).unwrap(), 0);
        assert_eq!(fs::read_to_string(root.join("file.txt")).unwrap(), "v1\n");

        // Restore from topic with -s and -S -W.
        assert_eq!(run(&opts, "restore", &v(&["-s", "topic", "-S", "-W", "file.txt"])).unwrap(), 0);
        assert_eq!(fs::read_to_string(root.join("file.txt")).unwrap(), "v2\n");
        assert_eq!(run(&opts, "restore", &v(&["-S", "-W", "file.txt"])).unwrap(), 0);
        assert_eq!(fs::read_to_string(root.join("file.txt")).unwrap(), "v1\n");

        // Linked worktree add / list / lock / unlock / move / remove.
        let wt1 = root.parent().unwrap().join(format!(
            "rgit-cli-wt-linked-{}-1",
            std::process::id()
        ));
        let wt2 = root.parent().unwrap().join(format!(
            "rgit-cli-wt-linked-{}-2",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&wt1);
        let _ = fs::remove_dir_all(&wt2);

        assert_eq!(
            run(&opts, "worktree", &v(&["add", wt1.to_str().unwrap(), "topic"])).unwrap(),
            0
        );
        assert_eq!(fs::read_to_string(wt1.join("file.txt")).unwrap(), "v2\n");
        assert_eq!(run(&opts, "worktree", &v(&["list", "--porcelain"])).unwrap(), 0);
        assert_eq!(
            run(&opts, "worktree", &v(&["lock", "--reason", "busy", wt1.to_str().unwrap()])).unwrap(),
            0
        );
        assert!(run(&opts, "worktree", &v(&["remove", wt1.to_str().unwrap()])).is_err());
        assert_eq!(run(&opts, "worktree", &v(&["unlock", wt1.to_str().unwrap()])).unwrap(), 0);
        assert_eq!(
            run(&opts, "worktree", &v(&["move", wt1.to_str().unwrap(), wt2.to_str().unwrap()])).unwrap(),
            0
        );
        assert!(wt2.join("file.txt").exists());
        assert_eq!(run(&opts, "worktree", &v(&["remove", wt2.to_str().unwrap()])).unwrap(), 0);
        assert!(!wt2.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn commit_amend_partial_only_cleanup_and_merge_head() {
        let root = make_test_repo("commit_opts");
        let opts = opts_for(&root);

        fs::write(root.join("f1.txt"), "one\n").unwrap();
        fs::write(root.join("f2.txt"), "two\n").unwrap();
        assert_eq!(run(&opts, "add", &v(&["-A"])).unwrap(), 0);
        assert_eq!(run(&opts, "commit", &v(&["-m", "first"])).unwrap(), 0);

        // Amend message without changing tree.
        assert_eq!(run(&opts, "commit", &v(&["--amend", "-m", "first amended"])).unwrap(), 0);
        let repo = Repo::open_at(&opts, &root).unwrap();
        let h = repo.refs().resolve("HEAD").unwrap().unwrap();
        let c = Commit::parse(repo.odb().read(&h).unwrap().unwrap().data()).unwrap();
        assert_eq!(c.subject(), "first amended");

        // Partial `-o` commit: stage f1, edit f2, commit only f2.
        fs::write(root.join("f1.txt"), "one-staged\n").unwrap();
        assert_eq!(run(&opts, "add", &v(&["f1.txt"])).unwrap(), 0);
        fs::write(root.join("f2.txt"), "two-edited\n").unwrap();
        assert_eq!(run(&opts, "commit", &v(&["-m", "only f2", "f2.txt"])).unwrap(), 0);

        // f1.txt should still have staged changes vs HEAD, while f2.txt matches HEAD.
        let repo2 = Repo::open_at(&opts, &root).unwrap();
        let h2 = repo2.refs().resolve("HEAD").unwrap().unwrap();
        let c2 = Commit::parse(repo2.odb().read(&h2).unwrap().unwrap().data()).unwrap();
        let tree_map = flatten_tree(repo2.odb(), c2.tree()).unwrap();
        assert_eq!(
            read_blob_bytes(repo2.odb(), &tree_map[b"f1.txt".as_slice()].1).unwrap(),
            b"one\n"
        );
        assert_eq!(
            read_blob_bytes(repo2.odb(), &tree_map[b"f2.txt".as_slice()].1).unwrap(),
            b"two-edited\n"
        );

        // Cleanup modes unit check.
        assert_eq!(
            clean_commit_message("# comment\nhello  \n\n\nworld\n", CleanupMode::Strip, false, '#'),
            "hello\n\nworld\n"
        );
        assert_eq!(
            clean_commit_message("# keep\nhello\n", CleanupMode::Whitespace, true, '#'),
            "# keep\nhello\n"
        );
        assert_eq!(
            clean_commit_message(
                "title\n# ------------------------ >8 ------------------------\nignored\n",
                CleanupMode::Scissors,
                false,
                '#'
            ),
            "title\n"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn status_no_optional_locks_and_rename_copy_detection() {
        let root = make_test_repo("status_renames_locks");
        let opts = opts_for(&root);

        fs::write(root.join("original.txt"), "line1\nline2\nline3\n").unwrap();
        assert_eq!(run(&opts, "add", &v(&["original.txt"])).unwrap(), 0);
        assert_eq!(run(&opts, "commit", &v(&["-m", "init"])).unwrap(), 0);

        // Verify `--no-optional-locks status --porcelain` never modifies `.git/index`.
        let idx_path = root.join(".git/index");
        let before_bytes = fs::read(&idx_path).unwrap();
        let before_mtime = fs::metadata(&idx_path).unwrap().modified().unwrap();
        let mut nolock_opts = opts_for(&root);
        nolock_opts.no_optional_locks = true;
        assert_eq!(
            run(&nolock_opts, "status", &v(&["--porcelain"])).unwrap(),
            0
        );
        assert_eq!(fs::read(&idx_path).unwrap(), before_bytes);
        assert_eq!(
            fs::metadata(&idx_path).unwrap().modified().unwrap(),
            before_mtime
        );

        // Rename + copy scenario (`t7525` semantics).
        fs::remove_file(root.join("original.txt")).unwrap();
        fs::write(root.join("renamed.txt"), "line1\nline2\nline3\nline4\n").unwrap();
        fs::write(root.join("copied.txt"), "line1\nline2\nline3\nline4\n").unwrap();
        assert_eq!(run(&opts, "add", &v(&["-A"])).unwrap(), 0);

        // Threshold parsing handles optional leading '='.
        assert_eq!(parse_rename_threshold("=100%").unwrap(), 100);
        assert_eq!(parse_rename_threshold("=01%").unwrap(), 1);
        assert_eq!(parse_rename_threshold("50").unwrap(), 50);

        // Run CLI flags including `-M=100%`, `-M=01%`, `--porcelain=v2`, `-s -b`, `-z`.
        assert_eq!(run(&opts, "status", &v(&["-M=100%"])).unwrap(), 0);
        assert_eq!(run(&opts, "status", &v(&["-M=01%"])).unwrap(), 0);
        assert_eq!(run(&opts, "status", &v(&["--no-renames"])).unwrap(), 0);
        assert_eq!(run(&opts, "status", &v(&["--porcelain=v2", "-b"])).unwrap(), 0);
        assert_eq!(run(&opts, "status", &v(&["-s", "-b", "-z"])).unwrap(), 0);

        // Verify `apply_staged_renames_and_copies` detects BOTH Renamed and Copied!
        let mut copy_opts = opts_for(&root);
        copy_opts
            .config_overrides
            .push(("status.renames".into(), Some("copies".into())));
        let repo = Repo::open(&copy_opts).unwrap();
        let mut index = read_or_empty_index(&repo).unwrap();
        let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config()).unwrap();
        let st_opts = StatusOptions {
            detect_renames: false,
            may_write_index: false,
            ..StatusOptions::default()
        };
        let mut report = status(
            repo.paths(),
            repo.odb(),
            repo.refs(),
            &mut index,
            &ignore,
            &st_opts,
        )
        .unwrap();
        apply_staged_renames_and_copies(&repo, &index, &mut report, 1).unwrap();
        assert!(
            report
                .entries
                .iter()
                .any(|e| e.index_state == StatusState::Renamed),
            "expected a Renamed entry in {:?}",
            report.entries
        );
        assert!(
            report
                .entries
                .iter()
                .any(|e| e.index_state == StatusState::Copied),
            "expected a Copied entry in {:?}",
            report.entries
        );

        // Verify CLI invocation with `-c status.renames=copies` + `-M=01%`.
        assert_eq!(run(&copy_opts, "status", &v(&["-M=01%"])).unwrap(), 0);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn worktree_prune_and_repair_lifecycle() {
        let root = make_test_repo("wt_prune_repair");
        let opts = opts_for(&root);

        fs::write(root.join("a.txt"), "hello\n").unwrap();
        assert_eq!(run(&opts, "add", &v(&["a.txt"])).unwrap(), 0);
        assert_eq!(run(&opts, "commit", &v(&["-m", "init"])).unwrap(), 0);

        // 1. Prune stray file, missing gitdir, empty gitdir, and broken target; keep locked.
        let wt_admin = root.join(".git/worktrees");
        fs::create_dir_all(&wt_admin).unwrap();
        fs::write(wt_admin.join("stray_file"), "").unwrap();
        fs::create_dir_all(wt_admin.join("no_gitdir")).unwrap();
        fs::create_dir_all(wt_admin.join("empty_gitdir")).unwrap();
        fs::write(wt_admin.join("empty_gitdir/gitdir"), "").unwrap();
        fs::create_dir_all(wt_admin.join("broken_target")).unwrap();
        fs::write(
            wt_admin.join("broken_target/gitdir"),
            format!("{}\n", root.join("nonexistent/.git").display()),
        )
        .unwrap();
        fs::create_dir_all(wt_admin.join("locked_wt")).unwrap();
        fs::write(wt_admin.join("locked_wt/locked"), "reason\n").unwrap();

        assert_eq!(run(&opts, "worktree", &v(&["prune", "--verbose"])).unwrap(), 0);
        assert!(!wt_admin.join("stray_file").exists());
        assert!(!wt_admin.join("no_gitdir").exists());
        assert!(!wt_admin.join("empty_gitdir").exists());
        assert!(!wt_admin.join("broken_target").exists());
        assert!(wt_admin.join("locked_wt").is_dir());

        // Remove locked_wt and verify empty worktrees/ dir gets cleaned up.
        fs::remove_dir_all(wt_admin.join("locked_wt")).unwrap();
        assert_eq!(run(&opts, "worktree", &v(&["prune"])).unwrap(), 0);
        assert!(!wt_admin.exists());

        // 2. Duplicate linked worktree entries prune the second duplicate.
        let w1 = root.parent().unwrap().join(format!(
            "rgit-cli-wt-dup-{}-1",
            std::process::id()
        ));
        let w2 = root.parent().unwrap().join(format!(
            "rgit-cli-wt-dup-{}-2",
            std::process::id()
        ));
        let w2_moved = root.parent().unwrap().join(format!(
            "rgit-cli-wt-dup-{}-2-moved",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&w1);
        let _ = fs::remove_dir_all(&w2);
        let _ = fs::remove_dir_all(&w2_moved);

        assert_eq!(
            run(&opts, "worktree", &v(&["add", "--detach", w1.to_str().unwrap()])).unwrap(),
            0
        );
        assert_eq!(
            run(&opts, "worktree", &v(&["add", "--detach", w2.to_str().unwrap()])).unwrap(),
            0
        );
        let w1_name = w1.file_name().unwrap().to_str().unwrap();
        let w2_name = w2.file_name().unwrap().to_str().unwrap();

        // Point w2's gitdir at w1's `.git` -> duplicate entry.
        let w1_gitdir = fs::read_to_string(wt_admin.join(w1_name).join("gitdir")).unwrap();
        fs::write(wt_admin.join(w2_name).join("gitdir"), &w1_gitdir).unwrap();
        assert_eq!(run(&opts, "worktree", &v(&["prune", "-v"])).unwrap(), 0);
        assert!(wt_admin.join(w1_name).is_dir());
        assert!(!wt_admin.join(w2_name).exists());

        // 3. Move w1 manually and run `worktree repair`.
        fs::rename(&w1, &w2_moved).unwrap();
        assert_eq!(
            run(&opts, "worktree", &v(&["repair", w2_moved.to_str().unwrap()])).unwrap(),
            0
        );
        let repaired = fs::read_to_string(wt_admin.join(w1_name).join("gitdir")).unwrap();
        assert!(repaired.contains(w2_moved.file_name().unwrap().to_str().unwrap()));

        let _ = fs::remove_dir_all(&w2_moved);
        let _ = fs::remove_dir_all(&w2);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn add_rm_pathspec_from_file_and_intent_to_add() {
        let root = make_test_repo("add_rm_psfile");
        let opts = opts_for(&root);

        fs::write(root.join("p1.txt"), "one\n").unwrap();
        fs::write(root.join("p2.txt"), "two\n").unwrap();
        fs::write(root.join("p3.txt"), "three\n").unwrap();

        // `add -N` records intent-to-add entry.
        assert_eq!(run(&opts, "add", &v(&["-N", "p3.txt"])).unwrap(), 0);
        let idx_ita = Index::read(&root.join(".git/index")).unwrap();
        assert!(idx_ita.get(b"p3.txt", 0).unwrap().flags().intent_to_add());

        // `add --pathspec-from-file` with NUL separator.
        let ps_file = root.join("list.nul");
        fs::write(&ps_file, b"p1.txt\0p2.txt\0").unwrap();
        assert_eq!(
            run(
                &opts,
                "add",
                &v(&[
                    &format!("--pathspec-from-file={}", ps_file.display()),
                    "--pathspec-file-nul"
                ])
            )
            .unwrap(),
            0
        );
        let idx = Index::read(&root.join(".git/index")).unwrap();
        assert!(idx.get(b"p1.txt", 0).is_some());
        assert!(idx.get(b"p2.txt", 0).is_some());

        // Combining `--pathspec-from-file` with positional args fails with exact message.
        let err_add = run(
            &opts,
            "add",
            &v(&[&format!("--pathspec-from-file={}", ps_file.display()), "p1.txt"]),
        )
        .unwrap_err();
        assert!(err_add
            .message
            .contains("'--pathspec-from-file' and pathspec arguments cannot be used together"));

        // Commit p1 and p2 (remove p3 intent-to-add first).
        assert_eq!(run(&opts, "rm", &v(&["--cached", "p3.txt"])).unwrap(), 0);
        assert_eq!(run(&opts, "commit", &v(&["-m", "add p1 p2"])).unwrap(), 0);

        // `rm --pathspec-from-file` with empty file rejects with exact message.
        let empty_list = root.join("empty.list");
        fs::write(&empty_list, "").unwrap();
        let err_empty = run(
            &opts,
            "rm",
            &v(&[&format!("--pathspec-from-file={}", empty_list.display())]),
        )
        .unwrap_err();
        assert!(err_empty
            .message
            .contains("No pathspec was given. Which files should I remove?"));

        // `rm --pathspec-from-file` removes only listed files.
        let rm_list = root.join("rm.list");
        fs::write(&rm_list, "p1.txt\n").unwrap();
        assert_eq!(
            run(
                &opts,
                "rm",
                &v(&[&format!("--pathspec-from-file={}", rm_list.display())])
            )
            .unwrap(),
            0
        );
        assert!(!root.join("p1.txt").exists());
        assert!(root.join("p2.txt").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn commit_signoff_author_date_merge_head_and_empty_user() {
        let root = make_test_repo("commit_meta");
        let opts = opts_for(&root);

        fs::write(root.join("f.txt"), "base\n").unwrap();
        assert_eq!(run(&opts, "add", &v(&["f.txt"])).unwrap(), 0);
        assert_eq!(
            run(
                &opts,
                "commit",
                &v(&[
                    "-m",
                    "initial",
                    "-s",
                    "--author=Custom Author <custom@example.com>",
                    "--date=@1700000000 +0000"
                ])
            )
            .unwrap(),
            0
        );

        let repo = Repo::open(&opts).unwrap();
        let c1_oid = repo.refs().resolve("HEAD").unwrap().unwrap();
        let c1 = Commit::parse(repo.odb().read(&c1_oid).unwrap().unwrap().data()).unwrap();
        assert_eq!(c1.author().name(), "Custom Author");
        assert_eq!(c1.author().email(), "custom@example.com");
        assert_eq!(c1.author().when().seconds(), 1_700_000_000);
        assert!(c1.message().contains("Signed-off-by: Test User <test@example.com>"));

        // Absolute pathspec commit (`t7010.10`).
        fs::write(root.join("f.txt"), "updated\n").unwrap();
        let abs_f = root.join("f.txt").to_string_lossy().into_owned();
        assert_eq!(
            run(&opts, "commit", &v(&["-m", "abs path commit", &abs_f])).unwrap(),
            0
        );
        let c2_oid = repo.refs().resolve("HEAD").unwrap().unwrap();
        assert_ne!(c1_oid, c2_oid);

        // MERGE_HEAD produces a 2-parent merge commit and cleans up MERGE_HEAD.
        fs::write(root.join(".git/MERGE_HEAD"), format!("{}\n", c1_oid.to_hex())).unwrap();
        fs::write(root.join(".git/MERGE_MSG"), "Merge branch 'side'\n").unwrap();
        assert_eq!(run(&opts, "commit", &v(&["--no-edit"])).unwrap(), 0);
        let c3_oid = repo.refs().resolve("HEAD").unwrap().unwrap();
        let c3 = Commit::parse(repo.odb().read(&c3_oid).unwrap().unwrap().data()).unwrap();
        assert_eq!(c3.parents().len(), 2);
        assert_eq!(c3.parents()[0], c2_oid);
        assert_eq!(c3.parents()[1], c1_oid);
        assert!(!root.join(".git/MERGE_HEAD").exists());

        // Empty configured `user.name=` is rejected (only when GIT_AUTHOR_NAME is not set).
        if std::env::var_os("GIT_AUTHOR_NAME").is_none()
            && std::env::var_os("GIT_COMMITTER_NAME").is_none()
        {
            let mut empty_name_opts = opts_for(&root);
            empty_name_opts
                .config_overrides
                .push(("user.name".into(), Some(String::new())));
            let err = run(
                &empty_name_opts,
                "commit",
                &v(&["--allow-empty", "-m", "should fail"]),
            )
            .unwrap_err();
            assert!(err.message.contains("empty ident name"));
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn checkout_orphan_detach_and_restore_conflicts() {
        let root = make_test_repo("co_orphan_restore");
        let opts = opts_for(&root);

        fs::write(root.join("a.txt"), "base\n").unwrap();
        fs::write(root.join("b.txt"), "keep\n").unwrap();
        assert_eq!(run(&opts, "add", &v(&["-A"])).unwrap(), 0);
        assert_eq!(run(&opts, "commit", &v(&["-m", "c1"])).unwrap(), 0);

        // Detach HEAD.
        assert_eq!(run(&opts, "checkout", &v(&["--detach", "HEAD"])).unwrap(), 0);
        let repo = Repo::open(&opts).unwrap();
        assert!(matches!(repo.refs().read_head().unwrap(), Head::Detached { .. }));

        // Switch back to main, then create orphan branch.
        assert_eq!(run(&opts, "switch", &v(&["main"])).unwrap(), 0);
        assert_eq!(
            run(&opts, "checkout", &v(&["--orphan", "fresh"])).unwrap(),
            0
        );
        assert!(matches!(
            repo.refs().read_head().unwrap(),
            Head::Unborn { ref refname } if refname == "refs/heads/fresh"
        ));
        assert_eq!(run(&opts, "commit", &v(&["-m", "orphan root"])).unwrap(), 0);
        assert_eq!(run(&opts, "switch", &v(&["main"])).unwrap(), 0);

        // Simulate unmerged conflict stages 1, 2, 3 in index and verify `restore --ours` & `--theirs`.
        let oid_base = repo.odb().write(ObjectKind::Blob, b"base\n").unwrap();
        let oid_ours = repo.odb().write(ObjectKind::Blob, b"ours\n").unwrap();
        let oid_theirs = repo.odb().write(ObjectKind::Blob, b"theirs\n").unwrap();
        let mut idx = Index::read(&root.join(".git/index")).unwrap();
        idx.remove(b"a.txt", None);
        for (stage, oid) in [(1u8, oid_base), (2u8, oid_ours), (3u8, oid_theirs)] {
            idx.insert(IndexEntry::new(
                StatData::default(),
                0o100644,
                oid,
                stage,
                b"a.txt".to_vec(),
                EntryFlags::new(),
            ));
        }
        write_index(&repo, &mut idx).unwrap();

        assert_eq!(run(&opts, "restore", &v(&["--ours", "a.txt"])).unwrap(), 0);
        assert_eq!(fs::read_to_string(root.join("a.txt")).unwrap(), "ours\n");
        assert_eq!(run(&opts, "restore", &v(&["--theirs", "a.txt"])).unwrap(), 0);
        assert_eq!(fs::read_to_string(root.join("a.txt")).unwrap(), "theirs\n");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn checkout_rejects_head_and_dash_branch_names() {
        let root = make_test_repo("co_reject_head_dash");
        let opts = opts_for(&root);

        fs::write(root.join("a.txt"), "v1\n").unwrap();
        assert_eq!(run(&opts, "add", &v(&["a.txt"])).unwrap(), 0);
        assert_eq!(run(&opts, "commit", &v(&["-m", "c1"])).unwrap(), 0);

        fs::write(root.join("a.txt"), "v2\n").unwrap();
        assert_eq!(run(&opts, "add", &v(&["a.txt"])).unwrap(), 0);
        assert_eq!(run(&opts, "commit", &v(&["-m", "c2"])).unwrap(), 0);

        for args in [
            &["-b", "HEAD"][..],
            &["-B", "HEAD", "HEAD^"][..],
            &["--orphan", "HEAD"][..],
            &["-b", "-dash"][..],
            &["-B", "-dash"][..],
        ] {
            let err = run(&opts, "checkout", &v(args)).unwrap_err();
            assert!(
                err.message.contains("is not a valid branch name"),
                "args {:?} gave unexpected error: {}",
                args,
                err.message
            );
        }

        assert!(!root.join(".git/refs/heads/HEAD").exists());
        assert!(!root.join(".git/refs/heads/-dash").exists());

        let _ = fs::remove_dir_all(&root);
    }
}
