//! Linked worktree management subcommands (`git worktree`):
//! `add`, `list`, `lock`, `unlock`, `move`, `prune`, `remove`, `repair`.

use crate::cli_util::{
    abbrev_oid, parse_git_date_now, peel_to_commit, quote_path, resolve_rev, CliError,
};
use crate::cmd::checkout::{
    resolve_dwim_remote_branch, setup_branch_tracking, DwimResolution, TrackMode,
};
use crate::cmd::worktree::{
    commit_subject, read_head_commit_oid, resolve_worktree_arg_path, ZERO_OID_HEX,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{WorktreeAddOptions, WorktreeOps, WorktreeRemoveOptions};
use rgit_object::ObjectId;
use rgit_refs_config::repo::{is_git_directory, parse_gitfile};
use rgit_refs_config::{Config, RefName, RefStore, RepoPaths};
use std::collections::BTreeSet;
use std::fs;
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Dispatches `git worktree <subcommand> ...`.
pub fn cmd_worktree(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    if args.is_empty() {
        return Err(CliError::usage(
            "usage: git worktree add [<options>] <path> [<commit-ish>]\n   \
             or: git worktree list [<options>]\n   \
             or: git worktree lock [<options>] <path>\n   \
             or: git worktree move <worktree> <new-path>\n   \
             or: git worktree prune [<options>]\n   \
             or: git worktree remove [<options>] <worktree>\n   \
             or: git worktree repair [<path>...]\n   \
             or: git worktree unlock <path>",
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
        other => Err(CliError::usage(format!("unknown subcommand: {}", other))),
    }
}

// ============================================================================
// Shared path & worktree metadata helpers
// ============================================================================

fn normalize_path_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(Component::ParentDir);
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

/// Canonicalizes `path` if it exists; otherwise canonicalizes the longest existing ancestor
/// and appends the remaining components lexically normalized.
fn canonicalize_best_effort(path: &Path) -> PathBuf {
    let norm = normalize_path_lexical(path);
    if let Ok(canon) = fs::canonicalize(&norm) {
        return canon;
    }
    let mut missing: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = norm.as_path();
    while let Some(parent) = cur.parent() {
        if let Some(name) = cur.file_name() {
            missing.push(name.to_os_string());
        }
        if let Ok(canon_parent) = fs::canonicalize(parent) {
            let mut rebuilt = canon_parent;
            for part in missing.into_iter().rev() {
                rebuilt.push(part);
            }
            return normalize_path_lexical(&rebuilt);
        }
        cur = parent;
    }
    norm
}

#[derive(Clone, Debug)]
enum WorktreeHeadState {
    Bare,
    Branch {
        oid: Option<ObjectId>,
        refname: String,
    },
    Detached {
        oid: Option<ObjectId>,
    },
    Broken,
}

#[derive(Clone, Debug)]
struct WorktreeEntry {
    path: PathBuf,
    head: WorktreeHeadState,
    /// `Some(reason)` when locked (`""` if no reason given); `None` when unlocked.
    locked: Option<String>,
    /// `Some(reason)` when prunable; `None` when not prunable.
    prunable: Option<String>,
}

fn is_main_repo_bare(common_dir: &Path) -> bool {
    let cfg_path = common_dir.join("config");
    if let Ok(cfg) = Config::from_file(&cfg_path) {
        if let Some(Ok(bare)) = cfg.get_bool("core.bare") {
            return bare;
        }
        if cfg.get("core.worktree").filter(|s| !s.is_empty()).is_some() {
            return false;
        }
    }
    common_dir.file_name().and_then(|n| n.to_str()) != Some(".git")
}

fn inspect_head_state(git_dir: &Path, common_dir: &Path) -> WorktreeHeadState {
    let head_path = git_dir.join("HEAD");
    let raw = match fs::read_to_string(&head_path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return WorktreeHeadState::Detached { oid: None };
        }
        Err(_) => return WorktreeHeadState::Broken,
    };
    let trimmed = raw.trim_end_matches(&['\r', '\n'][..]).trim();
    if let Some(rest) = trimmed.strip_prefix("ref:") {
        let target = rest.trim();
        if target.is_empty() || RefName::new(target).is_err() {
            return WorktreeHeadState::Broken;
        }
        let rp = RepoPaths::from_parts(
            git_dir.to_path_buf(),
            common_dir.to_path_buf(),
            None,
            true,
        );
        let oid = RefStore::open(&rp)
            .ok()
            .and_then(|rs| rs.resolve(target).ok().flatten());
        WorktreeHeadState::Branch {
            oid,
            refname: target.to_string(),
        }
    } else if let Ok(oid) = ObjectId::from_hex(trimmed) {
        WorktreeHeadState::Detached { oid: Some(oid) }
    } else {
        WorktreeHeadState::Broken
    }
}

fn inspect_main_worktree_entry(repo: &Repo) -> WorktreeEntry {
    let common_dir = canonicalize_best_effort(repo.paths().common_dir());
    let bare = is_main_repo_bare(&common_dir);

    if bare {
        return WorktreeEntry {
            path: common_dir,
            head: WorktreeHeadState::Bare,
            locked: None,
            prunable: None,
        };
    }

    let cfg_worktree = Config::from_file(&common_dir.join("config"))
        .ok()
        .and_then(|c| c.get("core.worktree"))
        .filter(|s| !s.is_empty())
        .map(|raw| {
            let p = Path::new(&raw);
            if p.is_absolute() {
                canonicalize_best_effort(p)
            } else {
                canonicalize_best_effort(&common_dir.join(p))
            }
        });

    let main_path = if let Some(wt) = cfg_worktree {
        wt
    } else if common_dir.file_name().and_then(|n| n.to_str()) == Some(".git") {
        common_dir
            .parent()
            .map(canonicalize_best_effort)
            .unwrap_or_else(|| common_dir.clone())
    } else if canonicalize_best_effort(repo.paths().git_dir()) == common_dir {
        repo.paths()
            .work_tree()
            .map(canonicalize_best_effort)
            .unwrap_or_else(|| common_dir.clone())
    } else {
        common_dir.clone()
    };

    let head = inspect_head_state(&common_dir, &common_dir);
    WorktreeEntry {
        path: main_path,
        head,
        locked: None,
        prunable: None,
    }
}

fn read_lock_reason(admin_dir: &Path) -> Option<String> {
    let lock_path = admin_dir.join("locked");
    let meta = fs::symlink_metadata(&lock_path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let raw = fs::read_to_string(&lock_path).unwrap_or_default();
    Some(raw.trim().to_string())
}

fn check_admin_prune_reason(
    admin_dir: &Path,
    main_dot_git: Option<&Path>,
    seen_gitdirs: &mut BTreeSet<PathBuf>,
    expire: Option<u64>,
) -> Option<&'static str> {
    let gitdir_file = admin_dir.join("gitdir");
    if fs::symlink_metadata(&gitdir_file).is_err() {
        return Some("gitdir file does not exist");
    }
    let raw = match fs::read_to_string(&gitdir_file) {
        Ok(s) => s,
        Err(_) => return Some("unable to read gitdir file"),
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Some("invalid gitdir file");
    }
    let target = PathBuf::from(trimmed);
    if fs::symlink_metadata(&target).is_err() {
        if let Some(cutoff_secs) = expire {
            if let Ok(gm) = fs::metadata(&gitdir_file) {
                if let Ok(mtime) = gm.modified() {
                    if let Ok(dur) = mtime.duration_since(UNIX_EPOCH) {
                        if dur.as_secs() > cutoff_secs {
                            return None;
                        }
                    }
                }
            }
        }
        return Some("gitdir file points to non-existent location");
    }
    let canon = fs::canonicalize(&target).unwrap_or(target);
    if main_dot_git == Some(canon.as_path()) || !seen_gitdirs.insert(canon) {
        return Some("duplicate entry");
    }
    None
}

fn read_admin_worktree_path(admin_dir: &Path) -> PathBuf {
    let Ok(raw) = fs::read_to_string(admin_dir.join("gitdir")) else {
        return canonicalize_best_effort(admin_dir);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return canonicalize_best_effort(admin_dir);
    }
    let dot_git = PathBuf::from(trimmed);
    let wt_path = if dot_git.file_name().and_then(|n| n.to_str()) == Some(".git") {
        dot_git
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or(dot_git)
    } else {
        dot_git
    };
    canonicalize_best_effort(&wt_path)
}

fn collect_worktree_entries(repo: &Repo, expire: Option<u64>) -> Result<Vec<WorktreeEntry>, CliError> {
    let common_dir = canonicalize_best_effort(repo.paths().common_dir());
    let main_entry = inspect_main_worktree_entry(repo);

    let wt_admin_root = common_dir.join("worktrees");
    let mut linked: Vec<WorktreeEntry> = Vec::new();
    if wt_admin_root.is_dir() {
        let mut admin_dirs: Vec<PathBuf> = Vec::new();
        for ent in fs::read_dir(&wt_admin_root)? {
            let ent = ent?;
            let p = ent.path();
            if p.is_dir() {
                admin_dirs.push(p);
            }
        }
        admin_dirs.sort();

        let mut seen_gitdirs: BTreeSet<PathBuf> = BTreeSet::new();
        for admin_dir in admin_dirs {
            let locked = read_lock_reason(&admin_dir);
            let prunable = if locked.is_some() {
                None
            } else {
                check_admin_prune_reason(
                    &admin_dir,
                    Some(common_dir.as_path()),
                    &mut seen_gitdirs,
                    expire,
                )
                .map(str::to_string)
            };
            let wt_path = read_admin_worktree_path(&admin_dir);
            let head = inspect_head_state(&admin_dir, &common_dir);
            linked.push(WorktreeEntry {
                path: wt_path,
                head,
                locked,
                prunable,
            });
        }
    }

    // Main worktree is always first; linked worktrees are sorted by worktree path.
    linked.sort_by(|a, b| a.path.cmp(&b.path));
    let mut entries = Vec::with_capacity(1 + linked.len());
    entries.push(main_entry);
    entries.extend(linked);
    Ok(entries)
}

// ============================================================================
// 1. `git worktree add`
// ============================================================================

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
                if let DwimResolution::Unique(dm) = resolve_dwim_remote_branch(&repo, spec) {
                    effective_branch = Some(spec.to_string());
                    create_branch = true;
                    commit_oid = Some(peel_to_commit(repo.odb(), &dm.oid)?);
                    track_source = Some(dm.tracking_ref);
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
                effective_branch.as_deref().and_then(|b| {
                    repo.refs()
                        .resolve(&format!("refs/heads/{}", b))
                        .ok()
                        .flatten()
                })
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

// ============================================================================
// 2. `git worktree list`
// ============================================================================

fn format_porcelain_reason(reason: &str, nul_terminated: bool) -> String {
    if nul_terminated {
        reason.to_string()
    } else {
        quote_path(reason.as_bytes(), false)
    }
}

fn cmd_worktree_list(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut porcelain = false;
    let mut nul_terminated = false;
    let mut verbose = false;
    let mut expire: Option<u64> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--porcelain" => porcelain = true,
            "-z" => nul_terminated = true,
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

    if nul_terminated && !porcelain {
        return Err(CliError::usage("-z requires --porcelain"));
    }
    if verbose && porcelain {
        return Err(CliError::usage(
            "--verbose and --porcelain are mutually exclusive",
        ));
    }

    let repo = Repo::open(opts)?;
    let entries = collect_worktree_entries(&repo, expire)?;
    let mut out = io::BufWriter::new(io::stdout().lock());

    if porcelain {
        let sep: &[u8] = if nul_terminated { b"\0" } else { b"\n" };
        for wt in &entries {
            write!(out, "worktree {}", wt.path.display())?;
            out.write_all(sep)?;
            match &wt.head {
                WorktreeHeadState::Bare => {
                    out.write_all(b"bare")?;
                    out.write_all(sep)?;
                }
                WorktreeHeadState::Branch { oid, refname } => {
                    let hex = oid
                        .map(|o| o.to_string())
                        .unwrap_or_else(|| ZERO_OID_HEX.to_string());
                    write!(out, "HEAD {}", hex)?;
                    out.write_all(sep)?;
                    write!(out, "branch {}", refname)?;
                    out.write_all(sep)?;
                }
                WorktreeHeadState::Detached { oid } => {
                    let hex = oid
                        .map(|o| o.to_string())
                        .unwrap_or_else(|| ZERO_OID_HEX.to_string());
                    write!(out, "HEAD {}", hex)?;
                    out.write_all(sep)?;
                    out.write_all(b"detached")?;
                    out.write_all(sep)?;
                }
                WorktreeHeadState::Broken => {
                    write!(out, "HEAD {}", ZERO_OID_HEX)?;
                    out.write_all(sep)?;
                }
            }
            if let Some(ref reason) = wt.locked {
                if reason.is_empty() {
                    out.write_all(b"locked")?;
                } else {
                    write!(
                        out,
                        "locked {}",
                        format_porcelain_reason(reason, nul_terminated)
                    )?;
                }
                out.write_all(sep)?;
            }
            if let Some(ref reason) = wt.prunable {
                if reason.is_empty() {
                    out.write_all(b"prunable")?;
                } else {
                    write!(
                        out,
                        "prunable {}",
                        format_porcelain_reason(reason, nul_terminated)
                    )?;
                }
                out.write_all(sep)?;
            }
            out.write_all(sep)?;
        }
    } else {
        let max_path = entries
            .iter()
            .map(|w| w.path.display().to_string().len())
            .max()
            .unwrap_or(0);
        for wt in &entries {
            let p_str = wt.path.display().to_string();
            let pad = max_path.saturating_sub(p_str.len()) + 2;
            write!(out, "{}{}", p_str, " ".repeat(pad))?;
            match &wt.head {
                WorktreeHeadState::Bare => {
                    write!(out, "(bare)")?;
                }
                WorktreeHeadState::Branch { oid, refname } => {
                    let short = oid
                        .map(|o| abbrev_oid(repo.odb(), repo.config(), &o, None))
                        .unwrap_or_else(|| "0000000".to_string());
                    let short_ref = refname.strip_prefix("refs/heads/").unwrap_or(refname);
                    write!(out, "{} [{}]", short, short_ref)?;
                }
                WorktreeHeadState::Detached { oid } => {
                    let short = oid
                        .map(|o| abbrev_oid(repo.odb(), repo.config(), &o, None))
                        .unwrap_or_else(|| "0000000".to_string());
                    write!(out, "{} (detached HEAD)", short)?;
                }
                WorktreeHeadState::Broken => {
                    write!(out, "0000000 (error)")?;
                }
            }

            let mut extra_lines: Vec<String> = Vec::new();
            if let Some(ref reason) = wt.locked {
                if verbose && !reason.is_empty() {
                    extra_lines.push(format!("\tlocked: {}", reason));
                } else {
                    write!(out, " locked")?;
                }
            }
            if let Some(ref reason) = wt.prunable {
                if verbose && !reason.is_empty() {
                    extra_lines.push(format!("\tprunable: {}", reason));
                } else {
                    write!(out, " prunable")?;
                }
            }
            writeln!(out)?;
            for line in extra_lines {
                writeln!(out, "{}", line)?;
            }
        }
    }
    out.flush()?;
    Ok(0)
}

// ============================================================================
// 3. `git worktree lock` & `unlock`
// ============================================================================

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
        return Err(CliError::usage(
            "usage: git worktree lock [--reason <string>] <worktree>",
        ));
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

// ============================================================================
// 4. `git worktree move`
// ============================================================================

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
        return Err(CliError::usage(
            "usage: git worktree move <worktree> <new-path>",
        ));
    }

    let repo = Repo::open(opts)?;
    let src_path = resolve_worktree_arg_path(&repo, &positionals[0]);
    let dst_raw = resolve_worktree_arg_path(&repo, &positionals[1]);

    let canon_src = fs::canonicalize(&src_path)
        .map_err(|_| CliError::fatal(format!("'{}' is not a working tree", positionals[0])))?;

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
    let _ = parse_gitfile(&new_dot_git);
    Ok(0)
}

// ============================================================================
// 5. `git worktree prune`
// ============================================================================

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

    let main_dot_git = canonicalize_best_effort(repo.paths().common_dir());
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

        if let Some(why) =
            check_admin_prune_reason(&path, Some(main_dot_git.as_path()), &mut seen_gitdirs, expire)
        {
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

// ============================================================================
// 6. `git worktree remove`
// ============================================================================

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
        return Err(CliError::usage(
            "usage: git worktree remove [-f] <worktree>",
        ));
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

// ============================================================================
// 7. `git worktree repair`
// ============================================================================

/// Infers the administrative `<common_dir>/worktrees/<id>/gitdir` backlink path from a
/// `.git` gitfile's target directory (matching Git's `infer_backlink` in `worktree.c`).
fn infer_backlink(target_gitdir: &Path, common_dir: &Path) -> Option<PathBuf> {
    // First look up `<common_dir>/worktrees/<id>` using the basename of `target_gitdir`,
    // which handles the case where BOTH the main repository and linked worktree were moved.
    if let Some(id) = target_gitdir.file_name() {
        let candidate = common_dir.join("worktrees").join(id);
        if candidate.is_dir() {
            return Some(canonicalize_best_effort(&candidate).join("gitdir"));
        }
    }
    // Otherwise accept `target_gitdir` itself if it points directly to a valid Git directory.
    if is_git_directory(target_gitdir) {
        return Some(canonicalize_best_effort(target_gitdir).join("gitdir"));
    }
    None
}

/// Phase 1 (incoming): repairs `<admin_dir>/gitdir` for a linked worktree located at `wt_path`.
fn repair_worktree_at_path(
    wt_path: &Path,
    display_arg: &str,
    common_dir: &Path,
    had_error: &mut bool,
) -> Result<(), CliError> {
    let Ok(canon_wt) = fs::canonicalize(wt_path) else {
        eprintln!("error: not a valid path: {}", display_arg);
        *had_error = true;
        return Ok(());
    };
    let meta = match fs::symlink_metadata(&canon_wt) {
        Ok(m) => m,
        Err(_) => {
            eprintln!("error: not a valid path: {}", display_arg);
            *had_error = true;
            return Ok(());
        }
    };
    if !meta.is_dir() {
        eprintln!("error: not a directory: {}", canon_wt.display());
        *had_error = true;
        return Ok(());
    }

    let dot_git = canon_wt.join(".git");
    match fs::symlink_metadata(&dot_git) {
        Ok(m) if !m.is_file() => {
            eprintln!(
                "error: unable to locate repository; .git is not a file: {}",
                dot_git.display()
            );
            *had_error = true;
            return Ok(());
        }
        Err(_) => {
            eprintln!(
                "error: unable to locate repository; .git file broken: {}",
                dot_git.display()
            );
            *had_error = true;
            return Ok(());
        }
        Ok(_) => {}
    }

    let target_gitdir = match parse_gitfile(&dot_git) {
        Ok(p) => p,
        Err(_) => {
            eprintln!(
                "error: unable to locate repository; .git file broken: {}",
                dot_git.display()
            );
            *had_error = true;
            return Ok(());
        }
    };

    let Some(backlink) = infer_backlink(&target_gitdir, common_dir) else {
        eprintln!(
            "error: unable to locate repository; .git file does not reference a repository: {}",
            dot_git.display()
        );
        *had_error = true;
        return Ok(());
    };

    let expected_content = format!("{}\n", dot_git.display());
    match fs::read_to_string(&backlink) {
        Err(_) => {
            eprintln!("repair: gitdir unreadable: {}", backlink.display());
            fs::write(&backlink, &expected_content)?;
        }
        Ok(existing) => {
            let trimmed = existing.trim();
            if Path::new(trimmed) != dot_git.as_path() {
                eprintln!("repair: gitdir incorrect: {}", backlink.display());
                fs::write(&backlink, &expected_content)?;
            }
        }
    }

    Ok(())
}

/// Phase 2 (outgoing): scans `<common_dir>/worktrees/*` and repairs each linked worktree's
/// `.git` gitfile to point back to its administrative directory.
fn repair_outgoing_worktrees(common_dir: &Path, had_error: &mut bool) -> Result<(), CliError> {
    let wt_admin_root = common_dir.join("worktrees");
    if !wt_admin_root.is_dir() {
        return Ok(());
    }

    let mut admin_dirs: Vec<PathBuf> = Vec::new();
    for ent in fs::read_dir(&wt_admin_root)? {
        let ent = ent?;
        let p = ent.path();
        if p.is_dir() {
            admin_dirs.push(p);
        }
    }
    admin_dirs.sort();

    for admin_dir in admin_dirs {
        let gitdir_file = admin_dir.join("gitdir");
        let Ok(raw_target) = fs::read_to_string(&gitdir_file) else {
            continue;
        };
        let trimmed = raw_target.trim();
        if trimmed.is_empty() {
            continue;
        }
        let recorded = PathBuf::from(trimmed);
        let wt_dir = if recorded.file_name().and_then(|n| n.to_str()) == Some(".git") {
            match recorded.parent() {
                Some(p) => p.to_path_buf(),
                None => continue,
            }
        } else {
            recorded
        };

        let meta = match fs::symlink_metadata(&wt_dir) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(_) => {
                eprintln!("error: not a directory: {}", wt_dir.display());
                *had_error = true;
                continue;
            }
        };
        if !meta.is_dir() {
            eprintln!("error: not a directory: {}", wt_dir.display());
            *had_error = true;
            continue;
        }

        let canon_wt = canonicalize_best_effort(&wt_dir);
        let dot_git = canon_wt.join(".git");
        let canon_admin = canonicalize_best_effort(&admin_dir);
        let expected_gitfile = format!("gitdir: {}\n", canon_admin.display());

        match fs::symlink_metadata(&dot_git) {
            Ok(m) if !m.is_file() => {
                eprintln!("error: .git is not a file: {}", canon_wt.display());
                *had_error = true;
            }
            Err(_) => {
                eprintln!("repair: .git file broken: {}", canon_wt.display());
                fs::write(&dot_git, &expected_gitfile)?;
            }
            Ok(_) => match parse_gitfile(&dot_git) {
                Err(_) => {
                    eprintln!("repair: .git file broken: {}", canon_wt.display());
                    fs::write(&dot_git, &expected_gitfile)?;
                }
                Ok(cur_target) => {
                    if !is_git_directory(&cur_target) {
                        eprintln!("repair: .git file broken: {}", canon_wt.display());
                        fs::write(&dot_git, &expected_gitfile)?;
                    } else {
                        let canon_cur = canonicalize_best_effort(&cur_target);
                        if canon_cur != canon_admin {
                            eprintln!("repair: .git file incorrect: {}", canon_wt.display());
                            fs::write(&dot_git, &expected_gitfile)?;
                        }
                    }
                }
            },
        }
    }

    Ok(())
}

fn cmd_worktree_repair(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut positionals: Vec<String> = Vec::new();
    let mut after_dd = false;
    for arg in args {
        if after_dd {
            positionals.push(arg.clone());
            continue;
        }
        if arg == "--" {
            after_dd = true;
            continue;
        }
        if arg.starts_with('-') {
            return Err(CliError::usage(format!("unknown option '{}'", arg)));
        }
        positionals.push(arg.clone());
    }

    let repo = Repo::open(opts)?;
    let common_dir = canonicalize_best_effort(repo.paths().common_dir());
    let mut had_error = false;

    // Phase 1: incoming repair (`<admin_dir>/gitdir`).
    if !positionals.is_empty() {
        for raw in &positionals {
            let abs = resolve_worktree_arg_path(&repo, raw);
            repair_worktree_at_path(&abs, raw, &common_dir, &mut had_error)?;
        }
    } else if canonicalize_best_effort(repo.paths().git_dir()) != common_dir {
        if let Some(wt) = repo.paths().work_tree() {
            let disp = wt.to_string_lossy().into_owned();
            repair_worktree_at_path(wt, &disp, &common_dir, &mut had_error)?;
        }
    }

    // Phase 2: outgoing repair (`<worktree>/.git`).
    repair_outgoing_worktrees(&common_dir, &mut had_error)?;

    Ok(if had_error { 1 } else { 0 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static WT_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn make_repo(tag: &str) -> PathBuf {
        let n = WT_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rgit-cli-linked-wt-{}-{}-{}",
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
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n[user]\n\tname = Test\n\temail = test@example.com\n",
        )
        .unwrap();
        root
    }

    #[test]
    fn porcelain_reason_quoting_matches_git() {
        assert_eq!(format_porcelain_reason("with reason", false), "with reason");
        assert_eq!(
            format_porcelain_reason("locked\nreason", false),
            "\"locked\\nreason\""
        );
        assert_eq!(
            format_porcelain_reason("locked\r\nreason", false),
            "\"locked\\r\\nreason\""
        );
        assert_eq!(
            format_porcelain_reason("locked\nreason", true),
            "locked\nreason"
        );
    }

    #[test]
    fn list_rejects_invalid_option_combinations() {
        let opts = GlobalOpts::default();
        assert!(cmd_worktree_list(&opts, &["-z".to_string()]).is_err());
        assert!(cmd_worktree_list(
            &opts,
            &["--verbose".to_string(), "--porcelain".to_string()]
        )
        .is_err());
    }

    #[test]
    fn inspect_head_distinguishes_unborn_detached_and_broken() {
        let root = make_repo("head-states");
        let gd = root.join(".git");

        assert!(matches!(
            inspect_head_state(&gd, &gd),
            WorktreeHeadState::Branch { oid: None, refname } if refname == "refs/heads/main"
        ));

        fs::write(gd.join("HEAD"), "ref: .broken\n").unwrap();
        assert!(matches!(
            inspect_head_state(&gd, &gd),
            WorktreeHeadState::Broken
        ));

        fs::write(gd.join("HEAD"), "not-a-ref\n").unwrap();
        assert!(matches!(
            inspect_head_state(&gd, &gd),
            WorktreeHeadState::Broken
        ));

        fs::remove_file(gd.join("HEAD")).unwrap();
        assert!(matches!(
            inspect_head_state(&gd, &gd),
            WorktreeHeadState::Detached { oid: None }
        ));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn repair_bidirectional_moved_main_and_linked_and_errors() {
        let base = std::env::temp_dir().join(format!(
            "rgit-cli-repair-bidir-{}-{}",
            std::process::id(),
            WT_TEST_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&base);
        let main_dir = base.join("main");
        let side_dir = base.join("side");
        fs::create_dir_all(&main_dir).unwrap();

        let main_opts = GlobalOpts {
            git_dir: Some(main_dir.join(".git")),
            work_tree: Some(main_dir.clone()),
            ..GlobalOpts::default()
        };
        assert_eq!(
            crate::cmd::setup::run(
                &GlobalOpts::default(),
                "init",
                &[main_dir.to_string_lossy().into_owned()]
            )
            .unwrap(),
            0
        );
        fs::write(
            main_dir.join(".git/config"),
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n[user]\n\tname = Test\n\temail = test@example.com\n",
        )
        .unwrap();
        fs::write(main_dir.join("a.txt"), "hello\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&main_opts, "add", &["a.txt".to_string()]).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(
                &main_opts,
                "commit",
                &["-m".to_string(), "init".to_string()]
            )
            .unwrap(),
            0
        );
        assert_eq!(
            cmd_worktree(
                &main_opts,
                &[
                    "add".to_string(),
                    "--detach".to_string(),
                    side_dir.to_string_lossy().into_owned(),
                ]
            )
            .unwrap(),
            0
        );

        // Move both main and linked worktree, then repair from moved main.
        let main_moved = base.join("mainmoved");
        let side_moved = base.join("sidemoved");
        fs::rename(&main_dir, &main_moved).unwrap();
        fs::rename(&side_dir, &side_moved).unwrap();

        let moved_opts = GlobalOpts {
            git_dir: Some(main_moved.join(".git")),
            work_tree: Some(main_moved.clone()),
            ..GlobalOpts::default()
        };
        assert_eq!(
            cmd_worktree(
                &moved_opts,
                &[
                    "repair".to_string(),
                    side_moved.to_string_lossy().into_owned(),
                ]
            )
            .unwrap(),
            0
        );

        let canon_side_git = fs::canonicalize(&side_moved).unwrap().join(".git");
        let canon_admin = fs::canonicalize(&main_moved)
            .unwrap()
            .join(".git/worktrees/side");
        assert_eq!(
            fs::read_to_string(canon_admin.join("gitdir")).unwrap().trim(),
            canon_side_git.to_string_lossy()
        );
        assert_eq!(
            fs::read_to_string(&canon_side_git).unwrap().trim(),
            format!("gitdir: {}", canon_admin.display())
        );

        // Invalid path returns exit code 1.
        assert_eq!(
            cmd_worktree(
                &moved_opts,
                &["repair".to_string(), "/definitely-not-a-valid-wt-path".to_string()]
            )
            .unwrap(),
            1
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn config_worktree_extension_and_per_worktree_core_bare() {
        let base = std::env::temp_dir().join(format!(
            "rgit-cli-wt-cfg-{}-{}",
            std::process::id(),
            WT_TEST_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&base);
        let main_dir = base.join("main");
        let wt1_dir = base.join("wt1");
        fs::create_dir_all(&main_dir).unwrap();

        let main_opts = GlobalOpts {
            git_dir: Some(main_dir.join(".git")),
            work_tree: Some(main_dir.clone()),
            ..GlobalOpts::default()
        };
        assert_eq!(
            crate::cmd::setup::run(
                &GlobalOpts::default(),
                "init",
                &[main_dir.to_string_lossy().into_owned()]
            )
            .unwrap(),
            0
        );
        fs::write(
            main_dir.join(".git/config"),
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n[user]\n\tname = Test\n\temail = test@example.com\n",
        )
        .unwrap();
        fs::write(main_dir.join("a.txt"), "hello\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&main_opts, "add", &["a.txt".to_string()]).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(
                &main_opts,
                "commit",
                &["-m".to_string(), "init".to_string()]
            )
            .unwrap(),
            0
        );

        // Single worktree allows `--worktree` without extension.
        assert_eq!(
            crate::cmd::setup::run(
                &main_opts,
                "config",
                &[
                    "--worktree".to_string(),
                    "foo.bar".to_string(),
                    "true".to_string()
                ]
            )
            .unwrap(),
            0
        );

        // Add linked worktree: `--worktree` without extension must now fail.
        assert_eq!(
            cmd_worktree(
                &main_opts,
                &["add".to_string(), wt1_dir.to_string_lossy().into_owned()]
            )
            .unwrap(),
            0
        );
        assert!(crate::cmd::setup::run(
            &main_opts,
            "config",
            &[
                "--worktree".to_string(),
                "foo.bar".to_string(),
                "false".to_string()
            ]
        )
        .is_err());

        // Enable extensions.worktreeConfig and set per-worktree core.bare = true on wt1.
        assert_eq!(
            crate::cmd::setup::run(
                &main_opts,
                "config",
                &[
                    "core.repositoryformatversion".to_string(),
                    "1".to_string()
                ]
            )
            .unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::setup::run(
                &main_opts,
                "config",
                &[
                    "extensions.worktreeConfig".to_string(),
                    "true".to_string()
                ]
            )
            .unwrap(),
            0
        );
        let wt1_admin = main_dir.join(".git/worktrees/wt1");
        let wt1_opts = GlobalOpts {
            git_dir: Some(wt1_admin),
            ..GlobalOpts::default()
        };
        assert_eq!(
            crate::cmd::setup::run(
                &wt1_opts,
                "config",
                &[
                    "--worktree".to_string(),
                    "core.bare".to_string(),
                    "true".to_string()
                ]
            )
            .unwrap(),
            0
        );

        let main_repo = Repo::open_at(&GlobalOpts::default(), &main_dir).unwrap();
        let wt1_repo = Repo::open_at(&GlobalOpts::default(), &wt1_dir).unwrap();
        assert!(!main_repo.paths().is_bare());
        assert!(wt1_repo.paths().is_bare());

        let _ = fs::remove_dir_all(&base);
    }
}
