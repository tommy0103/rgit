//! Dedicated reflog management (`git reflog show|exists|list|delete|expire`) and
//! reflog-walk engine (`git log -g`, `git rev-list -g`, `git reflog [show]`).
//!
//! Design invariants:
//! - `git reflog [show]` routes directly through `cmd::rev::cmd_log` with
//!   `["-g", "--abbrev-commit", "--pretty=oneline"]` prepended so all log options
//!   (`--format=...`, `--date=...`, `-p`, `-- <pathspec>...`, `-n`, etc.) work uniformly.
//! - `git reflog expire` validates positional ref arguments with strict `dwim_log` rules
//!   (rejecting `ref@{n}` and unknown references with `error: <arg> points nowhere!` and
//!   zero ref mutation), implements complete-graph `--stale-fix` reachability checking via
//!   iterative memoized DFS, and expires per-worktree reflogs across all linked worktrees
//!   under `--all` unless `--single-worktree` is specified.
//! - The reflog walker preserves every reflog entry without OID deduplication, merges
//!   multiple reflog streams by descending entry timestamp with command-line order
//!   tie-breaking, filters `--since`/`--until` against reflog entry timestamps, enforces
//!   TREESAME pathspec limiting (including evil merges), and tracks per-stream
//!   `@{<date>}` vs `@{<n>}` vs `--date=` vs `log.date` selector formatting rules.

use crate::cli_util::{
    abbrev_oid, adjust_shared_perm, build_pathspec, current_unix_seconds,
    normalize_repo_pathspec_args, parse_git_date_now, parse_reflog_approxidate_now,
    peel_to_commit, peel_to_tree, read_reflog_for_spec, resolve_worktree_ref_store, CliError,
};
use crate::cmd::diff::render_commit_diff;
use crate::cmd::pretty::{
    escape_percent, format_raw_commit_cli_bytes, resolve_pretty_alias_checked,
    write_pretty_commit_record, CliFormatContext, DecorateMode,
};
use crate::cmd::rev::{
    cmd_log, commit_passes_filters_ignoring_age, emit_rev_list_commit, WalkOpts,
};
use crate::cmd::rev_parse::{abbreviate_refname, try_expand_at_shorthand};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tag, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Pathspec, RefName, RefStore, RefValue, ReflogEntry, RepoPaths};
use rgit_revwalk_diff::{
    diff_trees, format_timestamp, is_ancestor, DiffOptions, PrettyOptions,
};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

const USAGE_REFLOG: &str = "\
usage: git reflog [show] [<log-options>] [<ref>]
   or: git reflog expire [--expire=<time>] [--expire-unreachable=<time>]
                         [--rewrite] [--updateref] [--stale-fix]
                         [--dry-run | -n] [--verbose] [--all [--single-worktree] | <refs>...]
   or: git reflog delete [--rewrite] [--updateref]
                         [--dry-run | -n] [--verbose] <ref>@{<specifier>}...
   or: git reflog exists <ref>";

const USAGE_REFLOG_SHOW: &str = "usage: git reflog [show] [<log-options>] [<ref>]";

const USAGE_REFLOG_EXPIRE: &str = "\
usage: git reflog expire [--expire=<time>] [--expire-unreachable=<time>]
                         [--rewrite] [--updateref] [--stale-fix]
                         [--dry-run | -n] [--verbose] [--all [--single-worktree] | <refs>...]";

const USAGE_REFLOG_DELETE: &str = "\
usage: git reflog delete [--rewrite] [--updateref]
                         [--dry-run | -n] [--verbose] <ref>@{<specifier>}...";

const USAGE_REFLOG_EXISTS: &str = "usage: git reflog exists <ref>";

const USAGE_REFLOG_LIST: &str = "usage: git reflog list";

// ============================================================================
// `git reflog` Subcommand Dispatcher
// ============================================================================

/// Entry point for `git reflog [show | expire | delete | exists | list]`.
pub fn cmd_reflog(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let first = args.first().map(String::as_str);
    match first {
        Some("show") => cmd_reflog_show(opts, &args[1..]),
        Some("exists") => cmd_reflog_exists(opts, &args[1..]),
        Some("delete") => cmd_reflog_delete(opts, &args[1..]),
        Some("expire") => cmd_reflog_expire(opts, &args[1..]),
        Some("list") => cmd_reflog_list(opts, &args[1..]),
        Some("-h") | Some("--help") => {
            println!("{}", USAGE_REFLOG);
            Err(CliError::silent(129))
        }
        _ => cmd_reflog_show(opts, args),
    }
}

fn cmd_reflog_show(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    // Check for `-h` / `--help` before `--` (matching upstream `git reflog show -h`).
    for arg in args {
        if arg == "--" {
            break;
        }
        if arg == "-h" || arg == "--help" {
            println!("{}", USAGE_REFLOG_SHOW);
            return Err(CliError::silent(129));
        }
    }

    let mut forwarded = Vec::with_capacity(args.len() + 3);
    forwarded.push("-g".to_string());
    forwarded.push("--abbrev-commit".to_string());
    forwarded.push("--pretty=oneline".to_string());
    forwarded.extend(args.iter().cloned());
    cmd_log(opts, &forwarded, false)
}

fn cmd_reflog_exists(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut positional: Vec<String> = Vec::new();
    let mut end_opts = false;
    for arg in args {
        if end_opts {
            positional.push(arg.clone());
            continue;
        }
        match arg.as_str() {
            "--" | "--end-of-options" => {
                end_opts = true;
            }
            "-h" | "--help" => {
                println!("{}", USAGE_REFLOG_EXISTS);
                return Err(CliError::silent(129));
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            _ => positional.push(arg.clone()),
        }
    }
    if positional.len() != 1 {
        return Err(CliError::usage(USAGE_REFLOG_EXISTS));
    }
    let repo = Repo::open(opts)?;
    let exists = if let Some((store, inner)) = resolve_worktree_ref_store(&repo, &positional[0]) {
        store.reflog_exists(&inner)
    } else {
        repo.refs().reflog_exists(&positional[0])
    };
    Ok(if exists { 0 } else { 1 })
}

fn cmd_reflog_list(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    if let Some(first) = args.first() {
        if first == "-h" || first == "--help" {
            println!("{}", USAGE_REFLOG_LIST);
            return Err(CliError::silent(129));
        }
    }
    if !args.is_empty() {
        return Err(CliError::usage(USAGE_REFLOG_LIST));
    }
    let repo = Repo::open(opts)?;
    let refs = collect_all_reflog_names(&repo)?;
    let mut stdout = io::stdout();
    for r in refs {
        writeln!(stdout, "{}", r)?;
    }
    Ok(0)
}

fn collect_all_reflog_names(repo: &Repo) -> Result<Vec<String>, CliError> {
    let mut names = BTreeSet::new();
    let common_logs = repo.paths().common_dir().join("logs");
    if common_logs.is_dir() {
        walk_reflog_dir(&common_logs, "", &mut names)?;
    }
    let wt_logs = repo.paths().git_dir().join("logs");
    if wt_logs != common_logs && wt_logs.is_dir() {
        walk_reflog_dir(&wt_logs, "", &mut names)?;
    }
    Ok(names.into_iter().collect())
}

fn walk_reflog_dir(dir: &Path, prefix: &str, out: &mut BTreeSet<String>) -> Result<(), CliError> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".lock") {
            continue;
        }
        let rel = if prefix.is_empty() {
            name
        } else {
            format!("{}/{}", prefix, name)
        };
        let path = entry.path();
        if path.is_dir() {
            walk_reflog_dir(&path, &rel, out)?;
        } else if path.is_file() {
            out.insert(rel);
        }
    }
    Ok(())
}

/// Resolves a short or full refname for `reflog delete`.
fn resolve_reflog_refname(repo: &Repo, spec: &str) -> String {
    if repo.refs().reflog_exists(spec) || spec == "HEAD" || spec.starts_with("refs/") {
        return spec.to_string();
    }
    for prefix in [
        "refs/",
        "refs/tags/",
        "refs/heads/",
        "refs/remotes/",
    ] {
        let candidate = format!("{}{}", prefix, spec);
        if repo.refs().reflog_exists(&candidate)
            || repo.refs().read(&candidate).ok().flatten().is_some()
        {
            return candidate;
        }
    }
    spec.to_string()
}

/// Strictly resolves a ref argument for `reflog expire` (`dwim_log` semantics):
/// - Rejects any `@{...}` reflog selector syntax.
/// - Returns `None` if neither the ref nor its reflog exists.
fn dwim_log_refname(repo: &Repo, arg: &str) -> Option<String> {
    if arg.is_empty() || arg.contains("@{") {
        return None;
    }
    if arg == "@" {
        return if repo.refs().reflog_exists("HEAD")
            || repo.refs().read("HEAD").ok().flatten().is_some()
        {
            Some("HEAD".to_string())
        } else {
            None
        };
    }
    let candidates = [
        arg.to_string(),
        format!("refs/{}", arg),
        format!("refs/tags/{}", arg),
        format!("refs/heads/{}", arg),
        format!("refs/remotes/{}", arg),
        format!("refs/remotes/{}/HEAD", arg),
    ];
    for cand in candidates {
        if repo.refs().reflog_exists(&cand)
            || repo.refs().read(&cand).ok().flatten().is_some()
        {
            return Some(cand);
        }
    }
    None
}

// ============================================================================
// `git reflog delete`
// ============================================================================

fn cmd_reflog_delete(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut rewrite = false;
    let mut updateref = false;
    let mut dry_run = false;
    let mut verbose = false;
    let mut specs: Vec<String> = Vec::new();
    let mut end_opts = false;

    for arg in args {
        if end_opts {
            specs.push(arg.clone());
            continue;
        }
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{}", USAGE_REFLOG_DELETE);
                return Err(CliError::silent(129));
            }
            "--rewrite" => rewrite = true,
            "--updateref" => updateref = true,
            "-n" | "--dry-run" => dry_run = true,
            "--verbose" => verbose = true,
            "--" => end_opts = true,
            other if other.starts_with('-') => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            other => specs.push(other.to_string()),
        }
    }

    if specs.is_empty() {
        return Err(CliError::fatal("no reflog specified to delete"));
    }

    let repo = Repo::open(opts)?;
    for spec in &specs {
        let (ref_part, selector) = parse_reflog_spec(spec)?;
        let full_ref = if let Some((expanded, tail)) = try_expand_at_shorthand(&repo, &ref_part)? {
            if tail.is_empty() {
                expanded
            } else {
                resolve_reflog_refname(&repo, &ref_part)
            }
        } else {
            resolve_reflog_refname(&repo, &ref_part)
        };
        if !repo.refs().reflog_exists(&full_ref) {
            return Err(CliError::fatal(format!("no reflog for '{}'", ref_part)));
        }
        let mut entries = repo.refs().reflog(&full_ref)?;
        if entries.is_empty() {
            continue;
        }

        let drop_idx = match selector.parse::<usize>() {
            Ok(rev_n) => {
                if rev_n >= entries.len() {
                    // Upstream `git reflog delete` silently succeeds (exit 0) when the
                    // numeric index exceeds the number of reflog entries (`t1503.5`).
                    continue;
                }
                entries.len() - 1 - rev_n
            }
            Err(_) => {
                let ts = parse_reflog_approxidate_now(&selector)?.seconds();
                match entries
                    .iter()
                    .rposition(|e| e.who().when().seconds() <= ts)
                {
                    Some(idx) => idx,
                    None => continue,
                }
            }
        };

        let removed_top = drop_idx + 1 == entries.len();
        if verbose {
            println!("prune {}", entries[drop_idx].message());
        }
        entries.remove(drop_idx);

        if rewrite {
            rewrite_reflog_continuity(&mut entries);
        }

        if !dry_run {
            let log_path = reflog_path_for_repo(&repo, &full_ref);
            let logs_root = logs_root_for_repo(&repo, &full_ref);
            write_reflog_file_atomic(repo.config(), &logs_root, &log_path, &entries)?;
            if updateref && removed_top {
                // Only update direct (non-symbolic) refs — never clobber a symref like attached HEAD.
                if matches!(repo.refs().read(&full_ref)?, Some(RefValue::Direct(_))) {
                    if let Some(last) = entries.last() {
                        let rn = RefName::from_raw(&full_ref);
                        repo.refs().update_no_deref(&rn, last.new_id(), None, None)?;
                    }
                }
            }
        }
    }
    Ok(0)
}

fn parse_reflog_spec(spec: &str) -> Result<(String, String), CliError> {
    let Some(at) = spec.rfind("@{") else {
        return Err(CliError::fatal(format!("not a reflog: {}", spec)));
    };
    let Some(inner) = spec[at + 2..].strip_suffix('}') else {
        return Err(CliError::fatal(format!("not a reflog: {}", spec)));
    };
    let ref_part = if at == 0 || &spec[..at] == "@" {
        "HEAD".to_string()
    } else {
        spec[..at].to_string()
    };
    Ok((ref_part, inner.to_string()))
}

// ============================================================================
// `git reflog expire`
// ============================================================================

/// A concrete reflog target (shared ref, current worktree ref, or linked worktree ref).
#[derive(Clone, Debug)]
struct ExpireTarget {
    /// Refname inside its owning `RefStore` (e.g. `HEAD`, `refs/heads/main`).
    refname: String,
    /// Full path to the reflog file on disk.
    log_path: PathBuf,
    /// Owning `logs/` directory root (for shared-permission adjustments).
    logs_root: PathBuf,
    /// Owning worktree's `git_dir` (for resolving tip / HEAD and `--updateref`).
    wt_git_dir: PathBuf,
}

fn collect_expire_targets(
    repo: &Repo,
    single_worktree: bool,
) -> Result<Vec<ExpireTarget>, CliError> {
    let common_dir = repo.paths().common_dir().to_path_buf();
    let cur_git_dir = repo.paths().git_dir().to_path_buf();
    let mut seen_paths: BTreeSet<PathBuf> = BTreeSet::new();
    let mut targets: Vec<ExpireTarget> = Vec::new();

    fn add_logs_dir(
        wt_git_dir: &Path,
        logs_root: &Path,
        skip_per_worktree: bool,
        seen_paths: &mut BTreeSet<PathBuf>,
        targets: &mut Vec<ExpireTarget>,
    ) -> Result<(), CliError> {
        if !logs_root.is_dir() {
            return Ok(());
        }
        let mut names = BTreeSet::new();
        walk_reflog_dir(logs_root, "", &mut names)?;
        for name in names {
            if skip_per_worktree && RefName::is_per_worktree(&name) {
                continue;
            }
            let log_path = logs_root.join(&name);
            if seen_paths.insert(log_path.clone()) {
                targets.push(ExpireTarget {
                    refname: name,
                    log_path,
                    logs_root: logs_root.to_path_buf(),
                    wt_git_dir: wt_git_dir.to_path_buf(),
                });
            }
        }
        Ok(())
    }

    // 1. Current worktree's own logs (e.g. linked worktree HEAD or main worktree logs).
    add_logs_dir(
        &cur_git_dir,
        &cur_git_dir.join("logs"),
        false,
        &mut seen_paths,
        &mut targets,
    )?;

    // 2. Common directory logs (all shared refs + main worktree HEAD).
    if common_dir != cur_git_dir {
        add_logs_dir(
            &common_dir,
            &common_dir.join("logs"),
            single_worktree,
            &mut seen_paths,
            &mut targets,
        )?;
    }

    // 3. Linked worktrees under `<common_dir>/worktrees/<wt>/logs` unless `--single-worktree`.
    if !single_worktree {
        let worktrees_dir = common_dir.join("worktrees");
        if worktrees_dir.is_dir() {
            let mut wt_entries: Vec<PathBuf> = Vec::new();
            for entry in fs::read_dir(&worktrees_dir)? {
                let entry = entry?;
                let p = entry.path();
                if p.is_dir() {
                    wt_entries.push(p);
                }
            }
            wt_entries.sort();
            for wt_dir in wt_entries {
                add_logs_dir(
                    &wt_dir,
                    &wt_dir.join("logs"),
                    false,
                    &mut seen_paths,
                    &mut targets,
                )?;
            }
        }
    }

    Ok(targets)
}

fn cmd_reflog_expire(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut expire_str: Option<String> = None;
    let mut expire_unreach_str: Option<String> = None;
    let mut all = false;
    let mut single_worktree = false;
    let mut rewrite = false;
    let mut updateref = false;
    let mut stale_fix = false;
    let mut dry_run = false;
    let mut verbose = false;
    let mut raw_targets: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => {
                println!("{}", USAGE_REFLOG_EXPIRE);
                return Err(CliError::silent(129));
            }
            "--all" => {
                all = true;
                i += 1;
            }
            "--single-worktree" => {
                single_worktree = true;
                i += 1;
            }
            "--rewrite" => {
                rewrite = true;
                i += 1;
            }
            "--updateref" => {
                updateref = true;
                i += 1;
            }
            "--stale-fix" => {
                stale_fix = true;
                i += 1;
            }
            "-n" | "--dry-run" => {
                dry_run = true;
                i += 1;
            }
            "--verbose" => {
                verbose = true;
                i += 1;
            }
            "--expire" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--expire' requires a value"))?;
                expire_str = Some(v.clone());
                i += 2;
            }
            "--expire-unreachable" => {
                let v = args.get(i + 1).ok_or_else(|| {
                    CliError::usage("option '--expire-unreachable' requires a value")
                })?;
                expire_unreach_str = Some(v.clone());
                i += 2;
            }
            "--" => {
                raw_targets.extend(args[i + 1..].iter().cloned());
                break;
            }
            other if other.starts_with("--expire=") => {
                expire_str = Some(other["--expire=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--expire-unreachable=") => {
                expire_unreach_str = Some(other["--expire-unreachable=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with('-') => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            other => {
                raw_targets.push(other.to_string());
                i += 1;
            }
        }
    }

    let repo = Repo::open(opts)?;
    let now = current_unix_seconds();

    let default_exp = repo
        .config()
        .get("gc.reflogexpire")
        .unwrap_or_else(|| "90.days.ago".to_string());
    let default_unreach = repo
        .config()
        .get("gc.reflogexpireunreachable")
        .unwrap_or_else(|| "30.days.ago".to_string());

    let expire_cutoff = parse_expire_cutoff(
        expire_str.as_deref().unwrap_or(&default_exp),
        now,
    )?;
    let unreach_cutoff = parse_expire_cutoff(
        expire_unreach_str.as_deref().unwrap_or(&default_unreach),
        now,
    )?;

    let mut exit_code = 0i32;
    let mut targets: Vec<ExpireTarget> = Vec::new();

    if all {
        targets.extend(collect_expire_targets(&repo, single_worktree)?);
    }

    // Validate and resolve positional ref targets using strict `dwim_log` rules.
    for arg in &raw_targets {
        if let Some((_store, inner)) = resolve_worktree_ref_store(&repo, arg) {
            // Worktree-qualified spec (e.g. `worktrees/wt/HEAD` or `main-worktree/HEAD`).
            let wt_dir = worktree_git_dir_for_spec(&repo, arg)
                .unwrap_or_else(|| repo.paths().git_dir().to_path_buf());
            let logs_root = if RefName::is_per_worktree(&inner) {
                wt_dir.join("logs")
            } else {
                repo.paths().common_dir().join("logs")
            };
            let log_path = logs_root.join(&inner);
            targets.push(ExpireTarget {
                refname: inner,
                log_path,
                logs_root,
                wt_git_dir: wt_dir,
            });
            continue;
        }
        match dwim_log_refname(&repo, arg) {
            Some(full_ref) => {
                let log_path = reflog_path_for_repo(&repo, &full_ref);
                let logs_root = logs_root_for_repo(&repo, &full_ref);
                targets.push(ExpireTarget {
                    refname: full_ref,
                    log_path,
                    logs_root,
                    wt_git_dir: repo.paths().git_dir().to_path_buf(),
                });
            }
            None => {
                eprintln!("error: {} points nowhere!", arg);
                exit_code = 1;
            }
        }
    }

    // Memoized object-graph completeness cache shared across all reflogs when `--stale-fix` is on.
    let mut complete_cache: HashMap<ObjectId, bool> = HashMap::new();

    for target in targets {
        if !target.log_path.is_file() {
            continue;
        }
        let wt_paths = RepoPaths::from_parts(
            target.wt_git_dir.clone(),
            repo.paths().common_dir().to_path_buf(),
            None,
            repo.paths().is_bare(),
        );
        let target_store = RefStore::open(&wt_paths)?;
        let entries = target_store.reflog(&target.refname)?;
        if entries.is_empty() {
            continue;
        }

        let tip_oid = target_store.resolve(&target.refname).ok().flatten();
        let tip_commit = tip_oid
            .as_ref()
            .and_then(|o| peel_to_commit(repo.odb(), o).ok());
        let head_commit = target_store
            .resolve("HEAD")
            .ok()
            .flatten()
            .and_then(|o| peel_to_commit(repo.odb(), &o).ok());

        let need_reach = unreach_cutoff != expire_cutoff;
        let mut kept: Vec<ReflogEntry> = Vec::with_capacity(entries.len());

        for entry in &entries {
            let ts = entry.who().when().seconds();
            let mut prune_it = false;

            if stale_fix {
                let old_ok = entry.old().is_null()
                    || is_object_complete(repo.odb(), entry.old(), &mut complete_cache);
                let new_ok = entry.new_id().is_null()
                    || is_object_complete(repo.odb(), entry.new_id(), &mut complete_cache);
                if !old_ok || !new_ok {
                    prune_it = true;
                }
            }

            if !prune_it {
                if let Some(cut) = expire_cutoff {
                    if ts < cut {
                        prune_it = true;
                    }
                }
            }

            if !prune_it && need_reach {
                if let Some(ucut) = unreach_cutoff {
                    if ts < ucut {
                        let old_reachable = entry.old().is_null()
                            || is_entry_reachable(
                                repo.odb(),
                                entry.old(),
                                tip_commit.as_ref(),
                                head_commit.as_ref(),
                            );
                        let new_reachable = entry.new_id().is_null()
                            || is_entry_reachable(
                                repo.odb(),
                                entry.new_id(),
                                tip_commit.as_ref(),
                                head_commit.as_ref(),
                            );
                        if !old_reachable || !new_reachable {
                            prune_it = true;
                        }
                    }
                }
            }

            if prune_it {
                if verbose {
                    println!("prune {}", entry.message());
                }
            } else {
                if verbose {
                    println!("keep {}", entry.message());
                }
                kept.push(entry.clone());
            }
        }

        if rewrite {
            rewrite_reflog_continuity(&mut kept);
        }

        if !dry_run {
            write_reflog_file_atomic(
                repo.config(),
                &target.logs_root,
                &target.log_path,
                &kept,
            )?;
            if updateref && kept.len() != entries.len() {
                if matches!(target_store.read(&target.refname)?, Some(RefValue::Direct(_))) {
                    if let Some(last) = kept.last() {
                        let rn = RefName::from_raw(&target.refname);
                        target_store.update_no_deref(&rn, last.new_id(), None, None)?;
                    }
                }
            }
        }
    }

    Ok(exit_code)
}

fn worktree_git_dir_for_spec(repo: &Repo, spec: &str) -> Option<PathBuf> {
    if spec.starts_with("main-worktree/") {
        return Some(repo.paths().common_dir().to_path_buf());
    }
    if let Some(rest) = spec.strip_prefix("worktrees/") {
        let wt_name = rest.split('/').next()?;
        if !wt_name.is_empty() {
            return Some(repo.paths().common_dir().join("worktrees").join(wt_name));
        }
    }
    None
}

/// Returns `Some(cutoff_secs)` (entries with `ts < cutoff` expire), or `None` for `"never"`/`"false"`.
fn parse_expire_cutoff(spec: &str, now: i64) -> Result<Option<i64>, CliError> {
    let s = spec.trim();
    if s.eq_ignore_ascii_case("never") || s.eq_ignore_ascii_case("false") {
        return Ok(None);
    }
    if s.eq_ignore_ascii_case("all") {
        return Ok(Some(i64::MAX));
    }
    if s.eq_ignore_ascii_case("now") {
        return Ok(Some(now.saturating_add(1)));
    }
    let ts = parse_git_date_now(s)?;
    Ok(Some(ts.seconds()))
}

/// Iterative memoized object-graph completeness check for `git reflog expire --stale-fix`.
///
/// Returns `true` iff `root` exists, parses cleanly, and every transitive tree/blob/parent/tag
/// object reachable from `root` also exists and parses cleanly in `odb`. Never returns an error
/// on corrupt or missing objects (generous `--stale-fix` behavior).
fn is_object_complete(
    odb: &Odb,
    root: &ObjectId,
    cache: &mut HashMap<ObjectId, bool>,
) -> bool {
    if let Some(&res) = cache.get(root) {
        return res;
    }

    enum Frame {
        Enter(ObjectId),
        Leave(ObjectId, Vec<ObjectId>),
    }

    let mut stack = vec![Frame::Enter(*root)];
    let mut active = BTreeSet::new();

    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Enter(oid) => {
                if cache.contains_key(&oid) || !active.insert(oid) {
                    continue;
                }
                let obj = match odb.read(&oid) {
                    Ok(Some(o)) => o,
                    _ => {
                        active.remove(&oid);
                        cache.insert(oid, false);
                        continue;
                    }
                };
                let mut deps: Vec<ObjectId> = Vec::new();
                let parsed_ok = match obj.kind() {
                    ObjectKind::Blob => true,
                    ObjectKind::Tree => match Tree::parse(obj.data()) {
                        Ok(tree) => {
                            for e in tree.entries() {
                                if e.mode() != FileMode::Gitlink {
                                    deps.push(*e.id());
                                }
                            }
                            true
                        }
                        Err(_) => false,
                    },
                    ObjectKind::Commit => match Commit::parse(obj.data()) {
                        Ok(commit) => {
                            deps.push(*commit.tree());
                            for p in commit.parents() {
                                deps.push(*p);
                            }
                            true
                        }
                        Err(_) => false,
                    },
                    ObjectKind::Tag => match Tag::parse(obj.data()) {
                        Ok(tag) => {
                            deps.push(*tag.object());
                            true
                        }
                        Err(_) => false,
                    },
                };
                if !parsed_ok {
                    active.remove(&oid);
                    cache.insert(oid, false);
                    continue;
                }
                if deps.is_empty() {
                    active.remove(&oid);
                    cache.insert(oid, true);
                    continue;
                }
                // Check if any dependency is already known incomplete.
                if deps.iter().any(|d| cache.get(d) == Some(&false)) {
                    active.remove(&oid);
                    cache.insert(oid, false);
                    continue;
                }
                let to_visit: Vec<ObjectId> = deps
                    .iter()
                    .copied()
                    .filter(|d| !cache.contains_key(d))
                    .collect();
                if to_visit.is_empty() {
                    active.remove(&oid);
                    cache.insert(oid, true);
                } else {
                    stack.push(Frame::Leave(oid, deps));
                    for d in to_visit {
                        stack.push(Frame::Enter(d));
                    }
                }
            }
            Frame::Leave(oid, deps) => {
                active.remove(&oid);
                let ok = deps.iter().all(|d| cache.get(d).copied().unwrap_or(true));
                cache.insert(oid, ok);
            }
        }
    }

    cache.get(root).copied().unwrap_or(false)
}

fn is_entry_reachable(
    odb: &Odb,
    oid: &ObjectId,
    tip_commit: Option<&ObjectId>,
    head_commit: Option<&ObjectId>,
) -> bool {
    if oid.is_null() {
        return false;
    }
    let Ok(commit_oid) = peel_to_commit(odb, oid) else {
        return false;
    };
    if let Some(tip) = tip_commit {
        if tip == &commit_oid || is_ancestor(odb, &commit_oid, tip).unwrap_or(false) {
            return true;
        }
    }
    if let Some(head) = head_commit {
        if head == &commit_oid || is_ancestor(odb, &commit_oid, head).unwrap_or(false) {
            return true;
        }
    }
    false
}

fn rewrite_reflog_continuity(entries: &mut [ReflogEntry]) {
    let mut prev_new = ObjectId::null();
    for entry in entries.iter_mut() {
        let new_id = *entry.new_id();
        let who = entry.who().clone();
        let msg = entry.message().to_string();
        *entry = ReflogEntry::new(prev_new, new_id, who, msg);
        prev_new = new_id;
    }
}

fn logs_root_for_repo(repo: &Repo, refname: &str) -> PathBuf {
    let base = if RefName::is_per_worktree(refname) {
        repo.paths().git_dir()
    } else {
        repo.paths().common_dir()
    };
    base.join("logs")
}

fn reflog_path_for_repo(repo: &Repo, refname: &str) -> PathBuf {
    logs_root_for_repo(repo, refname).join(refname)
}

pub(crate) fn write_reflog_file_atomic(
    config: &rgit_refs_config::Config,
    logs_root: &Path,
    path: &Path,
    entries: &[ReflogEntry],
) -> Result<(), CliError> {
    let mut buf = String::new();
    for e in entries {
        let clean_msg = e.message().replace(['\r', '\n'], " ");
        let clean_msg = clean_msg.trim_end();
        if clean_msg.is_empty() {
            buf.push_str(&format!(
                "{} {} {}\n",
                e.old().to_hex(),
                e.new_id().to_hex(),
                e.who().format()
            ));
        } else {
            buf.push_str(&format!(
                "{} {} {}\t{}\n",
                e.old().to_hex(),
                e.new_id().to_hex(),
                e.who().format(),
                clean_msg
            ));
        }
    }
    crate::cmd::setup::write_file_atomic_locked(path, buf.as_bytes())?;
    let mut cur = path.parent();
    while let Some(dir) = cur {
        adjust_shared_perm(config, dir)?;
        if dir == logs_root {
            break;
        }
        cur = dir.parent();
    }
    adjust_shared_perm(config, path)?;
    Ok(())
}

// ============================================================================
// Unified Reflog Walker (`git log -g` / `git rev-list -g` / `git reflog [show]`)
// ============================================================================

#[derive(Clone, Debug)]
struct ParsedWalkSpec {
    /// Raw refname as supplied by user without any `@{...}` suffix (e.g. `HEAD`, `main`, `refs/heads/main`).
    raw_ref: String,
    /// Optional resolved full refname when expanded from `@{-N}` / `@{u}` / `@{push}`.
    full_ref: Option<String>,
    /// Starting selector mode.
    start: ReflogStartMode,
    /// Whether this reflog stream formats its selector as a date rather than a numeric index.
    use_date: bool,
}

#[derive(Clone, Debug)]
enum ReflogStartMode {
    All,
    FromIndex(usize),
    AtOrBeforeTs(i64),
}

fn parse_walk_reflog_spec(
    repo: &Repo,
    spec: &str,
    explicit_cli_date: bool,
) -> Result<ParsedWalkSpec, CliError> {
    if let Some((expanded_full, tail)) = try_expand_at_shorthand(repo, spec)? {
        let display = abbreviate_refname(repo, &expanded_full, false);
        if tail.is_empty() {
            return Ok(ParsedWalkSpec {
                raw_ref: display,
                full_ref: Some(expanded_full),
                start: ReflogStartMode::All,
                use_date: explicit_cli_date,
            });
        }
        if let Some(inner) = tail.strip_prefix("@{").and_then(|s| s.strip_suffix('}')) {
            if inner.bytes().all(|b| b.is_ascii_digit()) && !inner.is_empty() {
                let n = inner.parse::<usize>().map_err(|_| {
                    CliError::fatal(format!("invalid reflog index: {}", spec))
                })?;
                return Ok(ParsedWalkSpec {
                    raw_ref: display,
                    full_ref: Some(expanded_full),
                    start: ReflogStartMode::FromIndex(n),
                    use_date: false,
                });
            }
            let ts = parse_reflog_approxidate_now(inner)?.seconds();
            return Ok(ParsedWalkSpec {
                raw_ref: display,
                full_ref: Some(expanded_full),
                start: ReflogStartMode::AtOrBeforeTs(ts),
                use_date: true,
            });
        }
    }

    if let Some(at_pos) = spec.rfind("@{") {
        if let Some(inner) = spec[at_pos + 2..].strip_suffix('}') {
            let before = &spec[..at_pos];
            let raw_ref = if before.is_empty() || before == "@" {
                "HEAD".to_string()
            } else {
                before.to_string()
            };
            if inner.bytes().all(|b| b.is_ascii_digit()) && !inner.is_empty() {
                let n = inner.parse::<usize>().map_err(|_| {
                    CliError::fatal(format!("invalid reflog index: {}", spec))
                })?;
                return Ok(ParsedWalkSpec {
                    raw_ref,
                    full_ref: None,
                    start: ReflogStartMode::FromIndex(n),
                    // Explicit numeric `@{N}` overrides `--date=` magic (`t1411.15`).
                    use_date: false,
                });
            }
            if !inner.eq_ignore_ascii_case("u")
                && !inner.eq_ignore_ascii_case("upstream")
                && !inner.eq_ignore_ascii_case("push")
                && !(inner.starts_with('-')
                    && inner.len() > 1
                    && inner[1..].bytes().all(|b| b.is_ascii_digit()))
            {
                let ts = parse_reflog_approxidate_now(inner)?.seconds();
                return Ok(ParsedWalkSpec {
                    raw_ref,
                    full_ref: None,
                    start: ReflogStartMode::AtOrBeforeTs(ts),
                    // Explicit `@{<date>}` activates date display for this stream only (`t1411.6-8`, `t1414.9`).
                    use_date: true,
                });
            }
        }
    }
    let raw_ref = if spec == "@" {
        "HEAD".to_string()
    } else {
        spec.to_string()
    };
    Ok(ParsedWalkSpec {
        raw_ref,
        full_ref: None,
        start: ReflogStartMode::All,
        // Plain `<ref>` uses date display iff `--date=` was explicitly passed on CLI (not `log.date`).
        use_date: explicit_cli_date,
    })
}

/// One yielded reflog entry from the k-way reflog stream merger.
#[derive(Clone, Debug)]
struct ReflogWalkItem {
    rev_idx: usize,
    use_date: bool,
    /// Display name preserving user-provided qualification (`refs/heads/main` vs `main` vs `HEAD`).
    raw_display_ref: String,
    /// Shortened refname for `%gd` (`main` for `refs/heads/main`).
    short_ref: String,
    entry: ReflogEntry,
}

struct ReflogStream {
    raw_display_ref: String,
    short_ref: String,
    use_date: bool,
    /// Entries in newest-first order paired with their 0-based reflog index (`rev_idx`).
    items: Vec<(usize, ReflogEntry)>,
    cursor: usize,
}

impl ReflogStream {
    fn peek_ts(&self) -> Option<i64> {
        self.items
            .get(self.cursor)
            .map(|(_, e)| e.who().when().seconds())
    }

    fn pop(&mut self) -> Option<ReflogWalkItem> {
        let (rev_idx, entry) = self.items.get(self.cursor)?.clone();
        self.cursor += 1;
        Some(ReflogWalkItem {
            rev_idx,
            use_date: self.use_date,
            raw_display_ref: self.raw_display_ref.clone(),
            short_ref: self.short_ref.clone(),
            entry,
        })
    }
}

/// Collects and interleaves reflog entries across all specified reflog streams.
///
/// Multiple reflogs are merged in descending entry-timestamp order with command-line order
/// breaking ties, matching Git's `reflog-walk.c`.
fn collect_reflog_walk_items(
    repo: &Repo,
    raw_specs: &[String],
    explicit_cli_date: bool,
) -> Result<Vec<ReflogWalkItem>, CliError> {
    let mut streams: Vec<ReflogStream> = Vec::with_capacity(raw_specs.len());

    for raw_spec in raw_specs {
        let parsed = parse_walk_reflog_spec(repo, raw_spec, explicit_cli_date)?;
        let (full_ref, entries) = if let Some(ref rf) = parsed.full_ref {
            let ents = repo.refs().reflog(rf)?;
            (rf.clone(), ents)
        } else {
            read_reflog_for_spec(repo, &parsed.raw_ref)?
        };

        let short_ref = full_ref
            .strip_prefix("refs/heads/")
            .or_else(|| full_ref.strip_prefix("refs/remotes/"))
            .or_else(|| full_ref.strip_prefix("refs/tags/"))
            .or_else(|| full_ref.strip_prefix("refs/"))
            .unwrap_or(&full_ref)
            .to_string();

        // Build newest-first `(rev_idx, entry)` list.
        let mut newest_first: Vec<(usize, ReflogEntry)> = entries
            .into_iter()
            .rev()
            .enumerate()
            .collect();

        // Apply start selector (`@{N}` or `@{<date>}`).
        match parsed.start {
            ReflogStartMode::All => {}
            ReflogStartMode::FromIndex(n) => {
                if n >= newest_first.len() {
                    newest_first.clear();
                } else {
                    newest_first.drain(0..n);
                }
            }
            ReflogStartMode::AtOrBeforeTs(target_ts) => {
                match newest_first
                    .iter()
                    .position(|(_, e)| e.who().when().seconds() <= target_ts)
                {
                    Some(pos) => {
                        newest_first.drain(0..pos);
                    }
                    None => {
                        // Target date precedes every entry in this reflog -> 0 entries (`t1414.9`).
                        newest_first.clear();
                    }
                }
            }
        }

        if !newest_first.is_empty() {
            streams.push(ReflogStream {
                raw_display_ref: parsed.raw_ref,
                short_ref,
                use_date: parsed.use_date,
                items: newest_first,
                cursor: 0,
            });
        }
    }

    let total: usize = streams.iter().map(|s| s.items.len()).sum();
    let mut merged = Vec::with_capacity(total);

    loop {
        let mut best: Option<(usize, i64)> = None;
        for (idx, s) in streams.iter().enumerate() {
            if let Some(ts) = s.peek_ts() {
                match best {
                    None => best = Some((idx, ts)),
                    Some((_, best_ts)) if ts > best_ts => best = Some((idx, ts)),
                    _ => {} // strictly `>` so smaller `idx` (CLI order) wins ties
                }
            }
        }
        let Some((win_idx, _)) = best else {
            break;
        };
        if let Some(item) = streams[win_idx].pop() {
            merged.push(item);
        }
    }

    Ok(merged)
}

/// Checks whether `commit` modifies at least one path matching `pathspec` using Git's
/// default TREESAME history-simplification rules (including merge commits: shown iff the
/// commit differs from EVERY parent under `pathspec`).
fn commit_matches_pathspec(
    odb: &Odb,
    commit: &Commit,
    pathspec: &Pathspec,
) -> Result<bool, CliError> {
    let mut dopts = DiffOptions::default();
    dopts.pathspec = Some(pathspec.clone());

    let parents = commit.parents();
    if parents.is_empty() {
        let files = diff_trees(odb, None, Some(commit.tree()), &dopts)?;
        return Ok(!files.is_empty());
    }

    if parents.len() == 1 {
        let p_tree = peel_to_tree(odb, &parents[0])?;
        let files = diff_trees(odb, Some(&p_tree), Some(commit.tree()), &dopts)?;
        return Ok(!files.is_empty());
    }

    // Merge commit: TREESAME if equal to ANY parent under `pathspec`.
    for p in parents {
        let p_tree = peel_to_tree(odb, p)?;
        let files = diff_trees(odb, Some(&p_tree), Some(commit.tree()), &dopts)?;
        if files.is_empty() {
            return Ok(false);
        }
    }
    Ok(true)
}

fn format_reflog_selector(
    item: &ReflogWalkItem,
    date_format: &str,
    now_secs: i64,
) -> String {
    if item.use_date {
        format_timestamp(item.entry.who().when(), date_format, Some(now_secs))
            .unwrap_or_else(|_| item.rev_idx.to_string())
    } else {
        item.rev_idx.to_string()
    }
}

/// Pre-expands reflog placeholders (`%gs`, `%gd`, `%gD`, `%gn`, `%ge`, `%gN`, `%gE`) inside a format string.
fn expand_reflog_placeholders(
    spec: &str,
    short_ref: &str,
    raw_display_ref: &str,
    selector: &str,
    entry: &ReflogEntry,
) -> String {
    let bytes = spec.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len + 32);
    let mut i = 0usize;

    while i < len {
        if bytes[i] != b'%' {
            let ch = spec[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if i + 1 >= len {
            out.push('%');
            break;
        }
        if bytes[i + 1] == b'%' {
            out.push_str("%%");
            i += 2;
            continue;
        }
        let (magic, g_pos) = if matches!(bytes[i + 1], b'+' | b'-' | b' ') && i + 3 < len {
            (Some(bytes[i + 1]), i + 2)
        } else {
            (None, i + 1)
        };
        if bytes.get(g_pos) == Some(&b'g') {
            if let Some(&code) = bytes.get(g_pos + 1) {
                let replacement: Option<String> = match code {
                    b's' => Some(entry.message().to_string()),
                    b'd' => Some(format!("{}@{{{}}}", short_ref, selector)),
                    b'D' => Some(format!("{}@{{{}}}", raw_display_ref, selector)),
                    b'n' | b'N' => Some(entry.who().name().to_string()),
                    b'e' | b'E' => Some(entry.who().email().to_string()),
                    _ => None,
                };
                if let Some(val) = replacement {
                    let esc = escape_percent(&val);
                    match magic {
                        Some(b'+') => {
                            if !esc.is_empty() {
                                out.push('\n');
                                out.push_str(&esc);
                            }
                        }
                        Some(b' ') => {
                            if !esc.is_empty() {
                                out.push(' ');
                                out.push_str(&esc);
                            }
                        }
                        Some(b'-') => {
                            if esc.is_empty() && out.ends_with('\n') {
                                out.pop();
                            } else {
                                out.push_str(&esc);
                            }
                        }
                        _ => out.push_str(&esc),
                    }
                    i = g_pos + 2;
                    continue;
                }
            }
        }
        out.push('%');
        i += 1;
    }
    out
}

/// Builds the optional pathspec from `w.pathspec_args` and filters collected reflog entries
/// by entry timestamp (`--since`/`--until`), commit filters (`--no-merges`, author/grep, etc.),
/// TREESAME pathspec matching, `--skip`, and `--max-count`.
fn filter_reflog_walk_items(
    repo: &Repo,
    opts: &GlobalOpts,
    raw_specs: &[String],
    w: &WalkOpts,
) -> Result<(Vec<(ReflogWalkItem, Commit)>, Option<Pathspec>), CliError> {
    let explicit_cli_date = w.date_format.is_some();
    let mut items = collect_reflog_walk_items(repo, raw_specs, explicit_cli_date)?;
    if w.reverse {
        items.reverse();
    }

    let pathspec = if !w.pathspec_args.is_empty() {
        let normalized = normalize_repo_pathspec_args(repo, &w.pathspec_args)?;
        Some(build_pathspec(
            opts,
            repo.prefix(),
            &normalized,
            None,
            false,
        )?)
    } else {
        None
    };

    let mut filtered = Vec::new();
    let mut skipped = 0usize;

    for item in items {
        if let Some(max) = w.max_count {
            if filtered.len() >= max {
                break;
            }
        }

        // `--since`/`--after` (`max_age`) and `--until`/`--before` (`min_age`) filter by
        // reflog entry timestamp (`t1414.10`).
        let entry_ts = item.entry.who().when().seconds();
        if let Some(max_age) = w.max_age {
            if entry_ts < max_age {
                continue;
            }
        }
        if let Some(min_age) = w.min_age {
            if entry_ts > min_age {
                continue;
            }
        }

        let oid = item.entry.new_id();
        let Some(obj) = repo.odb().read(oid)? else {
            continue;
        };
        if obj.kind() != ObjectKind::Commit {
            continue;
        }
        let commit = Commit::parse(obj.data())?;
        if !commit_passes_filters_ignoring_age(&commit, w)? {
            continue;
        }

        if let Some(ref ps) = pathspec {
            if !commit_matches_pathspec(repo.odb(), &commit, ps)? {
                continue;
            }
        }

        if skipped < w.skip {
            skipped += 1;
            continue;
        }

        filtered.push((item, commit));
    }

    Ok((filtered, pathspec))
}

/// Implements `git log -g` / `git log --walk-reflogs` (and `git reflog [show]`).
pub(crate) fn run_log_walk_reflogs(
    repo: &Repo,
    opts: &GlobalOpts,
    w: &WalkOpts,
    whatchanged: bool,
) -> Result<i32, CliError> {
    let raw_specs: Vec<String> = if w.raw_rev_args.is_empty() {
        vec!["HEAD".to_string()]
    } else {
        w.raw_rev_args.clone()
    };

    let (filtered, pathspec) = filter_reflog_walk_items(repo, opts, &raw_specs, w)?;

    let fmt_spec = w
        .pretty
        .clone()
        .or_else(|| repo.config().get("format.pretty"))
        .unwrap_or_else(|| "medium".to_string());
    let resolved_name = resolve_pretty_alias_checked(repo.config(), &fmt_spec)?;
    let is_oneline = resolved_name == "oneline";

    let abbrev_commit = match w.abbrev_commit {
        Some(v) => v,
        None => repo
            .config()
            .get_bool("log.abbrevcommit")
            .and_then(|r| r.ok())
            .unwrap_or(false),
    };

    let cfg_log_date = repo.config().get("log.date");
    let date_format = w
        .date_format
        .clone()
        .or_else(|| cfg_log_date.clone())
        .unwrap_or_else(|| "default".to_string());
    let selector_date_format = w
        .date_format
        .as_deref()
        .or(cfg_log_date.as_deref())
        .unwrap_or("default");

    let popts = PrettyOptions {
        abbrev: w.abbrev.unwrap_or(7),
        date_format,
        use_commit_tz: false,
        mailmap: false,
    };

    let show_diff = !w.diff_opts.no_patch
        && (w.diff_opts.any_format_explicit
            || whatchanged
            || w.diff_opts.diff_filter.is_some()
            || w.diff_opts.pickaxe_s.is_some()
            || w.diff_opts.pickaxe_g.is_some()
            || w.diff_opts.find_object.is_some());

    let mut diff_opts = w.diff_opts.clone();
    if show_diff {
        diff_opts.root = true;
        if diff_opts.first_parent_or_combined.is_none() && diff_opts.flag_m {
            diff_opts.first_parent_or_combined = Some("m".to_string());
        }
    }

    let now_secs = current_unix_seconds();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let mut first = true;

    for (item, commit) in &filtered {
        let oid = item.entry.new_id();
        let selector = format_reflog_selector(item, selector_date_format, now_secs);

        let (formatted_bytes, is_tformat) = if is_oneline {
            let oid_str = if abbrev_commit {
                abbrev_oid(repo.odb(), repo.config(), oid, w.abbrev)
            } else {
                oid.to_hex()
            };
            (
                format!(
                    "{} {}@{{{}}}: {}",
                    oid_str,
                    item.raw_display_ref,
                    selector,
                    item.entry.message()
                )
                .into_bytes(),
                true,
            )
        } else {
            let effective_spec = if resolved_name.starts_with("format:")
                || resolved_name.starts_with("tformat:")
                || !matches!(
                    resolved_name.as_str(),
                    "oneline"
                        | "short"
                        | "medium"
                        | "full"
                        | "fuller"
                        | "raw"
                        | "email"
                        | "reference"
                ) {
                let expanded = expand_reflog_placeholders(
                    &resolved_name,
                    &item.short_ref,
                    &item.raw_display_ref,
                    &selector,
                    &item.entry,
                );
                if expanded.starts_with("format:") || expanded.starts_with("tformat:") {
                    expanded
                } else {
                    format!("tformat:{}", expanded)
                }
            } else {
                resolved_name.clone()
            };

            let raw_payload = match repo.odb().read(oid)? {
                Some(obj) => obj.data().to_vec(),
                None => commit.serialize(),
            };
            let fctx = CliFormatContext {
                pretty_opts: &popts,
                abbrev_commit,
                abbrev_req: w.abbrev,
                decorations: None,
                decorate_mode: DecorateMode::No,
                source_name: None,
                show_source_in_header: false,
                mark: None,
                expand_tabs: w.expand_tabs,
                show_parents: w.parents,
                rewritten_parents: None,
                children_map: None,
                notes_opt: w.notes.as_ref().map(|o| o.as_deref()),
                color_enabled: w.diff_opts.color,
                explicit_cli_date: w.date_format.is_some(),
                graph_prefix_width: 0,
            };
            let (mut bytes, is_tf) = format_raw_commit_cli_bytes(
                repo,
                &raw_payload,
                oid,
                &effective_spec,
                &fctx,
            )?;

            if matches!(
                resolved_name.as_str(),
                "medium" | "short" | "full" | "fuller"
            ) {
                let reflog_hdr = format!(
                    "Reflog: {}@{{{}}} ({} <{}>)\nReflog message: {}\n",
                    item.raw_display_ref,
                    selector,
                    item.entry.who().name(),
                    item.entry.who().email(),
                    item.entry.message()
                );
                if let Some(nl) = bytes.iter().position(|&b| b == b'\n') {
                    bytes.splice((nl + 1)..(nl + 1), reflog_hdr.into_bytes());
                }
            }
            (bytes, is_tf)
        };

        let mut diff_buf = Vec::new();
        if show_diff {
            let _ = render_commit_diff(repo, oid, pathspec.as_ref(), &diff_opts, &mut diff_buf)?;
        }

        write_pretty_commit_record(
            &mut out,
            &formatted_bytes,
            &resolved_name,
            is_tformat,
            w.nul_sep,
            &diff_buf,
            &mut first,
        )?;
    }

    out.flush()?;
    Ok(0)
}

/// Implements `git rev-list -g` / `git rev-list --walk-reflogs`.
pub(crate) fn run_rev_list_walk_reflogs(
    repo: &Repo,
    opts: &GlobalOpts,
    w: &WalkOpts,
) -> Result<i32, CliError> {
    if w.raw_rev_args.is_empty() && !w.stdin {
        return Err(CliError::usage(
            "usage: git rev-list [OPTION] <commit-id>...",
        ));
    }

    let (filtered, _) = filter_reflog_walk_items(repo, opts, &w.raw_rev_args, w)?;

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let mut first = true;

    if w.count {
        writeln!(out, "{}", filtered.len())?;
    } else {
        for (item, _) in &filtered {
            emit_rev_list_commit(
                repo,
                w,
                item.entry.new_id(),
                None,
                None,
                &mut first,
                &mut out,
            )?;
        }
    }

    out.flush()?;
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::rev::parse_rev_spec_extended;
    use rgit_object::{Signature, Timestamp, TreeEntry};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_repo(name: &str) -> (PathBuf, GlobalOpts) {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit_cli_reflog_{}_{}_{}",
            name,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let init_opts = GlobalOpts::default();
        assert_eq!(
            crate::cmd::setup::run(
                &init_opts,
                "init",
                &[
                    "-q".into(),
                    "--template=".into(),
                    "-b".into(),
                    "main".into(),
                    dir.to_string_lossy().into_owned(),
                ],
            )
            .unwrap(),
            0
        );
        let opts = GlobalOpts {
            git_dir: Some(dir.join(".git")),
            work_tree: Some(dir.clone()),
            ..Default::default()
        };
        (dir, opts)
    }

    fn write_commit(
        repo: &Repo,
        parent: Option<ObjectId>,
        file_name: &str,
        content: &[u8],
        ts_secs: i64,
        msg: &str,
    ) -> ObjectId {
        let blob_oid = repo.odb().write(ObjectKind::Blob, content).unwrap();
        let mut tree = Tree::new();
        tree.insert(TreeEntry::new(
            FileMode::Regular,
            file_name.as_bytes().to_vec(),
            blob_oid,
        ));
        let tree_oid = repo
            .odb()
            .write(ObjectKind::Tree, &tree.serialize())
            .unwrap();
        let who = Signature::new(
            "Test User".to_string(),
            "test@example.com".to_string(),
            Timestamp::new(ts_secs, 0),
        );
        let parents = parent.into_iter().collect();
        let commit = Commit::new(
            tree_oid,
            parents,
            who.clone(),
            who,
            Vec::new(),
            format!("{}\n", msg),
        );
        repo.odb()
            .write(ObjectKind::Commit, &commit.serialize())
            .unwrap()
    }

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn parse_rev_spec_extended_expands_reflog_date_and_ranges() {
        let (dir, opts) = temp_repo("rev_spec_date");
        let repo = Repo::open(&opts).unwrap();
        let c1 = write_commit(&repo, None, "a.txt", b"one\n", 1_700_000_000, "one");
        let c2 = write_commit(&repo, Some(c1), "a.txt", b"two\n", 1_700_000_100, "two");

        let rn = RefName::from_raw("refs/heads/main");
        repo.refs().update_no_deref(&rn, &c1, None, None).unwrap();
        repo.refs().update_no_deref(&rn, &c2, None, None).unwrap();

        let who1 = Signature::new("T", "t@e", Timestamp::new(1_700_000_000, 0));
        let who2 = Signature::new("T", "t@e", Timestamp::new(1_700_000_100, 0));
        let entries = vec![
            ReflogEntry::new(ObjectId::null(), c1, who1, "commit (initial): one"),
            ReflogEntry::new(c1, c2, who2, "commit: two"),
        ];
        write_reflog_file_atomic(
            repo.config(),
            &logs_root_for_repo(&repo, "refs/heads/main"),
            &reflog_path_for_repo(&repo, "refs/heads/main"),
            &entries,
        )
        .unwrap();

        let single = parse_rev_spec_extended(&repo, None, "main@{@1700000050}").unwrap();
        assert_eq!(single.include, vec![c1]);
        assert!(single.exclude.is_empty());

        let negated = parse_rev_spec_extended(&repo, None, "^main@{@1700000050}").unwrap();
        assert!(negated.include.is_empty());
        assert_eq!(negated.exclude, vec![c1]);

        let range =
            parse_rev_spec_extended(&repo, None, "main@{@1700000050}..main@{@1700000200}")
                .unwrap();
        assert_eq!(range.range, Some((c1, c2)));
        assert_eq!(range.exclude, vec![c1]);
        assert_eq!(range.include, vec![c2]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reflog_expire_rejects_indexed_refs_and_prunes_stale_commits() {
        let (dir, opts) = temp_repo("expire_stale");
        let repo = Repo::open(&opts).unwrap();
        let c1 = write_commit(&repo, None, "a.txt", b"ok\n", 1_700_000_000, "first");
        let c2 = write_commit(&repo, Some(c1), "a.txt", b"bad\n", 1_700_000_100, "second");

        let rn = RefName::from_raw("refs/heads/main");
        repo.refs().update_no_deref(&rn, &c1, None, None).unwrap();

        let who1 = Signature::new("T", "t@e", Timestamp::new(1_700_000_000, 0));
        let who2 = Signature::new("T", "t@e", Timestamp::new(1_700_000_100, 0));
        let entries = vec![
            ReflogEntry::new(ObjectId::null(), c1, who1, "commit: first"),
            ReflogEntry::new(c1, c2, who2.clone(), "commit: second"),
            ReflogEntry::new(c2, c1, who2, "reset: back"),
        ];
        write_reflog_file_atomic(
            repo.config(),
            &logs_root_for_repo(&repo, "refs/heads/main"),
            &reflog_path_for_repo(&repo, "refs/heads/main"),
            &entries,
        )
        .unwrap();

        // Reject `main@{0}` with non-zero exit status and zero ref mutation.
        assert_eq!(
            cmd_reflog(&opts, &s(&["expire", "--updateref", "main@{0}"])).unwrap(),
            1
        );
        assert_eq!(repo.refs().resolve("refs/heads/main").unwrap(), Some(c1));
        assert_eq!(repo.refs().reflog("refs/heads/main").unwrap().len(), 3);

        // Corrupt the blob inside `c2`'s tree, then run `--stale-fix`.
        let c2_tree = peel_to_tree(repo.odb(), &c2).unwrap();
        let tree_obj = repo.odb().read(&c2_tree).unwrap().unwrap();
        let parsed_tree = Tree::parse(tree_obj.data()).unwrap();
        let bad_blob = *parsed_tree.entries()[0].id();
        let hex = bad_blob.to_hex();
        let loose_path = dir
            .join(".git/objects")
            .join(&hex[..2])
            .join(&hex[2..]);
        fs::remove_file(&loose_path).unwrap();

        assert_eq!(
            cmd_reflog(
                &opts,
                &s(&[
                    "expire",
                    "--expire=never",
                    "--expire-unreachable=never",
                    "--stale-fix",
                    "--all"
                ])
            )
            .unwrap(),
            0
        );
        let remaining = repo.refs().reflog("refs/heads/main").unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(*remaining[0].new_id(), c1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reflog_walk_merges_multiple_streams_and_respects_date_precedence() {
        let (dir, opts) = temp_repo("walk_multi");
        let repo = Repo::open(&opts).unwrap();
        let c1 = write_commit(&repo, None, "a.txt", b"1\n", 1_700_000_000, "one");
        let c2 = write_commit(&repo, Some(c1), "a.txt", b"2\n", 1_700_000_010, "two");

        let mk = |ts: i64| Signature::new("T", "t@e", Timestamp::new(ts, 0));
        write_reflog_file_atomic(
            repo.config(),
            &logs_root_for_repo(&repo, "HEAD"),
            &reflog_path_for_repo(&repo, "HEAD"),
            &[
                ReflogEntry::new(ObjectId::null(), c1, mk(1_700_000_100), "h1"),
                ReflogEntry::new(c1, c2, mk(1_700_000_200), "h2"),
            ],
        )
        .unwrap();
        write_reflog_file_atomic(
            repo.config(),
            &logs_root_for_repo(&repo, "refs/heads/main"),
            &reflog_path_for_repo(&repo, "refs/heads/main"),
            &[
                ReflogEntry::new(ObjectId::null(), c1, mk(1_700_000_150), "m1"),
                ReflogEntry::new(c1, c2, mk(1_700_000_200), "m2"),
            ],
        )
        .unwrap();

        let merged = collect_reflog_walk_items(&repo, &s(&["HEAD", "main"]), false).unwrap();
        let msgs: Vec<&str> = merged.iter().map(|i| i.entry.message()).collect();
        // Equal ts=200 breaks tie by CLI order: HEAD ("h2") before main ("m2").
        assert_eq!(msgs, vec!["h2", "m2", "m1", "h1"]);

        // Explicit `HEAD@{0}` overrides `--date=` magic (`explicit_cli_date = true`).
        let explicit_idx =
            collect_reflog_walk_items(&repo, &s(&["HEAD@{0}"]), true).unwrap();
        assert_eq!(explicit_idx.len(), 2);
        assert!(!explicit_idx[0].use_date);

        // Date before all entries yields 0 items without affecting second spec.
        let date_before =
            collect_reflog_walk_items(&repo, &s(&["HEAD@{1979-01-01}", "HEAD"]), false).unwrap();
        assert_eq!(date_before.len(), 2);
        assert!(!date_before[0].use_date);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reflog_delete_updateref_skips_symref_and_updates_direct_ref() {
        let (dir, opts) = temp_repo("delete_updateref");
        let repo = Repo::open(&opts).unwrap();
        let c1 = write_commit(&repo, None, "a.txt", b"1\n", 1_700_000_000, "one");
        let c2 = write_commit(&repo, Some(c1), "a.txt", b"2\n", 1_700_000_100, "two");

        let rn = RefName::from_raw("refs/heads/main");
        repo.refs().update_no_deref(&rn, &c2, None, None).unwrap();

        let mk = |ts: i64| Signature::new("T", "t@e", Timestamp::new(ts, 0));
        let entries = vec![
            ReflogEntry::new(ObjectId::null(), c1, mk(100), "one"),
            ReflogEntry::new(c1, c2, mk(200), "two"),
        ];
        write_reflog_file_atomic(
            repo.config(),
            &logs_root_for_repo(&repo, "HEAD"),
            &reflog_path_for_repo(&repo, "HEAD"),
            &entries,
        )
        .unwrap();
        write_reflog_file_atomic(
            repo.config(),
            &logs_root_for_repo(&repo, "refs/heads/main"),
            &reflog_path_for_repo(&repo, "refs/heads/main"),
            &entries,
        )
        .unwrap();

        // Deleting `HEAD@{0}` with `--updateref` must NOT overwrite attached HEAD or main.
        assert_eq!(
            cmd_reflog(&opts, &s(&["delete", "--updateref", "HEAD@{0}"])).unwrap(),
            0
        );
        assert_eq!(repo.refs().resolve("HEAD").unwrap(), Some(c2));

        // Deleting `main@{0}` with `--updateref` updates `refs/heads/main` to `c1`.
        assert_eq!(
            cmd_reflog(&opts, &s(&["delete", "--updateref", "main@{0}"])).unwrap(),
            0
        );
        assert_eq!(repo.refs().resolve("refs/heads/main").unwrap(), Some(c1));
        assert_eq!(repo.refs().resolve("HEAD").unwrap(), Some(c1));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reflog_subcommand_help_exits_129() {
        let (_dir, opts) = temp_repo("help_129");
        assert_eq!(cmd_reflog(&opts, &s(&["-h"])).unwrap_err().code, 129);
        assert_eq!(cmd_reflog(&opts, &s(&["show", "-h"])).unwrap_err().code, 129);
        assert_eq!(cmd_reflog(&opts, &s(&["expire", "-h"])).unwrap_err().code, 129);
        assert_eq!(cmd_reflog(&opts, &s(&["delete", "-h"])).unwrap_err().code, 129);
        assert_eq!(cmd_reflog(&opts, &s(&["exists", "-h"])).unwrap_err().code, 129);
        let _ = fs::remove_dir_all(&_dir);
    }

    fn write_commit_with_files(
        repo: &Repo,
        parents: Vec<ObjectId>,
        files: &[(&str, &[u8])],
        ts_secs: i64,
        msg: &str,
    ) -> ObjectId {
        let mut tree = Tree::new();
        for &(name, content) in files {
            let blob_oid = repo.odb().write(ObjectKind::Blob, content).unwrap();
            tree.insert(TreeEntry::new(
                FileMode::Regular,
                name.as_bytes().to_vec(),
                blob_oid,
            ));
        }
        let tree_oid = repo
            .odb()
            .write(ObjectKind::Tree, &tree.serialize())
            .unwrap();
        let who = Signature::new(
            "Test User".to_string(),
            "test@example.com".to_string(),
            Timestamp::new(ts_secs, 0),
        );
        let commit = Commit::new(
            tree_oid,
            parents,
            who.clone(),
            who,
            Vec::new(),
            format!("{}\n", msg),
        );
        repo.odb()
            .write(ObjectKind::Commit, &commit.serialize())
            .unwrap()
    }

    #[test]
    fn reflog_walk_since_until_uses_entry_timestamp_not_commit_timestamp() {
        let (dir, opts) = temp_repo("walk_since_until");
        let repo = Repo::open(&opts).unwrap();
        // Commits have timestamps much earlier than the reflog entry timestamps.
        let c1 = write_commit(&repo, None, "a.txt", b"1\n", 1_600_000_000, "one");
        let c2 = write_commit(&repo, Some(c1), "a.txt", b"2\n", 1_600_000_010, "two");
        let rn = RefName::from_raw("refs/heads/minmax");
        repo.refs().update_no_deref(&rn, &c2, None, None).unwrap();

        let mk = |ts: i64| Signature::new("T", "t@e", Timestamp::new(ts, 0));
        write_reflog_file_atomic(
            repo.config(),
            &logs_root_for_repo(&repo, "refs/heads/minmax"),
            &reflog_path_for_repo(&repo, "refs/heads/minmax"),
            &[
                ReflogEntry::new(ObjectId::null(), c1, mk(1_700_001_000), "before"),
                ReflogEntry::new(c1, c2, mk(1_700_002_000), "min"),
                ReflogEntry::new(c2, c1, mk(1_700_003_000), "max"),
                ReflogEntry::new(c1, c2, mk(1_700_004_000), "after"),
            ],
        )
        .unwrap();

        let mut w = WalkOpts::default();
        w.max_age = Some(1_700_002_000); // --since
        w.min_age = Some(1_700_003_000); // --until
        let (filtered, _) =
            filter_reflog_walk_items(&repo, &opts, &s(&["minmax"]), &w).unwrap();
        let msgs: Vec<&str> = filtered
            .iter()
            .map(|(item, _)| item.entry.message())
            .collect();
        assert_eq!(msgs, vec!["max", "min"]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reflog_walk_treesame_pathspec_and_merge_limiting() {
        let (dir, opts) = temp_repo("walk_treesame");
        let repo = Repo::open(&opts).unwrap();
        // Mirrors t1414 DAG: one -> two (main), one -> three (side), clean merge, evil merge.
        let c_one = write_commit_with_files(&repo, vec![], &[("one.t", b"one\n")], 100, "one");
        let c_two = write_commit_with_files(
            &repo,
            vec![c_one],
            &[("one.t", b"one\n"), ("two.t", b"two\n")],
            200,
            "two",
        );
        let c_three = write_commit_with_files(
            &repo,
            vec![c_one],
            &[("one.t", b"one\n"), ("three.t", b"three\n")],
            300,
            "three",
        );
        let c_clean_merge = write_commit_with_files(
            &repo,
            vec![c_three, c_two],
            &[
                ("one.t", b"one\n"),
                ("two.t", b"two\n"),
                ("three.t", b"three\n"),
            ],
            400,
            "clean merge",
        );
        let c_evil_merge = write_commit_with_files(
            &repo,
            vec![c_three, c_two],
            &[
                ("one.t", b"one\nevil\n"),
                ("two.t", b"two\n"),
                ("three.t", b"three\n"),
            ],
            500,
            "evil merge",
        );

        let mk = |ts: i64| Signature::new("T", "t@e", Timestamp::new(ts, 0));
        write_reflog_file_atomic(
            repo.config(),
            &logs_root_for_repo(&repo, "HEAD"),
            &reflog_path_for_repo(&repo, "HEAD"),
            &[
                ReflogEntry::new(ObjectId::null(), c_one, mk(100), "commit (initial): one"),
                ReflogEntry::new(c_one, c_two, mk(200), "commit: two"),
                ReflogEntry::new(c_two, c_one, mk(250), "checkout: moving from main to side"),
                ReflogEntry::new(c_one, c_three, mk(300), "commit: three"),
                ReflogEntry::new(c_three, c_clean_merge, mk(400), "commit (merge): clean"),
                ReflogEntry::new(c_clean_merge, c_evil_merge, mk(500), "commit (merge): evil"),
            ],
        )
        .unwrap();

        // Pathspec `one.t` keeps initial `one`, checkout to `one`, and evil merge, while
        // dropping `two`, `three`, and the TREESAME clean merge.
        let mut w = WalkOpts::default();
        w.pathspec_args = s(&["one.t"]);
        let (filtered, _) = filter_reflog_walk_items(&repo, &opts, &s(&["HEAD"]), &w).unwrap();
        let msgs: Vec<&str> = filtered
            .iter()
            .map(|(item, _)| item.entry.message())
            .collect();
        assert_eq!(
            msgs,
            vec![
                "commit (merge): evil",
                "checkout: moving from main to side",
                "commit (initial): one",
            ]
        );

        // `--no-merges` (`max_parents = Some(1)`) drops both merge commits.
        let mut w_nomerge = WalkOpts::default();
        w_nomerge.max_parents = Some(1);
        let (filtered_nm, _) =
            filter_reflog_walk_items(&repo, &opts, &s(&["HEAD"]), &w_nomerge).unwrap();
        let nm_msgs: Vec<&str> = filtered_nm
            .iter()
            .map(|(item, _)| item.entry.message())
            .collect();
        assert_eq!(
            nm_msgs,
            vec![
                "commit: three",
                "checkout: moving from main to side",
                "commit: two",
                "commit (initial): one",
            ]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reflog_walk_three_way_merge_and_selector_precedence() {
        let (dir, opts) = temp_repo("walk_three_way");
        let repo = Repo::open(&opts).unwrap();
        let c1 = write_commit(&repo, None, "a.txt", b"1\n", 1_112_911_993, "one");
        let c2 = write_commit(&repo, Some(c1), "a.txt", b"2\n", 1_112_912_053, "two");
        let c3 = write_commit(&repo, Some(c1), "a.txt", b"3\n", 1_112_912_113, "three");

        let mk = |ts: i64| Signature::new("C O Mitter", "committer@example.com", Timestamp::new(ts, -420));
        write_reflog_file_atomic(
            repo.config(),
            &logs_root_for_repo(&repo, "HEAD"),
            &reflog_path_for_repo(&repo, "HEAD"),
            &[
                ReflogEntry::new(ObjectId::null(), c1, mk(1_112_911_993), "commit (initial): one"),
                ReflogEntry::new(c1, c2, mk(1_112_912_053), "commit: two"),
                ReflogEntry::new(c2, c1, mk(1_112_912_053), "checkout: moving from main to side"),
                ReflogEntry::new(c1, c3, mk(1_112_912_113), "commit: three"),
            ],
        )
        .unwrap();
        write_reflog_file_atomic(
            repo.config(),
            &logs_root_for_repo(&repo, "refs/heads/main"),
            &reflog_path_for_repo(&repo, "refs/heads/main"),
            &[
                ReflogEntry::new(ObjectId::null(), c1, mk(1_112_911_993), "commit (initial): one"),
                ReflogEntry::new(c1, c2, mk(1_112_912_053), "commit: two"),
            ],
        )
        .unwrap();
        write_reflog_file_atomic(
            repo.config(),
            &logs_root_for_repo(&repo, "refs/heads/side"),
            &reflog_path_for_repo(&repo, "refs/heads/side"),
            &[
                ReflogEntry::new(ObjectId::null(), c1, mk(1_112_912_053), "branch: Created from HEAD^"),
                ReflogEntry::new(c1, c3, mk(1_112_912_113), "commit: three"),
            ],
        )
        .unwrap();

        // Mirrors t1414.8: HEAD main side interleaved by descending entry timestamp with CLI tie-break.
        let merged =
            collect_reflog_walk_items(&repo, &s(&["HEAD", "main", "side"]), true).unwrap();
        let formatted: Vec<String> = merged
            .iter()
            .map(|item| {
                let sel = format_reflog_selector(item, "unix", 1_700_000_000);
                expand_reflog_placeholders(
                    "%gd %gs",
                    &item.short_ref,
                    &item.raw_display_ref,
                    &sel,
                    &item.entry,
                )
            })
            .collect();
        assert_eq!(
            formatted,
            vec![
                "HEAD@{1112912113} commit: three",
                "side@{1112912113} commit: three",
                "HEAD@{1112912053} checkout: moving from main to side",
                "HEAD@{1112912053} commit: two",
                "main@{1112912053} commit: two",
                "side@{1112912053} branch: Created from HEAD^",
                "HEAD@{1112911993} commit (initial): one",
                "main@{1112911993} commit (initial): one",
            ]
        );

        // Date selector precedence: explicit `@{<date>}` enables date display for that stream
        // only, without leaking into a second plain `<ref>` spec.
        let mixed = collect_reflog_walk_items(
            &repo,
            &s(&["main@{@1112912053}", "side"]),
            false,
        )
        .unwrap();
        assert!(mixed.iter().any(|i| i.short_ref == "main" && i.use_date));
        assert!(mixed.iter().all(|i| i.short_ref != "side" || !i.use_date));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rev_list_g_and_log_g_cli_contracts() {
        let (dir, opts) = temp_repo("rev_list_g");
        let repo = Repo::open(&opts).unwrap();
        let c1 = write_commit(&repo, None, "a.txt", b"1\n", 1_700_000_000, "one");
        let c2 = write_commit(&repo, Some(c1), "a.txt", b"2\n", 1_700_000_100, "two");
        let rn = RefName::from_raw("refs/heads/main");
        repo.refs().update_no_deref(&rn, &c2, None, None).unwrap();

        let mk = |ts: i64| Signature::new("T", "t@e", Timestamp::new(ts, 0));
        write_reflog_file_atomic(
            repo.config(),
            &logs_root_for_repo(&repo, "HEAD"),
            &reflog_path_for_repo(&repo, "HEAD"),
            &[
                ReflogEntry::new(ObjectId::null(), c1, mk(1_700_000_000), "commit (initial): one"),
                ReflogEntry::new(c1, c2, mk(1_700_000_100), "commit: two"),
            ],
        )
        .unwrap();

        // `rev-list -g` with no reflogs fails with usage code 129 (`t1414.12`).
        let err = crate::cmd::rev::run(&opts, "rev-list", &s(&["-g"])).unwrap_err();
        assert_eq!(err.code, 129);

        // `rev-list -g --parents -1 HEAD` and `--count HEAD` succeed cleanly.
        assert_eq!(
            crate::cmd::rev::run(&opts, "rev-list", &s(&["-g", "--parents", "-1", "HEAD"]))
                .unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::rev::run(&opts, "rev-list", &s(&["-g", "--count", "HEAD"])).unwrap(),
            0
        );

        // `log -g` with custom reflog placeholders succeeds cleanly.
        assert_eq!(
            crate::cmd::rev::run(
                &opts,
                "log",
                &s(&["-g", "--format=%gd %gD %gs %gn %ge", "HEAD"])
            )
            .unwrap(),
            0
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn checkout_create_and_reset_branch_records_expected_reflog_messages() {
        let (dir, opts) = temp_repo("checkout_b_reflog");
        // Configure user identity in the temp repo so commits/checkouts have deterministic identity.
        assert_eq!(
            crate::cmd::setup::run(&opts, "config", &s(&["user.name", "Test User"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::setup::run(&opts, "config", &s(&["user.email", "test@example.com"]))
                .unwrap(),
            0
        );

        fs::write(dir.join("one.t"), b"one\n").unwrap();
        assert_eq!(crate::cmd::worktree::run(&opts, "add", &s(&["one.t"])).unwrap(), 0);
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &s(&["-m", "one"])).unwrap(),
            0
        );

        fs::write(dir.join("two.t"), b"two\n").unwrap();
        assert_eq!(crate::cmd::worktree::run(&opts, "add", &s(&["two.t"])).unwrap(), 0);
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &s(&["-m", "two"])).unwrap(),
            0
        );

        // `checkout -b side HEAD^` records `branch: Created from HEAD^` on `refs/heads/side`
        // and `checkout: moving from main to side` on `HEAD`.
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &s(&["-b", "side", "HEAD^"])).unwrap(),
            0
        );
        let repo = Repo::open(&opts).unwrap();
        let side_log = repo.refs().reflog("refs/heads/side").unwrap();
        assert_eq!(side_log.len(), 1);
        assert_eq!(side_log[0].message(), "branch: Created from HEAD^");
        let head_log = repo.refs().reflog("HEAD").unwrap();
        assert_eq!(
            head_log.last().unwrap().message(),
            "checkout: moving from main to side"
        );
        // Branch and HEAD reflog entries written by `checkout -b` share identical timestamps.
        assert_eq!(
            side_log[0].who().when().seconds(),
            head_log.last().unwrap().who().when().seconds()
        );

        // `checkout -B side main` records `branch: Reset to main` on `refs/heads/side`.
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &s(&["-B", "side", "main"])).unwrap(),
            0
        );
        let side_log2 = repo.refs().reflog("refs/heads/side").unwrap();
        assert_eq!(side_log2.len(), 2);
        assert_eq!(side_log2[1].message(), "branch: Reset to main");

        let _ = fs::remove_dir_all(&dir);
    }
}
