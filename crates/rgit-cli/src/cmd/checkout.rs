//! Checkout, switch, and restore porcelain subcommands (`git checkout`, `git switch`, `git restore`).

use crate::cli_util::{
    abbrev_oid, build_pathspec, checkout_tree_case_aware, peel_to_commit, peel_to_tree,
    resolve_reflog_signature, resolve_rev, resolve_rev_with_index, should_log_ref, CliError,
};
use crate::cmd::worktree::{
    commit_subject, config_bool, flatten_tree, is_index_entry_modified_in_wt, join_wt,
    normalize_pathspecs_for_repo, parse_pathspec_flag, read_blob_bytes, read_head_commit_oid,
    read_head_tree_oid, read_or_empty_index, write_index,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{
    restore_paths, update_head, CheckoutTreeOptions, ConflictSide, EntryFlags, HeadTarget, Index,
    IndexEntry, RestoreOptions, StatData, WorktreeOps,
};
use rgit_merge_rebase::{merge_blobs, BlobMergeOptions, ConflictStyle};
use rgit_object::{ObjectId, ObjectKind};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, Head, Pathspec, RefName};
use rgit_revwalk_diff::{merge_base_all, IndexView, RevWalk};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::ffi::OsStringExt;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TrackMode {
    Auto,
    Direct,
    Inherit,
    None,
}

// ============================================================================
// Shared checkout / switch / restore helpers
// ============================================================================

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

/// Resolves checkout symmetric merge-base syntax (`A...B`, `...B`, `A...`, `...`).
///
/// Missing LHS or RHS defaults to `HEAD`. Requires a unique merge base between the two commits.
fn resolve_merge_base_syntax(repo: &Repo, spec: &str) -> Result<Option<ObjectId>, CliError> {
    let Some((lhs_raw, rhs_raw)) = spec.split_once("...") else {
        return Ok(None);
    };
    if rhs_raw.contains("...") {
        return Ok(None);
    }
    let lhs_str = if lhs_raw.is_empty() {
        "HEAD".to_string()
    } else {
        resolve_at_minus_syntax(repo, lhs_raw).unwrap_or_else(|| lhs_raw.to_string())
    };
    let rhs_str = if rhs_raw.is_empty() {
        "HEAD".to_string()
    } else {
        resolve_at_minus_syntax(repo, rhs_raw).unwrap_or_else(|| rhs_raw.to_string())
    };
    let lhs_raw_oid = resolve_rev(repo, &lhs_str)?;
    let rhs_raw_oid = resolve_rev(repo, &rhs_str)?;
    let lhs_oid = peel_to_commit(repo.odb(), &lhs_raw_oid)?;
    let rhs_oid = peel_to_commit(repo.odb(), &rhs_raw_oid)?;
    let bases = merge_base_all(repo.odb(), &lhs_oid, &rhs_oid)?;
    match bases.len() {
        0 => Err(CliError::fatal(format!("{}: no merge base", spec))),
        1 => Ok(Some(bases[0])),
        _ => Err(CliError::fatal(format!(
            "{}: multiple merge bases, using {}",
            spec, bases[0]
        ))),
    }
}

/// Resolves a checkout revision target, supporting symmetric `A...B` merge-base syntax
/// as well as normal revisions.
fn resolve_checkout_target_oid(repo: &Repo, spec: &str) -> Result<ObjectId, CliError> {
    if let Some(mb) = resolve_merge_base_syntax(repo, spec)? {
        return Ok(mb);
    }
    resolve_rev(repo, spec)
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

fn resolve_conflict_style(
    config: &Config,
    explicit: Option<&str>,
) -> Result<ConflictStyle, CliError> {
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

/// Returns `true` if `arg` exists on disk relative to the current directory inside the worktree.
fn arg_exists_in_worktree(repo: &Repo, arg: &str) -> bool {
    if arg.is_empty() {
        return false;
    }
    let Ok(wt) = repo.work_tree() else {
        return false;
    };
    if let Ok(rel) = repo.rel_path(arg) {
        let fs_path = join_wt(wt, rel.as_bytes());
        if fs::symlink_metadata(&fs_path).is_ok() {
            return true;
        }
    }
    false
}

/// Returns `true` when `short_name` resolves via more than one standard Git ref search prefix
/// (e.g., both `refs/heads/<name>` and `refs/tags/<name>`).
fn is_ambiguous_short_ref(repo: &Repo, short_name: &str) -> bool {
    if short_name.starts_with("refs/") || short_name == "HEAD" {
        return false;
    }
    let candidates = [
        short_name.to_string(),
        format!("refs/{}", short_name),
        format!("refs/tags/{}", short_name),
        format!("refs/heads/{}", short_name),
        format!("refs/remotes/{}", short_name),
        format!("refs/remotes/{}/HEAD", short_name),
    ];
    let mut matches = 0usize;
    for cand in &candidates {
        if repo.refs().resolve(cand).ok().flatten().is_some() {
            matches += 1;
            if matches >= 2 {
                return true;
            }
        }
    }
    false
}

/// Returns `"..."` when `GIT_PRINT_SHA1_ELLIPSIS` is set to `"yes"` (case-insensitive),
/// matching Git's `describe_detached_head`.
fn sha1_ellipsis() -> &'static str {
    match std::env::var("GIT_PRINT_SHA1_ELLIPSIS") {
        Ok(v) if v.eq_ignore_ascii_case("yes") => "...",
        _ => "",
    }
}

fn format_detached_head_line(repo: &Repo, prefix: &str, oid: &ObjectId) -> String {
    let short = abbrev_oid(repo.odb(), repo.config(), oid, None);
    let ellipsis = sha1_ellipsis();
    let subj = commit_subject(repo.odb(), oid);
    format!("{} {}{} {}", prefix, short, ellipsis, subj)
}

fn print_detached_head_advice(target_label: &str) {
    eprintln!("Note: switching to '{}'.\n", target_label);
    eprintln!("You are in 'detached HEAD' state. You can look around, make experimental");
    eprintln!("changes and commit them, and you can discard any commits you make in this");
    eprintln!("state without impacting any branches by switching back to a branch.\n");
    eprintln!("If you want to create a new branch to retain commits you create, you may");
    eprintln!("do so (now or later) by using -c with the switch command. Example:\n");
    eprintln!("  git switch -c <new-branch-name>\n");
    eprintln!("Or undo this operation with:\n");
    eprintln!("  git switch -\n");
    eprintln!("Turn off this advice by setting config variable advice.detachedHead to false\n");
}

/// Reports leaving a detached HEAD commit: either warns about orphaned commits that would become
/// unreachable from all refs + `new_commit`, or prints `Previous HEAD position was ...`.
fn report_leaving_detached_head(
    repo: &Repo,
    old_oid: &ObjectId,
    new_commit: Option<&ObjectId>,
    quiet: bool,
) {
    if quiet || new_commit == Some(old_oid) {
        return;
    }

    let mut walk = RevWalk::new(repo.odb());
    walk.push(*old_oid);
    if let Some(nc) = new_commit {
        walk.hide(*nc);
    }
    if let Ok(refs) = repo.refs().list("") {
        for entry in refs {
            if let Ok(Some(oid)) = repo.refs().resolve(entry.name().as_str()) {
                if let Ok(cid) = peel_to_commit(repo.odb(), &oid) {
                    walk.hide(cid);
                }
            }
        }
    }
    if let Ok(orphans) = walk.collect_all() {
        if !orphans.is_empty() {
            let n = orphans.len();
            let plural = if n == 1 { "" } else { "s" };
            eprintln!(
                "Warning: you are leaving {} commit{} behind, not connected to\nany of your branches:\n",
                n, plural
            );
            for oid in orphans.iter().take(4) {
                let short = abbrev_oid(repo.odb(), repo.config(), oid, None);
                let subj = commit_subject(repo.odb(), oid);
                eprintln!("  {} {}", short, subj);
            }
            if n > 4 {
                eprintln!(" ... and {} more.", n - 4);
            }
            let tip_short = abbrev_oid(repo.odb(), repo.config(), old_oid, None);
            let pronoun = if n == 1 { "it" } else { "them" };
            eprintln!(
                "\nIf you want to keep {} by creating a new branch, this may be a good time\nto do so with:\n\n git branch <new-branch-name> {}\n",
                pronoun, tip_short
            );
            return;
        }
    }

    eprintln!(
        "{}",
        format_detached_head_line(repo, "Previous HEAD position was", old_oid)
    );
}

fn count_ahead_behind(odb: &Odb, local: &ObjectId, upstream: &ObjectId) -> (usize, usize) {
    if local == upstream {
        return (0, 0);
    }
    let Ok(lc) = peel_to_commit(odb, local) else {
        return (0, 0);
    };
    let Ok(uc) = peel_to_commit(odb, upstream) else {
        return (0, 0);
    };
    let mut w_ahead = RevWalk::new(odb);
    let _ = w_ahead.push(lc);
    let _ = w_ahead.hide(uc);
    let ahead = w_ahead.collect_all().map(|v| v.len()).unwrap_or(0);

    let mut w_behind = RevWalk::new(odb);
    let _ = w_behind.push(uc);
    let _ = w_behind.hide(lc);
    let behind = w_behind.collect_all().map(|v| v.len()).unwrap_or(0);

    (ahead, behind)
}

/// Prints upstream ahead/behind tracking status to stdout when switching to a branch that has
/// `branch.<name>.remote` and `branch.<name>.merge` configured.
fn print_branch_tracking_info(
    repo: &Repo,
    branch_name: &str,
    local_oid: &ObjectId,
    quiet: bool,
) {
    if quiet {
        return;
    }
    let Some(remote) = repo.config().get(&format!("branch.{}.remote", branch_name)) else {
        return;
    };
    let Some(merge) = repo.config().get(&format!("branch.{}.merge", branch_name)) else {
        return;
    };

    let (tracking_ref, display_name) = if remote == "." {
        let full = if merge.starts_with("refs/") {
            merge.clone()
        } else {
            format!("refs/heads/{}", merge)
        };
        let short = full.strip_prefix("refs/heads/").unwrap_or(&full).to_string();
        (full, short)
    } else {
        let short_merge = merge.strip_prefix("refs/heads/").unwrap_or(&merge);
        let full = format!("refs/remotes/{}/{}", remote, short_merge);
        let display = format!("{}/{}", remote, short_merge);
        (full, display)
    };

    let advice_hints = config_bool(repo.config(), "advice.statushints", true);
    match repo.refs().resolve(&tracking_ref).ok().flatten() {
        None => {
            println!(
                "Your branch is based on '{}', but the upstream is gone.",
                display_name
            );
            if advice_hints {
                println!("  (use \"git branch --unset-upstream\" to fixup)");
            }
        }
        Some(up_oid) => {
            let (ahead, behind) = count_ahead_behind(repo.odb(), local_oid, &up_oid);
            match (ahead, behind) {
                (0, 0) => {
                    println!("Your branch is up to date with '{}'.", display_name);
                }
                (a, 0) => {
                    println!(
                        "Your branch is ahead of '{}' by {} commit{}.",
                        display_name,
                        a,
                        if a == 1 { "" } else { "s" }
                    );
                    if advice_hints {
                        println!("  (use \"git push\" to publish your local commits)");
                    }
                }
                (0, b) => {
                    println!(
                        "Your branch is behind '{}' by {} commit{}, and can be fast-forwarded.",
                        display_name,
                        b,
                        if b == 1 { "" } else { "s" }
                    );
                    if advice_hints {
                        println!("  (use \"git pull\" to update your local branch)");
                    }
                }
                (a, b) => {
                    println!(
                        "Your branch and '{}' have diverged,\nand have {} and {} different commits each, respectively.",
                        display_name, a, b
                    );
                    if advice_hints {
                        println!("  (use \"git pull\" to merge the remote branch into yours)");
                    }
                }
            }
        }
    }
}

/// Removes an empty reflog file left behind by an uncommitted `checkout -l --orphan <old>` when
/// switching away from that unborn branch.
fn cleanup_unborn_empty_reflog(repo: &Repo, old_head: &Head, new_refname: Option<&str>) {
    if let Head::Unborn { refname } = old_head {
        if new_refname == Some(refname.as_str()) {
            return;
        }
        let log_path = repo.paths().common_dir().join("logs").join(refname);
        if let Ok(meta) = fs::metadata(&log_path) {
            if meta.len() == 0 {
                let _ = fs::remove_file(&log_path);
            }
        }
    }
}

pub(crate) fn find_dwim_remote_branch(repo: &Repo, branch: &str) -> Option<(String, String, ObjectId)> {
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

pub(crate) fn setup_branch_tracking(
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
        if track == TrackMode::Auto && matches!(auto_lower.as_str(), "false" | "no" | "off" | "0")
        {
            return Ok(());
        }
        if let Some(rest) = full_remote.strip_prefix("refs/remotes/") {
            if let Some((remote, rem_branch)) = rest.split_once('/') {
                Config::set_in_file(
                    &cfg_path,
                    &format!("branch.{}.remote", new_branch),
                    remote,
                    true,
                )?;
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
                    Config::set_in_file(
                        &cfg_path,
                        &format!("branch.{}.remote", new_branch),
                        &r,
                        true,
                    )?;
                    Config::set_in_file(
                        &cfg_path,
                        &format!("branch.{}.merge", new_branch),
                        &m,
                        true,
                    )?;
                    if !quiet {
                        println!("branch '{}' set up to track '{}'.", new_branch, m);
                    }
                    return Ok(());
                }
            }
            Config::set_in_file(&cfg_path, &format!("branch.{}.remote", new_branch), ".", true)?;
            Config::set_in_file(
                &cfg_path,
                &format!("branch.{}.merge", new_branch),
                &local_ref,
                true,
            )?;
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
        let _ = fs::set_permissions(
            &dest,
            fs::Permissions::from_mode(if ours_mode == 0o100755 { 0o755 } else { 0o644 }),
        );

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
        return Err(CliError::fatal(
            "pathspec did not match any file(s) known to git",
        ));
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
    create_reflog: bool,
    track: TrackMode,
    guess: bool,
    ignore_other_worktrees: bool,
    conflict_style: ConflictStyle,
    quiet: bool,
    is_switch_cmd: bool,
) -> Result<i32, CliError> {
    let wt = repo.work_tree()?.to_path_buf();
    let mut index = read_or_empty_index(repo)?;
    let old_head = repo.refs().read_head().unwrap_or(Head::Unborn {
        refname: "refs/heads/main".to_string(),
    });
    let old_detached_oid = match &old_head {
        Head::Detached { id } if !id.is_null() && peel_to_commit(repo.odb(), id).is_ok() => {
            Some(*id)
        }
        _ => None,
    };
    let old_head_label = current_head_label(repo);
    let old_head_oid = read_head_commit_oid(repo)
        .ok()
        .flatten()
        .unwrap_or_else(ObjectId::null);
    let old_tree_id = read_head_tree_oid(repo).ok().flatten();
    // After `git clone --no-checkout`, `.git/index` does not exist yet even though HEAD points
    // to a commit; treat this initial checkout as starting from an empty tree so files materialize.
    let initial_checkout = !repo.index_path().exists() && index.entries().is_empty();
    let effective_old_tree_id = if initial_checkout { None } else { old_tree_id };

    // 1. Handle `--orphan <new-branch> [<start-point>]`
    if let Some(orphan_raw) = orphan_branch {
        let orphan_name =
            resolve_at_minus_syntax(repo, orphan_raw).unwrap_or_else(|| orphan_raw.to_string());
        if !RefName::is_valid_branch_name(&orphan_name) {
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
            let sp_oid = resolve_checkout_target_oid(repo, &sp_resolved).map_err(|_| {
                CliError::fatal(format!(
                    "'{}' is not a commit and a branch '{}' cannot be created from it",
                    sp, orphan_name
                ))
            })?;
            let target_tree = peel_to_tree(repo.odb(), &sp_oid)?;
            let co_opts = if force {
                CheckoutTreeOptions::forced()
            } else {
                CheckoutTreeOptions::safe()
            };
            checkout_tree_case_aware(
                repo,
                &mut index,
                effective_old_tree_id.as_ref(),
                &target_tree,
                &co_opts,
            )?;
            write_index(repo, &mut index)?;
        }
        cleanup_unborn_empty_reflog(repo, &old_head, Some(&full_ref));
        update_head(
            repo.paths(),
            &HeadTarget::Orphan(orphan_name.clone()),
            None,
        )?;
        if create_reflog {
            let log_path = repo.paths().common_dir().join("logs").join(&full_ref);
            if let Some(parent) = log_path.parent() {
                fs::create_dir_all(parent)?;
            }
            if !log_path.exists() {
                fs::write(&log_path, b"")?;
            }
        }
        if let Some(old_oid) = old_detached_oid {
            report_leaving_detached_head(repo, &old_oid, None, quiet);
        }
        if !quiet {
            eprintln!("Switched to a new branch '{}'", orphan_name);
        }
        return Ok(0);
    }

    // 2. Handle `-b`/`-B` (or `switch -c`/`-C`)
    if let Some(new_branch_raw) = create_branch {
        let new_branch = resolve_at_minus_syntax(repo, new_branch_raw)
            .unwrap_or_else(|| new_branch_raw.to_string());
        if !RefName::is_valid_branch_name(&new_branch) {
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
            check_branch_checked_out_elsewhere(repo, &new_branch)?;
        }

        let sp_resolved = target_arg
            .map(|s| resolve_at_minus_syntax(repo, s).unwrap_or_else(|| s.to_string()));
        if sp_resolved.is_none() && read_head_commit_oid(repo)?.is_none() {
            if already_exists {
                return Err(CliError::fatal("You are on a branch yet to be born"));
            }
            cleanup_unborn_empty_reflog(repo, &old_head, Some(&full_ref));
            update_head(
                repo.paths(),
                &HeadTarget::Orphan(new_branch.clone()),
                None,
            )?;
            if create_reflog {
                let log_path = repo.paths().common_dir().join("logs").join(&full_ref);
                if let Some(parent) = log_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                if !log_path.exists() {
                    fs::write(&log_path, b"")?;
                }
            }
            if !quiet {
                eprintln!("Switched to a new branch '{}'", new_branch);
            }
            return Ok(0);
        }
        let start_oid = match sp_resolved.as_deref() {
            Some(sp) => {
                let raw = resolve_checkout_target_oid(repo, sp).map_err(|_| {
                    CliError::fatal(format!(
                        "'{}' is not a commit and a branch '{}' cannot be created from it",
                        target_arg.unwrap_or(sp),
                        new_branch
                    ))
                })?;
                peel_to_commit(repo.odb(), &raw).map_err(|_| {
                    CliError::fatal(format!(
                        "'{}' is not a commit and a branch '{}' cannot be created from it",
                        target_arg.unwrap_or(sp),
                        new_branch
                    ))
                })?
            }
            None => read_head_commit_oid(repo)?
                .ok_or_else(|| CliError::fatal("You are on a branch yet to be born"))?,
        };
        let target_tree = peel_to_tree(repo.odb(), &start_oid)?;

        if merge_local && !force {
            checkout_tree_with_merge(
                repo,
                &mut index,
                effective_old_tree_id.as_ref(),
                &target_tree,
                &new_branch,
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
                effective_old_tree_id.as_ref(),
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
        let old_branch_oid = repo
            .refs()
            .resolve(&full_ref)?
            .unwrap_or_else(ObjectId::null);
        let expected = if force_create_branch {
            None
        } else {
            Some(ObjectId::null())
        };
        let who = resolve_reflog_signature(repo);
        cleanup_unborn_empty_reflog(repo, &old_head, Some(&full_ref));
        repo.refs()
            .update(&branch_ref, &start_oid, expected.as_ref(), None)?;
        if should_log_ref(repo, &full_ref, create_reflog) {
            repo.refs().append_reflog(
                &full_ref,
                &old_branch_oid,
                &start_oid,
                &who,
                &branch_log_msg,
            )?;
        }
        let head_log_msg = format!("checkout: moving from {} to {}", old_head_label, new_branch);
        update_head(repo.paths(), &HeadTarget::Branch(new_branch.clone()), None)?;
        if should_log_ref(repo, "HEAD", false) {
            repo.refs()
                .append_reflog("HEAD", &old_head_oid, &start_oid, &who, &head_log_msg)?;
        }
        if let Some(old_oid) = old_detached_oid {
            report_leaving_detached_head(repo, &old_oid, Some(&start_oid), quiet);
        }
        setup_branch_tracking(repo, &new_branch, sp_resolved.as_deref(), track, quiet)?;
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
                let head_oid = read_head_commit_oid(repo)?
                    .ok_or_else(|| CliError::fatal("You are on a branch yet to be born"))?;
                let target_tree = peel_to_tree(repo.odb(), &head_oid)?;
                checkout_tree_case_aware(
                    repo,
                    &mut index,
                    effective_old_tree_id.as_ref(),
                    &target_tree,
                    &CheckoutTreeOptions::forced(),
                )?;
                write_index(repo, &mut index)?;
                return Ok(0);
            } else {
                // Bare `git checkout`: fails if HEAD is unborn (`t2015.6`), otherwise succeeds.
                if read_head_commit_oid(repo)?.is_none() {
                    return Err(CliError::fatal("You are on a branch yet to be born"));
                }
                return Ok(0);
            }
        }
    };

    let resolved_target = if raw_target == "-" || raw_target.starts_with("@{-") {
        resolve_at_minus_syntax(repo, raw_target)
            .ok_or_else(|| CliError::fatal(format!("invalid reference: {}", raw_target)))?
    } else {
        raw_target.to_string()
    };

    let local_branch_ref = format!("refs/heads/{}", resolved_target);
    let is_local_branch = !detach && repo.refs().resolve(&local_branch_ref)?.is_some();

    if is_local_branch {
        if !ignore_other_worktrees {
            check_branch_checked_out_elsewhere(repo, &resolved_target)?;
        }
        if is_ambiguous_short_ref(repo, &resolved_target) {
            eprintln!("warning: refname '{}' is ambiguous.", resolved_target);
        }
        let target_oid = repo.refs().resolve(&local_branch_ref)?.unwrap();
        let target_tree = peel_to_tree(repo.odb(), &target_oid)?;
        let already_on = matches!(
            &old_head,
            Head::Attached { refname, .. } if refname == &local_branch_ref
        );

        if merge_local && !force {
            checkout_tree_with_merge(
                repo,
                &mut index,
                effective_old_tree_id.as_ref(),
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
                effective_old_tree_id.as_ref(),
                &target_tree,
                &co_opts,
            )?;
        }
        write_index(repo, &mut index)?;

        if !already_on {
            cleanup_unborn_empty_reflog(repo, &old_head, Some(&local_branch_ref));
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
            if let Some(old_oid) = old_detached_oid {
                report_leaving_detached_head(repo, &old_oid, Some(&target_oid), quiet);
            }
        }
        if !quiet {
            if already_on {
                eprintln!("Already on '{}'", resolved_target);
            } else {
                eprintln!("Switched to branch '{}'", resolved_target);
            }
            print_branch_tracking_info(repo, &resolved_target, &target_oid, quiet);
        }
        return Ok(0);
    }

    // Check DWIM remote tracking branch if not detached and `--guess` enabled.
    let mut dwim_hit = None;
    if !detach && guess && resolve_checkout_target_oid(repo, &resolved_target).is_err() {
        dwim_hit = find_dwim_remote_branch(repo, &resolved_target);
    }
    if let Some((remote, rem_branch, rem_oid)) = dwim_hit {
        let target_commit = peel_to_commit(repo.odb(), &rem_oid)?;
        let target_tree = peel_to_tree(repo.odb(), &target_commit)?;
        if merge_local && !force {
            checkout_tree_with_merge(
                repo,
                &mut index,
                effective_old_tree_id.as_ref(),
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
                effective_old_tree_id.as_ref(),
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
        cleanup_unborn_empty_reflog(repo, &old_head, Some(&branch_full));
        repo.refs()
            .update(&branch_ref, &target_commit, Some(&ObjectId::null()), None)?;
        if should_log_ref(repo, &branch_full, create_reflog) {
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
        if let Some(old_oid) = old_detached_oid {
            report_leaving_detached_head(repo, &old_oid, Some(&target_commit), quiet);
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

    let raw_oid = resolve_checkout_target_oid(repo, &resolved_target)
        .map_err(|_| CliError::fatal(format!("invalid reference: {}", resolved_target)))?;
    let target_commit = peel_to_commit(repo.odb(), &raw_oid)?;
    let target_tree = peel_to_tree(repo.odb(), &target_commit)?;

    if merge_local && !force {
        checkout_tree_with_merge(
            repo,
            &mut index,
            effective_old_tree_id.as_ref(),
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
            effective_old_tree_id.as_ref(),
            &target_tree,
            &co_opts,
        )?;
    }
    write_index(repo, &mut index)?;

    cleanup_unborn_empty_reflog(repo, &old_head, None);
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
        if let Some(old_oid) = old_detached_oid {
            report_leaving_detached_head(repo, &old_oid, Some(&target_commit), quiet);
        } else if !detach && config_bool(repo.config(), "advice.detachedhead", true) {
            print_detached_head_advice(raw_target);
        }
        eprintln!(
            "{}",
            format_detached_head_line(repo, "HEAD is now at", &target_commit)
        );
    }
    Ok(0)
}

// ============================================================================
// `git checkout`
// ============================================================================

pub(crate) fn cmd_checkout(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut create_branch: Option<String> = None;
    let mut force_create_branch = false;
    let mut orphan_branch: Option<String> = None;
    let mut detach = false;
    let mut force = false;
    let mut merge_flag = false;
    let mut create_reflog = false;
    let mut ours = false;
    let mut theirs = false;
    let mut conflict_style_arg: Option<String> = None;
    let mut track = TrackMode::Auto;
    let mut track_explicit = false;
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
            "-l" => create_reflog = true,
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
            "-t" | "--track" | "--track=direct" => {
                track = TrackMode::Direct;
                track_explicit = true;
            }
            "--track=inherit" => {
                track = TrackMode::Inherit;
                track_explicit = true;
            }
            "--no-track" => track = TrackMode::None,
            "--guess" => guess_explicit = Some(true),
            "--no-guess" => guess_explicit = Some(false),
            "--overlay" => overlay_explicit = Some(true),
            "--no-overlay" => overlay_explicit = Some(false),
            "--ignore-other-worktrees" => ignore_other_worktrees = true,
            "--ignore-skip-worktree-bits" => ignore_skip_worktree_bits = true,
            "--no-ignore-skip-worktree-bits" => ignore_skip_worktree_bits = false,
            "-q" | "--quiet" => quiet = true,
            "--recurse-submodules" | "--no-recurse-submodules" | "--progress" | "--no-progress" => {
            }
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
                        't' => {
                            track = TrackMode::Direct;
                            track_explicit = true;
                        }
                        'd' => detach = true,
                        'l' => create_reflog = true,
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
        return Err(CliError::usage(
            "--ours and --theirs cannot be used together",
        ));
    }
    if create_branch.is_some() && orphan_branch.is_some() {
        return Err(CliError::fatal(
            "options '-b/-B' and '--orphan' cannot be used together",
        ));
    }
    if create_branch.is_some() && detach {
        return Err(CliError::fatal(
            "options '-b/-B' and '--detach' cannot be used together",
        ));
    }
    if orphan_branch.is_some() && detach {
        return Err(CliError::fatal(
            "options '--orphan' and '--detach' cannot be used together",
        ));
    }
    if orphan_branch.is_some() && track_explicit {
        return Err(CliError::fatal(
            "options '--orphan' and '--track' cannot be used together",
        ));
    }
    if pathspec_file_nul && pathspec_from_file.is_none() {
        return Err(CliError::usage(
            "the option '--pathspec-file-nul' requires '--pathspec-from-file'",
        ));
    }

    let repo = Repo::open(opts)?;
    let _ = repo.work_tree()?;
    let conflict_style = resolve_conflict_style(repo.config(), conflict_style_arg.as_deref())?;
    let guess =
        guess_explicit.unwrap_or_else(|| config_bool(repo.config(), "checkout.guess", true));
    let overlay = overlay_explicit.unwrap_or(true);

    // Reject multiple references before `--` (`t2010.10`).
    if saw_dd && before_dd.len() > 1 {
        return Err(CliError::fatal(format!(
            "only one reference expected, {} given.",
            before_dd.len()
        )));
    }

    // Determine whether this is path-checkout mode vs branch-switch mode.
    // Note: `git checkout <ref> --` (with no paths after `--`) is branch switching (`t2010.3`).
    let explicit_branch_op = create_branch.is_some() || orphan_branch.is_some() || detach;
    let is_path_mode = !after_dd_paths.is_empty()
        || ours
        || theirs
        || pathspec_from_file.is_some()
        || overlay_explicit.is_some();

    if explicit_branch_op && is_path_mode {
        if let Some(branch) = create_branch.as_deref().or(orphan_branch.as_deref()) {
            return Err(CliError::fatal(format!(
                "Cannot update paths and switch to branch '{}' at the same time.",
                branch
            )));
        }
        return Err(CliError::fatal(
            "'--detach' cannot be used with updating paths",
        ));
    }

    if is_path_mode {
        let tree_ish = if before_dd.len() == 1 {
            Some(before_dd[0].as_str())
        } else if before_dd.len() > 1 {
            return Err(CliError::fatal(format!(
                "only one reference expected, {} given.",
                before_dd.len()
            )));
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
            if let Some(branch) = create_branch.as_deref().or(orphan_branch.as_deref()) {
                return Err(CliError::fatal(format!(
                    "Cannot update paths and switch to branch '{}' at the same time.",
                    branch
                )));
            }
            return Err(CliError::fatal(format!(
                "only one reference expected, {} given.",
                before_dd.len()
            )));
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
            create_reflog,
            track,
            guess,
            ignore_other_worktrees,
            conflict_style,
            quiet,
            false,
        );
    }

    // Explicit `--` with no paths after it (`git checkout [<ref>] --`): always branch switch.
    if saw_dd {
        return perform_branch_switch(
            &repo,
            before_dd.first().map(String::as_str),
            None,
            false,
            None,
            false,
            force,
            merge_flag,
            create_reflog,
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
            create_reflog,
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
            || repo
                .refs()
                .resolve(&format!("refs/heads/{}", arg))?
                .is_some()
            || resolve_checkout_target_oid(&repo, arg).is_ok()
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
                create_reflog,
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

    // Multiple positional args without `--`: check if first arg is a tree-ish and check ambiguity
    // against files in the current worktree directory (`t2010.7`, `t2010.8`).
    let first = &before_dd[0];
    let first_is_treeish = resolve_rev(&repo, first)
        .ok()
        .and_then(|oid| peel_to_tree(repo.odb(), &oid).ok())
        .is_some();
    if first_is_treeish {
        if arg_exists_in_worktree(&repo, first) {
            return Err(CliError::fatal(format!(
                "ambiguous argument '{}': both revision and filename\n\
                 Use '--' to separate paths from revisions, like this:\n\
                 'git <command> [<revision>...] -- [<file>...]'",
                first
            )));
        }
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

// ============================================================================
// `git switch`
// ============================================================================

pub(crate) fn cmd_switch(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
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
            "--recurse-submodules" | "--no-recurse-submodules" | "--progress" | "--no-progress" => {
            }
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
        return Err(CliError::usage(
            "options '-c/-C' and '--orphan' cannot be used together",
        ));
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
    let guess =
        guess_explicit.unwrap_or_else(|| config_bool(repo.config(), "checkout.guess", true));

    perform_branch_switch(
        &repo,
        positionals.first().map(String::as_str),
        create_branch.as_deref(),
        force_create_branch,
        orphan_branch.as_deref(),
        detach,
        force,
        merge_flag,
        false,
        track,
        guess,
        ignore_other_worktrees,
        conflict_style,
        quiet,
        true,
    )
}

// ============================================================================
// `git restore`
// ============================================================================

pub(crate) fn cmd_restore(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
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
            "--recurse-submodules" | "--no-recurse-submodules" | "--progress" | "--no-progress" => {
            }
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
        return Err(CliError::usage(
            "--ours and --theirs cannot be used together",
        ));
    }
    if pathspec_file_nul && pathspec_from_file.is_none() {
        return Err(CliError::usage(
            "the option '--pathspec-file-nul' requires '--pathspec-from-file'",
        ));
    }
    if positionals.is_empty() && pathspec_from_file.is_none() {
        return Err(CliError::fatal("you must specify path(s) to restore"));
    }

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
