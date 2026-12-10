//! Checkout, switch, and restore porcelain subcommands (`git checkout`, `git switch`, `git restore`).

use crate::cli_util::{
    abbrev_oid, build_pathspec, checkout_tree_case_aware, clean_crlf_for_checkin,
    config_has_clean_filter, core_ignorecase, load_worktree_attrs_for_filter, peel_to_commit,
    peel_to_tree, resolve_reflog_signature, resolve_rev, resolve_rev_with_index, should_log_ref,
    worktree_file_matches_oid_after_clean, CliError,
};
use crate::cmd::apply_ws::{convert_git_to_worktree, convert_worktree_to_git};
use crate::cmd::index::{clear_reuc_extension, unresolve_paths_from_reuc};
use crate::cmd::merge::write_tree_from_leaves;
use crate::cmd::merge_driver::{configured_external_driver, run_external_merge_driver};
use crate::cmd::merge_ort::{
    load_merged_tree_attrs, renormalize_trees_for_merge, RenormalizedBlobMap,
};
use crate::cmd::pathspec::load_repo_attributes_for_pathspec;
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
use rgit_merge_rebase::{
    merge_blobs, merge_trees, resolve_blob_merge_attrs, BlobMergeOptions, ConflictStyle,
    MergeOptions,
};
use rgit_object::{hash_object, FileMode, ObjectId, ObjectKind};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, Head, IgnoreStack, MatchResult, Pathspec, RefName, RefValue};
use rgit_revwalk_diff::{merge_base_all, IndexView, RevWalk};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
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
    let lhs_raw_oid = crate::cmd::rev_parse::resolve_rev_extended(repo, None, &lhs_str)?;
    let rhs_raw_oid = crate::cmd::rev_parse::resolve_rev_extended(repo, None, &rhs_str)?;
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
/// as well as normal revisions (including `@{-N}`, `@{u}`, and `@{push}`).
fn resolve_checkout_target_oid(repo: &Repo, spec: &str) -> Result<ObjectId, CliError> {
    if let Some(mb) = resolve_merge_base_syntax(repo, spec)? {
        return Ok(mb);
    }
    crate::cmd::rev_parse::resolve_rev_extended(repo, None, spec)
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

/// Returns `true` if `arg` (relative to cwd) matches any entry or directory prefix in the index.
fn arg_exists_in_index(repo: &Repo, arg: &str) -> bool {
    if arg.is_empty() {
        return false;
    }
    let Ok(rel) = repo.rel_path(arg) else {
        return false;
    };
    let rel_bytes = rel.as_bytes();
    let Ok(index) = read_or_empty_index(repo) else {
        return false;
    };
    for e in index.entries() {
        let p = e.path();
        if p == rel_bytes
            || (p.len() > rel_bytes.len()
                && p.starts_with(rel_bytes)
                && p[rel_bytes.len()] == b'/')
        {
            return true;
        }
    }
    false
}

/// Translates `rgit_index_worktree` `ProtectedPath` overwrite errors into upstream Git's
/// `"Your local changes to the following files would be overwritten by checkout:"` diagnostic.
fn format_checkout_overwrite_error(err: CliError) -> CliError {
    if let Some(rest) = err.message.strip_prefix("refusing to touch protected path: ") {
        if let Some(after) = rest.strip_prefix("local changes to '") {
            if let Some((path, _)) = after.split_once("' would be overwritten") {
                return CliError::fail(format!(
                    "error: Your local changes to the following files would be overwritten by checkout:\n\
                     \t{}\n\
                     Please commit your changes or stash them before you switch branches.\n\
                     Aborting",
                    path
                ));
            }
        }
        if !rest.contains("overwritten") {
            return CliError::fail(format!(
                "error: Your local changes to the following files would be overwritten by checkout:\n\
                 \t{}\n\
                 Please commit your changes or stash them before you switch branches.\n\
                 Aborting",
                rest
            ));
        }
    }
    err
}

/// Fast stat-cache- and racy-Git-aware check whether an index stage-0 entry is modified in the
/// working tree, avoiding file reads on clean non-racy entries.
fn is_index_entry_modified_fast(
    index: &Index,
    entry: &IndexEntry,
    wt: &Path,
) -> Result<bool, CliError> {
    if entry.flags().skip_worktree() || entry.flags().assume_unchanged() {
        return Ok(false);
    }
    let fs_path = join_wt(wt, entry.path());
    let meta = match fs::symlink_metadata(&fs_path) {
        Ok(m) => m,
        Err(_) => return Ok(true),
    };
    if entry.mode() == 0o160000 {
        return Ok(!meta.is_dir());
    }
    if meta.is_dir() {
        return Ok(true);
    }
    let disk_stat = StatData::from_metadata(&meta);
    if !entry.stat().is_zero()
        && !index.is_entry_racy(entry)
        && entry.stat().matches(&disk_stat)
    {
        return Ok(false);
    }
    is_index_entry_modified_in_wt(entry, wt)
}

/// Prints Git's `diff-index --name-status HEAD` summary of local changes carried across a branch
/// switch (`M\t<path>`, `A\t<path>`, `D\t<path>`, `U\t<path>`).
fn show_local_changes(
    repo: &Repo,
    index: &Index,
    target_tree_id: &ObjectId,
    quiet: bool,
) -> Result<(), CliError> {
    if quiet {
        return Ok(());
    }
    let wt = repo.work_tree()?;
    let target_map = flatten_tree(repo.odb(), target_tree_id)?;
    let mut index_stage0: BTreeMap<Vec<u8>, &IndexEntry> = BTreeMap::new();
    let mut unmerged: BTreeSet<Vec<u8>> = BTreeSet::new();
    for e in index.entries() {
        if e.stage() == 0 {
            index_stage0.insert(e.path().to_vec(), e);
        } else {
            unmerged.insert(e.path().to_vec());
        }
    }
    let mut all_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    for k in target_map.keys() {
        all_paths.insert(k.clone());
    }
    for k in index_stage0.keys() {
        all_paths.insert(k.clone());
    }
    for k in &unmerged {
        all_paths.insert(k.clone());
    }
    for path in all_paths {
        let disp = String::from_utf8_lossy(&path);
        if unmerged.contains(&path) {
            println!("U\t{}", disp);
            continue;
        }
        match (target_map.get(&path), index_stage0.get(&path)) {
            (None, Some(ie)) => {
                // Staged addition (not in HEAD tree).
                let fs_path = join_wt(wt, &path);
                if ie.flags().skip_worktree() || fs::symlink_metadata(&fs_path).is_ok() {
                    println!("A\t{}", disp);
                }
            }
            (Some(_), None) => {
                // Staged deletion (in HEAD tree, removed from index).
                println!("D\t{}", disp);
            }
            (Some((tm, toid)), Some(ie)) => {
                if ie.flags().skip_worktree() || ie.flags().assume_unchanged() {
                    if ie.mode() != *tm || ie.id() != toid {
                        println!("M\t{}", disp);
                    }
                    continue;
                }
                let fs_path = join_wt(wt, &path);
                if fs::symlink_metadata(&fs_path).is_err() {
                    println!("D\t{}", disp);
                } else if ie.mode() != *tm || ie.id() != toid {
                    println!("M\t{}", disp);
                } else if is_index_entry_modified_fast(index, ie, wt)? {
                    println!("M\t{}", disp);
                }
            }
            (None, None) => {}
        }
    }
    Ok(())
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

/// Resolves `branch.<name>.remote` + `branch.<name>.merge` through configured `remote.<r>.fetch`
/// refspecs into `(full_tracking_ref, short_display_name)`.
pub(crate) fn resolve_branch_upstream_tracking_ref(
    config: &Config,
    branch_name: &str,
) -> Option<(String, String)> {
    let remote = config.get(&format!("branch.{}.remote", branch_name))?;
    let merge = config.get(&format!("branch.{}.merge", branch_name))?;
    if remote == "." {
        let full = if merge.starts_with("refs/") {
            merge
        } else {
            format!("refs/heads/{}", merge)
        };
        let short = full.strip_prefix("refs/heads/").unwrap_or(&full).to_string();
        Some((full, short))
    } else {
        let full_src = if merge.starts_with("refs/") {
            merge
        } else {
            format!("refs/heads/{}", merge)
        };
        let mapped = map_remote_ref_via_fetch_specs(config, &remote, &full_src);
        let short_merge = full_src.strip_prefix("refs/heads/").unwrap_or(&full_src);
        let full = mapped.unwrap_or_else(|| format!("refs/remotes/{}/{}", remote, short_merge));
        let display = full
            .strip_prefix("refs/remotes/")
            .or_else(|| full.strip_prefix("refs/"))
            .unwrap_or(&full)
            .to_string();
        Some((full, display))
    }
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
    let Some((tracking_ref, display_name)) =
        resolve_branch_upstream_tracking_ref(repo.config(), branch_name)
    else {
        return;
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

// ============================================================================
// Refspec-aware DWIM remote-branch resolver & unified branch tracking engine
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DwimMatch {
    pub remote: String,
    pub remote_branch: String,
    pub tracking_ref: String,
    pub oid: ObjectId,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DwimResolution {
    None,
    Unique(DwimMatch),
    Ambiguous(Vec<DwimMatch>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StartPointKind {
    RemoteTracking {
        remote: String,
        remote_branch: String,
        full_ref: String,
    },
    LocalBranch {
        branch_name: String,
        full_ref: String,
    },
    Ambiguous,
    NonBranch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AutoSetupMerge {
    False,
    True,
    Always,
    Inherit,
    Simple,
}

impl AutoSetupMerge {
    fn from_config(config: &Config) -> Self {
        let raw = config
            .get("branch.autosetupmerge")
            .unwrap_or_else(|| "true".to_string());
        match raw.trim().to_ascii_lowercase().as_str() {
            "false" | "no" | "off" | "0" => Self::False,
            "always" => Self::Always,
            "inherit" => Self::Inherit,
            "simple" => Self::Simple,
            _ => Self::True,
        }
    }
}

/// Checks whether a negative refspec pattern (without leading `^`) matches `refname`.
fn matches_negative_refspec(pattern: &str, refname: &str) -> bool {
    let pat = pattern.trim();
    if pat.is_empty() {
        return false;
    }
    if let Some((pre, suf)) = pat.split_once('*') {
        if suf.contains('*') {
            return false;
        }
        refname.len() >= pre.len() + suf.len()
            && refname.starts_with(pre)
            && refname.ends_with(suf)
    } else {
        refname == pat
    }
}

/// Splits a positive `src:dst` fetch refspec (stripping an optional leading `+`).
/// Returns `None` for negative (`^...`), malformed, or multi-wildcard specs.
fn split_positive_refspec(spec: &str) -> Option<(&str, &str)> {
    let s = spec.trim();
    if s.is_empty() || s.starts_with('^') {
        return None;
    }
    let s = s.strip_prefix('+').unwrap_or(s);
    let (src, dst) = s.split_once(':')?;
    if src.is_empty() || dst.is_empty() {
        return None;
    }
    Some((src, dst))
}

/// Maps a remote-side `src_ref` (e.g. `refs/heads/foo`) to its local tracking ref using a single
/// fetch refspec (e.g. `+refs/heads/*:refs/remotes/other_b/*` -> `refs/remotes/other_b/foo`).
pub(crate) fn map_refspec_forward(spec: &str, src_ref: &str) -> Option<String> {
    let (src, dst) = split_positive_refspec(spec)?;
    match (src.split_once('*'), dst.split_once('*')) {
        (Some((sp, ss)), Some((dp, ds))) => {
            if ss.contains('*') || ds.contains('*') {
                return None;
            }
            if src_ref.len() >= sp.len() + ss.len()
                && src_ref.starts_with(sp)
                && src_ref.ends_with(ss)
            {
                let mid = &src_ref[sp.len()..src_ref.len() - ss.len()];
                Some(format!("{}{}{}", dp, mid, ds))
            } else {
                None
            }
        }
        (None, None) => {
            if src_ref == src {
                Some(dst.to_string())
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Reverse-maps a local tracking ref `dst_ref` (e.g. `refs/remotes/other_b/foo` or
/// `refs/repo_d/eggs`) back to its remote-side source ref (e.g. `refs/heads/foo`).
pub(crate) fn map_refspec_reverse(spec: &str, dst_ref: &str) -> Option<String> {
    let (src, dst) = split_positive_refspec(spec)?;
    match (src.split_once('*'), dst.split_once('*')) {
        (Some((sp, ss)), Some((dp, ds))) => {
            if ss.contains('*') || ds.contains('*') {
                return None;
            }
            if dst_ref.len() >= dp.len() + ds.len()
                && dst_ref.starts_with(dp)
                && dst_ref.ends_with(ds)
            {
                let mid = &dst_ref[dp.len()..dst_ref.len() - ds.len()];
                Some(format!("{}{}{}", sp, mid, ss))
            } else {
                None
            }
        }
        (None, None) => {
            if dst_ref == dst {
                Some(src.to_string())
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Returns the effective `remote.<remote>.fetch` refspecs, honoring Git's empty-value reset rule.
fn effective_fetch_specs(config: &Config, remote: &str) -> Vec<String> {
    let mut specs = Vec::new();
    for val in config.get_all(&format!("remote.{}.fetch", remote)) {
        if val.is_empty() {
            specs.clear();
        } else {
            specs.push(val);
        }
    }
    specs
}

/// Maps `src_ref` through `remote.<remote>.fetch`, honoring negative `^...` exclusions.
fn map_remote_ref_via_fetch_specs(config: &Config, remote: &str, src_ref: &str) -> Option<String> {
    let specs = effective_fetch_specs(config, remote);
    if specs.is_empty() {
        return None;
    }
    for spec in &specs {
        if let Some(neg) = spec.trim().strip_prefix('^') {
            if matches_negative_refspec(neg, src_ref) {
                return None;
            }
        }
    }
    for spec in &specs {
        if let Some(dst) = map_refspec_forward(spec, src_ref) {
            return Some(dst);
        }
    }
    None
}

/// Resolves a short branch name `<branch>` against remote-tracking refs using configured
/// `remote.<name>.fetch` refspecs (plus fallback `refs/remotes/<r>/<branch>` for unconfigured
/// remotes without double-counting claimed refs) and `checkout.defaultRemote` tie-breaking.
pub(crate) fn resolve_dwim_remote_branch(repo: &Repo, branch: &str) -> DwimResolution {
    if branch.is_empty() || branch == "HEAD" {
        return DwimResolution::None;
    }
    let src_ref = format!("refs/heads/{}", branch);
    let config = repo.config();

    let mut matches: Vec<DwimMatch> = Vec::new();
    let mut claimed_refs: BTreeSet<String> = BTreeSet::new();
    let mut configured_with_fetch: BTreeSet<String> = BTreeSet::new();

    for remote in config.subsections("remote") {
        let specs = effective_fetch_specs(config, &remote);
        if specs.is_empty() {
            continue;
        }
        configured_with_fetch.insert(remote.clone());

        let excluded = specs.iter().any(|s| {
            s.trim()
                .strip_prefix('^')
                .is_some_and(|neg| matches_negative_refspec(neg, &src_ref))
        });
        if excluded {
            continue;
        }

        let mut matched_remote = false;
        for spec in &specs {
            if let Some(dst_ref) = map_refspec_forward(spec, &src_ref) {
                claimed_refs.insert(dst_ref.clone());
                if !matched_remote {
                    if let Ok(Some(oid)) = repo.refs().resolve(&dst_ref) {
                        matches.push(DwimMatch {
                            remote: remote.clone(),
                            remote_branch: branch.to_string(),
                            tracking_ref: dst_ref,
                            oid,
                        });
                        matched_remote = true;
                    }
                }
            }
        }
    }

    // Fallback scan over `refs/remotes/` for remotes without explicit `remote.<name>.fetch`.
    if let Ok(refs) = repo.refs().list("refs/remotes/") {
        for entry in refs {
            let full = entry.name().as_str();
            if claimed_refs.contains(full) {
                continue;
            }
            let Some(rest) = full.strip_prefix("refs/remotes/") else {
                continue;
            };
            let Some((remote, rem_branch)) = rest.split_once('/') else {
                continue;
            };
            if rem_branch == "HEAD" || rem_branch != branch {
                continue;
            }
            if configured_with_fetch.contains(remote) {
                continue;
            }
            if let Ok(Some(oid)) = repo.refs().resolve(full) {
                claimed_refs.insert(full.to_string());
                matches.push(DwimMatch {
                    remote: remote.to_string(),
                    remote_branch: rem_branch.to_string(),
                    tracking_ref: full.to_string(),
                    oid,
                });
            }
        }
    }

    match matches.len() {
        0 => DwimResolution::None,
        1 => DwimResolution::Unique(matches.remove(0)),
        _ => {
            if let Some(default_remote) = config.get("checkout.defaultremote") {
                if !default_remote.is_empty() {
                    let mut filtered: Vec<DwimMatch> = matches
                        .iter()
                        .filter(|m| m.remote == default_remote)
                        .cloned()
                        .collect();
                    if filtered.len() == 1 {
                        return DwimResolution::Unique(filtered.remove(0));
                    }
                }
            }
            DwimResolution::Ambiguous(matches)
        }
    }
}

fn emit_dwim_ambiguous_error(
    repo: &Repo,
    arg: &str,
    count: usize,
    is_switch_cmd: bool,
) -> CliError {
    if config_bool(repo.config(), "advice.checkoutambiguousremotebranchname", true) {
        let cmd = if is_switch_cmd { "switch" } else { "checkout" };
        eprintln!(
            "hint: If you meant to check out a remote tracking branch on, e.g. 'origin',\n\
             hint: you can do so by fully qualifying the name with the --track option:\n\
             hint:\n\
             hint:     git {} --track origin/<name>\n\
             hint:\n\
             hint: If you'd like to always have checkouts of an ambiguous <name> prefer\n\
             hint: one remote, e.g. the 'origin' remote, consider setting\n\
             hint: checkout.defaultRemote=origin in your config.",
            cmd
        );
    }
    CliError::fatal(format!(
        "'{}' matched multiple ({}) remote tracking branches",
        arg, count
    ))
}

/// Resolves a tracking reference specification (`refs/...`, `remotes/<r>/<b>`, `<r>/<b>`, or an
/// unconventional fetch destination such as `refs/repo_d/eggs`) into
/// `(remote_name, remote_branch, full_tracking_ref)`.
pub(crate) fn resolve_tracking_ref_source(
    repo: &Repo,
    spec: &str,
) -> Option<(String, String, String)> {
    if spec.is_empty() {
        return None;
    }
    let candidates: Vec<String> = if spec.starts_with("refs/") {
        vec![spec.to_string()]
    } else {
        vec![
            format!("refs/remotes/{}", spec),
            format!("refs/remotes/{}/HEAD", spec),
            format!("refs/{}", spec),
        ]
    };

    let config = repo.config();
    for cand in candidates {
        // Dereference symbolic refs (e.g. `refs/remotes/origin/HEAD` -> `refs/remotes/origin/main`).
        let mut full_ref = cand;
        for _ in 0..10 {
            match repo.refs().read(&full_ref).ok().flatten() {
                Some(RefValue::Symbolic(target)) => full_ref = target,
                _ => break,
            }
        }
        if repo.refs().resolve(&full_ref).ok().flatten().is_none() {
            continue;
        }
        // 1. Reverse-lookup through configured `remote.<r>.fetch` refspecs.
        for remote in config.subsections("remote") {
            let specs = effective_fetch_specs(config, &remote);
            for fs in &specs {
                if let Some(src_ref) = map_refspec_reverse(fs, &full_ref) {
                    let excluded = specs.iter().any(|s| {
                        s.trim()
                            .strip_prefix('^')
                            .is_some_and(|neg| matches_negative_refspec(neg, &src_ref))
                    });
                    if excluded {
                        continue;
                    }
                    if let Some(rem_branch) = src_ref.strip_prefix("refs/heads/") {
                        if !rem_branch.is_empty() {
                            return Some((remote, rem_branch.to_string(), full_ref));
                        }
                    }
                }
            }
        }
        // 2. Fallback for standard `refs/remotes/<remote>/<branch>` refs.
        if let Some(rest) = full_ref.strip_prefix("refs/remotes/") {
            if let Some((remote, rem_branch)) = rest.split_once('/') {
                if !remote.is_empty() && !rem_branch.is_empty() && rem_branch != "HEAD" {
                    return Some((remote.to_string(), rem_branch.to_string(), full_ref));
                }
            }
        }
    }
    None
}

/// Classifies a branch-creation start point (or implicit `HEAD` when `None`) for tracking setup
/// and pre-mutation `--track` validation.
pub(crate) fn classify_start_point(repo: &Repo, start_point: Option<&str>) -> StartPointKind {
    let raw = match start_point {
        None | Some("HEAD") | Some("@") => {
            return match repo.refs().read_head() {
                Ok(Head::Attached { refname, .. }) => {
                    if let Some(br) = refname.strip_prefix("refs/heads/") {
                        StartPointKind::LocalBranch {
                            branch_name: br.to_string(),
                            full_ref: refname,
                        }
                    } else {
                        StartPointKind::NonBranch
                    }
                }
                _ => StartPointKind::NonBranch,
            };
        }
        Some(s) => s,
    };

    let expanded_owned = match crate::cmd::rev_parse::try_expand_at_shorthand(repo, raw) {
        Ok(Some((full_ref, tail))) if tail.is_empty() => Some(full_ref),
        _ => None,
    };
    let raw = expanded_owned.as_deref().unwrap_or(raw);

    if is_ambiguous_short_ref(repo, raw) {
        return StartPointKind::Ambiguous;
    }

    if let Some((remote, remote_branch, full_ref)) = resolve_tracking_ref_source(repo, raw) {
        return StartPointKind::RemoteTracking {
            remote,
            remote_branch,
            full_ref,
        };
    }

    let local_ref = if raw.starts_with("refs/heads/") {
        Some(raw.to_string())
    } else if !raw.starts_with("refs/") {
        Some(format!("refs/heads/{}", raw))
    } else {
        None
    };
    if let Some(full_ref) = local_ref {
        if repo.refs().resolve(&full_ref).ok().flatten().is_some() {
            let branch_name = full_ref
                .strip_prefix("refs/heads/")
                .unwrap_or(&full_ref)
                .to_string();
            return StartPointKind::LocalBranch {
                branch_name,
                full_ref,
            };
        }
    }

    StartPointKind::NonBranch
}

/// Validates upfront (before mutating worktree/refs) that explicit `--track` (`Direct` / `Inherit`)
/// targets a trackable local or remote branch rather than a detached HEAD, tag, or ambiguous ref.
fn validate_explicit_track(
    start_kind: &StartPointKind,
    start_label: &str,
    track: TrackMode,
) -> Result<(), CliError> {
    if !matches!(track, TrackMode::Direct | TrackMode::Inherit) {
        return Ok(());
    }
    match start_kind {
        StartPointKind::RemoteTracking { .. } | StartPointKind::LocalBranch { .. } => Ok(()),
        StartPointKind::Ambiguous => Err(CliError::fatal(format!(
            "not tracking: ambiguous information for ref '{}'",
            start_label
        ))),
        StartPointKind::NonBranch => Err(CliError::fatal(format!(
            "cannot set up tracking information; starting point '{}' is not a branch",
            start_label
        ))),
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

/// Applies Git's `TrackMode` x `branch.autoSetupMerge` matrix for a pre-classified start point.
pub(crate) fn setup_branch_tracking_for_kind(
    repo: &Repo,
    new_branch: &str,
    start_kind: &StartPointKind,
    track: TrackMode,
    quiet: bool,
) -> Result<(), CliError> {
    if track == TrackMode::None {
        return Ok(());
    }
    let auto = AutoSetupMerge::from_config(repo.config());
    let cfg_path = repo.paths().common_dir().join("config");

    match start_kind {
        StartPointKind::RemoteTracking {
            remote,
            remote_branch,
            full_ref,
        } => {
            let should_track = match track {
                TrackMode::Direct | TrackMode::Inherit => true,
                TrackMode::None => false,
                TrackMode::Auto => match auto {
                    AutoSetupMerge::False => false,
                    AutoSetupMerge::Simple => new_branch == remote_branch,
                    AutoSetupMerge::True | AutoSetupMerge::Always | AutoSetupMerge::Inherit => true,
                },
            };
            if should_track {
                crate::cmd::setup::set_config_in_file_fast(
                    &cfg_path,
                    &format!("branch.{}.remote", new_branch),
                    remote,
                    true,
                )?;
                crate::cmd::setup::set_config_in_file_fast(
                    &cfg_path,
                    &format!("branch.{}.merge", new_branch),
                    &format!("refs/heads/{}", remote_branch),
                    true,
                )?;
                if !quiet {
                    let display = full_ref
                        .strip_prefix("refs/remotes/")
                        .or_else(|| full_ref.strip_prefix("refs/"))
                        .unwrap_or(full_ref);
                    println!("branch '{}' set up to track '{}'.", new_branch, display);
                }
            }
        }
        StartPointKind::LocalBranch {
            branch_name,
            full_ref,
        } => {
            let inherit_mode = match track {
                TrackMode::Inherit => true,
                TrackMode::Direct | TrackMode::None => false,
                TrackMode::Auto => auto == AutoSetupMerge::Inherit,
            };
            if inherit_mode {
                if let (Some(r), Some(m)) = (
                    repo.config().get(&format!("branch.{}.remote", branch_name)),
                    repo.config().get(&format!("branch.{}.merge", branch_name)),
                ) {
                    crate::cmd::setup::set_config_in_file_fast(
                        &cfg_path,
                        &format!("branch.{}.remote", new_branch),
                        &r,
                        true,
                    )?;
                    crate::cmd::setup::set_config_in_file_fast(
                        &cfg_path,
                        &format!("branch.{}.merge", new_branch),
                        &m,
                        true,
                    )?;
                    if !quiet {
                        let display = if r == "." {
                            m.strip_prefix("refs/heads/").unwrap_or(&m).to_string()
                        } else {
                            let short = m.strip_prefix("refs/heads/").unwrap_or(&m);
                            format!("{}/{}", r, short)
                        };
                        println!("branch '{}' set up to track '{}'.", new_branch, display);
                    }
                }
                // Never fall back to `.` when inheriting from a local branch with no upstream.
                return Ok(());
            }

            let direct_local = match track {
                TrackMode::Direct => true,
                TrackMode::Auto => auto == AutoSetupMerge::Always,
                TrackMode::Inherit | TrackMode::None => false,
            };
            if direct_local {
                crate::cmd::setup::set_config_in_file_fast(
                    &cfg_path,
                    &format!("branch.{}.remote", new_branch),
                    ".",
                    true,
                )?;
                crate::cmd::setup::set_config_in_file_fast(
                    &cfg_path,
                    &format!("branch.{}.merge", new_branch),
                    full_ref,
                    true,
                )?;
                if !quiet {
                    println!("branch '{}' set up to track '{}'.", new_branch, branch_name);
                }
            }
        }
        StartPointKind::Ambiguous | StartPointKind::NonBranch => {}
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
    let start_kind = classify_start_point(repo, start_point_str);
    setup_branch_tracking_for_kind(repo, new_branch, &start_kind, track, quiet)
}

/// Performs a rename-aware 3-way merge checkout (`git checkout -m` / `git switch -m`) when
/// switching trees with dirty local changes that would otherwise conflict with the target tree.
///
/// Uses `base = old_head_tree`, `ours = target_tree` (stage 2), and
/// `theirs = local_worktree_tree` (stage 3) with rename detection enabled so renames like
/// `one -> uno` cleanly merge or produce conflict stages `1` (base), `2` (target), `3` (local)
/// and markers labeled `target_label` / `old_head_label` / `"local"`.
#[allow(clippy::too_many_arguments)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UntrackedOverwriteOp {
    Checkout,
    Merge,
}

fn is_wt_path_ignored(wt: &Path, rel_path: &[u8], is_dir: bool, base: &IgnoreStack) -> bool {
    let mut stack = base.clone();
    let root_gi = wt.join(".gitignore");
    if root_gi.is_file() {
        let _ = stack.add_file(Path::new(""), &root_gi);
    }
    for (i, &b) in rel_path.iter().enumerate() {
        if b == b'/' {
            let anc = &rel_path[..i];
            let gi = join_wt(wt, anc).join(".gitignore");
            if gi.is_file() {
                let _ = stack.add_file(Path::new(std::ffi::OsStr::from_bytes(anc)), &gi);
            }
        }
    }
    stack.check_with_parents(rel_path, is_dir) == MatchResult::Ignored
}

fn dir_has_untracked_files(
    wt: &Path,
    dir_rel: &[u8],
    tracked: &BTreeSet<Vec<u8>>,
    tracked_lower: Option<&HashSet<Vec<u8>>>,
    ignore: &IgnoreStack,
) -> bool {
    let dir_fs = join_wt(wt, dir_rel);
    let mut stack: Vec<(PathBuf, Vec<u8>)> = vec![(dir_fs, dir_rel.to_vec())];
    while let Some((fs_dir, rel_dir)) = stack.pop() {
        let Ok(rd) = fs::read_dir(&fs_dir) else {
            continue;
        };
        for ent in rd.flatten() {
            let name = ent.file_name();
            let name_bytes = name.as_os_str().as_bytes();
            if name_bytes == b".git" {
                if !rel_dir.is_empty() {
                    return true;
                }
                continue;
            }
            let mut child_rel = rel_dir.clone();
            if !child_rel.is_empty() {
                child_rel.push(b'/');
            }
            child_rel.extend_from_slice(name_bytes);
            let child_fs = ent.path();
            let Ok(meta) = fs::symlink_metadata(&child_fs) else {
                continue;
            };
            if meta.is_dir() {
                if is_wt_path_ignored(wt, &child_rel, true, ignore) {
                    continue;
                }
                stack.push((child_fs, child_rel));
            } else {
                let is_tracked = tracked.contains(&child_rel)
                    || tracked_lower.is_some_and(|m| m.contains(&child_rel.to_ascii_lowercase()));
                if !is_tracked && !is_wt_path_ignored(wt, &child_rel, false, ignore) {
                    return true;
                }
            }
        }
    }
    false
}

/// Checks whether materializing `target_paths` into the worktree would overwrite any non-ignored
/// untracked file or directory not tracked in `index`.
pub(crate) fn check_untracked_overwrite_for_paths<'a, I>(
    repo: &Repo,
    index: &Index,
    target_paths: I,
    op: UntrackedOverwriteOp,
) -> Result<(), CliError>
where
    I: IntoIterator<Item = (&'a [u8], u32)>,
{
    let wt = repo.work_tree()?;
    let ignorecase = core_ignorecase(repo.config());
    let tracked: BTreeSet<Vec<u8>> = index.entries().iter().map(|e| e.path().to_vec()).collect();
    let tracked_lower: Option<HashSet<Vec<u8>>> = if ignorecase {
        Some(tracked.iter().map(|p| p.to_ascii_lowercase()).collect())
    } else {
        None
    };
    let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;

    let mut lost_dirs: BTreeSet<String> = BTreeSet::new();
    let mut overwritten_files: BTreeSet<String> = BTreeSet::new();
    for (rel, mode) in target_paths {
        if mode == 0o160000 {
            continue;
        }
        // Check leading directory components first so symlinks are never followed into another dir.
        let mut leading_blocked = false;
        for (idx, &b) in rel.iter().enumerate() {
            if b != b'/' {
                continue;
            }
            let parent = &rel[..idx];
            let parent_fs = join_wt(wt, parent);
            match fs::symlink_metadata(&parent_fs) {
                Ok(meta) if !meta.is_dir() => {
                    leading_blocked = true;
                    let is_tracked_parent = tracked.contains(parent)
                        || tracked_lower
                            .as_ref()
                            .is_some_and(|m| m.contains(&parent.to_ascii_lowercase()));
                    if !is_tracked_parent && !is_wt_path_ignored(wt, parent, false, &ignore) {
                        overwritten_files.insert(String::from_utf8_lossy(parent).into_owned());
                    }
                    break;
                }
                Err(_) => {
                    leading_blocked = true;
                    break;
                }
                Ok(_) => {}
            }
        }
        if leading_blocked {
            continue;
        }

        let is_tracked_rel = tracked.contains(rel)
            || tracked_lower
                .as_ref()
                .is_some_and(|m| m.contains(&rel.to_ascii_lowercase()));
        let fs_path = join_wt(wt, rel);
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if meta.is_dir() {
                if dir_has_untracked_files(wt, rel, &tracked, tracked_lower.as_ref(), &ignore) {
                    lost_dirs.insert(String::from_utf8_lossy(rel).into_owned());
                }
            } else if !is_tracked_rel && !is_wt_path_ignored(wt, rel, false, &ignore) {
                overwritten_files.insert(String::from_utf8_lossy(rel).into_owned());
            }
        }
    }

    if !lost_dirs.is_empty() || !overwritten_files.is_empty() {
        match op {
            UntrackedOverwriteOp::Checkout => {
                let mut msg = String::new();
                if !lost_dirs.is_empty() {
                    msg.push_str(
                        "error: Updating the following directories would lose untracked files in them:\n",
                    );
                    for d in &lost_dirs {
                        msg.push('\t');
                        msg.push_str(d);
                        msg.push('\n');
                    }
                    msg.push('\n');
                }
                if !overwritten_files.is_empty() {
                    msg.push_str(
                        "error: The following untracked working tree files would be overwritten by checkout:\n",
                    );
                    for f in &overwritten_files {
                        msg.push('\t');
                        msg.push_str(f);
                        msg.push('\n');
                    }
                    msg.push_str("Please move or remove them before you switch branches.\n");
                }
                msg.push_str("Aborting");
                return Err(CliError::fail(msg));
            }
            UntrackedOverwriteOp::Merge => {
                if let Some(first_dir) = lost_dirs.iter().next() {
                    return Err(CliError::fatal(format!(
                        "Updating '{}' would lose untracked files in it",
                        first_dir
                    )));
                }
                let first = overwritten_files.iter().next().unwrap();
                return Err(CliError::fatal(format!(
                    "Untracked working tree file '{}' would be overwritten by merge.",
                    first
                )));
            }
        }
    }

    Ok(())
}

/// Checks whether a tracked stage-0 index entry has an unstaged modification or type change on
/// disk that would be overwritten by a safe checkout (missing files and directories replacing
/// files return `false`, matching `rgit_index_worktree::checkout_tree`).
fn is_entry_dirty_for_checkout(
    repo: &Repo,
    index: &Index,
    entry: &IndexEntry,
    wt: &Path,
    file_mode: bool,
    clean_attrs: &mut Option<rgit_refs_config::AttributeStack>,
) -> Result<bool, CliError> {
    if entry.flags().skip_worktree() || entry.flags().intent_to_add() {
        return Ok(false);
    }
    let fs_path = join_wt(wt, entry.path());
    let meta = match fs::symlink_metadata(&fs_path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(CliError::from(e)),
    };
    if entry.mode() == 0o160000 {
        return Ok(!meta.is_dir());
    }
    if meta.is_dir() {
        return Ok(false);
    }
    if meta.file_type().is_symlink() {
        if entry.mode() != 0o120000 {
            return Ok(true);
        }
    } else if meta.is_file() {
        if (entry.mode() & 0o170000) != 0o100000 {
            return Ok(true);
        }
        if file_mode {
            let disk_mode = if (meta.permissions().mode() & 0o111) != 0 {
                0o100755u32
            } else {
                0o100644u32
            };
            if disk_mode != entry.mode() {
                return Ok(true);
            }
        }
    } else {
        return Ok(true);
    }

    let disk_stat = StatData::from_metadata(&meta);
    if !entry.flags().assume_unchanged()
        && !entry.stat().is_zero()
        && !index.is_entry_racy(entry)
        && entry.stat().matches(&disk_stat)
    {
        return Ok(false);
    }

    if meta.file_type().is_symlink() {
        let target = fs::read_link(&fs_path)?;
        Ok(hash_object(ObjectKind::Blob, target.as_os_str().as_bytes()) != *entry.id())
    } else {
        let bytes = fs::read(&fs_path)?;
        if hash_object(ObjectKind::Blob, &bytes) == *entry.id() {
            return Ok(false);
        }
        if config_has_clean_filter(repo.config()) {
            let attrs = clean_attrs.get_or_insert_with(|| load_worktree_attrs_for_filter(repo));
            if worktree_file_matches_oid_after_clean(repo, attrs, entry.path(), &bytes, entry.id())
            {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Batched pre-flight safety check for non-forced, non-merge `checkout` / `switch`:
/// collects ALL overwritten dirty/staged files (including staged deletions), ALL directories
/// containing untracked files that would be replaced by files, and ALL untracked working tree
/// files that would be overwritten, emitting upstream Git 2.39.5 porcelain diagnostics.
fn preflight_safe_checkout_check(
    repo: &Repo,
    index: &Index,
    old_tree_id: Option<&ObjectId>,
    target_tree_id: &ObjectId,
) -> Result<(), CliError> {
    if index.has_conflicts() {
        return Ok(());
    }
    let wt = repo.work_tree()?;
    let old_map = match old_tree_id {
        Some(tid) => flatten_tree(repo.odb(), tid)?,
        None => BTreeMap::new(),
    };
    let target_map = flatten_tree(repo.odb(), target_tree_id)?;
    let ignorecase = core_ignorecase(repo.config());
    let file_mode = repo
        .config()
        .get_bool("core.filemode")
        .and_then(|r| r.ok())
        .unwrap_or(true);
    let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;

    let mut stage0: BTreeMap<Vec<u8>, &IndexEntry> = BTreeMap::new();
    let mut tracked: BTreeSet<Vec<u8>> = BTreeSet::new();
    for e in index.entries() {
        tracked.insert(e.path().to_vec());
        if e.stage() == 0 {
            stage0.insert(e.path().to_vec(), e);
        }
    }
    let tracked_lower: Option<HashSet<Vec<u8>>> = if ignorecase {
        Some(tracked.iter().map(|p| p.to_ascii_lowercase()).collect())
    } else {
        None
    };

    let mut all_paths: BTreeSet<&[u8]> = BTreeSet::new();
    for p in old_map.keys() {
        all_paths.insert(p.as_slice());
    }
    for p in target_map.keys() {
        all_paths.insert(p.as_slice());
    }
    for p in stage0.keys() {
        all_paths.insert(p.as_slice());
    }

    let mut dirty_overwritten: BTreeSet<String> = BTreeSet::new();
    let mut lost_dirs: BTreeSet<String> = BTreeSet::new();
    let mut untracked_overwritten: BTreeSet<String> = BTreeSet::new();
    let mut clean_attrs: Option<rgit_refs_config::AttributeStack> = None;

    for path in all_paths {
        let old = old_map.get(path).copied();
        let new = target_map.get(path).copied();
        let cur = stage0.get(path).copied();
        let cur_pair = cur.map(|e| (e.mode(), *e.id()));

        match (cur, old, new) {
            // Staged deletion overwritten when target differs from old.
            (None, Some(o), Some(n)) => {
                if o != n {
                    dirty_overwritten.insert(String::from_utf8_lossy(path).into_owned());
                }
            }
            // Staged addition overwritten when target differs from staged entry.
            (Some(_), None, Some(n)) => {
                if cur_pair != Some(n) {
                    dirty_overwritten.insert(String::from_utf8_lossy(path).into_owned());
                }
            }
            // Deleted in target: reject staged edits, unstaged edits, or obstructing untracked dir.
            (Some(c), Some(o), None) => {
                if cur_pair != Some(o) {
                    dirty_overwritten.insert(String::from_utf8_lossy(path).into_owned());
                } else if is_entry_dirty_for_checkout(
                    repo,
                    index,
                    c,
                    wt,
                    file_mode,
                    &mut clean_attrs,
                )? {
                    dirty_overwritten.insert(String::from_utf8_lossy(path).into_owned());
                } else if !c.is_gitlink() {
                    let fs_path = join_wt(wt, path);
                    if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                        if meta.is_dir()
                            && dir_has_untracked_files(
                                wt,
                                path,
                                &tracked,
                                tracked_lower.as_ref(),
                                &ignore,
                            )
                        {
                            lost_dirs.insert(String::from_utf8_lossy(path).into_owned());
                        }
                    }
                }
            }
            // Present in index, old, and target.
            (Some(c), Some(o), Some(n)) => {
                if cur_pair == Some(n) || o == n {
                    // Preserved cleanly.
                } else if cur_pair == Some(o) {
                    if is_entry_dirty_for_checkout(
                        repo,
                        index,
                        c,
                        wt,
                        file_mode,
                        &mut clean_attrs,
                    )? {
                        dirty_overwritten.insert(String::from_utf8_lossy(path).into_owned());
                    } else if n.0 != 0o160000 {
                        let fs_path = join_wt(wt, path);
                        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                            if meta.is_dir()
                                && dir_has_untracked_files(
                                    wt,
                                    path,
                                    &tracked,
                                    tracked_lower.as_ref(),
                                    &ignore,
                                )
                            {
                                lost_dirs.insert(String::from_utf8_lossy(path).into_owned());
                            }
                        }
                    }
                } else {
                    dirty_overwritten.insert(String::from_utf8_lossy(path).into_owned());
                }
            }
            // Newly added in target: check leading components first (never traverse through
            // symlinks such as a tracked symlink replaced by a directory in `t2007`), then check
            // any obstructing untracked dir/file at `path`.
            (None, None, Some(n)) => {
                let mut leading_blocked = false;
                for (idx, &b) in path.iter().enumerate() {
                    if b != b'/' {
                        continue;
                    }
                    let parent = &path[..idx];
                    let parent_fs = join_wt(wt, parent);
                    match fs::symlink_metadata(&parent_fs) {
                        Ok(meta) if !meta.is_dir() => {
                            leading_blocked = true;
                            let is_tracked_parent = tracked.contains(parent)
                                || tracked_lower
                                    .as_ref()
                                    .is_some_and(|m| m.contains(&parent.to_ascii_lowercase()));
                            if !is_tracked_parent
                                && !is_wt_path_ignored(wt, parent, false, &ignore)
                            {
                                untracked_overwritten
                                    .insert(String::from_utf8_lossy(parent).into_owned());
                            }
                            break;
                        }
                        Err(_) => {
                            leading_blocked = true;
                            break;
                        }
                        Ok(_) => {}
                    }
                }
                if !leading_blocked && n.0 != 0o160000 {
                    let is_case_tracked = tracked_lower
                        .as_ref()
                        .is_some_and(|m| m.contains(&path.to_ascii_lowercase()));
                    let fs_path = join_wt(wt, path);
                    if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                        if meta.is_dir() {
                            if dir_has_untracked_files(
                                wt,
                                path,
                                &tracked,
                                tracked_lower.as_ref(),
                                &ignore,
                            ) {
                                lost_dirs.insert(String::from_utf8_lossy(path).into_owned());
                            }
                        } else if !is_case_tracked
                            && !is_wt_path_ignored(wt, path, false, &ignore)
                        {
                            untracked_overwritten
                                .insert(String::from_utf8_lossy(path).into_owned());
                        }
                    }
                }
            }
            // Absent in target and either absent in index or only in index (staged add kept).
            (None, None, None) | (None, Some(_), None) | (Some(_), None, None) => {}
        }
    }

    if !dirty_overwritten.is_empty() || !lost_dirs.is_empty() || !untracked_overwritten.is_empty()
    {
        let mut msg = String::new();
        if !dirty_overwritten.is_empty() {
            msg.push_str(
                "error: Your local changes to the following files would be overwritten by checkout:\n",
            );
            for p in &dirty_overwritten {
                msg.push('\t');
                msg.push_str(p);
                msg.push('\n');
            }
            msg.push_str("Please commit your changes or stash them before you switch branches.\n");
        }
        if !lost_dirs.is_empty() {
            msg.push_str(
                "error: Updating the following directories would lose untracked files in them:\n",
            );
            for d in &lost_dirs {
                msg.push('\t');
                msg.push_str(d);
                msg.push('\n');
            }
            msg.push('\n');
        }
        if !untracked_overwritten.is_empty() {
            msg.push_str(
                "error: The following untracked working tree files would be overwritten by checkout:\n",
            );
            for f in &untracked_overwritten {
                msg.push('\t');
                msg.push_str(f);
                msg.push('\n');
            }
            msg.push_str("Please move or remove them before you switch branches.\n");
        }
        msg.push_str("Aborting");
        return Err(CliError::fail(msg));
    }

    Ok(())
}

fn safe_or_forced_checkout_tree(
    repo: &Repo,
    index: &mut Index,
    old_tree_id: Option<&ObjectId>,
    target_tree_id: &ObjectId,
    force: bool,
) -> Result<(), CliError> {
    if !force {
        preflight_safe_checkout_check(repo, index, old_tree_id, target_tree_id)?;
    }
    let co_opts = if force {
        CheckoutTreeOptions::forced()
    } else {
        CheckoutTreeOptions::safe()
    };
    checkout_tree_case_aware(repo, index, old_tree_id, target_tree_id, &co_opts)
        .map_err(format_checkout_overwrite_error)?;
    Ok(())
}

/// Checks whether materializing `target_tree` into the worktree would overwrite any non-ignored
/// untracked file or directory not tracked in `index`.
pub(crate) fn check_untracked_overwrite_for_tree(
    repo: &Repo,
    index: &Index,
    target_tree: &ObjectId,
    op: UntrackedOverwriteOp,
) -> Result<(), CliError> {
    let target_map = flatten_tree(repo.odb(), target_tree)?;
    check_untracked_overwrite_for_paths(
        repo,
        index,
        target_map.iter().map(|(p, (m, _))| (p.as_slice(), *m)),
        op,
    )
}

fn checkout_tree_with_merge(
    repo: &Repo,
    index: &mut Index,
    old_tree_id: Option<&ObjectId>,
    target_tree_id: &ObjectId,
    old_head_label: &str,
    target_label: &str,
    conflict_style: ConflictStyle,
) -> Result<(), CliError> {
    if index.has_conflicts() {
        return Err(CliError::fatal(
            "you need to resolve your current index first",
        ));
    }

    // Fast path: if a normal 2-way safe checkout succeeds (e.g., local changes are only on
    // untouched files), let it preserve stat cache, staged changes, and worktree cleanly.
    let mut probe_index = index.clone();
    if checkout_tree_case_aware(
        repo,
        &mut probe_index,
        old_tree_id,
        target_tree_id,
        &CheckoutTreeOptions::safe(),
    )
    .is_ok()
    {
        *index = probe_index;
        return Ok(());
    }

    let wt = repo.work_tree()?;
    let odb = repo.odb();
    let old_map = match old_tree_id {
        Some(tid) => flatten_tree(odb, tid)?,
        None => BTreeMap::new(),
    };
    let target_map = flatten_tree(odb, target_tree_id)?;

    // Snapshot pre-switch tracked paths (for cleanup of removed/renamed paths) and check
    // whether any staged changes exist relative to `old_tree`.
    let mut old_stage0: BTreeMap<Vec<u8>, IndexEntry> = BTreeMap::new();
    for e in index.entries() {
        if e.stage() == 0 {
            old_stage0.insert(e.path().to_vec(), e.clone());
        }
    }

    let has_staged_changes = old_stage0.len() != old_map.len()
        || old_stage0
            .iter()
            .any(|(p, e)| old_map.get(p) != Some(&(e.mode(), *e.id())));

    // Build `local_worktree_tree` from current tracked paths as they appear on disk, using the
    // stat-cache fast path on unmodified non-racy entries to avoid unnecessary reads.
    let mut wt_leaves: BTreeMap<Vec<u8>, (FileMode, ObjectId)> = BTreeMap::new();
    let mut current_attrs_cache: Option<Option<rgit_refs_config::AttributeStack>> = None;
    for (rel, entry) in &old_stage0 {
        let fs_path = join_wt(wt, rel);
        let Ok(meta) = fs::symlink_metadata(&fs_path) else {
            // Locally deleted from working tree -> omit from local_worktree_tree.
            continue;
        };
        if entry.mode() == 0o160000 {
            wt_leaves.insert(rel.clone(), (FileMode::Gitlink, *entry.id()));
            continue;
        }
        if !is_index_entry_modified_fast(index, entry, wt)? {
            let mode = FileMode::from_octal(entry.mode()).unwrap_or(FileMode::Regular);
            wt_leaves.insert(rel.clone(), (mode, *entry.id()));
            continue;
        }
        if meta.file_type().is_symlink() {
            let target = fs::read_link(&fs_path)?;
            let oid = odb.write(ObjectKind::Blob, target.as_os_str().as_bytes())?;
            wt_leaves.insert(rel.clone(), (FileMode::Symlink, oid));
        } else if meta.is_file() {
            let raw_bytes = fs::read(&fs_path)?;
            let cleaned = if raw_bytes.windows(2).any(|w| w == b"\r\n") {
                let attrs_opt = current_attrs_cache.get_or_insert_with(|| {
                    load_repo_attributes_for_pathspec(repo, Some(index), None).ok()
                });
                convert_worktree_to_git(
                    repo.config(),
                    attrs_opt.as_ref(),
                    rel,
                    &raw_bytes,
                    Some(index),
                    Some(odb),
                )
            } else {
                raw_bytes
            };
            let oid = odb.write(ObjectKind::Blob, &cleaned)?;
            let mode = if (meta.permissions().mode() & 0o111) != 0 {
                FileMode::Executable
            } else {
                FileMode::Regular
            };
            wt_leaves.insert(rel.clone(), (mode, oid));
        }
    }

    let local_wt_tree = write_tree_from_leaves(odb, &wt_leaves)?;

    let renormalize = repo
        .config()
        .get_bool("merge.renormalize")
        .and_then(|r| r.ok())
        .unwrap_or(false);
    let merged_attrs = load_merged_tree_attrs(
        repo,
        old_tree_id,
        target_tree_id,
        &local_wt_tree,
        true,
    )?;

    let (eff_old_tree, eff_target_tree, eff_local_wt_tree, renorm_map) = if renormalize {
        renormalize_trees_for_merge(
            odb,
            repo.config(),
            &merged_attrs,
            old_tree_id,
            target_tree_id,
            &local_wt_tree,
        )?
    } else {
        (
            old_tree_id.copied(),
            *target_tree_id,
            local_wt_tree,
            RenormalizedBlobMap::default(),
        )
    };

    let mut merge_opts = MergeOptions::default();
    merge_opts.detect_renames = true;
    merge_opts.diff3 = matches!(conflict_style, ConflictStyle::Diff3 | ConflictStyle::ZDiff3);
    merge_opts.ours_label = target_label.to_string();
    merge_opts.theirs_label = "local".to_string();

    let wt_merge = merge_trees(
        odb,
        eff_old_tree.as_ref(),
        &eff_target_tree,
        &eff_local_wt_tree,
        &merge_opts,
    )?;

    // If there were staged changes, also merge the staged index tree against `target_tree` so
    // clean staged edits carry across into the new stage-0 index.
    let staged_merge_leaves: Option<BTreeMap<Vec<u8>, (u32, ObjectId)>> = if has_staged_changes {
        let idx_leaves: BTreeMap<Vec<u8>, (FileMode, ObjectId)> = old_stage0
            .iter()
            .map(|(p, e)| {
                let m = FileMode::from_octal(e.mode()).unwrap_or(FileMode::Regular);
                (p.clone(), (m, *e.id()))
            })
            .collect();
        let idx_tree = write_tree_from_leaves(odb, &idx_leaves)?;
        let (s_old, s_target, s_idx) = if renormalize {
            let (rb, ro, rt, _) = renormalize_trees_for_merge(
                odb,
                repo.config(),
                &merged_attrs,
                old_tree_id,
                target_tree_id,
                &idx_tree,
            )?;
            (rb, ro, rt)
        } else {
            (old_tree_id.copied(), *target_tree_id, idx_tree)
        };
        let idx_res = merge_trees(odb, s_old.as_ref(), &s_target, &s_idx, &merge_opts)?;
        if idx_res.conflicts.is_empty() {
            let mut m = BTreeMap::new();
            for e in idx_res.index.entries() {
                if e.stage() == 0 {
                    m.insert(e.path().to_vec(), (e.mode(), *e.id()));
                }
            }
            Some(m)
        } else {
            None
        }
    } else {
        None
    };

    let mut merged_stage0: BTreeMap<Vec<u8>, (u32, ObjectId)> = BTreeMap::new();
    for e in wt_merge.index.entries() {
        if e.stage() == 0 {
            merged_stage0.insert(e.path().to_vec(), (e.mode(), *e.id()));
        }
    }
    let mut conflict_by_path: BTreeMap<Vec<u8>, &rgit_merge_rebase::ConflictPath> = BTreeMap::new();
    for c in &wt_merge.conflicts {
        conflict_by_path.insert(c.path.clone(), c);
    }

    // Refuse before mutating disk if any path being materialized would overwrite an untracked
    // working tree file or directory (`t2500.4`).
    check_untracked_overwrite_for_paths(
        repo,
        index,
        merged_stage0
            .iter()
            .map(|(p, (m, _))| (p.as_slice(), *m))
            .chain(conflict_by_path.iter().map(|(p, c)| {
                (
                    p.as_slice(),
                    c.ours_mode.or(c.theirs_mode).unwrap_or(0o100644),
                )
            })),
        UntrackedOverwriteOp::Checkout,
    )?;

    // Remove tracked paths that no longer exist in the merge result (e.g., deleted or renamed
    // source paths like `one` when renamed to `uno`), deepest first.
    let mut to_remove: Vec<Vec<u8>> = old_stage0
        .keys()
        .chain(old_map.keys())
        .filter(|p| !merged_stage0.contains_key(*p) && !conflict_by_path.contains_key(*p))
        .cloned()
        .collect();
    to_remove.sort();
    to_remove.dedup();
    to_remove.sort_by(|a, b| {
        let da = a.iter().filter(|&&x| x == b'/').count();
        let db = b.iter().filter(|&&x| x == b'/').count();
        db.cmp(&da).then_with(|| a.cmp(b))
    });
    for rel in &to_remove {
        let fs_path = join_wt(wt, rel);
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if !meta.is_dir() {
                let _ = fs::remove_file(&fs_path);
                prune_empty_parents(wt, &fs_path);
            }
        }
    }

    // Materialize cleanly merged files and build the updated index.
    let mut new_index = Index::new();
    let _ = new_index.set_version(index.version());

    for (rel, (merged_mode, merged_oid)) in &merged_stage0 {
        // Avoid rewriting files that are already identical on disk.
        let need_write = match wt_leaves.get(rel) {
            Some((wm, woid)) => wm.to_octal() != *merged_mode || woid != merged_oid,
            None => true,
        };
        if need_write {
            if *merged_mode == 0o100644 || *merged_mode == 0o100755 {
                let raw = read_blob_bytes(odb, merged_oid)?;
                let smudged =
                    convert_git_to_worktree(repo.config(), Some(&merged_attrs), rel, &raw);
                if smudged != raw {
                    let dest = join_wt(wt, rel);
                    if let Some(parent) = dest.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    if let Ok(meta) = fs::symlink_metadata(&dest) {
                        if meta.is_dir() {
                            fs::remove_dir_all(&dest)?;
                        } else {
                            let _ = fs::remove_file(&dest);
                        }
                    }
                    fs::write(&dest, &smudged)?;
                    let perm = if *merged_mode == 0o100755 { 0o755 } else { 0o644 };
                    let _ = fs::set_permissions(&dest, fs::Permissions::from_mode(perm));
                } else {
                    materialize_blob_to_wt(odb, wt, rel, *merged_mode, merged_oid)?;
                }
            } else {
                materialize_blob_to_wt(odb, wt, rel, *merged_mode, merged_oid)?;
            }
        }

        // Stage-0 index entry aligns with `target_tree` (or merged staged index when staged
        // changes exist), so unstaged local edits show up as worktree diffs and `git diff --cached`
        // remains empty.
        let desired_index_entry = if let Some(ref sm) = staged_merge_leaves {
            sm.get(rel).copied()
        } else {
            target_map.get(rel).copied()
        };

        if let Some((idx_mode, idx_oid)) = desired_index_entry {
            let stat = if idx_mode == *merged_mode && idx_oid == *merged_oid {
                fs::symlink_metadata(join_wt(wt, rel))
                    .map(|m| StatData::from_metadata(&m))
                    .unwrap_or_default()
            } else {
                // Deliberately zero stat cache when worktree blob differs from stage-0 index blob
                // so subsequent `diff`/`status` immediately detects the local modification.
                StatData::default()
            };
            new_index.insert(IndexEntry::new(
                stat,
                idx_mode,
                idx_oid,
                0,
                rel.clone(),
                EntryFlags::new(),
            ));
        }
    }

    // Materialize conflicted files with exact stage 1 (base) / stage 2 (target) / stage 3 (local)
    // index entries (preserving original un-renormalized OIDs) and conflict markers honoring
    // `target_label`, `old_head_label`, `"local"`, `conflict_style`, and checkout CRLF smudging.
    for (rel, conflict) in &conflict_by_path {
        if let (Some(boid), Some(bm)) = (conflict.base, conflict.base_mode) {
            let stage_oid = renorm_map.lookup(1, rel, boid).unwrap_or(boid);
            new_index.insert(IndexEntry::new(
                StatData::default(),
                bm,
                stage_oid,
                1,
                rel.clone(),
                EntryFlags::new(),
            ));
        }
        if let (Some(ooid), Some(om)) = (conflict.ours, conflict.ours_mode) {
            let stage_oid = renorm_map.lookup(2, rel, ooid).unwrap_or(ooid);
            new_index.insert(IndexEntry::new(
                StatData::default(),
                om,
                stage_oid,
                2,
                rel.clone(),
                EntryFlags::new(),
            ));
        }
        if let (Some(toid), Some(tm)) = (conflict.theirs, conflict.theirs_mode) {
            let stage_oid = renorm_map.lookup(3, rel, toid).unwrap_or(toid);
            new_index.insert(IndexEntry::new(
                StatData::default(),
                tm,
                stage_oid,
                3,
                rel.clone(),
                EntryFlags::new(),
            ));
        }

        let dest = join_wt(wt, rel);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        if let Ok(meta) = fs::symlink_metadata(&dest) {
            if meta.is_dir() {
                fs::remove_dir_all(&dest)?;
            }
        }

        match (conflict.ours, conflict.theirs) {
            (Some(ooid), Some(toid)) => {
                let base_bytes = match conflict.base {
                    Some(boid) => read_blob_bytes(odb, &boid)?,
                    None => Vec::new(),
                };
                let ours_bytes = read_blob_bytes(odb, &ooid)?;
                let theirs_bytes = read_blob_bytes(odb, &toid)?;
                let mut m_opts = BlobMergeOptions::default();
                m_opts.style = conflict_style;
                m_opts.ours_label = target_label.to_string();
                m_opts.base_label = old_head_label.to_string();
                m_opts.theirs_label = "local".to_string();
                let merged = merge_blobs(&base_bytes, &ours_bytes, &theirs_bytes, &m_opts)?;
                let mode = conflict.ours_mode.or(conflict.theirs_mode).unwrap_or(0o100644);
                let out_bytes = if mode == 0o100644 || mode == 0o100755 {
                    convert_git_to_worktree(
                        repo.config(),
                        Some(&merged_attrs),
                        rel,
                        &merged.content,
                    )
                } else {
                    merged.content
                };
                fs::write(&dest, &out_bytes)?;
                let _ = fs::set_permissions(
                    &dest,
                    fs::Permissions::from_mode(if mode == 0o100755 { 0o755 } else { 0o644 }),
                );
            }
            (Some(ooid), None) => {
                let mode = conflict.ours_mode.unwrap_or(0o100644);
                if mode == 0o100644 || mode == 0o100755 {
                    let raw = read_blob_bytes(odb, &ooid)?;
                    let smudged =
                        convert_git_to_worktree(repo.config(), Some(&merged_attrs), rel, &raw);
                    if smudged != raw {
                        fs::write(&dest, &smudged)?;
                        let perm = if mode == 0o100755 { 0o755 } else { 0o644 };
                        let _ = fs::set_permissions(&dest, fs::Permissions::from_mode(perm));
                    } else {
                        materialize_blob_to_wt(odb, wt, rel, mode, &ooid)?;
                    }
                } else {
                    materialize_blob_to_wt(odb, wt, rel, mode, &ooid)?;
                }
            }
            (None, Some(toid)) => {
                let mode = conflict.theirs_mode.unwrap_or(0o100644);
                if mode == 0o100644 || mode == 0o100755 {
                    let raw = read_blob_bytes(odb, &toid)?;
                    let smudged =
                        convert_git_to_worktree(repo.config(), Some(&merged_attrs), rel, &raw);
                    if smudged != raw {
                        fs::write(&dest, &smudged)?;
                        let perm = if mode == 0o100755 { 0o755 } else { 0o644 };
                        let _ = fs::set_permissions(&dest, fs::Permissions::from_mode(perm));
                    } else {
                        materialize_blob_to_wt(odb, wt, rel, mode, &toid)?;
                    }
                } else {
                    materialize_blob_to_wt(odb, wt, rel, mode, &toid)?;
                }
            }
            (None, None) => {}
        }
    }

    *index = new_index;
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
    if paths.is_empty() {
        return Ok(0);
    }
    let renormalize = repo
        .config()
        .get_bool("merge.renormalize")
        .and_then(|r| r.ok())
        .unwrap_or(false);
    let attrs = load_repo_attributes_for_pathspec(repo, Some(index), None).ok();
    let mut count = 0usize;
    for rel in paths {
        let mut base_bytes = match index.get(&rel, 1) {
            Some(e) => read_blob_bytes(repo.odb(), e.id())?,
            None => Vec::new(),
        };
        let mut ours_bytes = match index.get(&rel, 2) {
            Some(e) => read_blob_bytes(repo.odb(), e.id())?,
            None => Vec::new(),
        };
        let mut theirs_bytes = match index.get(&rel, 3) {
            Some(e) => read_blob_bytes(repo.odb(), e.id())?,
            None => Vec::new(),
        };
        if renormalize {
            if let Some(norm) = clean_crlf_for_checkin(repo.config(), attrs.as_ref(), &rel, &base_bytes) {
                base_bytes = norm;
            }
            if let Some(norm) = clean_crlf_for_checkin(repo.config(), attrs.as_ref(), &rel, &ours_bytes) {
                ours_bytes = norm;
            }
            if let Some(norm) = clean_crlf_for_checkin(repo.config(), attrs.as_ref(), &rel, &theirs_bytes) {
                theirs_bytes = norm;
            }
        }
        let attr_cfg = match attrs {
            Some(ref stack) => resolve_blob_merge_attrs(stack, &rel),
            None => Default::default(),
        };
        let external_command = configured_external_driver(repo, &attr_cfg);
        let mut m_opts = BlobMergeOptions::default().with_attrs(attr_cfg.clone());
        m_opts.style = conflict_style;
        m_opts.ours_label = "ours".to_string();
        m_opts.base_label = "base".to_string();
        m_opts.theirs_label = "theirs".to_string();
        let content = if let Some(command) = external_command {
            run_external_merge_driver(
                repo,
                &command,
                &rel,
                &base_bytes,
                &ours_bytes,
                &theirs_bytes,
                m_opts.marker_size,
            )?
            .content
        } else {
            merge_blobs(&base_bytes, &ours_bytes, &theirs_bytes, &m_opts)?.content
        };
        let out_bytes = convert_git_to_worktree(repo.config(), attrs.as_ref(), &rel, &content);
        let dest = join_wt(wt, &rel);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&dest, &out_bytes)?;
        count += 1;
    }
    Ok(count)
}

/// Restores all stage-0 index entries matching `ps` (skipping any path that also has unmerged
/// stages) into the working tree and refreshes their index stat cache.
fn restore_matched_stage0_entries(
    repo: &Repo,
    index: &mut Index,
    ps: &Pathspec,
) -> Result<usize, CliError> {
    let wt = repo.work_tree()?;
    let unmerged: BTreeSet<Vec<u8>> = index
        .entries()
        .iter()
        .filter(|e| e.stage() > 0)
        .map(|e| e.path().to_vec())
        .collect();
    let targets: Vec<(Vec<u8>, u32, ObjectId)> = index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0 && !unmerged.contains(e.path()) && ps.matches(e.path(), false))
        .map(|e| (e.path().to_vec(), e.mode(), *e.id()))
        .collect();
    let count = targets.len();
    for (path, mode, oid) in targets {
        materialize_blob_to_wt(repo.odb(), wt, &path, mode, &oid)?;
        if let Ok(meta) = fs::symlink_metadata(join_wt(wt, &path)) {
            let stat = StatData::from_metadata(&meta);
            if let Some(ent) = index.get_mut(&path, 0) {
                ent.set_stat(stat);
            }
        }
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
    force: bool,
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
        // Do not touch worktree files whose index entry and on-disk content are already
        // up-to-date with the target tree (`t2022.4` mtime preservation).
        if worktree && !force {
            let has_unmerged = (1u8..=3).any(|s| index.get(path, s).is_some());
            if !has_unmerged {
                if let Some(existing) = index.get(path, 0) {
                    if existing.mode() == *mode
                        && existing.id() == oid
                        && !existing.flags().intent_to_add()
                        && !is_index_entry_modified_fast(index, existing, wt)?
                    {
                        continue;
                    }
                }
            }
        }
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
            safe_or_forced_checkout_tree(
                repo,
                &mut index,
                effective_old_tree_id.as_ref(),
                &target_tree,
                force,
            )?;
            clear_reuc_extension(&mut index);
            write_index(repo, &mut index)?;
            let _ = rgit_merge_rebase::clear_merge_state(repo.paths());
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

    // 1b. Handle `--track <remote-ref>` without `-b`/`-B`/`-c`/`-C`: auto-synthesize branch name.
    let mut effective_create_branch: Option<String> = create_branch.map(str::to_string);
    if effective_create_branch.is_none()
        && orphan_branch.is_none()
        && !detach
        && matches!(track, TrackMode::Direct | TrackMode::Inherit)
    {
        let flag = if is_switch_cmd { "-c" } else { "-b" };
        let Some(raw_sp) = target_arg else {
            return Err(CliError::fatal(format!(
                "missing branch name; try {}",
                flag
            )));
        };
        let sp = resolve_at_minus_syntax(repo, raw_sp).unwrap_or_else(|| raw_sp.to_string());
        if let Some((_remote, remote_branch, _full_ref)) = resolve_tracking_ref_source(repo, &sp) {
            effective_create_branch = Some(remote_branch);
        } else {
            return Err(CliError::fatal(format!(
                "missing branch name; try {}",
                flag
            )));
        }
    }

    // 2. Handle `-b`/`-B` (or `switch -c`/`-C`)
    if let Some(new_branch_raw) = effective_create_branch.as_deref() {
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
        // Classify start point BEFORE mutating HEAD or worktree so implicit HEAD and upfront
        // `--track` validation observe the original repository state.
        let start_kind = classify_start_point(repo, sp_resolved.as_deref());
        let start_label = target_arg.unwrap_or("HEAD");

        if sp_resolved.is_none() && read_head_commit_oid(repo)?.is_none() {
            validate_explicit_track(&start_kind, start_label, track)?;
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
        // Reject explicit `--track` from detached HEAD / tag / ambiguous ref before any mutation.
        validate_explicit_track(&start_kind, start_label, track)?;
        let target_tree = peel_to_tree(repo.odb(), &start_oid)?;

        // Creating a new branch at HEAD without an explicit start-point (`git checkout -b <br>`)
        // does not switch trees, so upstream Git allows it even when the index has unmerged entries.
        let same_head_no_tree_switch = sp_resolved.is_none()
            && !force
            && !merge_local
            && effective_old_tree_id.as_ref() == Some(&target_tree)
            && index.has_conflicts();
        if merge_local && !force {
            checkout_tree_with_merge(
                repo,
                &mut index,
                effective_old_tree_id.as_ref(),
                &target_tree,
                &old_head_label,
                &new_branch,
                conflict_style,
            )?;
        } else if !same_head_no_tree_switch {
            safe_or_forced_checkout_tree(
                repo,
                &mut index,
                effective_old_tree_id.as_ref(),
                &target_tree,
                force,
            )?;
        }
        clear_reuc_extension(&mut index);
        write_index(repo, &mut index)?;
        let _ = rgit_merge_rebase::clear_merge_state(repo.paths());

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
        setup_branch_tracking_for_kind(repo, &new_branch, &start_kind, track, quiet)?;
        if !quiet && !force {
            show_local_changes(repo, &index, &target_tree, quiet)?;
        }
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
                clear_reuc_extension(&mut index);
                write_index(repo, &mut index)?;
                let _ = rgit_merge_rebase::clear_merge_state(repo.paths());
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

    let resolved_target = if raw_target == "-" {
        resolve_at_minus_syntax(repo, raw_target)
            .ok_or_else(|| CliError::fatal(format!("invalid reference: {}", raw_target)))?
    } else if let Some((full_ref, tail)) =
        crate::cmd::rev_parse::try_expand_at_shorthand(repo, raw_target)?
    {
        if tail.is_empty() {
            if let Some(local) = full_ref.strip_prefix("refs/heads/") {
                local.to_string()
            } else {
                full_ref
            }
        } else {
            format!("{}{}", full_ref, tail)
        }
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
                &old_head_label,
                &resolved_target,
                conflict_style,
            )?;
        } else {
            safe_or_forced_checkout_tree(
                repo,
                &mut index,
                effective_old_tree_id.as_ref(),
                &target_tree,
                force,
            )?;
        }
        clear_reuc_extension(&mut index);
        write_index(repo, &mut index)?;
        let _ = rgit_merge_rebase::clear_merge_state(repo.paths());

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
            if !force {
                show_local_changes(repo, &index, &target_tree, quiet)?;
            }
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
    let mut dwim_hit: Option<DwimMatch> = None;
    if !detach && guess && resolve_checkout_target_oid(repo, &resolved_target).is_err() {
        match resolve_dwim_remote_branch(repo, &resolved_target) {
            DwimResolution::Unique(m) => dwim_hit = Some(m),
            DwimResolution::Ambiguous(matches) => {
                return Err(emit_dwim_ambiguous_error(
                    repo,
                    &resolved_target,
                    matches.len(),
                    is_switch_cmd,
                ));
            }
            DwimResolution::None => {}
        }
    }
    if let Some(dm) = dwim_hit {
        let target_commit = peel_to_commit(repo.odb(), &dm.oid)?;
        let target_tree = peel_to_tree(repo.odb(), &target_commit)?;
        if merge_local && !force {
            checkout_tree_with_merge(
                repo,
                &mut index,
                effective_old_tree_id.as_ref(),
                &target_tree,
                &old_head_label,
                &resolved_target,
                conflict_style,
            )?;
        } else {
            safe_or_forced_checkout_tree(
                repo,
                &mut index,
                effective_old_tree_id.as_ref(),
                &target_tree,
                force,
            )?;
        }
        clear_reuc_extension(&mut index);
        write_index(repo, &mut index)?;
        let _ = rgit_merge_rebase::clear_merge_state(repo.paths());
        let branch_full = format!("refs/heads/{}", resolved_target);
        let branch_ref = RefName::new(&branch_full)?;
        let branch_log_msg = format!("branch: Created from {}", dm.tracking_ref);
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
        let dwim_kind = StartPointKind::RemoteTracking {
            remote: dm.remote,
            remote_branch: dm.remote_branch,
            full_ref: dm.tracking_ref,
        };
        setup_branch_tracking_for_kind(repo, &resolved_target, &dwim_kind, track, quiet)?;
        if !quiet && !force {
            show_local_changes(repo, &index, &target_tree, quiet)?;
        }
        if !quiet {
            eprintln!("Switched to a new branch '{}'", resolved_target);
        }
        return Ok(0);
    }

    // Otherwise resolve as commit-ish for detached HEAD.
    let raw_oid = resolve_checkout_target_oid(repo, &resolved_target)
        .map_err(|_| CliError::fatal(format!("invalid reference: {}", resolved_target)))?;
    let target_commit = peel_to_commit(repo.odb(), &raw_oid)?;
    if is_switch_cmd && !detach {
        if config_bool(repo.config(), "advice.suggestdetachinghead", true) {
            return Err(CliError::fatal(format!(
                "a branch is expected, got commit '{}'\nhint: If you want to detach HEAD at the named commit, try again with the --detach option.",
                resolved_target
            )));
        }
        return Err(CliError::fatal(format!(
            "a branch is expected, got commit '{}'",
            resolved_target
        )));
    }
    let target_tree = peel_to_tree(repo.odb(), &target_commit)?;

    if merge_local && !force {
        checkout_tree_with_merge(
            repo,
            &mut index,
            effective_old_tree_id.as_ref(),
            &target_tree,
            &old_head_label,
            &resolved_target,
            conflict_style,
        )?;
    } else {
        safe_or_forced_checkout_tree(
            repo,
            &mut index,
            effective_old_tree_id.as_ref(),
            &target_tree,
            force,
        )?;
    }
    clear_reuc_extension(&mut index);
    write_index(repo, &mut index)?;
    let _ = rgit_merge_rebase::clear_merge_state(repo.paths());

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
        if !force {
            show_local_changes(repo, &index, &target_tree, quiet)?;
        }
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
    let mut patch = false;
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
            "-p" | "--patch" => patch = true,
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
                        'p' => patch = true,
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
    if pathspec_from_file.is_some() {
        if detach {
            return Err(CliError::fatal(
                "options '--pathspec-from-file' and '--detach' cannot be used together",
            ));
        }
        if patch {
            return Err(CliError::fatal(
                "options '--pathspec-from-file' and '--patch' cannot be used together",
            ));
        }
        if !after_dd_paths.is_empty() || before_dd.len() > 1 {
            return Err(CliError::fatal(
                "'--pathspec-from-file' and pathspec arguments cannot be used together",
            ));
        }
    }
    if patch {
        if let Some(ov) = overlay_explicit {
            let flag = if ov { "--overlay" } else { "--no-overlay" };
            return Err(CliError::fatal(format!(
                "options '-p' and '{}' cannot be used together",
                flag
            )));
        }
        if create_branch.is_some() || orphan_branch.is_some() || detach || track_explicit {
            return Err(CliError::fatal(
                "--patch is incompatible with all other options",
            ));
        }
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

    // Handle `-p` / `--patch` directly: skip DWIM and ambiguous-remote advice (`t2024.6`).
    if patch {
        let (tree_ish, path_args): (Option<&str>, Vec<String>) = if saw_dd {
            (before_dd.first().map(String::as_str), after_dd_paths)
        } else if let Some(first) = before_dd.first() {
            let is_treeish = resolve_rev(&repo, first)
                .ok()
                .and_then(|oid| peel_to_tree(repo.odb(), &oid).ok())
                .is_some();
            if is_treeish && !arg_exists_in_worktree(&repo, first) {
                (Some(first.as_str()), before_dd[1..].to_vec())
            } else {
                (None, before_dd.clone())
            }
        } else {
            (None, Vec::new())
        };
        return run_checkout_patch(
            opts,
            &repo,
            tree_ish,
            &path_args,
            pathspec_from_file.as_deref(),
            pathspec_file_nul,
        );
    }

    // Determine whether this is path-checkout mode vs branch-switch mode.
    // Note: `git checkout <ref> --` (with no paths after `--`) is branch switching (`t2010.3`).
    let explicit_branch_op =
        create_branch.is_some() || orphan_branch.is_some() || detach || track_explicit;
    let is_path_mode = !after_dd_paths.is_empty()
        || ours
        || theirs
        || pathspec_from_file.is_some()
        || overlay_explicit.is_some();

    if explicit_branch_op && is_path_mode {
        if track_explicit {
            return Err(CliError::fatal(
                "'--track' cannot be used with updating paths",
            ));
        }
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
        let (tree_ish, path_args): (Option<&str>, Vec<String>) = if saw_dd {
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
            (tree_ish, after_dd_paths)
        } else if ours || theirs {
            // `--ours` / `--theirs` always check out from the index; positional args without `--`
            // are pathspecs (`git checkout --ours .`, `git checkout --theirs file`, `t7201.29`).
            (None, before_dd)
        } else if pathspec_from_file.is_some() {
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
            (tree_ish, after_dd_paths)
        } else if before_dd.len() >= 2 {
            let first = &before_dd[0];
            let first_is_treeish = resolve_rev(&repo, first)
                .ok()
                .and_then(|oid| peel_to_tree(repo.odb(), &oid).ok())
                .is_some();
            if first_is_treeish && !arg_exists_in_worktree(&repo, first) {
                (Some(first.as_str()), before_dd[1..].to_vec())
            } else {
                (None, before_dd)
            }
        } else {
            (None, before_dd)
        };
        return run_checkout_paths(
            opts,
            &repo,
            tree_ish,
            &path_args,
            pathspec_from_file.as_deref(),
            pathspec_file_nul,
            force,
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
            if track_explicit {
                return Err(CliError::fatal(
                    "'--track' cannot be used with updating paths",
                ));
            }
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
        let is_direct_rev_or_branch = arg == "-"
            || arg.starts_with("@{-")
            || repo
                .refs()
                .resolve(&format!("refs/heads/{}", arg))?
                .is_some()
            || resolve_checkout_target_oid(&repo, arg).is_ok();

        if is_direct_rev_or_branch {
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

        if guess {
            match resolve_dwim_remote_branch(&repo, arg) {
                DwimResolution::Ambiguous(matches) => {
                    return Err(emit_dwim_ambiguous_error(&repo, arg, matches.len(), false));
                }
                DwimResolution::Unique(_) => {
                    if arg_exists_in_worktree(&repo, arg) || arg_exists_in_index(&repo, arg) {
                        return Err(CliError::fatal(format!(
                            "ambiguous argument '{}': both revision and filename\n\
                             Use '--' to separate paths from revisions, like this:\n\
                             'git <command> [<revision>...] -- [<file>...]'",
                            arg
                        )));
                    }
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
                DwimResolution::None => {}
            }
        }

        // Not a branch/rev/DWIM -> try path checkout from index.
        return run_checkout_paths(
            opts,
            &repo,
            None,
            &before_dd,
            None,
            false,
            force,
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
            force,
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
        force,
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
    force: bool,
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

    // `git checkout -m -- <paths>` / `--conflict=<style> -- <paths>`: first unresolve any matched
    // entries recorded in the `REUC` index extension (`t2023.3`–`.4`, `t2030.5`), then restore
    // matched stage-0 paths and recreate conflict markers for matched unmerged paths (`t7201.30`–`.33`).
    if tree_ish.is_none() && recreate_merge && !ours && !theirs {
        let _ = unresolve_paths_from_reuc(&mut index, |p| ps.matches(p, false));
        let stage0_count = restore_matched_stage0_entries(repo, &mut index, &ps)?;
        let conflict_count = recreate_conflicts_from_index(repo, &index, &ps, conflict_style)?;
        if stage0_count == 0 && conflict_count == 0 {
            return Err(CliError::fatal(
                "pathspec did not match any file(s) known to git",
            ));
        }
        write_index(repo, &mut index)?;
        return Ok(0);
    }

    // `git checkout -f <paths>` (from index): warn about unmerged paths and leave their worktree
    // files untouched while restoring all matched stage-0 paths (`t7201.28`).
    if tree_ish.is_none() && force && !ours && !theirs {
        let unmerged: BTreeSet<Vec<u8>> = index
            .entries()
            .iter()
            .filter(|e| e.stage() > 0 && ps.matches(e.path(), false))
            .map(|e| e.path().to_vec())
            .collect();
        let stage0_count = restore_matched_stage0_entries(repo, &mut index, &ps)?;
        if unmerged.is_empty() && stage0_count == 0 {
            return Err(CliError::fatal(
                "pathspec did not match any file(s) known to git",
            ));
        }
        for rel in &unmerged {
            eprintln!("warning: path '{}' is unmerged", String::from_utf8_lossy(rel));
        }
        write_index(repo, &mut index)?;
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
            restore_paths_overlay(repo, &mut index, tid, &ps, true, true, force)?;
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

/// Handles `git checkout -p` / `--patch` without triggering DWIM or ambiguous-remote advice.
fn run_checkout_patch(
    opts: &GlobalOpts,
    repo: &Repo,
    tree_ish: Option<&str>,
    path_args: &[String],
    pathspec_from_file: Option<&Path>,
    pathspec_file_nul: bool,
) -> Result<i32, CliError> {
    let wt = repo.work_tree()?;
    let index = read_or_empty_index(repo)?;
    let norm_paths = normalize_pathspecs_for_repo(repo, path_args)?;
    let ps = build_pathspec(
        opts,
        repo.prefix(),
        &norm_paths,
        pathspec_from_file,
        pathspec_file_nul,
    )?;

    let mut has_diff = false;
    if let Some(spec) = tree_ish {
        let oid = resolve_rev_with_index(repo, Some(&index as &dyn IndexView), spec)?;
        let tid = peel_to_tree(repo.odb(), &oid)?;
        let tree_map = flatten_tree(repo.odb(), &tid)?;
        for (path, (mode, blob_oid)) in tree_map {
            if !ps.matches(&path, false) {
                continue;
            }
            let fs_path = join_wt(wt, &path);
            let Ok(meta) = fs::symlink_metadata(&fs_path) else {
                has_diff = true;
                break;
            };
            if meta.is_file() && mode != 0o120000 && mode != 0o160000 {
                let wt_bytes = fs::read(&fs_path)?;
                let tree_bytes = read_blob_bytes(repo.odb(), &blob_oid)?;
                if wt_bytes != tree_bytes {
                    has_diff = true;
                    break;
                }
            } else {
                has_diff = true;
                break;
            }
        }
    } else {
        for e in index.entries() {
            if e.stage() != 0 || !ps.matches(e.path(), false) {
                continue;
            }
            if is_index_entry_dirty_in_wt(e, wt)? {
                has_diff = true;
                break;
            }
        }
    }

    if !has_diff {
        println!("No changes.");
        return Ok(0);
    }

    Err(CliError::fatal("interactive --patch checkout is not supported"))
}

// ============================================================================
// `git switch`
// ============================================================================

fn check_no_operation_in_progress(repo: &Repo) -> Result<(), CliError> {
    let gd = repo.paths().git_dir();
    if gd.join("MERGE_HEAD").exists() {
        return Err(CliError::fatal("cannot switch branch while merging"));
    }
    if gd.join("CHERRY_PICK_HEAD").exists() {
        return Err(CliError::fatal("cannot switch branch while cherry-picking"));
    }
    if gd.join("REVERT_HEAD").exists() {
        return Err(CliError::fatal("cannot switch branch while reverting"));
    }
    if gd.join("REBASE_HEAD").exists()
        || gd.join("rebase-merge").exists()
        || gd.join("rebase-apply").exists()
    {
        return Err(CliError::fatal("cannot switch branch while rebasing"));
    }
    if gd.join("BISECT_LOG").exists() {
        return Err(CliError::fatal("cannot switch branch while bisecting"));
    }
    Ok(())
}

pub(crate) fn cmd_switch(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut create_branch: Option<String> = None;
    let mut force_create_branch = false;
    let mut orphan_branch: Option<String> = None;
    let mut detach = false;
    let mut force = false;
    let mut merge_flag = false;
    let mut conflict_style_arg: Option<String> = None;
    let mut track = TrackMode::Auto;
    let mut track_explicit = false;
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
            "--ignore-other-worktrees" => ignore_other_worktrees = true,
            "-q" | "--quiet" => quiet = true,
            "--recurse-submodules" | "--no-recurse-submodules" | "--progress" | "--no-progress" => {
            }
            "-" => positionals.push("-".to_string()),
            s if s.starts_with("-c") && s.len() > 2 => {
                create_branch = Some(s[2..].to_string());
                force_create_branch = false;
            }
            s if s.starts_with("-C") && s.len() > 2 => {
                create_branch = Some(s[2..].to_string());
                force_create_branch = true;
            }
            s if s.starts_with('-') && s.len() > 1 && !s.starts_with("--") => {
                for ch in s[1..].chars() {
                    match ch {
                        'd' => detach = true,
                        'f' => force = true,
                        'm' => merge_flag = true,
                        't' => {
                            track = TrackMode::Direct;
                            track_explicit = true;
                        }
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
    if orphan_branch.is_some() && track_explicit {
        return Err(CliError::fatal(
            "options '--orphan' and '--track' cannot be used together",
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
    check_no_operation_in_progress(&repo)?;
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
    let mut patch = false;
    let mut conflict_style_arg: Option<String> = None;
    let mut overlay = false;
    let mut quiet = false;
    let mut ignore_unmerged = false;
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
            "-p" | "--patch" => patch = true,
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
            "-q" | "--quiet" => quiet = true,
            "--ignore-unmerged" => ignore_unmerged = true,
            "--recurse-submodules" | "--no-recurse-submodules" | "--progress" | "--no-progress" => {
            }
            s if s.starts_with('-') && s.len() > 1 && !s.starts_with("--") => {
                for ch in s[1..].chars() {
                    match ch {
                        'S' => staged = true,
                        'W' => worktree = true,
                        'm' => merge_flag = true,
                        'p' => patch = true,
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
    if pathspec_from_file.is_some() {
        if patch {
            return Err(CliError::fatal(
                "options '--pathspec-from-file' and '--patch' cannot be used together",
            ));
        }
        if !positionals.is_empty() {
            return Err(CliError::fatal(
                "'--pathspec-from-file' and pathspec arguments cannot be used together",
            ));
        }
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
    if ps.is_empty() {
        return Err(CliError::fatal("you must specify path(s) to restore"));
    }

    if patch {
        return Err(CliError::fatal("interactive --patch restore is not supported"));
    }

    if merge_flag {
        let _ = unresolve_paths_from_reuc(&mut index, |p| ps.matches(p, false));
        let stage0_count = restore_matched_stage0_entries(&repo, &mut index, &ps)?;
        let conflict_count = recreate_conflicts_from_index(&repo, &index, &ps, conflict_style)?;
        if stage0_count == 0 && conflict_count == 0 {
            return Err(CliError::fatal(
                "pathspec did not match any file(s) known to git",
            ));
        }
        write_index(&repo, &mut index)?;
        return Ok(0);
    }

    let source_oid = match source_arg.as_deref() {
        Some(spec) => {
            let oid = resolve_rev_with_index(&repo, Some(&index as &dyn IndexView), spec)?;
            Some(peel_to_tree(repo.odb(), &oid)?)
        }
        None => None,
    };

    if ignore_unmerged && source_oid.is_none() && !staged && !ours && !theirs {
        let unmerged: BTreeSet<Vec<u8>> = index
            .entries()
            .iter()
            .filter(|e| e.stage() > 0 && ps.matches(e.path(), false))
            .map(|e| e.path().to_vec())
            .collect();
        let stage0_count = restore_matched_stage0_entries(&repo, &mut index, &ps)?;
        if unmerged.is_empty() && stage0_count == 0 {
            return Err(CliError::fatal(
                "pathspec did not match any file(s) known to git",
            ));
        }
        if !quiet {
            for rel in &unmerged {
                eprintln!("warning: path '{}' is unmerged", String::from_utf8_lossy(rel));
            }
        }
        write_index(&repo, &mut index)?;
        return Ok(0);
    }

    if overlay {
        let tree_id = match source_oid {
            Some(t) => t,
            None => read_head_tree_oid(&repo)?
                .ok_or_else(|| CliError::fatal("could not resolve HEAD"))?,
        };
        restore_paths_overlay(&repo, &mut index, &tree_id, &ps, staged, worktree, false)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn make_test_repo(tag: &str) -> (PathBuf, ObjectId) {
        let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rgit-cli-co-test-{}-{}-{}",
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
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n\
             [user]\n\tname = Test User\n\temail = test@example.com\n",
        )
        .unwrap();

        fs::write(root.join("file.txt"), b"hello\n").unwrap();
        let opts = opts_for(&root);
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["file.txt"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-q", "-m", "initial"])).unwrap(),
            0
        );
        let repo = Repo::open(&opts).unwrap();
        let commit_id = read_head_commit_oid(&repo).unwrap().unwrap();
        (root, commit_id)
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

    fn set_cfg(root: &Path, key: &str, val: &str) {
        Config::set_in_file(&root.join(".git/config"), key, val, true).unwrap();
    }

    fn get_cfg(root: &Path, key: &str) -> Option<String> {
        Config::from_file(&root.join(".git/config")).unwrap().get(key)
    }

    #[test]
    fn refspec_forward_and_reverse_mapping() {
        assert_eq!(
            map_refspec_forward("+refs/heads/*:refs/remotes/origin/*", "refs/heads/foo/bar"),
            Some("refs/remotes/origin/foo/bar".to_string())
        );
        assert_eq!(
            map_refspec_reverse("+refs/heads/*:refs/remotes/other_b/*", "refs/remotes/other_b/baz"),
            Some("refs/heads/baz".to_string())
        );
        assert_eq!(
            map_refspec_forward(
                "+refs/heads/*:refs/remotes/extra_dir/repo_c/extra_dir/*",
                "refs/heads/spam"
            ),
            Some("refs/remotes/extra_dir/repo_c/extra_dir/spam".to_string())
        );
        assert_eq!(
            map_refspec_reverse(
                "+refs/heads/*:refs/remotes/extra_dir/repo_c/extra_dir/*",
                "refs/remotes/extra_dir/repo_c/extra_dir/spam"
            ),
            Some("refs/heads/spam".to_string())
        );
        assert_eq!(
            map_refspec_forward("+refs/heads/*:refs/repo_d/*", "refs/heads/eggs"),
            Some("refs/repo_d/eggs".to_string())
        );
        assert_eq!(
            map_refspec_reverse("+refs/heads/*:refs/repo_d/*", "refs/repo_d/eggs"),
            Some("refs/heads/eggs".to_string())
        );
        // Exact match without wildcard and negative refspec rejection.
        assert_eq!(
            map_refspec_forward("refs/heads/main:refs/remotes/r/main", "refs/heads/main"),
            Some("refs/remotes/r/main".to_string())
        );
        assert_eq!(
            map_refspec_forward("^refs/heads/*:refs/remotes/r/*", "refs/heads/main"),
            None
        );
        assert_eq!(
            map_refspec_reverse("^refs/heads/main", "refs/remotes/r/main"),
            None
        );
    }

    #[test]
    fn dwim_multi_remote_ambiguity_default_remote_and_unconventional_refspecs() {
        let (root, oid) = make_test_repo("dwim");
        set_cfg(&root, "remote.repo_a.fetch", "+refs/heads/*:refs/remotes/repo_a/*");
        set_cfg(&root, "remote.repo_b.fetch", "+refs/heads/*:refs/remotes/other_b/*");
        set_cfg(
            &root,
            "remote.repo_c.fetch",
            "+refs/heads/*:refs/remotes/extra_dir/repo_c/extra_dir/*",
        );
        set_cfg(&root, "remote.repo_d.fetch", "+refs/heads/*:refs/repo_d/*");

        let opts = opts_for(&root);
        let repo = Repo::open(&opts).unwrap();
        for r in [
            "refs/remotes/repo_a/shared",
            "refs/remotes/other_b/shared",
            "refs/remotes/other_b/only_b",
            "refs/remotes/extra_dir/repo_c/extra_dir/spam",
            "refs/repo_d/eggs",
            "refs/remotes/unconfigured/ghost",
        ] {
            repo.refs()
                .update(&RefName::new(r).unwrap(), &oid, None, None)
                .unwrap();
        }

        // Multi-remote ambiguity returns Ambiguous with both matches.
        match resolve_dwim_remote_branch(&repo, "shared") {
            DwimResolution::Ambiguous(ms) => assert_eq!(ms.len(), 2),
            other => panic!("expected Ambiguous, got {:?}", other),
        }

        // `checkout.defaultRemote` disambiguates to the configured remote.
        let mut def_opts = opts.clone();
        def_opts
            .config_overrides
            .push(("checkout.defaultRemote".to_string(), Some("repo_b".to_string())));
        let def_repo = Repo::open(&def_opts).unwrap();
        match resolve_dwim_remote_branch(&def_repo, "shared") {
            DwimResolution::Unique(m) => {
                assert_eq!(m.remote, "repo_b");
                assert_eq!(m.remote_branch, "shared");
                assert_eq!(m.tracking_ref, "refs/remotes/other_b/shared");
            }
            other => panic!("expected Unique via defaultRemote, got {:?}", other),
        }

        // Unconventional fetch refspecs resolve uniquely without double-counting `other_b`.
        match resolve_dwim_remote_branch(&repo, "only_b") {
            DwimResolution::Unique(m) => {
                assert_eq!(m.remote, "repo_b");
                assert_eq!(m.tracking_ref, "refs/remotes/other_b/only_b");
            }
            other => panic!("expected Unique for only_b, got {:?}", other),
        }
        match resolve_dwim_remote_branch(&repo, "spam") {
            DwimResolution::Unique(m) => {
                assert_eq!(m.remote, "repo_c");
                assert_eq!(m.tracking_ref, "refs/remotes/extra_dir/repo_c/extra_dir/spam");
            }
            other => panic!("expected Unique for spam, got {:?}", other),
        }
        match resolve_dwim_remote_branch(&repo, "eggs") {
            DwimResolution::Unique(m) => {
                assert_eq!(m.remote, "repo_d");
                assert_eq!(m.tracking_ref, "refs/repo_d/eggs");
            }
            other => panic!("expected Unique for eggs, got {:?}", other),
        }

        // Fallback picks up unconfigured `refs/remotes/<r>/<branch>`.
        match resolve_dwim_remote_branch(&repo, "ghost") {
            DwimResolution::Unique(m) => {
                assert_eq!(m.remote, "unconfigured");
                assert_eq!(m.tracking_ref, "refs/remotes/unconfigured/ghost");
            }
            other => panic!("expected Unique for ghost, got {:?}", other),
        }

        // Reverse lookup through `resolve_tracking_ref_source`.
        assert_eq!(
            resolve_tracking_ref_source(&repo, "refs/repo_d/eggs"),
            Some(("repo_d".into(), "eggs".into(), "refs/repo_d/eggs".into()))
        );
        assert_eq!(
            resolve_tracking_ref_source(&repo, "remotes/other_b/only_b"),
            Some((
                "repo_b".into(),
                "only_b".into(),
                "refs/remotes/other_b/only_b".into()
            ))
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn track_modes_and_auto_setup_merge_matrix() {
        let (root, oid) = make_test_repo("track-matrix");
        set_cfg(&root, "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/*");
        set_cfg(&root, "branch.tracked.remote", "origin");
        set_cfg(&root, "branch.tracked.merge", "refs/heads/upstream-topic");

        let opts = opts_for(&root);
        {
            let repo = Repo::open(&opts).unwrap();
            repo.refs()
                .update(&RefName::new("refs/heads/tracked").unwrap(), &oid, None, None)
                .unwrap();
            repo.refs()
                .update(
                    &RefName::new("refs/remotes/origin/feat").unwrap(),
                    &oid,
                    None,
                    None,
                )
                .unwrap();
        }

        // 1. autoSetupMerge = false: Auto does not track remote, but --track=direct overrides.
        set_cfg(&root, "branch.autoSetupMerge", "false");
        assert_eq!(
            cmd_checkout(&opts, &v(&["-q", "-b", "f_auto", "origin/feat"])).unwrap(),
            0
        );
        assert_eq!(get_cfg(&root, "branch.f_auto.remote"), None);
        assert_eq!(
            cmd_checkout(&opts, &v(&["-q", "--track", "-b", "f_dir", "origin/feat"])).unwrap(),
            0
        );
        assert_eq!(get_cfg(&root, "branch.f_dir.remote").as_deref(), Some("origin"));
        assert_eq!(
            get_cfg(&root, "branch.f_dir.merge").as_deref(),
            Some("refs/heads/feat")
        );

        // 2. autoSetupMerge = true: tracks remote, does not track local; --no-track suppresses remote.
        set_cfg(&root, "branch.autoSetupMerge", "true");
        assert_eq!(
            cmd_checkout(&opts, &v(&["-q", "-b", "t_rem", "origin/feat"])).unwrap(),
            0
        );
        assert_eq!(get_cfg(&root, "branch.t_rem.remote").as_deref(), Some("origin"));
        assert_eq!(
            cmd_checkout(&opts, &v(&["-q", "--no-track", "-b", "t_notrack", "origin/feat"]))
                .unwrap(),
            0
        );
        assert_eq!(get_cfg(&root, "branch.t_notrack.remote"), None);
        assert_eq!(
            cmd_checkout(&opts, &v(&["-q", "-b", "t_loc", "tracked"])).unwrap(),
            0
        );
        assert_eq!(get_cfg(&root, "branch.t_loc.remote"), None);

        // 3. autoSetupMerge = simple: tracks remote only when branch name matches remote branch.
        set_cfg(&root, "branch.autoSetupMerge", "simple");
        assert_eq!(
            cmd_checkout(&opts, &v(&["-q", "-b", "different", "origin/feat"])).unwrap(),
            0
        );
        assert_eq!(get_cfg(&root, "branch.different.remote"), None);
        assert_eq!(
            cmd_checkout(&opts, &v(&["-q", "-b", "feat", "origin/feat"])).unwrap(),
            0
        );
        assert_eq!(get_cfg(&root, "branch.feat.remote").as_deref(), Some("origin"));
        assert_eq!(
            get_cfg(&root, "branch.feat.merge").as_deref(),
            Some("refs/heads/feat")
        );

        // 4. autoSetupMerge = always: tracks local branch (including implicit HEAD!).
        set_cfg(&root, "branch.autoSetupMerge", "always");
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "main"])).unwrap(), 0);
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "-b", "from_head"])).unwrap(), 0);
        assert_eq!(get_cfg(&root, "branch.from_head.remote").as_deref(), Some("."));
        assert_eq!(
            get_cfg(&root, "branch.from_head.merge").as_deref(),
            Some("refs/heads/main")
        );

        // 5. autoSetupMerge = inherit + --track=inherit / --track=direct overrides.
        set_cfg(&root, "branch.autoSetupMerge", "inherit");
        // Inherits upstream from `tracked`.
        assert_eq!(
            cmd_checkout(&opts, &v(&["-q", "-b", "inh_auto", "tracked"])).unwrap(),
            0
        );
        assert_eq!(
            get_cfg(&root, "branch.inh_auto.remote").as_deref(),
            Some("origin")
        );
        assert_eq!(
            get_cfg(&root, "branch.inh_auto.merge").as_deref(),
            Some("refs/heads/upstream-topic")
        );
        // Leaves tracking unset when source local branch (`main`) has no upstream (never `.`).
        assert_eq!(
            cmd_checkout(&opts, &v(&["-q", "-b", "inh_empty", "main"])).unwrap(),
            0
        );
        assert_eq!(get_cfg(&root, "branch.inh_empty.remote"), None);
        assert_eq!(get_cfg(&root, "branch.inh_empty.merge"), None);
        // Explicit --track=inherit on untracked source also leaves tracking unset.
        assert_eq!(
            cmd_checkout(&opts, &v(&["-q", "--track=inherit", "-b", "inh_exp_empty", "main"]))
                .unwrap(),
            0
        );
        assert_eq!(get_cfg(&root, "branch.inh_exp_empty.remote"), None);
        // Explicit --track and --track=direct override autoSetupMerge=inherit to `.`.
        assert_eq!(
            cmd_checkout(&opts, &v(&["-q", "--track", "-b", "ovr1", "tracked"])).unwrap(),
            0
        );
        assert_eq!(get_cfg(&root, "branch.ovr1.remote").as_deref(), Some("."));
        assert_eq!(
            get_cfg(&root, "branch.ovr1.merge").as_deref(),
            Some("refs/heads/tracked")
        );
        assert_eq!(
            cmd_switch(&opts, &v(&["-q", "--track=direct", "-c", "ovr2", "tracked"])).unwrap(),
            0
        );
        assert_eq!(get_cfg(&root, "branch.ovr2.remote").as_deref(), Some("."));
        assert_eq!(
            get_cfg(&root, "branch.ovr2.merge").as_deref(),
            Some("refs/heads/tracked")
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn track_validation_synthesis_and_switch_in_progress_guards() {
        let (root, oid) = make_test_repo("guards");
        set_cfg(&root, "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/*");
        let opts = opts_for(&root);
        {
            let repo = Repo::open(&opts).unwrap();
            repo.refs()
                .update(&RefName::new("refs/tags/v1").unwrap(), &oid, None, None)
                .unwrap();
            repo.refs()
                .update(
                    &RefName::new("refs/remotes/origin/koala/bear").unwrap(),
                    &oid,
                    None,
                    None,
                )
                .unwrap();
        }

        // `--track -b <br> <ref> <path>` fails with `'--track' cannot be used with updating paths`.
        let err = cmd_checkout(&opts, &v(&["--track", "-b", "b2", "main", "file.txt"])).unwrap_err();
        assert!(err.message.contains("cannot be used with updating paths"));

        // `--track <local>` without `-b` fails with `missing branch name; try -b`.
        let err = cmd_checkout(&opts, &v(&["--track", "main"])).unwrap_err();
        assert!(err.message.contains("missing branch name; try -b"));

        // `--track <remote-ref>` without `-b` auto-synthesizes `-b koala/bear`.
        assert_eq!(
            cmd_checkout(&opts, &v(&["-q", "--track", "remotes/origin/koala/bear"])).unwrap(),
            0
        );
        assert_eq!(
            get_cfg(&root, "branch.koala/bear.remote").as_deref(),
            Some("origin")
        );
        assert_eq!(
            get_cfg(&root, "branch.koala/bear.merge").as_deref(),
            Some("refs/heads/koala/bear")
        );

        // Explicit `--track` from detached HEAD or tag fails upfront without creating the branch.
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "--detach", "main"])).unwrap(), 0);
        assert!(cmd_checkout(&opts, &v(&["--track", "-b", "bad1"])).is_err());
        assert!(cmd_checkout(&opts, &v(&["--track", "-b", "bad2", "v1"])).is_err());
        let repo = Repo::open(&opts).unwrap();
        assert!(repo.refs().resolve("refs/heads/bad1").unwrap().is_none());
        assert!(repo.refs().resolve("refs/heads/bad2").unwrap().is_none());

        // `git switch` respects `advice.suggestDetachingHead`.
        let err_with_hint = cmd_switch(&opts, &v(&["main^{commit}"])).unwrap_err();
        assert!(err_with_hint.message.contains("--detach"));
        let mut no_hint_opts = opts.clone();
        no_hint_opts.config_overrides.push((
            "advice.suggestDetachingHead".to_string(),
            Some("false".to_string()),
        ));
        let err_no_hint = cmd_switch(&no_hint_opts, &v(&["main^{commit}"])).unwrap_err();
        assert!(!err_no_hint.message.contains("--detach"));

        // `git switch` refuses switching when an operation state file/dir is present.
        for marker in [
            "MERGE_HEAD",
            "CHERRY_PICK_HEAD",
            "REVERT_HEAD",
            "REBASE_HEAD",
            "rebase-merge",
            "rebase-apply",
            "BISECT_LOG",
        ] {
            let p = root.join(".git").join(marker);
            fs::write(&p, b"dummy\n").unwrap();
            assert!(
                cmd_switch(&opts, &v(&["-q", "main"])).is_err(),
                "switch should fail while {} exists",
                marker
            );
            fs::remove_file(&p).unwrap();
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn checkout_merge_rename_conflict_stages_and_styles() {
        let (root, _) = make_test_repo("merge_rename");
        let opts = opts_for(&root);

        // Set up `main` matching t7201 fixture: same, one (1..8), two (a..e).
        fs::write(root.join("same"), b"x\ny\nz\n").unwrap();
        fs::write(root.join("one"), b"1\n2\n3\n4\n5\n6\n7\n8\n").unwrap();
        fs::write(root.join("two"), b"a\nb\nc\nd\ne\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["same", "one", "two"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-m", "base"])).unwrap(),
            0
        );

        // Branch `renamer`: rename one -> uno (removing line 2) and modify two.
        assert_eq!(
            cmd_checkout(&opts, &v(&["-q", "-b", "renamer"])).unwrap(),
            0
        );
        fs::remove_file(root.join("one")).unwrap();
        fs::write(root.join("uno"), b"1\n3\n4\n5\n6\n7\n8\n").unwrap();
        fs::write(root.join("two"), b"a\nb\nc\nd\ne\nf\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["-A"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-m", "renamer"])).unwrap(),
            0
        );

        // Branch `simple`: delete one, modify two to `a\nc\ne\n`.
        assert_eq!(
            cmd_checkout(&opts, &v(&["-q", "-b", "simple", "main"])).unwrap(),
            0
        );
        fs::remove_file(root.join("one")).unwrap();
        fs::write(root.join("two"), b"a\nc\ne\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["-A"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-m", "simple"])).unwrap(),
            0
        );

        // 1. Clean rename merge: dirty `one` (`1 2 3 4 5 7 8`) merges into `uno` (`1 3 4 5 7 8`).
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "-f", "main"])).unwrap(), 0);
        fs::write(root.join("one"), b"1\n2\n3\n4\n5\n7\n8\n").unwrap();
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "-m", "renamer"])).unwrap(), 0);
        assert!(!root.join("one").exists());
        assert_eq!(
            fs::read_to_string(root.join("uno")).unwrap(),
            "1\n3\n4\n5\n7\n8\n"
        );
        // Stage-0 index matches `renamer` (so `git diff --cached` is empty).
        let repo = Repo::open(&opts).unwrap();
        let idx = read_or_empty_index(&repo).unwrap();
        let renamer_tree =
            peel_to_tree(repo.odb(), &resolve_rev(&repo, "renamer").unwrap()).unwrap();
        let renamer_map = flatten_tree(repo.odb(), &renamer_tree).unwrap();
        assert_eq!(
            idx.get(b"uno", 0).map(|e| *e.id()),
            renamer_map.get(b"uno".as_slice()).map(|(_, id)| *id)
        );

        // 2. Conflicting rename merge: verify stages 1 (main:one), 2 (renamer:uno), 3 (local).
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "-f", "main"])).unwrap(), 0);
        let local_one = b"1\nT\n3\n4\n5\n6\nS\n8\n";
        fs::write(root.join("one"), local_one).unwrap();
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "-m", "renamer"])).unwrap(), 0);
        assert!(!root.join("one").exists());
        let repo = Repo::open(&opts).unwrap();
        let idx = read_or_empty_index(&repo).unwrap();
        let main_tree = peel_to_tree(repo.odb(), &resolve_rev(&repo, "main").unwrap()).unwrap();
        let main_map = flatten_tree(repo.odb(), &main_tree).unwrap();
        assert_eq!(
            idx.get(b"uno", 1).map(|e| *e.id()),
            main_map.get(b"one".as_slice()).map(|(_, id)| *id)
        );
        assert_eq!(
            idx.get(b"uno", 2).map(|e| *e.id()),
            renamer_map.get(b"uno".as_slice()).map(|(_, id)| *id)
        );
        let stage3_oid = idx.get(b"uno", 3).expect("stage 3 must exist").id();
        assert_eq!(read_blob_bytes(repo.odb(), stage3_oid).unwrap(), local_one);
        let uno_wt = fs::read_to_string(root.join("uno")).unwrap();
        assert!(uno_wt.contains("<<<<<<< renamer\n"));
        assert!(uno_wt.contains(">>>>>>> local\n"));

        // 3. Conflict marker labels for merge, diff3, and zdiff3 styles.
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "-f", "main"])).unwrap(), 0);
        fs::write(root.join("two"), b"b\nd\n").unwrap();
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "-m", "simple"])).unwrap(), 0);
        assert_eq!(
            fs::read_to_string(root.join("two")).unwrap(),
            "<<<<<<< simple\na\nc\ne\n=======\nb\nd\n>>>>>>> local\n"
        );

        assert_eq!(cmd_checkout(&opts, &v(&["-q", "-f", "main"])).unwrap(), 0);
        fs::write(root.join("two"), b"b\nd\n").unwrap();
        assert_eq!(
            cmd_checkout(&opts, &v(&["-q", "--merge", "--conflict=diff3", "simple"])).unwrap(),
            0
        );
        assert_eq!(
            fs::read_to_string(root.join("two")).unwrap(),
            "<<<<<<< simple\na\nc\ne\n||||||| main\na\nb\nc\nd\ne\n=======\nb\nd\n>>>>>>> local\n"
        );

        assert_eq!(cmd_checkout(&opts, &v(&["-q", "-f", "main"])).unwrap(), 0);
        fs::write(root.join("two"), b"b\nd\n").unwrap();
        assert_eq!(
            cmd_checkout(&opts, &v(&["-q", "--merge", "--conflict=zdiff3", "simple"])).unwrap(),
            0
        );
        let zdiff3_wt = fs::read_to_string(root.join("two")).unwrap();
        assert!(zdiff3_wt.contains("<<<<<<< simple\n"));
        assert!(zdiff3_wt.contains("||||||| main\n"));
        assert!(zdiff3_wt.contains(">>>>>>> local\n"));

        // 4. Staged deletion overwrite diagnostic formats upstream "overwritten by checkout".
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "-f", "main"])).unwrap(), 0);
        assert_eq!(
            crate::cmd::worktree::run(&opts, "rm", &v(&["two"])).unwrap(),
            0
        );
        let err = cmd_checkout(&opts, &v(&["simple"])).unwrap_err();
        assert!(
            err.message.contains("would be overwritten by checkout"),
            "unexpected overwrite message: {}",
            err.message
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn checkout_unmerged_paths_force_ours_theirs_and_merge() {
        let (root, _) = make_test_repo("unmerged_paths");
        let opts = opts_for(&root);

        let setup_conflicts = || {
            let repo = Repo::open(&opts).unwrap();
            let o = repo.odb().write(ObjectKind::Blob, b"original\n").unwrap();
            let a = repo.odb().write(ObjectKind::Blob, b"ourside\n").unwrap();
            let b = repo.odb().write(ObjectKind::Blob, b"theirside\n").unwrap();
            let mut idx = Index::new();
            idx.insert(IndexEntry::new(
                StatData::default(),
                0o100644,
                a,
                0,
                b"fild".to_vec(),
                EntryFlags::new(),
            ));
            idx.insert(IndexEntry::new(
                StatData::default(),
                0o100644,
                o,
                1,
                b"file".to_vec(),
                EntryFlags::new(),
            ));
            idx.insert(IndexEntry::new(
                StatData::default(),
                0o100644,
                a,
                2,
                b"file".to_vec(),
                EntryFlags::new(),
            ));
            idx.insert(IndexEntry::new(
                StatData::default(),
                0o100644,
                b,
                3,
                b"file".to_vec(),
                EntryFlags::new(),
            ));
            idx.insert(IndexEntry::new(
                StatData::default(),
                0o100644,
                a,
                0,
                b"filf".to_vec(),
                EntryFlags::new(),
            ));
            write_index(&repo, &mut idx).unwrap();
            fs::write(root.join("fild"), b"none of the above\n").unwrap();
            fs::write(root.join("file"), b"none of the above\n").unwrap();
            fs::write(root.join("filf"), b"none of the above\n").unwrap();
        };

        // 1. Plain checkout fails without touching any files.
        setup_conflicts();
        assert!(cmd_checkout(&opts, &v(&["fild", "file", "filf"])).is_err());
        assert_eq!(
            fs::read_to_string(root.join("fild")).unwrap(),
            "none of the above\n"
        );
        assert_eq!(
            fs::read_to_string(root.join("file")).unwrap(),
            "none of the above\n"
        );

        // 2. `checkout -f` warns/skips unmerged `file` while restoring stage-0 `fild` & `filf`.
        setup_conflicts();
        assert_eq!(
            cmd_checkout(&opts, &v(&["-f", "fild", "file", "filf"])).unwrap(),
            0
        );
        assert_eq!(fs::read_to_string(root.join("fild")).unwrap(), "ourside\n");
        assert_eq!(fs::read_to_string(root.join("filf")).unwrap(), "ourside\n");
        assert_eq!(
            fs::read_to_string(root.join("file")).unwrap(),
            "none of the above\n"
        );

        // 3. `checkout --ours .` and `checkout --theirs file` without `--`.
        setup_conflicts();
        assert_eq!(cmd_checkout(&opts, &v(&["--ours", "."])).unwrap(), 0);
        assert_eq!(fs::read_to_string(root.join("fild")).unwrap(), "ourside\n");
        assert_eq!(fs::read_to_string(root.join("filf")).unwrap(), "ourside\n");
        assert_eq!(fs::read_to_string(root.join("file")).unwrap(), "ourside\n");
        assert_eq!(cmd_checkout(&opts, &v(&["--theirs", "file"])).unwrap(), 0);
        assert_eq!(
            fs::read_to_string(root.join("file")).unwrap(),
            "theirside\n"
        );

        // 4. `checkout -m -- fild file filf` & `--conflict=diff3` restore stage-0 + recreate conflicts.
        setup_conflicts();
        assert_eq!(
            cmd_checkout(&opts, &v(&["-m", "--", "fild", "file", "filf"])).unwrap(),
            0
        );
        assert_eq!(fs::read_to_string(root.join("fild")).unwrap(), "ourside\n");
        assert_eq!(fs::read_to_string(root.join("filf")).unwrap(), "ourside\n");
        assert_eq!(
            fs::read_to_string(root.join("file")).unwrap(),
            "<<<<<<< ours\nourside\n=======\ntheirside\n>>>>>>> theirs\n"
        );

        setup_conflicts();
        assert_eq!(
            cmd_checkout(
                &opts,
                &v(&["--conflict=diff3", "--", "fild", "file", "filf"])
            )
            .unwrap(),
            0
        );
        assert_eq!(fs::read_to_string(root.join("fild")).unwrap(), "ourside\n");
        assert_eq!(fs::read_to_string(root.join("filf")).unwrap(), "ourside\n");
        assert_eq!(
            fs::read_to_string(root.join("file")).unwrap(),
            "<<<<<<< ours\nourside\n||||||| base\noriginal\n=======\ntheirside\n>>>>>>> theirs\n"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn checkout_tree_paths_preserves_up_to_date_mtime() {
        let (root, _c1) = make_test_repo("mtime");
        let opts = opts_for(&root);

        // Commit 1 already has `file.txt` = "hello\n". Add `other.txt` in commit 1b, then modify
        // only `other.txt` in commit 2 while leaving `file.txt` identical.
        fs::write(root.join("other.txt"), b"v1\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["other.txt"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-q", "-m", "add other"])).unwrap(),
            0
        );
        fs::write(root.join("other.txt"), b"v2\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["other.txt"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-q", "-m", "update other"])).unwrap(),
            0
        );

        // Backdate `file.txt` mtime by 120s and refresh the index stat cache so `file.txt` is clean.
        let past = std::time::SystemTime::now() - std::time::Duration::from_secs(120);
        fs::File::options()
            .write(true)
            .open(root.join("file.txt"))
            .unwrap()
            .set_modified(past)
            .unwrap();
        assert_eq!(
            crate::cmd::index::run(&opts, "update-index", &v(&["--refresh"])).unwrap(),
            0
        );
        let before_mtime = fs::metadata(root.join("file.txt")).unwrap().modified().unwrap();

        // Checking out HEAD~1 for both paths must update `other.txt` but NOT rewrite `file.txt`.
        assert_eq!(
            cmd_checkout(&opts, &v(&["HEAD~1", "--", "file.txt", "other.txt"])).unwrap(),
            0
        );
        let after_mtime = fs::metadata(root.join("file.txt")).unwrap().modified().unwrap();
        assert_eq!(
            before_mtime, after_mtime,
            "up-to-date path mtime must be preserved"
        );
        assert_eq!(fs::read_to_string(root.join("other.txt")).unwrap(), "v1\n");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn checkout_m_unresolves_from_reuc_and_preserves_untracked() {
        let (root, _c1) = make_test_repo("reuc-untracked");
        let opts = opts_for(&root);

        // Create diverged branch `side` that modifies `file.txt` AND adds `untracked.txt`.
        assert_eq!(cmd_checkout(&opts, &v(&["-b", "side"])).unwrap(), 0);
        fs::write(root.join("file.txt"), b"theirs\n").unwrap();
        fs::write(root.join("untracked.txt"), b"from side\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["file.txt", "untracked.txt"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-q", "-m", "side"])).unwrap(),
            0
        );

        // On `main`, modify `file.txt` differently.
        assert_eq!(cmd_checkout(&opts, &v(&["main"])).unwrap(), 0);
        fs::write(root.join("file.txt"), b"ours\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["file.txt"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-q", "-m", "ours"])).unwrap(),
            0
        );

        // 1. Untracked file preservation on `checkout -m side`.
        fs::write(root.join("untracked.txt"), b"precious\n").unwrap();
        let err = cmd_checkout(&opts, &v(&["-m", "side"])).unwrap_err();
        assert!(
            err.message.contains("untracked working tree files would be overwritten"),
            "unexpected error: {}",
            err.message
        );
        assert_eq!(
            fs::read_to_string(root.join("untracked.txt")).unwrap(),
            "precious\n"
        );

        // Also verify untracked directory preservation when target has a file at that path.
        fs::remove_file(root.join("untracked.txt")).unwrap();
        fs::create_dir_all(root.join("untracked.txt")).unwrap();
        fs::write(root.join("untracked.txt/nested"), b"nested\n").unwrap();
        let err = cmd_checkout(&opts, &v(&["-m", "side"])).unwrap_err();
        assert!(
            err.message.contains("would lose untracked files"),
            "unexpected dir error: {}",
            err.message
        );
        assert_eq!(
            fs::read_to_string(root.join("untracked.txt/nested")).unwrap(),
            "nested\n"
        );
        fs::remove_dir_all(root.join("untracked.txt")).unwrap();

        // 2. Merge `side` -> conflict on `file.txt`, resolve via `add` (writes REUC),
        // then `checkout -m -- file.txt` unresolves back to stages 1/2/3 + conflict markers.
        assert_eq!(
            crate::cmd::merge::run(&opts, "merge", &v(&["side"])).unwrap(),
            1
        );
        fs::write(root.join("file.txt"), b"resolved\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["file.txt"])).unwrap(),
            0
        );
        let idx = Index::read(&root.join(".git/index")).unwrap();
        assert!(!idx.has_conflicts());
        assert!(!crate::cmd::index::collect_reuc_oids(&idx).is_empty());

        assert_eq!(
            cmd_checkout(&opts, &v(&["-m", "--", "file.txt"])).unwrap(),
            0
        );
        let idx = Index::read(&root.join(".git/index")).unwrap();
        assert!(idx.get(b"file.txt", 1).is_some());
        assert!(idx.get(b"file.txt", 2).is_some());
        assert!(idx.get(b"file.txt", 3).is_some());
        assert!(crate::cmd::index::collect_reuc_oids(&idx).is_empty());
        let wt_body = fs::read_to_string(root.join("file.txt")).unwrap();
        assert!(wt_body.contains("<<<<<<< ours\nours\n=======\ntheirs\n>>>>>>> theirs\n"));

        // 3. Re-resolve, then verify switching branches clears REUC.
        fs::write(root.join("file.txt"), b"resolved again\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["file.txt"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-q", "-m", "merge"])).unwrap(),
            0
        );
        assert_eq!(cmd_checkout(&opts, &v(&["side"])).unwrap(), 0);
        let idx = Index::read(&root.join(".git/index")).unwrap();
        assert!(crate::cmd::index::collect_reuc_oids(&idx).is_empty());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn checkout_batches_dirty_staged_and_untracked_dir_overwrites() {
        let (root, _) = make_test_repo("batched-overwrite-diag");
        let opts = opts_for(&root);

        // Create `branch` without `rep/one`, `rep/two`, then add them on `main`.
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "-b", "branch"])).unwrap(), 0);
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "main"])).unwrap(), 0);
        fs::create_dir_all(root.join("rep")).unwrap();
        fs::write(root.join("rep/one"), b"one\n").unwrap();
        fs::write(root.join("rep/two"), b"two\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["rep/one", "rep/two"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-q", "-m", "add rep"])).unwrap(),
            0
        );

        // 1. Batched unstaged overwrite diagnostic (`t6439` #4).
        fs::write(root.join("rep/one"), b"uno\n").unwrap();
        fs::write(root.join("rep/two"), b"dos\n").unwrap();
        let err_wt = cmd_checkout(&opts, &v(&["branch"])).unwrap_err();
        let expect_dirty = "error: Your local changes to the following files would be overwritten by checkout:\n\
                            \trep/one\n\
                            \trep/two\n\
                            Please commit your changes or stash them before you switch branches.\n\
                            Aborting";
        assert_eq!(err_wt.message, expect_dirty);

        // 2. Batched staged overwrite diagnostic (`t6439` #5).
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["rep/one", "rep/two"])).unwrap(),
            0
        );
        let err_staged = cmd_checkout(&opts, &v(&["branch"])).unwrap_err();
        assert_eq!(err_staged.message, expect_dirty);

        // 3. Batched untracked directories replaced by files (`t6439` #6), plus Merge op wording.
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "-f", "branch"])).unwrap(), 0);
        fs::create_dir_all(root.join("d1")).unwrap();
        fs::create_dir_all(root.join("d2")).unwrap();
        fs::write(root.join("d1/foo"), b"a\n").unwrap();
        fs::write(root.join("d2/foo"), b"b\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["d1/foo", "d2/foo"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-q", "-m", "dirs"])).unwrap(),
            0
        );
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "-b", "files"])).unwrap(), 0);
        assert_eq!(
            crate::cmd::worktree::run(&opts, "rm", &v(&["-q", "-r", "d1", "d2"])).unwrap(),
            0
        );
        fs::write(root.join("d1"), b"file1\n").unwrap();
        fs::write(root.join("d2"), b"file2\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["d1", "d2"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-q", "-m", "files"])).unwrap(),
            0
        );
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "branch"])).unwrap(), 0);
        fs::write(root.join("d1/untracked"), b"u1\n").unwrap();
        fs::write(root.join("d2/untracked"), b"u2\n").unwrap();

        let err_dirs = cmd_checkout(&opts, &v(&["files"])).unwrap_err();
        assert_eq!(
            err_dirs.message,
            "error: Updating the following directories would lose untracked files in them:\n\
             \td1\n\
             \td2\n\
             \n\
             Aborting"
        );

        // Verify `UntrackedOverwriteOp::Merge` preserves single-dir wording (`reset --merge`).
        let repo = Repo::open(&opts).unwrap();
        let idx = repo.index().unwrap();
        let err_merge_op = check_untracked_overwrite_for_paths(
            &repo,
            &idx,
            [(b"d1".as_slice(), 0o100644u32), (b"d2".as_slice(), 0o100644u32)],
            UntrackedOverwriteOp::Merge,
        )
        .unwrap_err();
        assert_eq!(
            err_merge_op.message,
            "Updating 'd1' would lose untracked files in it"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn checkout_m_honors_conflict_marker_size_attribute() {
        let (root, _) = make_test_repo("checkout_m_marker_size");
        let opts = opts_for(&root);

        fs::write(root.join("text"), b"Initial\n").unwrap();
        assert_eq!(crate::cmd::worktree::run(&opts, "add", &v(&["text"])).unwrap(), 0);
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-q", "-m", "init"])).unwrap(),
            0
        );
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "-b", "side"])).unwrap(), 0);
        fs::write(root.join("text"), b"Initial\nSide\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-q", "-am", "side"])).unwrap(),
            0
        );
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "main"])).unwrap(), 0);
        fs::write(root.join("text"), b"Initial\nMain\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-q", "-am", "main"])).unwrap(),
            0
        );
        // Merge conflicts on `text`, leaving stages 1/2/3 in the index.
        assert_eq!(
            crate::cmd::merge::run(&opts, "merge", &v(&["side"])).unwrap(),
            1
        );
        fs::write(root.join(".gitattributes"), b"text conflict-marker-size=32\n").unwrap();
        assert_eq!(cmd_checkout(&opts, &v(&["-m", "text"])).unwrap(), 0);
        let content = fs::read_to_string(root.join("text")).unwrap();
        assert!(content.contains(&"<".repeat(32)));
        assert!(content.contains(&"=".repeat(32)));
        assert!(content.contains(&">".repeat(32)));

        // Creating a new branch at HEAD without start-point succeeds even with unmerged index.
        assert_eq!(cmd_checkout(&opts, &v(&["-q", "-b", "new-unmerged"])).unwrap(), 0);

        let _ = fs::remove_dir_all(&root);
    }
}
