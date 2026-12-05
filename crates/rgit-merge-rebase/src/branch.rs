//! `git branch` operations (list, create, delete, rename, copy, upstream tracking).
//!
//! Hidden invariants:
//! - Branch names are validated via `RefName::is_valid_branch_name` (rejecting empty names,
//!   leading `-`, `HEAD`, and all `git check-ref-format` forbidden sequences).
//! - Deleting or force-overwriting a branch currently checked out in the main worktree OR any
//!   linked worktree (discovered via `WorktreeOps::list`) is refused.
//! - Non-forced `delete_branch` checks reachability via `is_ancestor`: when the branch has an
//!   upstream configured and resolvable, it must be merged into that upstream; otherwise it must
//!   be merged into `HEAD`.
//! - Deleting a branch removes its `branch.<name>` config section atomically; renaming renames
//!   both config and reflog and updates every worktree `HEAD` pointing at `old_ref` (including
//!   unborn branch renames); copying clones both config and reflog.

use crate::error::{Error, Result};
use rgit_index_worktree::WorktreeOps;
use rgit_object::{ObjectId, ObjectKind, Signature, Timestamp};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, Head, RefName, RefStore, RefValue, RepoPaths};
use rgit_revwalk_diff::{is_ancestor, peel};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// One branch as reported by `branch --list`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchInfo {
    /// Short name (`main`).
    pub name: String,
    /// Fully-qualified ref name.
    pub refname: String,
    /// Commit the branch points at.
    pub id: ObjectId,
    /// Upstream tracking branch, when configured.
    pub upstream: Option<String>,
    /// True when this is the current branch.
    pub is_head: bool,
}

/// Branch creation/deletion options.
#[derive(Clone, Debug, Default)]
pub struct BranchOptions {
    /// Force creation/move (`-f`).
    pub force: bool,
    /// Create a tracking branch (`-t` / `--track`).
    pub track: bool,
    /// Set upstream explicitly (`-u <ref>`).
    pub upstream: Option<String>,
    /// Create the branch without switching (`branch <name>`), or switch (`checkout -b`).
    pub switch: bool,
    /// Copy the reflog when moving.
    pub copy_reflog: bool,
}

/// Which ref namespaces to include in [`list_branches_filtered`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BranchListScope {
    /// Local branches under `refs/heads/` (default).
    #[default]
    Local,
    /// Remote-tracking branches under `refs/remotes/` (`-r` / `--remotes`).
    Remotes,
    /// Both local and remote-tracking branches (`-a` / `--all`).
    All,
}

/// Extended filter options for [`list_branches_filtered`].
#[derive(Clone, Debug, Default)]
pub struct BranchListOptions {
    /// Local, remote, or all branches.
    pub scope: BranchListScope,
    /// Optional glob patterns (if non-empty, branch name must match at least one pattern).
    pub patterns: Vec<String>,
    /// Only list branches whose tip is reachable from this commit (`--merged`).
    pub merged: Option<ObjectId>,
    /// Only list branches whose tip is NOT reachable from this commit (`--no-merged`).
    pub no_merged: Option<ObjectId>,
    /// Only list branches containing this commit (`--contains`).
    pub contains: Option<ObjectId>,
    /// Only list branches NOT containing this commit (`--no-contains`).
    pub no_contains: Option<ObjectId>,
    /// Only list branches pointing directly at this object (`--points-at`).
    pub points_at: Option<ObjectId>,
}

/// Lists local branches, optionally filtered by wildcard `pattern`.
pub fn list_branches(refs: &RefStore, pattern: Option<&str>) -> Result<Vec<BranchInfo>> {
    let config = Config::load(refs.git_dir()).ok();
    let head_refname = match refs.read_head() {
        Ok(Head::Attached { refname, .. }) => Some(refname),
        _ => None,
    };

    let entries = refs.list("refs/heads/")?;
    let mut out = Vec::new();
    for entry in entries {
        let full = entry.name().as_str();
        let Some(short) = full.strip_prefix("refs/heads/") else {
            continue;
        };
        if let Some(pat) = pattern {
            if !glob_match(pat, short) {
                continue;
            }
        }
        let Some(id) = resolve_entry_oid(refs, &entry)? else {
            continue;
        };
        let upstream = config
            .as_ref()
            .and_then(|cfg| configured_upstream_short(cfg, short));
        let is_head = head_refname.as_deref() == Some(full);
        out.push(BranchInfo {
            name: short.to_string(),
            refname: full.to_string(),
            id,
            upstream,
            is_head,
        });
    }
    Ok(out)
}

/// Lists branches with full filtering (`--remotes`, `--all`, `--merged`, `--no-merged`,
/// `--contains`, `--no-contains`, `--points-at`, and multiple wildcard patterns).
pub fn list_branches_filtered(
    refs: &RefStore,
    odb: Option<&Odb>,
    options: &BranchListOptions,
) -> Result<Vec<BranchInfo>> {
    let config = Config::load(refs.git_dir()).ok();
    let head_refname = match refs.read_head() {
        Ok(Head::Attached { refname, .. }) => Some(refname),
        _ => None,
    };

    let prefixes: &[&str] = match options.scope {
        BranchListScope::Local => &["refs/heads/"],
        BranchListScope::Remotes => &["refs/remotes/"],
        BranchListScope::All => &["refs/heads/", "refs/remotes/"],
    };

    let need_odb = options.merged.is_some()
        || options.no_merged.is_some()
        || options.contains.is_some()
        || options.no_contains.is_some();
    if need_odb && odb.is_none() {
        return Err(Error::Refused(
            "commit graph filtering requires an object database".to_string(),
        ));
    }

    let mut out = Vec::new();
    for &prefix in prefixes {
        let is_local = prefix == "refs/heads/";
        for entry in refs.list(prefix)? {
            let full = entry.name().as_str();
            let Some(short) = full.strip_prefix(prefix) else {
                continue;
            };
            if !options.patterns.is_empty()
                && !options.patterns.iter().any(|p| glob_match(p, short))
            {
                continue;
            }
            let Some(id) = resolve_entry_oid(refs, &entry)? else {
                continue;
            };

            if let Some(ref target) = options.points_at {
                let matches = if &id == target {
                    true
                } else if let Some(odb) = odb {
                    peel(odb, &id, ObjectKind::Commit)
                        .ok()
                        .flatten()
                        .as_ref()
                        == Some(target)
                } else {
                    false
                };
                if !matches {
                    continue;
                }
            }

            if let Some(odb) = odb {
                if let Some(ref tip) = options.merged {
                    if !is_ancestor(odb, &id, tip)? {
                        continue;
                    }
                }
                if let Some(ref tip) = options.no_merged {
                    if is_ancestor(odb, &id, tip)? {
                        continue;
                    }
                }
                if let Some(ref anc) = options.contains {
                    if !is_ancestor(odb, anc, &id)? {
                        continue;
                    }
                }
                if let Some(ref anc) = options.no_contains {
                    if is_ancestor(odb, anc, &id)? {
                        continue;
                    }
                }
            }

            let upstream = if is_local {
                config
                    .as_ref()
                    .and_then(|cfg| configured_upstream_short(cfg, short))
            } else {
                None
            };
            let is_head = is_local && head_refname.as_deref() == Some(full);

            out.push(BranchInfo {
                name: short.to_string(),
                refname: full.to_string(),
                id,
                upstream,
                is_head,
            });
        }
    }

    Ok(out)
}

/// Creates a branch at `target` (defaults to `HEAD`).
pub fn create_branch(
    repo: &RepoPaths,
    refs: &RefStore,
    name: &str,
    target: Option<ObjectId>,
    options: &BranchOptions,
) -> Result<()> {
    let short = normalize_short_branch_name(name)?;
    let full_str = format!("refs/heads/{}", short);
    let full_ref = RefName::new(&full_str)?;

    let head = refs.read_head()?;
    let target_oid = match target {
        Some(id) => id,
        None => head.id().ok_or_else(|| {
            Error::Refused("not a valid object name: 'HEAD' (unborn branch)".to_string())
        })?,
    };

    // Validate target is a commit when the ODB is accessible.
    if let Ok(odb) = Odb::open_repo(repo) {
        let peeled = peel(&odb, &target_oid, ObjectKind::Commit)?
            .ok_or_else(|| Error::Refused(format!("not a commit: {}", target_oid.to_hex())))?;
        if peeled != target_oid {
            // Note: callers may pass a tag OID; create the branch pointing at the peeled commit.
            return create_branch_at_commit(repo, refs, &short, &full_ref, &head, peeled, options);
        }
    }

    create_branch_at_commit(repo, refs, &short, &full_ref, &head, target_oid, options)
}

fn create_branch_at_commit(
    repo: &RepoPaths,
    refs: &RefStore,
    short: &str,
    full_ref: &RefName,
    head: &Head,
    commit_oid: ObjectId,
    options: &BranchOptions,
) -> Result<()> {
    let exists = refs.read(full_ref.as_str())?.is_some();
    if exists {
        if !options.force {
            return Err(Error::Refused(format!(
                "a branch named '{}' already exists",
                short
            )));
        }
        // Refuse force-updating a branch checked out in any worktree (unless switching into it
        // on the same worktree? Upstream `git branch -f <current>` always refuses).
        if let Some(wt_path) = branch_checked_out_at(repo, full_ref.as_str())? {
            return Err(Error::Refused(format!(
                "cannot force update the branch '{}' checked out at '{}'",
                short,
                wt_path.display()
            )));
        }
    }

    let log_msg = if exists {
        format!("branch: Reset to {}", commit_oid.to_hex())
    } else if options.upstream.is_some() {
        format!(
            "branch: Created from {}",
            options.upstream.as_deref().unwrap_or("HEAD")
        )
    } else {
        match head {
            Head::Attached { refname, .. } if head.id() == Some(commit_oid) => {
                let src = refname.strip_prefix("refs/heads/").unwrap_or(refname);
                format!("branch: Created from {}", src)
            }
            _ => format!("branch: Created from {}", commit_oid.to_hex()),
        }
    };

    // Pre-validate upstream tracking spec BEFORE mutating refs so an invalid upstream fails
    // atomically without leaving a newly created (or force-moved) branch ref behind.
    let resolved_upstream: Option<(String, String)> = if let Some(ref upstream_spec) = options.upstream
    {
        Some(resolve_upstream_spec(repo, refs, upstream_spec)?)
    } else if options.track {
        if let Head::Attached { refname, .. } = head {
            Some(resolve_upstream_spec(repo, refs, refname)?)
        } else {
            None
        }
    } else {
        None
    };

    let expected = if options.force {
        None
    } else {
        Some(ObjectId::null())
    };
    refs.update(full_ref, &commit_oid, expected.as_ref(), Some(&log_msg))?;

    // Configure upstream tracking if requested.
    if let Some((remote_name, merge_ref)) = resolved_upstream {
        let local_cfg = repo.common_dir().join("config");
        Config::set_in_file(
            &local_cfg,
            &format!("branch.{}.remote", short),
            &remote_name,
            true,
        )?;
        Config::set_in_file(
            &local_cfg,
            &format!("branch.{}.merge", short),
            &merge_ref,
            true,
        )?;
    }

    if options.switch {
        let head_ref = RefName::new("HEAD")?;
        let switch_msg = format!(
            "checkout: moving from {} to {}",
            head_display_label(head),
            short
        );
        refs.set_symbolic(&head_ref, full_ref.as_str(), Some(&switch_msg))?;
    }

    Ok(())
}

/// Deletes a branch (`-D` when `force`).
pub fn delete_branch(repo: &RepoPaths, refs: &RefStore, name: &str, force: bool) -> Result<()> {
    let short = normalize_short_branch_name(name)?;
    let full_str = format!("refs/heads/{}", short);
    let full_ref = RefName::new(&full_str)?;

    // 1. Refuse deleting the current branch in a non-bare worktree, or any branch checked out
    //    in a linked worktree. In a bare repository (`is_bare && work_tree.is_none()`), upstream
    //    Git 2.39.5 allows deleting the branch targeted by `HEAD` unless it is checked out in a
    //    linked worktree (checked via `branch_checked_out_at`).
    let is_bare_without_wt = repo.is_bare() && repo.work_tree().is_none();
    if !is_bare_without_wt {
        if let Ok(Head::Attached { refname, .. } | Head::Unborn { refname }) = refs.read_head() {
            if refname == full_str {
                return Err(Error::Refused(format!(
                    "Cannot delete branch '{}' checked out at current worktree",
                    short
                )));
            }
        }
    }
    if let Some(wt_path) = branch_checked_out_at(repo, &full_str)? {
        return Err(Error::Refused(format!(
            "Cannot delete branch '{}' checked out at '{}'",
            short,
            wt_path.display()
        )));
    }

    // 2. Verify branch exists.
    let branch_oid = refs
        .resolve(&full_str)?
        .ok_or_else(|| Error::Refused(format!("branch '{}' not found.", short)))?;

    // 3. Merged-ancestry safety check when `!force`.
    if !force {
        check_branch_merged_for_delete(repo, refs, &short, &branch_oid)?;
    }

    // 4. Delete ref (and its reflog, handled by `RefStore::delete`).
    refs.delete(&full_ref, Some(&branch_oid))?;

    // 5. Remove `branch.<name>` section from local config.
    let local_cfg = repo.common_dir().join("config");
    let section_spec = format!("branch.{}", short);
    let _ = Config::remove_section_in_file(&local_cfg, &section_spec)?;

    Ok(())
}

/// Renames a branch (`git branch -m` / `-M` when `force`).
///
/// Handles:
/// - Renaming an unborn current branch (`HEAD -> refs/heads/<old>` when `<old>` has no commits yet)
/// - Renaming across directory/file ref boundaries (e.g. `feat` -> `feat/sub` or `feat/sub` -> `feat`)
/// - Updating every worktree `HEAD` (main + linked) that points at `refs/heads/<old>`
/// - Moving the reflog and appending `Branch: renamed refs/heads/<old> to refs/heads/<new>`
/// - Renaming `[branch "<old>"]` -> `[branch "<new>"]` in `<common_dir>/config`
pub fn rename_branch(
    repo: &RepoPaths,
    refs: &RefStore,
    old_name: &str,
    new_name: &str,
    force: bool,
) -> Result<()> {
    let old_short = normalize_short_branch_name(old_name)?;
    let new_short = normalize_short_branch_name(new_name)?;
    let old_full = format!("refs/heads/{}", old_short);
    let new_full = format!("refs/heads/{}", new_short);
    let old_ref = RefName::new(&old_full)?;
    let new_ref = RefName::new(&new_full)?;

    if old_short == new_short {
        // Upstream `git branch -m main main` is a no-op if the branch exists (or is unborn HEAD).
        let is_unborn_head = matches!(
            refs.read_head(),
            Ok(Head::Unborn { ref refname }) if refname == &old_full
        );
        if !is_unborn_head && refs.resolve(&old_full)?.is_none() {
            return Err(Error::Refused(format!(
                "refname '{}' not found",
                old_full
            )));
        }
        return Ok(());
    }

    // Check if destination already exists.
    let dest_exists = refs.read(&new_full)?.is_some();
    if dest_exists {
        if !force {
            return Err(Error::Refused(format!(
                "a branch named '{}' already exists",
                new_short
            )));
        }
        if let Some(wt_path) = branch_checked_out_at(repo, &new_full)? {
            return Err(Error::Refused(format!(
                "cannot force update the branch '{}' checked out at '{}'",
                new_short,
                wt_path.display()
            )));
        }
    }

    // Special case: renaming an unborn branch that HEAD points to.
    let old_oid = refs.resolve(&old_full)?;
    let Some(oid) = old_oid else {
        if matches!(refs.read_head(), Ok(Head::Unborn { ref refname }) if refname == &old_full) {
            if dest_exists {
                refs.delete(&new_ref, None)?;
            }
            let head_ref = RefName::new("HEAD")?;
            refs.set_symbolic(&head_ref, &new_full, None)?;
            let local_cfg = repo.common_dir().join("config");
            let _ = Config::rename_section_in_file(
                &local_cfg,
                &format!("branch.{}", old_short),
                &format!("branch.{}", new_short),
            )?;
            return Ok(());
        }
        return Err(Error::Refused(format!(
            "refname '{}' not found",
            old_full
        )));
    };

    // Snapshot existing reflog before deleting old ref (especially important for D/F transitions
    // like `feat` <-> `feat/sub` where old_ref must be removed before new_ref can be created).
    let old_reflog_bytes = read_reflog_bytes(refs, &old_full)?;
    let df_conflict = is_ref_df_related(&old_full, &new_full);

    if df_conflict {
        if dest_exists {
            refs.delete(&new_ref, None)?;
        }
        refs.delete(&old_ref, Some(&oid))?;
        refs.update(&new_ref, &oid, Some(&ObjectId::null()), None)?;
    } else {
        if dest_exists {
            // Replace existing destination ref and drop its old reflog.
            let _ = refs.delete_reflog(&new_full);
            refs.update(&new_ref, &oid, None, None)?;
        } else {
            refs.update(&new_ref, &oid, Some(&ObjectId::null()), None)?;
        }
        refs.delete(&old_ref, Some(&oid))?;
    }

    // Restore old reflog under new ref name and append rename entry.
    if let Some(bytes) = old_reflog_bytes {
        write_reflog_bytes(refs, &new_full, &bytes)?;
    }
    let rename_msg = format!("Branch: renamed {} to {}", old_full, new_full);
    let who = default_reflog_signature(repo);
    refs.append_reflog(&new_full, &oid, &oid, &who, &rename_msg)?;

    // Update HEAD in current and all linked worktrees that pointed at `old_full`.
    repoint_worktree_heads(repo, &old_full, &new_full, &oid, &who, &rename_msg)?;

    // Rename config section `branch.<old>` -> `branch.<new>` (removing any stale `branch.<new>`
    // first when force-overwriting).
    let local_cfg = repo.common_dir().join("config");
    if dest_exists {
        let _ = Config::remove_section_in_file(&local_cfg, &format!("branch.{}", new_short))?;
    }
    let _ = Config::rename_section_in_file(
        &local_cfg,
        &format!("branch.{}", old_short),
        &format!("branch.{}", new_short),
    )?;

    Ok(())
}

/// Copies a branch (`git branch -c` / `-C` when `force`), cloning its reflog and `branch.<name>`
/// config entries.
pub fn copy_branch(
    repo: &RepoPaths,
    refs: &RefStore,
    old_name: &str,
    new_name: &str,
    force: bool,
) -> Result<()> {
    let old_short = normalize_short_branch_name(old_name)?;
    let new_short = normalize_short_branch_name(new_name)?;
    let old_full = format!("refs/heads/{}", old_short);
    let new_full = format!("refs/heads/{}", new_short);
    let new_ref = RefName::new(&new_full)?;

    let oid = refs
        .resolve(&old_full)?
        .ok_or_else(|| Error::Refused(format!("refname '{}' not found", old_full)))?;

    if old_short == new_short {
        return Ok(());
    }

    let dest_exists = refs.read(&new_full)?.is_some();
    if dest_exists {
        if !force {
            return Err(Error::Refused(format!(
                "a branch named '{}' already exists",
                new_short
            )));
        }
        if let Some(wt_path) = branch_checked_out_at(repo, &new_full)? {
            return Err(Error::Refused(format!(
                "cannot force update the branch '{}' checked out at '{}'",
                new_short,
                wt_path.display()
            )));
        }
    }

    let old_reflog_bytes = read_reflog_bytes(refs, &old_full)?;

    if dest_exists {
        let _ = refs.delete_reflog(&new_full);
        refs.update(&new_ref, &oid, None, None)?;
    } else {
        refs.update(&new_ref, &oid, Some(&ObjectId::null()), None)?;
    }

    if let Some(bytes) = old_reflog_bytes {
        write_reflog_bytes(refs, &new_full, &bytes)?;
    }
    let copy_msg = format!("Branch: copied {} to {}", old_full, new_full);
    let who = default_reflog_signature(repo);
    refs.append_reflog(&new_full, &oid, &oid, &who, &copy_msg)?;

    // Copy config keys from `branch.<old>.*` into `branch.<new>.*`.
    copy_branch_config_section(repo, &old_short, &new_short, dest_exists)?;

    Ok(())
}

/// Sets or unsets the upstream tracking configuration for `branch_name`
/// (`git branch --set-upstream-to=<upstream>` / `git branch --unset-upstream`).
///
/// `upstream` may be:
/// - `None`: unsets `branch.<name>.remote` and `branch.<name>.merge`.
/// - `Some(spec)`: resolves `spec` against local branches (`refs/heads/<spec>`) or remote
///   tracking refs (`refs/remotes/<remote>/<branch>`, or full `refs/...` name) and writes
///   `branch.<name>.remote` and `branch.<name>.merge` atomically to `<common_dir>/config`.
pub fn set_branch_upstream(
    repo: &RepoPaths,
    refs: &RefStore,
    branch_name: &str,
    upstream: Option<&str>,
) -> Result<()> {
    let short = normalize_short_branch_name(branch_name)?;
    let full = format!("refs/heads/{}", short);
    if refs.resolve(&full)?.is_none() {
        return Err(Error::Refused(format!("branch '{}' does not exist", short)));
    }

    let local_cfg = repo.common_dir().join("config");
    let remote_key = format!("branch.{}.remote", short);
    let merge_key = format!("branch.{}.merge", short);

    let Some(spec) = upstream else {
        let r1 = Config::unset_in_file(&local_cfg, &remote_key, true)?;
        let r2 = Config::unset_in_file(&local_cfg, &merge_key, true)?;
        if r1 == 0 && r2 == 0 {
            return Err(Error::Refused(format!(
                "Branch '{}' has no upstream information",
                short
            )));
        }
        return Ok(());
    };

    let (remote_name, merge_ref) = resolve_upstream_spec(repo, refs, spec)?;
    Config::set_in_file(&local_cfg, &remote_key, &remote_name, true)?;
    Config::set_in_file(&local_cfg, &merge_key, &merge_ref, true)?;
    Ok(())
}

// ===========================================================================
// Internal helpers
// ===========================================================================

fn normalize_short_branch_name(name: &str) -> Result<String> {
    let short = name.strip_prefix("refs/heads/").unwrap_or(name);
    if !RefName::is_valid_branch_name(short) {
        return Err(Error::Refused(format!(
            "'{}' is not a valid branch name",
            name
        )));
    }
    Ok(short.to_string())
}

fn resolve_entry_oid(
    refs: &RefStore,
    entry: &rgit_refs_config::RefEntry,
) -> Result<Option<ObjectId>> {
    match entry.value() {
        RefValue::Direct(oid) => Ok(Some(*oid)),
        RefValue::Symbolic(_) => Ok(refs.resolve(entry.name().as_str())?),
    }
}

/// Checks if `full_ref` (e.g. `refs/heads/main`) is checked out in any worktree (main or linked).
/// Returns the worktree path if checked out.
fn branch_checked_out_at(repo: &RepoPaths, full_ref: &str) -> Result<Option<PathBuf>> {
    let wt_list = WorktreeOps::new(repo).list()?;
    for wt in wt_list.worktrees {
        if wt.branch.as_deref() == Some(full_ref) {
            return Ok(Some(wt.path));
        }
    }
    Ok(None)
}

/// Enforces Git's `branch -d` ancestry rule:
/// - If `branch.<name>` has a configured upstream whose ref currently resolves, require
///   `is_ancestor(branch_oid, upstream_oid)` (matching Git 2.39.5: upstream takes precedence
///   over HEAD when configured).
/// - Otherwise require `is_ancestor(branch_oid, HEAD)`.
fn check_branch_merged_for_delete(
    repo: &RepoPaths,
    refs: &RefStore,
    short: &str,
    branch_oid: &ObjectId,
) -> Result<()> {
    let odb = Odb::open_repo(repo)?;
    let cfg = Config::load(repo.git_dir()).ok();

    let upstream_oid = cfg
        .as_ref()
        .and_then(|c| configured_upstream_full_ref(c, short))
        .and_then(|refname| refs.resolve(&refname).ok().flatten());

    let check_tip = if let Some(up_oid) = upstream_oid {
        Some(up_oid)
    } else {
        refs.resolve("HEAD")?
    };

    let Some(tip_oid) = check_tip else {
        return Err(Error::Refused(format!(
            "The branch '{}' is not fully merged.\nIf you are sure you want to delete it, run 'git branch -D {}'.",
            short, short
        )));
    };

    if !is_ancestor(&odb, branch_oid, &tip_oid)? {
        return Err(Error::Refused(format!(
            "The branch '{}' is not fully merged.\nIf you are sure you want to delete it, run 'git branch -D {}'.",
            short, short
        )));
    }
    Ok(())
}

/// Resolves the configured upstream ref for local branch `short` to a short display name
/// (e.g. `origin/main` or `main`), matching `git branch -vv`.
fn configured_upstream_short(cfg: &Config, short: &str) -> Option<String> {
    let full = configured_upstream_full_ref(cfg, short)?;
    for prefix in ["refs/remotes/", "refs/heads/"] {
        if let Some(rest) = full.strip_prefix(prefix) {
            return Some(rest.to_string());
        }
    }
    Some(full)
}

/// Resolves `branch.<short>.remote` + `branch.<short>.merge` to a fully-qualified tracking ref
/// (`refs/heads/<m>` when `remote == "."`, or `refs/remotes/<remote>/<m>` otherwise).
fn configured_upstream_full_ref(cfg: &Config, short: &str) -> Option<String> {
    let remote = cfg.get(&format!("branch.{}.remote", short))?;
    let merge = cfg.get(&format!("branch.{}.merge", short))?;
    let merge_short = merge.strip_prefix("refs/heads/").unwrap_or(&merge);
    if remote == "." {
        if merge.starts_with("refs/") {
            Some(merge)
        } else {
            Some(format!("refs/heads/{}", merge_short))
        }
    } else {
        Some(format!("refs/remotes/{}/{}", remote, merge_short))
    }
}

/// Resolves an upstream specification (`origin/main`, `main`, `refs/remotes/origin/main`,
/// `refs/heads/main`) into `(remote, merge_ref)`.
fn resolve_upstream_spec(
    repo: &RepoPaths,
    refs: &RefStore,
    spec: &str,
) -> Result<(String, String)> {
    // 1. Explicit full refname.
    if let Some(rest) = spec.strip_prefix("refs/heads/") {
        if refs.resolve(spec)?.is_some() {
            return Ok((".".to_string(), format!("refs/heads/{}", rest)));
        }
        return Err(Error::Refused(format!(
            "the requested upstream branch '{}' does not exist",
            spec
        )));
    }
    if let Some(rest) = spec.strip_prefix("refs/remotes/") {
        if refs.resolve(spec)?.is_some() {
            return split_remote_tracking_ref(repo, rest);
        }
        return Err(Error::Refused(format!(
            "the requested upstream branch '{}' does not exist",
            spec
        )));
    }

    // 2. Short name: check `refs/remotes/<spec>` and `refs/heads/<spec>`.
    let remote_ref = format!("refs/remotes/{}", spec);
    if refs.resolve(&remote_ref)?.is_some() {
        return split_remote_tracking_ref(repo, spec);
    }
    let local_ref = format!("refs/heads/{}", spec);
    if refs.resolve(&local_ref)?.is_some() {
        return Ok((".".to_string(), local_ref));
    }

    Err(Error::Refused(format!(
        "the requested upstream branch '{}' does not exist",
        spec
    )))
}

/// Splits `<remote>/<branch>` (matching longest configured remote name if remote names contain
/// slashes, otherwise splitting on the first `/`) into `(remote, "refs/heads/<branch>")`.
fn split_remote_tracking_ref(repo: &RepoPaths, remote_and_branch: &str) -> Result<(String, String)> {
    if let Ok(cfg) = Config::load(repo.git_dir()) {
        let mut remotes = cfg.subsections("remote");
        // Prefer longest matching configured remote name (handles remotes with `/` in their name).
        remotes.sort_by(|a, b| b.len().cmp(&a.len()));
        for r in remotes {
            let prefix = format!("{}/", r);
            if let Some(branch) = remote_and_branch.strip_prefix(&prefix) {
                return Ok((r, format!("refs/heads/{}", branch)));
            }
        }
    }

    let Some((remote, branch)) = remote_and_branch.split_once('/') else {
        return Err(Error::Refused(format!(
            "cannot determine remote name for '{}'",
            remote_and_branch
        )));
    };
    Ok((remote.to_string(), format!("refs/heads/{}", branch)))
}

fn is_ref_df_related(a: &str, b: &str) -> bool {
    a.starts_with(&format!("{}/", b)) || b.starts_with(&format!("{}/", a))
}

fn reflog_file_path(refs: &RefStore, refname: &str) -> PathBuf {
    if RefName::is_per_worktree(refname) {
        refs.git_dir().join("logs").join(refname)
    } else {
        refs.common_dir().join("logs").join(refname)
    }
}

fn read_reflog_bytes(refs: &RefStore, refname: &str) -> Result<Option<Vec<u8>>> {
    let path = reflog_file_path(refs, refname);
    match fs::read(&path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(Error::Io(e)),
    }
}

fn write_reflog_bytes(refs: &RefStore, refname: &str, bytes: &[u8]) -> Result<()> {
    let path = reflog_file_path(refs, refname);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&path, bytes)?;
    Ok(())
}

/// Updates `HEAD` (and its reflog) in the main repository and every linked worktree whose `HEAD`
/// is symbolically attached to `old_full`.
fn repoint_worktree_heads(
    repo: &RepoPaths,
    old_full: &str,
    new_full: &str,
    oid: &ObjectId,
    who: &Signature,
    msg: &str,
) -> Result<()> {
    let mut git_dirs: Vec<PathBuf> = vec![repo.common_dir().to_path_buf()];
    let wt_admin_root = repo.common_dir().join("worktrees");
    if wt_admin_root.is_dir() {
        for ent in fs::read_dir(&wt_admin_root)? {
            let p = ent?.path();
            if p.is_dir() {
                git_dirs.push(p);
            }
        }
    }

    let head_ref = RefName::new("HEAD")?;
    for gd in git_dirs {
        let wt_paths = RepoPaths::from_parts(&gd, repo.common_dir(), None, false);
        let wt_refs = RefStore::open(&wt_paths)?;
        if let Ok(Some(RefValue::Symbolic(target))) = wt_refs.read("HEAD") {
            if target == old_full {
                wt_refs.set_symbolic(&head_ref, new_full, None)?;
                wt_refs.append_reflog("HEAD", oid, oid, who, msg)?;
            }
        }
    }
    Ok(())
}

fn copy_branch_config_section(
    repo: &RepoPaths,
    old_short: &str,
    new_short: &str,
    overwrite_dest: bool,
) -> Result<()> {
    let local_cfg = repo.common_dir().join("config");
    if overwrite_dest {
        let _ = Config::remove_section_in_file(&local_cfg, &format!("branch.{}", new_short))?;
    }
    if !local_cfg.is_file() {
        return Ok(());
    }
    let cfg = Config::from_file(&local_cfg)?;
    let prefix = format!("branch.{}.", old_short);
    let mut entries_to_copy: Vec<(String, String)> = Vec::new();
    for (_scope, key, val) in cfg.entries() {
        if let Some(var) = key.strip_prefix(&prefix) {
            if let Some(v) = val {
                entries_to_copy.push((format!("branch.{}.{}", new_short, var), v.clone()));
            }
        }
    }
    for (new_key, val) in entries_to_copy {
        Config::add_in_file(&local_cfg, &new_key, &val)?;
    }
    Ok(())
}

fn head_display_label(head: &Head) -> String {
    match head {
        Head::Attached { refname, .. } | Head::Unborn { refname } => refname
            .strip_prefix("refs/heads/")
            .unwrap_or(refname)
            .to_string(),
        Head::Detached { id } => id.to_hex(),
    }
}

fn default_reflog_signature(repo: &RepoPaths) -> Signature {
    let cfg = Config::load(repo.git_dir()).ok();
    let name = std::env::var("GIT_COMMITTER_NAME")
        .ok()
        .or_else(|| cfg.as_ref().and_then(|c| c.get("user.name")))
        .or_else(|| std::env::var("USER").ok())
        .unwrap_or_else(|| "unknown".to_string());
    let email = std::env::var("GIT_COMMITTER_EMAIL")
        .ok()
        .or_else(|| cfg.as_ref().and_then(|c| c.get("user.email")))
        .or_else(|| std::env::var("EMAIL").ok())
        .unwrap_or_else(|| "unknown@localhost".to_string());
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    Signature::new(name, email, Timestamp::new(secs, 0))
}

/// Glob matching (`*` matches any sequence including `/`, `?` matches any single byte,
/// `[...]` character classes with `!`/`^` negation and `a-z` ranges, `\` escapes).
/// Matches Git's `wildmatch(pattern, text, 0)` used by `git branch --list` and `git tag -l`.
pub(crate) fn glob_match(pattern: &str, text: &str) -> bool {
    glob_match_bytes(pattern.as_bytes(), text.as_bytes())
}

fn glob_match_bytes(pat: &[u8], txt: &[u8]) -> bool {
    let mut pi = 0usize;
    let mut ti = 0usize;
    let mut star_pi: Option<usize> = None;
    let mut star_ti: usize = 0;

    while ti < txt.len() {
        if pi < pat.len() && pat[pi] == b'*' {
            while pi < pat.len() && pat[pi] == b'*' {
                pi += 1;
            }
            if pi == pat.len() {
                return true;
            }
            star_pi = Some(pi);
            star_ti = ti;
        } else if pi < pat.len() && pat[pi] == b'?' {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == b'[' {
            if let Some((matched, next_pi)) = match_char_class(&pat[pi + 1..], txt[ti]) {
                if matched {
                    pi += 1 + next_pi;
                    ti += 1;
                    continue;
                }
            }
            if let Some(sp) = star_pi {
                star_ti += 1;
                ti = star_ti;
                pi = sp;
            } else {
                return false;
            }
        } else if pi < pat.len() && pat[pi] == b'\\' && pi + 1 < pat.len() {
            if pat[pi + 1] == txt[ti] {
                pi += 2;
                ti += 1;
            } else if let Some(sp) = star_pi {
                star_ti += 1;
                ti = star_ti;
                pi = sp;
            } else {
                return false;
            }
        } else if pi < pat.len() && pat[pi] == txt[ti] {
            pi += 1;
            ti += 1;
        } else if let Some(sp) = star_pi {
            star_ti += 1;
            ti = star_ti;
            pi = sp;
        } else {
            return false;
        }
    }

    while pi < pat.len() && pat[pi] == b'*' {
        pi += 1;
    }
    pi == pat.len()
}

fn match_char_class(rest: &[u8], ch: u8) -> Option<(bool, usize)> {
    let mut i = 0usize;
    let negate = if i < rest.len() && (rest[i] == b'!' || rest[i] == b'^') {
        i += 1;
        true
    } else {
        false
    };
    let mut matched = false;
    let mut first = true;
    while i < rest.len() {
        if rest[i] == b']' && !first {
            return Some((if negate { !matched } else { matched }, i + 1));
        }
        first = false;
        let lo = if rest[i] == b'\\' && i + 1 < rest.len() {
            i += 1;
            rest[i]
        } else {
            rest[i]
        };
        if i + 2 < rest.len() && rest[i + 1] == b'-' && rest[i + 2] != b']' {
            i += 2;
            let hi = if rest[i] == b'\\' && i + 1 < rest.len() {
                i += 1;
                rest[i]
            } else {
                rest[i]
            };
            if ch >= lo && ch <= hi {
                matched = true;
            }
        } else if ch == lo {
            matched = true;
        }
        i += 1;
    }
    None
}

// Keep `Path` imported cleanly on all platforms.
#[allow(dead_code)]
fn _ensure_path_ref(_p: &Path) {}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{Commit, FileMode, Tree, TreeEntry};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestRepo {
        root: PathBuf,
        extra_dirs: Vec<PathBuf>,
        repo: RepoPaths,
        odb: Odb,
        refs: RefStore,
    }

    impl Drop for TestRepo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
            for d in &self.extra_dirs {
                let _ = fs::remove_dir_all(d);
            }
        }
    }

    impl TestRepo {
        fn new(label: &str) -> Self {
            let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "rgit-branch-test-{}-{}-{}",
                label,
                std::process::id(),
                id
            ));
            let _ = fs::remove_dir_all(&root);
            let git_dir = root.join(".git");
            fs::create_dir_all(git_dir.join("objects/info")).unwrap();
            fs::create_dir_all(git_dir.join("objects/pack")).unwrap();
            fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
            fs::create_dir_all(git_dir.join("refs/tags")).unwrap();
            fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();
            fs::write(
                git_dir.join("config"),
                b"[user]\n\tname = Tester\n\temail = t@example.com\n",
            )
            .unwrap();

            let repo = RepoPaths::from_git_dir(&git_dir, Some(root.clone())).unwrap();
            let odb = Odb::open_repo(&repo).unwrap();
            let refs = RefStore::open(&repo).unwrap();
            TestRepo {
                root,
                extra_dirs: Vec::new(),
                repo,
                odb,
                refs,
            }
        }

        fn make_commit(&self, content: &[u8], parents: Vec<ObjectId>, msg: &str) -> ObjectId {
            let blob = self.odb.write(ObjectKind::Blob, content).unwrap();
            let mut tree = Tree::new();
            tree.insert(TreeEntry::new(FileMode::Regular, b"f".to_vec(), blob));
            let tree_id = self.odb.write(ObjectKind::Tree, &tree.serialize()).unwrap();
            let sig = Signature::new("Tester", "t@example.com", Timestamp::new(1_700_000_000, 0));
            let commit = Commit::new(tree_id, parents, sig.clone(), sig, Vec::new(), msg);
            self.odb
                .write(ObjectKind::Commit, &commit.serialize())
                .unwrap()
        }

        fn set_ref(&self, name: &str, oid: ObjectId) {
            let r = RefName::new(name).unwrap();
            self.refs.update(&r, &oid, None, Some("setup")).unwrap();
        }
    }

    #[test]
    fn create_list_upstream_and_filter_branches() {
        let tr = TestRepo::new("create-list");
        let c1 = tr.make_commit(b"one\n", vec![], "c1");
        let c2 = tr.make_commit(b"two\n", vec![c1], "c2");
        let c3 = tr.make_commit(b"three\n", vec![c1], "c3");

        tr.set_ref("refs/heads/main", c2);
        tr.set_ref("refs/remotes/origin/main", c1);

        // Invalid branch names rejected.
        assert!(create_branch(&tr.repo, &tr.refs, "-bad", None, &BranchOptions::default()).is_err());
        assert!(create_branch(&tr.repo, &tr.refs, "HEAD", None, &BranchOptions::default()).is_err());
        assert!(
            create_branch(&tr.repo, &tr.refs, "a..b", None, &BranchOptions::default()).is_err()
        );

        // Create feature/a at c1 with --track (tracks main), and feature/b at c3 with -u origin/main.
        create_branch(
            &tr.repo,
            &tr.refs,
            "feature/a",
            Some(c1),
            &BranchOptions {
                track: true,
                ..Default::default()
            },
        )
        .unwrap();
        create_branch(
            &tr.repo,
            &tr.refs,
            "feature/b",
            Some(c3),
            &BranchOptions {
                upstream: Some("origin/main".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        // Duplicate creation without force fails; with force moves branch.
        assert!(
            create_branch(&tr.repo, &tr.refs, "feature/a", Some(c2), &BranchOptions::default())
                .is_err()
        );
        create_branch(
            &tr.repo,
            &tr.refs,
            "feature/a",
            Some(c2),
            &BranchOptions {
                force: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(tr.refs.resolve("refs/heads/feature/a").unwrap(), Some(c2));

        // list_branches with pattern & upstream & is_head.
        let all_local = list_branches(&tr.refs, None).unwrap();
        assert_eq!(all_local.len(), 3);
        let main_info = all_local.iter().find(|b| b.name == "main").unwrap();
        assert!(main_info.is_head);
        assert_eq!(main_info.id, c2);

        let feats = list_branches(&tr.refs, Some("feature/*")).unwrap();
        assert_eq!(feats.len(), 2);
        assert_eq!(feats[0].name, "feature/a");
        assert_eq!(feats[0].upstream.as_deref(), Some("main"));
        assert_eq!(feats[1].name, "feature/b");
        assert_eq!(feats[1].upstream.as_deref(), Some("origin/main"));

        // Filtered listing: remotes, all, merged, no-merged, contains, points-at.
        let remotes = list_branches_filtered(
            &tr.refs,
            Some(&tr.odb),
            &BranchListOptions {
                scope: BranchListScope::Remotes,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(remotes.len(), 1);
        assert_eq!(remotes[0].name, "origin/main");

        let merged_into_c2 = list_branches_filtered(
            &tr.refs,
            Some(&tr.odb),
            &BranchListOptions {
                merged: Some(c2),
                ..Default::default()
            },
        )
        .unwrap();
        let names: Vec<&str> = merged_into_c2.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(names, vec!["feature/a", "main"]);

        let unmerged_c2 = list_branches_filtered(
            &tr.refs,
            Some(&tr.odb),
            &BranchListOptions {
                no_merged: Some(c2),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(unmerged_c2.len(), 1);
        assert_eq!(unmerged_c2[0].name, "feature/b");

        let points_c3 = list_branches_filtered(
            &tr.refs,
            Some(&tr.odb),
            &BranchListOptions {
                points_at: Some(c3),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(points_c3.len(), 1);
        assert_eq!(points_c3[0].name, "feature/b");
    }

    #[test]
    fn delete_branch_guards_current_unmerged_and_linked_worktree_and_cleans_config() {
        let mut tr = TestRepo::new("delete-guards");
        let c1 = tr.make_commit(b"base\n", vec![], "c1");
        let c2 = tr.make_commit(b"merged\n", vec![c1], "c2");
        let c3 = tr.make_commit(b"unmerged\n", vec![c1], "c3");

        tr.set_ref("refs/heads/main", c2);
        tr.set_ref("refs/heads/merged-br", c1);
        tr.set_ref("refs/heads/unmerged-br", c3);
        tr.set_ref("refs/heads/wt-br", c1);

        // Attach upstream config to `merged-br` pointing at `main` so we can verify config cleanup.
        set_branch_upstream(&tr.repo, &tr.refs, "merged-br", Some("main")).unwrap();

        // 1. Refuse deleting current branch (even with force).
        assert!(delete_branch(&tr.repo, &tr.refs, "main", true).is_err());

        // 2. Refuse deleting unmerged branch with force=false; allow with force=true.
        assert!(delete_branch(&tr.repo, &tr.refs, "unmerged-br", false).is_err());
        assert!(tr.refs.resolve("refs/heads/unmerged-br").unwrap().is_some());
        delete_branch(&tr.repo, &tr.refs, "unmerged-br", true).unwrap();
        assert!(tr.refs.resolve("refs/heads/unmerged-br").unwrap().is_none());

        // 3. Delete merged branch with force=false and verify `branch.merged-br` config removed.
        delete_branch(&tr.repo, &tr.refs, "merged-br", false).unwrap();
        assert!(tr.refs.resolve("refs/heads/merged-br").unwrap().is_none());
        let cfg = Config::load(tr.repo.git_dir()).unwrap();
        assert!(cfg.get("branch.merged-br.remote").is_none());
        assert!(cfg.get("branch.merged-br.merge").is_none());

        // 4. Create a linked worktree checking out `wt-br` and refuse deleting it even with force.
        let wt_dir = tr.root.parent().unwrap().join(format!(
            "{}-linked-wt",
            tr.root.file_name().unwrap().to_string_lossy()
        ));
        tr.extra_dirs.push(wt_dir.clone());
        WorktreeOps::new(&tr.repo)
            .add(&wt_dir, Some("wt-br"), false, false)
            .unwrap();

        let err = delete_branch(&tr.repo, &tr.refs, "wt-br", true).unwrap_err();
        assert!(matches!(err, Error::Refused(_)));
        assert!(tr.refs.resolve("refs/heads/wt-br").unwrap().is_some());
    }

    #[test]
    fn rename_copy_and_upstream_unset_work_across_df_and_head() {
        let tr = TestRepo::new("rename-copy");
        let c1 = tr.make_commit(b"c1\n", vec![], "c1");
        tr.set_ref("refs/heads/main", c1);
        tr.set_ref("refs/heads/topic", c1);
        set_branch_upstream(&tr.repo, &tr.refs, "topic", Some("main")).unwrap();

        // Rename `topic` -> `topic/sub` (D/F transition) preserves config and reflog.
        rename_branch(&tr.repo, &tr.refs, "topic", "topic/sub", false).unwrap();
        assert!(tr.refs.resolve("refs/heads/topic").unwrap().is_none());
        assert_eq!(tr.refs.resolve("refs/heads/topic/sub").unwrap(), Some(c1));
        let cfg = Config::load(tr.repo.git_dir()).unwrap();
        assert_eq!(cfg.get("branch.topic/sub.remote").as_deref(), Some("."));
        assert_eq!(
            cfg.get("branch.topic/sub.merge").as_deref(),
            Some("refs/heads/main")
        );
        assert!(cfg.get("branch.topic.remote").is_none());
        let log = tr.refs.reflog("refs/heads/topic/sub").unwrap();
        assert!(log
            .last()
            .unwrap()
            .message()
            .contains("Branch: renamed refs/heads/topic to refs/heads/topic/sub"));

        // Copy `topic/sub` -> `topic-copy` clones config and reflog.
        copy_branch(&tr.repo, &tr.refs, "topic/sub", "topic-copy", false).unwrap();
        assert_eq!(tr.refs.resolve("refs/heads/topic-copy").unwrap(), Some(c1));
        let cfg2 = Config::load(tr.repo.git_dir()).unwrap();
        assert_eq!(cfg2.get("branch.topic-copy.remote").as_deref(), Some("."));
        let copy_log = tr.refs.reflog("refs/heads/topic-copy").unwrap();
        assert!(copy_log
            .last()
            .unwrap()
            .message()
            .contains("Branch: copied refs/heads/topic/sub to refs/heads/topic-copy"));

        // Unset upstream on `topic-copy`.
        set_branch_upstream(&tr.repo, &tr.refs, "topic-copy", None).unwrap();
        let cfg3 = Config::load(tr.repo.git_dir()).unwrap();
        assert!(cfg3.get("branch.topic-copy.remote").is_none());

        // Rename current branch `main` -> `trunk` updates HEAD symbolically.
        rename_branch(&tr.repo, &tr.refs, "main", "trunk", false).unwrap();
        assert_eq!(
            tr.refs.read_head().unwrap(),
            Head::Attached {
                refname: "refs/heads/trunk".to_string(),
                id: c1
            }
        );

        // Create with switch=true switches HEAD.
        create_branch(
            &tr.repo,
            &tr.refs,
            "switched",
            Some(c1),
            &BranchOptions {
                switch: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            tr.refs.read_head().unwrap(),
            Head::Attached {
                refname: "refs/heads/switched".to_string(),
                id: c1
            }
        );
    }

    #[test]
    fn delete_upstream_precedence_and_linked_worktree_rename_and_unborn_rename() {
        // 1. Unborn branch rename updates HEAD symbolically.
        let unborn = TestRepo::new("unborn-rename");
        rename_branch(&unborn.repo, &unborn.refs, "main", "trunk", false).unwrap();
        assert_eq!(
            unborn.refs.read_head().unwrap(),
            Head::Unborn {
                refname: "refs/heads/trunk".to_string()
            }
        );

        // 2. Upstream precedence during `delete_branch(..., false)`.
        let mut tr = TestRepo::new("upstream-delete-and-wt-rename");
        let c1 = tr.make_commit(b"c1\n", vec![], "c1");
        let c2 = tr.make_commit(b"c2\n", vec![c1], "c2");
        tr.set_ref("refs/heads/main", c2);
        tr.set_ref("refs/heads/base", c1);
        tr.set_ref("refs/heads/feat", c2);

        // `feat` is merged into HEAD (`c2 == c2`), but NOT merged into its upstream `base` (`c1`).
        // Upstream Git refuses non-forced delete!
        set_branch_upstream(&tr.repo, &tr.refs, "feat", Some("base")).unwrap();
        assert!(matches!(
            delete_branch(&tr.repo, &tr.refs, "feat", false),
            Err(Error::Refused(_))
        ));

        // Now set `main` behind (`c1`) and `feat` tracks `up` (`c2`): `feat` is merged into its
        // upstream even though not merged into HEAD -> non-forced delete succeeds!
        tr.set_ref("refs/heads/main", c1);
        tr.set_ref("refs/heads/up", c2);
        set_branch_upstream(&tr.repo, &tr.refs, "feat", Some("up")).unwrap();
        delete_branch(&tr.repo, &tr.refs, "feat", false).unwrap();
        assert!(tr.refs.resolve("refs/heads/feat").unwrap().is_none());

        // 3. Linked worktree rename updates the linked worktree's HEAD; force-rename ONTO a
        //    linked worktree branch is refused.
        tr.set_ref("refs/heads/wt-src", c1);
        tr.set_ref("refs/heads/other", c2);
        let wt_dir = tr.root.parent().unwrap().join(format!(
            "{}-wt-ren",
            tr.root.file_name().unwrap().to_string_lossy()
        ));
        tr.extra_dirs.push(wt_dir.clone());
        WorktreeOps::new(&tr.repo)
            .add(&wt_dir, Some("wt-src"), false, false)
            .unwrap();

        // Refused: force-renaming `other` onto `wt-src` which is checked out in linked worktree.
        assert!(matches!(
            rename_branch(&tr.repo, &tr.refs, "other", "wt-src", true),
            Err(Error::Refused(_))
        ));

        // Allowed: renaming `wt-src` -> `wt-dst` updates linked worktree HEAD.
        rename_branch(&tr.repo, &tr.refs, "wt-src", "wt-dst", false).unwrap();
        let wts = WorktreeOps::new(&tr.repo).list().unwrap();
        let linked = wts.worktrees.iter().find(|w| !w.is_main).unwrap();
        assert_eq!(linked.branch.as_deref(), Some("refs/heads/wt-dst"));
    }

    #[test]
    fn create_branch_invalid_upstream_is_atomic_and_bare_delete_head_branch() {
        let mut tr = TestRepo::new("atomic-upstream-and-bare-delete");
        let c1 = tr.make_commit(b"c1\n", vec![], "c1");
        tr.set_ref("refs/heads/main", c1);

        // 1. Invalid upstream spec must fail WITHOUT creating the branch ref.
        let res = create_branch(
            &tr.repo,
            &tr.refs,
            "should-not-exist",
            Some(c1),
            &BranchOptions {
                upstream: Some("nonexistent-remote/missing".to_string()),
                ..Default::default()
            },
        );
        assert!(matches!(res, Err(Error::Refused(_))));
        assert!(
            tr.refs.resolve("refs/heads/should-not-exist").unwrap().is_none(),
            "failed create_branch must not leave branch ref behind"
        );

        // 2. Bare repository allows deleting the HEAD branch unless checked out in a linked worktree.
        let bare_repo = RepoPaths::from_parts(tr.repo.git_dir(), tr.repo.common_dir(), None, true);
        let bare_refs = RefStore::open(&bare_repo).unwrap();

        // Add a linked worktree checking out `main`: deleting `main` MUST be refused even in bare mode.
        let wt_dir = tr.root.parent().unwrap().join(format!(
            "{}-bare-wt",
            tr.root.file_name().unwrap().to_string_lossy()
        ));
        tr.extra_dirs.push(wt_dir.clone());
        WorktreeOps::new(&bare_repo)
            .add(&wt_dir, Some("main"), false, false)
            .unwrap();
        assert!(matches!(
            delete_branch(&bare_repo, &bare_refs, "main", true),
            Err(Error::Refused(_))
        ));

        // Remove the linked worktree; now deleting `main` (which bare HEAD points to) succeeds.
        WorktreeOps::new(&bare_repo)
            .remove(
                &wt_dir,
                &rgit_index_worktree::WorktreeRemoveOptions {
                    force: true,
                    ..Default::default()
                },
            )
            .unwrap();
        delete_branch(&bare_repo, &bare_refs, "main", true).unwrap();
        assert!(bare_refs.resolve("refs/heads/main").unwrap().is_none());
    }
}
