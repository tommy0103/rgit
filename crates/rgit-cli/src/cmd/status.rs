//! `git status` subcommand implementation (extracted from `cmd/worktree.rs`) and shared
//! long/short/porcelain status formatters reused by `git commit`.

use crate::cli_util::{
    abbrev_oid, build_pathspec, load_repo_ignore_defaults, quote_path_for_config, CliError,
};
use crate::cmd::worktree::{
    config_bool, flatten_tree, format_display_path, is_nested_git_dir, is_strict_descendant,
    join_wt, normalize_pathspecs_for_repo, read_head_tree_oid, read_or_empty_index, ZERO_OID_HEX,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{
    status, Index, StatusEntry, StatusOptions, StatusReport, StatusState,
};
use rgit_object::{hash_object, ObjectId, ObjectKind};
use rgit_refs_config::{Config, IgnoreStack, MatchResult, Pathspec};
use rgit_revwalk_diff::{detect_renames_with_odb, DiffFile, DiffOptions, DiffStatus, RenameOptions};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::io::{self, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StatusFormat {
    Long,
    Short,
    PorcelainV1,
    PorcelainV2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IgnoredMode {
    No,
    Traditional,
    Matching,
}

/// Entry point for `git status`.
pub(crate) fn cmd_status(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut format_explicit: Option<StatusFormat> = None;
    let mut show_branch_explicit: Option<bool> = None;
    let mut untracked_explicit: Option<Option<u8>> = None;
    let mut ignored_mode = IgnoredMode::No;
    let mut nul_terminated = false;
    let mut ahead_behind_explicit: Option<bool> = None;
    let mut renames_explicit: Option<(bool, u8)> = None;
    let mut show_stash_explicit: Option<bool> = None;
    let mut ignore_submodules: Option<String> = None;
    let mut _column: Option<String> = None;
    let mut verbose_count: usize = 0;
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
            "--ignored" | "--ignored=traditional" => ignored_mode = IgnoredMode::Traditional,
            "--ignored=matching" => ignored_mode = IgnoredMode::Matching,
            "--ignored=no" => ignored_mode = IgnoredMode::No,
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
            "-v" | "--verbose" => verbose_count += 1,
            "--no-lock-index" => {}
            s if s.starts_with('-') && s.len() > 1 && !s.starts_with("--") => {
                let chars: Vec<char> = s[1..].chars().collect();
                let mut j = 0;
                while j < chars.len() {
                    match chars[j] {
                        's' => format_explicit = Some(StatusFormat::Short),
                        'b' => show_branch_explicit = Some(true),
                        'z' => nul_terminated = true,
                        'v' => verbose_count += 1,
                        'u' => {
                            let rest: String = chars[j + 1..].iter().collect();
                            if rest.is_empty() {
                                untracked_explicit = Some(Some(1));
                            } else {
                                untracked_explicit = Some(parse_untracked_mode(&rest)?);
                            }
                            break;
                        }
                        'M' => {
                            let rest: String = chars[j + 1..].iter().collect();
                            let pct = if rest.is_empty() {
                                50
                            } else {
                                parse_rename_threshold(&rest)?
                            };
                            renames_explicit = Some((true, pct));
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
        show_ignored: ignored_mode == IgnoredMode::Traditional,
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

    if ignored_mode == IgnoredMode::Matching && untracked.is_some() {
        collect_matching_ignored(&repo, &index, &ignore, &status_opts.pathspec, &mut report)?;
    }

    // Handle symlinks replacing tracked directories (`t7515.3`); zero-cost on clean repos.
    fixup_symlink_replaced_tracked_dirs(&repo, &index, &status_opts.pathspec, &mut report)?;

    // Reconcile duplicate entries in a corrupt HEAD tree against stage-0 index (`t4058.15`);
    // zero-cost on clean and non-corrupt repos.
    fixup_duplicate_head_tree_entries(&repo, &index, &mut report)?;

    if detect_copies {
        apply_staged_renames_and_copies(&repo, &index, &mut report, rename_threshold)?;
    }

    let wt_rename_scores = if detect_renames {
        apply_worktree_renames(&repo, &index, &mut report, rename_threshold)?
    } else {
        BTreeMap::new()
    };

    // If show_branch was requested with --no-ahead-behind, populate upstream name and
    // light OID equality check (no revwalk) so `[gone]` vs `[different]` vs up-to-date works.
    let no_ab_state = if show_branch && !ahead_behind {
        populate_upstream_name_only(&repo, &mut report)
    } else {
        None
    };

    let mut out = io::BufWriter::new(io::stdout().lock());
    match format {
        StatusFormat::PorcelainV1 => {
            if show_branch && no_ab_state.is_some() {
                let hdr = format_branch_header_with_no_ab(&report, no_ab_state);
                out.write_all(hdr.as_bytes())?;
                out.write_all(if nul_terminated { b"\0" } else { b"\n" })?;
                let bytes = report.format_porcelain(false, nul_terminated);
                out.write_all(&bytes)?;
            } else {
                let bytes = report.format_porcelain(show_branch, nul_terminated);
                out.write_all(&bytes)?;
            }
        }
        StatusFormat::Short => {
            write_status_short_with_no_ab(
                &mut out,
                &repo,
                &report,
                show_branch,
                nul_terminated,
                relative_paths,
                no_ab_state,
            )?;
        }
        StatusFormat::PorcelainV2 => {
            write_status_porcelain_v2(
                &mut out,
                &repo,
                &index,
                &report,
                &wt_rename_scores,
                show_branch,
                ahead_behind,
                show_stash,
                nul_terminated,
            )?;
        }
        StatusFormat::Long => {
            write_status_long_with_no_ab(
                &mut out,
                &repo,
                &report,
                show_stash,
                relative_paths,
                untracked,
                no_ab_state,
            )?;
        }
    }
    out.flush()?;
    drop(out);

    if format == StatusFormat::Long && verbose_count > 0 {
        let has_staged = report.entries.iter().any(|e| {
            !e.is_unmerged()
                && e.index_state != StatusState::Unmodified
                && e.index_state != StatusState::Untracked
                && e.index_state != StatusState::Ignored
        });
        if has_staged {
            let mut diff_args = vec!["--cached".to_string()];
            if !positionals.is_empty() {
                diff_args.push("--".to_string());
                diff_args.extend(positionals.iter().cloned());
            }
            let _ = crate::cmd::diff::run(opts, "diff", &diff_args)?;
        }
        if verbose_count >= 2 {
            let has_wt = report.entries.iter().any(|e| {
                !e.is_unmerged()
                    && e.worktree_state != StatusState::Unmodified
                    && e.worktree_state != StatusState::Untracked
                    && e.worktree_state != StatusState::Ignored
            });
            if has_wt {
                let mut diff_args = Vec::new();
                if !positionals.is_empty() {
                    diff_args.push("--".to_string());
                    diff_args.extend(positionals.iter().cloned());
                }
                let _ = crate::cmd::diff::run(opts, "diff", &diff_args)?;
            }
        }
    }
    Ok(0)
}

pub(crate) fn parse_untracked_mode(m: &str) -> Result<Option<u8>, CliError> {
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

pub(crate) fn resolve_status_rename_config(config: &Config) -> (bool, bool, u8) {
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

/// Reconciles status entries when a corrupt HEAD tree contains duplicate entries for the same
/// path (`t4058.15`): `reset --hard` / `read-tree` keeps the final tree entry in stage-0 index,
/// while linear tree-vs-index diffing emits spurious `Deleted` rows for the extra duplicates.
///
/// Strictly guarded on an entry having `index_state == Deleted` while ALSO existing as a non-ITA
/// stage-0 entry in the index — impossible on any normal or clean repo (zero I/O, zero allocs).
fn fixup_duplicate_head_tree_entries(
    repo: &Repo,
    index: &Index,
    report: &mut StatusReport,
) -> Result<(), CliError> {
    let dup_paths: HashSet<Vec<u8>> = report
        .entries
        .iter()
        .filter(|e| {
            !e.is_unmerged()
                && e.index_state == StatusState::Deleted
                && index
                    .get(&e.path, 0)
                    .map_or(false, |ie| !ie.flags().intent_to_add())
        })
        .map(|e| e.path.clone())
        .collect();
    if dup_paths.is_empty() {
        return Ok(());
    }

    let head_map = match read_head_tree_oid(repo)? {
        Some(tid) => flatten_tree(repo.odb(), &tid)?,
        None => return Ok(()),
    };

    // Preserve any non-Unmodified worktree_state observed for each colliding path.
    let mut wt_by_path: BTreeMap<Vec<u8>, StatusState> = BTreeMap::new();
    for e in &report.entries {
        if dup_paths.contains(&e.path) && e.worktree_state != StatusState::Unmodified {
            wt_by_path.insert(e.path.clone(), e.worktree_state);
        }
    }

    let mut seen: HashSet<Vec<u8>> = HashSet::new();
    report.entries.retain_mut(|e| {
        if !dup_paths.contains(&e.path) {
            return true;
        }
        if !seen.insert(e.path.clone()) {
            return false;
        }
        let wt_state = wt_by_path
            .get(&e.path)
            .copied()
            .unwrap_or(StatusState::Unmodified);
        let idx_state = match (head_map.get(&e.path), index.get(&e.path, 0)) {
            (Some(&(hm, hid)), Some(ie)) => {
                if hm == ie.mode() && hid == *ie.id() {
                    StatusState::Unmodified
                } else if (hm & 0o170000) != (ie.mode() & 0o170000) {
                    StatusState::TypeChanged
                } else {
                    StatusState::Modified
                }
            }
            (None, Some(_)) => StatusState::Added,
            (Some(_), None) => StatusState::Deleted,
            (None, None) => StatusState::Unmodified,
        };
        e.index_state = idx_state;
        e.worktree_state = wt_state;
        !(e.index_state == StatusState::Unmodified && e.worktree_state == StatusState::Unmodified)
    });

    Ok(())
}

/// When a symlink replaces a tracked directory in the worktree (e.g. `rm -rf copy && ln -s dir copy`),
/// `lstat("copy/file1")` traverses the symlink into `dir/file1`, masking the deletion of tracked
/// files under `copy/`. Upstream Git reports all tracked files beneath the symlink as deleted
/// (` D copy/file1`, ` D copy/file2`) alongside the untracked symlink (`?? copy`) (`t7515.3`).
///
/// Guarded on the presence of an untracked/ignored non-dir entry in `report.entries`, so clean
/// repos and dirty repos without untracked files incur zero syscalls and zero allocations.
fn fixup_symlink_replaced_tracked_dirs(
    repo: &Repo,
    index: &Index,
    pathspec: &Option<Pathspec>,
    report: &mut StatusReport,
) -> Result<(), CliError> {
    let has_candidate = report.entries.iter().any(|e| {
        !e.is_dir
            && matches!(
                (e.index_state, e.worktree_state),
                (StatusState::Untracked, StatusState::Untracked)
                    | (StatusState::Ignored, StatusState::Ignored)
            )
    });
    if !has_candidate {
        return Ok(());
    }

    let wt = repo.work_tree()?;

    // Collect tracked ancestor directory prefixes from index entries.
    let mut tracked_dirs: HashSet<Vec<u8>> = HashSet::new();
    for entry in index.entries() {
        let p = entry.path();
        let mut pos = 0;
        while let Some(rel) = p[pos..].iter().position(|&b| b == b'/') {
            let slash = pos + rel;
            let anc = &p[..slash];
            if !tracked_dirs.contains(anc) {
                tracked_dirs.insert(anc.to_vec());
            }
            pos = slash + 1;
        }
    }
    if tracked_dirs.is_empty() {
        return Ok(());
    }

    let mut symlink_dirs: Vec<Vec<u8>> = Vec::new();
    for e in &report.entries {
        if !e.is_dir
            && matches!(
                (e.index_state, e.worktree_state),
                (StatusState::Untracked, StatusState::Untracked)
                    | (StatusState::Ignored, StatusState::Ignored)
            )
            && tracked_dirs.contains(&e.path)
        {
            if let Ok(meta) = fs::symlink_metadata(join_wt(wt, &e.path)) {
                if meta.file_type().is_symlink() {
                    symlink_dirs.push(e.path.clone());
                }
            }
        }
    }
    if symlink_dirs.is_empty() {
        return Ok(());
    }

    let mut unmerged_paths: HashSet<&[u8]> = HashSet::new();
    for entry in index.entries() {
        if entry.stage() > 0 {
            unmerged_paths.insert(entry.path());
        }
    }

    let mut deleted_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    for entry in index.entries() {
        if entry.stage() != 0 || unmerged_paths.contains(entry.path()) {
            continue;
        }
        if let Some(ps) = pathspec {
            if !ps.matches(entry.path(), false) {
                continue;
            }
        }
        if symlink_dirs
            .iter()
            .any(|d| is_strict_descendant(entry.path(), d))
        {
            deleted_paths.insert(entry.path().to_vec());
        }
    }
    if deleted_paths.is_empty() {
        return Ok(());
    }

    // Update any existing tracked rows for affected paths, and collect newly-deleted paths.
    for e in &mut report.entries {
        if !e.is_unmerged()
            && !matches!(
                (e.index_state, e.worktree_state),
                (StatusState::Untracked, StatusState::Untracked)
                    | (StatusState::Ignored, StatusState::Ignored)
            )
            && deleted_paths.remove(&e.path)
        {
            e.worktree_state = StatusState::Deleted;
        }
    }

    if !deleted_paths.is_empty() {
        // Maintain canonical section ordering: tracked/unmerged (sorted) -> untracked -> ignored.
        let mut tracked_rows: Vec<StatusEntry> = Vec::new();
        let mut untracked_rows: Vec<StatusEntry> = Vec::new();
        let mut ignored_rows: Vec<StatusEntry> = Vec::new();
        for e in report.entries.drain(..) {
            if e.index_state == StatusState::Untracked && e.worktree_state == StatusState::Untracked
            {
                untracked_rows.push(e);
            } else if e.index_state == StatusState::Ignored
                && e.worktree_state == StatusState::Ignored
            {
                ignored_rows.push(e);
            } else {
                tracked_rows.push(e);
            }
        }
        for p in deleted_paths {
            tracked_rows.push(StatusEntry {
                path: p,
                orig_path: None,
                index_state: StatusState::Unmodified,
                worktree_state: StatusState::Deleted,
                is_dir: false,
            });
        }
        tracked_rows.sort_by(|a, b| a.path.cmp(&b.path));
        report.entries.extend(tracked_rows);
        report.entries.extend(untracked_rows);
        report.entries.extend(ignored_rows);
    }

    Ok(())
}

/// Collects ignored paths under `--ignored=matching` semantics (`t7521`), independent of
/// `--untracked-files=normal` vs `--untracked-files=all`:
/// - An explicitly ignored directory containing NO tracked files is reported as `dir/` without
///   descending into it (even under `-uall`).
/// - An ignored directory containing tracked files IS descended into with `parent_ignored = true`
///   so its individual untracked files are listed as ignored.
/// - A non-ignored directory (whether containing tracked files, untracked files, or only ignored
///   files) IS always descended into so individual matching ignored files/subdirectories inside
///   are reported without collapsing the non-ignored parent directory.
fn collect_matching_ignored(
    repo: &Repo,
    index: &Index,
    base_ignore: &IgnoreStack,
    pathspec: &Option<Pathspec>,
    report: &mut StatusReport,
) -> Result<(), CliError> {
    let wt = repo.work_tree()?;

    let mut tracked_files: HashSet<Vec<u8>> = HashSet::new();
    let mut tracked_gitlinks: HashSet<Vec<u8>> = HashSet::new();
    let mut tracked_dirs: HashSet<Vec<u8>> = HashSet::new();
    for entry in index.entries() {
        let p = entry.path();
        if entry.is_gitlink() {
            tracked_gitlinks.insert(p.to_vec());
        }
        if tracked_files.insert(p.to_vec()) {
            let mut pos = 0;
            while let Some(rel) = p[pos..].iter().position(|&b| b == b'/') {
                let slash = pos + rel;
                let anc = &p[..slash];
                if !tracked_dirs.contains(anc) {
                    tracked_dirs.insert(anc.to_vec());
                }
                pos = slash + 1;
            }
        }
    }

    let mut stack = base_ignore.clone();
    let mut ignored_rows: Vec<StatusEntry> = Vec::new();
    walk_matching_ignored(
        wt,
        b"",
        &tracked_files,
        &tracked_gitlinks,
        &tracked_dirs,
        &mut stack,
        pathspec,
        false,
        &mut ignored_rows,
    )?;

    ignored_rows.sort_by(|a, b| a.path.cmp(&b.path));
    report.entries.extend(ignored_rows);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn walk_matching_ignored(
    dir_fs: &Path,
    rel_dir: &[u8],
    tracked_files: &HashSet<Vec<u8>>,
    tracked_gitlinks: &HashSet<Vec<u8>>,
    tracked_dirs: &HashSet<Vec<u8>>,
    ignore: &mut IgnoreStack,
    pathspec: &Option<Pathspec>,
    parent_ignored: bool,
    out: &mut Vec<StatusEntry>,
) -> Result<(), CliError> {
    let read_dir = match fs::read_dir(dir_fs) {
        Ok(rd) => rd,
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied
            ) =>
        {
            return Ok(());
        }
        Err(e) => return Err(CliError::from(e)),
    };

    let mut entries: Vec<(Vec<u8>, std::path::PathBuf, fs::FileType)> = Vec::new();
    let mut gi_path: Option<std::path::PathBuf> = None;
    for res in read_dir {
        let Ok(ent) = res else { continue };
        let name = ent.file_name().as_bytes().to_vec();
        if name == b".git" || name == b"." || name == b".." {
            continue;
        }
        let Ok(ft) = ent.file_type() else { continue };
        let path = ent.path();
        if !parent_ignored
            && name == b".gitignore"
            && (ft.is_file() || (ft.is_symlink() && path.is_file()))
        {
            gi_path = Some(path.clone());
        }
        entries.push((name, path, ft));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut pushed = false;
    if let Some(ref gi) = gi_path {
        let base_rel = Path::new(std::str::from_utf8(rel_dir).unwrap_or(""));
        if ignore.add_file(base_rel, gi).is_ok() {
            pushed = true;
        }
    }

    let walk_res = (|| -> Result<(), CliError> {
        for (name, child_fs, ft) in entries {
            let mut child_rel = Vec::with_capacity(rel_dir.len() + 1 + name.len());
            if !rel_dir.is_empty() {
                child_rel.extend_from_slice(rel_dir);
                child_rel.push(b'/');
            }
            child_rel.extend_from_slice(&name);

            if ft.is_dir() {
                if tracked_gitlinks.contains(&child_rel) {
                    continue;
                }
                if let Some(ps) = pathspec {
                    if !ps.matches_prefix(&child_rel) {
                        continue;
                    }
                }
                let has_tracked = tracked_dirs.contains(&child_rel);
                let is_dir_ignored =
                    parent_ignored || matches!(ignore.check(&child_rel, true), MatchResult::Ignored);

                if !has_tracked && is_dir_ignored {
                    let ps_match = pathspec
                        .as_ref()
                        .map_or(true, |ps| ps.matches(&child_rel, true));
                    if ps_match {
                        out.push(StatusEntry {
                            path: child_rel,
                            orig_path: None,
                            index_state: StatusState::Ignored,
                            worktree_state: StatusState::Ignored,
                            is_dir: true,
                        });
                    }
                    continue;
                }

                if !has_tracked && is_nested_git_dir(&child_fs) {
                    continue;
                }

                walk_matching_ignored(
                    &child_fs,
                    &child_rel,
                    tracked_files,
                    tracked_gitlinks,
                    tracked_dirs,
                    ignore,
                    pathspec,
                    is_dir_ignored,
                    out,
                )?;
            } else {
                if tracked_files.contains(&child_rel) {
                    continue;
                }
                if let Some(ps) = pathspec {
                    if !ps.matches(&child_rel, false) {
                        continue;
                    }
                }
                let is_ignored = parent_ignored
                    || matches!(ignore.check(&child_rel, false), MatchResult::Ignored);
                if is_ignored {
                    out.push(StatusEntry {
                        path: child_rel,
                        orig_path: None,
                        index_state: StatusState::Ignored,
                        worktree_state: StatusState::Ignored,
                        is_dir: false,
                    });
                }
            }
        }
        Ok(())
    })();

    if pushed {
        ignore.pop_layer();
    }
    walk_res
}

/// Applies staged rename + copy detection (`status.renames=copies` / `diff.renames=copies`)
/// ONLY when the report already contains staged `Added` entries (zero I/O on clean repos).
pub(crate) fn apply_staged_renames_and_copies(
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

/// Detects worktree-only renames (pairing `worktree_state == Deleted` against
/// `worktree_state == Added`, e.g. from `git add -N`) without writing to the ODB.
///
/// Guarded on the presence of BOTH a worktree deletion and a worktree addition so clean repos
/// and ordinary dirty repos incur zero I/O and zero allocations (`t2203.15-16`).
fn apply_worktree_renames(
    repo: &Repo,
    index: &Index,
    report: &mut StatusReport,
    threshold: u8,
) -> Result<BTreeMap<Vec<u8>, u8>, CliError> {
    let has_wt_del = report
        .entries
        .iter()
        .any(|e| !e.is_unmerged() && e.worktree_state == StatusState::Deleted);
    let has_wt_add = report
        .entries
        .iter()
        .any(|e| !e.is_unmerged() && e.worktree_state == StatusState::Added);
    if !has_wt_del || !has_wt_add {
        return Ok(BTreeMap::new());
    }

    let wt = repo.work_tree()?;
    let odb = repo.odb();
    let thr = if threshold == 0 { 50 } else { threshold.min(100) };

    struct WtSrc {
        entry_idx: usize,
        path: Vec<u8>,
        mode: u32,
        id: ObjectId,
        bytes: Option<Vec<u8>>,
        consumed: bool,
    }
    struct WtDst {
        entry_idx: usize,
        path: Vec<u8>,
        mode: u32,
        id: ObjectId,
        bytes: Vec<u8>,
        matched: bool,
    }

    let mut srcs: Vec<WtSrc> = Vec::new();
    let mut dsts: Vec<WtDst> = Vec::new();

    for (idx, e) in report.entries.iter().enumerate() {
        if e.is_unmerged() {
            continue;
        }
        if e.worktree_state == StatusState::Deleted {
            if let Some(ie) = index.get(&e.path, 0) {
                if !ie.flags().intent_to_add() {
                    srcs.push(WtSrc {
                        entry_idx: idx,
                        path: e.path.clone(),
                        mode: ie.mode(),
                        id: *ie.id(),
                        bytes: None,
                        consumed: false,
                    });
                }
            }
        }
        if e.worktree_state == StatusState::Added {
            let full = join_wt(wt, &e.path);
            if let Ok(meta) = fs::symlink_metadata(&full) {
                let (mode, bytes) = if meta.file_type().is_symlink() {
                    match fs::read_link(&full) {
                        Ok(t) => (0o120000u32, t.as_os_str().as_bytes().to_vec()),
                        Err(_) => continue,
                    }
                } else if meta.is_file() {
                    let m = if (meta.permissions().mode() & 0o111) != 0 {
                        0o100755u32
                    } else {
                        0o100644u32
                    };
                    match fs::read(&full) {
                        Ok(b) => (m, b),
                        Err(_) => continue,
                    }
                } else {
                    continue;
                };
                let id = hash_object(ObjectKind::Blob, &bytes);
                dsts.push(WtDst {
                    entry_idx: idx,
                    path: e.path.clone(),
                    mode,
                    id,
                    bytes,
                    matched: false,
                });
            }
        }
    }

    if srcs.is_empty() || dsts.is_empty() {
        return Ok(BTreeMap::new());
    }

    let mut pairings: Vec<(usize, usize, u8)> = Vec::new();

    // Pass 1: exact OID matches within the same file category.
    for di in 0..dsts.len() {
        let d_cat = dsts[di].mode & 0o170000;
        let cand = (0..srcs.len())
            .filter(|&si| {
                !srcs[si].consumed
                    && srcs[si].id == dsts[di].id
                    && (srcs[si].mode & 0o170000) == d_cat
            })
            .min_by(|&a, &b| srcs[a].path.cmp(&srcs[b].path));
        if let Some(si) = cand {
            srcs[si].consumed = true;
            dsts[di].matched = true;
            pairings.push((si, di, 100));
        }
    }

    // Pass 2: inexact similarity matching for remaining candidates.
    let mut scored: Vec<(u8, usize, usize)> = Vec::new();
    for si in 0..srcs.len() {
        if srcs[si].consumed {
            continue;
        }
        if srcs[si].bytes.is_none() {
            let b = odb
                .read(&srcs[si].id)?
                .map(|o| o.into_data())
                .unwrap_or_default();
            srcs[si].bytes = Some(b);
        }
        let s_cat = srcs[si].mode & 0o170000;
        let s_bytes = srcs[si].bytes.as_deref().unwrap_or(b"");
        for di in 0..dsts.len() {
            if dsts[di].matched || (dsts[di].mode & 0o170000) != s_cat {
                continue;
            }
            let score = rgit_revwalk_diff::similarity_score(s_bytes, &dsts[di].bytes);
            if score >= thr {
                scored.push((score, si, di));
            }
        }
    }
    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| srcs[a.1].path.cmp(&srcs[b.1].path))
            .then_with(|| dsts[a.2].path.cmp(&dsts[b.2].path))
    });
    for (score, si, di) in scored {
        if srcs[si].consumed || dsts[di].matched {
            continue;
        }
        srcs[si].consumed = true;
        dsts[di].matched = true;
        pairings.push((si, di, score));
    }

    if pairings.is_empty() {
        return Ok(BTreeMap::new());
    }

    let mut scores: BTreeMap<Vec<u8>, u8> = BTreeMap::new();
    let mut extra_entries: Vec<StatusEntry> = Vec::new();
    let mut drop_indices: BTreeSet<usize> = BTreeSet::new();

    for (si, di, score) in pairings {
        let src_entry_idx = srcs[si].entry_idx;
        let dst_entry_idx = dsts[di].entry_idx;
        let src_path = srcs[si].path.clone();
        let dst_path = dsts[di].path.clone();

        if report.entries[src_entry_idx].index_state == StatusState::Unmodified {
            drop_indices.insert(src_entry_idx);
        } else {
            report.entries[src_entry_idx].worktree_state = StatusState::Unmodified;
        }

        scores.insert(dst_path.clone(), score);
        if report.entries[dst_entry_idx].index_state == StatusState::Unmodified {
            report.entries[dst_entry_idx].worktree_state = StatusState::Renamed;
            report.entries[dst_entry_idx].orig_path = Some(src_path);
        } else {
            report.entries[dst_entry_idx].worktree_state = StatusState::Unmodified;
            extra_entries.push(StatusEntry {
                path: dst_path,
                orig_path: Some(src_path),
                index_state: StatusState::Unmodified,
                worktree_state: StatusState::Renamed,
                is_dir: false,
            });
        }
    }

    if !drop_indices.is_empty() {
        let mut idx = 0usize;
        report.entries.retain(|_| {
            let keep = !drop_indices.contains(&idx);
            idx += 1;
            keep
        });
    }
    if !extra_entries.is_empty() {
        report.entries.extend(extra_entries);
        report.entries.sort_by(|a, b| a.path.cmp(&b.path));
    }

    Ok(scores)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UpstreamNoAb {
    Gone,
    UpToDate,
    Different,
}

fn populate_upstream_name_only(repo: &Repo, report: &mut StatusReport) -> Option<UpstreamNoAb> {
    let branch = report.branch.as_ref()?;
    let (tracking_ref, display) =
        crate::cmd::checkout::resolve_branch_upstream_tracking_ref(repo.config(), branch)?;
    report.upstream = Some(display);
    report.ahead_behind = None;
    match repo.refs().resolve(&tracking_ref).ok().flatten() {
        None => Some(UpstreamNoAb::Gone),
        Some(up_oid) => {
            if report.head == Some(up_oid) {
                Some(UpstreamNoAb::UpToDate)
            } else {
                Some(UpstreamNoAb::Different)
            }
        }
    }
}

fn format_branch_header_with_no_ab(
    report: &StatusReport,
    no_ab_state: Option<UpstreamNoAb>,
) -> String {
    let Some(state) = no_ab_state else {
        return report.format_branch_header();
    };
    let Some(ref branch) = report.branch else {
        return report.format_branch_header();
    };
    let Some(ref up) = report.upstream else {
        return report.format_branch_header();
    };
    let prefix = if report.head.is_none() {
        "## No commits yet on "
    } else {
        "## "
    };
    match state {
        UpstreamNoAb::Gone => format!("{}{}...{} [gone]", prefix, branch, up),
        UpstreamNoAb::UpToDate => format!("{}{}...{}", prefix, branch, up),
        UpstreamNoAb::Different => format!("{}{}...{} [different]", prefix, branch, up),
    }
}

fn count_stash_entries(repo: &Repo) -> usize {
    repo.refs()
        .reflog("refs/stash")
        .map(|v| v.len())
        .unwrap_or(0)
}

pub(crate) fn write_status_short<W: Write>(
    out: &mut W,
    repo: &Repo,
    report: &StatusReport,
    show_branch: bool,
    nul_terminated: bool,
    relative_paths: bool,
) -> Result<(), CliError> {
    write_status_short_with_no_ab(out, repo, report, show_branch, nul_terminated, relative_paths, None)
}

fn write_status_short_with_no_ab<W: Write>(
    out: &mut W,
    repo: &Repo,
    report: &StatusReport,
    show_branch: bool,
    nul_terminated: bool,
    relative_paths: bool,
    no_ab_state: Option<UpstreamNoAb>,
) -> Result<(), CliError> {
    if show_branch {
        let hdr = format_branch_header_with_no_ab(report, no_ab_state);
        out.write_all(hdr.as_bytes())?;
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
    wt_rename_scores: &BTreeMap<Vec<u8>, u8>,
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

        let (mh, hh, mi, hi) = if entry.index_state == StatusState::Unmodified
            && entry.worktree_state == StatusState::Renamed
        {
            // Worktree-only rename (`2 .R`): both HEAD and index slots reflect the
            // renamed-from index entry (`t2203.15-16`).
            let orig_key = entry.orig_path.as_deref().unwrap_or(&entry.path);
            let (m, h) = index
                .get(orig_key, 0)
                .filter(|e| !e.flags().intent_to_add())
                .map(|e| (e.mode(), e.id().to_hex()))
                .unwrap_or((0, ZERO_OID_HEX.to_string()));
            (m, h.clone(), m, h)
        } else {
            let head_key = entry.orig_path.as_deref().unwrap_or(&entry.path);
            let (mh, hh) = head_map
                .get(head_key)
                .map(|(m, id)| (*m, id.to_hex()))
                .unwrap_or((0, ZERO_OID_HEX.to_string()));
            let (mi, hi) = index
                .get(&entry.path, 0)
                .filter(|e| !e.flags().intent_to_add())
                .map(|e| (e.mode(), e.id().to_hex()))
                .unwrap_or((0, ZERO_OID_HEX.to_string()));
            (mh, hh, mi, hi)
        };
        let m_wt = if entry.worktree_state == StatusState::Unmodified {
            mi
        } else {
            wt_mode
        };
        let sub = if mh == 0o160000 || mi == 0o160000 {
            "S..."
        } else {
            "N..."
        };

        if let Some(ref orig) = entry.orig_path {
            let score = if entry.index_state == StatusState::Copied {
                "C100".to_string()
            } else if entry.worktree_state == StatusState::Renamed {
                let s = wt_rename_scores.get(&entry.path).copied().unwrap_or(100);
                format!("R{}", s)
            } else {
                "R100".to_string()
            };
            write!(
                out,
                "2 {}{} {} {:06o} {:06o} {:06o} {} {} {} ",
                x, y, sub, mh, mi, m_wt, hh, hi, score
            )?;
            write_v2_path(out, repo, &entry.path, false, nul_terminated)?;
            out.write_all(if nul_terminated { b"\0" } else { b"\t" })?;
            write_v2_path(out, repo, orig, false, nul_terminated)?;
            out.write_all(term)?;
        } else {
            write!(
                out,
                "1 {}{} {} {:06o} {:06o} {:06o} {} {} ",
                x, y, sub, mh, mi, m_wt, hh, hi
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

pub(crate) fn write_status_long<W: Write>(
    out: &mut W,
    repo: &Repo,
    report: &StatusReport,
    show_stash: bool,
    relative_paths: bool,
    untracked_mode: Option<u8>,
) -> Result<(), CliError> {
    write_status_long_with_no_ab(out, repo, report, show_stash, relative_paths, untracked_mode, None)
}

fn write_status_long_with_no_ab<W: Write>(
    out: &mut W,
    repo: &Repo,
    report: &StatusReport,
    show_stash: bool,
    relative_paths: bool,
    untracked_mode: Option<u8>,
    no_ab_state: Option<UpstreamNoAb>,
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
            untracked_mode,
            no_ab_state,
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
    write_status_long_inner(
        out,
        &mut trailer,
        repo,
        report,
        show_stash,
        relative_paths,
        untracked_mode,
        no_ab_state,
    )?;
    out.write_all(&trailer)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_status_long_inner<W: Write>(
    out: &mut W,
    trailer: &mut Vec<u8>,
    repo: &Repo,
    report: &StatusReport,
    show_stash: bool,
    relative_paths: bool,
    untracked_mode: Option<u8>,
    no_ab_state: Option<UpstreamNoAb>,
) -> Result<(), CliError> {
    let advice_hints = config_bool(repo.config(), "advice.statushints", true);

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
        match no_ab_state {
            Some(UpstreamNoAb::Gone) => writeln!(
                out,
                "Your branch is based on '{}', but the upstream is gone.\n  (use \"git branch --unset-upstream\" to fixup)",
                up
            )?,
            Some(UpstreamNoAb::UpToDate) => {
                writeln!(out, "Your branch is up to date with '{}'.", up)?;
            }
            Some(UpstreamNoAb::Different) => {
                writeln!(out, "Your branch and '{}' refer to different commits.", up)?;
                if advice_hints {
                    writeln!(
                        out,
                        "  (use \"git status --ahead-behind\" to see the exact counts)"
                    )?;
                }
            }
            None => match report.ahead_behind {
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
            },
        }
    }

    if report.head.is_none() {
        writeln!(out, "\nNo commits yet")?;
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

    // In-progress repository states.
    let gd = repo.paths().git_dir();
    if gd.join("MERGE_HEAD").exists() {
        if !unmerged.is_empty() {
            writeln!(out, "You have unmerged paths.")?;
            if advice_hints {
                writeln!(out, "  (fix conflicts and run \"git commit\")")?;
                writeln!(out, "  (use \"git merge --abort\" to abort the merge)")?;
            }
        } else {
            writeln!(out, "All conflicts fixed but you are still merging.")?;
            if advice_hints {
                writeln!(out, "  (use \"git commit\" to conclude merge)")?;
            }
        }
    } else if gd.join("CHERRY_PICK_HEAD").exists() {
        writeln!(out, "You are currently cherry-picking.")?;
    } else if gd.join("REVERT_HEAD").exists() {
        writeln!(out, "You are currently reverting.")?;
    } else if gd.join("rebase-merge").is_dir() || gd.join("rebase-apply").is_dir() {
        writeln!(out, "You are currently rebasing.")?;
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
        if advice_hints {
            let has_both_deleted = unmerged.iter().any(|e| {
                e.index_state == StatusState::Deleted && e.worktree_state == StatusState::Deleted
            });
            let has_deleted_by_one = unmerged.iter().any(|e| {
                matches!(
                    (e.index_state, e.worktree_state),
                    (StatusState::Deleted, StatusState::Unmerged)
                        | (StatusState::Unmerged, StatusState::Deleted)
                )
            });
            let has_non_dd = unmerged.iter().any(|e| {
                !(e.index_state == StatusState::Deleted && e.worktree_state == StatusState::Deleted)
            });
            if has_deleted_by_one || (has_both_deleted && has_non_dd) {
                writeln!(
                    out,
                    "  (use \"git add/rm <file>...\" as appropriate to mark resolution)"
                )?;
            } else if has_both_deleted {
                writeln!(out, "  (use \"git rm <file>...\" to mark resolution)")?;
            } else {
                writeln!(out, "  (use \"git add <file>...\" to mark resolution)")?;
            }
        }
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
                StatusState::Renamed => "renamed:",
                _ => "modified:",
            };
            if e.worktree_state == StatusState::Renamed {
                if let Some(ref orig) = e.orig_path {
                    writeln!(
                        out,
                        "\t{:<12}{} -> {}",
                        label,
                        format_display_path(repo, orig, relative_paths, true),
                        format_display_path(repo, &e.path, relative_paths, true)
                    )?;
                    continue;
                }
            }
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

    if staged.is_empty() {
        if !unstaged.is_empty() || !unmerged.is_empty() {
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
        } else if untracked_mode.is_none() {
            if advice_hints {
                writeln!(
                    trailer,
                    "nothing to commit (use -u to show untracked files)"
                )?;
            } else {
                writeln!(trailer, "nothing to commit")?;
            }
        } else {
            writeln!(trailer, "nothing to commit, working tree clean")?;
        }
    } else if untracked_mode.is_none() {
        if advice_hints {
            writeln!(
                trailer,
                "\nUntracked files not listed (use -u option to show untracked files)"
            )?;
        } else {
            writeln!(trailer, "\nUntracked files not listed")?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::worktree::run as run_worktree;
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn make_test_repo(tag: &str) -> PathBuf {
        let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rgit-cli-status-test-{}-{}-{}",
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
    fn status_no_optional_locks_and_rename_copy_detection() {
        let root = make_test_repo("renames_locks");
        let opts = opts_for(&root);

        fs::write(root.join("original.txt"), "line1\nline2\nline3\n").unwrap();
        assert_eq!(run_worktree(&opts, "add", &v(&["original.txt"])).unwrap(), 0);
        assert_eq!(run_worktree(&opts, "commit", &v(&["-m", "init"])).unwrap(), 0);

        // Verify `--no-optional-locks status --porcelain` never modifies `.git/index`.
        let idx_path = root.join(".git/index");
        let before_bytes = fs::read(&idx_path).unwrap();
        let before_mtime = fs::metadata(&idx_path).unwrap().modified().unwrap();
        let mut nolock_opts = opts_for(&root);
        nolock_opts.no_optional_locks = true;
        assert_eq!(
            run_worktree(&nolock_opts, "status", &v(&["--porcelain"])).unwrap(),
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
        assert_eq!(run_worktree(&opts, "add", &v(&["-A"])).unwrap(), 0);

        // Threshold parsing handles optional leading '='.
        assert_eq!(parse_rename_threshold("=100%").unwrap(), 100);
        assert_eq!(parse_rename_threshold("=01%").unwrap(), 1);
        assert_eq!(parse_rename_threshold("50").unwrap(), 50);

        // Run CLI flags including `-M=100%`, `-M=01%`, `--porcelain=v2`, `-s -b`, `-z`, `-suno`.
        assert_eq!(run_worktree(&opts, "status", &v(&["-M=100%"])).unwrap(), 0);
        assert_eq!(run_worktree(&opts, "status", &v(&["-M=01%"])).unwrap(), 0);
        assert_eq!(run_worktree(&opts, "status", &v(&["--no-renames"])).unwrap(), 0);
        assert_eq!(run_worktree(&opts, "status", &v(&["--porcelain=v2", "-b"])).unwrap(), 0);
        assert_eq!(run_worktree(&opts, "status", &v(&["-s", "-b", "-z"])).unwrap(), 0);
        assert_eq!(run_worktree(&opts, "status", &v(&["-suno"])).unwrap(), 0);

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

        assert_eq!(run_worktree(&copy_opts, "status", &v(&["-M=01%"])).unwrap(), 0);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn status_double_rename_and_ita_porcelain_v2() {
        let root = make_test_repo("double_rename_ita");
        let opts = opts_for(&root);

        fs::write(root.join("first"), "contents\n").unwrap();
        assert_eq!(run_worktree(&opts, "add", &v(&["first"])).unwrap(), 0);
        assert_eq!(run_worktree(&opts, "commit", &v(&["-m", "first"])).unwrap(), 0);
        assert_eq!(run_worktree(&opts, "mv", &v(&["first", "second"])).unwrap(), 0);
        fs::rename(root.join("second"), root.join("third")).unwrap();
        assert_eq!(run_worktree(&opts, "add", &v(&["-N", "third"])).unwrap(), 0);

        let repo = Repo::open(&opts).unwrap();
        let mut index = read_or_empty_index(&repo).unwrap();
        let ignore = load_repo_ignore_defaults(&repo).unwrap();
        let st_opts = StatusOptions {
            untracked: Some(0),
            detect_renames: true,
            rename_threshold: 50,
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
        let scores = apply_worktree_renames(&repo, &index, &mut report, 50).unwrap();

        let p1 = String::from_utf8(report.format_porcelain(false, false)).unwrap();
        assert_eq!(p1, "R  first -> second\n R second -> third\n");

        let hash = hash_object(ObjectKind::Blob, b"contents\n").to_hex();
        let mut p2_buf = Vec::new();
        write_status_porcelain_v2(
            &mut p2_buf,
            &repo,
            &index,
            &report,
            &scores,
            false,
            false,
            false,
            false,
        )
        .unwrap();
        let p2 = String::from_utf8(p2_buf).unwrap();
        let expected_p2 = format!(
            "2 R. N... 100644 100644 100644 {0} {0} R100 second\tfirst\n\
             2 .R N... 100644 100644 100644 {0} {0} R100 third\tsecond\n",
            hash
        );
        assert_eq!(p2, expected_p2);

        let mut long_buf = Vec::new();
        write_status_long(&mut long_buf, &repo, &report, false, true, Some(0)).unwrap();
        let long_text = String::from_utf8(long_buf).unwrap();
        assert!(long_text.contains("renamed:    first -> second"));
        assert!(long_text.contains("renamed:    second -> third"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn status_symlink_replacing_tracked_dir() {
        let root = make_test_repo("symlink_replace_dir");
        let opts = opts_for(&root);

        fs::create_dir_all(root.join("dir")).unwrap();
        fs::write(root.join("dir/file1"), "x\n").unwrap();
        fs::write(root.join("dir/file2"), "y\n").unwrap();
        fs::create_dir_all(root.join("copy")).unwrap();
        fs::write(root.join("copy/file1"), "x\n").unwrap();
        fs::write(root.join("copy/file2"), "changed\n").unwrap();
        assert_eq!(run_worktree(&opts, "add", &v(&["dir", "copy"])).unwrap(), 0);
        assert_eq!(run_worktree(&opts, "commit", &v(&["-m", "init"])).unwrap(), 0);

        fs::remove_dir_all(root.join("copy")).unwrap();
        symlink("dir", root.join("copy")).unwrap();

        let repo = Repo::open(&opts).unwrap();
        let mut index = read_or_empty_index(&repo).unwrap();
        let ignore = load_repo_ignore_defaults(&repo).unwrap();
        let st_opts = StatusOptions {
            untracked: Some(0),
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
        fixup_symlink_replaced_tracked_dirs(&repo, &index, &None, &mut report).unwrap();
        let p1 = String::from_utf8(report.format_porcelain(false, false)).unwrap();
        assert_eq!(p1, " D copy/file1\n D copy/file2\n?? copy\n");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn status_ignored_matching_mode_collapses_ignored_dirs_and_expands_non_ignored() {
        let root = make_test_repo("ignored_matching");
        let opts = opts_for(&root);

        fs::write(root.join(".gitignore"), "*.ign\nignored_dir/\n").unwrap();
        assert_eq!(run_worktree(&opts, "add", &v(&[".gitignore"])).unwrap(), 0);
        assert_eq!(run_worktree(&opts, "commit", &v(&["-m", "init"])).unwrap(), 0);

        fs::create_dir_all(root.join("ignored_dir")).unwrap();
        fs::write(root.join("ignored_dir/a"), "").unwrap();
        fs::create_dir_all(root.join("ignored_files")).unwrap();
        fs::write(root.join("ignored_files/one.ign"), "").unwrap();
        fs::create_dir_all(root.join("untracked_dir")).unwrap();
        fs::write(root.join("untracked_dir/u"), "").unwrap();

        let repo = Repo::open(&opts).unwrap();
        let mut index = read_or_empty_index(&repo).unwrap();
        let ignore = load_repo_ignore_defaults(&repo).unwrap();
        let st_opts = StatusOptions {
            untracked: Some(0),
            show_ignored: false,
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
        collect_matching_ignored(&repo, &index, &ignore, &None, &mut report).unwrap();
        let p1 = String::from_utf8(report.format_porcelain(false, false)).unwrap();
        assert_eq!(
            p1,
            "?? untracked_dir/\n!! ignored_dir/\n!! ignored_files/one.ign\n"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
