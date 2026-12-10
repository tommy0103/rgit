//! `git add` subcommand implementation (extracted from `cmd/worktree.rs`) and shared
//! tracked-entry updater (`update_tracked_entries`, reused by `git commit -a`).

use crate::cli_util::{
    adjust_shared_perm_repo, apply_clean_filter_repo, canonicalize_dir_case_for_index,
    clean_crlf_for_checkin_with_cr_check, config_has_clean_filter, core_ignorecase,
    emit_odb_permission_denied, freshen_object, has_symlink_leading_path,
    is_foreign_nested_git_repo, is_odb_permission_denied_odb, load_repo_ignore_defaults,
    unquote_c_style, write_object_and_freshen, CliError,
};
use crate::cmd::diff_opts::load_worktree_attrs;
use crate::cmd::index::{
    check_worktree_entry, clear_df_conflicts_for_file, core_filemode, core_symlinks,
    core_trustctime, read_submodule_head, record_reuc_before_resolve, WorktreeCheck,
};
use crate::cmd::pathspec::{AllNegativeScope, CliPathspec, CliPathspecFlags};
use crate::cmd::worktree::{
    config_bool, format_display_path, has_pathspec_magic_or_glob, is_missing_err,
    is_strict_descendant, join_wt, normalize_pathspecs_for_repo, parse_pathspec_flag,
    read_or_empty_index, write_index,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::entry::canonical_mode_from_metadata;
use rgit_index_worktree::{EntryFlags, Index, IndexEntry, StatData};
use rgit_object::{hash_object, ObjectId, ObjectKind};
use rgit_refs_config::{AttributeStack, AttributeValue, IgnoreStack, MatchResult, Pathspec};
use rgit_revwalk_diff::{diff_blobs, is_binary_blob, DiffOptions, Hunk, LineKind};
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

/// Result of updating already-tracked index entries against the worktree (`git add -u` and
/// `git commit -a`).
pub(crate) struct UpdateTrackedResult {
    /// Sorted list of repo-relative paths whose staged content, mode, conflict state, or
    /// presence changed.
    pub affected: Vec<Vec<u8>>,
    /// Whether any index entry was modified (including stat-only refreshes).
    pub index_dirty: bool,
    /// Whether any non-fatal worktree/ODB error occurred while `ignore_errors` was enabled.
    pub had_errors: bool,
}

enum StageError {
    WorktreeRead(io::Error),
    OdbWrite(rgit_odb_pack::Error),
    Other(CliError),
}

struct StageCtx<'a> {
    repo: &'a Repo,
    work_tree: &'a Path,
    dry_run: bool,
    intent_to_add: bool,
    ignore_errors: bool,
    filemode: bool,
    symlinks: bool,
    attrs: OnceCell<Option<AttributeStack>>,
}

/// Entry point for `git add`.
pub(crate) fn cmd_add(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut all = false;
    let mut no_all = false;
    let mut update = false;
    let mut force = false;
    let mut dry_run = false;
    let mut verbose = false;
    let mut intent_to_add = false;
    let mut refresh = false;
    let mut ignore_errors_cli: Option<bool> = None;
    let mut ignore_missing = false;
    let mut renormalize = false;
    let mut interactive = false;
    let mut patch = false;
    let mut edit = false;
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
            "--ignore-errors" => ignore_errors_cli = Some(true),
            "--no-ignore-errors" => ignore_errors_cli = Some(false),
            "--ignore-missing" => ignore_missing = true,
            "--renormalize" => renormalize = true,
            "-i" | "--interactive" => interactive = true,
            "-p" | "--patch" => patch = true,
            "-e" | "--edit" => edit = true,
            "--sparse" | "--no-sparse" | "--no-warn-embedded-repo" => {}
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
                        'i' => interactive = true,
                        'p' => patch = true,
                        'e' => edit = true,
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

    // Validate option combinations (matching Git 2.39.5 messages in t3704.11 & t3700.42).
    if pathspec_file_nul && pathspec_from_file.is_none() {
        return Err(CliError::usage(
            "the option '--pathspec-file-nul' requires '--pathspec-from-file'",
        ));
    }
    if pathspec_from_file.is_some() {
        if interactive || patch {
            return Err(CliError::fatal(
                "options '--pathspec-from-file' and '--interactive/--patch' cannot be used together",
            ));
        }
        if edit {
            return Err(CliError::fatal(
                "options '--pathspec-from-file' and '--edit' cannot be used together",
            ));
        }
        if !positionals.is_empty() {
            return Err(CliError::fatal(
                "'--pathspec-from-file' and pathspec arguments cannot be used together",
            ));
        }
        if all || update {
            return Err(CliError::fatal(
                "options '--all' and '--update' cannot be used with '--pathspec-from-file'",
            ));
        }
    }
    if (interactive || patch) && dry_run {
        return Err(CliError::fatal(
            "options '--interactive/--patch' and '--dry-run' cannot be used together",
        ));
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
    if interactive || edit {
        return Err(CliError::fatal(
            "interactive/edit add is not supported in non-interactive mode",
        ));
    }

    let repo = Repo::open(opts)?;
    let work_tree = repo.work_tree()?.to_path_buf();

    // Resolve `--ignore-errors` / `--no-ignore-errors` / `add.ignore-errors` / `add.ignoreerrors`.
    let ignore_errors = match ignore_errors_cli {
        Some(v) => v,
        None => {
            if let Some(Ok(v)) = repo.config().get_bool("add.ignore-errors") {
                v
            } else if let Some(Ok(v)) = repo.config().get_bool("add.ignoreerrors") {
                v
            } else {
                false
            }
        }
    };

    // Load raw pathspecs either from `--pathspec-from-file` or positional arguments.
    let raw_specs: Vec<String> = if let Some(ref pf) = pathspec_from_file {
        let specs = read_pathspecs_from_file(&repo, pf, pathspec_file_nul)?;
        if specs.is_empty() && !all && !update && !refresh && !renormalize {
            emit_nothing_specified(&repo);
            return Ok(0);
        }
        specs
    } else {
        for p in &positionals {
            if p.is_empty() {
                return Err(CliError::fatal(
                    "empty string is not a valid pathspec. please use . instead if you meant to match all paths",
                ));
            }
        }
        positionals
    };

    if !all && !update && !refresh && !renormalize && !patch && raw_specs.is_empty() {
        emit_nothing_specified(&repo);
        return Ok(0);
    }

    let mut index = read_or_empty_index(&repo)?;
    let ignore = load_repo_ignore_defaults(&repo)?;
    let filemode = core_filemode(repo.config());
    let symlinks = core_symlinks(repo.config());
    let trustctime = core_trustctime(repo.config());

    // -----------------------------------------------------------------------
    // 0. `-p` / `--patch` (pure-Rust interactive hunk staging)
    // -----------------------------------------------------------------------
    if patch {
        let stdin = io::stdin();
        let mut reader = stdin.lock();
        let stdout = io::stdout();
        let mut writer = stdout.lock();
        return run_add_patch(
            opts,
            &repo,
            &work_tree,
            &mut index,
            &raw_specs,
            filemode,
            symlinks,
            &mut reader,
            &mut writer,
        );
    }

    // -----------------------------------------------------------------------
    // 1. `--refresh`
    // -----------------------------------------------------------------------
    if refresh {
        return run_add_refresh(
            opts,
            &repo,
            &work_tree,
            &mut index,
            &raw_specs,
            dry_run,
            ignore_errors,
            filemode,
            trustctime,
            symlinks,
        );
    }

    // -----------------------------------------------------------------------
    // 2. `--renormalize`
    // -----------------------------------------------------------------------
    if renormalize {
        return run_add_renormalize(
            opts,
            &repo,
            &work_tree,
            &mut index,
            &raw_specs,
            dry_run,
            verbose,
        );
    }

    // Snapshot pre-add tracked paths (stage 0) to distinguish add vs remove for verbose/dry-run.
    let before_entries: BTreeMap<Vec<u8>, (u32, ObjectId)> = index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| (e.path().to_vec(), (e.mode(), *e.id())))
        .collect();

    // Work on a cloned index for `--dry-run` so disk index is never touched.
    let mut work_index = if dry_run { index.clone() } else { index };
    let mut affected: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut index_dirty = false;
    let mut had_errors = false;
    let mut ignored_explicit: Vec<Vec<u8>> = Vec::new();

    // Track targeting metadata for post-staging `--chmod=(+|-)x`.
    let mut chmod_ps: Option<Pathspec> = None;
    let mut chmod_explicit_rels: Vec<Vec<u8>> = Vec::new();

    // -----------------------------------------------------------------------
    // 3. `-u` / `--update`
    // -----------------------------------------------------------------------
    if update {
        let filter_ps = if raw_specs.is_empty() {
            // Non-qualified `git add -u` updates the whole repository from root (`t2200.9`).
            None
        } else {
            let (combined, per_arg) =
                compile_pathspecs_for_add(opts, &repo, &work_tree, &work_index, &raw_specs)?;
            // Validate every explicit pathspec matches at least one tracked entry (`t2200.17`).
            for (raw, sp) in &per_arg {
                let matched_any = work_index
                    .entries()
                    .iter()
                    .any(|e| sp.matches(e.path(), false));
                if !matched_any {
                    return Err(CliError::fatal(format!(
                        "pathspec '{}' did not match any files",
                        raw
                    )));
                }
            }
            chmod_ps = Some(combined.clone());
            Some(combined)
        };

        let res = update_tracked_entries(
            &repo,
            &mut work_index,
            filter_ps.as_ref(),
            dry_run,
            no_all,
            ignore_errors,
        )?;
        for p in res.affected {
            affected.insert(p);
        }
        index_dirty |= res.index_dirty;
        had_errors |= res.had_errors;
    } else if raw_specs.is_empty() {
        // -------------------------------------------------------------------
        // 4. Repo-wide `-A` / `--all` (no pathspecs)
        // -------------------------------------------------------------------
        let existing_tracked: HashSet<Vec<u8>> = work_index
            .entries()
            .iter()
            .map(|e| e.path().to_vec())
            .collect();
        let ctx = StageCtx {
            repo: &repo,
            work_tree: &work_tree,
            dry_run,
            intent_to_add,
            ignore_errors,
            filemode,
            symlinks,
            attrs: OnceCell::new(),
        };
        let mut stack = ignore.clone();
        stage_directory_recursive(
            &ctx,
            &work_tree,
            b"",
            &mut work_index,
            &mut stack,
            None,
            force,
            &existing_tracked,
            &mut affected,
            &mut index_dirty,
            &mut had_errors,
            None,
        )?;
        if !no_all {
            stage_missing_tracked_under(
                &work_tree,
                &mut work_index,
                b"",
                None,
                &mut affected,
                &mut index_dirty,
            )?;
        }
    } else {
        // -------------------------------------------------------------------
        // 5. Explicit path arguments or magic/glob pathspecs
        // -------------------------------------------------------------------
        let ps_opts_eff = opts.effective_pathspec_options(None);
        let has_magic = |p: &str| {
            p.starts_with(":(")
                || p.starts_with(":/")
                || p.starts_with(":!")
                || p.starts_with(":^")
        };
        let exists_literally = |p: &str| -> bool {
            if has_magic(p) || ps_opts_eff.glob {
                return false;
            }
            if let Ok(rel) = repo.rel_path(p) {
                let rel_b = rel.as_bytes();
                return work_index.entries().iter().any(|e| e.path() == rel_b)
                    || fs::symlink_metadata(join_wt(&work_tree, rel_b)).is_ok();
            }
            false
        };
        let needs_pathspec = raw_specs.iter().any(|p| {
            has_magic(p)
                || ((has_pathspec_magic_or_glob(p) || p.contains('\\')) && !exists_literally(p))
                || ps_opts_eff.glob
                || ps_opts_eff.icase
        });

        let existing_tracked: HashSet<Vec<u8>> = work_index
            .entries()
            .iter()
            .map(|e| e.path().to_vec())
            .collect();
        let ctx = StageCtx {
            repo: &repo,
            work_tree: &work_tree,
            dry_run,
            intent_to_add,
            ignore_errors,
            filemode,
            symlinks,
            attrs: OnceCell::new(),
        };

        if needs_pathspec {
            // Check symlink leading paths on non-magic raw specs.
            for p in &raw_specs {
                if !has_magic(p) {
                    if let Ok(rel) = repo.rel_path(p) {
                        let check_rel = with_trailing_slash_if(p, rel.as_bytes());
                        if has_symlink_leading_path(&work_tree, &check_rel) {
                            return Err(CliError::fatal(format!(
                                "pathspec '{}' is beyond a symbolic link",
                                p
                            )));
                        }
                    }
                }
            }

            let (combined_ps, per_arg) =
                compile_pathspecs_for_add(opts, &repo, &work_tree, &work_index, &raw_specs)?;
            chmod_ps = Some(combined_ps.clone());

            let mut matched_paths: Vec<Vec<u8>> = Vec::new();
            let mut stack = ignore.clone();
            stage_directory_recursive(
                &ctx,
                &work_tree,
                b"",
                &mut work_index,
                &mut stack,
                Some(&combined_ps),
                force,
                &existing_tracked,
                &mut affected,
                &mut index_dirty,
                &mut had_errors,
                Some(&mut matched_paths),
            )?;

            if !no_all {
                stage_missing_tracked_under(
                    &work_tree,
                    &mut work_index,
                    b"",
                    Some(&combined_ps),
                    &mut affected,
                    &mut index_dirty,
                )?;
            }

            // Validate every positive pathspec matched at least one worktree or tracked path.
            if !all && !(dry_run && ignore_missing) {
                for (raw, sp) in &per_arg {
                    if is_exclude_spec(raw) {
                        continue;
                    }
                    let matched_wt = matched_paths.iter().any(|p| sp.matches(p, false));
                    let matched_idx = work_index
                        .entries()
                        .iter()
                        .any(|e| sp.matches(e.path(), false));
                    let matched_aff = affected.iter().any(|p| sp.matches(p, false));
                    if !matched_wt && !matched_idx && !matched_aff {
                        return Err(CliError::fatal(format!(
                            "pathspec '{}' did not match any files",
                            raw
                        )));
                    }
                }
            }
        } else {
            // Plain explicit paths.
            let ignorecase = core_ignorecase(repo.config());
            let mut resolved_args: Vec<(String, Vec<u8>)> = Vec::with_capacity(raw_specs.len());
            for raw in &raw_specs {
                let rel = repo.rel_path(raw)?;
                let check_rel = with_trailing_slash_if(raw, rel.as_bytes());
                if has_symlink_leading_path(&work_tree, &check_rel) {
                    return Err(CliError::fatal(format!(
                        "pathspec '{}' is beyond a symbolic link",
                        raw
                    )));
                }
                let pb = PathBuf::from(&rel);
                let pb = if ignorecase {
                    canonicalize_dir_case_for_index(&work_tree, &work_index, &pb)
                } else {
                    pb
                };
                let rel_bytes = pb.as_os_str().as_bytes().to_vec();
                if !rel_bytes.is_empty() && is_dot_git_path(&rel_bytes) {
                    return Err(CliError::fatal(format!(
                        "Invalid path '{}'",
                        String::from_utf8_lossy(&rel_bytes)
                    )));
                }
                chmod_explicit_rels.push(rel_bytes.clone());
                resolved_args.push((raw.clone(), rel_bytes));
            }

            // First validate missing non-tracked paths (or `--no-all` missing paths) before
            // mutating/emitting anything, unless `dry_run && ignore_missing`.
            for (raw, rel) in &resolved_args {
                if rel.is_empty() {
                    continue;
                }
                let fs_path = join_wt(&work_tree, rel);
                match fs::symlink_metadata(&fs_path) {
                    Ok(_) => {}
                    Err(e) if is_missing_err(&e) => {
                        if dry_run && ignore_missing {
                            continue;
                        }
                        let tracked_exact = existing_tracked.contains(rel);
                        let tracked_under = has_tracked_under_prefix(&existing_tracked, rel);
                        if no_all || (!tracked_exact && !tracked_under) {
                            if ignore_errors {
                                eprintln!("fatal: pathspec '{}' did not match any files", raw);
                                had_errors = true;
                            } else {
                                return Err(CliError::fatal(format!(
                                    "pathspec '{}' did not match any files",
                                    raw
                                )));
                            }
                        }
                    }
                    Err(e) => return Err(CliError::from(e)),
                }
            }

            for (_raw, rel) in &resolved_args {
                if rel.is_empty() {
                    // Repo root (`.` from top-level).
                    let mut stack = ignore.clone();
                    stage_directory_recursive(
                        &ctx,
                        &work_tree,
                        b"",
                        &mut work_index,
                        &mut stack,
                        None,
                        force,
                        &existing_tracked,
                        &mut affected,
                        &mut index_dirty,
                        &mut had_errors,
                        None,
                    )?;
                    if !no_all {
                        stage_missing_tracked_under(
                            &work_tree,
                            &mut work_index,
                            b"",
                            None,
                            &mut affected,
                            &mut index_dirty,
                        )?;
                    }
                    continue;
                }

                let fs_path = join_wt(&work_tree, rel);
                match fs::symlink_metadata(&fs_path) {
                    Ok(meta) if meta.is_dir() => {
                        if is_foreign_nested_git_repo(&fs_path, repo.paths().git_dir()) {
                            // Check if ignored when untracked and `!force`.
                            if !force && !existing_tracked.contains(rel) {
                                let stack =
                                    build_ignore_stack_for_ancestors(&work_tree, rel, &ignore);
                                if stack.check_with_parents(rel, true) == MatchResult::Ignored {
                                    ignored_explicit.push(rel.clone());
                                    continue;
                                }
                            }
                            if let Some(sub_head) = read_submodule_head(&fs_path) {
                                stage_gitlink_entry(
                                    &mut work_index,
                                    rel,
                                    &meta,
                                    sub_head,
                                    &mut affected,
                                    &mut index_dirty,
                                );
                            } else {
                                let disp = format_display_path(&repo, rel, true, false);
                                eprintln!(
                                    "error: '{}/' does not have a commit checked out",
                                    disp
                                );
                                return Err(CliError::fatal("adding files failed"));
                            }
                            continue;
                        }

                        let mut stack = build_ignore_stack_for_ancestors(&work_tree, rel, &ignore);
                        let dir_ignored = !force
                            && stack.check_with_parents(rel, true) == MatchResult::Ignored;

                        if dir_ignored {
                            if !has_tracked_under_prefix(&existing_tracked, rel) {
                                ignored_explicit.push(rel.clone());
                            } else {
                                update_tracked_under_prefix(
                                    &ctx,
                                    &mut work_index,
                                    rel,
                                    None,
                                    &mut affected,
                                    &mut index_dirty,
                                    &mut had_errors,
                                )?;
                                if !no_all {
                                    stage_missing_tracked_under(
                                        &work_tree,
                                        &mut work_index,
                                        rel,
                                        None,
                                        &mut affected,
                                        &mut index_dirty,
                                    )?;
                                }
                            }
                            continue;
                        }

                        stage_directory_recursive(
                            &ctx,
                            &fs_path,
                            rel,
                            &mut work_index,
                            &mut stack,
                            None,
                            force,
                            &existing_tracked,
                            &mut affected,
                            &mut index_dirty,
                            &mut had_errors,
                            None,
                        )?;
                        if !no_all {
                            stage_missing_tracked_under(
                                &work_tree,
                                &mut work_index,
                                rel,
                                None,
                                &mut affected,
                                &mut index_dirty,
                            )?;
                        }
                    }
                    Ok(meta) => {
                        if !force && !existing_tracked.contains(rel) {
                            let stack = build_ignore_stack_for_ancestors(&work_tree, rel, &ignore);
                            if stack.check_with_parents(rel, false) == MatchResult::Ignored {
                                ignored_explicit.push(rel.clone());
                                continue;
                            }
                        }
                        stage_file_with_error_handling(
                            &ctx,
                            &mut work_index,
                            rel,
                            &fs_path,
                            &meta,
                            &mut affected,
                            &mut index_dirty,
                            &mut had_errors,
                        )?;
                    }
                    Err(e) if is_missing_err(&e) => {
                        if dry_run && ignore_missing {
                            if !force && !existing_tracked.contains(rel) {
                                let stack =
                                    build_ignore_stack_for_ancestors(&work_tree, rel, &ignore);
                                if stack.check_with_parents(rel, false) == MatchResult::Ignored {
                                    ignored_explicit.push(rel.clone());
                                    continue;
                                }
                            }
                            if !no_all {
                                if existing_tracked.contains(rel) && work_index.remove(rel, None) > 0
                                {
                                    affected.insert(rel.clone());
                                    index_dirty = true;
                                }
                                if has_tracked_under_prefix(&existing_tracked, rel) {
                                    stage_missing_tracked_under(
                                        &work_tree,
                                        &mut work_index,
                                        rel,
                                        None,
                                        &mut affected,
                                        &mut index_dirty,
                                    )?;
                                }
                            }
                            continue;
                        }
                        if !no_all {
                            if existing_tracked.contains(rel) && work_index.remove(rel, None) > 0 {
                                affected.insert(rel.clone());
                                index_dirty = true;
                            }
                            if has_tracked_under_prefix(&existing_tracked, rel) {
                                stage_missing_tracked_under(
                                    &work_tree,
                                    &mut work_index,
                                    rel,
                                    None,
                                    &mut affected,
                                    &mut index_dirty,
                                )?;
                            }
                        }
                    }
                    Err(e) => return Err(CliError::from(e)),
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 6. `--chmod=(+|-)x` pass across all matched stage-0 entries
    // -----------------------------------------------------------------------
    if let Some(make_exec) = chmod_exec {
        let target_mode = if make_exec { 0o100755 } else { 0o100644 };
        let flag = if make_exec { "+x" } else { "-x" };
        let chmod_targets: Vec<Vec<u8>> = if let Some(ref ps) = chmod_ps {
            work_index
                .entries()
                .iter()
                .filter(|e| e.stage() == 0 && ps.matches(e.path(), false))
                .map(|e| e.path().to_vec())
                .collect()
        } else if !chmod_explicit_rels.is_empty() {
            work_index
                .entries()
                .iter()
                .filter(|e| {
                    e.stage() == 0
                        && chmod_explicit_rels.iter().any(|ep| {
                            ep.is_empty()
                                || e.path() == ep.as_slice()
                                || is_strict_descendant(e.path(), ep)
                        })
                })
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

        for rel in chmod_targets {
            if let Some(entry) = work_index.get_mut(&rel, 0) {
                if entry.mode() == 0o100644 || entry.mode() == 0o100755 {
                    if entry.mode() != target_mode {
                        entry.set_mode(target_mode);
                        affected.insert(rel);
                        index_dirty = true;
                    }
                } else {
                    eprintln!(
                        "cannot chmod {} '{}'",
                        flag,
                        format_display_path(&repo, &rel, false, false)
                    );
                    had_errors = true;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 7. Output, index write, and exit status
    // -----------------------------------------------------------------------
    if verbose || dry_run {
        for p in &affected {
            if work_index.get(p, 0).is_some() {
                println!("add '{}'", format_display_path(&repo, p, false, true));
            } else if before_entries.contains_key(p) {
                println!("remove '{}'", format_display_path(&repo, p, false, true));
            }
        }
    }

    if !dry_run && index_dirty {
        write_index(&repo, &mut work_index)?;
        adjust_shared_perm_repo(&repo)?;
    }

    if !ignored_explicit.is_empty() {
        emit_ignored_paths_advice(&repo, &ignored_explicit);
        had_errors = true;
    }

    Ok(if had_errors { 1 } else { 0 })
}

// ============================================================================
// Reusable tracked-entry updater (`git add -u` and `git commit -a`)
// ============================================================================

/// Updates or removes all already-tracked entries (across all stages `0..=3`) matching
/// `pathspec` against the working tree.
pub(crate) fn update_tracked_entries(
    repo: &Repo,
    index: &mut Index,
    pathspec: Option<&Pathspec>,
    dry_run: bool,
    ignore_removal: bool,
    ignore_errors: bool,
) -> Result<UpdateTrackedResult, CliError> {
    let work_tree = repo.work_tree()?.to_path_buf();
    let filemode = core_filemode(repo.config());
    let symlinks = core_symlinks(repo.config());
    let ctx = StageCtx {
        repo,
        work_tree: &work_tree,
        dry_run,
        intent_to_add: false,
        ignore_errors,
        filemode,
        symlinks,
        attrs: OnceCell::new(),
    };

    let tracked_paths = collect_unique_index_paths(index);
    let mut affected: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut index_dirty = false;
    let mut had_errors = false;

    for rel in tracked_paths {
        if let Some(ps) = pathspec {
            if !ps.matches(&rel, false) {
                continue;
            }
        }

        // If any leading component became a symlink, Git treats the tracked path beneath it
        // as deleted (`t2201` `rezrov/bozbar`).
        if has_symlink_leading_path(&work_tree, &rel) {
            if !ignore_removal && index.remove(&rel, None) > 0 {
                affected.insert(rel);
                index_dirty = true;
            }
            continue;
        }

        let fs_path = join_wt(&work_tree, &rel);
        match fs::symlink_metadata(&fs_path) {
            Ok(meta) if meta.is_dir() => {
                if is_foreign_nested_git_repo(&fs_path, repo.paths().git_dir()) {
                    if let Some(sub_head) = read_submodule_head(&fs_path) {
                        stage_gitlink_entry(
                            index,
                            &rel,
                            &meta,
                            sub_head,
                            &mut affected,
                            &mut index_dirty,
                        );
                    }
                    continue;
                }
                let is_gitlink = index.get(&rel, 0).map_or(false, |e| e.is_gitlink());
                if is_gitlink {
                    continue;
                }
                if !ignore_removal && index.remove(&rel, None) > 0 {
                    affected.insert(rel);
                    index_dirty = true;
                }
            }
            Ok(meta) => {
                stage_file_with_error_handling(
                    &ctx,
                    index,
                    &rel,
                    &fs_path,
                    &meta,
                    &mut affected,
                    &mut index_dirty,
                    &mut had_errors,
                )?;
            }
            Err(e) if is_missing_err(&e) => {
                if !ignore_removal && index.remove(&rel, None) > 0 {
                    affected.insert(rel);
                    index_dirty = true;
                }
            }
            Err(e) => {
                let disp = format_display_path(repo, &rel, true, false);
                eprintln!("error: open(\"{}\"): {}", disp, e);
                eprintln!("error: unable to index file '{}'", disp);
                if ignore_errors {
                    had_errors = true;
                } else {
                    return Err(CliError::fatal("adding files failed"));
                }
            }
        }
    }

    Ok(UpdateTrackedResult {
        affected: affected.into_iter().collect(),
        index_dirty,
        had_errors,
    })
}

// ============================================================================
// `--refresh` and `--renormalize` helpers
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn run_add_refresh(
    opts: &GlobalOpts,
    repo: &Repo,
    work_tree: &Path,
    index: &mut Index,
    raw_specs: &[String],
    dry_run: bool,
    ignore_errors: bool,
    filemode: bool,
    trustctime: bool,
    symlinks: bool,
) -> Result<i32, CliError> {
    let filter_ps = if raw_specs.is_empty() {
        None
    } else {
        let (combined, per_arg) =
            compile_pathspecs_for_add(opts, repo, work_tree, index, raw_specs)?;
        for (raw, sp) in &per_arg {
            if is_exclude_spec(raw) {
                continue;
            }
            let matched_any = index.entries().iter().any(|e| sp.matches(e.path(), false));
            if !matched_any {
                return Err(CliError::fatal(format!(
                    "pathspec '{}' did not match any files",
                    raw
                )));
            }
        }
        Some(combined)
    };

    let index_mtime = index
        .mtime_secs()
        .map(|s| (s, index.mtime_nsecs().unwrap_or(0)));

    let mut updated = false;
    let mut needs_update: Vec<Vec<u8>> = Vec::new();
    let mut needs_merge: BTreeSet<Vec<u8>> = BTreeSet::new();

    for entry in index.entries_mut() {
        if let Some(ref ps) = filter_ps {
            if !ps.matches(entry.path(), false) {
                continue;
            }
        }
        if entry.stage() != 0 {
            needs_merge.insert(entry.path().to_vec());
            continue;
        }
        if entry.flags().assume_unchanged() || entry.flags().skip_worktree() {
            continue;
        }
        match check_worktree_entry(
            entry,
            work_tree,
            index_mtime,
            filemode,
            trustctime,
            symlinks,
            false,
        )? {
            WorktreeCheck::UpToDate => {}
            WorktreeCheck::StatRefreshed(new_stat) => {
                entry.set_stat(new_stat);
                updated = true;
            }
            WorktreeCheck::Modified | WorktreeCheck::Missing => {
                needs_update.push(entry.path().to_vec());
            }
        }
    }

    if !dry_run && !repo.no_optional_locks() && updated {
        write_index(repo, index)?;
        adjust_shared_perm_repo(repo)?;
    }

    for p in &needs_merge {
        println!("{}: needs merge", format_display_path(repo, p, true, true));
    }
    for p in &needs_update {
        println!("{}: needs update", format_display_path(repo, p, true, true));
    }
    if (!needs_update.is_empty() || !needs_merge.is_empty()) && !ignore_errors {
        return Ok(1);
    }
    Ok(0)
}

fn run_add_renormalize(
    opts: &GlobalOpts,
    repo: &Repo,
    work_tree: &Path,
    index: &mut Index,
    raw_specs: &[String],
    dry_run: bool,
    verbose: bool,
) -> Result<i32, CliError> {
    let filter_ps = if !raw_specs.is_empty() {
        let norm = normalize_pathspecs_for_repo(repo, raw_specs)?;
        let cli_ps = CliPathspec::parse(opts, repo.prefix(), &norm, add_pathspec_flags())?;
        Some(cli_ps.to_lib_pathspec()?)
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
        let fs_path = join_wt(work_tree, &rel);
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
        write_index(repo, index)?;
        adjust_shared_perm_repo(repo)?;
    }
    if verbose || dry_run {
        for p in &changed_paths {
            println!("add '{}'", format_display_path(repo, p, false, true));
        }
    }
    Ok(0)
}

// ============================================================================
// Core staging helpers
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn stage_directory_recursive(
    ctx: &StageCtx<'_>,
    dir_fs: &Path,
    rel_dir: &[u8],
    index: &mut Index,
    ignore: &mut IgnoreStack,
    pathspec: Option<&Pathspec>,
    force: bool,
    existing_tracked: &HashSet<Vec<u8>>,
    affected: &mut BTreeSet<Vec<u8>>,
    index_dirty: &mut bool,
    had_errors: &mut bool,
    mut matched_paths: Option<&mut Vec<Vec<u8>>>,
) -> Result<(), CliError> {
    let rd = match fs::read_dir(dir_fs) {
        Ok(r) => r,
        Err(e) if is_missing_err(&e) => return Ok(()),
        Err(e) => {
            if ctx.ignore_errors {
                let disp = format_display_path(ctx.repo, rel_dir, true, false);
                eprintln!("error: open(\"{}\"): {}", disp, e);
                *had_errors = true;
                return Ok(());
            }
            return Err(CliError::from(e));
        }
    };

    let mut entries: Vec<(Vec<u8>, PathBuf, fs::FileType)> = Vec::new();
    let mut has_gitignore = false;
    for ent in rd {
        let ent = ent?;
        let name = ent.file_name().as_bytes().to_vec();
        if name == b".git" || name == b"." || name == b".." {
            continue;
        }
        let ft = ent.file_type()?;
        if name == b".gitignore" && (ft.is_file() || (ft.is_symlink() && ent.path().is_file())) {
            has_gitignore = true;
        }
        entries.push((name, ent.path(), ft));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let pushed_gi = if has_gitignore {
        let gi_path = dir_fs.join(".gitignore");
        let base_rel = Path::new(std::str::from_utf8(rel_dir).unwrap_or(""));
        ignore.add_file(base_rel, &gi_path).is_ok()
    } else {
        false
    };

    let walk_res = (|| -> Result<(), CliError> {
        for (name, child_fs, ft) in entries {
            let child_rel = join_rel(rel_dir, &name);

            if ft.is_dir() {
                if let Some(ps) = pathspec {
                    if !ps.matches(&child_rel, true) && !ps.matches_prefix(&child_rel) {
                        continue;
                    }
                }
                if is_foreign_nested_git_repo(&child_fs, ctx.repo.paths().git_dir()) {
                    // Never descend into foreign nested git repositories during recursive walk.
                    continue;
                }
                let dir_ignored = !force
                    && ignore.check_with_parents(&child_rel, true) == MatchResult::Ignored;
                if dir_ignored {
                    if has_tracked_under_prefix(existing_tracked, &child_rel) {
                        update_tracked_under_prefix(
                            ctx,
                            index,
                            &child_rel,
                            pathspec,
                            affected,
                            index_dirty,
                            had_errors,
                        )?;
                    }
                    continue;
                }
                stage_directory_recursive(
                    ctx,
                    &child_fs,
                    &child_rel,
                    index,
                    ignore,
                    pathspec,
                    force,
                    existing_tracked,
                    affected,
                    index_dirty,
                    had_errors,
                    matched_paths.as_deref_mut(),
                )?;
            } else {
                if let Some(ps) = pathspec {
                    if !ps.matches(&child_rel, false) {
                        continue;
                    }
                }
                if let Some(ref mut mp) = matched_paths {
                    mp.push(child_rel.clone());
                }
                let already_tracked = existing_tracked.contains(&child_rel);
                if !already_tracked && !force {
                    if ignore.check_with_parents(&child_rel, false) == MatchResult::Ignored {
                        continue;
                    }
                }
                let meta = match fs::symlink_metadata(&child_fs) {
                    Ok(m) => m,
                    Err(e) if is_missing_err(&e) => continue,
                    Err(e) => return Err(CliError::from(e)),
                };
                stage_file_with_error_handling(
                    ctx,
                    index,
                    &child_rel,
                    &child_fs,
                    &meta,
                    affected,
                    index_dirty,
                    had_errors,
                )?;
            }
        }
        Ok(())
    })();

    if pushed_gi {
        ignore.pop_layer();
    }
    walk_res
}

#[allow(clippy::too_many_arguments)]
fn update_tracked_under_prefix(
    ctx: &StageCtx<'_>,
    index: &mut Index,
    prefix: &[u8],
    pathspec: Option<&Pathspec>,
    affected: &mut BTreeSet<Vec<u8>>,
    index_dirty: &mut bool,
    had_errors: &mut bool,
) -> Result<(), CliError> {
    let tracked: Vec<Vec<u8>> = collect_unique_index_paths(index)
        .into_iter()
        .filter(|p| {
            is_strict_descendant(p, prefix)
                && pathspec.map_or(true, |ps| ps.matches(p, false))
        })
        .collect();
    for rel in tracked {
        let fs_path = join_wt(ctx.work_tree, &rel);
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if !meta.is_dir() {
                stage_file_with_error_handling(
                    ctx,
                    index,
                    &rel,
                    &fs_path,
                    &meta,
                    affected,
                    index_dirty,
                    had_errors,
                )?;
            }
        }
    }
    Ok(())
}

fn stage_missing_tracked_under(
    work_tree: &Path,
    index: &mut Index,
    prefix: &[u8],
    pathspec: Option<&Pathspec>,
    affected: &mut BTreeSet<Vec<u8>>,
    index_dirty: &mut bool,
) -> Result<(), CliError> {
    let tracked = collect_unique_index_paths(index);
    for rel in tracked {
        if !prefix.is_empty() && !is_strict_descendant(&rel, prefix) {
            continue;
        }
        if let Some(ps) = pathspec {
            if !ps.matches(&rel, false) {
                continue;
            }
        }
        if has_symlink_leading_path(work_tree, &rel) {
            if index.remove(&rel, None) > 0 {
                affected.insert(rel);
                *index_dirty = true;
            }
            continue;
        }
        let fs_path = join_wt(work_tree, &rel);
        let missing_or_replaced_by_dir = match fs::symlink_metadata(&fs_path) {
            Ok(meta) => {
                if meta.is_dir() {
                    !index.get(&rel, 0).map_or(false, |e| e.is_gitlink())
                } else {
                    false
                }
            }
            Err(e) if is_missing_err(&e) => true,
            Err(e) => return Err(CliError::from(e)),
        };
        if missing_or_replaced_by_dir && index.remove(&rel, None) > 0 {
            affected.insert(rel);
            *index_dirty = true;
        }
    }
    Ok(())
}

fn stage_gitlink_entry(
    index: &mut Index,
    rel: &[u8],
    meta: &fs::Metadata,
    sub_head: ObjectId,
    affected: &mut BTreeSet<Vec<u8>>,
    index_dirty: &mut bool,
) {
    let has_conflicts = index
        .entries()
        .iter()
        .any(|e| e.path() == rel && e.stage() != 0);
    if !has_conflicts {
        if let Some(ex) = index.get(rel, 0) {
            if ex.mode() == 0o160000 && ex.id() == &sub_head && !ex.flags().intent_to_add() {
                return;
            }
        }
    }
    if has_conflicts {
        record_reuc_before_resolve(index, rel);
    }
    clear_df_conflicts_for_file(index, rel);
    index.remove(rel, None);
    index.insert(IndexEntry::new(
        StatData::from_metadata(meta),
        0o160000,
        sub_head,
        0,
        rel.to_vec(),
        EntryFlags::new(),
    ));
    affected.insert(rel.to_vec());
    *index_dirty = true;
}

#[allow(clippy::too_many_arguments)]
fn stage_file_with_error_handling(
    ctx: &StageCtx<'_>,
    index: &mut Index,
    rel: &[u8],
    fs_path: &Path,
    meta: &fs::Metadata,
    affected: &mut BTreeSet<Vec<u8>>,
    index_dirty: &mut bool,
    had_errors: &mut bool,
) -> Result<(), CliError> {
    match stage_single_file(ctx, index, rel, fs_path, meta) {
        Ok((changed, dirty)) => {
            if changed {
                affected.insert(rel.to_vec());
            }
            if dirty {
                *index_dirty = true;
            }
            Ok(())
        }
        Err(StageError::WorktreeRead(io_err)) => {
            let disp = format_display_path(ctx.repo, rel, true, false);
            eprintln!("error: open(\"{}\"): {}", disp, io_err);
            eprintln!("error: unable to index file '{}'", disp);
            if ctx.ignore_errors {
                *had_errors = true;
                Ok(())
            } else {
                Err(CliError::fatal("adding files failed"))
            }
        }
        Err(StageError::OdbWrite(odb_err)) => {
            if is_odb_permission_denied_odb(&odb_err) {
                emit_odb_permission_denied(ctx.repo);
                let disp = format_display_path(ctx.repo, rel, true, false);
                eprintln!("error: {}: failed to insert into database", disp);
                eprintln!("error: unable to index file '{}'", disp);
                if ctx.ignore_errors {
                    *had_errors = true;
                    Ok(())
                } else {
                    Err(CliError::fatal("updating files failed"))
                }
            } else {
                Err(CliError::from(odb_err))
            }
        }
        Err(StageError::Other(e)) => Err(e),
    }
}

/// Stages a single non-directory worktree path into `index` (and ODB when `!ctx.dry_run`).
///
/// Returns `(content_or_stage_changed, index_mutated)`.
fn stage_single_file(
    ctx: &StageCtx<'_>,
    index: &mut Index,
    rel: &[u8],
    fs_path: &Path,
    meta: &fs::Metadata,
) -> Result<(bool, bool), StageError> {
    let existing = existing_entry_prefer_stage2(index, rel);
    let Some(mode) = compute_staged_mode(meta, existing, ctx.filemode, ctx.symlinks) else {
        return Err(StageError::Other(CliError::fatal(format!(
            "unsupported file type for '{}'",
            String::from_utf8_lossy(rel)
        ))));
    };
    if mode == 0o160000 {
        return Ok((false, false));
    }

    if ctx.intent_to_add {
        let already_present = index.entries().iter().any(|e| e.path() == rel);
        if already_present {
            return Ok((false, false));
        }
        let empty_id = hash_object(ObjectKind::Blob, b"");
        if !ctx.dry_run {
            let _ = ctx
                .repo
                .odb()
                .write(ObjectKind::Blob, b"")
                .map_err(StageError::OdbWrite)?;
        }
        clear_df_conflicts_for_file(index, rel);
        let mut flags = EntryFlags::new();
        flags.set_intent_to_add(true);
        let entry = IndexEntry::new(StatData::default(), mode, empty_id, 0, rel.to_vec(), flags);
        index.insert(entry);
        return Ok((true, true));
    }

    let content = if meta.file_type().is_symlink() {
        fs::read_link(fs_path)
            .map(|t| t.as_os_str().as_bytes().to_vec())
            .map_err(StageError::WorktreeRead)?
    } else {
        let mut raw = fs::read(fs_path).map_err(StageError::WorktreeRead)?;
        if config_has_clean_filter(ctx.repo.config()) {
            let attrs = ctx.attrs.get_or_init(|| load_worktree_attrs(ctx.repo));
            if let Some(cleaned) =
                apply_clean_filter_repo(ctx.repo, attrs.as_ref(), rel, &raw)
            {
                raw = cleaned;
            }
        }
        if raw.windows(2).any(|w| w == b"\r\n") {
            let attrs = ctx.attrs.get_or_init(|| load_worktree_attrs(ctx.repo));
            let existing_idx_oid = index
                .get(rel, 0)
                .filter(|e| !e.flags().intent_to_add())
                .map(|e| *e.id());
            clean_crlf_for_checkin_with_cr_check(
                ctx.repo.config(),
                attrs.as_ref(),
                rel,
                &raw,
                || {
                    existing_idx_oid.is_some_and(|oid| {
                        ctx.repo
                            .odb()
                            .read(&oid)
                            .ok()
                            .flatten()
                            .is_some_and(|obj| obj.data().contains(&b'\r'))
                    })
                },
            )
            .unwrap_or(raw)
        } else {
            raw
        }
    };

    let oid = if ctx.dry_run {
        hash_object(ObjectKind::Blob, &content)
    } else {
        let id = ctx
            .repo
            .odb()
            .write(ObjectKind::Blob, &content)
            .map_err(StageError::OdbWrite)?;
        freshen_object(ctx.repo.odb(), &id);
        id
    };

    let stat = StatData::from_metadata(meta);
    let has_conflicts = index
        .entries()
        .iter()
        .any(|e| e.path() == rel && e.stage() != 0);

    if !has_conflicts {
        if let Some(ex) = index.get_mut(rel, 0) {
            if ex.mode() == mode && ex.id() == &oid && !ex.flags().intent_to_add() {
                if !ctx.dry_run && ex.stat() != &stat {
                    ex.set_stat(stat);
                    return Ok((false, true));
                }
                return Ok((false, false));
            }
        }
    }

    let prev_flags = index
        .get(rel, 0)
        .map(|e| {
            let mut f = *e.flags();
            f.set_intent_to_add(false);
            f
        })
        .unwrap_or_default();

    if has_conflicts {
        record_reuc_before_resolve(index, rel);
    }
    clear_df_conflicts_for_file(index, rel);
    index.remove(rel, None);
    let entry = IndexEntry::new(stat, mode, oid, 0, rel.to_vec(), prev_flags);
    index.insert(entry);
    Ok((true, true))
}

/// Looks up an existing index entry for `rel`, preferring stage 0, then stage 2 (ours),
/// then stage 3 (theirs), then stage 1 (base) — matching Git's `add_to_index` (`t3700.21-22`).
fn existing_entry_prefer_stage2<'a>(index: &'a Index, rel: &[u8]) -> Option<&'a IndexEntry> {
    for stage in [0u8, 2, 3, 1] {
        if let Some(e) = index.get(rel, stage) {
            return Some(e);
        }
    }
    None
}

fn compute_staged_mode(
    meta: &fs::Metadata,
    existing: Option<&IndexEntry>,
    filemode: bool,
    symlinks: bool,
) -> Option<u32> {
    let mut mode = canonical_mode_from_metadata(meta)?;
    if mode == 0o160000 {
        return Some(mode);
    }
    if !symlinks && !meta.file_type().is_symlink() {
        if let Some(ex) = existing {
            if ex.mode() == 0o120000 {
                return Some(0o120000);
            }
        }
    }
    if !filemode && (mode == 0o100644 || mode == 0o100755) {
        mode = existing
            .filter(|ex| ex.mode() == 0o100644 || ex.mode() == 0o100755)
            .map(|ex| ex.mode())
            .unwrap_or(0o100644);
    }
    Some(mode)
}

// ============================================================================
// Small utilities
// ============================================================================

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

fn emit_nothing_specified(repo: &Repo) {
    eprintln!("Nothing specified, nothing added.");
    if config_bool(repo.config(), "advice.addEmptyPathspec", true) {
        eprintln!("hint: Maybe you wanted to say 'git add .'?");
        eprintln!("hint: Turn this message off by running");
        eprintln!("hint: \"git config advice.addEmptyPathspec false\"");
    }
}

fn emit_ignored_paths_advice(repo: &Repo, ignored: &[Vec<u8>]) {
    eprintln!("The following paths are ignored by one of your .gitignore files:");
    for p in ignored {
        eprintln!("{}", format_display_path(repo, p, true, false));
    }
    if config_bool(repo.config(), "advice.addIgnoredFile", true) {
        eprintln!("hint: Use -f if you really want to add them.");
        eprintln!("hint: Turn this message off by running");
        eprintln!("hint: \"git config advice.addIgnoredFile false\"");
    }
}

fn read_pathspecs_from_file(
    repo: &Repo,
    file_path: &Path,
    file_nul: bool,
) -> Result<Vec<String>, CliError> {
    let raw = if file_path == Path::new("-") {
        let mut buf = Vec::new();
        io::stdin().read_to_end(&mut buf)?;
        buf
    } else {
        let resolved = if file_path.is_absolute() {
            file_path.to_path_buf()
        } else {
            repo.cwd().join(file_path)
        };
        fs::read(&resolved).map_err(|e| {
            CliError::fatal(format!(
                "could not open '{}' for reading: {}",
                file_path.display(),
                e
            ))
        })?
    };

    let mut patterns: Vec<String> = Vec::new();
    if file_nul {
        for chunk in raw.split(|&b| b == 0) {
            if chunk.is_empty() {
                continue;
            }
            patterns.push(String::from_utf8_lossy(chunk).into_owned());
        }
    } else {
        for line in raw.split(|&b| b == b'\n') {
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            if line.is_empty() {
                continue;
            }
            let text = String::from_utf8_lossy(line);
            if text.starts_with('"') {
                let unquoted = unquote_c_style(&text)?;
                patterns.push(String::from_utf8_lossy(&unquoted).into_owned());
            } else {
                patterns.push(text.into_owned());
            }
        }
    }
    Ok(patterns)
}

fn add_pathspec_flags() -> CliPathspecFlags {
    CliPathspecFlags {
        all_negative: AllNegativeScope::Full,
        disallow_attr: true,
        ..Default::default()
    }
}

fn compile_pathspecs_for_add(
    opts: &GlobalOpts,
    repo: &Repo,
    work_tree: &Path,
    index: &Index,
    raw_specs: &[String],
) -> Result<(Pathspec, Vec<(String, Pathspec)>), CliError> {
    let ps_opts = opts.effective_pathspec_options(None);
    let add_flags = add_pathspec_flags();
    let has_magic = |p: &str| {
        p.starts_with(":(") || p.starts_with(":/") || p.starts_with(":!") || p.starts_with(":^")
    };

    let norm = normalize_pathspecs_for_repo(repo, raw_specs)?;
    let mut effective_specs: Vec<String> = Vec::with_capacity(norm.len());
    let mut per_arg: Vec<(String, Pathspec)> = Vec::with_capacity(norm.len());

    for (raw, n) in raw_specs.iter().zip(norm.iter()) {
        let exists_lit = !has_magic(raw)
            && !ps_opts.glob
            && !ps_opts.literal
            && repo.rel_path(raw).map_or(false, |rel| {
                let rel_b = rel.as_bytes();
                index.entries().iter().any(|e| e.path() == rel_b)
                    || fs::symlink_metadata(join_wt(work_tree, rel_b)).is_ok()
            });
        let eff = if exists_lit && has_pathspec_magic_or_glob(n) {
            format!(":(literal){}", n)
        } else {
            n.clone()
        };
        let cli_item =
            CliPathspec::parse(opts, repo.prefix(), std::slice::from_ref(&eff), add_flags)?;
        per_arg.push((raw.clone(), cli_item.to_lib_pathspec()?));
        effective_specs.push(eff);
    }

    let combined_cli = CliPathspec::parse(opts, repo.prefix(), &effective_specs, add_flags)?;
    let combined = combined_cli.to_lib_pathspec()?;
    Ok((combined, per_arg))
}

/// Splits `data` into raw line slices, each preserving its trailing `b'\n'` when present.
fn split_raw_lines(data: &[u8]) -> Vec<&[u8]> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, &b) in data.iter().enumerate() {
        if b == b'\n' {
            out.push(&data[start..=idx]);
            start = idx + 1;
        }
    }
    if start < data.len() {
        out.push(&data[start..]);
    }
    out
}

/// Applies the selected subset of `hunks` (produced by `diff_blobs(old_data, new_data, ...)`)
/// onto `old_data`, preserving exact line endings from `old_data` and `new_data`.
fn apply_selected_hunks(
    old_data: &[u8],
    new_data: &[u8],
    hunks: &[Hunk],
    selected: &[bool],
) -> Vec<u8> {
    if selected.iter().all(|&b| b) {
        return new_data.to_vec();
    }
    if !selected.iter().any(|&b| b) {
        return old_data.to_vec();
    }

    let old_lines = split_raw_lines(old_data);
    let new_lines = split_raw_lines(new_data);
    let mut out = Vec::with_capacity(old_data.len().max(new_data.len()));
    let mut old_cursor: usize = 0;

    for (hunk, &take) in hunks.iter().zip(selected.iter()) {
        if !take {
            continue;
        }
        let hunk_old_start = if hunk.old_count == 0 {
            hunk.old_start
        } else {
            hunk.old_start.saturating_sub(1)
        };
        let mut new_cursor = if hunk.new_count == 0 {
            hunk.new_start
        } else {
            hunk.new_start.saturating_sub(1)
        };

        if hunk_old_start > old_cursor {
            for line in &old_lines[old_cursor..hunk_old_start.min(old_lines.len())] {
                out.extend_from_slice(line);
            }
            old_cursor = hunk_old_start.min(old_lines.len());
        }

        for line in &hunk.lines {
            match line.kind {
                LineKind::Context => {
                    if old_cursor < old_lines.len() {
                        out.extend_from_slice(old_lines[old_cursor]);
                        old_cursor += 1;
                    }
                    new_cursor += 1;
                }
                LineKind::Removed => {
                    if old_cursor < old_lines.len() {
                        old_cursor += 1;
                    }
                }
                LineKind::Added => {
                    if new_cursor < new_lines.len() {
                        out.extend_from_slice(new_lines[new_cursor]);
                        new_cursor += 1;
                    } else {
                        out.extend_from_slice(&line.content);
                        out.push(b'\n');
                    }
                }
            }
        }
    }

    for line in &old_lines[old_cursor.min(old_lines.len())..] {
        out.extend_from_slice(line);
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PatchPromptAnswer {
    Yes,
    No,
    AllFile,
    DenyFile,
    Quit,
}

fn read_patch_prompt<R: BufRead, W: Write>(
    prompt: &str,
    reader: &mut R,
    writer: &mut W,
) -> Result<PatchPromptAnswer, CliError> {
    let mut buf = String::new();
    loop {
        write!(writer, "{}", prompt)?;
        writer.flush()?;
        buf.clear();
        let n = reader.read_line(&mut buf)?;
        if n == 0 {
            return Ok(PatchPromptAnswer::Quit);
        }
        let ans = buf.trim().to_ascii_lowercase();
        match ans.chars().next() {
            Some('y') => return Ok(PatchPromptAnswer::Yes),
            Some('n') => return Ok(PatchPromptAnswer::No),
            Some('a') => return Ok(PatchPromptAnswer::AllFile),
            Some('d') => return Ok(PatchPromptAnswer::DenyFile),
            Some('q') => return Ok(PatchPromptAnswer::Quit),
            _ => {
                writeln!(
                    writer,
                    "y - stage this hunk\nn - do not stage this hunk\nq - quit; do not stage this hunk or any of the remaining ones\na - stage this hunk and all later hunks in the file\nd - do not stage this hunk or any of the later hunks in the file"
                )?;
            }
        }
    }
}

/// Pure-Rust implementation of `git add -p` / `git add --patch` using
/// `rgit_revwalk_diff::diff_blobs` and stdin prompt responses (`y`/`n`/`a`/`d`/`q`),
/// honoring `AllNegativeScope::Full` (`PATHSPEC_PREFER_FULL`) and rejecting `:(attr:...)`.
#[allow(clippy::too_many_arguments)]
fn run_add_patch<R: BufRead, W: Write>(
    opts: &GlobalOpts,
    repo: &Repo,
    work_tree: &Path,
    index: &mut Index,
    raw_specs: &[String],
    filemode: bool,
    symlinks: bool,
    reader: &mut R,
    writer: &mut W,
) -> Result<i32, CliError> {
    let cli_ps = if raw_specs.is_empty() {
        None
    } else {
        let norm = normalize_pathspecs_for_repo(repo, raw_specs)?;
        Some(CliPathspec::parse(
            opts,
            repo.prefix(),
            &norm,
            add_pathspec_flags(),
        )?)
    };

    // Snapshot candidate stage-0 tracked entries in lexical index order.
    let candidates: Vec<(Vec<u8>, u32, ObjectId)> = index
        .entries()
        .iter()
        .filter(|e| {
            e.stage() == 0
                && !e.flags().skip_worktree()
                && !e.flags().assume_unchanged()
                && !e.is_gitlink()
        })
        .filter(|e| match cli_ps {
            Some(ref ps) => ps.matches(e.path(), false),
            None => true,
        })
        .map(|e| (e.path().to_vec(), e.mode(), *e.id()))
        .collect();

    let mut index_dirty = false;
    let mut quit = false;

    for (rel, old_mode, old_oid) in candidates {
        if quit {
            break;
        }
        let fs_path = join_wt(work_tree, &rel);
        let disp_path = String::from_utf8_lossy(&rel);

        let meta_opt = match fs::symlink_metadata(&fs_path) {
            Ok(m) => Some(m),
            Err(e) if is_missing_err(&e) => None,
            Err(e) => return Err(CliError::from(e)),
        };

        let Some(meta) = meta_opt else {
            writeln!(writer, "diff --git a/{0} b/{0}", disp_path)?;
            writeln!(writer, "deleted file mode {:06o}", old_mode)?;
            match read_patch_prompt("Stage deletion [y,n,q,a,d,?]? ", reader, writer)? {
                PatchPromptAnswer::Yes | PatchPromptAnswer::AllFile => {
                    if index.remove(&rel, None) > 0 {
                        index_dirty = true;
                    }
                }
                PatchPromptAnswer::No | PatchPromptAnswer::DenyFile => {}
                PatchPromptAnswer::Quit => {
                    quit = true;
                }
            }
            continue;
        };

        if meta.is_dir() {
            continue;
        }

        let new_mode = if symlinks && meta.file_type().is_symlink() {
            0o120000
        } else if filemode {
            canonical_mode_from_metadata(&meta).unwrap_or(0o100644)
        } else if old_mode == 0o100755 {
            0o100755
        } else {
            0o100644
        };
        let new_data = if new_mode == 0o120000 {
            fs::read_link(&fs_path)?.as_os_str().as_bytes().to_vec()
        } else {
            fs::read(&fs_path)?
        };
        let old_data = repo
            .odb()
            .read(&old_oid)?
            .map(|o| o.into_data())
            .unwrap_or_default();

        if old_data == new_data && old_mode == new_mode {
            continue;
        }

        writeln!(writer, "diff --git a/{0} b/{0}", disp_path)?;
        if old_mode != new_mode {
            writeln!(writer, "old mode {:06o}", old_mode)?;
            writeln!(writer, "new mode {:06o}", new_mode)?;
        }

        let is_binary = is_binary_blob(&old_data) || is_binary_blob(&new_data);
        let hunks = if is_binary {
            Vec::new()
        } else {
            diff_blobs(&old_data, &new_data, &DiffOptions::default())
                .map_err(|e| CliError::fatal(format!("diff failed: {}", e)))?
        };

        if hunks.is_empty() {
            // Mode-only change or binary blob change: single file-level prompt.
            match read_patch_prompt("Stage this hunk [y,n,q,a,d,?]? ", reader, writer)? {
                PatchPromptAnswer::Yes | PatchPromptAnswer::AllFile => {
                    let oid = write_object_and_freshen(repo.odb(), ObjectKind::Blob, &new_data)?;
                    index.insert(IndexEntry::new(
                        StatData::from_metadata(&meta),
                        new_mode,
                        oid,
                        0,
                        rel,
                        EntryFlags::new(),
                    ));
                    index_dirty = true;
                }
                PatchPromptAnswer::No | PatchPromptAnswer::DenyFile => {}
                PatchPromptAnswer::Quit => {
                    quit = true;
                }
            }
            continue;
        }

        let mut selected = vec![false; hunks.len()];
        let mut file_auto: Option<bool> = None;

        for (h_idx, hunk) in hunks.iter().enumerate() {
            if let Some(decision) = file_auto {
                selected[h_idx] = decision;
                continue;
            }
            writeln!(
                writer,
                "@@ -{},{} +{},{} @@",
                hunk.old_start, hunk.old_count, hunk.new_start, hunk.new_count
            )?;
            for line in &hunk.lines {
                let prefix = match line.kind {
                    LineKind::Context => b' ',
                    LineKind::Removed => b'-',
                    LineKind::Added => b'+',
                };
                writer.write_all(&[prefix])?;
                writer.write_all(&line.content)?;
                writer.write_all(b"\n")?;
            }
            match read_patch_prompt("Stage this hunk [y,n,q,a,d,?]? ", reader, writer)? {
                PatchPromptAnswer::Yes => selected[h_idx] = true,
                PatchPromptAnswer::No => selected[h_idx] = false,
                PatchPromptAnswer::AllFile => {
                    selected[h_idx] = true;
                    file_auto = Some(true);
                }
                PatchPromptAnswer::DenyFile => {
                    selected[h_idx] = false;
                    file_auto = Some(false);
                }
                PatchPromptAnswer::Quit => {
                    quit = true;
                    break;
                }
            }
        }

        if selected.iter().any(|&b| b) {
            let all_selected = selected.iter().all(|&b| b);
            let patched = apply_selected_hunks(&old_data, &new_data, &hunks, &selected);
            let oid = write_object_and_freshen(repo.odb(), ObjectKind::Blob, &patched)?;
            let stat = if all_selected && patched == new_data {
                StatData::from_metadata(&meta)
            } else {
                StatData::default()
            };
            let staged_mode = if all_selected { new_mode } else { old_mode };
            index.insert(IndexEntry::new(
                stat,
                staged_mode,
                oid,
                0,
                rel,
                EntryFlags::new(),
            ));
            index_dirty = true;
        }
    }

    if index_dirty {
        write_index(repo, index)?;
    }

    Ok(0)
}

fn is_exclude_spec(s: &str) -> bool {
    s.starts_with(":!")
        || s.starts_with(":^")
        || (s.starts_with(":(") && s.split(')').next().map_or(false, |m| m.contains("exclude")))
}

fn is_dot_git_path(rel: &[u8]) -> bool {
    rel.split(|&b| b == b'/')
        .any(|comp| comp.eq_ignore_ascii_case(b".git"))
}

fn with_trailing_slash_if(raw: &str, rel: &[u8]) -> Vec<u8> {
    if raw.ends_with('/') && !rel.is_empty() {
        let mut v = Vec::with_capacity(rel.len() + 1);
        v.extend_from_slice(rel);
        v.push(b'/');
        v
    } else {
        rel.to_vec()
    }
}

fn join_rel(dir: &[u8], name: &[u8]) -> Vec<u8> {
    if dir.is_empty() {
        name.to_vec()
    } else {
        let mut out = Vec::with_capacity(dir.len() + 1 + name.len());
        out.extend_from_slice(dir);
        out.push(b'/');
        out.extend_from_slice(name);
        out
    }
}

fn collect_unique_index_paths(index: &Index) -> Vec<Vec<u8>> {
    let mut paths: Vec<Vec<u8>> = Vec::new();
    for e in index.entries() {
        if paths.last().map(|p| p.as_slice()) != Some(e.path()) {
            paths.push(e.path().to_vec());
        }
    }
    paths
}

fn has_tracked_under_prefix(tracked: &HashSet<Vec<u8>>, prefix: &[u8]) -> bool {
    tracked.iter().any(|p| is_strict_descendant(p, prefix))
}

/// Builds an [`IgnoreStack`] seeded with `base_ignore` plus `.gitignore` files for every strict
/// ancestor directory of `rel` (never pushing `rel/.gitignore` itself, which
/// `stage_directory_recursive` pushes and pops when recursing into `rel`).
fn build_ignore_stack_for_ancestors(
    work_tree: &Path,
    rel: &[u8],
    base_ignore: &IgnoreStack,
) -> IgnoreStack {
    let mut stack = base_ignore.clone();
    if rel.is_empty() {
        return stack;
    }
    let root_gi = work_tree.join(".gitignore");
    if root_gi.is_file() {
        let _ = stack.add_file(Path::new(""), &root_gi);
    }
    let rel_str = String::from_utf8_lossy(rel);
    let parts: Vec<&str> = rel_str.split('/').collect();
    if parts.len() > 1 {
        let mut cur = PathBuf::new();
        for part in &parts[..parts.len() - 1] {
            cur.push(part);
            let gi = work_tree.join(&cur).join(".gitignore");
            if gi.is_file() {
                let _ = stack.add_file(&cur, &gi);
            }
        }
    }
    stack
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::setup;
    use std::os::unix::fs::PermissionsExt;

    fn init_temp_repo(label: &str) -> (PathBuf, GlobalOpts) {
        let root = std::env::temp_dir().join(format!(
            "rgit-cli-add-test-{}-{}",
            label,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let init_opts = GlobalOpts::default();
        let code = setup::run(
            &init_opts,
            "init",
            &[
                "-q".to_string(),
                "--template=".to_string(),
                root.to_str().unwrap().to_string(),
            ],
        )
        .unwrap();
        assert_eq!(code, 0);
        let opts = GlobalOpts {
            git_dir: Some(root.join(".git")),
            work_tree: Some(root.clone()),
            ..GlobalOpts::default()
        };
        (root, opts)
    }

    #[test]
    fn dry_run_does_not_write_blobs_to_odb() {
        let (root, opts) = init_temp_repo("dryrun");
        fs::write(root.join("hello.txt"), b"dry-run-only-payload\n").unwrap();
        let expected_oid = hash_object(ObjectKind::Blob, b"dry-run-only-payload\n");

        let code = cmd_add(&opts, &["-n".into(), "hello.txt".into()]).unwrap();
        assert_eq!(code, 0);

        let repo = Repo::open(&opts).unwrap();
        assert!(!repo.odb().exists(&expected_oid).unwrap());
        let index = read_or_empty_index(&repo).unwrap();
        assert!(index.get(b"hello.txt", 0).is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn filemode_zero_and_symlinks_zero_prefer_stage2_over_stage1() {
        let (root, opts) = init_temp_repo("stage2");
        fs::write(
            root.join(".git/config"),
            "[core]\n\trepositoryformatversion = 0\n\tbare = false\n\tfilemode = false\n\tsymlinks = false\n",
        )
        .unwrap();

        // Brand-new executable file under core.filemode=0 must be staged as 100644.
        let new_exec = root.join("new_exec");
        fs::write(&new_exec, b"hi\n").unwrap();
        fs::set_permissions(&new_exec, fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(cmd_add(&opts, &["new_exec".into()]).unwrap(), 0);

        let repo = Repo::open(&opts).unwrap();
        let mut idx = read_or_empty_index(&repo).unwrap();
        assert_eq!(idx.get(b"new_exec", 0).unwrap().mode(), 0o100644);

        // Unmerged entries: stage 1 is 100644, stage 2 is 100755 (file) and 120000 (link).
        let id1 = repo.odb().write(ObjectKind::Blob, b"1").unwrap();
        let id2 = repo.odb().write(ObjectKind::Blob, b"2").unwrap();
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            id1,
            1,
            b"file".to_vec(),
            EntryFlags::new(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100755,
            id2,
            2,
            b"file".to_vec(),
            EntryFlags::new(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            id1,
            1,
            b"link".to_vec(),
            EntryFlags::new(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o120000,
            id2,
            2,
            b"link".to_vec(),
            EntryFlags::new(),
        ));
        write_index(&repo, &mut idx).unwrap();

        fs::write(root.join("file"), b"resolved\n").unwrap();
        fs::write(root.join("link"), b"target\n").unwrap();
        assert_eq!(
            cmd_add(&opts, &["file".into(), "link".into()]).unwrap(),
            0
        );

        let idx2 = read_or_empty_index(&repo).unwrap();
        assert_eq!(idx2.get(b"file", 0).unwrap().mode(), 0o100755);
        assert_eq!(idx2.get(b"link", 0).unwrap().mode(), 0o120000);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn update_tracked_entries_resolves_unmerged_additions_and_removals() {
        let (root, opts) = init_temp_repo("unmerged-u");
        let repo = Repo::open(&opts).unwrap();
        let mut idx = read_or_empty_index(&repo).unwrap();
        let id1 = repo.odb().write(ObjectKind::Blob, b"1").unwrap();

        for p in [b"present".as_slice(), b"missing".as_slice()] {
            idx.insert(IndexEntry::new(
                StatData::default(),
                0o100644,
                id1,
                1,
                p.to_vec(),
                EntryFlags::new(),
            ));
            idx.insert(IndexEntry::new(
                StatData::default(),
                0o100644,
                id1,
                3,
                p.to_vec(),
                EntryFlags::new(),
            ));
        }
        fs::write(root.join("present"), b"resolved\n").unwrap();

        let res = update_tracked_entries(&repo, &mut idx, None, false, false, false).unwrap();
        assert!(res.index_dirty);
        assert!(!res.had_errors);
        assert!(idx.get(b"present", 0).is_some());
        assert!(idx.get(b"present", 1).is_none());
        assert!(idx.get(b"missing", 0).is_none());
        assert!(idx.get(b"missing", 1).is_none());
        assert!(idx.get(b"missing", 3).is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn pathspec_from_file_rejects_incompatible_flags() {
        let opts = GlobalOpts::default();
        let err = cmd_add(
            &opts,
            &["--pathspec-from-file=list".into(), "--interactive".into()],
        )
        .unwrap_err();
        assert!(err
            .message
            .contains("options '--pathspec-from-file' and '--interactive/--patch' cannot be used together"));

        let err = cmd_add(
            &opts,
            &["--pathspec-from-file=list".into(), "--edit".into()],
        )
        .unwrap_err();
        assert!(err
            .message
            .contains("options '--pathspec-from-file' and '--edit' cannot be used together"));

        let err = cmd_add(&opts, &["--pathspec-file-nul".into()]).unwrap_err();
        assert!(err
            .message
            .contains("the option '--pathspec-file-nul' requires '--pathspec-from-file'"));
    }

    #[test]
    fn add_rejects_attr_pathspec_magic() {
        let (root, opts) = init_temp_repo("attr-magic");
        fs::write(root.join("file.txt"), b"hello\n").unwrap();

        let err = cmd_add(&opts, &[":(attr:label)file.txt".into()]).unwrap_err();
        assert!(
            err.message.contains("magic not supported"),
            "unexpected error: {}",
            err.message
        );

        let err_patch = cmd_add(&opts, &["-p".into(), ":(attr:label)".into()]).unwrap_err();
        assert!(
            err_patch.message.contains("magic not supported"),
            "unexpected error: {}",
            err_patch.message
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn apply_selected_hunks_stages_exact_subset() {
        let old_data = b"1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12\n";
        let new_data = b"1-mod\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12-mod\n";
        let hunks = diff_blobs(old_data, new_data, &DiffOptions::default()).unwrap();
        assert_eq!(hunks.len(), 2);

        let only_first = apply_selected_hunks(old_data, new_data, &hunks, &[true, false]);
        assert_eq!(only_first, b"1-mod\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12\n");

        let only_second = apply_selected_hunks(old_data, new_data, &hunks, &[false, true]);
        assert_eq!(only_second, b"1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12-mod\n");

        let all = apply_selected_hunks(old_data, new_data, &hunks, &[true, true]);
        assert_eq!(all, new_data);

        let none = apply_selected_hunks(old_data, new_data, &hunks, &[false, false]);
        assert_eq!(none, old_data);
    }

    #[test]
    fn run_add_patch_honors_all_negative_full_scope_and_prompts() {
        let (root, opts) = init_temp_repo("patch-all-neg");
        fs::create_dir_all(root.join("sub")).unwrap();
        fs::write(root.join("top.txt"), b"a1\na2\n").unwrap();
        fs::write(root.join("sub/keep.txt"), b"1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12\n").unwrap();
        fs::write(root.join("sub/skip.txt"), b"s1\ns2\n").unwrap();

        assert_eq!(
            cmd_add(
                &opts,
                &[
                    "top.txt".into(),
                    "sub/keep.txt".into(),
                    "sub/skip.txt".into(),
                ]
            )
            .unwrap(),
            0
        );

        // Modify all three files.
        fs::write(root.join("top.txt"), b"a1-mod\na2\n").unwrap();
        fs::write(
            root.join("sub/keep.txt"),
            b"1-mod\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12-mod\n",
        )
        .unwrap();
        fs::write(root.join("sub/skip.txt"), b"s1-mod\ns2\n").unwrap();

        // Invoke from subdirectory `sub/` with all-negative pathspec `:(exclude)skip.txt`.
        // `AllNegativeScope::Full` must still match `top.txt` and `sub/keep.txt` while excluding `sub/skip.txt`.
        let sub_opts = GlobalOpts::default();
        let repo = Repo::open_at(&sub_opts, &root.join("sub")).unwrap();
        assert_eq!(repo.prefix(), "sub/");
        let wt = repo.work_tree().unwrap().to_path_buf();
        let mut idx = read_or_empty_index(&repo).unwrap();

        // Candidate order is lexical: `sub/keep.txt` (2 hunks: y, n), then `top.txt` (1 hunk: a).
        let mut input = std::io::Cursor::new(b"y\nn\na\n".to_vec());
        let mut output = Vec::new();
        let code = run_add_patch(
            &sub_opts,
            &repo,
            &wt,
            &mut idx,
            &[":(exclude)skip.txt".into()],
            true,
            true,
            &mut input,
            &mut output,
        )
        .unwrap();
        assert_eq!(code, 0);

        let idx_after = read_or_empty_index(&repo).unwrap();
        let keep_oid = idx_after.get(b"sub/keep.txt", 0).unwrap().id();
        let keep_blob = repo.odb().read(keep_oid).unwrap().unwrap().into_data();
        assert_eq!(keep_blob, b"1-mod\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12\n");

        let top_oid = idx_after.get(b"top.txt", 0).unwrap().id();
        let top_blob = repo.odb().read(top_oid).unwrap().unwrap().into_data();
        assert_eq!(top_blob, b"a1-mod\na2\n");

        let skip_oid = idx_after.get(b"sub/skip.txt", 0).unwrap().id();
        let skip_blob = repo.odb().read(skip_oid).unwrap().unwrap().into_data();
        assert_eq!(skip_blob, b"s1\ns2\n");

        // Now verify `d` (deny rest of file) and `q` (quit) do not stage remaining changes.
        let mut idx2 = read_or_empty_index(&repo).unwrap();
        let mut input2 = std::io::Cursor::new(b"d\nq\n".to_vec());
        let mut output2 = Vec::new();
        let code2 = run_add_patch(
            &sub_opts,
            &repo,
            &wt,
            &mut idx2,
            &[],
            true,
            true,
            &mut input2,
            &mut output2,
        )
        .unwrap();
        assert_eq!(code2, 0);
        let idx_final = read_or_empty_index(&repo).unwrap();
        assert_eq!(idx_final.get(b"sub/keep.txt", 0).unwrap().id(), keep_oid);
        assert_eq!(idx_final.get(b"sub/skip.txt", 0).unwrap().id(), skip_oid);

        let _ = fs::remove_dir_all(&root);
    }
}
