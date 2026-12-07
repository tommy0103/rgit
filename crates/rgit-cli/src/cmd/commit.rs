//! `git commit` subcommand implementation (extracted from `cmd/worktree.rs`).

use crate::cli_util::{
    abbrev_oid, adjust_shared_perm_repo, build_pathspec, emit_odb_permission_denied,
    freshen_object, freshen_tree_objects, is_odb_permission_denied_idx,
    is_odb_permission_denied_odb, parse_git_date_now, peel_to_commit, peel_to_tree, resolve_rev,
    CliError, IdentResolver,
};
use crate::cmd::status::{
    apply_staged_renames_and_copies, parse_untracked_mode, resolve_status_rename_config,
    write_status_long, write_status_short, StatusFormat,
};
use crate::cmd::worktree::{
    commit_subject, flatten_tree, is_missing_err, join_wt, normalize_pathspecs_for_repo,
    parse_pathspec_flag, read_head_commit_oid, read_or_empty_index, resolve_worktree_arg_path,
    write_index,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{
    status, EntryFlags, Index, IndexEntry, StatData, StatusOptions, StatusState,
};
use rgit_object::{hash_object, sanitize_ident_field, Commit, ObjectId, ObjectKind, Signature};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, Head, IgnoreStack, Pathspec, RefName};
use rgit_revwalk_diff::{diff_trees, format_rename_path, format_shortstat, DiffOptions, DiffStatus};
use std::collections::{BTreeSet, VecDeque};
use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CleanupMode {
    Default,
    Strip,
    Whitespace,
    Verbatim,
    Scissors,
}

/// Entry point for `git commit`.
pub(crate) fn cmd_commit(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut messages: Vec<String> = Vec::new();
    let mut file_arg: Option<String> = None;
    let mut reuse_commit: Option<String> = None;
    let mut reedit_commit: Option<String> = None;
    let mut amend = false;
    let mut all_tracked = false;
    let mut interactive = false;
    let mut patch = false;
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
            "--interactive" => interactive = true,
            "-p" | "--patch" => patch = true,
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
                        'p' => patch = true,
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
    if pathspec_from_file.is_some() && (interactive || patch) {
        return Err(CliError::fatal(
            "options '--pathspec-from-file' and '--interactive/--patch' cannot be used together",
        ));
    }
    if all_tracked && pathspec_from_file.is_some() {
        return Err(CliError::fatal(
            "options '--pathspec-from-file' and '-a' cannot be used together",
        ));
    }
    if all_tracked && !positionals.is_empty() {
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
    if reset_author && author_override.is_some() {
        return Err(CliError::fatal(
            "options '--author' and '--reset-author' cannot be used together",
        ));
    }

    let repo = Repo::open(opts)?;
    let wt = repo.work_tree()?.to_path_buf();
    let gd = repo.paths().git_dir().to_path_buf();
    let mut real_index = read_or_empty_index(&repo)?;

    // Check unmerged index entries (allow `--dry-run` to print conflict status and exit 1).
    if real_index.has_conflicts() && !dry_run {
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

    if reset_author
        && reuse_commit.is_none()
        && reedit_commit.is_none()
        && !amend
        && !cherry_pick_head_path.exists()
    {
        return Err(CliError::fatal(
            "Option --reset-author makes sense only with -c, -C or --amend.",
        ));
    }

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

    // Parse pathspecs up front so an empty `--pathspec-from-file` behaves as zero pathspecs.
    let parsed_pathspec: Option<Pathspec> =
        if !positionals.is_empty() || pathspec_from_file.is_some() {
            let norm_pos = normalize_pathspecs_for_repo(&repo, &positionals)?;
            let ps = build_pathspec(
                opts,
                repo.prefix(),
                &norm_pos,
                pathspec_from_file.as_deref(),
                pathspec_file_nul,
            )?;
            if ps.is_empty() {
                None
            } else {
                Some(ps)
            }
        } else {
            None
        };

    let has_pathspecs = parsed_pathspec.is_some();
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
        return Err(CliError::fatal("You have nothing to amend."));
    }

    let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;

    // Determine commit index (either real_index or temporary index for `-o` partial commit).
    let mut commit_index = if all_tracked {
        let mut idx = real_index.clone();
        let upd = crate::cmd::add::update_tracked_entries(
            &repo,
            &mut idx,
            None,
            dry_run,
            false,
            false,
        )?;
        if !dry_run {
            for p in &upd.affected {
                if let Some(entry) = idx.get(p, 0) {
                    freshen_object(repo.odb(), entry.id());
                }
            }
            real_index = idx.clone();
        }
        idx
    } else if let Some(ref ps) = parsed_pathspec {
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

    // Dry-run mode: show status of what would be committed and exit 0 if committable, 1 otherwise.
    if dry_run {
        let (detect_renames, detect_copies, rename_threshold) =
            resolve_status_rename_config(repo.config());
        let dry_untracked = _untracked_opt.unwrap_or(Some(0));
        let st_opts = StatusOptions {
            untracked: dry_untracked,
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
                write_status_long(&mut out, &repo, &report, false, true, dry_untracked)?;
            }
        }
        out.flush()?;
        let has_conflicts = commit_index.has_conflicts() || real_index.has_conflicts();
        let has_staged = report.entries.iter().any(|e| {
            !e.is_unmerged()
                && e.index_state != StatusState::Unmodified
                && e.index_state != StatusState::Untracked
                && e.index_state != StatusState::Ignored
        });
        let committable = !has_conflicts && (has_staged || allow_empty || in_merge);
        return Ok(if committable { 0 } else { 1 });
    }

    // Write tree object and check for empty commit.
    let new_tree_oid = match crate::cmd::index::write_tree_and_cache_ignoring_ita(
        &mut commit_index,
        repo.odb(),
    ) {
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
        None => !commit_index
            .entries()
            .iter()
            .any(|e| !e.flags().intent_to_add()),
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
            let _ = write_status_long(&mut out, &repo, &report, false, true, Some(0));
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
                CliError::fatal(format!("No existing author found with '{}'", auth_str))
            })?
        };
        resolve_commit_ident(
            &repo,
            &resolver,
            true,
            Some(&resolved_auth),
            date_override.as_deref(),
        )?
    } else if reset_author {
        resolve_commit_ident(&repo, &resolver, true, None, date_override.as_deref())?
    } else if let Some(ref rc) = reused_commit_obj {
        let base = rc.author().clone();
        validate_reused_author(&base)?;
        if let Some(ref d) = date_override {
            let when = parse_git_date_now(d)?;
            Signature::new(base.name().to_string(), base.email().to_string(), when)
        } else {
            base
        }
    } else if amend {
        let base = head_commit.as_ref().unwrap().author().clone();
        validate_reused_author(&base)?;
        if let Some(ref d) = date_override {
            let when = parse_git_date_now(d)?;
            Signature::new(base.name().to_string(), base.email().to_string(), when)
        } else {
            base
        }
    } else if let Some(ref cpc) = cherry_pick_commit {
        let base = cpc.author().clone();
        validate_reused_author(&base)?;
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
            let last_para = final_msg
                .trim_end_matches('\n')
                .rsplit("\n\n")
                .next()
                .unwrap_or("");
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
                let last_para = final_msg
                    .trim_end_matches('\n')
                    .rsplit("\n\n")
                    .next()
                    .unwrap_or("");
                let is_trailer_para = !last_para.is_empty()
                    && last_para.lines().all(|l| {
                        l.split_once(": ")
                            .map(|(k, _)| {
                                !k.is_empty()
                                    && k.bytes()
                                        .all(|b| b.is_ascii_alphanumeric() || b == b'-')
                            })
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

fn validate_reused_author(sig: &Signature) -> Result<(), CliError> {
    if sanitize_ident_field(sig.name()).is_empty() {
        return Err(CliError::fatal(format!(
            "empty ident name (for <{}>) not allowed",
            sig.email()
        )));
    }
    Ok(())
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
        (
            "GIT_COMMITTER_NAME",
            "GIT_COMMITTER_EMAIL",
            "committer",
            "Committer",
        )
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
            parts.push(
                fs::read_to_string(&p)
                    .map_err(|e| CliError::fatal(format!("could not read '{}': {}", tpl, e)))?,
            );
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
        let scissor_marker = format!(
            "{} ------------------------ >8 ------------------------",
            comment_char
        );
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
    let mut queue = VecDeque::new();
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

/// Prints the commit diffstat summary (intentionally ignoring break-rewrites, matching Git
/// 2.39.5 `builtin/commit.c` `print_commit_summary` / `t7524.2`).
fn print_commit_summary_changes(
    repo: &Repo,
    old_tree: Option<&ObjectId>,
    new_tree: &ObjectId,
) -> Result<(), CliError> {
    let mut diff_opts = DiffOptions::default();
    diff_opts.detect_renames = true;
    let diff_files = diff_trees(repo.odb(), old_tree, Some(new_tree), &diff_opts)?;
    if diff_files.is_empty() {
        return Ok(());
    }

    let shortstat = format_shortstat(&diff_files);
    if !shortstat.is_empty() {
        print!("{}", shortstat);
    }

    for f in &diff_files {
        match f.status {
            DiffStatus::Added => {
                if let (Some(m), Some(p)) = (f.new_mode, f.new_path.as_deref()) {
                    println!(" create mode {:06o} {}", m, String::from_utf8_lossy(p));
                }
            }
            DiffStatus::Deleted => {
                if let (Some(m), Some(p)) = (f.old_mode, f.old_path.as_deref()) {
                    println!(" delete mode {:06o} {}", m, String::from_utf8_lossy(p));
                }
            }
            DiffStatus::Renamed => {
                if let (Some(op), Some(np)) = (f.old_path.as_deref(), f.new_path.as_deref()) {
                    let sim = f.similarity.unwrap_or(100);
                    println!(" rename {} ({}%)", format_rename_path(op, np), sim);
                }
            }
            DiffStatus::Modified | DiffStatus::TypeChanged => {
                if let (Some(om), Some(nm), Some(p)) = (
                    f.old_mode,
                    f.new_mode,
                    f.new_path.as_deref().or(f.old_path.as_deref()),
                ) {
                    if om != nm {
                        println!(
                            " mode change {:06o} => {:06o} {}",
                            om,
                            nm,
                            String::from_utf8_lossy(p)
                        );
                    }
                }
            }
            _ => {}
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::Timestamp;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COMMIT_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn make_commit_test_repo(tag: &str) -> PathBuf {
        let n = COMMIT_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rgit-cli-commit-test-{}-{}-{}",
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
    fn clean_commit_message_modes() {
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
    }

    #[test]
    fn validate_reused_author_rejects_empty_and_whitespace_names() {
        let empty = Signature::new("", "a@b.c", Timestamp::new(100, 0));
        let err = validate_reused_author(&empty).unwrap_err();
        assert!(err.message.contains("empty ident name (for <a@b.c>) not allowed"));

        let ws = Signature::new("   \t ", "a@b.c", Timestamp::new(100, 0));
        let err = validate_reused_author(&ws).unwrap_err();
        assert!(err.message.contains("empty ident name (for <a@b.c>) not allowed"));

        let ok = Signature::new("Alice", "a@b.c", Timestamp::new(100, 0));
        assert!(validate_reused_author(&ok).is_ok());
    }

    #[test]
    fn reset_author_flag_validation_matches_upstream() {
        let root = make_commit_test_repo("reset-author");
        let opts = opts_for(&root);
        fs::write(root.join("f.txt"), "hello\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["f.txt"])).unwrap(),
            0
        );

        // Mutually exclusive with --author.
        let err = cmd_commit(
            &opts,
            &v(&["--reset-author", "--author=A <a@b.c>", "-m", "x"]),
        )
        .unwrap_err();
        assert!(err
            .message
            .contains("options '--author' and '--reset-author' cannot be used together"));

        // Rejected without -c / -C / --amend / CHERRY_PICK_HEAD.
        let err = cmd_commit(&opts, &v(&["--reset-author", "-m", "x"])).unwrap_err();
        assert!(err
            .message
            .contains("Option --reset-author makes sense only with -c, -C or --amend."));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn pathspec_from_file_incompatible_combinations_and_empty_file() {
        let root = make_commit_test_repo("pathspec-file");
        let opts = opts_for(&root);
        fs::write(root.join("a.txt"), "a\n").unwrap();
        fs::write(root.join("list"), "a.txt\n").unwrap();
        fs::write(root.join("empty"), "").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["a.txt"])).unwrap(),
            0
        );

        let list_arg = format!("--pathspec-from-file={}", root.join("list").display());
        let empty_arg = format!("--pathspec-from-file={}", root.join("empty").display());

        let err = cmd_commit(&opts, &v(&[&list_arg, "--interactive", "-m", "x"])).unwrap_err();
        assert!(err
            .message
            .contains("options '--pathspec-from-file' and '--interactive/--patch' cannot be used together"));

        let err = cmd_commit(&opts, &v(&[&list_arg, "--patch", "-m", "x"])).unwrap_err();
        assert!(err
            .message
            .contains("options '--pathspec-from-file' and '--interactive/--patch' cannot be used together"));

        let err = cmd_commit(&opts, &v(&[&list_arg, "--all", "-m", "x"])).unwrap_err();
        assert!(err
            .message
            .contains("options '--pathspec-from-file' and '-a' cannot be used together"));

        let err = cmd_commit(&opts, &v(&[&list_arg, "-m", "x", "--", "a.txt"])).unwrap_err();
        assert!(err
            .message
            .contains("'--pathspec-from-file' and pathspec arguments cannot be used together"));

        let err = cmd_commit(&opts, &v(&["--pathspec-file-nul", "-m", "x"])).unwrap_err();
        assert!(err
            .message
            .contains("the option '--pathspec-file-nul' requires '--pathspec-from-file'"));

        let err = cmd_commit(&opts, &v(&[&empty_arg, "--include", "-m", "x"])).unwrap_err();
        assert!(err
            .message
            .contains("No paths with --include/--only does not make sense."));

        let err = cmd_commit(&opts, &v(&[&empty_arg, "--only", "-m", "x"])).unwrap_err();
        assert!(err
            .message
            .contains("No paths with --include/--only does not make sense."));

        let _ = fs::remove_dir_all(&root);
    }
}
