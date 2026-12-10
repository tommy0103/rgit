//! `git commit` subcommand implementation (extracted from `cmd/worktree.rs`).
//!
//! - Message assembly/cleanup lives in [`assemble_commit_message`] and
//!   [`clean_commit_message_bytes`]; `COMMIT_EDITMSG` templates are rendered by
//!   [`build_commit_editmsg`] (status hints suppressed, Git's cleanup-specific header wording).
//! - Editors are launched exclusively through [`crate::cmd::exec`] (`resolve_editor` /
//!   `launch_editor`), then `COMMIT_EDITMSG` is re-read. A nested commit that moves `HEAD`
//!   aborts the outer commit with Git's `cannot lock ref 'HEAD'` failure instead of clobbering it.
//! - `--interactive` runs a local `add -i` loop over an in-memory index only; `.git/index` is
//!   written exclusively on a successful commit, so message/editor aborts leave it untouched.

use crate::cli_util::{
    abbrev_oid, adjust_shared_perm_repo, apply_clean_filter_repo, build_pathspec,
    config_has_clean_filter, emit_odb_permission_denied, freshen_object, freshen_tree_objects,
    is_odb_permission_denied_idx, is_odb_permission_denied_odb, load_worktree_attrs_for_filter,
    parse_git_date_now, peel_to_commit, peel_to_tree, resolve_rev, CliError, IdentResolver,
};
use crate::cmd::status::{
    apply_staged_renames_and_copies, parse_untracked_mode, resolve_status_rename_config,
    write_status_long, write_status_short, StatusFormat,
};
use crate::cmd::trailer::{append_signoff_bytes, apply_trailers_with_runner, TrailerConfig};
use crate::cmd::worktree::{
    commit_subject, flatten_tree, is_missing_err, join_wt, normalize_pathspecs_for_repo,
    parse_pathspec_flag, read_head_commit_oid, read_or_empty_index, resolve_worktree_arg_path,
    write_index,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{
    status, EntryFlags, Index, IndexEntry, StatData, StatusEntry, StatusOptions, StatusReport,
    StatusState,
};
use rgit_object::{hash_object, sanitize_ident_field, Commit, ObjectId, ObjectKind, Signature};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, Head, IgnoreStack, Pathspec, RefName};
use rgit_revwalk_diff::pretty::format_timestamp;
use rgit_revwalk_diff::{diff_trees, format_rename_path, format_shortstat, DiffOptions, DiffStatus};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CleanupMode {
    Default,
    Strip,
    Whitespace,
    Verbatim,
    Scissors,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum FixupMode {
    Fixup(String),
    Amend(String),
    Reword(String),
}

impl FixupMode {
    fn parse(raw: &str) -> Self {
        if let Some(rest) = raw.strip_prefix("amend:") {
            FixupMode::Amend(rest.to_string())
        } else if let Some(rest) = raw.strip_prefix("reword:") {
            FixupMode::Reword(rest.to_string())
        } else {
            FixupMode::Fixup(raw.to_string())
        }
    }

    fn is_reword(&self) -> bool {
        matches!(self, FixupMode::Reword(_))
    }

    fn is_amend(&self) -> bool {
        matches!(self, FixupMode::Amend(_))
    }

    fn is_amend_or_reword(&self) -> bool {
        matches!(self, FixupMode::Amend(_) | FixupMode::Reword(_))
    }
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
    let mut edit_flag: Option<bool> = None;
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
    let mut verify: Option<bool> = None;
    let mut template_arg: Option<String> = None;
    let mut quiet = false;
    let mut _verbose_count: usize = 0;
    let mut status_opt: Option<bool> = None;
    let mut untracked_opt: Option<Option<u8>> = None;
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
            s if s.starts_with("-c") && s.len() > 2 => {
                reedit_commit = Some(s[2..].to_string());
            }
            "--amend" => amend = true,
            "-a" | "--all" => all_tracked = true,
            "--interactive" => interactive = true,
            "-p" | "--patch" => patch = true,
            "-s" | "--signoff" => signoff = true,
            "--no-signoff" => signoff = false,
            "--allow-empty" => allow_empty = true,
            "--allow-empty-message" => allow_empty_message = true,
            "--no-edit" => edit_flag = Some(false),
            "-e" | "--edit" => edit_flag = Some(true),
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
            "--status" => status_opt = Some(true),
            "--no-status" => status_opt = Some(false),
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
            s if s.starts_with("-t") && s.len() > 2 => {
                template_arg = Some(s[2..].to_string());
            }
            "-q" | "--quiet" => quiet = true,
            "-v" | "--verbose" => _verbose_count += 1,
            "-n" | "--no-verify" => verify = Some(false),
            "--verify" => verify = Some(true),
            "--no-post-rewrite" | "--no-gpg-sign" => {}
            "-u" | "--untracked-files" => untracked_opt = Some(Some(1)),
            s if s.starts_with("--untracked-files=") => {
                untracked_opt = Some(parse_untracked_mode(&s["--untracked-files=".len()..])?);
            }
            s if s.starts_with("-u") && s.len() > 2 => {
                untracked_opt = Some(parse_untracked_mode(&s[2..])?);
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
                        'v' => _verbose_count += 1,
                        'n' => verify = Some(false),
                        'e' => edit_flag = Some(true),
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
                        'C' => {
                            let rest: String = chars[j + 1..].iter().collect();
                            if !rest.is_empty() {
                                reuse_commit = Some(rest);
                            } else {
                                let c = args.get(i + 1).ok_or_else(|| {
                                    CliError::usage("switch 'C' requires a value")
                                })?;
                                reuse_commit = Some(c.clone());
                                i += 1;
                            }
                            break;
                        }
                        'c' => {
                            let rest: String = chars[j + 1..].iter().collect();
                            if !rest.is_empty() {
                                reedit_commit = Some(rest);
                            } else {
                                let c = args.get(i + 1).ok_or_else(|| {
                                    CliError::usage("switch 'c' requires a value")
                                })?;
                                reedit_commit = Some(c.clone());
                                i += 1;
                            }
                            break;
                        }
                        't' => {
                            let rest: String = chars[j + 1..].iter().collect();
                            if !rest.is_empty() {
                                template_arg = Some(rest);
                            } else {
                                let t = args.get(i + 1).ok_or_else(|| {
                                    CliError::usage("switch 't' requires a value")
                                })?;
                                template_arg = Some(t.clone());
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

    let fixup_mode = fixup_arg.as_deref().map(FixupMode::parse);

    // Validate option combinations (matching Git 2.39.5 `parse_and_validate_options`).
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

    // `--fixup` option incompatibilities (`t7500` #31, #32, #36..#42, #50).
    if let Some(ref fm) = fixup_mode {
        if file_arg.is_some() {
            return Err(CliError::fatal(
                "options '-F' and '--fixup' cannot be used together",
            ));
        }
        if reuse_commit.is_some() {
            return Err(CliError::fatal(
                "options '-C' and '--fixup' cannot be used together",
            ));
        }
        if reedit_commit.is_some() {
            return Err(CliError::fatal(
                "options '-c' and '--fixup' cannot be used together",
            ));
        }
        if squash_arg.is_some() {
            return Err(CliError::fatal(
                "options '--squash' and '--fixup' cannot be used together",
            ));
        }
        if fm.is_reword() {
            if !messages.is_empty() {
                return Err(CliError::fatal(
                    "options '-m' and '--fixup:reword' cannot be used together",
                ));
            }
            if all_tracked || include_paths || only_paths || interactive || patch {
                return Err(CliError::fatal(
                    "reword option of '--fixup' and '--patch/--interactive/--all/--include/--only' cannot be used together",
                ));
            }
            if !positionals.is_empty() {
                return Err(CliError::fatal(format!(
                    "reword option of '--fixup' and path '{}' cannot be used together",
                    positionals[0]
                )));
            }
        } else if fm.is_amend() && !messages.is_empty() {
            return Err(CliError::fatal(
                "options '-m' and '--fixup:amend' cannot be used together",
            ));
        }
    }

    // Mutual exclusion among `-m`, `-F`, `-C`, `-c` (`t7501` #4, #5, #35).
    {
        let msg_sources = usize::from(!messages.is_empty())
            + usize::from(file_arg.is_some())
            + usize::from(reuse_commit.is_some())
            + usize::from(reedit_commit.is_some());
        if msg_sources > 1 {
            if !messages.is_empty() && file_arg.is_some() {
                return Err(CliError::fatal(
                    "options '-m' and '-F' cannot be used together",
                ));
            }
            if !messages.is_empty() && reuse_commit.is_some() {
                return Err(CliError::fatal(
                    "options '-m' and '-C' cannot be used together",
                ));
            }
            if !messages.is_empty() && reedit_commit.is_some() {
                return Err(CliError::fatal(
                    "options '-m' and '-c' cannot be used together",
                ));
            }
            return Err(CliError::fatal(
                "Only one of -c/-C/-F/--fixup can be used.",
            ));
        }
    }

    let repo = Repo::open(opts)?;
    let wt = repo.work_tree()?.to_path_buf();
    let gd = repo.paths().git_dir().to_path_buf();

    // Validate cleanup mode early (matches `t7502.38, .39`).
    let cleanup_mode = resolve_cleanup_mode(repo.config(), cleanup_arg.as_deref())?;

    let mut real_index = read_or_empty_index(&repo)?;

    // Check unmerged index entries (allow `--dry-run` to print conflict status and exit 1,
    // and allow `-a`/`--all` to stage resolved worktree files / remove deleted paths first).
    if real_index.has_conflicts() && !dry_run && !all_tracked {
        return Err(CliError::fatal(
            "Committing is not possible because you have unmerged files.\nhint: Fix them up in the work tree, and then use 'git add/rm <file>'\nhint: as appropriate to mark resolution and make a commit.",
        ));
    }

    // `commit --interactive` runs `add -i` against the in-memory index. The on-disk index is only
    // written if the commit succeeds, so an editor/message abort leaves it untouched (`t7501.41`).
    if interactive && !dry_run {
        run_interactive_add(&repo, &wt, &mut real_index)?;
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

    let fixup_is_reword = fixup_mode.as_ref().map_or(false, FixupMode::is_reword);
    let fixup_is_amend = fixup_mode.as_ref().map_or(false, FixupMode::is_amend);
    if fixup_is_reword && has_pathspecs {
        return Err(CliError::fatal(
            "reword option of '--fixup' and '--pathspec-from-file' cannot be used together",
        ));
    }

    // `--only` without pathspecs is allowed with `--amend`, `--allow-empty`, or `--fixup=amend:`
    // (`t7501` #26, #27; `t7500` #29). `--include` without pathspecs is always rejected.
    let only_without_paths_allowed = amend || allow_empty || fixup_is_amend;
    if include_paths && !has_pathspecs {
        return Err(CliError::fatal(
            "No paths with --include/--only does not make sense.",
        ));
    }
    if only_paths && !has_pathspecs && !only_without_paths_allowed {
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

    // Whether we ignore all staged changes and commit strictly HEAD's tree:
    // `--amend --only`, `--allow-empty --only`, `--fixup=amend: --only` (no paths), or `--fixup=reword:`.
    let ignore_staged_only = (only_paths && !has_pathspecs) || fixup_is_reword;

    // Determine commit index (real_index, HEAD-tree-only index, or temporary index for `-o` partial commit).
    let mut commit_index = if ignore_staged_only {
        build_index_from_head_tree(repo.odb(), head_commit.as_ref())?
    } else if all_tracked {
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
        // Match pathspecs against BOTH real_index entries AND HEAD tree entries
        // so already-removed paths (`git rm` / `git rm --cached`) are found (`t7501.8,44,45`, `t7502.8`).
        let mut matched_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
        for e in real_index.entries() {
            if e.stage() == 0 && ps.matches(e.path(), false) {
                matched_paths.insert(e.path().to_vec());
            }
        }
        let head_flat = if let Some(ref hc) = head_commit {
            flatten_tree(repo.odb(), hc.tree())?
        } else {
            std::collections::BTreeMap::new()
        };
        for path in head_flat.keys() {
            if ps.matches(path, false) {
                matched_paths.insert(path.clone());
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
                stage_or_remove_single_path(&repo, &wt, &mut idx, rel, dry_run)?;
            }
            if !dry_run {
                real_index = idx.clone();
            }
            idx
        } else {
            // `--only` (default for `git commit <paths>...`): start temp index from HEAD tree.
            let mut temp_idx = Index::new();
            for (path, (mode, oid)) in head_flat {
                temp_idx.insert(IndexEntry::new(
                    StatData::default(),
                    mode,
                    oid,
                    0,
                    path,
                    EntryFlags::new(),
                ));
            }
            for rel in &matched_paths {
                if real_index
                    .get(rel, 0)
                    .map_or(false, |e| e.flags().skip_worktree())
                {
                    continue;
                }
                stage_or_remove_single_path(&repo, &wt, &mut temp_idx, rel, dry_run)?;
                if !dry_run {
                    stage_or_remove_single_path(&repo, &wt, &mut real_index, rel, false)?;
                }
            }
            temp_idx
        }
    } else {
        real_index.clone()
    };

    if commit_index.has_conflicts() && !dry_run {
        return Err(CliError::fatal(
            "Committing is not possible because you have unmerged files.\nhint: Fix them up in the work tree, and then use 'git add/rm <file>'\nhint: as appropriate to mark resolution and make a commit.",
        ));
    }

    // Determine parents, deduplicating redundant merge parents (`t7502.55`).
    let mut parents: Vec<ObjectId> = if amend {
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
    {
        let mut seen = BTreeSet::new();
        parents.retain(|p| seen.insert(*p));
    }

    // Baseline tree for empty-commit detection.
    let compare_tree_oid: Option<ObjectId> = if amend {
        parents
            .first()
            .and_then(|p| peel_to_tree(repo.odb(), p).ok())
    } else {
        head_commit.as_ref().map(|c| *c.tree())
    };

    let allow_empty_tree = allow_empty
        || in_merge
        || parents.len() > 1
        || fixup_is_reword
        || (fixup_is_amend && only_paths && !has_pathspecs);

    // Dry-run mode: show status of what would be committed and exit 0 if committable, 1 otherwise.
    if dry_run {
        let fmt = dry_format.unwrap_or(StatusFormat::Long);
        let effective_show_branch = show_branch || fmt == StatusFormat::Long;
        let (detect_renames, detect_copies, rename_threshold) =
            resolve_status_rename_config(repo.config());
        let dry_untracked = untracked_opt.unwrap_or(Some(0));
        let st_opts = StatusOptions {
            untracked: dry_untracked,
            show_ignored: false,
            detect_renames: detect_renames && !detect_copies,
            rename_threshold,
            pathspec: None,
            may_write_index: false,
            show_branch: effective_show_branch,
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
        let mut out = io::BufWriter::new(io::stdout().lock());
        match fmt {
            StatusFormat::PorcelainV1 => {
                out.write_all(&report.format_porcelain(effective_show_branch, nul_terminated))?;
            }
            StatusFormat::Short => {
                write_status_short(&mut out, &repo, &report, effective_show_branch, nul_terminated, true)?;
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
        let committable = !has_conflicts && (has_staged || allow_empty_tree);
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
    if is_empty_change && !allow_empty_tree {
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
    let committer_is_automatic = is_committer_automatic(repo.config());

    let reuse_ref = reuse_commit.as_deref().or(reedit_commit.as_deref());
    let reused_commit_pair: Option<(ObjectId, Commit)> = match reuse_ref {
        Some(spec) => {
            let oid = resolve_rev(&repo, spec)?;
            let cid = peel_to_commit(repo.odb(), &oid)?;
            let obj = repo
                .odb()
                .read(&cid)?
                .ok_or_else(|| CliError::fatal(format!("missing commit {}", cid)))?;
            Some((cid, Commit::parse(obj.data())?))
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

    let base_reused_author: Option<Signature> = if reset_author {
        None
    } else if let Some((_, ref rc)) = reused_commit_pair {
        Some(rc.author().clone())
    } else if amend {
        head_commit.as_ref().map(|hc| hc.author().clone())
    } else {
        cherry_pick_commit.as_ref().map(|cpc| cpc.author().clone())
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
        let parsed = resolve_commit_ident(
            &repo,
            &resolver,
            true,
            Some(&resolved_auth),
            date_override.as_deref(),
        )?;
        // When amending / reusing a commit with `--author` and NO `--date` / `--reset-author`,
        // preserve the reused commit's author timestamp (`t7501` #46, #58).
        if date_override.is_none() {
            if let Some(ref base) = base_reused_author {
                Signature::new(
                    parsed.name().to_string(),
                    parsed.email().to_string(),
                    base.when().clone(),
                )
            } else {
                parsed
            }
        } else {
            parsed
        }
    } else if reset_author {
        resolve_commit_ident(&repo, &resolver, true, None, date_override.as_deref())?
    } else if let Some(ref base) = base_reused_author {
        validate_reused_author(base)?;
        if let Some(ref d) = date_override {
            let when = parse_git_date_now(d)?;
            Signature::new(base.name().to_string(), base.email().to_string(), when)
        } else {
            base.clone()
        }
    } else {
        resolve_commit_ident(&repo, &resolver, true, None, date_override.as_deref())?
    };

    // Determine whether we are entering the editor path (for cleanup default, COMMIT_EDITMSG hints, etc.).
    let has_non_editor_source = !messages.is_empty()
        || file_arg.is_some()
        || reuse_commit.is_some()
        || matches!(fixup_mode, Some(FixupMode::Fixup(_)));
    let use_editor = match edit_flag {
        Some(true) => true,
        Some(false) => false,
        None => !has_non_editor_source,
    };
    let no_verify = verify == Some(false);
    let hook_env = [
        ("GIT_AUTHOR_NAME", author.name().to_string()),
        ("GIT_AUTHOR_EMAIL", author.email().to_string()),
    ];

    // `pre-commit` runs before the message/editor path and is the only commit hook that
    // `--no-verify` disables besides `commit-msg`.
    crate::cmd::exec::run_pre_commit_hook(&repo, no_verify, use_editor, &hook_env)?;

    // Assemble raw commit message bytes (preserving non-UTF-8 bytes verbatim).
    let assembled = assemble_commit_message(
        &repo,
        &messages,
        file_arg.as_deref(),
        reused_commit_pair.as_ref(),
        fixup_mode.as_ref(),
        squash_arg.as_deref(),
        template_arg.as_deref(),
        amend,
        head_commit.as_ref(),
        &merge_msg_path,
        &squash_msg_path,
        cherry_pick_commit.as_ref(),
    )?;

    let effective_cleanup = match cleanup_mode {
        CleanupMode::Default => {
            if use_editor {
                CleanupMode::Strip
            } else {
                CleanupMode::Whitespace
            }
        }
        other => other,
    };

    let comment_char = resolve_comment_char(
        repo.config(),
        &assembled.raw_bytes,
        use_editor || matches!(effective_cleanup, CleanupMode::Strip | CleanupMode::Scissors),
    )?;

    let trailer_cfg = TrailerConfig::from_config(repo.config());

    let mut msg_bytes = assembled.raw_bytes;
    let initial_was_empty = msg_bytes
        .iter()
        .all(|b| b.is_ascii_whitespace());

    // Trim leading/trailing blank lines on initial `-F`/`-m` buffer when entering editor mode
    // (non-verbatim), matching `t7502.36/.37` (`COMMIT_EDITMSG` starts with `sample\n\n# Please...`).
    if use_editor && effective_cleanup != CleanupMode::Verbatim && !initial_was_empty && assembled.template_bytes.is_none() {
        if effective_cleanup == CleanupMode::Scissors {
            // Preserve content before scissors verbatim for editor; scissors cleanup runs after.
        } else if file_arg.is_some() || !messages.is_empty() {
            msg_bytes = trim_surrounding_blank_lines(&msg_bytes);
        }
    }

    // 1. Apply `-s` / `--signoff` BEFORE `--trailer` (matching Git's `builtin/commit.c` and `t7502.10`).
    let signoff_on_empty_editor = signoff && use_editor && initial_was_empty;
    if signoff {
        let sob = format!("Signed-off-by: {} <{}>", committer.name(), committer.email());
        msg_bytes = append_signoff_bytes(&msg_bytes, &sob, &trailer_cfg, signoff_on_empty_editor);
    }

    // 2. Apply `--trailer` entries in order (`t7502` #10..#24). Configured
    //    `trailer.<token>.command`/`.cmd` rules run through the single exec facade.
    if !trailers.is_empty() {
        msg_bytes = apply_trailers_with_runner(
            &msg_bytes,
            &trailers,
            &trailer_cfg,
            &|command, value, pass_argument| {
                crate::cmd::exec::run_trailer_command(&repo, command, value, pass_argument)
            },
        );
    }

    // 3. Prepare and write `.git/COMMIT_EDITMSG`.
    let mut editmsg_bytes = if use_editor {
        let show_status = status_opt.unwrap_or_else(|| {
            repo.config()
                .get_bool("commit.status")
                .and_then(|r| r.ok())
                .unwrap_or(true)
        });
        build_commit_editmsg(
            &repo,
            &mut commit_index,
            &ignore,
            &msg_bytes,
            comment_char,
            effective_cleanup,
            allow_empty_message,
            &author,
            &committer,
            date_override.is_some(),
            committer_is_automatic,
            show_status,
            untracked_opt,
            amend,
            compare_tree_oid,
        )
    } else {
        msg_bytes.clone()
    };
    let editmsg_path = gd.join("COMMIT_EDITMSG");
    let _ = fs::write(&editmsg_path, &editmsg_bytes);

    // 3a. `prepare-commit-msg <file> <source> [<commit>]` sees the message before the editor
    //     and is not suppressed by `--no-verify`. Re-read the file because the hook may edit it.
    let (prepare_source, prepare_detail) = prepare_commit_msg_source(
        &repo,
        amend,
        head_commit_oid,
        reused_commit_pair.as_ref(),
        !messages.is_empty() || file_arg.is_some(),
        template_arg.is_some(),
        fixup_mode.is_some() || squash_arg.is_some(),
    );
    crate::cmd::exec::run_prepare_commit_msg_hook(
        &repo,
        &editmsg_path,
        prepare_source,
        prepare_detail.as_deref(),
        use_editor,
        &hook_env,
    )?;

    // 3b. Launch the configured message editor (Git's `launch_editor()`) and re-read the edited
    //     buffer. `GIT_EDITOR` / `core.editor` / `VISUAL` / `EDITOR` precedence matches `git var`.
    if use_editor {
        let editor = crate::cmd::exec::resolve_editor(repo.config())?;
        crate::cmd::exec::launch_editor(&editor, &editmsg_path, Some(&repo), None)?;

        // A nested `git commit` from the editor moves HEAD. Refuse to clobber its commit with
        // the stale parents/index captured before the editor ran (`t7516.1/.2`).
        let head_after_editor = read_head_commit_oid(&repo)?;
        if head_after_editor != head_commit_oid {
            let expected = head_commit_oid
                .map(|oid| oid.to_hex())
                .unwrap_or_else(|| "(unborn)".to_string());
            let actual = head_after_editor
                .map(|oid| oid.to_hex())
                .unwrap_or_else(|| "(unborn)".to_string());
            return Err(CliError::fatal(format!(
                "cannot lock ref 'HEAD': is at {} but expected {}",
                actual, expected
            )));
        }
    }

    // 3c. `commit-msg <file>` runs on the editor buffer (before cleanup), may edit it in place,
    //     and is disabled by `--no-verify`. Re-read so its edits become the final message.
    crate::cmd::exec::run_commit_msg_hook(
        &repo,
        &editmsg_path,
        no_verify,
        use_editor,
        &hook_env,
    )?;
    editmsg_bytes = fs::read(&editmsg_path).map_err(CliError::from)?;

    // 4. Clean commit message (`COMMIT_EDITMSG` buffer; comments/scissors are stripped back down
    //    to the final commit message).
    let final_msg_bytes = clean_commit_message_bytes(&editmsg_bytes, effective_cleanup, comment_char);

    // 5. Reject unedited template (`t7500.4`, `t7500.5`, `t7501.23`) unless `--allow-empty-message`
    //    or `--cleanup=verbatim` (`t7502.29`).
    if let Some(ref tmpl_bytes) = assembled.template_bytes {
        if !allow_empty_message && effective_cleanup != CleanupMode::Verbatim {
            let cleaned_tmpl = clean_commit_message_bytes(tmpl_bytes, effective_cleanup, comment_char);
            if template_is_untouched(&final_msg_bytes, &cleaned_tmpl) {
                return Err(CliError::fail(
                    "Aborting commit; you did not edit the message.",
                ));
            }
        }
    }

    // 6. Reject empty commit message (`t7500.6,22`, `t7501.21`) or empty `amend!` body (`t7500.34`).
    if !allow_empty_message {
        if message_is_empty_bytes(&final_msg_bytes) {
            return Err(CliError::bare(
                1,
                "Aborting commit due to empty commit message.",
            ));
        }
        if fixup_mode.as_ref().map_or(false, FixupMode::is_amend_or_reword)
            && !has_non_empty_body_after_subject(&final_msg_bytes)
        {
            return Err(CliError::bare(
                1,
                "Aborting commit due to empty commit message body.",
            ));
        }
    }

    // 7. Build optional `encoding` header from `i18n.commitEncoding`.
    let mut extra_headers: Vec<(String, String)> = Vec::new();
    if let Some(enc) = repo.config().get("i18n.commitencoding") {
        let enc_trimmed = enc.trim();
        if !enc_trimmed.is_empty()
            && !enc_trimmed.eq_ignore_ascii_case("utf-8")
            && !enc_trimmed.eq_ignore_ascii_case("utf8")
        {
            extra_headers.push(("encoding".to_string(), enc_trimmed.to_string()));
        }
    }

    // 8. Serialize & write commit object (preserving raw non-UTF-8 message bytes verbatim).
    let raw_commit_payload = serialize_commit_raw(
        &new_tree_oid,
        &parents,
        &author,
        &committer,
        &extra_headers,
        &final_msg_bytes,
    );
    let new_commit_oid = match repo.odb().write(ObjectKind::Commit, &raw_commit_payload) {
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

    // Save index (with updated CACHE_TREE when committing full real index; leave real_index untouched
    // for `ignore_staged_only` commits like `--amend --only` / `--allow-empty --only` / `--fixup=reword:`).
    if !ignore_staged_only {
        if !has_pathspecs || include_paths {
            write_index(&repo, &mut commit_index)?;
        } else {
            write_index(&repo, &mut real_index)?;
        }
    }

    // Update HEAD (following symref if attached, or direct if detached) + reflog.
    let subject = subject_from_bytes(&final_msg_bytes);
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
            &committer,
            &reflog_msg,
        )?;
    }
    if target_ref_name != "HEAD" && log_target {
        repo.refs().append_reflog(
            &target_ref_name,
            &old_oid,
            &new_commit_oid,
            &committer,
            &reflog_msg,
        )?;
    }

    // `post-commit` runs after HEAD and the worktree/index state are final; like Git, its exit
    // status cannot change the successful commit.
    crate::cmd::exec::run_post_commit_hook(&repo, use_editor, &hook_env);

    // Copy notes when amending if `notes.rewrite.amend` / `notes.rewriteRef` are configured (`t7501.65`).
    if amend {
        if let Some(prev_oid) = head_commit_oid {
            crate::cmd::odb::copy_notes_on_rewrite(&repo, "amend", &prev_oid, &new_commit_oid)?;
        }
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
        if author.name() != committer.name() || author.email() != committer.email() {
            println!(" Author: {} <{}>", author.name(), author.email());
        }
        if date_override.is_some() {
            if let Ok(date_str) = format_timestamp(author.when(), "default", None) {
                println!(" Date: {}", date_str);
            }
        }
        print_commit_summary_changes(&repo, compare_tree_oid.as_ref(), &new_tree_oid)?;
    }

    Ok(0)
}

/// Git's `prepare-commit-msg` source argument and optional commit detail.
///
/// Priority matches `builtin/commit.c`: an explicit reuse/amend source (`commit <oid>`), then
/// merge/squash state, then an explicit or configured template, then `-m`/`-F` (`message`),
/// and finally no second argument when only the editor supplies the message.
fn prepare_commit_msg_source(
    repo: &Repo,
    amend: bool,
    head_commit_oid: Option<ObjectId>,
    reused: Option<&(ObjectId, Commit)>,
    has_explicit_message: bool,
    has_template_arg: bool,
    has_internal_message: bool,
) -> (Option<&'static str>, Option<String>) {
    if let Some((cid, _)) = reused {
        return (Some("commit"), Some(cid.to_hex()));
    }
    if amend {
        return (Some("commit"), head_commit_oid.map(|oid| oid.to_hex()));
    }
    let gd = repo.paths().git_dir();
    if gd.join("MERGE_MSG").exists() || gd.join("MERGE_HEAD").exists() {
        return (Some("merge"), None);
    }
    if gd.join("SQUASH_MSG").exists() {
        return (Some("squash"), None);
    }
    if has_template_arg || repo.config().get("commit.template").is_some() {
        return (Some("template"), None);
    }
    if has_explicit_message || has_internal_message {
        return (Some("message"), None);
    }
    (None, None)
}

fn build_index_from_head_tree(odb: &Odb, head_commit: Option<&Commit>) -> Result<Index, CliError> {
    let mut temp_idx = Index::new();
    if let Some(hc) = head_commit {
        let flat = flatten_tree(odb, hc.tree())?;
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
    Ok(temp_idx)
}

fn is_committer_automatic(config: &Config) -> bool {
    let explicit_name = std::env::var("GIT_COMMITTER_NAME")
        .ok()
        .filter(|s| !s.is_empty())
        .is_some()
        || config.get("committer.name").is_some()
        || config.get("user.name").is_some();
    let explicit_email = std::env::var("GIT_COMMITTER_EMAIL")
        .ok()
        .filter(|s| !s.is_empty())
        .is_some()
        || config.get("committer.email").is_some()
        || config.get("user.email").is_some()
        || std::env::var("EMAIL").ok().filter(|s| !s.is_empty()).is_some();
    !explicit_name || !explicit_email
}

pub(crate) fn resolve_comment_char(
    config: &Config,
    msg_bytes: &[u8],
    need_selection: bool,
) -> Result<u8, CliError> {
    let raw = config.get("core.commentchar").unwrap_or_else(|| "#".into());
    if raw.eq_ignore_ascii_case("auto") {
        if !need_selection {
            return Ok(b'#');
        }
        const CANDIDATES: &[u8] = b"#;@!$%^&|:";
        for &cand in CANDIDATES {
            let used = msg_bytes.split(|&b| b == b'\n').any(|line| {
                line.first().copied() == Some(cand)
            });
            if !used {
                return Ok(cand);
            }
        }
        return Err(CliError::fatal(
            "unable to select a comment character that is not used in the current commit message",
        ));
    }
    Ok(raw.bytes().next().unwrap_or(b'#'))
}

#[allow(clippy::too_many_arguments)]
fn build_commit_editmsg(
    repo: &Repo,
    commit_index: &mut Index,
    ignore: &IgnoreStack,
    msg_bytes: &[u8],
    comment_char: u8,
    effective_cleanup: CleanupMode,
    allow_empty_message: bool,
    author: &Signature,
    committer: &Signature,
    explicit_date: bool,
    committer_is_automatic: bool,
    show_status: bool,
    untracked_opt: Option<Option<u8>>,
    amend: bool,
    compare_tree_oid: Option<ObjectId>,
) -> Vec<u8> {
    let c = comment_char as char;
    let mut out = msg_bytes.to_vec();
    if !out.is_empty() && !out.ends_with(b"\n") {
        out.push(b'\n');
    }

    // A commit template (help header + status) is only written when status is enabled;
    // `--no-status` leaves the editor buffer as the bare message (`t7502.41/.42`).
    if show_status {
        out.push(b'\n');

        if effective_cleanup == CleanupMode::Scissors {
            let _ = writeln!(out, "{} ------------------------ >8 ------------------------", c);
            let _ = writeln!(out, "{} Do not modify or remove the line above.", c);
            let _ = writeln!(out, "{} Everything below it will be ignored.", c);
        } else {
            let _ = writeln!(
                out,
                "{} Please enter the commit message for your changes. Lines starting",
                c
            );
            if matches!(effective_cleanup, CleanupMode::Whitespace | CleanupMode::Verbatim) {
                let _ = writeln!(
                    out,
                    "{} with '{}' will be kept; you may remove them yourself if you want to.",
                    c, c
                );
                if !allow_empty_message {
                    let _ = writeln!(out, "{} An empty message aborts the commit.", c);
                }
            } else if allow_empty_message {
                let _ = writeln!(out, "{} with '{}' will be ignored.", c, c);
            } else {
                let _ = writeln!(
                    out,
                    "{} with '{}' will be ignored, and an empty message aborts the commit.",
                    c, c
                );
            }
        }

        let show_author = author.name() != committer.name() || author.email() != committer.email();
        if show_author || explicit_date || committer_is_automatic {
            let _ = writeln!(out, "{}", c);
            if show_author {
                let _ = writeln!(out, "{} Author:    {} <{}>", c, author.name(), author.email());
            }
            if explicit_date {
                if let Ok(date_str) = format_timestamp(author.when(), "default", None) {
                    let _ = writeln!(out, "{} Date:      {}", c, date_str);
                }
            }
            if committer_is_automatic {
                let _ = writeln!(
                    out,
                    "{} Committer: {} <{}>",
                    c,
                    committer.name(),
                    committer.email()
                );
            }
        }

        let _ = writeln!(out, "{}", c);
        let (detect_renames, detect_copies, rename_threshold) =
            resolve_status_rename_config(repo.config());
        let st_untracked = untracked_opt.unwrap_or(Some(0));
        let st_opts = StatusOptions {
            untracked: st_untracked,
            show_ignored: false,
            detect_renames: detect_renames && !detect_copies,
            rename_threshold,
            pathspec: None,
            may_write_index: false,
            show_branch: true,
            submodule_summary: false,
        };
        if let Ok(mut report) = status(
            repo.paths(),
            repo.odb(),
            repo.refs(),
            commit_index,
            ignore,
            &st_opts,
        ) {
            if amend {
                override_staged_status_against_tree(repo, commit_index, compare_tree_oid, &mut report);
            }
            if detect_copies {
                let _ = apply_staged_renames_and_copies(
                    repo,
                    commit_index,
                    &mut report,
                    rename_threshold,
                );
            }
            let mut status_buf = Vec::new();
            if write_status_long(&mut status_buf, repo, &report, false, true, st_untracked).is_ok() {
                let mut lines: Vec<Vec<u8>> = status_buf
                    .split(|&b| b == b'\n')
                    .map(|line| {
                        // Commit templates suppress status advice hints (`wt-status.c` uses
                        // `s->hints = 0` for `git commit`), unlike plain `git status`.
                        let mut line = line.to_vec();
                        for suffix in [
                            b" (use -u option to show untracked files)".as_slice(),
                            b" (use -u to show untracked files)".as_slice(),
                        ] {
                            if line.ends_with(suffix) {
                                line.truncate(line.len() - suffix.len());
                                break;
                            }
                        }
                        line
                    })
                    .collect();
                if lines.last().is_some_and(|l| l.is_empty()) {
                    lines.pop();
                }
                // Git omits the blank line between the branch header and the first status
                // section in a commit template (there is no "Initial commit" separator).
                let mut filtered: Vec<Vec<u8>> = Vec::with_capacity(lines.len());
                for (idx, line) in lines.iter().enumerate() {
                    if line.is_empty() {
                        let prev = filtered.iter().rev().find(|l| !l.is_empty());
                        let next = lines[idx + 1..].iter().find(|l| !l.is_empty());
                        let after_branch = prev.is_some_and(|p| {
                            p.starts_with(b"On branch ")
                                || p.starts_with(b"HEAD detached at ")
                                || p.as_slice() == b"Not currently on any branch."
                        });
                        let before_changes =
                            next.is_some_and(|n| n.starts_with(b"Changes to be committed:"));
                        if after_branch && before_changes {
                            continue;
                        }
                    }
                    filtered.push(line.clone());
                }
                for line in &filtered {
                    if line.is_empty() {
                        out.push(comment_char);
                        out.push(b'\n');
                    } else if line.starts_with(b"\t") {
                        out.push(comment_char);
                        out.extend_from_slice(line);
                        out.push(b'\n');
                    } else {
                        out.push(comment_char);
                        out.push(b' ');
                        out.extend_from_slice(line);
                        out.push(b'\n');
                    }
                }
            }
        }
    }

    out
}

/// Replaces the staged (`index_state`) column of `report` with a comparison against
/// `compare_tree_oid` (`HEAD^` or empty tree) when rendering `--amend` status comments.
fn override_staged_status_against_tree(
    repo: &Repo,
    commit_index: &Index,
    compare_tree_oid: Option<ObjectId>,
    report: &mut StatusReport,
) {
    let base_map: BTreeMap<Vec<u8>, (u32, ObjectId)> = match compare_tree_oid {
        Some(tid) => flatten_tree(repo.odb(), &tid).unwrap_or_default(),
        None => BTreeMap::new(),
    };
    let mut idx_map: BTreeMap<Vec<u8>, (u32, ObjectId)> = BTreeMap::new();
    for entry in commit_index.entries() {
        if entry.stage() == 0 && !entry.flags().intent_to_add() {
            idx_map.insert(entry.path().to_vec(), (entry.mode(), *entry.id()));
        }
    }

    let mut staged_states: BTreeMap<Vec<u8>, StatusState> = BTreeMap::new();
    for (path, &(idx_mode, idx_oid)) in &idx_map {
        match base_map.get(path) {
            None => {
                staged_states.insert(path.clone(), StatusState::Added);
            }
            Some(&(base_mode, base_oid)) => {
                if base_mode != idx_mode || base_oid != idx_oid {
                    let base_kind = base_mode & 0o170000;
                    let idx_kind = idx_mode & 0o170000;
                    let st = if base_kind != idx_kind {
                        StatusState::TypeChanged
                    } else {
                        StatusState::Modified
                    };
                    staged_states.insert(path.clone(), st);
                }
            }
        }
    }
    for path in base_map.keys() {
        if !idx_map.contains_key(path) {
            staged_states.insert(path.clone(), StatusState::Deleted);
        }
    }

    // Clear old staged states (from HEAD comparison) and apply new staged states (from HEAD^).
    let mut existing_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    for e in &mut report.entries {
        if e.is_unmerged() {
            existing_paths.insert(e.path.clone());
            continue;
        }
        e.orig_path = None;
        if let Some(new_st) = staged_states.remove(&e.path) {
            e.index_state = new_st;
        } else if e.index_state != StatusState::Untracked && e.index_state != StatusState::Ignored {
            e.index_state = StatusState::Unmodified;
        }
        existing_paths.insert(e.path.clone());
    }
    report.entries.retain(|e| {
        e.index_state != StatusState::Unmodified || e.worktree_state != StatusState::Unmodified
    });
    for (path, st) in staged_states {
        if !existing_paths.contains(&path) {
            report.entries.push(StatusEntry {
                path,
                orig_path: None,
                index_state: st,
                worktree_state: StatusState::Unmodified,
                is_dir: false,
            });
        }
    }
    report.entries.sort_by(|a, b| a.path.cmp(&b.path));
}

fn serialize_commit_raw(
    tree: &ObjectId,
    parents: &[ObjectId],
    author: &Signature,
    committer: &Signature,
    extra_headers: &[(String, String)],
    message_bytes: &[u8],
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"tree ");
    out.extend_from_slice(tree.to_hex().as_bytes());
    out.push(b'\n');
    for p in parents {
        out.extend_from_slice(b"parent ");
        out.extend_from_slice(p.to_hex().as_bytes());
        out.push(b'\n');
    }
    out.extend_from_slice(b"author ");
    out.extend_from_slice(&author.to_bytes());
    out.push(b'\n');
    out.extend_from_slice(b"committer ");
    out.extend_from_slice(&committer.to_bytes());
    out.push(b'\n');
    for (k, v) in extra_headers {
        out.extend_from_slice(k.as_bytes());
        if !v.is_empty() {
            out.push(b' ');
            for (idx, line) in v.split('\n').enumerate() {
                if idx > 0 {
                    out.push(b'\n');
                    out.push(b' ');
                }
                out.extend_from_slice(line.as_bytes());
            }
        }
        out.push(b'\n');
    }
    out.push(b'\n');
    out.extend_from_slice(message_bytes);
    out
}

fn subject_from_bytes(msg: &[u8]) -> String {
    let first_line = msg
        .split(|&b| b == b'\n')
        .next()
        .unwrap_or(&[]);
    let first_line = first_line.strip_suffix(b"\r").unwrap_or(first_line);
    String::from_utf8_lossy(first_line).into_owned()
}

fn trim_surrounding_blank_lines(raw: &[u8]) -> Vec<u8> {
    let lines: Vec<&[u8]> = raw
        .split(|&b| b == b'\n')
        .map(|l| l.strip_suffix(b"\r").unwrap_or(l))
        .collect();
    let mut start = 0usize;
    while start < lines.len() && lines[start].iter().all(|b| b.is_ascii_whitespace()) {
        start += 1;
    }
    let mut end = lines.len();
    while end > start && lines[end - 1].iter().all(|b| b.is_ascii_whitespace()) {
        end -= 1;
    }
    if start >= end {
        return Vec::new();
    }
    let mut out = Vec::new();
    for line in &lines[start..end] {
        out.extend_from_slice(line);
        out.push(b'\n');
    }
    out
}

fn strip_leading_amend_subject(msg: &[u8]) -> Vec<u8> {
    if !msg.starts_with(b"amend! ") {
        return msg.to_vec();
    }
    let Some(nl) = msg.iter().position(|&b| b == b'\n') else {
        return Vec::new();
    };
    let mut rest = &msg[nl + 1..];
    while let Some(next_nl) = rest.iter().position(|&b| b == b'\n') {
        let line = rest[..next_nl].strip_suffix(b"\r").unwrap_or(&rest[..next_nl]);
        if line.iter().all(|b| b.is_ascii_whitespace()) {
            rest = &rest[next_nl + 1..];
        } else {
            break;
        }
    }
    rest.to_vec()
}

/// Checks if a commit message is empty (all lines are blank/whitespace or `Signed-off-by:` lines,
/// matching Git's `builtin/commit.c` `rest_is_empty` / `t7501.21` / `t7500.6`).
fn message_is_empty_bytes(msg: &[u8]) -> bool {
    for line in msg.split(|&b| b == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.iter().all(|b| b.is_ascii_whitespace()) {
            continue;
        }
        if line.starts_with(b"Signed-off-by:") {
            continue;
        }
        return false;
    }
    true
}

/// Returns whether a `--fixup=amend:` / `--fixup=reword:` commit message has non-empty content
/// after its `amend! ...` subject line (`t7500.34`, `t7500.35`).
fn has_non_empty_body_after_subject(msg: &[u8]) -> bool {
    let Some(nl) = msg.iter().position(|&b| b == b'\n') else {
        return false;
    };
    !message_is_empty_bytes(&msg[nl + 1..])
}

/// Returns true if the cleaned message matches the cleaned template without any added content.
fn template_is_untouched(cleaned_msg: &[u8], cleaned_tmpl: &[u8]) -> bool {
    if cleaned_tmpl.is_empty() {
        return message_is_empty_bytes(cleaned_msg);
    }
    if let Some(rest) = cleaned_msg.strip_prefix(cleaned_tmpl) {
        return message_is_empty_bytes(rest);
    }
    false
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

/// Minimal `git add --interactive` loop used by `git commit --interactive`.
///
/// The menu and `u`/`*` selection flow match Git closely enough for scripted stdin; all edits
/// stay in the in-memory index, so an aborted commit never rewrites `.git/index`.
fn run_interactive_add(repo: &Repo, wt: &Path, index: &mut Index) -> Result<(), CliError> {
    let stdin = io::stdin();
    let mut input = stdin.lock();
    loop {
        print_interactive_menu();
        let Some(command) = read_interactive_line(&mut input)? else {
            println!("Bye.");
            return Ok(());
        };
        match command.trim() {
            "" => continue,
            "q" | "quit" | "7" => {
                println!("Bye.");
                return Ok(());
            }
            "s" | "status" | "1" => print_interactive_status(index),
            "u" | "update" | "2" => {
                let paths: Vec<Vec<u8>> = index
                    .entries()
                    .iter()
                    .filter(|e| e.stage() == 0)
                    .map(|e| e.path().to_vec())
                    .collect();
                print_interactive_update_list(&paths);
                print!("Update>> ");
                io::stdout().flush().ok();
                let Some(selection) = read_interactive_line(&mut input)? else {
                    println!();
                    println!("Bye.");
                    return Ok(());
                };
                let chosen = parse_interactive_selection(&selection, &paths);
                if chosen.is_empty() {
                    continue;
                }
                let all = chosen.len() == paths.len();
                let updated = if all {
                    crate::cmd::add::update_tracked_entries(repo, index, None, false, false, false)?
                        .affected
                        .len()
                } else {
                    let mut n = 0;
                    for rel in &chosen {
                        stage_or_remove_single_path(repo, wt, index, rel, false)?;
                        n += 1;
                    }
                    n
                };
                println!(
                    "updated {} path{}",
                    updated,
                    if updated == 1 { "" } else { "s" }
                );
            }
            "r" | "revert" | "3" | "a" | "add untracked" | "4" | "p" | "patch" | "5" | "d"
            | "diff" | "6" => {
                println!("Nothing to do.");
            }
            "h" | "help" | "?" | "8" => print_interactive_commands(),
            other => println!("Unknown command: {}", other),
        }
    }
}

fn print_interactive_menu() {
    println!();
    print_interactive_commands();
    print!("What now> ");
    io::stdout().flush().ok();
}

fn print_interactive_commands() {
    println!("*** Commands ***");
    println!("  1: [s]tatus\t  2: [u]pdate\t  3: [r]evert\t  4: [a]dd untracked");
    println!("  5: [p]atch\t  6: [d]iff\t  7: [q]uit\t  8: [h]elp");
}

fn print_interactive_status(index: &Index) {
    println!("           staged     unstaged path");
    let count = index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .count();
    if count == 0 {
        println!("*** No tracked files ***");
    }
}

fn print_interactive_update_list(paths: &[Vec<u8>]) {
    println!("           staged     unstaged path");
    for (i, path) in paths.iter().enumerate() {
        println!("  {}:        +0/-0      nothing {}", i + 1, String::from_utf8_lossy(path));
    }
}

fn read_interactive_line<R: BufRead>(input: &mut R) -> Result<Option<String>, CliError> {
    let mut buf = String::new();
    if input.read_line(&mut buf).map_err(CliError::from)? == 0 {
        Ok(None)
    } else {
        Ok(Some(buf.trim_end_matches(['\n', '\r']).to_string()))
    }
}

fn parse_interactive_selection(selection: &str, paths: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let selection = selection.trim();
    if selection == "*" {
        return paths.to_vec();
    }
    let mut picked = Vec::new();
    for token in selection.split_whitespace() {
        let token = token.trim_end_matches(',');
        if let Some((start, end)) = token.split_once('-') {
            if let (Ok(start), Ok(end)) = (start.parse::<usize>(), end.parse::<usize>()) {
                for n in start..=end {
                    if let Some(path) = paths.get(n.wrapping_sub(1)) {
                        if !picked.contains(path) {
                            picked.push(path.clone());
                        }
                    }
                }
            }
        } else if let Ok(n) = token.parse::<usize>() {
            if let Some(path) = paths.get(n.wrapping_sub(1)) {
                if !picked.contains(path) {
                    picked.push(path.clone());
                }
            }
        }
    }
    picked
}

fn stage_or_remove_single_path(
    repo: &Repo,
    wt: &Path,
    index: &mut Index,
    rel: &[u8],
    dry_run: bool,
) -> Result<(), CliError> {
    let odb = repo.odb();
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
                let mut raw = fs::read(&fs_path)?;
                if config_has_clean_filter(repo.config()) {
                    let attrs = load_worktree_attrs_for_filter(repo);
                    if let Some(cleaned) =
                        apply_clean_filter_repo(repo, Some(&attrs), rel, &raw)
                    {
                        raw = cleaned;
                    }
                }
                (mode, raw)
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

struct AssembledMessage {
    raw_bytes: Vec<u8>,
    template_bytes: Option<Vec<u8>>,
}

#[allow(clippy::too_many_arguments)]
fn assemble_commit_message(
    repo: &Repo,
    messages: &[String],
    file_arg: Option<&str>,
    reused_commit: Option<&(ObjectId, Commit)>,
    fixup_mode: Option<&FixupMode>,
    squash_arg: Option<&str>,
    template_arg: Option<&str>,
    amend: bool,
    head_commit: Option<&Commit>,
    merge_msg_path: &Path,
    squash_msg_path: &Path,
    cherry_pick_commit: Option<&Commit>,
) -> Result<AssembledMessage, CliError> {
    let mut parts: Vec<Vec<u8>> = Vec::new();
    let mut template_bytes: Option<Vec<u8>> = None;

    if let Some(fm) = fixup_mode {
        match fm {
            FixupMode::Fixup(spec) => {
                let oid = resolve_rev(repo, spec)?;
                let cid = peel_to_commit(repo.odb(), &oid)?;
                let subj = commit_subject(repo.odb(), &cid);
                parts.push(format!("fixup! {}", subj).into_bytes());
            }
            FixupMode::Amend(spec) | FixupMode::Reword(spec) => {
                let oid = resolve_rev(repo, spec)?;
                let cid = peel_to_commit(repo.odb(), &oid)?;
                let obj = repo
                    .odb()
                    .read(&cid)?
                    .ok_or_else(|| CliError::fatal(format!("missing commit {}", cid)))?;
                let target = Commit::parse(obj.data())?;
                parts.push(format!("amend! {}", target.subject()).into_bytes());
                let body = strip_leading_amend_subject(target.message_bytes());
                if !body.is_empty() {
                    parts.push(body);
                }
            }
        }
    }

    let mut squash_consumed_reuse = false;
    if let Some(sq) = squash_arg {
        let oid = resolve_rev(repo, sq)?;
        let sq_cid = peel_to_commit(repo.odb(), &oid)?;
        // When `--squash <X>` and `-C`/`-c <Y>` point to the exact same commit, prepend
        // `"squash! "` to the commit's message directly without duplicating the subject (`t7500.47`).
        if let Some((rc_cid, rc)) = reused_commit {
            if *rc_cid == sq_cid {
                let mut combined = b"squash! ".to_vec();
                combined.extend_from_slice(rc.message_bytes());
                parts.push(combined);
                squash_consumed_reuse = true;
            }
        }
        if !squash_consumed_reuse {
            let subj = commit_subject(repo.odb(), &sq_cid);
            parts.push(format!("squash! {}", subj).into_bytes());
        }
    }

    if !messages.is_empty() {
        for m in messages {
            parts.push(m.as_bytes().to_vec());
        }
    } else if let Some(f) = file_arg {
        let content = if f == "-" {
            let mut buf = Vec::new();
            io::stdin().read_to_end(&mut buf)?;
            buf
        } else {
            let p = resolve_worktree_arg_path(repo, f);
            fs::read(&p)
                .map_err(|e| CliError::fatal(format!("could not read log file '{}': {}", f, e)))?
        };
        parts.push(content);
    } else if let Some((_, rc)) = reused_commit {
        if !squash_consumed_reuse {
            parts.push(rc.message_bytes().to_vec());
        }
    } else if parts.is_empty() {
        if merge_msg_path.exists() {
            parts.push(fs::read(merge_msg_path)?);
        } else if squash_msg_path.exists() {
            parts.push(fs::read(squash_msg_path)?);
        } else if let Some(cpc) = cherry_pick_commit {
            parts.push(cpc.message_bytes().to_vec());
        } else if amend {
            if let Some(hc) = head_commit {
                parts.push(hc.message_bytes().to_vec());
            }
        } else if let Some(tpl) = template_arg
            .map(str::to_string)
            .or_else(|| repo.config().get("commit.template"))
        {
            let p = resolve_worktree_arg_path(repo, &tpl);
            let bytes = fs::read(&p)
                .map_err(|e| CliError::fatal(format!("could not read '{}': {}", tpl, e)))?;
            template_bytes = Some(bytes.clone());
            parts.push(bytes);
        }
        // Otherwise leave `parts` empty so `--allow-empty-message` succeeds (`t7500.21`) and
        // non-empty enforcement happens cleanly after editor/signoff processing.
    }

    let mut raw_bytes = Vec::new();
    for (idx, part) in parts.iter().enumerate() {
        if idx > 0 {
            if !raw_bytes.ends_with(b"\n") {
                raw_bytes.push(b'\n');
            }
            if !raw_bytes.ends_with(b"\n\n") {
                raw_bytes.push(b'\n');
            }
        }
        raw_bytes.extend_from_slice(part);
    }

    Ok(AssembledMessage {
        raw_bytes,
        template_bytes,
    })
}

/// Parses a caller-independent cleanup mode value.
///
/// `None`, an empty string and `default` all yield [`CleanupMode::Default`], so
/// callers decide which concrete mode their command treats as the default.
/// Values are trimmed and matched case-insensitively, matching `git commit`,
/// `git merge`/`git pull`, and `git tag` (so a value accepted by the `pull`
/// parser can never fail later during merge-message cleanup).
pub(crate) fn parse_cleanup_mode(raw: Option<&str>) -> Result<CleanupMode, CliError> {
    match raw.map(|s| s.trim().to_ascii_lowercase()) {
        None => Ok(CleanupMode::Default),
        Some(s) => match s.as_str() {
            "default" | "" => Ok(CleanupMode::Default),
            "strip" => Ok(CleanupMode::Strip),
            "whitespace" => Ok(CleanupMode::Whitespace),
            "verbatim" => Ok(CleanupMode::Verbatim),
            "scissors" => Ok(CleanupMode::Scissors),
            other => Err(CliError::fatal(format!("Invalid cleanup mode {}", other))),
        },
    }
}

pub(crate) fn resolve_cleanup_mode(
    config: &Config,
    explicit: Option<&str>,
) -> Result<CleanupMode, CliError> {
    let raw = explicit
        .map(str::to_string)
        .or_else(|| config.get("commit.cleanup"));
    parse_cleanup_mode(raw.as_deref())
}

/// Resolves cleanup for commands whose unspecified mode means `strip`
/// (`merge`, `pull --no-rebase`, and annotated tags). This is a thin adapter
/// over [`resolve_cleanup_mode`], so the cleanup grammar exists exactly once.
pub(crate) fn merge_cleanup_mode(
    config: &Config,
    explicit: Option<&str>,
) -> Result<CleanupMode, CliError> {
    Ok(match resolve_cleanup_mode(config, explicit)? {
        CleanupMode::Default => CleanupMode::Strip,
        other => other,
    })
}

pub(crate) fn clean_commit_message_bytes(
    raw: &[u8],
    effective: CleanupMode,
    comment_char: u8,
) -> Vec<u8> {
    if effective == CleanupMode::Verbatim {
        return raw.to_vec();
    }

    let mut scissor_prefix = Vec::with_capacity(56);
    scissor_prefix.push(comment_char);
    scissor_prefix.extend_from_slice(b" ------------------------ >8 ------------------------");

    let strip_comments = effective == CleanupMode::Strip;
    let check_scissors = effective == CleanupMode::Scissors;

    let mut lines: Vec<&[u8]> = Vec::new();
    let mut prev_blank = true;

    for raw_line in raw.split(|&b| b == b'\n') {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        // Scissors must match at column 0 (`t7502.33`); lines before scissors keep `#` comments!
        if check_scissors && line.starts_with(&scissor_prefix) {
            break;
        }
        if strip_comments && line.first().copied() == Some(comment_char) {
            continue;
        }
        let mut end = line.len();
        while end > 0 && (line[end - 1] == b' ' || line[end - 1] == b'\t') {
            end -= 1;
        }
        let trimmed = &line[..end];
        if trimmed.is_empty() {
            if !prev_blank {
                lines.push(&[]);
                prev_blank = true;
            }
        } else {
            lines.push(trimmed);
            prev_blank = false;
        }
    }

    while lines.last() == Some(&&[][..]) {
        lines.pop();
    }

    if lines.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::new();
    for line in lines {
        out.extend_from_slice(line);
        out.push(b'\n');
    }
    out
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
    fn parse_cleanup_mode_is_case_insensitive_and_default_independent() {
        assert_eq!(parse_cleanup_mode(None).unwrap(), CleanupMode::Default);
        assert_eq!(parse_cleanup_mode(Some("")).unwrap(), CleanupMode::Default);
        assert_eq!(
            parse_cleanup_mode(Some(" Default ")).unwrap(),
            CleanupMode::Default
        );
        assert_eq!(parse_cleanup_mode(Some("STRIP")).unwrap(), CleanupMode::Strip);
        assert_eq!(
            parse_cleanup_mode(Some("Whitespace")).unwrap(),
            CleanupMode::Whitespace
        );
        assert_eq!(
            parse_cleanup_mode(Some("VERBATIM")).unwrap(),
            CleanupMode::Verbatim
        );
        assert_eq!(
            parse_cleanup_mode(Some("Scissors")).unwrap(),
            CleanupMode::Scissors
        );
        assert!(parse_cleanup_mode(Some("bogus")).is_err());
    }

    #[test]
    fn merge_cleanup_mode_maps_default_to_strip_and_accepts_uppercase() {
        let cfg = Config::parse("[commit]\n\tcleanup = whitespace\n").unwrap();
        assert_eq!(
            merge_cleanup_mode(&cfg, None).unwrap(),
            CleanupMode::Whitespace
        );
        assert_eq!(
            merge_cleanup_mode(&cfg, Some("DEFAULT")).unwrap(),
            CleanupMode::Strip
        );
        assert_eq!(
            merge_cleanup_mode(&cfg, Some(" Scissors ")).unwrap(),
            CleanupMode::Scissors
        );
        let empty = Config::new();
        assert_eq!(
            merge_cleanup_mode(&empty, Some("STRIP")).unwrap(),
            CleanupMode::Strip
        );
        assert_eq!(
            merge_cleanup_mode(&empty, None).unwrap(),
            CleanupMode::Strip
        );
        assert!(merge_cleanup_mode(&empty, Some("invalid")).is_err());
    }

    #[test]
    fn clean_commit_message_modes() {
        assert_eq!(
            clean_commit_message_bytes(b"# comment\nhello  \n\n\nworld\n", CleanupMode::Strip, b'#'),
            b"hello\n\nworld\n"
        );
        assert_eq!(
            clean_commit_message_bytes(b"# keep\nhello\n", CleanupMode::Whitespace, b'#'),
            b"# keep\nhello\n"
        );
        // Scissors keeps `#` lines before the column-0 scissor marker and ignores indented markers.
        assert_eq!(
            clean_commit_message_bytes(
                b"\n# kept\n\n  # ------------------------ >8 ------------------------\n# kept2\n# ------------------------ >8 ------------------------\nignored\n",
                CleanupMode::Scissors,
                b'#'
            ),
            b"# kept\n\n  # ------------------------ >8 ------------------------\n# kept2\n"
        );
    }

    #[test]
    fn raw_non_utf8_commit_file_and_i18n_commit_encoding() {
        let root = make_commit_test_repo("non-utf8");
        let mut opts = opts_for(&root);
        opts.config_overrides
            .push(("i18n.commitEncoding".into(), Some("ISO-8859-1".into())));
        fs::write(root.join("a.txt"), "hello\n").unwrap();
        // Latin-1 "café\n" (0xe9 is invalid UTF-8).
        let latin1_msg = b"caf\xe9\n";
        fs::write(root.join("msg.bin"), latin1_msg).unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["a.txt"])).unwrap(),
            0
        );
        assert_eq!(
            cmd_commit(&opts, &v(&["-F", &root.join("msg.bin").to_string_lossy()])).unwrap(),
            0
        );

        let repo = Repo::open(&opts).unwrap();
        let head_oid = read_head_commit_oid(&repo).unwrap().unwrap();
        let obj = repo.odb().read(&head_oid).unwrap().unwrap();
        let commit = Commit::parse(obj.data()).unwrap();
        assert_eq!(commit.encoding(), Some("ISO-8859-1"));
        assert_eq!(commit.message_bytes(), latin1_msg);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn fixup_amend_reword_validation_and_body_stripping() {
        assert_eq!(
            strip_leading_amend_subject(b"amend! old subj\n\nreal subject\n\nbody\n"),
            b"real subject\n\nbody\n"
        );
        assert!(!has_non_empty_body_after_subject(b"amend! subj\n"));
        assert!(!has_non_empty_body_after_subject(b"amend! subj\n\n  \n"));
        assert!(has_non_empty_body_after_subject(b"amend! subj\n\nbody\n"));

        let root = make_commit_test_repo("fixup-validation");
        let opts = opts_for(&root);
        fs::write(root.join("f.txt"), "one\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["f.txt"])).unwrap(),
            0
        );
        assert_eq!(cmd_commit(&opts, &v(&["-m", "first"])).unwrap(), 0);

        let err = cmd_commit(&opts, &v(&["--fixup=reword:HEAD", "-m", "x"])).unwrap_err();
        assert_eq!(
            err.message,
            "options '-m' and '--fixup:reword' cannot be used together"
        );
        let err = cmd_commit(&opts, &v(&["--fixup=amend:HEAD", "-m", "x"])).unwrap_err();
        assert_eq!(
            err.message,
            "options '-m' and '--fixup:amend' cannot be used together"
        );
        let err = cmd_commit(&opts, &v(&["--fixup=reword:HEAD", "--all"])).unwrap_err();
        assert_eq!(
            err.message,
            "reword option of '--fixup' and '--patch/--interactive/--all/--include/--only' cannot be used together"
        );
        let err = cmd_commit(&opts, &v(&["--fixup=reword:HEAD", "--", "f.txt"])).unwrap_err();
        assert_eq!(
            err.message,
            "reword option of '--fixup' and path 'f.txt' cannot be used together"
        );
        let err = cmd_commit(&opts, &v(&["--fixup=reword:HEAD", "-F", "msg"])).unwrap_err();
        assert_eq!(
            err.message,
            "options '-F' and '--fixup' cannot be used together"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn validate_reused_author_rejects_empty_and_whitespace_names() {
        let empty = Signature::new("", "a@b.c", Timestamp::new(100, 0));
        let err = validate_reused_author(&empty).unwrap_err();
        assert!(err
            .message
            .contains("empty ident name (for <a@b.c>) not allowed"));

        let ws = Signature::new("   \t ", "a@b.c", Timestamp::new(100, 0));
        let err = validate_reused_author(&ws).unwrap_err();
        assert!(err
            .message
            .contains("empty ident name (for <a@b.c>) not allowed"));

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

        let err = cmd_commit(
            &opts,
            &v(&["--reset-author", "--author=A <a@b.c>", "-m", "x"]),
        )
        .unwrap_err();
        assert!(err
            .message
            .contains("options '--author' and '--reset-author' cannot be used together"));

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
        assert!(err.message.contains(
            "options '--pathspec-from-file' and '--interactive/--patch' cannot be used together"
        ));

        let err = cmd_commit(&opts, &v(&[&list_arg, "--patch", "-m", "x"])).unwrap_err();
        assert!(err.message.contains(
            "options '--pathspec-from-file' and '--interactive/--patch' cannot be used together"
        ));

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

    #[test]
    fn amend_comment_char_auto_approxidate_and_notes_rewrite() {
        let _env = crate::cmd::exec::tests::EnvGuard::new();
        std::env::set_var("GIT_EDITOR", ":");
        let root = make_commit_test_repo("amend-auto-notes");
        let opts = opts_for(&root);
        fs::write(root.join("foo"), "foo\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["foo"])).unwrap(),
            0
        );
        assert_eq!(cmd_commit(&opts, &v(&["-m", "#foo"])).unwrap(), 0);

        // Attach a note and configure notes.rewrite.amend + notes.rewriteRef.
        assert_eq!(
            crate::cmd::odb::run(&opts, "notes", &v(&["add", "-m", "my note"])).unwrap(),
            0
        );
        let mut opts_auto = opts_for(&root);
        opts_auto
            .config_overrides
            .push(("core.commentChar".into(), Some("auto".into())));
        opts_auto
            .config_overrides
            .push(("notes.rewrite.amend".into(), Some("true".into())));
        opts_auto
            .config_overrides
            .push(("notes.rewriteRef".into(), Some("refs/notes/commits".into())));
        assert_eq!(
            cmd_commit(
                &opts_auto,
                &v(&[
                    "--amend",
                    "--date=midnight the 12th of october, anno domini 1979"
                ])
            )
            .unwrap(),
            0
        );

        // Verify `.git/COMMIT_EDITMSG` switched to `;` and shows staged `new file: foo` against parent.
        let editmsg = fs::read_to_string(root.join(".git/COMMIT_EDITMSG")).unwrap();
        assert!(editmsg.contains("; Changes to be committed:"));
        assert!(editmsg.contains(";\tnew file:   foo"));

        // Verify approxidate timestamp (`Fri Oct 12 00:00:00 1979` in local TZ).
        let repo = Repo::open(&opts).unwrap();
        let head_oid = read_head_commit_oid(&repo).unwrap().unwrap();
        let commit_obj = repo.odb().read(&head_oid).unwrap().unwrap();
        let commit = Commit::parse(commit_obj.data()).unwrap();
        let formatted_date = format_timestamp(commit.author().when(), "default", None).unwrap();
        assert!(
            formatted_date.starts_with("Fri Oct 12 00:00:00 1979 "),
            "unexpected approxidate output: {}",
            formatted_date
        );

        // Verify note was copied to the amended commit.
        let notes_ref = repo.refs().resolve("refs/notes/commits").unwrap().unwrap();
        let notes_tree = peel_to_tree(repo.odb(), &notes_ref).unwrap();
        let entries = flatten_tree(repo.odb(), &notes_tree).unwrap();
        assert!(entries.contains_key(head_oid.to_hex().as_bytes()));

        let _ = fs::remove_dir_all(&root);
    }
}
