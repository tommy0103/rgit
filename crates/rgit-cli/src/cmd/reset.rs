//! `git reset` subcommand implementation (--soft, --mixed, --hard, --merge,
//! --keep, pathspec mode, unborn branch, and pure-Rust interactive `-p`).

use crate::cli_util::{
    abbrev_oid, apply_smudge_filters_to_worktree, build_pathspec, config_has_filter_drivers,
    peel_to_commit, peel_to_tree, CliError,
};
use crate::cmd::merge::{flatten_tree_leaves, read_commit};
use crate::cmd::pretty::TextEncoding;
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::cache_tree::{CacheTree, CacheTreeEntry};
use rgit_index_worktree::{
    status, EntryFlags, Index, IndexEntry, IndexWriteOptions, StatData, StatusOptions, StatusState,
};
use rgit_merge_rebase::{is_merge_in_progress, reset_with_reflog_label, ResetKind, ResetOptions};
use rgit_object::{hash_object, FileMode, ObjectId, ObjectKind, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Head, IgnoreStack, Pathspec};
use rgit_revwalk_diff::{diff_blobs, DiffOptions, LineKind};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

// ===========================================================================
// 5. `git reset`
// ===========================================================================

fn is_path_inside_dir(path: &Path, dir: &Path) -> bool {
    if let (Ok(cp), Ok(cd)) = (fs::canonicalize(path), fs::canonicalize(dir)) {
        return cp == cd || cp.starts_with(&cd);
    }
    path == dir || path.starts_with(dir)
}

pub(crate) fn cmd_reset(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;

    let mut kind: Option<ResetKind> = None;
    let mut quiet = false;
    let mut intent_to_add = false;
    let mut patch_mode = false;
    let mut no_refresh = false;
    let mut pathspec_from_file: Option<PathBuf> = None;
    let mut pathspec_file_nul = false;
    let mut before_dd: Vec<String> = Vec::new();
    let mut after_dd: Vec<String> = Vec::new();
    let mut seen_dd = false;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if seen_dd {
            after_dd.push(arg.to_string());
            i += 1;
            continue;
        }
        match arg {
            "--" => seen_dd = true,
            "--soft" => set_reset_kind(&mut kind, ResetKind::Soft)?,
            "--mixed" => set_reset_kind(&mut kind, ResetKind::Mixed)?,
            "--hard" => set_reset_kind(&mut kind, ResetKind::Hard)?,
            "--merge" => set_reset_kind(&mut kind, ResetKind::Merge)?,
            "--keep" => set_reset_kind(&mut kind, ResetKind::Keep)?,
            "-q" | "--quiet" => quiet = true,
            "--no-quiet" => quiet = false,
            "-N" | "--intent-to-add" => intent_to_add = true,
            "-p" | "--patch" => patch_mode = true,
            "--no-refresh" => no_refresh = true,
            "--refresh" => no_refresh = false,
            "--recurse-submodules" | "--no-recurse-submodules" => {}
            "--pathspec-file-nul" => pathspec_file_nul = true,
            "--pathspec-from-file" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--pathspec-from-file' requires a value"))?;
                pathspec_from_file = Some(PathBuf::from(v));
            }
            s if s.starts_with("--pathspec-from-file=") => {
                pathspec_from_file = Some(PathBuf::from(&s["--pathspec-from-file=".len()..]));
            }
            s if s.starts_with("--recurse-submodules=") => {}
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(CliError::usage(format!("unknown option `{}`", s)));
            }
            _ => before_dd.push(arg.to_string()),
        }
        i += 1;
    }

    if pathspec_from_file.is_some() && patch_mode {
        return Err(CliError::fatal(
            "options '--pathspec-from-file' and '--patch' cannot be used together",
        ));
    }
    if pathspec_file_nul && pathspec_from_file.is_none() {
        return Err(CliError::usage(
            "the option '--pathspec-file-nul' requires '--pathspec-from-file'",
        ));
    }

    // Disambiguate `<tree-ish>` vs `<pathspec>...`.
    let mut rev_spec: Option<String> = None;
    let mut path_args: Vec<String> = Vec::new();

    if let Some(ref _ps_file) = pathspec_from_file {
        if !after_dd.is_empty() || before_dd.len() > 1 {
            return Err(CliError::fatal(
                "'--pathspec-from-file' and pathspec arguments cannot be used together",
            ));
        }
        rev_spec = before_dd.into_iter().next();
    } else if seen_dd {
        if before_dd.len() > 1 {
            return Err(CliError::fatal(format!(
                "ambiguous argument '{}': too many revisions before '--'",
                before_dd[1]
            )));
        }
        rev_spec = before_dd.into_iter().next();
        path_args = after_dd;
    } else if !before_dd.is_empty() {
        let first = &before_dd[0];
        let hint = if before_dd.len() == 1 {
            crate::cmd::rev_parse::DisambiguateHint::Committish
        } else {
            crate::cmd::rev_parse::DisambiguateHint::Treeish
        };
        let rev_ok =
            crate::cmd::rev_parse::resolve_rev_with_hint_quiet(&repo, None, first, hint).is_ok();
        let path_exists = repo.paths().work_tree().is_some_and(|wt| {
            fs::symlink_metadata(wt.join(repo.prefix()).join(first)).is_ok()
        });

        if rev_ok && before_dd.len() == 1 && !path_exists {
            rev_spec = Some(first.clone());
        } else if rev_ok && !path_exists {
            rev_spec = Some(first.clone());
            path_args.extend_from_slice(&before_dd[1..]);
        } else if !rev_ok {
            if !path_exists {
                return Err(CliError::fatal(format!(
                    "ambiguous argument '{}': unknown revision or path not in the working tree.\n\
                     Use '--' to separate paths from revisions, like this:\n\
                     'git <command> [<revision>...] -- [<file>...]'",
                    first
                )));
            }
            path_args = before_dd;
        } else if before_dd.len() == 1 {
            // Both rev and path exist without `--` -> matches Git's rev preference if it's a valid
            // branch/tag/HEAD, or error if genuinely ambiguous. Check if it's a worktree file.
            if repo
                .paths()
                .work_tree()
                .is_some_and(|wt| wt.join(repo.prefix()).join(first).exists())
            {
                return Err(CliError::fatal(format!(
                    "ambiguous argument '{}': both revision and filename\n\
                     Use '--' to separate paths from revisions, like this:\n\
                     'git <command> [<revision>...] -- [<file>...]'",
                    first
                )));
            }
            rev_spec = Some(first.clone());
        } else {
            return Err(CliError::fatal(format!(
                "ambiguous argument '{}': both revision and filename",
                first
            )));
        }
    }

    if patch_mode {
        if kind.is_some() {
            return Err(CliError::fatal(
                "Cannot do partial reset with --soft/--mixed/--hard/--merge/--keep.",
            ));
        }
        let target_tree = match rev_spec.as_deref() {
            Some(spec) => {
                let oid = crate::cmd::rev_parse::resolve_rev_with_hint(
                    &repo,
                    None,
                    spec,
                    crate::cmd::rev_parse::DisambiguateHint::Treeish,
                )?;
                Some(peel_to_tree(repo.odb(), &oid)?)
            }
            None => match repo.refs().resolve("HEAD")? {
                Some(head_oid) => Some(peel_to_tree(repo.odb(), &head_oid)?),
                None => None,
            },
        };
        let pathspec = if !path_args.is_empty() {
            Some(build_pathspec(opts, repo.prefix(), &path_args, None, false)?)
        } else {
            None
        };
        let mut index = if repo.index_path().exists() {
            repo.index()?
        } else {
            Index::new()
        };
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut reader = stdin.lock();
        let mut writer = stdout.lock();
        return run_reset_patch(
            &repo,
            &mut index,
            target_tree,
            pathspec.as_ref(),
            rev_spec.is_some(),
            &mut reader,
            &mut writer,
        );
    }

    let is_pathspec_mode = !path_args.is_empty() || pathspec_from_file.is_some();
    if intent_to_add && matches!(kind, Some(ResetKind::Soft | ResetKind::Hard | ResetKind::Merge | ResetKind::Keep)) {
        return Err(CliError::fatal(
            "Cannot use -N with --soft, --hard, --merge, or --keep.",
        ));
    }
    if is_pathspec_mode {
        if let Some(k) = kind {
            let kname = match k {
                ResetKind::Soft => "soft",
                ResetKind::Mixed => "mixed",
                ResetKind::Hard => "hard",
                ResetKind::Merge => "merge",
                ResetKind::Keep => "keep",
            };
            return Err(CliError::fatal(format!(
                "Cannot do {} reset with paths.",
                kname
            )));
        }
    }

    let effective_kind = kind.unwrap_or(ResetKind::Mixed);

    // Enforce worktree / bare / inside-.git constraints matching upstream Git (t7103).
    let explicit_wt = opts.work_tree.is_some()
        || std::env::var_os("GIT_WORK_TREE").is_some()
        || repo.config().get("core.worktree").is_some();
    let inside_git_dir = !explicit_wt && is_path_inside_dir(repo.cwd(), repo.paths().git_dir());
    if repo.paths().is_bare() {
        if effective_kind != ResetKind::Soft {
            return Err(CliError::fatal(
                "this operation must be run in a work tree",
            ));
        }
    } else if inside_git_dir
        && matches!(
            effective_kind,
            ResetKind::Hard | ResetKind::Merge | ResetKind::Keep
        )
    {
        return Err(CliError::fatal(
            "this operation must be run in a work tree",
        ));
    }
    let target_oid = match rev_spec.as_deref() {
        Some(spec) => {
            let hint = if is_pathspec_mode {
                crate::cmd::rev_parse::DisambiguateHint::Treeish
            } else {
                crate::cmd::rev_parse::DisambiguateHint::Committish
            };
            let oid = crate::cmd::rev_parse::resolve_rev_with_hint(&repo, None, spec, hint)?;
            if is_pathspec_mode {
                Some(peel_to_tree(repo.odb(), &oid)?)
            } else {
                Some(peel_to_commit(repo.odb(), &oid)?)
            }
        }
        None => None,
    };

    let pathspec = if is_pathspec_mode {
        Some(build_pathspec(
            opts,
            repo.prefix(),
            &path_args,
            pathspec_from_file.as_deref(),
            pathspec_file_nul,
        )?)
    } else {
        None
    };

    let mut index = if repo.index_path().exists() {
        repo.index()?
    } else {
        Index::new()
    };

    if effective_kind == ResetKind::Soft
        && (is_merge_in_progress(repo.paths()) || index.has_conflicts())
    {
        return Err(CliError::fatal(
            "Cannot do a soft reset in the middle of a merge.",
        ));
    }

    // Snapshot pre-reset stage-0 paths for `-N` (`--intent-to-add`) handling.
    let pre_reset_paths: BTreeSet<Vec<u8>> = if intent_to_add {
        index
            .entries()
            .iter()
            .filter(|e| e.stage() == 0)
            .map(|e| e.path().to_vec())
            .collect()
    } else {
        BTreeSet::new()
    };

    let reset_opts = ResetOptions {
        kind: effective_kind,
        target: target_oid,
        pathspec: pathspec.clone(),
        record_orig_head: !is_pathspec_mode,
    };

    let head_target_ref = match repo.refs().read_head() {
        Ok(Head::Attached { refname, .. } | Head::Unborn { refname }) => Some(refname),
        _ => None,
    };
    let should_log_head = crate::cli_util::should_log_ref(&repo, "HEAD", false);
    let should_log_branch = head_target_ref
        .as_deref()
        .map(|r| crate::cli_util::should_log_ref(&repo, r, false))
        .unwrap_or(false);

    let head_log_path = repo.paths().git_dir().join("logs/HEAD");
    let head_pre_bytes = fs::read(&head_log_path).ok();
    let head_pre_len = repo.refs().reflog("HEAD").map(|v| v.len()).unwrap_or(0);

    let branch_log_info = head_target_ref.as_ref().map(|br| {
        let logs_root = repo.paths().common_dir().join("logs");
        let log_path = logs_root.join(br);
        let pre_bytes = fs::read(&log_path).ok();
        let pre_len = repo.refs().reflog(br).map(|v| v.len()).unwrap_or(0);
        (br.clone(), logs_root, log_path, pre_bytes, pre_len)
    });

    // Refuse `reset --merge` / `reset --keep` before mutating disk if materializing the target
    // tree would overwrite untracked files or directories (`t2500.2`–`.3`).
    if !is_pathspec_mode && matches!(effective_kind, ResetKind::Merge | ResetKind::Keep) {
        let resolved_commit = match target_oid {
            Some(oid) => Some(oid),
            None => repo.refs().resolve("HEAD")?,
        };
        if let Some(cid) = resolved_commit {
            let target_tree = peel_to_tree(repo.odb(), &cid)?;
            crate::cmd::checkout::check_untracked_overwrite_for_tree(
                &repo,
                &index,
                &target_tree,
                crate::cmd::checkout::UntrackedOverwriteOp::Merge,
            )?;
        }
    }

    let label = rev_spec.as_deref().unwrap_or("HEAD");
    reset_with_reflog_label(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        &mut index,
        &reset_opts,
        Some(label),
    )?;

    // Full non-soft resets clear any recorded `REUC` resolve-undo entries (`t2030.3`) and prime
    // `CACHE_TREE` from the target commit tree (read-only from ODB) so `rev-list --indexed-objects`
    // and `--not --indexed-objects` see the valid root & subtree OIDs (`t6000.12`).
    if !is_pathspec_mode && effective_kind != ResetKind::Soft {
        let mut dirty_index = crate::cmd::index::clear_reuc_extension(&mut index);
        let resolved_commit = match target_oid {
            Some(oid) => Some(oid),
            None => repo.refs().resolve("HEAD")?,
        };
        if let Some(cid) = resolved_commit {
            if let Ok(target_tree) = peel_to_tree(repo.odb(), &cid) {
                if effective_kind == ResetKind::Hard && config_has_filter_drivers(repo.config()) {
                    if apply_smudge_filters_to_worktree(&repo, &mut index, &target_tree, true)? {
                        dirty_index = true;
                    }
                }
                if let Some((root_ct, _)) =
                    build_cache_tree_from_odb_tree(repo.odb(), b"", target_tree)
                {
                    index.set_cache_tree(Some(CacheTree::from_root(root_ct)));
                    dirty_index = true;
                }
            }
        }
        if dirty_index {
            index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
        }
    }

    let reflog_sig = crate::cli_util::resolve_reflog_signature(&repo);
    if !should_log_head {
        match head_pre_bytes {
            Some(bytes) => {
                let _ = fs::write(&head_log_path, bytes);
            }
            None => {
                let _ = fs::remove_file(&head_log_path);
            }
        }
    } else if let Ok(mut entries) = repo.refs().reflog("HEAD") {
        if entries.len() > head_pre_len {
            for entry in entries.iter_mut().skip(head_pre_len) {
                *entry = rgit_refs_config::ReflogEntry::new(
                    *entry.old(),
                    *entry.new_id(),
                    reflog_sig.clone(),
                    entry.message().to_string(),
                );
            }
            let head_logs_root = repo.paths().git_dir().join("logs");
            let _ = crate::cmd::reflog::write_reflog_file_atomic(
                repo.config(),
                &head_logs_root,
                &head_log_path,
                &entries,
            );
        }
    }
    if let Some((br, logs_root, log_path, pre_bytes, pre_len)) = branch_log_info {
        if !should_log_branch {
            match pre_bytes {
                Some(bytes) => {
                    let _ = fs::write(&log_path, bytes);
                }
                None => {
                    let _ = fs::remove_file(&log_path);
                    crate::cmd::refs_packed::prune_empty_parents_until(&log_path, &logs_root);
                }
            }
        } else if let Ok(mut entries) = repo.refs().reflog(&br) {
            if entries.len() > pre_len {
                for entry in entries.iter_mut().skip(pre_len) {
                    *entry = rgit_refs_config::ReflogEntry::new(
                        *entry.old(),
                        *entry.new_id(),
                        reflog_sig.clone(),
                        entry.message().to_string(),
                    );
                }
                let _ = crate::cmd::reflog::write_reflog_file_atomic(
                    repo.config(),
                    &logs_root,
                    &log_path,
                    &entries,
                );
            }
        }
    }

    // Handle `-N` (`--intent-to-add`): re-add paths removed from index that still exist on disk
    // as intent-to-add empty-blob placeholders.
    if intent_to_add {
        if let Some(wt) = repo.paths().work_tree() {
            let empty_blob = hash_object(ObjectKind::Blob, &[]);
            let mut added_any = false;
            for p in &pre_reset_paths {
                if index.get(p, 0).is_some() {
                    continue;
                }
                if let Some(ref ps) = pathspec {
                    if !ps.matches(p, false) {
                        continue;
                    }
                }
                let fs_p = wt.join(String::from_utf8_lossy(p).as_ref());
                if fs_p.is_file() {
                    let mut flags = EntryFlags::new();
                    flags.set_intent_to_add(true);
                    let entry = IndexEntry::new(
                        StatData::default(),
                        0o100644,
                        empty_blob,
                        0,
                        p.clone(),
                        flags,
                    );
                    index.insert(entry);
                    added_any = true;
                }
            }
            if added_any {
                index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
            }
        }
    }

    // Output summaries & index refresh matching upstream Git 2.39.5.
    if !is_pathspec_mode {
        match effective_kind {
            ResetKind::Hard if !quiet => {
                if let Some(head_oid) = repo.refs().resolve("HEAD")? {
                    let short = abbrev_oid(repo.odb(), repo.config(), &head_oid, None);
                    let subj_bytes = read_commit(repo.odb(), &head_oid)
                        .map(|c| encode_commit_subject_for_output(repo.config(), &c))
                        .unwrap_or_default();
                    let mut out = io::stdout().lock();
                    write!(out, "HEAD is now at {} ", short)?;
                    out.write_all(&subj_bytes)?;
                    out.write_all(b"\n")?;
                    out.flush()?;
                }
            }
            ResetKind::Mixed => {
                if repo.paths().work_tree().is_some() {
                    let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;
                    let st = status(
                        repo.paths(),
                        repo.odb(),
                        repo.refs(),
                        &mut index,
                        &ignore,
                        &StatusOptions {
                            untracked: Some(0),
                            may_write_index: !no_refresh && !repo.no_optional_locks(),
                            ..StatusOptions::default()
                        },
                    )?;
                    if !quiet {
                        let unstaged: Vec<(char, String)> = st
                            .entries
                            .iter()
                            .filter(|e| {
                                !matches!(
                                    e.worktree_state,
                                    StatusState::Unmodified
                                        | StatusState::Untracked
                                        | StatusState::Ignored
                                )
                            })
                            .map(|e| {
                                let disp = repo.display_path(&String::from_utf8_lossy(&e.path));
                                (e.worktree_state.code(), disp)
                            })
                            .collect();
                        if !unstaged.is_empty() {
                            println!("Unstaged changes after reset:");
                            for (code, p) in unstaged {
                                println!("{}\t{}", code, p);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    Ok(0)
}

fn encode_commit_subject_for_output(
    config: &rgit_refs_config::Config,
    commit: &rgit_object::Commit,
) -> Vec<u8> {
    let src_enc = commit
        .encoding()
        .map(TextEncoding::parse)
        .unwrap_or(TextEncoding::Utf8);
    let out_enc = TextEncoding::for_output(config);
    let msg_utf8 = src_enc.decode_to_utf8(commit.message_bytes());
    let mut lines: Vec<&str> = Vec::new();
    for line in msg_utf8.lines() {
        let trimmed = line.trim_end_matches('\r');
        if trimmed.is_empty() {
            if !lines.is_empty() {
                break;
            }
            continue;
        }
        lines.push(trimmed);
    }
    let subject = lines.join(" ");
    out_enc.encode_from_utf8(&subject)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResetPatchAnswer {
    Yes,
    No,
    AllFile,
    DenyFile,
    Quit,
}

fn read_reset_patch_prompt<R: BufRead, W: Write>(
    prompt: &str,
    reader: &mut R,
    writer: &mut W,
) -> Result<ResetPatchAnswer, CliError> {
    let mut buf = String::new();
    loop {
        write!(writer, "{}", prompt)?;
        writer.flush()?;
        buf.clear();
        let n = reader.read_line(&mut buf)?;
        if n == 0 {
            return Ok(ResetPatchAnswer::Quit);
        }
        let ans = buf.trim().to_ascii_lowercase();
        match ans.chars().next() {
            Some('y') => return Ok(ResetPatchAnswer::Yes),
            Some('n') => return Ok(ResetPatchAnswer::No),
            Some('a') => return Ok(ResetPatchAnswer::AllFile),
            Some('d') => return Ok(ResetPatchAnswer::DenyFile),
            Some('q') => return Ok(ResetPatchAnswer::Quit),
            _ => {
                writeln!(
                    writer,
                    "y - unstage this hunk\nn - do not unstage this hunk\nq - quit; do not unstage this hunk or any of the remaining ones\na - unstage this hunk and all later hunks in the file\nd - do not unstage this hunk or any of the later hunks in the file"
                )?;
            }
        }
    }
}

/// Pure-Rust interactive `git reset -p` / `git reset --patch` (including unborn branches).
fn run_reset_patch<R: BufRead, W: Write>(
    repo: &Repo,
    index: &mut Index,
    target_tree: Option<ObjectId>,
    pathspec: Option<&Pathspec>,
    explicit_tree: bool,
    reader: &mut R,
    writer: &mut W,
) -> Result<i32, CliError> {
    let verb = if explicit_tree { "Apply" } else { "Unstage" };
    let target_leaves: BTreeMap<Vec<u8>, (FileMode, ObjectId)> = match target_tree {
        Some(tid) => flatten_tree_leaves(repo.odb(), &tid)?,
        None => BTreeMap::new(),
    };
    let index_leaves: BTreeMap<Vec<u8>, (u32, ObjectId)> = index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| (e.path().to_vec(), (e.mode(), *e.id())))
        .collect();

    let mut all_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    for p in target_leaves.keys() {
        all_paths.insert(p.clone());
    }
    for p in index_leaves.keys() {
        all_paths.insert(p.clone());
    }

    let mut index_dirty = false;
    let mut quit = false;

    for rel in all_paths {
        if quit {
            break;
        }
        if let Some(ps) = pathspec {
            if !ps.matches(&rel, false) {
                continue;
            }
        }
        let tgt = target_leaves.get(&rel).copied();
        let idx = index_leaves.get(&rel).copied();
        if let (Some((tm, toid)), Some((im, ioid))) = (tgt, idx) {
            if tm.to_octal() == im && toid == ioid {
                continue;
            }
        }

        let disp_path = String::from_utf8_lossy(&rel);
        match (tgt, idx) {
            (None, Some((imode, ioid))) => {
                // Staged addition (in index, absent in target tree): unstaging removes from index.
                writeln!(writer, "diff --git a/{0} b/{0}", disp_path)?;
                writeln!(writer, "deleted file mode {:06o}", imode)?;
                let idx_bytes = repo
                    .odb()
                    .read(&ioid)?
                    .map(|o| o.into_data())
                    .unwrap_or_default();
                let hunks = diff_blobs(&idx_bytes, &[], &DiffOptions::default())
                    .map_err(|e| CliError::fatal(format!("diff failed: {}", e)))?;
                for hunk in &hunks {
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
                        if !line.content.ends_with(b"\n") {
                            writeln!(writer)?;
                        }
                    }
                }
                let prompt = format!("{} this hunk [y,n,q,a,d,?]? ", verb);
                match read_reset_patch_prompt(&prompt, reader, writer)? {
                    ResetPatchAnswer::Yes | ResetPatchAnswer::AllFile => {
                        if index.remove(&rel, None) > 0 {
                            index_dirty = true;
                        }
                    }
                    ResetPatchAnswer::No | ResetPatchAnswer::DenyFile => {}
                    ResetPatchAnswer::Quit => quit = true,
                }
            }
            (Some((tmode, toid)), None) => {
                // Staged deletion (in target tree, absent in index): unstaging restores index entry.
                writeln!(writer, "diff --git a/{0} b/{0}", disp_path)?;
                writeln!(writer, "new file mode {:06o}", tmode.to_octal())?;
                let prompt = format!("{} deletion [y,n,q,a,d,?]? ", verb);
                match read_reset_patch_prompt(&prompt, reader, writer)? {
                    ResetPatchAnswer::Yes | ResetPatchAnswer::AllFile => {
                        let entry = IndexEntry::new(
                            StatData::default(),
                            tmode.to_octal(),
                            toid,
                            0,
                            rel.clone(),
                            EntryFlags::new(),
                        );
                        index.insert(entry);
                        index_dirty = true;
                    }
                    ResetPatchAnswer::No | ResetPatchAnswer::DenyFile => {}
                    ResetPatchAnswer::Quit => quit = true,
                }
            }
            (Some((tmode, toid)), Some((imode, ioid))) => {
                let idx_bytes = repo
                    .odb()
                    .read(&ioid)?
                    .map(|o| o.into_data())
                    .unwrap_or_default();
                let tgt_bytes = repo
                    .odb()
                    .read(&toid)?
                    .map(|o| o.into_data())
                    .unwrap_or_default();
                let hunks = diff_blobs(&idx_bytes, &tgt_bytes, &DiffOptions::default())
                    .map_err(|e| CliError::fatal(format!("diff failed: {}", e)))?;
                if hunks.is_empty() && tmode.to_octal() != imode {
                    writeln!(writer, "diff --git a/{0} b/{0}", disp_path)?;
                    writeln!(writer, "old mode {:06o}", imode)?;
                    writeln!(writer, "new mode {:06o}", tmode.to_octal())?;
                    let prompt = format!("{} mode change [y,n,q,a,d,?]? ", verb);
                    match read_reset_patch_prompt(&prompt, reader, writer)? {
                        ResetPatchAnswer::Yes | ResetPatchAnswer::AllFile => {
                            let entry = IndexEntry::new(
                                StatData::default(),
                                tmode.to_octal(),
                                ioid,
                                0,
                                rel.clone(),
                                EntryFlags::new(),
                            );
                            index.insert(entry);
                            index_dirty = true;
                        }
                        ResetPatchAnswer::No | ResetPatchAnswer::DenyFile => {}
                        ResetPatchAnswer::Quit => quit = true,
                    }
                    continue;
                }
                let mut accepted = vec![false; hunks.len()];
                let mut accept_rest = false;
                let mut deny_rest = false;
                let prompt = format!("{} this hunk [y,n,q,a,d,?]? ", verb);
                for (hi, hunk) in hunks.iter().enumerate() {
                    if accept_rest {
                        accepted[hi] = true;
                        continue;
                    }
                    if deny_rest {
                        break;
                    }
                    if hi == 0 {
                        writeln!(writer, "diff --git a/{0} b/{0}", disp_path)?;
                        writeln!(writer, "--- a/{}", disp_path)?;
                        writeln!(writer, "+++ b/{}", disp_path)?;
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
                        if !line.content.ends_with(b"\n") {
                            writeln!(writer)?;
                        }
                    }
                    match read_reset_patch_prompt(&prompt, reader, writer)? {
                        ResetPatchAnswer::Yes => accepted[hi] = true,
                        ResetPatchAnswer::No => {}
                        ResetPatchAnswer::AllFile => {
                            accepted[hi] = true;
                            accept_rest = true;
                        }
                        ResetPatchAnswer::DenyFile => deny_rest = true,
                        ResetPatchAnswer::Quit => {
                            quit = true;
                            break;
                        }
                    }
                }
                if accepted.iter().any(|&a| a) {
                    let old_lines: Vec<&[u8]> = idx_bytes.split_inclusive(|&b| b == b'\n').collect();
                    let mut out_bytes = Vec::new();
                    let mut cur_old = 0usize;
                    for (hi, hunk) in hunks.iter().enumerate() {
                        if !accepted[hi] {
                            continue;
                        }
                        let hunk_old_start = if hunk.old_count == 0 {
                            hunk.old_start as usize
                        } else {
                            (hunk.old_start as usize).saturating_sub(1)
                        };
                        while cur_old < hunk_old_start && cur_old < old_lines.len() {
                            out_bytes.extend_from_slice(old_lines[cur_old]);
                            cur_old += 1;
                        }
                        for line in &hunk.lines {
                            match line.kind {
                                LineKind::Context => {
                                    out_bytes.extend_from_slice(&line.content);
                                    if !line.content.ends_with(b"\n") {
                                        out_bytes.push(b'\n');
                                    }
                                    cur_old += 1;
                                }
                                LineKind::Removed => {
                                    cur_old += 1;
                                }
                                LineKind::Added => {
                                    out_bytes.extend_from_slice(&line.content);
                                    if !line.content.ends_with(b"\n") {
                                        out_bytes.push(b'\n');
                                    }
                                }
                            }
                        }
                    }
                    while cur_old < old_lines.len() {
                        out_bytes.extend_from_slice(old_lines[cur_old]);
                        cur_old += 1;
                    }
                    let new_oid = repo.odb().write(ObjectKind::Blob, &out_bytes)?;
                    let entry = IndexEntry::new(
                        StatData::default(),
                        tmode.to_octal(),
                        new_oid,
                        0,
                        rel.clone(),
                        EntryFlags::new(),
                    );
                    index.insert(entry);
                    index_dirty = true;
                }
            }
            (None, None) => {}
        }
    }

    if index_dirty {
        index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
    }
    Ok(0)
}

fn build_cache_tree_from_odb_tree(
    odb: &Odb,
    name: &[u8],
    tree_oid: ObjectId,
) -> Option<(CacheTreeEntry, i32)> {
    let obj = odb.read(&tree_oid).ok()??;
    if obj.kind() != ObjectKind::Tree {
        return None;
    }
    let tree = Tree::parse(obj.data()).ok()?;
    let mut entry_count: i32 = 0;
    let mut subtrees = Vec::new();
    for ent in tree.entries() {
        if ent.mode() == FileMode::Tree {
            let (sub, sub_count) = build_cache_tree_from_odb_tree(odb, ent.name(), *ent.id())?;
            entry_count += sub_count;
            subtrees.push(sub);
        } else {
            entry_count += 1;
        }
    }
    Some((
        CacheTreeEntry::valid(name.to_vec(), entry_count, tree_oid, subtrees),
        entry_count,
    ))
}

fn set_reset_kind(slot: &mut Option<ResetKind>, new_kind: ResetKind) -> Result<(), CliError> {
    if let Some(prev) = *slot {
        if prev != new_kind {
            return Err(CliError::usage(
                "cannot specify more than one reset mode (--soft/--mixed/--hard/--merge/--keep)",
            ));
        }
    }
    *slot = Some(new_kind);
    Ok(())
}

