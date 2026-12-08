//! `git stash` subcommand implementation (push, save, list, show, apply, pop,
//! drop, clear, branch, create, store) plus autostash helpers shared with `merge`.

use crate::cli_util::{
    abbrev_oid, build_pathspec, current_unix_seconds, normalize_repo_pathspec_args,
    parse_reflog_approxidate_now, peel_to_commit, resolve_rev, CliError, IdentResolver,
};
use crate::cmd::diff::{parse_diff_opt, render_tree_diff, DiffCliOpts};
use crate::cmd::merge::{
    empty_tree_oid, flatten_tree_leaves, read_commit, write_tree_from_leaves,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{
    checkout_tree, status, CheckoutTreeOptions, Index, IndexWriteOptions, StatData, StatusOptions,
    StatusState,
};
use rgit_merge_rebase::{
    apply_merge_to_worktree, create_branch, merge_trees, stash_apply, stash_branch, stash_clear,
    stash_drop, stash_list, stash_pop, stash_push_with_options, stash_store, BranchOptions,
    MergeOptions, MergeStatus, StashPushOptions,
};
use rgit_object::{hash_object, Commit, FileMode, ObjectId, ObjectKind, Signature, Timestamp};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Head, IgnoreStack, Pathspec, RefName};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

// ===========================================================================
// Usage strings (matching Git 2.39.5 `builtin/stash.c`)
// ===========================================================================

const USAGE_STASH_MAIN: &str = "\
usage: git stash list [<log-options>]
   or: git stash show [-u | --include-untracked | --only-untracked] [<diff-options>] [<stash>]
   or: git stash drop [-q | --quiet] [<stash>]
   or: git stash pop [--index] [-q | --quiet] [<stash>]
   or: git stash apply [--index] [-q | --quiet] [<stash>]
   or: git stash branch <branchname> [<stash>]
   or: git stash [push [-p | --patch] [-S | --staged] [-k | --[no-]keep-index] [-q | --quiet]
                 [-u | --include-untracked] [-a | --all] [(-m | --message) <message>]
                 [--pathspec-from-file=<file> [--pathspec-file-nul]]
                 [--] [<pathspec>...]]
   or: git stash save [-p | --patch] [-S | --staged] [-k | --[no-]keep-index] [-q | --quiet]
                 [-u | --include-untracked] [-a | --all] [<message>]
   or: git stash clear
   or: git stash create [<message>]
   or: git stash store [(-m | --message) <message>] [-q | --quiet] <commit>";

const USAGE_STASH_PUSH: &str = "\
usage: git stash [push [-p | --patch] [-S | --staged] [-k | --[no-]keep-index] [-q | --quiet]
                 [-u | --include-untracked] [-a | --all] [(-m | --message) <message>]
                 [--pathspec-from-file=<file> [--pathspec-file-nul]]
                 [--] [<pathspec>...]]";

const USAGE_STASH_SAVE: &str = "\
usage: git stash save [-p | --patch] [-S | --staged] [-k | --[no-]keep-index] [-q | --quiet]
                 [-u | --include-untracked] [-a | --all] [<message>]";

const USAGE_STASH_LIST: &str = "usage: git stash list [<log-options>]";

const USAGE_STASH_SHOW: &str = "\
usage: git stash show [-u | --include-untracked | --only-untracked] [<diff-options>] [<stash>]";

const USAGE_STASH_DROP: &str = "usage: git stash drop [-q | --quiet] [<stash>]";

const USAGE_STASH_POP: &str = "usage: git stash pop [--index] [-q | --quiet] [<stash>]";

const USAGE_STASH_APPLY: &str = "usage: git stash apply [--index] [-q | --quiet] [<stash>]";

const USAGE_STASH_BRANCH: &str = "usage: git stash branch <branchname> [<stash>]";

const USAGE_STASH_CLEAR: &str = "usage: git stash clear";

const USAGE_STASH_CREATE: &str = "usage: git stash create [<message>]";

const USAGE_STASH_STORE: &str =
    "usage: git stash store [(-m | --message) <message>] [-q | --quiet] <commit>";

fn print_usage_help(usage: &str) -> CliError {
    println!("{}", usage);
    CliError::silent(129)
}

fn unknown_opt_error(opt: &str, usage: &str) -> CliError {
    if let Some(long) = opt.strip_prefix("--") {
        eprintln!("error: unknown option `{}'", long);
    } else if let Some(short) = opt.strip_prefix('-') {
        eprintln!("error: unknown switch `{}'", short);
    } else {
        eprintln!("error: unknown option `{}'", opt);
    }
    eprintln!("{}", usage);
    CliError::silent(129)
}

fn too_many_revisions_error(specs: &[String]) -> CliError {
    let joined = specs
        .iter()
        .map(|s| format!("'{}'", s))
        .collect::<Vec<_>>()
        .join(" ");
    CliError::fail(format!("error: Too many revisions specified: {}", joined))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PushMode {
    Implicit,
    Explicit,
    LegacySave,
}

// ===========================================================================
// `git stash` dispatcher
// ===========================================================================

pub(crate) fn cmd_stash(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    if let Some(first) = args.first().map(String::as_str) {
        if first == "-h" {
            return Err(print_usage_help(USAGE_STASH_MAIN));
        }
        if args.get(1).map(String::as_str) == Some("-h") {
            let sub_usage = match first {
                "push" => Some(USAGE_STASH_PUSH),
                "save" => Some(USAGE_STASH_SAVE),
                "list" => Some(USAGE_STASH_LIST),
                "show" => Some(USAGE_STASH_SHOW),
                "apply" => Some(USAGE_STASH_APPLY),
                "pop" => Some(USAGE_STASH_POP),
                "drop" => Some(USAGE_STASH_DROP),
                "clear" => Some(USAGE_STASH_CLEAR),
                "branch" => Some(USAGE_STASH_BRANCH),
                "create" => Some(USAGE_STASH_CREATE),
                "store" => Some(USAGE_STASH_STORE),
                _ => None,
            };
            if let Some(u) = sub_usage {
                return Err(print_usage_help(u));
            }
        }
    }

    let repo = Repo::open(opts)?;

    if args.is_empty() {
        return cmd_stash_push(opts, &repo, &[], PushMode::Implicit);
    }

    match args[0].as_str() {
        "push" => cmd_stash_push(opts, &repo, &args[1..], PushMode::Explicit),
        "save" => cmd_stash_push(opts, &repo, &args[1..], PushMode::LegacySave),
        "list" => cmd_stash_list(opts, &repo, &args[1..]),
        "show" => cmd_stash_show(&repo, &args[1..]),
        "apply" => cmd_stash_apply_or_pop(opts, &repo, &args[1..], false),
        "pop" => cmd_stash_apply_or_pop(opts, &repo, &args[1..], true),
        "drop" => cmd_stash_drop(&repo, &args[1..]),
        "clear" => cmd_stash_clear(&repo, &args[1..]),
        "branch" => cmd_stash_branch(opts, &repo, &args[1..]),
        "create" => cmd_stash_create(&repo, &args[1..]),
        "store" => cmd_stash_store(&repo, &args[1..]),
        first if first.starts_with('-') => cmd_stash_push(opts, &repo, args, PushMode::Implicit),
        other => Err(CliError::fatal(format!(
            "subcommand wasn't specified; 'push' can't be assumed due to unexpected token '{}'",
            other
        ))),
    }
}

fn cmd_stash_push(
    opts: &GlobalOpts,
    repo: &Repo,
    args: &[String],
    mode: PushMode,
) -> Result<i32, CliError> {
    let usage_str = match mode {
        PushMode::Implicit => USAGE_STASH_MAIN,
        PushMode::Explicit => USAGE_STASH_PUSH,
        PushMode::LegacySave => USAGE_STASH_SAVE,
    };

    let mut include_untracked = false;
    let mut include_all = false;
    let mut keep_index = false;
    let mut staged_only = false;
    let mut patch_mode = false;
    let mut quiet = false;
    let mut message: Option<String> = None;
    let mut pathspec_from_file: Option<PathBuf> = None;
    let mut pathspec_file_nul = false;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        let arg = args[i].as_str();
        if after_dd {
            positional.push(arg.to_string());
            i += 1;
            continue;
        }
        match arg {
            "-h" => return Err(print_usage_help(usage_str)),
            "--" => after_dd = true,
            "-u" | "--include-untracked" => include_untracked = true,
            "--no-include-untracked" => include_untracked = false,
            "-a" | "--all" => include_all = true,
            "--no-all" => include_all = false,
            "-k" | "--keep-index" => keep_index = true,
            "--no-keep-index" => keep_index = false,
            "-S" | "--staged" => staged_only = true,
            "-q" | "--quiet" => quiet = true,
            "-p" | "--patch" => patch_mode = true,
            "-m" | "--message" if mode != PushMode::LegacySave => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-m' requires a value"))?;
                message = Some(v.clone());
            }
            "--pathspec-file-nul" if mode != PushMode::LegacySave => pathspec_file_nul = true,
            "--pathspec-from-file" if mode != PushMode::LegacySave => {
                i += 1;
                let v = args.get(i).ok_or_else(|| {
                    CliError::usage("option '--pathspec-from-file' requires a value")
                })?;
                pathspec_from_file = Some(PathBuf::from(v));
            }
            s if s.starts_with("--message=") && mode != PushMode::LegacySave => {
                message = Some(s["--message=".len()..].to_string());
            }
            s if s.starts_with("-m") && s.len() > 2 && mode != PushMode::LegacySave => {
                message = Some(s[2..].to_string());
            }
            s if s.starts_with("--pathspec-from-file=") && mode != PushMode::LegacySave => {
                pathspec_from_file = Some(PathBuf::from(&s["--pathspec-from-file=".len()..]));
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(unknown_opt_error(s, usage_str));
            }
            _ => {
                if mode == PushMode::Implicit {
                    return Err(CliError::fatal(format!(
                        "subcommand wasn't specified; 'push' can't be assumed due to unexpected token '{}'",
                        arg
                    )));
                }
                positional.push(arg.to_string());
            }
        }
        i += 1;
    }

    let _ = repo.work_tree()?;

    if pathspec_from_file.is_some() && patch_mode {
        return Err(CliError::fatal(
            "options '--pathspec-from-file' and '--patch' cannot be used together",
        ));
    }
    if pathspec_file_nul && pathspec_from_file.is_none() {
        return Err(CliError::fatal(
            "the option '--pathspec-file-nul' requires '--pathspec-from-file'",
        ));
    }
    if mode != PushMode::LegacySave && pathspec_from_file.is_some() && !positional.is_empty() {
        return Err(CliError::fatal(
            "'--pathspec-from-file' and pathspec arguments cannot be used together",
        ));
    }

    // Check unborn HEAD before touching `.git/index` (which may not exist yet).
    let head = repo.refs().read_head()?;
    let Some(head_oid) = head.id() else {
        if !quiet {
            eprintln!("You do not have the initial commit yet");
        }
        return Err(CliError::silent(1));
    };

    let mut index = match repo.index() {
        Ok(idx) => idx,
        Err(e) if e.message.contains("No such file") => Index::new(),
        Err(e) => return Err(e),
    };

    let pathspec = if mode == PushMode::LegacySave {
        if !positional.is_empty() && message.is_none() {
            message = Some(positional.join(" "));
        }
        None
    } else if !positional.is_empty() || pathspec_from_file.is_some() {
        let normalized = normalize_repo_pathspec_args(repo, &positional)?;
        Some(build_pathspec(
            opts,
            repo.prefix(),
            &normalized,
            pathspec_from_file.as_deref(),
            pathspec_file_nul,
        )?)
    } else {
        None
    };

    // When pathspecs are specified without `-u`/`-a`, verify each positive pathspec item matches
    // at least one tracked file in the index or HEAD (upstream `builtin/stash.c:do_push_stash`).
    if let Some(ref ps) = pathspec {
        if !include_untracked && !include_all {
            let head_commit = read_commit(repo.odb(), &head_oid)?;
            let head_leaves = flatten_tree_leaves(repo.odb(), head_commit.tree())?;
            validate_stash_pathspecs_tracked(opts, repo, &index, &head_leaves, ps, quiet)?;
        }
    }

    if patch_mode {
        let has_changes = has_local_changes_for_stash(
            repo,
            &index,
            &head_oid,
            pathspec.as_ref(),
            include_untracked,
            include_all,
            staged_only,
        )?;
        if !has_changes {
            if !quiet {
                println!("No local changes to save");
            }
            return Ok(0);
        }
        return Err(CliError::fatal("interactive --patch stash is not supported"));
    }

    // Materialize/normalize skip-worktree entries temporarily so `stash_push_with_options` treats
    // skip-worktree files as matching the index rather than deleted/modified in the worktree.
    // `SkipWorktreeGuard` guarantees restoration on early error, no-op stash, and for untouched
    // skip-worktree entries on successful stash push.
    let (skip_paths, mut skip_guard) =
        prepare_skip_worktree_entries(repo, &index, &head_oid, pathspec.as_ref())?;

    let sig = resolve_stash_push_signature(repo);
    let push_opts = StashPushOptions {
        message: message.clone(),
        include_untracked,
        include_all,
        keep_index,
        staged_only,
        pathspec,
        signature: sig,
    };

    let push_res =
        stash_push_with_options(repo.paths(), repo.odb(), repo.refs(), &mut index, &push_opts);

    match push_res {
        Ok(Some(_oid)) => {
            let restored_paths = skip_guard.restore_after_success();
            // Re-apply skip-worktree flags preserved across the stash reset, and invalidate stat
            // cache for any entry whose local worktree state was restored.
            if !skip_paths.is_empty() {
                let mut changed = false;
                for entry in index.entries_mut() {
                    if entry.stage() == 0 && skip_paths.contains(entry.path()) {
                        if !entry.flags().skip_worktree() {
                            entry.flags_mut().set_skip_worktree(true);
                            changed = true;
                        }
                        if restored_paths.contains(entry.path()) {
                            entry.set_stat(StatData::default());
                            changed = true;
                        }
                    }
                }
                if changed {
                    index.write_and_update_mtime(
                        repo.index_path(),
                        &IndexWriteOptions::default(),
                    )?;
                }
            }
            if !quiet {
                let list = stash_list(repo.paths(), repo.refs())?;
                if let Some(top) = list.first() {
                    println!("Saved working directory and index state {}", top.message);
                } else {
                    println!("Saved working directory and index state");
                }
            }
            Ok(0)
        }
        Ok(None) => {
            skip_guard.restore_all();
            if !quiet {
                println!("No local changes to save");
            }
            Ok(0)
        }
        Err(e) => {
            skip_guard.restore_all();
            if quiet {
                Ok(1)
            } else {
                Err(CliError::from(e))
            }
        }
    }
}

fn validate_stash_pathspecs_tracked(
    opts: &GlobalOpts,
    repo: &Repo,
    index: &Index,
    head_leaves: &BTreeMap<Vec<u8>, (FileMode, ObjectId)>,
    ps: &Pathspec,
    quiet: bool,
) -> Result<(), CliError> {
    for raw in ps.patterns() {
        let trimmed = raw.trim();
        if trimmed.starts_with(":!")
            || trimmed.starts_with(":^")
            || trimmed.starts_with(":(exclude")
        {
            continue;
        }
        let single = build_pathspec(opts, repo.prefix(), &[raw.clone()], None, false)?;
        let matched_index = index
            .entries()
            .iter()
            .any(|e| e.stage() == 0 && !e.flags().intent_to_add() && single.matches(e.path(), false));
        let matched_head = head_leaves.keys().any(|p| single.matches(p, false));
        if !matched_index && !matched_head {
            if !quiet {
                eprintln!(
                    "error: pathspec '{}' did not match any file(s) known to git",
                    raw
                );
                eprintln!("Did you forget to 'git add'?");
            }
            return Err(CliError::silent(1));
        }
    }
    Ok(())
}

struct SkipWorktreeRestore {
    repo_path: Vec<u8>,
    head_matches_index: bool,
    action: SkipWorktreeRestoreAction,
}

enum SkipWorktreeRestoreAction {
    Remove {
        path: PathBuf,
        created_dirs: Vec<PathBuf>,
    },
    RestoreFile {
        path: PathBuf,
        bytes: Vec<u8>,
        mode: u32,
    },
    RestoreSymlink {
        path: PathBuf,
        target: PathBuf,
    },
}

#[derive(Default)]
struct SkipWorktreeGuard {
    restores: Vec<SkipWorktreeRestore>,
}

impl SkipWorktreeGuard {
    fn restore_all(&mut self) {
        let restores = std::mem::take(&mut self.restores);
        for r in restores.into_iter().rev() {
            apply_skip_worktree_restore(&r.action);
        }
    }

    fn restore_after_success(&mut self) -> BTreeSet<Vec<u8>> {
        let restores = std::mem::take(&mut self.restores);
        let mut restored_paths = BTreeSet::new();
        for r in restores.into_iter().rev() {
            if r.head_matches_index {
                // HEAD == index: this skip-worktree entry was not staged-and-reset by the stash,
                // so preserve its pre-existing local worktree file, symlink, or absence on disk.
                apply_skip_worktree_restore(&r.action);
                restored_paths.insert(r.repo_path);
            } else {
                match r.action {
                    SkipWorktreeRestoreAction::Remove { path, created_dirs } => {
                        // HEAD != index and the file was absent on disk (e.g. sparse checkout /
                        // `t3903` skip-worktree test): keep whatever `stash_push_with_options`
                        // wrote during reset (HEAD blob for modified entry, or absent for newly
                        // staged entry). If absent after reset, prune any empty parent dirs we
                        // created during temporary materialization.
                        if fs::symlink_metadata(&path).is_err() {
                            for dir in &created_dirs {
                                let _ = fs::remove_dir(dir);
                            }
                        }
                    }
                    action @ (SkipWorktreeRestoreAction::RestoreFile { .. }
                    | SkipWorktreeRestoreAction::RestoreSymlink { .. }) => {
                        // Local on-disk edits on a skip-worktree file were NOT saved into the
                        // stash (we materialized the index blob); restore them so user edits are
                        // never silently lost.
                        apply_skip_worktree_restore(&action);
                        restored_paths.insert(r.repo_path);
                    }
                }
            }
        }
        restored_paths
    }
}

impl Drop for SkipWorktreeGuard {
    fn drop(&mut self) {
        if !self.restores.is_empty() {
            self.restore_all();
        }
    }
}

fn collect_missing_parent_dirs(wt: &Path, fs_path: &Path) -> Vec<PathBuf> {
    let mut missing = Vec::new();
    let mut cur = fs_path.parent();
    while let Some(dir) = cur {
        if dir == wt || fs::symlink_metadata(dir).is_ok() {
            break;
        }
        missing.push(dir.to_path_buf());
        cur = dir.parent();
    }
    missing
}

fn prepare_skip_worktree_entries(
    repo: &Repo,
    index: &Index,
    head_oid: &ObjectId,
    pathspec: Option<&Pathspec>,
) -> Result<(BTreeSet<Vec<u8>>, SkipWorktreeGuard), CliError> {
    if !index
        .entries()
        .iter()
        .any(|e| e.stage() == 0 && e.flags().skip_worktree())
    {
        return Ok((BTreeSet::new(), SkipWorktreeGuard::default()));
    }

    let wt = repo.work_tree()?;
    let head_commit = read_commit(repo.odb(), head_oid)?;
    let head_leaves = flatten_tree_leaves(repo.odb(), head_commit.tree())?;
    let mut skip_paths = BTreeSet::new();
    let mut guard = SkipWorktreeGuard::default();

    for entry in index.entries() {
        if entry.stage() != 0 || !entry.flags().skip_worktree() {
            continue;
        }
        skip_paths.insert(entry.path().to_vec());
        if let Some(ps) = pathspec {
            if !ps.matches(entry.path(), false) {
                continue;
            }
        }
        let head_matches_index = match (
            FileMode::from_octal(entry.mode()),
            head_leaves.get(entry.path()),
        ) {
            (Some(idx_mode), Some(&(head_mode, head_blob_oid))) => {
                idx_mode == head_mode && *entry.id() == head_blob_oid
            }
            _ => false,
        };

        let fs_path = super::index::join_wt(wt, entry.path());
        let action = match fs::symlink_metadata(&fs_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    let target = fs::read_link(&fs_path)?;
                    let oid = hash_object(ObjectKind::Blob, target.as_os_str().as_bytes());
                    if !entry.is_symlink() || oid != *entry.id() {
                        Some(SkipWorktreeRestoreAction::RestoreSymlink {
                            path: fs_path.clone(),
                            target,
                        })
                    } else {
                        None
                    }
                } else if meta.is_file() {
                    let data = fs::read(&fs_path)?;
                    let oid = hash_object(ObjectKind::Blob, &data);
                    #[cfg(unix)]
                    let perm_mode = {
                        use std::os::unix::fs::PermissionsExt;
                        meta.permissions().mode()
                    };
                    #[cfg(not(unix))]
                    let perm_mode = 0o644;
                    let is_exec = (perm_mode & 0o111) != 0;
                    let cur_mode = if is_exec { 0o100755 } else { 0o100644 };
                    if oid != *entry.id() || cur_mode != entry.mode() {
                        Some(SkipWorktreeRestoreAction::RestoreFile {
                            path: fs_path.clone(),
                            bytes: data,
                            mode: perm_mode,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            Err(e) if super::index::is_missing_err(&e) => {
                let created_dirs = collect_missing_parent_dirs(wt, &fs_path);
                Some(SkipWorktreeRestoreAction::Remove {
                    path: fs_path.clone(),
                    created_dirs,
                })
            }
            Err(e) => return Err(CliError::from(e)),
        };

        if let Some(action) = action {
            if let Some(obj) = repo.odb().read(entry.id())? {
                guard.restores.push(SkipWorktreeRestore {
                    repo_path: entry.path().to_vec(),
                    head_matches_index,
                    action,
                });
                if let Some(parent) = fs_path.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                let _ = fs::remove_file(&fs_path);
                if entry.mode() == 0o120000 {
                    #[cfg(unix)]
                    {
                        use std::ffi::OsStr;
                        let target = OsStr::from_bytes(obj.data());
                        std::os::unix::fs::symlink(target, &fs_path)?;
                    }
                } else {
                    fs::write(&fs_path, obj.data())?;
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        let mode = if entry.mode() == 0o100755 { 0o755 } else { 0o644 };
                        fs::set_permissions(&fs_path, fs::Permissions::from_mode(mode))?;
                    }
                }
            }
        }
    }

    Ok((skip_paths, guard))
}

fn apply_skip_worktree_restore(action: &SkipWorktreeRestoreAction) {
    match action {
        SkipWorktreeRestoreAction::Remove { path, created_dirs } => {
            let _ = fs::remove_file(path);
            for dir in created_dirs {
                let _ = fs::remove_dir(dir);
            }
        }
        SkipWorktreeRestoreAction::RestoreFile { path, bytes, mode } => {
            let _ = fs::remove_file(path);
            if fs::write(path, bytes).is_ok() {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(path, fs::Permissions::from_mode(*mode));
                }
            }
        }
        SkipWorktreeRestoreAction::RestoreSymlink { path, target } => {
            let _ = fs::remove_file(path);
            #[cfg(unix)]
            {
                let _ = std::os::unix::fs::symlink(target, path);
            }
        }
    }
}

fn has_local_changes_for_stash(
    repo: &Repo,
    index: &Index,
    head_oid: &ObjectId,
    pathspec: Option<&Pathspec>,
    include_untracked: bool,
    include_all: bool,
    staged_only: bool,
) -> Result<bool, CliError> {
    let wt = repo.work_tree()?;
    let head_commit = read_commit(repo.odb(), head_oid)?;
    let head_leaves = flatten_tree_leaves(repo.odb(), head_commit.tree())?;

    let mut index_leaves: BTreeMap<Vec<u8>, (FileMode, ObjectId)> = BTreeMap::new();
    let mut skip_worktree_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    for entry in index.entries() {
        if entry.stage() != 0 || entry.flags().intent_to_add() {
            continue;
        }
        let mode = FileMode::from_octal(entry.mode())
            .ok_or_else(|| CliError::fatal(format!("invalid mode {:o}", entry.mode())))?;
        index_leaves.insert(entry.path().to_vec(), (mode, *entry.id()));
        if entry.flags().skip_worktree() {
            skip_worktree_paths.insert(entry.path().to_vec());
        }
    }

    for path in head_leaves.keys().chain(index_leaves.keys()) {
        if let Some(ps) = pathspec {
            if !ps.matches(path, false) {
                continue;
            }
        }
        if head_leaves.get(path) != index_leaves.get(path) {
            return Ok(true);
        }
        if !staged_only && !skip_worktree_paths.contains(path) {
            if let Some(&(idx_mode, idx_oid)) = index_leaves.get(path) {
                let fs_path = super::index::join_wt(wt, path);
                match fs::symlink_metadata(&fs_path) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        let target = fs::read_link(&fs_path)?;
                        let oid = hash_object(ObjectKind::Blob, target.as_os_str().as_bytes());
                        if idx_mode != FileMode::Symlink || oid != idx_oid {
                            return Ok(true);
                        }
                    }
                    Ok(meta) if meta.is_file() => {
                        let bytes = fs::read(&fs_path)?;
                        let oid = hash_object(ObjectKind::Blob, &bytes);
                        #[cfg(unix)]
                        let is_exec = {
                            use std::os::unix::fs::PermissionsExt;
                            (meta.permissions().mode() & 0o111) != 0
                        };
                        #[cfg(not(unix))]
                        let is_exec = false;
                        let mode = if is_exec {
                            FileMode::Executable
                        } else {
                            FileMode::Regular
                        };
                        if oid != idx_oid || mode != idx_mode {
                            return Ok(true);
                        }
                    }
                    Err(e) if super::index::is_missing_err(&e) => return Ok(true),
                    _ => {}
                }
            }
        }
    }

    if !staged_only && (include_untracked || include_all) {
        let mut idx_copy = index.clone();
        let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;
        let st = status(
            repo.paths(),
            repo.odb(),
            repo.refs(),
            &mut idx_copy,
            &ignore,
            &StatusOptions {
                untracked: Some(2),
                show_ignored: include_all,
                may_write_index: false,
                ..StatusOptions::default()
            },
        )?;
        for e in &st.entries {
            let is_untracked = e.worktree_state == StatusState::Untracked
                || (include_all && e.worktree_state == StatusState::Ignored);
            if is_untracked && pathspec.map_or(true, |ps| ps.matches(&e.path, false)) {
                return Ok(true);
            }
        }
    }

    Ok(false)
}

fn fallback_stash_signature() -> Signature {
    let ts = std::env::var("GIT_COMMITTER_DATE")
        .ok()
        .and_then(|s| Timestamp::parse(s.trim().strip_prefix('@').unwrap_or(s.trim())).ok())
        .unwrap_or_else(|| Timestamp::new(current_unix_seconds(), 0));
    Signature::new("git stash", "git@stash", ts)
}

fn resolve_stash_push_signature(repo: &Repo) -> Option<Signature> {
    let resolver = IdentResolver::new(repo.config());
    let author = resolver.resolve_author(None, None);
    let committer = resolver.resolve_committer(None);
    match (author, committer) {
        (Ok(a), Ok(c)) => {
            if a.name() == c.name() && a.email() == c.email() && a.when() == c.when() {
                Some(a)
            } else {
                // Let `rgit-merge-rebase` resolve distinct `GIT_AUTHOR_*` and `GIT_COMMITTER_*`.
                None
            }
        }
        _ => Some(fallback_stash_signature()),
    }
}

fn cmd_stash_list(opts: &GlobalOpts, repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    for arg in args {
        if arg == "--" {
            break;
        }
        if arg == "-h" {
            return Err(print_usage_help(USAGE_STASH_LIST));
        }
    }

    if repo.refs().resolve("refs/stash")?.is_none() && !repo.refs().reflog_exists("refs/stash") {
        return Ok(0);
    }

    let mut forwarded = Vec::with_capacity(args.len() + 7);
    forwarded.push("--format=%gd: %gs".to_string());
    forwarded.push("-g".to_string());
    forwarded.push("--first-parent".to_string());
    forwarded.push("-m".to_string());

    if let Some(dd_pos) = args.iter().position(|a| a == "--") {
        forwarded.extend(args[..dd_pos].iter().cloned());
        forwarded.push("refs/stash".to_string());
        forwarded.extend(args[dd_pos..].iter().cloned());
    } else {
        forwarded.extend(args.iter().cloned());
        forwarded.push("refs/stash".to_string());
        forwarded.push("--".to_string());
    }

    crate::cmd::rev::cmd_log(opts, &forwarded, false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StashUntrackedMode {
    None,
    Include,
    Only,
}

fn cmd_stash_show(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let mut diff_opts = DiffCliOpts::default();
    let cfg_include = repo
        .config()
        .get_bool("stash.showincludeuntracked")
        .and_then(|r| r.ok())
        .unwrap_or(false);
    let mut untracked_mode = if cfg_include {
        StashUntrackedMode::Include
    } else {
        StashUntrackedMode::None
    };
    let mut saw_diff_opt = false;
    let mut specs: Vec<String> = Vec::new();
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if !after_dd {
            if arg == "-h" {
                return Err(print_usage_help(USAGE_STASH_SHOW));
            }
            if arg == "--" {
                after_dd = true;
                i += 1;
                continue;
            }
            if arg == "-u" || arg == "--include-untracked" {
                untracked_mode = StashUntrackedMode::Include;
                i += 1;
                continue;
            }
            if arg == "--no-include-untracked" {
                untracked_mode = StashUntrackedMode::None;
                i += 1;
                continue;
            }
            if arg == "--only-untracked" {
                untracked_mode = StashUntrackedMode::Only;
                i += 1;
                continue;
            }
            if parse_diff_opt(args, &mut i, &mut diff_opts)? {
                saw_diff_opt = true;
                continue;
            }
            if arg.starts_with('-') && arg.len() > 1 {
                return Err(unknown_opt_error(arg, USAGE_STASH_SHOW));
            }
        }
        specs.push(arg.to_string());
        i += 1;
    }

    if specs.len() > 1 {
        return Err(too_many_revisions_error(&specs));
    }
    let stash_spec = specs.into_iter().next();

    if !saw_diff_opt && !diff_opts.any_format_explicit {
        let show_stat = repo
            .config()
            .get_bool("stash.showstat")
            .and_then(|r| r.ok())
            .unwrap_or(true);
        let show_patch = repo
            .config()
            .get_bool("stash.showpatch")
            .and_then(|r| r.ok())
            .unwrap_or(false);
        if !show_stat && !show_patch {
            return Ok(0);
        }
        diff_opts.stat = show_stat;
        diff_opts.patch = show_patch;
        diff_opts.any_format_explicit = true;
    } else if !diff_opts.any_format_explicit {
        diff_opts.patch = true;
        diff_opts.any_format_explicit = true;
    }

    let stash_oid = resolve_stash_arg_oid(repo, stash_spec.as_deref())?;
    let stash_commit = read_commit(repo.odb(), &stash_oid)?;
    let parents = stash_commit.parents();
    if parents.len() < 2 {
        return Err(CliError::fatal(format!(
            "'{}' is not a stash-like commit",
            stash_spec.as_deref().unwrap_or("stash@{0}")
        )));
    }
    let base_tree = *read_commit(repo.odb(), &parents[0])?.tree();
    let w_tree = *stash_commit.tree();

    let effective_new_tree = match untracked_mode {
        StashUntrackedMode::Only => {
            if let Some(u_oid) = parents.get(2) {
                *read_commit(repo.odb(), u_oid)?.tree()
            } else {
                empty_tree_oid()
            }
        }
        StashUntrackedMode::Include => {
            if let Some(u_oid) = parents.get(2) {
                let u_tree = *read_commit(repo.odb(), u_oid)?.tree();
                merge_trees_overlay(repo.odb(), &w_tree, &u_tree)?
            } else {
                w_tree
            }
        }
        StashUntrackedMode::None => w_tree,
    };

    let old_tree = if untracked_mode == StashUntrackedMode::Only {
        None
    } else {
        Some(&base_tree)
    };
    let mut out = io::stdout().lock();
    let _ = render_tree_diff(
        repo,
        old_tree,
        Some(&effective_new_tree),
        None,
        &diff_opts,
        &mut out,
    )?;
    Ok(0)
}

fn cmd_stash_apply_or_pop(
    opts: &GlobalOpts,
    repo: &Repo,
    args: &[String],
    pop: bool,
) -> Result<i32, CliError> {
    let usage_str = if pop { USAGE_STASH_POP } else { USAGE_STASH_APPLY };
    let mut restore_index = false;
    let mut quiet = false;
    let mut specs: Vec<String> = Vec::new();
    let mut after_dd = false;

    for arg in args {
        if !after_dd {
            match arg.as_str() {
                "-h" => return Err(print_usage_help(usage_str)),
                "--" => {
                    after_dd = true;
                    continue;
                }
                "--index" => {
                    restore_index = true;
                    continue;
                }
                "-q" | "--quiet" => {
                    quiet = true;
                    continue;
                }
                s if s.starts_with('-') && s.len() > 1 => {
                    return Err(unknown_opt_error(s, usage_str));
                }
                _ => {}
            }
        }
        specs.push(arg.clone());
    }

    if specs.len() > 1 {
        return Err(too_many_revisions_error(&specs));
    }
    let stash_spec = specs.into_iter().next();

    let _ = repo.work_tree()?;

    let mut index = repo.index()?;
    let maybe_idx = parse_stash_index_spec(repo, stash_spec.as_deref())?;

    if let Some(idx_num) = maybe_idx {
        let entries = stash_list(repo.paths(), repo.refs())?;
        let target_entry = entries.get(idx_num).cloned().ok_or_else(|| {
            CliError::fatal(format!("stash@{{{}}} is not a valid reference", idx_num))
        })?;
        if let Some(code) = check_stash_skip_worktree_overwrites(repo, &index, &target_entry.id)? {
            return Ok(code);
        }
        if pop {
            match stash_pop(
                repo.paths(),
                repo.odb(),
                repo.refs(),
                &mut index,
                Some(idx_num),
                restore_index,
            ) {
                Ok(()) => {
                    if !quiet {
                        print_stash_status(opts)?;
                        println!(
                            "Dropped stash@{{{}}} ({})",
                            idx_num,
                            target_entry.id.to_hex()
                        );
                    }
                    Ok(0)
                }
                Err(rgit_merge_rebase::Error::Conflicts(paths)) => {
                    for p in &paths {
                        println!("CONFLICT (content): Merge conflict in {}", p);
                    }
                    eprintln!("The stash entry is kept in case you need it again.");
                    Ok(1)
                }
                Err(e) => Err(CliError::from(e)),
            }
        } else {
            match stash_apply(
                repo.paths(),
                repo.odb(),
                repo.refs(),
                &mut index,
                Some(idx_num),
                restore_index,
            ) {
                Ok(()) => {
                    if !quiet {
                        print_stash_status(opts)?;
                    }
                    Ok(0)
                }
                Err(rgit_merge_rebase::Error::Conflicts(paths)) => {
                    for p in &paths {
                        println!("CONFLICT (content): Merge conflict in {}", p);
                    }
                    Ok(1)
                }
                Err(e) => Err(CliError::from(e)),
            }
        }
    } else {
        // Explicit commit OID (e.g. from `git stash create`).
        if pop {
            return Err(CliError::fatal(format!(
                "'{}' is not a stash reference",
                stash_spec.as_deref().unwrap_or("")
            )));
        }
        let oid = resolve_stash_arg_oid(repo, stash_spec.as_deref())?;
        if let Some(code) = check_stash_skip_worktree_overwrites(repo, &index, &oid)? {
            return Ok(code);
        }
        match apply_stash_commit_direct(repo, &mut index, &oid, restore_index) {
            Ok(()) => {
                if !quiet {
                    print_stash_status(opts)?;
                }
                Ok(0)
            }
            Err(e) if e.code == 1 => Ok(1),
            Err(e) => Err(e),
        }
    }
}

fn check_stash_skip_worktree_overwrites(
    repo: &Repo,
    index: &Index,
    stash_oid: &ObjectId,
) -> Result<Option<i32>, CliError> {
    let skip_entries: Vec<&rgit_index_worktree::IndexEntry> = index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0 && e.flags().skip_worktree())
        .collect();
    if skip_entries.is_empty() {
        return Ok(None);
    }
    let wt = repo.work_tree()?;
    let w_commit = read_commit(repo.odb(), stash_oid)?;
    let Some(&base_cid) = w_commit.parents().first() else {
        return Ok(None);
    };
    let b_commit = read_commit(repo.odb(), &base_cid)?;
    let b_flat = super::index::flatten_tree(repo.odb(), b_commit.tree())?;
    let w_flat = super::index::flatten_tree(repo.odb(), w_commit.tree())?;

    let mut overwritten: Vec<String> = Vec::new();
    for entry in skip_entries {
        let rel = entry.path();
        if b_flat.get(rel) == w_flat.get(rel) {
            continue;
        }
        let fs_path = super::index::join_wt(wt, rel);
        match fs::symlink_metadata(&fs_path) {
            Ok(meta) => {
                let dirty = if meta.is_dir() {
                    true
                } else if meta.file_type().is_symlink() {
                    let target = fs::read_link(&fs_path)?;
                    let oid = rgit_object::hash_object(
                        rgit_object::ObjectKind::Blob,
                        target.as_os_str().as_bytes(),
                    );
                    !entry.is_symlink() || oid != *entry.id()
                } else {
                    let data = fs::read(&fs_path)?;
                    let oid = rgit_object::hash_object(rgit_object::ObjectKind::Blob, &data);
                    oid != *entry.id()
                };
                if dirty {
                    overwritten.push(String::from_utf8_lossy(rel).into_owned());
                }
            }
            Err(e) if super::index::is_missing_err(&e) => {}
            Err(e) => return Err(CliError::from(e)),
        }
    }

    if !overwritten.is_empty() {
        eprintln!("error: Your local changes to the following files would be overwritten by merge:");
        for p in &overwritten {
            eprintln!("\t{}", p);
        }
        eprintln!("Please commit your changes or stash them before you merge.");
        eprintln!("Aborting");
        return Ok(Some(1));
    }

    Ok(None)
}

fn cmd_stash_drop(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let mut quiet = false;
    let mut specs: Vec<String> = Vec::new();
    let mut after_dd = false;

    for arg in args {
        if !after_dd {
            match arg.as_str() {
                "-h" => return Err(print_usage_help(USAGE_STASH_DROP)),
                "--" => {
                    after_dd = true;
                    continue;
                }
                "-q" | "--quiet" => {
                    quiet = true;
                    continue;
                }
                s if s.starts_with('-') && s.len() > 1 => {
                    return Err(unknown_opt_error(s, USAGE_STASH_DROP));
                }
                _ => {}
            }
        }
        specs.push(arg.clone());
    }

    if specs.len() > 1 {
        return Err(too_many_revisions_error(&specs));
    }
    let stash_spec = specs.into_iter().next();

    let idx = parse_stash_index_spec(repo, stash_spec.as_deref())?.ok_or_else(|| {
        CliError::fatal(format!(
            "'{}' is not a stash reference",
            stash_spec.as_deref().unwrap_or("")
        ))
    })?;
    let entries = stash_list(repo.paths(), repo.refs())?;
    let oid = entries
        .get(idx)
        .map(|e| e.id)
        .ok_or_else(|| CliError::fatal(format!("stash@{{{}}} is not a valid reference", idx)))?;

    stash_drop(repo.paths(), repo.refs(), Some(idx))?;
    if !quiet {
        let label = stash_spec
            .as_deref()
            .filter(|s| s.starts_with("stash@{"))
            .map(str::to_string)
            .unwrap_or_else(|| format!("stash@{{{}}}", idx));
        println!("Dropped {} ({})", label, oid.to_hex());
    }
    Ok(0)
}

fn cmd_stash_clear(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    if let Some(first) = args.first().map(String::as_str) {
        if first == "-h" {
            return Err(print_usage_help(USAGE_STASH_CLEAR));
        }
        if first.starts_with('-') {
            return Err(unknown_opt_error(first, USAGE_STASH_CLEAR));
        }
    }
    if !args.is_empty() {
        return Err(CliError::usage(USAGE_STASH_CLEAR));
    }
    stash_clear(repo.paths(), repo.refs())?;
    Ok(0)
}

fn cmd_stash_branch(opts: &GlobalOpts, repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let mut positional: Vec<String> = Vec::new();
    let mut after_dd = false;

    for arg in args {
        if !after_dd {
            if arg == "-h" {
                return Err(print_usage_help(USAGE_STASH_BRANCH));
            }
            if arg == "--" {
                after_dd = true;
                continue;
            }
            if arg.starts_with('-') && arg.len() > 1 {
                return Err(unknown_opt_error(arg, USAGE_STASH_BRANCH));
            }
        }
        positional.push(arg.clone());
    }

    if positional.is_empty() {
        eprintln!("No branch name specified");
        return Err(CliError::silent(1));
    }

    let branch_name = &positional[0];
    let stash_specs = &positional[1..];
    if stash_specs.len() > 1 {
        return Err(too_many_revisions_error(stash_specs));
    }
    let stash_spec = stash_specs.first().map(String::as_str);

    let _ = repo.work_tree()?;

    let maybe_idx = parse_stash_index_spec(repo, stash_spec)?;
    if let Some(idx) = maybe_idx {
        let entries = stash_list(repo.paths(), repo.refs())?;
        let stash_oid = entries
            .get(idx)
            .map(|e| e.id)
            .ok_or_else(|| CliError::fatal(format!("stash@{{{}}} is not a valid reference", idx)))?;

        let mut index = repo.index()?;
        match stash_branch(
            repo.paths(),
            repo.odb(),
            repo.refs(),
            &mut index,
            branch_name,
            Some(idx),
        ) {
            Ok(_base) => {
                println!("Switched to a new branch '{}'", branch_name);
                print_stash_status(opts)?;
                println!("Dropped stash@{{{}}} ({})", idx, stash_oid.to_hex());
                Ok(0)
            }
            Err(rgit_merge_rebase::Error::Conflicts(paths)) => {
                for p in &paths {
                    println!("CONFLICT (content): Merge conflict in {}", p);
                }
                eprintln!("The stash entry is kept in case you need it again.");
                Ok(1)
            }
            Err(e) => Err(CliError::from(e)),
        }
    } else {
        // Explicit stash-like commit (e.g. from `git stash create`): create branch at `stash^1`,
        // apply with `--index`, and do NOT drop from `refs/stash`.
        let short = branch_name
            .strip_prefix("refs/heads/")
            .unwrap_or(branch_name);
        if !RefName::is_valid_branch_name(short) {
            return Err(CliError::fatal(format!(
                "'{}' is not a valid branch name",
                branch_name
            )));
        }
        let full_branch = format!("refs/heads/{}", short);
        if repo.refs().read(&full_branch)?.is_some() {
            return Err(CliError::fatal(format!(
                "a branch named '{}' already exists",
                short
            )));
        }

        let stash_oid = resolve_stash_arg_oid(repo, stash_spec)?;
        let stash_commit = read_commit(repo.odb(), &stash_oid)?;
        let parents = stash_commit.parents();
        if parents.len() < 2 {
            return Err(CliError::fatal(format!(
                "'{}' is not a stash-like commit",
                stash_spec.unwrap_or("")
            )));
        }
        let base_oid = parents[0];
        let base_tree = *read_commit(repo.odb(), &base_oid)?.tree();

        let head_tree = match repo.refs().resolve("HEAD")? {
            Some(h) => {
                let hc = read_commit(repo.odb(), &h)?;
                Some(*hc.tree())
            }
            None => None,
        };

        let mut index = repo.index()?;
        checkout_tree(
            repo.paths(),
            repo.odb(),
            &mut index,
            head_tree.as_ref(),
            &base_tree,
            &CheckoutTreeOptions::default(),
        )?;

        create_branch(
            repo.paths(),
            repo.refs(),
            short,
            Some(base_oid),
            &BranchOptions {
                switch: true,
                ..BranchOptions::default()
            },
        )?;

        match apply_stash_commit_direct(repo, &mut index, &stash_oid, true) {
            Ok(()) => {
                println!("Switched to a new branch '{}'", short);
                print_stash_status(opts)?;
                Ok(0)
            }
            Err(e) if e.code == 1 => Ok(1),
            Err(e) => Err(e),
        }
    }
}

fn cmd_stash_create(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    if args.first().map(String::as_str) == Some("-h") {
        return Err(print_usage_help(USAGE_STASH_CREATE));
    }
    let _ = repo.work_tree()?;
    let msg = if args.is_empty() {
        None
    } else {
        Some(args.join(" "))
    };
    let index = repo.index()?;
    if let Some(oid) = create_unreferenced_stash_commit(repo, &index, msg.as_deref())? {
        println!("{}", oid.to_hex());
    }
    Ok(0)
}

fn cmd_stash_store(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let mut message: Option<String> = None;
    let mut quiet = false;
    let mut commit_spec: Option<String> = None;
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if !after_dd {
            match arg {
                "-h" => return Err(print_usage_help(USAGE_STASH_STORE)),
                "--" => {
                    after_dd = true;
                    i += 1;
                    continue;
                }
                "-m" | "--message" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '-m' requires a value"))?;
                    message = Some(v.clone());
                    i += 1;
                    continue;
                }
                "-q" | "--quiet" => {
                    quiet = true;
                    i += 1;
                    continue;
                }
                s if s.starts_with("--message=") => {
                    message = Some(s["--message=".len()..].to_string());
                    i += 1;
                    continue;
                }
                s if s.starts_with("-m") && s.len() > 2 => {
                    message = Some(s[2..].to_string());
                    i += 1;
                    continue;
                }
                s if s.starts_with('-') && s.len() > 1 => {
                    return Err(unknown_opt_error(s, USAGE_STASH_STORE));
                }
                _ => {}
            }
        }
        if commit_spec.is_some() {
            return Err(CliError::usage(USAGE_STASH_STORE));
        }
        commit_spec = Some(arg.to_string());
        i += 1;
    }

    let spec = commit_spec.ok_or_else(|| CliError::usage(USAGE_STASH_STORE))?;
    let oid = resolve_rev(repo, &spec)?;
    let cid = peel_to_commit(repo.odb(), &oid)?;
    let sig = IdentResolver::new(repo.config())
        .resolve_committer(None)
        .unwrap_or_else(|_| fallback_stash_signature());
    match stash_store(
        repo.paths(),
        repo.refs(),
        &cid,
        message.as_deref(),
        Some(&sig),
    ) {
        Ok(()) => Ok(0),
        Err(e) => {
            if quiet {
                Ok(1)
            } else {
                Err(CliError::from(e))
            }
        }
    }
}

fn parse_stash_index_spec(repo: &Repo, spec: Option<&str>) -> Result<Option<usize>, CliError> {
    let Some(s) = spec else {
        return Ok(Some(0));
    };
    if s == "stash" || s == "refs/stash" {
        return Ok(Some(0));
    }
    if let Some(inner) = s
        .strip_prefix("stash@{")
        .or_else(|| s.strip_prefix("refs/stash@{"))
        .and_then(|r| r.strip_suffix('}'))
    {
        if !inner.is_empty() && inner.chars().all(|c| c.is_ascii_digit()) {
            let n = inner
                .parse::<usize>()
                .map_err(|_| CliError::fatal(format!("'{}' is not a valid stash index", s)))?;
            return Ok(Some(n));
        }
        // Date-based reflog selector (e.g. `stash@{Thu Apr 7 15:17:13 2005 -0700}`).
        let ts = parse_reflog_approxidate_now(inner)
            .map_err(|_| CliError::fatal(format!("'{}' is not a valid reference", s)))?
            .seconds();
        let entries = repo.refs().reflog("refs/stash")?;
        if entries.is_empty() {
            return Err(CliError::fatal(format!("'{}' is not a valid reference", s)));
        }
        // Find the newest entry whose timestamp is `<= ts` (clamping to oldest if before history).
        let oldest_idx = entries
            .iter()
            .rposition(|e| e.who().when().seconds() <= ts)
            .unwrap_or(0);
        let stash_idx = entries.len() - 1 - oldest_idx;
        return Ok(Some(stash_idx));
    }
    if !s.is_empty() && s.len() < 40 && s.chars().all(|c| c.is_ascii_digit()) {
        if let Ok(n) = s.parse::<usize>() {
            return Ok(Some(n));
        }
    }
    Ok(None)
}

fn resolve_stash_arg_oid(repo: &Repo, spec: Option<&str>) -> Result<ObjectId, CliError> {
    if let Some(idx) = parse_stash_index_spec(repo, spec)? {
        let entries = stash_list(repo.paths(), repo.refs())?;
        return entries
            .get(idx)
            .map(|e| e.id)
            .ok_or_else(|| CliError::fatal(format!("stash@{{{}}} is not a valid reference", idx)));
    }
    let s = spec.unwrap();
    let oid = resolve_rev(repo, s)?;
    peel_to_commit(repo.odb(), &oid)
}

fn print_stash_status(opts: &GlobalOpts) -> Result<(), CliError> {
    let _ = crate::cmd::status::cmd_status(opts, &[])?;
    Ok(())
}

pub(crate) fn create_unreferenced_stash_commit(
    repo: &Repo,
    index: &Index,
    custom_msg: Option<&str>,
) -> Result<Option<ObjectId>, CliError> {
    let wt = repo.work_tree()?;
    let head = repo.refs().read_head()?;
    let head_oid = head
        .id()
        .ok_or_else(|| CliError::fatal("You do not have the initial commit yet"))?;
    let head_commit = read_commit(repo.odb(), &head_oid)?;
    let head_tree = *head_commit.tree();
    let head_leaves = flatten_tree_leaves(repo.odb(), &head_tree)?;

    let mut index_leaves: BTreeMap<Vec<u8>, (FileMode, ObjectId)> = BTreeMap::new();
    let mut skip_worktree_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    for entry in index.entries() {
        if entry.stage() != 0 || entry.flags().intent_to_add() {
            continue;
        }
        let mode = FileMode::from_octal(entry.mode())
            .ok_or_else(|| CliError::fatal(format!("invalid mode {:o}", entry.mode())))?;
        index_leaves.insert(entry.path().to_vec(), (mode, *entry.id()));
        if entry.flags().skip_worktree() {
            skip_worktree_paths.insert(entry.path().to_vec());
        }
    }

    let mut worktree_leaves = index_leaves.clone();
    let mut dirty = index_leaves != head_leaves;

    for (path, &(idx_mode, idx_oid)) in &index_leaves {
        if skip_worktree_paths.contains(path) {
            continue;
        }
        let fs_path = wt.join(String::from_utf8_lossy(path).as_ref());
        match fs::symlink_metadata(&fs_path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                let target = fs::read_link(&fs_path)?;
                let bytes = target.to_string_lossy().as_bytes().to_vec();
                let oid = repo.odb().write(ObjectKind::Blob, &bytes)?;
                if idx_mode != FileMode::Symlink || oid != idx_oid {
                    worktree_leaves.insert(path.clone(), (FileMode::Symlink, oid));
                    dirty = true;
                }
            }
            Ok(meta) if meta.is_file() => {
                let bytes = fs::read(&fs_path)?;
                let oid = hash_object(ObjectKind::Blob, &bytes);
                #[cfg(unix)]
                let is_exec = {
                    use std::os::unix::fs::PermissionsExt;
                    (meta.permissions().mode() & 0o111) != 0
                };
                #[cfg(not(unix))]
                let is_exec = false;
                let mode = if is_exec {
                    FileMode::Executable
                } else {
                    FileMode::Regular
                };
                if oid != idx_oid || mode != idx_mode {
                    let written = repo.odb().write(ObjectKind::Blob, &bytes)?;
                    worktree_leaves.insert(path.clone(), (mode, written));
                    dirty = true;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                worktree_leaves.remove(path);
                dirty = true;
            }
            _ => {}
        }
    }

    if !dirty {
        return Ok(None);
    }

    let i_tree = write_tree_from_leaves(repo.odb(), &index_leaves)?;
    let w_tree = write_tree_from_leaves(repo.odb(), &worktree_leaves)?;

    let resolver = IdentResolver::new(repo.config());
    let author = resolver
        .resolve_author(None, None)
        .unwrap_or_else(|_| fallback_stash_signature());
    let committer = resolver
        .resolve_committer(None)
        .unwrap_or_else(|_| fallback_stash_signature());
    let branch_label = match &head {
        Head::Attached { refname, .. } => refname.strip_prefix("refs/heads/").unwrap_or(refname),
        _ => "(no branch)",
    };
    let head_short = abbrev_oid(repo.odb(), repo.config(), &head_oid, None);
    let head_subj = head_commit.subject();

    let i_msg = format!("index on {}: {} {}\n", branch_label, head_short, head_subj);
    let i_commit = Commit::new(
        i_tree,
        vec![head_oid],
        author.clone(),
        committer.clone(),
        Vec::new(),
        i_msg,
    );
    let i_oid = repo.odb().write(ObjectKind::Commit, &i_commit.serialize())?;

    let w_msg = match custom_msg.filter(|m| !m.is_empty()) {
        Some(m) => format!("On {}: {}\n", branch_label, m),
        None => format!("WIP on {}: {} {}\n", branch_label, head_short, head_subj),
    };
    let w_commit = Commit::new(
        w_tree,
        vec![head_oid, i_oid],
        author,
        committer,
        Vec::new(),
        w_msg,
    );
    let w_oid = repo.odb().write(ObjectKind::Commit, &w_commit.serialize())?;
    Ok(Some(w_oid))
}

pub(crate) fn apply_stash_commit_direct(
    repo: &Repo,
    index: &mut Index,
    stash_oid: &ObjectId,
    restore_index: bool,
) -> Result<(), CliError> {
    let stash_commit = read_commit(repo.odb(), stash_oid)?;
    let parents = stash_commit.parents();
    if parents.len() < 2 {
        return Err(CliError::fatal(format!(
            "'{}' is not a stash-like commit",
            stash_oid.to_hex()
        )));
    }
    let base_tree = *read_commit(repo.odb(), &parents[0])?.tree();
    let w_tree = *stash_commit.tree();
    let cur_index_tree = index.write_tree(repo.odb())?;

    let mo = MergeOptions {
        ours_label: "Updated upstream".into(),
        theirs_label: "Stashed changes".into(),
        ..MergeOptions::default()
    };
    let mut res = merge_trees(repo.odb(), Some(&base_tree), &cur_index_tree, &w_tree, &mo)?;
    apply_merge_to_worktree(repo.paths(), repo.odb(), &mut res)?;

    let mut next_index = if res.status == MergeStatus::Conflicts {
        res.index.clone()
    } else if restore_index {
        let i_tree = *read_commit(repo.odb(), &parents[1])?.tree();
        if i_tree == base_tree {
            index.clone()
        } else {
            let i_res = merge_trees(repo.odb(), Some(&base_tree), &cur_index_tree, &i_tree, &mo)?;
            if i_res.status == MergeStatus::Conflicts {
                return Err(CliError::fatal("conflicts in index. Try without --index."));
            }
            i_res.index
        }
    } else {
        // Without `--index`, preserve existing index entries and add newly introduced paths.
        let mut kept = index.clone();
        for entry in res.index.entries() {
            if entry.stage() == 0 && kept.get(entry.path(), 0).is_none() {
                kept.insert(entry.clone());
            }
        }
        kept
    };

    // Refresh or invalidate stats for entries written by the merge so `git ls-files --modified`
    // and `git status` reflect unstaged worktree changes accurately.
    let wt = repo.work_tree()?;
    for entry in next_index.entries_mut() {
        if entry.stage() == 0 {
            let fs_path = super::index::join_wt(wt, entry.path());
            if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                let matches_disk = if meta.file_type().is_symlink() {
                    fs::read_link(&fs_path)
                        .ok()
                        .map(|t| {
                            entry.is_symlink()
                                && hash_object(ObjectKind::Blob, t.as_os_str().as_bytes())
                                    == *entry.id()
                        })
                        .unwrap_or(false)
                } else if meta.is_file() {
                    fs::read(&fs_path)
                        .ok()
                        .map(|b| hash_object(ObjectKind::Blob, &b) == *entry.id())
                        .unwrap_or(false)
                } else {
                    false
                };
                if matches_disk {
                    entry.set_stat(rgit_index_worktree::StatData::from_metadata(&meta));
                } else {
                    entry.set_stat(rgit_index_worktree::StatData::default());
                }
            } else {
                entry.set_stat(rgit_index_worktree::StatData::default());
            }
        }
    }

    next_index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
    *index = next_index;

    if res.status == MergeStatus::Conflicts {
        for m in &res.messages {
            println!("{}", m);
        }
        return Err(CliError::silent(1));
    }
    Ok(())
}

fn merge_trees_overlay(
    odb: &Odb,
    base: &ObjectId,
    overlay: &ObjectId,
) -> Result<ObjectId, CliError> {
    let mut leaves = flatten_tree_leaves(odb, base)?;
    let over = flatten_tree_leaves(odb, overlay)?;
    for (k, v) in over {
        if leaves.contains_key(&k) {
            return Err(CliError::fail(format!(
                "worktree and untracked commit have duplicate entries: {}",
                String::from_utf8_lossy(&k)
            )));
        }
        leaves.insert(k, v);
    }
    write_tree_from_leaves(odb, &leaves)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn make_stash_test_repo(tag: &str) -> PathBuf {
        let n = TEST_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rgit-cli-stash-test-{}-{}-{}",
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

    fn commit_files(root: &Path, files: &[(&str, &str)], msg: &str) {
        let opts = opts_for(root);
        let mut add_args: Vec<String> = Vec::new();
        for (rel, content) in files {
            let p = root.join(rel);
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(&p, content).unwrap();
            add_args.push((*rel).to_string());
        }
        assert_eq!(crate::cmd::add::cmd_add(&opts, &add_args).unwrap(), 0);
        assert_eq!(
            crate::cmd::commit::cmd_commit(&opts, &["-m".into(), msg.into()]).unwrap(),
            0
        );
    }

    fn mark_skip_worktree(root: &Path, paths: &[&str]) {
        let opts = opts_for(root);
        let repo = Repo::open(&opts).unwrap();
        let mut idx = repo.index().unwrap();
        for p in paths {
            let entry = idx
                .entries_mut()
                .iter_mut()
                .find(|e| e.stage() == 0 && e.path() == p.as_bytes())
                .expect("index entry must exist");
            entry.flags_mut().set_skip_worktree(true);
        }
        idx.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())
            .unwrap();
    }

    #[test]
    fn stash_push_preserves_untouched_skip_worktree_local_edits() {
        let root = make_stash_test_repo("skip-wt-local-edit");
        let opts = opts_for(&root);
        commit_files(&root, &[("a.txt", "base\n"), ("b.txt", "base-b\n")], "init");

        mark_skip_worktree(&root, &["a.txt"]);
        // Local edit with same byte length as base to also verify stat cache invalidation.
        fs::write(root.join("a.txt"), "loc!\n").unwrap();
        fs::write(root.join("b.txt"), "dirty-b\n").unwrap();

        assert_eq!(cmd_stash(&opts, &["push".into(), "-q".into()]).unwrap(), 0);

        // Local skip-worktree edits MUST be preserved, while b.txt was stashed and reset.
        assert_eq!(fs::read_to_string(root.join("a.txt")).unwrap(), "loc!\n");
        assert_eq!(fs::read_to_string(root.join("b.txt")).unwrap(), "base-b\n");

        let repo = Repo::open(&opts).unwrap();
        let idx = repo.index().unwrap();
        let a_entry = idx.get(b"a.txt", 0).unwrap();
        assert!(a_entry.flags().skip_worktree());

        // Stash tree must record base content for a.txt (not the skip-worktree local edit)
        // and dirty-b for b.txt.
        let entries = stash_list(repo.paths(), repo.refs()).unwrap();
        assert_eq!(entries.len(), 1);
        let stash_commit = read_commit(repo.odb(), &entries[0].id).unwrap();
        let leaves = flatten_tree_leaves(repo.odb(), stash_commit.tree()).unwrap();
        let (_, a_oid) = leaves.get(b"a.txt".as_slice()).unwrap();
        let (_, b_oid) = leaves.get(b"b.txt".as_slice()).unwrap();
        assert_eq!(repo.odb().read(a_oid).unwrap().unwrap().data(), b"base\n");
        assert_eq!(repo.odb().read(b_oid).unwrap().unwrap().data(), b"dirty-b\n");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn stash_push_preserves_untouched_skip_worktree_absent_and_prunes_dirs() {
        let root = make_stash_test_repo("skip-wt-absent");
        let opts = opts_for(&root);
        commit_files(
            &root,
            &[("sparse/sub/a.txt", "base\n"), ("b.txt", "base-b\n")],
            "init",
        );

        mark_skip_worktree(&root, &["sparse/sub/a.txt"]);
        fs::remove_dir_all(root.join("sparse")).unwrap();
        fs::write(root.join("b.txt"), "dirty-b\n").unwrap();

        assert_eq!(cmd_stash(&opts, &["push".into(), "-q".into()]).unwrap(), 0);

        // Absent skip-worktree file and its removed parent directories must remain absent.
        assert!(!root.join("sparse/sub/a.txt").exists());
        assert!(!root.join("sparse").exists());
        assert_eq!(fs::read_to_string(root.join("b.txt")).unwrap(), "base-b\n");

        let repo = Repo::open(&opts).unwrap();
        let idx = repo.index().unwrap();
        assert!(idx.get(b"sparse/sub/a.txt", 0).unwrap().flags().skip_worktree());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn stash_push_keep_index_preserves_untouched_skip_worktree() {
        let root = make_stash_test_repo("skip-wt-keep-index");
        let opts = opts_for(&root);
        commit_files(
            &root,
            &[("a.txt", "base-a\n"), ("c.txt", "base-c\n"), ("b.txt", "base-b\n")],
            "init",
        );

        mark_skip_worktree(&root, &["a.txt", "c.txt"]);
        fs::write(root.join("a.txt"), "local-a\n").unwrap();
        fs::remove_file(root.join("c.txt")).unwrap();
        fs::write(root.join("b.txt"), "dirty-b\n").unwrap();

        assert_eq!(
            cmd_stash(&opts, &["push".into(), "-k".into(), "-q".into()]).unwrap(),
            0
        );

        assert_eq!(fs::read_to_string(root.join("a.txt")).unwrap(), "local-a\n");
        assert!(!root.join("c.txt").exists());
        assert_eq!(fs::read_to_string(root.join("b.txt")).unwrap(), "base-b\n");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn stash_push_staged_skip_worktree_absent_saves_staged_and_resets_to_head() {
        let root = make_stash_test_repo("skip-wt-staged-absent");
        let opts = opts_for(&root);
        commit_files(&root, &[("a.txt", "base\n")], "init");

        fs::write(root.join("a.txt"), "staged\n").unwrap();
        assert_eq!(crate::cmd::add::cmd_add(&opts, &["a.txt".into()]).unwrap(), 0);
        mark_skip_worktree(&root, &["a.txt"]);
        fs::remove_file(root.join("a.txt")).unwrap();

        assert_eq!(cmd_stash(&opts, &["push".into(), "-q".into()]).unwrap(), 0);

        // Matches upstream `t3903` #116: stash stores the staged blob and resets worktree to HEAD.
        assert_eq!(fs::read_to_string(root.join("a.txt")).unwrap(), "base\n");
        let repo = Repo::open(&opts).unwrap();
        let idx = repo.index().unwrap();
        assert!(idx.get(b"a.txt", 0).unwrap().flags().skip_worktree());

        let entries = stash_list(repo.paths(), repo.refs()).unwrap();
        assert_eq!(entries.len(), 1);
        let stash_commit = read_commit(repo.odb(), &entries[0].id).unwrap();
        let leaves = flatten_tree_leaves(repo.odb(), stash_commit.tree()).unwrap();
        let (_, a_oid) = leaves.get(b"a.txt".as_slice()).unwrap();
        assert_eq!(repo.odb().read(a_oid).unwrap().unwrap().data(), b"staged\n");

        let _ = fs::remove_dir_all(&root);
    }
}
