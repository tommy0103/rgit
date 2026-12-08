//! `git stash` subcommand implementation (push, save, list, show, apply, pop,
//! drop, clear, branch, create, store) plus autostash helpers shared with `merge`.

use crate::cli_util::{abbrev_oid, build_pathspec, peel_to_commit, resolve_rev, CliError, IdentResolver};
use crate::cmd::diff::{parse_diff_opt, render_tree_diff, DiffCliOpts};
use crate::cmd::merge::{
    empty_tree_oid, flatten_tree_leaves, read_commit, write_tree_from_leaves,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{status, Index, IndexWriteOptions, StatusOptions, StatusState};
use rgit_merge_rebase::{
    apply_merge_to_worktree, merge_trees, stash_apply, stash_branch, stash_clear, stash_drop,
    stash_list, stash_pop, stash_push_with_options, stash_store, MergeOptions, MergeStatus,
    StashPushOptions,
};
use rgit_object::{hash_object, Commit, FileMode, ObjectId, ObjectKind};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Head, IgnoreStack};
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;

// ===========================================================================
// 8. `git stash`
// ===========================================================================

pub(crate) fn cmd_stash(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;

    if args.is_empty() {
        return cmd_stash_push(opts, &repo, &[], false);
    }

    match args[0].as_str() {
        "push" => cmd_stash_push(opts, &repo, &args[1..], false),
        "save" => cmd_stash_push(opts, &repo, &args[1..], true),
        "list" => cmd_stash_list(&repo, &args[1..]),
        "show" => cmd_stash_show(&repo, &args[1..]),
        "apply" => cmd_stash_apply_or_pop(&repo, &args[1..], false),
        "pop" => cmd_stash_apply_or_pop(&repo, &args[1..], true),
        "drop" => cmd_stash_drop(&repo, &args[1..]),
        "clear" => cmd_stash_clear(&repo, &args[1..]),
        "branch" => cmd_stash_branch(&repo, &args[1..]),
        "create" => cmd_stash_create(&repo, &args[1..]),
        "store" => cmd_stash_store(&repo, &args[1..]),
        first if first.starts_with('-') => cmd_stash_push(opts, &repo, args, false),
        other => Err(CliError::usage(format!(
            "usage: git stash [push|save|list|show|apply|pop|drop|clear|branch|create|store] (unknown subcommand '{}')",
            other
        ))),
    }
}

fn cmd_stash_push(
    opts: &GlobalOpts,
    repo: &Repo,
    args: &[String],
    legacy_save: bool,
) -> Result<i32, CliError> {
    let _ = repo.work_tree()?;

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
            "-m" | "--message" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-m' requires a value"))?;
                message = Some(v.clone());
            }
            "--pathspec-file-nul" => pathspec_file_nul = true,
            "--pathspec-from-file" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--pathspec-from-file' requires a value"))?;
                pathspec_from_file = Some(PathBuf::from(v));
            }
            s if s.starts_with("--message=") => {
                message = Some(s["--message=".len()..].to_string());
            }
            s if s.starts_with("-m") && s.len() > 2 => {
                message = Some(s[2..].to_string());
            }
            s if s.starts_with("--pathspec-from-file=") => {
                pathspec_from_file = Some(PathBuf::from(&s["--pathspec-from-file=".len()..]));
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(CliError::usage(format!("unknown option `{}`", s)));
            }
            _ => positional.push(arg.to_string()),
        }
        i += 1;
    }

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
    if !legacy_save && pathspec_from_file.is_some() && !positional.is_empty() {
        return Err(CliError::fatal(
            "'--pathspec-from-file' and pathspec arguments cannot be used together",
        ));
    }
    if patch_mode {
        return Err(CliError::fatal("interactive --patch stash is not supported"));
    }

    let pathspec = if legacy_save {
        if !positional.is_empty() && message.is_none() {
            message = Some(positional.join(" "));
        }
        None
    } else if !positional.is_empty() || pathspec_from_file.is_some() {
        Some(build_pathspec(
            opts,
            repo.prefix(),
            &positional,
            pathspec_from_file.as_deref(),
            pathspec_file_nul,
        )?)
    } else {
        None
    };

    let sig = IdentResolver::new(repo.config()).resolve_committer(None).ok();
    let mut index = repo.index()?;
    let push_opts = StashPushOptions {
        message: message.clone(),
        include_untracked,
        include_all,
        keep_index,
        staged_only,
        pathspec,
        signature: sig,
    };

    match stash_push_with_options(repo.paths(), repo.odb(), repo.refs(), &mut index, &push_opts)? {
        Some(_oid) => {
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
        None => {
            if !quiet {
                println!("No local changes to save");
            }
            Ok(0)
        }
    }
}

fn cmd_stash_list(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let mut max_count: Option<usize> = None;
    let mut format: Option<String> = None;
    let mut oneline = false;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-n" | "--max-count" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-n' requires a value"))?;
                max_count = Some(
                    v.parse::<usize>()
                        .map_err(|_| CliError::usage(format!("invalid count '{}'", v)))?,
                );
            }
            "--oneline" => oneline = true,
            s if s.starts_with("--format=") => format = Some(s["--format=".len()..].to_string()),
            s if s.starts_with("--pretty=") => {
                let p = &s["--pretty=".len()..];
                if let Some(f) = p.strip_prefix("format:").or_else(|| p.strip_prefix("tformat:")) {
                    format = Some(f.to_string());
                } else if p == "oneline" {
                    oneline = true;
                }
            }
            s if s.starts_with("-n") && s.len() > 2 => {
                max_count = Some(
                    s[2..]
                        .parse::<usize>()
                        .map_err(|_| CliError::usage(format!("invalid count '{}'", s)))?,
                );
            }
            _ => {}
        }
        i += 1;
    }

    let entries = stash_list(repo.paths(), repo.refs())?;
    let limit = max_count.unwrap_or(entries.len());
    for entry in entries.into_iter().take(limit) {
        if let Some(ref fmt) = format {
            let short = abbrev_oid(repo.odb(), repo.config(), &entry.id, None);
            let rendered = fmt
                .replace("%H", &entry.id.to_hex())
                .replace("%h", &short)
                .replace("%gd", &format!("stash@{{{}}}", entry.index))
                .replace("%gs", &entry.message)
                .replace("%s", &entry.message);
            println!("{}", rendered);
        } else if oneline {
            let short = abbrev_oid(repo.odb(), repo.config(), &entry.id, None);
            println!("{} {}", short, entry.message);
        } else {
            println!("stash@{{{}}}: {}", entry.index, entry.message);
        }
    }
    Ok(0)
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
    let mut stash_spec: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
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
            continue;
        }
        if arg == "--" {
            i += 1;
            continue;
        }
        if stash_spec.is_none() {
            stash_spec = Some(arg.to_string());
        } else {
            return Err(CliError::usage(format!("unexpected argument '{}'", arg)));
        }
        i += 1;
    }

    if !diff_opts.any_format_explicit {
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
        diff_opts.stat = show_stat;
        diff_opts.patch = show_patch;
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
    let _ = render_tree_diff(repo, old_tree, Some(&effective_new_tree), None, &diff_opts, &mut out)?;
    Ok(0)
}

fn cmd_stash_apply_or_pop(repo: &Repo, args: &[String], pop: bool) -> Result<i32, CliError> {
    let _ = repo.work_tree()?;

    let mut restore_index = false;
    let mut quiet = false;
    let mut stash_spec: Option<String> = None;

    for arg in args {
        match arg.as_str() {
            "--index" => restore_index = true,
            "-q" | "--quiet" => quiet = true,
            s if s.starts_with('-') => {
                return Err(CliError::usage(format!("unknown option `{}`", s)));
            }
            _ => {
                if stash_spec.is_some() {
                    return Err(CliError::usage("too many arguments"));
                }
                stash_spec = Some(arg.clone());
            }
        }
    }

    let mut index = repo.index()?;
    let maybe_idx = parse_stash_index_spec(stash_spec.as_deref())?;

    if let Some(idx_num) = maybe_idx {
        let entries = stash_list(repo.paths(), repo.refs())?;
        let target_entry = entries.get(idx_num).cloned().ok_or_else(|| {
            CliError::fatal(format!(
                "stash@{{{}}} is not a valid reference",
                idx_num
            ))
        })?;
        if let Some(code) = check_stash_skip_worktree_overwrites(repo, &index, &target_entry.id)? {
            return Ok(code);
        }
        if pop {
            match stash_pop(repo.paths(), repo.odb(), repo.refs(), &mut index, Some(idx_num), restore_index) {
                Ok(()) => {
                    if !quiet {
                        print_short_stash_status(repo, &mut index)?;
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
            match stash_apply(repo.paths(), repo.odb(), repo.refs(), &mut index, Some(idx_num), restore_index) {
                Ok(()) => {
                    if !quiet {
                        print_short_stash_status(repo, &mut index)?;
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
                    print_short_stash_status(repo, &mut index)?;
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
    let mut stash_spec: Option<String> = None;

    for arg in args {
        match arg.as_str() {
            "-q" | "--quiet" => quiet = true,
            s if s.starts_with('-') => {
                return Err(CliError::usage(format!("unknown option `{}`", s)));
            }
            _ => {
                if stash_spec.is_some() {
                    return Err(CliError::usage("too many arguments"));
                }
                stash_spec = Some(arg.clone());
            }
        }
    }

    let idx = parse_stash_index_spec(stash_spec.as_deref())?.ok_or_else(|| {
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
    if !args.is_empty() {
        return Err(CliError::usage("usage: git stash clear"));
    }
    stash_clear(repo.paths(), repo.refs())?;
    Ok(0)
}

fn cmd_stash_branch(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let _ = repo.work_tree()?;
    if args.is_empty() || args.len() > 2 {
        return Err(CliError::usage("usage: git stash branch <branchname> [<stash>]"));
    }
    let branch_name = &args[0];
    let stash_spec = args.get(1).map(String::as_str);
    let idx = parse_stash_index_spec(stash_spec)?.ok_or_else(|| {
        CliError::fatal(format!(
            "'{}' is not a stash reference",
            stash_spec.unwrap_or("")
        ))
    })?;

    let entries = stash_list(repo.paths(), repo.refs())?;
    let stash_oid = entries
        .get(idx)
        .map(|e| e.id)
        .ok_or_else(|| CliError::fatal(format!("stash@{{{}}} is not a valid reference", idx)))?;

    let mut index = repo.index()?;
    let _base = stash_branch(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        &mut index,
        branch_name,
        Some(idx),
    )?;
    println!("Switched to a new branch '{}'", branch_name);
    print_short_stash_status(repo, &mut index)?;
    println!("Dropped stash@{{{}}} ({})", idx, stash_oid.to_hex());
    Ok(0)
}

fn cmd_stash_create(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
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

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-m" | "--message" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-m' requires a value"))?;
                message = Some(v.clone());
            }
            "-q" | "--quiet" => quiet = true,
            s if s.starts_with("--message=") => {
                message = Some(s["--message=".len()..].to_string());
            }
            s if s.starts_with("-m") && s.len() > 2 => {
                message = Some(s[2..].to_string());
            }
            s if s.starts_with('-') => {
                return Err(CliError::usage(format!("unknown option `{}`", s)));
            }
            _ => {
                if commit_spec.is_some() {
                    return Err(CliError::usage("too many arguments"));
                }
                commit_spec = Some(arg.to_string());
            }
        }
        i += 1;
    }

    let spec = commit_spec.ok_or_else(|| CliError::usage("usage: git stash store [-m <msg>] [-q] <commit>"))?;
    let oid = resolve_rev(repo, &spec)?;
    let cid = peel_to_commit(repo.odb(), &oid)?;
    let sig = IdentResolver::new(repo.config()).resolve_committer(None).ok();
    match stash_store(repo.paths(), repo.refs(), &cid, message.as_deref(), sig.as_ref()) {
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

fn parse_stash_index_spec(spec: Option<&str>) -> Result<Option<usize>, CliError> {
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
        let n = inner
            .parse::<usize>()
            .map_err(|_| CliError::fatal(format!("'{}' is not a valid stash index", s)))?;
        return Ok(Some(n));
    }
    if s.chars().all(|c| c.is_ascii_digit()) && !s.is_empty() {
        let n = s
            .parse::<usize>()
            .map_err(|_| CliError::fatal(format!("'{}' is not a valid stash index", s)))?;
        return Ok(Some(n));
    }
    Ok(None)
}

fn resolve_stash_arg_oid(repo: &Repo, spec: Option<&str>) -> Result<ObjectId, CliError> {
    if let Some(idx) = parse_stash_index_spec(spec)? {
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

fn print_short_stash_status(repo: &Repo, index: &mut Index) -> Result<(), CliError> {
    let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;
    let st = status(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        index,
        &ignore,
        &StatusOptions {
            untracked: Some(1),
            may_write_index: !repo.no_optional_locks(),
            ..StatusOptions::default()
        },
    )?;
    match repo.refs().read_head()? {
        Head::Attached { refname, .. } => {
            println!("On branch {}", refname.strip_prefix("refs/heads/").unwrap_or(&refname));
        }
        Head::Detached { id } => {
            println!("HEAD detached at {}", abbrev_oid(repo.odb(), repo.config(), &id, None));
        }
        Head::Unborn { refname } => {
            println!("On branch {}", refname.strip_prefix("refs/heads/").unwrap_or(&refname));
        }
    }
    let staged: Vec<_> = st
        .entries
        .iter()
        .filter(|e| !matches!(e.index_state, StatusState::Unmodified | StatusState::Untracked | StatusState::Ignored))
        .collect();
    if !staged.is_empty() {
        println!("Changes to be committed:");
        for e in staged {
            let rel = repo.display_path(&String::from_utf8_lossy(&e.path));
            println!("\t{:?}:\t{}", e.index_state, rel);
        }
    }
    let unstaged: Vec<_> = st
        .entries
        .iter()
        .filter(|e| !matches!(e.worktree_state, StatusState::Unmodified | StatusState::Untracked | StatusState::Ignored))
        .collect();
    if !unstaged.is_empty() {
        println!("Changes not staged for commit:");
        for e in unstaged {
            let rel = repo.display_path(&String::from_utf8_lossy(&e.path));
            println!("\t{:?}:\t{}", e.worktree_state, rel);
        }
    }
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
    for entry in index.entries() {
        if entry.stage() != 0 || entry.flags().intent_to_add() {
            continue;
        }
        let mode = FileMode::from_octal(entry.mode())
            .ok_or_else(|| CliError::fatal(format!("invalid mode {:o}", entry.mode())))?;
        index_leaves.insert(entry.path().to_vec(), (mode, *entry.id()));
    }

    let mut worktree_leaves = index_leaves.clone();
    let mut dirty = index_leaves != head_leaves;

    for (path, &(idx_mode, idx_oid)) in &index_leaves {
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

    let who = IdentResolver::new(repo.config()).resolve_committer(None)?;
    let branch_label = match &head {
        Head::Attached { refname, .. } => refname.strip_prefix("refs/heads/").unwrap_or(refname),
        _ => "(no branch)",
    };
    let head_short = abbrev_oid(repo.odb(), repo.config(), &head_oid, None);
    let head_subj = head_commit.subject();

    let i_msg = format!("index on {}: {} {}\n", branch_label, head_short, head_subj);
    let i_commit = Commit::new(i_tree, vec![head_oid], who.clone(), who.clone(), Vec::new(), i_msg);
    let i_oid = repo.odb().write(ObjectKind::Commit, &i_commit.serialize())?;

    let w_msg = match custom_msg.filter(|m| !m.is_empty()) {
        Some(m) => format!("On {}: {}\n", branch_label, m),
        None => format!("WIP on {}: {} {}\n", branch_label, head_short, head_subj),
    };
    let w_commit = Commit::new(w_tree, vec![head_oid, i_oid], who.clone(), who, Vec::new(), w_msg);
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
    *index = res.index.clone();

    if restore_index && res.status != MergeStatus::Conflicts {
        let i_tree = *read_commit(repo.odb(), &parents[1])?.tree();
        let i_res = merge_trees(repo.odb(), Some(&base_tree), &cur_index_tree, &i_tree, &mo)?;
        if i_res.status != MergeStatus::Conflicts {
            *index = i_res.index;
            index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
        }
    }

    if res.status == MergeStatus::Conflicts {
        for m in &res.messages {
            println!("{}", m);
        }
        return Err(CliError::silent(1));
    }
    Ok(())
}

fn merge_trees_overlay(odb: &Odb, base: &ObjectId, overlay: &ObjectId) -> Result<ObjectId, CliError> {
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

