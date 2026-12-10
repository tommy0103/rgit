//! Repository setup, configuration, variables, ignore/attributes & metadata plumbing:
//! `init`, `config`, `var`, `version`, `help`, `for-each-repo`, `check-ignore`, `check-attr`,
//! `stripspace`.

use crate::cli_util::{
    adjust_shared_perm_tree_with, parse_git_date_now, parse_shared_repository, quote_path,
    quote_path_for_config, resolve_rev, unquote_c_style, CliError, IdentKind, IdentResolver,
    SharedRepository,
};
use crate::dispatch;
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::Index;
use rgit_object::{ObjectId, ObjectKind, Tree};
use rgit_refs_config::config::{
    expand_tilde, normalize_key, parse_bool_explicit, parse_int, split_key,
};
use rgit_refs_config::{
    AttributeStack, AttributeValue, Config, ConfigOriginEntry, ConfigScope, IgnoreMatch,
    IgnoreStack, IncludeContext, MatchResult, RefName, RepoPaths,
};
use rgit_revwalk_diff::{grep_bytes, GrepOptions};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::ffi::OsStr;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};

/// Dispatches setup and metadata plumbing subcommands.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "init" | "init-db" => cmd_init(opts, args),
        "config" => cmd_config(opts, args),
        "var" => cmd_var(opts, args),
        "version" => cmd_version(args),
        "help" => cmd_help(opts, args),
        "for-each-repo" => cmd_for_each_repo(opts, args),
        "check-ignore" => cmd_check_ignore(opts, args),
        "check-attr" => cmd_check_attr(opts, args),
        "stripspace" => cmd_stripspace(opts, args),
        _ => Err(CliError::usage(format!(
            "git: '{}' is not a git command. See 'git --help'.",
            command
        ))),
    }
}

// ============================================================================
// `git version` & `git help`
// ============================================================================

fn cmd_version(args: &[String]) -> Result<i32, CliError> {
    let mut build_options = false;
    for arg in args {
        match arg.as_str() {
            "--build-options" => build_options = true,
            "--no-build-options" => build_options = false,
            "-h" | "--help" => {
                println!("usage: git version [--build-options]");
                return Ok(0);
            }
            other => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
        }
    }
    println!("git version 2.39.5 (rgit 0.1.0)");
    if build_options {
        let cpu = if cfg!(target_arch = "aarch64") {
            "arm64"
        } else {
            std::env::consts::ARCH
        };
        println!("cpu: {}", cpu);
        println!("no commit associated with this build");
        println!("sizeof-long: {}", std::mem::size_of::<usize>());
        println!("sizeof-size_t: {}", std::mem::size_of::<usize>());
        println!("shell-path: /bin/sh");
    }
    Ok(0)
}

fn cmd_help(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut show_all = false;
    let mut show_guides = false;
    let mut show_config = false;
    let mut target: Option<String> = None;

    for arg in args {
        match arg.as_str() {
            "-a" | "--all" => show_all = true,
            "-g" | "--guides" => show_guides = true,
            "-c" | "--config" | "--config-for-completion" => show_config = true,
            "-i" | "--info" | "-m" | "--man" | "-w" | "--web" | "--no-external-commands"
            | "--no-aliases" | "--verbose" => {}
            "-h" | "--help" => {
                println!("usage: git help [-a|--all] [-g|--guides] [-c|--config] [<command>]");
                return Ok(0);
            }
            "--" => {}
            other if !other.starts_with('-') => {
                if target.is_none() {
                    target = Some(other.to_string());
                }
            }
            other => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
        }
    }

    if show_config {
        let keys = [
            "advice.defaultBranchName",
            "branch.autoSetupMerge",
            "color.ui",
            "core.abbrev",
            "core.attributesFile",
            "core.autocrlf",
            "core.bare",
            "core.commentChar",
            "core.editor",
            "core.excludesFile",
            "core.filemode",
            "core.ignorecase",
            "core.logAllRefUpdates",
            "core.pager",
            "core.precomposeunicode",
            "core.quotePath",
            "core.repositoryformatversion",
            "core.sharedRepository",
            "core.symlinks",
            "core.worktree",
            "diff.algorithm",
            "diff.renames",
            "extensions.worktreeConfig",
            "gc.reflogExpire",
            "gc.reflogExpireUnreachable",
            "init.defaultBranch",
            "init.templateDir",
            "merge.conflictStyle",
            "pull.rebase",
            "push.default",
            "safe.bareRepository",
            "safe.directory",
            "user.email",
            "user.name",
            "user.useConfigOnly",
        ];
        for k in keys {
            println!("{}", k);
        }
        return Ok(0);
    }

    if show_guides {
        println!("The Git concept guides are:");
        println!("   attributes          Defining attributes per path");
        println!("   cli                 Git command-line interface and conventions");
        println!("   core-tutorial       A Git core tutorial for developers");
        println!("   glossary            A Git Glossary");
        println!("   ignore              Specifies intentionally untracked files to ignore");
        println!("   revisions           Specifying revisions and ranges for Git");
        return Ok(0);
    }

    if show_all {
        println!("See 'git help <command>' to read about a specific subcommand\n");
        println!("Main Porcelain Commands");
        for cmd in dispatch::COMMANDS {
            println!("   {}", cmd);
        }
        if let Ok(cfg) = Repo::open_with_config_only(opts) {
            let mut aliases: Vec<(String, String)> = Vec::new();
            for (_, k, v) in cfg.entries() {
                if let Some(name) = k.strip_prefix("alias.") {
                    if let Some(val) = v {
                        aliases.push((name.to_string(), val.clone()));
                    }
                }
            }
            if !aliases.is_empty() {
                println!("\nCommand aliases");
                for (name, val) in aliases {
                    println!("   {} -> {}", name, val);
                }
            }
        }
        return Ok(0);
    }

    if let Some(cmd_name) = target {
        if dispatch::is_known(&cmd_name) {
            println!("usage: git {} [<args>]", cmd_name);
            return Ok(0);
        }
        if let Ok(cfg) = Repo::open_with_config_only(opts) {
            if let Some(val) = cfg.get(&format!("alias.{}", cmd_name)) {
                println!("'{}' is aliased to '{}'", cmd_name, val);
                return Ok(0);
            }
        }
        return Err(CliError::fail(format!(
            "git: '{}' is not a git command. See 'git --help'.",
            cmd_name
        )));
    }

    println!("{}", crate::global::USAGE);
    Ok(0)
}

// ============================================================================
// `git init`
// ============================================================================

fn cmd_init(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    Repo::apply_chdirs(opts)?;

    let mut quiet = false;
    let mut bare = opts.bare;
    let mut template_dir: Option<String> = None;
    let mut separate_git_dir: Option<PathBuf> = None;
    let mut shared: Option<SharedRepository> = None;
    let mut initial_branch: Option<String> = None;
    let mut object_format: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    let mut end_opts = false;
    while i < args.len() {
        let arg = args[i].as_str();
        if end_opts {
            positional.push(args[i].clone());
            i += 1;
            continue;
        }
        match arg {
            "--" => {
                end_opts = true;
                i += 1;
            }
            "-q" | "--quiet" => {
                quiet = true;
                i += 1;
            }
            "--no-quiet" => {
                quiet = false;
                i += 1;
            }
            "--bare" => {
                bare = true;
                i += 1;
            }
            "--no-bare" => {
                bare = false;
                i += 1;
            }
            "--shared" => {
                shared = Some(SharedRepository::Group);
                i += 1;
            }
            "--template" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--template' requires a value"))?;
                template_dir = Some(val.clone());
                i += 2;
            }
            "--separate-git-dir" => {
                let val = args.get(i + 1).ok_or_else(|| {
                    CliError::usage("option '--separate-git-dir' requires a value")
                })?;
                separate_git_dir = Some(PathBuf::from(val));
                i += 2;
            }
            "-b" | "--initial-branch" => {
                let val = args.get(i + 1).ok_or_else(|| {
                    CliError::usage("option '--initial-branch' requires a value")
                })?;
                initial_branch = Some(val.clone());
                i += 2;
            }
            "--object-format" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--object-format' requires a value"))?;
                object_format = Some(val.clone());
                i += 2;
            }
            "-h" | "--help" => {
                println!(
                    "usage: git init [-q | --quiet] [--bare] [--template=<template-directory>]\n\
                     \t\t[--separate-git-dir <git-dir>] [--object-format=<format>]\n\
                     \t\t[-b <branch-name> | --initial-branch=<branch-name>]\n\
                     \t\t[--shared[=<permissions>]] [<directory>]"
                );
                return Ok(0);
            }
            other if other.starts_with("--shared=") => {
                shared = Some(parse_shared_repository(&other["--shared=".len()..])?);
                i += 1;
            }
            other if other.starts_with("--template=") => {
                template_dir = Some(other["--template=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--separate-git-dir=") => {
                separate_git_dir = Some(PathBuf::from(&other["--separate-git-dir=".len()..]));
                i += 1;
            }
            other if other.starts_with("--initial-branch=") => {
                initial_branch = Some(other["--initial-branch=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("-b") && other.len() > 2 => {
                initial_branch = Some(other[2..].to_string());
                i += 1;
            }
            other if other.starts_with("--object-format=") => {
                object_format = Some(other["--object-format=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            _ => {
                positional.push(args[i].clone());
                i += 1;
            }
        }
    }

    if positional.len() > 1 {
        return Err(CliError::usage(
            "usage: git init [-q | --quiet] [--bare] [--template=<dir>] [<directory>]",
        ));
    }

    if let Some(ref fmt) = object_format {
        if fmt != "sha1" {
            return Err(CliError::fatal(format!(
                "unknown hash algorithm '{}'",
                fmt
            )));
        }
    }

    if bare && separate_git_dir.is_some() {
        return Err(CliError::fatal(
            "options '--bare' and '--separate-git-dir' cannot be used together",
        ));
    }

    let cwd_res = env::current_dir();
    let get_cwd = || -> Result<PathBuf, CliError> {
        match &cwd_res {
            Ok(p) => Ok(p.clone()),
            Err(e) => Err(CliError::fatal(e.to_string())),
        }
    };
    let resolve_opt_abs = |p: &Path| -> Result<PathBuf, CliError> {
        if p.is_absolute() {
            Ok(normalize_path(p))
        } else {
            Ok(resolve_abs(&get_cwd()?, p))
        }
    };
    let env_git_dir = opts
        .git_dir
        .clone()
        .or_else(|| env::var_os("GIT_DIR").filter(|v| !v.is_empty()).map(PathBuf::from));
    let env_work_tree = opts.work_tree.clone().or_else(|| {
        env::var_os("GIT_WORK_TREE")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    });

    if bare && env_work_tree.is_some() {
        return Err(CliError::fatal(
            "--bare and --work-tree are mutually exclusive",
        ));
    }

    if env_work_tree.is_some() && env_git_dir.is_none() && separate_git_dir.is_none() {
        return Err(CliError::fatal(
            "--work-tree (or GIT_WORK_TREE) cannot be used without specifying --git-dir (or GIT_DIR)",
        ));
    }

    // Resolve work_tree and git_dir.
    let target_dir = match positional.first() {
        Some(d) => Some(resolve_opt_abs(Path::new(d))?),
        None => None,
    };
    let (mut git_dir, work_tree, mut is_bare, explicit_work_tree) = if let Some(ref dir) = target_dir {
        fs::create_dir_all(dir)
            .map_err(|e| CliError::fatal(format!("cannot mkdir '{}': {}", dir.display(), e)))?;
        if bare {
            (dir.clone(), None, true, false)
        } else if let Some(ref sep) = separate_git_dir {
            (resolve_opt_abs(sep)?, Some(dir.clone()), false, false)
        } else if let Some(ref gd) = env_git_dir {
            (resolve_opt_abs(gd)?, Some(dir.clone()), false, true)
        } else {
            (dir.join(".git"), Some(dir.clone()), false, false)
        }
    } else if bare {
        let gd = match env_git_dir.as_ref() {
            Some(p) => resolve_opt_abs(p)?,
            None => get_cwd()?,
        };
        (gd, None, true, false)
    } else if let Some(ref sep) = separate_git_dir {
        if let Some(ref gd) = env_git_dir {
            if env_work_tree.is_none() && gd.file_name() != Some(OsStr::new(".git")) {
                return Err(CliError::fatal(
                    "--separate-git-dir incompatible with bare repository",
                ));
            }
        }
        let wt = match env_work_tree.as_ref() {
            Some(p) => resolve_opt_abs(p)?,
            None => get_cwd()?,
        };
        (resolve_opt_abs(sep)?, Some(wt), false, false)
    } else if let Some(ref gd) = env_git_dir {
        let gd_abs = resolve_opt_abs(gd)?;
        if let Some(ref wt) = env_work_tree {
            (gd_abs, Some(resolve_opt_abs(wt)?), false, true)
        } else if gd.file_name() == Some(OsStr::new(".git")) {
            let wt = match gd_abs.parent() {
                Some(p) => p.to_path_buf(),
                None => get_cwd()?,
            };
            (gd_abs, Some(wt), false, false)
        } else {
            // `GIT_DIR=foo git init` without GIT_WORK_TREE initializes a bare repo at foo.
            (gd_abs, None, true, false)
        }
    } else {
        let c = get_cwd()?;
        (c.join(".git"), Some(c), false, false)
    };

    // Handle existing `.git` file/directory/symlink when non-bare.
    let mut moved_from_existing = false;
    let mut gitfile_write_path: Option<PathBuf> = None;
    let mut skip_wt_gitfile = false;
    if let Some(ref wt) = work_tree {
        let dot_git = wt.join(".git");
        if let Some(ref sep) = separate_git_dir {
            let new_gd = resolve_opt_abs(sep)?;
            let sym_meta = fs::symlink_metadata(&dot_git).ok();
            let is_symlink = sym_meta
                .as_ref()
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(false);
            if is_symlink && dot_git.is_dir() {
                let link_target = fs::read_link(&dot_git)?;
                let resolved_target = if link_target.is_absolute() {
                    link_target
                } else {
                    wt.join(link_target)
                };
                if let Some(parent) = new_gd.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::rename(&resolved_target, &new_gd).map_err(|e| {
                    CliError::fatal(format!(
                        "unable to move git directory '{}' to '{}': {}",
                        resolved_target.display(),
                        new_gd.display(),
                        e
                    ))
                })?;
                gitfile_write_path = Some(resolved_target);
                moved_from_existing = true;
            } else if dot_git.is_file() {
                if let Ok(old_gd) = rgit_refs_config::repo::parse_gitfile(&dot_git) {
                    let is_linked = old_gd.join("commondir").is_file();
                    let old_common = if is_linked {
                        rgit_refs_config::repo::resolve_common_dir(&old_gd)
                            .map_err(|e| CliError::fatal(e.to_string()))?
                    } else {
                        old_gd.clone()
                    };
                    let old_cfg_path = old_common.join("config");
                    if old_cfg_path.is_file() {
                        if let Ok(old_cfg) = Config::from_file(&old_cfg_path) {
                            if old_cfg.get_bool("core.bare").and_then(Result::ok) == Some(true) {
                                return Err(CliError::fatal(
                                    "--separate-git-dir incompatible with bare repository",
                                ));
                            }
                        }
                    }
                    let old_canon =
                        fs::canonicalize(&old_common).unwrap_or_else(|_| old_common.clone());
                    let new_canon =
                        fs::canonicalize(&new_gd).unwrap_or_else(|_| new_gd.clone());
                    if old_canon != new_canon && old_canon.exists() {
                        if let Some(parent) = new_gd.parent() {
                            fs::create_dir_all(parent)?;
                        }
                        fs::rename(&old_canon, &new_gd).map_err(|e| {
                            CliError::fatal(format!(
                                "unable to move git directory '{}' to '{}': {}",
                                old_canon.display(),
                                new_gd.display(),
                                e
                            ))
                        })?;
                        moved_from_existing = true;
                        if is_linked {
                            if old_canon.file_name() == Some(OsStr::new(".git")) {
                                gitfile_write_path = Some(old_canon);
                            } else {
                                skip_wt_gitfile = true;
                            }
                        }
                    } else if is_linked {
                        skip_wt_gitfile = true;
                    }
                }
            } else if dot_git.is_dir() {
                if let Some(parent) = new_gd.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::rename(&dot_git, &new_gd).map_err(|e| {
                    CliError::fatal(format!(
                        "unable to move git directory '{}' to '{}': {}",
                        dot_git.display(),
                        new_gd.display(),
                        e
                    ))
                })?;
                moved_from_existing = true;
            }
            git_dir = new_gd;
        } else if env_git_dir.is_none() && dot_git.is_file() {
            // Re-init following existing `.git` gitfile (targeting common dir for linked worktrees).
            let parsed_gd = rgit_refs_config::repo::parse_gitfile(&dot_git)
                .map_err(|e| CliError::fatal(e.to_string()))?;
            if parsed_gd.join("commondir").is_file() {
                let common = rgit_refs_config::repo::resolve_common_dir(&parsed_gd)
                    .map_err(|e| CliError::fatal(e.to_string()))?;
                let common_cfg = common.join("config");
                if !bare && common_cfg.is_file() {
                    if let Ok(cfg) = Config::from_file(&common_cfg) {
                        if cfg.get_bool("core.bare").and_then(Result::ok) == Some(true) {
                            is_bare = true;
                        }
                    }
                }
                git_dir = common;
            } else {
                git_dir = parsed_gd;
            }
        }
    }

    let is_reinit =
        moved_from_existing || git_dir.join("HEAD").is_file() || git_dir.join("config").is_file();

    // Load global/system + `-c` config (for `init.defaultBranch`, `init.templateDir`,
    // `core.sharedRepository`, and `advice.defaultBranchName`).
    let mut pre_cfg = Config::load_without_repo()?;
    for (k, v) in &opts.config_overrides {
        pre_cfg.add_command_override(k, v.as_deref());
    }

    // Remember whether `--shared` was explicitly specified on the command line.
    let explicit_shared = shared.is_some();

    // Resolve initial branch name.
    let explicit_branch = initial_branch.is_some();
    let (branch_name, used_fallback_default) = match initial_branch {
        Some(b) => (b, false),
        None => default_branch_name_with_source(&pre_cfg),
    };
    if !RefName::is_valid_branch_name(&branch_name) {
        return Err(CliError::fatal(format!(
            "invalid branch name '{}'",
            branch_name
        )));
    }

    // Create minimal git_dir structure.
    fs::create_dir_all(&git_dir)
        .map_err(|e| CliError::fatal(format!("cannot mkdir '{}': {}", git_dir.display(), e)))?;
    for sub in [
        "objects",
        "objects/info",
        "objects/pack",
        "refs",
        "refs/heads",
        "refs/tags",
    ] {
        create_dir_if_missing(&git_dir.join(sub))?;
    }

    // Copy template files if applicable (without overwriting existing files).
    let effective_template = match template_dir {
        Some(t) => Some(t),
        None => env::var("GIT_TEMPLATE_DIR")
            .ok()
            .or_else(|| pre_cfg.get("init.templatedir")),
    };
    if let Some(ref tpl) = effective_template {
        if !tpl.is_empty() {
            let tpl_path = expand_tilde(tpl);
            let tpl_abs = if tpl_path.is_absolute() {
                tpl_path
            } else {
                get_cwd()?.join(tpl_path)
            };
            if tpl_abs.is_dir() {
                copy_template_dir(&tpl_abs, &git_dir)?;
            } else if !quiet {
                eprintln!(
                    "warning: templates not found in {}",
                    tpl_abs.display()
                );
            }
        }
    } else {
        // Default built-in template (only when no explicit `--template` / `GIT_TEMPLATE_DIR`).
        create_default_repo_template(&git_dir)?;
    }

    // Emit default-branch-name advice when falling back to built-in "master".
    if used_fallback_default && !is_reinit && !quiet {
        let advice_on = pre_cfg
            .get_bool("advice.defaultbranchname")
            .and_then(Result::ok)
            .unwrap_or(true);
        if advice_on {
            let color_advice = pre_cfg
                .get("color.advice")
                .or_else(|| pre_cfg.get("color.ui"))
                .map(|v| v.trim().eq_ignore_ascii_case("always"))
                .unwrap_or(false);
            let (pre, suf) = if color_advice {
                ("\x1b[33m", "\x1b[m")
            } else {
                ("", "")
            };
            eprintln!(
                "{}hint: Using '{}' as the name for the initial branch. This default branch name{}",
                pre, branch_name, suf
            );
            eprintln!(
                "{}hint: is subject to change. To configure the initial branch name to use in all{}",
                pre, suf
            );
            eprintln!(
                "{}hint: of your new repositories, which will suppress this warning, call:{}",
                pre, suf
            );
            eprintln!("{}hint: {}", pre, suf);
            eprintln!(
                "{}hint: \tgit config --global init.defaultBranch <name>{}",
                pre, suf
            );
            eprintln!("{}hint: {}", pre, suf);
            eprintln!(
                "{}hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and{}",
                pre, suf
            );
            eprintln!(
                "{}hint: 'development'. The just-created branch can be renamed via this command:{}",
                pre, suf
            );
            eprintln!("{}hint: {}", pre, suf);
            eprintln!("{}hint: \tgit branch -m <name>{}", pre, suf);
        }
    }

    // Write HEAD if missing; warn if re-init with explicit `-b`.
    let head_path = git_dir.join("HEAD");
    if !head_path.exists() {
        fs::write(&head_path, format!("ref: refs/heads/{}\n", branch_name))?;
    } else if is_reinit && explicit_branch && !quiet {
        eprintln!(
            "warning: re-init: ignored --initial-branch={}",
            branch_name
        );
    }

    // Write or update `.git/config`.
    let config_path = git_dir.join("config");
    let config_existed = config_path.is_file();
    let mut fresh_config_file = if !config_existed {
        Some(
            fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&config_path)?,
        )
    } else {
        None
    };
    let filemode = match fresh_config_file.as_ref() {
        Some(f) => probe_filemode_file(f),
        None => probe_filemode(&config_path),
    };
    let ignorecase = probe_ignorecase(&git_dir);

    // Resolve effective `core.sharedRepository` (template/local config or global fallback
    // when `--shared` was not passed explicitly).
    let mut write_shared_config = explicit_shared;
    if !explicit_shared {
        let from_local = if config_existed {
            Config::from_file(&config_path)
                .ok()
                .and_then(|c| c.get("core.sharedrepository"))
        } else {
            None
        };
        let raw_shared = match from_local {
            Some(v) => Some(v),
            None => {
                let from_global = pre_cfg.get("core.sharedrepository");
                if from_global.is_some() {
                    write_shared_config = true;
                }
                from_global
            }
        };
        if let Some(cfg_shared) = raw_shared {
            if let Ok(parsed) = parse_shared_repository(&cfg_shared) {
                shared = Some(parsed);
            }
        }
    }

    if let Some(ref mut cfg_file) = fresh_config_file {
        // Fresh repository: write the initial `[core]` section in a single file write
        // rather than 6-7 sequential lock+fsync round trips.
        let mut buf = String::with_capacity(256);
        buf.push_str("[core]\n");
        buf.push_str("\trepositoryformatversion = 0\n");
        buf.push_str(if filemode {
            "\tfilemode = true\n"
        } else {
            "\tfilemode = false\n"
        });
        buf.push_str(if is_bare {
            "\tbare = true\n"
        } else {
            "\tbare = false\n"
        });
        if !is_bare {
            buf.push_str("\tlogallrefupdates = true\n");
        }
        if ignorecase {
            buf.push_str("\tignorecase = true\n");
        }
        if cfg!(target_os = "macos") {
            buf.push_str("\tprecomposeunicode = true\n");
        }
        if explicit_work_tree {
            if let Some(ref wt) = work_tree {
                let wt_str = wt.to_string_lossy();
                buf.push_str("\tworktree = ");
                buf.push_str(&escape_config_val(&wt_str));
                buf.push('\n');
            }
        }
        if write_shared_config {
            match shared {
                Some(SharedRepository::Group) => buf.push_str("\tsharedrepository = 1\n"),
                Some(SharedRepository::All) => buf.push_str("\tsharedrepository = 2\n"),
                Some(SharedRepository::Forced(mode)) => {
                    buf.push_str(&format!("\tsharedrepository = 0{:o}\n", mode));
                }
                None | Some(SharedRepository::Umask) => {}
            }
        }
        cfg_file.write_all(buf.as_bytes())?;
    } else {
        set_config_in_file_fast(&config_path, "core.repositoryformatversion", "0", false)?;
        set_config_in_file_fast(
            &config_path,
            "core.filemode",
            if filemode { "true" } else { "false" },
            false,
        )?;
        set_config_in_file_fast(
            &config_path,
            "core.bare",
            if is_bare { "true" } else { "false" },
            false,
        )?;
        if !is_bare {
            set_config_in_file_fast(&config_path, "core.logallrefupdates", "true", false)?;
        }
        if ignorecase {
            set_config_in_file_fast(&config_path, "core.ignorecase", "true", false)?;
        }
        if cfg!(target_os = "macos") {
            set_config_in_file_fast(&config_path, "core.precomposeunicode", "true", false)?;
        }
        if explicit_work_tree {
            if let Some(ref wt) = work_tree {
                let wt_str = wt.to_string_lossy();
                set_config_in_file_fast(&config_path, "core.worktree", &wt_str, false)?;
            }
        }
        match shared {
            None => {}
            Some(SharedRepository::Umask) => {
                if explicit_shared {
                    let _ = unset_config_in_file_fast(&config_path, "core.sharedrepository", true);
                }
            }
            Some(SharedRepository::Group) => {
                if write_shared_config {
                    set_config_in_file_fast(&config_path, "core.sharedrepository", "1", false)?;
                }
            }
            Some(SharedRepository::All) => {
                if write_shared_config {
                    set_config_in_file_fast(&config_path, "core.sharedrepository", "2", false)?;
                }
            }
            Some(SharedRepository::Forced(mode)) => {
                if write_shared_config {
                    set_config_in_file_fast(
                        &config_path,
                        "core.sharedrepository",
                        &format!("0{:o}", mode),
                        false,
                    )?;
                }
            }
        }
    }

    // Apply `--shared` permissions.
    if let Some(shared_mode) = shared {
        adjust_shared_perm_tree_with(shared_mode, &git_dir)?;
    }

    // Write `.git` gitfile for `--separate-git-dir` and repair linked worktree gitfiles.
    if separate_git_dir.is_some() {
        if !skip_wt_gitfile {
            if let Some(ref wt) = work_tree {
                let canon_gd = fs::canonicalize(&git_dir).unwrap_or_else(|_| git_dir.clone());
                let target_file = gitfile_write_path.unwrap_or_else(|| wt.join(".git"));
                fs::write(target_file, format!("gitdir: {}\n", canon_gd.display()))?;
            }
        }
        repair_linked_worktrees_after_move(&git_dir)?;
    }

    if !quiet {
        let display_gd = fs::canonicalize(&git_dir).unwrap_or_else(|_| git_dir.clone());
        let mut s = display_gd.to_string_lossy().into_owned();
        if !s.ends_with('/') {
            s.push('/');
        }
        if is_reinit {
            println!("Reinitialized existing Git repository in {}", s);
        } else {
            println!("Initialized empty Git repository in {}", s);
        }
    }

    Ok(0)
}

pub(crate) fn default_branch_name(config: &Config) -> String {
    default_branch_name_with_source(config).0
}

fn default_branch_name_with_source(config: &Config) -> (String, bool) {
    if let Ok(env_b) = env::var("GIT_TEST_DEFAULT_INITIAL_BRANCH_NAME") {
        let trimmed = env_b.trim();
        if !trimmed.is_empty() {
            return (trimmed.to_string(), false);
        }
    }
    if let Some(b) = config.get("init.defaultbranch") {
        let trimmed = b.trim();
        if !trimmed.is_empty() {
            return (trimmed.to_string(), false);
        }
    }
    ("master".to_string(), true)
}

fn resolve_abs(base: &Path, p: &Path) -> PathBuf {
    let joined = if p.is_absolute() {
        p.to_path_buf()
    } else {
        base.join(p)
    };
    normalize_path(&joined)
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

fn create_dir_if_missing(path: &Path) -> io::Result<()> {
    match fs::create_dir(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        Err(e) => Err(e),
    }
}

/// Creates the built-in default repository template inside `git_dir`.
///
/// This is the fallback used when `git init` / `git clone` has no explicit `--template`,
/// `GIT_TEMPLATE_DIR`, or `init.templateDir`: it materializes the empty `branches/`, `hooks/`,
/// and `info/` directories plus the seeded `description` and `info/exclude` files. Existing
/// files are never overwritten, so re-initializing or layering a template on top is safe.
pub(crate) fn create_default_repo_template(git_dir: &Path) -> Result<(), CliError> {
    for sub in ["branches", "hooks", "info"] {
        create_dir_if_missing(&git_dir.join(sub))?;
    }
    let desc_path = git_dir.join("description");
    if !desc_path.exists() {
        fs::write(
            &desc_path,
            "Unnamed repository; edit this file 'description' to name the repository.\n",
        )?;
    }
    let exclude_path = git_dir.join("info/exclude");
    if !exclude_path.exists() {
        fs::write(
            &exclude_path,
            "# git ls-files --others --exclude-from=.git/info/exclude\n",
        )?;
    }
    Ok(())
}

fn copy_template_dir(src: &Path, dst: &Path) -> Result<(), CliError> {
    let mut buf = Vec::with_capacity(8192);
    copy_template_dir_with_buf(src, dst, &mut buf)
}

fn copy_template_dir_with_buf(src: &Path, dst: &Path, buf: &mut Vec<u8>) -> Result<(), CliError> {
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        let src_path = entry.path();
        let dst_path = dst.join(&name);
        let ftype = entry.file_type()?;
        if ftype.is_symlink() {
            if fs::symlink_metadata(&dst_path).is_err() {
                let target = fs::read_link(&src_path)?;
                std::os::unix::fs::symlink(target, &dst_path)?;
            }
        } else if ftype.is_dir() {
            create_dir_if_missing(&dst_path)?;
            copy_template_dir_with_buf(&src_path, &dst_path, buf)?;
        } else if ftype.is_file() {
            let mut src_file = fs::File::open(&src_path)?;
            let meta = src_file.metadata()?;
            let mode = meta.permissions().mode() & 0o777;
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(mode)
                .open(&dst_path)
            {
                Ok(mut dst_file) => {
                    let len = meta.len() as usize;
                    if len > 0 {
                        buf.resize(len, 0);
                        src_file.read_exact(buf)?;
                        dst_file.write_all(buf)?;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e.into()),
            }
        }
    }
    Ok(())
}

fn probe_filemode_file(file: &fs::File) -> bool {
    let Ok(orig_meta) = file.metadata() else {
        return true;
    };
    let orig_mode = orig_meta.permissions().mode();
    let test_mode = orig_mode ^ 0o100;
    if file
        .set_permissions(fs::Permissions::from_mode(test_mode))
        .is_err()
    {
        return false;
    }
    let changed = file
        .metadata()
        .map(|m| (m.permissions().mode() & 0o100) == (test_mode & 0o100))
        .unwrap_or(false);
    let _ = file.set_permissions(fs::Permissions::from_mode(orig_mode));
    changed
}

fn probe_filemode(config_path: &Path) -> bool {
    let Ok(orig_meta) = fs::metadata(config_path) else {
        return true;
    };
    let orig_mode = orig_meta.permissions().mode();
    let test_mode = orig_mode ^ 0o100;
    if fs::set_permissions(config_path, fs::Permissions::from_mode(test_mode)).is_err() {
        return false;
    }
    let changed = fs::metadata(config_path)
        .map(|m| (m.permissions().mode() & 0o100) == (test_mode & 0o100))
        .unwrap_or(false);
    let _ = fs::set_permissions(config_path, fs::Permissions::from_mode(orig_mode));
    changed
}

fn probe_ignorecase(git_dir: &Path) -> bool {
    git_dir.join("CoNfIg").exists()
}

fn repair_linked_worktrees_after_move(new_common_dir: &Path) -> Result<(), CliError> {
    let wt_root = new_common_dir.join("worktrees");
    if !wt_root.is_dir() {
        return Ok(());
    }
    for ent in fs::read_dir(&wt_root)? {
        let ent = ent?;
        let admin_dir = ent.path();
        if !admin_dir.is_dir() {
            continue;
        }
        let gitdir_file = admin_dir.join("gitdir");
        let Ok(raw_target) = fs::read_to_string(&gitdir_file) else {
            continue;
        };
        let target_str = raw_target.trim();
        if target_str.is_empty() {
            continue;
        }
        let wt_dot_git = {
            let p = PathBuf::from(target_str);
            if p.is_absolute() {
                p
            } else {
                normalize_path(&admin_dir.join(p))
            }
        };
        if wt_dot_git.is_file() {
            let canon_admin = fs::canonicalize(&admin_dir).unwrap_or(admin_dir);
            fs::write(
                &wt_dot_git,
                format!("gitdir: {}\n", canon_admin.display()),
            )?;
        }
    }
    Ok(())
}

// ============================================================================
// `git var`
// ============================================================================

fn cmd_var(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut list = false;
    let mut name: Option<String> = None;

    for arg in args {
        match arg.as_str() {
            "-l" => list = true,
            "-h" | "--help" => {
                println!("usage: git var (-l | <variable>)");
                return Ok(0);
            }
            other if other.starts_with('-') => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            other => {
                if name.is_some() {
                    return Err(CliError::usage("usage: git var (-l | <variable>)"));
                }
                name = Some(other.to_string());
            }
        }
    }

    if list && name.is_some() {
        return Err(CliError::usage("usage: git var (-l | <variable>)"));
    }
    if !list && name.is_none() {
        return Err(CliError::usage("usage: git var (-l | <variable>)"));
    }

    let config = Repo::open_with_config_only(opts)?;
    let resolver = IdentResolver::new(&config);

    if list {
        for (_, k, v) in config.entries() {
            match v {
                Some(val) => println!("{}={}", k, val),
                None => println!("{}", k),
            }
        }
        if let Ok(v) = resolver.format_ident_var(IdentKind::Committer) {
            println!("GIT_COMMITTER_IDENT={}", v);
        }
        if let Ok(v) = resolver.format_ident_var(IdentKind::Author) {
            println!("GIT_AUTHOR_IDENT={}", v);
        }
        if let Ok(v) = resolve_editor(&config) {
            println!("GIT_EDITOR={}", v);
        }
        if let Ok(v) = resolve_sequence_editor(&config) {
            println!("GIT_SEQUENCE_EDITOR={}", v);
        }
        println!("GIT_PAGER={}", resolve_pager(&config));
        println!("GIT_DEFAULT_BRANCH={}", default_branch_name(&config));
        if let Some(v) = resolve_attr_source(&config) {
            println!("GIT_ATTR_SOURCE={}", v);
        }
        return Ok(0);
    }

    let var_name = name.unwrap();
    let value = match var_name.as_str() {
        "GIT_AUTHOR_IDENT" => resolver.format_ident_var(IdentKind::Author)?,
        "GIT_COMMITTER_IDENT" => resolver.format_ident_var(IdentKind::Committer)?,
        "GIT_EDITOR" => resolve_editor(&config)?,
        "GIT_SEQUENCE_EDITOR" => resolve_sequence_editor(&config)?,
        "GIT_PAGER" => resolve_pager(&config),
        "GIT_DEFAULT_BRANCH" => default_branch_name(&config),
        "GIT_ATTR_SOURCE" => resolve_attr_source(&config).ok_or_else(|| {
            CliError::fail("fatal: GIT_ATTR_SOURCE is not set")
        })?,
        other => {
            return Err(CliError::fail(format!("unknown variable '{}'", other)));
        }
    };
    println!("{}", value);
    Ok(0)
}

fn resolve_editor(config: &Config) -> Result<String, CliError> {
    let terminal_is_dumb = env::var("TERM")
        .map(|t| t == "dumb")
        .unwrap_or(false);
    let candidate = env::var("GIT_EDITOR")
        .ok()
        .filter(|v| !v.is_empty())
        .or_else(|| config.get("core.editor").filter(|v| !v.is_empty()))
        .or_else(|| {
            if terminal_is_dumb {
                None
            } else {
                env::var("VISUAL").ok().filter(|v| !v.is_empty())
            }
        })
        .or_else(|| env::var("EDITOR").ok().filter(|v| !v.is_empty()));

    match candidate {
        Some(ed) => Ok(ed),
        None if terminal_is_dumb => Err(CliError::fatal(
            "Terminal is dumb, but EDITOR unset",
        )),
        None => Ok("vi".to_string()),
    }
}

fn resolve_sequence_editor(config: &Config) -> Result<String, CliError> {
    if let Ok(v) = env::var("GIT_SEQUENCE_EDITOR") {
        if !v.is_empty() {
            return Ok(v);
        }
    }
    if let Some(v) = config.get("sequence.editor") {
        if !v.is_empty() {
            return Ok(v);
        }
    }
    resolve_editor(config)
}

fn resolve_pager(config: &Config) -> String {
    env::var("GIT_PAGER")
        .ok()
        .or_else(|| config.get("core.pager"))
        .or_else(|| env::var("PAGER").ok())
        .unwrap_or_else(|| "less".to_string())
}

fn resolve_attr_source(config: &Config) -> Option<String> {
    env::var("GIT_ATTR_SOURCE")
        .ok()
        .filter(|v| !v.is_empty())
        .or_else(|| config.get("attr.tree").filter(|v| !v.is_empty()))
}

// ============================================================================
// `git stripspace`
// ============================================================================

fn cmd_stripspace(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut strip_comments = false;
    let mut comment_lines = false;

    for arg in args {
        match arg.as_str() {
            "-s" | "--strip-comments" => strip_comments = true,
            "-c" | "--comment-lines" => comment_lines = true,
            "-h" | "--help" => {
                println!("usage: git stripspace [-s | --strip-comments] [-c | --comment-lines]");
                return Ok(0);
            }
            other => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
        }
    }

    if strip_comments && comment_lines {
        return Err(CliError::usage(
            "options '-s' and '-c' cannot be used together",
        ));
    }

    let comment_char = if strip_comments || comment_lines {
        let cfg = Repo::open_with_config_only(opts).unwrap_or_default();
        resolve_comment_char(&cfg)
    } else {
        b'#'
    };

    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input)?;
    let output = stripspace_bytes(&input, strip_comments, comment_lines, comment_char);
    io::stdout().write_all(&output)?;
    Ok(0)
}

fn resolve_comment_char(cfg: &Config) -> u8 {
    if let Some(val) = cfg.get("core.commentchar") {
        let bytes = val.as_bytes();
        if bytes.len() == 1 {
            return bytes[0];
        }
    }
    b'#'
}

/// Pure implementation of `git stripspace` matching upstream `strbuf_stripspace`.
pub(crate) fn stripspace_bytes(
    input: &[u8],
    strip_comments: bool,
    comment_lines: bool,
    comment_char: u8,
) -> Vec<u8> {
    if comment_lines {
        let mut out = Vec::with_capacity(input.len() + 32);
        let mut i = 0;
        while i < input.len() {
            let nl = input[i..]
                .iter()
                .position(|&b| b == b'\n')
                .map(|p| i + p);
            let end = nl.unwrap_or(input.len());
            let line = &input[i..end];
            out.push(comment_char);
            if !line.is_empty() {
                out.push(b' ');
                out.extend_from_slice(line);
            }
            out.push(b'\n');
            match nl {
                Some(pos) => i = pos + 1,
                None => break,
            }
        }
        return out;
    }

    let mut out = Vec::with_capacity(input.len());
    let mut consecutive_empty = 0usize;
    let mut seen_non_empty = false;

    let mut i = 0;
    while i < input.len() {
        let nl = input[i..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|p| i + p);
        let end = nl.unwrap_or(input.len());
        let mut line = &input[i..end];
        // Strip trailing CR if CRLF? Upstream strips trailing whitespace (`isspace`: space, tab, \r, \v, \f).
        while let Some(&last) = line.last() {
            if matches!(last, b' ' | b'\t' | b'\r' | 0x0b | 0x0c) {
                line = &line[..line.len() - 1];
            } else {
                break;
            }
        }

        if strip_comments && line.first() == Some(&comment_char) {
            match nl {
                Some(pos) => {
                    i = pos + 1;
                    continue;
                }
                None => break,
            }
        }

        if line.is_empty() {
            if seen_non_empty {
                consecutive_empty += 1;
            }
        } else {
            if seen_non_empty && consecutive_empty > 0 {
                out.push(b'\n');
            }
            out.extend_from_slice(line);
            out.push(b'\n');
            seen_non_empty = true;
            consecutive_empty = 0;
        }

        match nl {
            Some(pos) => i = pos + 1,
            None => break,
        }
    }

    out
}

// ============================================================================
// `git for-each-repo`
// ============================================================================

fn cmd_for_each_repo(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut config_key: Option<String> = None;
    let mut keep_going = false;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--" => {
                i += 1;
                break;
            }
            "--config" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--config' requires a value"))?;
                config_key = Some(val.clone());
                i += 2;
            }
            "--keep-going" => {
                keep_going = true;
                i += 1;
            }
            "--no-keep-going" => {
                keep_going = false;
                i += 1;
            }
            "-h" | "--help" => {
                println!("usage: git for-each-repo --config=<config> [--keep-going] [--] <arguments>");
                return Ok(0);
            }
            other if other.starts_with("--config=") => {
                config_key = Some(other["--config=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with('-') => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            _ => break,
        }
    }

    let key = config_key
        .ok_or_else(|| CliError::fatal("missing --config=<config>"))?;
    let sub_args = &args[i..];
    if sub_args.is_empty() {
        return Err(CliError::usage(
            "usage: git for-each-repo --config=<config> [--] <arguments>",
        ));
    }

    let cfg = Repo::open_with_config_only(opts)?;
    let repos = cfg.get_all(&key);
    if repos.is_empty() {
        return Ok(0);
    }

    let orig_cwd = env::current_dir()?;
    let (sub_opts, sub_cmd, sub_rest) = crate::global::parse(sub_args)
        .map_err(|e| CliError::new(e.code, e.message))?;
    let Some(cmd_name) = sub_cmd else {
        return Err(CliError::usage("missing subcommand for for-each-repo"));
    };

    let mut final_code = 0;
    for raw_repo in repos {
        if raw_repo.is_empty() {
            continue;
        }
        let repo_path = expand_tilde(&raw_repo);
        let mut child_opts = GlobalOpts {
            chdirs: vec![repo_path],
            config_overrides: opts.config_overrides.clone(),
            ..GlobalOpts::default()
        };
        child_opts = child_opts.merge_overlay(&sub_opts);

        let _ = env::set_current_dir(&orig_cwd);
        let code = dispatch::run(&child_opts, &cmd_name, &sub_rest);
        let _ = env::set_current_dir(&orig_cwd);

        if code != 0 {
            if keep_going {
                final_code = code;
            } else {
                return Ok(code);
            }
        }
    }

    Ok(final_code)
}

// ============================================================================
// `git check-ignore`
// ============================================================================

fn cmd_check_ignore(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut quiet = false;
    let mut verbose = false;
    let mut non_matching = false;
    let mut from_stdin = false;
    let mut nul_term = false;
    let mut no_index = false;
    let mut paths: Vec<String> = Vec::new();

    let mut i = 0;
    let mut end_opts = false;
    while i < args.len() {
        let arg = args[i].as_str();
        if end_opts {
            paths.push(args[i].clone());
            i += 1;
            continue;
        }
        match arg {
            "--" => {
                end_opts = true;
                i += 1;
            }
            "-q" | "--quiet" => {
                quiet = true;
                i += 1;
            }
            "-v" | "--verbose" => {
                verbose = true;
                i += 1;
            }
            "-n" | "--non-matching" => {
                non_matching = true;
                i += 1;
            }
            "--stdin" => {
                from_stdin = true;
                i += 1;
            }
            "-z" => {
                nul_term = true;
                i += 1;
            }
            "--no-index" => {
                no_index = true;
                i += 1;
            }
            "-h" | "--help" => {
                println!(
                    "usage: git check-ignore [-q | --quiet] [-v | --verbose] [-n | --non-matching]\n\
                     \t\t[--stdin] [-z] [--no-index] <pathname>..."
                );
                return Ok(0);
            }
            other if other.starts_with('-') && other.len() > 1 => {
                // Support combined short flags like `-vn`, `-qv`.
                if !other.starts_with("--") {
                    for ch in other[1..].chars() {
                        match ch {
                            'q' => quiet = true,
                            'v' => verbose = true,
                            'n' => non_matching = true,
                            'z' => nul_term = true,
                            _ => {
                                return Err(CliError::usage(format!(
                                    "unknown switch `{}`",
                                    ch
                                )));
                            }
                        }
                    }
                    i += 1;
                } else {
                    return Err(CliError::usage(format!("unknown option: {}", other)));
                }
            }
            _ => {
                paths.push(args[i].clone());
                i += 1;
            }
        }
    }

    if from_stdin {
        if !paths.is_empty() {
            return Err(CliError::fatal("cannot specify pathnames with --stdin"));
        }
    } else {
        if nul_term {
            return Err(CliError::fatal("-z only makes sense with --stdin"));
        }
        if paths.is_empty() {
            return Err(CliError::fatal("no path specified"));
        }
    }
    if quiet {
        if paths.len() > 1 {
            return Err(CliError::fatal(
                "--quiet is only valid with a single pathname",
            ));
        }
        if verbose {
            return Err(CliError::fatal("cannot have both --quiet and --verbose"));
        }
    }
    if non_matching && !verbose {
        return Err(CliError::fatal(
            "--non-matching is only valid with --verbose",
        ));
    }

    let repo = Repo::open(opts)?;
    let wt = repo.work_tree()?.to_path_buf();
    let has_explicit_wt = opts.work_tree.is_some()
        || env::var_os("GIT_WORK_TREE").is_some_and(|v| !v.is_empty());
    if !has_explicit_wt {
        if let Ok(cwd) = env::current_dir() {
            let cwd_canon = fs::canonicalize(&cwd).unwrap_or(cwd);
            if cwd_canon.starts_with(repo.paths().git_dir()) {
                return Err(CliError::fatal(
                    "this operation must be run in a work tree",
                ));
            }
        }
    }
    let index = if no_index {
        None
    } else {
        repo.index().ok()
    };

    let base_stack = load_check_ignore_base_stack(repo.paths(), repo.config(), &wt)?;
    let mut any_matched = false;
    let mut stdout = io::stdout();

    let mut process_one = |raw_arg: &str| -> Result<(), CliError> {
        let had_trailing_slash = raw_arg.ends_with('/') && raw_arg != "/";
        let rel = repo.rel_path(raw_arg)?;
        if rel.is_empty() {
            if non_matching && !quiet {
                write_check_ignore_line(
                    &mut stdout,
                    None,
                    raw_arg,
                    verbose,
                    nul_term,
                    repo.config(),
                    &wt,
                )?;
                stdout.flush()?;
            }
            return Ok(());
        }

        // Validate strict ancestor components for symlink traversal and submodule boundaries.
        validate_check_ignore_ancestors(&wt, index.as_ref(), &rel, raw_arg)?;

        // Check if path is tracked in index (unless --no-index).
        if let Some(ref idx) = index {
            if idx.get(rel.as_bytes(), 0).is_some()
                || idx.get(rel.as_bytes(), 1).is_some()
                || idx.get(rel.as_bytes(), 2).is_some()
                || idx.get(rel.as_bytes(), 3).is_some()
            {
                if non_matching && !quiet {
                    write_check_ignore_line(
                        &mut stdout,
                        None,
                        raw_arg,
                        verbose,
                        nul_term,
                        repo.config(),
                        &wt,
                    )?;
                    stdout.flush()?;
                }
                return Ok(());
            }
        }

        let abs_path = wt.join(&rel);
        let is_dir = had_trailing_slash || abs_path.is_dir();

        // Build directory-scoped ignore stack for `rel` and check parent directories too.
        let found = check_ignore_with_worktree(&base_stack, &wt, &rel, is_dir)?;

        match found {
            Some(m) => {
                // In git check-ignore:
                // - Without `-v`, negated (`!pattern`) does NOT count as ignored!
                // - With `-v`, a negated rule IS printed (and causes exit 0)!
                let is_hit = match m.result {
                    MatchResult::Ignored => true,
                    MatchResult::NotIgnored => verbose,
                    MatchResult::Undecided => false,
                };
                if is_hit {
                    any_matched = true;
                    if !quiet {
                        write_check_ignore_line(
                            &mut stdout,
                            Some(&m),
                            raw_arg,
                            verbose,
                            nul_term,
                            repo.config(),
                            &wt,
                        )?;
                        stdout.flush()?;
                    }
                } else if non_matching && !quiet {
                    write_check_ignore_line(
                        &mut stdout,
                        None,
                        raw_arg,
                        verbose,
                        nul_term,
                        repo.config(),
                        &wt,
                    )?;
                    stdout.flush()?;
                }
            }
            None => {
                if non_matching && !quiet {
                    write_check_ignore_line(
                        &mut stdout,
                        None,
                        raw_arg,
                        verbose,
                        nul_term,
                        repo.config(),
                        &wt,
                    )?;
                    stdout.flush()?;
                }
            }
        }
        Ok(())
    };

    if from_stdin {
        let stdin = io::stdin();
        let mut reader = BufReader::new(stdin.lock());
        let mut buf = Vec::new();
        let delim = if nul_term { b'\0' } else { b'\n' };
        loop {
            buf.clear();
            let n = reader.read_until(delim, &mut buf)?;
            if n == 0 {
                break;
            }
            if buf.last() == Some(&delim) {
                buf.pop();
            }
            if !nul_term && buf.last() == Some(&b'\r') {
                buf.pop();
            }
            if buf.is_empty() {
                continue;
            }
            let item = if nul_term {
                String::from_utf8_lossy(&buf).into_owned()
            } else {
                let text = String::from_utf8_lossy(&buf);
                if text.starts_with('"') {
                    let unq = unquote_c_style(&text)?;
                    String::from_utf8_lossy(&unq).into_owned()
                } else {
                    text.into_owned()
                }
            };
            process_one(&item)?;
        }
    } else {
        for raw_arg in &paths {
            process_one(raw_arg)?;
        }
    }

    Ok(if any_matched { 0 } else { 1 })
}

fn load_check_ignore_base_stack(
    paths: &RepoPaths,
    config: &Config,
    wt: &Path,
) -> Result<IgnoreStack, CliError> {
    let mut stack = IgnoreStack::new();
    if let Some(Ok(ic)) = config.get_bool("core.ignorecase") {
        stack.set_ignore_case(ic);
    }

    // 1. Lowest precedence: `core.excludesfile` (resolving relative paths against the worktree
    // root so subdirectory invocations find them), or XDG default. Symlinks ARE followed here.
    let global_excludes = if let Some(p) = config.get_path("core.excludesfile") {
        if p.as_os_str().is_empty() {
            None
        } else if p.is_relative() {
            Some(wt.join(p))
        } else {
            Some(p)
        }
    } else if let Some(xdg) = env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        Some(PathBuf::from(xdg).join("git/ignore"))
    } else {
        env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(|h| PathBuf::from(h).join(".config/git/ignore"))
    };
    if let Some(p) = global_excludes {
        if p.is_file() {
            stack.add_file(Path::new(""), &p)?;
        }
    }

    // 2. Repository-local `<common_dir>/info/exclude` (symlinks ARE followed here).
    let info_exclude = paths.common_dir().join("info/exclude");
    if info_exclude.is_file() {
        stack.add_file(Path::new(""), &info_exclude)?;
    }

    Ok(stack)
}

/// Validates that no strict ancestor component of `rel` crosses a symbolic link or enters a
/// submodule/gitlink boundary, returning upstream Git's exact fatal errors.
fn validate_check_ignore_ancestors(
    wt: &Path,
    index: Option<&Index>,
    rel: &str,
    raw_arg: &str,
) -> Result<(), CliError> {
    let parts: Vec<&str> = rel.split('/').collect();
    if parts.len() <= 1 {
        return Ok(());
    }
    let mut prefix = String::new();
    for (idx, part) in parts.iter().enumerate() {
        if idx + 1 == parts.len() {
            break;
        }
        if idx > 0 {
            prefix.push('/');
        }
        prefix.push_str(part);

        let anc_path = wt.join(&prefix);
        if let Ok(meta) = fs::symlink_metadata(&anc_path) {
            if meta.file_type().is_symlink() {
                return Err(CliError::fatal(format!(
                    "pathspec '{}' is beyond a symbolic link",
                    raw_arg
                )));
            }
        }

        let is_gitlink_in_index = index.is_some_and(|idx_ref| {
            (0..=3).any(|stage| {
                idx_ref
                    .get(prefix.as_bytes(), stage)
                    .is_some_and(|e| e.mode() == 0o160000)
            })
        });
        let has_nested_git = fs::symlink_metadata(anc_path.join(".git")).is_ok();
        if is_gitlink_in_index || has_nested_git {
            return Err(CliError::fatal(format!(
                "Pathspec '{}' is in submodule '{}'",
                raw_arg, prefix
            )));
        }
    }
    Ok(())
}

/// Loads an in-tree `.gitignore` file, rejecting symbolic links (matching Git's `O_NOFOLLOW`)
/// with a warning on stderr.
fn add_intree_gitignore_no_symlink(
    stack: &mut IgnoreStack,
    base: &Path,
    file_path: &Path,
    display_rel: &str,
) -> Result<(), CliError> {
    let Ok(meta) = fs::symlink_metadata(file_path) else {
        return Ok(());
    };
    if meta.file_type().is_symlink() {
        eprintln!(
            "warning: unable to access '{}': Too many levels of symbolic links",
            display_rel
        );
        return Ok(());
    }
    if meta.is_file() {
        stack.add_file(base, file_path)?;
    }
    Ok(())
}

fn check_ignore_with_worktree(
    base_stack: &IgnoreStack,
    wt: &Path,
    rel: &str,
    is_dir: bool,
) -> Result<Option<IgnoreMatch>, CliError> {
    let mut stack = base_stack.clone();

    // Load root `.gitignore` if present (rejecting symlinks).
    let root_gi = wt.join(".gitignore");
    add_intree_gitignore_no_symlink(&mut stack, Path::new(""), &root_gi, ".gitignore")?;

    // Check every ancestor directory first (matching Git's parent-dir exclusion rule).
    let parts: Vec<&str> = rel.split('/').collect();
    let mut prefix = String::new();
    for (idx, part) in parts.iter().enumerate() {
        if idx > 0 {
            prefix.push('/');
        }
        prefix.push_str(part);

        let is_last = idx + 1 == parts.len();
        if !is_last {
            // Check if this parent directory is ignored.
            if let Some(m) = stack.check_detailed(prefix.as_bytes(), true) {
                if m.result == MatchResult::Ignored {
                    return Ok(Some(m));
                }
            }
            // Descend into this directory: load `<prefix>/.gitignore` if present (rejecting symlinks).
            let sub_gi = wt.join(&prefix).join(".gitignore");
            let sub_rel = format!("{}/.gitignore", prefix);
            add_intree_gitignore_no_symlink(&mut stack, Path::new(&prefix), &sub_gi, &sub_rel)?;
        } else {
            return Ok(stack.check_detailed(rel.as_bytes(), is_dir));
        }
    }
    Ok(None)
}

fn write_check_ignore_line(
    out: &mut dyn Write,
    matched: Option<&IgnoreMatch>,
    raw_path: &str,
    verbose: bool,
    nul_term: bool,
    config: &Config,
    wt: &Path,
) -> io::Result<()> {
    let format_path = |s: &str| -> String {
        if nul_term {
            s.to_string()
        } else {
            quote_path_for_config(s.as_bytes(), config)
        }
    };

    if verbose {
        let (src, line_str, pat) = match matched {
            Some(m) => {
                let display_src = m
                    .source
                    .strip_prefix(wt)
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_else(|_| m.source.to_string_lossy().into_owned());
                (display_src, m.line_number.to_string(), m.pattern.clone())
            }
            None => (String::new(), String::new(), String::new()),
        };
        if nul_term {
            write!(out, "{}\0{}\0{}\0{}\0", src, line_str, pat, raw_path)?;
        } else {
            writeln!(
                out,
                "{}:{}:{}\t{}",
                format_path(&src),
                line_str,
                format_path(&pat),
                format_path(raw_path)
            )?;
        }
    } else if nul_term {
        write!(out, "{}\0", raw_path)?;
    } else {
        writeln!(out, "{}", format_path(raw_path))?;
    }
    Ok(())
}

// ============================================================================
// `git check-attr`
// ============================================================================

fn cmd_check_attr(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut all_attrs = false;
    let mut cached = false;
    let mut from_stdin = false;
    let mut nul_term = false;
    let mut source_tree: Option<String> = None;

    let mut i = 0;
    let mut saw_double_dash = false;
    let mut before_dd: Vec<String> = Vec::new();
    let mut after_dd: Vec<String> = Vec::new();

    while i < args.len() {
        let arg = args[i].as_str();
        if saw_double_dash {
            after_dd.push(args[i].clone());
            i += 1;
            continue;
        }
        match arg {
            "--" => {
                saw_double_dash = true;
                i += 1;
            }
            "-a" | "--all" => {
                all_attrs = true;
                i += 1;
            }
            "--cached" => {
                cached = true;
                i += 1;
            }
            "--stdin" => {
                from_stdin = true;
                i += 1;
            }
            "-z" => {
                nul_term = true;
                i += 1;
            }
            "--source" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--source' requires a value"))?;
                source_tree = Some(val.clone());
                i += 2;
            }
            "-h" | "--help" => {
                println!(
                    "usage: git check-attr [-a | --all | <attr>...] [--] <pathname>...\n\
                     \t\tgit check-attr --stdin [-z] [-a | --all | <attr>...]"
                );
                return Ok(0);
            }
            other if other.starts_with("--source=") => {
                source_tree = Some(other["--source=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            _ => {
                before_dd.push(args[i].clone());
                i += 1;
            }
        }
    }

    let (attrs, paths) = if all_attrs {
        if !before_dd.is_empty() && saw_double_dash {
            return Err(CliError::fatal(
                "cannot specify attributes with --all",
            ));
        }
        if from_stdin {
            if !before_dd.is_empty() || !after_dd.is_empty() {
                return Err(CliError::fatal("cannot specify pathnames with --stdin"));
            }
            (Vec::new(), Vec::new())
        } else {
            let p = if saw_double_dash { after_dd } else { before_dd };
            (Vec::new(), p)
        }
    } else if from_stdin {
        if saw_double_dash && !after_dd.is_empty() {
            return Err(CliError::fatal("cannot specify pathnames with --stdin"));
        }
        (before_dd, Vec::new())
    } else if saw_double_dash {
        (before_dd, after_dd)
    } else {
        // Without `--`, first arg is attribute and remaining args are paths (matching upstream git).
        if before_dd.len() < 2 {
            return Err(CliError::usage(
                "usage: git check-attr [-a | --all | <attr>...] [--] <pathname>...",
            ));
        }
        let attr = before_dd[0].clone();
        let rest = before_dd[1..].to_vec();
        (vec![attr], rest)
    };

    if !all_attrs && attrs.is_empty() {
        return Err(CliError::fatal("no attribute specified"));
    }
    for attr in &attrs {
        if !is_valid_attr_name(attr) {
            return Err(CliError::fatal(format!(
                "{}: not a valid attribute name",
                attr
            )));
        }
    }
    if !from_stdin && paths.is_empty() {
        return Err(CliError::usage("no path specified"));
    }

    let repo = Repo::open(opts)?;
    let wt = repo.paths().work_tree().map(Path::to_path_buf);
    let idx = repo.index().ok();
    let ignore_case = repo
        .config()
        .get_bool("core.ignorecase")
        .and_then(Result::ok)
        .unwrap_or(false);

    let effective_source = source_tree.or_else(|| resolve_attr_source(repo.config()));
    let source_tree_oid = match effective_source {
        Some(ref spec) => {
            let oid = resolve_rev(&repo, spec)?;
            Some(crate::cli_util::peel_to_tree(repo.odb(), &oid)?)
        }
        None => None,
    };

    let mut stdout = io::stdout();
    let mut process_one = |raw_arg: &str| -> Result<(), CliError> {
        let rel = if repo.paths().is_bare() {
            raw_arg.trim_start_matches('/').to_string()
        } else {
            repo.rel_path(raw_arg)?
        };
        let stack = build_attr_stack(
            &repo,
            wt.as_deref(),
            idx.as_ref(),
            source_tree_oid.as_ref(),
            cached,
            ignore_case,
            &rel,
        )?;
        let query_rel = if ignore_case {
            rel.to_ascii_lowercase()
        } else {
            rel
        };

        if all_attrs {
            for (name, val) in stack.all(query_rel.as_bytes()) {
                if val == AttributeValue::Unspecified {
                    continue;
                }
                write_check_attr_line(
                    &mut stdout,
                    raw_arg,
                    &name,
                    &val,
                    nul_term,
                    repo.config(),
                )?;
            }
        } else {
            for attr_name in &attrs {
                let val = stack.get(query_rel.as_bytes(), attr_name);
                write_check_attr_line(
                    &mut stdout,
                    raw_arg,
                    attr_name,
                    &val,
                    nul_term,
                    repo.config(),
                )?;
            }
        }
        stdout.flush()?;
        Ok(())
    };

    if from_stdin {
        let stdin = io::stdin();
        let mut reader = BufReader::new(stdin.lock());
        let mut buf = Vec::new();
        let delim = if nul_term { b'\0' } else { b'\n' };
        loop {
            buf.clear();
            let n = reader.read_until(delim, &mut buf)?;
            if n == 0 {
                break;
            }
            if buf.last() == Some(&delim) {
                buf.pop();
            }
            if !nul_term && buf.last() == Some(&b'\r') {
                buf.pop();
            }
            if buf.is_empty() {
                continue;
            }
            let item = if nul_term {
                String::from_utf8_lossy(&buf).into_owned()
            } else {
                let text = String::from_utf8_lossy(&buf);
                if text.starts_with('"') {
                    let unq = unquote_c_style(&text)?;
                    String::from_utf8_lossy(&unq).into_owned()
                } else {
                    text.into_owned()
                }
            };
            process_one(&item)?;
        }
    } else {
        for raw_arg in &paths {
            process_one(raw_arg)?;
        }
    }

    Ok(0)
}

fn is_valid_attr_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes[0] == b'-' {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_'))
}

fn preprocess_attr_rules(text: &str, ignore_case: bool) -> String {
    let mut out = String::with_capacity(text.len());
    for (idx, raw_line) in text.split('\n').enumerate() {
        let lineno = idx + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.len() >= 2048 {
            eprintln!("warning: ignoring overly long attributes line {}", lineno);
            continue;
        }
        let trimmed = line.trim_start_matches([' ', '\t']);
        if trimmed.is_empty() || trimmed.starts_with('#') {
            out.push_str(line);
            out.push('\n');
            continue;
        }
        if trimmed.starts_with('!') {
            eprintln!(
                "Negative patterns are ignored in git attributes\nUse '\\!' for literal leading exclamation."
            );
            continue;
        }
        if !ignore_case || trimmed.starts_with("[attr]") {
            out.push_str(line);
            out.push('\n');
            continue;
        }
        // Lowercase only the pattern token (preserving attribute names & values).
        let bytes = trimmed.as_bytes();
        let split_pos = if bytes[0] == b'"' {
            let mut j = 1;
            while j < bytes.len() {
                if bytes[j] == b'\\' && j + 1 < bytes.len() {
                    j += 2;
                    continue;
                }
                if bytes[j] == b'"' {
                    j += 1;
                    break;
                }
                j += 1;
            }
            j
        } else {
            trimmed
                .find(|c: char| c == ' ' || c == '\t')
                .unwrap_or(trimmed.len())
        };
        let (pat, rest) = trimmed.split_at(split_pos);
        out.push_str(&pat.to_ascii_lowercase());
        out.push_str(rest);
        out.push('\n');
    }
    out
}

fn build_attr_stack(
    repo: &Repo,
    wt: Option<&Path>,
    idx: Option<&Index>,
    source_tree: Option<&ObjectId>,
    cached: bool,
    ignore_case: bool,
    rel: &str,
) -> Result<AttributeStack, CliError> {
    let mut stack = AttributeStack::new();
    // 1. Lowest precedence: global `core.attributesFile` / XDG default.
    if let Some(global_path) = resolve_global_attr_file(repo.config()) {
        if global_path.is_file() {
            let raw = fs::read(&global_path)?;
            let processed = preprocess_attr_rules(&String::from_utf8_lossy(&raw), ignore_case);
            stack.add_rules(Path::new(""), &processed);
        }
    }

    // 2. `.gitattributes` from root down through every parent directory of `rel`.
    let mut dir_prefixes: Vec<String> = vec![String::new()];
    let parts: Vec<&str> = rel.split('/').collect();
    if parts.len() > 1 {
        let mut cur = String::new();
        for p in &parts[..parts.len() - 1] {
            if !cur.is_empty() {
                cur.push('/');
            }
            cur.push_str(p);
            dir_prefixes.push(cur.clone());
        }
    }

    for dir in &dir_prefixes {
        let attr_rel = if dir.is_empty() {
            ".gitattributes".to_string()
        } else {
            format!("{}/.gitattributes", dir)
        };
        let base_dir = if ignore_case {
            dir.to_ascii_lowercase()
        } else {
            dir.clone()
        };
        if let Some(tree_oid) = source_tree {
            if let Some(bytes) = read_blob_from_tree(repo, tree_oid, &attr_rel)? {
                let processed =
                    preprocess_attr_rules(&String::from_utf8_lossy(&bytes), ignore_case);
                stack.add_rules(Path::new(&base_dir), &processed);
            }
        } else if cached || wt.is_none() {
            if let Some(index) = idx {
                if let Some(entry) = index.get(attr_rel.as_bytes(), 0) {
                    if let Some(obj) = repo.odb().read(entry.id())? {
                        let processed = preprocess_attr_rules(
                            &String::from_utf8_lossy(obj.data()),
                            ignore_case,
                        );
                        stack.add_rules(Path::new(&base_dir), &processed);
                    }
                }
            }
        } else if let Some(wt_path) = wt {
            let wt_attr = wt_path.join(&attr_rel);
            let sym_meta = fs::symlink_metadata(&wt_attr).ok();
            let is_symlink = sym_meta
                .as_ref()
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(false);
            if is_symlink {
                eprintln!(
                    "warning: unable to access '{}': Too many levels of symbolic links",
                    attr_rel
                );
            } else if wt_attr.is_file() {
                let raw = fs::read(&wt_attr)?;
                let processed = preprocess_attr_rules(&String::from_utf8_lossy(&raw), ignore_case);
                stack.add_rules(Path::new(&base_dir), &processed);
            } else if let Some(index) = idx {
                if let Some(entry) = index.get(attr_rel.as_bytes(), 0) {
                    if let Some(obj) = repo.odb().read(entry.id())? {
                        let processed = preprocess_attr_rules(
                            &String::from_utf8_lossy(obj.data()),
                            ignore_case,
                        );
                        stack.add_rules(Path::new(&base_dir), &processed);
                    }
                }
            }
        }
    }

    // 3. Highest precedence: `<common_dir>/info/attributes` (symlinks respected).
    let info_attr = repo.paths().common_dir().join("info/attributes");
    if info_attr.is_file() {
        let raw = fs::read(&info_attr)?;
        let processed = preprocess_attr_rules(&String::from_utf8_lossy(&raw), ignore_case);
        stack.add_rules(Path::new(""), &processed);
    }
    Ok(stack)
}

fn resolve_global_attr_file(config: &Config) -> Option<PathBuf> {
    if let Some(val) = config.get("core.attributesfile") {
        if val.is_empty() {
            return None;
        }
        return Some(expand_tilde(&val));
    }
    if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return Some(PathBuf::from(xdg).join("git/attributes"));
        }
    }
    env::var("HOME")
        .ok()
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".config/git/attributes"))
}

fn read_blob_from_tree(
    repo: &Repo,
    tree_oid: &ObjectId,
    rel_path: &str,
) -> Result<Option<Vec<u8>>, CliError> {
    let mut cur_tree_id = *tree_oid;
    let parts: Vec<&str> = rel_path.split('/').filter(|s| !s.is_empty()).collect();
    for (idx, part) in parts.iter().enumerate() {
        let Some(obj) = repo.odb().read(&cur_tree_id)? else {
            return Ok(None);
        };
        if obj.kind() != ObjectKind::Tree {
            return Ok(None);
        }
        let tree = Tree::parse(obj.data())?;
        let Some(entry) = tree.get(part.as_bytes()) else {
            return Ok(None);
        };
        if idx + 1 == parts.len() {
            if entry.mode().is_tree() {
                return Ok(None);
            }
            let Some(blob) = repo.odb().read(entry.id())? else {
                return Ok(None);
            };
            return Ok(Some(blob.data().to_vec()));
        } else {
            if !entry.mode().is_tree() {
                return Ok(None);
            }
            cur_tree_id = *entry.id();
        }
    }
    Ok(None)
}

fn write_check_attr_line(
    out: &mut dyn Write,
    raw_path: &str,
    attr: &str,
    val: &AttributeValue,
    nul_term: bool,
    config: &Config,
) -> io::Result<()> {
    let val_str = match val {
        AttributeValue::Set => "set",
        AttributeValue::Unset => "unset",
        AttributeValue::Unspecified => "unspecified",
        AttributeValue::Value(s) => s.as_str(),
    };
    if nul_term {
        write!(out, "{}\0{}\0{}\0", raw_path, attr, val_str)
    } else {
        let quoted = quote_path_for_config(raw_path.as_bytes(), config);
        writeln!(out, "{}: {}: {}", quoted, attr, val_str)
    }
}

// ============================================================================
// `git config`
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConfigAction {
    Default,
    Get,
    GetAll,
    GetRegexp,
    GetUrlMatch,
    List,
    Add,
    ReplaceAll,
    Unset,
    UnsetAll,
    RenameSection,
    RemoveSection,
    GetColor,
    GetColorBool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConfigType {
    None,
    Bool,
    Int,
    BoolOrInt,
    Path,
    ExpiryDate,
    Color,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ConfigTarget {
    Default,
    Local,
    Global,
    System,
    Worktree,
    File(PathBuf),
    Stdin,
    Blob(String),
}

#[derive(Clone, Debug)]
enum ConfigOrigin {
    File(PathBuf),
    Blob(String),
    Stdin,
    CommandLine,
}

impl ConfigOrigin {
    fn format(&self, nul_term: bool) -> String {
        match self {
            ConfigOrigin::File(p) => {
                let s = p.to_string_lossy();
                if nul_term {
                    format!("file:{}", s)
                } else {
                    format!("file:{}", quote_path(s.as_bytes(), true))
                }
            }
            ConfigOrigin::Blob(spec) => {
                if nul_term {
                    format!("blob:{}", spec)
                } else {
                    format!("blob:{}", quote_path(spec.as_bytes(), true))
                }
            }
            ConfigOrigin::Stdin => "standard input:".to_string(),
            ConfigOrigin::CommandLine => "command line:".to_string(),
        }
    }
}

#[derive(Clone, Debug)]
struct RichConfigEntry {
    scope: ConfigScope,
    origin: ConfigOrigin,
    key: String,
    value: Option<String>,
}

fn cmd_config(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut action = ConfigAction::Default;
    let mut ctype = ConfigType::None;
    let mut target = ConfigTarget::Default;
    let mut target_count = 0usize;
    let mut show_origin = false;
    let mut show_scope = false;
    let mut name_only = false;
    let mut nul_term = false;
    let mut fixed_value = false;
    let mut includes: Option<bool> = None;
    let mut default_val: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();

    let set_action = |cur: &mut ConfigAction, next: ConfigAction| -> Result<(), CliError> {
        if *cur != ConfigAction::Default && *cur != next {
            return Err(CliError::usage("only one action at a time"));
        }
        *cur = next;
        Ok(())
    };

    let set_type = |cur: &mut ConfigType, next: ConfigType| -> Result<(), CliError> {
        if *cur != ConfigType::None && *cur != next {
            return Err(CliError::usage("only one type at a time"));
        }
        *cur = next;
        Ok(())
    };

    let mut i = 0;
    let mut end_opts = false;
    while i < args.len() {
        let arg = args[i].as_str();
        if end_opts {
            positional.push(args[i].clone());
            i += 1;
            continue;
        }
        match arg {
            "--" => {
                end_opts = true;
                i += 1;
            }
            "-h" | "--help" => {
                println!("usage: git config [<options>]");
                return Ok(0);
            }
            "--local" => {
                target = ConfigTarget::Local;
                target_count += 1;
                i += 1;
            }
            "--global" => {
                target = ConfigTarget::Global;
                target_count += 1;
                i += 1;
            }
            "--system" => {
                target = ConfigTarget::System;
                target_count += 1;
                i += 1;
            }
            "--worktree" => {
                target = ConfigTarget::Worktree;
                target_count += 1;
                i += 1;
            }
            "-f" | "--file" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--file' requires a value"))?;
                target = if val == "-" {
                    ConfigTarget::Stdin
                } else {
                    ConfigTarget::File(PathBuf::from(val))
                };
                target_count += 1;
                i += 2;
            }
            "--blob" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--blob' requires a value"))?;
                target = ConfigTarget::Blob(val.clone());
                target_count += 1;
                i += 2;
            }
            "--get" => {
                set_action(&mut action, ConfigAction::Get)?;
                i += 1;
            }
            "--get-all" => {
                set_action(&mut action, ConfigAction::GetAll)?;
                i += 1;
            }
            "--get-regexp" => {
                set_action(&mut action, ConfigAction::GetRegexp)?;
                i += 1;
            }
            "--get-urlmatch" => {
                set_action(&mut action, ConfigAction::GetUrlMatch)?;
                i += 1;
            }
            "-l" | "--list" => {
                set_action(&mut action, ConfigAction::List)?;
                i += 1;
            }
            "--add" => {
                set_action(&mut action, ConfigAction::Add)?;
                i += 1;
            }
            "--replace-all" => {
                set_action(&mut action, ConfigAction::ReplaceAll)?;
                i += 1;
            }
            "--unset" => {
                set_action(&mut action, ConfigAction::Unset)?;
                i += 1;
            }
            "--unset-all" => {
                set_action(&mut action, ConfigAction::UnsetAll)?;
                i += 1;
            }
            "--rename-section" => {
                set_action(&mut action, ConfigAction::RenameSection)?;
                i += 1;
            }
            "--remove-section" => {
                set_action(&mut action, ConfigAction::RemoveSection)?;
                i += 1;
            }
            "--get-color" => {
                set_action(&mut action, ConfigAction::GetColor)?;
                i += 1;
            }
            "--get-colorbool" => {
                set_action(&mut action, ConfigAction::GetColorBool)?;
                i += 1;
            }
            "--bool" => {
                set_type(&mut ctype, ConfigType::Bool)?;
                i += 1;
            }
            "--int" => {
                set_type(&mut ctype, ConfigType::Int)?;
                i += 1;
            }
            "--bool-or-int" => {
                set_type(&mut ctype, ConfigType::BoolOrInt)?;
                i += 1;
            }
            "--path" => {
                set_type(&mut ctype, ConfigType::Path)?;
                i += 1;
            }
            "--expiry-date" => {
                set_type(&mut ctype, ConfigType::ExpiryDate)?;
                i += 1;
            }
            "--no-type" => {
                ctype = ConfigType::None;
                i += 1;
            }
            "--type" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--type' requires a value"))?;
                set_type(&mut ctype, parse_config_type(val)?)?;
                i += 2;
            }
            "--default" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--default' requires a value"))?;
                default_val = Some(val.clone());
                i += 2;
            }
            "--show-origin" => {
                show_origin = true;
                i += 1;
            }
            "--no-show-origin" => {
                show_origin = false;
                i += 1;
            }
            "--show-scope" => {
                show_scope = true;
                i += 1;
            }
            "--no-show-scope" => {
                show_scope = false;
                i += 1;
            }
            "--name-only" => {
                name_only = true;
                i += 1;
            }
            "--no-name-only" => {
                name_only = false;
                i += 1;
            }
            "-z" | "--null" => {
                nul_term = true;
                i += 1;
            }
            "--no-null" => {
                nul_term = false;
                i += 1;
            }
            "--fixed-value" => {
                fixed_value = true;
                i += 1;
            }
            "--no-fixed-value" => {
                fixed_value = false;
                i += 1;
            }
            "--includes" => {
                includes = Some(true);
                i += 1;
            }
            "--no-includes" => {
                includes = Some(false);
                i += 1;
            }
            "--comment" => {
                let _ = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--comment' requires a value"))?;
                i += 2;
            }
            other if other.starts_with("--file=") => {
                let val = &other["--file=".len()..];
                target = if val == "-" {
                    ConfigTarget::Stdin
                } else {
                    ConfigTarget::File(PathBuf::from(val))
                };
                target_count += 1;
                i += 1;
            }
            other if other.starts_with("-f") && other.len() > 2 => {
                let val = &other[2..];
                target = if val == "-" {
                    ConfigTarget::Stdin
                } else {
                    ConfigTarget::File(PathBuf::from(val))
                };
                target_count += 1;
                i += 1;
            }
            other if other.starts_with("--blob=") => {
                target = ConfigTarget::Blob(other["--blob=".len()..].to_string());
                target_count += 1;
                i += 1;
            }
            other if other.starts_with("--type=") => {
                set_type(&mut ctype, parse_config_type(&other["--type=".len()..])?)?;
                i += 1;
            }
            other if other.starts_with("--default=") => {
                default_val = Some(other["--default=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--comment=") => {
                i += 1;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            _ => {
                // `git config` stops option parsing at the first positional argument
                // (PARSE_OPT_STOP_AT_NON_OPTION), so values like `-1` after the key are
                // accepted as positional values rather than rejected as unknown options.
                end_opts = true;
                positional.push(args[i].clone());
                i += 1;
            }
        }
    }

    if target_count > 1 {
        return Err(CliError::fatal("only one config file at a time"));
    }

    // Honour `GIT_CONFIG` env var if no explicit target was selected.
    if target == ConfigTarget::Default {
        if let Ok(env_cfg) = env::var("GIT_CONFIG") {
            if !env_cfg.is_empty() {
                target = ConfigTarget::File(PathBuf::from(env_cfg));
            }
        }
    }

    Repo::apply_chdirs(opts)?;
    let mut opts_no_chdir = opts.clone();
    opts_no_chdir.chdirs.clear();

    // Resolve implicit default action from positional arg count.
    let is_write_action = match action {
        ConfigAction::Add
        | ConfigAction::ReplaceAll
        | ConfigAction::Unset
        | ConfigAction::UnsetAll
        | ConfigAction::RenameSection
        | ConfigAction::RemoveSection => true,
        ConfigAction::Default => positional.len() >= 2,
        _ => false,
    };

    if default_val.is_some()
        && (is_write_action
            || !matches!(action, ConfigAction::Default | ConfigAction::Get))
    {
        return Err(CliError::usage(
            "error: --default is only applicable to --get",
        ));
    }

    if fixed_value {
        let has_val_pattern = match action {
            ConfigAction::Get | ConfigAction::GetAll | ConfigAction::GetRegexp => {
                positional.len() >= 2
            }
            ConfigAction::Unset | ConfigAction::UnsetAll => positional.len() >= 2,
            ConfigAction::ReplaceAll => positional.len() >= 3,
            ConfigAction::Default => positional.len() >= 3,
            _ => false,
        };
        if !has_val_pattern {
            return Err(CliError::usage(
                "--fixed-value only applies with 'value-pattern'",
            ));
        }
    }

    // Dispatch write actions vs read actions.
    if is_write_action {
        if matches!(target, ConfigTarget::Stdin | ConfigTarget::Blob(_)) {
            return Err(CliError::fatal(
                "writing config is not supported for stdin or blob",
            ));
        }
        let file_path = resolve_write_config_path(&opts_no_chdir, &target)?;
        return run_config_write(action, ctype, fixed_value, &file_path, &positional);
    }

    // Read actions.
    let effective_action = if action == ConfigAction::Default {
        if positional.is_empty() {
            return Err(CliError::usage("usage: git config [<options>]"));
        }
        ConfigAction::Get
    } else {
        action
    };

    let respect_includes = includes.unwrap_or(matches!(
        target,
        ConfigTarget::Default | ConfigTarget::Stdin | ConfigTarget::Blob(_)
    ));
    let allow_missing_file = !matches!(effective_action, ConfigAction::List);
    let entries = load_config_entries(
        &opts_no_chdir,
        &target,
        respect_includes,
        allow_missing_file,
    )?;

    let fmt_opts = ConfigOutputOpts {
        ctype,
        show_origin,
        show_scope,
        name_only,
        nul_term,
    };

    match effective_action {
        ConfigAction::List => {
            if !positional.is_empty() {
                return Err(CliError::usage("wrong number of arguments, should be 0"));
            }
            let mut stdout = io::stdout();
            for entry in &entries {
                print_config_entry(&mut stdout, entry, true, &fmt_opts)?;
            }
            Ok(0)
        }
        ConfigAction::Get => {
            if positional.is_empty() || positional.len() > 2 {
                return Err(CliError::usage(
                    "wrong number of arguments, should be from 1 to 2",
                ));
            }
            let key = &positional[0];
            validate_config_key_read(key)?;
            let norm = normalize_key(key);
            let val_pat = positional.get(1).map(String::as_str);
            if let Some(p) = val_pat {
                validate_value_pattern(p, fixed_value)?;
            }
            let mut matched: Option<&RichConfigEntry> = None;
            for entry in &entries {
                if entry.key == norm && value_matches(entry.value.as_deref(), val_pat, fixed_value)? {
                    matched = Some(entry);
                }
            }
            let mut stdout = io::stdout();
            if let Some(entry) = matched {
                print_config_entry(&mut stdout, entry, false, &fmt_opts)?;
                Ok(0)
            } else if let Some(ref def) = default_val {
                let formatted = format_default_value(&norm, def, ctype)?;
                if nul_term {
                    write!(stdout, "{}\0", formatted)?;
                } else {
                    writeln!(stdout, "{}", formatted)?;
                }
                Ok(0)
            } else {
                Ok(1)
            }
        }
        ConfigAction::GetAll => {
            if positional.is_empty() || positional.len() > 2 {
                return Err(CliError::usage(
                    "wrong number of arguments, should be from 1 to 2",
                ));
            }
            let key = &positional[0];
            validate_config_key_read(key)?;
            let norm = normalize_key(key);
            let val_pat = positional.get(1).map(String::as_str);
            if let Some(p) = val_pat {
                validate_value_pattern(p, fixed_value)?;
            }
            let mut found = false;
            let mut stdout = io::stdout();
            for entry in &entries {
                if entry.key == norm && value_matches(entry.value.as_deref(), val_pat, fixed_value)? {
                    print_config_entry(&mut stdout, entry, false, &fmt_opts)?;
                    found = true;
                }
            }
            if found {
                Ok(0)
            } else if let Some(ref def) = default_val {
                let formatted = format_default_value(&norm, def, ctype)?;
                if nul_term {
                    write!(stdout, "{}\0", formatted)?;
                } else {
                    writeln!(stdout, "{}", formatted)?;
                }
                Ok(0)
            } else {
                Ok(1)
            }
        }
        ConfigAction::GetRegexp => {
            if positional.is_empty() || positional.len() > 2 {
                return Err(CliError::usage(
                    "wrong number of arguments, should be from 1 to 2",
                ));
            }
            let key_pat = &positional[0];
            validate_regex_pattern(key_pat, "invalid key pattern")?;
            let val_pat = positional.get(1).map(String::as_str);
            if let Some(p) = val_pat {
                validate_value_pattern(p, fixed_value)?;
            }
            let mut found = false;
            let mut stdout = io::stdout();
            for entry in &entries {
                if regex_matches_icase(&entry.key, key_pat, true)?
                    && value_matches(entry.value.as_deref(), val_pat, fixed_value)?
                {
                    print_config_entry_regexp(&mut stdout, entry, &fmt_opts)?;
                    found = true;
                }
            }
            Ok(if found { 0 } else { 1 })
        }
        ConfigAction::GetUrlMatch => {
            if positional.len() != 2 {
                return Err(CliError::usage("wrong number of arguments, should be 2"));
            }
            run_get_urlmatch(&entries, &positional[0], &positional[1], &fmt_opts)
        }
        ConfigAction::GetColor => {
            if positional.is_empty() || positional.len() > 2 {
                return Err(CliError::usage(
                    "wrong number of arguments, should be from 1 to 2",
                ));
            }
            let norm = normalize_key(&positional[0]);
            let val = entries
                .iter()
                .rev()
                .find(|e| e.key == norm)
                .and_then(|e| e.value.clone())
                .or_else(|| positional.get(1).cloned());
            if let Some(spec) = val {
                let ansi = parse_git_color(&spec)?;
                print!("{}", ansi);
            }
            Ok(0)
        }
        ConfigAction::GetColorBool => {
            if positional.is_empty() || positional.len() > 2 {
                return Err(CliError::usage(
                    "wrong number of arguments, should be from 1 to 2",
                ));
            }
            let norm = normalize_key(&positional[0]);
            let val = entries
                .iter()
                .rev()
                .find(|e| e.key == norm)
                .and_then(|e| e.value.clone())
                .or_else(|| {
                    entries
                        .iter()
                        .rev()
                        .find(|e| e.key == "color.ui")
                        .and_then(|e| e.value.clone())
                });
            let stdout_is_tty = match positional.get(1).map(String::as_str) {
                Some("true") => Some(true),
                Some("false") => Some(false),
                _ => None,
            };
            let use_color = match val.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
                Some("always") | Some("true") | Some("yes") | Some("on") => true,
                Some("never") | Some("false") | Some("no") | Some("off") => false,
                Some("auto") | None => stdout_is_tty.unwrap_or(false),
                _ => false,
            };
            if stdout_is_tty.is_some() {
                println!("{}", if use_color { "true" } else { "false" });
                Ok(0)
            } else {
                Ok(if use_color { 0 } else { 1 })
            }
        }
        _ => unreachable!(),
    }
}

struct ConfigOutputOpts {
    ctype: ConfigType,
    show_origin: bool,
    show_scope: bool,
    name_only: bool,
    nul_term: bool,
}

fn parse_config_type(val: &str) -> Result<ConfigType, CliError> {
    match val {
        "bool" => Ok(ConfigType::Bool),
        "int" => Ok(ConfigType::Int),
        "bool-or-int" => Ok(ConfigType::BoolOrInt),
        "path" => Ok(ConfigType::Path),
        "expiry-date" => Ok(ConfigType::ExpiryDate),
        "color" => Ok(ConfigType::Color),
        other => Err(CliError::fatal(format!(
            "unrecognized --type argument, {}",
            other
        ))),
    }
}

fn scope_label(scope: ConfigScope) -> &'static str {
    match scope {
        ConfigScope::System => "system",
        ConfigScope::Global => "global",
        ConfigScope::Local => "local",
        ConfigScope::Worktree => "worktree",
        ConfigScope::Command => "command",
    }
}

fn expand_config_path_strict(s: &str) -> Result<String, CliError> {
    if s.is_empty() {
        return Ok(String::new());
    }
    if s == "~" {
        let home = env::var("HOME")
            .ok()
            .filter(|h| !h.is_empty())
            .ok_or_else(|| CliError::fatal(format!("failed to expand user dir in: '{}'", s)))?;
        return Ok(home);
    }
    if let Some(rest) = s.strip_prefix("~/") {
        let home = env::var("HOME")
            .ok()
            .filter(|h| !h.is_empty())
            .ok_or_else(|| CliError::fatal(format!("failed to expand user dir in: '{}'", s)))?;
        let base = home.trim_end_matches('/');
        return Ok(format!("{}/{}", base, rest));
    }
    Ok(s.to_string())
}

fn format_default_value(
    key: &str,
    def: &str,
    ctype: ConfigType,
) -> Result<String, CliError> {
    match ctype {
        ConfigType::ExpiryDate | ConfigType::Color => {
            format_typed_value(key, Some(def), ctype).map_err(|err| {
                let _ = writeln!(io::stderr(), "error: {}", err.message);
                CliError::fatal(format!("failed to format default config value: {}", def))
            })
        }
        _ => format_typed_value(key, Some(def), ctype),
    }
}

fn format_typed_value_for_write(
    key: &str,
    raw: &str,
    ctype: ConfigType,
) -> Result<String, CliError> {
    match ctype {
        ConfigType::Path => Ok(raw.to_string()),
        ConfigType::Color => {
            parse_git_color(raw)?;
            Ok(raw.to_string())
        }
        other => format_typed_value(key, Some(raw), other),
    }
}

fn format_typed_value(
    key: &str,
    raw: Option<&str>,
    ctype: ConfigType,
) -> Result<String, CliError> {
    match ctype {
        ConfigType::None => Ok(raw.unwrap_or("").to_string()),
        ConfigType::Bool => {
            let b = match raw {
                None => true,
                Some(s) => parse_bool_explicit(s).map_err(|_| {
                    CliError::fatal(format!(
                        "bad boolean config value '{}' for '{}'",
                        s, key
                    ))
                })?,
            };
            Ok(if b { "true" } else { "false" }.to_string())
        }
        ConfigType::Int => {
            let s = raw.ok_or_else(|| {
                CliError::fatal(format!("missing value for '{}'", key))
            })?;
            let n = parse_int(s).map_err(|_| {
                CliError::fatal(format!(
                    "bad numeric config value '{}' for '{}'",
                    s, key
                ))
            })?;
            Ok(n.to_string())
        }
        ConfigType::BoolOrInt => match raw {
            None => Ok("true".to_string()),
            Some(s) => {
                let lower = s.trim().to_ascii_lowercase();
                if matches!(lower.as_str(), "true" | "yes" | "on") {
                    Ok("true".to_string())
                } else if matches!(lower.as_str(), "false" | "no" | "off" | "") {
                    Ok("false".to_string())
                } else {
                    let n = parse_int(s).map_err(|_| {
                        CliError::fatal(format!(
                            "bad numeric config value '{}' for '{}'",
                            s, key
                        ))
                    })?;
                    Ok(n.to_string())
                }
            }
        },
        ConfigType::Path => {
            let s = raw.ok_or_else(|| {
                CliError::fatal(format!("missing value for '{}'", key))
            })?;
            expand_config_path_strict(s)
        }
        ConfigType::ExpiryDate => {
            let s = raw.ok_or_else(|| {
                CliError::fatal(format!("missing value for '{}'", key))
            })?;
            let trimmed = s.trim();
            if trimmed.eq_ignore_ascii_case("never") || trimmed.eq_ignore_ascii_case("false") {
                Ok("0".to_string())
            } else if trimmed.eq_ignore_ascii_case("all") || trimmed.eq_ignore_ascii_case("now") {
                Ok(crate::cli_util::current_unix_seconds().to_string())
            } else {
                let ts = parse_git_date_now(trimmed)?;
                Ok(ts.seconds().to_string())
            }
        }
        ConfigType::Color => {
            let s = raw.ok_or_else(|| {
                CliError::fatal(format!("missing value for '{}'", key))
            })?;
            parse_git_color(s)
        }
    }
}

fn write_entry_prefixes(
    out: &mut dyn Write,
    entry: &RichConfigEntry,
    opts: &ConfigOutputOpts,
) -> io::Result<()> {
    let sep = if opts.nul_term { '\0' } else { '\t' };
    if opts.show_scope {
        write!(out, "{}{}", scope_label(entry.scope), sep)?;
    }
    if opts.show_origin {
        write!(out, "{}{}", entry.origin.format(opts.nul_term), sep)?;
    }
    Ok(())
}

fn print_config_entry(
    out: &mut dyn Write,
    entry: &RichConfigEntry,
    show_key: bool,
    opts: &ConfigOutputOpts,
) -> Result<(), CliError> {
    write_entry_prefixes(out, entry, opts)?;
    if opts.name_only {
        if opts.nul_term {
            write!(out, "{}\0", entry.key)?;
        } else {
            writeln!(out, "{}", entry.key)?;
        }
        return Ok(());
    }
    if show_key {
        if entry.value.is_none() && opts.ctype == ConfigType::None {
            if opts.nul_term {
                write!(out, "{}\0", entry.key)?;
            } else {
                writeln!(out, "{}", entry.key)?;
            }
        } else {
            let val = format_typed_value(&entry.key, entry.value.as_deref(), opts.ctype)?;
            if opts.nul_term {
                write!(out, "{}\n{}\0", entry.key, val)?;
            } else {
                writeln!(out, "{}={}", entry.key, val)?;
            }
        }
    } else {
        let val = format_typed_value(&entry.key, entry.value.as_deref(), opts.ctype)?;
        if opts.nul_term {
            write!(out, "{}\0", val)?;
        } else {
            writeln!(out, "{}", val)?;
        }
    }
    Ok(())
}

fn print_config_entry_regexp(
    out: &mut dyn Write,
    entry: &RichConfigEntry,
    opts: &ConfigOutputOpts,
) -> Result<(), CliError> {
    write_entry_prefixes(out, entry, opts)?;
    if opts.name_only {
        if opts.nul_term {
            write!(out, "{}\0", entry.key)?;
        } else {
            writeln!(out, "{}", entry.key)?;
        }
        return Ok(());
    }
    if entry.value.is_none() && opts.ctype == ConfigType::None {
        if opts.nul_term {
            write!(out, "{}\0", entry.key)?;
        } else {
            writeln!(out, "{}", entry.key)?;
        }
    } else {
        let val = format_typed_value(&entry.key, entry.value.as_deref(), opts.ctype)?;
        if opts.nul_term {
            write!(out, "{}\n{}\0", entry.key, val)?;
        } else {
            writeln!(out, "{} {}", entry.key, val)?;
        }
    }
    Ok(())
}

fn validate_config_key_read(key: &str) -> Result<(), CliError> {
    let Some((section, _sub, var)) = split_key(key) else {
        return Err(CliError::new(
            1,
            format!("error: key does not contain a section: {}", key),
        ));
    };
    if !is_valid_config_section(section) || !is_valid_config_var(var) {
        return Err(CliError::new(1, format!("error: invalid key: {}", key)));
    }
    Ok(())
}

fn validate_config_key_write(key: &str) -> Result<(), CliError> {
    let Some((section, _sub, var)) = split_key(key) else {
        return Err(CliError::new(
            2,
            format!("error: key does not contain a section: {}", key),
        ));
    };
    if !is_valid_config_section(section) || !is_valid_config_var(var) {
        return Err(CliError::new(1, format!("error: invalid key: {}", key)));
    }
    Ok(())
}

fn is_valid_config_section(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

fn is_valid_config_var(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b[0].is_ascii_alphabetic()
        && b.iter().all(|c| c.is_ascii_alphanumeric() || *c == b'-')
}

fn validate_regex_pattern(pattern: &str, label: &str) -> Result<(), CliError> {
    let opts = GrepOptions {
        text: true,
        ..GrepOptions::default()
    };
    grep_bytes("", b"\n", pattern, &opts)
        .map(|_| ())
        .map_err(|_| CliError::new(6, format!("error: {}: {}", label, pattern)))
}

fn validate_value_pattern(pattern: &str, fixed_value: bool) -> Result<(), CliError> {
    if fixed_value {
        return Ok(());
    }
    let inner = pattern.strip_prefix('!').unwrap_or(pattern);
    validate_regex_pattern(inner, "invalid pattern")
}

fn regex_matches_icase(text: &str, pattern: &str, ignore_case: bool) -> Result<bool, CliError> {
    let opts = GrepOptions {
        text: true,
        ignore_case,
        ..GrepOptions::default()
    };
    // Handle empty string by testing a single empty line.
    if text.is_empty() {
        let m = grep_bytes("", b"\n", pattern, &opts)
            .map_err(|_| CliError::new(6, format!("error: invalid pattern: {}", pattern)))?;
        return Ok(!m.is_empty());
    }
    // Note: if text contains newlines, test full line-by-line or direct match.
    let m = grep_bytes("", text.as_bytes(), pattern, &opts)
        .map_err(|_| CliError::new(6, format!("error: invalid pattern: {}", pattern)))?;
    Ok(!m.is_empty())
}

fn value_matches(
    val: Option<&str>,
    pattern: Option<&str>,
    fixed_value: bool,
) -> Result<bool, CliError> {
    let Some(pat) = pattern else {
        return Ok(true);
    };
    let text = val.unwrap_or("");
    if fixed_value {
        return Ok(text == pat);
    }
    if let Some(neg) = pat.strip_prefix('!') {
        Ok(!regex_matches_icase(text, neg, false)?)
    } else {
        regex_matches_icase(text, pat, false)
    }
}

fn system_config_path_cli() -> PathBuf {
    if let Ok(p) = env::var("GIT_CONFIG_SYSTEM") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    PathBuf::from("/etc/gitconfig")
}

fn global_config_path_cli() -> Result<PathBuf, CliError> {
    if let Ok(p) = env::var("GIT_CONFIG_GLOBAL") {
        if !p.is_empty() {
            return Ok(PathBuf::from(p));
        }
    }
    let home = env::var("HOME")
        .map_err(|_| CliError::fatal("$HOME not set"))?;
    let home_cfg = PathBuf::from(&home).join(".gitconfig");
    if home_cfg.exists() {
        return Ok(home_cfg);
    }
    let xdg = env::var("XDG_CONFIG_HOME")
        .ok()
        .filter(|v| !v.is_empty())
        .map(|d| PathBuf::from(d).join("git/config"))
        .unwrap_or_else(|| PathBuf::from(&home).join(".config/git/config"));
    if xdg.exists() {
        return Ok(xdg);
    }
    Ok(home_cfg)
}

fn has_linked_worktrees(common_dir: &Path) -> bool {
    let wt_dir = common_dir.join("worktrees");
    let Ok(entries) = fs::read_dir(&wt_dir) else {
        return false;
    };
    for ent in entries.flatten() {
        if ent.path().is_dir() {
            return true;
        }
    }
    false
}

fn resolve_worktree_config_path(paths: &RepoPaths) -> Result<PathBuf, CliError> {
    let local_cfg_path = paths.common_dir().join("config");
    let wt_enabled = Config::from_file(&local_cfg_path)
        .ok()
        .and_then(|c| c.get_bool("extensions.worktreeconfig"))
        .and_then(|r| r.ok())
        .unwrap_or(false);
    if wt_enabled {
        Ok(paths.git_dir().join("config.worktree"))
    } else if paths.git_dir() == paths.common_dir() && !has_linked_worktrees(paths.common_dir()) {
        Ok(local_cfg_path)
    } else {
        Err(CliError::fatal(
            "--worktree cannot be used with multiple working trees unless the config\n\
             extension worktreeConfig is enabled",
        ))
    }
}

fn resolve_write_config_path(
    opts: &GlobalOpts,
    target: &ConfigTarget,
) -> Result<PathBuf, CliError> {
    match target {
        ConfigTarget::File(p) => Ok(p.clone()),
        ConfigTarget::System => Ok(system_config_path_cli()),
        ConfigTarget::Global => global_config_path_cli(),
        ConfigTarget::Local => {
            let repo = Repo::open(opts).map_err(|_| {
                CliError::fatal("--local can only be used inside a git repository")
            })?;
            Ok(repo.paths().common_dir().join("config"))
        }
        ConfigTarget::Default => {
            let repo = Repo::open(opts)
                .map_err(|_| CliError::fatal("not in a git directory"))?;
            Ok(repo.paths().common_dir().join("config"))
        }
        ConfigTarget::Worktree => {
            let repo = Repo::open(opts).map_err(|_| {
                CliError::fatal("--worktree can only be used inside a git repository")
            })?;
            resolve_worktree_config_path(repo.paths())
        }
        ConfigTarget::Stdin | ConfigTarget::Blob(_) => {
            Err(CliError::fatal("cannot write to stdin or blob"))
        }
    }
}

fn repo_display_dirs(opts: &GlobalOpts, repo: &Repo) -> (PathBuf, PathBuf) {
    let explicit_gd = opts
        .git_dir
        .clone()
        .or_else(|| env::var_os("GIT_DIR").filter(|v| !v.is_empty()).map(PathBuf::from));
    let git_dir = repo.paths().git_dir();
    let common_dir = repo.paths().common_dir();
    let display_gd = if let Some(gd) = explicit_gd {
        gd
    } else if let Ok(wt) = repo.work_tree() {
        let wt_dot_git = wt.join(".git");
        let git_dir_canon = fs::canonicalize(git_dir).unwrap_or_else(|_| git_dir.to_path_buf());
        let wt_dot_git_canon = fs::canonicalize(&wt_dot_git).unwrap_or_else(|_| wt_dot_git.clone());
        if git_dir == wt_dot_git || git_dir_canon == wt_dot_git_canon {
            PathBuf::from(".git")
        } else {
            rel_to_cwd_or_abs(git_dir)
        }
    } else {
        let cwd_canon = env::current_dir()
            .ok()
            .and_then(|c| fs::canonicalize(&c).ok());
        let git_dir_canon = fs::canonicalize(git_dir).unwrap_or_else(|_| git_dir.to_path_buf());
        if cwd_canon.as_deref() == Some(git_dir_canon.as_path()) {
            PathBuf::new()
        } else {
            rel_to_cwd_or_abs(git_dir)
        }
    };
    let display_cd = if common_dir == git_dir {
        display_gd.clone()
    } else {
        rel_to_cwd_or_abs(common_dir)
    };
    (display_gd, display_cd)
}

fn rel_to_cwd_or_abs(abs: &Path) -> PathBuf {
    if let Ok(cwd) = env::current_dir() {
        let cwd_canon = fs::canonicalize(&cwd).unwrap_or(cwd);
        if let Ok(rel) = abs.strip_prefix(&cwd_canon) {
            return rel.to_path_buf();
        }
    }
    abs.to_path_buf()
}

fn remap_entry_origin(entry: &mut RichConfigEntry, real_base: &Path, display_base: &Path) {
    if let ConfigOrigin::File(ref p) = entry.origin {
        if let Ok(rel) = p.strip_prefix(real_base) {
            entry.origin = ConfigOrigin::File(display_base.join(rel));
            return;
        }
        let real_canon = fs::canonicalize(real_base).unwrap_or_else(|_| real_base.to_path_buf());
        for anc in p.ancestors() {
            if anc.as_os_str().is_empty() {
                break;
            }
            if let Ok(anc_canon) = fs::canonicalize(anc) {
                if anc_canon == real_canon {
                    if let Ok(rel) = p.strip_prefix(anc) {
                        entry.origin = ConfigOrigin::File(display_base.join(rel));
                        return;
                    }
                }
            }
        }
    }
}

fn load_checked_file_entries(
    p: &Path,
    scope: ConfigScope,
    respect_includes: bool,
    allow_missing_file: bool,
    opts: &GlobalOpts,
    origin_remap: Option<(&Path, &Path)>,
) -> Result<Vec<RichConfigEntry>, CliError> {
    if !p.exists() {
        if allow_missing_file {
            return Ok(Vec::new());
        }
        return Err(CliError::fatal(format!(
            "unable to read config file '{}': No such file or directory",
            p.display()
        )));
    }
    if p.is_dir() {
        return Err(CliError::fatal(format!(
            "unable to read config file '{}': Is a directory",
            p.display()
        )));
    }
    let mut entries = load_single_file_entries(p, scope, respect_includes, opts)?;
    if let Some((real_base, display_base)) = origin_remap {
        for e in &mut entries {
            remap_entry_origin(e, real_base, display_base);
        }
    }
    Ok(entries)
}

fn load_config_entries(
    opts: &GlobalOpts,
    target: &ConfigTarget,
    respect_includes: bool,
    allow_missing_file: bool,
) -> Result<Vec<RichConfigEntry>, CliError> {
    match target {
        ConfigTarget::Default => {
            if respect_includes {
                let repo_opt = Repo::discover_optional(opts).ok().flatten();
                let display_dirs = repo_opt
                    .as_ref()
                    .map(|r| (r.paths().git_dir().to_path_buf(), r.paths().common_dir().to_path_buf(), repo_display_dirs(opts, r)));
                let cfg = Repo::open_with_config_only(opts)?;
                let mut out: Vec<RichConfigEntry> = Vec::new();
                for e in cfg.entries_with_origin() {
                    let is_cmd = e.scope == ConfigScope::Command && e.file.is_none();
                    let key_is_inc = e.key == "include.path";
                    let inc_val = e.value.clone();
                    let mut rich = origin_entry_to_rich(e);
                    if let Some((ref real_gd, ref real_cd, (ref disp_gd, ref disp_cd))) = display_dirs {
                        match rich.scope {
                            ConfigScope::Local => remap_entry_origin(&mut rich, real_cd, disp_cd),
                            ConfigScope::Worktree => remap_entry_origin(&mut rich, real_gd, disp_gd),
                            _ => {}
                        }
                    }
                    out.push(rich);
                    if is_cmd && key_is_inc {
                        if let Some(ref path_str) = inc_val {
                            expand_non_file_include(path_str, opts, &mut out)?;
                        }
                    }
                }
                Ok(out)
            } else {
                load_layered_without_includes(opts)
            }
        }
        ConfigTarget::System => {
            let p = system_config_path_cli();
            load_checked_file_entries(
                &p,
                ConfigScope::System,
                respect_includes,
                allow_missing_file,
                opts,
                None,
            )
        }
        ConfigTarget::Global => {
            let p = global_config_path_cli()?;
            load_checked_file_entries(
                &p,
                ConfigScope::Global,
                respect_includes,
                allow_missing_file,
                opts,
                None,
            )
        }
        ConfigTarget::Local => {
            let repo = Repo::open(opts).map_err(|_| {
                CliError::fatal("--local can only be used inside a git repository")
            })?;
            let (_, disp_cd) = repo_display_dirs(opts, &repo);
            let p = repo.paths().common_dir().join("config");
            load_checked_file_entries(
                &p,
                ConfigScope::Local,
                respect_includes,
                allow_missing_file,
                opts,
                Some((repo.paths().common_dir(), &disp_cd)),
            )
        }
        ConfigTarget::Worktree => {
            let repo = Repo::open(opts).map_err(|_| {
                CliError::fatal("--worktree can only be used inside a git repository")
            })?;
            let (disp_gd, disp_cd) = repo_display_dirs(opts, &repo);
            let p = resolve_worktree_config_path(repo.paths())?;
            let remap = if p.starts_with(repo.paths().git_dir()) {
                (repo.paths().git_dir(), disp_gd.as_path())
            } else {
                (repo.paths().common_dir(), disp_cd.as_path())
            };
            load_checked_file_entries(
                &p,
                ConfigScope::Worktree,
                respect_includes,
                allow_missing_file,
                opts,
                Some(remap),
            )
        }
        ConfigTarget::File(p) => load_checked_file_entries(
            p,
            ConfigScope::Command,
            respect_includes,
            allow_missing_file,
            opts,
            None,
        ),
        ConfigTarget::Stdin => {
            let mut text = String::new();
            io::stdin().read_to_string(&mut text)?;
            let cfg = Config::parse(&text)?;
            let mut out = Vec::new();
            for (_, k, v) in cfg.entries() {
                out.push(RichConfigEntry {
                    scope: ConfigScope::Command,
                    origin: ConfigOrigin::Stdin,
                    key: k.clone(),
                    value: v.clone(),
                });
                if respect_includes && k == "include.path" {
                    if let Some(ref path_str) = v {
                        expand_non_file_include(path_str, opts, &mut out)?;
                    }
                }
            }
            Ok(out)
        }
        ConfigTarget::Blob(spec) => {
            let repo = Repo::open(opts)?;
            let oid = resolve_rev(&repo, spec)?;
            let Some(obj) = repo.odb().read(&oid)? else {
                return Err(CliError::fatal(format!(
                    "unable to read config blob '{}'",
                    spec
                )));
            };
            if obj.kind() != ObjectKind::Blob {
                return Err(CliError::fatal(format!(
                    "reference '{}' is not a blob",
                    spec
                )));
            }
            let cfg = parse_blob_config(spec, obj.data())?;
            let mut out = Vec::new();
            for (_, k, v) in cfg.entries() {
                out.push(RichConfigEntry {
                    scope: ConfigScope::Command,
                    origin: ConfigOrigin::Blob(spec.clone()),
                    key: k.clone(),
                    value: v.clone(),
                });
                if respect_includes && k == "include.path" {
                    if let Some(ref path_str) = v {
                        expand_non_file_include(path_str, opts, &mut out)?;
                    }
                }
            }
            Ok(out)
        }
    }
}

/// Parses config text loaded from a Git blob (`--blob=<spec>`), stripping a trailing CR at EOF
/// and attributing any parse error to `spec`.
fn parse_blob_config(spec: &str, data: &[u8]) -> Result<Config, CliError> {
    let raw = String::from_utf8_lossy(data);
    let normalized = raw.strip_suffix('\r').unwrap_or(&raw);
    Config::parse(normalized).map_err(|err| {
        let msg = err.to_string();
        let clean = msg.strip_prefix("config error: ").unwrap_or(&msg);
        if let Some(rest) = clean.strip_prefix("bad config line ") {
            let line_digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !line_digits.is_empty() {
                return CliError::fatal(format!(
                    "bad config line {} in blob {}",
                    line_digits, spec
                ));
            }
        }
        CliError::fatal(format!("{} in blob {}", clean, spec))
    })
}

fn expand_non_file_include(
    path_str: &str,
    opts: &GlobalOpts,
    out: &mut Vec<RichConfigEntry>,
) -> Result<(), CliError> {
    let expanded = expand_tilde(path_str);
    if !expanded.is_absolute() {
        return Err(CliError::fatal(
            "relative config includes must come from files",
        ));
    }
    if expanded.exists() && !expanded.is_dir() {
        let included = load_single_file_entries(&expanded, ConfigScope::Command, true, opts)?;
        out.extend(included);
    }
    Ok(())
}

fn origin_entry_to_rich(e: ConfigOriginEntry) -> RichConfigEntry {
    let origin = match e.file {
        Some(p) => ConfigOrigin::File(p),
        None => ConfigOrigin::CommandLine,
    };
    RichConfigEntry {
        scope: e.scope,
        origin,
        key: e.key,
        value: e.value,
    }
}

fn load_single_file_entries(
    path: &Path,
    scope: ConfigScope,
    respect_includes: bool,
    opts: &GlobalOpts,
) -> Result<Vec<RichConfigEntry>, CliError> {
    if respect_includes {
        let ctx = match Repo::discover_optional(opts).ok().flatten() {
            Some(repo) => crate::repo::build_include_context(repo.paths().git_dir(), opts),
            None => IncludeContext::default(),
        };
        let cfg = Config::from_file_with_context(path, scope, &ctx)?;
        Ok(cfg
            .entries_with_origin()
            .into_iter()
            .map(origin_entry_to_rich)
            .collect())
    } else {
        let raw = fs::read(path)?;
        let text = String::from_utf8_lossy(&raw);
        let cfg = Config::parse(&text)?;
        let origin = ConfigOrigin::File(path.to_path_buf());
        Ok(cfg
            .entries()
            .iter()
            .map(|(_, k, v)| RichConfigEntry {
                scope,
                origin: origin.clone(),
                key: k.clone(),
                value: v.clone(),
            })
            .collect())
    }
}

fn load_layered_without_includes(opts: &GlobalOpts) -> Result<Vec<RichConfigEntry>, CliError> {
    let mut out = Vec::new();
    let no_sys = env::var("GIT_CONFIG_NOSYSTEM")
        .ok()
        .and_then(|v| rgit_refs_config::config::parse_bool(&v).ok())
        .unwrap_or(false);
    if !no_sys {
        let sys = system_config_path_cli();
        if sys.is_file() {
            out.extend(load_single_file_entries(
                &sys,
                ConfigScope::System,
                false,
                opts,
            )?);
        }
    }
    if let Ok(gp) = env::var("GIT_CONFIG_GLOBAL") {
        if !gp.is_empty() {
            let p = PathBuf::from(gp);
            if p.is_file() {
                out.extend(load_single_file_entries(
                    &p,
                    ConfigScope::Global,
                    false,
                    opts,
                )?);
            }
        }
    } else if let Ok(home) = env::var("HOME") {
        let xdg = env::var("XDG_CONFIG_HOME")
            .ok()
            .filter(|v| !v.is_empty())
            .map(|d| PathBuf::from(d).join("git/config"))
            .unwrap_or_else(|| PathBuf::from(&home).join(".config/git/config"));
        if xdg.is_file() {
            out.extend(load_single_file_entries(
                &xdg,
                ConfigScope::Global,
                false,
                opts,
            )?);
        }
        let home_cfg = PathBuf::from(&home).join(".gitconfig");
        if home_cfg.is_file() {
            out.extend(load_single_file_entries(
                &home_cfg,
                ConfigScope::Global,
                false,
                opts,
            )?);
        }
    }
    if let Ok(Some(repo)) = Repo::discover_optional(opts) {
        let (disp_gd, disp_cd) = repo_display_dirs(opts, &repo);
        let local = repo.paths().common_dir().join("config");
        if local.is_file() {
            let mut local_entries =
                load_single_file_entries(&local, ConfigScope::Local, false, opts)?;
            for e in &mut local_entries {
                remap_entry_origin(e, repo.paths().common_dir(), &disp_cd);
            }
            out.extend(local_entries);
        }
        let wt_cfg = repo.paths().git_dir().join("config.worktree");
        let wt_enabled = out
            .iter()
            .rev()
            .find(|e| e.key == "extensions.worktreeconfig")
            .and_then(|e| e.value.as_deref())
            .and_then(|v| parse_bool_explicit(v).ok())
            .unwrap_or(false);
        if wt_enabled && wt_cfg.is_file() {
            let mut wt_entries =
                load_single_file_entries(&wt_cfg, ConfigScope::Worktree, false, opts)?;
            for e in &mut wt_entries {
                remap_entry_origin(e, repo.paths().git_dir(), &disp_gd);
            }
            out.extend(wt_entries);
        }
    }
    // Command-line `-c` overrides.
    for (k, v) in &opts.config_overrides {
        out.push(RichConfigEntry {
            scope: ConfigScope::Command,
            origin: ConfigOrigin::CommandLine,
            key: normalize_key(k),
            value: v.clone(),
        });
    }
    Ok(out)
}

fn validate_section_name(name: &str) -> Result<(), CliError> {
    let sec = match name.split_once('.') {
        Some((s, _sub)) => s,
        None => name,
    };
    if !is_valid_config_section(sec) {
        return Err(CliError::fatal(format!("invalid section name: {}", name)));
    }
    Ok(())
}

fn run_config_write(
    action: ConfigAction,
    ctype: ConfigType,
    fixed_value: bool,
    file_path: &Path,
    positional: &[String],
) -> Result<i32, CliError> {
    if let Some(parent) = file_path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent)?;
        }
    }
    match action {
        ConfigAction::Add => {
            if positional.len() != 2 {
                return Err(CliError::usage("wrong number of arguments, should be 2"));
            }
            validate_config_key_write(&positional[0])?;
            let val = format_typed_value_for_write(&positional[0], &positional[1], ctype)?;
            if !try_fast_config_set(file_path, &positional[0], &val, false, true)? {
                Config::add_in_file(file_path, &positional[0], &val)
                    .map_err(map_config_write_err)?;
            }
            Ok(0)
        }
        ConfigAction::Default => {
            if positional.len() < 2 || positional.len() > 3 {
                return Err(CliError::usage(
                    "wrong number of arguments, should be from 2 to 3",
                ));
            }
            validate_config_key_write(&positional[0])?;
            let val = format_typed_value_for_write(&positional[0], &positional[1], ctype)?;
            if let Some(pat) = positional.get(2) {
                validate_value_pattern(pat, fixed_value)?;
                edit_file_with_value_pattern(
                    file_path,
                    &positional[0],
                    Some(&val),
                    pat,
                    fixed_value,
                    false,
                )?;
            } else if !try_fast_config_set(file_path, &positional[0], &val, false, false)? {
                Config::set_in_file(file_path, &positional[0], &val, false)
                    .map_err(map_config_write_err)?;
            }
            Ok(0)
        }
        ConfigAction::ReplaceAll => {
            if positional.len() < 2 || positional.len() > 3 {
                return Err(CliError::usage(
                    "wrong number of arguments, should be from 2 to 3",
                ));
            }
            validate_config_key_write(&positional[0])?;
            let val = format_typed_value_for_write(&positional[0], &positional[1], ctype)?;
            if let Some(pat) = positional.get(2) {
                validate_value_pattern(pat, fixed_value)?;
                edit_file_with_value_pattern(
                    file_path,
                    &positional[0],
                    Some(&val),
                    pat,
                    fixed_value,
                    true,
                )?;
            } else if !try_fast_config_set(file_path, &positional[0], &val, true, false)? {
                Config::set_in_file(file_path, &positional[0], &val, true)
                    .map_err(map_config_write_err)?;
            }
            Ok(0)
        }
        ConfigAction::Unset => {
            if positional.is_empty() || positional.len() > 2 {
                return Err(CliError::usage(
                    "wrong number of arguments, should be from 1 to 2",
                ));
            }
            validate_config_key_write(&positional[0])?;
            let removed = if let Some(pat) = positional.get(1) {
                validate_value_pattern(pat, fixed_value)?;
                edit_file_with_value_pattern(
                    file_path,
                    &positional[0],
                    None,
                    pat,
                    fixed_value,
                    false,
                )?
            } else {
                match try_fast_config_unset(file_path, &positional[0], false)? {
                    Some(n) => n,
                    None => Config::unset_in_file(file_path, &positional[0], false)
                        .map_err(map_config_write_err)?,
                }
            };
            if removed > 0 {
                let _ = prune_empty_uncommented_section_after_unset(file_path, &positional[0]);
            }
            Ok(if removed > 0 { 0 } else { 5 })
        }
        ConfigAction::UnsetAll => {
            if positional.is_empty() || positional.len() > 2 {
                return Err(CliError::usage(
                    "wrong number of arguments, should be from 1 to 2",
                ));
            }
            validate_config_key_write(&positional[0])?;
            let removed = if let Some(pat) = positional.get(1) {
                validate_value_pattern(pat, fixed_value)?;
                edit_file_with_value_pattern(
                    file_path,
                    &positional[0],
                    None,
                    pat,
                    fixed_value,
                    true,
                )?
            } else {
                match try_fast_config_unset(file_path, &positional[0], true)? {
                    Some(n) => n,
                    None => Config::unset_in_file(file_path, &positional[0], true)
                        .map_err(map_config_write_err)?,
                }
            };
            if removed > 0 {
                let _ = prune_empty_uncommented_section_after_unset(file_path, &positional[0]);
            }
            Ok(if removed > 0 { 0 } else { 5 })
        }
        ConfigAction::RenameSection => {
            if positional.len() != 2 {
                return Err(CliError::usage("wrong number of arguments, should be 2"));
            }
            validate_section_name(&positional[1])?;
            let ok = Config::rename_section_in_file(file_path, &positional[0], &positional[1])
                .map_err(map_config_write_err)?;
            if !ok {
                return Err(CliError::fatal(format!(
                    "no such section: {}",
                    positional[0]
                )));
            }
            Ok(0)
        }
        ConfigAction::RemoveSection => {
            if positional.len() != 1 {
                return Err(CliError::usage("wrong number of arguments, should be 1"));
            }
            let ok = Config::remove_section_in_file(file_path, &positional[0])
                .map_err(map_config_write_err)?;
            if !ok {
                return Err(CliError::fatal(format!(
                    "no such section: {}",
                    positional[0]
                )));
            }
            Ok(0)
        }
        _ => unreachable!(),
    }
}

fn map_config_write_err(err: rgit_refs_config::Error) -> CliError {
    let msg = err.to_string();
    if msg.contains("multiple values") {
        CliError::new(
            5,
            format!("error: cannot overwrite multiple values with a single value ({})", msg),
        )
    } else if msg.contains("does not contain a section") {
        CliError::new(2, format!("error: {}", msg))
    } else {
        CliError::fatal(msg)
    }
}

/// Value-pattern aware edit (replace or unset) on a gitconfig file, preserving formatting.
fn edit_file_with_value_pattern(
    path: &Path,
    key: &str,
    new_val: Option<&str>,
    val_pattern: &str,
    fixed_value: bool,
    allow_multiple: bool,
) -> Result<usize, CliError> {
    let existing = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(CliError::from(e)),
    };
    let norm_target = normalize_key(key);
    let (_, _, var_name) = split_key(key).ok_or_else(|| {
        CliError::new(2, format!("error: key does not contain a section: {}", key))
    })?;

    let lines: Vec<&str> = existing.split_inclusive('\n').collect();
    let mut cur_section: Option<(String, Option<String>)> = None;
    let mut matched_indices: Vec<usize> = Vec::new();

    for (idx, raw_line) in lines.iter().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }
        if trimmed.starts_with('[') {
            if let Some(sec) = parse_section_header_simple(trimmed) {
                cur_section = Some(sec);
            }
            continue;
        }
        let Some((ref sec, ref sub)) = cur_section else {
            continue;
        };
        if let Some((k_part, v_part)) = parse_key_val_line(trimmed) {
            let full_key = match sub {
                Some(s) => format!("{}.{}.{}", sec, s, k_part.to_ascii_lowercase()),
                None => format!("{}.{}", sec, k_part.to_ascii_lowercase()),
            };
            if full_key == norm_target
                && value_matches(v_part.as_deref(), Some(val_pattern), fixed_value)?
            {
                matched_indices.push(idx);
            }
        }
    }

    if matched_indices.len() > 1 && !allow_multiple {
        return Err(CliError::new(
            5,
            format!("error: {} has multiple values matching pattern", key),
        ));
    }

    if matched_indices.is_empty() {
        if let Some(val) = new_val {
            // Append new value when pattern didn't match any existing line.
            add_config_in_file_fast(path, key, val)?;
            return Ok(1);
        }
        return Ok(0);
    }

    let matched_set: BTreeSet<usize> = matched_indices.iter().copied().collect();
    let mut out = String::with_capacity(existing.len() + 64);
    let mut wrote_replacement = false;
    for (idx, line) in lines.iter().enumerate() {
        if matched_set.contains(&idx) {
            if let Some(val) = new_val {
                if !wrote_replacement {
                    out.push('\t');
                    out.push_str(var_name);
                    out.push_str(" = ");
                    out.push_str(&escape_config_val(val));
                    out.push('\n');
                    wrote_replacement = true;
                }
            }
        } else {
            out.push_str(line);
        }
    }

    write_file_atomic_locked(path, out.as_bytes())?;
    Ok(matched_indices.len())
}

/// Atomically writes `bytes` to `path` via `<path>.lock` (`O_CREAT | O_EXCL`) + `rename`,
/// matching Git 2.39.5's `commit_lock_file` without forcing a global APFS `F_FULLFSYNC`.
pub(crate) fn write_file_atomic_locked(path: &Path, bytes: &[u8]) -> Result<(), CliError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut lock_os = path.as_os_str().to_os_string();
    lock_os.push(".lock");
    let lock_path = PathBuf::from(lock_os);
    let mut file = match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&lock_path)
    {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            return Err(CliError::fatal(format!(
                "unable to lock '{}': File exists",
                lock_path.display()
            )));
        }
        Err(e) => return Err(CliError::from(e)),
    };
    if let Err(e) = file.write_all(bytes).and_then(|()| file.flush()) {
        drop(file);
        let _ = fs::remove_file(&lock_path);
        return Err(CliError::from(e));
    }
    drop(file);
    if let Err(e) = fs::rename(&lock_path, path) {
        let _ = fs::remove_file(&lock_path);
        return Err(CliError::from(e));
    }
    Ok(())
}

pub(crate) fn set_config_in_file_fast(
    path: &Path,
    key: &str,
    value: &str,
    replace_all: bool,
) -> Result<(), CliError> {
    if !try_fast_config_set(path, key, value, replace_all, false)? {
        Config::set_in_file(path, key, value, replace_all).map_err(map_config_write_err)?;
    }
    Ok(())
}

pub(crate) fn add_config_in_file_fast(
    path: &Path,
    key: &str,
    value: &str,
) -> Result<(), CliError> {
    if !try_fast_config_set(path, key, value, false, true)? {
        Config::add_in_file(path, key, value).map_err(map_config_write_err)?;
    }
    Ok(())
}

pub(crate) fn unset_config_in_file_fast(
    path: &Path,
    key: &str,
    unset_all: bool,
) -> Result<usize, CliError> {
    match try_fast_config_unset(path, key, unset_all)? {
        Some(n) => Ok(n),
        None => Config::unset_in_file(path, key, unset_all).map_err(map_config_write_err),
    }
}

struct SimpleConfigSection {
    section: String,
    subsection: Option<String>,
    section_end: usize,
}

struct SimpleConfigEntry {
    line_start: usize,
    line_end: usize,
    indent: String,
    norm_key: String,
}

/// Scans standard single-line INI config files without multiline continuations, inline
/// post-header keys, or quoted line-spanning values. Returns `None` to fall back to the
/// full `rgit-refs-config` parser for any unusual syntax.
fn scan_simple_config(existing: &str) -> Option<(Vec<SimpleConfigSection>, Vec<SimpleConfigEntry>)> {
    if existing.starts_with('\u{feff}') || existing.contains('\r') {
        return None;
    }
    let mut sections: Vec<SimpleConfigSection> = Vec::new();
    let mut entries: Vec<SimpleConfigEntry> = Vec::new();
    let mut offset = 0usize;

    for raw_line in existing.split_inclusive('\n') {
        let line_start = offset;
        let line_end = offset + raw_line.len();
        offset = line_end;

        let line = raw_line.strip_suffix('\n').unwrap_or(raw_line);
        if line.ends_with('\\') {
            return None;
        }
        let trimmed_start = line.trim_start_matches([' ', '\t']);
        let indent_len = line.len() - trimmed_start.len();
        if trimmed_start.is_empty()
            || trimmed_start.starts_with('#')
            || trimmed_start.starts_with(';')
        {
            continue;
        }

        if let Some(rest) = trimmed_start.strip_prefix('[') {
            let close = rest.find(']')?;
            let after = rest[close + 1..].trim_start_matches([' ', '\t']);
            if !after.is_empty() && !after.starts_with('#') && !after.starts_with(';') {
                // Inline key after `]`: fall back to full parser.
                return None;
            }
            let inner = rest[..close].trim();
            let (sec, sub) = if let Some(q) = inner.find('"') {
                let sec_part = inner[..q].trim();
                if sec_part.is_empty()
                    || !sec_part
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.')
                {
                    return None;
                }
                let after_q = &inner[q + 1..];
                if after_q.contains('\\') || !after_q.ends_with('"') {
                    return None;
                }
                let sub_body = &after_q[..after_q.len() - 1];
                if sub_body.contains('"') {
                    return None;
                }
                (sec_part.to_ascii_lowercase(), Some(sub_body.to_string()))
            } else if inner.contains('.') {
                let (sec_part, sub_part) = inner.split_once('.')?;
                if sec_part.is_empty()
                    || !sec_part
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-')
                {
                    return None;
                }
                (sec_part.to_ascii_lowercase(), Some(sub_part.to_string()))
            } else {
                if inner.is_empty()
                    || !inner
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.')
                {
                    return None;
                }
                (inner.to_ascii_lowercase(), None)
            };
            if let Some(prev) = sections.last_mut() {
                prev.section_end = line_start;
            }
            sections.push(SimpleConfigSection {
                section: sec,
                subsection: sub,
                section_end: existing.len(),
            });
            continue;
        }

        // Key-value or bare-key line: bail to full parser on any quote or backslash.
        if trimmed_start.contains('"') || trimmed_start.contains('\\') {
            return None;
        }
        let cur_sec = sections.last()?;
        let var_raw = match trimmed_start.find('=') {
            Some(eq) => trimmed_start[..eq].trim_end_matches([' ', '\t']),
            None => {
                let no_comment = trimmed_start
                    .split(['#', ';'])
                    .next()
                    .unwrap_or(trimmed_start);
                no_comment.trim_end_matches([' ', '\t'])
            }
        };
        let vb = var_raw.as_bytes();
        if vb.is_empty()
            || !vb[0].is_ascii_alphabetic()
            || !vb.iter().all(|b| b.is_ascii_alphanumeric() || *b == b'-')
        {
            return None;
        }
        let var_lower = var_raw.to_ascii_lowercase();
        let norm_key = match &cur_sec.subsection {
            Some(sub) => format!("{}.{}.{}", cur_sec.section, sub, var_lower),
            None => format!("{}.{}", cur_sec.section, var_lower),
        };
        entries.push(SimpleConfigEntry {
            line_start,
            line_end,
            indent: line[..indent_len].to_string(),
            norm_key,
        });
    }

    if let Some(last) = sections.last_mut() {
        last.section_end = existing.len();
    }
    Some((sections, entries))
}

fn format_config_value_fast(value: &str) -> String {
    let needs_quotes = value.starts_with(' ')
        || value.starts_with('\t')
        || value.ends_with(' ')
        || value.ends_with('\t')
        || value.contains('#')
        || value.contains(';');
    let mut out = String::with_capacity(value.len() + 2);
    if needs_quotes {
        out.push('"');
    }
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            other => out.push(other),
        }
    }
    if needs_quotes {
        out.push('"');
    }
    out
}

fn format_section_header_fast(section: &str, subsection: Option<&str>) -> String {
    match subsection {
        None => format!("[{}]", section),
        Some(sub) => {
            let mut esc = String::with_capacity(sub.len());
            for ch in sub.chars() {
                match ch {
                    '\\' => esc.push_str("\\\\"),
                    '"' => esc.push_str("\\\""),
                    other => esc.push(other),
                }
            }
            format!("[{} \"{}\"]", section, esc)
        }
    }
}

fn try_fast_config_set(
    path: &Path,
    key: &str,
    value: &str,
    replace_all: bool,
    always_add: bool,
) -> Result<bool, CliError> {
    let Some((sec_raw, sub_raw, var_raw)) = split_key(key) else {
        return Ok(false);
    };
    let existing = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(CliError::from(e)),
    };
    let Some((sections, entries)) = scan_simple_config(&existing) else {
        return Ok(false);
    };

    let sec_lower = sec_raw.to_ascii_lowercase();
    let norm = normalize_key(key);
    let formatted_val = format_config_value_fast(value);
    let matching: Vec<&SimpleConfigEntry> = entries.iter().filter(|e| e.norm_key == norm).collect();

    let updated = if !always_add && !matching.is_empty() {
        if matching.len() > 1 && !replace_all {
            return Err(CliError::new(
                5,
                format!(
                    "error: cannot overwrite multiple values with a single value (config error: cannot overwrite multiple values with a single value for {})",
                    key
                ),
            ));
        }
        let mut out = String::with_capacity(existing.len() + value.len() + 32);
        let mut cursor = 0usize;
        for (idx, m) in matching.iter().enumerate() {
            out.push_str(&existing[cursor..m.line_start]);
            if idx + 1 == matching.len() {
                let indent = if m.indent.is_empty() {
                    "\t"
                } else {
                    m.indent.as_str()
                };
                out.push_str(indent);
                out.push_str(var_raw);
                out.push_str(" = ");
                out.push_str(&formatted_val);
                out.push('\n');
            }
            cursor = m.line_end;
        }
        out.push_str(&existing[cursor..]);
        out
    } else {
        let target_sec = sections
            .iter()
            .rev()
            .find(|s| s.section == sec_lower && s.subsection.as_deref() == sub_raw);
        let new_line = format!("\t{} = {}\n", var_raw, formatted_val);
        if let Some(sec) = target_sec {
            let insert_at = sec.section_end;
            let mut out = String::with_capacity(existing.len() + new_line.len() + 2);
            out.push_str(&existing[..insert_at]);
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&new_line);
            out.push_str(&existing[insert_at..]);
            out
        } else {
            let mut out = String::with_capacity(existing.len() + key.len() + value.len() + 16);
            out.push_str(&existing);
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&format_section_header_fast(sec_raw, sub_raw));
            out.push('\n');
            out.push_str(&new_line);
            out
        }
    };

    write_file_atomic_locked(path, updated.as_bytes())?;
    Ok(true)
}

fn try_fast_config_unset(
    path: &Path,
    key: &str,
    unset_all: bool,
) -> Result<Option<usize>, CliError> {
    if split_key(key).is_none() {
        return Ok(None);
    }
    let existing = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Some(0)),
        Err(e) => return Err(CliError::from(e)),
    };
    let Some((_sections, entries)) = scan_simple_config(&existing) else {
        return Ok(None);
    };
    let norm = normalize_key(key);
    let matching: Vec<&SimpleConfigEntry> = entries.iter().filter(|e| e.norm_key == norm).collect();
    if matching.is_empty() {
        return Ok(Some(0));
    }
    if matching.len() > 1 && !unset_all {
        return Err(CliError::new(
            5,
            format!(
                "error: cannot overwrite multiple values with a single value (config error: {} has multiple values)",
                key
            ),
        ));
    }
    let mut out = String::with_capacity(existing.len());
    let mut cursor = 0usize;
    for m in &matching {
        out.push_str(&existing[cursor..m.line_start]);
        cursor = m.line_end;
    }
    out.push_str(&existing[cursor..]);
    write_file_atomic_locked(path, out.as_bytes())?;
    Ok(Some(matching.len()))
}

/// Removes now-empty uncommented section header(s) matching `key`'s section after
/// `git config --unset` / `--unset-all`, matching upstream Git's section hygiene so
/// subsequently re-adding the section appends at the end of the file (`t5512.25`).
fn prune_empty_uncommented_section_after_unset(path: &Path, key: &str) -> Result<(), CliError> {
    let Some((sec_raw, sub_raw, _)) = split_key(key) else {
        return Ok(());
    };
    let sec_lower = sec_raw.to_ascii_lowercase();
    let existing = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(_) => return Ok(()),
    };

    // Walk lines collecting section spans `(header_start, header_end, body_end, matches, uncommented_and_empty)`.
    let lines: Vec<(usize, usize, &str)> = {
        let mut v = Vec::new();
        let mut off = 0usize;
        for raw in existing.split_inclusive('\n') {
            v.push((off, off + raw.len(), raw));
            off += raw.len();
        }
        v
    };

    let mut remove_ranges: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        let (h_start, h_end, raw) = lines[i];
        let trimmed = raw.trim_end_matches(['\r', '\n']).trim_start_matches([' ', '\t']);
        if trimmed.starts_with('[') {
            if let Some(close) = trimmed.rfind(']') {
                let trailing = trimmed[close + 1..].trim();
                let header_has_comment_or_inline = !trailing.is_empty();
                let parsed = parse_section_header_simple(&trimmed[..=close]);
                let mut j = i + 1;
                let mut body_has_content = false;
                while j < lines.len() {
                    let next_trimmed = lines[j]
                        .2
                        .trim_end_matches(['\r', '\n'])
                        .trim_start_matches([' ', '\t']);
                    if next_trimmed.starts_with('[') {
                        break;
                    }
                    if !next_trimmed.is_empty() {
                        body_has_content = true;
                    }
                    j += 1;
                }
                if !header_has_comment_or_inline && !body_has_content {
                    if let Some((sec, sub)) = parsed {
                        if sec == sec_lower && sub.as_deref() == sub_raw {
                            let span_end = if j > i + 1 { lines[j - 1].1 } else { h_end };
                            remove_ranges.push((h_start, span_end));
                        }
                    }
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }

    if remove_ranges.is_empty() {
        return Ok(());
    }

    let mut out = String::with_capacity(existing.len());
    let mut cursor = 0usize;
    for (s, e) in remove_ranges {
        out.push_str(&existing[cursor..s]);
        cursor = e;
    }
    out.push_str(&existing[cursor..]);
    write_file_atomic_locked(path, out.as_bytes())?;
    Ok(())
}

fn parse_section_header_simple(line: &str) -> Option<(String, Option<String>)> {
    let rest = line.strip_prefix('[')?;
    let end = rest.rfind(']')?;
    let inner = rest[..end].trim();
    if let Some(q) = inner.find('"') {
        let sec = inner[..q].trim().to_ascii_lowercase();
        let after = &inner[q + 1..];
        let mut sub = String::new();
        let mut chars = after.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                if let Some(esc) = chars.next() {
                    sub.push(esc);
                }
            } else if c == '"' {
                break;
            } else {
                sub.push(c);
            }
        }
        Some((sec, Some(sub)))
    } else if let Some((sec, sub)) = inner.split_once('.') {
        Some((sec.to_ascii_lowercase(), Some(sub.to_string())))
    } else {
        Some((inner.to_ascii_lowercase(), None))
    }
}

fn parse_key_val_line(trimmed: &str) -> Option<(String, Option<String>)> {
    let mut eq_idx = None;
    for (i, b) in trimmed.bytes().enumerate() {
        if b == b'=' {
            eq_idx = Some(i);
            break;
        }
        if b == b'#' || b == b';' {
            break;
        }
    }
    match eq_idx {
        Some(pos) => {
            let k = trimmed[..pos].trim().to_string();
            let raw_v = trimmed[pos + 1..].trim();
            let v = unquote_config_value(raw_v);
            Some((k, Some(v)))
        }
        None => {
            let k = trimmed
                .split(['#', ';'])
                .next()
                .unwrap_or("")
                .trim()
                .to_string();
            if k.is_empty() {
                None
            } else {
                Some((k, None))
            }
        }
    }
}

fn unquote_config_value(raw: &str) -> String {
    let mut out = String::new();
    let mut in_quotes = false;
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            in_quotes = !in_quotes;
            continue;
        }
        if !in_quotes && (c == '#' || c == ';') {
            break;
        }
        if c == '\\' {
            if let Some(next) = chars.next() {
                match next {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'b' => out.push('\x08'),
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    other => out.push(other),
                }
            }
            continue;
        }
        out.push(c);
    }
    if !raw.starts_with('"') {
        out.trim_end().to_string()
    } else {
        out
    }
}

fn escape_config_val(val: &str) -> String {
    let needs_quote = val.starts_with(' ')
        || val.ends_with(' ')
        || val.starts_with('\t')
        || val.ends_with('\t')
        || val.contains('#')
        || val.contains(';')
        || val.contains('"')
        || val.contains('\\')
        || val.contains('\n')
        || val.contains('\t');
    if !needs_quote {
        return val.to_string();
    }
    let mut out = String::with_capacity(val.len() + 4);
    out.push('"');
    for ch in val.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

// ----------------------------------------------------------------------------
// `--get-urlmatch`
// ----------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct ParsedUrl {
    scheme: String,
    user: Option<String>,
    host: String,
    port: Option<String>,
    path: String,
}

fn parse_url_for_match(raw: &str) -> Option<ParsedUrl> {
    let (scheme, rest) = raw.split_once("://")?;
    let scheme = scheme.to_ascii_lowercase();
    let (authority, path_raw) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let (user_part, host_port) = match authority.rsplit_once('@') {
        Some((u, hp)) => (Some(u.split(':').next().unwrap_or(u).to_string()), hp),
        None => (None, authority),
    };
    let (host, port) = if host_port.starts_with('[') {
        if let Some(end) = host_port.find(']') {
            let h = host_port[..=end].to_ascii_lowercase();
            let p = host_port[end + 1..]
                .strip_prefix(':')
                .map(str::to_string);
            (h, p)
        } else {
            (host_port.to_ascii_lowercase(), None)
        }
    } else if let Some((h, p)) = host_port.rsplit_once(':') {
        (h.to_ascii_lowercase(), Some(p.to_string()))
    } else {
        (host_port.to_ascii_lowercase(), None)
    };
    let default_port = match scheme.as_str() {
        "http" => Some("80"),
        "https" => Some("443"),
        "ssh" => Some("22"),
        "git" => Some("9418"),
        _ => None,
    };
    let norm_port = match port {
        Some(ref p) if Some(p.as_str()) == default_port => None,
        other => other,
    };
    let path = if path_raw.is_empty() {
        "/".to_string()
    } else {
        path_raw.to_string()
    };
    Some(ParsedUrl {
        scheme,
        user: user_part,
        host,
        port: norm_port,
        path,
    })
}

/// Matches a URL host pattern supporting single-label `*` wildcards (e.g. `*.example.com`,
/// `*.example.*`). Each `*` matches exactly one non-empty DNS label (never across `.`).
fn host_matches_pattern(pat_host: &str, tgt_host: &str) -> bool {
    if pat_host == tgt_host {
        return true;
    }
    let pat_labels: Vec<&str> = pat_host.split('.').collect();
    let tgt_labels: Vec<&str> = tgt_host.split('.').collect();
    if pat_labels.len() != tgt_labels.len() {
        return false;
    }
    pat_labels
        .iter()
        .zip(tgt_labels.iter())
        .all(|(&pl, &tl)| pl == tl || (pl == "*" && !tl.is_empty()))
}

/// Returns `(host_len, path_len, user_matched)` score if `prefix_url` matches `target`.
fn url_match_score(prefix_url: &str, target: &ParsedUrl) -> Option<(usize, usize, bool)> {
    let pat = parse_url_for_match(prefix_url)?;
    if pat.scheme != target.scheme {
        return None;
    }
    if pat.port != target.port {
        return None;
    }
    let user_matched = match (&pat.user, &target.user) {
        (Some(pu), Some(tu)) => {
            if pu != tu {
                return None;
            }
            true
        }
        (Some(_), None) => return None,
        (None, _) => false,
    };

    if !host_matches_pattern(&pat.host, &target.host) {
        return None;
    }
    let host_len = pat.host.len();

    // Path prefix matching on segment boundaries.
    let pat_path = pat.path.trim_end_matches('/');
    let tgt_path = target.path.trim_end_matches('/');
    let path_len = if pat_path.is_empty() {
        0
    } else if tgt_path == pat_path {
        pat_path.len()
    } else if let Some(rem) = tgt_path.strip_prefix(pat_path) {
        if rem.starts_with('/') {
            pat_path.len()
        } else {
            return None;
        }
    } else {
        return None;
    };

    Some((host_len, path_len, user_matched))
}

fn run_get_urlmatch(
    entries: &[RichConfigEntry],
    name: &str,
    url: &str,
    fmt_opts: &ConfigOutputOpts,
) -> Result<i32, CliError> {
    let target = parse_url_for_match(url)
        .ok_or_else(|| CliError::fatal(format!("invalid URL '{}'", url)))?;

    let (section, wanted_var) = match name.split_once('.') {
        Some((s, v)) => (s.to_ascii_lowercase(), Some(v.to_ascii_lowercase())),
        None => (name.to_ascii_lowercase(), None),
    };

    // Track best match per variable name: (is_url_specific, host_len, path_len, user_matched, entry_idx)
    type Score = (bool, usize, usize, bool, usize);
    let mut best: BTreeMap<String, (Score, &RichConfigEntry)> = BTreeMap::new();

    for (idx, entry) in entries.iter().enumerate() {
        let Some((sec, sub, var)) = split_key(&entry.key) else {
            continue;
        };
        if sec != section {
            continue;
        }
        if let Some(ref wv) = wanted_var {
            if var != wv {
                continue;
            }
        }
        let score: Option<Score> = match sub {
            None => Some((false, 0, 0, false, idx)),
            Some(url_sub) => url_match_score(url_sub, &target)
                .map(|(hl, pl, um)| (true, hl, pl, um, idx)),
        };
        if let Some(sc) = score {
            let replace = match best.get(var) {
                None => true,
                Some((prev, _)) => sc >= *prev,
            };
            if replace {
                best.insert(var.to_string(), (sc, entry));
            }
        }
    }

    if best.is_empty() {
        return Ok(1);
    }

    let mut stdout = io::stdout();
    if let Some(ref wv) = wanted_var {
        let (_, entry) = best[wv];
        print_config_entry(&mut stdout, entry, false, fmt_opts)?;
    } else {
        for (var, (_, entry)) in &best {
            let synthetic = RichConfigEntry {
                scope: entry.scope,
                origin: entry.origin.clone(),
                key: format!("{}.{}", section, var),
                value: entry.value.clone(),
            };
            print_config_entry_regexp(&mut stdout, &synthetic, fmt_opts)?;
        }
    }
    Ok(0)
}

// ----------------------------------------------------------------------------
// Git ANSI color parser (`--type=color` / `--get-color`)
// ----------------------------------------------------------------------------

fn parse_git_color(spec: &str) -> Result<String, CliError> {
    let mut codes: Vec<String> = Vec::new();
    let mut fg_set = false;
    let mut bg_set = false;

    for raw_tok in spec.split_whitespace() {
        let tok = raw_tok.to_ascii_lowercase();
        match tok.as_str() {
            "reset" => {
                codes.push("0".to_string());
                continue;
            }
            "normal" => {
                if !fg_set {
                    fg_set = true;
                } else if !bg_set {
                    bg_set = true;
                }
                continue;
            }
            "bold" => {
                codes.push("1".to_string());
                continue;
            }
            "dim" => {
                codes.push("2".to_string());
                continue;
            }
            "italic" => {
                codes.push("3".to_string());
                continue;
            }
            "ul" => {
                codes.push("4".to_string());
                continue;
            }
            "blink" => {
                codes.push("5".to_string());
                continue;
            }
            "reverse" => {
                codes.push("7".to_string());
                continue;
            }
            "strike" => {
                codes.push("9".to_string());
                continue;
            }
            "nobold" | "no-bold" => {
                codes.push("22".to_string());
                continue;
            }
            "nodim" | "no-dim" => {
                codes.push("22".to_string());
                continue;
            }
            "noitalic" | "no-italic" => {
                codes.push("23".to_string());
                continue;
            }
            "noul" | "no-ul" => {
                codes.push("24".to_string());
                continue;
            }
            "noblink" | "no-blink" => {
                codes.push("25".to_string());
                continue;
            }
            "noreverse" | "no-reverse" => {
                codes.push("27".to_string());
                continue;
            }
            "nostrike" | "no-strike" => {
                codes.push("29".to_string());
                continue;
            }
            _ => {}
        }

        let is_bg = fg_set;
        if fg_set && bg_set {
            return Err(CliError::fatal(format!(
                "cannot parse color '{}'",
                spec
            )));
        }
        let color_code = match tok.as_str() {
            "black" => Some(if is_bg { "40" } else { "30" }.to_string()),
            "red" => Some(if is_bg { "41" } else { "31" }.to_string()),
            "green" => Some(if is_bg { "42" } else { "32" }.to_string()),
            "yellow" => Some(if is_bg { "43" } else { "33" }.to_string()),
            "blue" => Some(if is_bg { "44" } else { "34" }.to_string()),
            "magenta" => Some(if is_bg { "45" } else { "35" }.to_string()),
            "cyan" => Some(if is_bg { "46" } else { "36" }.to_string()),
            "white" => Some(if is_bg { "47" } else { "37" }.to_string()),
            "brightblack" => Some(if is_bg { "100" } else { "90" }.to_string()),
            "brightred" => Some(if is_bg { "101" } else { "91" }.to_string()),
            "brightgreen" => Some(if is_bg { "102" } else { "92" }.to_string()),
            "brightyellow" => Some(if is_bg { "103" } else { "93" }.to_string()),
            "brightblue" => Some(if is_bg { "104" } else { "94" }.to_string()),
            "brightmagenta" => Some(if is_bg { "105" } else { "95" }.to_string()),
            "brightcyan" => Some(if is_bg { "106" } else { "96" }.to_string()),
            "brightwhite" => Some(if is_bg { "107" } else { "97" }.to_string()),
            "default" => Some(if is_bg { "49" } else { "39" }.to_string()),
            other => {
                if let Some(hex) = other.strip_prefix('#') {
                    if hex.len() == 6 {
                        if let (Ok(r), Ok(g), Ok(b)) = (
                            u8::from_str_radix(&hex[0..2], 16),
                            u8::from_str_radix(&hex[2..4], 16),
                            u8::from_str_radix(&hex[4..6], 16),
                        ) {
                            Some(format!("{};2;{};{};{}", if is_bg { 48 } else { 38 }, r, g, b))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else if let Ok(n) = other.parse::<u8>() {
                    Some(format!("{};5;{}", if is_bg { 48 } else { 38 }, n))
                } else {
                    None
                }
            }
        };

        let Some(code) = color_code else {
            return Err(CliError::fatal(format!("cannot parse color '{}'", spec)));
        };
        codes.push(code);
        if !fg_set {
            fg_set = true;
        } else {
            bg_set = true;
        }
    }

    if codes.is_empty() {
        Ok(String::new())
    } else {
        Ok(format!("\x1b[{}m", codes.join(";")))
    }
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
pub(crate) mod test_support {
    use std::env;
    use std::path::PathBuf;
    use std::sync::{Mutex, MutexGuard};

    static CWD_LOCK: Mutex<()> = Mutex::new(());

    /// Process-wide CWD lock guard shared across `cmd` test modules.
    ///
    /// Because `Drop::drop` runs before struct fields are dropped, `orig` is always
    /// restored via `env::set_current_dir` *before* `_guard` unlocks `CWD_LOCK`.
    pub(crate) struct CwdLockGuard {
        orig: PathBuf,
        _guard: MutexGuard<'static, ()>,
    }

    impl Drop for CwdLockGuard {
        fn drop(&mut self) {
            let _ = env::set_current_dir(&self.orig);
        }
    }

    pub(crate) fn lock_cwd() -> CwdLockGuard {
        let guard = CWD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let orig = env::current_dir().unwrap_or_else(|_| PathBuf::from("/"));
        CwdLockGuard {
            orig,
            _guard: guard,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::lock_cwd;
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!(
                "rgit-setup-test-{}-{}-{}",
                std::process::id(),
                tag,
                n
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn init_normal_bare_reinit_initial_branch_and_separate_git_dir() {
        let root_dir = TempDir::new("init");
        let root = root_dir.path();

        // Normal init with -b main and --template=
        let r1 = root.join("repo1");
        let opts = GlobalOpts::default();
        let rc = run(
            &opts,
            "init",
            &s(&["-q", "--template=", "-b", "trunk", r1.to_str().unwrap()]),
        )
        .expect("init normal");
        assert_eq!(rc, 0);
        assert_eq!(
            fs::read_to_string(r1.join(".git/HEAD")).unwrap(),
            "ref: refs/heads/trunk\n"
        );
        let cfg1 = Config::from_file(&r1.join(".git/config")).unwrap();
        assert_eq!(cfg1.get_bool("core.bare").unwrap().unwrap(), false);
        assert_eq!(cfg1.get_bool("core.logallrefupdates").unwrap().unwrap(), true);

        // Re-init preserves existing HEAD and config entries
        Config::set_in_file(&r1.join(".git/config"), "demo.keep", "yes", false).unwrap();
        let rc2 = run(&opts, "init", &s(&["-q", "--template=", r1.to_str().unwrap()]))
            .expect("reinit");
        assert_eq!(rc2, 0);
        assert_eq!(
            fs::read_to_string(r1.join(".git/HEAD")).unwrap(),
            "ref: refs/heads/trunk\n"
        );
        let cfg1b = Config::from_file(&r1.join(".git/config")).unwrap();
        assert_eq!(cfg1b.get("demo.keep").as_deref(), Some("yes"));

        // Bare init
        let r2 = root.join("bare.git");
        let rc3 = run(
            &opts,
            "init",
            &s(&["-q", "--bare", "--template=", r2.to_str().unwrap()]),
        )
        .expect("init bare");
        assert_eq!(rc3, 0);
        assert!(r2.join("HEAD").is_file());
        let cfg2 = Config::from_file(&r2.join("config")).unwrap();
        assert_eq!(cfg2.get_bool("core.bare").unwrap().unwrap(), true);

        // Separate git dir
        let wt3 = root.join("wt3");
        let gd3 = root.join("gd3");
        let rc4 = run(
            &opts,
            "init",
            &s(&[
                "-q",
                "--template=",
                "--separate-git-dir",
                gd3.to_str().unwrap(),
                wt3.to_str().unwrap(),
            ]),
        )
        .expect("init separate");
        assert_eq!(rc4, 0);
        assert!(gd3.join("HEAD").is_file());
        let gitfile = fs::read_to_string(wt3.join(".git")).unwrap();
        assert!(gitfile.starts_with("gitdir: "));

        // Invalid branch name fails
        let r4 = root.join("badbranch");
        let err = run(
            &opts,
            "init",
            &s(&["-q", "-b", "bad..name", r4.to_str().unwrap()]),
        )
        .unwrap_err();
        assert_eq!(err.code, 128);
    }

    #[test]
    fn config_crud_types_value_patterns_and_urlmatch() {
        let root_dir = TempDir::new("config");
        let root = root_dir.path();
        let cfg_file = root.join("test.cfg");
        let f = cfg_file.to_str().unwrap();
        let opts = GlobalOpts::default();

        // Set, add, replace-all, unset, unset-all, rename-section, remove-section
        assert_eq!(run(&opts, "config", &s(&["-f", f, "sec.key", "v1"])).unwrap(), 0);
        assert_eq!(run(&opts, "config", &s(&["-f", f, "--add", "sec.key", "v2"])).unwrap(), 0);

        // Single-value set on multi-value key fails with exit 5
        let err_multi = run(&opts, "config", &s(&["-f", f, "sec.key", "v3"])).unwrap_err();
        assert_eq!(err_multi.code, 5);

        // Value-pattern replacement with --fixed-value
        assert_eq!(
            run(
                &opts,
                "config",
                &s(&["-f", f, "--fixed-value", "sec.key", "v2-new", "v2"])
            )
            .unwrap(),
            0
        );
        let parsed = Config::from_file(&cfg_file).unwrap();
        assert_eq!(parsed.get_all("sec.key"), vec!["v1", "v2-new"]);

        // Type formatting
        assert_eq!(format_typed_value("a.b", Some("yes"), ConfigType::Bool).unwrap(), "true");
        assert_eq!(format_typed_value("a.b", Some(""), ConfigType::Bool).unwrap(), "false");
        assert_eq!(format_typed_value("a.b", None, ConfigType::Bool).unwrap(), "true");
        assert_eq!(format_typed_value("a.b", Some("2k"), ConfigType::Int).unwrap(), "2048");
        assert_eq!(
            format_typed_value("a.b", Some("off"), ConfigType::BoolOrInt).unwrap(),
            "false"
        );
        assert_eq!(
            format_typed_value("a.b", Some("1m"), ConfigType::BoolOrInt).unwrap(),
            "1048576"
        );
        assert_eq!(
            format_typed_value("a.b", Some("never"), ConfigType::ExpiryDate).unwrap(),
            "0"
        );
        assert_eq!(
            format_typed_value("a.b", Some("red bold"), ConfigType::Color).unwrap(),
            "\x1b[31;1m"
        );

        // Rename & remove section
        assert_eq!(
            run(&opts, "config", &s(&["-f", f, "--rename-section", "sec", "sec2"])).unwrap(),
            0
        );
        let parsed2 = Config::from_file(&cfg_file).unwrap();
        assert_eq!(parsed2.get_all("sec2.key"), vec!["v1", "v2-new"]);
        assert_eq!(
            run(&opts, "config", &s(&["-f", f, "--remove-section", "sec2"])).unwrap(),
            0
        );
        let parsed3 = Config::from_file(&cfg_file).unwrap();
        assert!(parsed3.get_all("sec2.key").is_empty());

        // URL match scoring
        let target = parse_url_for_match("https://example.com/a/b/c").unwrap();
        let s_root = url_match_score("https://example.com/", &target).unwrap();
        let s_a = url_match_score("https://example.com/a", &target).unwrap();
        let s_ab = url_match_score("https://example.com/a/b", &target).unwrap();
        assert!(s_ab > s_a && s_a > s_root);
        assert!(url_match_score("https://example.com/a/bc", &target).is_none());

        // Invalid key and regex exit codes
        assert_eq!(
            run(&opts, "config", &s(&["-f", f, "badkey", "val"]))
                .unwrap_err()
                .code,
            2
        );
        assert_eq!(
            run(&opts, "config", &s(&["-f", f, "--get-regexp", "["]))
                .unwrap_err()
                .code,
            6
        );
    }

    #[test]
    fn stripspace_and_version_and_var_and_ignore_and_attr() {
        // stripspace
        assert_eq!(
            stripspace_bytes(b"  hi   \n\n\n# cmt\nbye  \n\n", true, false, b'#'),
            b"  hi\n\nbye\n"
        );
        assert_eq!(
            stripspace_bytes(b"one\n\ntwo\n", false, true, b'#'),
            b"# one\n#\n# two\n"
        );

        // version
        assert_eq!(run(&GlobalOpts::default(), "version", &[]).unwrap(), 0);
        assert_eq!(
            run(&GlobalOpts::default(), "version", &s(&["--build-options"])).unwrap(),
            0
        );

        // var, check-ignore, check-attr in a real temp repo (without mutating process CWD)
        let root_dir = TempDir::new("meta");
        let root = root_dir.path();
        let opts = GlobalOpts::default();
        run(
            &opts,
            "init",
            &s(&["-q", "--template=", root.to_str().unwrap()]),
        )
        .unwrap();
        fs::write(root.join(".gitignore"), "*.log\n!keep.log\ndir/\n").unwrap();
        fs::write(root.join(".gitattributes"), "*.txt text -eol foo=bar\n").unwrap();

        let repo_opts = GlobalOpts {
            git_dir: Some(root.join(".git")),
            work_tree: Some(root.to_path_buf()),
            config_overrides: vec![
                ("user.name".into(), Some("Tester".into())),
                ("user.email".into(), Some("tester@example.com".into())),
            ],
            ..GlobalOpts::default()
        };
        assert_eq!(run(&repo_opts, "var", &s(&["GIT_AUTHOR_IDENT"])).unwrap(), 0);
        assert_eq!(run(&repo_opts, "var", &s(&["GIT_DEFAULT_BRANCH"])).unwrap(), 0);

        // check-ignore: ignored returns 0, negated without -v returns 1, negated with -v returns 0
        assert_eq!(
            run(&repo_opts, "check-ignore", &s(&["--no-index", "a.log"])).unwrap(),
            0
        );
        assert_eq!(
            run(&repo_opts, "check-ignore", &s(&["--no-index", "keep.log"])).unwrap(),
            1
        );
        assert_eq!(
            run(&repo_opts, "check-ignore", &s(&["-v", "--no-index", "keep.log"])).unwrap(),
            0
        );
        assert_eq!(
            run(&repo_opts, "check-ignore", &s(&["--no-index", "dir/sub/x"])).unwrap(),
            0
        );

        // check-attr
        assert_eq!(
            run(&repo_opts, "check-attr", &s(&["-a", "--", "doc.txt"])).unwrap(),
            0
        );
        assert_eq!(
            run(&repo_opts, "check-attr", &s(&["text", "eol", "foo", "--", "doc.txt"])).unwrap(),
            0
        );
        // check-attr command-line validation & blank template checks
        assert!(run(&repo_opts, "check-attr", &s(&["text", "--"])).is_err());
        assert!(run(&repo_opts, "check-attr", &s(&["", "--", "doc.txt"])).is_err());
        assert!(!root.join(".git/info/exclude").exists());

        // config --default, missing -f, and -C relative path (no double-chdir)
        let missing_cfg = root.join("no-such-config");
        assert_eq!(
            run(
                &repo_opts,
                "config",
                &s(&["-f", missing_cfg.to_str().unwrap(), "--default=yes", "--bool", "core.foo"])
            )
            .unwrap(),
            0
        );
        assert_eq!(
            run(
                &repo_opts,
                "config",
                &s(&["--default=x", "--unset", "a.b"])
            )
            .unwrap_err()
            .code,
            129
        );
        {
            // Explicit -C test under CwdLockGuard; restores CWD before releasing lock & before TempDir drops.
            let _cwd = lock_cwd();
            let chdir_opts = GlobalOpts {
                chdirs: vec![root.to_path_buf()],
                ..GlobalOpts::default()
            };
            assert_eq!(
                run(&chdir_opts, "config", &s(&["--bool", "core.logallrefupdates"])).unwrap(),
                0
            );
        }
    }

    #[test]
    fn config_verifier_fixes_regression_suite() {
        let root_dir = TempDir::new("cfg-fixes");
        let root = root_dir.path();
        let cfg_file = root.join("cfg");
        let f = cfg_file.to_str().unwrap();
        let opts = GlobalOpts::default();

        // 1. Negative numeric values parsed as positional values (not unknown options)
        assert_eq!(run(&opts, "config", &s(&["-f", f, "--int", "num.neg", "-1"])).unwrap(), 0);
        assert_eq!(run(&opts, "config", &s(&["-f", f, "--bool", "bool.neg", "-1"])).unwrap(), 0);
        assert_eq!(
            run(&opts, "config", &s(&["-f", f, "--bool-or-int", "bi.neg", "-1"])).unwrap(),
            0
        );
        let parsed = Config::from_file(&cfg_file).unwrap();
        assert_eq!(parsed.get("num.neg").as_deref(), Some("-1"));
        assert_eq!(parsed.get("bool.neg").as_deref(), Some("true"));
        assert_eq!(parsed.get("bi.neg").as_deref(), Some("-1"));

        // 2. Conflicting --type flags fail with "only one type at a time"
        for bad_args in [
            &["-f", f, "--type=int", "--type=bool", "a.b"][..],
            &["-f", f, "--int", "--bool", "a.b"][..],
            &["-f", f, "--type=int", "--bool", "a.b"][..],
        ] {
            let err = run(&opts, "config", &s(bad_args)).unwrap_err();
            assert!(
                err.message.contains("only one type at a time"),
                "unexpected error for {:?}: {}",
                bad_args,
                err.message
            );
        }

        // 3. Write-time --path preserves ~/ and write-time --type=color preserves raw name
        assert_eq!(
            run(&opts, "config", &s(&["-f", f, "--path", "p.home", "~/foo/bar"])).unwrap(),
            0
        );
        assert_eq!(
            run(&opts, "config", &s(&["-f", f, "--type=color", "c.fg", "red"])).unwrap(),
            0
        );
        let parsed2 = Config::from_file(&cfg_file).unwrap();
        assert_eq!(parsed2.get("p.home").as_deref(), Some("~/foo/bar"));
        assert_eq!(parsed2.get("c.fg").as_deref(), Some("red"));

        // Invalid color reports "cannot parse color"
        let color_err = run(&opts, "config", &s(&["-f", f, "--type=color", "c.bad", "notacolor"]))
            .unwrap_err();
        assert!(
            color_err.message.contains("cannot parse color"),
            "unexpected color error: {}",
            color_err.message
        );

        // 4. --default error behavior: int propagates bad numeric; expiry-date wraps with failed to format default
        let int_def_err = format_default_value("k.i", "m", ConfigType::Int).unwrap_err();
        assert!(
            int_def_err.message.contains("bad numeric config value"),
            "unexpected int default error: {}",
            int_def_err.message
        );
        let exp_def_err = format_default_value("k.e", "x", ConfigType::ExpiryDate).unwrap_err();
        assert!(
            exp_def_err
                .message
                .contains("failed to format default config value"),
            "unexpected expiry-date default error: {}",
            exp_def_err.message
        );

        // 5. --rename-section rejects empty / invalid new section names
        assert_eq!(run(&opts, "config", &s(&["-f", f, "oldsec.k", "v"])).unwrap(), 0);
        assert!(run(&opts, "config", &s(&["-f", f, "--rename-section", "oldsec", ""])).is_err());
        assert!(
            run(&opts, "config", &s(&["-f", f, "--rename-section", "oldsec", "bad!sec"])).is_err()
        );

        // 6. Missing explicit config file fails when allow_missing_file == false
        let missing = root.join("does-not-exist.cfg");
        assert!(
            load_checked_file_entries(&missing, ConfigScope::Global, true, false, &opts, None)
                .is_err()
        );
        assert!(
            load_checked_file_entries(&missing, ConfigScope::System, true, false, &opts, None)
                .is_err()
        );
        assert!(
            load_checked_file_entries(&missing, ConfigScope::Global, true, true, &opts, None)
                .unwrap()
                .is_empty()
        );

        // 7. url_match_score: single-label * matching & multi-wildcard specificity
        let good = parse_url_for_match("https://good.example.com/").unwrap();
        let deep = parse_url_for_match("https://deep.nested.example.com/").unwrap();
        assert!(url_match_score("https://*.example.com", &good).is_some());
        assert!(url_match_score("https://*.example.com", &deep).is_none());
        let s_multi = url_match_score("https://*.example.*", &good).unwrap();
        let s_single = url_match_score("https://*.example.com", &good).unwrap();
        let s_exact = url_match_score("https://good.example.com", &good).unwrap();
        assert!(s_exact > s_single && s_single > s_multi);

        // 8. --show-origin relative path formatting and quoting
        let repo_dir = root.join("origin-repo");
        run(&opts, "init", &s(&["-q", "--template=", repo_dir.to_str().unwrap()])).unwrap();
        {
            let _cwd = lock_cwd();
            let origin_opts = GlobalOpts {
                chdirs: vec![repo_dir.clone()],
                ..GlobalOpts::default()
            };
            let entries =
                load_config_entries(&origin_opts, &ConfigTarget::Default, true, true).unwrap();
            let local_origin = entries
                .iter()
                .find(|e| e.scope == ConfigScope::Local)
                .expect("local entry")
                .origin
                .format(false);
            assert_eq!(local_origin, "file:.git/config");
        }
        let quoted_origin = ConfigOrigin::File(PathBuf::from("dir/a\"b c")).format(false);
        assert_eq!(quoted_origin, "file:\"dir/a\\\"b c\"");
        let nul_origin = ConfigOrigin::File(PathBuf::from("dir/a\"b c")).format(true);
        assert_eq!(nul_origin, "file:dir/a\"b c");
    }

    #[test]
    fn init_legacy_shared_global_propagation_and_check_ignore_option_validation() {
        let root_dir = TempDir::new("shared-ignore");
        let root = root_dir.path();
        let opts = GlobalOpts::default();

        // Legacy numeric --shared=0/1/2
        assert_eq!(parse_shared_repository("0").unwrap(), SharedRepository::Umask);
        assert_eq!(parse_shared_repository("1").unwrap(), SharedRepository::Group);
        assert_eq!(parse_shared_repository("2").unwrap(), SharedRepository::All);

        let r1 = root.join("shared1");
        assert_eq!(
            run(&opts, "init", &s(&["-q", "--template=", "--shared=1", r1.to_str().unwrap()]))
                .unwrap(),
            0
        );
        let cfg1 = Config::from_file(&r1.join(".git/config")).unwrap();
        assert_eq!(cfg1.get("core.sharedrepository").as_deref(), Some("1"));

        let r2 = root.join("shared2");
        assert_eq!(
            run(&opts, "init", &s(&["-q", "--template=", "--shared=2", r2.to_str().unwrap()]))
                .unwrap(),
            0
        );
        let cfg2 = Config::from_file(&r2.join(".git/config")).unwrap();
        assert_eq!(cfg2.get("core.sharedrepository").as_deref(), Some("2"));

        // Inherited non-local core.sharedRepository (e.g. global config / -c) is copied to .git/config
        let global_octal_opts = GlobalOpts {
            config_overrides: vec![("core.sharedRepository".into(), Some("0666".into()))],
            ..GlobalOpts::default()
        };
        let r_global_octal = root.join("shared-global-octal");
        assert_eq!(
            run(
                &global_octal_opts,
                "init",
                &s(&["-q", "--template=", r_global_octal.to_str().unwrap()])
            )
            .unwrap(),
            0
        );
        let cfg_go = Config::from_file(&r_global_octal.join(".git/config")).unwrap();
        assert_eq!(cfg_go.get("core.sharedrepository").as_deref(), Some("0666"));

        let global_group_opts = GlobalOpts {
            config_overrides: vec![("core.sharedRepository".into(), Some("group".into()))],
            ..GlobalOpts::default()
        };
        let r_global_group = root.join("shared-global-group");
        assert_eq!(
            run(
                &global_group_opts,
                "init",
                &s(&["-q", "--template=", r_global_group.to_str().unwrap()])
            )
            .unwrap(),
            0
        );
        let cfg_gg = Config::from_file(&r_global_group.join(".git/config")).unwrap();
        assert_eq!(cfg_gg.get("core.sharedrepository").as_deref(), Some("1"));

        // Local/template core.sharedRepository is preserved verbatim on init/re-init
        let tpl = root.join("tpl-shared");
        fs::create_dir_all(&tpl).unwrap();
        fs::write(tpl.join("config"), "[core]\n\tsharedrepository = 0640\n").unwrap();
        let r_tpl = root.join("shared-template");
        assert_eq!(
            run(
                &global_octal_opts,
                "init",
                &s(&[
                    "-q",
                    &format!("--template={}", tpl.display()),
                    r_tpl.to_str().unwrap()
                ])
            )
            .unwrap(),
            0
        );
        let cfg_tpl = Config::from_file(&r_tpl.join(".git/config")).unwrap();
        assert_eq!(cfg_tpl.get("core.sharedrepository").as_deref(), Some("0640"));

        // Explicit --shared overrides inherited global core.sharedRepository
        let r_override = root.join("shared-override");
        assert_eq!(
            run(
                &global_octal_opts,
                "init",
                &s(&[
                    "-q",
                    "--template=",
                    "--shared=all",
                    r_override.to_str().unwrap()
                ])
            )
            .unwrap(),
            0
        );
        let cfg_ov = Config::from_file(&r_override.join(".git/config")).unwrap();
        assert_eq!(cfg_ov.get("core.sharedrepository").as_deref(), Some("2"));

        // check-ignore option validation: -q with multiple paths or --stdin, and -z without --stdin
        let repo_opts = GlobalOpts {
            git_dir: Some(r1.join(".git")),
            work_tree: Some(r1.clone()),
            ..GlobalOpts::default()
        };
        let err_q_multi = run(&repo_opts, "check-ignore", &s(&["-q", "a", "b"])).unwrap_err();
        assert_eq!(err_q_multi.code, 128);
        assert!(err_q_multi
            .message
            .contains("--quiet is only valid with a single pathname"));

        let err_qv = run(&repo_opts, "check-ignore", &s(&["-q", "-v", "a"])).unwrap_err();
        assert_eq!(err_qv.code, 128);

        let err_stdin_path =
            run(&repo_opts, "check-ignore", &s(&["--stdin", "a"])).unwrap_err();
        assert_eq!(err_stdin_path.code, 128);

        let err_dashdash = run(&repo_opts, "check-ignore", &s(&["--"])).unwrap_err();
        assert_eq!(err_dashdash.code, 128);
        assert!(err_dashdash.message.contains("no path specified"));

        let err_z = run(&repo_opts, "check-ignore", &s(&["-z", "a"])).unwrap_err();
        assert_eq!(err_z.code, 128);
        assert!(err_z.message.contains("-z only makes sense with --stdin"));
    }

    #[test]
    fn blob_config_error_attribution_and_trailing_cr() {
        // Trailing CR at EOF (`t1307.12`) is stripped cleanly before parsing.
        let cfg = parse_blob_config("HEAD:config", b"[some]key = value\r").unwrap();
        assert_eq!(cfg.get("some.key").as_deref(), Some("value"));

        // Parse error (`t1307.11`) attributes line number and blob spec with exit code 128.
        let err = parse_blob_config("HEAD:config", b"[some]\n\tvalue = \"\n").unwrap_err();
        assert_eq!(err.code, 128);
        assert!(
            err.message.contains("HEAD:config"),
            "expected blob spec attribution, got: {}",
            err.message
        );
        assert!(
            err.message.contains("bad config line 2"),
            "expected line 2 attribution, got: {}",
            err.message
        );
    }

    #[test]
    fn check_ignore_symlink_submodule_and_intree_gitignore_symlinks() {
        use std::os::unix::fs::symlink;

        let dir = TempDir::new("check_ignore_symlinks");
        let root = dir.path();
        let wt = root.join("repo");
        fs::create_dir_all(wt.join("a/b")).unwrap();
        fs::create_dir_all(wt.join("a/submodule/.git")).unwrap();
        fs::create_dir_all(wt.join(".git/info")).unwrap();
        fs::create_dir_all(wt.join(".git/objects")).unwrap();
        fs::create_dir_all(wt.join(".git/refs")).unwrap();
        fs::write(wt.join(".git/HEAD"), "ref: refs/heads/master\n").unwrap();
        symlink("b", wt.join("a/symlink")).unwrap();

        // Symlink leaf itself is allowed; paths beyond a symlink are rejected (exit 128).
        validate_check_ignore_ancestors(&wt, None, "a/symlink", "a/symlink").unwrap();
        let err_sym =
            validate_check_ignore_ancestors(&wt, None, "a/symlink/foo", "symlink/foo").unwrap_err();
        assert_eq!(err_sym.code, 128);
        assert_eq!(
            err_sym.message,
            "pathspec 'symlink/foo' is beyond a symbolic link"
        );

        // Paths inside a submodule are rejected with upstream casing & submodule path.
        let err_sub =
            validate_check_ignore_ancestors(&wt, None, "a/submodule/one", "submodule/one")
                .unwrap_err();
        assert_eq!(err_sub.code, 128);
        assert_eq!(
            err_sub.message,
            "Pathspec 'submodule/one' is in submodule 'a/submodule'"
        );

        // In-tree `.gitignore` symlinks are NOT followed (`t0008.396`).
        fs::write(wt.join("ignore-target"), "*\n").unwrap();
        symlink("ignore-target", wt.join(".gitignore")).unwrap();
        symlink("../ignore-target", wt.join("a/.gitignore")).unwrap();
        let empty_base = IgnoreStack::new();
        assert!(
            check_ignore_with_worktree(&empty_base, &wt, "a/file", false)
                .unwrap()
                .is_none(),
            "in-tree symlinked .gitignore must not match"
        );

        // Symlinks in `core.excludesfile` and `info/exclude` ARE followed, and relative
        // `core.excludesfile` resolves against the worktree root.
        symlink("ignore-target", wt.join("global-sym")).unwrap();
        let mut cfg = Config::new();
        cfg.add_command_override("core.excludesfile", Some("global-sym"));
        let paths =
            RepoPaths::discover(&wt, &rgit_refs_config::RepoOverrides::default()).unwrap();
        let base_with_global = load_check_ignore_base_stack(&paths, &cfg, &wt).unwrap();
        assert_eq!(
            base_with_global.check(b"anything", false),
            MatchResult::Ignored
        );

        symlink("../../ignore-target", wt.join(".git/info/exclude")).unwrap();
        let mut empty_cfg = Config::new();
        empty_cfg.add_command_override("core.excludesfile", Some(""));
        let base_with_info = load_check_ignore_base_stack(&paths, &empty_cfg, &wt).unwrap();
        assert_eq!(
            base_with_info.check(b"anything", false),
            MatchResult::Ignored
        );
    }

    #[test]
    fn init_linked_worktree_reinit_and_separate_git_dir_cases() {
        let root_dir = TempDir::new("init-linked-wt");
        let root = root_dir.path();
        let opts = GlobalOpts::default();

        // 1. Bare repo + linked worktree rejects `--separate-git-dir` (`t0001.37`).
        let bare = root.join("bare.git");
        assert_eq!(
            run(&opts, "init", &s(&["-q", "--bare", bare.to_str().unwrap()])).unwrap(),
            0
        );
        let bare_link = root.join("bare-link");
        let bare_admin = bare.join("worktrees/bare-link");
        fs::create_dir_all(&bare_admin).unwrap();
        fs::create_dir_all(&bare_link).unwrap();
        fs::write(bare_admin.join("commondir"), "../..\n").unwrap();
        fs::write(
            bare_admin.join("gitdir"),
            format!("{}\n", bare_link.join(".git").display()),
        )
        .unwrap();
        fs::write(
            bare_link.join(".git"),
            format!("gitdir: {}\n", bare_admin.display()),
        )
        .unwrap();
        let err = run(
            &opts,
            "init",
            &s(&[
                "--separate-git-dir",
                root.join("sepbare").to_str().unwrap(),
                bare_link.to_str().unwrap(),
            ]),
        )
        .unwrap_err();
        assert!(
            err.message.contains("incompatible"),
            "expected bare incompatibility error, got: {}",
            err.message
        );
        assert!(!root.join("sepbare").exists());

        // 2. Re-init from linked worktree targets common dir & leaves `worktrees/` untouched (`t0001.49`).
        let main1 = root.join("main1");
        assert_eq!(
            run(&opts, "init", &s(&["-q", main1.to_str().unwrap()])).unwrap(),
            0
        );
        let link1 = root.join("link1");
        let admin1 = main1.join(".git/worktrees/link1");
        fs::create_dir_all(&admin1).unwrap();
        fs::create_dir_all(&link1).unwrap();
        fs::write(admin1.join("commondir"), "../..\n").unwrap();
        fs::write(
            admin1.join("gitdir"),
            format!("{}\n", link1.join(".git").display()),
        )
        .unwrap();
        fs::write(link1.join(".git"), format!("gitdir: {}\n", admin1.display())).unwrap();
        fs::remove_file(main1.join(".git/info/exclude")).unwrap();
        assert_eq!(
            run(&opts, "init", &s(&["-q", link1.to_str().unwrap()])).unwrap(),
            0
        );
        assert!(main1.join(".git/info/exclude").is_file());
        assert!(!admin1.join("info").exists());
        assert!(!admin1.join("objects").exists());

        // 3. Moving gitdir from linked worktree updates both mainwt/.git and linkwt/.git (`t0001.45`).
        let sep1 = root.join("sep1");
        assert_eq!(
            run(
                &opts,
                "init",
                &s(&[
                    "-q",
                    "--separate-git-dir",
                    sep1.to_str().unwrap(),
                    link1.to_str().unwrap(),
                ])
            )
            .unwrap(),
            0
        );
        let canon_sep1 = fs::canonicalize(&sep1).unwrap();
        assert!(main1.join(".git").is_file());
        assert_eq!(
            fs::read_to_string(main1.join(".git")).unwrap(),
            format!("gitdir: {}\n", canon_sep1.display())
        );
        assert_eq!(
            fs::read_to_string(link1.join(".git")).unwrap(),
            format!("gitdir: {}\n", canon_sep1.join("worktrees/link1").display())
        );

        // 4. Moving gitdir from main worktree repairs linked worktree gitfiles (`t0001.44`).
        let main2 = root.join("main2");
        assert_eq!(
            run(&opts, "init", &s(&["-q", main2.to_str().unwrap()])).unwrap(),
            0
        );
        let link2 = root.join("link2");
        let admin2 = main2.join(".git/worktrees/link2");
        fs::create_dir_all(&admin2).unwrap();
        fs::create_dir_all(&link2).unwrap();
        fs::write(admin2.join("commondir"), "../..\n").unwrap();
        fs::write(
            admin2.join("gitdir"),
            format!("{}\n", link2.join(".git").display()),
        )
        .unwrap();
        fs::write(link2.join(".git"), format!("gitdir: {}\n", admin2.display())).unwrap();
        let sep2 = root.join("sep2");
        assert_eq!(
            run(
                &opts,
                "init",
                &s(&[
                    "-q",
                    "--separate-git-dir",
                    sep2.to_str().unwrap(),
                    main2.to_str().unwrap(),
                ])
            )
            .unwrap(),
            0
        );
        let canon_sep2 = fs::canonicalize(&sep2).unwrap();
        assert_eq!(
            fs::read_to_string(main2.join(".git")).unwrap(),
            format!("gitdir: {}\n", canon_sep2.display())
        );
        assert_eq!(
            fs::read_to_string(link2.join(".git")).unwrap(),
            format!("gitdir: {}\n", canon_sep2.join("worktrees/link2").display())
        );
    }

    #[test]
    fn fast_config_writer_matches_refs_config_byte_for_byte() {
        let dir = TempDir::new("fast_config_parity");
        let fast_path = dir.path().join("fast.cfg");
        let slow_path = dir.path().join("slow.cfg");

        let seed = "[core]\n\trepositoryformatversion = 0\n\tbare = false\n[branch \"main\"]\n\tremote = origin\n";
        fs::write(&fast_path, seed).unwrap();
        fs::write(&slow_path, seed).unwrap();

        // 1. Replace existing key in `[core]`.
        assert!(try_fast_config_set(&fast_path, "core.bare", "true", false, false).unwrap());
        Config::set_in_file(&slow_path, "core.bare", "true", false).unwrap();
        assert_eq!(fs::read(&fast_path).unwrap(), fs::read(&slow_path).unwrap());

        // 2. Append new key to existing subsection `[branch "main"]`.
        assert!(
            try_fast_config_set(&fast_path, "branch.main.merge", "refs/heads/main", false, false)
                .unwrap()
        );
        Config::set_in_file(&slow_path, "branch.main.merge", "refs/heads/main", false).unwrap();
        assert_eq!(fs::read(&fast_path).unwrap(), fs::read(&slow_path).unwrap());

        // 3. Create new section + add multi-value entries.
        assert!(
            try_fast_config_set(&fast_path, "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/*", false, true)
                .unwrap()
        );
        Config::add_in_file(&slow_path, "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/*").unwrap();
        assert_eq!(fs::read(&fast_path).unwrap(), fs::read(&slow_path).unwrap());

        assert!(
            try_fast_config_set(&fast_path, "remote.origin.fetch", "+refs/tags/*:refs/tags/*", false, true)
                .unwrap()
        );
        Config::add_in_file(&slow_path, "remote.origin.fetch", "+refs/tags/*:refs/tags/*").unwrap();
        assert_eq!(fs::read(&fast_path).unwrap(), fs::read(&slow_path).unwrap());

        // 4. Single unset on multi-value fails; unset-all succeeds with exact match.
        assert!(try_fast_config_unset(&fast_path, "remote.origin.fetch", false).is_err());
        assert_eq!(
            try_fast_config_unset(&fast_path, "remote.origin.fetch", true).unwrap(),
            Some(2)
        );
        assert_eq!(
            Config::unset_in_file(&slow_path, "remote.origin.fetch", true).unwrap(),
            2
        );
        assert_eq!(fs::read(&fast_path).unwrap(), fs::read(&slow_path).unwrap());

        // 5. Quoted/escaped value formatting matches.
        assert!(
            try_fast_config_set(&fast_path, "user.name", " Alice #1 ", false, false).unwrap()
        );
        Config::set_in_file(&slow_path, "user.name", " Alice #1 ", false).unwrap();
        assert_eq!(fs::read(&fast_path).unwrap(), fs::read(&slow_path).unwrap());

        // 6. Lock contention on existing `.lock` returns fatal error without clobbering target.
        let lock_path = dir.path().join("fast.cfg.lock");
        fs::write(&lock_path, b"busy").unwrap();
        assert!(write_file_atomic_locked(&fast_path, b"overwrite").is_err());
        assert_eq!(fs::read(&fast_path).unwrap(), fs::read(&slow_path).unwrap());
        let _ = fs::remove_file(&lock_path);
    }
}
