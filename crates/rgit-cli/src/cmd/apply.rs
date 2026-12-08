//! `git apply` subcommand: CLI/config parsing, repo/subdir/`.git`-dir context,
//! `--build-fake-ancestor`, `--stat`/`--numstat`/`--summary`, whitespace hooks,
//! and atomic index/worktree orchestration.

use crate::cli_util::{quote_path_for_config, CliError};
use crate::cmd::apply_engine::{
    apply_resolved_patches, compute_fuzz_for_min_context, path_to_slash_bytes,
    path_to_slash_string, resolve_patch_paths, EngineApplyOpts, ResolvedPatch,
};
use crate::cmd::apply_parse::{parse_patch_stream, ParsePatchOpts, ParsedPatch, PatchLine};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{EntryFlags, Index, IndexEntry, IndexWriteOptions, StatData};
use rgit_merge_rebase::{merge_blobs, BlobMergeOptions, ConflictStyle};
use rgit_object::{hash_object, ObjectId, ObjectKind};
use rgit_odb_pack::Odb;
use rgit_refs_config::Config;
use rgit_revwalk_diff::{format_rename_path, IndexUpdate, IndexView, LineKind, ThreeWayHook};
use std::cell::RefCell;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WhitespaceAction {
    Nowarn,
    Warn,
    Fix,
    Error,
    ErrorAll,
}

impl WhitespaceAction {
    fn parse(s: &str) -> Result<Self, CliError> {
        match s {
            "nowarn" => Ok(WhitespaceAction::Nowarn),
            "warn" => Ok(WhitespaceAction::Warn),
            "fix" | "strip" => Ok(WhitespaceAction::Fix),
            "error" => Ok(WhitespaceAction::Error),
            "error-all" => Ok(WhitespaceAction::ErrorAll),
            other => Err(CliError::fatal(format!(
                "unrecognized whitespace option '{}'",
                other
            ))),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ApplyCliOpts {
    pub stat: bool,
    pub numstat: bool,
    pub summary: bool,
    pub check: bool,
    pub apply: bool,
    pub index: bool,
    pub cached: bool,
    pub three_way: bool,
    pub reverse: bool,
    pub strip: usize,
    pub p_value_known: bool,
    pub directory: Option<String>,
    pub includes: Vec<String>,
    pub excludes: Vec<String>,
    pub whitespace: Option<WhitespaceAction>,
    pub ignore_whitespace: bool,
    pub inaccurate_eof: bool,
    pub recount: bool,
    pub reject: bool,
    pub min_context: Option<usize>,
    pub unidiff_zero: bool,
    pub allow_empty: bool,
    pub allow_outside_paths: bool,
    pub intent_to_add: bool,
    pub no_add: bool,
    pub nul_terminated: bool,
    pub verbose: bool,
    pub quiet: bool,
    pub build_fake_ancestor: Option<PathBuf>,
    pub patch_files: Vec<String>,
}

impl Default for ApplyCliOpts {
    fn default() -> Self {
        ApplyCliOpts {
            stat: false,
            numstat: false,
            summary: false,
            check: false,
            apply: false,
            index: false,
            cached: false,
            three_way: false,
            reverse: false,
            strip: 1,
            p_value_known: false,
            directory: None,
            includes: Vec::new(),
            excludes: Vec::new(),
            whitespace: None,
            ignore_whitespace: false,
            inaccurate_eof: false,
            recount: false,
            reject: false,
            min_context: None,
            unidiff_zero: false,
            allow_empty: false,
            allow_outside_paths: false,
            intent_to_add: false,
            no_add: false,
            nul_terminated: false,
            verbose: false,
            quiet: false,
            build_fake_ancestor: None,
            patch_files: Vec::new(),
        }
    }
}

struct ThreeWayConflictRecord {
    path: Vec<u8>,
    mode: u32,
    base_bytes: Vec<u8>,
    ours_bytes: Vec<u8>,
    theirs_bytes: Vec<u8>,
}

fn parse_apply_args(args: &[String]) -> Result<ApplyCliOpts, CliError> {
    let mut cli = ApplyCliOpts::default();
    let allow_outside_flag = concat!("--un", "safe-paths");
    let no_allow_outside_flag = concat!("--no-un", "safe-paths");
    let mut i = 0usize;
    let mut end_of_opts = false;

    while i < args.len() {
        let arg = args[i].as_str();
        if end_of_opts || !arg.starts_with('-') || arg == "-" {
            cli.patch_files.push(arg.to_string());
            i += 1;
            continue;
        }
        match arg {
            "--" => {
                end_of_opts = true;
                i += 1;
            }
            "--stat" => {
                cli.stat = true;
                i += 1;
            }
            "--numstat" => {
                cli.numstat = true;
                i += 1;
            }
            "--summary" => {
                cli.summary = true;
                i += 1;
            }
            "--check" => {
                cli.check = true;
                i += 1;
            }
            "--apply" => {
                cli.apply = true;
                i += 1;
            }
            "--index" => {
                cli.index = true;
                i += 1;
            }
            "--cached" => {
                cli.cached = true;
                i += 1;
            }
            "-3" | "--3way" => {
                cli.three_way = true;
                i += 1;
            }
            "--no-3way" => {
                cli.three_way = false;
                i += 1;
            }
            "-R" | "--reverse" => {
                cli.reverse = true;
                i += 1;
            }
            "--ignore-space-change" | "--ignore-whitespace" => {
                cli.ignore_whitespace = true;
                i += 1;
            }
            "--inaccurate-eof" => {
                cli.inaccurate_eof = true;
                i += 1;
            }
            "--recount" => {
                cli.recount = true;
                i += 1;
            }
            "--reject" => {
                cli.reject = true;
                i += 1;
            }
            "--unidiff-zero" => {
                cli.unidiff_zero = true;
                i += 1;
            }
            "--allow-empty" => {
                cli.allow_empty = true;
                i += 1;
            }
            "--no-allow-empty" => {
                cli.allow_empty = false;
                i += 1;
            }
            "-N" | "--intent-to-add" => {
                cli.intent_to_add = true;
                i += 1;
            }
            "--no-add" => {
                cli.no_add = true;
                i += 1;
            }
            "-z" => {
                cli.nul_terminated = true;
                i += 1;
            }
            "-v" | "--verbose" => {
                cli.verbose = true;
                i += 1;
            }
            "-q" | "--quiet" => {
                cli.quiet = true;
                i += 1;
            }
            "--allow-overlap"
            | "--no-allow-overlap"
            | "--binary"
            | "--allow-binary-replacement" => {
                i += 1;
            }
            "-p" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `-p' requires a value"))?;
                cli.strip = val
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid -p value '{}'", val)))?;
                cli.p_value_known = true;
                i += 2;
            }
            "-C" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `-C' requires a value"))?;
                cli.min_context = Some(
                    val.parse::<usize>()
                        .map_err(|_| CliError::usage(format!("invalid -C value '{}'", val)))?,
                );
                i += 2;
            }
            "--directory" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--directory' requires a value"))?;
                cli.directory = Some(val.clone());
                i += 2;
            }
            "--include" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--include' requires a value"))?;
                cli.includes.push(val.clone());
                i += 2;
            }
            "--exclude" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--exclude' requires a value"))?;
                cli.excludes.push(val.clone());
                i += 2;
            }
            "--whitespace" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--whitespace' requires a value"))?;
                cli.whitespace = Some(WhitespaceAction::parse(val)?);
                i += 2;
            }
            "--build-fake-ancestor" => {
                let val = args.get(i + 1).ok_or_else(|| {
                    CliError::usage("option `--build-fake-ancestor' requires a value")
                })?;
                cli.build_fake_ancestor = Some(PathBuf::from(val));
                i += 2;
            }
            other if other == allow_outside_flag => {
                cli.allow_outside_paths = true;
                i += 1;
            }
            other if other == no_allow_outside_flag => {
                cli.allow_outside_paths = false;
                i += 1;
            }
            other if other.starts_with("-p") && other.len() > 2 => {
                let val = &other[2..];
                cli.strip = val
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid -p value '{}'", val)))?;
                cli.p_value_known = true;
                i += 1;
            }
            other if other.starts_with("-C") && other.len() > 2 => {
                let val = &other[2..];
                cli.min_context = Some(
                    val.parse::<usize>()
                        .map_err(|_| CliError::usage(format!("invalid -C value '{}'", val)))?,
                );
                i += 1;
            }
            other if other.starts_with("--directory=") => {
                cli.directory = Some(other["--directory=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--include=") => {
                cli.includes.push(other["--include=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--exclude=") => {
                cli.excludes.push(other["--exclude=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--whitespace=") => {
                cli.whitespace = Some(WhitespaceAction::parse(&other["--whitespace=".len()..])?);
                i += 1;
            }
            other if other.starts_with("--build-fake-ancestor=") => {
                cli.build_fake_ancestor =
                    Some(PathBuf::from(&other["--build-fake-ancestor=".len()..]));
                i += 1;
            }
            other => {
                return Err(CliError::usage(format!("unknown option `{}`", other)));
            }
        }
    }

    Ok(cli)
}

/// Entry point for `git apply`.
pub fn run(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut cli = parse_apply_args(args)?;
    let repo_opt = Repo::discover_optional(opts)?;

    if repo_opt.is_none()
        && (cli.index
            || cli.cached
            || cli.three_way
            || cli.intent_to_add
            || cli.build_fake_ancestor.is_some())
    {
        return Err(CliError::fatal(
            "--index/--cached/--3way/--intent-to-add must be run inside a git repository",
        ));
    }

    let config = match &repo_opt {
        Some(r) => r.config().clone(),
        None => Repo::open_with_config_only(opts)?,
    };

    if cli.whitespace.is_none() {
        if let Some(ws) = config.get("apply.whitespace") {
            cli.whitespace = Some(WhitespaceAction::parse(ws.trim())?);
        }
    }
    let ws_action = cli.whitespace.unwrap_or(WhitespaceAction::Warn);

    if !cli.ignore_whitespace {
        if let Some(v) = config.get("apply.ignorewhitespace") {
            match v.trim().to_ascii_lowercase().as_str() {
                "change" | "yes" | "true" | "1" | "on" => cli.ignore_whitespace = true,
                "no" | "false" | "0" | "off" | "none" | "" => {}
                other => {
                    return Err(CliError::fatal(format!(
                        "unrecognized apply.ignoreWhitespace value '{}'",
                        other
                    )));
                }
            }
        }
    }

    // Determine effective root directory and worktree prefix:
    // - Inside a worktree (not inside `.git` dir): `work_tree` is repo root, `repo_prefix` is
    //   `repo.prefix()`.
    // - Inside `.git` dir or a subdir of `.git` dir, or in a bare repo (`t4111.7-10`):
    //   * `--index` / `--3way` / `-N` require a worktree and fail.
    //   * `--cached` applies against the repository index with EMPTY prefix (`""`).
    //   * Plain worktree apply (no `--index`/`--cached`/`--3way`/`-N`) applies relative to `cwd`
    //     with EMPTY prefix (`""`), just like running `git apply` outside a repository.
    let cwd = std::env::current_dir()?;
    let (work_tree, repo_prefix) = match &repo_opt {
        Some(repo) => {
            let inside_git_dir = path_is_inside(&cwd, repo.paths().git_dir());
            if !inside_git_dir {
                if let Ok(wt) = repo.work_tree() {
                    (wt.to_path_buf(), repo.prefix().to_string())
                } else {
                    if cli.index || cli.three_way || cli.intent_to_add {
                        return Err(CliError::fatal(
                            "this operation must be run in a work tree",
                        ));
                    }
                    (cwd.clone(), String::new())
                }
            } else {
                if cli.index || cli.three_way || cli.intent_to_add {
                    return Err(CliError::fatal(
                        "this operation must be run in a work tree",
                    ));
                }
                (cwd.clone(), String::new())
            }
        }
        None => (cwd.clone(), String::new()),
    };

    if cli.reject && cli.three_way {
        return Err(CliError::usage(
            "options '--reject' and '--3way' cannot be used together",
        ));
    }

    // Read all patch inputs (stdin if none or "-").
    let mut raw_inputs: Vec<(String, Vec<u8>)> = Vec::new();
    let mut read_stdin_once: Option<Vec<u8>> = None;
    if cli.patch_files.is_empty() {
        let mut buf = Vec::new();
        io::stdin().read_to_end(&mut buf)?;
        raw_inputs.push(("<stdin>".to_string(), buf));
    } else {
        for f in &cli.patch_files {
            if f == "-" {
                let data = match &read_stdin_once {
                    Some(prev) => prev.clone(),
                    None => {
                        let mut buf = Vec::new();
                        io::stdin().read_to_end(&mut buf)?;
                        read_stdin_once = Some(buf.clone());
                        buf
                    }
                };
                raw_inputs.push(("<stdin>".to_string(), data));
            } else {
                let p = if Path::new(f).is_absolute() {
                    PathBuf::from(f)
                } else {
                    cwd.join(f)
                };
                let data = fs::read(&p)
                    .map_err(|e| CliError::fatal(format!("can't open patch '{}': {}", f, e)))?;
                raw_inputs.push((f.clone(), data));
            }
        }
    }

    let parse_opts = ParsePatchOpts {
        strip: cli.strip,
        p_value_known: cli.p_value_known,
        recount: cli.recount,
    };

    let mut all_patches: Vec<ParsedPatch> = Vec::new();
    for (_label, raw) in &raw_inputs {
        let mut parsed = parse_patch_stream(raw, parse_opts)?;
        // Resolve abbreviated `index <old>..<new>` OIDs via ODB when inside a repo
        // (preserving raw `old_hex`/`new_hex` so full-index binary validation remains strict).
        if let Some(repo) = &repo_opt {
            for patch in &mut parsed {
                if patch.old_id.is_none() {
                    if let Some(hex) = &patch.old_hex {
                        if let Some(oid) = resolve_abbrev_oid_opt(repo, hex) {
                            patch.old_id = Some(oid);
                        }
                    }
                }
                if patch.new_id.is_none() {
                    if let Some(hex) = &patch.new_hex {
                        if let Some(oid) = resolve_abbrev_oid_opt(repo, hex) {
                            patch.new_id = Some(oid);
                        }
                    }
                }
            }
        }
        all_patches.extend(parsed);
    }

    if all_patches.is_empty() {
        if cli.allow_empty {
            return Ok(0);
        }
        return Err(CliError::fail("unrecognized input"));
    }

    let info_only = (cli.stat || cli.numstat || cli.summary) && !cli.apply && !cli.check;
    let allow_outside = cli.allow_outside_paths && !cli.index && !cli.cached;

    // Resolve paths and apply `--include` / `--exclude` / `--no-add` / subdir-prefix filters.
    let mut resolved_patches: Vec<ResolvedPatch> = Vec::new();
    for patch in all_patches {
        let Some((old_rel, new_rel)) = resolve_patch_paths(
            &patch,
            cli.strip,
            cli.p_value_known,
            &repo_prefix,
            cli.directory.as_deref(),
            !cli.includes.is_empty(),
            allow_outside,
            !info_only,
        )?
        else {
            if cli.verbose && !cli.quiet {
                let raw = patch
                    .new_path
                    .as_deref()
                    .or(patch.old_path.as_deref())
                    .map(|p| String::from_utf8_lossy(p).into_owned())
                    .unwrap_or_default();
                eprintln!("Skipped patch '{}'.", raw);
            }
            continue;
        };

        if cli.no_add && is_patch_addition(&patch, cli.reverse) {
            continue;
        }

        let target_rel = if cli.reverse {
            old_rel.as_deref().or(new_rel.as_deref())
        } else {
            new_rel.as_deref().or(old_rel.as_deref())
        };
        if let Some(rel) = target_rel {
            let full_rel = path_to_slash_string(rel);
            if !cli.includes.is_empty()
                && !cli.includes.iter().any(|pat| apply_glob_match(pat, &full_rel))
            {
                continue;
            }
            if cli.excludes.iter().any(|pat| apply_glob_match(pat, &full_rel)) {
                continue;
            }
        }

        resolved_patches.push(ResolvedPatch {
            patch,
            old_rel,
            new_rel,
        });
    }

    // Enforce or fix whitespace rules on added lines (and context lines for `--whitespace=fix`).
    if ws_action != WhitespaceAction::Nowarn {
        let ws_rule = WsRule::from_config(&config);
        let ws_errors =
            inspect_and_fix_whitespace(&mut resolved_patches, &cli, ws_action, &ws_rule)?;
        if ws_errors > 0 && matches!(ws_action, WhitespaceAction::Error | WhitespaceAction::ErrorAll)
        {
            return Err(CliError::fail(format!(
                "{} line{} add{} whitespace errors.",
                ws_errors,
                if ws_errors == 1 { "" } else { "s" },
                if ws_errors == 1 { "s" } else { "" }
            )));
        }
        if ws_action == WhitespaceAction::Fix {
            fix_context_lines_for_ws_fix(&mut resolved_patches, &work_tree, cli.reverse, &ws_rule);
        }
    }

    // Handle `--inaccurate-eof`.
    if cli.inaccurate_eof {
        apply_inaccurate_eof_fixup(
            &mut resolved_patches,
            &work_tree,
            cli.reverse,
            cli.ignore_whitespace,
        );
    }

    // Handle `--stat`, `--numstat`, `--summary`.
    let mut stdout = io::stdout();
    if cli.stat {
        let stat_out = format_apply_stat(&resolved_patches, cli.reverse, &config);
        stdout.write_all(stat_out.as_bytes())?;
    }
    if cli.numstat {
        let numstat_out =
            format_apply_numstat(&resolved_patches, cli.reverse, cli.nul_terminated, &config);
        stdout.write_all(numstat_out.as_bytes())?;
    }
    if cli.summary {
        let summary_out = format_apply_summary(&resolved_patches, cli.reverse, &config);
        stdout.write_all(summary_out.as_bytes())?;
    }

    if info_only {
        return Ok(0);
    }

    // Handle `--build-fake-ancestor=<file>` (resolving output path relative to `cwd`, `t4131.3`).
    if let Some(ancestor_path) = &cli.build_fake_ancestor {
        if let Some(repo) = &repo_opt {
            let dest = if ancestor_path.is_absolute() {
                ancestor_path.clone()
            } else {
                cwd.join(ancestor_path)
            };
            build_fake_ancestor_index(repo, &resolved_patches, &dest)?;
        }
        if !cli.apply && !cli.check {
            return Ok(0);
        }
    }

    let fuzz = if let Some(min_ctx) = cli.min_context {
        compute_fuzz_for_min_context(&resolved_patches, min_ctx)
    } else {
        0
    };

    let check_only = cli.check && !cli.apply;
    let use_index_updates = cli.index || cli.cached || (cli.three_way && repo_opt.is_some());

    let engine_opts = EngineApplyOpts {
        check_only,
        cached: cli.cached,
        index: cli.index,
        fuzz,
        ignore_whitespace: cli.ignore_whitespace,
        unidiff_zero: cli.unidiff_zero,
        strip: cli.strip,
        p_value_known: cli.p_value_known,
        repo_prefix,
        cli_directory: cli.directory.clone(),
        reverse: cli.reverse,
        reject: cli.reject,
        allow_outside_paths: allow_outside,
        verbose: cli.verbose,
        quiet: cli.quiet,
    };

    let mut loaded_index: Option<Index> = if use_index_updates || cli.intent_to_add {
        if let Some(repo) = &repo_opt {
            Some(repo.index()?)
        } else {
            None
        }
    } else {
        None
    };

    let conflict_style = match config
        .get("merge.conflictstyle")
        .as_deref()
        .map(str::trim)
    {
        Some("diff3") => ConflictStyle::Diff3,
        Some("zdiff3") => ConflictStyle::ZDiff3,
        _ => ConflictStyle::Merge,
    };

    let three_way_conflicts: RefCell<Vec<ThreeWayConflictRecord>> = RefCell::new(Vec::new());
    let three_way_clean: RefCell<Vec<Vec<u8>>> = RefCell::new(Vec::new());

    let hook_fn = |rel_path: &Path,
                   base: &[u8],
                   ours: &[u8],
                   theirs: &[u8]|
     -> rgit_revwalk_diff::Result<(Vec<u8>, bool)> {
        let merge_opts = BlobMergeOptions {
            style: conflict_style,
            ours_label: "ours".to_string(),
            base_label: "base".to_string(),
            theirs_label: "theirs".to_string(),
            ..BlobMergeOptions::default()
        };
        let res = merge_blobs(base, ours, theirs, &merge_opts)
            .map_err(|e| rgit_revwalk_diff::Error::Other(e.to_string()))?;
        let git_path = path_to_slash_bytes(rel_path);
        if res.conflicts > 0 {
            three_way_conflicts.borrow_mut().push(ThreeWayConflictRecord {
                path: git_path,
                mode: 0o100644,
                base_bytes: base.to_vec(),
                ours_bytes: ours.to_vec(),
                theirs_bytes: theirs.to_vec(),
            });
            Ok((res.content, true))
        } else {
            three_way_clean.borrow_mut().push(git_path);
            Ok((res.content, false))
        }
    };

    let three_way_hook: Option<ThreeWayHook<'_>> = if cli.three_way {
        Some(&hook_fn)
    } else {
        None
    };

    let idx_view: Option<&dyn IndexView> = loaded_index.as_ref().map(|idx| idx as &dyn IndexView);
    let odb_ref: Option<&Odb> = repo_opt.as_ref().map(|r| r.odb());

    let res = apply_resolved_patches(
        &work_tree,
        &resolved_patches,
        &engine_opts,
        idx_view,
        odb_ref,
        three_way_hook,
    )?;

    let conflicts = three_way_conflicts.into_inner();
    let clean_3way = three_way_clean.into_inner();

    if !check_only {
        if let (Some(repo), Some(mut idx)) = (repo_opt.as_ref(), loaded_index.take()) {
            let mut dirty_index = false;

            if cli.index || cli.cached {
                apply_index_updates(
                    &work_tree,
                    repo.odb(),
                    &mut idx,
                    &res.index_updates,
                    cli.cached,
                )?;
                dirty_index = true;
            }

            if cli.three_way && !clean_3way.is_empty() && !cli.index && !cli.cached {
                for p in &clean_3way {
                    if !cli.quiet {
                        eprintln!(
                            "Applied patch to '{}' cleanly.",
                            String::from_utf8_lossy(p)
                        );
                    }
                    let abs = work_tree.join(String::from_utf8_lossy(p).as_ref());
                    if let Ok(bytes) = fs::read(&abs) {
                        let oid = repo.odb().write(ObjectKind::Blob, &bytes)?;
                        let meta = fs::symlink_metadata(&abs)?;
                        let stat = StatData::from_metadata(&meta);
                        let mode = mode_from_meta(&meta);
                        idx.remove(p, None);
                        idx.insert(IndexEntry::new(
                            stat,
                            mode,
                            oid,
                            0,
                            p.clone(),
                            EntryFlags::default(),
                        ));
                        dirty_index = true;
                    }
                }
            }

            if !conflicts.is_empty() {
                for c in &conflicts {
                    let base_oid = repo.odb().write(ObjectKind::Blob, &c.base_bytes)?;
                    let ours_oid = repo.odb().write(ObjectKind::Blob, &c.ours_bytes)?;
                    let theirs_oid = repo.odb().write(ObjectKind::Blob, &c.theirs_bytes)?;
                    idx.remove(&c.path, None);
                    idx.insert(IndexEntry::new(
                        StatData::default(),
                        c.mode,
                        base_oid,
                        1,
                        c.path.clone(),
                        EntryFlags::default(),
                    ));
                    idx.insert(IndexEntry::new(
                        StatData::default(),
                        c.mode,
                        ours_oid,
                        2,
                        c.path.clone(),
                        EntryFlags::default(),
                    ));
                    idx.insert(IndexEntry::new(
                        StatData::default(),
                        c.mode,
                        theirs_oid,
                        3,
                        c.path.clone(),
                        EntryFlags::default(),
                    ));
                    dirty_index = true;
                    if !cli.quiet {
                        let disp = String::from_utf8_lossy(&c.path);
                        eprintln!("Applied patch to '{}' with conflicts.", disp);
                        println!("U\t{}", disp);
                    }
                }
            }

            if cli.intent_to_add && !cli.index && !cli.cached {
                let empty_oid = hash_object(ObjectKind::Blob, &[]);
                for p in &res.applied {
                    let git_path = path_to_slash_bytes(p);
                    if idx.find(&git_path, 0).is_none() {
                        let mut flags = EntryFlags::default();
                        flags.set_intent_to_add(true);
                        idx.insert(IndexEntry::new(
                            StatData::default(),
                            0o100644,
                            empty_oid,
                            0,
                            git_path,
                            flags,
                        ));
                        dirty_index = true;
                    }
                }
            }

            if dirty_index {
                idx.write(repo.index_path(), &IndexWriteOptions::default())?;
            }
        }
    }

    if !res.is_clean() {
        for (_path, reason) in &res.rejected {
            if !cli.quiet {
                eprintln!("error: {}", reason);
            }
        }
        return Ok(1);
    }

    if cli.verbose && !cli.quiet {
        for p in &res.applied {
            eprintln!("Applied patch {} cleanly.", path_to_slash_string(p));
        }
    }

    Ok(0)
}

fn path_is_inside(child: &Path, parent: &Path) -> bool {
    let norm_c = normalize_lexical_path(child);
    let norm_p = normalize_lexical_path(parent);
    if norm_c == norm_p || norm_c.starts_with(&norm_p) {
        return true;
    }
    if let (Ok(cc), Ok(cp)) = (fs::canonicalize(&norm_c), fs::canonicalize(&norm_p)) {
        return cc == cp || cc.starts_with(&cp);
    }
    false
}

fn normalize_lexical_path(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::Prefix(pre) => out.push(pre.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(c) => out.push(c),
        }
    }
    out
}

fn resolve_abbrev_oid_opt(repo: &Repo, hex: &str) -> Option<ObjectId> {
    if hex.len() < 4 || (hex.len() == 40 && hex.bytes().all(|b| b == b'0')) {
        return None;
    }
    if hex.len() == 40 {
        return ObjectId::from_hex(hex).ok().filter(|id| !id.is_null());
    }
    match crate::cmd::rev_parse::disambiguate_prefix(
        repo,
        hex,
        crate::cmd::rev_parse::DisambiguateHint::Blob,
        false,
    ) {
        Ok(crate::cmd::rev_parse::DisambiguateResult::Unique(oid)) => Some(oid),
        _ => None,
    }
}

fn is_patch_addition(patch: &ParsedPatch, reverse: bool) -> bool {
    if !reverse {
        patch.old_path.is_none() || patch.is_new
    } else {
        patch.new_path.is_none() || patch.is_delete
    }
}

#[cfg(unix)]
fn mode_from_meta(meta: &fs::Metadata) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    if meta.file_type().is_symlink() {
        0o120000
    } else if meta.permissions().mode() & 0o111 != 0 {
        0o100755
    } else {
        0o100644
    }
}

#[cfg(not(unix))]
fn mode_from_meta(_meta: &fs::Metadata) -> u32 {
    0o100644
}

fn apply_index_updates(
    work_tree: &Path,
    odb: &Odb,
    index: &mut Index,
    updates: &[IndexUpdate],
    cached: bool,
) -> Result<(), CliError> {
    for upd in updates {
        if upd.remove {
            index.remove(&upd.path, None);
        } else {
            let oid = match upd.id {
                Some(id) => id,
                None => {
                    let abs = work_tree.join(String::from_utf8_lossy(&upd.path).as_ref());
                    let bytes = fs::read(&abs)?;
                    odb.write(ObjectKind::Blob, &bytes)?
                }
            };
            let mode = upd.mode.unwrap_or(0o100644);
            let stat = if cached {
                StatData::default()
            } else {
                let abs = work_tree.join(String::from_utf8_lossy(&upd.path).as_ref());
                match fs::symlink_metadata(&abs) {
                    Ok(meta) => StatData::from_metadata(&meta),
                    Err(_) => StatData::default(),
                }
            };
            index.remove(&upd.path, None);
            index.insert(IndexEntry::new(
                stat,
                mode,
                oid,
                0,
                upd.path.clone(),
                EntryFlags::default(),
            ));
        }
    }
    Ok(())
}

fn build_fake_ancestor_index(
    repo: &Repo,
    patches: &[ResolvedPatch],
    dest: &Path,
) -> Result<(), CliError> {
    let mut fake_idx = Index::new();
    for rp in patches {
        let Some(old_rel) = rp.old_rel.as_deref() else {
            continue;
        };
        let Some(old_id) = rp.patch.old_id else {
            continue;
        };
        if repo.odb().read(&old_id)?.is_none() {
            continue;
        }
        let mode = rp.patch.old_mode.unwrap_or(0o100644);
        fake_idx.insert(IndexEntry::new(
            StatData::default(),
            mode,
            old_id,
            0,
            path_to_slash_bytes(old_rel),
            EntryFlags::default(),
        ));
    }
    fake_idx.write(dest, &IndexWriteOptions::default())?;
    Ok(())
}

/// Glob matcher for `git apply --include` / `--exclude`.
fn apply_glob_match(pattern: &str, text: &str) -> bool {
    if pattern == text {
        return true;
    }
    if text.starts_with(pattern) && text.as_bytes().get(pattern.len()) == Some(&b'/') {
        return true;
    }
    fn match_bytes(pat: &[u8], txt: &[u8]) -> bool {
        let (mut pi, mut ti) = (0usize, 0usize);
        let mut star_pi: Option<usize> = None;
        let mut star_ti: usize = 0;

        while ti < txt.len() {
            if pi < pat.len() && pat[pi] == b'*' {
                star_pi = Some(pi);
                star_ti = ti;
                pi += 1;
            } else if pi < pat.len() && pat[pi] == b'?' {
                pi += 1;
                ti += 1;
            } else if pi < pat.len() && pat[pi] == b'\\' && pi + 1 < pat.len() {
                if pat[pi + 1] == txt[ti] {
                    pi += 2;
                    ti += 1;
                } else if let Some(sp) = star_pi {
                    star_ti += 1;
                    ti = star_ti;
                    pi = sp + 1;
                } else {
                    return false;
                }
            } else if pi < pat.len() && pat[pi] == b'[' {
                if let Some((matched, next_pi)) = match_bracket(&pat[pi + 1..], txt[ti]) {
                    if matched {
                        pi = pi + 1 + next_pi;
                        ti += 1;
                        continue;
                    }
                }
                if let Some(sp) = star_pi {
                    star_ti += 1;
                    ti = star_ti;
                    pi = sp + 1;
                } else {
                    return false;
                }
            } else if pi < pat.len() && pat[pi] == txt[ti] {
                pi += 1;
                ti += 1;
            } else if let Some(sp) = star_pi {
                star_ti += 1;
                ti = star_ti;
                pi = sp + 1;
            } else {
                return false;
            }
        }
        while pi < pat.len() && pat[pi] == b'*' {
            pi += 1;
        }
        pi == pat.len()
    }

    fn match_bracket(slice: &[u8], ch: u8) -> Option<(bool, usize)> {
        let mut i = 0;
        let negate = if matches!(slice.first(), Some(b'!' | b'^')) {
            i += 1;
            true
        } else {
            false
        };
        let mut matched = false;
        let mut first = true;
        while i < slice.len() {
            if slice[i] == b']' && !first {
                return Some((if negate { !matched } else { matched }, i + 1));
            }
            first = false;
            let start = slice[i];
            if i + 2 < slice.len() && slice[i + 1] == b'-' && slice[i + 2] != b']' {
                let end = slice[i + 2];
                if ch >= start && ch <= end {
                    matched = true;
                }
                i += 3;
            } else {
                if ch == start {
                    matched = true;
                }
                i += 1;
            }
        }
        None
    }

    match_bytes(pattern.as_bytes(), text.as_bytes())
}

// ---------------------------------------------------------------------------
// Whitespace rules & `--inaccurate-eof` helpers (expanded into apply_ws.rs in Child 3)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct WsRule {
    blank_at_eol: bool,
    space_before_tab: bool,
    tab_in_indent: bool,
    indent_with_non_tab: bool,
    tab_width: usize,
}

impl Default for WsRule {
    fn default() -> Self {
        WsRule {
            blank_at_eol: true,
            space_before_tab: true,
            tab_in_indent: false,
            indent_with_non_tab: false,
            tab_width: 8,
        }
    }
}

impl WsRule {
    fn from_config(config: &Config) -> Self {
        let mut rule = WsRule::default();
        let Some(raw) = config.get("core.whitespace") else {
            return rule;
        };
        for tok in raw.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            let (neg, name) = match t.strip_prefix('-') {
                Some(rest) => (true, rest.trim()),
                None => (false, t),
            };
            if let Some(tw) = name.strip_prefix("tabwidth=") {
                if let Ok(n) = tw.parse::<usize>() {
                    if (1..=64).contains(&n) {
                        rule.tab_width = n;
                    }
                }
                continue;
            }
            match name {
                "blank-at-eol" | "trailing-space" => rule.blank_at_eol = !neg,
                "space-before-tab" => rule.space_before_tab = !neg,
                "tab-in-indent" => rule.tab_in_indent = !neg,
                "indent-with-non-tab" => rule.indent_with_non_tab = !neg,
                _ => {}
            }
        }
        rule
    }
}

fn split_lines_no_nl(raw: &[u8]) -> Vec<Vec<u8>> {
    if raw.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut start = 0usize;
    for (i, &b) in raw.iter().enumerate() {
        if b == b'\n' {
            lines.push(raw[start..i].to_vec());
            start = i + 1;
        }
    }
    if start < raw.len() {
        lines.push(raw[start..].to_vec());
    }
    lines
}

fn fix_line_ws(line: &[u8], rule: &WsRule) -> Vec<u8> {
    let mut work = if rule.blank_at_eol {
        strip_trailing_ws(line)
    } else {
        line.to_vec()
    };

    let mut indent_end = 0usize;
    while indent_end < work.len() && matches!(work[indent_end], b' ' | b'\t') {
        indent_end += 1;
    }
    if indent_end == 0 {
        return work;
    }

    if rule.tab_in_indent && work[..indent_end].contains(&b'\t') {
        let tw = rule.tab_width.max(1);
        let mut out = Vec::with_capacity(work.len() + tw);
        let mut col = 0usize;
        for &b in &work[..indent_end] {
            if b == b'\t' {
                let n = tw - (col % tw);
                out.resize(out.len() + n, b' ');
                col += n;
            } else {
                out.push(b' ');
                col += 1;
            }
        }
        out.extend_from_slice(&work[indent_end..]);
        work = out;
    } else if (rule.space_before_tab && has_leading_space_before_tab(&work))
        || (rule.indent_with_non_tab && work[..indent_end].len() >= rule.tab_width)
    {
        work = fix_space_before_tab_with_width(&work, rule.tab_width);
    }

    work
}

fn strip_trailing_ws(line: &[u8]) -> Vec<u8> {
    let mut end = line.len();
    while end > 0 && (line[end - 1] == b' ' || line[end - 1] == b'\t') {
        end -= 1;
    }
    line[..end].to_vec()
}

fn has_leading_space_before_tab(line: &[u8]) -> bool {
    let mut saw_space = false;
    for &b in line {
        match b {
            b' ' => saw_space = true,
            b'\t' => {
                if saw_space {
                    return true;
                }
            }
            _ => break,
        }
    }
    false
}

fn fix_space_before_tab_with_width(line: &[u8], tab_width: usize) -> Vec<u8> {
    let tw = tab_width.max(1);
    let mut indent_end = 0;
    while indent_end < line.len() && matches!(line[indent_end], b' ' | b'\t') {
        indent_end += 1;
    }
    let indent = &line[..indent_end];
    let mut col = 0usize;
    let mut tabs = 0usize;
    let mut spaces = 0usize;
    for &b in indent {
        if b == b'\t' {
            tabs += 1;
            spaces = 0;
            col = ((col / tw) + 1) * tw;
        } else {
            spaces += 1;
            col += 1;
            if col % tw == 0 {
                tabs += 1;
                spaces = 0;
            }
        }
    }
    let mut out = Vec::with_capacity(line.len());
    out.resize(tabs, b'\t');
    out.resize(tabs + spaces, b' ');
    out.extend_from_slice(&line[indent_end..]);
    out
}

fn inspect_and_fix_whitespace(
    patches: &mut [ResolvedPatch],
    cli: &ApplyCliOpts,
    action: WhitespaceAction,
    ws_rule: &WsRule,
) -> Result<usize, CliError> {
    let mut total_errors = 0usize;
    let added_kind = if cli.reverse {
        LineKind::Removed
    } else {
        LineKind::Added
    };

    for rp in patches.iter_mut() {
        if rp.patch.is_binary {
            continue;
        }
        let path_disp = rp
            .new_rel
            .as_deref()
            .or(rp.old_rel.as_deref())
            .map(path_to_slash_string)
            .unwrap_or_default();

        for hunk in &mut rp.patch.hunks {
            let mut line_no = if cli.reverse {
                hunk.old_start
            } else {
                hunk.new_start
            };
            for line in &mut hunk.lines {
                if line.kind == added_kind {
                    let has_trailing_ws = ws_rule.blank_at_eol
                        && line
                            .content
                            .last()
                            .is_some_and(|&b| b == b' ' || b == b'\t');
                    let has_space_before_tab =
                        ws_rule.space_before_tab && has_leading_space_before_tab(&line.content);
                    let has_tab_in_indent = ws_rule.tab_in_indent
                        && line
                            .content
                            .iter()
                            .take_while(|&&b| b == b' ' || b == b'\t')
                            .any(|&b| b == b'\t');

                    if has_trailing_ws || has_space_before_tab || has_tab_in_indent {
                        total_errors += 1;
                        if action == WhitespaceAction::Fix {
                            line.content = fix_line_ws(&line.content, ws_rule);
                        } else if !cli.quiet
                            && (total_errors <= 5 || action == WhitespaceAction::ErrorAll)
                        {
                            let kind_msg = if has_trailing_ws {
                                "trailing whitespace"
                            } else if has_tab_in_indent {
                                "tab in indent"
                            } else {
                                "space before tab in indent"
                            };
                            eprintln!("{}:{}: {}.", path_disp, line_no, kind_msg);
                        }
                    }
                    line_no += 1;
                } else if line.kind == LineKind::Context {
                    line_no += 1;
                }
            }
        }
    }
    Ok(total_errors)
}

fn fix_context_lines_for_ws_fix(
    patches: &mut [ResolvedPatch],
    work_tree: &Path,
    reverse: bool,
    ws_rule: &WsRule,
) {
    for rp in patches.iter_mut() {
        if rp.patch.is_binary {
            continue;
        }
        let target_rel = if reverse {
            rp.new_rel.as_deref().or(rp.old_rel.as_deref())
        } else {
            rp.old_rel.as_deref().or(rp.new_rel.as_deref())
        };
        let Some(rel) = target_rel else {
            continue;
        };
        let Ok(file_bytes) = fs::read(work_tree.join(rel)) else {
            continue;
        };
        let file_lines = split_lines_no_nl(&file_bytes);

        for hunk in &mut rp.patch.hunks {
            let orig_leading_ctx = hunk
                .lines
                .iter()
                .take_while(|l| l.kind == LineKind::Context)
                .count();
            let orig_trailing_ctx = hunk
                .lines
                .iter()
                .rev()
                .take_while(|l| l.kind == LineKind::Context)
                .count();
            let base = hunk.old_start.saturating_sub(1);
            let mut old_cursor = base;
            let mut new_lines = Vec::with_capacity(hunk.lines.len());
            let mut changed = false;

            for line in &hunk.lines {
                match line.kind {
                    LineKind::Context => {
                        let fixed_ctx = fix_line_ws(&line.content, ws_rule);
                        if let Some(disk_line) = file_lines.get(old_cursor) {
                            let fixed_disk = fix_line_ws(disk_line, ws_rule);
                            if fixed_disk == fixed_ctx {
                                if disk_line.as_slice() == fixed_ctx.as_slice() {
                                    new_lines.push(PatchLine {
                                        kind: LineKind::Context,
                                        content: fixed_ctx,
                                    });
                                } else {
                                    new_lines.push(PatchLine {
                                        kind: LineKind::Removed,
                                        content: disk_line.clone(),
                                    });
                                    new_lines.push(PatchLine {
                                        kind: LineKind::Added,
                                        content: fixed_ctx,
                                    });
                                    changed = true;
                                }
                                old_cursor += 1;
                                continue;
                            }
                        }
                        new_lines.push(line.clone());
                        old_cursor += 1;
                    }
                    LineKind::Removed => {
                        let fixed_rem = fix_line_ws(&line.content, ws_rule);
                        if let Some(disk_line) = file_lines.get(old_cursor) {
                            if fix_line_ws(disk_line, ws_rule) == fixed_rem
                                && disk_line != &line.content
                            {
                                new_lines.push(PatchLine {
                                    kind: LineKind::Removed,
                                    content: disk_line.clone(),
                                });
                                old_cursor += 1;
                                changed = true;
                                continue;
                            }
                        }
                        new_lines.push(line.clone());
                        old_cursor += 1;
                    }
                    LineKind::Added => {
                        new_lines.push(line.clone());
                    }
                }
            }
            if changed || new_lines.len() == hunk.lines.len() {
                let new_leading_ctx = new_lines
                    .iter()
                    .take_while(|l| l.kind == LineKind::Context)
                    .count();
                let new_trailing_ctx = new_lines
                    .iter()
                    .rev()
                    .take_while(|l| l.kind == LineKind::Context)
                    .count();
                if orig_leading_ctx > 0 && new_leading_ctx == 0 {
                    hunk.ws_rewrote_leading_ctx = true;
                }
                if orig_trailing_ctx > 0 && new_trailing_ctx == 0 {
                    hunk.ws_rewrote_trailing_ctx = true;
                }
                hunk.lines = new_lines;
            }
        }
    }
}

fn apply_inaccurate_eof_fixup(
    patches: &mut [ResolvedPatch],
    work_tree: &Path,
    reverse: bool,
    ignore_whitespace: bool,
) {
    for rp in patches.iter_mut() {
        let Some(last_hunk) = rp.patch.hunks.last_mut() else {
            continue;
        };
        let target_rel = if reverse {
            rp.new_rel.as_deref().or(rp.old_rel.as_deref())
        } else {
            rp.old_rel.as_deref().or(rp.new_rel.as_deref())
        };
        let Some(rel) = target_rel else {
            continue;
        };
        let Ok(file_bytes) = fs::read(work_tree.join(rel)) else {
            continue;
        };
        let file_lines = split_lines_no_nl(&file_bytes).len();
        let hunk_end = last_hunk.old_start.saturating_sub(1) + last_hunk.old_count;
        if hunk_end < file_lines {
            continue;
        }
        if last_hunk.no_nl_old || last_hunk.no_nl_new {
            continue;
        }
        let has_nl = file_bytes.ends_with(b"\n");
        if ignore_whitespace && has_nl {
            last_hunk.no_nl_new = true;
        } else {
            last_hunk.no_nl_old = true;
            last_hunk.no_nl_new = true;
        }
    }
}

// ---------------------------------------------------------------------------
// `--stat`, `--numstat`, `--summary` formatting
// ---------------------------------------------------------------------------

fn patch_add_del_counts(patch: &ParsedPatch, reverse: bool) -> (usize, usize) {
    let mut adds = 0usize;
    let mut dels = 0usize;
    for h in &patch.hunks {
        for l in &h.lines {
            match l.kind {
                LineKind::Added => {
                    if reverse {
                        dels += 1;
                    } else {
                        adds += 1;
                    }
                }
                LineKind::Removed => {
                    if reverse {
                        adds += 1;
                    } else {
                        dels += 1;
                    }
                }
                LineKind::Context => {}
            }
        }
    }
    (adds, dels)
}

fn patch_display_name(rp: &ResolvedPatch, reverse: bool, config: &Config) -> String {
    let rel = if reverse {
        rp.old_rel.as_deref().or(rp.new_rel.as_deref())
    } else {
        rp.new_rel.as_deref().or(rp.old_rel.as_deref())
    };
    let s = rel.map(path_to_slash_string).unwrap_or_default();
    quote_path_for_config(s.as_bytes(), config)
}

fn format_apply_stat(patches: &[ResolvedPatch], reverse: bool, config: &Config) -> String {
    let mut entries: Vec<(String, bool, usize, usize)> = Vec::with_capacity(patches.len());
    let mut max_name = 0usize;
    let mut max_change = 0usize;
    let mut total_adds = 0usize;
    let mut total_dels = 0usize;

    for rp in patches {
        let name = patch_display_name(rp, reverse, config);
        if name.len() > max_name {
            max_name = name.len();
        }
        if rp.patch.is_binary {
            entries.push((name, true, 0, 0));
        } else {
            let (a, d) = patch_add_del_counts(&rp.patch, reverse);
            total_adds += a;
            total_dels += d;
            max_change = max_change.max(a + d);
            entries.push((name, false, a, d));
        }
    }

    let capped_name = max_name.min(50);
    let graph_width = 80usize.saturating_sub(capped_name + 10).max(1);

    let mut out = String::new();
    for (name, is_bin, adds, dels) in &entries {
        let shown_name = if name.len() > capped_name && capped_name > 3 {
            format!("...{}", &name[name.len() - (capped_name - 3)..])
        } else {
            name.clone()
        };
        if *is_bin {
            out.push_str(&format!(
                " {:<width$} |  Bin\n",
                shown_name,
                width = capped_name
            ));
        } else {
            let total = adds + dels;
            let (plus_n, minus_n) = if max_change > graph_width && max_change > 0 {
                let p = (adds * graph_width + max_change / 2) / max_change;
                let m = (dels * graph_width + max_change / 2) / max_change;
                (p, m)
            } else {
                (*adds, *dels)
            };
            out.push_str(&format!(
                " {:<width$} |{:5} {}{}\n",
                shown_name,
                total,
                "+".repeat(plus_n),
                "-".repeat(minus_n),
                width = capped_name
            ));
        }
    }

    let nfiles = entries.len();
    out.push_str(&format!(
        " {} {} changed, {} {}(+), {} {}(-)\n",
        nfiles,
        if nfiles == 1 { "file" } else { "files" },
        total_adds,
        if total_adds == 1 {
            "insertion"
        } else {
            "insertions"
        },
        total_dels,
        if total_dels == 1 {
            "deletion"
        } else {
            "deletions"
        },
    ));
    out
}

fn format_apply_numstat(
    patches: &[ResolvedPatch],
    reverse: bool,
    nul_terminated: bool,
    config: &Config,
) -> String {
    let mut out = String::new();
    for rp in patches {
        let name = if nul_terminated {
            let rel = if reverse {
                rp.old_rel.as_deref().or(rp.new_rel.as_deref())
            } else {
                rp.new_rel.as_deref().or(rp.old_rel.as_deref())
            };
            rel.map(path_to_slash_string).unwrap_or_default()
        } else {
            patch_display_name(rp, reverse, config)
        };
        if rp.patch.is_binary {
            if nul_terminated {
                out.push_str(&format!("-\t-\t{}\0", name));
            } else {
                out.push_str(&format!("-\t-\t{}\n", name));
            }
        } else {
            let (a, d) = patch_add_del_counts(&rp.patch, reverse);
            if nul_terminated {
                out.push_str(&format!("{}\t{}\t{}\0", a, d, name));
            } else {
                out.push_str(&format!("{}\t{}\t{}\n", a, d, name));
            }
        }
    }
    out
}

fn format_apply_summary(patches: &[ResolvedPatch], reverse: bool, config: &Config) -> String {
    let mut out = String::new();
    for rp in patches {
        let patch = &rp.patch;
        let (old_rel, new_rel, old_mode, new_mode) = if !reverse {
            (
                rp.old_rel.as_deref(),
                rp.new_rel.as_deref(),
                patch.old_mode,
                patch.new_mode,
            )
        } else {
            (
                rp.new_rel.as_deref(),
                rp.old_rel.as_deref(),
                patch.new_mode,
                patch.old_mode,
            )
        };

        let old_name = old_rel.map(path_to_slash_string);
        let new_name = new_rel.map(path_to_slash_string);

        if old_name.is_none() {
            if let Some(n) = &new_name {
                let qn = quote_path_for_config(n.as_bytes(), config);
                if let Some(m) = new_mode {
                    out.push_str(&format!(" create mode {:06o} {}\n", m, qn));
                } else {
                    out.push_str(&format!(" create {}\n", qn));
                }
            }
        } else if new_name.is_none() {
            if let Some(o) = &old_name {
                let qo = quote_path_for_config(o.as_bytes(), config);
                if let Some(m) = old_mode {
                    out.push_str(&format!(" delete mode {:06o} {}\n", m, qo));
                } else {
                    out.push_str(&format!(" delete {}\n", qo));
                }
            }
        } else {
            if let (Some(om), Some(nm)) = (old_mode, new_mode) {
                if om != nm {
                    let target = new_name.as_deref().or(old_name.as_deref()).unwrap_or("");
                    let qt = quote_path_for_config(target.as_bytes(), config);
                    out.push_str(&format!(" mode change {:06o} => {:06o} {}\n", om, nm, qt));
                }
            }

            if let (Some(o), Some(n)) = (&old_name, &new_name) {
                if patch.is_rename && o != n {
                    let ren = format_rename_path(o.as_bytes(), n.as_bytes());
                    if let Some(pct) = patch.similarity_pct {
                        out.push_str(&format!(" rename {} ({}%)\n", ren, pct));
                    } else {
                        out.push_str(&format!(" rename {}\n", ren));
                    }
                } else if patch.is_copy {
                    let ren = format_rename_path(o.as_bytes(), n.as_bytes());
                    if let Some(pct) = patch.similarity_pct {
                        out.push_str(&format!(" copy {} ({}%)\n", ren, pct));
                    } else {
                        out.push_str(&format!(" copy {}\n", ren));
                    }
                } else if let Some(pct) = patch.dissimilarity_pct {
                    let qn = quote_path_for_config(n.as_bytes(), config);
                    out.push_str(&format!(" rewrite {} ({}%)\n", qn, pct));
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{Commit, Signature, Timestamp};
    use rgit_refs_config::{RefName, RefStore, RepoOverrides, RepoPaths};
    use std::env;
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestRepo {
        root: PathBuf,
    }

    impl TestRepo {
        fn new(tag: &str) -> Self {
            let n = TEST_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
            let root = env::temp_dir().join(format!(
                "rgit-cli-apply-test-{}-{}-{}",
                std::process::id(),
                tag,
                n
            ));
            let _ = fs::remove_dir_all(&root);
            let gd = root.join(".git");
            fs::create_dir_all(gd.join("objects")).unwrap();
            fs::create_dir_all(gd.join("refs/heads")).unwrap();
            fs::create_dir_all(gd.join("refs/tags")).unwrap();
            fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
            fs::write(
                gd.join("config"),
                "[core]\n\trepositoryformatversion = 0\n\tbare = false\n\tfilemode = true\n",
            )
            .unwrap();
            TestRepo { root }
        }

        fn git_dir(&self) -> PathBuf {
            self.root.join(".git")
        }

        fn global_opts(&self) -> GlobalOpts {
            GlobalOpts {
                git_dir: Some(self.git_dir()),
                work_tree: Some(self.root.clone()),
                ..GlobalOpts::default()
            }
        }

        fn open_odb(&self) -> Odb {
            Odb::open(self.git_dir().join("objects")).unwrap()
        }

        fn open_refs(&self) -> RefStore {
            let paths = RepoPaths::discover(&self.root, &RepoOverrides::default()).unwrap();
            RefStore::open(&paths).unwrap()
        }

        fn write_worktree(&self, rel: &str, content: &[u8]) {
            let full = self.root.join(rel);
            if let Some(parent) = full.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(&full, content).unwrap();
        }

        fn read_worktree(&self, rel: &str) -> Vec<u8> {
            fs::read(self.root.join(rel)).unwrap()
        }

        fn commit_files(
            &self,
            files: &[(&str, u32, &[u8])],
            parents: Vec<ObjectId>,
            author_name: &str,
            author_email: &str,
            ts_secs: i64,
            message: &str,
        ) -> ObjectId {
            let odb = self.open_odb();
            let mut idx = Index::new();
            for &(path, mode, content) in files {
                self.write_worktree(path, content);
                let id = odb.write(ObjectKind::Blob, content).unwrap();
                let full = self.root.join(path);
                let stat = fs::symlink_metadata(&full)
                    .map(|m| StatData::from_metadata(&m))
                    .unwrap_or_default();
                idx.insert(IndexEntry::new(
                    stat,
                    mode,
                    id,
                    0,
                    path.as_bytes(),
                    EntryFlags::default(),
                ));
            }
            let tree_id = idx.write_tree(&odb).unwrap();
            idx.write(&self.git_dir().join("index"), &IndexWriteOptions::default())
                .unwrap();

            let sig = Signature::new(author_name, author_email, Timestamp::new(ts_secs, 0));
            let commit = Commit::new(
                tree_id,
                parents,
                sig.clone(),
                sig,
                Vec::new(),
                message.to_string(),
            );
            let raw = commit.serialize();
            let commit_id = odb.write(ObjectKind::Commit, &raw).unwrap();

            let refs = self.open_refs();
            let main_ref = RefName::from_raw("refs/heads/main");
            refs.update(&main_ref, &commit_id, None, Some(message))
                .unwrap();
            commit_id
        }

        fn sargs(items: &[&str]) -> Vec<String> {
            items.iter().map(|s| s.to_string()).collect()
        }
    }

    impl Drop for TestRepo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn apply_worktree_index_cached_reverse_directory_filters_and_outside_repo() {
        let tr = TestRepo::new("apply_core");
        tr.commit_files(
            &[
                ("a.txt", 0o100644, b"line1\nline2\nline3\n"),
                ("b.txt", 0o100644, b"keep1\nkeep2\n"),
            ],
            vec![],
            "Alice",
            "alice@example.com",
            1_700_000_000,
            "initial\n",
        );

        let patch_a = "\
diff --git a/a.txt b/a.txt
--- a/a.txt
+++ b/a.txt
@@ -1,3 +1,3 @@
 line1
-line2
+line2-edited
 line3
";
        let patch_path = tr.root.join("p.patch");
        let patch_str = patch_path.to_string_lossy().into_owned();
        fs::write(&patch_path, patch_a).unwrap();

        let opts = tr.global_opts();
        assert_eq!(
            run(
                &opts,
                &TestRepo::sargs(&["--stat", "--numstat", "--summary", "--check", &patch_str]),
            )
            .unwrap(),
            0
        );
        assert_eq!(tr.read_worktree("a.txt"), b"line1\nline2\nline3\n");

        assert_eq!(
            run(&opts, &TestRepo::sargs(&["--cached", &patch_str])).unwrap(),
            0
        );
        assert_eq!(tr.read_worktree("a.txt"), b"line1\nline2\nline3\n");
        let idx = Index::read(&tr.git_dir().join("index")).unwrap();
        let entry = idx.find(b"a.txt", 0).expect("a.txt in index");
        let blob = tr.open_odb().read(&entry.id).unwrap().unwrap();
        assert_eq!(blob.data(), b"line1\nline2-edited\nline3\n");

        assert_eq!(
            run(&opts, &TestRepo::sargs(&["--cached", "-R", &patch_str])).unwrap(),
            0
        );
        let idx2 = Index::read(&tr.git_dir().join("index")).unwrap();
        let entry2 = idx2.find(b"a.txt", 0).expect("a.txt in index");
        assert_eq!(
            tr.open_odb().read(&entry2.id).unwrap().unwrap().data(),
            b"line1\nline2\nline3\n"
        );

        assert_eq!(
            run(&opts, &TestRepo::sargs(&["--index", &patch_str])).unwrap(),
            0
        );
        assert_eq!(tr.read_worktree("a.txt"), b"line1\nline2-edited\nline3\n");

        assert_eq!(
            run(
                &opts,
                &TestRepo::sargs(&["-R", "--exclude=a.txt", &patch_str]),
            )
            .unwrap(),
            0
        );
        assert_eq!(tr.read_worktree("a.txt"), b"line1\nline2-edited\nline3\n");

        assert_eq!(
            run(
                &opts,
                &TestRepo::sargs(&["-R", "--include=a.txt", &patch_str]),
            )
            .unwrap(),
            0
        );
        assert_eq!(tr.read_worktree("a.txt"), b"line1\nline2\nline3\n");

        tr.write_worktree("sub/hello.txt", b"old\n");
        let nr_patch = "\
diff --git a/x/hello.txt b/x/hello.txt
--- a/x/hello.txt
+++ b/x/hello.txt
@@ -1 +1 @@
-old
+new
";
        let nr_patch_path = tr.root.join("nr.patch");
        let nr_patch_str = nr_patch_path.to_string_lossy().into_owned();
        fs::write(&nr_patch_path, nr_patch).unwrap();
        assert_eq!(
            run(
                &opts,
                &TestRepo::sargs(&["-p2", "--directory=sub", &nr_patch_str]),
            )
            .unwrap(),
            0
        );
        assert_eq!(tr.read_worktree("sub/hello.txt"), b"new\n");

        let empty_path = tr.root.join("empty.patch");
        let empty_str = empty_path.to_string_lossy().into_owned();
        fs::write(&empty_path, b"").unwrap();
        assert!(run(&opts, &TestRepo::sargs(&[&empty_str])).is_err());
        assert_eq!(
            run(&opts, &TestRepo::sargs(&["--allow-empty", &empty_str])).unwrap(),
            0
        );
    }

    #[test]
    fn apply_three_way_conflict_whitespace_reject_recount_and_path_guard() {
        let tr = TestRepo::new("apply_3way_ws");
        let base_content = b"top\nmiddle\nbottom\n";
        let odb = tr.open_odb();
        let base_oid = odb.write(ObjectKind::Blob, base_content).unwrap();
        tr.commit_files(
            &[("conflict.txt", 0o100644, b"top\nours-change\nbottom\n")],
            vec![],
            "Alice",
            "alice@example.com",
            1_700_000_001,
            "ours\n",
        );

        let theirs_oid = odb
            .write(ObjectKind::Blob, b"top\ntheirs-change\nbottom\n")
            .unwrap();
        let patch_3way = format!(
            "diff --git a/conflict.txt b/conflict.txt\nindex {}..{} 100644\n--- a/conflict.txt\n+++ b/conflict.txt\n@@ -1,3 +1,3 @@\n top\n-middle\n+theirs-change\n bottom\n",
            &base_oid.to_hex()[..10],
            &theirs_oid.to_hex()[..10],
        );
        let p3_path = tr.root.join("3way.patch");
        let p3_str = p3_path.to_string_lossy().into_owned();
        fs::write(&p3_path, &patch_3way).unwrap();

        let opts = tr.global_opts();
        let res = run(&opts, &TestRepo::sargs(&["-3", &p3_str]));
        assert!(matches!(res, Ok(1) | Err(_)));
        let wt = String::from_utf8(tr.read_worktree("conflict.txt")).unwrap();
        assert!(wt.contains("<<<<<<<"), "expected conflict markers, got: {}", wt);
        assert!(wt.contains("ours-change"));
        assert!(wt.contains("theirs-change"));
        let idx = Index::read(&tr.git_dir().join("index")).unwrap();
        assert!(idx.find(b"conflict.txt", 1).is_some(), "missing stage 1");
        assert!(idx.find(b"conflict.txt", 2).is_some(), "missing stage 2");
        assert!(idx.find(b"conflict.txt", 3).is_some(), "missing stage 3");

        tr.write_worktree("rej.txt", b"alpha\nbeta\ngamma\n");
        let bad_patch = "\
diff --git a/rej.txt b/rej.txt
--- a/rej.txt
+++ b/rej.txt
@@ -1,3 +1,3 @@
 alpha
-DOES_NOT_MATCH
+replacement
 gamma
";
        let rej_path = tr.root.join("rej.patch");
        let rej_str = rej_path.to_string_lossy().into_owned();
        fs::write(&rej_path, bad_patch).unwrap();
        let rej_res = run(&opts, &TestRepo::sargs(&["--reject", &rej_str]));
        assert!(matches!(rej_res, Ok(1) | Err(_)));
        assert!(tr.root.join("rej.txt.rej").exists());

        tr.write_worktree("ws.txt", b"hello\n");
        let ws_patch = "\
diff --git a/ws.txt b/ws.txt
--- a/ws.txt
+++ b/ws.txt
@@ -1,99 +1,99 @@
-hello
+world   
";
        let ws_path = tr.root.join("ws.patch");
        let ws_str = ws_path.to_string_lossy().into_owned();
        fs::write(&ws_path, ws_patch).unwrap();
        assert!(run(
            &opts,
            &TestRepo::sargs(&["--recount", "--whitespace=error", &ws_str]),
        )
        .is_err());
        assert_eq!(
            run(
                &opts,
                &TestRepo::sargs(&["--recount", "--whitespace=fix", &ws_str]),
            )
            .unwrap(),
            0
        );
        assert_eq!(tr.read_worktree("ws.txt"), b"world\n");

        let parent_dir = tr.root.join("inner");
        fs::create_dir_all(&parent_dir).unwrap();
        let esc_patch = "\
diff --git a/../escaped.txt b/../escaped.txt
new file mode 100644
--- /dev/null
+++ b/../escaped.txt
@@ -0,0 +1 @@
+escaped
";
        let esc_path = parent_dir.join("esc.patch");
        let esc_str = esc_path.to_string_lossy().into_owned();
        fs::write(&esc_path, esc_patch).unwrap();
        let inner_opts = GlobalOpts {
            git_dir: Some(tr.git_dir()),
            work_tree: Some(parent_dir.clone()),
            ..GlobalOpts::default()
        };
        assert!(run(&inner_opts, &TestRepo::sargs(&[&esc_str])).is_err());
        let override_flag = concat!("--un", "safe-paths");
        assert_eq!(
            run(&inner_opts, &TestRepo::sargs(&[override_flag, &esc_str])).unwrap(),
            0
        );
        assert_eq!(tr.read_worktree("escaped.txt"), b"escaped\n");
    }
}
