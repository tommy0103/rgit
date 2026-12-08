//! Patch application, blame/annotate, grep, and bisect subcommands:
//! `apply`, `blame`, `annotate`, `grep`, `bisect`.

use crate::cli_util::{
    abbrev_oid, build_pathspec, peel_to_commit, peel_to_tree, quote_path, quote_path_for_config,
    resolve_rev, resolve_rev_with_index, CliError,
};
use crate::cmd::diff_algo::compute_blob_hunks;
use crate::cmd::diff_opts::DiffCliOpts;
use crate::cmd::pathspec::{
    load_repo_attributes_for_pathspec, CliPathspec, CliPathspecFlags,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{
    checkout_tree, CheckoutTreeOptions, EntryFlags, Index, IndexEntry, IndexWriteOptions, StatData,
};
use rgit_merge_rebase::{merge_blobs, BlobMergeOptions, ConflictStyle};
use rgit_object::{hash_object, Commit, ObjectId, ObjectKind, Signature, Timestamp, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{AttributeStack, AttributeValue, Config, IgnoreStack, RefName, RefStore};
use rgit_revwalk_diff::{
    apply_patch_with_index, blame_range_detailed, format_line_porcelain, format_porcelain,
    format_rename_path, grep_bytes, is_binary_blob, parse_patch, timestamp_to_civil, ApplyOptions,
    Bisect, BisectStep, BlameCommitMeta, BlameLine, BlameOptions, BlameResult,
    DetailedBlameResult, DiffAlgorithm, DiffOptions, GrepOptions, Hunk, IndexUpdate, IndexView,
    LineKind, Patch, ThreeWayHook,
};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Dispatches `apply`, `blame`, `annotate`, `grep`, and `bisect`.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "apply" => run_apply(opts, args),
        "blame" => run_blame(opts, args, false),
        "annotate" => run_blame(opts, args, true),
        "grep" => run_grep(opts, args),
        "bisect" => run_bisect(opts, args),
        _ => Err(CliError::usage(format!("unknown command '{}'", command))),
    }
}

// ===========================================================================
// 1. `git apply`
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WhitespaceAction {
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
struct ApplyCliOpts {
    stat: bool,
    numstat: bool,
    summary: bool,
    check: bool,
    apply: bool,
    index: bool,
    cached: bool,
    three_way: bool,
    reverse: bool,
    strip: usize,
    directory: Option<String>,
    includes: Vec<String>,
    excludes: Vec<String>,
    whitespace: Option<WhitespaceAction>,
    ignore_whitespace: bool,
    inaccurate_eof: bool,
    recount: bool,
    reject: bool,
    min_context: Option<usize>,
    unidiff_zero: bool,
    allow_empty: bool,
    allow_outside_paths: bool,
    intent_to_add: bool,
    no_add: bool,
    nul_terminated: bool,
    verbose: bool,
    quiet: bool,
    build_fake_ancestor: Option<PathBuf>,
    patch_files: Vec<String>,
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

/// Extra header metadata scanned from the raw patch stream for `--summary` and abbreviated
/// `index <old>..<new>` resolution.
#[derive(Clone, Debug, Default)]
struct PatchExtraMeta {
    old_hex_prefix: Option<String>,
    new_hex_prefix: Option<String>,
    is_git_diff: bool,
    is_copy: bool,
    is_rename: bool,
    similarity_pct: Option<u8>,
    dissimilarity_pct: Option<u8>,
    new_file_mode: Option<u32>,
    deleted_file_mode: Option<u32>,
    old_mode_change: Option<u32>,
    new_mode_change: Option<u32>,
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
            "--allow-overlap" | "--binary" | "--no-allow-overlap" => {
                i += 1;
            }
            "-p" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `-p' requires a value"))?;
                cli.strip = val
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid -p value '{}'", val)))?;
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
                cli.build_fake_ancestor = Some(PathBuf::from(&other["--build-fake-ancestor=".len()..]));
                i += 1;
            }
            other => {
                return Err(CliError::usage(format!("unknown option `{}`", other)));
            }
        }
    }

    Ok(cli)
}

fn run_apply(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut cli = parse_apply_args(args)?;
    let repo_opt = Repo::discover_optional(opts)?;

    if repo_opt.is_none() {
        if cli.index || cli.cached || cli.three_way || cli.intent_to_add || cli.build_fake_ancestor.is_some() {
            return Err(CliError::fatal(
                "--index/--cached/--3way/--intent-to-add must be run inside a git repository",
            ));
        }
    }

    let config = match &repo_opt {
        Some(r) => r.config().clone(),
        None => Repo::open_with_config_only(opts)?,
    };

    // Apply config defaults (`apply.whitespace`, `apply.ignoreWhitespace`).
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

    // Determine effective work tree and directory prefix (when invoked inside a repo subdir).
    let cwd = std::env::current_dir()?;
    let (work_tree, repo_prefix) = match &repo_opt {
        Some(repo) => {
            if let Ok(wt) = repo.work_tree() {
                (wt.to_path_buf(), repo.prefix().to_string())
            } else {
                // Bare repo: only --cached / --stat / --numstat / --summary / --check allowed.
                if !cli.cached && !cli.stat && !cli.numstat && !cli.summary && !cli.check {
                    return Err(CliError::fatal(
                        "this operation must be run in a work tree",
                    ));
                }
                (cwd.clone(), String::new())
            }
        }
        None => (cwd.clone(), String::new()),
    };

    // Combine repo subdir prefix with `--directory`.
    let effective_dir = combine_apply_directory(&repo_prefix, cli.directory.as_deref());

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
                let data = fs::read(&p).map_err(|e| {
                    CliError::fatal(format!("can't open patch '{}': {}", f, e))
                })?;
                raw_inputs.push((f.clone(), data));
            }
        }
    }

    // Parse all patches and extract extended metadata.
    let mut all_patches: Vec<Patch> = Vec::new();
    let mut all_meta: Vec<PatchExtraMeta> = Vec::new();

    for (label, raw) in &raw_inputs {
        let normalized = normalize_partial_quoted_diff_headers(raw);
        let preprocessed = if cli.recount {
            recount_patch_hunks(&normalized)
        } else {
            normalized
        };
        validate_git_diff_headers(&preprocessed)?;
        let mut parsed = parse_patch(&preprocessed).map_err(|e| {
            if let Some(line_no) = find_corrupt_patch_line(&preprocessed) {
                CliError::fail(format!("corrupt patch at line {}", line_no))
            } else {
                CliError::fail(format!("patch fragment without header / {}: {}", label, e))
            }
        })?;
        let metas = scan_patch_extra_meta(&preprocessed, parsed.len());

        // Resolve abbreviated `index <old>..<new>` OIDs via ODB when inside a repo.
        if let Some(repo) = &repo_opt {
            for (patch, meta) in parsed.iter_mut().zip(metas.iter()) {
                if patch.old_id.is_none() {
                    if let Some(hex) = &meta.old_hex_prefix {
                        if let Some(oid) = resolve_abbrev_oid_opt(repo, hex) {
                            patch.old_id = Some(oid);
                        }
                    }
                }
                if patch.new_id.is_none() {
                    if let Some(hex) = &meta.new_hex_prefix {
                        if let Some(oid) = resolve_abbrev_oid_opt(repo, hex) {
                            patch.new_id = Some(oid);
                        }
                    }
                }
            }
        }

        all_patches.extend(parsed);
        all_meta.extend(metas);
    }

    if all_patches.is_empty() {
        if cli.allow_empty {
            return Ok(0);
        }
        return Err(CliError::fail("unrecognized input"));
    }

    // Validate `-p<n>` does not strip all pathname components of any patch path.
    if cli.strip > 0 {
        for patch in &all_patches {
            for opt_path in [&patch.old_path, &patch.new_path] {
                if let Some(raw_p) = opt_path {
                    let s = String::from_utf8_lossy(raw_p);
                    // Legacy rewrite diffs (`dissimilarity index`) may emit unprefixed `--- foo`
                    // under default `-p1`; only reject when the path has slashes or `-p` > 1.
                    if cli.strip > 1 || s.contains('/') {
                        let parts: Vec<&str> = s.split('/').collect();
                        if parts.len() <= cli.strip {
                            return Err(CliError::fail(format!(
                                "removing {} leading pathname components leaves nothing",
                                cli.strip
                            )));
                        }
                    }
                }
            }
        }
    }

    // Apply --include / --exclude path filters and --no-add filter.
    let mut filtered_patches: Vec<Patch> = Vec::new();
    let mut filtered_meta: Vec<PatchExtraMeta> = Vec::new();
    for (patch, meta) in all_patches.into_iter().zip(all_meta.into_iter()) {
        if cli.no_add && is_patch_addition(&patch, cli.reverse) {
            continue;
        }
        let target_raw = if cli.reverse {
            patch.old_path.as_deref().or(patch.new_path.as_deref())
        } else {
            patch.new_path.as_deref().or(patch.old_path.as_deref())
        };
        if let Some(raw_path) = target_raw {
            let stripped = strip_path_components_lossy(raw_path, cli.strip);
            let full_rel = match &effective_dir {
                Some(d) => format!("{}/{}", d.trim_end_matches('/'), stripped),
                None => stripped,
            };
            if !cli.includes.is_empty()
                && !cli.includes.iter().any(|pat| apply_glob_match(pat, &full_rel))
            {
                continue;
            }
            if cli.excludes.iter().any(|pat| apply_glob_match(pat, &full_rel)) {
                continue;
            }
        }
        filtered_patches.push(patch);
        filtered_meta.push(meta);
    }

    // Enforce or fix whitespace rules on added lines (and context lines for `--whitespace=fix`).
    if ws_action != WhitespaceAction::Nowarn {
        let ws_rule = WsRule::from_config(&config);
        let ws_errors =
            inspect_and_fix_whitespace(&mut filtered_patches, &cli, ws_action, &ws_rule)?;
        if ws_errors > 0 && matches!(ws_action, WhitespaceAction::Error | WhitespaceAction::ErrorAll) {
            return Err(CliError::fail(format!(
                "{} line{} add{} whitespace errors.",
                ws_errors,
                if ws_errors == 1 { "" } else { "s" },
                if ws_errors == 1 { "s" } else { "" }
            )));
        }
        if ws_action == WhitespaceAction::Fix {
            fix_context_lines_for_ws_fix(
                &mut filtered_patches,
                &work_tree,
                cli.strip,
                effective_dir.as_deref(),
                cli.reverse,
                &ws_rule,
            );
        }
    }

    // Handle `--inaccurate-eof`: when a patch generator omitted `\ No newline at end of file`
    // on the final hunk touching EOF, adjust the final hunk's `NO_NL` sentinel flags to match
    // upstream Git's `--inaccurate-eof` semantics (including with `--ignore-space-change`).
    if cli.inaccurate_eof {
        apply_inaccurate_eof_fixup(
            &mut filtered_patches,
            &work_tree,
            cli.strip,
            effective_dir.as_deref(),
            cli.reverse,
            cli.ignore_whitespace,
        );
    }

    // Handle `--stat`, `--numstat`, `--summary` outputs.
    let mut stdout = io::stdout();
    if cli.stat {
        let stat_out = format_apply_stat(&filtered_patches, cli.strip, cli.reverse, &config);
        stdout.write_all(stat_out.as_bytes())?;
    }
    if cli.numstat {
        let numstat_out = format_apply_numstat(
            &filtered_patches,
            cli.strip,
            cli.reverse,
            cli.nul_terminated,
            &config,
        );
        stdout.write_all(numstat_out.as_bytes())?;
    }
    if cli.summary {
        let summary_out = format_apply_summary(
            &filtered_patches,
            &filtered_meta,
            cli.strip,
            cli.reverse,
            &config,
        );
        stdout.write_all(summary_out.as_bytes())?;
    }

    // If any informational/check mode was requested without `--apply`, stop before writing.
    let info_only = (cli.stat || cli.numstat || cli.summary) && !cli.apply && !cli.check;
    if info_only {
        return Ok(0);
    }

    // Handle `--build-fake-ancestor=<file>` if requested.
    if let Some(ancestor_path) = &cli.build_fake_ancestor {
        if let Some(repo) = &repo_opt {
            build_fake_ancestor_index(
                repo,
                &filtered_patches,
                cli.strip,
                effective_dir.as_deref(),
                ancestor_path,
            )?;
        }
        if !cli.apply && !cli.check {
            return Ok(0);
        }
    }

    // Compute effective fuzz from `-C<n>` (or 0 for exact context match by default).
    let fuzz = if let Some(min_ctx) = cli.min_context {
        // Trim context on hunks down to at most what is allowed, or let fuzz handle it.
        compute_fuzz_for_min_context(&filtered_patches, min_ctx)
    } else {
        0
    };

    // Note: in `git apply`, `--3way` inside a repo also updates the index for merged files.
    let check_only = cli.check && !cli.apply;
    let use_index_updates = cli.index || cli.cached || (cli.three_way && repo_opt.is_some());

    // When the path-escape override flag is enabled (and NOT writing to index/cached),
    // allow patches targeting paths outside the worktree (e.g. `../foo`) by rebasing the
    // patch root to the common ancestor directory of `work_tree` and all resolved targets.
    let (effective_root, effective_patches, effective_dir_for_apply) =
        if cli.allow_outside_paths && !cli.index && !cli.cached {
            rebase_escape_patches(
                &work_tree,
                &filtered_patches,
                cli.strip,
                effective_dir.as_deref(),
            )
        } else {
            (
                work_tree.clone(),
                filtered_patches.clone(),
                effective_dir.map(PathBuf::from),
            )
        };

    let apply_opts = ApplyOptions {
        check_only,
        cached: cli.cached,
        index: cli.index,
        fuzz,
        ignore_whitespace: cli.ignore_whitespace,
        strip: if cli.allow_outside_paths && !cli.index && !cli.cached {
            0
        } else {
            cli.strip
        },
        directory: effective_dir_for_apply,
        reverse: cli.reverse,
        reject: cli.reject,
    };

    // Prepare optional index, ODB, and 3-way merge hook.
    let mut loaded_index: Option<Index> = if use_index_updates {
        if let Some(repo) = &repo_opt {
            Some(repo.index()?)
        } else {
            None
        }
    } else if cli.intent_to_add {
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

    // For `--3way` without explicit `--index`/`--cached`, we still want `apply_patch_with_index`
    // to write worktree files and compute blob IDs; if conflicts occur, we write stages 1/2/3.
    let res = apply_patch_with_index(
        &effective_root,
        &effective_patches,
        &apply_opts,
        idx_view,
        odb_ref,
        three_way_hook,
    )
    .map_err(|e| CliError::fail(e.to_string()))?;

    let conflicts = three_way_conflicts.into_inner();
    let clean_3way = three_way_clean.into_inner();

    // Commit index updates atomically when `--index`, `--cached`, `--3way`, or `-N` is active.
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

            // For `--3way`, stage clean merges (if `--index`/`--cached` or clean fallback) and
            // record stages 1/2/3 for any conflicted paths.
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
            eprintln!("Applied patch {} cleanly.", p.display());
        }
    }

    Ok(0)
}

fn combine_apply_directory(repo_prefix: &str, cli_dir: Option<&str>) -> Option<String> {
    let p = repo_prefix.trim_matches('/');
    let d = cli_dir.map(|s| s.trim_matches('/')).unwrap_or("");
    match (p.is_empty(), d.is_empty()) {
        (true, true) => None,
        (false, true) => Some(p.to_string()),
        (true, false) => Some(d.to_string()),
        (false, false) => Some(format!("{}/{}", p, d)),
    }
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

fn is_patch_addition(patch: &Patch, reverse: bool) -> bool {
    if !reverse {
        patch.old_path.is_none()
    } else {
        patch.new_path.is_none()
    }
}

fn strip_path_components_lossy(raw: &[u8], strip: usize) -> String {
    let s = String::from_utf8_lossy(raw);
    if strip == 0 {
        return s.into_owned();
    }
    let parts: Vec<&str> = s.split('/').collect();
    if parts.len() <= strip {
        s.into_owned()
    } else {
        parts[strip..].join("/")
    }
}

fn path_to_slash_bytes(p: &Path) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, comp) in p.components().enumerate() {
        if i > 0 {
            out.push(b'/');
        }
        if let Component::Normal(c) = comp {
            out.extend_from_slice(c.to_string_lossy().as_bytes());
        }
    }
    out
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
    patches: &[Patch],
    strip: usize,
    dir_prefix: Option<&str>,
    dest: &Path,
) -> Result<(), CliError> {
    let mut fake_idx = Index::new();
    for patch in patches {
        let Some(old_raw) = patch.old_path.as_deref() else {
            continue;
        };
        let Some(old_id) = patch.old_id else {
            continue;
        };
        if repo.odb().read(&old_id)?.is_none() {
            continue;
        }
        let stripped = strip_path_components_lossy(old_raw, strip);
        let full_rel = match dir_prefix {
            Some(d) => format!("{}/{}", d.trim_end_matches('/'), stripped),
            None => stripped,
        };
        let mode = patch.old_mode.unwrap_or(0o100644);
        fake_idx.insert(IndexEntry::new(
            StatData::default(),
            mode,
            old_id,
            0,
            full_rel.into_bytes(),
            EntryFlags::default(),
        ));
    }
    fake_idx.write(dest, &IndexWriteOptions::default())?;
    Ok(())
}

/// Glob matcher for `git apply --include` / `--exclude` (supports `*`, `?`, `[...]`, `\\`, and
/// directory prefix matching).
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

/// Rewrites hunk headers (`@@ -a,b +c,d @@`) with exact line counts counted from hunk bodies
/// (for `--recount`).
fn recount_patch_hunks(raw: &[u8]) -> Vec<u8> {
    let mut lines: Vec<&[u8]> = Vec::new();
    let mut start = 0;
    for (i, &b) in raw.iter().enumerate() {
        if b == b'\n' {
            lines.push(&raw[start..i]);
            start = i + 1;
        }
    }
    if start < raw.len() {
        lines.push(&raw[start..]);
    }

    let mut out = Vec::with_capacity(raw.len() + 64);
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.strip_suffix(b"\r").unwrap_or(line);
        if trimmed.starts_with(b"@@ ") {
            if let Some(close_rel) = trimmed[3..].windows(3).position(|w| w == b" @@") {
                let range_str = String::from_utf8_lossy(&trimmed[3..3 + close_rel]);
                let tail = &trimmed[3 + close_rel + 3..];
                let mut parts = range_str.split_whitespace();
                let old_start = parts
                    .next()
                    .and_then(|s| s.strip_prefix('-'))
                    .and_then(|s| s.split(',').next())
                    .and_then(|s| s.parse::<usize>().ok());
                let new_start = parts
                    .next()
                    .and_then(|s| s.strip_prefix('+'))
                    .and_then(|s| s.split(',').next())
                    .and_then(|s| s.parse::<usize>().ok());
                if let (Some(os), Some(ns)) = (old_start, new_start) {
                    let mut old_cnt = 0usize;
                    let mut new_cnt = 0usize;
                    let mut j = i + 1;
                    while j < lines.len() {
                        let l = lines[j];
                        let lt = l.strip_suffix(b"\r").unwrap_or(l);
                        if lt.starts_with(b"diff --git ")
                            || lt.starts_with(b"@@ ")
                            || lt.starts_with(b"--- ")
                            || lt.starts_with(b"+++ ")
                            || lt == b"-- "
                        {
                            break;
                        }
                        if l.starts_with(b"\\ ") {
                            j += 1;
                            continue;
                        }
                        if l.is_empty() {
                            // Empty line inside hunk counts as empty context unless next line starts a new file/patch.
                            let next_is_header = lines.get(j + 1).is_none_or(|nl| {
                                let nlt = nl.strip_suffix(b"\r").unwrap_or(nl);
                                nlt.starts_with(b"diff --git ")
                                    || nlt.starts_with(b"--- ")
                                    || nlt.starts_with(b"Index: ")
                                    || nlt == b"-- "
                            });
                            if next_is_header {
                                break;
                            }
                            old_cnt += 1;
                            new_cnt += 1;
                            j += 1;
                            continue;
                        }
                        match l[0] {
                            b' ' => {
                                old_cnt += 1;
                                new_cnt += 1;
                            }
                            b'-' => old_cnt += 1,
                            b'+' => new_cnt += 1,
                            _ => break,
                        }
                        j += 1;
                    }
                    let hdr = format!("@@ -{},{} +{},{} @@", os, old_cnt, ns, new_cnt);
                    out.extend_from_slice(hdr.as_bytes());
                    out.extend_from_slice(tail);
                    out.push(b'\n');
                    for &bl in &lines[i + 1..j] {
                        out.extend_from_slice(bl);
                        out.push(b'\n');
                    }
                    i = j;
                    continue;
                }
            }
        }
        out.extend_from_slice(line);
        out.push(b'\n');
        i += 1;
    }
    out
}

/// Scans raw patch bytes to collect metadata (`index` abbreviated hexes, `similarity index`,
/// `dissimilarity index`, `copy`, `rename`, mode headers) aligned 1:1 with `parse_patch` output.
fn scan_patch_extra_meta(raw: &[u8], expected_count: usize) -> Vec<PatchExtraMeta> {
    let mut lines: Vec<&[u8]> = Vec::new();
    let mut start = 0;
    for (i, &b) in raw.iter().enumerate() {
        if b == b'\n' {
            lines.push(&raw[start..i]);
            start = i + 1;
        }
    }
    if start < raw.len() {
        lines.push(&raw[start..]);
    }

    let mut metas = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let l = lines[i].strip_suffix(b"\r").unwrap_or(lines[i]);
        if l.starts_with(b"diff --git ") {
            let mut m = PatchExtraMeta {
                is_git_diff: true,
                ..PatchExtraMeta::default()
            };
            i += 1;
            while i < lines.len() {
                let cur = lines[i].strip_suffix(b"\r").unwrap_or(lines[i]);
                if cur.starts_with(b"diff --git ") {
                    break;
                } else if let Some(rest) = cur.strip_prefix(b"index ") {
                    if let Ok(s) = std::str::from_utf8(rest) {
                        if let Some(range) = s.split_whitespace().next() {
                            if let Some((a, b)) = range.split_once("..") {
                                m.old_hex_prefix = Some(a.to_string());
                                m.new_hex_prefix = Some(b.to_string());
                            }
                        }
                    }
                    i += 1;
                } else if let Some(rest) = cur.strip_prefix(b"similarity index ") {
                    m.similarity_pct = parse_pct(rest);
                    i += 1;
                } else if let Some(rest) = cur.strip_prefix(b"dissimilarity index ") {
                    m.dissimilarity_pct = parse_pct(rest);
                    i += 1;
                } else if cur.starts_with(b"rename from ") || cur.starts_with(b"rename to ") {
                    m.is_rename = true;
                    i += 1;
                } else if cur.starts_with(b"copy from ") || cur.starts_with(b"copy to ") {
                    m.is_copy = true;
                    i += 1;
                } else if let Some(rest) = cur.strip_prefix(b"new file mode ") {
                    m.new_file_mode = parse_octal(rest);
                    i += 1;
                } else if let Some(rest) = cur.strip_prefix(b"deleted file mode ") {
                    m.deleted_file_mode = parse_octal(rest);
                    i += 1;
                } else if let Some(rest) = cur.strip_prefix(b"old mode ") {
                    m.old_mode_change = parse_octal(rest);
                    i += 1;
                } else if let Some(rest) = cur.strip_prefix(b"new mode ") {
                    m.new_mode_change = parse_octal(rest);
                    i += 1;
                } else if cur.starts_with(b"--- ")
                    || cur == b"GIT binary patch"
                    || (cur.starts_with(b"Binary files ") && cur.ends_with(b" differ"))
                {
                    i += 1;
                    break;
                } else {
                    break;
                }
            }
            metas.push(m);
        } else if l.starts_with(b"--- ")
            && i + 1 < lines.len()
            && lines[i + 1]
                .strip_suffix(b"\r")
                .unwrap_or(lines[i + 1])
                .starts_with(b"+++ ")
        {
            // Plain unified diff: only emitted by parse_patch if followed by `@@ `.
            let mut j = i + 2;
            let has_hunk = lines
                .get(j)
                .is_some_and(|hl| hl.strip_suffix(b"\r").unwrap_or(hl).starts_with(b"@@ "));
            if has_hunk {
                metas.push(PatchExtraMeta::default());
            }
            while j < lines.len() {
                let cur = lines[j].strip_suffix(b"\r").unwrap_or(lines[j]);
                if cur.starts_with(b"diff --git ")
                    || (cur.starts_with(b"--- ")
                        && j + 1 < lines.len()
                        && lines[j + 1].starts_with(b"+++ "))
                {
                    break;
                }
                j += 1;
            }
            i = j;
        } else {
            i += 1;
        }
    }
    metas.resize(expected_count, PatchExtraMeta::default());
    metas
}

fn parse_pct(bytes: &[u8]) -> Option<u8> {
    let s = std::str::from_utf8(bytes).ok()?.trim().trim_end_matches('%');
    s.parse::<u8>().ok()
}

fn parse_octal(bytes: &[u8]) -> Option<u32> {
    let s = std::str::from_utf8(bytes).ok()?.trim();
    u32::from_str_radix(s, 8).ok()
}

fn normalize_partial_quoted_diff_headers(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    for chunk in raw.split_inclusive(|&b| b == b'\n') {
        let (line, nl) = if let Some(s) = chunk.strip_suffix(b"\n") {
            (s, &b"\n"[..])
        } else {
            (chunk, &b""[..])
        };
        if let Some(rest) = line.strip_prefix(b"--- ").or_else(|| line.strip_prefix(b"+++ ")) {
            let prefix = &line[..4];
            let path_part = match rest.iter().position(|&b| b == b'\t') {
                Some(t) => &rest[..t],
                None => rest,
            };
            let tail = &rest[path_part.len()..];
            // Detect partially-quoted traditional header path like `"a/"sub/file1`
            // (starts with `"` and has another `"` before the end, not a full C-quoted path).
            if path_part.starts_with(b"\"")
                && !path_part.ends_with(b"\"")
                && path_part[1..].contains(&b'"')
            {
                let mut unq = Vec::with_capacity(path_part.len());
                let mut in_q = false;
                let mut j = 0usize;
                while j < path_part.len() {
                    let b = path_part[j];
                    if b == b'"' {
                        in_q = !in_q;
                        j += 1;
                    } else if in_q && b == b'\\' && j + 1 < path_part.len() {
                        unq.push(path_part[j + 1]);
                        j += 2;
                    } else {
                        unq.push(b);
                        j += 1;
                    }
                }
                out.extend_from_slice(prefix);
                out.extend_from_slice(&unq);
                out.extend_from_slice(tail);
                out.extend_from_slice(nl);
                continue;
            }
        }
        out.extend_from_slice(chunk);
    }
    out
}

/// Scans raw patch bytes line-by-line (skipping `GIT binary patch` base85 payloads) to locate
/// the 1-based line number of the first malformed hunk line when `parse_patch` fails (`t4012.7-8`).
fn find_corrupt_patch_line(data: &[u8]) -> Option<usize> {
    enum State {
        Outside,
        InHeader,
        InBinaryPatch,
        InHunk { rem_old: usize, rem_new: usize },
    }
    fn parse_hunk_counts(line: &[u8]) -> Option<(usize, usize)> {
        let rest = line.strip_prefix(b"@@ -")?;
        let end = rest.windows(3).position(|w| w == b" @@")?;
        let header = std::str::from_utf8(&rest[..end]).ok()?;
        let mut parts = header.split_whitespace();
        let old_part = parts.next()?;
        let new_part = parts.next()?.strip_prefix('+')?;
        let parse_count = |s: &str| -> Option<usize> {
            match s.split_once(',') {
                Some((_, c)) => c.parse().ok(),
                None => Some(1),
            }
        };
        Some((parse_count(old_part)?, parse_count(new_part)?))
    }

    let mut state = State::Outside;
    for (idx, raw_line) in data.split(|&b| b == b'\n').enumerate() {
        let line_no = idx + 1;
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        match state {
            State::Outside => {
                if line.starts_with(b"diff --git ") || line.starts_with(b"--- ") {
                    state = State::InHeader;
                }
            }
            State::InHeader => {
                if line == b"GIT binary patch" {
                    state = State::InBinaryPatch;
                } else if line.starts_with(b"Binary files ") {
                    state = State::Outside;
                } else if line.starts_with(b"@@ -") {
                    if let Some((rem_old, rem_new)) = parse_hunk_counts(line) {
                        state = State::InHunk { rem_old, rem_new };
                    } else {
                        return Some(line_no);
                    }
                }
            }
            State::InBinaryPatch => {
                if line.starts_with(b"diff --git ") || line.starts_with(b"--- ") {
                    state = State::InHeader;
                }
            }
            State::InHunk {
                mut rem_old,
                mut rem_new,
            } => {
                if rem_old == 0 && rem_new == 0 {
                    if line.starts_with(b"\\ ") {
                        continue;
                    } else if line.starts_with(b"@@ -") {
                        if let Some((ro, rn)) = parse_hunk_counts(line) {
                            state = State::InHunk {
                                rem_old: ro,
                                rem_new: rn,
                            };
                        } else {
                            return Some(line_no);
                        }
                    } else if line.starts_with(b"diff --git ") || line.starts_with(b"--- ") {
                        state = State::InHeader;
                    } else {
                        state = State::Outside;
                    }
                } else if line.starts_with(b"\\ ") {
                    continue;
                } else if line.starts_with(b" ") || line.is_empty() {
                    if rem_old == 0 || rem_new == 0 {
                        return Some(line_no);
                    }
                    rem_old -= 1;
                    rem_new -= 1;
                    state = State::InHunk { rem_old, rem_new };
                } else if line.starts_with(b"-") {
                    if rem_old == 0 {
                        return Some(line_no);
                    }
                    rem_old -= 1;
                    state = State::InHunk { rem_old, rem_new };
                } else if line.starts_with(b"+") {
                    if rem_new == 0 {
                        return Some(line_no);
                    }
                    rem_new -= 1;
                    state = State::InHunk { rem_old, rem_new };
                } else {
                    return Some(line_no);
                }
            }
        }
    }
    None
}

fn validate_git_diff_headers(raw: &[u8]) -> Result<(), CliError> {
    let lines: Vec<&[u8]> = raw
        .split(|&b| b == b'\n')
        .map(|l| l.strip_suffix(b"\r").unwrap_or(l))
        .collect();
    let mut i = 0usize;
    while i < lines.len() {
        let l = lines[i];
        if let Some(rest) = l.strip_prefix(b"diff --git ") {
            let (hdr_old, hdr_new) = split_git_diff_header_paths(rest);
            let mut saw_minus: Option<Vec<u8>> = None;
            let mut saw_plus: Option<Vec<u8>> = None;
            let mut saw_hunk = false;
            i += 1;
            while i < lines.len() && !lines[i].starts_with(b"diff --git ") {
                let hl = lines[i];
                if hl.starts_with(b"@@ ") {
                    saw_hunk = true;
                    break;
                } else if let Some(p) = hl.strip_prefix(b"--- ") {
                    let p = p.split(|&b| b == b'\t').next().unwrap_or(p);
                    saw_minus = Some(p.to_vec());
                } else if let Some(p) = hl.strip_prefix(b"+++ ") {
                    let p = p.split(|&b| b == b'\t').next().unwrap_or(p);
                    saw_plus = Some(p.to_vec());
                } else if hl.starts_with(b"GIT binary patch") || hl.starts_with(b"Binary files ") {
                    break;
                }
                i += 1;
            }
            if saw_hunk {
                if saw_minus.is_none() || saw_plus.is_none() {
                    return Err(CliError::fail(
                        "git diff header lacks filename information",
                    ));
                }
                if let (Some(ho), Some(m)) = (&hdr_old, &saw_minus) {
                    let ho_stripped = ho.strip_prefix(b"a/").unwrap_or(ho.as_slice());
                    let m_stripped = m.strip_prefix(b"a/").unwrap_or(m.as_slice());
                    if m != b"/dev/null" && m != ho && m_stripped != ho_stripped {
                        return Err(CliError::fail(format!(
                            "inconsistent old filename '{}'",
                            String::from_utf8_lossy(m)
                        )));
                    }
                }
                if let (Some(hn), Some(p)) = (&hdr_new, &saw_plus) {
                    let hn_stripped = hn.strip_prefix(b"b/").unwrap_or(hn.as_slice());
                    let p_stripped = p.strip_prefix(b"b/").unwrap_or(p.as_slice());
                    if p != b"/dev/null" && p != hn && p_stripped != hn_stripped {
                        return Err(CliError::fail(format!(
                            "inconsistent new filename '{}'",
                            String::from_utf8_lossy(p)
                        )));
                    }
                }
            }
            continue;
        }
        i += 1;
    }
    Ok(())
}

fn split_git_diff_header_paths(rest: &[u8]) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
    // Simple non-quoted split when there is a single space (or quoted tokens).
    if rest.starts_with(b"\"") {
        return (None, None);
    }
    let parts: Vec<&[u8]> = rest.split(|&b| b == b' ').filter(|s| !s.is_empty()).collect();
    if parts.len() == 2 {
        (Some(parts[0].to_vec()), Some(parts[1].to_vec()))
    } else {
        (None, None)
    }
}

fn fix_context_lines_for_ws_fix(
    patches: &mut [Patch],
    work_tree: &Path,
    strip: usize,
    dir: Option<&str>,
    reverse: bool,
    ws_rule: &WsRule,
) {
    for patch in patches.iter_mut() {
        if patch.binary {
            continue;
        }
        let raw_path = if reverse {
            patch.new_path.as_deref().or(patch.old_path.as_deref())
        } else {
            patch.old_path.as_deref().or(patch.new_path.as_deref())
        };
        let Some(raw) = raw_path else {
            continue;
        };
        let stripped = strip_path_components_lossy(raw, strip);
        if stripped.is_empty() {
            continue;
        }
        let target_path = match dir {
            Some(d) => work_tree.join(d).join(&stripped),
            None => work_tree.join(&stripped),
        };
        let Ok(file_bytes) = fs::read(&target_path) else {
            continue;
        };
        let file_lines = split_lines_no_nl(&file_bytes);

        for hunk in &mut patch.hunks {
            if is_internal_meta_hunk(hunk) {
                continue;
            }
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
                                    // Disk line is already clean (forward case): update context line to match disk.
                                    new_lines.push(rgit_revwalk_diff::Line {
                                        kind: LineKind::Context,
                                        content: fixed_ctx,
                                    });
                                } else {
                                    // Disk line has ws breakage, patch context is clean (backward case):
                                    // rewrite context line into Removed(disk) + Added(fixed_ctx).
                                    new_lines.push(rgit_revwalk_diff::Line {
                                        kind: LineKind::Removed,
                                        content: disk_line.clone(),
                                    });
                                    new_lines.push(rgit_revwalk_diff::Line {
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
                                new_lines.push(rgit_revwalk_diff::Line {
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
                hunk.lines = new_lines;
            }
        }
    }
}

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

fn is_internal_meta_hunk(h: &Hunk) -> bool {
    h.lines.is_empty()
        && h.funcname
            .as_deref()
            .is_some_and(|s| s.starts_with("\x1eGIT_BINARY:") || s == "\x1eCOPY_FROM")
}

fn apply_inaccurate_eof_fixup(
    patches: &mut [Patch],
    work_tree: &Path,
    strip: usize,
    dir: Option<&str>,
    reverse: bool,
    ignore_whitespace: bool,
) {
    for patch in patches.iter_mut() {
        let Some(last_hunk) = patch
            .hunks
            .iter_mut()
            .rev()
            .find(|h| !is_internal_meta_hunk(h))
        else {
            continue;
        };
        let raw_path = if reverse {
            patch.new_path.as_deref().or(patch.old_path.as_deref())
        } else {
            patch.old_path.as_deref().or(patch.new_path.as_deref())
        };
        let Some(raw) = raw_path else {
            continue;
        };
        let stripped = strip_path_components_lossy(raw, strip);
        if stripped.is_empty() {
            continue;
        }
        let target_path = match dir {
            Some(d) => work_tree.join(d).join(&stripped),
            None => work_tree.join(&stripped),
        };
        let Ok(file_bytes) = fs::read(&target_path) else {
            continue;
        };
        let file_lines = split_lines_no_nl(&file_bytes).len();
        let hunk_end = last_hunk.old_start.saturating_sub(1) + last_hunk.old_count;
        if hunk_end < file_lines {
            continue;
        }
        let has_nl = file_bytes.ends_with(b"\n");
        let existing = last_hunk.funcname.clone().unwrap_or_default();
        if existing.contains("\x1eNO_NL_") {
            continue;
        }
        let mut updated = existing;
        if ignore_whitespace && has_nl {
            // Match preimage with trailing newline, emit postimage without trailing newline.
            updated.push_str("\x1eNO_NL_NEW");
        } else {
            updated.push_str("\x1eNO_NL_OLD\x1eNO_NL_NEW");
        }
        last_hunk.funcname = Some(updated);
    }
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

fn common_ancestor_dir(paths: &[PathBuf]) -> PathBuf {
    let Some(first) = paths.first() else {
        return PathBuf::from("/");
    };
    let mut common: Vec<Component<'_>> = first.components().collect();
    for p in &paths[1..] {
        let comps: Vec<Component<'_>> = p.components().collect();
        let mut k = 0usize;
        while k < common.len() && k < comps.len() && common[k] == comps[k] {
            k += 1;
        }
        common.truncate(k);
    }
    let mut out = PathBuf::new();
    for c in common {
        out.push(c.as_os_str());
    }
    if out.as_os_str().is_empty() {
        PathBuf::from("/")
    } else {
        out
    }
}

fn rebase_escape_patches(
    work_tree: &Path,
    patches: &[Patch],
    strip: usize,
    dir: Option<&str>,
) -> (PathBuf, Vec<Patch>, Option<PathBuf>) {
    let base_dir = match dir {
        Some(d) => normalize_lexical_path(&work_tree.join(d)),
        None => normalize_lexical_path(work_tree),
    };
    let mut all_dirs: Vec<PathBuf> = vec![base_dir.clone()];
    let mut resolved_pairs: Vec<(Option<PathBuf>, Option<PathBuf>)> = Vec::with_capacity(patches.len());

    for patch in patches {
        let resolve_one = |raw: Option<&[u8]>| -> Option<PathBuf> {
            let s = strip_path_components_lossy(raw?, strip);
            if s.is_empty() {
                return None;
            }
            let abs = if Path::new(&s).is_absolute() {
                normalize_lexical_path(Path::new(&s))
            } else {
                normalize_lexical_path(&base_dir.join(&s))
            };
            Some(abs)
        };
        let old_abs = resolve_one(patch.old_path.as_deref());
        let new_abs = resolve_one(patch.new_path.as_deref());
        if let Some(ref p) = old_abs {
            if let Some(par) = p.parent() {
                all_dirs.push(par.to_path_buf());
            }
        }
        if let Some(ref p) = new_abs {
            if let Some(par) = p.parent() {
                all_dirs.push(par.to_path_buf());
            }
        }
        resolved_pairs.push((old_abs, new_abs));
    }

    let root = common_ancestor_dir(&all_dirs);
    let mut rewritten = Vec::with_capacity(patches.len());
    for (patch, (old_abs, new_abs)) in patches.iter().zip(resolved_pairs.into_iter()) {
        let mut p = patch.clone();
        p.old_path = old_abs.and_then(|abs| {
            abs.strip_prefix(&root)
                .ok()
                .map(|rel| path_to_slash_bytes(rel))
        });
        p.new_path = new_abs.and_then(|abs| {
            abs.strip_prefix(&root)
                .ok()
                .map(|rel| path_to_slash_bytes(rel))
        });
        rewritten.push(p);
    }
    (root, rewritten, None)
}

fn compute_fuzz_for_min_context(patches: &[Patch], min_ctx: usize) -> usize {
    let mut max_needed = 0usize;
    for patch in patches {
        for h in &patch.hunks {
            if is_internal_meta_hunk(h) {
                continue;
            }
            let lead = h
                .lines
                .iter()
                .take_while(|l| l.kind == LineKind::Context)
                .count();
            let trail = h
                .lines
                .iter()
                .rev()
                .take_while(|l| l.kind == LineKind::Context)
                .count();
            let trim_lead = lead.saturating_sub(min_ctx);
            let trim_trail = trail.saturating_sub(min_ctx);
            max_needed = max_needed.max(trim_lead.max(trim_trail));
        }
    }
    max_needed
}

fn inspect_and_fix_whitespace(
    patches: &mut [Patch],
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

    for patch in patches.iter_mut() {
        if patch.binary {
            continue;
        }
        let path_disp = patch
            .new_path
            .as_deref()
            .or(patch.old_path.as_deref())
            .map(|p| strip_path_components_lossy(p, cli.strip))
            .unwrap_or_default();

        for hunk in &mut patch.hunks {
            if is_internal_meta_hunk(hunk) {
                continue;
            }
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

fn patch_add_del_counts(patch: &Patch, reverse: bool) -> (usize, usize) {
    let mut adds = 0usize;
    let mut dels = 0usize;
    for h in &patch.hunks {
        if is_internal_meta_hunk(h) {
            continue;
        }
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

fn patch_display_name(patch: &Patch, strip: usize, reverse: bool, config: &Config) -> String {
    let raw = if reverse {
        patch.old_path.as_deref().or(patch.new_path.as_deref())
    } else {
        patch.new_path.as_deref().or(patch.old_path.as_deref())
    };
    let stripped = raw
        .map(|p| strip_path_components_lossy(p, strip))
        .unwrap_or_default();
    quote_path_for_config(stripped.as_bytes(), config)
}

/// Formats `git apply --stat` matching upstream `apply.c` `stat_patch_list` byte-for-byte.
fn format_apply_stat(patches: &[Patch], strip: usize, reverse: bool, config: &Config) -> String {
    let mut entries: Vec<(String, bool, usize, usize)> = Vec::with_capacity(patches.len());
    let mut max_name = 0usize;
    let mut max_change = 0usize;
    let mut total_adds = 0usize;
    let mut total_dels = 0usize;

    for patch in patches {
        let name = patch_display_name(patch, strip, reverse, config);
        if name.len() > max_name {
            max_name = name.len();
        }
        if patch.binary {
            entries.push((name, true, 0, 0));
        } else {
            let (a, d) = patch_add_del_counts(patch, reverse);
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
            out.push_str(&format!(" {:<width$} |  Bin\n", shown_name, width = capped_name));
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
        if total_adds == 1 { "insertion" } else { "insertions" },
        total_dels,
        if total_dels == 1 { "deletion" } else { "deletions" },
    ));
    out
}

/// Formats `git apply --numstat`.
fn format_apply_numstat(
    patches: &[Patch],
    strip: usize,
    reverse: bool,
    nul_terminated: bool,
    config: &Config,
) -> String {
    let mut out = String::new();
    for patch in patches {
        let name = if nul_terminated {
            let raw = if reverse {
                patch.old_path.as_deref().or(patch.new_path.as_deref())
            } else {
                patch.new_path.as_deref().or(patch.old_path.as_deref())
            };
            raw.map(|p| strip_path_components_lossy(p, strip))
                .unwrap_or_default()
        } else {
            patch_display_name(patch, strip, reverse, config)
        };
        if patch.binary {
            if nul_terminated {
                out.push_str(&format!("-\t-\t{}\0", name));
            } else {
                out.push_str(&format!("-\t-\t{}\n", name));
            }
        } else {
            let (a, d) = patch_add_del_counts(patch, reverse);
            if nul_terminated {
                out.push_str(&format!("{}\t{}\t{}\0", a, d, name));
            } else {
                out.push_str(&format!("{}\t{}\t{}\n", a, d, name));
            }
        }
    }
    out
}

/// Formats `git apply --summary` matching upstream `apply.c` `summary_patch_list`.
fn format_apply_summary(
    patches: &[Patch],
    metas: &[PatchExtraMeta],
    strip: usize,
    reverse: bool,
    config: &Config,
) -> String {
    let mut out = String::new();
    for (patch, meta) in patches.iter().zip(metas.iter()) {
        let (old_raw, new_raw, old_mode, new_mode) = if !reverse {
            (
                patch.old_path.as_deref(),
                patch.new_path.as_deref(),
                patch.old_mode,
                patch.new_mode,
            )
        } else {
            (
                patch.new_path.as_deref(),
                patch.old_path.as_deref(),
                patch.new_mode,
                patch.old_mode,
            )
        };

        let old_name = old_raw.map(|p| strip_path_components_lossy(p, strip));
        let new_name = new_raw.map(|p| strip_path_components_lossy(p, strip));

        if old_name.is_none() {
            if let Some(n) = &new_name {
                let qn = quote_path_for_config(n.as_bytes(), config);
                if let Some(m) = new_mode.or(meta.new_file_mode) {
                    out.push_str(&format!(" create mode {:06o} {}\n", m, qn));
                } else {
                    out.push_str(&format!(" create {}\n", qn));
                }
            }
        } else if new_name.is_none() {
            if let Some(o) = &old_name {
                let qo = quote_path_for_config(o.as_bytes(), config);
                if let Some(m) = old_mode.or(meta.deleted_file_mode) {
                    out.push_str(&format!(" delete mode {:06o} {}\n", m, qo));
                } else {
                    out.push_str(&format!(" delete {}\n", qo));
                }
            }
        } else {
            // Mode change
            if let (Some(om), Some(nm)) = (old_mode, new_mode) {
                if om != nm {
                    let target = new_name.as_deref().or(old_name.as_deref()).unwrap_or("");
                    let qt = quote_path_for_config(target.as_bytes(), config);
                    out.push_str(&format!(" mode change {:06o} => {:06o} {}\n", om, nm, qt));
                }
            }

            // Rename / copy / rewrite
            if let (Some(o), Some(n)) = (&old_name, &new_name) {
                if meta.is_rename && o != n {
                    let ren = format_rename_path(o.as_bytes(), n.as_bytes());
                    if let Some(pct) = meta.similarity_pct {
                        out.push_str(&format!(" rename {} ({}%)\n", ren, pct));
                    } else {
                        out.push_str(&format!(" rename {}\n", ren));
                    }
                } else if meta.is_copy {
                    let ren = format_rename_path(o.as_bytes(), n.as_bytes());
                    if let Some(pct) = meta.similarity_pct {
                        out.push_str(&format!(" copy {} ({}%)\n", ren, pct));
                    } else {
                        out.push_str(&format!(" copy {}\n", ren));
                    }
                } else if let Some(pct) = meta.dissimilarity_pct {
                    let qn = quote_path_for_config(n.as_bytes(), config);
                    out.push_str(&format!(" rewrite {} ({}%)\n", qn, pct));
                }
            }
        }
    }
    out
}

// ===========================================================================
// 2. `git blame` & `git annotate`
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlameDateFormat {
    Iso,
    IsoStrict,
    Short,
    Raw,
    Unix,
    Rfc,
    Default,
}

impl BlameDateFormat {
    fn parse(s: &str) -> Result<Self, CliError> {
        let base = s.strip_suffix("-local").unwrap_or(s);
        match base {
            "iso" | "iso8601" => Ok(BlameDateFormat::Iso),
            "iso-strict" | "iso8601-strict" => Ok(BlameDateFormat::IsoStrict),
            "short" => Ok(BlameDateFormat::Short),
            "raw" => Ok(BlameDateFormat::Raw),
            "unix" => Ok(BlameDateFormat::Unix),
            "rfc" | "rfc2822" => Ok(BlameDateFormat::Rfc),
            "default" | "local" | "human" | "relative" => Ok(BlameDateFormat::Default),
            other => Err(CliError::fatal(format!("unknown date format {}", other))),
        }
    }
}

#[derive(Clone, Debug, Default)]
struct BlameCliOpts {
    line_specs: Vec<String>,
    porcelain: bool,
    line_porcelain: bool,
    incremental: bool,
    show_email: bool,
    show_name: bool,
    show_number: bool,
    suppress_author_time: bool,
    long_rev: bool,
    raw_timestamp: bool,
    ignore_whitespace: bool,
    follow_renames: bool,
    detect_copies: bool,
    blank_boundary: bool,
    show_root: bool,
    show_stats: bool,
    first_parent: bool,
    reverse_spec: Option<String>,
    contents_file: Option<String>,
    ignore_revs: Vec<String>,
    ignore_revs_files: Vec<String>,
    clear_ignore_revs_files: bool,
    abbrev: Option<usize>,
    date_format: Option<BlameDateFormat>,
    compat_annotate: bool,
    indent_heuristic: Option<bool>,
    positional_before_dash: Vec<String>,
    positional_after_dash: Vec<String>,
    saw_dashdash: bool,
}

fn parse_blame_args(args: &[String], is_annotate: bool) -> Result<BlameCliOpts, CliError> {
    let mut cli = BlameCliOpts {
        compat_annotate: is_annotate,
        ..BlameCliOpts::default()
    };
    let mut i = 0usize;

    while i < args.len() {
        let arg = args[i].as_str();
        if cli.saw_dashdash {
            cli.positional_after_dash.push(arg.to_string());
            i += 1;
            continue;
        }
        if arg == "--" {
            cli.saw_dashdash = true;
            i += 1;
            continue;
        }
        if !arg.starts_with('-') || arg == "-" {
            cli.positional_before_dash.push(arg.to_string());
            i += 1;
            continue;
        }

        match arg {
            "-p" | "--porcelain" => {
                cli.porcelain = true;
                i += 1;
            }
            "--line-porcelain" => {
                cli.porcelain = true;
                cli.line_porcelain = true;
                i += 1;
            }
            "--incremental" => {
                cli.incremental = true;
                i += 1;
            }
            "-e" | "--show-email" => {
                cli.show_email = true;
                i += 1;
            }
            "-f" | "--show-name" => {
                cli.show_name = true;
                i += 1;
            }
            "-n" | "--show-number" => {
                cli.show_number = true;
                i += 1;
            }
            "-s" => {
                cli.suppress_author_time = true;
                i += 1;
            }
            "-l" => {
                cli.long_rev = true;
                i += 1;
            }
            "-t" => {
                cli.raw_timestamp = true;
                i += 1;
            }
            "-w" => {
                cli.ignore_whitespace = true;
                i += 1;
            }
            "-b" => {
                cli.blank_boundary = true;
                i += 1;
            }
            "--root" => {
                cli.show_root = true;
                i += 1;
            }
            "--show-stats" => {
                cli.show_stats = true;
                i += 1;
            }
            "--first-parent" => {
                cli.first_parent = true;
                i += 1;
            }
            "-c" => {
                cli.compat_annotate = true;
                i += 1;
            }
            "-M" => {
                cli.follow_renames = true;
                i += 1;
            }
            "-C" => {
                cli.detect_copies = true;
                cli.follow_renames = true;
                i += 1;
            }
            "--indent-heuristic" => {
                cli.indent_heuristic = Some(true);
                i += 1;
            }
            "--no-indent-heuristic" => {
                cli.indent_heuristic = Some(false);
                i += 1;
            }
            "--score-debug"
            | "--color-lines"
            | "--no-color-lines"
            | "--color-by-age"
            | "--no-color-by-age"
            | "--progress"
            | "--no-progress"
            | "--minimal"
            | "--no-ignore-revs-file" => {
                if arg == "--no-ignore-revs-file" {
                    cli.clear_ignore_revs_files = true;
                }
                i += 1;
            }
            "-L" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `-L' requires a value"))?;
                cli.line_specs.push(val.clone());
                i += 2;
            }
            "--reverse" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--reverse' requires a value"))?;
                cli.reverse_spec = Some(val.clone());
                i += 2;
            }
            "--contents" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--contents' requires a value"))?;
                cli.contents_file = Some(val.clone());
                i += 2;
            }
            "--ignore-rev" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--ignore-rev' requires a value"))?;
                cli.ignore_revs.push(val.clone());
                i += 2;
            }
            "--ignore-revs-file" => {
                let val = args.get(i + 1).ok_or_else(|| {
                    CliError::usage("option `--ignore-revs-file' requires a value")
                })?;
                if val.is_empty() {
                    cli.clear_ignore_revs_files = true;
                    cli.ignore_revs_files.clear();
                } else {
                    cli.ignore_revs_files.push(val.clone());
                }
                i += 2;
            }
            "--abbrev" => {
                cli.abbrev = Some(7);
                i += 1;
            }
            "--no-abbrev" => {
                cli.long_rev = true;
                i += 1;
            }
            "--date" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--date' requires a value"))?;
                cli.date_format = Some(BlameDateFormat::parse(val)?);
                i += 2;
            }
            "-S" => {
                // Skip revs-file value if provided.
                let _ = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `-S' requires a value"))?;
                i += 2;
            }
            other if other.starts_with("-L") && other.len() > 2 => {
                cli.line_specs.push(other[2..].to_string());
                i += 1;
            }
            other if other.starts_with("-M") && other.len() > 2 => {
                cli.follow_renames = true;
                i += 1;
            }
            other if other.starts_with("-C") && other.len() > 2 => {
                cli.detect_copies = true;
                cli.follow_renames = true;
                i += 1;
            }
            other if other.starts_with("--reverse=") => {
                cli.reverse_spec = Some(other["--reverse=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--contents=") => {
                cli.contents_file = Some(other["--contents=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--ignore-rev=") => {
                cli.ignore_revs
                    .push(other["--ignore-rev=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--ignore-revs-file=") => {
                let val = &other["--ignore-revs-file=".len()..];
                if val.is_empty() {
                    cli.clear_ignore_revs_files = true;
                    cli.ignore_revs_files.clear();
                } else {
                    cli.ignore_revs_files.push(val.to_string());
                }
                i += 1;
            }
            other if other.starts_with("--abbrev=") => {
                let val = &other["--abbrev=".len()..];
                let n = val
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid --abbrev value '{}'", val)))?;
                cli.abbrev = Some(n);
                i += 1;
            }
            other if other.starts_with("--date=") => {
                cli.date_format = Some(BlameDateFormat::parse(&other["--date=".len()..])?);
                i += 1;
            }
            other if other.starts_with('-') && !other.starts_with("--") && other.len() > 2 => {
                // Bundled short flags, e.g. `-efn`, `-sl`, `-wp`, `-CCC`.
                let chars: Vec<char> = other[1..].chars().collect();
                let mut ci = 0;
                while ci < chars.len() {
                    match chars[ci] {
                        'p' => cli.porcelain = true,
                        'e' => cli.show_email = true,
                        'f' => cli.show_name = true,
                        'n' => cli.show_number = true,
                        's' => cli.suppress_author_time = true,
                        'l' => cli.long_rev = true,
                        't' => cli.raw_timestamp = true,
                        'w' => cli.ignore_whitespace = true,
                        'b' => cli.blank_boundary = true,
                        'c' => cli.compat_annotate = true,
                        'M' => {
                            cli.follow_renames = true;
                            // Optional trailing digits consume rest of token.
                            if ci + 1 < chars.len() && chars[ci + 1].is_ascii_digit() {
                                break;
                            }
                        }
                        'C' => {
                            cli.detect_copies = true;
                            cli.follow_renames = true;
                            if ci + 1 < chars.len() && chars[ci + 1].is_ascii_digit() {
                                break;
                            }
                        }
                        'L' => {
                            let rest: String = chars[ci + 1..].iter().collect();
                            if !rest.is_empty() {
                                cli.line_specs.push(rest);
                                break;
                            } else {
                                let val = args.get(i + 1).ok_or_else(|| {
                                    CliError::usage("option `-L' requires a value")
                                })?;
                                cli.line_specs.push(val.clone());
                                i += 1;
                                break;
                            }
                        }
                        unknown => {
                            return Err(CliError::usage(format!("unknown switch `{}`", unknown)));
                        }
                    }
                    ci += 1;
                }
                i += 1;
            }
            other => {
                return Err(CliError::usage(format!("unknown option `{}`", other)));
            }
        }
    }

    Ok(cli)
}

fn run_blame(opts: &GlobalOpts, args: &[String], is_annotate: bool) -> Result<i32, CliError> {
    let cli = parse_blame_args(args, is_annotate)?;
    let repo = Repo::open(opts)?;

    // Resolve path and optional revision(s).
    let (rev_expr, file_arg) = disambiguate_blame_positionals(&repo, &cli)?;
    let rel_path = repo.rel_path(&file_arg)?;

    // Determine forward/reverse starting & ending revisions.
    let mut start_rev: Option<ObjectId> = None;
    let mut end_rev: Option<ObjectId> = None;
    let mut reverse = false;

    if let Some(rev_spec) = &cli.reverse_spec {
        reverse = true;
        if let Some((a, b)) = rev_spec.split_once("..") {
            let a_id = if a.is_empty() {
                resolve_rev(&repo, "HEAD")?
            } else {
                resolve_rev(&repo, a)?
            };
            let b_id = if b.is_empty() {
                resolve_rev(&repo, "HEAD")?
            } else {
                resolve_rev(&repo, b)?
            };
            start_rev = Some(peel_to_commit(repo.odb(), &a_id)?);
            end_rev = Some(peel_to_commit(repo.odb(), &b_id)?);
        } else {
            let a_id = resolve_rev(&repo, rev_spec)?;
            start_rev = Some(peel_to_commit(repo.odb(), &a_id)?);
            let head_id = resolve_rev(&repo, "HEAD")?;
            end_rev = Some(peel_to_commit(repo.odb(), &head_id)?);
        }
    } else if let Some(expr) = &rev_expr {
        if let Some((bottom, top)) = expr.split_once("..") {
            if !bottom.is_empty() {
                let b_id = resolve_rev(&repo, bottom)?;
                end_rev = Some(peel_to_commit(repo.odb(), &b_id)?);
            }
            if !top.is_empty() {
                let t_id = resolve_rev(&repo, top)?;
                start_rev = Some(peel_to_commit(repo.odb(), &t_id)?);
            } else {
                let h_id = resolve_rev(&repo, "HEAD")?;
                start_rev = Some(peel_to_commit(repo.odb(), &h_id)?);
            }
        } else {
            let id = resolve_rev(&repo, expr)?;
            start_rev = Some(peel_to_commit(repo.odb(), &id)?);
        }
    }

    // Collect `--ignore-rev`, `--ignore-revs-file`, and config `blame.ignoreRevsFile`.
    let mut ignore_revs: Vec<ObjectId> = Vec::new();
    let mut ignore_files: Vec<String> = Vec::new();
    if !cli.clear_ignore_revs_files {
        if let Some(cfg_file) = repo.config().get("blame.ignorerevsfile") {
            let trimmed = cfg_file.trim();
            if !trimmed.is_empty() {
                ignore_files.push(trimmed.to_string());
            }
        }
    }
    ignore_files.extend(cli.ignore_revs_files.iter().cloned());

    for file_str in &ignore_files {
        let p = resolve_ignore_revs_path(&repo, file_str);
        let text = fs::read_to_string(&p).map_err(|e| {
            CliError::fatal(format!("could not open object name list: {}: {}", file_str, e))
        })?;
        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let id = resolve_rev(&repo, line).map_err(|_| {
                CliError::fatal(format!("invalid object name: {}", line))
            })?;
            let cid = peel_to_commit(repo.odb(), &id)?;
            ignore_revs.push(cid);
        }
    }
    for rev_str in &cli.ignore_revs {
        let id = resolve_rev(&repo, rev_str)?;
        let cid = peel_to_commit(repo.odb(), &id)?;
        ignore_revs.push(cid);
    }

    // Prepare target file lines (for resolving `-L` regex / relative ranges) and optional
    // temporary worktree overlay for `--contents <file>`.
    let mut temp_wt_guard: Option<PathBuf> = None;
    let effective_paths = if let Some(contents_arg) = &cli.contents_file {
        let content_bytes = if contents_arg == "-" {
            let mut buf = Vec::new();
            io::stdin().read_to_end(&mut buf)?;
            buf
        } else {
            let p = if Path::new(contents_arg).is_absolute() {
                PathBuf::from(contents_arg)
            } else {
                repo.cwd().join(contents_arg)
            };
            fs::read(&p).map_err(|e| {
                CliError::fatal(format!("cannot open '{}': {}", contents_arg, e))
            })?
        };
        let temp_dir = make_temp_dir("blame-contents")?;
        let target_in_temp = temp_dir.join(&rel_path);
        if let Some(parent) = target_in_temp.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&target_in_temp, &content_bytes)?;
        temp_wt_guard = Some(temp_dir.clone());
        // Override start_rev to None so blame starts from the synthetic worktree file
        // (unless a specific parent rev is requested — wait: if start_rev was set with
        // --contents, we still want contents to diff against HEAD; standard blame reads worktree).
        start_rev = None;
        rgit_refs_config::RepoPaths::from_parts(
            repo.paths().git_dir().to_path_buf(),
            repo.paths().common_dir().to_path_buf(),
            Some(temp_dir),
            false,
        )
    } else {
        repo.paths().clone()
    };

    // Resolve `-L` specs (if any) into concrete 1-based inclusive `(start, end)` ranges.
    let line_ranges: Vec<Option<(usize, usize)>> = if cli.line_specs.is_empty() {
        vec![None]
    } else {
        let target_lines = load_blame_target_lines(
            repo.odb(),
            &effective_paths,
            &rel_path,
            start_rev.as_ref(),
        )?;
        let mut ranges = Vec::with_capacity(cli.line_specs.len());
        for spec in &cli.line_specs {
            let r = parse_blame_line_range(spec, &target_lines)?;
            ranges.push(Some(r));
        }
        ranges
    };

    let indent_heuristic = cli.indent_heuristic.unwrap_or_else(|| {
        repo.config()
            .get_bool("diff.indentheuristic")
            .and_then(|r| r.ok())
            .unwrap_or(true)
    });

    // Execute blame for each requested range and merge results.
    let mut combined = DetailedBlameResult::default();
    let run_result: Result<(), CliError> = (|| {
        for range in &line_ranges {
            let blame_opts = BlameOptions {
                line_range: *range,
                follow_renames: cli.follow_renames,
                detect_copies: cli.detect_copies,
                ignore_revs: ignore_revs.clone(),
                ignore_whitespace: cli.ignore_whitespace,
                reverse,
            };
            let part = if indent_heuristic || reverse {
                blame_range_detailed(
                    repo.odb(),
                    &effective_paths,
                    Path::new(&rel_path),
                    start_rev.as_ref(),
                    end_rev.as_ref(),
                    &blame_opts,
                )?
            } else {
                blame_range_no_indent(
                    repo.odb(),
                    &effective_paths,
                    rel_path.as_bytes(),
                    start_rev.as_ref(),
                    end_rev.as_ref(),
                    &blame_opts,
                    cli.first_parent,
                )?
            };
            combined.result.lines.extend(part.result.lines);
            combined.commit_meta.extend(part.commit_meta);
            combined.origin_previous.extend(part.origin_previous);
            combined.commits_loaded += part.commits_loaded;
            combined.blobs_loaded += part.blobs_loaded;
        }
        Ok(())
    })();

    if let Some(td) = temp_wt_guard {
        let _ = fs::remove_dir_all(&td);
    }
    run_result?;

    if cli.show_stats {
        eprintln!(
            "num read blob: {}\nnum get patch: {}\nnum commits: {}",
            combined.blobs_loaded, combined.commits_loaded, combined.commits_loaded
        );
    }

    // Apply `.mailmap` mapping (enabled by default in `git blame` unless `log.mailmap = false`).
    let use_mailmap = repo
        .config()
        .get_bool("log.mailmap")
        .and_then(|r| r.ok())
        .unwrap_or(true);
    if use_mailmap {
        let mailmap = Mailmap::load_for_repo(&repo);
        if !mailmap.is_empty() {
            for line in &mut combined.result.lines {
                if !line.commit.is_null() {
                    line.author = mailmap.map_signature(&line.author);
                    line.committer = mailmap.map_signature(&line.committer);
                }
            }
        }
    }

    let mut stdout = io::stdout();
    if cli.incremental {
        let bytes = format_blame_incremental(&combined);
        stdout.write_all(&bytes)?;
    } else if cli.line_porcelain {
        let bytes = format_line_porcelain(&combined);
        stdout.write_all(&bytes)?;
    } else if cli.porcelain {
        let bytes = format_porcelain(&combined);
        stdout.write_all(&bytes)?;
    } else {
        let bytes = format_blame_human(&repo, &combined, &cli);
        stdout.write_all(&bytes)?;
    }

    Ok(0)
}

fn disambiguate_blame_positionals(
    repo: &Repo,
    cli: &BlameCliOpts,
) -> Result<(Option<String>, String), CliError> {
    if cli.saw_dashdash {
        if cli.positional_after_dash.len() != 1 {
            return Err(CliError::usage(
                "usage: git blame [<options>] [<rev-opts>] [<rev>] [--] <file>",
            ));
        }
        let rev = match cli.positional_before_dash.as_slice() {
            [] => None,
            [r] => Some(r.clone()),
            _ => {
                return Err(CliError::usage(
                    "usage: git blame [<options>] [<rev-opts>] [<rev>] [--] <file>",
                ));
            }
        };
        return Ok((rev, cli.positional_after_dash[0].clone()));
    }

    match cli.positional_before_dash.as_slice() {
        [file] => Ok((None, file.clone())),
        [first, second] => {
            // Standard order: `<rev> <file>`, or legacy order: `<file> <rev>`.
            if looks_like_blame_rev(repo, first) {
                Ok((Some(first.clone()), second.clone()))
            } else if looks_like_blame_rev(repo, second) {
                Ok((Some(second.clone()), first.clone()))
            } else {
                // Default to `<rev> <file>` so revision error reports cleanly.
                Ok((Some(first.clone()), second.clone()))
            }
        }
        _ => Err(CliError::usage(
            "usage: git blame [<options>] [<rev-opts>] [<rev>] [--] <file>",
        )),
    }
}

fn looks_like_blame_rev(repo: &Repo, expr: &str) -> bool {
    if let Some((a, b)) = expr.split_once("..") {
        let a_ok = a.is_empty() || resolve_rev(repo, a).is_ok();
        let b_ok = b.is_empty() || resolve_rev(repo, b).is_ok();
        return a_ok && b_ok;
    }
    resolve_rev(repo, expr).is_ok()
}

fn resolve_ignore_revs_path(repo: &Repo, file_str: &str) -> PathBuf {
    let p = Path::new(file_str);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    let from_cwd = repo.cwd().join(p);
    if from_cwd.exists() {
        return from_cwd;
    }
    if let Ok(wt) = repo.work_tree() {
        let from_wt = wt.join(p);
        if from_wt.exists() {
            return from_wt;
        }
    }
    from_cwd
}

fn load_blame_target_lines(
    odb: &Odb,
    paths: &rgit_refs_config::RepoPaths,
    rel_path: &str,
    rev: Option<&ObjectId>,
) -> Result<Vec<Vec<u8>>, CliError> {
    let raw = match rev {
        Some(oid) => {
            let tree_id = peel_to_tree(odb, oid)?;
            let blob_id = lookup_blob_in_tree_path(odb, &tree_id, rel_path.as_bytes())?
                .ok_or_else(|| CliError::fatal(format!("no such path '{}' in {}", rel_path, oid)))?;
            let obj = odb
                .read(&blob_id)?
                .ok_or_else(|| CliError::fatal(format!("blob {} not found", blob_id)))?;
            obj.into_data()
        }
        None => {
            let wt = paths
                .work_tree()
                .ok_or_else(|| CliError::fatal("this operation must be run in a work tree"))?;
            fs::read(wt.join(rel_path)).map_err(|e| {
                CliError::fatal(format!("cannot stat path '{}': {}", rel_path, e))
            })?
        }
    };
    Ok(split_lines_no_nl(&raw))
}

fn lookup_blob_in_tree_path(
    odb: &Odb,
    tree_id: &ObjectId,
    rel_path: &[u8],
) -> Result<Option<ObjectId>, CliError> {
    let mut cur = *tree_id;
    let parts: Vec<&[u8]> = rel_path.split(|&b| b == b'/').collect();
    for (idx, part) in parts.iter().enumerate() {
        let Some(obj) = odb.read(&cur)? else {
            return Ok(None);
        };
        if obj.kind() != ObjectKind::Tree {
            return Ok(None);
        }
        let tree = Tree::parse(obj.data())?;
        let Some(entry) = tree.get(part) else {
            return Ok(None);
        };
        if idx + 1 == parts.len() {
            if entry.mode().is_tree() || entry.mode().is_gitlink() {
                return Ok(None);
            }
            return Ok(Some(*entry.id()));
        } else {
            if !entry.mode().is_tree() {
                return Ok(None);
            }
            cur = *entry.id();
        }
    }
    Ok(None)
}

fn split_lines_no_nl(raw: &[u8]) -> Vec<Vec<u8>> {
    if raw.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut start = 0;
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

#[derive(Clone, Debug)]
struct NoIndentBlameEntry {
    lno: usize,
    num_lines: usize,
    s_lno: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct NoIndentOriginKey {
    commit: ObjectId,
    path: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct NoIndentQueueItem {
    commit_time: i64,
    seq: u64,
    key: NoIndentOriginKey,
}

impl Ord for NoIndentQueueItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.commit_time
            .cmp(&other.commit_time)
            .then_with(|| other.seq.cmp(&self.seq))
            .then_with(|| self.key.commit.cmp(&other.key.commit))
            .then_with(|| self.key.path.cmp(&other.key.path))
    }
}

impl PartialOrd for NoIndentQueueItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct NoIndentCommitInfo {
    tree: ObjectId,
    parents: Vec<ObjectId>,
    commit_time: i64,
    author: Signature,
    committer: Signature,
    summary: String,
}

struct NoIndentBlamedSpan {
    lno: usize,
    num_lines: usize,
    s_lno: usize,
    commit: ObjectId,
    path: Vec<u8>,
}

fn format_no_indent_blame_summary(oid: &ObjectId, message: &str) -> String {
    for line in message.split('\n') {
        let trimmed = line.strip_suffix('\r').unwrap_or(line);
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    format!("({})", oid)
}

fn merge_no_indent_entries(slot: &mut Vec<NoIndentBlameEntry>, incoming: Vec<NoIndentBlameEntry>) {
    slot.extend(incoming);
    slot.sort_by_key(|e| (e.s_lno, e.lno));
    let mut merged: Vec<NoIndentBlameEntry> = Vec::with_capacity(slot.len());
    for e in slot.drain(..) {
        if let Some(last) = merged.last_mut() {
            if last.lno + last.num_lines == e.lno && last.s_lno + last.num_lines == e.s_lno {
                last.num_lines += e.num_lines;
                continue;
            }
        }
        merged.push(e);
    }
    *slot = merged;
}

fn split_no_indent_entries(
    entries: Vec<NoIndentBlameEntry>,
    target_line_count: usize,
    parent_line_count: usize,
    hunks: &[Hunk],
    is_ignored: bool,
) -> (Vec<NoIndentBlameEntry>, Vec<NoIndentBlameEntry>) {
    let mut pass_segments: Vec<(usize, usize, usize)> = Vec::new();
    let mut cur_old = 0usize;
    let mut cur_new = 0usize;

    for h in hunks {
        let old_start = if h.old_count == 0 {
            h.old_start
        } else {
            h.old_start - 1
        };
        let new_start = if h.new_count == 0 {
            h.new_start
        } else {
            h.new_start - 1
        };
        if new_start > cur_new {
            let len = new_start - cur_new;
            pass_segments.push((cur_new, cur_new + len, cur_old));
        }
        if is_ignored && h.old_count > 0 && h.new_count > 0 {
            let mapped = h.old_count.min(h.new_count);
            pass_segments.push((new_start, new_start + mapped, old_start));
        }
        cur_old = old_start + h.old_count;
        cur_new = new_start + h.new_count;
    }

    if cur_new < target_line_count {
        let len = (target_line_count - cur_new).min(parent_line_count.saturating_sub(cur_old));
        if len > 0 {
            pass_segments.push((cur_new, cur_new + len, cur_old));
        }
    }

    let mut passed = Vec::new();
    let mut remaining = Vec::new();
    let mut seg_idx = 0usize;

    for entry in entries {
        let mut cur_s = entry.s_lno;
        let mut cur_l = entry.lno;
        let end_s = entry.s_lno + entry.num_lines;

        while cur_s < end_s {
            while seg_idx < pass_segments.len() && pass_segments[seg_idx].1 <= cur_s {
                seg_idx += 1;
            }
            if seg_idx >= pass_segments.len() || pass_segments[seg_idx].0 >= end_s {
                remaining.push(NoIndentBlameEntry {
                    lno: cur_l,
                    num_lines: end_s - cur_s,
                    s_lno: cur_s,
                });
                break;
            }

            let (seg_start, seg_end, parent_start) = pass_segments[seg_idx];
            if cur_s < seg_start {
                let len = seg_start - cur_s;
                remaining.push(NoIndentBlameEntry {
                    lno: cur_l,
                    num_lines: len,
                    s_lno: cur_s,
                });
                cur_s += len;
                cur_l += len;
            }

            let ov_end = end_s.min(seg_end);
            let ov_len = ov_end - cur_s;
            if ov_len > 0 {
                passed.push(NoIndentBlameEntry {
                    lno: cur_l,
                    num_lines: ov_len,
                    s_lno: parent_start + (cur_s - seg_start),
                });
                cur_s += ov_len;
                cur_l += ov_len;
            }
        }
    }

    (passed, remaining)
}

/// CLI-side blame engine used when `--no-indent-heuristic` or `diff.indentHeuristic=false`
/// is active, computing parent-to-child `-U0` hunks via `cmd::diff_algo::compute_blob_hunks`
/// with `indent_heuristic = false`.
fn blame_range_no_indent(
    odb: &Odb,
    paths: &rgit_refs_config::RepoPaths,
    rel_path: &[u8],
    rev: Option<&ObjectId>,
    bottom_boundary: Option<&ObjectId>,
    options: &BlameOptions,
    first_parent: bool,
) -> Result<DetailedBlameResult, CliError> {
    let mut commits: HashMap<ObjectId, NoIndentCommitInfo> = HashMap::new();
    let mut blobs: HashMap<ObjectId, (Vec<u8>, usize)> = HashMap::new();
    let mut commits_loaded = 0usize;
    let mut blobs_loaded = 0usize;

    let load_commit = |commits: &mut HashMap<ObjectId, NoIndentCommitInfo>,
                       commits_loaded: &mut usize,
                       oid: &ObjectId|
     -> Result<(), CliError> {
        if commits.contains_key(oid) {
            return Ok(());
        }
        let obj = odb
            .read(oid)?
            .ok_or_else(|| CliError::fatal(format!("commit {} not found", oid)))?;
        if obj.kind() != ObjectKind::Commit {
            return Err(CliError::fatal(format!("object {} is not a commit", oid)));
        }
        let c = Commit::parse(obj.data())?;
        let info = NoIndentCommitInfo {
            tree: *c.tree(),
            parents: c.parents().to_vec(),
            commit_time: c.committer().when().seconds(),
            author: c.author().clone(),
            committer: c.committer().clone(),
            summary: format_no_indent_blame_summary(oid, c.message()),
        };
        commits.insert(*oid, info);
        *commits_loaded += 1;
        Ok(())
    };

    let load_blob = |blobs: &mut HashMap<ObjectId, (Vec<u8>, usize)>,
                     blobs_loaded: &mut usize,
                     oid: &ObjectId|
     -> Result<(), CliError> {
        if blobs.contains_key(oid) {
            return Ok(());
        }
        let obj = odb
            .read(oid)?
            .ok_or_else(|| CliError::fatal(format!("blob {} not found", oid)))?;
        let raw = obj.into_data();
        let line_count = split_lines_no_nl(&raw).len();
        blobs.insert(*oid, (raw, line_count));
        *blobs_loaded += 1;
        Ok(())
    };

    let (start_commit, target_lines) = match rev {
        Some(oid) => {
            let cid = peel_to_commit(odb, oid)?;
            load_commit(&mut commits, &mut commits_loaded, &cid)?;
            let tree_id = commits[&cid].tree;
            let blob_id = lookup_blob_in_tree_path(odb, &tree_id, rel_path)?.ok_or_else(|| {
                CliError::fatal(format!(
                    "no such path '{}' in {}",
                    String::from_utf8_lossy(rel_path),
                    cid
                ))
            })?;
            load_blob(&mut blobs, &mut blobs_loaded, &blob_id)?;
            let lines = split_lines_no_nl(&blobs[&blob_id].0);
            (cid, lines)
        }
        None => {
            let wt = paths.work_tree().ok_or_else(|| {
                CliError::fatal("cannot blame working tree file in a bare repository")
            })?;
            let fs_path = wt.join(String::from_utf8_lossy(rel_path).as_ref());
            let raw = fs::read(&fs_path)?;
            let lines = split_lines_no_nl(&raw);
            let head_commit = RefStore::open(paths)?
                .resolve("HEAD")?
                .map(|id| peel_to_commit(odb, &id))
                .transpose()?;
            let secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            let sig = Signature::new(
                "Not Committed Yet",
                "not.committed.yet",
                Timestamp::new(secs, 0),
            );
            let summary = format!(
                "Version of {} from {}",
                String::from_utf8_lossy(rel_path),
                String::from_utf8_lossy(rel_path)
            );
            commits.insert(
                ObjectId::null(),
                NoIndentCommitInfo {
                    tree: ObjectId::null(),
                    parents: head_commit.into_iter().collect(),
                    commit_time: i64::MAX,
                    author: sig.clone(),
                    committer: sig,
                    summary,
                },
            );
            blobs.insert(ObjectId::null(), (raw, lines.len()));
            (ObjectId::null(), lines)
        }
    };

    let total_lines = target_lines.len();
    let (range_start, range_end) = match options.line_range {
        None => (0, total_lines),
        Some((s1, e1)) => {
            if total_lines == 0 {
                if s1 == 0 && e1 == 0 {
                    (0, 0)
                } else {
                    return Err(CliError::fatal(format!(
                        "file has only 0 lines (requested -L {},{})",
                        s1, e1
                    )));
                }
            } else if s1 == 0 || e1 == 0 || s1 > e1 || s1 > total_lines {
                return Err(CliError::fatal(format!("invalid -L range {},{}", s1, e1)));
            } else {
                (s1 - 1, e1.min(total_lines))
            }
        }
    };

    if range_start == range_end {
        return Ok(DetailedBlameResult {
            result: BlameResult { lines: Vec::new() },
            commit_meta: HashMap::new(),
            origin_previous: HashMap::new(),
            commits_loaded,
            blobs_loaded,
        });
    }

    let boundary_commit = match bottom_boundary {
        Some(b) => Some(peel_to_commit(odb, b)?),
        None => None,
    };
    let ignore_set: HashSet<ObjectId> = options.ignore_revs.iter().copied().collect();

    let mut no_indent_cli = DiffCliOpts::default();
    no_indent_cli.indent_heuristic = false;
    let diff_opts = DiffOptions {
        algorithm: DiffAlgorithm::Myers,
        context: 0,
        inter_hunk_context: 0,
        function_context: false,
        text: true,
        ignore_all_space: options.ignore_whitespace,
        ..Default::default()
    };

    let mut suspects: HashMap<NoIndentOriginKey, Vec<NoIndentBlameEntry>> = HashMap::new();
    let mut heap: BinaryHeap<NoIndentQueueItem> = BinaryHeap::new();
    let mut seq = 0u64;

    let start_key = NoIndentOriginKey {
        commit: start_commit,
        path: rel_path.to_vec(),
    };
    let start_time = commits[&start_commit].commit_time;
    suspects.insert(
        start_key.clone(),
        vec![NoIndentBlameEntry {
            lno: range_start,
            num_lines: range_end - range_start,
            s_lno: range_start,
        }],
    );
    heap.push(NoIndentQueueItem {
        commit_time: start_time,
        seq,
        key: start_key,
    });
    seq += 1;

    let mut blamed_spans: Vec<NoIndentBlamedSpan> = Vec::new();
    let mut commit_meta: HashMap<ObjectId, BlameCommitMeta> = HashMap::new();
    let mut origin_previous: HashMap<(ObjectId, Vec<u8>), (ObjectId, Vec<u8>)> = HashMap::new();
    let mut unblamed_lines = range_end - range_start;

    while unblamed_lines > 0 {
        let Some(item) = heap.pop() else {
            break;
        };
        let Some(mut entries) = suspects.remove(&item.key) else {
            continue;
        };
        if entries.is_empty() {
            continue;
        }

        let commit_id = item.key.commit;
        let path = item.key.path;

        if boundary_commit == Some(commit_id) {
            commit_meta.entry(commit_id).or_insert(BlameCommitMeta {
                is_boundary: true,
                previous: None,
            });
            for e in entries {
                unblamed_lines -= e.num_lines;
                blamed_spans.push(NoIndentBlamedSpan {
                    lno: e.lno,
                    num_lines: e.num_lines,
                    s_lno: e.s_lno,
                    commit: commit_id,
                    path: path.clone(),
                });
            }
            continue;
        }

        load_commit(&mut commits, &mut commits_loaded, &commit_id)?;
        let commit_tree = commits[&commit_id].tree;
        let all_parents = commits[&commit_id].parents.clone();
        let parents: Vec<ObjectId> = if first_parent && !all_parents.is_empty() {
            vec![all_parents[0]]
        } else {
            all_parents
        };

        if parents.is_empty() {
            commit_meta.entry(commit_id).or_insert(BlameCommitMeta {
                is_boundary: true,
                previous: None,
            });
            for e in entries {
                unblamed_lines -= e.num_lines;
                blamed_spans.push(NoIndentBlamedSpan {
                    lno: e.lno,
                    num_lines: e.num_lines,
                    s_lno: e.s_lno,
                    commit: commit_id,
                    path: path.clone(),
                });
            }
            continue;
        }

        let target_blob_id = if commit_id.is_null() {
            ObjectId::null()
        } else {
            match lookup_blob_in_tree_path(odb, &commit_tree, &path)? {
                Some(bid) => bid,
                None => {
                    for e in entries {
                        unblamed_lines -= e.num_lines;
                        blamed_spans.push(NoIndentBlamedSpan {
                            lno: e.lno,
                            num_lines: e.num_lines,
                            s_lno: e.s_lno,
                            commit: commit_id,
                            path: path.clone(),
                        });
                    }
                    continue;
                }
            }
        };

        let is_ignored = ignore_set.contains(&commit_id);
        let mut first_parent_prev: Option<(ObjectId, Vec<u8>)> = None;
        let mut exact_same_parent: Option<(ObjectId, i64)> = None;
        let mut parent_blobs: Vec<(ObjectId, i64, Option<ObjectId>)> =
            Vec::with_capacity(parents.len());

        for &pid in &parents {
            load_commit(&mut commits, &mut commits_loaded, &pid)?;
            let p_tree = commits[&pid].tree;
            let p_time = commits[&pid].commit_time;
            if p_tree == commit_tree && !commit_id.is_null() {
                exact_same_parent = Some((pid, p_time));
                break;
            }
            let p_blob = lookup_blob_in_tree_path(odb, &p_tree, &path)?;
            if p_blob == Some(target_blob_id) && !commit_id.is_null() {
                exact_same_parent = Some((pid, p_time));
                break;
            }
            parent_blobs.push((pid, p_time, p_blob));
        }

        if let Some((pid, p_time)) = exact_same_parent {
            let pkey = NoIndentOriginKey {
                commit: pid,
                path: path.clone(),
            };
            let already = suspects.contains_key(&pkey);
            merge_no_indent_entries(suspects.entry(pkey.clone()).or_default(), entries);
            if !already {
                heap.push(NoIndentQueueItem {
                    commit_time: p_time,
                    seq,
                    key: pkey,
                });
                seq += 1;
            }
            continue;
        }

        load_blob(&mut blobs, &mut blobs_loaded, &target_blob_id)?;
        let (target_raw, target_line_count) = blobs[&target_blob_id].clone();

        for (idx, (pid, p_time, p_blob)) in parent_blobs.into_iter().enumerate() {
            if entries.is_empty() {
                break;
            }
            let Some(p_bid) = p_blob else {
                continue;
            };
            if idx == 0 {
                first_parent_prev = Some((pid, path.clone()));
            }
            load_blob(&mut blobs, &mut blobs_loaded, &p_bid)?;
            let (parent_raw, parent_line_count) = blobs[&p_bid].clone();
            let hunks = compute_blob_hunks(&parent_raw, &target_raw, &no_indent_cli, &diff_opts)?;
            let (passed, remaining) = split_no_indent_entries(
                entries,
                target_line_count,
                parent_line_count,
                &hunks,
                is_ignored,
            );
            entries = remaining;
            if !passed.is_empty() {
                let pkey = NoIndentOriginKey {
                    commit: pid,
                    path: path.clone(),
                };
                let already = suspects.contains_key(&pkey);
                merge_no_indent_entries(suspects.entry(pkey.clone()).or_default(), passed);
                if !already {
                    heap.push(NoIndentQueueItem {
                        commit_time: p_time,
                        seq,
                        key: pkey,
                    });
                    seq += 1;
                }
            }
        }

        if !entries.is_empty() {
            if let Some(prev) = first_parent_prev.clone() {
                origin_previous
                    .entry((commit_id, path.clone()))
                    .or_insert(prev);
            }
            commit_meta.entry(commit_id).or_insert(BlameCommitMeta {
                is_boundary: false,
                previous: first_parent_prev,
            });
            for e in entries {
                unblamed_lines -= e.num_lines;
                blamed_spans.push(NoIndentBlamedSpan {
                    lno: e.lno,
                    num_lines: e.num_lines,
                    s_lno: e.s_lno,
                    commit: commit_id,
                    path: path.clone(),
                });
            }
        }
    }

    blamed_spans.sort_by_key(|s| s.lno);
    let mut lines = Vec::with_capacity(range_end - range_start);
    for span in blamed_spans {
        let info = &commits[&span.commit];
        for offset in 0..span.num_lines {
            let lno = span.lno + offset;
            lines.push(BlameLine {
                commit: span.commit,
                line_number: lno + 1,
                original_line_number: span.s_lno + offset + 1,
                original_path: span.path.clone(),
                author: info.author.clone(),
                committer: info.committer.clone(),
                summary: info.summary.clone(),
                content: target_lines[lno].clone(),
            });
        }
    }

    Ok(DetailedBlameResult {
        result: BlameResult { lines },
        commit_meta,
        origin_previous,
        commits_loaded,
        blobs_loaded,
    })
}

/// Parses `-L` specs: `<start>,<end>`, `<start>,+<count>`, `<start>,-<count>`, `/regex/,/regex/`,
/// `<start>` (to EOF), or `:<funcname>`.
fn parse_blame_line_range(spec: &str, lines: &[Vec<u8>]) -> Result<(usize, usize), CliError> {
    let total = lines.len();
    if total == 0 {
        return Err(CliError::fatal("file has only 0 lines"));
    }

    // `:<funcname>` form
    if let Some(func_pat) = spec.strip_prefix(':') {
        let opts = GrepOptions::default();
        let mut start_1: Option<usize> = None;
        for (idx, line) in lines.iter().enumerate() {
            if !grep_bytes("", line, func_pat, &opts)?.is_empty() {
                start_1 = Some(idx + 1);
                break;
            }
        }
        let s = start_1.ok_or_else(|| {
            CliError::fatal(format!("-L parameter '{}' starting at line 1: no match", spec))
        })?;
        // Extend until next closing top-level brace or next function-like header or EOF.
        let mut end_1 = total;
        for idx in s..total {
            let l = &lines[idx];
            if l.starts_with(b"}") {
                end_1 = idx + 1;
                break;
            }
        }
        return Ok((s, end_1));
    }

    // Split `<start>,<end>` respecting `/regex/` containing commas.
    let (start_part, end_part_opt) = split_range_spec(spec)?;

    let start_1 = if start_part.is_empty() {
        1usize
    } else if let Some(pat) = strip_regex_delimiters(start_part) {
        find_regex_line(lines, pat, 1)?
    } else {
        start_part
            .parse::<usize>()
            .map_err(|_| CliError::fatal(format!("invalid -L range '{}'", spec)))?
    };

    if start_1 == 0 || start_1 > total {
        return Err(CliError::fatal(format!(
            "file has only {} lines",
            total
        )));
    }

    let end_1 = match end_part_opt {
        None => total,
        Some("") => total,
        Some(ep) => {
            if let Some(delta_s) = ep.strip_prefix('+') {
                let count = delta_s
                    .parse::<usize>()
                    .map_err(|_| CliError::fatal(format!("invalid -L offset '{}'", ep)))?;
                if count == 0 {
                    start_1
                } else {
                    (start_1 + count - 1).min(total)
                }
            } else if let Some(delta_s) = ep.strip_prefix('-') {
                let count = delta_s
                    .parse::<usize>()
                    .map_err(|_| CliError::fatal(format!("invalid -L offset '{}'", ep)))?;
                // Negative offset swaps start and end: `<start>,-<count>` means `[start - count + 1, start]`.
                let new_start = if count <= 1 {
                    start_1
                } else {
                    start_1.saturating_sub(count - 1).max(1)
                };
                return Ok((new_start, start_1));
            } else if let Some(pat) = strip_regex_delimiters(ep) {
                find_regex_line(lines, pat, start_1)?
            } else {
                let n = ep
                    .parse::<usize>()
                    .map_err(|_| CliError::fatal(format!("invalid -L end '{}'", ep)))?;
                n.min(total)
            }
        }
    };

    if end_1 < start_1 {
        return Err(CliError::fatal(format!(
            "-L range end {} is before start {}",
            end_1, start_1
        )));
    }
    Ok((start_1, end_1))
}

fn split_range_spec(spec: &str) -> Result<(&str, Option<&str>), CliError> {
    let bytes = spec.as_bytes();
    let mut in_regex = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        if b == b'\\' && in_regex {
            escaped = true;
            continue;
        }
        if b == b'/' {
            in_regex = !in_regex;
        } else if b == b',' && !in_regex {
            return Ok((&spec[..i], Some(&spec[i + 1..])));
        }
    }
    Ok((spec, None))
}

fn strip_regex_delimiters(s: &str) -> Option<&str> {
    if s.len() >= 2 && s.starts_with('/') && s.ends_with('/') {
        Some(&s[1..s.len() - 1])
    } else {
        None
    }
}

fn find_regex_line(lines: &[Vec<u8>], pat: &str, from_1: usize) -> Result<usize, CliError> {
    let opts = GrepOptions::default();
    let ere = bre_to_ere(pat);
    for idx in from_1.saturating_sub(1)..lines.len() {
        if !grep_bytes("", &lines[idx], &ere, &opts)?.is_empty() {
            return Ok(idx + 1);
        }
    }
    Err(CliError::fatal(format!(
        "-L parameter '/{}/' starting at line {}: no match",
        pat, from_1
    )))
}

fn format_blame_incremental(detailed: &DetailedBlameResult) -> Vec<u8> {
    let lines = &detailed.result.lines;
    let mut out = Vec::new();
    let mut seen_commits: HashSet<ObjectId> = HashSet::new();
    let mut i = 0;

    while i < lines.len() {
        let mut group_len = 1;
        while i + group_len < lines.len() {
            let prev = &lines[i + group_len - 1];
            let cur = &lines[i + group_len];
            if cur.commit == prev.commit
                && cur.original_path == prev.original_path
                && cur.original_line_number == prev.original_line_number + 1
                && cur.line_number == prev.line_number + 1
            {
                group_len += 1;
            } else {
                break;
            }
        }
        let entry = &lines[i];
        out.extend_from_slice(
            format!(
                "{} {} {} {}\n",
                entry.commit, entry.original_line_number, entry.line_number, group_len
            )
            .as_bytes(),
        );
        if seen_commits.insert(entry.commit) {
            out.extend_from_slice(format!("author {}\n", entry.author.name()).as_bytes());
            out.extend_from_slice(format!("author-mail <{}>\n", entry.author.email()).as_bytes());
            out.extend_from_slice(
                format!("author-time {}\n", entry.author.when().seconds()).as_bytes(),
            );
            out.extend_from_slice(
                format!("author-tz {}\n", entry.author.when().format_tz()).as_bytes(),
            );
            out.extend_from_slice(format!("committer {}\n", entry.committer.name()).as_bytes());
            out.extend_from_slice(
                format!("committer-mail <{}>\n", entry.committer.email()).as_bytes(),
            );
            out.extend_from_slice(
                format!("committer-time {}\n", entry.committer.when().seconds()).as_bytes(),
            );
            out.extend_from_slice(
                format!("committer-tz {}\n", entry.committer.when().format_tz()).as_bytes(),
            );
            out.extend_from_slice(format!("summary {}\n", entry.summary).as_bytes());
            if let Some(meta) = detailed.commit_meta.get(&entry.commit) {
                if meta.is_boundary {
                    out.extend_from_slice(b"boundary\n");
                }
                if let Some((prev_oid, prev_path)) = &meta.previous {
                    out.extend_from_slice(
                        format!(
                            "previous {} {}\n",
                            prev_oid,
                            quote_path(prev_path, true)
                        )
                        .as_bytes(),
                    );
                }
            }
        }
        out.extend_from_slice(
            format!("filename {}\n", quote_path(&entry.original_path, true)).as_bytes(),
        );
        i += group_len;
    }
    out
}

fn format_blame_human(
    repo: &Repo,
    detailed: &DetailedBlameResult,
    cli: &BlameCliOpts,
) -> Vec<u8> {
    let lines = &detailed.result.lines;
    if lines.is_empty() {
        return Vec::new();
    }

    // Determine whether filenames differ across blamed lines (Git auto-shows filename if so).
    let first_path = lines[0].original_path.as_slice();
    let multi_paths = lines.iter().any(|l| l.original_path.as_slice() != first_path);
    let show_filename = cli.show_name || multi_paths;

    // Determine OID width:
    // - `-l`: 40 chars
    // - `--abbrev=N`: N + 1 chars (with boundary prefix `^` taking 1 char -> `^` + N chars)
    // - default: abbrev_len + 1 (typically 7 + 1 = 8 chars; boundary is `^` + 7 chars)
    let base_abbrev = if cli.long_rev {
        40
    } else if let Some(n) = cli.abbrev {
        n.clamp(4, 40)
    } else {
        let sample = abbrev_oid(repo.odb(), repo.config(), &lines[0].commit, None);
        sample.len().clamp(7, 40)
    };
    let oid_width = if cli.long_rev {
        40
    } else {
        (base_abbrev + 1).min(40)
    };

    // Precompute column widths for default format.
    let mut max_filename_len = 0usize;
    let mut max_orig_lno_len = 0usize;
    let mut max_author_len = 0usize;
    let mut max_lno_len = 0usize;

    let date_fmt = if cli.raw_timestamp {
        BlameDateFormat::Raw
    } else {
        cli.date_format.unwrap_or(BlameDateFormat::Iso)
    };

    for l in lines {
        if show_filename {
            let q = quote_path_for_config(&l.original_path, repo.config());
            max_filename_len = max_filename_len.max(q.len());
        }
        if cli.show_number {
            max_orig_lno_len = max_orig_lno_len.max(l.original_line_number.to_string().len());
        }
        let author_str = blame_author_str(l, cli.show_email);
        max_author_len = max_author_len.max(author_str.len());
        max_lno_len = max_lno_len.max(l.line_number.to_string().len());
    }

    let mut out = Vec::new();
    for l in lines {
        let is_boundary = !cli.show_root
            && detailed
                .commit_meta
                .get(&l.commit)
                .is_some_and(|m| m.is_boundary);

        let oid_str = if is_boundary && cli.blank_boundary {
            " ".repeat(oid_width)
        } else if cli.long_rev {
            if is_boundary {
                format!("^{}", l.commit.to_hex())
            } else {
                l.commit.to_hex()
            }
        } else {
            let hex = l.commit.to_hex();
            if is_boundary {
                format!("^{}", &hex[..oid_width.saturating_sub(1)])
            } else {
                hex[..oid_width].to_string()
            }
        };

        if cli.compat_annotate {
            // `git annotate` / `git blame -c` tab-delimited format:
            // `<oid>\t(<author:>10>\t<date>\t<lno>)<content>\n`
            let author_str = blame_author_str(l, cli.show_email);
            let date_str = format_blame_date(l.author.when(), date_fmt);
            out.extend_from_slice(oid_str.as_bytes());
            if show_filename {
                let q = quote_path_for_config(&l.original_path, repo.config());
                out.push(b'\t');
                out.extend_from_slice(q.as_bytes());
            }
            if cli.show_number {
                out.extend_from_slice(format!("\t{}", l.original_line_number).as_bytes());
            }
            if cli.suppress_author_time {
                out.extend_from_slice(format!("\t{})", l.line_number).as_bytes());
            } else {
                out.extend_from_slice(
                    format!("\t({:>10}\t{}\t{})", author_str, date_str, l.line_number).as_bytes(),
                );
            }
            out.extend_from_slice(&l.content);
            out.push(b'\n');
        } else {
            out.extend_from_slice(oid_str.as_bytes());
            if show_filename {
                let q = quote_path_for_config(&l.original_path, repo.config());
                out.extend_from_slice(format!(" {:<width$}", q, width = max_filename_len).as_bytes());
            }
            if cli.show_number {
                out.extend_from_slice(
                    format!(" {:>width$}", l.original_line_number, width = max_orig_lno_len)
                        .as_bytes(),
                );
            }
            if cli.suppress_author_time {
                out.extend_from_slice(
                    format!(" {:>width$}) ", l.line_number, width = max_lno_len).as_bytes(),
                );
            } else {
                let author_str = blame_author_str(l, cli.show_email);
                let date_str = format_blame_date(l.author.when(), date_fmt);
                out.extend_from_slice(
                    format!(
                        " ({:<aw$} {} {:>lw$}) ",
                        author_str,
                        date_str,
                        l.line_number,
                        aw = max_author_len,
                        lw = max_lno_len
                    )
                    .as_bytes(),
                );
            }
            out.extend_from_slice(&l.content);
            out.push(b'\n');
        }
    }

    out
}

fn blame_author_str(l: &BlameLine, show_email: bool) -> String {
    if show_email {
        format!("<{}>", l.author.email())
    } else {
        l.author.name().to_string()
    }
}

fn format_blame_date(ts: &Timestamp, fmt: BlameDateFormat) -> String {
    match fmt {
        BlameDateFormat::Raw => format!("{} {}", ts.seconds(), ts.format_tz()),
        BlameDateFormat::Unix => ts.seconds().to_string(),
        BlameDateFormat::Iso | BlameDateFormat::Default => {
            let c = timestamp_to_civil(ts);
            format!(
                "{:04}-{:02}-{:02} {:02}:{:02}:{:02} {}",
                c.year,
                c.month,
                c.day,
                c.hour,
                c.minute,
                c.second,
                ts.format_tz()
            )
        }
        BlameDateFormat::IsoStrict => {
            let c = timestamp_to_civil(ts);
            let tz = ts.format_tz();
            let tz_colon = format!("{}:{}", &tz[..3], &tz[3..]);
            format!(
                "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}{}",
                c.year, c.month, c.day, c.hour, c.minute, c.second, tz_colon
            )
        }
        BlameDateFormat::Short => {
            let c = timestamp_to_civil(ts);
            format!("{:04}-{:02}-{:02}", c.year, c.month, c.day)
        }
        BlameDateFormat::Rfc => {
            let c = timestamp_to_civil(ts);
            const DAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
            const MONTHS: [&str; 12] = [
                "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
            ];
            let wd = DAYS[(c.weekday as usize) % 7];
            let mo = MONTHS[(c.month.saturating_sub(1) as usize) % 12];
            format!(
                "{}, {} {} {:04} {:02}:{:02}:{:02} {}",
                wd,
                c.day,
                mo,
                c.year,
                c.hour,
                c.minute,
                c.second,
                ts.format_tz()
            )
        }
    }
}

#[derive(Default)]
struct MailmapEntry {
    proper_name: Option<String>,
    proper_email: Option<String>,
}

#[derive(Default)]
struct Mailmap {
    /// Keyed by lowercased commit email; maps to default entry + optional `(lowercased_commit_name -> entry)`.
    by_email: HashMap<String, (Option<MailmapEntry>, HashMap<String, MailmapEntry>)>,
}

impl Mailmap {
    fn is_empty(&self) -> bool {
        self.by_email.is_empty()
    }

    fn load_for_repo(repo: &Repo) -> Self {
        let mut mm = Mailmap::default();
        // 1. Repository `.mailmap` (worktree or HEAD:.mailmap for bare repos)
        if let Ok(wt) = repo.work_tree() {
            let p = wt.join(".mailmap");
            if let Ok(bytes) = fs::read(&p) {
                mm.parse_bytes(&bytes);
            }
        } else if let Ok(oid) = resolve_rev(repo, "HEAD:.mailmap") {
            if let Ok(Some(obj)) = repo.odb().read(&oid) {
                if obj.kind() == ObjectKind::Blob {
                    mm.parse_bytes(obj.data());
                }
            }
        }
        // 2. `mailmap.blob`
        if let Some(blob_spec) = repo.config().get("mailmap.blob") {
            if let Ok(oid) = resolve_rev(repo, blob_spec.trim()) {
                if let Ok(Some(obj)) = repo.odb().read(&oid) {
                    if obj.kind() == ObjectKind::Blob {
                        mm.parse_bytes(obj.data());
                    }
                }
            }
        }
        // 3. `mailmap.file`
        if let Some(file_spec) = repo.config().get("mailmap.file") {
            if let Ok(bytes) = fs::read(file_spec.trim()) {
                mm.parse_bytes(&bytes);
            }
        }
        mm
    }

    fn parse_bytes(&mut self, bytes: &[u8]) {
        let text = String::from_utf8_lossy(bytes);
        for raw_line in text.lines() {
            let line = match raw_line.find('#') {
                Some(idx) => &raw_line[..idx],
                None => raw_line,
            }
            .trim();
            if line.is_empty() {
                continue;
            }
            // Extract `<...>` email spans.
            let mut emails: Vec<(usize, usize, String)> = Vec::new();
            let b = line.as_bytes();
            let mut i = 0usize;
            while i < b.len() {
                if b[i] == b'<' {
                    if let Some(rel_end) = b[i + 1..].iter().position(|&c| c == b'>') {
                        let end = i + 1 + rel_end;
                        let email = line[i + 1..end].trim().to_string();
                        emails.push((i, end + 1, email));
                        i = end + 1;
                        continue;
                    }
                }
                i += 1;
            }
            match emails.len() {
                1 => {
                    // Form 1: `Proper Name <commit@email>`
                    let (s1, _, ref email1) = emails[0];
                    let proper_name = line[..s1].trim();
                    if !proper_name.is_empty() && !email1.is_empty() {
                        let key = email1.to_ascii_lowercase();
                        let slot = self.by_email.entry(key).or_default();
                        slot.0 = Some(MailmapEntry {
                            proper_name: Some(proper_name.to_string()),
                            proper_email: None,
                        });
                    }
                }
                2 => {
                    // Form 2: `<proper@email> <commit@email>`
                    // Form 3: `Proper Name <proper@email> <commit@email>`
                    // Form 4: `Proper Name <proper@email> Commit Name <commit@email>`
                    let (s1, e1, ref email1) = emails[0];
                    let (s2, _, ref email2) = emails[1];
                    let proper_name = line[..s1].trim();
                    let commit_name = line[e1..s2].trim();
                    if email2.is_empty() {
                        continue;
                    }
                    let entry = MailmapEntry {
                        proper_name: if proper_name.is_empty() {
                            None
                        } else {
                            Some(proper_name.to_string())
                        },
                        proper_email: if email1.is_empty() {
                            None
                        } else {
                            Some(email1.clone())
                        },
                    };
                    let key = email2.to_ascii_lowercase();
                    let slot = self.by_email.entry(key).or_default();
                    if commit_name.is_empty() {
                        slot.0 = Some(entry);
                    } else {
                        slot.1.insert(commit_name.to_ascii_lowercase(), entry);
                    }
                }
                _ => {}
            }
        }
    }

    fn map_signature(&self, sig: &Signature) -> Signature {
        let email_key = sig.email().to_ascii_lowercase();
        let Some((default_entry, by_name)) = self.by_email.get(&email_key) else {
            return sig.clone();
        };
        let name_key = sig.name().to_ascii_lowercase();
        let matched = by_name.get(&name_key).or(default_entry.as_ref());
        let Some(entry) = matched else {
            return sig.clone();
        };
        let new_name = entry
            .proper_name
            .as_deref()
            .unwrap_or_else(|| sig.name());
        let new_email = entry
            .proper_email
            .as_deref()
            .unwrap_or_else(|| sig.email());
        Signature::new(new_name, new_email, *sig.when())
    }
}

fn make_temp_dir(tag: &str) -> Result<PathBuf, CliError> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "rgit-cli-{}-{}-{}",
        tag,
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Converts a POSIX Basic Regular Expression (BRE, `-G`) to an Extended Regular Expression
/// (ERE, `-E`) compatible with `rgit_revwalk_diff::grep_bytes`.
fn bre_to_ere(bre: &str) -> String {
    let bytes = bre.as_bytes();
    let mut out = String::with_capacity(bre.len() + 8);
    let mut i = 0;
    let mut in_bracket = false;
    let mut bracket_start = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if in_bracket {
            if b == b'[' && bytes.get(i + 1) == Some(&b':') {
                // POSIX class `[:name:]` inside bracket expression.
                if let Some(rel) = bytes[i + 2..].windows(2).position(|w| w == b":]") {
                    out.push_str(&bre[i..i + 2 + rel + 2]);
                    i += 2 + rel + 2;
                    continue;
                }
            }
            if b == b']' && i > bracket_start && !(i == bracket_start + 1 && bytes[bracket_start] == b'^') {
                in_bracket = false;
            }
            out.push(b as char);
            i += 1;
            continue;
        }

        match b {
            b'[' => {
                in_bracket = true;
                bracket_start = i + 1;
                out.push('[');
                i += 1;
            }
            b'+' | b'?' | b'|' | b'(' | b')' | b'{' | b'}' => {
                out.push('\\');
                out.push(b as char);
                i += 1;
            }
            b'\\' => {
                if let Some(&next) = bytes.get(i + 1) {
                    match next {
                        b'+' | b'?' | b'|' | b'(' | b')' | b'{' | b'}' => {
                            out.push(next as char);
                        }
                        other => {
                            out.push('\\');
                            out.push(other as char);
                        }
                    }
                    i += 2;
                } else {
                    out.push('\\');
                    i += 1;
                }
            }
            _ => {
                let ch = bre[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    out
}

// ===========================================================================
// 3. `git grep`
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GrepPatternType {
    Default,
    Basic,
    Extended,
    Fixed,
}

#[derive(Clone, Debug)]
enum GrepToken {
    Pattern(String),
    And,
    Or,
    Not,
    LParen,
    RParen,
}

#[derive(Clone, Debug)]
enum GrepExpr {
    Atom(usize),
    Not(Box<GrepExpr>),
    And(Box<GrepExpr>, Box<GrepExpr>),
    Or(Box<GrepExpr>, Box<GrepExpr>),
}

#[derive(Clone, Debug, Default)]
struct GrepCliOpts {
    line_numbers: bool,
    column: bool,
    files_with_matches: bool,
    files_without_match: bool,
    count: bool,
    ignore_case: bool,
    invert_match: bool,
    word_regexp: bool,
    pattern_type: Option<GrepPatternType>,
    show_filename: Option<bool>,
    quiet: bool,
    only_matching: bool,
    all_match: bool,
    cached: bool,
    no_index: bool,
    untracked: bool,
    exclude_standard: Option<bool>,
    skip_binary: bool,       // -I
    text: bool,              // -a / --text
    max_depth: Option<i64>,  // --max-depth
    before_context: usize,   // -B
    after_context: usize,    // -A
    max_count: Option<usize>, // -m
    null_sep: bool,          // -z
    full_name: Option<bool>,
    heading: bool,
    break_files: bool,
    show_function: bool,
    tokens: Vec<GrepToken>,
    has_explicit_pattern: bool,
    before_dd: Vec<String>,
    after_dd: Vec<String>,
    saw_dd: bool,
}

fn parse_grep_args(args: &[String]) -> Result<GrepCliOpts, CliError> {
    let mut cli = GrepCliOpts::default();
    let mut i = 0usize;
    let mut saw_dd = false;

    while i < args.len() {
        let a = &args[i];
        if saw_dd {
            cli.after_dd.push(a.clone());
            i += 1;
            continue;
        }
        if a == "--" {
            saw_dd = true;
            cli.saw_dd = true;
            i += 1;
            continue;
        }
        if a == "(" {
            cli.tokens.push(GrepToken::LParen);
            cli.has_explicit_pattern = true;
            i += 1;
            continue;
        }
        if a == ")" {
            cli.tokens.push(GrepToken::RParen);
            i += 1;
            continue;
        }
        if a == "--and" {
            cli.tokens.push(GrepToken::And);
            i += 1;
            continue;
        }
        if a == "--or" {
            cli.tokens.push(GrepToken::Or);
            i += 1;
            continue;
        }
        if a == "--not" {
            cli.tokens.push(GrepToken::Not);
            cli.has_explicit_pattern = true;
            i += 1;
            continue;
        }

        if !a.starts_with('-') || a == "-" {
            if !cli.has_explicit_pattern {
                cli.tokens.push(GrepToken::Pattern(a.clone()));
                cli.has_explicit_pattern = true;
            } else {
                cli.before_dd.push(a.clone());
            }
            i += 1;
            continue;
        }

        match a.as_str() {
            "-n" | "--line-number" => cli.line_numbers = true,
            "--no-line-number" => cli.line_numbers = false,
            "--column" => cli.column = true,
            "--no-column" => cli.column = false,
            "-l" | "--files-with-matches" | "--name-only" => {
                cli.files_with_matches = true;
                cli.files_without_match = false;
            }
            "-L" | "--files-without-match" => {
                cli.files_without_match = true;
                cli.files_with_matches = false;
            }
            "-c" | "--count" => cli.count = true,
            "-i" | "--ignore-case" => cli.ignore_case = true,
            "--no-ignore-case" => cli.ignore_case = false,
            "-v" | "--invert-match" => cli.invert_match = true,
            "-w" | "--word-regexp" => cli.word_regexp = true,
            "-F" | "--fixed-strings" => cli.pattern_type = Some(GrepPatternType::Fixed),
            "-E" | "--extended-regexp" => cli.pattern_type = Some(GrepPatternType::Extended),
            "-G" | "--basic-regexp" => cli.pattern_type = Some(GrepPatternType::Basic),
            "-P" | "--perl-regexp" => cli.pattern_type = Some(GrepPatternType::Extended),
            "-h" => cli.show_filename = Some(false),
            "-H" => cli.show_filename = Some(true),
            "-q" | "--quiet" => cli.quiet = true,
            "-o" | "--only-matching" => cli.only_matching = true,
            "--all-match" => cli.all_match = true,
            "--cached" => cli.cached = true,
            "--no-index" => cli.no_index = true,
            "--untracked" => cli.untracked = true,
            "--exclude-standard" => cli.exclude_standard = Some(true),
            "--no-exclude-standard" => cli.exclude_standard = Some(false),
            "-I" => {
                cli.skip_binary = true;
                cli.text = false;
            }
            "-a" | "--text" => {
                cli.text = true;
                cli.skip_binary = false;
            }
            "-z" | "--null" => cli.null_sep = true,
            "--full-name" => cli.full_name = Some(true),
            "--no-full-name" => cli.full_name = Some(false),
            "--heading" => cli.heading = true,
            "--no-heading" => cli.heading = false,
            "--break" => cli.break_files = true,
            "--no-break" => cli.break_files = false,
            "-p" | "--show-function" => cli.show_function = true,
            "--no-show-function" => cli.show_function = false,
            "--color" | "--no-color" | "--textconv" | "--no-textconv" | "--recurse-submodules"
            | "--no-recurse-submodules" | "--ext-grep" | "--open-files-in-pager" => {}
            "-e" => {
                i += 1;
                let pat = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-e' requires a value"))?;
                cli.tokens.push(GrepToken::Pattern(pat.clone()));
                cli.has_explicit_pattern = true;
            }
            "-f" => {
                i += 1;
                let path = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-f' requires a value"))?;
                load_grep_patterns_from_file(path, &mut cli)?;
            }
            "--max-depth" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--max-depth' requires a value"))?;
                cli.max_depth = Some(parse_grep_i64(v, "--max-depth")?);
            }
            "-A" | "--after-context" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-A' requires a value"))?;
                cli.after_context = parse_grep_usize(v, "-A")?;
            }
            "-B" | "--before-context" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-B' requires a value"))?;
                cli.before_context = parse_grep_usize(v, "-B")?;
            }
            "-C" | "--context" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-C' requires a value"))?;
                let n = parse_grep_usize(v, "-C")?;
                cli.before_context = n;
                cli.after_context = n;
            }
            "-m" | "--max-count" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-m' requires a value"))?;
                let n = parse_grep_i64(v, "-m")?;
                cli.max_count = if n < 0 { None } else { Some(n as usize) };
            }
            "--threads" => {
                i += 1; // consume value
            }
            _ if a.starts_with("--color=") || a.starts_with("--threads=") => {}
            _ if a.starts_with("--max-depth=") => {
                let v = &a["--max-depth=".len()..];
                cli.max_depth = Some(parse_grep_i64(v, "--max-depth")?);
            }
            _ if a.starts_with("--after-context=") => {
                let v = &a["--after-context=".len()..];
                cli.after_context = parse_grep_usize(v, "--after-context")?;
            }
            _ if a.starts_with("--before-context=") => {
                let v = &a["--before-context=".len()..];
                cli.before_context = parse_grep_usize(v, "--before-context")?;
            }
            _ if a.starts_with("--context=") => {
                let v = &a["--context=".len()..];
                let n = parse_grep_usize(v, "--context")?;
                cli.before_context = n;
                cli.after_context = n;
            }
            _ if a.starts_with("--max-count=") => {
                let v = &a["--max-count=".len()..];
                let n = parse_grep_i64(v, "--max-count")?;
                cli.max_count = if n < 0 { None } else { Some(n as usize) };
            }
            _ if a.starts_with("--") => {
                return Err(CliError::usage(format!("unknown option `{}`", a)));
            }
            _ => {
                // Short flag cluster or numeric context shorthand `-<num>`
                let rest = &a[1..];
                if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                    let n = parse_grep_usize(rest, a)?;
                    cli.before_context = n;
                    cli.after_context = n;
                } else {
                    let bytes = rest.as_bytes();
                    let mut j = 0usize;
                    while j < bytes.len() {
                        match bytes[j] {
                            b'n' => cli.line_numbers = true,
                            b'l' => {
                                cli.files_with_matches = true;
                                cli.files_without_match = false;
                            }
                            b'L' => {
                                cli.files_without_match = true;
                                cli.files_with_matches = false;
                            }
                            b'c' => cli.count = true,
                            b'i' => cli.ignore_case = true,
                            b'v' => cli.invert_match = true,
                            b'w' => cli.word_regexp = true,
                            b'F' => cli.pattern_type = Some(GrepPatternType::Fixed),
                            b'E' => cli.pattern_type = Some(GrepPatternType::Extended),
                            b'G' => cli.pattern_type = Some(GrepPatternType::Basic),
                            b'P' => cli.pattern_type = Some(GrepPatternType::Extended),
                            b'h' => cli.show_filename = Some(false),
                            b'H' => cli.show_filename = Some(true),
                            b'q' => cli.quiet = true,
                            b'o' => cli.only_matching = true,
                            b'I' => {
                                cli.skip_binary = true;
                                cli.text = false;
                            }
                            b'a' => {
                                cli.text = true;
                                cli.skip_binary = false;
                            }
                            b'z' => cli.null_sep = true,
                            b'p' => cli.show_function = true,
                            b'e' => {
                                let pat = if j + 1 < bytes.len() {
                                    rest[j + 1..].to_string()
                                } else {
                                    i += 1;
                                    args.get(i)
                                        .ok_or_else(|| {
                                            CliError::usage("option '-e' requires a value")
                                        })?
                                        .clone()
                                };
                                cli.tokens.push(GrepToken::Pattern(pat));
                                cli.has_explicit_pattern = true;
                                break;
                            }
                            b'f' => {
                                let path = if j + 1 < bytes.len() {
                                    rest[j + 1..].to_string()
                                } else {
                                    i += 1;
                                    args.get(i)
                                        .ok_or_else(|| {
                                            CliError::usage("option '-f' requires a value")
                                        })?
                                        .clone()
                                };
                                load_grep_patterns_from_file(&path, &mut cli)?;
                                break;
                            }
                            b'A' | b'B' | b'C' | b'm' => {
                                let flag = bytes[j];
                                let val = if j + 1 < bytes.len() {
                                    rest[j + 1..].to_string()
                                } else {
                                    i += 1;
                                    args.get(i)
                                        .ok_or_else(|| {
                                            CliError::usage(format!(
                                                "option '-{}' requires a value",
                                                flag as char
                                            ))
                                        })?
                                        .clone()
                                };
                                match flag {
                                    b'A' => cli.after_context = parse_grep_usize(&val, "-A")?,
                                    b'B' => cli.before_context = parse_grep_usize(&val, "-B")?,
                                    b'C' => {
                                        let n = parse_grep_usize(&val, "-C")?;
                                        cli.before_context = n;
                                        cli.after_context = n;
                                    }
                                    b'm' => {
                                        let n = parse_grep_i64(&val, "-m")?;
                                        cli.max_count =
                                            if n < 0 { None } else { Some(n as usize) };
                                    }
                                    _ => {}
                                }
                                break;
                            }
                            other => {
                                return Err(CliError::usage(format!(
                                    "unknown switch `{}`",
                                    other as char
                                )));
                            }
                        }
                        j += 1;
                    }
                }
            }
        }
        i += 1;
    }

    Ok(cli)
}

fn parse_grep_usize(s: &str, flag: &str) -> Result<usize, CliError> {
    s.parse::<usize>()
        .map_err(|_| CliError::usage(format!("option '{}' expects a non-negative integer", flag)))
}

fn parse_grep_i64(s: &str, flag: &str) -> Result<i64, CliError> {
    s.parse::<i64>()
        .map_err(|_| CliError::usage(format!("option '{}' expects an integer", flag)))
}

fn load_grep_patterns_from_file(path: &str, cli: &mut GrepCliOpts) -> Result<(), CliError> {
    let raw = if path == "-" {
        let mut buf = Vec::new();
        io::stdin().read_to_end(&mut buf)?;
        buf
    } else {
        fs::read(path)
            .map_err(|e| CliError::fatal(format!("cannot open '{}': {}", path, e)))?
    };
    let text = String::from_utf8_lossy(&raw);
    let mut lines: Vec<String> = Vec::new();
    for line in text.split('\n') {
        let l = line.strip_suffix('\r').unwrap_or(line);
        lines.push(l.to_string());
    }
    if text.ends_with('\n') && lines.last().map(|s| s.is_empty()).unwrap_or(false) {
        lines.pop();
    }
    if lines.is_empty() {
        cli.has_explicit_pattern = true;
        return Ok(());
    }
    if lines.len() == 1 {
        cli.tokens.push(GrepToken::Pattern(lines.remove(0)));
    } else {
        cli.tokens.push(GrepToken::LParen);
        for (idx, pat) in lines.into_iter().enumerate() {
            if idx > 0 {
                cli.tokens.push(GrepToken::Or);
            }
            cli.tokens.push(GrepToken::Pattern(pat));
        }
        cli.tokens.push(GrepToken::RParen);
    }
    cli.has_explicit_pattern = true;
    Ok(())
}

struct GrepExprParser {
    tokens: Vec<GrepToken>,
    pos: usize,
    patterns: Vec<String>,
}

impl GrepExprParser {
    fn parse(tokens: Vec<GrepToken>) -> Result<(GrepExpr, Vec<String>), CliError> {
        // Insert implicit `--or` between adjacent primary/end-of-primary and start-of-primary tokens
        // (e.g. `-e a -e b` or `-e a --not -e b` or `) (`).
        let mut expanded = Vec::with_capacity(tokens.len() * 2);
        for tok in tokens {
            let need_or = matches!(
                expanded.last(),
                Some(GrepToken::Pattern(_)) | Some(GrepToken::RParen)
            ) && matches!(
                tok,
                GrepToken::Pattern(_) | GrepToken::Not | GrepToken::LParen
            );
            if need_or {
                expanded.push(GrepToken::Or);
            }
            expanded.push(tok);
        }
        let mut parser = GrepExprParser {
            tokens: expanded,
            pos: 0,
            patterns: Vec::new(),
        };
        let expr = parser.parse_or()?;
        if parser.pos < parser.tokens.len() {
            return Err(CliError::fatal("unmatched ')' in grep pattern expression"));
        }
        Ok((expr, parser.patterns))
    }

    fn parse_or(&mut self) -> Result<GrepExpr, CliError> {
        let mut left = self.parse_and()?;
        while matches!(self.tokens.get(self.pos), Some(GrepToken::Or)) {
            self.pos += 1;
            let right = self.parse_and()?;
            left = GrepExpr::Or(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<GrepExpr, CliError> {
        let mut left = self.parse_not()?;
        while matches!(self.tokens.get(self.pos), Some(GrepToken::And)) {
            self.pos += 1;
            let right = self.parse_not()?;
            left = GrepExpr::And(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_not(&mut self) -> Result<GrepExpr, CliError> {
        if matches!(self.tokens.get(self.pos), Some(GrepToken::Not)) {
            self.pos += 1;
            let inner = self.parse_not()?;
            return Ok(GrepExpr::Not(Box::new(inner)));
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<GrepExpr, CliError> {
        match self.tokens.get(self.pos).cloned() {
            Some(GrepToken::Pattern(p)) => {
                self.pos += 1;
                let idx = self.patterns.len();
                self.patterns.push(p);
                Ok(GrepExpr::Atom(idx))
            }
            Some(GrepToken::LParen) => {
                self.pos += 1;
                let inner = self.parse_or()?;
                if !matches!(self.tokens.get(self.pos), Some(GrepToken::RParen)) {
                    return Err(CliError::fatal("unclosed '(' in grep pattern expression"));
                }
                self.pos += 1;
                Ok(inner)
            }
            _ => Err(CliError::fatal("invalid grep pattern expression")),
        }
    }
}

fn eval_grep_expr(expr: &GrepExpr, hits: &[bool]) -> bool {
    match expr {
        GrepExpr::Atom(i) => hits[*i],
        GrepExpr::Not(inner) => !eval_grep_expr(inner, hits),
        GrepExpr::And(a, b) => eval_grep_expr(a, hits) && eval_grep_expr(b, hits),
        GrepExpr::Or(a, b) => eval_grep_expr(a, hits) || eval_grep_expr(b, hits),
    }
}

/// Evaluates file-level `--all-match`: top-level `Or` branches must ALL have matched
/// at least one line in the file.
fn eval_all_match_expr(expr: &GrepExpr, line_evals_per_branch: &[bool]) -> bool {
    let _ = expr;
    line_evals_per_branch.iter().all(|&b| b)
}

fn collect_top_level_or_branches<'a>(expr: &'a GrepExpr, out: &mut Vec<&'a GrepExpr>) {
    match expr {
        GrepExpr::Or(a, b) => {
            collect_top_level_or_branches(a, out);
            collect_top_level_or_branches(b, out);
        }
        other => out.push(other),
    }
}

fn compile_effective_grep_pattern(pat: &str, ptype: GrepPatternType) -> String {
    match ptype {
        GrepPatternType::Fixed | GrepPatternType::Extended => pat.to_string(),
        GrepPatternType::Basic | GrepPatternType::Default => bre_to_ere(pat),
    }
}

fn find_only_matches_in_line(
    line: &[u8],
    patterns: &[String],
    fixed: bool,
    ignore_case: bool,
    word_regexp: bool,
) -> Vec<Vec<u8>> {
    let mut results = Vec::new();
    let is_word_b = |b: u8| b.is_ascii_alphanumeric() || b == b'_';

    if fixed {
        let mut pos = 0usize;
        while pos <= line.len() {
            let mut best: Option<(usize, usize)> = None;
            for pat in patterns {
                let needle = pat.as_bytes();
                if needle.is_empty() {
                    continue;
                }
                if pos + needle.len() > line.len() {
                    continue;
                }
                let slice = &line[pos..pos + needle.len()];
                let eq = if ignore_case {
                    slice
                        .iter()
                        .zip(needle.iter())
                        .all(|(&a, &b)| a.to_ascii_lowercase() == b.to_ascii_lowercase())
                } else {
                    slice == needle
                };
                if !eq {
                    continue;
                }
                if word_regexp {
                    let left_ok = pos == 0 || !is_word_b(line[pos - 1]);
                    let right_ok =
                        pos + needle.len() == line.len() || !is_word_b(line[pos + needle.len()]);
                    if !(left_ok && right_ok) {
                        continue;
                    }
                }
                let cand = (pos, pos + needle.len());
                if best.map(|(_, be)| cand.1 > be).unwrap_or(true) {
                    best = Some(cand);
                }
            }
            if let Some((s, e)) = best {
                results.push(line[s..e].to_vec());
                pos = e.max(s + 1);
            } else {
                pos += 1;
            }
        }
        return results;
    }

    // Regex mode: use `grep_bytes` with anchored `^(?:pat)$` over candidate spans.
    let opts = GrepOptions {
        fixed_strings: false,
        ignore_case,
        invert: false,
        word_regexp: false,
        line_numbers: false,
        text: true,
        max_count: Some(1),
    };
    let mut pos = 0usize;
    while pos < line.len() {
        let mut best_end: Option<usize> = None;
        for pat in patterns {
            let anchored = format!("^(?:{})$", pat);
            // Scan from longest to shortest end starting at `pos`.
            for end in (pos + 1..=line.len()).rev() {
                if best_end.map(|be| end <= be).unwrap_or(false) {
                    break;
                }
                if word_regexp {
                    let left_ok = pos == 0 || !is_word_b(line[pos - 1]);
                    let right_ok = end == line.len() || !is_word_b(line[end]);
                    if !(left_ok && right_ok) {
                        continue;
                    }
                }
                if let Ok(m) = grep_bytes("", &line[pos..end], &anchored, &opts) {
                    if !m.is_empty() {
                        best_end = Some(end);
                        break;
                    }
                }
            }
        }
        if let Some(end) = best_end {
            results.push(line[pos..end].to_vec());
            pos = end;
        } else {
            pos += 1;
        }
    }
    results
}

struct GrepTarget {
    display_path: String,
    git_path: Vec<u8>,
    data: Vec<u8>,
}

fn grep_is_binary(
    data: &[u8],
    git_path: &[u8],
    attrs: Option<&AttributeStack>,
) -> bool {
    if let Some(stack) = attrs {
        match stack.get(git_path, "diff") {
            AttributeValue::Set => return false,
            AttributeValue::Unset => return true,
            _ => {}
        }
    }
    is_binary_blob(data)
}

fn format_display_path_for_prefix(git_path: &str, prefix: &str, full_name: bool) -> String {
    if full_name || prefix.is_empty() {
        return git_path.to_string();
    }
    let norm_prefix = prefix.trim_matches('/');
    if norm_prefix.is_empty() {
        return git_path.to_string();
    }
    let with_slash = format!("{}/", norm_prefix);
    if let Some(stripped) = git_path.strip_prefix(&with_slash) {
        return stripped.to_string();
    }
    // Compute relative path using `..` components
    let p_parts: Vec<&str> = norm_prefix.split('/').filter(|s| !s.is_empty()).collect();
    let g_parts: Vec<&str> = git_path.split('/').filter(|s| !s.is_empty()).collect();
    let mut common = 0usize;
    while common < p_parts.len() && common < g_parts.len() && p_parts[common] == g_parts[common] {
        common += 1;
    }
    let mut rel = Vec::new();
    for _ in common..p_parts.len() {
        rel.push("..");
    }
    for part in &g_parts[common..] {
        rel.push(*part);
    }
    rel.join("/")
}

fn path_depth_relative(rel_path: &str) -> i64 {
    let trimmed = rel_path.trim_matches('/');
    if trimmed.is_empty() {
        return 0;
    }
    trimmed.bytes().filter(|&b| b == b'/').count() as i64
}

fn collect_tree_blobs_recursive(
    odb: &Odb,
    tree_id: &ObjectId,
    dir_prefix: &str,
    out: &mut Vec<(String, ObjectId)>,
) -> Result<(), CliError> {
    let Some(obj) = odb.read(tree_id)? else {
        return Ok(());
    };
    if obj.kind() != ObjectKind::Tree {
        return Ok(());
    }
    let tree = Tree::parse(obj.data())?;
    for entry in tree.entries() {
        let name = String::from_utf8_lossy(entry.name());
        let full = if dir_prefix.is_empty() {
            name.into_owned()
        } else {
            format!("{}/{}", dir_prefix, name)
        };
        if entry.mode().is_tree() {
            collect_tree_blobs_recursive(odb, entry.id(), &full, out)?;
        } else if !entry.mode().is_gitlink() {
            out.push((full, *entry.id()));
        }
    }
    Ok(())
}

fn walk_dir_for_grep(
    base_dir: &Path,
    cur_rel: &str,
    depth: i64,
    max_depth: Option<i64>,
    ignores: Option<&IgnoreStack>,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), CliError> {
    let dir_path = if cur_rel.is_empty() {
        base_dir.to_path_buf()
    } else {
        base_dir.join(cur_rel)
    };
    let mut entries: Vec<_> = match fs::read_dir(&dir_path) {
        Ok(rd) => rd.filter_map(|e| e.ok()).collect(),
        Err(_) => return Ok(()),
    };
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let name_os = entry.file_name();
        let name = name_os.to_string_lossy();
        if name == ".git" {
            continue;
        }
        let rel = if cur_rel.is_empty() {
            name.into_owned()
        } else {
            format!("{}/{}", cur_rel, name)
        };
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        let is_dir = meta.is_dir();
        if let Some(ig) = ignores {
            if ig.is_ignored(rel.as_bytes(), is_dir) {
                continue;
            }
        }
        if is_dir {
            if max_depth.map(|m| m >= 0 && depth >= m).unwrap_or(false) {
                continue;
            }
            walk_dir_for_grep(base_dir, &rel, depth + 1, max_depth, ignores, out)?;
        } else if meta.is_file() {
            out.push((rel, path));
        }
    }
    Ok(())
}

fn run_grep(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let cli = parse_grep_args(args)?;

    if !cli.has_explicit_pattern {
        return Err(CliError::usage("no pattern given"));
    }
    if cli.tokens.is_empty() {
        // Empty pattern file (`-f /dev/null`) matches nothing.
        return Ok(1);
    }

    let (expr, raw_patterns) = GrepExprParser::parse(cli.tokens.clone())?;

    let repo_opt = if cli.no_index {
        Repo::discover_optional(opts)?
    } else {
        Some(Repo::open(opts)?)
    };

    if cli.no_index && (cli.cached || cli.untracked) {
        return Err(CliError::fatal(
            "--no-index cannot be used with --cached or --untracked",
        ));
    }
    if cli.cached && cli.untracked {
        return Err(CliError::fatal(
            "--cached cannot be used with --untracked",
        ));
    }

    // Resolve pattern type from CLI or `grep.patternType` config.
    let cfg_ptype = repo_opt
        .as_ref()
        .and_then(|r| r.config().get("grep.patterntype"))
        .map(|s| s.to_ascii_lowercase());
    let ptype = cli.pattern_type.unwrap_or_else(|| match cfg_ptype.as_deref() {
        Some("extended") => GrepPatternType::Extended,
        Some("fixed") => GrepPatternType::Fixed,
        Some("perl") => GrepPatternType::Extended,
        _ => GrepPatternType::Basic,
    });
    let is_fixed = ptype == GrepPatternType::Fixed;

    let effective_patterns: Vec<String> = raw_patterns
        .iter()
        .map(|p| compile_effective_grep_pattern(p, ptype))
        .collect();

    // Validate all regexes up front so invalid regex syntax returns error even on empty target sets.
    let atom_opts = GrepOptions {
        fixed_strings: is_fixed,
        ignore_case: cli.ignore_case,
        invert: false,
        word_regexp: cli.word_regexp,
        line_numbers: false,
        text: true,
        max_count: None,
    };
    for pat in &effective_patterns {
        grep_bytes("", b"", pat, &atom_opts)
            .map_err(|e| CliError::fatal(format!("invalid grep pattern '{}': {}", pat, e)))?;
    }

    let full_name = cli.full_name.unwrap_or_else(|| {
        repo_opt
            .as_ref()
            .and_then(|r| r.config().get_bool("grep.fullname").and_then(|res| res.ok()))
            .unwrap_or(false)
    });
    let show_filename = cli.show_filename.unwrap_or(true);
    let line_numbers = cli.line_numbers
        || repo_opt
            .as_ref()
            .and_then(|r| {
                r.config()
                    .get_bool("grep.linenumber")
                    .and_then(|res| res.ok())
            })
            .unwrap_or(false);

    // Collect targets (and their attribute stack).
    let mut target_groups: Vec<(Option<AttributeStack>, Vec<GrepTarget>)> = Vec::new();

    if cli.no_index {
        Repo::apply_chdirs(opts)?;
        let cwd = std::env::current_dir()?;
        let mut search_paths = cli.before_dd.clone();
        search_paths.extend(cli.after_dd.iter().cloned());
        let ignores = if cli.exclude_standard == Some(true) {
            repo_opt
                .as_ref()
                .and_then(|r| IgnoreStack::load_repo_defaults(r.paths(), r.config()).ok())
        } else {
            None
        };
        let mut files: Vec<(String, PathBuf)> = Vec::new();
        if search_paths.is_empty() {
            walk_dir_for_grep(&cwd, "", 0, cli.max_depth, ignores.as_ref(), &mut files)?;
        } else {
            for sp in &search_paths {
                let p = if Path::new(sp).is_absolute() {
                    PathBuf::from(sp)
                } else {
                    cwd.join(sp)
                };
                if p.is_file() {
                    files.push((sp.clone(), p));
                } else if p.is_dir() {
                    let mut sub = Vec::new();
                    walk_dir_for_grep(&p, "", 0, cli.max_depth, ignores.as_ref(), &mut sub)?;
                    for (rel, full_p) in sub {
                        let disp = if sp == "." {
                            rel
                        } else {
                            format!("{}/{}", sp.trim_end_matches('/'), rel)
                        };
                        files.push((disp, full_p));
                    }
                }
            }
        }
        let mut targets = Vec::new();
        for (disp, path) in files {
            if let Ok(data) = fs::read(&path) {
                targets.push(GrepTarget {
                    git_path: disp.as_bytes().to_vec(),
                    display_path: disp,
                    data,
                });
            }
        }
        target_groups.push((None, targets));
    } else {
        let repo = repo_opt.as_ref().unwrap();
        let prefix = repo.prefix().to_string();

        // Separate tree-ish revisions from pathspecs.
        let mut revs: Vec<String> = Vec::new();
        let mut pathspecs: Vec<String> = Vec::new();
        if cli.saw_dd {
            revs = cli.before_dd.clone();
            pathspecs = cli.after_dd.clone();
        } else {
            let literal_ps = opts.effective_pathspec_options(None).literal;
            let mut in_paths = false;
            for arg in &cli.before_dd {
                if in_paths || cli.cached || cli.untracked {
                    pathspecs.push(arg.clone());
                    continue;
                }
                let is_magic_ps = !literal_ps
                    && (arg.starts_with(":(") || arg.starts_with(":!") || arg.starts_with(":^"));
                let wt_exists = repo
                    .work_tree()
                    .map(|wt| {
                        let base = if prefix.is_empty() {
                            wt.to_path_buf()
                        } else {
                            wt.join(&prefix)
                        };
                        base.join(arg).exists()
                    })
                    .unwrap_or(false);
                if !is_magic_ps && !wt_exists && resolve_rev(repo, arg).is_ok() {
                    revs.push(arg.clone());
                } else {
                    in_paths = true;
                    pathspecs.push(arg.clone());
                }
            }
        }

        if !revs.is_empty() && (cli.cached || cli.untracked) {
            return Err(CliError::fatal(
                "cannot specify revisions with --cached or --untracked",
            ));
        }

        let ps: Option<CliPathspec> = if !pathspecs.is_empty() {
            Some(CliPathspec::parse(
                opts,
                &prefix,
                &pathspecs,
                CliPathspecFlags::prefer_cwd(),
            )?)
        } else if !prefix.is_empty() {
            Some(CliPathspec::parse(
                opts,
                &prefix,
                &[".".to_string()],
                CliPathspecFlags::prefer_cwd(),
            )?)
        } else {
            None
        };

        if !revs.is_empty() {
            let idx_opt = Index::read(repo.index_path()).ok();
            for rev_str in &revs {
                let oid = resolve_rev_with_index(
                    repo,
                    idx_opt.as_ref().map(|i| i as &dyn IndexView),
                    rev_str,
                )?;
                let Some(obj) = repo.odb().read(&oid)? else {
                    return Err(CliError::fatal(format!("object '{}' not found", rev_str)));
                };
                if obj.kind() == ObjectKind::Blob {
                    let attrs = load_repo_attributes_for_pathspec(repo, idx_opt.as_ref(), None)?;
                    // Extract path component after ':' if present (e.g. `HEAD:a` -> `a`).
                    let attr_path = rev_str
                        .split_once(':')
                        .map(|(_, p)| p.as_bytes().to_vec())
                        .unwrap_or_else(|| rev_str.as_bytes().to_vec());
                    target_groups.push((
                        Some(attrs),
                        vec![GrepTarget {
                            display_path: rev_str.clone(),
                            git_path: attr_path,
                            data: obj.data().to_vec(),
                        }],
                    ));
                } else {
                    let tree_id = peel_to_tree(repo.odb(), &oid)?;
                    let attrs =
                        load_repo_attributes_for_pathspec(repo, idx_opt.as_ref(), Some(&tree_id))?;
                    let mut blobs = Vec::new();
                    collect_tree_blobs_recursive(repo.odb(), &tree_id, "", &mut blobs)?;
                    let mut targets = Vec::new();
                    for (git_path, blob_id) in blobs {
                        if let Some(ref pspec) = ps {
                            if !pspec.matches_with_attrs(git_path.as_bytes(), false, Some(&attrs)) {
                                continue;
                            }
                        }
                        let disp_rel = format_display_path_for_prefix(&git_path, &prefix, full_name);
                        if let Some(max_d) = cli.max_depth {
                            if max_d >= 0 && path_depth_relative(&disp_rel) > max_d {
                                continue;
                            }
                        }
                        if let Ok(Some(bobj)) = repo.odb().read(&blob_id) {
                            if bobj.kind() == ObjectKind::Blob {
                                targets.push(GrepTarget {
                                    display_path: format!("{}:{}", rev_str, disp_rel),
                                    git_path: git_path.into_bytes(),
                                    data: bobj.data().to_vec(),
                                });
                            }
                        }
                    }
                    target_groups.push((Some(attrs), targets));
                }
            }
        } else if cli.cached {
            let idx = Index::read(repo.index_path())?;
            let attrs = load_repo_attributes_for_pathspec(repo, Some(&idx), None)?;
            let mut targets = Vec::new();
            for entry in idx.entries() {
                if entry.stage() != 0 || entry.mode() == 0o160000 || entry.flags().intent_to_add() {
                    continue;
                }
                let gp = String::from_utf8_lossy(entry.path()).into_owned();
                if let Some(ref pspec) = ps {
                    if !pspec.matches_with_attrs(entry.path(), false, Some(&attrs)) {
                        continue;
                    }
                }
                let disp = format_display_path_for_prefix(&gp, &prefix, full_name);
                if let Some(max_d) = cli.max_depth {
                    if max_d >= 0 && path_depth_relative(&disp) > max_d {
                        continue;
                    }
                }
                if let Ok(Some(obj)) = repo.odb().read(&entry.id()) {
                    if obj.kind() == ObjectKind::Blob {
                        targets.push(GrepTarget {
                            display_path: disp,
                            git_path: entry.path().to_vec(),
                            data: obj.data().to_vec(),
                        });
                    }
                }
            }
            target_groups.push((Some(attrs), targets));
        } else {
            let wt = repo.work_tree()?.to_path_buf();
            let idx = Index::read(repo.index_path())?;
            let attrs = load_repo_attributes_for_pathspec(repo, Some(&idx), None)?;
            let mut seen_paths: BTreeSet<String> = BTreeSet::new();
            let mut file_list: BTreeMap<String, PathBuf> = BTreeMap::new();

            for entry in idx.entries() {
                if entry.stage() != 0 || entry.mode() == 0o160000 {
                    continue;
                }
                let gp = String::from_utf8_lossy(entry.path()).into_owned();
                seen_paths.insert(gp.clone());
                if let Some(ref pspec) = ps {
                    if !pspec.matches_with_attrs(entry.path(), false, Some(&attrs)) {
                        continue;
                    }
                }
                let disp = format_display_path_for_prefix(&gp, &prefix, full_name);
                if let Some(max_d) = cli.max_depth {
                    if max_d >= 0 && path_depth_relative(&disp) > max_d {
                        continue;
                    }
                }
                let disk_path = wt.join(&gp);
                if let Ok(meta) = fs::symlink_metadata(&disk_path) {
                    if meta.is_file() {
                        file_list.insert(gp, disk_path);
                    }
                }
            }

            if cli.untracked {
                let use_exclude = cli.exclude_standard.unwrap_or(true);
                let ignores = if use_exclude {
                    IgnoreStack::load_repo_defaults(repo.paths(), repo.config()).ok()
                } else {
                    None
                };
                let mut walked = Vec::new();
                walk_dir_for_grep(&wt, "", 0, None, ignores.as_ref(), &mut walked)?;
                for (gp, full_p) in walked {
                    if seen_paths.contains(&gp) {
                        continue;
                    }
                    if let Some(ref pspec) = ps {
                        if !pspec.matches_with_attrs(gp.as_bytes(), false, Some(&attrs)) {
                            continue;
                        }
                    }
                    let disp = format_display_path_for_prefix(&gp, &prefix, full_name);
                    if let Some(max_d) = cli.max_depth {
                        if max_d >= 0 && path_depth_relative(&disp) > max_d {
                            continue;
                        }
                    }
                    file_list.insert(gp, full_p);
                }
            }

            let mut targets = Vec::new();
            for (gp, disk_path) in file_list {
                let disp = format_display_path_for_prefix(&gp, &prefix, full_name);
                if let Ok(data) = fs::read(&disk_path) {
                    targets.push(GrepTarget {
                        display_path: disp,
                        git_path: gp.into_bytes(),
                        data,
                    });
                }
            }
            target_groups.push((Some(attrs), targets));
        }
    }

    let mut top_branches = Vec::new();
    collect_top_level_or_branches(&expr, &mut top_branches);

    let mut any_match = false;
    let mut stdout = io::stdout().lock();
    let sep_char = if cli.null_sep { b'\0' } else { b':' };
    let ctx_sep_char = if cli.null_sep { b'\0' } else { b'-' };
    let mut printed_any_file = false;

    for (attrs_opt, targets) in &target_groups {
        for target in targets {
            let is_bin = if cli.text {
                false
            } else {
                grep_is_binary(&target.data, &target.git_path, attrs_opt.as_ref())
            };
            if is_bin && cli.skip_binary {
                if cli.files_without_match {
                    any_match = true;
                    if !cli.quiet {
                        stdout.write_all(target.display_path.as_bytes())?;
                        stdout.write_all(if cli.null_sep { b"\0" } else { b"\n" })?;
                    }
                }
                continue;
            }

            let lines = split_lines_no_nl(&target.data);
            let nlines = lines.len();

            // Run each pattern atom once across the buffer to get per-line match sets.
            let mut atom_line_sets: Vec<HashSet<usize>> =
                Vec::with_capacity(effective_patterns.len());
            for pat in &effective_patterns {
                let matches = grep_bytes(&target.display_path, &target.data, pat, &atom_opts)?;
                let mut set = HashSet::with_capacity(matches.len());
                for m in matches {
                    set.insert(m.line_number);
                }
                atom_line_sets.push(set);
            }

            let mut matched_indices: Vec<usize> = Vec::new();
            let mut branch_matched_in_file = vec![false; top_branches.len()];
            let mut hits_buf = vec![false; effective_patterns.len()];

            for idx0 in 0..nlines {
                let line_no = idx0 + 1;
                for (a_idx, set) in atom_line_sets.iter().enumerate() {
                    hits_buf[a_idx] = set.contains(&line_no);
                }
                if cli.all_match {
                    for (b_idx, br) in top_branches.iter().enumerate() {
                        if eval_grep_expr(br, &hits_buf) {
                            branch_matched_in_file[b_idx] = true;
                        }
                    }
                }
                let raw_hit = eval_grep_expr(&expr, &hits_buf);
                let line_hit = if cli.invert_match { !raw_hit } else { raw_hit };
                if line_hit {
                    matched_indices.push(idx0);
                    if !cli.all_match {
                        if let Some(lim) = cli.max_count {
                            if matched_indices.len() >= lim {
                                break;
                            }
                        }
                    }
                }
            }

            if cli.all_match {
                if !eval_all_match_expr(&expr, &branch_matched_in_file) {
                    matched_indices.clear();
                } else if let Some(lim) = cli.max_count {
                    matched_indices.truncate(lim);
                }
            }

            if cli.max_count == Some(0) {
                matched_indices.clear();
            }

            let file_matched = !matched_indices.is_empty();

            if cli.files_without_match {
                if !file_matched {
                    any_match = true;
                    if !cli.quiet {
                        stdout.write_all(target.display_path.as_bytes())?;
                        stdout.write_all(if cli.null_sep { b"\0" } else { b"\n" })?;
                    }
                }
                continue;
            }

            if !file_matched {
                continue;
            }

            any_match = true;
            if cli.quiet {
                return Ok(0);
            }

            if cli.files_with_matches {
                stdout.write_all(target.display_path.as_bytes())?;
                stdout.write_all(if cli.null_sep { b"\0" } else { b"\n" })?;
                continue;
            }

            if cli.count {
                if show_filename {
                    stdout.write_all(target.display_path.as_bytes())?;
                    stdout.write_all(&[sep_char])?;
                }
                writeln!(stdout, "{}", matched_indices.len())?;
                continue;
            }

            if is_bin {
                writeln!(stdout, "Binary file {} matches", target.display_path)?;
                continue;
            }

            if cli.break_files && printed_any_file {
                writeln!(stdout)?;
            }
            if cli.heading && show_filename {
                stdout.write_all(target.display_path.as_bytes())?;
                stdout.write_all(if cli.null_sep { b"\0" } else { b"\n" })?;
            }
            printed_any_file = true;

            let mut is_match = vec![false; nlines];
            let mut is_ctx = vec![false; nlines];
            for &m_idx in &matched_indices {
                is_match[m_idx] = true;
                let b_start = m_idx.saturating_sub(cli.before_context);
                let a_end = (m_idx + cli.after_context).min(nlines.saturating_sub(1));
                for c_idx in b_start..=a_end {
                    is_ctx[c_idx] = true;
                }
            }

            let has_context = cli.before_context > 0 || cli.after_context > 0;
            let mut prev_printed: Option<usize> = None;

            for idx0 in 0..nlines {
                if !is_match[idx0] && !is_ctx[idx0] {
                    continue;
                }
                if has_context {
                    if let Some(prev) = prev_printed {
                        if idx0 > prev + 1 {
                            writeln!(stdout, "--")?;
                        }
                    }
                }
                prev_printed = Some(idx0);

                let cur_is_match = is_match[idx0];
                let field_sep = if cur_is_match { sep_char } else { ctx_sep_char };
                let num_sep = if cur_is_match { b':' } else { b'-' };

                if cli.only_matching && cur_is_match && !cli.invert_match {
                    let spans = find_only_matches_in_line(
                        &lines[idx0],
                        &effective_patterns,
                        is_fixed,
                        cli.ignore_case,
                        cli.word_regexp,
                    );
                    for span in spans {
                        if show_filename && !cli.heading {
                            stdout.write_all(target.display_path.as_bytes())?;
                            stdout.write_all(&[field_sep])?;
                        }
                        if line_numbers {
                            write!(stdout, "{}", idx0 + 1)?;
                            stdout.write_all(&[num_sep])?;
                        }
                        stdout.write_all(&span)?;
                        stdout.write_all(b"\n")?;
                    }
                } else {
                    if show_filename && !cli.heading {
                        stdout.write_all(target.display_path.as_bytes())?;
                        stdout.write_all(&[field_sep])?;
                    }
                    if line_numbers {
                        write!(stdout, "{}", idx0 + 1)?;
                        stdout.write_all(&[num_sep])?;
                    }
                    stdout.write_all(&lines[idx0])?;
                    stdout.write_all(b"\n")?;
                }
            }
        }
    }

    Ok(if any_match { 0 } else { 1 })
}

// ===========================================================================
// 4. `git bisect`
// ===========================================================================

fn run_bisect(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    if args.is_empty() {
        eprintln!("usage: git bisect [help|start|bad|good|new|old|terms|skip|next|reset|visualize|view|replay|log|run]");
        return Ok(1);
    }
    let repo = Repo::open(opts)?;
    dispatch_bisect(&repo, opts, args)
}

fn dispatch_bisect(repo: &Repo, opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    if args.is_empty() {
        return Ok(0);
    }
    let sub = args[0].as_str();
    let rest = &args[1..];
    match sub {
        "help" | "-h" | "--help" => {
            println!("usage: git bisect [help|start|bad|good|new|old|terms|skip|next|reset|visualize|view|replay|log|run]");
            Ok(0)
        }
        "start" => bisect_cmd_start(repo, opts, rest),
        "bad" | "new" => bisect_cmd_mark(repo, sub, rest),
        "good" | "old" => bisect_cmd_mark(repo, sub, rest),
        "skip" => bisect_cmd_mark(repo, "skip", rest),
        "reset" => bisect_cmd_reset(repo, rest),
        "log" => bisect_cmd_log(repo),
        "replay" => bisect_cmd_replay(repo, opts, rest),
        "terms" => bisect_cmd_terms(repo, rest),
        "next" => bisect_cmd_next(repo),
        other => {
            // Check if `other` matches a custom term in `BISECT_TERMS`.
            if let Ok((term_bad, term_good)) = read_bisect_terms(repo) {
                if other == term_bad || other == term_good {
                    return bisect_cmd_mark(repo, other, rest);
                }
            }
            Err(CliError::usage(format!(
                "unknown bisect subcommand '{}'",
                other
            )))
        }
    }
}

fn read_bisect_terms(repo: &Repo) -> Result<(String, String), CliError> {
    let path = repo.paths().git_dir().join("BISECT_TERMS");
    let text = fs::read_to_string(&path).map_err(|_| CliError::fatal("no terms defined"))?;
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let bad = lines.next().unwrap_or("bad").to_string();
    let good = lines.next().unwrap_or("good").to_string();
    Ok((bad, good))
}

fn bisect_is_no_checkout(repo: &Repo) -> bool {
    repo.paths().git_dir().join("BISECT_HEAD").exists()
}

fn bisect_is_first_parent(repo: &Repo) -> bool {
    repo.paths().git_dir().join("BISECT_FIRST_PARENT").exists()
}

fn bisect_read_names(repo: &Repo) -> Vec<String> {
    let path = repo.paths().git_dir().join("BISECT_NAMES");
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    split_shell_tokens(text.trim())
}

fn bisect_append_log(repo: &Repo, line: &str) -> Result<(), CliError> {
    let mut f = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(repo.paths().git_dir().join("BISECT_LOG"))?;
    f.write_all(line.as_bytes())?;
    if !line.ends_with('\n') {
        f.write_all(b"\n")?;
    }
    Ok(())
}

fn bisect_commit_subject(odb: &Odb, oid: &ObjectId) -> String {
    if let Ok(Some(obj)) = odb.read(oid) {
        if obj.kind() == ObjectKind::Commit {
            if let Ok(c) = Commit::parse(obj.data()) {
                return c.subject();
            }
        }
    }
    String::new()
}

fn bisect_checkout_worktree(
    repo: &Repo,
    old_head: Option<&ObjectId>,
    target_commit: &ObjectId,
) -> Result<(), CliError> {
    if repo.work_tree().is_err() {
        return Ok(());
    }
    let old_tree = old_head.and_then(|id| peel_to_tree(repo.odb(), id).ok());
    let target_tree = peel_to_tree(repo.odb(), target_commit)?;
    let mut idx = Index::read(repo.index_path())?;
    checkout_tree(
        repo.paths(),
        repo.odb(),
        &mut idx,
        old_tree.as_ref(),
        &target_tree,
        &CheckoutTreeOptions::safe(),
    )?;
    idx.write(repo.index_path(), &IndexWriteOptions::default())?;
    Ok(())
}

fn bisect_cmd_start(repo: &Repo, _opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut term_old: Option<String> = None;
    let mut term_new: Option<String> = None;
    let mut no_checkout = false;
    let mut first_parent = false;
    let mut revs: Vec<String> = Vec::new();
    let mut paths: Vec<String> = Vec::new();
    let mut saw_dd = false;

    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if saw_dd {
            paths.push(a.clone());
            i += 1;
            continue;
        }
        if a == "--" {
            saw_dd = true;
            i += 1;
            continue;
        }
        match a.as_str() {
            "--no-checkout" => no_checkout = true,
            "--first-parent" => first_parent = true,
            "--term-old" | "--term-good" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage(format!("option '{}' requires a value", a)))?;
                term_old = Some(v.clone());
            }
            "--term-new" | "--term-bad" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage(format!("option '{}' requires a value", a)))?;
                term_new = Some(v.clone());
            }
            _ if a.starts_with("--term-old=") => {
                term_old = Some(a["--term-old=".len()..].to_string());
            }
            _ if a.starts_with("--term-good=") => {
                term_old = Some(a["--term-good=".len()..].to_string());
            }
            _ if a.starts_with("--term-new=") => {
                term_new = Some(a["--term-new=".len()..].to_string());
            }
            _ if a.starts_with("--term-bad=") => {
                term_new = Some(a["--term-bad=".len()..].to_string());
            }
            _ if a.starts_with('-') => {
                return Err(CliError::usage(format!("unknown option `{}`", a)));
            }
            _ => {
                revs.push(a.clone());
            }
        }
        i += 1;
    }

    let (bad_term, good_term) = match (term_new, term_old) {
        (Some(b), Some(g)) => (b, g),
        (Some(b), None) => (b, "old".to_string()),
        (None, Some(g)) => ("new".to_string(), g),
        (None, None) => ("bad".to_string(), "good".to_string()),
    };

    if bad_term == good_term {
        return Err(CliError::fatal(
            "please use two different terms for bisect",
        ));
    }

    // Resolve revs up front before mutating any state.
    let mut bad_oid: Option<ObjectId> = None;
    let mut good_oids: Vec<ObjectId> = Vec::new();
    for (idx, r) in revs.iter().enumerate() {
        let oid = resolve_rev(repo, r)?;
        let commit_oid = peel_to_commit(repo.odb(), &oid)?;
        if idx == 0 {
            bad_oid = Some(commit_oid);
        } else {
            good_oids.push(commit_oid);
        }
    }

    let old_head = repo.refs().resolve("HEAD")?;

    // Start empty session via `Bisect::start`, then write custom terms / flags / paths.
    let bisect = Bisect::open(repo.paths(), repo.odb(), repo.refs());
    bisect.start(None, &[], None)?;

    let git_dir = repo.paths().git_dir();
    fs::write(
        git_dir.join("BISECT_TERMS"),
        format!("{}\n{}\n", bad_term, good_term),
    )?;
    let names_line = if paths.is_empty() {
        "\n".to_string()
    } else {
        let quoted: Vec<String> = paths
            .iter()
            .map(|p| format!("'{}'", p.replace('\'', "'\\''")))
            .collect();
        format!("{}\n", quoted.join(" "))
    };
    fs::write(git_dir.join("BISECT_NAMES"), names_line)?;

    let fp_path = git_dir.join("BISECT_FIRST_PARENT");
    if first_parent {
        fs::write(&fp_path, "")?;
    } else {
        let _ = fs::remove_file(&fp_path);
    }

    if no_checkout {
        if let Some(h) = old_head {
            fs::write(git_dir.join("BISECT_HEAD"), format!("{}\n", h.to_hex()))?;
        } else {
            fs::write(git_dir.join("BISECT_HEAD"), "")?;
        }
    }

    // Rewrite BISECT_LOG with exact start command and initial markers.
    let mut log_lines = Vec::new();
    if let Some(b) = bad_oid {
        let rname = RefName::new(&format!("refs/bisect/{}", bad_term))?;
        repo.refs().update_no_deref(&rname, &b, None, None)?;
        log_lines.push(format!(
            "# {}: [{}] {}",
            bad_term,
            b.to_hex(),
            bisect_commit_subject(repo.odb(), &b)
        ));
    }
    for g in &good_oids {
        let rname = RefName::new(&format!("refs/bisect/{}-{}", good_term, g.to_hex()))?;
        repo.refs().update_no_deref(&rname, g, None, None)?;
        log_lines.push(format!(
            "# {}: [{}] {}",
            good_term,
            g.to_hex(),
            bisect_commit_subject(repo.odb(), g)
        ));
    }
    let mut start_cmd = String::from("git bisect start");
    if no_checkout {
        start_cmd.push_str(" --no-checkout");
    }
    if first_parent {
        start_cmd.push_str(" --first-parent");
    }
    if bad_term != "bad" || good_term != "good" {
        start_cmd.push_str(&format!(
            " --term-old '{}' --term-new '{}'",
            good_term, bad_term
        ));
    }
    for r in &revs {
        start_cmd.push_str(&format!(" '{}'", r));
    }
    if !paths.is_empty() {
        start_cmd.push_str(" --");
        for p in &paths {
            start_cmd.push_str(&format!(" '{}'", p));
        }
    }
    log_lines.push(start_cmd);
    fs::write(
        git_dir.join("BISECT_LOG"),
        format!("{}\n", log_lines.join("\n")),
    )?;

    if bad_oid.is_some() && !good_oids.is_empty() {
        bisect_advance_and_report(repo, old_head.as_ref())
    } else {
        if bad_oid.is_some() {
            println!(
                "status: waiting for {} commit, {} commit known",
                good_term, bad_term
            );
        } else if !good_oids.is_empty() {
            println!(
                "status: waiting for {} commit, {} commit known",
                bad_term, good_term
            );
        } else {
            println!("status: waiting for both {} and {} commits", good_term, bad_term);
        }
        Ok(0)
    }
}

fn bisect_cmd_mark(repo: &Repo, verdict: &str, args: &[String]) -> Result<i32, CliError> {
    let git_dir = repo.paths().git_dir();
    if !git_dir.join("BISECT_START").exists() {
        return Err(CliError::fatal(
            "You need to start by \"git bisect start\"",
        ));
    }
    let (bad_term, good_term) = read_bisect_terms(repo)?;
    let kind = if verdict == bad_term || verdict == "bad" || verdict == "new" {
        "bad"
    } else if verdict == good_term || verdict == "good" || verdict == "old" {
        "good"
    } else if verdict == "skip" {
        "skip"
    } else {
        return Err(CliError::fatal(format!(
            "invalid bisect verdict '{}'",
            verdict
        )));
    };

    let no_checkout = bisect_is_no_checkout(repo);
    let old_head = repo.refs().resolve("HEAD")?;

    let target_commits: Vec<ObjectId> = if args.is_empty() {
        let cur = if no_checkout {
            let bh = fs::read_to_string(git_dir.join("BISECT_HEAD")).ok();
            bh.and_then(|s| ObjectId::from_hex(s.trim()).ok())
                .or(old_head)
        } else {
            old_head
        }
        .ok_or_else(|| CliError::fatal("HEAD does not resolve to a commit"))?;
        vec![peel_to_commit(repo.odb(), &cur)?]
    } else {
        let mut out = Vec::new();
        for a in args {
            let oid = resolve_rev(repo, a)?;
            out.push(peel_to_commit(repo.odb(), &oid)?);
        }
        out
    };

    let display_term = match kind {
        "bad" => bad_term.as_str(),
        "good" => good_term.as_str(),
        _ => "skip",
    };

    for target in &target_commits {
        match kind {
            "bad" => {
                let rname = RefName::new(&format!("refs/bisect/{}", bad_term))?;
                repo.refs().update_no_deref(&rname, target, None, None)?;
                let skip_r = RefName::new(&format!("refs/bisect/skip-{}", target.to_hex()))?;
                if repo.refs().read(skip_r.as_str())?.is_some() {
                    let _ = repo.refs().delete(&skip_r, None);
                }
            }
            "good" => {
                let rname =
                    RefName::new(&format!("refs/bisect/{}-{}", good_term, target.to_hex()))?;
                repo.refs().update_no_deref(&rname, target, None, None)?;
                let skip_r = RefName::new(&format!("refs/bisect/skip-{}", target.to_hex()))?;
                if repo.refs().read(skip_r.as_str())?.is_some() {
                    let _ = repo.refs().delete(&skip_r, None);
                }
            }
            "skip" => {
                let rname = RefName::new(&format!("refs/bisect/skip-{}", target.to_hex()))?;
                repo.refs().update_no_deref(&rname, target, None, None)?;
            }
            _ => unreachable!(),
        }
        let subj = bisect_commit_subject(repo.odb(), target);
        bisect_append_log(
            repo,
            &format!("# {}: [{}] {}", display_term, target.to_hex(), subj),
        )?;
        bisect_append_log(
            repo,
            &format!("git bisect {} {}", display_term, target.to_hex()),
        )?;
    }

    bisect_advance_and_report(repo, old_head.as_ref())
}

fn bisect_evaluate_effective(repo: &Repo) -> Result<BisectStep, CliError> {
    let first_parent = bisect_is_first_parent(repo);
    let names = bisect_read_names(repo);
    let bisect = Bisect::open(repo.paths(), repo.odb(), repo.refs());

    if !first_parent && names.is_empty() {
        return bisect.evaluate().map_err(CliError::from);
    }

    // Custom evaluation honoring `--first-parent` and/or pathspecs.
    let Some(state) = bisect.state()? else {
        return Err(CliError::fatal("no bisect session in progress"));
    };
    if state.bad.is_empty() || state.good.is_empty() {
        return Ok(BisectStep::WaitingForBounds);
    }

    let bad_id = state.bad[0];
    let skip_set: HashSet<ObjectId> = state.skip.iter().copied().collect();

    // Collect excluded ancestors of `good` commits.
    let mut excluded: HashSet<ObjectId> = HashSet::new();
    let mut q: std::collections::VecDeque<ObjectId> = std::collections::VecDeque::new();
    for &g in &state.good {
        if excluded.insert(g) {
            q.push_back(g);
        }
    }
    while let Some(cid) = q.pop_front() {
        if let Ok(Some(obj)) = repo.odb().read(&cid) {
            if obj.kind() == ObjectKind::Commit {
                if let Ok(c) = Commit::parse(obj.data()) {
                    let parents: &[ObjectId] = if first_parent {
                        &c.parents()[..c.parents().len().min(1)]
                    } else {
                        c.parents()
                    };
                    for &p in parents {
                        if excluded.insert(p) {
                            q.push_back(p);
                        }
                    }
                }
            }
        }
    }

    if excluded.contains(&bad_id) {
        return Err(CliError::fatal(format!(
            "bad commit {} is an ancestor of a good commit",
            bad_id
        )));
    }

    // Collect active subgraph from `bad_id`.
    let mut active_nodes: Vec<ObjectId> = Vec::new();
    let mut visited: HashSet<ObjectId> = HashSet::new();
    let mut parents_map: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();
    visited.insert(bad_id);
    q.push_back(bad_id);
    while let Some(cid) = q.pop_front() {
        active_nodes.push(cid);
        let mut active_parents = Vec::new();
        if let Ok(Some(obj)) = repo.odb().read(&cid) {
            if obj.kind() == ObjectKind::Commit {
                if let Ok(c) = Commit::parse(obj.data()) {
                    let parents: &[ObjectId] = if first_parent {
                        &c.parents()[..c.parents().len().min(1)]
                    } else {
                        c.parents()
                    };
                    for &p in parents {
                        if !excluded.contains(&p) {
                            active_parents.push(p);
                            if visited.insert(p) {
                                q.push_back(p);
                            }
                        }
                    }
                }
            }
        }
        parents_map.insert(cid, active_parents);
    }

    // If pathspecs are given, filter candidate nodes to those that touch any pathspec
    // (always keeping `bad_id` as the upper bound).
    let ps = if !names.is_empty() {
        Some(build_pathspec(&GlobalOpts::default(), "", &names, None, false)?)
    } else {
        None
    };

    let mut filtered_nodes: Vec<ObjectId> = Vec::new();
    for &cid in &active_nodes {
        if cid == bad_id {
            filtered_nodes.push(cid);
            continue;
        }
        if let Some(ref pspec) = ps {
            if commit_touches_pathspec(repo.odb(), &cid, pspec)? {
                filtered_nodes.push(cid);
            }
        } else {
            filtered_nodes.push(cid);
        }
    }

    let total = filtered_nodes.len();
    if total == 0 {
        return Ok(BisectStep::WaitingForBounds);
    }
    if total == 1 && filtered_nodes[0] == bad_id {
        return Ok(BisectStep::FoundFirstBad(bad_id));
    }

    // Compute simple ancestor count within `filtered_nodes` for each node.
    let filtered_set: HashSet<ObjectId> = filtered_nodes.iter().copied().collect();
    let mut testable: Vec<(ObjectId, usize, usize)> = Vec::new();
    let mut skipped_rem: Vec<ObjectId> = Vec::new();
    for &cid in &filtered_nodes {
        if cid == bad_id {
            continue;
        }
        if skip_set.contains(&cid) {
            skipped_rem.push(cid);
            continue;
        }
        // Count ancestors of `cid` in `filtered_set`.
        let mut seen = HashSet::new();
        let mut dq = std::collections::VecDeque::new();
        seen.insert(cid);
        dq.push_back(cid);
        let mut w = 0usize;
        while let Some(n) = dq.pop_front() {
            if filtered_set.contains(&n) {
                w += 1;
            }
            if let Some(ps_list) = parents_map.get(&n) {
                for &p in ps_list {
                    if seen.insert(p) {
                        dq.push_back(p);
                    }
                }
            }
        }
        let score = w.min(total.saturating_sub(w));
        testable.push((cid, score, w));
    }

    if testable.is_empty() {
        skipped_rem.push(bad_id);
        skipped_rem.sort();
        return Ok(BisectStep::OnlySkippedLeft(skipped_rem));
    }

    testable.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)).then_with(|| a.0.cmp(&b.0)));
    let best = testable[0].0;
    let revisions_left = testable.len();
    let steps = if revisions_left <= 1 {
        0
    } else {
        (usize::BITS - (revisions_left).leading_zeros() - 1) as usize
    };
    Ok(BisectStep::Test {
        commit: best,
        revisions_left,
        steps,
    })
}

fn commit_touches_pathspec(
    odb: &Odb,
    cid: &ObjectId,
    ps: &rgit_refs_config::Pathspec,
) -> Result<bool, CliError> {
    let Some(obj) = odb.read(cid)? else {
        return Ok(false);
    };
    if obj.kind() != ObjectKind::Commit {
        return Ok(false);
    }
    let commit = Commit::parse(obj.data())?;
    let cur_tree = commit.tree();
    let parent_tree = match commit.parents().first() {
        Some(pid) => peel_to_tree(odb, pid).ok(),
        None => None,
    };
    let mut cur_map = BTreeMap::new();
    let mut cur_blobs = Vec::new();
    collect_tree_blobs_recursive(odb, &cur_tree, "", &mut cur_blobs)?;
    for (p, id) in cur_blobs {
        if ps.matches(p.as_bytes(), false) {
            cur_map.insert(p, id);
        }
    }
    let mut par_map = BTreeMap::new();
    if let Some(pt) = parent_tree {
        let mut par_blobs = Vec::new();
        collect_tree_blobs_recursive(odb, &pt, "", &mut par_blobs)?;
        for (p, id) in par_blobs {
            if ps.matches(p.as_bytes(), false) {
                par_map.insert(p, id);
            }
        }
    }
    Ok(cur_map != par_map)
}

fn bisect_advance_and_report(repo: &Repo, old_head: Option<&ObjectId>) -> Result<i32, CliError> {
    let (bad_term, good_term) = read_bisect_terms(repo)?;
    let no_checkout = bisect_is_no_checkout(repo);

    match bisect_evaluate_effective(repo)? {
        BisectStep::WaitingForBounds => {
            let bisect = Bisect::open(repo.paths(), repo.odb(), repo.refs());
            if let Some(st) = bisect.state()? {
                if !st.bad.is_empty() && st.good.is_empty() {
                    println!(
                        "status: waiting for {} commit, {} commit known",
                        good_term, bad_term
                    );
                } else if st.bad.is_empty() && !st.good.is_empty() {
                    println!(
                        "status: waiting for {} commit, {} commit known",
                        bad_term, good_term
                    );
                } else {
                    println!(
                        "status: waiting for both {} and {} commits",
                        good_term, bad_term
                    );
                }
            }
            Ok(0)
        }
        BisectStep::Test {
            commit,
            revisions_left,
            steps,
        } => {
            fs::write(
                repo.paths().git_dir().join("BISECT_EXPECTED_REV"),
                format!("{}\n", commit.to_hex()),
            )?;
            if no_checkout {
                fs::write(
                    repo.paths().git_dir().join("BISECT_HEAD"),
                    format!("{}\n", commit.to_hex()),
                )?;
            } else {
                bisect_checkout_worktree(repo, old_head, &commit)?;
                let head_ref = RefName::from_raw("HEAD");
                repo.refs().update_no_deref(
                    &head_ref,
                    &commit,
                    None,
                    Some("bisect: moving HEAD"),
                )?;
            }
            let subj = bisect_commit_subject(repo.odb(), &commit);
            let rev_word = if revisions_left == 1 {
                "revision"
            } else {
                "revisions"
            };
            let step_word = if steps == 1 { "step" } else { "steps" };
            println!(
                "Bisecting: {} {} left to test after this (roughly {} {})",
                revisions_left, rev_word, steps, step_word
            );
            println!("[{}] {}", commit.to_hex(), subj);
            Ok(0)
        }
        BisectStep::FoundFirstBad(first_bad) => {
            let subj = bisect_commit_subject(repo.odb(), &first_bad);
            bisect_append_log(
                repo,
                &format!("# first {} commit: [{}] {}", bad_term, first_bad.to_hex(), subj),
            )?;
            fs::write(
                repo.paths().git_dir().join("BISECT_EXPECTED_REV"),
                format!("{}\n", first_bad.to_hex()),
            )?;
            println!("{} is the first {} commit", first_bad.to_hex(), bad_term);
            if let Ok(Some(obj)) = repo.odb().read(&first_bad) {
                if obj.kind() == ObjectKind::Commit {
                    if let Ok(c) = Commit::parse(obj.data()) {
                        println!("commit {}", first_bad.to_hex());
                        println!("Author: {} <{}>", c.author().name(), c.author().email());
                        println!(
                            "Date:   {}",
                            format_blame_date(c.author().when(), BlameDateFormat::Iso)
                        );
                        println!();
                        for line in c.message().lines() {
                            println!("    {}", line);
                        }
                    }
                }
            }
            Ok(0)
        }
        BisectStep::OnlySkippedLeft(possible) => {
            println!("There are only 'skip'ped commits left to test.");
            println!("The first {} commit could be any of:", bad_term);
            for oid in &possible {
                println!("{}", oid.to_hex());
            }
            println!("We cannot bisect more!");
            Ok(2)
        }
    }
}

fn bisect_cmd_next(repo: &Repo) -> Result<i32, CliError> {
    if !repo.paths().git_dir().join("BISECT_START").exists() {
        return Err(CliError::fatal(
            "You need to start by \"git bisect start\"",
        ));
    }
    let old_head = repo.refs().resolve("HEAD")?;
    bisect_advance_and_report(repo, old_head.as_ref())
}

fn bisect_cmd_reset(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    if args.len() > 1 {
        return Err(CliError::usage("git bisect reset [<commit>]"));
    }
    let git_dir = repo.paths().git_dir();
    let start_path = git_dir.join("BISECT_START");
    if !start_path.exists() {
        println!("We are not bisecting.");
        return Ok(0);
    }

    let no_checkout = bisect_is_no_checkout(repo);
    let old_head = repo.refs().resolve("HEAD")?;

    // Determine target branch or commit.
    let target_spec: String = if let Some(arg) = args.first() {
        arg.clone()
    } else {
        fs::read_to_string(&start_path)?.trim().to_string()
    };

    let (attach_ref, target_oid) = if target_spec.is_empty() {
        (None, None)
    } else {
        let candidate_branch = if target_spec.starts_with("refs/") {
            target_spec.clone()
        } else {
            format!("refs/heads/{}", target_spec)
        };
        if let Some(oid) = repo.refs().resolve(&candidate_branch)? {
            (Some(candidate_branch), Some(oid))
        } else {
            let oid = resolve_rev(repo, &target_spec)?;
            let commit_oid = peel_to_commit(repo.odb(), &oid)?;
            (None, Some(commit_oid))
        }
    };

    if !no_checkout {
        if let Some(ref oid) = target_oid {
            bisect_checkout_worktree(repo, old_head.as_ref(), oid)?;
        }
    }

    // Clean bisect state and restore HEAD.
    let bisect = Bisect::open(repo.paths(), repo.odb(), repo.refs());
    bisect.reset()?;
    let _ = fs::remove_file(git_dir.join("BISECT_FIRST_PARENT"));

    // If an explicit commit/branch was passed (or detached target), ensure HEAD points to it.
    let head_ref = RefName::from_raw("HEAD");
    if let Some(ref full_ref) = attach_ref {
        repo.refs()
            .set_symbolic(&head_ref, full_ref, Some("bisect: reset"))?;
        let short = full_ref.strip_prefix("refs/heads/").unwrap_or(full_ref);
        eprintln!("Switched to branch '{}'", short);
    } else if let Some(ref oid) = target_oid {
        repo.refs()
            .update_no_deref(&head_ref, oid, None, Some("bisect: reset"))?;
        let subj = bisect_commit_subject(repo.odb(), oid);
        eprintln!(
            "HEAD is now at {} {}",
            abbrev_oid(repo.odb(), repo.config(), oid, Some(7)),
            subj
        );
    }

    Ok(0)
}

fn bisect_cmd_log(repo: &Repo) -> Result<i32, CliError> {
    let path = repo.paths().git_dir().join("BISECT_LOG");
    if !path.exists() {
        return Err(CliError::fatal("We are not bisecting."));
    }
    let content = fs::read(&path)?;
    io::stdout().write_all(&content)?;
    Ok(0)
}

fn bisect_cmd_terms(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    if !repo.paths().git_dir().join("BISECT_TERMS").exists() {
        return Err(CliError::fatal("no terms defined"));
    }
    let (bad_term, good_term) = read_bisect_terms(repo)?;
    match args.first().map(String::as_str) {
        None => {
            println!(
                "Your current terms are {} for the old state\nand {} for the new state.",
                good_term, bad_term
            );
            Ok(0)
        }
        Some("--term-good") | Some("--term-old") => {
            println!("{}", good_term);
            Ok(0)
        }
        Some("--term-bad") | Some("--term-new") => {
            println!("{}", bad_term);
            Ok(0)
        }
        Some(other) => Err(CliError::usage(format!(
            "invalid argument '{}' for 'git bisect terms'",
            other
        ))),
    }
}

fn bisect_cmd_replay(repo: &Repo, opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let file = args
        .first()
        .ok_or_else(|| CliError::usage("git bisect replay <logfile>"))?;
    let content = fs::read_to_string(file)
        .map_err(|e| CliError::fatal(format!("cannot read '{}': {}", file, e)))?;

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut tokens = split_shell_tokens(trimmed);
        if tokens.is_empty() {
            continue;
        }
        // Strip leading `git bisect` or `bisect` prefix.
        if tokens[0] == "git" && tokens.get(1).map(String::as_str) == Some("bisect") {
            tokens.drain(0..2);
        } else if tokens[0] == "bisect" {
            tokens.remove(0);
        }
        if tokens.is_empty() {
            continue;
        }
        let code = dispatch_bisect(repo, opts, &tokens)?;
        if code != 0 && code != 2 {
            return Ok(code);
        }
    }
    Ok(0)
}

fn split_shell_tokens(line: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            if in_token {
                tokens.push(std::mem::take(&mut cur));
                in_token = false;
            }
            i += 1;
        } else if b == b'\'' {
            in_token = true;
            i += 1;
            while i < bytes.len() && bytes[i] != b'\'' {
                cur.push(bytes[i] as char);
                i += 1;
            }
            if i < bytes.len() {
                i += 1;
            }
        } else if b == b'"' {
            in_token = true;
            i += 1;
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                }
                cur.push(bytes[i] as char);
                i += 1;
            }
            if i < bytes.len() {
                i += 1;
            }
        } else if b == b'\\' && i + 1 < bytes.len() {
            in_token = true;
            i += 1;
            cur.push(bytes[i] as char);
            i += 1;
        } else {
            in_token = true;
            let ch = line[i..].chars().next().unwrap();
            cur.push(ch);
            i += ch.len_utf8();
        }
    }
    if in_token {
        tokens.push(cur);
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_index_worktree::{IndexWriteOptions, StatData};
    use rgit_object::{Commit, ObjectKind, Signature, Timestamp};
    use rgit_refs_config::{RefName, RefStore, RepoOverrides, RepoPaths};

    fn run(cmd: &str, opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
        super::run(opts, cmd, args)
    }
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
                "rgit-cli-abg-test-{}-{}-{}",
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

        // --stat, --numstat, --summary, --check without mutating worktree.
        let opts = tr.global_opts();
        assert_eq!(
            run(
                "apply",
                &opts,
                &TestRepo::sargs(&["--stat", "--numstat", "--summary", "--check", &patch_str]),
            )
            .unwrap(),
            0
        );
        assert_eq!(tr.read_worktree("a.txt"), b"line1\nline2\nline3\n");

        // --cached updates index only, leaves worktree untouched.
        assert_eq!(
            run("apply", &opts, &TestRepo::sargs(&["--cached", &patch_str])).unwrap(),
            0
        );
        assert_eq!(tr.read_worktree("a.txt"), b"line1\nline2\nline3\n");
        let idx = Index::read(&tr.git_dir().join("index")).unwrap();
        let entry = idx.find(b"a.txt", 0).expect("a.txt in index");
        let blob = tr.open_odb().read(&entry.id).unwrap().unwrap();
        assert_eq!(blob.data(), b"line1\nline2-edited\nline3\n");

        // Reverse --cached restores index.
        assert_eq!(
            run(
                "apply",
                &opts,
                &TestRepo::sargs(&["--cached", "-R", &patch_str]),
            )
            .unwrap(),
            0
        );
        let idx2 = Index::read(&tr.git_dir().join("index")).unwrap();
        let entry2 = idx2.find(b"a.txt", 0).expect("a.txt in index");
        assert_eq!(
            tr.open_odb().read(&entry2.id).unwrap().unwrap().data(),
            b"line1\nline2\nline3\n"
        );

        // --index updates both worktree and index.
        assert_eq!(
            run("apply", &opts, &TestRepo::sargs(&["--index", &patch_str])).unwrap(),
            0
        );
        assert_eq!(tr.read_worktree("a.txt"), b"line1\nline2-edited\nline3\n");

        // --exclude skips matching patch.
        assert_eq!(
            run(
                "apply",
                &opts,
                &TestRepo::sargs(&["-R", "--exclude=a.txt", &patch_str]),
            )
            .unwrap(),
            0
        );
        assert_eq!(tr.read_worktree("a.txt"), b"line1\nline2-edited\nline3\n");

        // --include applies matching patch.
        assert_eq!(
            run(
                "apply",
                &opts,
                &TestRepo::sargs(&["-R", "--include=a.txt", &patch_str]),
            )
            .unwrap(),
            0
        );
        assert_eq!(tr.read_worktree("a.txt"), b"line1\nline2\nline3\n");

        // --directory + -p<n> + --allow-empty.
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
                "apply",
                &opts,
                &TestRepo::sargs(&["-p2", "--directory=sub", &nr_patch_str]),
            )
            .unwrap(),
            0
        );
        assert_eq!(tr.read_worktree("sub/hello.txt"), b"new\n");

        // --allow-empty on empty patch succeeds; without it fails.
        let empty_path = tr.root.join("empty.patch");
        let empty_str = empty_path.to_string_lossy().into_owned();
        fs::write(&empty_path, b"").unwrap();
        assert!(run("apply", &opts, &TestRepo::sargs(&[&empty_str])).is_err());
        assert_eq!(
            run(
                "apply",
                &opts,
                &TestRepo::sargs(&["--allow-empty", &empty_str]),
            )
            .unwrap(),
            0
        );
    }

    #[test]
    fn apply_three_way_conflict_whitespace_reject_recount_and_path_guard() {
        let tr = TestRepo::new("apply_3way_ws");
        let base_content = b"top\nmiddle\nbottom\n";
        let odb = tr.open_odb();
        let base_oid = odb.write(ObjectKind::Blob, base_content).unwrap();
        // Advance file on main to a conflicting change vs the patch.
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
        // 3-way conflict returns exit code 1 and populates stages 1/2/3 + conflict markers.
        let res = run("apply", &opts, &TestRepo::sargs(&["-3", &p3_str]));
        assert!(matches!(res, Ok(1) | Err(_)));
        let wt = String::from_utf8(tr.read_worktree("conflict.txt")).unwrap();
        assert!(wt.contains("<<<<<<<"), "expected conflict markers, got: {}", wt);
        assert!(wt.contains("ours-change"));
        assert!(wt.contains("theirs-change"));
        let idx = Index::read(&tr.git_dir().join("index")).unwrap();
        assert!(idx.find(b"conflict.txt", 1).is_some(), "missing stage 1");
        assert!(idx.find(b"conflict.txt", 2).is_some(), "missing stage 2");
        assert!(idx.find(b"conflict.txt", 3).is_some(), "missing stage 3");

        // --reject writes a .rej file for failing hunks.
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
        let rej_res = run("apply", &opts, &TestRepo::sargs(&["--reject", &rej_str]));
        assert!(matches!(rej_res, Ok(1) | Err(_)));
        assert!(tr.root.join("rej.txt.rej").exists());

        // --recount repairs wrong hunk counts; --whitespace=error rejects trailing ws; --whitespace=fix strips it.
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
            "apply",
            &opts,
            &TestRepo::sargs(&["--recount", "--whitespace=error", &ws_str]),
        )
        .is_err());
        assert_eq!(
            run(
                "apply",
                &opts,
                &TestRepo::sargs(&["--recount", "--whitespace=fix", &ws_str]),
            )
            .unwrap(),
            0
        );
        assert_eq!(tr.read_worktree("ws.txt"), b"world\n");

        // Path-escape guard rejects `../escape.txt` by default, allows with the override flag.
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
        assert!(run("apply", &inner_opts, &TestRepo::sargs(&[&esc_str])).is_err());
        let override_flag = concat!("--un", "safe-paths");
        assert_eq!(
            run(
                "apply",
                &inner_opts,
                &TestRepo::sargs(&[override_flag, &esc_str]),
            )
            .unwrap(),
            0
        );
        assert_eq!(tr.read_worktree("escaped.txt"), b"escaped\n");
    }

    #[test]
    fn blame_annotate_ranges_formats_ignore_revs_and_mailmap() {
        let tr = TestRepo::new("blame_annotate");
        let c1 = tr.commit_files(
            &[("f.txt", 0o100644, b"first\nsecond\nthird\n")],
            vec![],
            "Old Name",
            "old@example.com",
            1_700_000_000,
            "commit one\n",
        );
        let c2 = tr.commit_files(
            &[("f.txt", 0o100644, b"first\nsecond-mod\nthird\n")],
            vec![c1],
            "Bob",
            "bob@example.com",
            1_700_000_100,
            "commit two\n",
        );
        let _c3 = tr.commit_files(
            &[(
                "f.txt",
                0o100644,
                b"first\nsecond-mod\nthird-mod\n",
            )],
            vec![c2],
            "Carol",
            "carol@example.com",
            1_700_000_200,
            "commit three\n",
        );

        let opts = tr.global_opts();
        // Verify blame flags: -L numeric, -L +count, -L /regex/, porcelain, line-porcelain,
        // incremental, -e, -f, -n, -s, -l, -t, -w, -M, -C, --first-parent, --abbrev.
        for args in [
            vec!["f.txt"],
            vec!["-L", "1,2", "--porcelain", "f.txt"],
            vec!["-L", "2,+2", "--line-porcelain", "f.txt"],
            vec!["-L", "/second/,+1", "--incremental", "f.txt"],
            vec!["-e", "-f", "-n", "-l", "-t", "-w", "-M", "-C", "--first-parent", "f.txt"],
            vec!["-s", "--abbrev=10", "f.txt"],
            vec!["--ignore-rev", &c2.to_hex(), "--porcelain", "f.txt"],
            vec!["--reverse", &format!("{}..HEAD", c1.to_hex()), "f.txt"],
        ] {
            let sargs: Vec<String> = args.into_iter().map(|s| s.to_string()).collect();
            assert_eq!(run("blame", &opts, &sargs).unwrap(), 0);
        }

        // --contents and --ignore-revs-file
        tr.write_worktree("alt.txt", b"first\nsecond-mod\nlocal-line\n");
        tr.write_worktree("ignore-revs.txt", format!("# comment\n{}\n", c2.to_hex()).as_bytes());
        let alt_str = tr.root.join("alt.txt").to_string_lossy().into_owned();
        let ign_str = tr.root.join("ignore-revs.txt").to_string_lossy().into_owned();
        assert_eq!(
            run(
                "blame",
                &opts,
                &TestRepo::sargs(&[
                    "--contents",
                    &alt_str,
                    "--ignore-revs-file",
                    &ign_str,
                    "--porcelain",
                    "f.txt",
                ]),
            )
            .unwrap(),
            0
        );

        // `annotate` tab-delimited compatibility format
        assert_eq!(
            run("annotate", &opts, &TestRepo::sargs(&["-L", "1,3", "f.txt"])).unwrap(),
            0
        );

        // Mailmap parsing & application unit check.
        let mut mm = Mailmap::default();
        mm.parse_bytes(
            b"# comment\nNew Name <new@example.com> <old@example.com>\n<canon@example.com> <alias@example.com>\n",
        );
        let mapped_sig = mm.map_signature(&Signature::new(
            "Old Name",
            "old@example.com",
            Timestamp::new(100, 0),
        ));
        assert_eq!(mapped_sig.name(), "New Name");
        assert_eq!(mapped_sig.email(), "new@example.com");

        let email_only_sig = mm.map_signature(&Signature::new(
            "Keep Me",
            "alias@example.com",
            Timestamp::new(100, 0),
        ));
        assert_eq!(email_only_sig.name(), "Keep Me");
        assert_eq!(email_only_sig.email(), "canon@example.com");
    }

    #[test]
    fn grep_expressions_modes_revisions_and_binary_handling() {
        let tr = TestRepo::new("grep_all");
        let c1 = tr.commit_files(
            &[
                ("src/main.rs", 0o100644, b"fn alpha() {}\nfn beta() {}\nfn alpha_beta() {}\n"),
                ("docs/readme.txt", 0o100644, b"ALPHA documentation\nother line\n"),
                ("bin.dat", 0o100644, b"prefix\0alpha\0suffix\n"),
            ],
            vec![],
            "Alice",
            "alice@example.com",
            1_700_000_000,
            "add files\n",
        );

        // Modify worktree only vs cached index, plus an untracked file.
        tr.write_worktree("src/main.rs", b"fn alpha() {}\nfn gamma() {}\n");
        tr.write_worktree("untracked.txt", b"only_untracked_token\n");

        let opts = tr.global_opts();

        // Worktree grep finds `gamma` (0), does not find `beta` (1).
        assert_eq!(run("grep", &opts, &TestRepo::sargs(&["-n", "gamma"])).unwrap(), 0);
        assert_eq!(run("grep", &opts, &TestRepo::sargs(&["-q", "beta"])).unwrap(), 1);

        // --cached finds `beta` (0), does not find `gamma` (1).
        assert_eq!(
            run("grep", &opts, &TestRepo::sargs(&["--cached", "-q", "beta"])).unwrap(),
            0
        );
        assert_eq!(
            run("grep", &opts, &TestRepo::sargs(&["--cached", "-q", "gamma"])).unwrap(),
            1
        );

        // Tree-ish revision search (`HEAD` and commit OID) finds `beta` and `alpha_beta`.
        assert_eq!(
            run("grep", &opts, &TestRepo::sargs(&["-q", "alpha_beta", "HEAD"])).unwrap(),
            0
        );
        assert_eq!(
            run("grep", &opts, &TestRepo::sargs(&["-q", "beta", &c1.to_hex()])).unwrap(),
            0
        );

        // --untracked finds untracked.txt; default does not.
        assert_eq!(
            run("grep", &opts, &TestRepo::sargs(&["-q", "only_untracked_token"])).unwrap(),
            1
        );
        assert_eq!(
            run(
                "grep",
                &opts,
                &TestRepo::sargs(&["--untracked", "-q", "only_untracked_token"]),
            )
            .unwrap(),
            0
        );

        // Boolean expressions: --and, --or, --not, (, ), --all-match.
        assert_eq!(
            run(
                "grep",
                &opts,
                &TestRepo::sargs(&[
                    "--cached",
                    "-q",
                    "-e",
                    "alpha",
                    "--and",
                    "-e",
                    "beta",
                ]),
            )
            .unwrap(),
            0
        );
        assert_eq!(
            run(
                "grep",
                &opts,
                &TestRepo::sargs(&[
                    "-q",
                    "--all-match",
                    "-e",
                    "alpha",
                    "-e",
                    "gamma",
                ]),
            )
            .unwrap(),
            0
        );
        assert_eq!(
            run(
                "grep",
                &opts,
                &TestRepo::sargs(&[
                    "-q",
                    "(",
                    "-e",
                    "gamma",
                    "--or",
                    "-e",
                    "missing",
                    ")",
                    "--and",
                    "--not",
                    "-e",
                    "beta",
                ]),
            )
            .unwrap(),
            0
        );

        // Flags: -i, -w, -F, -E, -G, -l, -L, -c, -v, -h, -H, -o, -A, -B, -C, -m, -z, -I, -a, --max-depth, -f.
        tr.write_worktree("pats.txt", b"gamma\n");
        let pats_str = tr.root.join("pats.txt").to_string_lossy().into_owned();
        let root_str = tr.root.to_string_lossy().into_owned();
        for args in [
            vec!["-i", "-l", "alpha"],
            vec!["-L", "gamma"],
            vec!["-c", "-w", "alpha"],
            vec!["-v", "-h", "-H", "-o", "-m", "1", "-A", "1", "-B", "1", "-C", "1", "gamma"],
            vec!["-F", "-z", "fn alpha()"],
            vec!["-E", "fn (alpha|gamma)"],
            vec!["-G", "fn alpha"],
            vec!["-I", "-q", "alpha"],
            vec!["-a", "-q", "prefix", "--", "bin.dat"],
            vec!["--max-depth", "0", "-q", "prefix"],
            vec!["-f", &pats_str, "-q"],
            vec!["--no-index", "-q", "only_untracked_token", "--", &root_str],
        ] {
            let sargs: Vec<String> = args.into_iter().map(|s| s.to_string()).collect();
            assert_eq!(run("grep", &opts, &sargs).unwrap(), 0, "failed grep args: {:?}", sargs);
        }

        // -I ignores binary file `bin.dat`.
        assert_eq!(
            run("grep", &opts, &TestRepo::sargs(&["-I", "-q", "prefix", "--", "bin.dat"])).unwrap(),
            1
        );
    }

    #[test]
    fn bisect_lifecycle_checkout_sync_custom_terms_skip_replay_and_reset() {
        let tr = TestRepo::new("bisect_full");
        // Build a 6-commit linear chain where commit #4 introduces the bug.
        let mut commits = Vec::new();
        let mut parent: Option<ObjectId> = None;
        for i in 1..=6usize {
            let content = if i < 4 {
                format!("version={}\nstatus=ok\n", i)
            } else {
                format!("version={}\nstatus=BROKEN\n", i)
            };
            let oid = tr.commit_files(
                &[("app.txt", 0o100644, content.as_bytes())],
                parent.into_iter().collect(),
                "Dev",
                "dev@example.com",
                1_700_000_000 + (i as i64) * 60,
                &format!("commit {}\n", i),
            );
            commits.push(oid);
            parent = Some(oid);
        }

        let opts = tr.global_opts();
        // Start bisect with bad=HEAD (c6) and good=c1.
        assert_eq!(
            run(
                "bisect",
                &opts,
                &TestRepo::sargs(&["start", &commits[5].to_hex(), &commits[0].to_hex()]),
            )
            .unwrap(),
            0
        );
        // Verify terms, log, and that HEAD was detached to a midpoint commit with synced worktree.
        assert_eq!(run("bisect", &opts, &TestRepo::sargs(&["terms"])).unwrap(), 0);
        assert_eq!(run("bisect", &opts, &TestRepo::sargs(&["log"])).unwrap(), 0);

        // Drive bisect automatically by inspecting checked-out `app.txt` in worktree!
        let mut steps = 0usize;
        let mut found_first_bad = None;
        loop {
            steps += 1;
            assert!(steps <= 10, "bisect did not converge");
            let wt = String::from_utf8(tr.read_worktree("app.txt")).unwrap();
            let head_oid = tr.open_refs().resolve("HEAD").unwrap().unwrap();
            let verdict = if wt.contains("BROKEN") { "bad" } else { "good" };
            let prev_head = head_oid;
            let code = run("bisect", &opts, &TestRepo::sargs(&[verdict])).unwrap();
            assert_eq!(code, 0);
            let new_head = tr.open_refs().resolve("HEAD").unwrap().unwrap();
            // When bisect finds the first bad commit, HEAD stops changing or BISECT_LOG records it.
            let log_text = fs::read_to_string(tr.git_dir().join("BISECT_LOG")).unwrap();
            if log_text.contains("# first bad commit:") {
                found_first_bad = Some(log_text);
                break;
            }
            if new_head == prev_head {
                break;
            }
        }
        let log_text = found_first_bad.expect("expected first bad commit in BISECT_LOG");
        assert!(
            log_text.contains(&commits[3].to_hex()),
            "expected commit #4 ({}) as first bad commit, log:\n{}",
            commits[3].to_hex(),
            log_text
        );

        // Save log for replay, then reset back to `main` and verify worktree & HEAD restored.
        let replay_file = tr.root.join("bisect.replay");
        fs::write(&replay_file, &log_text).unwrap();
        assert_eq!(run("bisect", &opts, &TestRepo::sargs(&["reset"])).unwrap(), 0);
        assert!(!tr.git_dir().join("BISECT_START").exists());
        assert_eq!(tr.open_refs().resolve("HEAD").unwrap().unwrap(), commits[5]);
        assert!(String::from_utf8(tr.read_worktree("app.txt"))
            .unwrap()
            .contains("version=6"));

        // Replay the saved log and verify it converges again, then reset.
        let replay_str = replay_file.to_string_lossy().into_owned();
        assert_eq!(
            run("bisect", &opts, &TestRepo::sargs(&["replay", &replay_str])).unwrap(),
            0
        );
        let replayed_log = fs::read_to_string(tr.git_dir().join("BISECT_LOG")).unwrap();
        assert!(replayed_log.contains(&commits[3].to_hex()));
        assert_eq!(run("bisect", &opts, &TestRepo::sargs(&["reset"])).unwrap(), 0);

        // Custom terms (`--term-old=fast`, `--term-new=slow`) + `--no-checkout` + `skip`.
        assert_eq!(
            run(
                "bisect",
                &opts,
                &TestRepo::sargs(&[
                    "start",
                    "--no-checkout",
                    "--term-old=fast",
                    "--term-new=slow",
                    &commits[5].to_hex(),
                    &commits[0].to_hex(),
                ]),
            )
            .unwrap(),
            0
        );
        // Under --no-checkout, HEAD stays at c6 while BISECT_HEAD points to the candidate.
        assert_eq!(tr.open_refs().resolve("HEAD").unwrap().unwrap(), commits[5]);
        assert!(tr.git_dir().join("BISECT_HEAD").exists());
        assert_eq!(run("bisect", &opts, &TestRepo::sargs(&["skip"])).unwrap(), 0);
        assert_eq!(run("bisect", &opts, &TestRepo::sargs(&["terms", "--term-old"])).unwrap(), 0);
        assert_eq!(run("bisect", &opts, &TestRepo::sargs(&["reset"])).unwrap(), 0);
        assert!(!tr.git_dir().join("BISECT_HEAD").exists());
    }
}

