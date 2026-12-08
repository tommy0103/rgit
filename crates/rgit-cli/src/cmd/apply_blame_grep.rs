//! Blame/annotate, grep, and bisect subcommands:
//! `blame`, `annotate`, `grep`, `bisect`.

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
use rgit_index_worktree::{checkout_tree, CheckoutTreeOptions, Index, IndexWriteOptions};
use rgit_object::{Commit, ObjectId, ObjectKind, Signature, Timestamp, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{AttributeStack, AttributeValue, IgnoreStack, RefName, RefStore};
use rgit_revwalk_diff::{
    blame_range_detailed, format_line_porcelain, format_porcelain, grep_bytes, is_binary_blob,
    timestamp_to_civil, Bisect, BisectStep, BlameCommitMeta, BlameLine, BlameOptions, BlameResult,
    DetailedBlameResult, DiffAlgorithm, DiffOptions, GrepOptions, Hunk, IndexView,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Dispatches `blame`, `annotate`, `grep`, and `bisect`.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "blame" => run_blame(opts, args, false),
        "annotate" => run_blame(opts, args, true),
        "grep" => run_grep(opts, args),
        "bisect" => run_bisect(opts, args),
        _ => Err(CliError::usage(format!("unknown command '{}'", command))),
    }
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
    use rgit_index_worktree::{EntryFlags, IndexEntry, IndexWriteOptions, StatData};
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

