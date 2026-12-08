//! `git blame` and `git annotate` CLI frontend: argument parsing, revision & range
//! disambiguation, `-L` multi-range + userdiff `:funcname` resolution, `.mailmap` mapping,
//! `--progress` reporting, and human / `-c` / `--porcelain` / `--line-porcelain` /
//! `--incremental` formatters.

use crate::cli_util::{abbrev_oid, peel_to_commit, peel_to_tree, quote_path, quote_path_for_config, resolve_rev, CliError};
use crate::cmd::blame_engine::{
    lookup_blob_in_tree_path, run_blame_engine, split_lines_no_nl, BlameEngineRequest,
};
use crate::cmd::diff_userdiff::{resolve_funcname_matcher, FuncnameMatcher};
use crate::cmd::line_log::RangeSet;
use crate::cmd::rev_parse::read_grafts_map;
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::Index;
use rgit_object::{ObjectId, ObjectKind, Signature, Timestamp};
use rgit_odb_pack::Odb;
use rgit_refs_config::{AttributeStack, RepoPaths};
use rgit_revwalk_diff::{
    format_line_porcelain, format_porcelain, grep_bytes, timestamp_to_civil, BlameLine,
    BlameOptions, DetailedBlameResult, GrepOptions,
};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

/// Date formatting modes shared with `git bisect` display output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlameDateFormat {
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
    show_email: Option<bool>,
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
    progress: Option<bool>,
    first_parent: bool,
    reverse: bool,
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
                cli.show_email = Some(true);
                i += 1;
            }
            "--no-show-email" => {
                cli.show_email = Some(false);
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
            "--reverse" => {
                cli.reverse = true;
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
            "--progress" => {
                cli.progress = Some(true);
                i += 1;
            }
            "--no-progress" => {
                cli.progress = Some(false);
                i += 1;
            }
            "--score-debug"
            | "--color-lines"
            | "--no-color-lines"
            | "--color-by-age"
            | "--no-color-by-age"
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
                cli.long_rev = false;
                i += 1;
            }
            "--no-abbrev" => {
                cli.long_rev = true;
                cli.abbrev = None;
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
                cli.long_rev = false;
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
                        'e' => cli.show_email = Some(true),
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

/// Entry point for `git blame` (`is_annotate = false`) and `git annotate` (`is_annotate = true`).
pub(crate) fn run_blame(
    opts: &GlobalOpts,
    args: &[String],
    is_annotate: bool,
) -> Result<i32, CliError> {
    let cli = parse_blame_args(args, is_annotate)?;
    let repo = Repo::open(opts)?;

    // Resolve target path and revision expression(s).
    let (rev_args, file_arg) = disambiguate_blame_positionals(&repo, &cli)?;
    let rel_path = repo.rel_path(&file_arg)?;

    let (mut start_rev, boundary_revs) = resolve_blame_revisions(&repo, &rev_args, cli.reverse)?;

    // Collect `--ignore-rev`, `--ignore-revs-file`, and config `blame.ignoreRevsFile`.
    let ignore_revs = collect_ignore_revs(&repo, &cli)?;

    // Prepare optional temporary worktree overlay for `--contents <file>`.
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
        start_rev = None;
        RepoPaths::from_parts(
            repo.paths().git_dir().to_path_buf(),
            repo.paths().common_dir().to_path_buf(),
            Some(temp_dir),
            false,
        )
    } else {
        // When blaming a worktree file (no revision given and not bare), verify HEAD exists and
        // the path is tracked in HEAD (fast tree path lookup, zero index I/O) or staged in index.
        if start_rev.is_none() {
            validate_worktree_blame_target(&repo, &rel_path)?;
        }
        repo.paths().clone()
    };

    // Resolve and merge `-L` specs (if any) into sorted, disjoint 1-based inclusive ranges.
    let line_ranges: Vec<(usize, usize)> = if cli.line_specs.is_empty() {
        Vec::new()
    } else {
        let target_lines = load_blame_target_lines(
            repo.odb(),
            &effective_paths,
            &rel_path,
            start_rev.as_ref(),
        )?;
        match parse_and_resolve_blame_line_ranges(&repo, &rel_path, &cli.line_specs, &target_lines)
        {
            Ok(ranges) => ranges,
            Err(err) => {
                if let Some(td) = temp_wt_guard {
                    let _ = fs::remove_dir_all(&td);
                }
                return Err(err);
            }
        }
    };

    let indent_heuristic = cli.indent_heuristic.unwrap_or_else(|| {
        repo.config()
            .get_bool("diff.indentheuristic")
            .and_then(|r| r.ok())
            .unwrap_or(true)
    });

    let grafts = read_grafts_map(&repo);
    let blame_opts = BlameOptions {
        line_range: None,
        follow_renames: cli.follow_renames,
        detect_copies: cli.detect_copies,
        ignore_revs,
        ignore_whitespace: cli.ignore_whitespace,
        reverse: cli.reverse,
    };

    let req = BlameEngineRequest {
        odb: repo.odb(),
        paths: &effective_paths,
        rel_path: rel_path.as_bytes(),
        start_rev: start_rev.as_ref(),
        boundary_revs: &boundary_revs,
        line_ranges: &line_ranges,
        blame_opts: &blame_opts,
        first_parent: cli.first_parent,
        indent_heuristic,
        grafts: &grafts,
    };

    let engine_result = run_blame_engine(&req);
    if let Some(td) = temp_wt_guard {
        let _ = fs::remove_dir_all(&td);
    }
    let mut combined = engine_result?;

    if cli.progress == Some(true) {
        let total = combined.result.lines.len();
        if total > 0 {
            let mut stderr = io::stderr();
            let _ = write!(stderr, "Blaming lines: 100% ({}/{}), done.\n", total, total);
        }
    }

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

// ===========================================================================
// Revision & Target Disambiguation
// ===========================================================================

fn disambiguate_blame_positionals(
    repo: &Repo,
    cli: &BlameCliOpts,
) -> Result<(Vec<String>, String), CliError> {
    if cli.saw_dashdash {
        if cli.positional_after_dash.len() != 1 {
            return Err(CliError::usage(
                "usage: git blame [<options>] [<rev-opts>] [<rev>] [--] <file>",
            ));
        }
        return Ok((
            cli.positional_before_dash.clone(),
            cli.positional_after_dash[0].clone(),
        ));
    }

    match cli.positional_before_dash.as_slice() {
        [] => Err(CliError::usage(
            "usage: git blame [<options>] [<rev-opts>] [<rev>] [--] <file>",
        )),
        [file] => Ok((Vec::new(), file.clone())),
        [first, second] => {
            // Standard order: `<rev> <file>`, or legacy order: `<file> <rev>`.
            if looks_like_blame_rev(repo, first) {
                Ok((vec![first.clone()], second.clone()))
            } else if looks_like_blame_rev(repo, second) {
                Ok((vec![second.clone()], first.clone()))
            } else {
                // Default to `<rev> <file>` so revision errors report cleanly.
                Ok((vec![first.clone()], second.clone()))
            }
        }
        many => {
            // Multiple revision args followed by `<file>`, e.g. `^HEAD~2 HEAD file`.
            let (file, revs) = many.split_last().unwrap();
            Ok((revs.to_vec(), file.clone()))
        }
    }
}

fn looks_like_blame_rev(repo: &Repo, expr: &str) -> bool {
    if let Some(neg) = expr.strip_prefix('^') {
        return !neg.is_empty() && resolve_rev(repo, neg).is_ok();
    }
    if let Some((a, b)) = expr.split_once("..") {
        let b_clean = b.strip_prefix('.').unwrap_or(b);
        let a_ok = a.is_empty() || resolve_rev(repo, a).is_ok();
        let b_ok = b_clean.is_empty() || resolve_rev(repo, b_clean).is_ok();
        return a_ok && b_ok;
    }
    resolve_rev(repo, expr).is_ok()
}

fn resolve_blame_revisions(
    repo: &Repo,
    rev_args: &[String],
    reverse: bool,
) -> Result<(Option<ObjectId>, Vec<ObjectId>), CliError> {
    let mut positive: Option<ObjectId> = None;
    let mut negatives: Vec<ObjectId> = Vec::new();

    for expr in rev_args {
        if let Some(neg) = expr.strip_prefix('^') {
            if neg.is_empty() {
                return Err(CliError::fatal(format!("bad revision '{}'", expr)));
            }
            let id = resolve_rev(repo, neg)?;
            negatives.push(peel_to_commit(repo.odb(), &id)?);
        } else if let Some((bottom, top)) = expr.split_once("..") {
            let top_clean = top.strip_prefix('.').unwrap_or(top);
            let b_id = if bottom.is_empty() {
                resolve_rev(repo, "HEAD")?
            } else {
                resolve_rev(repo, bottom)?
            };
            let t_id = if top_clean.is_empty() {
                resolve_rev(repo, "HEAD")?
            } else {
                resolve_rev(repo, top_clean)?
            };
            negatives.push(peel_to_commit(repo.odb(), &b_id)?);
            positive = Some(peel_to_commit(repo.odb(), &t_id)?);
        } else {
            let id = resolve_rev(repo, expr)?;
            positive = Some(peel_to_commit(repo.odb(), &id)?);
        }
    }

    if reverse {
        let (start_rev, end_revs) = if !negatives.is_empty() {
            let end_commit = match positive {
                Some(p) => p,
                None => {
                    let h = resolve_rev(repo, "HEAD")?;
                    peel_to_commit(repo.odb(), &h)?
                }
            };
            (Some(negatives[0]), vec![end_commit])
        } else if let Some(p) = positive {
            let h = resolve_rev(repo, "HEAD")?;
            let end_commit = peel_to_commit(repo.odb(), &h)?;
            (Some(p), vec![end_commit])
        } else {
            (None, Vec::new())
        };
        Ok((start_rev, end_revs))
    } else {
        let mut start_rev = positive;
        if start_rev.is_none() && repo.paths().work_tree().is_none() {
            // Bare repository without explicit starting commit defaults to HEAD.
            let h = resolve_rev(repo, "HEAD")?;
            start_rev = Some(peel_to_commit(repo.odb(), &h)?);
        }
        Ok((start_rev, negatives))
    }
}

/// Validates worktree blame targets when no explicit revision is passed:
/// - `HEAD` must resolve to a commit (fails with `no such ref: HEAD` on empty repo).
/// - `rel_path` must exist in `HEAD` tree (fast single-path tree lookup with 0 index reads)
///   OR be staged in `.git/index`.
fn validate_worktree_blame_target(repo: &Repo, rel_path: &str) -> Result<(), CliError> {
    let head_oid = repo
        .refs()
        .resolve("HEAD")?
        .ok_or_else(|| CliError::fatal("no such ref: HEAD"))?;
    let head_tree = peel_to_tree(repo.odb(), &head_oid)?;
    if lookup_blob_in_tree_path(repo.odb(), &head_tree, rel_path.as_bytes())?.is_some() {
        return Ok(());
    }
    let idx_path = repo.paths().index_path();
    if idx_path.is_file() {
        if let Ok(index) = Index::read(&idx_path) {
            if index.entries().iter().any(|e| e.path() == rel_path.as_bytes()) {
                return Ok(());
            }
        }
    }
    Err(CliError::fatal(format!(
        "no such path '{}' in HEAD",
        rel_path
    )))
}

fn collect_ignore_revs(repo: &Repo, cli: &BlameCliOpts) -> Result<Vec<ObjectId>, CliError> {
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
        let p = resolve_ignore_revs_path(repo, file_str);
        let text = fs::read_to_string(&p).map_err(|e| {
            CliError::fatal(format!(
                "could not open object name list: {}: {}",
                file_str, e
            ))
        })?;
        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let id = resolve_rev(repo, line)
                .map_err(|_| CliError::fatal(format!("invalid object name: {}", line)))?;
            let cid = peel_to_commit(repo.odb(), &id)?;
            ignore_revs.push(cid);
        }
    }
    for rev_str in &cli.ignore_revs {
        let id = resolve_rev(repo, rev_str)?;
        let cid = peel_to_commit(repo.odb(), &id)?;
        ignore_revs.push(cid);
    }
    Ok(ignore_revs)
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
    paths: &RepoPaths,
    rel_path: &str,
    rev: Option<&ObjectId>,
) -> Result<Vec<Vec<u8>>, CliError> {
    let raw = match rev {
        Some(oid) => {
            let tree_id = peel_to_tree(odb, oid)?;
            let blob_id = lookup_blob_in_tree_path(odb, &tree_id, rel_path.as_bytes())?
                .ok_or_else(|| {
                    CliError::fatal(format!("no such path '{}' in {}", rel_path, oid))
                })?;
            let obj = odb
                .read(&blob_id)?
                .ok_or_else(|| CliError::fatal(format!("blob {} not found", blob_id)))?;
            obj.into_data()
        }
        None => {
            let wt = paths
                .work_tree()
                .ok_or_else(|| CliError::fatal("this operation must be run in a work tree"))?;
            fs::read(wt.join(rel_path))
                .map_err(|e| CliError::fatal(format!("cannot stat path '{}': {}", rel_path, e)))?
        }
    };
    Ok(split_lines_no_nl(&raw))
}

// ===========================================================================
// Full `-L` Multi-Range Parser & Userdiff `:funcname` Resolver
// ===========================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
enum BlameRangeEndpoint {
    Omitted,
    Line(usize),
    Regex(String),
    RelPlus(usize),
    RelMinus(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum BlameLineSpec {
    Funcname {
        reset_anchor: bool,
        pattern: String,
    },
    Range {
        reset_anchor: bool,
        start: BlameRangeEndpoint,
        end: Option<BlameRangeEndpoint>,
    },
}

/// Scans `/pattern/` starting at `s[0] == '/'` (unescaping `\/`), returning `(pattern, rest)`.
fn scan_blame_slash_regex(s: &str) -> Option<(String, &str)> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'/') {
        return None;
    }
    let mut pat = String::new();
    let mut i = 1usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            if bytes[i + 1] == b'/' {
                pat.push('/');
            } else {
                pat.push('\\');
                pat.push(bytes[i + 1] as char);
            }
            i += 2;
            continue;
        }
        if bytes[i] == b'/' {
            return Some((pat, &s[i + 1..]));
        }
        let ch = s[i..].chars().next()?;
        pat.push(ch);
        i += ch.len_utf8();
    }
    None
}

fn parse_blame_line_spec(raw: &str) -> Result<BlameLineSpec, CliError> {
    let (reset_anchor, rest) = match raw.strip_prefix('^') {
        Some(r) => (true, r),
        None => (false, raw),
    };

    if let Some(func_pat) = rest.strip_prefix(':') {
        if func_pat.is_empty() {
            return Err(CliError::fatal(format!("invalid -L range '{}'", raw)));
        }
        return Ok(BlameLineSpec::Funcname {
            reset_anchor,
            pattern: func_pat.to_string(),
        });
    }

    let (start, after_start) = if rest.starts_with('/') {
        let Some((pat, rem)) = scan_blame_slash_regex(rest) else {
            return Err(CliError::fatal(format!("invalid -L range '{}'", raw)));
        };
        (BlameRangeEndpoint::Regex(pat), rem)
    } else if rest.starts_with(',') {
        if reset_anchor {
            return Err(CliError::fatal(format!("invalid -L range '{}'", raw)));
        }
        (BlameRangeEndpoint::Omitted, rest)
    } else {
        if reset_anchor {
            return Err(CliError::fatal(format!("invalid -L range '{}'", raw)));
        }
        let mut idx = 0usize;
        let bytes = rest.as_bytes();
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            idx += 1;
        }
        if idx == 0 {
            return Err(CliError::fatal(format!("invalid -L range '{}'", raw)));
        }
        let n = rest[..idx]
            .parse::<usize>()
            .map_err(|_| CliError::fatal(format!("invalid -L range '{}'", raw)))?;
        if n == 0 {
            return Err(CliError::fatal("-L invalid line number: 0"));
        }
        (BlameRangeEndpoint::Line(n), &rest[idx..])
    };

    let end = if after_start.is_empty() {
        None
    } else if let Some(after_comma) = after_start.strip_prefix(',') {
        if after_comma.is_empty() {
            Some(BlameRangeEndpoint::Omitted)
        } else if after_comma.starts_with('/') {
            let Some((pat, rem)) = scan_blame_slash_regex(after_comma) else {
                return Err(CliError::fatal(format!("invalid -L range '{}'", raw)));
            };
            if !rem.is_empty() {
                return Err(CliError::fatal(format!("invalid -L range '{}'", raw)));
            }
            Some(BlameRangeEndpoint::Regex(pat))
        } else if let Some(delta_s) = after_comma.strip_prefix('+') {
            if delta_s.is_empty() || !delta_s.bytes().all(|b| b.is_ascii_digit()) {
                return Err(CliError::fatal(format!("invalid -L offset '{}'", after_comma)));
            }
            let n = delta_s
                .parse::<usize>()
                .map_err(|_| CliError::fatal(format!("invalid -L offset '{}'", after_comma)))?;
            if n == 0 {
                return Err(CliError::fatal("-L invalid empty range"));
            }
            Some(BlameRangeEndpoint::RelPlus(n))
        } else if let Some(delta_s) = after_comma.strip_prefix('-') {
            if delta_s.is_empty() || !delta_s.bytes().all(|b| b.is_ascii_digit()) {
                return Err(CliError::fatal(format!("invalid -L offset '{}'", after_comma)));
            }
            let n = delta_s
                .parse::<usize>()
                .map_err(|_| CliError::fatal(format!("invalid -L offset '{}'", after_comma)))?;
            if n == 0 {
                return Err(CliError::fatal("-L invalid empty range"));
            }
            Some(BlameRangeEndpoint::RelMinus(n))
        } else {
            if !after_comma.bytes().all(|b| b.is_ascii_digit()) {
                return Err(CliError::fatal(format!("invalid -L end '{}'", after_comma)));
            }
            let n = after_comma
                .parse::<usize>()
                .map_err(|_| CliError::fatal(format!("invalid -L end '{}'", after_comma)))?;
            if n == 0 {
                return Err(CliError::fatal("-L invalid line number: 0"));
            }
            Some(BlameRangeEndpoint::Line(n))
        }
    } else {
        return Err(CliError::fatal(format!("invalid -L range '{}'", raw)));
    };

    Ok(BlameLineSpec::Range {
        reset_anchor,
        start,
        end,
    })
}

fn blame_regex_matches_line(line: &[u8], pattern: &str) -> Result<bool, CliError> {
    let gopts = GrepOptions {
        text: true,
        ..GrepOptions::default()
    };
    if line.is_empty() {
        return Ok(!grep_bytes("", b"\n", pattern, &gopts)?.is_empty());
    }
    Ok(!grep_bytes("", line, pattern, &gopts)?.is_empty())
}

fn load_attrs_for_blame_path(repo: &Repo, rel_path: &str) -> AttributeStack {
    let mut stack = AttributeStack::new();
    let _ = stack.load_global(repo.config());
    if let Ok(wt) = repo.work_tree() {
        let mut dir_prefixes = vec![String::new()];
        let parts: Vec<&str> = rel_path.split('/').collect();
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
            let attr_path = if dir.is_empty() {
                wt.join(".gitattributes")
            } else {
                wt.join(dir).join(".gitattributes")
            };
            if attr_path.is_file() {
                let _ = stack.add_file(Path::new(dir), &attr_path);
            }
        }
    }
    let _ = stack.add_info_attributes(repo.paths());
    stack
}

/// Parses and resolves all `-L` specs against `lines` (tracking sequential anchors and merging
/// overlapping, adjacent, or unordered ranges into sorted disjoint 1-based inclusive ranges).
fn parse_and_resolve_blame_line_ranges(
    repo: &Repo,
    rel_path: &str,
    specs: &[String],
    lines: &[Vec<u8>],
) -> Result<Vec<(usize, usize)>, CliError> {
    let nlines = lines.len();
    let mut anchor_1idx = 1usize;
    let mut range_set = RangeSet::new();
    let mut cached_funcname_matcher: Option<FuncnameMatcher> = None;

    for raw in specs {
        let parsed = parse_blame_line_spec(raw)?;
        if nlines == 0 {
            return Err(CliError::fatal(format!(
                "file {} has only 0 lines",
                rel_path
            )));
        }

        let (lo_1, hi_1) = match parsed {
            BlameLineSpec::Funcname {
                reset_anchor,
                pattern,
            } => {
                let search_start_1 = if reset_anchor { 1 } else { anchor_1idx.max(1) };
                if search_start_1 > nlines {
                    return Err(CliError::fatal(format!(
                        "-L parameter '{}' starting at line {}: no match",
                        pattern, search_start_1
                    )));
                }
                // Validate regex syntax up front.
                let _ = blame_regex_matches_line(b"", &pattern)?;

                if cached_funcname_matcher.is_none() {
                    let attrs = load_attrs_for_blame_path(repo, rel_path);
                    let matcher = resolve_funcname_matcher(
                        Some(repo.config()),
                        Some(&attrs),
                        rel_path.as_bytes(),
                    )?;
                    cached_funcname_matcher = Some(matcher);
                }
                let matcher = cached_funcname_matcher.as_ref().unwrap();

                let mut found_start: Option<usize> = None;
                for (idx, line) in lines.iter().enumerate().skip(search_start_1 - 1) {
                    if matcher.is_funcname_line(line)
                        && blame_regex_matches_line(line, &pattern)?
                    {
                        found_start = Some(idx);
                        break;
                    }
                }
                let Some(start_0) = found_start else {
                    return Err(CliError::fatal(format!(
                        "-L parameter '{}' starting at line {}: no match",
                        pattern, search_start_1
                    )));
                };

                let mut end_0 = nlines;
                for (idx, line) in lines.iter().enumerate().skip(start_0 + 1) {
                    if matcher.is_funcname_line(line) {
                        end_0 = idx;
                        break;
                    }
                }
                (start_0 + 1, end_0)
            }
            BlameLineSpec::Range {
                reset_anchor,
                start,
                end,
            } => {
                let search_start_1 = if reset_anchor { 1 } else { anchor_1idx.max(1) };
                let start_1 = match start {
                    BlameRangeEndpoint::Omitted => 1usize,
                    BlameRangeEndpoint::Line(n) => {
                        if n == 0 || n > nlines {
                            return Err(CliError::fatal(format!(
                                "file {} has only {} lines",
                                rel_path, nlines
                            )));
                        }
                        n
                    }
                    BlameRangeEndpoint::Regex(pat) => {
                        if search_start_1 > nlines {
                            return Err(CliError::fatal(format!(
                                "-L parameter '{}' starting at line {}: regexec() failed to match",
                                pat, search_start_1
                            )));
                        }
                        let mut found = None;
                        for (idx, line) in lines.iter().enumerate().skip(search_start_1 - 1) {
                            if blame_regex_matches_line(line, &pat)? {
                                found = Some(idx + 1);
                                break;
                            }
                        }
                        found.ok_or_else(|| {
                            CliError::fatal(format!(
                                "-L parameter '{}' starting at line {}: regexec() failed to match",
                                pat, search_start_1
                            ))
                        })?
                    }
                    BlameRangeEndpoint::RelPlus(_) | BlameRangeEndpoint::RelMinus(_) => {
                        return Err(CliError::fatal(format!("invalid -L range '{}'", raw)));
                    }
                };

                match end {
                    None | Some(BlameRangeEndpoint::Omitted) => (start_1, nlines),
                    Some(BlameRangeEndpoint::Line(m)) => {
                        let clamped = m.min(nlines);
                        if clamped < start_1 {
                            (clamped, start_1)
                        } else {
                            (start_1, clamped)
                        }
                    }
                    Some(BlameRangeEndpoint::RelPlus(k)) => {
                        let hi = start_1.saturating_add(k - 1).min(nlines);
                        (start_1, hi)
                    }
                    Some(BlameRangeEndpoint::RelMinus(k)) => {
                        let lo = start_1.saturating_sub(k - 1).max(1);
                        (lo, start_1)
                    }
                    Some(BlameRangeEndpoint::Regex(pat)) => {
                        let end_search_1 = start_1 + 1;
                        if end_search_1 > nlines {
                            return Err(CliError::fatal(format!(
                                "-L parameter '{}' starting at line {}: regexec() failed to match",
                                pat, end_search_1
                            )));
                        }
                        let mut found = None;
                        for (idx, line) in lines.iter().enumerate().skip(end_search_1 - 1) {
                            if blame_regex_matches_line(line, &pat)? {
                                found = Some(idx + 1);
                                break;
                            }
                        }
                        let hi = found.ok_or_else(|| {
                            CliError::fatal(format!(
                                "-L parameter '{}' starting at line {}: regexec() failed to match",
                                pat, end_search_1
                            ))
                        })?;
                        (start_1, hi)
                    }
                }
            }
        };

        anchor_1idx = hi_1 + 1;
        range_set.add(lo_1 - 1, hi_1);
    }

    Ok(range_set
        .ranges
        .into_iter()
        .map(|(lo_0, hi_0)| (lo_0 + 1, hi_0))
        .collect())
}

// ===========================================================================
// Output Formatters (Human, `-c` / `annotate`, `--incremental`)
// ===========================================================================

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

    let show_email = cli.show_email.unwrap_or_else(|| {
        repo.config()
            .get_bool("blame.showemail")
            .and_then(|r| r.ok())
            .unwrap_or(false)
    });

    // Determine whether filenames differ across blamed lines (Git auto-shows filename if so).
    let first_path = lines[0].original_path.as_slice();
    let multi_paths = lines.iter().any(|l| l.original_path.as_slice() != first_path);
    let show_filename = cli.show_name || multi_paths;

    // Total OID column width (including optional `^` boundary marker):
    // - `-l` / `--no-abbrev` / `--abbrev=40`: 40 chars (regular = 40 hex, boundary = `^` + 39 hex)
    // - `--abbrev=N` (N < 40): `(N.max(4) + 1).min(40)` (regular = N+1 hex, boundary = `^` + N hex)
    // - default: `(abbrev_len.clamp(7, 40) + 1).min(40)` (typically 8: regular = 8, boundary = `^` + 7)
    let oid_width = if cli.long_rev {
        40
    } else if let Some(n) = cli.abbrev {
        if n >= 40 {
            40
        } else {
            (n.max(4) + 1).min(40)
        }
    } else {
        let sample = abbrev_oid(repo.odb(), repo.config(), &lines[0].commit, None);
        (sample.len().clamp(7, 40) + 1).min(40)
    };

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
        let author_str = blame_author_str(l, show_email);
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

        let hex = l.commit.to_hex();
        let oid_str = if is_boundary && cli.blank_boundary {
            " ".repeat(oid_width)
        } else if is_boundary && !cli.compat_annotate {
            // Standard blame prefixes boundary commits with `^` while preserving `oid_width`.
            format!("^{}", &hex[..oid_width.saturating_sub(1)])
        } else {
            // `git annotate` / `git blame -c` never prints a `^` boundary prefix.
            hex[..oid_width].to_string()
        };

        if cli.compat_annotate {
            // `git annotate` / `git blame -c` tab-delimited format:
            // `<oid>\t(<author:>10>\t<date>\t<lno>)<content>\n`
            let author_str = blame_author_str(l, show_email);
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
                out.extend_from_slice(
                    format!(" {:<width$}", q, width = max_filename_len).as_bytes(),
                );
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
                let author_str = blame_author_str(l, show_email);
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

pub(crate) fn format_blame_date(ts: &Timestamp, fmt: BlameDateFormat) -> String {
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

// ===========================================================================
// `.mailmap` Resolution
// ===========================================================================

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
        let new_name = entry.proper_name.as_deref().unwrap_or_else(|| sig.name());
        let new_email = entry.proper_email.as_deref().unwrap_or_else(|| sig.email());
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::blame_engine::format_blame_summary_first_non_blank;
    use rgit_index_worktree::{EntryFlags, IndexEntry, IndexWriteOptions, StatData};
    use rgit_object::{Commit, ObjectKind, Signature, Timestamp};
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
                "rgit-cli-blame-test-{}-{}-{}",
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
            &[("f.txt", 0o100644, b"first\nsecond-mod\nthird-mod\n")],
            vec![c2],
            "Carol",
            "carol@example.com",
            1_700_000_200,
            "commit three\n",
        );

        let opts = tr.global_opts();
        for args in [
            vec!["f.txt"],
            vec!["-L", "1,2", "--porcelain", "f.txt"],
            vec!["-L", "2,+2", "--line-porcelain", "f.txt"],
            vec!["-L", "/second/,+1", "--incremental", "f.txt"],
            vec![
                "-e",
                "-f",
                "-n",
                "-l",
                "-t",
                "-w",
                "-M",
                "-C",
                "--first-parent",
                "f.txt",
            ],
            vec!["-s", "--abbrev=10", "f.txt"],
            vec!["--ignore-rev", &c2.to_hex(), "--porcelain", "f.txt"],
            vec!["--reverse", &format!("{}..HEAD", c1.to_hex()), "f.txt"],
        ] {
            let sargs: Vec<String> = args.into_iter().map(|s| s.to_string()).collect();
            assert_eq!(run_blame(&opts, &sargs, false).unwrap(), 0);
        }

        // --contents and --ignore-revs-file
        tr.write_worktree("alt.txt", b"first\nsecond-mod\nlocal-line\n");
        tr.write_worktree(
            "ignore-revs.txt",
            format!("# comment\n{}\n", c2.to_hex()).as_bytes(),
        );
        let alt_str = tr.root.join("alt.txt").to_string_lossy().into_owned();
        let ign_str = tr
            .root
            .join("ignore-revs.txt")
            .to_string_lossy()
            .into_owned();
        assert_eq!(
            run_blame(
                &opts,
                &TestRepo::sargs(&[
                    "--contents",
                    &alt_str,
                    "--ignore-revs-file",
                    &ign_str,
                    "--porcelain",
                    "f.txt",
                ]),
                false,
            )
            .unwrap(),
            0
        );

        // `annotate` tab-delimited compatibility format
        assert_eq!(
            run_blame(&opts, &TestRepo::sargs(&["-L", "1,3", "f.txt"]), true).unwrap(),
            0
        );

        // Untracked file must fail
        tr.write_worktree("untracked.txt", b"");
        assert!(run_blame(&opts, &TestRepo::sargs(&["untracked.txt"]), false).is_err());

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
    fn line_range_parsing_merging_anchors_and_userdiff() {
        let tr = TestRepo::new("blame_ranges");
        tr.write_worktree(".gitattributes", b"file.f03 diff=fortran\n");
        let _c1 = tr.commit_files(
            &[(
                "file.f03",
                0o100644,
                b"DO NOT MATCH THIS LINE\nfunction RIGHT(a, b) result(c)\nAS THE DEFAULT DRIVER WOULD\n\ninteger, intent(in) :: ChangeMe\n",
            )],
            vec![],
            "Alice",
            "alice@example.com",
            1_700_000_000,
            "add fortran\n",
        );

        let repo = Repo::open(&tr.global_opts()).unwrap();
        let lines = split_lines_no_nl(
            b"DO NOT MATCH THIS LINE\nfunction RIGHT(a, b) result(c)\nAS THE DEFAULT DRIVER WOULD\n\ninteger, intent(in) :: ChangeMe\n",
        );

        // Userdiff :funcname resolves Fortran function block (lines 2..=5).
        let got = parse_and_resolve_blame_line_ranges(
            &repo,
            "file.f03",
            &[":RIGHT".to_string()],
            &lines,
        )
        .unwrap();
        assert_eq!(got, vec![(2, 5)]);

        // Unordered, overlapping, adjacent, and reversed Y,X ranges normalize cleanly.
        let merged = parse_and_resolve_blame_line_ranges(
            &repo,
            "file.f03",
            &["4,2".to_string(), "5,5".to_string(), "1,2".to_string()],
            &lines,
        )
        .unwrap();
        assert_eq!(merged, vec![(1, 5)]);

        // Invalid specs rejected.
        for bad in ["0", ",0", "1,+0", "1,-0", "-1", "1,^/RIGHT/", "1,+", "1,Y"] {
            assert!(
                parse_and_resolve_blame_line_ranges(&repo, "file.f03", &[bad.to_string()], &lines)
                    .is_err(),
                "expected '{}' to fail",
                bad
            );
        }
    }

    #[test]
    fn first_non_blank_summary_and_reverse_first_parent() {
        let oid = ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap();
        assert_eq!(
            format_blame_summary_first_non_blank(&oid, "\n  \n\t\noneline\n\nbody\n"),
            "oneline"
        );
        assert_eq!(
            format_blame_summary_first_non_blank(&oid, "\n  indented\n"),
            "  indented"
        );
        assert_eq!(
            format_blame_summary_first_non_blank(&oid, "\n   \n\t\n"),
            format!("({})", oid)
        );

        // Build t8009 DAG: A0 -> A1 -> A2(A1, B2) -> A3(A2, C1), where B2 changed file.t and C1 kept line0.
        let tr = TestRepo::new("blame_rev_fp");
        let a0 = tr.commit_files(
            &[("file.t", 0o100644, b"line0\n")],
            vec![],
            "A",
            "a@test",
            1_700_000_000,
            "A0\n",
        );
        let a1 = tr.commit_files(
            &[("file.t", 0o100644, b"line0\n")],
            vec![a0],
            "A",
            "a@test",
            1_700_000_010,
            "A1\n",
        );
        let b2 = tr.commit_files(
            &[("file.t", 0o100644, b"line0changed\n")],
            vec![a0],
            "B",
            "b@test",
            1_700_000_020,
            "B2\n",
        );
        let a2 = tr.commit_files(
            &[("file.t", 0o100644, b"line0changed\n")],
            vec![a1, b2],
            "M",
            "m@test",
            1_700_000_030,
            "A2\n",
        );
        let c1 = tr.commit_files(
            &[("file.t", 0o100644, b"line0\n")],
            vec![a1],
            "C",
            "c@test",
            1_700_000_040,
            "C1\n",
        );
        let a3 = tr.commit_files(
            &[("file.t", 0o100644, b"line0changed\n")],
            vec![a2, c1],
            "M",
            "m@test",
            1_700_000_050,
            "A3\n",
        );

        let repo = Repo::open(&tr.global_opts()).unwrap();
        let grafts = HashMap::new();
        let blame_opts = BlameOptions {
            reverse: true,
            ..BlameOptions::default()
        };
        let res = run_blame_engine(&BlameEngineRequest {
            odb: repo.odb(),
            paths: repo.paths(),
            rel_path: b"file.t",
            start_rev: Some(&a0),
            boundary_revs: &[a3],
            line_ranges: &[],
            blame_opts: &blame_opts,
            first_parent: true,
            indent_heuristic: true,
            grafts: &grafts,
        })
        .unwrap();
        assert_eq!(res.result.lines.len(), 1);
        assert_eq!(res.result.lines[0].commit, a1);
    }
}
