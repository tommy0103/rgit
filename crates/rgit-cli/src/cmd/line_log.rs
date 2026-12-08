//! Pickaxe (`-S`, `-G`, `--find-object`) and line-level history tracking (`git log -L`).
//!
//! This module owns:
//! - Pickaxe option validation (`validate_pickaxe_opts`), `.gitattributes` `diff.<driver>.textconv`
//!   enforcement (`check_pickaxe_textconv`), and per-file pickaxe filtering (`apply_pickaxe`).
//! - The full Git `line-log` (`-L <start>,<end>:<file>` and `-L :<funcname>:<file>`) engine:
//!   range specification parsing, userdiff-backed funcname boundary detection (sharing
//!   `cmd::diff_userdiff`), `RangeSet` union/merging, 0-context edit-hunk range mapping across
//!   commits, rename following, merge simplification, `--parents` parent rewriting, and clipped
//!   unified hunk rendering.

use crate::cli_util::{peel_to_commit, peel_to_tree, CliError};
use crate::cmd::diff::{DiffCliOpts, DiffExtra};
use crate::cmd::diff_algo::compute_blob_hunks;
use crate::cmd::diff_opts::load_worktree_attrs;
use crate::cmd::diff_userdiff::{resolve_funcname_matcher, FuncnameMatcher};
use crate::cmd::pretty::{
    contains_decoration_placeholder, format_raw_commit_cli_bytes, lookup_tree_path_oid,
    resolve_pretty_alias_checked, write_pretty_commit_record, CliFormatContext, DecorateMode,
    DecorationMap, LenientCommit,
};
use crate::cmd::rev_list::{commit_passes_filters, WalkOpts};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{AttributeStack, AttributeValue};
use rgit_revwalk_diff::{
    diff_blobs, grep_bytes, similarity_score, DiffFile, DiffOptions, GrepOptions, Hunk, LineKind,
    PrettyOptions,
};
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::Path;

// ===========================================================================
// 1. Pickaxe Validation, Textconv Check & Filtering (`-S`, `-G`, `--find-object`)
// ===========================================================================

/// Validates mutually-exclusive pickaxe CLI options before walking or diffing.
pub(crate) fn validate_pickaxe_opts(opts: &DiffCliOpts) -> Result<(), CliError> {
    let mut mode_count = 0usize;
    if opts.pickaxe_s.is_some() {
        mode_count += 1;
    }
    if opts.pickaxe_g.is_some() {
        mode_count += 1;
    }
    if opts.find_object.is_some() {
        mode_count += 1;
    }
    if mode_count > 1 {
        return Err(CliError::fatal(
            "options '-G', '-S', and '--find-object' cannot be used together",
        ));
    }
    if opts.pickaxe_all && opts.find_object.is_some() {
        return Err(CliError::fatal(
            "options '--pickaxe-all' and '--find-object' cannot be used together, use '--pickaxe-all' with '-G' and '-S'",
        ));
    }
    if opts.pickaxe_g.is_some() && opts.pickaxe_regex {
        return Err(CliError::fatal(
            "options '-G' and '--pickaxe-regex' cannot be used together, use '--pickaxe-regex' with '-S'",
        ));
    }
    Ok(())
}

/// Checks whether any file being inspected by pickaxe (`-S`/`-G`) has a configured
/// `diff.<driver>.textconv` filter when `--textconv` is enabled (default).
///
/// Short-circuits in O(1) with zero filesystem I/O when no `diff.*.textconv` config is set.
pub(crate) fn check_pickaxe_textconv(
    repo: &Repo,
    files: &[DiffFile],
    cli_opts: &DiffCliOpts,
) -> Result<(), CliError> {
    if !cli_opts.allow_textconv
        || (cli_opts.pickaxe_s.is_none() && cli_opts.pickaxe_g.is_none())
        || files.is_empty()
    {
        return Ok(());
    }

    // Collect configured non-empty `diff.<driver>.textconv` entries (case-insensitive section/key).
    let mut drivers: HashMap<String, String> = HashMap::new();
    for (_scope, key, val) in repo.config().entries() {
        let lower = key.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("diff.") {
            if let Some(driver) = rest.strip_suffix(".textconv") {
                if !driver.is_empty() {
                    if let Some(cmd) = val {
                        if !cmd.is_empty() {
                            drivers.insert(driver.to_string(), cmd.clone());
                        } else {
                            drivers.remove(driver);
                        }
                    }
                }
            }
        }
    }
    if drivers.is_empty() {
        return Ok(());
    }

    let wt = repo.paths().work_tree();
    for f in files {
        let path_bytes = f
            .new_path
            .as_deref()
            .or(f.old_path.as_deref())
            .unwrap_or_default();
        if path_bytes.is_empty() {
            continue;
        }
        let rel = String::from_utf8_lossy(path_bytes);
        let mut stack = AttributeStack::new();
        let _ = stack.load_global(repo.config());
        if let Some(wt_root) = wt {
            // Walk parent directories from repo root down to file's directory.
            let mut dir_prefixes = vec![String::new()];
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
                let attr_path = if dir.is_empty() {
                    wt_root.join(".gitattributes")
                } else {
                    wt_root.join(dir).join(".gitattributes")
                };
                if attr_path.is_file() {
                    let _ = stack.add_file(Path::new(dir), &attr_path);
                }
            }
        }
        let _ = stack.add_info_attributes(repo.paths());

        if let AttributeValue::Value(driver) = stack.get(path_bytes, "diff") {
            let driver_key = driver.to_ascii_lowercase();
            if let Some(cmd) = drivers.get(&driver_key) {
                return Err(CliError::fatal(format!(
                    "unable to read files to diff: textconv '{}' failed",
                    cmd
                )));
            }
        }
    }
    Ok(())
}

/// Counts non-overlapping literal occurrences of `needle` in `haystack`, optionally case-insensitive.
fn count_literal_occurrences(haystack: &[u8], needle: &[u8], ignore_case: bool) -> usize {
    if needle.is_empty() || haystack.len() < needle.len() {
        return 0;
    }
    let mut count = 0usize;
    let mut i = 0usize;
    while i + needle.len() <= haystack.len() {
        let eq = if ignore_case {
            haystack[i..i + needle.len()]
                .iter()
                .zip(needle.iter())
                .all(|(a, b)| a.eq_ignore_ascii_case(b))
        } else {
            &haystack[i..i + needle.len()] == needle
        };
        if eq {
            count += 1;
            i += needle.len();
        } else {
            i += 1;
        }
    }
    count
}

/// Counts regex matches for `-S --pickaxe-regex` across raw bytes (including binary blobs with NUL).
fn count_regex_occurrences(
    data: &[u8],
    pattern: &str,
    ignore_case: bool,
) -> Result<usize, CliError> {
    if data.is_empty() {
        return Ok(0);
    }
    let gopt = GrepOptions {
        text: true,
        ignore_case,
        ..GrepOptions::default()
    };
    let matches = grep_bytes("", data, pattern, &gopt)?;
    Ok(matches.len())
}

/// Filters `files` according to `-S`, `-G`, `--find-object`, `--pickaxe-regex`, `--pickaxe-all`,
/// `-i`/`--regexp-ignore-case`, `-a`/`--text`, and `--[no-]textconv`.
pub(crate) fn apply_pickaxe(
    files: &mut Vec<DiffFile>,
    repo: Option<&Repo>,
    odb: Option<&Odb>,
    extra: &DiffExtra,
    cli_opts: &DiffCliOpts,
    diff_opts: &DiffOptions,
) -> Result<(), CliError> {
    validate_pickaxe_opts(cli_opts)?;
    if let Some(r) = repo {
        check_pickaxe_textconv(r, files, cli_opts)?;
    }

    let target_oid = if let Some(ref oid_str) = cli_opts.find_object {
        if let Ok(full) = ObjectId::from_hex(oid_str) {
            Some(full)
        } else if let Some(r) = repo {
            Some(crate::cli_util::resolve_rev(r, oid_str)?)
        } else if let Some(odb) = odb {
            let matches = odb.resolve_prefix(oid_str)?;
            if matches.len() == 1 {
                Some(matches[0])
            } else {
                return Err(CliError::fatal(format!("unable to resolve '{}'", oid_str)));
            }
        } else {
            return Err(CliError::fatal(format!("unable to resolve '{}'", oid_str)));
        }
    } else {
        None
    };

    let mut matched_flags = Vec::with_capacity(files.len());
    for f in files.iter() {
        let mut matched = true;

        if let Some(ref oid) = target_oid {
            matched &= f.old_id.as_ref() == Some(oid) || f.new_id.as_ref() == Some(oid);
        }

        if matched {
            if let Some(ref needle) = cli_opts.pickaxe_s {
                let old_b = extra
                    .read_payload(odb, f.old_mode, f.old_id.as_ref())
                    .unwrap_or_default();
                let new_b = extra
                    .read_payload(odb, f.new_mode, f.new_id.as_ref())
                    .unwrap_or_default();
                if cli_opts.pickaxe_regex {
                    let oc =
                        count_regex_occurrences(&old_b, needle, cli_opts.pickaxe_ignore_case)?;
                    let nc =
                        count_regex_occurrences(&new_b, needle, cli_opts.pickaxe_ignore_case)?;
                    matched &= oc != nc;
                } else {
                    let nb = needle.as_bytes();
                    let oc = count_literal_occurrences(&old_b, nb, cli_opts.pickaxe_ignore_case);
                    let nc = count_literal_occurrences(&new_b, nb, cli_opts.pickaxe_ignore_case);
                    matched &= oc != nc;
                }
            }
        }

        if matched {
            if let Some(ref pat) = cli_opts.pickaxe_g {
                if f.binary && !cli_opts.text {
                    matched = false;
                } else {
                    let gopt = GrepOptions {
                        text: true,
                        ignore_case: cli_opts.pickaxe_ignore_case,
                        ..GrepOptions::default()
                    };
                    let hunks_owned;
                    let hunks: &[Hunk] = if !f.hunks.is_empty() {
                        &f.hunks
                    } else {
                        let old_b = extra
                            .read_payload(odb, f.old_mode, f.old_id.as_ref())
                            .unwrap_or_default();
                        let new_b = extra
                            .read_payload(odb, f.new_mode, f.new_id.as_ref())
                            .unwrap_or_default();
                        hunks_owned = compute_blob_hunks(&old_b, &new_b, cli_opts, diff_opts)?;
                        &hunks_owned
                    };
                    let mut any_line = false;
                    for h in hunks {
                        for l in &h.lines {
                            if matches!(l.kind, LineKind::Added | LineKind::Removed)
                                && !grep_bytes("", &l.content, pat, &gopt)?.is_empty()
                            {
                                any_line = true;
                                break;
                            }
                        }
                        if any_line {
                            break;
                        }
                    }
                    matched &= any_line;
                }
            }
        }

        matched_flags.push(matched);
    }

    if cli_opts.pickaxe_all {
        if !matched_flags.iter().any(|&m| m) {
            files.clear();
        }
    } else {
        let mut kept = Vec::with_capacity(files.len());
        for (f, m) in files.drain(..).zip(matched_flags) {
            if m {
                kept.push(f);
            }
        }
        *files = kept;
    }
    Ok(())
}

// ===========================================================================
// 2. Line-Log Data Structures: `RangeSet`, `BlobLine`, `LineLogSpec`
// ===========================================================================

/// Sorted, disjoint, non-adjacent half-open 0-indexed line intervals `[lo, hi)` (`lo < hi`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RangeSet {
    pub(crate) ranges: Vec<(usize, usize)>,
}

impl RangeSet {
    pub(crate) fn new() -> Self {
        RangeSet { ranges: Vec::new() }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    pub(crate) fn add(&mut self, lo: usize, hi: usize) {
        if lo >= hi {
            return;
        }
        self.ranges.push((lo, hi));
        self.normalize();
    }

    pub(crate) fn union(&mut self, other: &RangeSet) {
        if other.ranges.is_empty() {
            return;
        }
        self.ranges.extend_from_slice(&other.ranges);
        self.normalize();
    }

    fn normalize(&mut self) {
        if self.ranges.len() <= 1 {
            return;
        }
        self.ranges.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(self.ranges.len());
        for (lo, hi) in self.ranges.drain(..) {
            if lo >= hi {
                continue;
            }
            if let Some(last) = merged.last_mut() {
                if lo <= last.1 {
                    if hi > last.1 {
                        last.1 = hi;
                    }
                    continue;
                }
            }
            merged.push((lo, hi));
        }
        self.ranges = merged;
    }
}

/// One line sliced from a blob, preserving whether it ended with `\n`.
#[derive(Clone, Copy, Debug)]
struct BlobLine<'a> {
    content: &'a [u8],
    has_newline: bool,
}

fn split_blob_lines(data: &[u8]) -> Vec<BlobLine<'_>> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut start = 0usize;
    while start < data.len() {
        if let Some(rel) = data[start..].iter().position(|&b| b == b'\n') {
            lines.push(BlobLine {
                content: &data[start..start + rel],
                has_newline: true,
            });
            start += rel + 1;
        } else {
            lines.push(BlobLine {
                content: &data[start..],
                has_newline: false,
            });
            break;
        }
    }
    lines
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum RangeEndpoint {
    Omitted,
    Line(usize),
    Regex(String),
    RelPlus(usize),
    RelMinus(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum LineSpecKind {
    Funcname(String),
    Range {
        start: RangeEndpoint,
        end: Option<RangeEndpoint>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ParsedLineSpec {
    reset_anchor: bool,
    kind: LineSpecKind,
    file: String,
}

fn bad_line_arg(raw: &str) -> CliError {
    CliError::fatal(format!(
        "-L argument not 'start,end:file' or ':funcname:file': {}",
        raw
    ))
}

/// Scans a `/regex/` delimiter starting at `s[0] == '/'`, returning `(pattern, rest_after_slash)`.
fn scan_slash_regex(s: &str) -> Option<(String, &str)> {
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
        // Preserve UTF-8 char
        let ch = s[i..].chars().next()?;
        pat.push(ch);
        i += ch.len_utf8();
    }
    None
}

/// Scans a `:funcname:` token starting at `s[0] == ':'`, respecting `\:` escapes and `[...]` classes.
fn scan_funcname(s: &str) -> Option<(String, &str)> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b':') {
        return None;
    }
    let mut pat = String::new();
    let mut i = 1usize;
    let mut in_bracket = false;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            if bytes[i + 1] == b':' {
                pat.push(':');
            } else {
                pat.push('\\');
                pat.push(bytes[i + 1] as char);
            }
            i += 2;
            continue;
        }
        if !in_bracket && bytes[i] == b'[' {
            in_bracket = true;
            pat.push('[');
            i += 1;
            continue;
        }
        if in_bracket && bytes[i] == b']' {
            in_bracket = false;
            pat.push(']');
            i += 1;
            continue;
        }
        if !in_bracket && bytes[i] == b':' {
            return Some((pat, &s[i + 1..]));
        }
        let ch = s[i..].chars().next()?;
        pat.push(ch);
        i += ch.len_utf8();
    }
    None
}

/// Parses a `-L` argument into its structured `ParsedLineSpec`.
fn parse_line_log_spec(raw: &str) -> Result<ParsedLineSpec, CliError> {
    let (reset_anchor, rest) = match raw.strip_prefix('^') {
        Some(r) => (true, r),
        None => (false, raw),
    };

    if rest.starts_with(':') {
        let Some((func, file)) = scan_funcname(rest) else {
            return Err(bad_line_arg(raw));
        };
        if func.is_empty() || file.is_empty() {
            return Err(bad_line_arg(raw));
        }
        return Ok(ParsedLineSpec {
            reset_anchor,
            kind: LineSpecKind::Funcname(func),
            file: file.to_string(),
        });
    }

    // Parse start endpoint: `/regex/`, digits, or empty (before `,`).
    let (start, after_start) = if rest.starts_with('/') {
        let Some((pat, rem)) = scan_slash_regex(rest) else {
            return Err(bad_line_arg(raw));
        };
        (RangeEndpoint::Regex(pat), rem)
    } else {
        let mut idx = 0usize;
        let bytes = rest.as_bytes();
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            idx += 1;
        }
        if idx == 0 {
            if rest.starts_with(',') {
                (RangeEndpoint::Omitted, rest)
            } else {
                return Err(bad_line_arg(raw));
            }
        } else {
            let n = rest[..idx]
                .parse::<usize>()
                .map_err(|_| bad_line_arg(raw))?;
            (RangeEndpoint::Line(n), &rest[idx..])
        }
    };

    // Parse optional `,end`.
    let (end, after_range) = if let Some(after_comma) = after_start.strip_prefix(',') {
        if after_comma.starts_with('/') {
            let Some((pat, rem)) = scan_slash_regex(after_comma) else {
                return Err(bad_line_arg(raw));
            };
            (Some(RangeEndpoint::Regex(pat)), rem)
        } else if let Some(after_sign) = after_comma.strip_prefix('+') {
            let mut idx = 0usize;
            while idx < after_sign.len() && after_sign.as_bytes()[idx].is_ascii_digit() {
                idx += 1;
            }
            if idx == 0 {
                return Err(bad_line_arg(raw));
            }
            let n = after_sign[..idx]
                .parse::<usize>()
                .map_err(|_| bad_line_arg(raw))?;
            (Some(RangeEndpoint::RelPlus(n)), &after_sign[idx..])
        } else if let Some(after_sign) = after_comma.strip_prefix('-') {
            let mut idx = 0usize;
            while idx < after_sign.len() && after_sign.as_bytes()[idx].is_ascii_digit() {
                idx += 1;
            }
            if idx == 0 {
                return Err(bad_line_arg(raw));
            }
            let n = after_sign[..idx]
                .parse::<usize>()
                .map_err(|_| bad_line_arg(raw))?;
            (Some(RangeEndpoint::RelMinus(n)), &after_sign[idx..])
        } else {
            let mut idx = 0usize;
            while idx < after_comma.len() && after_comma.as_bytes()[idx].is_ascii_digit() {
                idx += 1;
            }
            if idx == 0 {
                (Some(RangeEndpoint::Omitted), after_comma)
            } else {
                let n = after_comma[..idx]
                    .parse::<usize>()
                    .map_err(|_| bad_line_arg(raw))?;
                (Some(RangeEndpoint::Line(n)), &after_comma[idx..])
            }
        }
    } else {
        (None, after_start)
    };

    let Some(file) = after_range.strip_prefix(':') else {
        return Err(bad_line_arg(raw));
    };
    if file.is_empty() {
        return Err(bad_line_arg(raw));
    }

    Ok(ParsedLineSpec {
        reset_anchor,
        kind: LineSpecKind::Range { start, end },
        file: file.to_string(),
    })
}

/// Tests whether regex `pattern` matches `line` (including zero-width matches like `$`, `^`, `.*`).
fn regex_matches_line(line: &[u8], pattern: &str) -> Result<bool, CliError> {
    let gopts = GrepOptions {
        text: true,
        ..GrepOptions::default()
    };
    // Note: `grep_bytes` skips empty slices (`while start < data.len()`), so handle empty lines explicitly.
    if line.is_empty() {
        // Test against a single `\n` so `grep_bytes` runs the regex against an empty line `b""`.
        return Ok(!grep_bytes("", b"\n", pattern, &gopts)?.is_empty());
    }
    Ok(!grep_bytes("", line, pattern, &gopts)?.is_empty())
}

/// Resolves a `ParsedLineSpec` against `blob`, returning 0-indexed `[lo, hi)` and the next 1-indexed anchor.
fn resolve_line_range(
    spec: &ParsedLineSpec,
    rel_file: &str,
    blob: &[u8],
    anchor_1idx: usize,
    funcname_matcher: &FuncnameMatcher,
) -> Result<((usize, usize), usize), CliError> {
    let lines = split_blob_lines(blob);
    let nlines = lines.len();
    let search_start_1idx = if spec.reset_anchor { 1 } else { anchor_1idx.max(1) };

    match &spec.kind {
        LineSpecKind::Funcname(func_pat) => {
            if nlines == 0 || search_start_1idx > nlines {
                return Err(CliError::fatal(format!(
                    "-L parameter '{}' starting at line {}: no match",
                    func_pat, search_start_1idx
                )));
            }
            // Validate regex syntax up front (even if no funcname lines exist).
            let _ = regex_matches_line(b"", func_pat)?;

            let mut found_start: Option<usize> = None;
            for idx in (search_start_1idx - 1)..nlines {
                if funcname_matcher.is_funcname_line(lines[idx].content)
                    && regex_matches_line(lines[idx].content, func_pat)?
                {
                    found_start = Some(idx);
                    break;
                }
            }
            let Some(start_0) = found_start else {
                return Err(CliError::fatal(format!(
                    "-L parameter '{}' starting at line {}: no match",
                    func_pat, search_start_1idx
                )));
            };

            // Extend until the line right before the next funcname header, or EOF.
            let mut end_0 = nlines;
            for idx in (start_0 + 1)..nlines {
                if funcname_matcher.is_funcname_line(lines[idx].content) {
                    end_0 = idx;
                    break;
                }
            }
            Ok(((start_0, end_0), end_0 + 1))
        }

        LineSpecKind::Range { start, end } => {
            // Resolve 1-indexed start line.
            let start_1 = match start {
                RangeEndpoint::Omitted => 1usize,
                RangeEndpoint::Line(0) => {
                    return Err(CliError::fatal("-L invalid line number: 0"));
                }
                RangeEndpoint::Line(n) => {
                    if *n > nlines {
                        return Err(CliError::fatal(format!(
                            "file {} has only {} lines",
                            rel_file, nlines
                        )));
                    }
                    *n
                }
                RangeEndpoint::Regex(pat) => {
                    if nlines == 0 || search_start_1idx > nlines {
                        return Err(CliError::fatal(format!(
                            "-L parameter '{}' starting at line {}: regexec() failed to match",
                            pat, search_start_1idx
                        )));
                    }
                    let mut found = None;
                    for idx in (search_start_1idx - 1)..nlines {
                        if regex_matches_line(lines[idx].content, pat)? {
                            found = Some(idx + 1);
                            break;
                        }
                    }
                    found.ok_or_else(|| {
                        CliError::fatal(format!(
                            "-L parameter '{}' starting at line {}: regexec() failed to match",
                            pat, search_start_1idx
                        ))
                    })?
                }
                RangeEndpoint::RelPlus(_) | RangeEndpoint::RelMinus(_) => {
                    return Err(CliError::fatal("invalid -L start endpoint"));
                }
            };

            // Resolve 1-indexed inclusive range `[lo_1, hi_1]`.
            let (lo_1, hi_1) = match end {
                None | Some(RangeEndpoint::Omitted) => (start_1, nlines),
                Some(RangeEndpoint::Line(0)) => {
                    return Err(CliError::fatal("-L invalid line number: 0"));
                }
                Some(RangeEndpoint::Line(m)) => {
                    let clamped = (*m).min(nlines);
                    if clamped < start_1 {
                        (clamped, start_1)
                    } else {
                        (start_1, clamped)
                    }
                }
                Some(RangeEndpoint::RelPlus(0)) | Some(RangeEndpoint::RelMinus(0)) => {
                    return Err(CliError::fatal("-L invalid empty range"));
                }
                Some(RangeEndpoint::RelPlus(k)) => {
                    let hi = start_1.saturating_add(k - 1).min(nlines);
                    (start_1, hi)
                }
                Some(RangeEndpoint::RelMinus(k)) => {
                    let lo = start_1.saturating_sub(k - 1).max(1);
                    (lo, start_1)
                }
                Some(RangeEndpoint::Regex(pat)) => {
                    let end_search_1 = start_1 + 1;
                    let mut found = None;
                    if end_search_1 <= nlines {
                        for idx in (end_search_1 - 1)..nlines {
                            if regex_matches_line(lines[idx].content, pat)? {
                                found = Some(idx + 1);
                                break;
                            }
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
            };

            if nlines == 0 || lo_1 == 0 || hi_1 < lo_1 {
                return Err(CliError::fatal(format!(
                    "file {} has only {} lines",
                    rel_file, nlines
                )));
            }
            Ok(((lo_1 - 1, hi_1), hi_1 + 1))
        }
    }
}

// ===========================================================================
// 3. 0-Context Edit Hunk Mapping & Clipped Unified Hunk Rendering
// ===========================================================================

/// One 0-context edit block replacing `parent[p_start..p_end]` with `target[t_start..t_end]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EditHunk {
    p_start: usize,
    p_end: usize,
    t_start: usize,
    t_end: usize,
}

/// Computes minimal 0-context edit blocks between `parent_bytes` and `child_bytes`.
fn compute_edit_hunks(parent_bytes: &[u8], child_bytes: &[u8]) -> Result<Vec<EditHunk>, CliError> {
    if parent_bytes == child_bytes {
        return Ok(Vec::new());
    }
    let opts = DiffOptions {
        context: 0,
        ..DiffOptions::default()
    };
    let hunks = diff_blobs(parent_bytes, child_bytes, &opts)?;
    let mut edits = Vec::with_capacity(hunks.len());
    for h in hunks {
        // Convert Git's 1-indexed hunk coordinates with 0-count convention into 0-indexed `[lo, hi)`.
        let p_start = if h.old_count == 0 {
            h.old_start
        } else {
            h.old_start.saturating_sub(1)
        };
        let p_end = p_start + h.old_count;
        let t_start = if h.new_count == 0 {
            h.new_start
        } else {
            h.new_start.saturating_sub(1)
        };
        let t_end = t_start + h.new_count;
        edits.push(EditHunk {
            p_start,
            p_end,
            t_start,
            t_end,
        });
    }
    Ok(edits)
}

/// One target interval `[t_lo, t_hi)` that was touched by the diff, paired with its mapped parent
/// interval `[p_lo, p_hi)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TouchedRange {
    p_lo: usize,
    p_hi: usize,
    t_lo: usize,
    t_hi: usize,
}

/// Maps a target `RangeSet` backwards across `edits` (from child to parent), returning:
/// - `parent_ranges`: the mapped `RangeSet` in parent coordinates,
/// - `touched`: the subset of target intervals overlapped by at least one edit hunk.
///
/// Mirrors upstream Git's two-pointer `range_set_map_across_diff` in `line-log.c` where `e_idx`
/// advances monotonically across `edits` while iterating `target.ranges`.
fn map_ranges_across_diff(target: &RangeSet, edits: &[EditHunk]) -> (RangeSet, Vec<TouchedRange>) {
    let mut parent_ranges = RangeSet::new();
    let mut touched = Vec::new();

    let mut e_idx = 0usize;
    let mut delta: isize = 0;

    for &(t_lo, t_hi) in &target.ranges {
        // Advance past edits completely before `t_lo` (including pure deletions right at `t_lo`).
        while e_idx < edits.len() && edits[e_idx].t_end <= t_lo {
            delta = (edits[e_idx].p_end as isize) - (edits[e_idx].t_end as isize);
            e_idx += 1;
        }

        let p_lo = if e_idx < edits.len() && edits[e_idx].t_start <= t_lo {
            edits[e_idx].p_start
        } else {
            (t_lo as isize + delta).max(0) as usize
        };

        let mut is_touched = false;
        let mut p_hi_from_edit: Option<usize> = None;
        while e_idx < edits.len() && edits[e_idx].t_start < t_hi {
            is_touched = true;
            let e = edits[e_idx];
            delta = (e.p_end as isize) - (e.t_end as isize);
            if e.t_end >= t_hi {
                p_hi_from_edit = Some(e.p_end);
            } else {
                p_hi_from_edit = None;
            }
            e_idx += 1;
        }
        let p_hi = p_hi_from_edit.unwrap_or_else(|| (t_hi as isize + delta).max(0) as usize);

        if p_lo < p_hi {
            parent_ranges.add(p_lo, p_hi);
        }
        if is_touched {
            touched.push(TouchedRange {
                p_lo,
                p_hi,
                t_lo,
                t_hi,
            });
        }
    }

    (parent_ranges, touched)
}

fn emit_diff_line(prefix: u8, line: BlobLine<'_>, out: &mut Vec<u8>) {
    out.push(prefix);
    out.extend_from_slice(line.content);
    out.push(b'\n');
    if !line.has_newline {
        out.extend_from_slice(b"\\ No newline at end of file\n");
    }
}

/// Renders Git's `line-log` diff output for one file across all `touched` target ranges.
fn render_line_log_file_diff(
    old_path: Option<&str>,
    new_path: &str,
    parent_lines: &[BlobLine<'_>],
    child_lines: &[BlobLine<'_>],
    edits: &[EditHunk],
    touched: &[TouchedRange],
    out: &mut Vec<u8>,
) {
    if touched.is_empty() {
        return;
    }
    let header_old = old_path.unwrap_or(new_path);
    out.extend_from_slice(format!("diff --git a/{} b/{}\n", header_old, new_path).as_bytes());
    match old_path {
        Some(op) => out.extend_from_slice(format!("--- a/{}\n", op).as_bytes()),
        None => out.extend_from_slice(b"--- /dev/null\n"),
    }
    out.extend_from_slice(format!("+++ b/{}\n", new_path).as_bytes());

    for tr in touched {
        let old_count = tr.p_hi.saturating_sub(tr.p_lo);
        let new_count = tr.t_hi.saturating_sub(tr.t_lo);
        let old_start = if old_count == 0 {
            if old_path.is_none() {
                0
            } else {
                tr.p_lo
            }
        } else {
            tr.p_lo + 1
        };
        let new_start = if new_count == 0 { tr.t_lo } else { tr.t_lo + 1 };

        out.extend_from_slice(
            format!(
                "@@ -{},{} +{},{} @@\n",
                old_start, old_count, new_start, new_count
            )
            .as_bytes(),
        );

        let mut cur_t = tr.t_lo;
        for e in edits {
            // Check whether this edit overlaps `[tr.t_lo, tr.t_hi)` (same predicate as above).
            let overlaps = if e.t_start < e.t_end {
                e.t_start < tr.t_hi && e.t_end > tr.t_lo
            } else {
                tr.t_lo < e.t_start && e.t_start < tr.t_hi
            };
            if !overlaps {
                continue;
            }

            // 1. Emit leading context lines before `e.t_start`
            let ctx_end = e.t_start.min(tr.t_hi);
            while cur_t < ctx_end {
                emit_diff_line(b' ', child_lines[cur_t], out);
                cur_t += 1;
            }

            // 2. Emit removed parent lines clipped to `[tr.p_lo, tr.p_hi)`
            let p_lo = e.p_start.max(tr.p_lo);
            let p_hi = e.p_end.min(tr.p_hi);
            for p_idx in p_lo..p_hi {
                if p_idx < parent_lines.len() {
                    emit_diff_line(b'-', parent_lines[p_idx], out);
                }
            }

            // 3. Emit added child lines clipped to `[tr.t_lo, tr.t_hi)`
            let t_lo = e.t_start.max(tr.t_lo);
            let t_hi = e.t_end.min(tr.t_hi);
            for t_idx in t_lo..t_hi {
                if t_idx < child_lines.len() {
                    emit_diff_line(b'+', child_lines[t_idx], out);
                }
            }
            if t_hi > cur_t {
                cur_t = t_hi;
            }
        }

        // 4. Emit trailing context lines up to `tr.t_hi`
        while cur_t < tr.t_hi {
            if cur_t < child_lines.len() {
                emit_diff_line(b' ', child_lines[cur_t], out);
            }
            cur_t += 1;
        }
    }
}

// ===========================================================================
// 4. Tree Flattening & Rename Detection Helpers for `line-log`
// ===========================================================================

fn flatten_tree_blobs(
    odb: &Odb,
    tree_id: &ObjectId,
    prefix: &str,
    out: &mut HashMap<String, ObjectId>,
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
        let full = if prefix.is_empty() {
            name.into_owned()
        } else {
            format!("{}/{}", prefix, name)
        };
        if entry.mode() == FileMode::Tree {
            flatten_tree_blobs(odb, entry.id(), &full, out)?;
        } else if entry.mode() != FileMode::Gitlink {
            out.insert(full, *entry.id());
        }
    }
    Ok(())
}

/// Finds the predecessor path in `parent_tree` for `cur_path` (present in `child_tree` with
/// `cur_blob_id`/`cur_bytes`) when `cur_path` does not exist in `parent_tree`.
fn find_renamed_parent_path(
    odb: &Odb,
    parent_tree: &ObjectId,
    child_tree: &ObjectId,
    cur_blob_id: &ObjectId,
    cur_bytes: &[u8],
    threshold: u8,
) -> Result<Option<(String, ObjectId, Vec<u8>)>, CliError> {
    let mut parent_files = HashMap::new();
    let mut child_files = HashMap::new();
    flatten_tree_blobs(odb, parent_tree, "", &mut parent_files)?;
    flatten_tree_blobs(odb, child_tree, "", &mut child_files)?;

    // Collect paths that disappeared between `parent_tree` and `child_tree`.
    let mut deleted: Vec<(String, ObjectId)> = parent_files
        .into_iter()
        .filter(|(p, _)| !child_files.contains_key(p))
        .collect();
    deleted.sort_by(|a, b| a.0.cmp(&b.0));

    // Fast path: exact OID match (100% pure rename, zero extra blob reads).
    for (p, oid) in &deleted {
        if oid == cur_blob_id {
            return Ok(Some((p.clone(), *oid, cur_bytes.to_vec())));
        }
    }

    // Similarity scan across deleted blobs.
    let mut best: Option<(u8, String, ObjectId, Vec<u8>)> = None;
    for (p, oid) in deleted {
        let Some(obj) = odb.read(&oid)? else {
            continue;
        };
        if obj.kind() != ObjectKind::Blob {
            continue;
        }
        let score = similarity_score(obj.data(), cur_bytes);
        if score >= threshold {
            let take = match &best {
                None => true,
                Some((best_score, _, _, _)) => score > *best_score,
            };
            if take {
                best = Some((score, p, oid, obj.data().to_vec()));
            }
        }
    }
    Ok(best.map(|(_, p, oid, bytes)| (p, oid, bytes)))
}

// ===========================================================================
// 5. Commit Graph Walk, Merge Handling, Parent Rewriting & Output (`run_line_log`)
// ===========================================================================

/// Per-commit map of tracked file paths -> 0-indexed `RangeSet`.
type LineRangeMap = BTreeMap<String, RangeSet>;

fn merge_range_maps(dst: &mut LineRangeMap, src: &LineRangeMap) -> bool {
    let mut changed = false;
    for (path, rs) in src {
        if rs.is_empty() {
            continue;
        }
        let entry = dst.entry(path.clone()).or_default();
        let before = entry.clone();
        entry.union(rs);
        if *entry != before {
            changed = true;
        }
    }
    changed
}

fn range_map_is_empty(m: &LineRangeMap) -> bool {
    m.values().all(|rs| rs.is_empty())
}

/// Result of comparing a commit's tracked `LineRangeMap` against one parent (or root).
struct ParentComparison {
    /// Mapped ranges in the parent commit.
    parent_ranges: LineRangeMap,
    /// True if at least one tracked range was touched (modified/added/deleted) by this commit.
    touched_any: bool,
    /// Rendered unified line-log diff bytes (for single-parent / root commits).
    diff_bytes: Vec<u8>,
}

fn compare_commit_with_parent(
    odb: &Odb,
    commit_tree: &ObjectId,
    parent_tree: Option<&ObjectId>,
    tracked: &LineRangeMap,
    allow_renames: bool,
    rename_threshold: u8,
    render_diff: bool,
) -> Result<ParentComparison, CliError> {
    let mut parent_ranges = LineRangeMap::new();
    let mut touched_any = false;
    let mut diff_bytes = Vec::new();

    for (cur_path, rs) in tracked {
        if rs.is_empty() {
            continue;
        }
        let cur_blob_opt = lookup_tree_path_oid(odb, commit_tree, cur_path)?;
        let Some(cur_blob_id) = cur_blob_opt else {
            continue;
        };

        // Check parent tree for `cur_path` (or rename source).
        let (old_path_opt, par_blob_id_opt, par_bytes_preloaded) = match parent_tree {
            None => (None, None, None),
            Some(ptree) => {
                if let Some(p_bid) = lookup_tree_path_oid(odb, ptree, cur_path)? {
                    (Some(cur_path.clone()), Some(p_bid), None)
                } else if allow_renames {
                    let cur_bytes = odb
                        .read(&cur_blob_id)?
                        .map(|o| o.data().to_vec())
                        .unwrap_or_default();
                    if let Some((old_p, old_bid, old_bytes)) = find_renamed_parent_path(
                        odb,
                        ptree,
                        commit_tree,
                        &cur_blob_id,
                        &cur_bytes,
                        rename_threshold,
                    )? {
                        (Some(old_p), Some(old_bid), Some(old_bytes))
                    } else {
                        (None, None, None)
                    }
                } else {
                    (None, None, None)
                }
            }
        };

        // Fast path: identical blob OID -> untouched, propagate ranges unchanged (0 blob reads!).
        if par_blob_id_opt == Some(cur_blob_id) {
            if let Some(op) = old_path_opt {
                parent_ranges.entry(op).or_default().union(rs);
            }
            continue;
        }

        let cur_bytes = odb
            .read(&cur_blob_id)?
            .map(|o| o.data().to_vec())
            .unwrap_or_default();
        let par_bytes = match par_bytes_preloaded {
            Some(b) => b,
            None => match par_blob_id_opt {
                Some(p_bid) => odb
                    .read(&p_bid)?
                    .map(|o| o.data().to_vec())
                    .unwrap_or_default(),
                None => Vec::new(),
            },
        };

        let edits = compute_edit_hunks(&par_bytes, &cur_bytes)?;
        let (mapped_parent_rs, touched) = map_ranges_across_diff(rs, &edits);

        if let Some(ref op) = old_path_opt {
            if !mapped_parent_rs.is_empty() {
                parent_ranges.entry(op.clone()).or_default().union(&mapped_parent_rs);
            }
        }

        if !touched.is_empty() {
            touched_any = true;
            if render_diff {
                let parent_lines = split_blob_lines(&par_bytes);
                let child_lines = split_blob_lines(&cur_bytes);
                render_line_log_file_diff(
                    old_path_opt.as_deref(),
                    cur_path,
                    &parent_lines,
                    &child_lines,
                    &edits,
                    &touched,
                    &mut diff_bytes,
                );
            }
        }
    }

    Ok(ParentComparison {
        parent_ranges,
        touched_any,
        diff_bytes,
    })
}

/// Priority-queue item ordered by commit timestamp descending, with deterministic tie-breaking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LineWalkEntry {
    commit_time: i64,
    seq: u64,
    id: ObjectId,
}

impl Ord for LineWalkEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.commit_time
            .cmp(&other.commit_time)
            .then_with(|| other.seq.cmp(&self.seq))
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for LineWalkEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Node metadata cached during line-log graph traversal.
struct LineCommitInfo {
    orig_parents: Vec<ObjectId>,
    /// Effective parents kept after TREESAME merge simplification.
    walk_parents: Vec<ObjectId>,
    kept: bool,
    diff_bytes: Vec<u8>,
}

/// Resolves the ancestor kept commit(s) for `--parents` rewriting (collapsing skipped commits).
fn resolve_rewritten_parents(
    cid: &ObjectId,
    nodes: &HashMap<ObjectId, LineCommitInfo>,
) -> Vec<ObjectId> {
    let Some(info) = nodes.get(cid) else {
        return Vec::new();
    };
    let mut result = Vec::new();
    let mut seen_res = HashSet::new();

    for &p in &info.walk_parents {
        let mut stack = vec![p];
        let mut visited = HashSet::new();
        while let Some(cur) = stack.pop() {
            if !visited.insert(cur) {
                continue;
            }
            if let Some(pinfo) = nodes.get(&cur) {
                if pinfo.kept {
                    if seen_res.insert(cur) {
                        result.push(cur);
                    }
                } else {
                    for &gp in pinfo.walk_parents.iter().rev() {
                        stack.push(gp);
                    }
                }
            }
        }
    }
    result
}

/// Orders `kept` commits topologically using Kahn's algorithm with LIFO tie-breaking
/// (matching upstream Git's `line-log.c` / `revision.c` commit ordering for merge branches).
fn topo_sort_kept_commits(
    tips: &[ObjectId],
    nodes: &HashMap<ObjectId, LineCommitInfo>,
) -> Vec<ObjectId> {
    // Collect reachable kept subgraph using rewritten parent edges.
    let mut adj: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();
    let mut indeg: HashMap<ObjectId, usize> = HashMap::new();
    let mut reachable: HashSet<ObjectId> = HashSet::new();

    // Find all kept commits reachable from `tips`.
    let mut bfs: VecDeque<ObjectId> = VecDeque::new();
    for &t in tips {
        if let Some(info) = nodes.get(&t) {
            if info.kept {
                if reachable.insert(t) {
                    bfs.push_back(t);
                }
            } else {
                for rp in resolve_rewritten_parents(&t, nodes) {
                    if reachable.insert(rp) {
                        bfs.push_back(rp);
                    }
                }
            }
        }
    }

    while let Some(cid) = bfs.pop_front() {
        indeg.entry(cid).or_insert(0);
        let rps = resolve_rewritten_parents(&cid, nodes);
        for &p in &rps {
            if reachable.insert(p) {
                bfs.push_back(p);
            }
            *indeg.entry(p).or_insert(0) += 1;
        }
        adj.insert(cid, rps);
    }

    // Kahn's algorithm with pure LIFO stack ordering (matching upstream Git's `line-log.c`,
    // which sets `revs->topo_order = 1` with `REV_SORT_IN_GRAPH_ORDER`: parents are pushed
    // in parent order so second-parent side branches pop before first-parent ancestry).
    let mut ready: Vec<ObjectId> = Vec::new();
    // Seed with zero-indegree nodes in reverse tip order so first tip is popped first.
    let mut seeded = HashSet::new();
    for &t in tips.iter().rev() {
        if reachable.contains(&t) && indeg.get(&t).copied().unwrap_or(0) == 0 && seeded.insert(t) {
            ready.push(t);
        }
    }
    for (&cid, &deg) in &indeg {
        if deg == 0 && seeded.insert(cid) {
            ready.push(cid);
        }
    }

    let mut ordered = Vec::with_capacity(reachable.len());
    while let Some(cid) = ready.pop() {
        ordered.push(cid);

        if let Some(parents) = adj.get(&cid) {
            // Push parents in parent order (p0, then p1) so LIFO pops p1 before p0.
            for &p in parents {
                if let Some(d) = indeg.get_mut(&p) {
                    *d = d.saturating_sub(1);
                    if *d == 0 {
                        ready.push(p);
                    }
                }
            }
        }
    }

    ordered
}

/// Implements `git log -L <start>,<end>:<file>` and `-L :<funcname>:<file>`.
pub(crate) fn run_line_log(
    repo: &Repo,
    _opts: &GlobalOpts,
    w: &WalkOpts,
) -> Result<i32, CliError> {
    // 1. Validate incompatible flags (`t4211.2`, `t4211.40`).
    if w.follow && w.pathspec_args.is_empty() {
        return Err(CliError::fatal("--follow requires exactly one pathspec"));
    }
    if !w.pathspec_args.is_empty() {
        return Err(CliError::fatal(
            "-L<range>:<file> cannot be used with pathspec",
        ));
    }
    if w.diff_opts.raw
        || w.diff_opts.stat
        || w.diff_opts.numstat
        || w.diff_opts.shortstat
        || w.diff_opts.name_only
        || w.diff_opts.name_status
        || w.diff_opts.summary
        || w.diff_opts.dirstat.is_some()
        || w.diff_opts.check
    {
        return Err(CliError::fatal(
            "-L does not yet support diff formats besides -p and -s",
        ));
    }

    // 2. Parse all `-L` specifications up front so syntax errors fail immediately.
    let mut parsed_specs = Vec::with_capacity(w.line_logs.len());
    for raw in &w.line_logs {
        parsed_specs.push(parse_line_log_spec(raw)?);
    }

    let odb = repo.odb();

    // Resolve positive tips and hidden commits.
    let mut start_tips = Vec::new();
    for &id in &w.include {
        let cid = peel_to_commit(odb, &id)?;
        if !start_tips.contains(&cid) {
            start_tips.push(cid);
        }
    }
    if start_tips.is_empty() {
        return Ok(0);
    }

    let mut hidden: HashSet<ObjectId> = HashSet::new();
    let mut hide_stack: Vec<ObjectId> = Vec::new();
    for &id in &w.exclude {
        if let Ok(cid) = peel_to_commit(odb, &id) {
            if hidden.insert(cid) {
                hide_stack.push(cid);
            }
        }
    }
    while let Some(cid) = hide_stack.pop() {
        if let Ok(Some(obj)) = odb.read(&cid) {
            if obj.kind() == ObjectKind::Commit {
                let parents: Vec<ObjectId> = match Commit::parse(obj.data()) {
                    Ok(c) => c.parents().to_vec(),
                    Err(_) => LenientCommit::parse(obj.data()).parents,
                };
                for p in parents {
                    if hidden.insert(p) {
                        hide_stack.push(p);
                    }
                }
            }
        }
    }

    // 3. Resolve each `-L` range against the starting commit(s), preserving per-file anchors.
    let worktree_attrs = load_worktree_attrs(repo);
    let mut commit_ranges: HashMap<ObjectId, LineRangeMap> = HashMap::new();
    for &tip in &start_tips {
        let tip_tree = peel_to_tree(odb, &tip)?;
        let mut tip_map = LineRangeMap::new();
        let mut anchors: HashMap<String, usize> = HashMap::new();

        for spec in &parsed_specs {
            let rel_file = repo.rel_path(&spec.file)?;
            let Some(blob_id) = lookup_tree_path_oid(odb, &tip_tree, &rel_file)? else {
                return Err(CliError::fatal(format!(
                    "There is no path {} in the commit",
                    spec.file
                )));
            };
            let blob = odb
                .read(&blob_id)?
                .ok_or_else(|| CliError::fatal(format!("missing blob {}", blob_id)))?;
            let cur_anchor = anchors.get(&rel_file).copied().unwrap_or(1);
            let funcname_matcher = match &spec.kind {
                LineSpecKind::Funcname(_) => resolve_funcname_matcher(
                    Some(repo.config()),
                    worktree_attrs.as_ref(),
                    rel_file.as_bytes(),
                )?,
                LineSpecKind::Range { .. } => FuncnameMatcher::Default,
            };
            let ((lo, hi), next_anchor) = resolve_line_range(
                spec,
                &spec.file,
                blob.data(),
                cur_anchor,
                &funcname_matcher,
            )?;
            anchors.insert(rel_file.clone(), next_anchor);
            tip_map.entry(rel_file).or_default().add(lo, hi);
        }
        commit_ranges.insert(tip, tip_map);
    }

    // 4. Walk commit graph from `start_tips` backwards using a commit-date priority queue.
    let allow_renames = !w.diff_opts.no_renames;
    let rename_threshold = w.diff_opts.detect_renames.unwrap_or(50);
    let show_patch = !w.diff_opts.no_patch;

    let mut nodes: HashMap<ObjectId, LineCommitInfo> = HashMap::new();
    let mut heap: BinaryHeap<LineWalkEntry> = BinaryHeap::new();
    let mut in_queue: HashSet<ObjectId> = HashSet::new();
    let mut seq = 0u64;

    let read_commit_meta = |cid: &ObjectId| -> Result<(ObjectId, Vec<ObjectId>, i64), CliError> {
        let obj = odb
            .read(cid)?
            .ok_or_else(|| CliError::fatal(format!("missing commit {}", cid)))?;
        match Commit::parse(obj.data()) {
            Ok(c) => Ok((
                *c.tree(),
                c.parents().to_vec(),
                c.committer().when().seconds(),
            )),
            Err(_) => {
                let lc = LenientCommit::parse(obj.data());
                let tree = lc
                    .tree
                    .ok_or_else(|| CliError::fatal(format!("corrupt commit {}", cid)))?;
                Ok((tree, lc.parents, lc.committer.timestamp.unwrap_or(0)))
            }
        }
    };

    for &tip in &start_tips {
        if hidden.contains(&tip) {
            continue;
        }
        let (_, _, ts) = read_commit_meta(&tip)?;
        if in_queue.insert(tip) {
            seq += 1;
            heap.push(LineWalkEntry {
                commit_time: ts,
                seq,
                id: tip,
            });
        }
    }

    while let Some(entry) = heap.pop() {
        let cid = entry.id;
        in_queue.remove(&cid);

        if hidden.contains(&cid) {
            continue;
        }
        let Some(tracked) = commit_ranges.get(&cid).cloned() else {
            continue;
        };
        if range_map_is_empty(&tracked) {
            continue;
        }

        let (commit_tree, orig_parents, _commit_time) = read_commit_meta(&cid)?;
        let effective_parents: Vec<ObjectId> = if w.first_parent && orig_parents.len() > 1 {
            vec![orig_parents[0]]
        } else {
            orig_parents.clone()
        };

        if effective_parents.is_empty() {
            // Root commit
            let cmp = compare_commit_with_parent(
                odb,
                &commit_tree,
                None,
                &tracked,
                allow_renames,
                rename_threshold,
                show_patch,
            )?;
            nodes.insert(
                cid,
                LineCommitInfo {
                    orig_parents,
                    walk_parents: Vec::new(),
                    kept: cmp.touched_any,
                    diff_bytes: cmp.diff_bytes,
                },
            );
        } else if effective_parents.len() == 1 {
            // Single-parent commit (or `--first-parent` merge)
            let pid = effective_parents[0];
            let ptree = peel_to_tree(odb, &pid)?;
            let cmp = compare_commit_with_parent(
                odb,
                &commit_tree,
                Some(&ptree),
                &tracked,
                allow_renames,
                rename_threshold,
                show_patch,
            )?;
            nodes.insert(
                cid,
                LineCommitInfo {
                    orig_parents,
                    walk_parents: vec![pid],
                    kept: cmp.touched_any,
                    diff_bytes: cmp.diff_bytes,
                },
            );
            if !range_map_is_empty(&cmp.parent_ranges) && !hidden.contains(&pid) {
                let p_entry = commit_ranges.entry(pid).or_default();
                let changed = merge_range_maps(p_entry, &cmp.parent_ranges);
                if (changed || !nodes.contains_key(&pid)) && in_queue.insert(pid) {
                    let (_, _, pts) = read_commit_meta(&pid)?;
                    seq += 1;
                    heap.push(LineWalkEntry {
                        commit_time: pts,
                        seq,
                        id: pid,
                    });
                }
            }
        } else {
            // Merge commit (2+ parents): compare against each parent.
            // If ANY parent is TREESAME (did not touch any tracked range), simplify to that
            // parent only and skip the merge commit. Otherwise keep the merge commit and follow
            // all parents with their respective mapped ranges.
            let mut treesame_parent: Option<(ObjectId, LineRangeMap)> = None;
            let mut all_parent_maps: Vec<(ObjectId, LineRangeMap)> =
                Vec::with_capacity(effective_parents.len());

            for &pid in &effective_parents {
                let ptree = peel_to_tree(odb, &pid)?;
                let cmp = compare_commit_with_parent(
                    odb,
                    &commit_tree,
                    Some(&ptree),
                    &tracked,
                    allow_renames,
                    rename_threshold,
                    false,
                )?;
                if !cmp.touched_any {
                    treesame_parent = Some((pid, cmp.parent_ranges));
                    break;
                }
                all_parent_maps.push((pid, cmp.parent_ranges));
            }

            if let Some((ts_pid, ts_ranges)) = treesame_parent {
                nodes.insert(
                    cid,
                    LineCommitInfo {
                        orig_parents,
                        walk_parents: vec![ts_pid],
                        kept: false,
                        diff_bytes: Vec::new(),
                    },
                );
                if !range_map_is_empty(&ts_ranges) && !hidden.contains(&ts_pid) {
                    let p_entry = commit_ranges.entry(ts_pid).or_default();
                    let changed = merge_range_maps(p_entry, &ts_ranges);
                    if (changed || !nodes.contains_key(&ts_pid)) && in_queue.insert(ts_pid) {
                        let (_, _, pts) = read_commit_meta(&ts_pid)?;
                        seq += 1;
                        heap.push(LineWalkEntry {
                            commit_time: pts,
                            seq,
                            id: ts_pid,
                        });
                    }
                }
            } else {
                nodes.insert(
                    cid,
                    LineCommitInfo {
                        orig_parents,
                        walk_parents: effective_parents.clone(),
                        kept: true,
                        diff_bytes: Vec::new(),
                    },
                );
                for (pid, p_ranges) in all_parent_maps {
                    if !range_map_is_empty(&p_ranges) && !hidden.contains(&pid) {
                        let p_entry = commit_ranges.entry(pid).or_default();
                        let changed = merge_range_maps(p_entry, &p_ranges);
                        if (changed || !nodes.contains_key(&pid)) && in_queue.insert(pid) {
                            let (_, _, pts) = read_commit_meta(&pid)?;
                            seq += 1;
                            heap.push(LineWalkEntry {
                                commit_time: pts,
                                seq,
                                id: pid,
                            });
                        }
                    }
                }
            }
        }
    }

    // 5. Order kept commits topologically (with reverse if requested).
    let mut ordered = topo_sort_kept_commits(&start_tips, &nodes);
    if w.reverse {
        ordered.reverse();
    }

    // 6. Format & emit kept commits (supporting `--output=<file>`, `--format`, `--oneline`,
    //    `--parents`, `--before`/`--after`, `-s`/`-p`, `-n`, `--skip`).
    let fmt_spec = w
        .pretty
        .clone()
        .or_else(|| repo.config().get("format.pretty"))
        .unwrap_or_else(|| "medium".to_string());
    let resolved_fmt = resolve_pretty_alias_checked(repo.config(), &fmt_spec)?;

    let abbrev_commit = match w.abbrev_commit {
        Some(v) => v,
        None => repo
            .config()
            .get_bool("log.abbrevcommit")
            .and_then(|r| r.ok())
            .unwrap_or(false),
    };

    let decorate_mode = match w.decorate {
        Some(m) => m,
        None => match repo
            .config()
            .get("log.decorate")
            .map(|s| s.to_ascii_lowercase())
        {
            Some(ref s) if s == "full" => DecorateMode::Full,
            Some(ref s) if s == "short" || s == "true" || s == "yes" || s == "1" => {
                DecorateMode::Short
            }
            _ => DecorateMode::No,
        },
    };
    let need_decorations =
        decorate_mode != DecorateMode::No || contains_decoration_placeholder(&resolved_fmt);
    let dec_map = if need_decorations {
        Some(DecorationMap::build_with_options(
            repo,
            &w.decorate_refs,
            &w.decorate_refs_exclude,
            w.clear_decorations,
        )?)
    } else {
        None
    };

    let date_format = w
        .date_format
        .clone()
        .or_else(|| repo.config().get("log.date"))
        .unwrap_or_else(|| "default".to_string());
    let popts = PrettyOptions {
        abbrev: w.abbrev.unwrap_or(7),
        date_format,
        use_commit_tz: false,
        mailmap: false,
    };

    let mut file_sink: Option<BufWriter<fs::File>> = if let Some(ref out_path) = w.diff_opts.output_file {
        let f = fs::File::create(out_path).map_err(|e| {
            CliError::fatal(format!("could not open '{}' for writing: {}", out_path, e))
        })?;
        Some(BufWriter::new(f))
    } else {
        None
    };
    let stdout = io::stdout();
    let mut stdout_sink = BufWriter::new(stdout.lock());
    let out: &mut dyn Write = match file_sink.as_mut() {
        Some(f) => f,
        None => &mut stdout_sink,
    };

    let mut skipped = 0usize;
    let mut emitted = 0usize;
    let mut first = true;
    let is_oneline = resolved_fmt == "oneline";
    let is_reference = resolved_fmt == "reference";

    for cid in &ordered {
        if let Some(max) = w.max_count {
            if emitted >= max {
                break;
            }
        }
        let Some(obj) = odb.read(cid)? else {
            continue;
        };
        let commit = match Commit::parse(obj.data()) {
            Ok(c) => c,
            Err(_) => LenientCommit::parse(obj.data()).to_compat_commit(),
        };
        if !commit_passes_filters(&commit, w)? {
            continue;
        }
        if skipped < w.skip {
            skipped += 1;
            continue;
        }

        let rparents_owned = if w.parents {
            Some(resolve_rewritten_parents(cid, &nodes))
        } else {
            None
        };
        let rparents = rparents_owned.as_deref();
        let notes_ref = w.notes.as_ref().map(|o| o.as_deref());
        let fctx = CliFormatContext {
            pretty_opts: &popts,
            abbrev_commit,
            abbrev_req: w.abbrev,
            decorations: dec_map.as_ref(),
            decorate_mode,
            source_name: None,
            show_source_in_header: w.source,
            mark: None,
            expand_tabs: w.expand_tabs,
            show_parents: w.parents,
            rewritten_parents: rparents,
            children_map: None,
            notes_opt: notes_ref,
            color_enabled: w.diff_opts.color,
            explicit_cli_date: w.date_format.is_some(),
            graph_prefix_width: 0,
        };
        let (formatted_bytes, is_tformat) =
            format_raw_commit_cli_bytes(repo, obj.data(), cid, &fmt_spec, &fctx)?;

        let diff_buf: &[u8] = if show_patch {
            nodes
                .get(cid)
                .map(|n| n.diff_bytes.as_slice())
                .unwrap_or(&[])
        } else {
            &[]
        };

        write_pretty_commit_record(
            out,
            &formatted_bytes,
            &resolved_fmt,
            is_tformat,
            w.nul_sep,
            diff_buf,
            &mut first,
        )?;

        // For merge commits in line-log when patch output is enabled (not `-s`) and no diff
        // was emitted, Git still prints the blank diff-separator newline after the commit body.
        if show_patch && diff_buf.is_empty() && !is_oneline && !is_reference {
            let is_merge = nodes
                .get(cid)
                .map(|n| n.orig_parents.len() > 1)
                .unwrap_or(false);
            if is_merge {
                out.write_all(b"\n")?;
            }
        }

        emitted += 1;
    }

    out.flush()?;
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_set_merges_overlapping_and_adjacent() {
        let mut rs = RangeSet::new();
        rs.add(10, 15);
        rs.add(3, 8);
        rs.add(8, 12);
        assert_eq!(rs.ranges, vec![(3, 15)]);

        let mut rs2 = RangeSet::new();
        rs2.add(20, 25);
        rs2.add(1, 3);
        rs.union(&rs2);
        assert_eq!(rs.ranges, vec![(1, 15), (20, 25)]);
    }

    #[test]
    fn parse_line_log_spec_forms_and_errors() {
        assert_eq!(
            parse_line_log_spec("4,12:a.c").unwrap(),
            ParsedLineSpec {
                reset_anchor: false,
                kind: LineSpecKind::Range {
                    start: RangeEndpoint::Line(4),
                    end: Some(RangeEndpoint::Line(12)),
                },
                file: "a.c".into(),
            }
        );
        assert_eq!(
            parse_line_log_spec("4,+9:a.c").unwrap(),
            ParsedLineSpec {
                reset_anchor: false,
                kind: LineSpecKind::Range {
                    start: RangeEndpoint::Line(4),
                    end: Some(RangeEndpoint::RelPlus(9)),
                },
                file: "a.c".into(),
            }
        );
        assert_eq!(
            parse_line_log_spec(",24:b.c").unwrap(),
            ParsedLineSpec {
                reset_anchor: false,
                kind: LineSpecKind::Range {
                    start: RangeEndpoint::Omitted,
                    end: Some(RangeEndpoint::Line(24)),
                },
                file: "b.c".into(),
            }
        );
        assert_eq!(
            parse_line_log_spec("^:main:a.c").unwrap(),
            ParsedLineSpec {
                reset_anchor: true,
                kind: LineSpecKind::Funcname("main".into()),
                file: "a.c".into(),
            }
        );
        assert_eq!(
            parse_line_log_spec("/long f/,/^}/:a.c").unwrap(),
            ParsedLineSpec {
                reset_anchor: false,
                kind: LineSpecKind::Range {
                    start: RangeEndpoint::Regex("long f".into()),
                    end: Some(RangeEndpoint::Regex("^}".into())),
                },
                file: "a.c".into(),
            }
        );
        assert!(parse_line_log_spec("b.c").is_err());
        assert!(parse_line_log_spec("1:").is_err());
        assert!(parse_line_log_spec("/foo:b.c").is_err());
        assert!(parse_line_log_spec(":b.c").is_err());
    }

    #[test]
    fn resolve_zero_width_funcname_regexes() {
        let blob = b"int func1()\n{\n    return F1;\n}\n\nint func2()\n{\n    return F2;\n}\n";
        for pat in ["$", "^", ".*"] {
            let spec = parse_line_log_spec(&format!(":{}:file.c", pat)).unwrap();
            let ((lo, hi), next_anchor) =
                resolve_line_range(&spec, "file.c", blob, 1, &FuncnameMatcher::Default).unwrap();
            assert_eq!((lo, hi), (0, 5), "pattern {}", pat);
            assert_eq!(next_anchor, 6);
        }
    }

    #[test]
    fn resolve_funcname_with_userdiff_driver() {
        let py = crate::cmd::diff_userdiff::find_builtin_driver("python").unwrap();
        let matcher =
            FuncnameMatcher::compile(py.funcname_pattern, true, py.funcname_icase).unwrap();
        let blob = b"class A:\n    def first(self):\n        return 1\n\n    def second(self):\n        return 2\n";
        let spec = parse_line_log_spec(":first:mod.py").unwrap();
        let ((lo, hi), next_anchor) =
            resolve_line_range(&spec, "mod.py", blob, 1, &matcher).unwrap();
        assert_eq!((lo, hi), (1, 4));
        assert_eq!(next_anchor, 5);
    }

    #[test]
    fn pickaxe_validation_rejects_incompatible_combos() {
        let mut o = DiffCliOpts::default();
        o.pickaxe_g = Some("re".into());
        o.pickaxe_s = Some("str".into());
        assert!(validate_pickaxe_opts(&o).is_err());

        let mut o2 = DiffCliOpts::default();
        o2.pickaxe_g = Some("re".into());
        o2.pickaxe_regex = true;
        assert!(validate_pickaxe_opts(&o2).is_err());

        let mut o3 = DiffCliOpts::default();
        o3.pickaxe_all = true;
        o3.find_object = Some("HEAD".into());
        assert!(validate_pickaxe_opts(&o3).is_err());

        let mut o4 = DiffCliOpts::default();
        o4.pickaxe_s = Some("str".into());
        o4.pickaxe_regex = true;
        o4.pickaxe_all = true;
        assert!(validate_pickaxe_opts(&o4).is_ok());
    }

    #[test]
    fn map_ranges_across_diff_clips_replacement_and_deletion() {
        // Simulates commit 46595388 in t4211 (parent[21..22] -> child[21..24])
        let edits = vec![EditHunk {
            p_start: 21,
            p_end: 22,
            t_start: 21,
            t_end: 24,
        }];
        let mut target = RangeSet::new();
        target.add(23, 24);
        let (parent_rs, touched) = map_ranges_across_diff(&target, &edits);
        assert_eq!(parent_rs.ranges, vec![(21, 22)]);
        assert_eq!(
            touched,
            vec![TouchedRange {
                p_lo: 21,
                p_hi: 22,
                t_lo: 23,
                t_hi: 24,
            }]
        );
    }

    #[test]
    fn map_ranges_across_diff_two_pointer_matches_git_root_commit() {
        // Two disjoint target ranges inside a single full-file root insertion edit:
        // upstream Git's two-pointer `range_set_map_across_diff` consumes the edit on the
        // first range and leaves the second range untouched.
        let edits = vec![EditHunk {
            p_start: 0,
            p_end: 0,
            t_start: 0,
            t_end: 20,
        }];
        let mut target = RangeSet::new();
        target.add(2, 10);
        target.add(15, 20);
        let (parent_rs, touched) = map_ranges_across_diff(&target, &edits);
        assert!(parent_rs.is_empty());
        assert_eq!(
            touched,
            vec![TouchedRange {
                p_lo: 0,
                p_hi: 0,
                t_lo: 2,
                t_hi: 10,
            }]
        );
    }
}
