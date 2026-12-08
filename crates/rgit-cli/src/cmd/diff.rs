//! Diff subcommands (`diff`, `diff-tree`, `diff-index`, `diff-files`) and shared diff CLI
//! option parsing / rendering hooks consumed by `cmd::rev` (`log`, `show`, `format-patch`).
//!
//! Modular layout:
//! - `cmd::diff_opts`: option parsing, config precedence, `--relative`, `-O`/`--rotate-to`/`--skip-to`.
//! - `cmd::diff_collect`: tree-to-tree (0-byte worktree I/O), tree-to-index, tree-to-worktree,
//!   index-to-worktree, `--no-index`, and blob diff collection reusing `cmd::pathspec` & `cmd::rev_parse`.
//! - `cmd::diff_rename`: rename/copy detection, break-rewrite, pickaxe, and diff-filter pipeline.
//! - `cmd::diff_userdiff`: built-in & custom userdiff drivers (`funcname`, `xfuncname`, `wordRegex`)
//!   and POSIX ERE/BRE leftmost-longest regex engine.
//! - `cmd::diff`: patch/stat/raw/check/combined formatters and CLI subcommand entry points.

use crate::cli_util::{
    abbrev_oid, peel_to_commit, peel_to_tree, quote_path, resolve_rev, resolve_rev_with_index,
    CliError,
};
use crate::cmd::diff_collect::{
    classify_diff_args, collect_blob_diff, collect_index_to_worktree_diff, collect_no_index_diff,
    collect_tree_diff, collect_tree_to_index_diff, collect_tree_to_worktree_diff, flatten_tree,
    make_cli_pathspec, path_is_outside_worktree, read_no_index_single, resolve_blob_spec,
    split_diff_range, BlobSpec, DiffPathspec,
};
use crate::cmd::diff_opts::{apply_rotate_paths, is_gitlink_mode, order_paths_by_file};
use crate::cmd::diff_userdiff::{
    resolve_funcname_matcher, resolve_word_regex, FuncnameMatcher,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_hash_zlib::{deflate_zlib, CompressionLevel};
use rgit_merge_rebase::{merge_commits, MergeOptions};
use rgit_object::{hash_object, Commit, ObjectId, ObjectKind};
use rgit_odb_pack::Odb;
use rgit_refs_config::{AttributeStack, AttributeValue, Config, Head, Pathspec};
use rgit_revwalk_diff::{
    diff_blobs, format_commit, format_numstat, format_rename_path, format_shortstat,
    format_stat_width, is_binary_blob, merge_base, DiffFile, DiffOptions, DiffStatus, Hunk, Line,
    LineKind, PrettyOptions,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, BufRead, Write};

#[allow(unused_imports)]
pub use crate::cmd::diff_opts::{
    parse_diff_cli_opts, parse_diff_opt, BreakRewriteOpts, DiffCliOpts, DirstatOpts, StatOpts,
    WordDiffMode,
};
pub(crate) use crate::cmd::diff_opts::DiffExtra;

/// Splits raw bytes into lines keeping `(content_without_nl, has_nl)`.
pub(crate) fn split_raw_lines(data: &[u8]) -> Vec<(&[u8], bool)> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0;
    for (i, &b) in data.iter().enumerate() {
        if b == b'\n' {
            out.push((&data[start..i], true));
            start = i + 1;
        }
    }
    if start < data.len() {
        out.push((&data[start..], false));
    }
    out
}

/// Normalizes line endings / trailing whitespace for `--ignore-space-at-eol` and
/// `--ignore-cr-at-eol` while preserving original lines for hunk display.
fn normalize_line_for_eol_flags(line: &[u8], ignore_space_at_eol: bool, ignore_cr_at_eol: bool) -> Vec<u8> {
    let mut end = line.len();
    if ignore_space_at_eol {
        while end > 0 && matches!(line[end - 1], b' ' | b'\t' | b'\r') {
            end -= 1;
        }
    } else if ignore_cr_at_eol {
        if end > 0 && line[end - 1] == b'\r' {
            end -= 1;
        }
    }
    line[..end].to_vec()
}

/// Computes hunks between two byte buffers, supporting `--ignore-space-at-eol`,
/// `--ignore-cr-at-eol`, and `--anchored=<text>` in addition to `rgit_revwalk_diff::diff_blobs`.
pub(crate) fn compute_blob_hunks(old: &[u8], new: &[u8], cli_opts: &DiffCliOpts, diff_opts: &DiffOptions) -> Result<Vec<Hunk>, CliError> {
    // Fast path: delegate directly to rgit_revwalk_diff::diff_blobs when no extra flags apply.
    if !cli_opts.ignore_space_at_eol && !cli_opts.ignore_cr_at_eol && cli_opts.anchored.is_empty() {
        return diff_blobs(old, new, diff_opts).map_err(CliError::from);
    }

    // Anchored diff: split both files at unique occurrences of anchored lines and stitch hunks.
    if !cli_opts.anchored.is_empty() {
        return compute_anchored_hunks(old, new, cli_opts, diff_opts);
    }

    // `--ignore-space-at-eol` / `--ignore-cr-at-eol`: run diff on EOL-normalized copies and map
    // original line bytes back into the resulting hunks.
    let old_lines = split_raw_lines(old);
    let new_lines = split_raw_lines(new);
    let mut norm_old = Vec::with_capacity(old.len());
    for (l, has_nl) in &old_lines {
        let nl = normalize_line_for_eol_flags(l, cli_opts.ignore_space_at_eol, cli_opts.ignore_cr_at_eol);
        norm_old.extend_from_slice(&nl);
        if *has_nl {
            norm_old.push(b'\n');
        }
    }
    let mut norm_new = Vec::with_capacity(new.len());
    for (l, has_nl) in &new_lines {
        let nl = normalize_line_for_eol_flags(l, cli_opts.ignore_space_at_eol, cli_opts.ignore_cr_at_eol);
        norm_new.extend_from_slice(&nl);
        if *has_nl {
            norm_new.push(b'\n');
        }
    }

    let mut hunks = diff_blobs(&norm_old, &norm_new, diff_opts)?;
    for h in &mut hunks {
        let mut oi = if h.old_count == 0 { h.old_start } else { h.old_start - 1 };
        let mut ni = if h.new_count == 0 { h.new_start } else { h.new_start - 1 };
        for l in &mut h.lines {
            match l.kind {
                LineKind::Context => {
                    if let Some((orig, _)) = old_lines.get(oi) {
                        l.content = orig.to_vec();
                    }
                    oi += 1;
                    ni += 1;
                }
                LineKind::Removed => {
                    if let Some((orig, _)) = old_lines.get(oi) {
                        l.content = orig.to_vec();
                    }
                    oi += 1;
                }
                LineKind::Added => {
                    if let Some((orig, _)) = new_lines.get(ni) {
                        l.content = orig.to_vec();
                    }
                    ni += 1;
                }
            }
        }
    }
    Ok(hunks)
}

/// Splits `old` and `new` on unique anchored lines matching `cli_opts.anchored` and runs
/// `diff_blobs` on each segment, merging adjacent hunks within `context` / `inter_hunk_context`.
fn compute_anchored_hunks(
    old: &[u8],
    new: &[u8],
    cli_opts: &DiffCliOpts,
    diff_opts: &DiffOptions,
) -> Result<Vec<Hunk>, CliError> {
    let old_lines = split_raw_lines(old);
    let new_lines = split_raw_lines(new);

    let mut anchors: Vec<(usize, usize)> = Vec::new();
    for anchor in &cli_opts.anchored {
        let ab = anchor.as_bytes();
        let old_pos: Vec<usize> = old_lines
            .iter()
            .enumerate()
            .filter(|(_, (l, _))| *l == ab)
            .map(|(i, _)| i)
            .collect();
        let new_pos: Vec<usize> = new_lines
            .iter()
            .enumerate()
            .filter(|(_, (l, _))| *l == ab)
            .map(|(i, _)| i)
            .collect();
        if old_pos.len() == 1 && new_pos.len() == 1 {
            anchors.push((old_pos[0], new_pos[0]));
        }
    }

    if anchors.is_empty() {
        let mut fallback = cli_opts.clone();
        fallback.anchored.clear();
        return compute_blob_hunks(old, new, &fallback, diff_opts);
    }

    // Keep longest strictly increasing subsequence of `(old_idx, new_idx)` anchors.
    anchors.sort_by_key(|&(o, _)| o);
    let mut lis: Vec<(usize, usize)> = Vec::new();
    for pair in anchors {
        if lis.last().map_or(true, |&(lo, ln)| pair.0 > lo && pair.1 > ln) {
            lis.push(pair);
        }
    }

    // Compute per-line changed flags on each segment between anchors.
    let mut old_changed = vec![false; old_lines.len()];
    let mut new_changed = vec![false; new_lines.len()];
    let mut seg_opts = diff_opts.clone();
    seg_opts.context = 0;
    seg_opts.inter_hunk_context = 0;

    let mut bounds: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut o_cur = 0;
    let mut n_cur = 0;
    for (oa, na) in lis {
        bounds.push((o_cur, oa, n_cur, na));
        o_cur = oa + 1;
        n_cur = na + 1;
    }
    bounds.push((o_cur, old_lines.len(), n_cur, new_lines.len()));

    for (o0, o1, n0, n1) in bounds {
        let sub_old = join_raw_lines(&old_lines[o0..o1]);
        let sub_new = join_raw_lines(&new_lines[n0..n1]);
        let sub_hunks = diff_blobs(&sub_old, &sub_new, &seg_opts)?;
        for h in sub_hunks {
            let mut oi = if h.old_count == 0 { h.old_start } else { h.old_start - 1 };
            let mut ni = if h.new_count == 0 { h.new_start } else { h.new_start - 1 };
            for l in h.lines {
                match l.kind {
                    LineKind::Context => {
                        oi += 1;
                        ni += 1;
                    }
                    LineKind::Removed => {
                        if o0 + oi < old_changed.len() {
                            old_changed[o0 + oi] = true;
                        }
                        oi += 1;
                    }
                    LineKind::Added => {
                        if n0 + ni < new_changed.len() {
                            new_changed[n0 + ni] = true;
                        }
                        ni += 1;
                    }
                }
            }
        }
    }

    Ok(build_hunks_from_change_masks(
        &old_lines,
        &new_lines,
        &old_changed,
        &new_changed,
        diff_opts.context,
        diff_opts.inter_hunk_context,
    ))
}

fn join_raw_lines(lines: &[(&[u8], bool)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (l, has_nl) in lines {
        out.extend_from_slice(l);
        if *has_nl {
            out.push(b'\n');
        }
    }
    out
}

/// Builds unified hunks from `(old_changed, new_changed)` boolean arrays aligned at unchanged lines.
fn build_hunks_from_change_masks(
    old_lines: &[(&[u8], bool)],
    new_lines: &[(&[u8], bool)],
    old_changed: &[bool],
    new_changed: &[bool],
    context: usize,
    inter_hunk_context: usize,
) -> Vec<Hunk> {
    // Collect maximal change regions `(o_start, o_end, n_start, n_end)`.
    let mut regions: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut oi = 0;
    let mut ni = 0;
    while oi < old_lines.len() || ni < new_lines.len() {
        if oi < old_lines.len()
            && ni < new_lines.len()
            && !old_changed[oi]
            && !new_changed[ni]
        {
            oi += 1;
            ni += 1;
            continue;
        }
        let o0 = oi;
        let n0 = ni;
        while oi < old_lines.len() && old_changed[oi] {
            oi += 1;
        }
        while ni < new_lines.len() && new_changed[ni] {
            ni += 1;
        }
        regions.push((o0, oi, n0, ni));
    }

    if regions.is_empty() {
        return Vec::new();
    }

    // Group adjacent regions separated by `<= 2 * context + inter_hunk_context` unchanged lines.
    let merge_gap = context.saturating_mul(2).saturating_add(inter_hunk_context);
    let mut groups: Vec<(usize, usize)> = Vec::new();
    let mut g_start = 0;
    for i in 1..regions.len() {
        let gap = regions[i].0 - regions[i - 1].1;
        if gap > merge_gap {
            groups.push((g_start, i));
            g_start = i;
        }
    }
    groups.push((g_start, regions.len()));

    let mut hunks = Vec::new();
    for (gs, ge) in groups {
        let first = regions[gs];
        let last = regions[ge - 1];
        let o_begin = first.0.saturating_sub(context);
        let n_begin = first.2.saturating_sub(context);
        let o_end = (last.1 + context).min(old_lines.len());
        let n_end = (last.3 + context).min(new_lines.len());

        let mut lines = Vec::new();
        let mut co = o_begin;
        let mut cn = n_begin;
        for &(ro0, ro1, rn0, rn1) in &regions[gs..ge] {
            while co < ro0 && cn < rn0 {
                lines.push(Line {
                    kind: LineKind::Context,
                    content: old_lines[co].0.to_vec(),
                });
                co += 1;
                cn += 1;
            }
            while co < ro1 {
                lines.push(Line {
                    kind: LineKind::Removed,
                    content: old_lines[co].0.to_vec(),
                });
                co += 1;
            }
            while cn < rn1 {
                lines.push(Line {
                    kind: LineKind::Added,
                    content: new_lines[cn].0.to_vec(),
                });
                cn += 1;
            }
        }
        while co < o_end && cn < n_end {
            lines.push(Line {
                kind: LineKind::Context,
                content: old_lines[co].0.to_vec(),
            });
            co += 1;
            cn += 1;
        }

        let old_count = o_end - o_begin;
        let new_count = n_end - n_begin;
        let old_start = if old_count == 0 { o_begin } else { o_begin + 1 };
        let new_start = if new_count == 0 { n_begin } else { n_begin + 1 };

        hunks.push(Hunk {
            old_start,
            old_count,
            new_start,
            new_count,
            funcname: None,
            lines,
        });
    }

    hunks
}

/// Builds a `DiffFile` for two blobs (possibly from `DiffExtra` or `Odb`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_diff_file_from_payloads(
    old_path: Option<Vec<u8>>,
    new_path: Option<Vec<u8>>,
    old_mode: Option<u32>,
    new_mode: Option<u32>,
    old_id: Option<ObjectId>,
    new_id: Option<ObjectId>,
    old_bytes: &[u8],
    new_bytes: &[u8],
    status: DiffStatus,
    cli_opts: &DiffCliOpts,
    diff_opts: &DiffOptions,
    need_hunks: bool,
) -> Result<DiffFile, CliError> {
    let gitlink = is_gitlink_mode(old_mode) || is_gitlink_mode(new_mode);
    let binary = if cli_opts.text || gitlink {
        false
    } else {
        is_binary_blob(old_bytes) || is_binary_blob(new_bytes)
    };
    let hunks = if !need_hunks || binary || status == DiffStatus::TypeChanged || old_id == new_id {
        Vec::new()
    } else {
        compute_blob_hunks(old_bytes, new_bytes, cli_opts, diff_opts)?
    };
    Ok(DiffFile {
        old_path,
        new_path,
        old_mode,
        new_mode,
        old_id,
        new_id,
        status,
        similarity: None,
        hunks,
        binary,
    })
}

// ---------------------------------------------------------------------------
// Formatting & Rendering (`render_diff_files`, `render_tree_diff`, `render_commit_diff`)
// ---------------------------------------------------------------------------

/// Git's RFC 1924-style base85 alphabet used by `GIT binary patch`.
const BASE85_ALPHABET: &[u8; 85] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~";

/// Encodes `data` into Git's `GIT binary patch` base85 lines (up to 52 raw bytes per line).
fn encode_git_base85_lines(data: &[u8], out: &mut Vec<u8>) {
    for chunk in data.chunks(52) {
        let len = chunk.len();
        let len_char = if len <= 26 {
            b'A' + (len as u8) - 1
        } else {
            b'a' + (len as u8) - 27
        };
        out.push(len_char);
        let mut i = 0;
        while i < len {
            let b0 = chunk[i] as u32;
            let b1 = *chunk.get(i + 1).unwrap_or(&0) as u32;
            let b2 = *chunk.get(i + 2).unwrap_or(&0) as u32;
            let b3 = *chunk.get(i + 3).unwrap_or(&0) as u32;
            let mut acc = (b0 << 24) | (b1 << 16) | (b2 << 8) | b3;
            let mut buf = [0u8; 5];
            for slot in (0..5).rev() {
                buf[slot] = BASE85_ALPHABET[(acc % 85) as usize];
                acc /= 85;
            }
            out.extend_from_slice(&buf);
            i += 4;
        }
        out.push(b'\n');
    }
}

/// Emits one `literal <size>` zlib+base85 hunk for `GIT binary patch`.
fn emit_binary_literal_hunk(data: &[u8], out: &mut Vec<u8>) -> Result<(), CliError> {
    let compressed = deflate_zlib(data, CompressionLevel::Default)
        .map_err(|e| CliError::fatal(format!("binary deflate failed: {}", e)))?;
    out.extend_from_slice(format!("literal {}\n", data.len()).as_bytes());
    encode_git_base85_lines(&compressed, out);
    out.push(b'\n');
    Ok(())
}

/// Formats an OID for diff headers (`index a..b`) or `--raw`, honouring `--full-index`,
/// `--no-abbrev`, `--abbrev=<n>`, and ODB unique abbreviation.
fn format_oid_for_diff(
    id: Option<&ObjectId>,
    odb: Option<&Odb>,
    config: Option<&Config>,
    opts: &DiffCliOpts,
    is_raw: bool,
) -> String {
    let full_len = if opts.full_index {
        true
    } else if opts.no_abbrev {
        true
    } else if is_raw && opts.plumbing && opts.abbrev.is_none() {
        true
    } else {
        false
    };

    let Some(oid) = id else {
        if full_len {
            return "0".repeat(40);
        }
        let n = opts.abbrev.unwrap_or_else(|| {
            config
                .and_then(|c| c.get("core.abbrev"))
                .and_then(|v| {
                    let l = v.trim().to_ascii_lowercase();
                    if l == "no" || l == "false" {
                        Some(40)
                    } else {
                        l.parse::<usize>().ok().map(|x| x.clamp(4, 40))
                    }
                })
                .unwrap_or(7)
        });
        return "0".repeat(n.min(40));
    };

    if full_len {
        return oid.to_hex();
    }

    if let (Some(odb), Some(cfg)) = (odb, config) {
        return abbrev_oid(odb, cfg, oid, opts.abbrev);
    }

    let n = opts
        .abbrev
        .unwrap_or_else(|| {
            config
                .and_then(|c| c.get("core.abbrev"))
                .and_then(|v| {
                    let l = v.trim().to_ascii_lowercase();
                    if l == "no" || l == "false" {
                        Some(40)
                    } else {
                        l.parse::<usize>().ok().map(|x| x.clamp(4, 40))
                    }
                })
                .unwrap_or(7)
        })
        .min(40);
    oid.to_hex()[..n].to_string()
}

fn fmt_path(path: &[u8], opts: &DiffCliOpts) -> String {
    if opts.nul_terminated {
        String::from_utf8_lossy(path).into_owned()
    } else {
        quote_path(path, opts.quote_non_ascii)
    }
}

fn fmt_prefixed_path(prefix: &str, path: &[u8], opts: &DiffCliOpts) -> String {
    let mut full = Vec::with_capacity(prefix.len() + path.len());
    full.extend_from_slice(prefix.as_bytes());
    full.extend_from_slice(path);
    quote_path(&full, opts.quote_non_ascii)
}

fn fmt_header_prefixed_path(prefix: &str, path: &[u8], opts: &DiffCliOpts) -> String {
    let mut full = Vec::with_capacity(prefix.len() + path.len());
    full.extend_from_slice(prefix.as_bytes());
    full.extend_from_slice(path);
    let quoted = quote_path(&full, opts.quote_non_ascii);
    if !quoted.starts_with('"') && full.contains(&b' ') {
        format!("{}\t", quoted)
    } else {
        quoted
    }
}

fn count_file_ins_del(f: &DiffFile) -> (usize, usize) {
    let mut ins = 0usize;
    let mut del = 0usize;
    for h in &f.hunks {
        for l in &h.lines {
            match l.kind {
                LineKind::Added => ins += 1,
                LineKind::Removed => del += 1,
                LineKind::Context => {}
            }
        }
    }
    (ins, del)
}

fn write_line_prefixed(out: &mut dyn Write, line_prefix: &str, data: &[u8]) -> Result<(), CliError> {
    if line_prefix.is_empty() {
        out.write_all(data)?;
        return Ok(());
    }
    let lp = line_prefix.as_bytes();
    let mut start = 0;
    for (i, &b) in data.iter().enumerate() {
        if b == b'\n' {
            out.write_all(lp)?;
            out.write_all(&data[start..=i])?;
            start = i + 1;
        }
    }
    if start < data.len() {
        out.write_all(lp)?;
        out.write_all(&data[start..])?;
    }
    Ok(())
}

/// Renders a list of [`DiffFile`]s into `out` according to `opts`.
///
/// Returns `Ok(true)` if any difference was present (or `Err(CliError::silent(2))` if `--check`
/// found whitespace errors).
pub fn render_diff_files(
    files: &[DiffFile],
    odb: Option<&Odb>,
    config: Option<&Config>,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<bool, CliError> {
    let extra = DiffExtra::default();
    render_diff_files_internal(files, odb, config, &extra, opts, !opts.plumbing, out)
}

fn render_diff_files_internal(
    files: &[DiffFile],
    odb: Option<&Odb>,
    config: Option<&Config>,
    extra: &DiffExtra,
    opts: &DiffCliOpts,
    default_patch: bool,
    out: &mut dyn Write,
) -> Result<bool, CliError> {
    let (show_patch, show_raw) = opts.effective_formats(default_patch);
    let has_diff = if opts.has_whitespace_ignore() && (opts.quiet || show_patch || opts.exit_code) {
        files.iter().any(|f| {
            f.status != DiffStatus::Modified
                || f.old_mode != f.new_mode
                || f.binary
                || !f.hunks.is_empty()
        })
    } else {
        !files.is_empty()
    };

    if opts.quiet {
        return Ok(has_diff);
    }

    if opts.check {
        let errs = run_whitespace_check(files, odb, config, extra, opts, out)?;
        if errs > 0 {
            let code = if opts.exit_code && has_diff { 3 } else { 2 };
            return Err(CliError::silent(code));
        }
        return Ok(has_diff);
    }

    let mut emitted_pre_patch = false;

    if show_raw {
        emit_raw(files, odb, config, extra, opts, out)?;
        emitted_pre_patch = !files.is_empty();
    }

    if opts.name_only {
        emit_name_only(files, opts, out)?;
        emitted_pre_patch = !files.is_empty();
    }

    if opts.name_status {
        emit_name_status(files, opts, out)?;
        emitted_pre_patch = !files.is_empty();
    }

    if opts.numstat {
        emit_numstat(files, opts, out)?;
        emitted_pre_patch = !files.is_empty();
    }

    if opts.stat {
        emit_stat(files, odb, extra, opts, out)?;
        emitted_pre_patch = !files.is_empty();
    }

    if let Some(ds) = opts.dirstat {
        emit_dirstat(files, ds, opts, out)?;
        emitted_pre_patch = !files.is_empty();
    }

    if opts.shortstat && !opts.stat {
        let s = format_shortstat(files);
        if !s.is_empty() {
            write_line_prefixed(out, &opts.line_prefix, s.as_bytes())?;
            emitted_pre_patch = true;
        }
    }

    if opts.summary {
        emit_summary(files, extra, opts, out)?;
        emitted_pre_patch = !files.is_empty();
    }

    if show_patch && !files.is_empty() {
        if emitted_pre_patch {
            write_line_prefixed(out, &opts.line_prefix, b"\n")?;
        }
        emit_patch(files, odb, config, extra, opts, out)?;
    }

    Ok(has_diff)
}

fn emit_raw(
    files: &[DiffFile],
    odb: Option<&Odb>,
    config: Option<&Config>,
    extra: &DiffExtra,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    let mut buf = Vec::new();
    let sep = if opts.nul_terminated { '\0' } else { '\t' };
    let eol = if opts.nul_terminated { '\0' } else { '\n' };

    for f in files {
        let old_mode = f.old_mode.unwrap_or(0);
        let new_mode = f.new_mode.unwrap_or(0);
        let old_hex = format_oid_for_diff(f.old_id.as_ref(), odb, config, opts, true);
        let p_key = f
            .new_path
            .as_deref()
            .or(f.old_path.as_deref())
            .unwrap_or(b"");
        let raw_new_id = if extra.dirty_worktree_new.contains(p_key) {
            None
        } else {
            f.new_id.as_ref()
        };
        let new_hex = format_oid_for_diff(raw_new_id, odb, config, opts, true);

        match f.status {
            DiffStatus::Renamed => {
                let sim = f.similarity.unwrap_or(100);
                let op = fmt_path(f.old_path.as_deref().unwrap_or(b""), opts);
                let np = fmt_path(f.new_path.as_deref().unwrap_or(b""), opts);
                buf.extend_from_slice(
                    format!(
                        ":{:06o} {:06o} {} {} R{:03}{}{}{}{}",
                        old_mode, new_mode, old_hex, new_hex, sim, sep, op, sep, np
                    )
                    .as_bytes(),
                );
                buf.push(eol as u8);
            }
            DiffStatus::Copied => {
                let sim = f.similarity.unwrap_or(100);
                let op = fmt_path(f.old_path.as_deref().unwrap_or(b""), opts);
                let np = fmt_path(f.new_path.as_deref().unwrap_or(b""), opts);
                buf.extend_from_slice(
                    format!(
                        ":{:06o} {:06o} {} {} C{:03}{}{}{}{}",
                        old_mode, new_mode, old_hex, new_hex, sim, sep, op, sep, np
                    )
                    .as_bytes(),
                );
                buf.push(eol as u8);
            }
            other => {
                let status_str = if let Some(&dissim) = extra.broken_rewrites.get(p_key) {
                    let letter = if other == DiffStatus::TypeChanged {
                        'T'
                    } else {
                        'M'
                    };
                    format!("{}{:03}", letter, dissim)
                } else {
                    match other {
                        DiffStatus::Added => "A".to_string(),
                        DiffStatus::Deleted => "D".to_string(),
                        DiffStatus::Modified => "M".to_string(),
                        DiffStatus::TypeChanged => "T".to_string(),
                        DiffStatus::Unmerged => "U".to_string(),
                        DiffStatus::Renamed | DiffStatus::Copied => unreachable!(),
                    }
                };
                let p = fmt_path(p_key, opts);
                buf.extend_from_slice(
                    format!(
                        ":{:06o} {:06o} {} {} {}{}{}",
                        old_mode, new_mode, old_hex, new_hex, status_str, sep, p
                    )
                    .as_bytes(),
                );
                buf.push(eol as u8);
            }
        }
    }
    write_line_prefixed(out, &opts.line_prefix, &buf)
}

fn emit_name_only(files: &[DiffFile], opts: &DiffCliOpts, out: &mut dyn Write) -> Result<(), CliError> {
    let mut buf = Vec::new();
    let eol = if opts.nul_terminated { b'\0' } else { b'\n' };
    for f in files {
        let p = f
            .new_path
            .as_deref()
            .or(f.old_path.as_deref())
            .unwrap_or(b"");
        buf.extend_from_slice(fmt_path(p, opts).as_bytes());
        buf.push(eol);
    }
    write_line_prefixed(out, &opts.line_prefix, &buf)
}

fn emit_name_status(files: &[DiffFile], opts: &DiffCliOpts, out: &mut dyn Write) -> Result<(), CliError> {
    let mut buf = Vec::new();
    let sep = if opts.nul_terminated { '\0' } else { '\t' };
    let eol = if opts.nul_terminated { '\0' } else { '\n' };
    for f in files {
        match f.status {
            DiffStatus::Renamed => {
                let sim = f.similarity.unwrap_or(100);
                let op = fmt_path(f.old_path.as_deref().unwrap_or(b""), opts);
                let np = fmt_path(f.new_path.as_deref().unwrap_or(b""), opts);
                buf.extend_from_slice(format!("R{:03}{}{}{}{}", sim, sep, op, sep, np).as_bytes());
                buf.push(eol as u8);
            }
            DiffStatus::Copied => {
                let sim = f.similarity.unwrap_or(100);
                let op = fmt_path(f.old_path.as_deref().unwrap_or(b""), opts);
                let np = fmt_path(f.new_path.as_deref().unwrap_or(b""), opts);
                buf.extend_from_slice(format!("C{:03}{}{}{}{}", sim, sep, op, sep, np).as_bytes());
                buf.push(eol as u8);
            }
            other => {
                let code = match other {
                    DiffStatus::Added => 'A',
                    DiffStatus::Deleted => 'D',
                    DiffStatus::Modified => 'M',
                    DiffStatus::TypeChanged => 'T',
                    DiffStatus::Unmerged => 'U',
                    DiffStatus::Renamed | DiffStatus::Copied => unreachable!(),
                };
                let status_str = match (other, f.similarity) {
                    (DiffStatus::Modified | DiffStatus::TypeChanged, Some(score)) => {
                        format!("{}{:03}", code, score)
                    }
                    _ => code.to_string(),
                };
                let p = f
                    .new_path
                    .as_deref()
                    .or(f.old_path.as_deref())
                    .unwrap_or(b"");
                buf.extend_from_slice(
                    format!("{}{}{}", status_str, sep, fmt_path(p, opts)).as_bytes(),
                );
                buf.push(eol as u8);
            }
        }
    }
    write_line_prefixed(out, &opts.line_prefix, &buf)
}

fn emit_numstat(files: &[DiffFile], opts: &DiffCliOpts, out: &mut dyn Write) -> Result<(), CliError> {
    let any_pair_rename = files.iter().any(|f| {
        matches!(f.status, DiffStatus::Renamed | DiffStatus::Copied)
            || (f.old_path.is_some() && f.new_path.is_some() && f.old_path != f.new_path)
    });
    if !opts.nul_terminated && opts.quote_non_ascii && !any_pair_rename {
        let s = format_numstat(files);
        return write_line_prefixed(out, &opts.line_prefix, s.as_bytes());
    }
    let mut buf = Vec::new();
    for f in files {
        let counts = if f.binary {
            "-\t-".to_string()
        } else if f.status == DiffStatus::Unmerged {
            "0\t0".to_string()
        } else {
            let (ins, del) = count_file_ins_del(f);
            format!("{}\t{}", ins, del)
        };
        let is_pair = matches!(f.status, DiffStatus::Renamed | DiffStatus::Copied)
            || (f.old_path.is_some() && f.new_path.is_some() && f.old_path != f.new_path);
        if opts.nul_terminated {
            if is_pair {
                let op = String::from_utf8_lossy(f.old_path.as_deref().unwrap_or(b""));
                let np = String::from_utf8_lossy(f.new_path.as_deref().unwrap_or(b""));
                buf.extend_from_slice(format!("{}\t\0{}\0{}\0", counts, op, np).as_bytes());
            } else {
                let p = f
                    .new_path
                    .as_deref()
                    .or(f.old_path.as_deref())
                    .unwrap_or(b"");
                buf.extend_from_slice(
                    format!("{}\t{}\0", counts, String::from_utf8_lossy(p)).as_bytes(),
                );
            }
        } else {
            let disp = if is_pair {
                format_rename_path(
                    f.old_path.as_deref().unwrap_or(b""),
                    f.new_path.as_deref().unwrap_or(b""),
                )
            } else {
                let p = f
                    .new_path
                    .as_deref()
                    .or(f.old_path.as_deref())
                    .unwrap_or(b"");
                quote_path(p, opts.quote_non_ascii)
            };
            buf.extend_from_slice(format!("{}\t{}\n", counts, disp).as_bytes());
        }
    }
    write_line_prefixed(out, &opts.line_prefix, &buf)
}

fn truncate_stat_name(name: &str, max_w: usize) -> String {
    if crate::cmd::pretty::display_width(name) <= max_w {
        return name.to_string();
    }
    if max_w <= 3 {
        return ".".repeat(max_w);
    }
    let budget = max_w - 3;
    let mut kept_w = 0usize;
    let mut start_byte = name.len();
    for (idx, ch) in name.char_indices().rev() {
        let mut tmp = [0u8; 4];
        let cw = crate::cmd::pretty::display_width(ch.encode_utf8(&mut tmp));
        if kept_w + cw > budget {
            break;
        }
        kept_w += cw;
        start_byte = idx;
    }
    format!("...{}", &name[start_byte..])
}

fn emit_stat(
    files: &[DiffFile],
    odb: Option<&Odb>,
    extra: &DiffExtra,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    if files.is_empty() {
        return Ok(());
    }
    let width = opts.stat_opts.width.unwrap_or(80);
    // Delegate directly to rgit_revwalk_diff::format_stat_width only when no custom stat
    // sub-options, extra-blob binary sizes, or unquoted non-ASCII paths apply.
    let has_extra_bin = !extra.blobs.is_empty() && files.iter().any(|f| f.binary);
    let has_non_ascii = !opts.quote_non_ascii
        || files.iter().any(|f| {
            f.old_path
                .as_deref()
                .map_or(false, |p| p.iter().any(|&b| b >= 0x80))
                || f.new_path
                    .as_deref()
                    .map_or(false, |p| p.iter().any(|&b| b >= 0x80))
        });
    if opts.stat_opts.name_width.is_none()
        && opts.stat_opts.graph_width.is_none()
        && opts.stat_opts.count.is_none()
        && !opts.stat_opts.compact_summary
        && !has_extra_bin
        && !has_non_ascii
    {
        let s = format_stat_width(files, odb, width);
        return write_line_prefixed(out, &opts.line_prefix, s.as_bytes());
    }

    // Extended stat formatter supporting `--stat-count`, `--stat-name-width`,
    // `--stat-graph-width`, `--compact-summary`, UTF-8 display widths, and worktree binary sizes.
    let mut rows = Vec::with_capacity(files.len());
    let mut total_changed = 0usize;
    let mut total_ins = 0usize;
    let mut total_del = 0usize;

    for f in files {
        let mut name = match f.status {
            DiffStatus::Renamed | DiffStatus::Copied => format_rename_path(
                f.old_path.as_deref().unwrap_or(b""),
                f.new_path.as_deref().unwrap_or(b""),
            ),
            _ => {
                let p = f
                    .new_path
                    .as_deref()
                    .or(f.old_path.as_deref())
                    .unwrap_or(b"");
                quote_path(p, opts.quote_non_ascii)
            }
        };
        if opts.stat_opts.compact_summary {
            let tag = match f.status {
                DiffStatus::Added => match f.new_mode {
                    Some(0o100755) => " (new +x)",
                    Some(0o120000) => " (new +l)",
                    _ => " (new)",
                },
                DiffStatus::Deleted => " (gone)",
                DiffStatus::Modified => match (f.old_mode, f.new_mode) {
                    (Some(0o100644), Some(0o100755)) => " (mode +x)",
                    (Some(0o100755), Some(0o100644)) => " (mode -x)",
                    _ => "",
                },
                _ => "",
            };
            name.push_str(tag);
        }

        if f.status == DiffStatus::Unmerged {
            rows.push((name, f.status, false, false, 0usize, 0usize, None, None));
            continue;
        }
        total_changed += 1;
        if f.binary {
            let same = f.old_id == f.new_id;
            let os = if same {
                None
            } else if f.old_id.is_none() {
                Some(0)
            } else {
                extra.payload_size(odb, f.old_mode, f.old_id.as_ref())
            };
            let ns = if same {
                None
            } else if f.new_id.is_none() {
                Some(0)
            } else {
                extra.payload_size(odb, f.new_mode, f.new_id.as_ref())
            };
            rows.push((name, f.status, true, same, 0, 0, os, ns));
        } else {
            let (ins, del) = count_file_ins_del(f);
            total_ins += ins;
            total_del += del;
            rows.push((name, f.status, false, f.old_id == f.new_id, ins, del, None, None));
        }
    }

    let display_limit = opts.stat_opts.count.unwrap_or(rows.len());
    let mut max_name = 0usize;
    let mut max_change = 0usize;
    let mut has_binary = false;
    for (name, status, binary, _, ins, del, _, _) in rows.iter().take(display_limit) {
        max_name = max_name.max(crate::cmd::pretty::display_width(name));
        if *status != DiffStatus::Unmerged {
            if *binary {
                has_binary = true;
            } else {
                max_change = max_change.max(ins + del);
            }
        }
    }

    let num_w = max_change.to_string().len().max(if has_binary { 3 } else { 1 });
    let avail = width.saturating_sub(num_w + 6).max(2);
    let name_w = match opts.stat_opts.name_width {
        Some(nw) => max_name.min(nw),
        None => max_name.min(avail.saturating_sub(max_change.min(avail / 2)).max(1)),
    };
    let mut graph_w = avail.saturating_sub(name_w).min(max_change);
    if let Some(gw) = opts.stat_opts.graph_width {
        graph_w = graph_w.min(gw);
    }

    let mut buf = String::new();
    for (idx, (name, status, binary, same, ins, del, os, ns)) in rows.iter().enumerate() {
        if idx >= display_limit {
            break;
        }
        let disp = truncate_stat_name(name, name_w);
        let disp_w = crate::cmd::pretty::display_width(&disp);
        buf.push(' ');
        buf.push_str(&disp);
        for _ in 0..name_w.saturating_sub(disp_w) {
            buf.push(' ');
        }
        buf.push_str(" | ");
        if *status == DiffStatus::Unmerged {
            buf.push_str("Unmerged\n");
            continue;
        }
        if *binary {
            for _ in 0..num_w.saturating_sub(3) {
                buf.push(' ');
            }
            if *same {
                buf.push_str("Bin\n");
            } else if let (Some(o), Some(n)) = (os, ns) {
                buf.push_str(&format!("Bin {} -> {} bytes\n", o, n));
            } else {
                buf.push_str("Bin\n");
            }
            continue;
        }
        let tot = ins + del;
        buf.push_str(&format!("{:>w$}", tot, w = num_w));
        if tot > 0 && graph_w > 0 {
            buf.push(' ');
            let (p, m) = if max_change <= graph_w {
                (*ins, *del)
            } else {
                let scale = |v: usize| -> usize {
                    if v == 0 {
                        0
                    } else {
                        1 + (v * (graph_w - 1)) / max_change
                    }
                };
                let t = scale(tot).max(if *ins > 0 && *del > 0 { 2 } else { 1 });
                if ins < del {
                    let a = scale(*ins);
                    (a, t.saturating_sub(a))
                } else {
                    let d = scale(*del);
                    (t.saturating_sub(d), d)
                }
            };
            for _ in 0..p {
                buf.push('+');
            }
            for _ in 0..m {
                buf.push('-');
            }
        }
        buf.push('\n');
    }
    if rows.len() > display_limit {
        buf.push_str(" ...\n");
    }

    // Summary line matching format_shortstat.
    if total_changed == 1 {
        buf.push_str(" 1 file changed");
    } else {
        buf.push_str(&format!(" {} files changed", total_changed));
    }
    if total_changed > 0 && total_ins == 0 && total_del == 0 {
        buf.push_str(", 0 insertions(+), 0 deletions(-)");
    } else {
        if total_ins == 1 {
            buf.push_str(", 1 insertion(+)");
        } else if total_ins > 1 {
            buf.push_str(&format!(", {} insertions(+)", total_ins));
        }
        if total_del == 1 {
            buf.push_str(", 1 deletion(-)");
        } else if total_del > 1 {
            buf.push_str(&format!(", {} deletions(-)", total_del));
        }
    }
    buf.push('\n');
    write_line_prefixed(out, &opts.line_prefix, buf.as_bytes())
}

fn emit_dirstat(
    files: &[DiffFile],
    ds: DirstatOpts,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    if files.is_empty() {
        return Ok(());
    }
    let mut dir_damage: BTreeMap<String, u64> = BTreeMap::new();
    let mut total: u64 = 0;

    for f in files {
        let p = String::from_utf8_lossy(
            f.new_path
                .as_deref()
                .or(f.old_path.as_deref())
                .unwrap_or(b""),
        );
        let weight: u64 = if ds.by_files {
            1
        } else if ds.by_lines {
            let (ins, del) = count_file_ins_del(f);
            ((ins + del) as u64).max(1)
        } else {
            // Default `changes` metric: sum of added/removed line byte lengths (min 1).
            let mut bytes = 0u64;
            for h in &f.hunks {
                for l in &h.lines {
                    if matches!(l.kind, LineKind::Added | LineKind::Removed) {
                        bytes += (l.content.len() as u64) + 1;
                    }
                }
            }
            bytes.max(1)
        };
        total += weight;

        let dir = match p.rfind('/') {
            Some(pos) => format!("{}/", &p[..pos]),
            None => String::new(),
        };

        if ds.cumulative {
            // Credit `dir` and every ancestor directory.
            if dir.is_empty() {
                *dir_damage.entry(String::new()).or_insert(0) += weight;
            } else {
                let mut cur = dir.trim_end_matches('/');
                loop {
                    *dir_damage.entry(format!("{}/", cur)).or_insert(0) += weight;
                    match cur.rfind('/') {
                        Some(pos) => cur = &cur[..pos],
                        None => break,
                    }
                }
            }
        } else {
            *dir_damage.entry(dir).or_insert(0) += weight;
        }
    }

    if total == 0 {
        return Ok(());
    }

    // Format entries meeting `ds.permille` threshold (default 30 = 3.0%).
    let mut entries: Vec<(u64, String)> = Vec::new();
    for (dir, dmg) in dir_damage {
        if dir.is_empty() {
            continue;
        }
        let permille = (dmg * 1000) / total;
        if permille >= ds.permille as u64 {
            entries.push((permille, dir));
        }
    }
    // Sort alphabetically by directory path (matching Git's `show_dirstat` output order).
    entries.sort_by(|a, b| a.1.cmp(&b.1));

    let mut buf = String::new();
    for (pm, dir) in entries {
        buf.push_str(&format!("{:4}.{}% {}\n", pm / 10, pm % 10, dir));
    }
    write_line_prefixed(out, &opts.line_prefix, buf.as_bytes())
}

fn emit_summary(
    files: &[DiffFile],
    extra: &DiffExtra,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    let mut buf = String::new();
    for f in files {
        match f.status {
            DiffStatus::Added => {
                if let Some(m) = f.new_mode {
                    let p = quote_path(
                        f.new_path.as_deref().unwrap_or(b""),
                        opts.quote_non_ascii,
                    );
                    buf.push_str(&format!(" create mode {:06o} {}\n", m, p));
                }
            }
            DiffStatus::Deleted => {
                if let Some(m) = f.old_mode {
                    let p = quote_path(
                        f.old_path.as_deref().unwrap_or(b""),
                        opts.quote_non_ascii,
                    );
                    buf.push_str(&format!(" delete mode {:06o} {}\n", m, p));
                }
            }
            DiffStatus::Renamed => {
                let sim = f.similarity.unwrap_or(100);
                let rp = format_rename_path(
                    f.old_path.as_deref().unwrap_or(b""),
                    f.new_path.as_deref().unwrap_or(b""),
                );
                buf.push_str(&format!(" rename {} ({}%)\n", rp, sim));
                if let (Some(om), Some(nm)) = (f.old_mode, f.new_mode) {
                    if om != nm {
                        let p = quote_path(
                            f.new_path.as_deref().unwrap_or(b""),
                            opts.quote_non_ascii,
                        );
                        buf.push_str(&format!(" mode change {:06o} => {:06o} {}\n", om, nm, p));
                    }
                }
            }
            DiffStatus::Copied => {
                let sim = f.similarity.unwrap_or(100);
                let rp = format_rename_path(
                    f.old_path.as_deref().unwrap_or(b""),
                    f.new_path.as_deref().unwrap_or(b""),
                );
                buf.push_str(&format!(" copy {} ({}%)\n", rp, sim));
                if let (Some(om), Some(nm)) = (f.old_mode, f.new_mode) {
                    if om != nm {
                        let p = quote_path(
                            f.new_path.as_deref().unwrap_or(b""),
                            opts.quote_non_ascii,
                        );
                        buf.push_str(&format!(" mode change {:06o} => {:06o} {}\n", om, nm, p));
                    }
                }
            }
            DiffStatus::Modified => {
                let p_bytes = f
                    .new_path
                    .as_deref()
                    .or(f.old_path.as_deref())
                    .unwrap_or(b"");
                let p = quote_path(p_bytes, opts.quote_non_ascii);
                if let Some(&dissim) = extra.broken_rewrites.get(p_bytes) {
                    buf.push_str(&format!(" rewrite {} ({}%)\n", p, dissim));
                }
                if let (Some(om), Some(nm)) = (f.old_mode, f.new_mode) {
                    if om != nm {
                        buf.push_str(&format!(" mode change {:06o} => {:06o} {}\n", om, nm, p));
                    }
                }
            }
            DiffStatus::TypeChanged => {
                let p = quote_path(
                    f.new_path
                        .as_deref()
                        .or(f.old_path.as_deref())
                        .unwrap_or(b""),
                    opts.quote_non_ascii,
                );
                if let (Some(om), Some(nm)) = (f.old_mode, f.new_mode) {
                    buf.push_str(&format!(" mode change {:06o} => {:06o} {}\n", om, nm, p));
                }
            }
            DiffStatus::Unmerged => {}
        }
    }
    write_line_prefixed(out, &opts.line_prefix, buf.as_bytes())
}

#[derive(Clone, Copy, Debug)]
struct WhitespaceRule {
    blank_at_eol: bool,
    space_before_tab: bool,
    indent_with_non_tab: bool,
    tab_in_indent: bool,
    blank_at_eof: bool,
    cr_at_eol: bool,
    tabwidth: usize,
}

impl WhitespaceRule {
    fn default_rule() -> Self {
        WhitespaceRule {
            blank_at_eol: true,
            space_before_tab: true,
            indent_with_non_tab: false,
            tab_in_indent: false,
            blank_at_eof: true,
            cr_at_eol: false,
            tabwidth: 8,
        }
    }

    fn disabled(tabwidth: usize) -> Self {
        WhitespaceRule {
            blank_at_eol: false,
            space_before_tab: false,
            indent_with_non_tab: false,
            tab_in_indent: false,
            blank_at_eof: false,
            cr_at_eol: false,
            tabwidth,
        }
    }

    fn apply_spec(&mut self, spec: &str) {
        for raw in spec.split(',') {
            let tok = raw.trim();
            if tok.is_empty() {
                continue;
            }
            let (neg, name) = match tok.strip_prefix('-') {
                Some(rest) => (true, rest.trim()),
                None => (false, tok),
            };
            match name {
                "blank-at-eol" => self.blank_at_eol = !neg,
                "trailing-space" | "trailing" | "trail" => {
                    self.blank_at_eol = !neg;
                    self.blank_at_eof = !neg;
                }
                "space-before-tab" | "space" => self.space_before_tab = !neg,
                "indent-with-non-tab" | "indent" => self.indent_with_non_tab = !neg,
                "tab-in-indent" => self.tab_in_indent = !neg,
                "blank-at-eof" => self.blank_at_eof = !neg,
                "cr-at-eol" => self.cr_at_eol = !neg,
                other => {
                    if let Some(tw) = other.strip_prefix("tabwidth=") {
                        if let Ok(n) = tw.trim().parse::<usize>() {
                            if (1..=64).contains(&n) {
                                self.tabwidth = n;
                            }
                        }
                    }
                }
            }
        }
    }

    fn for_path(config: Option<&Config>, attrs: Option<&AttributeStack>, path: &[u8]) -> Self {
        let mut base = Self::default_rule();
        if let Some(spec) = config.and_then(|c| c.get("core.whitespace")) {
            base.apply_spec(&spec);
        }
        if let Some(stack) = attrs {
            match stack.get(path, "whitespace") {
                AttributeValue::Unspecified => {}
                AttributeValue::Unset => return Self::disabled(base.tabwidth),
                AttributeValue::Set => {
                    return WhitespaceRule {
                        blank_at_eol: true,
                        space_before_tab: true,
                        indent_with_non_tab: true,
                        tab_in_indent: false,
                        blank_at_eof: true,
                        cr_at_eol: false,
                        tabwidth: base.tabwidth,
                    };
                }
                AttributeValue::Value(spec) => {
                    let mut r = Self::default_rule();
                    r.tabwidth = base.tabwidth;
                    r.apply_spec(&spec);
                    return r;
                }
            }
        }
        base
    }
}

struct DiffColors {
    meta: String,
    frag: String,
    old: String,
    new: String,
    ws: String,
    reset: &'static str,
}

impl DiffColors {
    fn from_config(config: Option<&Config>) -> Self {
        let get = |k1: &str, k2: &str, default: &str| -> String {
            config
                .and_then(|c| c.get(k1).or_else(|| c.get(k2)))
                .map(|s| parse_git_color(&s))
                .unwrap_or_else(|| default.to_string())
        };
        DiffColors {
            meta: get("color.diff.meta", "diff.color.meta", "\x1b[1m"),
            frag: get("color.diff.frag", "diff.color.frag", "\x1b[36m"),
            old: get("color.diff.old", "diff.color.old", "\x1b[31m"),
            new: get("color.diff.new", "diff.color.new", "\x1b[32m"),
            ws: get("color.diff.whitespace", "diff.color.whitespace", "\x1b[41m"),
            reset: "\x1b[m",
        }
    }
}

fn parse_git_color(spec: &str) -> String {
    let mut attrs: Vec<&str> = Vec::new();
    let mut fg: Option<u8> = None;
    let mut bg: Option<u8> = None;
    for raw in spec.split_whitespace() {
        let tok = raw.to_ascii_lowercase();
        match tok.as_str() {
            "bold" => attrs.push("1"),
            "dim" => attrs.push("2"),
            "italic" => attrs.push("3"),
            "ul" => attrs.push("4"),
            "blink" => attrs.push("5"),
            "reverse" => attrs.push("7"),
            "strike" => attrs.push("9"),
            "normal" | "reset" => {}
            "black" | "red" | "green" | "yellow" | "blue" | "magenta" | "cyan" | "white" => {
                let code = match tok.as_str() {
                    "black" => 30,
                    "red" => 31,
                    "green" => 32,
                    "yellow" => 33,
                    "blue" => 34,
                    "magenta" => 35,
                    "cyan" => 36,
                    "white" => 37,
                    _ => unreachable!(),
                };
                if fg.is_none() {
                    fg = Some(code);
                } else if bg.is_none() {
                    bg = Some(code + 10);
                }
            }
            _ => {}
        }
    }
    let mut parts: Vec<String> = attrs.into_iter().map(String::from).collect();
    if let Some(c) = fg {
        parts.push(c.to_string());
    }
    if let Some(c) = bg {
        parts.push(c.to_string());
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("\x1b[{}m", parts.join(";"))
    }
}

fn is_blank_line_ws(line: &[u8]) -> bool {
    line.iter().all(|&b| b == b' ' || b == b'\t' || b == b'\r')
}

/// Returns the 0-based index of the first line in the trailing blank-line block at EOF of `bytes`.
/// If there are no trailing blank lines, returns `num_lines`.
fn trailing_blank_eof_start(bytes: &[u8]) -> usize {
    let ls = split_raw_lines(bytes);
    let mut idx = ls.len();
    while idx > 0 && is_blank_line_ws(ls[idx - 1].0) {
        idx -= 1;
    }
    idx
}

/// Checks one added line for whitespace issues under `rule`.
/// Returns `(issue_names, trailing_ws_start, bad_indent_end)`.
fn analyze_line_whitespace(line: &[u8], rule: WhitespaceRule) -> (Vec<&'static str>, usize, usize) {
    let mut issues = Vec::new();
    let len = line.len();
    let effective_len = if rule.cr_at_eol && line.ends_with(b"\r") {
        len - 1
    } else {
        len
    };

    // 1. Trailing whitespace (`blank_at_eol`).
    let mut trailing_start = effective_len;
    if rule.blank_at_eol {
        let mut i = effective_len;
        while i > 0 {
            let b = line[i - 1];
            if b == b' ' || b == b'\t' || (b == b'\r' && !rule.cr_at_eol) {
                i -= 1;
            } else {
                break;
            }
        }
        if i < effective_len {
            trailing_start = i;
            issues.push("trailing whitespace");
        }
    }

    // 2. Leading indentation checks (`space-before-tab`, `indent-with-non-tab`, `tab-in-indent`).
    let mut indent_end = 0;
    while indent_end < trailing_start && (line[indent_end] == b' ' || line[indent_end] == b'\t') {
        indent_end += 1;
    }
    let mut bad_indent_end = 0;
    if indent_end > 0 {
        let mut seen_space = false;
        let mut space_before_tab_found = false;
        let mut consec_spaces = 0usize;
        let mut indent_non_tab_found = false;
        let mut tab_in_indent_found = false;

        for &b in &line[..indent_end] {
            if b == b' ' {
                seen_space = true;
                consec_spaces += 1;
                if rule.indent_with_non_tab && consec_spaces >= rule.tabwidth {
                    indent_non_tab_found = true;
                }
            } else if b == b'\t' {
                consec_spaces = 0;
                if rule.tab_in_indent {
                    tab_in_indent_found = true;
                }
                if rule.space_before_tab && seen_space {
                    space_before_tab_found = true;
                }
            }
        }
        if space_before_tab_found {
            issues.push("space before tab in indent");
            bad_indent_end = indent_end;
        }
        if indent_non_tab_found {
            issues.push("indent with spaces");
            bad_indent_end = indent_end;
        }
        if tab_in_indent_found {
            issues.push("tab in indent");
            bad_indent_end = indent_end;
        }
    }

    (issues, trailing_start, bad_indent_end)
}

fn conflict_marker_size_for_path(attrs: Option<&AttributeStack>, raw_path: &[u8]) -> usize {
    if let Some(stack) = attrs {
        if let AttributeValue::Value(val) = stack.get(raw_path, "conflict-marker-size") {
            if let Ok(n) = val.parse::<usize>() {
                if n > 0 {
                    return n;
                }
            }
        }
    }
    7
}

fn is_conflict_marker(line: &[u8], marker_size: usize) -> bool {
    let line = line.strip_suffix(b"\r").unwrap_or(line);
    if line.len() < marker_size {
        return false;
    }
    let first = line[0];
    if !matches!(first, b'<' | b'|' | b'=' | b'>') {
        return false;
    }
    if !line[..marker_size].iter().all(|&b| b == first) {
        return false;
    }
    if first == b'=' {
        line.len() == marker_size
    } else {
        line.len() == marker_size || line[marker_size] == b' '
    }
}

fn run_whitespace_check(
    files: &[DiffFile],
    odb: Option<&Odb>,
    config: Option<&Config>,
    extra: &DiffExtra,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<usize, CliError> {
    let mut errors = 0usize;
    let mut buf = Vec::new();

    for f in files {
        if f.binary || f.status == DiffStatus::Unmerged {
            continue;
        }
        let raw_path = f
            .new_path
            .as_deref()
            .or(f.old_path.as_deref())
            .unwrap_or(b"");
        let path = quote_path(raw_path, opts.quote_non_ascii);
        let rule = WhitespaceRule::for_path(config, extra.attrs.as_ref(), raw_path);
        let marker_size = conflict_marker_size_for_path(extra.attrs.as_ref(), raw_path);

        let new_bytes = extra.read_payload(odb, f.new_mode, f.new_id.as_ref());
        let eof_blank_start = new_bytes
            .as_deref()
            .map(trailing_blank_eof_start)
            .unwrap_or(usize::MAX);
        let mut first_new_eof_blank: Option<usize> = None;

        for h in &f.hunks {
            let mut new_lineno = h.new_start;
            for l in &h.lines {
                match l.kind {
                    LineKind::Context => {
                        new_lineno += 1;
                    }
                    LineKind::Removed => {}
                    LineKind::Added => {
                        let line = &l.content;
                        if is_conflict_marker(line, marker_size) {
                            errors += 1;
                            buf.extend_from_slice(
                                format!("{}:{}: leftover conflict marker\n", path, new_lineno)
                                    .as_bytes(),
                            );
                        } else {
                            let (issues, _, _) = analyze_line_whitespace(line, rule);
                            if !issues.is_empty() {
                                errors += 1;
                                buf.extend_from_slice(
                                    format!("{}:{}: {}.\n+", path, new_lineno, issues.join(", "))
                                        .as_bytes(),
                                );
                                buf.extend_from_slice(line);
                                buf.push(b'\n');
                            }
                        }
                        if rule.blank_at_eof
                            && new_lineno > eof_blank_start
                            && is_blank_line_ws(line)
                            && first_new_eof_blank.is_none()
                        {
                            first_new_eof_blank = Some(new_lineno);
                        }
                        new_lineno += 1;
                    }
                }
            }
        }

        if let Some(lineno) = first_new_eof_blank {
            errors += 1;
            buf.extend_from_slice(
                format!("{}:{}: new blank line at EOF.\n", path, lineno).as_bytes(),
            );
        }
    }

    if !buf.is_empty() {
        write_line_prefixed(out, &opts.line_prefix, &buf)?;
    }
    Ok(errors)
}

/// Emits unified patch output (`-p`), supporting custom prefixes, `--full-index`/`--abbrev`,
/// `--binary` (`GIT binary patch`), `--word-diff` (`plain`/`porcelain`/`color`), `\ No newline
/// at end of file`, and `TypeChanged` split delete+create.
fn emit_patch(
    files: &[DiffFile],
    odb: Option<&Odb>,
    config: Option<&Config>,
    extra: &DiffExtra,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    let mut buf = Vec::new();
    let default_diff_opts = opts.to_diff_options(None);

    for f in files {
        match f.status {
            DiffStatus::Unmerged => {
                let p = f
                    .old_path
                    .as_deref()
                    .or(f.new_path.as_deref())
                    .unwrap_or(b"");
                if let Some(combined) = extra.unmerged_combined.get(p) {
                    buf.extend_from_slice(combined);
                } else {
                    buf.extend_from_slice(b"* Unmerged path ");
                    buf.extend_from_slice(quote_path(p, opts.quote_non_ascii).as_bytes());
                    buf.push(b'\n');
                }
            }
            DiffStatus::TypeChanged => {
                let old_p = f
                    .old_path
                    .as_deref()
                    .or(f.new_path.as_deref())
                    .unwrap_or(b"");
                let new_p = f
                    .new_path
                    .as_deref()
                    .or(f.old_path.as_deref())
                    .unwrap_or(b"");
                let old_a_path = fmt_prefixed_path(&opts.src_prefix, old_p, opts);
                let old_b_path = fmt_prefixed_path(&opts.dst_prefix, old_p, opts);
                let new_a_path = fmt_prefixed_path(&opts.src_prefix, new_p, opts);
                let new_b_path = fmt_prefixed_path(&opts.dst_prefix, new_p, opts);
                let zero_hex = format_oid_for_diff(None, odb, config, opts, false);

                // Part 1: Deleted old type
                buf.extend_from_slice(
                    format!("diff --git {} {}\n", old_a_path, old_b_path).as_bytes(),
                );
                if let Some(om) = f.old_mode {
                    buf.extend_from_slice(format!("deleted file mode {:06o}\n", om).as_bytes());
                }
                let old_hex = format_oid_for_diff(f.old_id.as_ref(), odb, config, opts, false);
                buf.extend_from_slice(format!("index {}..{}\n", old_hex, zero_hex).as_bytes());
                if !opts.irreversible_delete {
                    if let Some(old_bytes) = extra.read_payload(odb, f.old_mode, f.old_id.as_ref()) {
                        let old_bin =
                            !opts.text && !is_gitlink_mode(f.old_mode) && is_binary_blob(&old_bytes);
                        if old_bin {
                            if opts.binary {
                                buf.extend_from_slice(b"GIT binary patch\n");
                                emit_binary_literal_hunk(b"", &mut buf)?;
                                emit_binary_literal_hunk(&old_bytes, &mut buf)?;
                            } else {
                                buf.extend_from_slice(
                                    format!("Binary files {} and /dev/null differ\n", old_a_path)
                                        .as_bytes(),
                                );
                            }
                        } else if !old_bytes.is_empty() {
                            buf.extend_from_slice(
                                format!(
                                    "--- {}\n+++ /dev/null\n",
                                    fmt_header_prefixed_path(&opts.src_prefix, old_p, opts)
                                )
                                .as_bytes(),
                            );
                            let hunks =
                                compute_blob_hunks(&old_bytes, b"", opts, &default_diff_opts)?;
                            let meta = line_meta_from_bytes(&old_bytes);
                            emit_hunks(&mut buf, &hunks, Some(meta), Some((0, true)), opts);
                        }
                    }
                }

                // Part 2: New type
                buf.extend_from_slice(
                    format!("diff --git {} {}\n", new_a_path, new_b_path).as_bytes(),
                );
                if let Some(nm) = f.new_mode {
                    buf.extend_from_slice(format!("new file mode {:06o}\n", nm).as_bytes());
                }
                let new_hex = format_oid_for_diff(f.new_id.as_ref(), odb, config, opts, false);
                buf.extend_from_slice(format!("index {}..{}\n", zero_hex, new_hex).as_bytes());
                if let Some(new_bytes) = extra.read_payload(odb, f.new_mode, f.new_id.as_ref()) {
                    let new_bin = !opts.text && !is_gitlink_mode(f.new_mode) && is_binary_blob(&new_bytes);
                    if new_bin {
                        if opts.binary {
                            buf.extend_from_slice(b"GIT binary patch\n");
                            emit_binary_literal_hunk(&new_bytes, &mut buf)?;
                            emit_binary_literal_hunk(b"", &mut buf)?;
                        } else {
                            buf.extend_from_slice(
                                format!("Binary files /dev/null and {} differ\n", new_b_path)
                                    .as_bytes(),
                            );
                        }
                    } else if !new_bytes.is_empty() {
                        buf.extend_from_slice(
                            format!(
                                "--- /dev/null\n+++ {}\n",
                                fmt_header_prefixed_path(&opts.dst_prefix, new_p, opts)
                            )
                            .as_bytes(),
                        );
                        let hunks = compute_blob_hunks(b"", &new_bytes, opts, &default_diff_opts)?;
                        let meta = line_meta_from_bytes(&new_bytes);
                        emit_hunks(&mut buf, &hunks, Some((0, true)), Some(meta), opts);
                    }
                }
            }
            _ => {
                let old_p = f
                    .old_path
                    .as_deref()
                    .or(f.new_path.as_deref())
                    .unwrap_or(b"");
                let new_p = f
                    .new_path
                    .as_deref()
                    .or(f.old_path.as_deref())
                    .unwrap_or(b"");
                // When whitespace/blank-line ignore flags eliminate every hunk of an ordinary
                // same-mode modification, Git suppresses the empty `diff --git` header in `-p`.
                if f.status == DiffStatus::Modified
                    && !f.binary
                    && f.hunks.is_empty()
                    && f.old_mode == f.new_mode
                    && !extra.broken_rewrites.contains_key(new_p)
                {
                    continue;
                }
                let a_path = fmt_prefixed_path(&opts.src_prefix, old_p, opts);
                let b_path = fmt_prefixed_path(&opts.dst_prefix, new_p, opts);

                buf.extend_from_slice(format!("diff --git {} {}\n", a_path, b_path).as_bytes());

                match f.status {
                    DiffStatus::Added => {
                        if let Some(nm) = f.new_mode {
                            buf.extend_from_slice(format!("new file mode {:06o}\n", nm).as_bytes());
                        }
                    }
                    DiffStatus::Deleted => {
                        if let Some(om) = f.old_mode {
                            buf.extend_from_slice(
                                format!("deleted file mode {:06o}\n", om).as_bytes(),
                            );
                        }
                    }
                    DiffStatus::Modified => {
                        if let (Some(om), Some(nm)) = (f.old_mode, f.new_mode) {
                            if om != nm {
                                buf.extend_from_slice(format!("old mode {:06o}\n", om).as_bytes());
                                buf.extend_from_slice(format!("new mode {:06o}\n", nm).as_bytes());
                            }
                        }
                        if let Some(&dissim) = extra.broken_rewrites.get(new_p) {
                            buf.extend_from_slice(
                                format!("dissimilarity index {}%\n", dissim).as_bytes(),
                            );
                        }
                    }
                    DiffStatus::Renamed => {
                        if let (Some(om), Some(nm)) = (f.old_mode, f.new_mode) {
                            if om != nm {
                                buf.extend_from_slice(format!("old mode {:06o}\n", om).as_bytes());
                                buf.extend_from_slice(format!("new mode {:06o}\n", nm).as_bytes());
                            }
                        }
                        if let Some(sim) = f.similarity {
                            buf.extend_from_slice(
                                format!("similarity index {}%\n", sim).as_bytes(),
                            );
                        }
                        buf.extend_from_slice(
                            format!("rename from {}\n", quote_path(old_p, opts.quote_non_ascii))
                                .as_bytes(),
                        );
                        buf.extend_from_slice(
                            format!("rename to {}\n", quote_path(new_p, opts.quote_non_ascii))
                                .as_bytes(),
                        );
                    }
                    DiffStatus::Copied => {
                        if let (Some(om), Some(nm)) = (f.old_mode, f.new_mode) {
                            if om != nm {
                                buf.extend_from_slice(format!("old mode {:06o}\n", om).as_bytes());
                                buf.extend_from_slice(format!("new mode {:06o}\n", nm).as_bytes());
                            }
                        }
                        if let Some(sim) = f.similarity {
                            buf.extend_from_slice(
                                format!("similarity index {}%\n", sim).as_bytes(),
                            );
                        }
                        buf.extend_from_slice(
                            format!("copy from {}\n", quote_path(old_p, opts.quote_non_ascii))
                                .as_bytes(),
                        );
                        buf.extend_from_slice(
                            format!("copy to {}\n", quote_path(new_p, opts.quote_non_ascii))
                                .as_bytes(),
                        );
                    }
                    DiffStatus::TypeChanged | DiffStatus::Unmerged => unreachable!(),
                }

                let ids_differ = f.old_id != f.new_id;
                if ids_differ {
                    let old_hex = format_oid_for_diff(f.old_id.as_ref(), odb, config, opts, false);
                    let new_hex = format_oid_for_diff(f.new_id.as_ref(), odb, config, opts, false);
                    let same_mode = match (f.status, f.old_mode, f.new_mode) {
                        (DiffStatus::Added, _, _) | (DiffStatus::Deleted, _, _) => None,
                        (_, Some(om), Some(nm)) if om == nm => Some(om),
                        _ => None,
                    };
                    if let Some(m) = same_mode {
                        buf.extend_from_slice(
                            format!("index {}..{} {:06o}\n", old_hex, new_hex, m).as_bytes(),
                        );
                    } else {
                        buf.extend_from_slice(
                            format!("index {}..{}\n", old_hex, new_hex).as_bytes(),
                        );
                    }
                }

                if f.status == DiffStatus::Deleted && opts.irreversible_delete {
                    continue;
                }

                if f.binary {
                    if ids_differ {
                        if opts.binary {
                            let old_bytes = extra
                                .read_payload(odb, f.old_mode, f.old_id.as_ref())
                                .unwrap_or_default();
                            let new_bytes = extra
                                .read_payload(odb, f.new_mode, f.new_id.as_ref())
                                .unwrap_or_default();
                            buf.extend_from_slice(b"GIT binary patch\n");
                            emit_binary_literal_hunk(&new_bytes, &mut buf)?;
                            emit_binary_literal_hunk(&old_bytes, &mut buf)?;
                        } else {
                            let left = if f.status == DiffStatus::Added {
                                "/dev/null".to_string()
                            } else {
                                a_path.clone()
                            };
                            let right = if f.status == DiffStatus::Deleted {
                                "/dev/null".to_string()
                            } else {
                                b_path.clone()
                            };
                            buf.extend_from_slice(
                                format!("Binary files {} and {} differ\n", left, right).as_bytes(),
                            );
                        }
                    }
                } else if !f.hunks.is_empty() {
                    let funcname_matcher =
                        resolve_funcname_matcher(config, extra.attrs.as_ref(), old_p)?;
                    let wd_active = opts
                        .word_diff
                        .is_some_and(|m| m != WordDiffMode::None)
                        || opts.word_diff_regex.is_some();
                    if wd_active {
                        let _ = resolve_word_regex(
                            config,
                            extra.attrs.as_ref(),
                            old_p,
                            opts.word_diff_regex.as_deref(),
                        )?;
                    }

                    let left_hdr = if f.status == DiffStatus::Added {
                        "/dev/null".to_string()
                    } else {
                        fmt_header_prefixed_path(&opts.src_prefix, old_p, opts)
                    };
                    let right_hdr = if f.status == DiffStatus::Deleted {
                        "/dev/null".to_string()
                    } else {
                        fmt_header_prefixed_path(&opts.dst_prefix, new_p, opts)
                    };
                    buf.extend_from_slice(
                        format!("--- {}\n+++ {}\n", left_hdr, right_hdr).as_bytes(),
                    );

                    let ws_rule = if opts.color {
                        Some(WhitespaceRule::for_path(config, extra.attrs.as_ref(), new_p))
                    } else {
                        None
                    };
                    let colors = if opts.color {
                        Some(DiffColors::from_config(config))
                    } else {
                        None
                    };

                    // If this file is a broken rewrite (`-B`), emit full delete + full add hunk
                    // (or omit the preimage lines under `-B -D` / `--irreversible-delete`).
                    if extra.broken_rewrites.contains_key(new_p) {
                        let old_b = extra
                            .read_payload(odb, f.old_mode, f.old_id.as_ref())
                            .unwrap_or_default();
                        let new_b = extra
                            .read_payload(odb, f.new_mode, f.new_id.as_ref())
                            .unwrap_or_default();
                        let old_ls = split_raw_lines(&old_b);
                        let new_ls = split_raw_lines(&new_b);
                        if opts.irreversible_delete {
                            let new_range = match new_ls.len() {
                                0 => "0,0".to_string(),
                                1 => "1".to_string(),
                                n => format!("1,{}", n),
                            };
                            buf.extend_from_slice(
                                format!("@@ -?,? +{} @@\n", new_range).as_bytes(),
                            );
                            for (i, &(line, has_nl)) in new_ls.iter().enumerate() {
                                buf.push(b'+');
                                buf.extend_from_slice(line);
                                buf.push(b'\n');
                                if i + 1 == new_ls.len() && !has_nl {
                                    buf.extend_from_slice(b"\\ No newline at end of file\n");
                                }
                            }
                        } else {
                            let eof_blank_start = trailing_blank_eof_start(&new_b);
                            let mut lines = Vec::with_capacity(old_ls.len() + new_ls.len());
                            for (l, _) in &old_ls {
                                lines.push(Line {
                                    kind: LineKind::Removed,
                                    content: l.to_vec(),
                                });
                            }
                            for (l, _) in &new_ls {
                                lines.push(Line {
                                    kind: LineKind::Added,
                                    content: l.to_vec(),
                                });
                            }
                            let rw_hunk = Hunk {
                                old_start: if old_ls.is_empty() { 0 } else { 1 },
                                old_count: old_ls.len(),
                                new_start: if new_ls.is_empty() { 0 } else { 1 },
                                new_count: new_ls.len(),
                                funcname: None,
                                lines,
                            };
                            emit_hunks_colored(
                                &mut buf,
                                &[rw_hunk],
                                Some(line_meta_from_bytes(&old_b)),
                                Some(line_meta_from_bytes(&new_b)),
                                eof_blank_start,
                                ws_rule,
                                colors.as_ref(),
                                Some((&funcname_matcher, &old_ls)),
                                opts,
                            );
                        }
                    } else {
                        let old_bytes = extra.read_payload(odb, f.old_mode, f.old_id.as_ref());
                        let new_bytes = extra.read_payload(odb, f.new_mode, f.new_id.as_ref());
                        let old_lines = old_bytes.as_deref().map(split_raw_lines);
                        let old_meta = old_lines.as_deref().map(|ls| {
                            let last_nl = ls.last().map_or(true, |&(_, nl)| nl);
                            (ls.len(), last_nl)
                        });
                        let new_meta = new_bytes.as_deref().map(line_meta_from_bytes);
                        let eof_blank_start = new_bytes
                            .as_deref()
                            .map(trailing_blank_eof_start)
                            .unwrap_or(usize::MAX);
                        emit_hunks_colored(
                            &mut buf,
                            &f.hunks,
                            old_meta,
                            new_meta,
                            eof_blank_start,
                            ws_rule,
                            colors.as_ref(),
                            old_lines.as_deref().map(|ls| (&funcname_matcher, ls)),
                            opts,
                        );
                    }
                }
            }
        }
    }

    write_line_prefixed(out, &opts.line_prefix, &buf)
}

fn line_meta_from_bytes(bytes: &[u8]) -> (usize, bool) {
    let ls = split_raw_lines(bytes);
    let last_nl = ls.last().map_or(true, |&(_, nl)| nl);
    (ls.len(), last_nl)
}

fn emit_hunks(
    out: &mut Vec<u8>,
    hunks: &[Hunk],
    old_meta: Option<(usize, bool)>,
    new_meta: Option<(usize, bool)>,
    opts: &DiffCliOpts,
) {
    emit_hunks_colored(
        out,
        hunks,
        old_meta,
        new_meta,
        usize::MAX,
        None,
        None,
        None,
        opts,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_hunks_colored(
    out: &mut Vec<u8>,
    hunks: &[Hunk],
    old_meta: Option<(usize, bool)>,
    new_meta: Option<(usize, bool)>,
    eof_blank_start: usize,
    ws_rule: Option<WhitespaceRule>,
    colors: Option<&DiffColors>,
    funcname_ctx: Option<(&FuncnameMatcher, &[(&[u8], bool)])>,
    opts: &DiffCliOpts,
) {
    let wd_mode = opts.word_diff.filter(|&m| m != WordDiffMode::None);

    for h in hunks {
        if let Some(c) = colors {
            out.extend_from_slice(c.frag.as_bytes());
        }
        out.extend_from_slice(b"@@ -");
        if h.old_count == 1 {
            out.extend_from_slice(h.old_start.to_string().as_bytes());
        } else {
            out.extend_from_slice(format!("{},{}", h.old_start, h.old_count).as_bytes());
        }
        out.extend_from_slice(b" +");
        if h.new_count == 1 {
            out.extend_from_slice(h.new_start.to_string().as_bytes());
        } else {
            out.extend_from_slice(format!("{},{}", h.new_start, h.new_count).as_bytes());
        }
        out.extend_from_slice(b" @@");
        if let Some(c) = colors {
            out.extend_from_slice(c.reset.as_bytes());
        }
        let computed_fn = funcname_ctx.map(|(matcher, old_ls)| {
            let start_idx = if h.old_count == 0 {
                h.old_start
            } else {
                h.old_start.saturating_sub(1)
            };
            matcher.find_funcname_before(old_ls, start_idx)
        });
        let hunk_fn: Option<&str> = match &computed_fn {
            Some(opt) => opt.as_deref(),
            None => h.funcname.as_deref(),
        };
        if let Some(f) = hunk_fn {
            out.push(b' ');
            out.extend_from_slice(f.as_bytes());
        }
        out.push(b'\n');

        if let Some(mode) = wd_mode {
            emit_word_diff_hunk(out, h, mode);
            continue;
        }

        let mut old_idx = if h.old_count == 0 {
            h.old_start
        } else {
            h.old_start - 1
        };
        let mut new_idx = if h.new_count == 0 {
            h.new_start
        } else {
            h.new_start - 1
        };

        for l in &h.lines {
            match l.kind {
                LineKind::Context => {
                    if let Some(c) = colors {
                        if !(opts.suppress_blank_empty && l.content.is_empty()) {
                            out.push(b' ');
                            if let Some(body) = l.content.strip_suffix(b"\r") {
                                out.extend_from_slice(body);
                                out.extend_from_slice(c.reset.as_bytes());
                                out.push(b'\r');
                            } else {
                                out.extend_from_slice(&l.content);
                                out.extend_from_slice(c.reset.as_bytes());
                            }
                        }
                        out.push(b'\n');
                    } else {
                        if !(opts.suppress_blank_empty && l.content.is_empty()) {
                            out.push(b' ');
                            out.extend_from_slice(&l.content);
                        }
                        out.push(b'\n');
                    }
                    old_idx += 1;
                    new_idx += 1;
                    if let Some((n_new, last_has_nl)) = new_meta {
                        if new_idx == n_new && !last_has_nl {
                            out.extend_from_slice(b"\\ No newline at end of file\n");
                        }
                    }
                }
                LineKind::Removed => {
                    if let Some(c) = colors {
                        out.extend_from_slice(c.old.as_bytes());
                        out.push(b'-');
                        if let Some(body) = l.content.strip_suffix(b"\r") {
                            out.extend_from_slice(body);
                            out.extend_from_slice(c.reset.as_bytes());
                            out.push(b'\r');
                        } else {
                            out.extend_from_slice(&l.content);
                            out.extend_from_slice(c.reset.as_bytes());
                        }
                        out.push(b'\n');
                    } else {
                        out.push(b'-');
                        out.extend_from_slice(&l.content);
                        out.push(b'\n');
                    }
                    old_idx += 1;
                    if let Some((n_old, last_has_nl)) = old_meta {
                        if old_idx == n_old && !last_has_nl {
                            out.extend_from_slice(b"\\ No newline at end of file\n");
                        }
                    }
                }
                LineKind::Added => {
                    new_idx += 1;
                    if let Some(c) = colors {
                        let rule = ws_rule.unwrap_or_else(WhitespaceRule::default_rule);
                        let is_eof_blank =
                            rule.blank_at_eof && new_idx > eof_blank_start && is_blank_line_ws(&l.content);
                        if is_eof_blank && l.content.is_empty() {
                            out.extend_from_slice(c.ws.as_bytes());
                            out.push(b'+');
                            out.extend_from_slice(c.reset.as_bytes());
                            out.push(b'\n');
                        } else {
                            let (issues, trail_start, bad_indent_end) =
                                analyze_line_whitespace(&l.content, rule);
                            if issues.is_empty() && !is_eof_blank {
                                out.extend_from_slice(c.new.as_bytes());
                                out.push(b'+');
                                if let Some(body) = l.content.strip_suffix(b"\r") {
                                    out.extend_from_slice(body);
                                    out.extend_from_slice(c.reset.as_bytes());
                                    out.push(b'\r');
                                } else {
                                    out.extend_from_slice(&l.content);
                                    out.extend_from_slice(c.reset.as_bytes());
                                }
                                out.push(b'\n');
                            } else if is_eof_blank {
                                out.extend_from_slice(c.ws.as_bytes());
                                out.push(b'+');
                                out.extend_from_slice(&l.content);
                                out.extend_from_slice(c.reset.as_bytes());
                                out.push(b'\n');
                            } else {
                                out.extend_from_slice(c.new.as_bytes());
                                out.push(b'+');
                                out.extend_from_slice(c.reset.as_bytes());
                                let effective_len =
                                    if rule.cr_at_eol && l.content.ends_with(b"\r") {
                                        l.content.len() - 1
                                    } else {
                                        l.content.len()
                                    };
                                let mut pos = 0;
                                if bad_indent_end > 0 {
                                    let end = bad_indent_end.min(trail_start);
                                    out.extend_from_slice(c.ws.as_bytes());
                                    out.extend_from_slice(&l.content[..end]);
                                    out.extend_from_slice(c.reset.as_bytes());
                                    pos = end;
                                }
                                if pos < trail_start {
                                    out.extend_from_slice(c.new.as_bytes());
                                    out.extend_from_slice(&l.content[pos..trail_start]);
                                    out.extend_from_slice(c.reset.as_bytes());
                                    pos = trail_start;
                                }
                                if pos < effective_len {
                                    out.extend_from_slice(c.ws.as_bytes());
                                    out.extend_from_slice(&l.content[pos..effective_len]);
                                    out.extend_from_slice(c.reset.as_bytes());
                                }
                                if effective_len < l.content.len() {
                                    out.extend_from_slice(&l.content[effective_len..]);
                                }
                                out.push(b'\n');
                            }
                        }
                    } else {
                        out.push(b'+');
                        out.extend_from_slice(&l.content);
                        out.push(b'\n');
                    }
                    if let Some((n_new, last_has_nl)) = new_meta {
                        if new_idx == n_new && !last_has_nl {
                            out.extend_from_slice(b"\\ No newline at end of file\n");
                        }
                    }
                }
            }
        }
    }
}

/// Tokenizes a line into alternating whitespace/word tokens for `--word-diff`.
fn tokenize_words(line: &[u8]) -> Vec<&[u8]> {
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < line.len() {
        let start = i;
        let is_ws = line[i].is_ascii_whitespace();
        while i < line.len() && line[i].is_ascii_whitespace() == is_ws {
            i += 1;
        }
        tokens.push(&line[start..i]);
    }
    tokens
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WordOp<'a> {
    Same(&'a [u8]),
    Del(&'a [u8]),
    Add(&'a [u8]),
}

/// Computes an LCS-based word diff between two token slices.
fn diff_word_tokens<'a>(old: &[&'a [u8]], new: &[&'a [u8]]) -> Vec<WordOp<'a>> {
    let n = old.len();
    let m = new.len();
    // Standard O(n*m) DP for word-level lines (lines typically have <200 words).
    let mut dp = vec![vec![0u32; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            if old[i] == new[j] {
                dp[i][j] = dp[i + 1][j + 1] + 1;
            } else {
                dp[i][j] = dp[i + 1][j].max(dp[i][j + 1]);
            }
        }
    }
    let mut ops = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < n || j < m {
        if i < n && j < m && old[i] == new[j] {
            ops.push(WordOp::Same(old[i]));
            i += 1;
            j += 1;
        } else if i < n && (j == m || dp[i + 1][j] >= dp[i][j + 1]) {
            ops.push(WordOp::Del(old[i]));
            i += 1;
        } else {
            ops.push(WordOp::Add(new[j]));
            j += 1;
        }
    }
    ops
}

fn emit_word_diff_hunk(out: &mut Vec<u8>, h: &Hunk, mode: WordDiffMode) {
    let mut i = 0;
    while i < h.lines.len() {
        if h.lines[i].kind == LineKind::Context {
            match mode {
                WordDiffMode::Porcelain => {
                    out.push(b' ');
                    out.extend_from_slice(&h.lines[i].content);
                    out.push(b'\n');
                    out.extend_from_slice(b"~\n");
                }
                WordDiffMode::Plain | WordDiffMode::Color | WordDiffMode::None => {
                    out.extend_from_slice(&h.lines[i].content);
                    out.push(b'\n');
                }
            }
            i += 1;
            continue;
        }

        // Collect contiguous Removed + Added block.
        let mut rems: Vec<&[u8]> = Vec::new();
        let mut adds: Vec<&[u8]> = Vec::new();
        while i < h.lines.len() && h.lines[i].kind != LineKind::Context {
            match h.lines[i].kind {
                LineKind::Removed => rems.push(&h.lines[i].content),
                LineKind::Added => adds.push(&h.lines[i].content),
                LineKind::Context => unreachable!(),
            }
            i += 1;
        }

        let pairs = rems.len().max(adds.len());
        for pi in 0..pairs {
            let old_l = rems.get(pi).copied().unwrap_or(b"");
            let new_l = adds.get(pi).copied().unwrap_or(b"");
            let ot = tokenize_words(old_l);
            let nt = tokenize_words(new_l);
            let ops = diff_word_tokens(&ot, &nt);
            emit_word_ops_line(out, &ops, mode);
        }
    }
}

fn emit_word_ops_line(out: &mut Vec<u8>, ops: &[WordOp<'_>], mode: WordDiffMode) {
    match mode {
        WordDiffMode::Plain | WordDiffMode::Color => {
            let mut idx = 0;
            while idx < ops.len() {
                match ops[idx] {
                    WordOp::Same(s) => {
                        out.extend_from_slice(s);
                        idx += 1;
                    }
                    WordOp::Del(_) => {
                        if mode == WordDiffMode::Color {
                            out.extend_from_slice(b"\x1b[31m");
                        } else {
                            out.extend_from_slice(b"[-");
                        }
                        while idx < ops.len() {
                            if let WordOp::Del(s) = ops[idx] {
                                out.extend_from_slice(s);
                                idx += 1;
                            } else {
                                break;
                            }
                        }
                        if mode == WordDiffMode::Color {
                            out.extend_from_slice(b"\x1b[m");
                        } else {
                            out.extend_from_slice(b"-]");
                        }
                    }
                    WordOp::Add(_) => {
                        if mode == WordDiffMode::Color {
                            out.extend_from_slice(b"\x1b[32m");
                        } else {
                            out.extend_from_slice(b"{+");
                        }
                        while idx < ops.len() {
                            if let WordOp::Add(s) = ops[idx] {
                                out.extend_from_slice(s);
                                idx += 1;
                            } else {
                                break;
                            }
                        }
                        if mode == WordDiffMode::Color {
                            out.extend_from_slice(b"\x1b[m");
                        } else {
                            out.extend_from_slice(b"+}");
                        }
                    }
                }
            }
            out.push(b'\n');
        }
        WordDiffMode::Porcelain => {
            let mut idx = 0;
            while idx < ops.len() {
                match ops[idx] {
                    WordOp::Same(_) => {
                        out.push(b' ');
                        while idx < ops.len() {
                            if let WordOp::Same(s) = ops[idx] {
                                out.extend_from_slice(s);
                                idx += 1;
                            } else {
                                break;
                            }
                        }
                        out.push(b'\n');
                    }
                    WordOp::Del(_) => {
                        out.push(b'-');
                        while idx < ops.len() {
                            if let WordOp::Del(s) = ops[idx] {
                                out.extend_from_slice(s);
                                idx += 1;
                            } else {
                                break;
                            }
                        }
                        out.push(b'\n');
                    }
                    WordOp::Add(_) => {
                        out.push(b'+');
                        while idx < ops.len() {
                            if let WordOp::Add(s) = ops[idx] {
                                out.extend_from_slice(s);
                                idx += 1;
                            } else {
                                break;
                            }
                        }
                        out.push(b'\n');
                    }
                }
            }
            out.extend_from_slice(b"~\n");
        }
        WordDiffMode::None => {}
    }
}

// ---------------------------------------------------------------------------
// Combined merge diff (`-c` / `--cc` / `--combined-all-paths`) & `--remerge-diff`
// ---------------------------------------------------------------------------

/// Renders a combined diff (`-c` or `--cc`) of `result_tree` against `parent_trees`.
fn render_combined_diff(
    repo: &Repo,
    parent_trees: &[ObjectId],
    result_tree: &ObjectId,
    pathspec: Option<DiffPathspec<'_>>,
    opts: &DiffCliOpts,
    dense: bool,
    out: &mut dyn Write,
) -> Result<bool, CliError> {
    if parent_trees.is_empty() {
        return Ok(false);
    }
    let odb = repo.odb();
    let mut res_flat = BTreeMap::new();
    flatten_tree(odb, result_tree, b"", pathspec, None, &mut res_flat)?;

    let mut parent_flats = Vec::with_capacity(parent_trees.len());
    for pt in parent_trees {
        let mut fm = BTreeMap::new();
        flatten_tree(odb, pt, b"", pathspec, None, &mut fm)?;
        parent_flats.push(fm);
    }

    let mut all_paths: BTreeSet<Vec<u8>> = res_flat.keys().cloned().collect();
    for pf in &parent_flats {
        for k in pf.keys() {
            all_paths.insert(k.clone());
        }
    }

    // Keep paths that differ from ALL parents (both `-c` and `--cc` skip paths identical to
    // any parent).
    let mut interesting: Vec<Vec<u8>> = Vec::new();
    for path in all_paths {
        let res_entry = res_flat.get(&path).copied();
        let matches_any_parent = parent_flats
            .iter()
            .any(|pf| pf.get(&path).copied() == res_entry);
        if !matches_any_parent {
            interesting.push(path);
        }
    }

    if let Some(ref order_path) = opts.order_file {
        order_paths_by_file(&mut interesting, order_path)?;
    }
    if let Some(ref rot_target) = opts.rotate_to {
        apply_rotate_paths(
            &mut interesting,
            rot_target,
            opts.skip_instead_of_rotate,
            opts.rotate_to_strict,
        )?;
    }

    if interesting.is_empty() {
        return Ok(false);
    }

    let (show_patch, show_raw) = opts.effective_formats(!opts.plumbing);
    let num_p = parent_trees.len();
    let colons = ":".repeat(num_p);
    let sep = if opts.nul_terminated { '\0' } else { '\t' };
    let eol = if opts.nul_terminated { '\0' } else { '\n' };

    if show_raw {
        let mut buf = Vec::new();
        for path in &interesting {
            let res_e = res_flat.get(path).copied();
            buf.extend_from_slice(colons.as_bytes());
            for pf in &parent_flats {
                let pm = pf.get(path).map_or(0, |&(m, _)| m);
                buf.extend_from_slice(format!("{:06o} ", pm).as_bytes());
            }
            let rm = res_e.map_or(0, |(m, _)| m);
            buf.extend_from_slice(format!("{:06o} ", rm).as_bytes());
            for pf in &parent_flats {
                let pid = pf.get(path).map(|&(_, id)| id);
                let hex = format_oid_for_diff(pid.as_ref(), Some(odb), Some(repo.config()), opts, true);
                buf.extend_from_slice(hex.as_bytes());
                buf.push(b' ');
            }
            let rid = res_e.map(|(_, id)| id);
            let rhex = format_oid_for_diff(rid.as_ref(), Some(odb), Some(repo.config()), opts, true);
            buf.extend_from_slice(rhex.as_bytes());
            buf.push(b' ');
            for pf in &parent_flats {
                let pe = pf.get(path).copied();
                let ch = match (pe, res_e) {
                    (None, Some(_)) => 'A',
                    (Some(_), None) => 'D',
                    (Some((pm, _)), Some((rm, _))) if (pm & 0o170000) != (rm & 0o170000) => 'T',
                    _ => 'M',
                };
                buf.push(ch as u8);
            }
            buf.push(sep as u8);
            if opts.combined_all_paths {
                for _ in 0..num_p {
                    buf.extend_from_slice(fmt_path(path, opts).as_bytes());
                    buf.push(sep as u8);
                }
            }
            buf.extend_from_slice(fmt_path(path, opts).as_bytes());
            buf.push(eol as u8);
        }
        write_line_prefixed(out, &opts.line_prefix, &buf)?;
    }

    if opts.name_only {
        let mut buf = Vec::new();
        for path in &interesting {
            buf.extend_from_slice(fmt_path(path, opts).as_bytes());
            buf.push(eol as u8);
        }
        write_line_prefixed(out, &opts.line_prefix, &buf)?;
    }

    if opts.name_status {
        let mut buf = Vec::new();
        for path in &interesting {
            let res_e = res_flat.get(path).copied();
            for pf in &parent_flats {
                let pe = pf.get(path).copied();
                let ch = match (pe, res_e) {
                    (None, Some(_)) => 'A',
                    (Some(_), None) => 'D',
                    (Some((pm, _)), Some((rm, _))) if (pm & 0o170000) != (rm & 0o170000) => 'T',
                    _ => 'M',
                };
                buf.push(ch as u8);
            }
            buf.push(sep as u8);
            buf.extend_from_slice(fmt_path(path, opts).as_bytes());
            buf.push(eol as u8);
        }
        write_line_prefixed(out, &opts.line_prefix, &buf)?;
    }

    if show_patch {
        if show_raw || opts.name_only || opts.name_status {
            write_line_prefixed(out, &opts.line_prefix, b"\n")?;
        }
        let extra = DiffExtra::default();
        let diff_opts = opts.to_diff_options(None);
        let mut buf = Vec::new();

        for path in &interesting {
            let res_e = res_flat.get(path).copied();
            let res_bytes = res_e
                .and_then(|(m, id)| extra.read_payload(Some(odb), Some(m), Some(&id)))
                .unwrap_or_default();
            let mut parent_bytes: Vec<Vec<u8>> = Vec::with_capacity(num_p);
            let mut any_binary = !opts.text && is_binary_blob(&res_bytes);
            for pf in &parent_flats {
                let pb = pf
                    .get(path)
                    .and_then(|&(m, id)| extra.read_payload(Some(odb), Some(m), Some(&id)))
                    .unwrap_or_default();
                if !opts.text && is_binary_blob(&pb) {
                    any_binary = true;
                }
                parent_bytes.push(pb);
            }

            let disp = quote_path(path, opts.quote_non_ascii);
            let header_tag = if dense { "diff --cc" } else { "diff --combined" };
            buf.extend_from_slice(format!("{} {}\n", header_tag, disp).as_bytes());

            let parent_hexes: Vec<String> = parent_flats
                .iter()
                .map(|pf| {
                    let pid = pf.get(path).map(|&(_, id)| id);
                    format_oid_for_diff(pid.as_ref(), Some(odb), Some(repo.config()), opts, false)
                })
                .collect();
            let res_hex = format_oid_for_diff(
                res_e.map(|(_, id)| id).as_ref(),
                Some(odb),
                Some(repo.config()),
                opts,
                false,
            );
            buf.extend_from_slice(
                format!("index {}..{}\n", parent_hexes.join(","), res_hex).as_bytes(),
            );

            // Mode header if parent/result modes differ.
            let res_m = res_e.map_or(0, |(m, _)| m);
            let parent_modes: Vec<u32> = parent_flats
                .iter()
                .map(|pf| pf.get(path).map_or(0, |&(m, _)| m))
                .collect();
            if parent_modes.iter().any(|&m| m != res_m) {
                let pm_strs: Vec<String> =
                    parent_modes.iter().map(|m| format!("{:06o}", m)).collect();
                buf.extend_from_slice(
                    format!("mode {}..{:06o}\n", pm_strs.join(","), res_m).as_bytes(),
                );
            }

            if any_binary {
                buf.extend_from_slice(b"Binary files differ\n");
                continue;
            }

            let left_hdr = if parent_flats.iter().all(|pf| !pf.contains_key(path)) {
                "/dev/null".to_string()
            } else {
                fmt_header_prefixed_path(&opts.src_prefix, path, opts)
            };
            let right_hdr = if res_e.is_none() {
                "/dev/null".to_string()
            } else {
                fmt_header_prefixed_path(&opts.dst_prefix, path, opts)
            };
            buf.extend_from_slice(format!("--- {}\n+++ {}\n", left_hdr, right_hdr).as_bytes());

            // Build combined diff lines against all parents.
            emit_combined_file_hunks(
                &mut buf,
                &parent_bytes,
                &res_bytes,
                opts,
                &diff_opts,
                dense,
            )?;
        }
        write_line_prefixed(out, &opts.line_prefix, &buf)?;
    }

    Ok(true)
}

/// Builds combined multi-parent `@@@ ... @@@` hunks aligning `res_bytes` against each parent.
fn emit_combined_file_hunks(
    out: &mut Vec<u8>,
    parent_bytes: &[Vec<u8>],
    res_bytes: &[u8],
    cli_opts: &DiffCliOpts,
    diff_opts: &DiffOptions,
    dense: bool,
) -> Result<(), CliError> {
    let num_p = parent_bytes.len();
    let res_lines = split_raw_lines(res_bytes);
    let rlen = res_lines.len();

    // For each parent p, compute which result lines were added relative to p, and which parent
    // lines were deleted immediately before each result line slot `0..=rlen`.
    let mut added_vs_p: Vec<Vec<bool>> = vec![vec![false; rlen]; num_p];
    let mut lost_before: Vec<Vec<Vec<Vec<u8>>>> = vec![vec![Vec::new(); rlen + 1]; num_p];
    let mut parent_lens: Vec<usize> = Vec::with_capacity(num_p);

    let mut zero_ctx = diff_opts.clone();
    zero_ctx.context = 0;
    zero_ctx.inter_hunk_context = 0;

    for (pi, pb) in parent_bytes.iter().enumerate() {
        let plines = split_raw_lines(pb);
        parent_lens.push(plines.len());
        let hunks = compute_blob_hunks(pb, res_bytes, cli_opts, &zero_ctx)?;
        for h in hunks {
            let mut slot = if h.new_count == 0 {
                h.new_start
            } else {
                h.new_start - 1
            };
            let mut pending_dels = Vec::new();
            for l in h.lines {
                match l.kind {
                    LineKind::Removed => {
                        pending_dels.push(l.content);
                    }
                    LineKind::Added => {
                        if !pending_dels.is_empty() {
                            lost_before[pi][slot.min(rlen)].append(&mut pending_dels);
                        }
                        if slot < rlen {
                            added_vs_p[pi][slot] = true;
                        }
                        slot += 1;
                    }
                    LineKind::Context => {
                        if !pending_dels.is_empty() {
                            lost_before[pi][slot.min(rlen)].append(&mut pending_dels);
                        }
                        slot += 1;
                    }
                }
            }
            if !pending_dels.is_empty() {
                lost_before[pi][slot.min(rlen)].append(&mut pending_dels);
            }
        }
    }

    // Build combined line stream: `(prefix_chars, content, is_change, is_interesting_for_cc)`.
    let mut combined: Vec<(Vec<u8>, Vec<u8>, bool, bool)> = Vec::new();
    for slot in 0..=rlen {
        for pi in 0..num_p {
            for del_line in &lost_before[pi][slot] {
                let mut pfx = vec![b' '; num_p];
                pfx[pi] = b'-';
                combined.push((pfx, del_line.clone(), true, true));
            }
        }
        if slot < rlen {
            let mut pfx = vec![b' '; num_p];
            let mut any_add = false;
            for pi in 0..num_p {
                if added_vs_p[pi][slot] {
                    pfx[pi] = b'+';
                    any_add = true;
                }
            }
            combined.push((pfx, res_lines[slot].0.to_vec(), any_add, any_add));
        }
    }

    if !combined.iter().any(|&(_, _, chg, _)| chg) {
        return Ok(());
    }

    // Group changed lines into hunks with `cli_opts.context` context lines.
    let ctx = cli_opts.context;
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < combined.len() {
        if !combined[i].2 {
            i += 1;
            continue;
        }
        let start = i.saturating_sub(ctx);
        let mut end = (i + 1 + ctx).min(combined.len());
        i += 1;
        while i < combined.len() {
            if combined[i].2 {
                let next_start = i.saturating_sub(ctx);
                if next_start <= end {
                    end = (i + 1 + ctx).min(combined.len());
                    i += 1;
                    continue;
                }
                break;
            }
            i += 1;
        }
        ranges.push((start, end));
    }

    let at_marks = "@".repeat(num_p + 1);
    for (rs, re) in ranges {
        // In `--cc` (dense) mode, skip hunks where only one parent had changes (not a true merge
        // interaction) ONLY if there are >1 parents and one parent's column is all spaces AND the
        // other parent's changes were all taken verbatim? Actually in Git `--cc`, a hunk is shown
        // if the file itself differs from all parents AND the hunk touches lines; skipping single-
        // parent hunks happens when all changes in the hunk come from a single parent column with
        // no interaction — let's check: in our probe above (`git diff-tree --cc HEAD` on `m.txt`
        // with br1 changing line 4 and br2 changing line 2), Git SHOWED both `- 2 / + 2b` and
        // ` -4 / +4a` in the same hunk! So when `dense`, we only suppress a hunk if it has zero
        // changes in `num_p >= 2` when all lines are context.
        let _ = dense;

        // Compute parent line counts and result line counts covered by `[rs..re]`.
        let mut p_starts = vec![0usize; num_p];
        let mut p_counts = vec![0usize; num_p];
        let mut r_start = 0usize;
        let mut r_count = 0usize;

        for (idx, (pfx, _, _, _)) in combined.iter().enumerate() {
            let in_range = idx >= rs && idx < re;
            let is_res_line = !pfx.contains(&b'-');
            if is_res_line {
                if idx < rs {
                    r_start += 1;
                } else if in_range {
                    r_count += 1;
                }
            }
            for pi in 0..num_p {
                let in_parent = pfx[pi] == b'-' || (is_res_line && pfx[pi] == b' ');
                if in_parent {
                    if idx < rs {
                        p_starts[pi] += 1;
                    } else if in_range {
                        p_counts[pi] += 1;
                    }
                }
            }
        }

        out.extend_from_slice(at_marks.as_bytes());
        for pi in 0..num_p {
            let st = if p_counts[pi] == 0 {
                p_starts[pi]
            } else {
                p_starts[pi] + 1
            };
            if p_counts[pi] == 1 {
                out.extend_from_slice(format!(" -{}", st).as_bytes());
            } else {
                out.extend_from_slice(format!(" -{},{}", st, p_counts[pi]).as_bytes());
            }
        }
        let rst = if r_count == 0 { r_start } else { r_start + 1 };
        if r_count == 1 {
            out.extend_from_slice(format!(" +{} {}\n", rst, at_marks).as_bytes());
        } else {
            out.extend_from_slice(format!(" +{},{} {}\n", rst, r_count, at_marks).as_bytes());
        }

        for (pfx, content, _, _) in &combined[rs..re] {
            out.extend_from_slice(pfx);
            out.extend_from_slice(content);
            out.push(b'\n');
        }
    }

    Ok(())
}

/// Renders a `--remerge-diff` for a 2-parent merge commit by re-running `ort` merge on its
/// parents via `rgit_merge_rebase::merge_commits` and diffing the remerged tree against the
/// commit's actual tree.
fn render_remerge_diff(
    repo: &Repo,
    parents: &[ObjectId],
    commit_tree: &ObjectId,
    pathspec: Option<DiffPathspec<'_>>,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<bool, CliError> {
    if parents.len() != 2 {
        return Ok(false);
    }
    let mopts = MergeOptions {
        allow_unrelated: true,
        ..MergeOptions::default()
    };
    let merged = merge_commits(repo.odb(), &parents[0], &parents[1], &mopts)?;
    let Some(remerged_tree) = merged.tree else {
        return Ok(false);
    };
    render_tree_diff_ps(repo, Some(&remerged_tree), Some(commit_tree), pathspec, opts, out)
}

/// Renders a tree-to-tree diff into `out`, returning `Ok(true)` if any difference was found.
///
/// Never opens `.git/index` or reads any worktree file (0 worktree bytes read).
pub fn render_tree_diff(
    repo: &Repo,
    old_tree: Option<&ObjectId>,
    new_tree: Option<&ObjectId>,
    pathspec: Option<&Pathspec>,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<bool, CliError> {
    render_tree_diff_ps(
        repo,
        old_tree,
        new_tree,
        pathspec.map(DiffPathspec::Lib),
        opts,
        out,
    )
}

fn render_tree_diff_ps(
    repo: &Repo,
    old_tree: Option<&ObjectId>,
    new_tree: Option<&ObjectId>,
    pathspec: Option<DiffPathspec<'_>>,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<bool, CliError> {
    let mut effective = opts.clone();
    // Tree-to-tree rendering defaults to recursive unless explicitly running non-recursive diff-tree.
    if !effective.plumbing {
        effective.recursive = true;
    }
    let need_hunks = effective.needs_hunks(!effective.plumbing);

    let (files, extra) = collect_tree_diff(
        repo,
        old_tree,
        new_tree,
        pathspec,
        &effective,
        need_hunks,
    )?;

    render_diff_files_internal(
        &files,
        Some(repo.odb()),
        Some(repo.config()),
        &extra,
        &effective,
        !effective.plumbing,
        out,
    )
}

fn peel_commit_tree_lenient(odb: &Odb, id: &ObjectId) -> Result<ObjectId, CliError> {
    match peel_to_tree(odb, id) {
        Ok(t) => Ok(t),
        Err(err) => {
            if let Ok(Some(obj)) = odb.read(id) {
                if obj.kind() == ObjectKind::Commit {
                    if let Some(tree) = crate::cmd::pretty::LenientCommit::parse(obj.data()).tree {
                        return Ok(tree);
                    }
                }
            }
            Err(err)
        }
    }
}

/// Renders a commit diff (against its parent(s)) into `out`, returning `Ok(true)` if any
/// difference was found.
///
/// Handles single-parent commits, root commits (`--root`), and merge commits (`-m`, `-c`, `--cc`,
/// `--first-parent`, `--remerge-diff`). Never touches `.git/index` or the worktree.
pub fn render_commit_diff(
    repo: &Repo,
    commit_id: &ObjectId,
    pathspec: Option<&Pathspec>,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<bool, CliError> {
    render_commit_diff_ps(repo, commit_id, pathspec.map(DiffPathspec::Lib), opts, out)
}

fn render_commit_diff_ps(
    repo: &Repo,
    commit_id: &ObjectId,
    pathspec: Option<DiffPathspec<'_>>,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<bool, CliError> {
    let odb = repo.odb();
    let obj = odb
        .read(commit_id)?
        .ok_or_else(|| CliError::fatal(format!("unable to read commit {}", commit_id)))?;
    if obj.kind() != ObjectKind::Commit {
        return Err(CliError::fatal(format!("object {} is not a commit", commit_id)));
    }
    let (commit_tree, parents): (ObjectId, Vec<ObjectId>) = match Commit::parse(obj.data()) {
        Ok(commit) => (*commit.tree(), commit.parents().to_vec()),
        Err(err) => {
            let lc = crate::cmd::pretty::LenientCommit::parse(obj.data());
            let tree = lc.tree.ok_or_else(|| CliError::from(err))?;
            (tree, lc.parents)
        }
    };

    if parents.is_empty() {
        if !opts.root {
            return Ok(false);
        }
        return render_tree_diff_ps(repo, None, Some(&commit_tree), pathspec, opts, out);
    }

    if parents.len() == 1 {
        let p_tree = peel_commit_tree_lenient(odb, &parents[0])?;
        return render_tree_diff_ps(repo, Some(&p_tree), Some(&commit_tree), pathspec, opts, out);
    }

    // Merge commit (2+ parents).
    if opts.remerge_diff == Some(true) {
        return render_remerge_diff(repo, &parents, &commit_tree, pathspec, opts, out);
    }

    match opts.first_parent_or_combined.as_deref() {
        Some("first-parent") => {
            let p_tree = peel_commit_tree_lenient(odb, &parents[0])?;
            render_tree_diff_ps(repo, Some(&p_tree), Some(&commit_tree), pathspec, opts, out)
        }
        Some("m") => {
            let mut any = false;
            for p in &parents {
                let p_tree = peel_commit_tree_lenient(odb, p)?;
                if render_tree_diff_ps(repo, Some(&p_tree), Some(&commit_tree), pathspec, opts, out)? {
                    any = true;
                }
            }
            Ok(any)
        }
        Some("c") => {
            let mut p_trees = Vec::with_capacity(parents.len());
            for p in &parents {
                p_trees.push(peel_commit_tree_lenient(odb, p)?);
            }
            render_combined_diff(repo, &p_trees, &commit_tree, pathspec, opts, false, out)
        }
        Some("cc") => {
            let mut p_trees = Vec::with_capacity(parents.len());
            for p in &parents {
                p_trees.push(peel_commit_tree_lenient(odb, p)?);
            }
            render_combined_diff(repo, &p_trees, &commit_tree, pathspec, opts, true, out)
        }
        _ => Ok(false),
    }
}

// ---------------------------------------------------------------------------
// Output sink helper (`--output=<file>` or stdout)
// ---------------------------------------------------------------------------

fn with_output_sink<F>(opts: &DiffCliOpts, f: F) -> Result<bool, CliError>
where
    F: FnOnce(&mut dyn Write) -> Result<bool, CliError>,
{
    if let Some(ref path) = opts.output_file {
        let mut file = fs::File::create(path).map_err(|e| {
            CliError::fatal(format!("could not open '{}' for writing: {}", path, e))
        })?;
        let res = f(&mut file)?;
        file.flush()?;
        Ok(res)
    } else {
        let stdout = io::stdout();
        let mut handle = io::BufWriter::new(stdout.lock());
        let res = f(&mut handle)?;
        handle.flush()?;
        Ok(res)
    }
}

/// Splits `rem` on the first `--` into `(before_dd, after_dd, had_dd)`.
fn split_at_double_dash(rem: &[String]) -> (&[String], &[String], bool) {
    if let Some(pos) = rem.iter().position(|a| a == "--") {
        (&rem[..pos], &rem[pos + 1..], true)
    } else {
        (rem, &[], false)
    }
}

/// Resolves the effective relative prefix when `--relative` (without explicit `=dir`) was given.
fn finalize_relative_opt(opts: &mut DiffCliOpts, repo_prefix: &str) {
    if let Some(None) = opts.relative {
        let clean = repo_prefix.trim_start_matches('/').to_string();
        if clean.is_empty() {
            opts.relative = None;
        } else {
            opts.relative = Some(Some(clean));
        }
    }
}

fn run_diff_no_index(
    global: &GlobalOpts,
    opts: DiffCliOpts,
    paths: &[String],
    preloaded_config: Option<&Config>,
    chdirs_applied: bool,
) -> Result<i32, CliError> {
    let (files, extra, opts, loaded_config) =
        collect_no_index_diff(global, opts, paths, preloaded_config, chdirs_applied)?;
    let config_ref = preloaded_config.or(loaded_config.as_ref());
    let has_diff = with_output_sink(&opts, |out| {
        render_diff_files_internal(&files, None, config_ref, &extra, &opts, true, out)
    })?;
    Ok(if has_diff && opts.exit_code { 1 } else { 0 })
}

fn run_blob_diff(
    repo: &Repo,
    b1: BlobSpec,
    b2: BlobSpec,
    opts: &DiffCliOpts,
) -> Result<i32, CliError> {
    let (files, extra) = collect_blob_diff(repo, b1, b2, opts)?;
    let has_diff = with_output_sink(opts, |out| {
        render_diff_files_internal(
            &files,
            Some(repo.odb()),
            Some(repo.config()),
            &extra,
            opts,
            true,
            out,
        )
    })?;
    Ok(if has_diff && opts.exit_code { 1 } else { 0 })
}

// ---------------------------------------------------------------------------
// `git diff` (porcelain)
// ---------------------------------------------------------------------------

fn resolve_head_tree(repo: &Repo) -> Result<Option<ObjectId>, CliError> {
    match repo.refs().read_head()? {
        Head::Attached { id, .. } | Head::Detached { id } => {
            Ok(Some(peel_to_tree(repo.odb(), &id)?))
        }
        Head::Unborn { .. } => Ok(None),
    }
}

fn resolve_head_commit(repo: &Repo) -> Result<Option<ObjectId>, CliError> {
    match repo.refs().read_head()? {
        Head::Attached { id, .. } | Head::Detached { id } => {
            Ok(Some(peel_to_commit(repo.odb(), &id)?))
        }
        Head::Unborn { .. } => Ok(None),
    }
}

fn run_diff(global: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let (mut opts, rem) = parse_diff_cli_opts(args)?;
    crate::cmd::line_log::validate_pickaxe_opts(&opts)?;
    let (before_dd, after_dd, had_dd) = split_at_double_dash(&rem);

    // Explicit `--no-index` (works even outside any repository).
    if opts.no_index {
        let mut paths: Vec<String> = before_dd.to_vec();
        paths.extend_from_slice(after_dd);
        return run_diff_no_index(global, opts, &paths, None, false);
    }

    // Attempt repository discovery; if outside a repo and 2 paths given, fall back to `--no-index`.
    let repo = match Repo::discover_optional(global)? {
        Some(r) => r,
        None => {
            let mut paths: Vec<String> = before_dd.to_vec();
            paths.extend_from_slice(after_dd);
            if paths.len() == 2 {
                opts.no_index = true;
                return run_diff_no_index(global, opts, &paths, None, true);
            }
            return Err(CliError::fatal(
                "not a git repository (or any of the parent directories): .git",
            ));
        }
    };

    // Implicit `--no-index` inside a repository: when 2 non-revision path arguments are passed
    // without `--` and at least one path is outside the worktree (or `-`), switch to `--no-index`
    // BEFORE reading `.git/index`!
    if !had_dd && !opts.cached && before_dd.len() == 2 && after_dd.is_empty() {
        let a = &before_dd[0];
        let b = &before_dd[1];
        if split_diff_range(a).is_none()
            && resolve_rev(&repo, a).is_err()
            && resolve_rev(&repo, b).is_err()
        {
            if let Ok(wt) = repo.work_tree() {
                let cwd = repo.cwd();
                let a_out = a == "-" || path_is_outside_worktree(cwd, wt, a);
                let b_out = b == "-" || path_is_outside_worktree(cwd, wt, b);
                if a_out || b_out {
                    opts.no_index = true;
                    return run_diff_no_index(global, opts, before_dd, Some(repo.config()), true);
                }
            }
        }
    }

    opts.apply_config(repo.config(), true)?;
    opts.recursive = true;
    finalize_relative_opt(&mut opts, repo.prefix());

    // Handle single `A..B` or `A...B` range expression in `before_dd[0]`.
    if !before_dd.is_empty() && !opts.cached {
        if let Some((l_str, r_str, symmetric)) = split_diff_range(&before_dd[0]) {
            let l_expr = if l_str.is_empty() { "HEAD" } else { l_str };
            let r_expr = if r_str.is_empty() { "HEAD" } else { r_str };

            // Check if both endpoints are blobs (`HEAD:one..HEAD:two`).
            if !symmetric {
                if let (Some(b1), Some(b2)) = (
                    resolve_blob_spec(&repo, l_expr)?,
                    resolve_blob_spec(&repo, r_expr)?,
                ) {
                    return run_blob_diff(&repo, b1, b2, &opts);
                }
            }

            let mut path_args: Vec<String> = before_dd[1..].to_vec();
            path_args.extend_from_slice(after_dd);
            let ps = make_cli_pathspec(global, &repo, &path_args)?;

            let l_oid = resolve_rev(&repo, l_expr)?;
            let r_oid = resolve_rev(&repo, r_expr)?;

            let (old_tree, new_tree) = if symmetric {
                let lc = peel_to_commit(repo.odb(), &l_oid)?;
                let rc = peel_to_commit(repo.odb(), &r_oid)?;
                let mb = merge_base(repo.odb(), &lc, &rc)?.ok_or_else(|| {
                    CliError::fatal(format!(
                        "{}: no merge base",
                        before_dd[0]
                    ))
                })?;
                (
                    peel_to_tree(repo.odb(), &mb)?,
                    peel_to_tree(repo.odb(), &rc)?,
                )
            } else {
                (
                    peel_to_tree(repo.odb(), &l_oid)?,
                    peel_to_tree(repo.odb(), &r_oid)?,
                )
            };

            // Tree-to-tree diff: NEVER opens `.git/index` or touches worktree!
            let has_diff = with_output_sink(&opts, |out| {
                render_tree_diff_ps(
                    &repo,
                    Some(&old_tree),
                    Some(&new_tree),
                    ps.as_ref().map(DiffPathspec::Cli),
                    &opts,
                    out,
                )
            })?;
            return Ok(if has_diff && opts.exit_code { 1 } else { 0 });
        }
    }

    // Separate revision arguments from pathspec arguments before `--`.
    // Crucial: try resolving revisions via ODB/refs FIRST so tree-to-tree diffs NEVER open
    // `.git/index` or stat/read any worktree files!
    let (rev_exprs, path_args) = classify_diff_args(&repo, global, before_dd, after_dd, had_dd);

    // Handle blob-vs-blob and blob-vs-worktree-file (`git diff <blob1> <blob2>`, `git diff HEAD:a b`).
    if rev_exprs.len() == 2 && path_args.is_empty() && !opts.cached {
        if let (Some(b1), Some(b2)) = (
            resolve_blob_spec(&repo, &rev_exprs[0])?,
            resolve_blob_spec(&repo, &rev_exprs[1])?,
        ) {
            return run_blob_diff(&repo, b1, b2, &opts);
        }
    }
    if rev_exprs.len() == 1 && path_args.len() == 1 && !had_dd && !opts.cached {
        if let Some(b1) = resolve_blob_spec(&repo, &rev_exprs[0])? {
            let file_path = &path_args[0];
            if let Some((mode, data)) = read_no_index_single(file_path)? {
                let id = hash_object(ObjectKind::Blob, &data);
                let b2 = BlobSpec {
                    display_path: file_path.as_bytes().to_vec(),
                    mode,
                    id,
                    data,
                    has_path: true,
                };
                return run_blob_diff(&repo, b1, b2, &opts);
            }
        }
    }

    let ps = make_cli_pathspec(global, &repo, &path_args)?;
    let ps_ref = ps.as_ref().map(DiffPathspec::Cli);

    // Case 1: `--cached` / `--staged` -> tree vs index (never touches worktree).
    if opts.cached {
        opts.apply_mnemonic_prefix(repo.config(), "c", "i");
        let tree_id = if opts.merge_base {
            let rev = rev_exprs.first().map(String::as_str).unwrap_or("HEAD");
            let a = peel_to_commit(repo.odb(), &resolve_rev(&repo, rev)?)?;
            let head = resolve_head_commit(&repo)?.ok_or_else(|| {
                CliError::fatal("HEAD does not point to a valid commit")
            })?;
            let mb = merge_base(repo.odb(), &a, &head)?.ok_or_else(|| {
                CliError::fatal("no merge base")
            })?;
            Some(peel_to_tree(repo.odb(), &mb)?)
        } else if let Some(rev) = rev_exprs.first() {
            let oid = resolve_rev(&repo, rev)?;
            Some(peel_to_tree(repo.odb(), &oid)?)
        } else {
            resolve_head_tree(&repo)?
        };
        let index = repo.index()?;
        let need_hunks = opts.needs_hunks(true);
        let (files, extra) =
            collect_tree_to_index_diff(&repo, tree_id.as_ref(), &index, ps_ref, &opts, need_hunks)?;
        let has_diff = with_output_sink(&opts, |out| {
            render_diff_files_internal(
                &files,
                Some(repo.odb()),
                Some(repo.config()),
                &extra,
                &opts,
                true,
                out,
            )
        })?;
        return Ok(if has_diff && opts.exit_code { 1 } else { 0 });
    }

    // Case 2: 2 revisions -> tree-to-tree diff (ZERO index open, ZERO worktree reads!).
    if rev_exprs.len() == 2 {
        let oid1 = resolve_rev(&repo, &rev_exprs[0])?;
        let oid2 = resolve_rev(&repo, &rev_exprs[1])?;
        let (old_tree, new_tree) = if opts.merge_base {
            let c1 = peel_to_commit(repo.odb(), &oid1)?;
            let c2 = peel_to_commit(repo.odb(), &oid2)?;
            let mb = merge_base(repo.odb(), &c1, &c2)?
                .ok_or_else(|| CliError::fatal("no merge base"))?;
            (
                peel_to_tree(repo.odb(), &mb)?,
                peel_to_tree(repo.odb(), &c2)?,
            )
        } else {
            (
                peel_to_tree(repo.odb(), &oid1)?,
                peel_to_tree(repo.odb(), &oid2)?,
            )
        };
        let has_diff = with_output_sink(&opts, |out| {
            render_tree_diff_ps(&repo, Some(&old_tree), Some(&new_tree), ps_ref, &opts, out)
        })?;
        return Ok(if has_diff && opts.exit_code { 1 } else { 0 });
    }

    // Case 3: 3+ revisions -> combined diff of `rev_exprs[0]` against `rev_exprs[1..]`.
    if rev_exprs.len() >= 3 {
        let res_tree = peel_to_tree(repo.odb(), &resolve_rev(&repo, &rev_exprs[0])?)?;
        let mut p_trees = Vec::with_capacity(rev_exprs.len() - 1);
        for r in &rev_exprs[1..] {
            p_trees.push(peel_to_tree(repo.odb(), &resolve_rev(&repo, r)?)?);
        }
        let dense = opts.first_parent_or_combined.as_deref() != Some("c");
        let has_diff = with_output_sink(&opts, |out| {
            render_combined_diff(&repo, &p_trees, &res_tree, ps_ref, &opts, dense, out)
        })?;
        return Ok(if has_diff && opts.exit_code { 1 } else { 0 });
    }

    // Case 4: 1 revision -> tree-to-worktree diff.
    if rev_exprs.len() == 1 {
        opts.apply_mnemonic_prefix(repo.config(), "c", "w");
        let oid = resolve_rev(&repo, &rev_exprs[0])?;
        let tree_id = if opts.merge_base {
            let c1 = peel_to_commit(repo.odb(), &oid)?;
            let head = resolve_head_commit(&repo)?
                .ok_or_else(|| CliError::fatal("HEAD does not point to a valid commit"))?;
            let mb = merge_base(repo.odb(), &c1, &head)?
                .ok_or_else(|| CliError::fatal("no merge base"))?;
            peel_to_tree(repo.odb(), &mb)?
        } else {
            peel_to_tree(repo.odb(), &oid)?
        };
        let index = repo.index()?;
        let need_hunks = opts.needs_hunks(true);
        let (files, extra) = collect_tree_to_worktree_diff(
            &repo,
            Some(&tree_id),
            &index,
            ps_ref,
            &opts,
            need_hunks,
        )?;
        let has_diff = with_output_sink(&opts, |out| {
            render_diff_files_internal(
                &files,
                Some(repo.odb()),
                Some(repo.config()),
                &extra,
                &opts,
                true,
                out,
            )
        })?;
        return Ok(if has_diff && opts.exit_code { 1 } else { 0 });
    }

    // Case 5: 0 revisions -> index-to-worktree diff.
    opts.apply_mnemonic_prefix(repo.config(), "i", "w");
    let index = repo.index()?;
    let (show_patch, _) = opts.effective_formats(true);
    let need_hunks = opts.needs_hunks(true);
    let (files, mut extra) =
        collect_index_to_worktree_diff(&repo, &index, ps_ref, &opts, need_hunks)?;
    // Porcelain `git diff` renders combined `--cc` diffs for unmerged index entries that have
    // both stage 2 (ours) and stage 3 (theirs) plus a working tree file (`t2030.5`).
    if show_patch && opts.stage_filter.is_none() {
        if let Ok(wt) = repo.work_tree() {
            let dense = opts.first_parent_or_combined.as_deref() != Some("c");
            let header_tag = if dense { "diff --cc" } else { "diff --combined" };
            let default_diff_opts = opts.to_diff_options(None);
            for f in &files {
                if f.status != DiffStatus::Unmerged {
                    continue;
                }
                let p = f
                    .old_path
                    .as_deref()
                    .or(f.new_path.as_deref())
                    .unwrap_or(b"");
                let (Some(e2), Some(e3)) = (index.get(p, 2), index.get(p, 3)) else {
                    continue;
                };
                let wt_path = wt.join(String::from_utf8_lossy(p).as_ref());
                let Ok(wt_bytes) = fs::read(&wt_path) else {
                    continue;
                };
                let Ok(Some(o2)) = repo.odb().read(e2.id()) else {
                    continue;
                };
                let Ok(Some(o3)) = repo.odb().read(e3.id()) else {
                    continue;
                };
                let b2 = o2.data().to_vec();
                let b3 = o3.data().to_vec();
                let disp = quote_path(p, opts.quote_non_ascii);
                let mut cc_buf = Vec::new();
                cc_buf.extend_from_slice(format!("{} {}\n", header_tag, disp).as_bytes());
                let h2 = format_oid_for_diff(Some(e2.id()), Some(repo.odb()), Some(repo.config()), &opts, false);
                let h3 = format_oid_for_diff(Some(e3.id()), Some(repo.odb()), Some(repo.config()), &opts, false);
                let hz = format_oid_for_diff(None, Some(repo.odb()), Some(repo.config()), &opts, false);
                cc_buf.extend_from_slice(format!("index {},{}..{}\n", h2, h3, hz).as_bytes());
                if is_binary_blob(&b2) || is_binary_blob(&b3) || is_binary_blob(&wt_bytes) {
                    cc_buf.extend_from_slice(b"Binary files differ\n");
                } else {
                    let left_hdr = fmt_header_prefixed_path(&opts.src_prefix, p, &opts);
                    let right_hdr = fmt_header_prefixed_path(&opts.dst_prefix, p, &opts);
                    cc_buf.extend_from_slice(
                        format!("--- {}\n+++ {}\n", left_hdr, right_hdr).as_bytes(),
                    );
                    emit_combined_file_hunks(
                        &mut cc_buf,
                        &[b2, b3],
                        &wt_bytes,
                        &opts,
                        &default_diff_opts,
                        dense,
                    )?;
                }
                extra.unmerged_combined.insert(p.to_vec(), cc_buf);
            }
        }
    }
    let has_diff = with_output_sink(&opts, |out| {
        render_diff_files_internal(
            &files,
            Some(repo.odb()),
            Some(repo.config()),
            &extra,
            &opts,
            true,
            out,
        )
    })?;
    Ok(if has_diff && opts.exit_code { 1 } else { 0 })
}

// ---------------------------------------------------------------------------
// `git diff-tree` (plumbing)
// ---------------------------------------------------------------------------

fn format_diff_tree_commit_header(
    repo: &Repo,
    commit_id: &ObjectId,
    opts: &DiffCliOpts,
) -> Result<String, CliError> {
    if opts.no_commit_id && opts.pretty.is_none() {
        return Ok(String::new());
    }
    if let Some(ref fmt) = opts.pretty {
        let obj = repo
            .odb()
            .read(commit_id)?
            .ok_or_else(|| CliError::fatal(format!("unable to read commit {}", commit_id)))?;
        let commit = Commit::parse(obj.data())?;
        let po = PrettyOptions {
            abbrev: opts.abbrev.unwrap_or(7),
            ..PrettyOptions::default()
        };
        let rendered = format_commit(&commit, fmt, &po, Some(commit_id))?;
        let mut header = rendered;
        if !header.ends_with('\n') {
            header.push('\n');
        }
        return Ok(header);
    }
    let hex = if opts.abbrev.is_some() && !opts.no_abbrev {
        abbrev_oid(repo.odb(), repo.config(), commit_id, opts.abbrev)
    } else {
        commit_id.to_hex()
    };
    Ok(format!("{}\n", hex))
}

fn emit_diff_tree_entry(
    repo: &Repo,
    tree_specs: &[String],
    ps: Option<DiffPathspec<'_>>,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<bool, CliError> {
    if tree_specs.is_empty() {
        return Ok(false);
    }
    let odb = repo.odb();

    if tree_specs.len() == 1 {
        let oid = resolve_rev(repo, &tree_specs[0])?;
        let obj = odb
            .read(&oid)?
            .ok_or_else(|| CliError::fatal(format!("unable to read object {}", oid)))?;
        if obj.kind() != ObjectKind::Commit {
            // Single non-commit tree-ish: nothing to diff against.
            return Ok(false);
        }
        let mut diff_buf = Vec::new();
        let has_diff = render_commit_diff_ps(repo, &oid, ps, opts, &mut diff_buf)?;
        if has_diff || opts.always {
            let header = format_diff_tree_commit_header(repo, &oid, opts)?;
            if !header.is_empty() {
                write_line_prefixed(out, &opts.line_prefix, header.as_bytes())?;
            }
            if !opts.quiet && !diff_buf.is_empty() {
                out.write_all(&diff_buf)?;
            }
        }
        return Ok(has_diff);
    }

    if tree_specs.len() == 2 {
        let o1 = resolve_rev(repo, &tree_specs[0])?;
        let o2 = resolve_rev(repo, &tree_specs[1])?;
        if opts.stdin {
            let k1 = odb.read(&o1)?.map(|o| o.kind());
            if k1 == Some(ObjectKind::Commit) {
                // `<commit> <parent>` on stdin: diff parent -> commit with commit header.
                let t_parent = peel_to_tree(odb, &o2)?;
                let t_child = peel_to_tree(odb, &o1)?;
                let mut diff_buf = Vec::new();
                let has_diff = render_tree_diff_ps(
                    repo,
                    Some(&t_parent),
                    Some(&t_child),
                    ps,
                    opts,
                    &mut diff_buf,
                )?;
                if has_diff || opts.always {
                    let header = format_diff_tree_commit_header(repo, &o1, opts)?;
                    if !header.is_empty() {
                        write_line_prefixed(out, &opts.line_prefix, header.as_bytes())?;
                    }
                    if !opts.quiet && !diff_buf.is_empty() {
                        out.write_all(&diff_buf)?;
                    }
                }
                return Ok(has_diff);
            }
            // `<tree1> <tree2>` on stdin: print `<tree1> <tree2>\n` header before diff!
            let t1 = peel_to_tree(odb, &o1)?;
            let t2 = peel_to_tree(odb, &o2)?;
            let mut diff_buf = Vec::new();
            let has_diff = render_tree_diff_ps(repo, Some(&t1), Some(&t2), ps, opts, &mut diff_buf)?;
            if has_diff || opts.always {
                let hdr = format!("{} {}\n", o1.to_hex(), o2.to_hex());
                write_line_prefixed(out, &opts.line_prefix, hdr.as_bytes())?;
                if !opts.quiet && !diff_buf.is_empty() {
                    out.write_all(&diff_buf)?;
                }
            }
            return Ok(has_diff);
        }
        let t1 = peel_to_tree(odb, &o1)?;
        let t2 = peel_to_tree(odb, &o2)?;
        return render_tree_diff_ps(repo, Some(&t1), Some(&t2), ps, opts, out);
    }

    // 3+ specs (e.g. from `--stdin` with `<commit> <p1> <p2>`): combined diff!
    let res_oid = resolve_rev(repo, &tree_specs[0])?;
    let res_tree = peel_to_tree(odb, &res_oid)?;
    let mut p_trees = Vec::with_capacity(tree_specs.len() - 1);
    for s in &tree_specs[1..] {
        p_trees.push(peel_to_tree(odb, &resolve_rev(repo, s)?)?);
    }
    let mut diff_buf = Vec::new();
    let dense = opts.first_parent_or_combined.as_deref() != Some("c");
    let has_diff = render_combined_diff(repo, &p_trees, &res_tree, ps, opts, dense, &mut diff_buf)?;
    if has_diff || opts.always {
        let header = format_diff_tree_commit_header(repo, &res_oid, opts)?;
        if !header.is_empty() {
            write_line_prefixed(out, &opts.line_prefix, header.as_bytes())?;
        }
        if !opts.quiet && !diff_buf.is_empty() {
            out.write_all(&diff_buf)?;
        }
    }
    Ok(has_diff)
}

fn run_diff_tree(global: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let (mut opts, rem) = parse_diff_cli_opts(args)?;
    crate::cmd::line_log::validate_pickaxe_opts(&opts)?;
    let repo = Repo::open(global)?;
    opts.apply_config(repo.config(), false)?;
    finalize_relative_opt(&mut opts, repo.prefix());

    // In `diff-tree`, `-p`/`--stat`/`--numstat`/`--shortstat`/`--summary`/`--dirstat` imply `-r`.
    if opts.patch
        || opts.stat
        || opts.numstat
        || opts.shortstat
        || opts.summary
        || opts.dirstat.is_some()
        || opts.detect_renames.is_some()
        || opts.detect_copies.is_some()
        || opts.break_rewrites.is_some()
    {
        opts.recursive = true;
    }

    let (before_dd, after_dd, had_dd) = split_at_double_dash(&rem);
    let mut tree_specs: Vec<String> = Vec::new();
    let mut path_args: Vec<String> = Vec::new();

    if had_dd {
        tree_specs.extend_from_slice(before_dd);
        path_args.extend_from_slice(after_dd);
    } else if opts.stdin {
        path_args.extend_from_slice(before_dd);
    } else {
        for arg in before_dd {
            if tree_specs.len() < 2 && resolve_rev(&repo, arg).is_ok() {
                tree_specs.push(arg.clone());
            } else {
                path_args.push(arg.clone());
            }
        }
    }

    let ps = make_cli_pathspec(global, &repo, &path_args)?;
    let ps_ref = ps.as_ref().map(DiffPathspec::Cli);

    if opts.stdin {
        let stdin = io::stdin();
        let mut any_diff = false;
        let has_diff = with_output_sink(&opts, |out| {
            for line in stdin.lock().lines() {
                let line = line?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let toks: Vec<String> = trimmed.split_whitespace().map(String::from).collect();
                if emit_diff_tree_entry(&repo, &toks, ps_ref, &opts, out)? {
                    any_diff = true;
                }
            }
            Ok(any_diff)
        })?;
        return Ok(if has_diff && opts.exit_code { 1 } else { 0 });
    }

    if tree_specs.is_empty() {
        return Err(CliError::usage(
            "usage: git diff-tree [--stdin] [-m] [-s] [-v] [--no-commit-id] [--pretty] [-t] [-r] [-c | --cc] [--root] <tree-ish> [<tree-ish>] [<path>...]",
        ));
    }

    let has_diff = with_output_sink(&opts, |out| {
        emit_diff_tree_entry(&repo, &tree_specs, ps_ref, &opts, out)
    })?;
    Ok(if has_diff && opts.exit_code { 1 } else { 0 })
}

// ---------------------------------------------------------------------------
// `git diff-index` (plumbing)
// ---------------------------------------------------------------------------

fn run_diff_index(global: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let (mut opts, rem) = parse_diff_cli_opts(args)?;
    crate::cmd::line_log::validate_pickaxe_opts(&opts)?;
    let repo = Repo::open(global)?;
    opts.apply_config(repo.config(), false)?;
    opts.recursive = true;
    finalize_relative_opt(&mut opts, repo.prefix());

    let (before_dd, after_dd, had_dd) = split_at_double_dash(&rem);
    let tree_expr = before_dd.first().ok_or_else(|| {
        CliError::usage("usage: git diff-index [-m] [--cached] [<common-diff-options>] <tree-ish> [<path>...]")
    })?;

    let mut path_args: Vec<String> = before_dd[1..].to_vec();
    if had_dd {
        path_args.extend_from_slice(after_dd);
    }

    let index = repo.index()?;
    let oid = resolve_rev_with_index(&repo, Some(&index), tree_expr)?;
    let tree_id = peel_to_tree(repo.odb(), &oid)?;
    let ps = make_cli_pathspec(global, &repo, &path_args)?;
    let ps_ref = ps.as_ref().map(DiffPathspec::Cli);

    let need_hunks = opts.needs_hunks(false);

    let (files, extra) = if opts.cached {
        collect_tree_to_index_diff(&repo, Some(&tree_id), &index, ps_ref, &opts, need_hunks)?
    } else {
        collect_tree_to_worktree_diff(&repo, Some(&tree_id), &index, ps_ref, &opts, need_hunks)?
    };

    let has_diff = with_output_sink(&opts, |out| {
        render_diff_files_internal(
            &files,
            Some(repo.odb()),
            Some(repo.config()),
            &extra,
            &opts,
            false,
            out,
        )
    })?;
    Ok(if has_diff && opts.exit_code { 1 } else { 0 })
}

// ---------------------------------------------------------------------------
// `git diff-files` (plumbing)
// ---------------------------------------------------------------------------

fn run_diff_files(global: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let (mut opts, rem) = parse_diff_cli_opts(args)?;
    crate::cmd::line_log::validate_pickaxe_opts(&opts)?;
    let repo = Repo::open(global)?;
    opts.apply_config(repo.config(), false)?;
    opts.recursive = true;
    finalize_relative_opt(&mut opts, repo.prefix());

    let (before_dd, after_dd, had_dd) = split_at_double_dash(&rem);
    let mut path_args: Vec<String> = before_dd.to_vec();
    if had_dd {
        path_args.extend_from_slice(after_dd);
    }

    let index = repo.index()?;
    let ps = make_cli_pathspec(global, &repo, &path_args)?;
    let ps_ref = ps.as_ref().map(DiffPathspec::Cli);

    let need_hunks = opts.needs_hunks(false);

    let (files, extra) =
        collect_index_to_worktree_diff(&repo, &index, ps_ref, &opts, need_hunks)?;

    let has_diff = with_output_sink(&opts, |out| {
        render_diff_files_internal(
            &files,
            Some(repo.odb()),
            Some(repo.config()),
            &extra,
            &opts,
            false,
            out,
        )
    })?;
    Ok(if has_diff && opts.exit_code { 1 } else { 0 })
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Dispatches diff family subcommands (`diff`, `diff-tree`, `diff-index`, `diff-files`).
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "diff" => run_diff(opts, args),
        "diff-tree" => run_diff_tree(opts, args),
        "diff-index" => run_diff_index(opts, args),
        "diff-files" => run_diff_files(opts, args),
        other => Err(CliError::usage(format!("unknown diff command '{}'", other))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::diff_collect::read_worktree_entry;
    use rgit_index_worktree::{EntryFlags, Index, IndexEntry, IndexWriteOptions, StatData};
    use rgit_object::{Signature, Tag, Timestamp};
    use rgit_revwalk_diff::{diff_trees_with_rename_options, DiffAlgorithm, RenameOptions};
    use std::env;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestRepo {
        root: PathBuf,
    }

    impl TestRepo {
        fn new(tag: &str) -> Self {
            let n = TEST_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
            let root = env::temp_dir().join(format!(
                "rgit-cli-diff-test-{}-{}-{}",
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

        fn write_worktree(&self, rel: &str, content: &[u8]) {
            let full = self.root.join(rel);
            if let Some(parent) = full.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(&full, content).unwrap();
        }

        fn write_index_entries(&self, files: &[(&str, u32, &[u8])]) -> ObjectId {
            let odb = self.open_odb();
            let mut idx = Index::new();
            for &(path, mode, content) in files {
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
            tree_id
        }

        fn commit_files(
            &self,
            files: &[(&str, u32, &[u8])],
            parents: Vec<ObjectId>,
            msg: &str,
            branch: Option<&str>,
        ) -> (ObjectId, ObjectId) {
            for &(path, mode, content) in files {
                self.write_worktree(path, content);
                if mode == 0o100755 {
                    let _ = fs::set_permissions(
                        self.root.join(path),
                        fs::Permissions::from_mode(0o755),
                    );
                }
            }
            let tree_id = self.write_index_entries(files);
            let odb = self.open_odb();
            let sig = Signature::new("Test User", "test@example.com", Timestamp::new(1700000000, 0));
            let commit = Commit::new(tree_id, parents, sig.clone(), sig, vec![], msg);
            let commit_id = odb
                .write(ObjectKind::Commit, &commit.serialize())
                .unwrap();
            if let Some(br) = branch {
                let ref_path = self.git_dir().join("refs/heads").join(br);
                if let Some(p) = ref_path.parent() {
                    fs::create_dir_all(p).unwrap();
                }
                fs::write(ref_path, format!("{}\n", commit_id.to_hex())).unwrap();
            }
            (commit_id, tree_id)
        }

        fn create_annotated_tag(&self, name: &str, target: ObjectId) -> ObjectId {
            let odb = self.open_odb();
            let sig = Signature::new("Tagger", "tag@example.com", Timestamp::new(1700000100, 0));
            let tag = Tag::new(target, ObjectKind::Commit, name, Some(sig), format!("tag {}\n", name));
            let tag_id = odb.write(ObjectKind::Tag, &tag.serialize()).unwrap();
            fs::write(
                self.git_dir().join("refs/tags").join(name),
                format!("{}\n", tag_id.to_hex()),
            )
            .unwrap();
            tag_id
        }

        fn run_cmd(&self, cmd: &str, args: &[&str]) -> Result<(i32, String), CliError> {
            let n = TEST_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
            let out_file = env::temp_dir().join(format!(
                "rgit-cli-diff-out-{}-{}.txt",
                std::process::id(),
                n
            ));
            let mut full_args: Vec<String> = vec![format!("--output={}", out_file.display())];
            full_args.extend(args.iter().map(|s| s.to_string()));
            let res = run(&self.global_opts(), cmd, &full_args);
            let text = fs::read_to_string(&out_file).unwrap_or_default();
            let _ = fs::remove_file(&out_file);
            res.map(|code| (code, text))
        }
    }

    impl Drop for TestRepo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parse_diff_cli_opts_covers_all_flags() {
        let args = svec(&[
            "--cached",
            "--no-index",
            "-p",
            "--raw",
            "--stat=100,60,5",
            "--shortstat",
            "--numstat",
            "--dirstat=files,cumulative,5",
            "--summary",
            "--name-only",
            "--name-status",
            "--check",
            "--exit-code",
            "--quiet",
            "-U7",
            "--inter-hunk-context=4",
            "-W",
            "-M75%",
            "-C80%",
            "--find-copies-harder",
            "-B40%/70%",
            "--patience",
            "--anchored=fn main()",
            "-w",
            "-b",
            "--ignore-space-at-eol",
            "--ignore-blank-lines",
            "--ignore-cr-at-eol",
            "--word-diff=porcelain",
            "--binary",
            "--full-index",
            "--abbrev=12",
            "--relative=sub",
            "--src-prefix=old/",
            "--dst-prefix=new/",
            "-R",
            "-z",
            "--diff-filter=AMR",
            "-Sneedle",
            "-Gpattern",
            "-Oorder.txt",
            "-r",
            "-t",
            "--cc",
            "--combined-all-paths",
            "--remerge-diff",
            "--merge-base",
            "--indent-heuristic",
            "--ws-error-highlight=all",
            "--root",
            "--no-commit-id",
            "--always",
            "--stdin",
            "HEAD",
            "--",
            "a.txt",
        ]);
        let (opts, rem) = parse_diff_cli_opts(&args).expect("parse all flags");
        assert!(opts.cached);
        assert!(opts.no_index);
        assert!(opts.patch);
        assert!(opts.raw);
        assert!(opts.stat);
        assert_eq!(opts.stat_opts.width, Some(100));
        assert_eq!(opts.stat_opts.name_width, Some(60));
        assert_eq!(opts.stat_opts.count, Some(5));
        assert!(opts.shortstat);
        assert!(opts.numstat);
        assert!(opts.dirstat.is_some());
        assert!(opts.summary);
        assert!(opts.name_only);
        assert!(opts.name_status);
        assert!(opts.check);
        assert!(opts.exit_code);
        assert!(opts.quiet);
        assert_eq!(opts.context, 7);
        assert_eq!(opts.inter_hunk_context, 4);
        assert!(opts.function_context);
        assert_eq!(opts.detect_renames, Some(75));
        assert_eq!(opts.detect_copies, Some(80));
        assert!(opts.find_copies_harder);
        let br = opts.break_rewrites.expect("break rewrites");
        assert_eq!(br.merge_threshold, 40);
        assert_eq!(br.break_threshold, 70);
        assert_eq!(opts.algorithm, DiffAlgorithm::Patience);
        assert_eq!(opts.anchored, vec!["fn main()".to_string()]);
        assert!(opts.ignore_all_space);
        assert!(opts.ignore_space_change);
        assert!(opts.ignore_space_at_eol);
        assert!(opts.ignore_blank_lines);
        assert!(opts.ignore_cr_at_eol);
        assert_eq!(opts.word_diff, Some(WordDiffMode::Porcelain));
        assert!(opts.binary);
        assert!(opts.full_index);
        assert_eq!(opts.abbrev, Some(12));
        assert_eq!(opts.relative, Some(Some("sub".to_string())));
        assert_eq!(opts.src_prefix, "old/");
        assert_eq!(opts.dst_prefix, "new/");
        assert!(opts.reverse);
        assert!(opts.nul_terminated);
        assert_eq!(opts.diff_filter.as_deref(), Some("AMR"));
        assert_eq!(opts.pickaxe_s.as_deref(), Some("needle"));
        assert_eq!(opts.pickaxe_g.as_deref(), Some("pattern"));
        assert_eq!(opts.order_file.as_deref(), Some("order.txt"));
        assert!(opts.recursive);
        assert!(opts.show_trees);
        assert_eq!(opts.first_parent_or_combined.as_deref(), Some("cc"));
        assert!(opts.combined_all_paths);
        assert_eq!(opts.remerge_diff, Some(true));
        assert!(opts.merge_base);
        assert!(opts.indent_heuristic);
        assert_eq!(opts.ws_error_highlight.as_deref(), Some("all"));
        assert!(opts.root);
        assert!(opts.no_commit_id);
        assert!(opts.always);
        assert!(opts.stdin);
        assert_eq!(rem, svec(&["HEAD", "--", "a.txt"]));

        // Verify alternative algorithms and --no-patch / --no-prefix / --no-abbrev / --staged
        let (o2, _) = parse_diff_cli_opts(&svec(&[
            "--staged",
            "-s",
            "--no-prefix",
            "--no-abbrev",
            "--histogram",
        ]))
        .unwrap();
        assert!(o2.cached);
        assert!(o2.no_patch);
        assert_eq!(o2.src_prefix, "");
        assert_eq!(o2.dst_prefix, "");
        assert!(o2.no_abbrev);
        assert_eq!(o2.algorithm, DiffAlgorithm::Histogram);

        let (o3, _) = parse_diff_cli_opts(&svec(&["--diff-algorithm=minimal"])).unwrap();
        assert_eq!(o3.algorithm, DiffAlgorithm::Minimal);
        let (o4, _) = parse_diff_cli_opts(&svec(&["--diff-algorithm=myers"])).unwrap();
        assert_eq!(o4.algorithm, DiffAlgorithm::Myers);

        // Reject unknown option
        assert!(parse_diff_cli_opts(&svec(&["--totally-bogus-diff-flag"])).is_err());

        // Verify invalid config values are rejected
        let cfg = Config::parse("[diff]\n\tinterHunkContext = -1\n").unwrap();
        let mut o5 = DiffCliOpts::default();
        assert!(o5.apply_config(&cfg, true).is_err());
    }

    #[test]
    fn diff_worktree_cached_formats_and_exit_codes() {
        let repo = TestRepo::new("worktree_cached");
        let _ = repo.commit_files(
            &[
                ("a.txt", 0o100644, b"line1\nline2\nline3\n"),
                ("b.txt", 0o100644, b"keep\n"),
            ],
            vec![],
            "initial\n",
            Some("main"),
        );

        // Clean repo: --exit-code and --quiet return 0 with empty output
        let (code, out) = repo.run_cmd("diff", &["--exit-code"]).unwrap();
        assert_eq!(code, 0);
        assert!(out.is_empty());
        let (code, out) = repo.run_cmd("diff", &["--quiet"]).unwrap();
        assert_eq!(code, 0);
        assert!(out.is_empty());

        // Modify worktree only
        repo.write_worktree("a.txt", b"line1\nLINE2\nline3\nline4\n");
        let (code, out) = repo.run_cmd("diff", &["--exit-code"]).unwrap();
        assert_eq!(code, 1);
        assert!(out.contains("diff --git a/a.txt b/a.txt"));
        assert!(out.contains("-line2\n+LINE2\n"));
        assert!(out.contains("+line4\n"));

        // --quiet returns 1 with empty output
        let (code, out) = repo.run_cmd("diff", &["--quiet"]).unwrap();
        assert_eq!(code, 1);
        assert!(out.is_empty());

        // Format flags: --stat, --shortstat, --numstat, --name-only, --name-status, --raw, -s, -z
        let (_, stat_out) = repo.run_cmd("diff", &["--stat"]).unwrap();
        assert!(stat_out.contains("a.txt | 3 ++-"));
        let (_, short_out) = repo.run_cmd("diff", &["--shortstat"]).unwrap();
        assert_eq!(short_out.trim(), "1 file changed, 2 insertions(+), 1 deletion(-)");
        let (_, num_out) = repo.run_cmd("diff", &["--numstat"]).unwrap();
        assert_eq!(num_out, "2\t1\ta.txt\n");
        let (_, no_out) = repo.run_cmd("diff", &["--name-only"]).unwrap();
        assert_eq!(no_out, "a.txt\n");
        let (_, ns_out) = repo.run_cmd("diff", &["--name-status"]).unwrap();
        assert_eq!(ns_out, "M\ta.txt\n");
        let (_, raw_out) = repo.run_cmd("diff", &["--raw"]).unwrap();
        assert!(raw_out.starts_with(":100644 100644 "));
        assert!(raw_out.ends_with(" M\ta.txt\n"));
        let (_, nopatch_out) = repo.run_cmd("diff", &["-s"]).unwrap();
        assert!(nopatch_out.is_empty());
        let (_, z_out) = repo.run_cmd("diff", &["--name-only", "-z"]).unwrap();
        assert_eq!(z_out, "a.txt\0");

        // --no-prefix, --src-prefix, --dst-prefix, --full-index, -R
        let (_, np_out) = repo.run_cmd("diff", &["--no-prefix"]).unwrap();
        assert!(np_out.contains("diff --git a.txt a.txt"));
        let (_, sp_out) = repo
            .run_cmd("diff", &["--src-prefix=SRC/", "--dst-prefix=DST/"])
            .unwrap();
        assert!(sp_out.contains("diff --git SRC/a.txt DST/a.txt"));
        let (_, rev_out) = repo.run_cmd("diff", &["-R"]).unwrap();
        assert!(rev_out.contains("-LINE2\n+line2\n"));
        assert!(rev_out.contains("-line4\n"));

        // Stage change into index and verify --cached / --staged
        repo.write_index_entries(&[
            ("a.txt", 0o100644, b"line1\nLINE2\nline3\nline4\n"),
            ("b.txt", 0o100644, b"keep\n"),
            ("c.txt", 0o100755, b"#!/bin/sh\necho hi\n"),
        ]);
        let (_, cached_out) = repo.run_cmd("diff", &["--cached", "--name-status"]).unwrap();
        assert_eq!(cached_out, "M\ta.txt\nA\tc.txt\n");
        let (_, summary_out) = repo.run_cmd("diff", &["--staged", "--summary"]).unwrap();
        assert!(summary_out.contains("create mode 100755 c.txt"));
        let (_, full_idx) = repo.run_cmd("diff", &["--cached", "--full-index", "--", "a.txt"]).unwrap();
        assert!(full_idx.contains("index "));
        let idx_line = full_idx.lines().find(|l| l.starts_with("index ")).unwrap();
        let hashes = idx_line.split_whitespace().nth(1).unwrap();
        let (h1, h2) = hashes.split_once("..").unwrap();
        assert_eq!(h1.len(), 40);
        assert_eq!(h2.len(), 40);
    }

    #[test]
    fn diff_symmetric_range_merge_base_and_algorithms() {
        let repo = TestRepo::new("ranges_algos");
        let (base_id, _) = repo.commit_files(
            &[
                ("common.txt", 0o100644, b"alpha\nbeta\ngamma\n"),
                ("shared.txt", 0o100644, b"1\n2\n3\n"),
            ],
            vec![],
            "base\n",
            Some("main"),
        );
        let (left_id, _) = repo.commit_files(
            &[
                ("common.txt", 0o100644, b"alpha\nbeta-left\ngamma\n"),
                ("shared.txt", 0o100644, b"1\n2\n3\n"),
                ("left.txt", 0o100644, b"from left\n"),
            ],
            vec![base_id],
            "left\n",
            Some("left"),
        );
        let (right_id, _) = repo.commit_files(
            &[
                ("common.txt", 0o100644, b"alpha\nbeta\ngamma\n"),
                ("shared.txt", 0o100644, b"1\n2\n3-right\n"),
                ("right.txt", 0o100644, b"from right\n"),
            ],
            vec![base_id],
            "right\n",
            Some("right"),
        );

        // Symmetric range left...right diffs merge-base(left, right) against right
        let (_, sym_out) = repo
            .run_cmd("diff", &["--name-status", &format!("{}...{}", left_id.to_hex(), right_id.to_hex())])
            .unwrap();
        assert_eq!(sym_out, "A\tright.txt\nM\tshared.txt\n");

        // --merge-base left right produces identical merge-base-to-right diff
        let (_, mb_out) = repo
            .run_cmd("diff", &["--merge-base", "--name-status", "left", "right"])
            .unwrap();
        assert_eq!(mb_out, sym_out);

        // Two-dot range left..right diffs left tree directly against right tree
        let (_, dot2_out) = repo
            .run_cmd("diff", &["--name-status", "left..right"])
            .unwrap();
        assert!(dot2_out.contains("M\tcommon.txt"));
        assert!(dot2_out.contains("D\tleft.txt"));
        assert!(dot2_out.contains("A\tright.txt"));
        assert!(dot2_out.contains("M\tshared.txt"));

        // Verify all diff algorithms and --anchored produce valid patches
        for algo_flag in &["--myers", "--patience", "--histogram", "--minimal"] {
            let (_, patch) = repo
                .run_cmd("diff", &[algo_flag, "--anchored=alpha", "left", "right", "--", "common.txt"])
                .unwrap();
            assert!(patch.contains("-beta-left\n+beta\n"), "failed for {}", algo_flag);
        }
    }

    #[test]
    fn diff_renames_copies_break_pickaxe_orderfile_and_filter() {
        let repo = TestRepo::new("rename_pickaxe_order");
        let original = b"line01\nline02\nline03\nline04\nline05\nline06\nline07\nline08\nline09\nline10\n";
        let renamed_mod = b"line01\nline02\nline03\nline04\nline05\nline06\nline07\nline08\nline09\nline10-mod\n";
        let copy_src = b"copy01\ncopy02\ncopy03\ncopy04\ncopy05\ncopy06\ncopy07\ncopy08\ncopy09\ncopy10\n";
        let (c1, _) = repo.commit_files(
            &[
                ("a_old.txt", 0o100644, original),
                ("b_keep.txt", 0o100644, copy_src),
                ("z_rewrite.txt", 0o100644, b"old1\nold2\nold3\nold4\nold5\n"),
            ],
            vec![],
            "c1\n",
            Some("main"),
        );
        let (c2, _) = repo.commit_files(
            &[
                ("a_new.txt", 0o100644, renamed_mod),
                ("b_keep.txt", 0o100644, copy_src),
                ("b_copy.txt", 0o100644, copy_src),
                ("z_rewrite.txt", 0o100644, b"completely\ndifferent\ncontents\nwith\nNEEDLE_TOKEN\n"),
            ],
            vec![c1],
            "c2\n",
            Some("main"),
        );

        let h1 = c1.to_hex();
        let h2 = c2.to_hex();

        // -M detects rename a_old.txt -> a_new.txt
        let (_, m_out) = repo.run_cmd("diff", &["-M", "--name-status", &h1, &h2]).unwrap();
        assert!(m_out.contains("R") && m_out.contains("a_old.txt\ta_new.txt"));

        // -C --find-copies-harder detects copy b_keep.txt -> b_copy.txt
        let (_, c_out) = repo
            .run_cmd("diff", &["-C", "--find-copies-harder", "--name-status", &h1, &h2])
            .unwrap();
        assert!(c_out.contains("C100\tb_keep.txt\tb_copy.txt"), "got: {}", c_out);

        // -B breaks complete rewrite in z_rewrite.txt
        let (_, b_out) = repo.run_cmd("diff", &["-B", "--raw", &h1, &h2]).unwrap();
        assert!(b_out.contains("z_rewrite.txt"));

        // --diff-filter=A shows only added files (with --no-renames)
        let (_, df_out) = repo
            .run_cmd("diff", &["--no-renames", "--diff-filter=A", "--name-only", &h1, &h2])
            .unwrap();
        assert_eq!(df_out, "a_new.txt\nb_copy.txt\n");

        // -S and -G pickaxe filtering
        let (_, s_out) = repo
            .run_cmd("diff", &["-SNEEDLE_TOKEN", "--name-only", &h1, &h2])
            .unwrap();
        assert_eq!(s_out, "z_rewrite.txt\n");
        let (_, g_out) = repo
            .run_cmd("diff", &["-Gline10-mod", "--name-only", &h1, &h2])
            .unwrap();
        assert_eq!(g_out, "a_new.txt\n");

        // -O orderfile puts z_rewrite.txt before a_new.txt
        let order_path = repo.root.join("orderfile.txt");
        fs::write(&order_path, "z_*\na_*\n").unwrap();
        let (_, o_out) = repo
            .run_cmd(
                "diff",
                &[
                    "--no-renames",
                    &format!("-O{}", order_path.display()),
                    "--name-only",
                    &h1,
                    &h2,
                ],
            )
            .unwrap();
        let lines: Vec<&str> = o_out.lines().collect();
        assert_eq!(lines[0], "z_rewrite.txt");
        assert!(lines.iter().position(|&l| l == "z_rewrite.txt") < lines.iter().position(|&l| l == "a_new.txt"));
    }

    #[test]
    fn diff_word_diff_binary_whitespace_check_and_dirstat() {
        let repo = TestRepo::new("word_bin_check");
        let (c1, _) = repo.commit_files(
            &[
                ("sub/words.txt", 0o100644, b"the quick brown fox\n"),
                ("sub/bin.dat", 0o100644, &[0, 1, 2, 3, 4]),
                ("ws.txt", 0o100644, b"hello world\n\nfoo\n"),
            ],
            vec![],
            "v1\n",
            Some("main"),
        );
        let (c2, _) = repo.commit_files(
            &[
                ("sub/words.txt", 0o100644, b"the slow brown fox\n"),
                ("sub/bin.dat", 0o100644, &[0, 1, 9, 3, 4, 5]),
                ("ws.txt", 0o100644, b"hello   world  \n\n\nfoo\r\n"),
            ],
            vec![c1],
            "v2\n",
            Some("main"),
        );

        let h1 = c1.to_hex();
        let h2 = c2.to_hex();

        // --word-diff=plain and --word-diff=porcelain
        let (_, wd_plain) = repo
            .run_cmd("diff", &["--word-diff=plain", &h1, &h2, "--", "sub/words.txt"])
            .unwrap();
        assert!(wd_plain.contains("[-quick-]{+slow+}"), "got: {}", wd_plain);
        let (_, wd_porc) = repo
            .run_cmd("diff", &["--word-diff=porcelain", &h1, &h2, "--", "sub/words.txt"])
            .unwrap();
        assert!(wd_porc.contains("-quick\n+slow\n"), "got: {}", wd_porc);

        // --binary emits GIT binary patch
        let (_, bin_out) = repo
            .run_cmd("diff", &["--binary", &h1, &h2, "--", "sub/bin.dat"])
            .unwrap();
        assert!(bin_out.contains("GIT binary patch"), "got: {}", bin_out);

        // Whitespace ignoring flags (-w, -b, --ignore-space-at-eol, --ignore-blank-lines, --ignore-cr-at-eol)
        let (_, w_out) = repo
            .run_cmd("diff", &["-w", "--ignore-blank-lines", &h1, &h2, "--", "ws.txt"])
            .unwrap();
        assert!(w_out.is_empty(), "expected empty with -w --ignore-blank-lines, got: {}", w_out);

        // --check detects trailing whitespace and exits with code 2
        repo.write_worktree("ws.txt", b"hello world   \n\nfoo\n\n");
        let check_err = repo.run_cmd("diff", &["--check"]).unwrap_err();
        assert_eq!(check_err.code, 2);

        // --dirstat reports sub/
        let (_, ds_out) = repo.run_cmd("diff", &["--dirstat=files", &h1, &h2]).unwrap();
        assert!(ds_out.contains("sub/"), "got: {}", ds_out);

        // --relative=sub strips sub/ prefix and filters out ws.txt
        let (_, rel_out) = repo
            .run_cmd("diff", &["--relative=sub", "--name-only", &h1, &h2])
            .unwrap();
        assert_eq!(rel_out, "bin.dat\nwords.txt\n");
    }

    #[test]
    fn diff_no_index_files_and_directories() {
        let n = TEST_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
        let tmp = env::temp_dir().join(format!("rgit-diff-no-index-{}-{}", std::process::id(), n));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("d1")).unwrap();
        fs::create_dir_all(tmp.join("d2")).unwrap();
        let f1 = tmp.join("d1/hello.txt");
        let f2 = tmp.join("d2/hello.txt");
        fs::write(&f1, "one\ntwo\n").unwrap();
        fs::write(&f2, "one\nTHREE\n").unwrap();
        fs::write(tmp.join("d2/extra.txt"), "added\n").unwrap();

        let out_file = tmp.join("out.diff");
        let opts = GlobalOpts::default();

        // Explicit --no-index file vs file returns exit code 1 when different
        let code = run(
            &opts,
            "diff",
            &[
                format!("--output={}", out_file.display()),
                "--no-index".into(),
                f1.display().to_string(),
                f2.display().to_string(),
            ],
        )
        .unwrap();
        assert_eq!(code, 1);
        let patch = fs::read_to_string(&out_file).unwrap();
        assert!(patch.contains("-two\n+THREE\n"), "got: {}", patch);

        // Identical files return exit code 0
        let code_eq = run(
            &opts,
            "diff",
            &[
                format!("--output={}", out_file.display()),
                "--no-index".into(),
                f1.display().to_string(),
                f1.display().to_string(),
            ],
        )
        .unwrap();
        assert_eq!(code_eq, 0);

        // Directory vs directory recursive diff
        let code_dir = run(
            &opts,
            "diff",
            &[
                format!("--output={}", out_file.display()),
                "--no-index".into(),
                "--name-status".into(),
                tmp.join("d1").display().to_string(),
                tmp.join("d2").display().to_string(),
            ],
        )
        .unwrap();
        assert_eq!(code_dir, 1);
        let dir_out = fs::read_to_string(&out_file).unwrap();
        assert!(dir_out.contains("extra.txt"));
        assert!(dir_out.contains("hello.txt"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn diff_tree_non_recursive_recursive_root_and_combined_merge() {
        let repo = TestRepo::new("diff_tree");
        let (root_c, _) = repo.commit_files(
            &[
                ("top.txt", 0o100644, b"a\nb\nc\n"),
                ("dir/nested.txt", 0o100644, b"n1\n"),
            ],
            vec![],
            "root\n",
            Some("main"),
        );
        let (c_left, _) = repo.commit_files(
            &[
                ("top.txt", 0o100644, b"a-left\nb\nc\n"),
                ("dir/nested.txt", 0o100644, b"n1\n"),
            ],
            vec![root_c],
            "left\n",
            Some("left"),
        );
        let (c_right, _) = repo.commit_files(
            &[
                ("top.txt", 0o100644, b"a\nb\nc-right\n"),
                ("dir/nested.txt", 0o100644, b"n2\n"),
            ],
            vec![root_c],
            "right\n",
            Some("right"),
        );
        let (c_merge, _) = repo.commit_files(
            &[
                ("top.txt", 0o100644, b"a-left\nb-evil\nc-right\n"),
                ("dir/nested.txt", 0o100644, b"n2\n"),
            ],
            vec![c_left, c_right],
            "merge\n",
            Some("main"),
        );

        // Non-recursive default shows `dir` as tree 040000
        let (_, non_rec) = repo
            .run_cmd("diff-tree", &[&root_c.to_hex(), &c_right.to_hex()])
            .unwrap();
        assert!(non_rec.contains("040000 040000 ") && non_rec.contains("\tdir\n"), "got: {}", non_rec);
        assert!(!non_rec.contains("dir/nested.txt"));

        // -r recurses into dir/nested.txt, -t includes both dir and dir/nested.txt
        let (_, rec) = repo
            .run_cmd("diff-tree", &["-r", &root_c.to_hex(), &c_right.to_hex()])
            .unwrap();
        assert!(rec.contains("dir/nested.txt"));
        assert!(!rec.contains("\tdir\n"));

        let (_, with_t) = repo
            .run_cmd("diff-tree", &["-t", &root_c.to_hex(), &c_right.to_hex()])
            .unwrap();
        assert!(with_t.contains("\tdir\n") && with_t.contains("dir/nested.txt"));

        // Root commit with --root and --no-commit-id
        let (_, root_empty) = repo.run_cmd("diff-tree", &[&root_c.to_hex()]).unwrap();
        assert!(root_empty.is_empty());
        let (_, root_always) = repo
            .run_cmd("diff-tree", &["--always", &root_c.to_hex()])
            .unwrap();
        assert_eq!(root_always.trim(), root_c.to_hex());
        let (_, root_shown) = repo
            .run_cmd("diff-tree", &["--root", "--no-commit-id", "-r", "--name-only", &root_c.to_hex()])
            .unwrap();
        assert_eq!(root_shown, "dir/nested.txt\ntop.txt\n");

        // Merge commit with -c (raw & -p), --cc -p --combined-all-paths, and --remerge-diff -p
        let (_, comb_raw) = repo
            .run_cmd("diff-tree", &["-c", "--no-commit-id", &c_merge.to_hex()])
            .unwrap();
        assert!(comb_raw.starts_with("::100644 100644 100644 "), "got: {}", comb_raw);
        assert!(comb_raw.ends_with(" MM\ttop.txt\n"), "got: {}", comb_raw);

        let (_, comb_c) = repo
            .run_cmd("diff-tree", &["-c", "-p", "--no-commit-id", &c_merge.to_hex()])
            .unwrap();
        assert!(comb_c.contains("diff --combined top.txt"), "got: {}", comb_c);
        assert!(comb_c.contains("++b-evil"), "got: {}", comb_c);

        let (_, comb_cc) = repo
            .run_cmd(
                "diff-tree",
                &["--cc", "-p", "--combined-all-paths", "--no-commit-id", &c_merge.to_hex()],
            )
            .unwrap();
        assert!(comb_cc.contains("diff --cc top.txt"), "got: {}", comb_cc);
        assert!(comb_cc.contains("++b-evil"), "got: {}", comb_cc);

        let (_, remerge) = repo
            .run_cmd("diff-tree", &["--remerge-diff", "-p", "--no-commit-id", &c_merge.to_hex()])
            .unwrap();
        assert!(remerge.contains("+b-evil"), "got: {}", remerge);
    }

    #[test]
    fn diff_index_and_diff_files_including_unmerged_stages() {
        let repo = TestRepo::new("diff_index_files");
        let (c1, _) = repo.commit_files(
            &[
                ("a.txt", 0o100644, b"v1\n"),
                ("b.txt", 0o100644, b"keep\n"),
            ],
            vec![],
            "c1\n",
            Some("main"),
        );

        // Modify worktree only: diff-index --cached is clean, diff-index without --cached sees M
        repo.write_worktree("a.txt", b"v2-wt\n");
        let (_, di_cached) = repo.run_cmd("diff-index", &["--cached", &c1.to_hex()]).unwrap();
        assert!(di_cached.is_empty());
        let (code, di_wt) = repo
            .run_cmd("diff-index", &["--exit-code", &c1.to_hex()])
            .unwrap();
        assert_eq!(code, 1);
        assert!(di_wt.contains(" M\ta.txt\n"));

        // diff-files sees modified worktree; -q ignores deleted files when -q is set
        let (_, df_out) = repo.run_cmd("diff-files", &[]).unwrap();
        assert!(df_out.contains(" M\ta.txt\n"));
        fs::remove_file(repo.root.join("b.txt")).unwrap();
        let (_, df_del) = repo.run_cmd("diff-files", &[]).unwrap();
        assert!(df_del.contains(" D\tb.txt\n"));
        let (_, df_q) = repo.run_cmd("diff-files", &["-q"]).unwrap();
        assert!(!df_q.contains(" D\tb.txt\n"), "got: {}", df_q);

        // Unmerged index stages (1, 2, 3) for diff-files -0 / -1 / -2 / -3
        let odb = repo.open_odb();
        let b1 = odb.write(ObjectKind::Blob, b"base\n").unwrap();
        let b2 = odb.write(ObjectKind::Blob, b"ours\n").unwrap();
        let b3 = odb.write(ObjectKind::Blob, b"theirs\n").unwrap();
        repo.write_worktree("conflict.txt", b"merged-wt\n");
        let mut idx = Index::new();
        for (stage, id) in [(1, b1), (2, b2), (3, b3)] {
            idx.insert(IndexEntry::new(
                StatData::default(),
                0o100644,
                id,
                stage,
                b"conflict.txt".as_slice(),
                EntryFlags::default(),
            ));
        }
        idx.write(&repo.git_dir().join("index"), &IndexWriteOptions::default())
            .unwrap();

        let (_, s0) = repo.run_cmd("diff-files", &["-0"]).unwrap();
        assert!(s0.contains(" U\tconflict.txt\n"));
        assert!(!s0.contains(&b1.to_hex()));

        let (_, s1) = repo.run_cmd("diff-files", &["-1"]).unwrap();
        assert!(s1.contains(" U\tconflict.txt\n") && s1.contains(&b1.to_hex()));

        let (_, s2) = repo.run_cmd("diff-files", &["-2"]).unwrap();
        assert!(s2.contains(" U\tconflict.txt\n") && s2.contains(&b2.to_hex()));

        let (_, s3) = repo.run_cmd("diff-files", &["-3"]).unwrap();
        assert!(s3.contains(" U\tconflict.txt\n") && s3.contains(&b3.to_hex()));
    }

    #[test]
    fn reusable_render_hooks_for_cmd_rev() {
        let repo_fixture = TestRepo::new("reusable_hooks");
        let (c1, t1) = repo_fixture.commit_files(
            &[("f.txt", 0o100644, b"hello\nworld\n")],
            vec![],
            "first\n",
            Some("main"),
        );
        let (c2, t2) = repo_fixture.commit_files(
            &[("f.txt", 0o100644, b"hello\nrust\n")],
            vec![c1],
            "second\n",
            Some("main"),
        );

        let repo = Repo::open(&repo_fixture.global_opts()).unwrap();
        let mut opts = DiffCliOpts::default();
        opts.patch = true;

        // render_tree_diff
        let mut buf = Vec::new();
        let has = render_tree_diff(&repo, Some(&t1), Some(&t2), None, &opts, &mut buf).unwrap();
        assert!(has);
        let s = String::from_utf8(buf).unwrap();
        assert!(s.contains("-world\n+rust\n"));

        // render_commit_diff (single parent + root commit with --root)
        let mut buf2 = Vec::new();
        let has2 = render_commit_diff(&repo, &c2, None, &opts, &mut buf2).unwrap();
        assert!(has2);
        assert!(String::from_utf8(buf2).unwrap().contains("-world\n+rust\n"));

        let mut root_opts = DiffCliOpts::default();
        root_opts.root = true;
        root_opts.stat = true;
        let mut buf_root = Vec::new();
        assert!(render_commit_diff(&repo, &c1, None, &root_opts, &mut buf_root).unwrap());
        assert!(String::from_utf8(buf_root).unwrap().contains("f.txt | 2 ++"));

        // render_diff_files directly from DiffFile slice
        let files = diff_trees_with_rename_options(
            repo.odb(),
            Some(&t1),
            Some(&t2),
            &DiffOptions::default(),
            Some(&RenameOptions::default()),
        )
        .unwrap();
        let mut buf3 = Vec::new();
        let mut ns_opts = DiffCliOpts::default();
        ns_opts.name_status = true;
        ns_opts.any_format_explicit = true;
        let has3 = render_diff_files(&files, Some(repo.odb()), Some(repo.config()), &ns_opts, &mut buf3).unwrap();
        assert!(has3);
        assert_eq!(String::from_utf8(buf3).unwrap(), "M\tf.txt\n");
    }

    #[test]
    fn tree_to_tree_shortstat_never_reads_worktree_or_index() {
        let repo = TestRepo::new("zero_worktree_reads");
        let (c1, _) = repo.commit_files(
            &[
                ("a.txt", 0o100644, b"alpha\nbeta\n"),
                ("sub/b.txt", 0o100644, b"one\ntwo\nthree\n"),
            ],
            vec![],
            "v1\n",
            Some("main"),
        );
        repo.create_annotated_tag("v1", c1);

        let (c2, _) = repo.commit_files(
            &[
                ("a.txt", 0o100644, b"alpha\nbeta2\ngamma\n"),
                ("sub/b.txt", 0o100644, b"one\ntwo\n"),
                ("c.txt", 0o100644, b"newfile\n"),
            ],
            vec![c1],
            "v2\n",
            Some("main"),
        );
        repo.create_annotated_tag("v2", c2);

        // Corrupt `.git/index` and chmod 000 all worktree files as canary traps.
        fs::write(repo.git_dir().join("index"), b"CORRUPT").unwrap();
        let canaries = [
            repo.root.join("a.txt"),
            repo.root.join("sub/b.txt"),
            repo.root.join("c.txt"),
        ];
        for p in &canaries {
            fs::set_permissions(p, fs::Permissions::from_mode(0o000)).unwrap();
        }

        let res = repo.run_cmd("diff", &["--shortstat", "v1", "v2"]);

        // Always restore permissions before asserting so Drop cleans up cleanly.
        for p in &canaries {
            let _ = fs::set_permissions(p, fs::Permissions::from_mode(0o644));
        }

        let (code, out) = res.expect("tree-to-tree diff must not read worktree or index");
        assert_eq!(code, 0);
        assert_eq!(
            out.trim(),
            "3 files changed, 3 insertions(+), 2 deletions(-)"
        );
    }

    #[test]
    fn read_worktree_entry_handles_symlink_leading_path_and_nested_git_repo() {
        let repo = TestRepo::new("typechange_worktree_entry");
        let wt = repo.root.clone();

        // 1. Leading component replaced by symlink pointing to directory containing target file.
        fs::create_dir_all(wt.join("xyzzy")).unwrap();
        fs::write(wt.join("xyzzy/bozbar"), b"gnusto\n").unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("xyzzy", wt.join("rezrov")).unwrap();
            let entry = read_worktree_entry(
                &wt,
                &repo.git_dir(),
                b"rezrov/bozbar",
                0o100644,
                true,
            )
            .unwrap();
            assert!(
                entry.is_none(),
                "path beneath symlinked directory must be treated as deleted"
            );
        }

        // 2. Foreign nested git repo with valid HEAD replacing a regular tracked file -> 160000.
        let sub = TestRepo::new("typechange_nested_sub");
        let (sub_head, _) = sub.commit_files(
            &[("yomin", 0o100644, b"")],
            vec![],
            "sub initial\n",
            Some("main"),
        );
        let entry = read_worktree_entry(
            sub.root.parent().unwrap(),
            &repo.git_dir(),
            sub.root.file_name().unwrap().as_encoded_bytes(),
            0o100644,
            true,
        )
        .unwrap()
        .expect("foreign nested repo must report gitlink mode");
        assert_eq!(entry.0, 0o160000);
        assert_eq!(entry.2, Some(sub_head));
    }

    #[test]
    fn break_rewrites_stat_uses_full_delete_and_add_hunk() {
        let repo = TestRepo::new("break_rewrites_stat");
        let mut old_content = String::new();
        for n in 101..=200 {
            old_content.push_str(&format!("{}\n", n));
        }
        let mut new_content = String::new();
        for n in 200..=300 {
            new_content.push_str(&format!("{}\n", n));
        }

        let (c1, _) = repo.commit_files(
            &[("file", 0o100644, old_content.as_bytes())],
            vec![],
            "initial\n",
            Some("main"),
        );
        let (c2, _) = repo.commit_files(
            &[("file", 0o100644, new_content.as_bytes())],
            vec![c1],
            "rewrite\n",
            Some("main"),
        );

        let (code1, stat_normal) = repo
            .run_cmd("diff", &["--stat", &c1.to_hex(), &c2.to_hex()])
            .unwrap();
        let (code2, stat_broken) = repo
            .run_cmd(
                "diff",
                &["--stat", "--break-rewrites", &c1.to_hex(), &c2.to_hex()],
            )
            .unwrap();
        assert_eq!(code1, 0);
        assert_eq!(code2, 0);
        assert_ne!(stat_normal, stat_broken);
        assert!(stat_normal.contains("100 insertions(+), 99 deletions(-)"));
        assert!(stat_broken.contains("101 insertions(+), 100 deletions(-)"));
    }

    #[test]
    fn resolve_blob_spec_index_stages_and_diff() {
        let tr = TestRepo::new("blob_spec_stages");
        let base_bytes = b"1\n2\n3\n4\n5\n6\n7\n8\n";
        let ours_bytes = b"1\n3\n4\n5\n6\n7\n8\n";
        let theirs_bytes = b"1\nT\n3\n4\n5\n6\nS\n8\n";
        let (_c1, _) = tr.commit_files(
            &[("one", 0o100644, base_bytes)],
            vec![],
            "initial\n",
            Some("main"),
        );

        let opts = tr.global_opts();
        let repo = Repo::open(&opts).unwrap();
        let b_oid = repo.odb().write(ObjectKind::Blob, base_bytes).unwrap();
        let o_oid = repo.odb().write(ObjectKind::Blob, ours_bytes).unwrap();
        let t_oid = repo.odb().write(ObjectKind::Blob, theirs_bytes).unwrap();

        let mut idx = Index::new();
        idx.insert(rgit_index_worktree::IndexEntry::new(
            rgit_index_worktree::StatData::default(),
            0o100644,
            b_oid,
            0,
            b"one".to_vec(),
            rgit_index_worktree::EntryFlags::new(),
        ));
        idx.insert(rgit_index_worktree::IndexEntry::new(
            rgit_index_worktree::StatData::default(),
            0o100644,
            b_oid,
            1,
            b"uno".to_vec(),
            rgit_index_worktree::EntryFlags::new(),
        ));
        idx.insert(rgit_index_worktree::IndexEntry::new(
            rgit_index_worktree::StatData::default(),
            0o100644,
            o_oid,
            2,
            b"uno".to_vec(),
            rgit_index_worktree::EntryFlags::new(),
        ));
        idx.insert(rgit_index_worktree::IndexEntry::new(
            rgit_index_worktree::StatData::default(),
            0o100644,
            t_oid,
            3,
            b"uno".to_vec(),
            rgit_index_worktree::EntryFlags::new(),
        ));
        crate::cmd::worktree::write_index(&repo, &mut idx).unwrap();

        let s0 = resolve_blob_spec(&repo, ":one").unwrap().unwrap();
        assert_eq!(s0.data, base_bytes);
        let s1 = resolve_blob_spec(&repo, ":1:uno").unwrap().unwrap();
        assert_eq!(s1.data, base_bytes);
        let s2 = resolve_blob_spec(&repo, ":2:uno").unwrap().unwrap();
        assert_eq!(s2.data, ours_bytes);
        let s3 = resolve_blob_spec(&repo, ":3:uno").unwrap().unwrap();
        assert_eq!(s3.data, theirs_bytes);

        let (code_same, diff_same) = tr
            .run_cmd("diff", &["--exit-code", "main:one", ":1:uno"])
            .unwrap();
        assert_eq!(code_same, 0);
        assert!(diff_same.is_empty());

        let (code_diff, diff_out) = tr
            .run_cmd("diff", &["--exit-code", "main:one", ":3:uno"])
            .unwrap();
        assert_eq!(code_diff, 1);
        assert!(diff_out.contains("-2\n"));
        assert!(diff_out.contains("+T\n"));
        assert!(diff_out.contains("-7\n"));
        assert!(diff_out.contains("+S\n"));
    }
}
