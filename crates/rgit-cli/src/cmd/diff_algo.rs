//! Blob-level diff algorithm adapters for `rgit-cli`.
//!
//! Responsibilities:
//! - Raw line splitting (`split_raw_lines`) and EOL/trailing-space normalization for
//!   `--ignore-space-at-eol` and `--ignore-cr-at-eol`.
//! - Anchored diff (`--anchored=<text>`) via unique-line segmentation and LIS matching.
//! - Non-indent-heuristic change compaction (`compact_changes_no_indent`) for
//!   `--no-indent-heuristic` / `diff.indentHeuristic=false`, mirroring Git's
//!   `xdl_change_compact` without `XDF_INDENT_HEURISTIC`.
//! - `-I<regex>` / `--ignore-matching-lines` region filtering using `diff_userdiff::PosixRegex`
//!   with Git's exact `xdl_mark_ignorable_regex` / `xdl_get_hunk` merging rules.
//! - Unified hunk reconstruction from `(old_changed, new_changed)` masks and `DiffFile`
//!   construction from raw payloads (`build_diff_file_from_payloads`).

use crate::cli_util::CliError;
use crate::cmd::diff_opts::{is_gitlink_mode, DiffCliOpts};
use crate::cmd::diff_userdiff::PosixRegex;
use rgit_object::ObjectId;
use rgit_revwalk_diff::{
    diff_blobs, is_binary_blob, DiffFile, DiffOptions, DiffStatus, Hunk, Line, LineKind,
};
use std::collections::HashMap;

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
fn normalize_line_for_eol_flags(
    line: &[u8],
    ignore_space_at_eol: bool,
    ignore_cr_at_eol: bool,
) -> Vec<u8> {
    let mut end = line.len();
    if ignore_space_at_eol {
        while end > 0 && matches!(line[end - 1], b' ' | b'\t' | b'\r') {
            end -= 1;
        }
    } else if ignore_cr_at_eol && end > 0 && line[end - 1] == b'\r' {
        end -= 1;
    }
    line[..end].to_vec()
}

#[inline]
fn is_xdl_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

/// Builds the canonical line comparison key normalized for `-w`, `-b`, `-i`,
/// `--ignore-space-at-eol`, and `--ignore-cr-at-eol`, matching Git's xdiff rules.
fn canonical_line_key(
    content: &[u8],
    has_nl: bool,
    cli_opts: &DiffCliOpts,
    diff_opts: &DiffOptions,
) -> Vec<u8> {
    let eol_buf;
    let effective_content: &[u8] = if cli_opts.ignore_space_at_eol || cli_opts.ignore_cr_at_eol {
        eol_buf = normalize_line_for_eol_flags(
            content,
            cli_opts.ignore_space_at_eol,
            cli_opts.ignore_cr_at_eol,
        );
        &eol_buf
    } else {
        content
    };

    let mut raw = Vec::with_capacity(effective_content.len() + usize::from(has_nl));
    raw.extend_from_slice(effective_content);
    if has_nl {
        raw.push(b'\n');
    }

    let mut key = Vec::with_capacity(raw.len());
    if diff_opts.ignore_all_space {
        for &b in &raw {
            if !is_xdl_space(b) {
                key.push(if diff_opts.ignore_case {
                    b.to_ascii_lowercase()
                } else {
                    b
                });
            }
        }
    } else if diff_opts.ignore_space_change {
        let mut i = 0;
        let len = raw.len();
        while i < len {
            if is_xdl_space(raw[i]) {
                while i < len && is_xdl_space(raw[i]) {
                    i += 1;
                }
                if i < len {
                    key.push(b' ');
                }
            } else {
                let b = raw[i];
                key.push(if diff_opts.ignore_case {
                    b.to_ascii_lowercase()
                } else {
                    b
                });
                i += 1;
            }
        }
    } else if diff_opts.ignore_case {
        for &b in &raw {
            key.push(b.to_ascii_lowercase());
        }
    } else {
        key = raw;
    }
    key
}

fn is_blank_line_for_ignore(content: &[u8], diff_opts: &DiffOptions) -> bool {
    if diff_opts.ignore_all_space || diff_opts.ignore_space_change {
        content.iter().all(|&b| is_xdl_space(b))
    } else {
        content.is_empty()
    }
}

/// One contiguous group of changed lines in one file, mirrored from Git's `struct xdlgroup`.
#[derive(Clone, Copy)]
struct ChangeGroup {
    start: usize,
    end: usize,
}

impl ChangeGroup {
    fn first(changed: &[bool]) -> Self {
        let mut end = 0;
        while end < changed.len() && changed[end] {
            end += 1;
        }
        ChangeGroup { start: 0, end }
    }

    fn next(&mut self, changed: &[bool]) -> bool {
        if self.end == changed.len() {
            return false;
        }
        self.start = self.end + 1;
        let mut end = self.start;
        while end < changed.len() && changed[end] {
            end += 1;
        }
        self.end = end;
        true
    }

    fn previous(&mut self, changed: &[bool]) -> bool {
        if self.start == 0 {
            return false;
        }
        self.end = self.start - 1;
        let mut start = self.end;
        while start > 0 && changed[start - 1] {
            start -= 1;
        }
        self.start = start;
        true
    }

    fn slide_up(&mut self, ids: &[u32], changed: &mut [bool]) -> bool {
        if self.start > 0 && ids[self.start - 1] == ids[self.end - 1] {
            self.start -= 1;
            self.end -= 1;
            changed[self.start] = true;
            changed[self.end] = false;
            while self.start > 0 && changed[self.start - 1] {
                self.start -= 1;
            }
            true
        } else {
            false
        }
    }

    fn slide_down(&mut self, ids: &[u32], changed: &mut [bool]) -> bool {
        if self.end < ids.len() && ids[self.end] == ids[self.start] {
            changed[self.start] = false;
            changed[self.end] = true;
            self.start += 1;
            self.end += 1;
            while self.end < changed.len() && changed[self.end] {
                self.end += 1;
            }
            true
        } else {
            false
        }
    }
}

/// Runs Git's `xdl_change_compact` without the indent heuristic on one side (`ids`, `changed`)
/// against `other_changed`.
///
/// Pure insertions and deletions slide to and remain at their lowest position, while paired
/// modifications align back to `end_matching_other` (the lowest position where `other_changed`
/// has a non-empty group).
fn compact_changes_no_indent(ids: &[u32], changed: &mut [bool], other_changed: &[bool]) {
    let mut g = ChangeGroup::first(changed);
    let mut go = ChangeGroup::first(other_changed);

    loop {
        if g.end != g.start {
            let mut end_matching_other: Option<usize>;
            let mut earliest_end: usize;

            loop {
                let mut groupsize = g.end - g.start;
                end_matching_other = None;

                while g.slide_up(ids, changed) {
                    go.previous(other_changed);
                    if g.end - g.start != groupsize {
                        groupsize = g.end - g.start;
                    }
                }

                earliest_end = g.end;

                loop {
                    if go.start != go.end {
                        end_matching_other = Some(g.end);
                    }
                    if !g.slide_down(ids, changed) {
                        break;
                    }
                    go.next(other_changed);
                }

                if g.end - g.start == groupsize {
                    break;
                }
            }

            if g.end != earliest_end {
                if let Some(target_end) = end_matching_other {
                    while g.end > target_end {
                        if !g.slide_up(ids, changed) {
                            break;
                        }
                        go.previous(other_changed);
                    }
                }
            }
        }

        if !g.next(changed) {
            break;
        }
        go.next(other_changed);
    }
}

fn build_eol_normalized_blob(
    lines: &[(&[u8], bool)],
    ignore_space_at_eol: bool,
    ignore_cr_at_eol: bool,
) -> Vec<u8> {
    let mut out = Vec::new();
    for (l, has_nl) in lines {
        let nl = normalize_line_for_eol_flags(l, ignore_space_at_eol, ignore_cr_at_eol);
        out.extend_from_slice(&nl);
        if *has_nl {
            out.push(b'\n');
        }
    }
    out
}

fn extract_change_masks_from_hunks(
    old_len: usize,
    new_len: usize,
    hunks: &[Hunk],
) -> (Vec<bool>, Vec<bool>) {
    let mut old_changed = vec![false; old_len];
    let mut new_changed = vec![false; new_len];
    for h in hunks {
        let mut oi = if h.old_count == 0 {
            h.old_start
        } else {
            h.old_start - 1
        };
        let mut ni = if h.new_count == 0 {
            h.new_start
        } else {
            h.new_start - 1
        };
        for l in &h.lines {
            match l.kind {
                LineKind::Context => {
                    oi += 1;
                    ni += 1;
                }
                LineKind::Removed => {
                    if oi < old_changed.len() {
                        old_changed[oi] = true;
                    }
                    oi += 1;
                }
                LineKind::Added => {
                    if ni < new_changed.len() {
                        new_changed[ni] = true;
                    }
                    ni += 1;
                }
            }
        }
    }
    (old_changed, new_changed)
}

fn compile_ignore_regexes(patterns: &[String]) -> Result<Vec<PosixRegex>, CliError> {
    let mut out = Vec::with_capacity(patterns.len());
    for pat in patterns {
        let re = PosixRegex::compile(pat.as_bytes(), true, false).map_err(|e| {
            CliError::usage(format!("invalid regex given to -I: '{}': {}", pat, e))
        })?;
        out.push(re);
    }
    Ok(out)
}

/// Computes hunks between two byte buffers, supporting `--ignore-space-at-eol`,
/// `--ignore-cr-at-eol`, `--anchored=<text>`, `-I<regex>` / `--ignore-matching-lines`,
/// and `--no-indent-heuristic` in addition to `rgit_revwalk_diff::diff_blobs`.
pub(crate) fn compute_blob_hunks(
    old: &[u8],
    new: &[u8],
    cli_opts: &DiffCliOpts,
    diff_opts: &DiffOptions,
) -> Result<Vec<Hunk>, CliError> {
    let has_eol_flags = cli_opts.ignore_space_at_eol || cli_opts.ignore_cr_at_eol;
    let has_ignore_regex = !cli_opts.ignore_matching_lines.is_empty();

    // Fast path: delegate directly to rgit_revwalk_diff::diff_blobs when no extra flags apply.
    if cli_opts.indent_heuristic
        && !has_eol_flags
        && cli_opts.anchored.is_empty()
        && !has_ignore_regex
    {
        return diff_blobs(old, new, diff_opts).map_err(CliError::from);
    }

    // Anchored diff: split both files at unique occurrences of anchored lines and stitch hunks.
    if !cli_opts.anchored.is_empty() {
        return compute_anchored_hunks(old, new, cli_opts, diff_opts);
    }

    if old == new {
        return Ok(Vec::new());
    }
    if !diff_opts.text && (is_binary_blob(old) || is_binary_blob(new)) {
        return Ok(Vec::new());
    }

    let old_lines = split_raw_lines(old);
    let new_lines = split_raw_lines(new);
    let ignore_regexes = compile_ignore_regexes(&cli_opts.ignore_matching_lines)?;

    // Non-indent-heuristic path: obtain `-U0` change masks from `diff_blobs`, run Git's
    // non-indent `xdl_change_compact` on both sides using normalized line equality, and
    // rebuild hunks with original line bytes.
    if !cli_opts.indent_heuristic {
        let mut zero_opts = diff_opts.clone();
        zero_opts.context = 0;
        zero_opts.inter_hunk_context = 0;
        zero_opts.function_context = false;
        zero_opts.ignore_blank_lines = false;

        let zero_hunks = if has_eol_flags {
            let norm_old = build_eol_normalized_blob(
                &old_lines,
                cli_opts.ignore_space_at_eol,
                cli_opts.ignore_cr_at_eol,
            );
            let norm_new = build_eol_normalized_blob(
                &new_lines,
                cli_opts.ignore_space_at_eol,
                cli_opts.ignore_cr_at_eol,
            );
            diff_blobs(&norm_old, &norm_new, &zero_opts)?
        } else {
            diff_blobs(old, new, &zero_opts)?
        };

        if zero_hunks.is_empty() {
            return Ok(Vec::new());
        }

        let (mut old_changed, mut new_changed) =
            extract_change_masks_from_hunks(old_lines.len(), new_lines.len(), &zero_hunks);

        let mut table: HashMap<Vec<u8>, u32> =
            HashMap::with_capacity(old_lines.len() + new_lines.len());
        let mut next_id: u32 = 0;
        let mut old_ids = Vec::with_capacity(old_lines.len());
        for &(content, has_nl) in &old_lines {
            let key = canonical_line_key(content, has_nl, cli_opts, diff_opts);
            let id = *table.entry(key).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
            old_ids.push(id);
        }
        let mut new_ids = Vec::with_capacity(new_lines.len());
        for &(content, has_nl) in &new_lines {
            let key = canonical_line_key(content, has_nl, cli_opts, diff_opts);
            let id = *table.entry(key).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
            new_ids.push(id);
        }

        compact_changes_no_indent(&old_ids, &mut old_changed, &new_changed);
        compact_changes_no_indent(&new_ids, &mut new_changed, &old_changed);

        return Ok(build_hunks_from_change_masks(
            &old_lines,
            &new_lines,
            &old_changed,
            &new_changed,
            diff_opts.context,
            diff_opts.inter_hunk_context,
            diff_opts.ignore_blank_lines,
            &ignore_regexes,
            diff_opts,
        ));
    }

    // `-I<regex>` / `--ignore-matching-lines` with indent heuristic enabled: obtain `-U0`
    // change masks from `diff_blobs` (which already applies indent compaction), then filter
    // regions and rebuild hunks using exact `xdl_get_hunk` rules.
    if has_ignore_regex {
        let mut zero_opts = diff_opts.clone();
        zero_opts.context = 0;
        zero_opts.inter_hunk_context = 0;
        zero_opts.function_context = false;
        zero_opts.ignore_blank_lines = false;

        let zero_hunks = if has_eol_flags {
            let norm_old = build_eol_normalized_blob(
                &old_lines,
                cli_opts.ignore_space_at_eol,
                cli_opts.ignore_cr_at_eol,
            );
            let norm_new = build_eol_normalized_blob(
                &new_lines,
                cli_opts.ignore_space_at_eol,
                cli_opts.ignore_cr_at_eol,
            );
            diff_blobs(&norm_old, &norm_new, &zero_opts)?
        } else {
            diff_blobs(old, new, &zero_opts)?
        };

        if zero_hunks.is_empty() {
            return Ok(Vec::new());
        }

        let (old_changed, new_changed) =
            extract_change_masks_from_hunks(old_lines.len(), new_lines.len(), &zero_hunks);

        return Ok(build_hunks_from_change_masks(
            &old_lines,
            &new_lines,
            &old_changed,
            &new_changed,
            diff_opts.context,
            diff_opts.inter_hunk_context,
            diff_opts.ignore_blank_lines,
            &ignore_regexes,
            diff_opts,
        ));
    }

    // `--ignore-space-at-eol` / `--ignore-cr-at-eol` with indent heuristic enabled: run diff
    // on EOL-normalized copies and map original line bytes back into the resulting hunks.
    let norm_old = build_eol_normalized_blob(
        &old_lines,
        cli_opts.ignore_space_at_eol,
        cli_opts.ignore_cr_at_eol,
    );
    let norm_new = build_eol_normalized_blob(
        &new_lines,
        cli_opts.ignore_space_at_eol,
        cli_opts.ignore_cr_at_eol,
    );

    let mut hunks = diff_blobs(&norm_old, &norm_new, diff_opts)?;
    for h in &mut hunks {
        let mut oi = if h.old_count == 0 {
            h.old_start
        } else {
            h.old_start - 1
        };
        let mut ni = if h.new_count == 0 {
            h.new_start
        } else {
            h.new_start - 1
        };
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
/// `compute_blob_hunks` on each segment, merging adjacent hunks within `context` /
/// `inter_hunk_context`.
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
    let mut seg_cli = cli_opts.clone();
    seg_cli.anchored.clear();
    seg_cli.ignore_matching_lines.clear();
    let mut seg_opts = diff_opts.clone();
    seg_opts.context = 0;
    seg_opts.inter_hunk_context = 0;
    seg_opts.function_context = false;
    seg_opts.ignore_blank_lines = false;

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
        let sub_hunks = compute_blob_hunks(&sub_old, &sub_new, &seg_cli, &seg_opts)?;
        for h in sub_hunks {
            let mut oi = if h.old_count == 0 {
                h.old_start
            } else {
                h.old_start - 1
            };
            let mut ni = if h.new_count == 0 {
                h.new_start
            } else {
                h.new_start - 1
            };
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

    let ignore_regexes = compile_ignore_regexes(&cli_opts.ignore_matching_lines)?;
    Ok(build_hunks_from_change_masks(
        &old_lines,
        &new_lines,
        &old_changed,
        &new_changed,
        diff_opts.context,
        diff_opts.inter_hunk_context,
        diff_opts.ignore_blank_lines,
        &ignore_regexes,
        diff_opts,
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
#[allow(clippy::too_many_arguments)]
fn build_hunks_from_change_masks(
    old_lines: &[(&[u8], bool)],
    new_lines: &[(&[u8], bool)],
    old_changed: &[bool],
    new_changed: &[bool],
    context: usize,
    inter_hunk_context: usize,
    ignore_blank_lines: bool,
    ignore_regexes: &[PosixRegex],
    diff_opts: &DiffOptions,
) -> Vec<Hunk> {
    // Collect maximal change regions `(o_start, o_end, n_start, n_end, is_ignored)`.
    let mut regions: Vec<(usize, usize, usize, usize, bool)> = Vec::new();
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
        let blank_ignored = ignore_blank_lines
            && old_lines[o0..oi]
                .iter()
                .all(|(c, _)| is_blank_line_for_ignore(c, diff_opts))
            && new_lines[n0..ni]
                .iter()
                .all(|(c, _)| is_blank_line_for_ignore(c, diff_opts));
        let regex_ignored = !ignore_regexes.is_empty()
            && old_lines[o0..oi]
                .iter()
                .all(|(c, _)| ignore_regexes.iter().any(|re| re.find(c).is_some()))
            && new_lines[n0..ni]
                .iter()
                .all(|(c, _)| ignore_regexes.iter().any(|re| re.find(c).is_some()));
        regions.push((o0, oi, n0, ni, blank_ignored || regex_ignored));
    }

    if regions.is_empty() {
        return Vec::new();
    }

    // Mark regions that are non-ignored, then propagate inclusion to adjacent ignored regions
    // strictly inside `context` (matching Git's `xdl_get_hunk`).
    let mut included: Vec<bool> = regions.iter().map(|r| !r.4).collect();
    if !included.iter().any(|&inc| inc) {
        return Vec::new();
    }
    for i in 1..regions.len() {
        if included[i - 1] && !included[i] && regions[i].0 - regions[i - 1].1 < context {
            included[i] = true;
        }
    }
    for i in (0..regions.len().saturating_sub(1)).rev() {
        if included[i + 1] && !included[i] && regions[i + 1].0 - regions[i].1 < context {
            included[i] = true;
        }
    }

    // Group included regions separated by `max(old_gap, new_gap) <= 2 * context + inter_hunk_context`.
    let merge_gap = context.saturating_mul(2).saturating_add(inter_hunk_context);
    let mut groups: Vec<(usize, usize)> = Vec::new();
    let mut cur_group: Option<(usize, usize)> = None;
    for (i, &inc) in included.iter().enumerate() {
        if !inc {
            continue;
        }
        match cur_group {
            None => cur_group = Some((i, i)),
            Some((gs, ge)) => {
                let old_gap = regions[i].0 - regions[ge].1;
                let new_gap = regions[i].2 - regions[ge].3;
                if old_gap.max(new_gap) <= merge_gap {
                    cur_group = Some((gs, i));
                } else {
                    groups.push((gs, ge));
                    cur_group = Some((i, i));
                }
            }
        }
    }
    if let Some(g) = cur_group {
        groups.push(g);
    }

    let mut hunks = Vec::new();
    for (gs, ge) in groups {
        let first = regions[gs];
        let last = regions[ge];
        let o_begin = first.0.saturating_sub(context);
        let n_begin = first.2.saturating_sub(context);
        let o_end = (last.1 + context).min(old_lines.len());
        let n_end = (last.3 + context).min(new_lines.len());

        let mut lines = Vec::new();
        let mut co = o_begin;
        let mut cn = n_begin;
        for &(ro0, ro1, rn0, rn1, _) in &regions[gs..=ge] {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indent_heuristic_toggle_matches_t4061_spaces_and_functions() {
        let old_spaces = b"1\n2\na\n\nb\n3\n4\n";
        let new_spaces = b"1\n2\na\n\nb\na\n\nb\n3\n4\n";

        let mut cli = DiffCliOpts::default();
        let diff_opts = cli.to_diff_options(None);

        cli.indent_heuristic = true;
        let compacted = compute_blob_hunks(old_spaces, new_spaces, &cli, &diff_opts).unwrap();
        assert_eq!(compacted.len(), 1);
        assert_eq!(
            (
                compacted[0].old_start,
                compacted[0].old_count,
                compacted[0].new_start,
                compacted[0].new_count
            ),
            (2, 6, 2, 9)
        );
        let added_compacted: Vec<&[u8]> = compacted[0]
            .lines
            .iter()
            .filter(|l| l.kind == LineKind::Added)
            .map(|l| l.content.as_slice())
            .collect();
        assert_eq!(added_compacted, vec![&b"b"[..], &b"a"[..], &b""[..]]);

        cli.indent_heuristic = false;
        let uncompacted = compute_blob_hunks(old_spaces, new_spaces, &cli, &diff_opts).unwrap();
        assert_eq!(uncompacted.len(), 1);
        assert_eq!(
            (
                uncompacted[0].old_start,
                uncompacted[0].old_count,
                uncompacted[0].new_start,
                uncompacted[0].new_count
            ),
            (3, 5, 3, 8)
        );
        let added_uncompacted: Vec<&[u8]> = uncompacted[0]
            .lines
            .iter()
            .filter(|l| l.kind == LineKind::Added)
            .map(|l| l.content.as_slice())
            .collect();
        assert_eq!(added_uncompacted, vec![&b"a"[..], &b""[..], &b"b"[..]]);

        let old_fn = b"1\n2\n/* function */\nfoo() {\n    foo\n}\n\n3\n4\n";
        let new_fn =
            b"1\n2\n/* function */\nbar() {\n    foo\n}\n\n/* function */\nfoo() {\n    foo\n}\n\n3\n4\n";

        cli.indent_heuristic = false;
        let ugly_fn = compute_blob_hunks(old_fn, new_fn, &cli, &diff_opts).unwrap();
        assert_eq!(ugly_fn.len(), 1);
        assert_eq!(
            (
                ugly_fn[0].old_start,
                ugly_fn[0].old_count,
                ugly_fn[0].new_start,
                ugly_fn[0].new_count
            ),
            (1, 6, 1, 11)
        );
        let added_ugly: Vec<&[u8]> = ugly_fn[0]
            .lines
            .iter()
            .filter(|l| l.kind == LineKind::Added)
            .map(|l| l.content.as_slice())
            .collect();
        assert_eq!(
            added_ugly,
            vec![
                &b"bar() {"[..],
                &b"    foo"[..],
                &b"}"[..],
                &b""[..],
                &b"/* function */"[..],
            ]
        );
    }

    #[test]
    fn no_indent_compaction_aligns_paired_modifications() {
        // Pure replacement paired with a deletion should align to `end_matching_other`
        // rather than splitting into separate deletion + insertion hunks.
        let old = b"a\nx\nb\n";
        let new = b"a\ny\nb\n";
        let mut cli = DiffCliOpts::default();
        cli.indent_heuristic = false;
        let diff_opts = DiffOptions {
            context: 0,
            ..cli.to_diff_options(None)
        };
        let hunks = compute_blob_hunks(old, new, &cli, &diff_opts).unwrap();
        assert_eq!(hunks.len(), 1);
        assert_eq!(hunks[0].old_count, 1);
        assert_eq!(hunks[0].new_count, 1);
    }

    #[test]
    fn anchored_and_algorithm_precedence_and_plumbing_indent_config() {
        use crate::cmd::diff_opts::parse_diff_cli_opts;
        use rgit_refs_config::Config;
        use rgit_revwalk_diff::DiffAlgorithm;

        let args1: Vec<String> = ["--patience", "--anchored=c"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let (o1, _) = parse_diff_cli_opts(&args1).unwrap();
        assert_eq!(o1.anchored, vec!["c".to_string()]);
        assert!(o1.algorithm_explicit);

        let args2: Vec<String> = ["--anchored=c", "--patience"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let (o2, _) = parse_diff_cli_opts(&args2).unwrap();
        assert!(o2.anchored.is_empty());
        assert_eq!(o2.algorithm, DiffAlgorithm::Patience);

        let args3: Vec<String> = ["--anchored=c", "--diff-algorithm=histogram"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let (o3, _) = parse_diff_cli_opts(&args3).unwrap();
        assert!(o3.anchored.is_empty());
        assert_eq!(o3.algorithm, DiffAlgorithm::Histogram);

        let cfg = Config::parse("[diff]\n\tindentHeuristic = false\n").unwrap();
        let mut plumbing = DiffCliOpts::default();
        plumbing.apply_config(&cfg, false).unwrap();
        assert!(!plumbing.indent_heuristic);

        let args4: Vec<String> = vec!["--indent-heuristic".to_string()];
        let (mut overridden, _) = parse_diff_cli_opts(&args4).unwrap();
        overridden.apply_config(&cfg, false).unwrap();
        assert!(overridden.indent_heuristic);
    }

    #[test]
    fn ignore_matching_lines_filters_regions_and_merges_adjacent_context() {
        let mut cli = DiffCliOpts::default();
        cli.ignore_matching_lines = vec!["^A".to_string(), "^B".to_string()];
        let diff_opts = cli.to_diff_options(None);

        // All changed lines match `-I`: produces zero hunks.
        let old_all = b"keep1\nA1\nB1\nkeep2\n";
        let new_all = b"keep1\nA2\nB2\nkeep2\n";
        let hunks_all = compute_blob_hunks(old_all, new_all, &cli, &diff_opts).unwrap();
        assert!(hunks_all.is_empty());

        // Ignored region at distance == context (3) is omitted, while non-ignored regions survive.
        let old_sep = b"X\nc1\nc2\nc3\nc4\nc5\nc6\nZ\n";
        let new_sep = b"Y\nc1\nc2\nc3\nA1\nc4\nc5\nc6\nW\n";
        let hunks_sep = compute_blob_hunks(old_sep, new_sep, &cli, &diff_opts).unwrap();
        assert_eq!(hunks_sep.len(), 2);
        assert_eq!((hunks_sep[0].old_start, hunks_sep[0].old_count), (1, 4));
        assert_eq!((hunks_sep[1].old_start, hunks_sep[1].old_count), (5, 4));

        // Ignored region within `< context` (2) of a non-ignored region is pulled in and merged.
        let old_pull = b"X\nc1\nc2\nc3\nc4\nc5\nZ\n";
        let new_pull = b"Y\nc1\nc2\nc3\nA1\nc4\nc5\nW\n";
        let hunks_pull = compute_blob_hunks(old_pull, new_pull, &cli, &diff_opts).unwrap();
        assert_eq!(hunks_pull.len(), 1);
        assert_eq!(
            (
                hunks_pull[0].old_start,
                hunks_pull[0].old_count,
                hunks_pull[0].new_start,
                hunks_pull[0].new_count
            ),
            (1, 7, 1, 8)
        );
        assert!(hunks_pull[0]
            .lines
            .iter()
            .any(|l| l.kind == LineKind::Added && l.content == b"A1"));

        // Also works with `--no-indent-heuristic`.
        cli.indent_heuristic = false;
        let hunks_no_indent = compute_blob_hunks(old_all, new_all, &cli, &diff_opts).unwrap();
        assert!(hunks_no_indent.is_empty());
        let hunks_pull_no_indent =
            compute_blob_hunks(old_pull, new_pull, &cli, &diff_opts).unwrap();
        assert_eq!(hunks_pull_no_indent.len(), 1);
    }
}
