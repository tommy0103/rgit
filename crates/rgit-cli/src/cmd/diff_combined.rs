//! Combined merge diffs (`-c`, `--cc`, `--combined-all-paths`), first-parent merge stat
//! coordination, unmerged worktree combined patches, and `--remerge-diff`.
//!
//! Extracted from `cmd::diff` to isolate multi-parent diff intersection, diff-based lost-line
//! coalescing (supporting arbitrary parent counts via `Vec<bool>` masks and whitespace-ignoring
//! flags `-w`/`-b`/`--ignore-space-at-eol`), binary `.gitattributes` checks, and remerge diffs
//! behind a focused crate-internal interface.

use crate::cli_util::{abbrev_oid, quote_path, CliError};
use crate::cmd::diff::render_tree_diff_ps;
use crate::cmd::diff_algo::{compute_blob_hunks, split_raw_lines};
use crate::cmd::diff_collect::{collect_tree_diff, pathspec_matches_path, DiffPathspec};
use crate::cmd::diff_format::{
    fmt_header_prefixed_path, format_oid_for_diff, render_diff_files_internal, write_line_prefixed,
};
use crate::cmd::diff_opts::{
    apply_rotate_paths, diff_filter_allows_status, is_gitlink_mode, is_symlink_mode, is_tree_mode,
    load_worktree_attrs, order_paths_by_file, path_binary_attribute, DiffCliOpts, DiffExtra,
};
use crate::repo::Repo;
use rgit_index_worktree::Index;
use rgit_merge_rebase::{merge_commits, MergeOptions};
use rgit_object::{Commit, ObjectId};
use rgit_revwalk_diff::{is_binary_blob, DiffFile, DiffOptions, DiffStatus, LineKind};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Write;

struct ParentEntry {
    status: u8,
    mode: Option<u32>,
    oid: Option<ObjectId>,
    path: Vec<u8>,
}

struct CombinedEntry {
    result_path: Vec<u8>,
    result_mode: Option<u32>,
    result_id: Option<ObjectId>,
    parents: Vec<ParentEntry>,
}

#[derive(Clone)]
struct LostLine {
    mask: Vec<bool>,
    content: Vec<u8>,
}

#[inline]
fn diff_status_char(status: DiffStatus) -> u8 {
    match status {
        DiffStatus::Added => b'A',
        DiffStatus::Deleted => b'D',
        DiffStatus::Modified => b'M',
        DiffStatus::TypeChanged => b'T',
        DiffStatus::Renamed => b'R',
        DiffStatus::Copied => b'C',
        DiffStatus::Unmerged => b'U',
    }
}

fn push_combined_path(buf: &mut Vec<u8>, path: &[u8], opts: &DiffCliOpts) {
    if opts.nul_terminated {
        buf.extend_from_slice(path);
    } else {
        buf.extend_from_slice(quote_path(path, opts.quote_non_ascii).as_bytes());
    }
}

/// Renders a combined diff (`-c` or `--cc`) of `result_tree` against `parent_trees`.
///
/// Intersects per-parent `collect_tree_diff` results keyed by result path (`new_path.or(old_path)`)
/// so `-t` tree entries, Git tree sort order, and `-M`/`-C` rename detection work naturally.
/// Also coordinates first-parent `--stat`/`--numstat`/`--shortstat`/`--summary`/`--dirstat` when
/// requested alongside `-c`/`--cc`, returning `Ok(true)` even if combined hunks are empty.
pub(crate) fn render_combined_diff(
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
    let num_p = parent_trees.len();

    // Collect per-parent tree diffs without hunks or worktree `.gitattributes` I/O (deferring
    // ordering/rotation until after intersection and attribute loading until patch output).
    let mut per_parent_opts = opts.clone();
    if !per_parent_opts.plumbing {
        per_parent_opts.recursive = true;
    }
    per_parent_opts.order_file = None;
    per_parent_opts.rotate_to = None;
    per_parent_opts.reverse = false;
    per_parent_opts.patch = false;
    per_parent_opts.no_patch = true;
    per_parent_opts.check = false;
    per_parent_opts.any_format_explicit = true;

    let mut parent_diffs: Vec<Vec<DiffFile>> = Vec::with_capacity(num_p);
    for pt in parent_trees {
        let (files, _) = collect_tree_diff(
            repo,
            Some(pt),
            Some(result_tree),
            pathspec,
            &per_parent_opts,
            false,
        )?;
        parent_diffs.push(files);
    }

    // Build lookup maps for parents 1..num_p keyed by result path (`new_path.or(old_path)`).
    let mut other_maps: Vec<HashMap<&[u8], &DiffFile>> = Vec::with_capacity(num_p.saturating_sub(1));
    for files in &parent_diffs[1..] {
        let mut map: HashMap<&[u8], &DiffFile> = HashMap::with_capacity(files.len());
        for f in files {
            let rp = f
                .new_path
                .as_deref()
                .or(f.old_path.as_deref())
                .unwrap_or(b"");
            map.entry(rp)
                .and_modify(|existing| {
                    if existing.new_path.is_none() && f.new_path.is_some() {
                        *existing = f;
                    }
                })
                .or_insert(f);
        }
        other_maps.push(map);
    }

    // Intersect across all parents while preserving parent 0's Git tree sort order.
    let mut interesting: Vec<CombinedEntry> = Vec::new();
    for f0 in &parent_diffs[0] {
        let rp = f0
            .new_path
            .as_deref()
            .or(f0.old_path.as_deref())
            .unwrap_or(b"");
        let mut parent_entries = Vec::with_capacity(num_p);
        parent_entries.push(ParentEntry {
            status: diff_status_char(f0.status),
            mode: f0.old_mode,
            oid: f0.old_id,
            path: f0.old_path.clone().unwrap_or_else(|| rp.to_vec()),
        });

        let mut all_present = true;
        for map in &other_maps {
            if let Some(&fp) = map.get(rp) {
                parent_entries.push(ParentEntry {
                    status: diff_status_char(fp.status),
                    mode: fp.old_mode,
                    oid: fp.old_id,
                    path: fp.old_path.clone().unwrap_or_else(|| rp.to_vec()),
                });
            } else {
                all_present = false;
                break;
            }
        }
        if all_present {
            interesting.push(CombinedEntry {
                result_path: rp.to_vec(),
                result_mode: f0.new_mode,
                result_id: f0.new_id,
                parents: parent_entries,
            });
        }
    }

    // Apply `-O` orderfile and `--rotate-to`/`--skip-to` to the intersected list.
    if !interesting.is_empty() && (opts.order_file.is_some() || opts.rotate_to.is_some()) {
        let mut ordered_paths: Vec<Vec<u8>> =
            interesting.iter().map(|e| e.result_path.clone()).collect();
        if let Some(ref order_path) = opts.order_file {
            order_paths_by_file(&mut ordered_paths, order_path)?;
        }
        if let Some(ref rot_target) = opts.rotate_to {
            apply_rotate_paths(
                &mut ordered_paths,
                rot_target,
                opts.skip_instead_of_rotate,
                opts.rotate_to_strict,
            )?;
        }
        let mut by_path: HashMap<Vec<u8>, Vec<CombinedEntry>> = HashMap::new();
        for entry in interesting {
            by_path
                .entry(entry.result_path.clone())
                .or_default()
                .push(entry);
        }
        let mut reordered = Vec::with_capacity(ordered_paths.len());
        for p in ordered_paths {
            if let Some(list) = by_path.get_mut(&p) {
                if !list.is_empty() {
                    reordered.push(list.remove(0));
                }
            }
        }
        interesting = reordered;
    }

    let (show_patch, show_raw) = opts.effective_formats(!opts.plumbing);
    let has_first_parent_stat = opts.stat
        || opts.numstat
        || opts.shortstat
        || opts.summary
        || opts.dirstat.is_some();

    let colons = ":".repeat(num_p);
    let sep = if opts.nul_terminated { b'\0' } else { b'\t' };
    let eol = if opts.nul_terminated { b'\0' } else { b'\n' };

    let mut emitted_pre_patch = false;

    if !interesting.is_empty() {
        if show_raw {
            let mut buf = Vec::new();
            for entry in &interesting {
                buf.extend_from_slice(colons.as_bytes());
                for p in &entry.parents {
                    buf.extend_from_slice(format!("{:06o} ", p.mode.unwrap_or(0)).as_bytes());
                }
                buf.extend_from_slice(format!("{:06o} ", entry.result_mode.unwrap_or(0)).as_bytes());
                for p in &entry.parents {
                    let hex = format_oid_for_diff(
                        p.oid.as_ref(),
                        Some(odb),
                        Some(repo.config()),
                        opts,
                        true,
                    );
                    buf.extend_from_slice(hex.as_bytes());
                    buf.push(b' ');
                }
                let rhex = format_oid_for_diff(
                    entry.result_id.as_ref(),
                    Some(odb),
                    Some(repo.config()),
                    opts,
                    true,
                );
                buf.extend_from_slice(rhex.as_bytes());
                buf.push(b' ');
                for p in &entry.parents {
                    buf.push(p.status);
                }
                buf.push(sep);
                if opts.combined_all_paths {
                    for p in &entry.parents {
                        push_combined_path(&mut buf, &p.path, opts);
                        buf.push(sep);
                    }
                }
                push_combined_path(&mut buf, &entry.result_path, opts);
                buf.push(eol);
            }
            write_line_prefixed(out, &opts.line_prefix, &buf)?;
            emitted_pre_patch = true;
        }

        if opts.name_only {
            let mut buf = Vec::new();
            for entry in &interesting {
                push_combined_path(&mut buf, &entry.result_path, opts);
                buf.push(eol);
            }
            write_line_prefixed(out, &opts.line_prefix, &buf)?;
            emitted_pre_patch = true;
        }

        if opts.name_status {
            let mut buf = Vec::new();
            for entry in &interesting {
                for p in &entry.parents {
                    buf.push(p.status);
                }
                buf.push(sep);
                if opts.combined_all_paths {
                    for p in &entry.parents {
                        push_combined_path(&mut buf, &p.path, opts);
                        buf.push(sep);
                    }
                }
                push_combined_path(&mut buf, &entry.result_path, opts);
                buf.push(eol);
            }
            write_line_prefixed(out, &opts.line_prefix, &buf)?;
            emitted_pre_patch = true;
        }
    }

    // Combined diffs with `--stat` / `--numstat` / `--shortstat` / `--summary` / `--dirstat`
    // compute those summaries against the first parent (even when combined hunks are empty, e.g.
    // clean merges in `t4066`).
    if has_first_parent_stat {
        let mut stat_opts = opts.clone();
        stat_opts.patch = false;
        stat_opts.no_patch = true;
        stat_opts.raw = false;
        stat_opts.name_only = false;
        stat_opts.name_status = false;
        stat_opts.any_format_explicit = true;
        let mut stat_buf = Vec::new();
        let stat_has = render_tree_diff_ps(
            repo,
            Some(&parent_trees[0]),
            Some(result_tree),
            pathspec,
            &stat_opts,
            &mut stat_buf,
        )?;
        if stat_has && !stat_buf.is_empty() {
            out.write_all(&stat_buf)?;
            emitted_pre_patch = true;
        }
    }

    if interesting.is_empty() {
        return Ok(emitted_pre_patch);
    }

    if show_patch {
        let extra = DiffExtra::default();
        let attrs = if !opts.text {
            load_worktree_attrs(repo)
        } else {
            None
        };
        let diff_opts = opts.to_diff_options(None);
        let mut buf = Vec::new();

        for entry in &interesting {
            // Tree entries (`-t`) are shown in `--raw`/`--name-only`/`--name-status`, not as patches.
            let is_pure_tree = is_tree_mode(entry.result_mode)
                && entry
                    .parents
                    .iter()
                    .all(|p| p.mode.is_none() || is_tree_mode(p.mode));
            if is_pure_tree {
                continue;
            }

            let res_bytes = extra
                .read_payload(Some(odb), entry.result_mode, entry.result_id.as_ref())
                .unwrap_or_default();
            let mut parent_bytes: Vec<Vec<u8>> = Vec::with_capacity(num_p);
            for p in &entry.parents {
                let pb = extra
                    .read_payload(Some(odb), p.mode, p.oid.as_ref())
                    .unwrap_or_default();
                parent_bytes.push(pb);
            }

            let is_special = is_symlink_mode(entry.result_mode)
                || is_gitlink_mode(entry.result_mode)
                || is_tree_mode(entry.result_mode)
                || entry.parents.iter().any(|p| {
                    is_symlink_mode(p.mode) || is_gitlink_mode(p.mode) || is_tree_mode(p.mode)
                });
            let any_binary = if opts.text {
                false
            } else if !is_special {
                match attrs
                    .as_ref()
                    .and_then(|a| path_binary_attribute(a, Some(repo.config()), &entry.result_path))
                {
                    Some(is_bin) => is_bin,
                    None => {
                        is_binary_blob(&res_bytes)
                            || parent_bytes.iter().any(|pb| is_binary_blob(pb))
                    }
                }
            } else {
                is_binary_blob(&res_bytes) || parent_bytes.iter().any(|pb| is_binary_blob(pb))
            };

            let disp = quote_path(&entry.result_path, opts.quote_non_ascii);
            let header_tag = if dense { "diff --cc" } else { "diff --combined" };
            buf.extend_from_slice(format!("{} {}\n", header_tag, disp).as_bytes());

            let parent_hexes: Vec<String> = entry
                .parents
                .iter()
                .map(|p| {
                    format_oid_for_diff(
                        p.oid.as_ref(),
                        Some(odb),
                        Some(repo.config()),
                        opts,
                        false,
                    )
                })
                .collect();
            let res_hex = format_oid_for_diff(
                entry.result_id.as_ref(),
                Some(odb),
                Some(repo.config()),
                opts,
                false,
            );
            buf.extend_from_slice(
                format!("index {}..{}\n", parent_hexes.join(","), res_hex).as_bytes(),
            );

            // Mode header if parent/result modes differ.
            let res_m = entry.result_mode.unwrap_or(0);
            let parent_modes: Vec<u32> = entry.parents.iter().map(|p| p.mode.unwrap_or(0)).collect();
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

            if opts.combined_all_paths {
                for p in &entry.parents {
                    let left_hdr = if p.oid.is_none() {
                        "/dev/null".to_string()
                    } else {
                        fmt_header_prefixed_path(&opts.src_prefix, &p.path, opts)
                    };
                    buf.extend_from_slice(format!("--- {}\n", left_hdr).as_bytes());
                }
            } else {
                let left_hdr = if entry.parents.iter().all(|p| p.oid.is_none()) {
                    "/dev/null".to_string()
                } else {
                    fmt_header_prefixed_path(&opts.src_prefix, &entry.result_path, opts)
                };
                buf.extend_from_slice(format!("--- {}\n", left_hdr).as_bytes());
            }

            let right_hdr = if entry.result_id.is_none() {
                "/dev/null".to_string()
            } else {
                fmt_header_prefixed_path(&opts.dst_prefix, &entry.result_path, opts)
            };
            buf.extend_from_slice(format!("+++ {}\n", right_hdr).as_bytes());

            emit_combined_file_hunks(
                &mut buf,
                &parent_bytes,
                &res_bytes,
                opts,
                &diff_opts,
                dense,
            )?;
        }

        if !buf.is_empty() {
            if emitted_pre_patch {
                write_line_prefixed(out, &opts.line_prefix, b"\n")?;
            }
            write_line_prefixed(out, &opts.line_prefix, &buf)?;
        }
    }

    Ok(true)
}

/// Coalesces deleted (`lost_before`) lines across parents for one result-line slot by diffing
/// the running lost-line list against each parent's deleted lines using `compute_blob_hunks`.
///
/// Matches upstream Git's `combine-diff.c` coalescing semantics:
/// - Honors active whitespace flags (`-w`, `-b`, `--ignore-space-at-eol`, `--ignore-cr-at-eol`).
/// - Preserves the earlier parent's line text when lines match under whitespace-ignoring rules.
/// - Uses a `Vec<bool>` mask per line so arbitrary parent counts (40+ trees) work cleanly.
fn coalesce_lost_lines(
    slot_lost: &[Vec<Vec<u8>>],
    num_p: usize,
    cli_opts: &DiffCliOpts,
    zero_ctx: &DiffOptions,
) -> Result<Vec<LostLine>, CliError> {
    let mut merged: Vec<LostLine> = Vec::new();
    for (pi, p_lost) in slot_lost.iter().enumerate() {
        if p_lost.is_empty() {
            continue;
        }
        if merged.is_empty() {
            for line in p_lost {
                let mut mask = vec![false; num_p];
                mask[pi] = true;
                merged.push(LostLine {
                    mask,
                    content: line.clone(),
                });
            }
            continue;
        }

        let mut cur_buf = Vec::new();
        for item in &merged {
            cur_buf.extend_from_slice(&item.content);
            cur_buf.push(b'\n');
        }
        let mut p_buf = Vec::new();
        for line in p_lost {
            p_buf.extend_from_slice(line);
            p_buf.push(b'\n');
        }

        let hunks = compute_blob_hunks(&cur_buf, &p_buf, cli_opts, zero_ctx)?;
        let mut next_merged = Vec::with_capacity(merged.len() + p_lost.len());
        let mut cur_idx = 0usize;
        let mut p_idx = 0usize;

        for h in hunks {
            let h_old_begin = if h.old_count == 0 {
                h.old_start
            } else {
                h.old_start - 1
            };
            let h_new_begin = if h.new_count == 0 {
                h.new_start
            } else {
                h.new_start - 1
            };

            while cur_idx < h_old_begin && p_idx < h_new_begin {
                let mut item = merged[cur_idx].clone();
                item.mask[pi] = true;
                next_merged.push(item);
                cur_idx += 1;
                p_idx += 1;
            }

            for l in h.lines {
                match l.kind {
                    LineKind::Context => {
                        if cur_idx < merged.len() {
                            let mut item = merged[cur_idx].clone();
                            item.mask[pi] = true;
                            next_merged.push(item);
                        }
                        cur_idx += 1;
                        p_idx += 1;
                    }
                    LineKind::Removed => {
                        if cur_idx < merged.len() {
                            next_merged.push(merged[cur_idx].clone());
                        }
                        cur_idx += 1;
                    }
                    LineKind::Added => {
                        let mut mask = vec![false; num_p];
                        mask[pi] = true;
                        let content = p_lost.get(p_idx).cloned().unwrap_or(l.content);
                        next_merged.push(LostLine { mask, content });
                        p_idx += 1;
                    }
                }
            }
        }

        while cur_idx < merged.len() && p_idx < p_lost.len() {
            let mut item = merged[cur_idx].clone();
            item.mask[pi] = true;
            next_merged.push(item);
            cur_idx += 1;
            p_idx += 1;
        }
        while cur_idx < merged.len() {
            next_merged.push(merged[cur_idx].clone());
            cur_idx += 1;
        }
        while p_idx < p_lost.len() {
            let mut mask = vec![false; num_p];
            mask[pi] = true;
            next_merged.push(LostLine {
                mask,
                content: p_lost[p_idx].clone(),
            });
            p_idx += 1;
        }
        merged = next_merged;
    }
    Ok(merged)
}

/// Builds combined multi-parent `@@@ ... @@@` hunks aligning `res_bytes` against each parent.
pub(crate) fn emit_combined_file_hunks(
    out: &mut Vec<u8>,
    parent_bytes: &[Vec<u8>],
    res_bytes: &[u8],
    cli_opts: &DiffCliOpts,
    diff_opts: &DiffOptions,
    dense: bool,
) -> Result<(), CliError> {
    let _ = dense;
    let num_p = parent_bytes.len();
    let res_lines = split_raw_lines(res_bytes);
    let rlen = res_lines.len();

    // For each parent p, compute which result lines were added relative to p, and which parent
    // lines were deleted immediately before each result line slot `0..=rlen`.
    let mut added_vs_p: Vec<Vec<bool>> = vec![vec![false; rlen]; num_p];
    let mut lost_before: Vec<Vec<Vec<Vec<u8>>>> = vec![vec![Vec::new(); num_p]; rlen + 1];

    let mut zero_ctx = diff_opts.clone();
    zero_ctx.context = 0;
    zero_ctx.inter_hunk_context = 0;

    for (pi, pb) in parent_bytes.iter().enumerate() {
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
                            lost_before[slot.min(rlen)][pi].append(&mut pending_dels);
                        }
                        if slot < rlen {
                            added_vs_p[pi][slot] = true;
                        }
                        slot += 1;
                    }
                    LineKind::Context => {
                        if !pending_dels.is_empty() {
                            lost_before[slot.min(rlen)][pi].append(&mut pending_dels);
                        }
                        slot += 1;
                    }
                }
            }
            if !pending_dels.is_empty() {
                lost_before[slot.min(rlen)][pi].append(&mut pending_dels);
            }
        }
    }

    // Build combined line stream: `(prefix_chars, content, is_change)`.
    let mut combined: Vec<(Vec<u8>, Vec<u8>, bool)> = Vec::new();
    for slot in 0..=rlen {
        let coalesced = coalesce_lost_lines(&lost_before[slot], num_p, cli_opts, &zero_ctx)?;
        for item in coalesced {
            let pfx: Vec<u8> = item
                .mask
                .iter()
                .map(|&m| if m { b'-' } else { b' ' })
                .collect();
            combined.push((pfx, item.content, true));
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
            combined.push((pfx, res_lines[slot].0.to_vec(), any_add));
        }
    }

    if !combined.iter().any(|&(_, _, chg)| chg) {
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
        let mut p_starts = vec![0usize; num_p];
        let mut p_counts = vec![0usize; num_p];
        let mut r_start = 0usize;
        let mut r_count = 0usize;

        for (idx, (pfx, _, _)) in combined.iter().enumerate() {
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

        // Upstream `combine-diff.c` always emits explicit `,<count>` in `@@@` hunk headers
        // with 1-based start line numbers (e.g. `@@@ -1,1 -1,1 +1,1 @@@`, `t4048.13`).
        out.extend_from_slice(at_marks.as_bytes());
        for pi in 0..num_p {
            let st = p_starts[pi] + 1;
            out.extend_from_slice(format!(" -{},{}", st, p_counts[pi]).as_bytes());
        }
        let rst = r_start + 1;
        out.extend_from_slice(format!(" +{},{} {}\n", rst, r_count, at_marks).as_bytes());

        for (pfx, content, _) in &combined[rs..re] {
            out.extend_from_slice(pfx);
            out.extend_from_slice(content);
            out.push(b'\n');
        }
    }

    Ok(())
}

/// Populates combined `--cc`/`--combined` patches for unmerged index entries that have both
/// stage 2 (ours) and stage 3 (theirs) plus a working tree file (`git diff`, `t2030.5`).
pub(crate) fn populate_unmerged_combined_patches(
    repo: &Repo,
    index: &Index,
    files: &[DiffFile],
    opts: &DiffCliOpts,
    extra: &mut DiffExtra,
) -> Result<(), CliError> {
    let Ok(wt) = repo.work_tree() else {
        return Ok(());
    };
    let dense = opts.first_parent_or_combined.as_deref() != Some("c");
    let header_tag = if dense { "diff --cc" } else { "diff --combined" };
    let default_diff_opts = opts.to_diff_options(None);

    for f in files {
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
        let h2 = format_oid_for_diff(
            Some(e2.id()),
            Some(repo.odb()),
            Some(repo.config()),
            opts,
            false,
        );
        let h3 = format_oid_for_diff(
            Some(e3.id()),
            Some(repo.odb()),
            Some(repo.config()),
            opts,
            false,
        );
        let hz = format_oid_for_diff(None, Some(repo.odb()), Some(repo.config()), opts, false);
        cc_buf.extend_from_slice(format!("index {},{}..{}\n", h2, h3, hz).as_bytes());

        let any_binary = if opts.text {
            false
        } else {
            match extra
                .attrs
                .as_ref()
                .and_then(|a| path_binary_attribute(a, Some(repo.config()), p))
            {
                Some(is_bin) => is_bin,
                None => is_binary_blob(&b2) || is_binary_blob(&b3) || is_binary_blob(&wt_bytes),
            }
        };

        if any_binary {
            cc_buf.extend_from_slice(b"Binary files differ\n");
        } else {
            let left_hdr = fmt_header_prefixed_path(&opts.src_prefix, p, opts);
            let right_hdr = fmt_header_prefixed_path(&opts.dst_prefix, p, opts);
            cc_buf.extend_from_slice(format!("--- {}\n+++ {}\n", left_hdr, right_hdr).as_bytes());
            emit_combined_file_hunks(
                &mut cc_buf,
                &[b2, b3],
                &wt_bytes,
                opts,
                &default_diff_opts,
                dense,
            )?;
        }
        extra.unmerged_combined.insert(p.to_vec(), cc_buf);
    }

    Ok(())
}

/// Formats a parent commit label as `"<short_oid> (<subject>)"` for `--remerge-diff` conflict
/// markers and displaced D/F filenames (`t4069`).
fn format_remerge_parent_label(repo: &Repo, parent_id: &ObjectId) -> String {
    let short = abbrev_oid(repo.odb(), repo.config(), parent_id, None);
    let subject = repo
        .odb()
        .read(parent_id)
        .ok()
        .flatten()
        .map(|obj| match Commit::parse(obj.data()) {
            Ok(c) => c
                .message()
                .split('\n')
                .next()
                .unwrap_or("")
                .trim_end_matches('\r')
                .to_string(),
            Err(_) => {
                let lc = crate::cmd::pretty::LenientCommit::parse(obj.data());
                String::from_utf8_lossy(&lc.message_bytes)
                    .split('\n')
                    .next()
                    .unwrap_or("")
                    .trim_end_matches('\r')
                    .to_string()
            }
        })
        .unwrap_or_default();
    format!("{} ({})", short, subject)
}

/// Renders a `--remerge-diff` for a 2-parent merge commit by re-running `ort` merge on its
/// parents via `rgit_merge_rebase::merge_commits`, diffing the remerged tree against the
/// commit's actual tree, attaching `remerge CONFLICT ...` headers to surviving files, and
/// synthesizing header-only `Unmerged` entries for remaining conflicts when allowed by
/// `--diff-filter` and no pickaxe is active.
pub(crate) fn render_remerge_diff(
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
        ours_label: format_remerge_parent_label(repo, &parents[0]),
        theirs_label: format_remerge_parent_label(repo, &parents[1]),
        ..MergeOptions::default()
    };
    let merged = merge_commits(repo.odb(), &parents[0], &parents[1], &mopts)?;
    let Some(remerged_tree) = merged.tree else {
        return Ok(false);
    };

    let mut effective = opts.clone();
    if !effective.plumbing {
        effective.recursive = true;
    }
    let need_hunks = effective.needs_hunks(!effective.plumbing);
    let (mut files, mut extra) = collect_tree_diff(
        repo,
        Some(&remerged_tree),
        Some(commit_tree),
        pathspec,
        &effective,
        need_hunks,
    )?;

    if !merged.conflicts.is_empty() {
        let mut conflict_by_path: BTreeMap<Vec<u8>, Vec<String>> = BTreeMap::new();
        for conflict in &merged.conflicts {
            conflict_by_path
                .entry(conflict.path.clone())
                .or_default()
                .push(format!("remerge {}", conflict.message));
        }

        // 1. Attach `remerge CONFLICT ...` headers to surviving diff files keyed by
        //    `old_path.or(new_path)`.
        let mut attached_paths: HashSet<Vec<u8>> = HashSet::new();
        for f in &files {
            let key = f
                .old_path
                .as_deref()
                .or(f.new_path.as_deref())
                .unwrap_or(b"");
            if let Some(headers) = conflict_by_path.get(key) {
                extra
                    .remerge_headers
                    .entry(key.to_vec())
                    .or_default()
                    .extend(headers.iter().cloned());
                attached_paths.insert(key.to_vec());
            }
        }

        // 2. Synthesize header-only `Unmerged` entries for remaining conflicts matching the
        //    pathspec when permitted by `--diff-filter` and no pickaxe is active.
        let has_pickaxe = effective.pickaxe_s.is_some()
            || effective.pickaxe_g.is_some()
            || effective.find_object.is_some();
        let allow_unmerged = match effective.diff_filter.as_deref() {
            Some(spec) => diff_filter_allows_status(spec, 'U')?,
            None => true,
        };
        if !has_pickaxe && allow_unmerged {
            for (cpath, headers) in conflict_by_path {
                if attached_paths.contains(&cpath) {
                    continue;
                }
                if !pathspec_matches_path(pathspec, &cpath, false, extra.attrs.as_ref()) {
                    continue;
                }
                extra.remerge_headers.insert(cpath.clone(), headers);
                files.push(DiffFile {
                    old_path: Some(cpath.clone()),
                    new_path: Some(cpath),
                    old_mode: None,
                    new_mode: None,
                    old_id: None,
                    new_id: None,
                    status: DiffStatus::Unmerged,
                    similarity: None,
                    binary: false,
                    hunks: Vec::new(),
                });
            }
        }

        // 3. Sort entries by `old_path.or(new_path)` so renamed displaced D/F entries
        //    (e.g. `file_or_directory~<HASH> (side1)`) sort in preimage path order alongside
        //    synthesized conflict entries (unless `-O` / `--rotate-to` explicitly ordered them).
        if effective.order_file.is_none() && effective.rotate_to.is_none() {
            files.sort_by(|a, b| {
                let ak = a
                    .old_path
                    .as_deref()
                    .or(a.new_path.as_deref())
                    .unwrap_or(b"");
                let bk = b
                    .old_path
                    .as_deref()
                    .or(b.new_path.as_deref())
                    .unwrap_or(b"");
                ak.cmp(bk)
            });
        }
    }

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::diff_opts::parse_diff_cli_opts;

    #[test]
    fn coalesce_lost_lines_respects_whitespace_flags_and_preserves_parent0_text() {
        let p0 = vec![
            b"always coalesce".to_vec(),
            b"eol space coalesce".to_vec(),
            b"space change coalesce".to_vec(),
            b"all spaces coalesce".to_vec(),
        ];
        let p1 = vec![
            b"always coalesce".to_vec(),
            b"eol space coalesce ".to_vec(),
            b"space  change coalesce".to_vec(),
            b"all spa ces coalesce".to_vec(),
        ];
        let slot = vec![p0, p1];

        // With `-w` (ignore all space), all 4 lines coalesce preserving parent 0 text.
        let mut opts_w = DiffCliOpts::default();
        opts_w.ignore_all_space = true;
        let mut z_w = opts_w.to_diff_options(None);
        z_w.context = 0;
        let merged_w = coalesce_lost_lines(&slot, 2, &opts_w, &z_w).unwrap();
        assert_eq!(merged_w.len(), 4);
        assert!(merged_w.iter().all(|l| l.mask == vec![true, true]));
        assert_eq!(merged_w[1].content, b"eol space coalesce");
        assert_eq!(merged_w[2].content, b"space change coalesce");
        assert_eq!(merged_w[3].content, b"all spaces coalesce");

        // With `--ignore-space-at-eol`, only lines 0 and 1 coalesce.
        let mut opts_eol = DiffCliOpts::default();
        opts_eol.ignore_space_at_eol = true;
        let mut z_eol = opts_eol.to_diff_options(None);
        z_eol.context = 0;
        let merged_eol = coalesce_lost_lines(&slot, 2, &opts_eol, &z_eol).unwrap();
        assert_eq!(merged_eol.len(), 6);
        assert_eq!(merged_eol[0].mask, vec![true, true]);
        assert_eq!(merged_eol[1].mask, vec![true, true]);
        assert_eq!(merged_eol[1].content, b"eol space coalesce");
        assert_eq!(merged_eol[2].mask, vec![true, false]);
        assert_eq!(merged_eol[3].mask, vec![true, false]);
        assert_eq!(merged_eol[4].mask, vec![false, true]);
        assert_eq!(merged_eol[5].mask, vec![false, true]);
    }

    #[test]
    fn emit_combined_file_hunks_always_emits_explicit_counts_and_handles_40_parents() {
        let opts = DiffCliOpts::default();
        let diff_opts = opts.to_diff_options(None);
        let mut out = Vec::new();
        emit_combined_file_hunks(
            &mut out,
            &[b"three\n".to_vec(), b"two\n".to_vec()],
            b"resolved\n",
            &opts,
            &diff_opts,
            false,
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert_eq!(text, "@@@ -1,1 -1,1 +1,1 @@@\n- three\n -two\n++resolved\n");

        // 40+ parents must work cleanly without fixed-width bitmask overflow.
        let parents: Vec<Vec<u8>> = (0..45)
            .map(|i| format!("parent-{}\n", i).into_bytes())
            .collect();
        let mut out45 = Vec::new();
        emit_combined_file_hunks(&mut out45, &parents, b"merged\n", &opts, &diff_opts, true)
            .unwrap();
        let text45 = String::from_utf8(out45).unwrap();
        assert!(text45.starts_with(&"@".repeat(46)));
        assert!(text45.contains(&format!("{}merged\n", "+".repeat(45))));
    }

    #[test]
    fn parse_color_moved_and_ws_flags() {
        let args: Vec<String> = [
            "--color-moved",
            "--color-moved=dimmed-zebra",
            "--color-moved-ws=ignore-space-at-eol,allow-indentation-change",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let (opts, rem) = parse_diff_cli_opts(&args).unwrap();
        assert!(rem.is_empty());
        assert!(!opts.color);
        assert_eq!(opts.color_moved.as_deref(), Some("dimmed-zebra"));
        assert_eq!(
            opts.color_moved_ws.as_deref(),
            Some("ignore-space-at-eol,allow-indentation-change")
        );

        let clear_args: Vec<String> = [
            "--color-moved=zebra",
            "--no-color-moved",
            "--color-moved-ws=ignore-all-space",
            "--no-color-moved-ws",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let (cleared, _) = parse_diff_cli_opts(&clear_args).unwrap();
        assert!(cleared.color_moved.is_none());
        assert!(cleared.color_moved_ws.is_none());
    }
}
