//! Diffcore post-processing pipeline (`transform_diff_files`), break-rewrite splitting &
//! recombination (`-B`), and Git-2.39.5-accurate rename/copy detection (`-M`, `-C`, `-CC`, `-l`).

use crate::cli_util::CliError;
use crate::cmd::diff_algo::{build_diff_file_from_payloads, split_raw_lines};
use crate::cmd::diff_opts::{
    apply_binary_attributes, apply_diff_filter, apply_order_file, apply_relative_filter,
    apply_reverse, apply_rotate_to, is_gitlink_mode, BreakRewriteOpts, DiffCliOpts, DiffExtra,
};
use crate::repo::Repo;
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;
use rgit_revwalk_diff::{
    similarity_score, DiffFile, DiffOptions, DiffStatus, Hunk, Line, LineKind, RenameOptions,
    UnmodifiedSource,
};
use std::collections::{HashMap, HashSet};
use std::io::Write;

/// Runs Git's `diffcore_std` pipeline on `files`:
/// 1. `.gitattributes` / `diff.<driver>.binary` binary overrides (worktree/index diffs only)
/// 2. Break-rewrites (`-B`)
/// 3. Rename/copy detection (`-M` / `-C` / `--find-copies-harder` / `-l`)
/// 4. Merge-back of unmatched broken pairs (`recombine_broken_pairs`)
/// 5. Pickaxe (`-S`, `-G`, `--find-object`)
/// 6. Reverse (`-R`)
/// 7. Relative path filtering (`--relative`)
/// 8. Status filtering (`--diff-filter`)
/// 9. Orderfile sorting (`-O`)
#[allow(clippy::too_many_arguments)]
pub(crate) fn transform_diff_files(
    files: &mut Vec<DiffFile>,
    repo: Option<&Repo>,
    odb: Option<&Odb>,
    extra: &mut DiffExtra,
    unmodified: &[UnmodifiedSource],
    cli_opts: &DiffCliOpts,
    diff_opts: &DiffOptions,
    already_did_renames: bool,
    need_hunks: bool,
) -> Result<(), CliError> {
    // 0. Binary attribute overrides (respects `.gitattributes` / `diff.<driver>.binary` on
    //    regular files while never applying userdiff binary config to symlinks/gitlinks/trees).
    let cfg = repo.map(|r| r.config());
    apply_binary_attributes(files, extra, cfg, cli_opts);

    // 1. Break-rewrites (`-B`)
    let mut broken_originals: HashMap<Vec<u8>, (DiffFile, u8)> = HashMap::new();
    if let Some(br) = cli_opts.break_rewrites {
        apply_break_rewrites(files, odb, extra, br, &mut broken_originals);
    }

    // 2. Rename & copy detection (`-M` / `-C`)
    let want_renames = !cli_opts.no_renames
        && (cli_opts.detect_renames.is_some() || cli_opts.detect_copies.is_some());
    if want_renames && !already_did_renames {
        let mut ro = cli_opts.to_rename_options();
        let detect_copies = cli_opts.detect_copies.is_some();
        // When `-C` (`detect_copies`) is enabled, unmerged entries that exist in the old tree
        // (`old_path`/`old_mode`/`old_id`) are eligible copy sources (`t7060.10`), without
        // scanning unmodified tree entries unless `--find-copies-harder` was requested.
        let mut unmod_with_unmerged: Vec<UnmodifiedSource> = Vec::new();
        let effective_unmod: &[UnmodifiedSource] = if detect_copies {
            let mut has_unmerged_src = false;
            for f in files.iter() {
                if f.status == DiffStatus::Unmerged {
                    if let (Some(p), Some(m), Some(id)) =
                        (f.old_path.as_ref(), f.old_mode, f.old_id)
                    {
                        if !has_unmerged_src {
                            unmod_with_unmerged.extend_from_slice(unmodified);
                            has_unmerged_src = true;
                        }
                        unmod_with_unmerged.push(UnmodifiedSource {
                            path: p.clone(),
                            mode: m,
                            id,
                        });
                    }
                }
            }
            if has_unmerged_src {
                ro.find_copies_harder = true;
                &unmod_with_unmerged
            } else {
                unmodified
            }
        } else {
            unmodified
        };
        detect_renames(
            odb,
            extra,
            files,
            effective_unmod,
            &ro,
            detect_copies,
            &broken_originals,
            cli_opts,
            diff_opts,
            need_hunks,
        )?;
        normalize_shared_rename_copy_sources(files);
        // Re-apply binary attributes for any newly paired rename/copy entries.
        apply_binary_attributes(files, extra, cfg, cli_opts);
    }

    // 3. Recombine broken pairs that were NOT paired by rename detection.
    if let Some(br) = cli_opts.break_rewrites {
        if !broken_originals.is_empty() {
            recombine_broken_pairs(files, odb, extra, br, &broken_originals, need_hunks);
        }
    }

    // 4. Pickaxe (`-S`, `-G`, `--find-object`)
    if cli_opts.pickaxe_s.is_some()
        || cli_opts.pickaxe_g.is_some()
        || cli_opts.find_object.is_some()
    {
        crate::cmd::line_log::apply_pickaxe(files, repo, odb, extra, cli_opts, diff_opts)?;
    }

    // 5. Reverse (`-R`)
    if cli_opts.reverse {
        apply_reverse(files);
    }

    // 6. `--relative`
    if let Some(ref rel_opt) = cli_opts.relative {
        let rel_dir = rel_opt.as_deref().unwrap_or("");
        apply_relative_filter(files, rel_dir);
    }

    // 7. `--diff-filter`
    if let Some(ref filter) = cli_opts.diff_filter {
        apply_diff_filter(files, filter, &extra.broken_rewrites)?;
    }

    // 8. `-O<orderfile>`
    if let Some(ref order_path) = cli_opts.order_file {
        apply_order_file(files, order_path)?;
    }

    // 9. `--rotate-to` / `--skip-to`
    if let Some(ref target) = cli_opts.rotate_to {
        apply_rotate_to(
            files,
            target,
            cli_opts.skip_instead_of_rotate,
            cli_opts.rotate_to_strict,
        )?;
    }

    Ok(())
}

/// Splits completely rewritten `Modified` entries (dissimilarity >= `break_threshold`) and
/// `TypeChanged` entries (always broken with score 100) into linked `Deleted` + `Added` pairs,
/// mirroring Git's `diffcore_break`.
fn apply_break_rewrites(
    files: &mut Vec<DiffFile>,
    odb: Option<&Odb>,
    extra: &DiffExtra,
    br: BreakRewriteOpts,
    broken_originals: &mut HashMap<Vec<u8>, (DiffFile, u8)>,
) {
    let mut out = Vec::with_capacity(files.len());
    for f in files.drain(..) {
        let break_dissim: Option<u8> = match f.status {
            DiffStatus::TypeChanged => Some(100),
            DiffStatus::Modified if f.old_id != f.new_id => {
                if let (Some(old_b), Some(new_b)) = (
                    extra.read_payload(odb, f.old_mode, f.old_id.as_ref()),
                    extra.read_payload(odb, f.new_mode, f.new_id.as_ref()),
                ) {
                    let sim = similarity_score(&old_b, &new_b);
                    let dissim = 100u8.saturating_sub(sim);
                    if dissim >= br.break_threshold {
                        Some(dissim)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        };

        if let Some(dissim) = break_dissim {
            let path = f
                .new_path
                .clone()
                .or_else(|| f.old_path.clone())
                .unwrap_or_default();
            let del = DiffFile {
                old_path: Some(path.clone()),
                new_path: None,
                old_mode: f.old_mode,
                new_mode: None,
                old_id: f.old_id,
                new_id: None,
                status: DiffStatus::Deleted,
                similarity: None,
                hunks: Vec::new(),
                binary: f.binary,
            };
            let add = DiffFile {
                old_path: None,
                new_path: Some(path.clone()),
                old_mode: None,
                new_mode: f.new_mode,
                old_id: None,
                new_id: f.new_id,
                status: DiffStatus::Added,
                similarity: None,
                hunks: Vec::new(),
                binary: f.binary,
            };
            broken_originals.insert(path, (f, dissim));
            out.push(del);
            out.push(add);
            continue;
        }
        out.push(f);
    }
    *files = out;
}

/// Recombines any remaining unmatched `Deleted(P) + Added(P)` broken pairs, mirroring Git's
/// `diffcore_merge_broken`.
fn recombine_broken_pairs(
    files: &mut Vec<DiffFile>,
    odb: Option<&Odb>,
    extra: &mut DiffExtra,
    br: BreakRewriteOpts,
    broken_originals: &HashMap<Vec<u8>, (DiffFile, u8)>,
    need_hunks: bool,
) {
    let mut del_idx: HashMap<Vec<u8>, usize> = HashMap::new();
    let mut add_idx: HashMap<Vec<u8>, usize> = HashMap::new();
    for (i, f) in files.iter().enumerate() {
        match f.status {
            DiffStatus::Deleted => {
                if let Some(ref p) = f.old_path {
                    if broken_originals.contains_key(p) {
                        del_idx.insert(p.clone(), i);
                    }
                }
            }
            DiffStatus::Added => {
                if let Some(ref p) = f.new_path {
                    if broken_originals.contains_key(p) {
                        add_idx.insert(p.clone(), i);
                    }
                }
            }
            _ => {}
        }
    }

    let mut drop_indices = HashSet::new();
    let mut replace_with: HashMap<usize, DiffFile> = HashMap::new();
    for (path, (orig, dissim)) in broken_originals {
        if let (Some(&di), Some(&ai)) = (del_idx.get(path), add_idx.get(path)) {
            drop_indices.insert(ai);
            if orig.status == DiffStatus::TypeChanged {
                // Broken typechange always stays a broken `T100` entry.
                extra.broken_rewrites.insert(path.clone(), 100);
                let mut rewritten = orig.clone();
                rewritten.similarity = Some(100);
                replace_with.insert(di, rewritten);
            } else if *dissim < br.merge_threshold {
                // Recombine back into regular Modified.
                replace_with.insert(di, orig.clone());
            } else {
                // Complete rewrite: `M<score>` in `--raw`/`--name-status`, delete-all + add-all
                // hunk in `-p`, and `rewrite <path> (<score>%)` in `--summary`.
                extra.broken_rewrites.insert(path.clone(), *dissim);
                let mut rewritten = orig.clone();
                rewritten.similarity = Some(*dissim);
                if need_hunks && !rewritten.binary {
                    let old_b = extra
                        .read_payload(odb, rewritten.old_mode, rewritten.old_id.as_ref())
                        .unwrap_or_default();
                    let new_b = extra
                        .read_payload(odb, rewritten.new_mode, rewritten.new_id.as_ref())
                        .unwrap_or_default();
                    let old_ls = split_raw_lines(&old_b);
                    let new_ls = split_raw_lines(&new_b);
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
                    rewritten.hunks = if lines.is_empty() {
                        Vec::new()
                    } else {
                        vec![Hunk {
                            old_start: if old_ls.is_empty() { 0 } else { 1 },
                            old_count: old_ls.len(),
                            new_start: if new_ls.is_empty() { 0 } else { 1 },
                            new_count: new_ls.len(),
                            funcname: None,
                            lines,
                        }]
                    };
                }
                replace_with.insert(di, rewritten);
            }
        }
    }

    if !drop_indices.is_empty() || !replace_with.is_empty() {
        let mut out = Vec::with_capacity(files.len());
        for (i, f) in files.drain(..).enumerate() {
            if drop_indices.contains(&i) {
                continue;
            }
            if let Some(rep) = replace_with.remove(&i) {
                out.push(rep);
            } else {
                out.push(f);
            }
        }
        *files = out;
    }
}

/// Prime modulus matching Git's `HASHBASE` in `diffcore-delta.c`.
const HASHBASE: u32 = 107_927;
/// Git's internal `MAX_SCORE` (`diff.h`).
const MAX_SCORE: u64 = 60_000;
/// Maximum candidate sources retained per destination in Git's `diffcore-rename.c`.
const NUM_CANDIDATE_PER_DST: usize = 4;

/// Chunk-fingerprint table computed by Git's `diffcore-delta.c` `hash_chars`.
#[derive(Clone, Debug)]
struct SpanHashTable {
    counts: HashMap<u32, u64>,
    raw_len: usize,
}

impl SpanHashTable {
    fn from_bytes(data: &[u8]) -> Self {
        let mut counts: HashMap<u32, u64> = HashMap::new();
        let mut acc1: u32 = 0;
        let mut acc2: u32 = 0;
        let mut n: u32 = 0;
        let mut i = 0usize;
        let len = data.len();

        while i < len {
            let c = data[i];
            i += 1;
            if c == b'\r' && i < len && data[i] == b'\n' {
                continue;
            }
            let old1 = acc1;
            acc1 = (acc1 << 7) ^ (acc2 >> 25);
            acc2 = (acc2 << 7) ^ (old1 >> 25);
            acc1 = acc1.wrapping_add(c as u32);
            n += 1;
            if n < 64 && c != b'\n' {
                continue;
            }
            let h = acc1.wrapping_add(acc2.wrapping_mul(0x61)) % HASHBASE;
            *counts.entry(h).or_insert(0) += n as u64;
            acc1 = 0;
            acc2 = 0;
            n = 0;
        }

        SpanHashTable {
            counts,
            raw_len: len,
        }
    }

    fn similarity_raw(&self, dst: &SpanHashTable, min_score: u64) -> u64 {
        let max_size = self.raw_len.max(dst.raw_len) as u64;
        if max_size == 0 {
            return MAX_SCORE;
        }
        let min_size = self.raw_len.min(dst.raw_len) as u64;
        if min_score > 0 && min_size * MAX_SCORE < max_size * min_score {
            return 0;
        }

        let mut src_copied: u64 = 0;
        let (small, large) = if self.counts.len() <= dst.counts.len() {
            (&self.counts, &dst.counts)
        } else {
            (&dst.counts, &self.counts)
        };
        for (&h, &c1) in small {
            if let Some(&c2) = large.get(&h) {
                src_copied += c1.min(c2);
            }
        }

        (src_copied * MAX_SCORE) / max_size
    }
}

/// Returns the filename component after the last `/` (or the full path if no `/`).
#[inline]
fn path_basename(path: &[u8]) -> &[u8] {
    match path.iter().rposition(|&b| b == b'/') {
        Some(pos) => &path[pos + 1..],
        None => path,
    }
}

/// Counts how many trailing `/`-delimited path components match identically between `a` and `b`.
/// Used to prefer same-basename and deepest-matching-directory exact rename candidates
/// (`t4001.10`, `t4001.14`).
fn common_suffix_components(a: &[u8], b: &[u8]) -> usize {
    let mut ai = a.rsplit(|&c| c == b'/');
    let mut bi = b.rsplit(|&c| c == b'/');
    let mut count = 0usize;
    while let (Some(ac), Some(bc)) = (ai.next(), bi.next()) {
        if ac == bc {
            count += 1;
        } else {
            break;
        }
    }
    count
}

/// Unified Git-2.39.5 rename & copy detector supporting ODB blobs, worktree/`--no-index` blobs in
/// `DiffExtra`, basename-first inexact matching (`t4001.22`), `-l<n>` candidate limit fallback &
/// warnings (`t4001.15`, `t4001.21`), `-B` broken-pair semantics (`t4008`, `t4023`), and same-path
/// exact duplicate cancellation (`t4058.4`).
#[allow(clippy::too_many_arguments)]
fn detect_renames(
    odb: Option<&Odb>,
    extra: &DiffExtra,
    files: &mut Vec<DiffFile>,
    unmodified: &[UnmodifiedSource],
    ro: &RenameOptions,
    detect_copies: bool,
    broken_originals: &HashMap<Vec<u8>, (DiffFile, u8)>,
    cli_opts: &DiffCliOpts,
    diff_opts: &DiffOptions,
    need_hunks: bool,
) -> Result<(), CliError> {
    #[derive(Clone)]
    struct Src {
        path: Vec<u8>,
        mode: u32,
        id: ObjectId,
        del_idx: Option<usize>,
        copy_only: bool,
        is_unmodified: bool,
        is_broken: bool,
        consumed: bool,
    }
    #[derive(Clone)]
    struct Dst {
        file_idx: usize,
        path: Vec<u8>,
        mode: u32,
        id: ObjectId,
        is_broken: bool,
        matched: bool,
    }

    let mut srcs = Vec::new();
    let mut dsts = Vec::new();
    for (idx, f) in files.iter().enumerate() {
        match f.status {
            DiffStatus::Deleted => {
                if let (Some(p), Some(m), Some(id)) = (f.old_path.as_ref(), f.old_mode, f.old_id) {
                    srcs.push(Src {
                        path: p.clone(),
                        mode: m,
                        id,
                        del_idx: Some(idx),
                        copy_only: false,
                        is_unmodified: false,
                        is_broken: broken_originals.contains_key(p),
                        consumed: false,
                    });
                }
            }
            DiffStatus::Added => {
                if let (Some(p), Some(m), Some(id)) = (f.new_path.as_ref(), f.new_mode, f.new_id) {
                    dsts.push(Dst {
                        file_idx: idx,
                        path: p.clone(),
                        mode: m,
                        id,
                        is_broken: broken_originals.contains_key(p),
                        matched: false,
                    });
                }
            }
            DiffStatus::Modified if detect_copies => {
                if let (Some(p), Some(m), Some(id)) = (f.old_path.as_ref(), f.old_mode, f.old_id) {
                    srcs.push(Src {
                        path: p.clone(),
                        mode: m,
                        id,
                        del_idx: None,
                        copy_only: true,
                        is_unmodified: false,
                        is_broken: false,
                        consumed: false,
                    });
                }
            }
            _ => {}
        }
    }
    if detect_copies && ro.find_copies_harder {
        for u in unmodified {
            srcs.push(Src {
                path: u.path.clone(),
                mode: u.mode,
                id: u.id,
                del_idx: None,
                copy_only: true,
                is_unmodified: true,
                is_broken: false,
                consumed: false,
            });
        }
    }
    if srcs.is_empty() || dsts.is_empty() {
        return Ok(());
    }

    let mut pairings: Vec<(usize, usize, bool, u8)> = Vec::new();

    // -----------------------------------------------------------------------
    // Pass 1: O(N) exact OID matches indexed by `(oid, mode_category)`
    // -----------------------------------------------------------------------
    let mut exact_index: HashMap<(ObjectId, u32), Vec<usize>> = HashMap::new();
    for (si, s) in srcs.iter().enumerate() {
        exact_index
            .entry((s.id, s.mode & 0o170000))
            .or_default()
            .push(si);
    }

    for di in 0..dsts.len() {
        let d_cat = dsts[di].mode & 0o170000;
        let Some(bucket) = exact_index.get(&(dsts[di].id, d_cat)) else {
            continue;
        };
        let d_path = &dsts[di].path;
        let d_broken = dsts[di].is_broken;
        let cand = bucket
            .iter()
            .copied()
            .filter(|&si| {
                let s = &srcs[si];
                if s.is_broken && d_broken && s.path == *d_path {
                    return false;
                }
                if s.copy_only {
                    detect_copies
                } else {
                    !s.consumed || detect_copies
                }
            })
            .min_by(|&a, &b| {
                let sa = &srcs[a];
                let sb = &srcs[b];
                let a_same_path = sa.path == *d_path;
                let b_same_path = sb.path == *d_path;
                let a_suffix = common_suffix_components(&sa.path, d_path);
                let b_suffix = common_suffix_components(&sb.path, d_path);
                let a_ren = !sa.copy_only && !sa.consumed;
                let b_ren = !sb.copy_only && !sb.consumed;
                b_same_path
                    .cmp(&a_same_path)
                    .then_with(|| b_suffix.cmp(&a_suffix))
                    .then_with(|| b_ren.cmp(&a_ren))
                    .then_with(|| sa.path.cmp(&sb.path))
            });
        if let Some(si) = cand {
            let is_copy = srcs[si].copy_only || srcs[si].consumed;
            if !is_copy {
                srcs[si].consumed = true;
            }
            dsts[di].matched = true;
            pairings.push((si, di, is_copy, 100));
        }
    }

    // Payload & fingerprint caches shared across Pass 1.5 and Pass 2 so each candidate blob is
    // read and hashed at most once.
    let mut payload_cache: HashMap<(u32, ObjectId), Option<Vec<u8>>> = HashMap::new();
    let mut hash_cache: HashMap<(u32, ObjectId), Option<SpanHashTable>> = HashMap::new();
    let preload_hash = |p_cache: &mut HashMap<(u32, ObjectId), Option<Vec<u8>>>,
                        h_cache: &mut HashMap<(u32, ObjectId), Option<SpanHashTable>>,
                        mode: u32,
                        id: ObjectId| {
        if !h_cache.contains_key(&(mode, id)) {
            let payload = p_cache
                .entry((mode, id))
                .or_insert_with(|| extra.read_payload(odb, Some(mode), Some(&id)));
            let table = payload.as_deref().map(SpanHashTable::from_bytes);
            h_cache.insert((mode, id), table);
        }
    };

    let min_rename_score = (ro.rename_threshold as u64) * MAX_SCORE / 100;
    let min_copy_score = (ro.copy_threshold as u64) * MAX_SCORE / 100;

    // -----------------------------------------------------------------------
    // Pass 1.5: Inexact basename-first matching (`find_basename_matches` in Git)
    // -----------------------------------------------------------------------
    // Mirrors Git's `diffcore-rename.c`: before running the general inexact similarity matrix,
    // pair unmatched deleted sources and unmatched added destinations that uniquely share the
    // exact same basename when their raw similarity meets Git's elevated basename threshold
    // `0.5 * (minimum_score + MAX_SCORE)` (75% at the default 50% threshold; `t4001.22`).
    if !detect_copies {
        let min_basename_score = (min_rename_score + MAX_SCORE) / 2;
        let mut src_by_base: HashMap<Vec<u8>, Vec<usize>> = HashMap::new();
        for (si, s) in srcs.iter().enumerate() {
            if !s.copy_only && !s.consumed && !is_gitlink_mode(Some(s.mode)) {
                src_by_base
                    .entry(path_basename(&s.path).to_vec())
                    .or_default()
                    .push(si);
            }
        }
        let mut dst_by_base: HashMap<Vec<u8>, Vec<usize>> = HashMap::new();
        for (di, d) in dsts.iter().enumerate() {
            if !d.matched && !is_gitlink_mode(Some(d.mode)) {
                dst_by_base
                    .entry(path_basename(&d.path).to_vec())
                    .or_default()
                    .push(di);
            }
        }

        // Collect unique basename pairs deterministically sorted by destination path.
        let mut base_pairs: Vec<(usize, usize)> = Vec::new();
        for (base, dst_list) in &dst_by_base {
            if dst_list.len() != 1 {
                continue;
            }
            if let Some(src_list) = src_by_base.get(base) {
                if src_list.len() == 1 {
                    let si = src_list[0];
                    let di = dst_list[0];
                    if (srcs[si].mode & 0o170000) == (dsts[di].mode & 0o170000)
                        && !(srcs[si].is_broken
                            && dsts[di].is_broken
                            && srcs[si].path == dsts[di].path)
                    {
                        base_pairs.push((si, di));
                    }
                }
            }
        }
        base_pairs.sort_by(|a, b| dsts[a.1].path.cmp(&dsts[b.1].path));

        for (si, di) in base_pairs {
            let s_mode = srcs[si].mode;
            let s_id = srcs[si].id;
            let d_mode = dsts[di].mode;
            let d_id = dsts[di].id;
            preload_hash(&mut payload_cache, &mut hash_cache, s_mode, s_id);
            preload_hash(&mut payload_cache, &mut hash_cache, d_mode, d_id);
            let score = match (
                hash_cache.get(&(s_mode, s_id)).and_then(|v| v.as_ref()),
                hash_cache.get(&(d_mode, d_id)).and_then(|v| v.as_ref()),
            ) {
                (Some(st), Some(dt)) => st.similarity_raw(dt, min_basename_score),
                _ => continue,
            };
            if score >= min_basename_score {
                let pct = ((score * 100) / MAX_SCORE).min(100) as u8;
                srcs[si].consumed = true;
                dsts[di].matched = true;
                pairings.push((si, di, false, pct));
            }
        }
    }

    // -----------------------------------------------------------------------
    // Pass 2: General inexact similarity matrix with top-4 slots (`NUM_CANDIDATE_PER_DST`)
    //         and `-l` limit fallback (matching Git's `diffcore-rename.c`)
    // -----------------------------------------------------------------------
    let unmatched_dsts: Vec<usize> = (0..dsts.len())
        .filter(|&di| !dsts[di].matched && !is_gitlink_mode(Some(dsts[di].mode)))
        .collect();
    let mut eligible_srcs: Vec<usize> = (0..srcs.len())
        .filter(|&si| {
            let s = &srcs[si];
            !is_gitlink_mode(Some(s.mode)) && ((!s.copy_only && !s.consumed) || detect_copies)
        })
        .collect();

    if !unmatched_dsts.is_empty() && !eligible_srcs.is_empty() {
        let limit = ro.max_candidates;
        let limit_sq: u128 = if limit == 0 {
            u128::MAX
        } else {
            (limit as u128).saturating_mul(limit as u128)
        };

        let check_exceeded = |n_dst: usize, n_src: usize| -> bool {
            (n_dst as u128).saturating_mul(n_src as u128) > limit_sq
        };

        if check_exceeded(unmatched_dsts.len(), eligible_srcs.len()) {
            let has_unmod = eligible_srcs.iter().any(|&si| srcs[si].is_unmodified);
            if detect_copies && ro.find_copies_harder && has_unmod {
                let needed = eligible_srcs.len().max(unmatched_dsts.len());
                let mut err = std::io::stderr().lock();
                let _ = writeln!(
                    err,
                    "warning: only found copies from modified paths due to too many files."
                );
                let _ = writeln!(
                    err,
                    "warning: you may want to set your diff.renameLimit variable to at least {} and retry the command.",
                    needed
                );
                eligible_srcs.retain(|&si| !srcs[si].is_unmodified);
            }
            if check_exceeded(unmatched_dsts.len(), eligible_srcs.len()) {
                let needed = eligible_srcs.len().max(unmatched_dsts.len());
                let mut err = std::io::stderr().lock();
                let _ = writeln!(
                    err,
                    "warning: inexact rename detection was skipped due to too many files."
                );
                let _ = writeln!(
                    err,
                    "warning: you may want to set your diff.renameLimit variable to at least {} and retry the command.",
                    needed
                );
                eligible_srcs.clear();
            }
        }

        if !eligible_srcs.is_empty() {
            // Preload payloads & SpanHashTables for all eligible candidates once.
            for &di in &unmatched_dsts {
                preload_hash(
                    &mut payload_cache,
                    &mut hash_cache,
                    dsts[di].mode,
                    dsts[di].id,
                );
            }
            for &si in &eligible_srcs {
                preload_hash(
                    &mut payload_cache,
                    &mut hash_cache,
                    srcs[si].mode,
                    srcs[si].id,
                );
            }

            #[derive(Clone, Copy, Debug)]
            struct DiffScore {
                src_idx: usize,
                dst_idx: usize,
                score: u64,
                name_score: usize,
                used: bool,
            }

            impl DiffScore {
                const EMPTY: Self = DiffScore {
                    src_idx: 0,
                    dst_idx: 0,
                    score: 0,
                    name_score: 0,
                    used: false,
                };
            }

            #[inline]
            fn score_compare(a: &DiffScore, b: &DiffScore) -> std::cmp::Ordering {
                use std::cmp::Ordering;
                match (a.used, b.used) {
                    (false, false) => Ordering::Equal,
                    (false, true) => Ordering::Greater,
                    (true, false) => Ordering::Less,
                    (true, true) => b
                        .score
                        .cmp(&a.score)
                        .then_with(|| b.name_score.cmp(&a.name_score)),
                }
            }

            #[inline]
            fn record_if_better(m: &mut [DiffScore; NUM_CANDIDATE_PER_DST], o: DiffScore) {
                let mut worst = 0usize;
                for i in 1..NUM_CANDIDATE_PER_DST {
                    if score_compare(&m[i], &m[worst]) == std::cmp::Ordering::Greater {
                        worst = i;
                    }
                }
                if score_compare(&m[worst], &o) == std::cmp::Ordering::Greater {
                    m[worst] = o;
                }
            }

            let mut matrix: Vec<DiffScore> =
                Vec::with_capacity(unmatched_dsts.len() * NUM_CANDIDATE_PER_DST);
            for &di in &unmatched_dsts {
                let d_mode = dsts[di].mode;
                let d_id = dsts[di].id;
                let d_cat = d_mode & 0o170000;
                let Some(dt) = hash_cache.get(&(d_mode, d_id)).and_then(|v| v.as_ref()) else {
                    continue;
                };
                let mut slots = [DiffScore::EMPTY; NUM_CANDIDATE_PER_DST];
                for &si in &eligible_srcs {
                    let s = &srcs[si];
                    if (s.mode & 0o170000) != d_cat {
                        continue;
                    }
                    if s.is_broken && dsts[di].is_broken && s.path == dsts[di].path {
                        continue;
                    }
                    let is_ren = !s.copy_only && !s.consumed;
                    if !is_ren && !detect_copies {
                        continue;
                    }
                    let min_score = if is_ren {
                        min_rename_score
                    } else {
                        min_copy_score
                    };
                    let Some(st) = hash_cache.get(&(s.mode, s.id)).and_then(|v| v.as_ref()) else {
                        continue;
                    };
                    let score = st.similarity_raw(dt, min_score);
                    let name_score = if path_basename(&s.path) == path_basename(&dsts[di].path) {
                        common_suffix_components(&s.path, &dsts[di].path)
                    } else {
                        0
                    };
                    record_if_better(
                        &mut slots,
                        DiffScore {
                            src_idx: si,
                            dst_idx: di,
                            score,
                            name_score,
                            used: true,
                        },
                    );
                }
                matrix.extend_from_slice(&slots);
            }

            matrix.sort_by(score_compare);

            let allow_zero = min_rename_score == 0 || (detect_copies && min_copy_score == 0);
            for sp in matrix {
                if !sp.used || (!allow_zero && sp.score == 0) {
                    break;
                }
                if dsts[sp.dst_idx].matched {
                    continue;
                }
                let pct = ((sp.score * 100) / MAX_SCORE).min(100) as u8;
                let is_ren = !srcs[sp.src_idx].copy_only && !srcs[sp.src_idx].consumed;
                if is_ren && sp.score >= min_rename_score {
                    srcs[sp.src_idx].consumed = true;
                    dsts[sp.dst_idx].matched = true;
                    pairings.push((sp.src_idx, sp.dst_idx, false, pct));
                } else if detect_copies && sp.score >= min_copy_score {
                    dsts[sp.dst_idx].matched = true;
                    pairings.push((sp.src_idx, sp.dst_idx, true, pct));
                }
            }
        }
    }

    if pairings.is_empty() {
        return Ok(());
    }

    // -----------------------------------------------------------------------
    // Broken-pair reconciliation (Cases A / B / C for `-B` + `-M`/`-C`)
    // -----------------------------------------------------------------------
    let paired_add_paths: HashSet<Vec<u8>> = pairings
        .iter()
        .filter(|&&(_, di, _, _)| dsts[di].is_broken)
        .map(|&(_, di, _, _)| dsts[di].path.clone())
        .collect();
    let paired_del_paths: HashSet<Vec<u8>> = pairings
        .iter()
        .filter(|&&(si, _, is_copy, _)| !is_copy && srcs[si].is_broken)
        .map(|&(si, _, _, _)| srcs[si].path.clone())
        .collect();

    // Case B: If `D(P)` came from a broken pair and was paired as a rename source while its
    // sibling `A(P)` was NOT paired, `P` did not disappear — demote the pairing to a Copy so
    // `D(P) + A(P)` recombine back into `T100 P` / `M<score> P`.
    for &mut (si, _, ref mut is_copy, _) in &mut pairings {
        if !*is_copy && srcs[si].is_broken && !paired_add_paths.contains(&srcs[si].path) {
            *is_copy = true;
        }
    }

    let mut drop_idx = HashSet::new();
    for &(si, di, is_copy, _) in &pairings {
        drop_idx.insert(dsts[di].file_idx);
        if !is_copy {
            if let Some(d_i) = srcs[si].del_idx {
                drop_idx.insert(d_i);
            }
        }
    }

    // Case C: If `A(P)` from a broken pair WAS paired as the destination of another file while
    // `D(P)` was NOT paired as a rename source, drop the leftover `D(P)` (the old content of `P`
    // was overwritten by the renamed/copied file).
    for s in &srcs {
        if s.is_broken
            && !paired_del_paths.contains(&s.path)
            && paired_add_paths.contains(&s.path)
        {
            if let Some(d_i) = s.del_idx {
                drop_idx.insert(d_i);
            }
        }
    }

    let mut out = Vec::with_capacity(files.len());
    for (i, f) in files.drain(..).enumerate() {
        if !drop_idx.contains(&i) {
            out.push(f);
        }
    }
    for (si, di, is_copy, sim) in pairings {
        let s = &srcs[si];
        let d = &dsts[di];
        // Same-path identical rename cancellation (`t4058.4`): pairing `D(P, m, id)` with
        // `A(P, m, id)` cancels out as unchanged!
        if !is_copy && s.path == d.path && s.mode == d.mode && s.id == d.id {
            continue;
        }
        let status = if is_copy {
            DiffStatus::Copied
        } else if s.path == d.path {
            if (s.mode & 0o170000) != (d.mode & 0o170000) {
                DiffStatus::TypeChanged
            } else {
                DiffStatus::Modified
            }
        } else {
            DiffStatus::Renamed
        };
        let (old_b, new_b) = if need_hunks {
            let ob = payload_cache
                .get(&(s.mode, s.id))
                .and_then(|v| v.clone())
                .or_else(|| extra.read_payload(odb, Some(s.mode), Some(&s.id)))
                .unwrap_or_default();
            let nb = payload_cache
                .get(&(d.mode, d.id))
                .and_then(|v| v.clone())
                .or_else(|| extra.read_payload(odb, Some(d.mode), Some(&d.id)))
                .unwrap_or_default();
            (ob, nb)
        } else {
            (Vec::new(), Vec::new())
        };
        let mut df = build_diff_file_from_payloads(
            Some(s.path.clone()),
            Some(d.path.clone()),
            Some(s.mode),
            Some(d.mode),
            Some(s.id),
            Some(d.id),
            &old_b,
            &new_b,
            status,
            cli_opts,
            diff_opts,
            need_hunks,
        )?;
        if matches!(status, DiffStatus::Renamed | DiffStatus::Copied) {
            df.similarity = Some(sim);
        }
        out.push(df);
    }

    out.sort_by(|a, b| {
        let ap = a
            .new_path
            .as_deref()
            .or(a.old_path.as_deref())
            .unwrap_or(b"");
        let bp = b
            .new_path
            .as_deref()
            .or(b.old_path.as_deref())
            .unwrap_or(b"");
        ap.cmp(bp).then_with(|| a.old_path.cmp(&b.old_path))
    });
    *files = out;
    Ok(())
}

/// Mirrors Git's `diffcore-rename.c` `rename_used` countdown: when one deleted source path is
/// paired with multiple added destinations (so one is `Renamed` and the rest are `Copied`), Git
/// emits `Copied` for every earlier destination in output order and `Renamed` for the LAST one.
fn normalize_shared_rename_copy_sources(files: &mut [DiffFile]) {
    let mut groups: HashMap<Vec<u8>, Vec<usize>> = HashMap::new();
    for (i, f) in files.iter().enumerate() {
        if matches!(f.status, DiffStatus::Renamed | DiffStatus::Copied) {
            if let Some(ref op) = f.old_path {
                groups.entry(op.clone()).or_default().push(i);
            }
        }
    }
    for idxs in groups.values() {
        if idxs.len() < 2 {
            continue;
        }
        let has_rename = idxs.iter().any(|&i| files[i].status == DiffStatus::Renamed);
        if has_rename {
            let last = *idxs.last().unwrap();
            for &i in idxs {
                files[i].status = if i == last {
                    DiffStatus::Renamed
                } else {
                    DiffStatus::Copied
                };
            }
        }
    }
}
