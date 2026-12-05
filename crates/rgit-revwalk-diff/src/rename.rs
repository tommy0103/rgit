//! Rename and copy detection over a set of diff entries (`diffcore-delta` similarity
//! scoring, exact OID matching with basename tie-breaking, and bounded inexact matrix).

use crate::diff::{diff_blobs, is_binary_blob, DiffFile, DiffOptions, DiffStatus};
use crate::error::{Error, Result};
use rgit_object::{ObjectId, ObjectKind};
use rgit_odb_pack::Odb;
use std::collections::{HashMap, HashSet};

/// Prime modulus matching Git's `HASHBASE` in `diffcore-delta.c`.
const HASHBASE: u32 = 107_927;
/// Git's internal `MAX_SCORE` (`diff.h`).
const MAX_SCORE: u64 = 60_000;
/// Maximum candidate sources retained per destination in Git's `diffcore-rename.c`.
const NUM_CANDIDATE_PER_DST: usize = 4;

/// Rename/copy detection configuration.
#[derive(Clone, Debug)]
pub struct RenameOptions {
    /// Minimum similarity percentage for a rename (0-100).
    pub rename_threshold: u8,
    /// Minimum similarity percentage for a copy (0-100).
    pub copy_threshold: u8,
    /// Also consider unmodified files as copy sources (`-C --find-copies-harder`).
    pub find_copies_harder: bool,
    /// Cap on candidate pairs examined (rename matrix size, matching `diff.renameLimit`).
    pub max_candidates: usize,
}

impl Default for RenameOptions {
    fn default() -> Self {
        RenameOptions {
            rename_threshold: 50,
            copy_threshold: 50,
            find_copies_harder: false,
            max_candidates: 1000,
        }
    }
}

/// An unmodified file in the old tree eligible as a copy source under `--find-copies-harder`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnmodifiedSource {
    /// Repository-relative path.
    pub path: Vec<u8>,
    /// Octal file mode (`0o100644`, `0o100755`, `0o120000`, `0o160000`).
    pub mode: u32,
    /// Object ID in the old tree.
    pub id: ObjectId,
}

/// Chunk-fingerprint table computed by Git's `diffcore-delta.c` `hash_chars`.
#[derive(Clone, Debug)]
struct SpanHashTable {
    /// Maps chunk hash (`0..HASHBASE`) -> total bytes hashed into that bucket.
    counts: HashMap<u32, u64>,
    /// Raw byte length of the source buffer (used as denominator `max_size`).
    raw_len: usize,
}

impl SpanHashTable {
    /// Computes Git's `diffcore-delta.c` `hash_chars` fingerprint over `data`:
    /// - Strips `\r` immediately preceding `\n`.
    /// - Accumulates rolling 64-bit `(accum1, accum2)` rotating left by 7 bits per byte.
    /// - Emits a chunk into bucket `(accum1 + accum2 * 0x61) % 107927` whenever `n == 64`
    ///   or `c == b'\n'`, crediting `n` bytes to that bucket.
    /// - Matches upstream Git's exact tail behavior (a trailing partial chunk of `< 64`
    ///   bytes not terminated by `\n` is not emitted).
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

    /// Computes Git's raw similarity score (`0..=MAX_SCORE`, where `MAX_SCORE = 60_000`)
    /// between `self` (source) and `dst`, matching `diffcore-rename.c`'s `estimate_similarity`.
    ///
    /// Returns `0` early if the raw size ratio makes `min_score` impossible to achieve.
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
        // Iterate the smaller map for O(min(|S|, |D|)).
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

    /// Computes Git's similarity percentage (`0..=100`) between `self` (source) and `dst`.
    ///
    /// Returns `0` early if the raw size ratio makes `min_threshold` impossible to achieve.
    fn similarity_pct(&self, dst: &SpanHashTable, min_threshold: u8) -> u8 {
        let min_score = (min_threshold as u64) * MAX_SCORE / 100;
        let score = self.similarity_raw(dst, min_score);
        let pct = (score * 100) / MAX_SCORE;
        pct.min(100) as u8
    }
}

/// Computes Git's `diffcore-delta` 64-byte/line chunk fingerprint similarity percentage
/// (`0..=100`) between two blob payloads.
pub fn similarity_score(src: &[u8], dst: &[u8]) -> u8 {
    if src == dst {
        return 100;
    }
    let s = SpanHashTable::from_bytes(src);
    let d = SpanHashTable::from_bytes(dst);
    s.similarity_pct(&d, 0)
}

/// Returns the file-type category used by Git's `S_IFMT` compatibility check for renames/copies.
/// Regular files (`100644` and `100755`) are mutually compatible; symlinks (`120000`) only pair
/// with symlinks; gitlinks (`160000`) only pair with gitlinks.
#[inline]
fn mode_category(mode: Option<u32>) -> u32 {
    match mode {
        Some(m) => m & 0o170000,
        None => 0,
    }
}

/// Returns the basename slice (portion after the last `/`) of a repository-relative path.
#[inline]
fn basename(path: &[u8]) -> &[u8] {
    match path.iter().rposition(|&b| b == b'/') {
        Some(pos) => &path[pos + 1..],
        None => path,
    }
}

/// Computes Git's `basename_same(one, two)` tie-break score in `diffcore-rename.c`:
/// returns `0` if basenames differ, or the count of identical trailing path components
/// (starting at the basename) when basenames match.
#[inline]
fn basename_same_score(a: &[u8], b: &[u8]) -> usize {
    if basename(a) != basename(b) {
        return 0;
    }
    let mut score = 0usize;
    let mut ai = a.len();
    let mut bi = b.len();
    while ai > 0 && bi > 0 {
        let a_prev = a[..ai].iter().rposition(|&c| c == b'/');
        let b_prev = b[..bi].iter().rposition(|&c| c == b'/');
        let a_start = a_prev.map_or(0, |p| p + 1);
        let b_start = b_prev.map_or(0, |p| p + 1);
        if &a[a_start..ai] != &b[b_start..bi] {
            break;
        }
        score += 1;
        match (a_prev, b_prev) {
            (Some(ap), Some(bp)) => {
                ai = ap;
                bi = bp;
            }
            _ => break,
        }
    }
    score
}

/// Returns the canonical sort key path for a `DiffFile` (matching Git's `diff_rename` output
/// order, where paired entries sort by their destination `new_path` and deletions sort by
/// `old_path`).
#[inline]
fn diff_file_sort_path(f: &DiffFile) -> &[u8] {
    f.new_path
        .as_deref()
        .or(f.old_path.as_deref())
        .unwrap_or(b"")
}

/// Internal candidate source for rename/copy detection.
#[derive(Clone, Debug)]
struct CandidateSource {
    /// Repository-relative path in the old tree.
    path: Vec<u8>,
    /// Mode in the old tree.
    mode: u32,
    /// Object ID in the old tree.
    id: ObjectId,
    /// If this source came from a `Deleted` entry in `files`, its original index in `files`.
    deleted_file_idx: Option<usize>,
    /// True once a `Deleted` source has been consumed as a rename (a single deletion can only
    /// be renamed once, though under `-C` it may still serve as a copy source).
    consumed_as_rename: bool,
    /// True when this source is a non-deleted file (modified or unmodified) usable only for
    /// copy detection (`-C`).
    copy_only: bool,
}

/// Internal candidate destination (`Added` entry in `files`).
#[derive(Clone, Debug)]
struct CandidateDest {
    /// Original index of the `Added` entry in `files`.
    file_idx: usize,
    path: Vec<u8>,
    mode: u32,
    id: ObjectId,
    matched: bool,
}

/// A selected rename or copy pairing before rebuilding `files`.
#[derive(Clone, Debug)]
struct Pairing {
    src_idx: usize,
    dst_idx: usize,
    is_copy: bool,
    similarity: u8,
}

/// Rewrites `files` in place, pairing deletions with additions into exact 100% OID renames
/// (with basename tie-breaking) and filling in `status`/`similarity`.
///
/// For full inexact blob similarity scoring, `-C` copy detection, `--find-copies-harder`, and
/// hunk recomputation for paired inexact renames/copies, call [`detect_renames_with_odb`].
pub fn detect_renames(files: &mut Vec<DiffFile>, options: &RenameOptions) -> Result<()> {
    detect_renames_impl(None, files, &[], options, false, None)
}

/// Full rename and copy detection backed by `odb`:
/// 1. Runs exact 100% OID matching first with basename tie-breaking (matching Git's
///    `find_exact_renames` — exact matching is NEVER suppressed by `max_candidates`).
/// 2. When `detect_copies` is true, also considers modified files and (when
///    `options.find_copies_harder` is true) `unmodified_sources` as copy sources.
/// 3. Checks `options.max_candidates` against the remaining inexact matrix (`n_src * n_dst >
///    limit * limit`, matching Git's `diff.renameLimit`), skipping inexact scoring when the cap
///    is exceeded.
/// 4. Scores remaining `(src, dst)` pairs using Git's `diffcore-delta` 64-byte/line chunk
///    fingerprinting, performs greedy best-score pairing with deterministic tie-breaking, and
///    recomputes `hunks` and `binary` via `diff_blobs` for paired inexact renames/copies.
pub fn detect_renames_with_odb(
    odb: &Odb,
    files: &mut Vec<DiffFile>,
    unmodified_sources: &[UnmodifiedSource],
    options: &RenameOptions,
    detect_copies: bool,
    diff_options: &DiffOptions,
) -> Result<()> {
    detect_renames_impl(
        Some(odb),
        files,
        unmodified_sources,
        options,
        detect_copies,
        Some(diff_options),
    )
}

fn detect_renames_impl(
    odb: Option<&Odb>,
    files: &mut Vec<DiffFile>,
    unmodified_sources: &[UnmodifiedSource],
    options: &RenameOptions,
    detect_copies: bool,
    diff_options: Option<&DiffOptions>,
) -> Result<()> {
    if files.is_empty() {
        return Ok(());
    }

    // Collect candidate sources and destinations.
    let mut sources: Vec<CandidateSource> = Vec::new();
    let mut dests: Vec<CandidateDest> = Vec::new();

    for (idx, f) in files.iter().enumerate() {
        match f.status {
            DiffStatus::Deleted => {
                if let (Some(path), Some(mode), Some(id)) =
                    (f.old_path.as_ref(), f.old_mode, f.old_id)
                {
                    sources.push(CandidateSource {
                        path: path.clone(),
                        mode,
                        id,
                        deleted_file_idx: Some(idx),
                        consumed_as_rename: false,
                        copy_only: false,
                    });
                }
            }
            DiffStatus::Added => {
                if let (Some(path), Some(mode), Some(id)) =
                    (f.new_path.as_ref(), f.new_mode, f.new_id)
                {
                    dests.push(CandidateDest {
                        file_idx: idx,
                        path: path.clone(),
                        mode,
                        id,
                        matched: false,
                    });
                }
            }
            DiffStatus::Modified if detect_copies => {
                if let (Some(path), Some(mode), Some(id)) =
                    (f.old_path.as_ref(), f.old_mode, f.old_id)
                {
                    sources.push(CandidateSource {
                        path: path.clone(),
                        mode,
                        id,
                        deleted_file_idx: None,
                        consumed_as_rename: false,
                        copy_only: true,
                    });
                }
            }
            _ => {}
        }
    }

    if detect_copies && options.find_copies_harder {
        for u in unmodified_sources {
            sources.push(CandidateSource {
                path: u.path.clone(),
                mode: u.mode,
                id: u.id,
                deleted_file_idx: None,
                consumed_as_rename: false,
                copy_only: true,
            });
        }
    }

    if dests.is_empty() || sources.is_empty() {
        return Ok(());
    }

    let mut pairings: Vec<Pairing> = Vec::new();

    // -----------------------------------------------------------------------
    // Pass 1: Exact 100% OID matching with basename tie-breaking.
    // -----------------------------------------------------------------------
    // Index sources by `(ObjectId, mode_category)` for O(1) lookup.
    let mut by_oid_cat: HashMap<(ObjectId, u32), Vec<usize>> = HashMap::new();
    for (si, s) in sources.iter().enumerate() {
        by_oid_cat
            .entry((s.id, mode_category(Some(s.mode))))
            .or_default()
            .push(si);
    }

    // Sub-pass 1a: Exact OID + matching basename (prefers unconsumed deleted rename sources
    // over copy sources, then deterministic path order).
    for di in 0..dests.len() {
        if dests[di].matched {
            continue;
        }
        let key = (dests[di].id, mode_category(Some(dests[di].mode)));
        let Some(cands) = by_oid_cat.get(&key) else {
            continue;
        };
        let dst_base = basename(&dests[di].path);
        let best_src = cands
            .iter()
            .copied()
            .filter(|&si| {
                let s = &sources[si];
                if basename(&s.path) != dst_base {
                    return false;
                }
                if s.copy_only {
                    detect_copies
                } else {
                    !s.consumed_as_rename || detect_copies
                }
            })
            .min_by(|&a, &b| {
                let sa = &sources[a];
                let sb = &sources[b];
                // Prefer unconsumed deleted sources (true rename) over copy sources,
                // then tie-break deterministically by source path.
                let a_is_rename = !sa.copy_only && !sa.consumed_as_rename;
                let b_is_rename = !sb.copy_only && !sb.consumed_as_rename;
                b_is_rename
                    .cmp(&a_is_rename)
                    .then_with(|| sa.path.cmp(&sb.path))
            });

        if let Some(si) = best_src {
            let is_copy = sources[si].copy_only || sources[si].consumed_as_rename;
            if !is_copy {
                sources[si].consumed_as_rename = true;
            }
            dests[di].matched = true;
            pairings.push(Pairing {
                src_idx: si,
                dst_idx: di,
                is_copy,
                similarity: 100,
            });
        }
    }

    // Sub-pass 1b: Exact OID without requiring matching basename.
    for di in 0..dests.len() {
        if dests[di].matched {
            continue;
        }
        let key = (dests[di].id, mode_category(Some(dests[di].mode)));
        let Some(cands) = by_oid_cat.get(&key) else {
            continue;
        };
        let best_src = cands
            .iter()
            .copied()
            .filter(|&si| {
                let s = &sources[si];
                if s.copy_only {
                    detect_copies
                } else {
                    !s.consumed_as_rename || detect_copies
                }
            })
            .min_by(|&a, &b| {
                let sa = &sources[a];
                let sb = &sources[b];
                let a_is_rename = !sa.copy_only && !sa.consumed_as_rename;
                let b_is_rename = !sb.copy_only && !sb.consumed_as_rename;
                b_is_rename
                    .cmp(&a_is_rename)
                    .then_with(|| sa.path.cmp(&sb.path))
            });

        if let Some(si) = best_src {
            let is_copy = sources[si].copy_only || sources[si].consumed_as_rename;
            if !is_copy {
                sources[si].consumed_as_rename = true;
            }
            dests[di].matched = true;
            pairings.push(Pairing {
                src_idx: si,
                dst_idx: di,
                is_copy,
                similarity: 100,
            });
        }
    }

    // -----------------------------------------------------------------------
    // Pass 2: Inexact similarity scoring (only when an ODB is provided).
    // -----------------------------------------------------------------------
    if let Some(odb) = odb {
        let remaining_dsts: Vec<usize> = (0..dests.len())
            .filter(|&di| !dests[di].matched && mode_category(Some(dests[di].mode)) != 0o160000)
            .collect();

        // Eligible inexact sources: unconsumed deleted files (for rename), plus (when
        // `detect_copies` is true) all non-gitlink sources (including consumed deleted,
        // modified, and unmodified).
        let remaining_srcs: Vec<usize> = (0..sources.len())
            .filter(|&si| {
                let s = &sources[si];
                if mode_category(Some(s.mode)) == 0o160000 {
                    return false;
                }
                if detect_copies {
                    true
                } else {
                    !s.copy_only && !s.consumed_as_rename
                }
            })
            .collect();

        if !remaining_dsts.is_empty() && !remaining_srcs.is_empty() {
            // Enforce `options.max_candidates` cap matching Git's `diff.renameLimit`:
            // `num_src * num_dst <= max_candidates * max_candidates`.
            let limit = options.max_candidates;
            let matrix_area = (remaining_srcs.len() as u128) * (remaining_dsts.len() as u128);
            let max_area = (limit as u128) * (limit as u128);

            if limit > 0 && matrix_area <= max_area {
                // Lazy cache of loaded blob payloads & their SpanHashTables keyed by ObjectId.
                let mut blob_cache: HashMap<ObjectId, Vec<u8>> = HashMap::new();
                let mut hash_cache: HashMap<ObjectId, SpanHashTable> = HashMap::new();

                let mut load_hash = |id: ObjectId| -> Result<()> {
                    if !hash_cache.contains_key(&id) {
                        let data = read_blob_bytes(odb, &id)?;
                        let table = SpanHashTable::from_bytes(&data);
                        blob_cache.insert(id, data);
                        hash_cache.insert(id, table);
                    }
                    Ok(())
                };

                for &si in &remaining_srcs {
                    load_hash(sources[si].id)?;
                }
                for &di in &remaining_dsts {
                    load_hash(dests[di].id)?;
                }

                // Git `diffcore-rename.c` inexact rename/copy matrix:
                // - Retains at most `NUM_CANDIDATE_PER_DST = 4` candidate sources per
                //   destination via `record_if_better` (keeping `score` in `0..=MAX_SCORE`
                //   and `name_score` via `basename_same_score`).
                // - Sorts the flattened `dst_cnt * 4` matrix by `(score desc, name_score desc)`
                //   (matching `score_compare` + stable sort) and greedily pairs entries meeting
                //   the raw `minimum_score` threshold.
                #[derive(Clone, Copy, Debug)]
                struct DiffScore {
                    src_idx: usize,
                    dst_idx: usize,
                    /// Raw similarity in `0..=MAX_SCORE` (`60_000`).
                    score: u64,
                    /// `basename_same_score` tie-breaker.
                    name_score: usize,
                    /// `false` for unused slots (`dst < 0` in Git).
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

                /// Matches Git's `score_compare(a, b)`:
                /// returns `Ordering::Greater` if `a` is WORSE than `b` (sorts after `b`),
                /// `Ordering::Less` if `a` is BETTER than `b` (sorts before `b`),
                /// and `Ordering::Equal` when `(score, name_score)` tie (or both are empty).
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

                /// Matches Git's `record_if_better(m, o)`: finds the first worst slot in
                /// `m[0..NUM_CANDIDATE_PER_DST]` under strict `score_compare > 0` and replaces
                /// it if `o` is strictly better.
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

                let min_rename_score = (options.rename_threshold as u64) * MAX_SCORE / 100;
                let min_copy_score = (options.copy_threshold as u64) * MAX_SCORE / 100;
                let mut matrix: Vec<DiffScore> =
                    Vec::with_capacity(remaining_dsts.len() * NUM_CANDIDATE_PER_DST);

                for &di in &remaining_dsts {
                    let dst = &dests[di];
                    let dst_cat = mode_category(Some(dst.mode));
                    let dst_table = &hash_cache[&dst.id];
                    let mut slots = [DiffScore::EMPTY; NUM_CANDIDATE_PER_DST];

                    for &si in &remaining_srcs {
                        let src = &sources[si];
                        if mode_category(Some(src.mode)) != dst_cat {
                            continue;
                        }
                        let is_rename_cand = !src.copy_only && !src.consumed_as_rename;
                        let min_score = if is_rename_cand {
                            min_rename_score
                        } else {
                            min_copy_score
                        };
                        let src_table = &hash_cache[&src.id];
                        let score = src_table.similarity_raw(dst_table, min_score);
                        let name_score = basename_same_score(&src.path, &dst.path);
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

                // Stable sort matching Git's `QSORT(mx, dst_cnt * NUM_CANDIDATE_PER_DST, score_compare)`.
                matrix.sort_by(score_compare);

                // Greedy best-score pairing (`find_renames`):
                // Prefer pairing unconsumed deleted sources as renames; if a deleted source
                // was already consumed as a rename (or is copy_only), it can still satisfy a
                // copy when `detect_copies` is true and `score >= min_copy_score`.
                for sp in matrix {
                    if !sp.used || sp.score == 0 {
                        break;
                    }
                    if dests[sp.dst_idx].matched {
                        continue;
                    }
                    let pct = ((sp.score * 100) / MAX_SCORE).min(100) as u8;
                    let src = &mut sources[sp.src_idx];
                    if !src.copy_only && !src.consumed_as_rename {
                        if sp.score >= min_rename_score {
                            src.consumed_as_rename = true;
                            dests[sp.dst_idx].matched = true;
                            pairings.push(Pairing {
                                src_idx: sp.src_idx,
                                dst_idx: sp.dst_idx,
                                is_copy: false,
                                similarity: pct,
                            });
                        }
                    } else if detect_copies && sp.score >= min_copy_score {
                        dests[sp.dst_idx].matched = true;
                        pairings.push(Pairing {
                            src_idx: sp.src_idx,
                            dst_idx: sp.dst_idx,
                            is_copy: true,
                            similarity: pct,
                        });
                    }
                }

                // Match Git's `diffcore-rename.c` convention when a deleted source produces
                // multiple exact-100% pairings under `-C`: the lexicographically last
                // destination gets `Renamed` and earlier destinations get `Copied`.
                normalize_deleted_multi_pairings(&sources, &dests, &mut pairings);

                // Rebuild `files` using cached blobs to recompute hunks for paired inexact
                // renames/copies.
                apply_pairings(
                    files,
                    &sources,
                    &dests,
                    &pairings,
                    Some(odb),
                    Some(&blob_cache),
                    diff_options,
                )?;
                return Ok(());
            }
        }
    }

    normalize_deleted_multi_pairings(&sources, &dests, &mut pairings);

    // Apply pairings (exact pass only, or inexact skipped due to cap/no ODB).
    apply_pairings(files, &sources, &dests, &pairings, odb, None, diff_options)
}

/// When a single deleted source spawns both a `Renamed` and one or more `Copied` destinations
/// (under `-C`) with identical top similarity (e.g. multiple 100% copies of a deleted file),
/// Git marks the last destination in output path order as `Renamed` and earlier ones as
/// `Copied`. When scores differ, the highest-scoring pairing remains `Renamed`.
fn normalize_deleted_multi_pairings(
    sources: &[CandidateSource],
    dests: &[CandidateDest],
    pairings: &mut [Pairing],
) {
    let mut by_src: HashMap<usize, Vec<usize>> = HashMap::new();
    for (pi, p) in pairings.iter().enumerate() {
        if !sources[p.src_idx].copy_only {
            by_src.entry(p.src_idx).or_default().push(pi);
        }
    }
    for indices in by_src.values() {
        if indices.len() <= 1 {
            continue;
        }
        // Only adjust if at least one pairing for this deleted source is a Rename.
        if !indices.iter().any(|&pi| !pairings[pi].is_copy) {
            continue;
        }
        // Choose the best candidate to be the single `Renamed` entry: highest similarity,
        // breaking ties by matching basename, then largest destination path (matching Git's
        // `diffcore-rename.c` last-consumer-becomes-rename behavior).
        let rename_pi = *indices
            .iter()
            .max_by(|&&a, &&b| {
                let pa = &pairings[a];
                let pb = &pairings[b];
                let sa = &sources[pa.src_idx];
                let da = &dests[pa.dst_idx];
                let db = &dests[pb.dst_idx];
                let a_base = basename(&sa.path) == basename(&da.path);
                let b_base = basename(&sa.path) == basename(&db.path);
                pa.similarity
                    .cmp(&pb.similarity)
                    .then_with(|| a_base.cmp(&b_base))
                    .then_with(|| da.path.cmp(&db.path))
            })
            .unwrap();
        for &pi in indices {
            pairings[pi].is_copy = pi != rename_pi;
        }
    }
}

fn read_blob_bytes(odb: &Odb, id: &ObjectId) -> Result<Vec<u8>> {
    let obj = odb
        .read(id)?
        .ok_or_else(|| Error::Other(format!("missing blob object {}", id)))?;
    if obj.kind() != ObjectKind::Blob {
        return Err(Error::Other(format!(
            "expected blob object {}, got {:?}",
            id,
            obj.kind()
        )));
    }
    Ok(obj.into_data())
}

fn apply_pairings(
    files: &mut Vec<DiffFile>,
    sources: &[CandidateSource],
    dests: &[CandidateDest],
    pairings: &[Pairing],
    odb: Option<&Odb>,
    blob_cache: Option<&HashMap<ObjectId, Vec<u8>>>,
    diff_options: Option<&DiffOptions>,
) -> Result<()> {
    if pairings.is_empty() {
        return Ok(());
    }

    let mut removed_indices: HashSet<usize> = HashSet::new();
    for p in pairings {
        removed_indices.insert(dests[p.dst_idx].file_idx);
        if !p.is_copy {
            if let Some(del_idx) = sources[p.src_idx].deleted_file_idx {
                removed_indices.insert(del_idx);
            }
        }
    }

    let mut result: Vec<DiffFile> = Vec::with_capacity(files.len());
    for (idx, f) in files.drain(..).enumerate() {
        if !removed_indices.contains(&idx) {
            result.push(f);
        }
    }

    let default_opts = DiffOptions::default();
    let opts = diff_options.unwrap_or(&default_opts);

    for p in pairings {
        let src = &sources[p.src_idx];
        let dst = &dests[p.dst_idx];
        let status = if p.is_copy {
            DiffStatus::Copied
        } else {
            DiffStatus::Renamed
        };

        let (hunks, binary) = if src.id == dst.id {
            // Exact OID match: no content hunks, but check binary flag if ODB is available
            // (Git reports `Bin` in `--stat` and `-\t-` in `--numstat` for binary renames).
            let bin = if mode_category(Some(src.mode)) == 0o160000 {
                false
            } else if let Some(cache) = blob_cache {
                if let Some(b) = cache.get(&src.id) {
                    !opts.text && is_binary_blob(b)
                } else if let Some(odb) = odb {
                    let b = read_blob_bytes(odb, &src.id)?;
                    !opts.text && is_binary_blob(&b)
                } else {
                    false
                }
            } else if let Some(odb) = odb {
                let b = read_blob_bytes(odb, &src.id)?;
                !opts.text && is_binary_blob(&b)
            } else {
                false
            };
            (Vec::new(), bin)
        } else if let Some(odb) = odb {
            let old_owned;
            let old_bytes: &[u8] = if let Some(b) = blob_cache.and_then(|c| c.get(&src.id)) {
                b.as_slice()
            } else {
                old_owned = read_blob_bytes(odb, &src.id)?;
                &old_owned
            };
            let new_owned;
            let new_bytes: &[u8] = if let Some(b) = blob_cache.and_then(|c| c.get(&dst.id)) {
                b.as_slice()
            } else {
                new_owned = read_blob_bytes(odb, &dst.id)?;
                &new_owned
            };
            let bin = !opts.text && (is_binary_blob(old_bytes) || is_binary_blob(new_bytes));
            let hunks = if bin {
                Vec::new()
            } else {
                diff_blobs(old_bytes, new_bytes, opts)?
            };
            (hunks, bin)
        } else {
            (Vec::new(), false)
        };

        result.push(DiffFile {
            old_path: Some(src.path.clone()),
            new_path: Some(dst.path.clone()),
            old_mode: Some(src.mode),
            new_mode: Some(dst.mode),
            old_id: Some(src.id),
            new_id: Some(dst.id),
            status,
            similarity: Some(p.similarity),
            hunks,
            binary,
        });
    }

    // Sort deterministically by destination path (falling back to old_path for deletions),
    // matching Git's diff output order.
    result.sort_by(|a, b| {
        diff_file_sort_path(a)
            .cmp(diff_file_sort_path(b))
            .then_with(|| a.old_path.cmp(&b.old_path))
    });

    *files = result;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_odb(label: &str) -> (PathBuf, Odb) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "rgit_rename_test_{}_{}_{}",
            label,
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        let odb = Odb::open(&dir).unwrap();
        (dir, odb)
    }

    fn make_deleted(path: &[u8], mode: u32, id: ObjectId) -> DiffFile {
        DiffFile {
            old_path: Some(path.to_vec()),
            new_path: None,
            old_mode: Some(mode),
            new_mode: None,
            old_id: Some(id),
            new_id: None,
            status: DiffStatus::Deleted,
            similarity: None,
            hunks: Vec::new(),
            binary: false,
        }
    }

    fn make_added(path: &[u8], mode: u32, id: ObjectId) -> DiffFile {
        DiffFile {
            old_path: None,
            new_path: Some(path.to_vec()),
            old_mode: None,
            new_mode: Some(mode),
            old_id: None,
            new_id: Some(id),
            status: DiffStatus::Added,
            similarity: None,
            hunks: Vec::new(),
            binary: false,
        }
    }

    fn make_modified(
        path: &[u8],
        old_mode: u32,
        new_mode: u32,
        old_id: ObjectId,
        new_id: ObjectId,
    ) -> DiffFile {
        DiffFile {
            old_path: Some(path.to_vec()),
            new_path: Some(path.to_vec()),
            old_mode: Some(old_mode),
            new_mode: Some(new_mode),
            old_id: Some(old_id),
            new_id: Some(new_id),
            status: DiffStatus::Modified,
            similarity: None,
            hunks: Vec::new(),
            binary: false,
        }
    }

    #[test]
    fn defaults_are_sane() {
        let o = RenameOptions::default();
        assert_eq!(o.rename_threshold, 50);
        assert_eq!(o.copy_threshold, 50);
        assert!(!o.find_copies_harder);
        assert_eq!(o.max_candidates, 1000);
    }

    #[test]
    fn similarity_scorer_matches_git_2_39_5() {
        // Every expected value below was verified directly against `git 2.39.5 diff -M1% --raw`.
        assert_eq!(similarity_score(b"", b""), 100);
        assert_eq!(similarity_score(b"", b"hello\n"), 0);
        assert_eq!(similarity_score(b"a\nb\nc\nd\n", b"d\nc\nb\na\n"), 100);
        assert_eq!(
            similarity_score(
                b"hello world\nfoo bar\nbaz qux\n",
                b"hello world\nfoo bar\nCHANGED\n",
            ),
            71
        );
        assert_eq!(
            similarity_score(
                b"line1\r\nline2\r\nline3\r\nline4\r\n",
                b"line1\nline2\nline3\nline4\n",
            ),
            85
        );
        assert_eq!(
            similarity_score(b"hello world\nfoo", b"hello world\nbar"),
            80
        );
        assert_eq!(
            similarity_score(b"hello world\nfoo", b"hello world\nfooX"),
            75
        );
        assert_eq!(
            similarity_score(b"aaaaaa\nbbbbbbbbbbbb", b"cccccc\nbbbbbbbbbbbb"),
            0
        );
        assert_eq!(
            similarity_score(
                b"line1\nline2\nline3\n",
                b"line1\nline2\nline3\nline4\nline5\n",
            ),
            60
        );
        assert_eq!(
            similarity_score(
                b"line1\nline2\nline3\nline4\nline5\n",
                b"line1\nline2\nline3\n",
            ),
            60
        );

        let base_bin: Vec<u8> = (0u8..=255).chain(0u8..=255).collect();
        let mut mod_bin = base_bin.clone();
        for b in &mut mod_bin[..64] {
            *b ^= 0xFF;
        }
        assert_eq!(similarity_score(&base_bin, &mod_bin), 77);

        let lines100: Vec<u8> = (0..100)
            .flat_map(|i| format!("line_{:04}\n", i).into_bytes())
            .collect();
        let lines50: Vec<u8> = (0..50)
            .flat_map(|i| format!("line_{:04}\n", i).into_bytes())
            .chain((0..50).flat_map(|i| format!("xxxx_{:04}\n", i).into_bytes()))
            .collect();
        let lines49: Vec<u8> = (0..49)
            .flat_map(|i| format!("line_{:04}\n", i).into_bytes())
            .chain((0..51).flat_map(|i| format!("xxxx_{:04}\n", i).into_bytes()))
            .collect();
        assert_eq!(similarity_score(&lines100, &lines50), 50);
        assert_eq!(similarity_score(&lines100, &lines49), 49);
    }

    #[test]
    fn exact_rename_with_basename_tie_breaking_and_mode_compatibility() {
        let oid = ObjectId::from_bytes([0xAB; 20]);
        let mut files = vec![
            make_deleted(b"d1/alpha.txt", 0o100644, oid),
            make_deleted(b"d2/beta.txt", 0o100644, oid),
            make_added(b"x1/beta.txt", 0o100644, oid),
            make_added(b"x2/alpha.txt", 0o100755, oid),
            // Symlink with same OID must NOT pair with regular file.
            make_added(b"x3/alpha.txt", 0o120000, oid),
        ];

        detect_renames(&mut files, &RenameOptions::default()).unwrap();
        assert_eq!(files.len(), 3);

        // Sorted by destination path: x1/beta.txt, x2/alpha.txt, x3/alpha.txt
        assert_eq!(files[0].status, DiffStatus::Renamed);
        assert_eq!(files[0].old_path.as_deref(), Some(b"d2/beta.txt".as_slice()));
        assert_eq!(files[0].new_path.as_deref(), Some(b"x1/beta.txt".as_slice()));
        assert_eq!(files[0].similarity, Some(100));

        assert_eq!(files[1].status, DiffStatus::Renamed);
        assert_eq!(
            files[1].old_path.as_deref(),
            Some(b"d1/alpha.txt".as_slice())
        );
        assert_eq!(
            files[1].new_path.as_deref(),
            Some(b"x2/alpha.txt".as_slice())
        );
        assert_eq!(files[1].old_mode, Some(0o100644));
        assert_eq!(files[1].new_mode, Some(0o100755));
        assert_eq!(files[1].similarity, Some(100));

        assert_eq!(files[2].status, DiffStatus::Added);
        assert_eq!(
            files[2].new_path.as_deref(),
            Some(b"x3/alpha.txt".as_slice())
        );
    }

    #[test]
    fn inexact_rename_above_and_below_threshold_recomputes_hunks() {
        let (dir, odb) = temp_odb("inexact_thresh");
        let old_data: Vec<u8> = (1..=20)
            .flat_map(|i| format!("line {:02} of some moderately long content here\n", i).into_bytes())
            .collect();
        let new_data_75: Vec<u8> = (1..=15)
            .flat_map(|i| format!("line {:02} of some moderately long content here\n", i).into_bytes())
            .chain(
                (16..=20)
                    .flat_map(|i| format!("changed {:02} completely different stuff now!\n", i).into_bytes()),
            )
            .collect();
        let old_id = odb.write(ObjectKind::Blob, &old_data).unwrap();
        let new_id = odb.write(ObjectKind::Blob, &new_data_75).unwrap();

        // Above threshold (50% <= 75%): detected as Renamed with similarity 75 and hunks!
        let mut files = vec![
            make_deleted(b"orig.txt", 0o100644, old_id),
            make_added(b"moved.txt", 0o100644, new_id),
        ];
        detect_renames_with_odb(
            &odb,
            &mut files,
            &[],
            &RenameOptions {
                rename_threshold: 50,
                ..RenameOptions::default()
            },
            false,
            &DiffOptions::default(),
        )
        .unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].status, DiffStatus::Renamed);
        assert_eq!(files[0].similarity, Some(75));
        assert_eq!(files[0].hunks.len(), 1);
        assert_eq!(files[0].old_path.as_deref(), Some(b"orig.txt".as_slice()));
        assert_eq!(files[0].new_path.as_deref(), Some(b"moved.txt".as_slice()));

        // Below threshold (76% > 75%): remains separate Deleted + Added.
        let mut files2 = vec![
            make_deleted(b"orig.txt", 0o100644, old_id),
            make_added(b"moved.txt", 0o100644, new_id),
        ];
        detect_renames_with_odb(
            &odb,
            &mut files2,
            &[],
            &RenameOptions {
                rename_threshold: 76,
                ..RenameOptions::default()
            },
            false,
            &DiffOptions::default(),
        )
        .unwrap();
        assert_eq!(files2.len(), 2);
        assert!(files2.iter().any(|f| f.status == DiffStatus::Deleted));
        assert!(files2.iter().any(|f| f.status == DiffStatus::Added));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn copy_detection_and_find_copies_harder() {
        let (dir, odb) = temp_odb("copies");
        let mod_old = b"mod source line 1\nmod source line 2\nmod source line 3\nmod source line 4\n";
        let mod_new = b"mod source line 1\nmod source line 2\nmod source line 3\nmod source line 4 changed\n";
        let unmod_data = b"unmodified source line 1\nunmodified source line 2\nunmodified source line 3\n";
        let unmod_copy = b"unmodified source line 1\nunmodified source line 2\nunmodified source line 3\nextra\n";

        let mod_old_id = odb.write(ObjectKind::Blob, mod_old).unwrap();
        let mod_new_id = odb.write(ObjectKind::Blob, mod_new).unwrap();
        let unmod_id = odb.write(ObjectKind::Blob, unmod_data).unwrap();
        let unmod_copy_id = odb.write(ObjectKind::Blob, unmod_copy).unwrap();

        let unmodified = vec![UnmodifiedSource {
            path: b"unmod.txt".to_vec(),
            mode: 0o100644,
            id: unmod_id,
        }];

        // With -C (find_copies_harder = false): detects copy from modified file, NOT unmodified.
        let mut files_c = vec![
            make_modified(b"modsrc.txt", 0o100644, 0o100644, mod_old_id, mod_new_id),
            make_added(b"modsrc_copy.txt", 0o100644, mod_old_id),
            make_added(b"unmod_copy.txt", 0o100644, unmod_copy_id),
        ];
        detect_renames_with_odb(
            &odb,
            &mut files_c,
            &unmodified,
            &RenameOptions {
                find_copies_harder: false,
                ..RenameOptions::default()
            },
            true,
            &DiffOptions::default(),
        )
        .unwrap();

        let mc = files_c
            .iter()
            .find(|f| f.new_path.as_deref() == Some(b"modsrc_copy.txt".as_slice()))
            .unwrap();
        assert_eq!(mc.status, DiffStatus::Copied);
        assert_eq!(mc.old_path.as_deref(), Some(b"modsrc.txt".as_slice()));
        assert_eq!(mc.similarity, Some(100));

        let uc = files_c
            .iter()
            .find(|f| f.new_path.as_deref() == Some(b"unmod_copy.txt".as_slice()))
            .unwrap();
        assert_eq!(uc.status, DiffStatus::Added);

        // With -C --find-copies-harder: also detects copy from unmodified file with 92% score!
        let mut files_ch = vec![
            make_modified(b"modsrc.txt", 0o100644, 0o100644, mod_old_id, mod_new_id),
            make_added(b"modsrc_copy.txt", 0o100644, mod_old_id),
            make_added(b"unmod_copy.txt", 0o100644, unmod_copy_id),
        ];
        detect_renames_with_odb(
            &odb,
            &mut files_ch,
            &unmodified,
            &RenameOptions {
                find_copies_harder: true,
                ..RenameOptions::default()
            },
            true,
            &DiffOptions::default(),
        )
        .unwrap();

        let uc2 = files_ch
            .iter()
            .find(|f| f.new_path.as_deref() == Some(b"unmod_copy.txt".as_slice()))
            .unwrap();
        assert_eq!(uc2.status, DiffStatus::Copied);
        assert_eq!(uc2.old_path.as_deref(), Some(b"unmod.txt".as_slice()));
        assert_eq!(uc2.similarity, Some(92));
        assert_eq!(uc2.hunks.len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn max_candidates_enforced_after_exact_pass() {
        let (dir, odb) = temp_odb("max_cand");
        let mut base_files = Vec::new();
        for i in 0..3 {
            let old_s = format!("{}\ntail {}\n", format!("base block {}\n", i).repeat(10), i);
            let new_s = if i == 0 {
                old_s.clone() // exact 100% match
            } else {
                format!("{}\nmod {}\n", format!("base block {}\n", i).repeat(10), i)
            };
            let oid_old = odb.write(ObjectKind::Blob, old_s.as_bytes()).unwrap();
            let oid_new = odb.write(ObjectKind::Blob, new_s.as_bytes()).unwrap();
            base_files.push(make_deleted(
                format!("old_{}.txt", i).as_bytes(),
                0o100644,
                oid_old,
            ));
            base_files.push(make_added(
                format!("new_{}.txt", i).as_bytes(),
                0o100644,
                oid_new,
            ));
        }

        // max_candidates = 1: exact match (0) still runs -> leaves 2x2=4 > 1x1=1 -> inexact skipped!
        let mut f1 = base_files.clone();
        detect_renames_with_odb(
            &odb,
            &mut f1,
            &[],
            &RenameOptions {
                max_candidates: 1,
                ..RenameOptions::default()
            },
            false,
            &DiffOptions::default(),
        )
        .unwrap();
        let renamed_1: Vec<_> = f1.iter().filter(|f| f.status == DiffStatus::Renamed).collect();
        assert_eq!(renamed_1.len(), 1);
        assert_eq!(renamed_1[0].old_path.as_deref(), Some(b"old_0.txt".as_slice()));
        assert_eq!(renamed_1[0].new_path.as_deref(), Some(b"new_0.txt".as_slice()));

        // max_candidates = 2: exact match (0) shrinks remaining to 2x2=4 <= 2x2=4 -> all 3 renamed!
        let mut f2 = base_files;
        detect_renames_with_odb(
            &odb,
            &mut f2,
            &[],
            &RenameOptions {
                max_candidates: 2,
                ..RenameOptions::default()
            },
            false,
            &DiffOptions::default(),
        )
        .unwrap();
        let renamed_2: Vec<_> = f2.iter().filter(|f| f.status == DiffStatus::Renamed).collect();
        assert_eq!(renamed_2.len(), 3);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn per_dst_top_4_candidate_cap_and_raw_score_precision() {
        let (dir, odb) = temp_odb("top4_cap");

        // Build 5 sources `s0..s4` and 5 destinations `d0..d4`:
        // - `s0..s3` share 85% with `d_target` AND 95% with their dedicated `d0..d3`.
        // - `s4` shares 75% with `d_target` (still well above 50%) and 0% with `d0..d3`.
        // Under Git's `NUM_CANDIDATE_PER_DST = 4`, `d_target`'s top-4 slots are completely
        // filled by `s0..s3` (85% > 75%), so `s4` is NOT retained for `d_target`. Once
        // `s0..s3` are consumed by `d0..d3` (95%), `d_target` remains `Added` and `s4`
        // remains `Deleted` (rather than greedily pairing `s4 -> d_target` at 75%).
        let shared_85: String = (0..17)
            .map(|i| format!("shared_common_line_{:02}_abcdef0123456789\n", i))
            .collect();
        let shared_75: String = (0..15)
            .map(|i| format!("shared_common_line_{:02}_abcdef0123456789\n", i))
            .collect();

        let mut files = Vec::new();
        for i in 0..4 {
            let unique_src: String = (0..3)
                .map(|j| format!("unique_src_{}_{}_zzzzzzzzzzzzzzzzzzzz\n", i, j))
                .collect();
            let unique_dst: String = (0..2)
                .map(|j| format!("unique_src_{}_{}_zzzzzzzzzzzzzzzzzzzz\n", i, j))
                .chain(std::iter::once(format!(
                    "unique_dst_tail_{}_yyyyyyyyyyyyyyyy\n",
                    i
                )))
                .collect();
            let s_id = odb
                .write(ObjectKind::Blob, format!("{}{}", shared_85, unique_src).as_bytes())
                .unwrap();
            let d_id = odb
                .write(ObjectKind::Blob, format!("{}{}", shared_85, unique_dst).as_bytes())
                .unwrap();
            files.push(make_deleted(format!("s{}.txt", i).as_bytes(), 0o100644, s_id));
            files.push(make_added(format!("d{}.txt", i).as_bytes(), 0o100644, d_id));
        }

        let s4_tail: String = (0..5)
            .map(|j| format!("s4_only_line_{}_xxxxxxxxxxxxxxxxxxxx\n", j))
            .collect();
        let dt_tail: String = (0..3)
            .map(|j| format!("dt_only_line_{}_wwwwwwwwwwwwwwwwwwww\n", j))
            .collect();
        let s4_id = odb
            .write(ObjectKind::Blob, format!("{}{}", shared_75, s4_tail).as_bytes())
            .unwrap();
        let dt_id = odb
            .write(ObjectKind::Blob, format!("{}{}", shared_85, dt_tail).as_bytes())
            .unwrap();
        files.push(make_deleted(b"s4.txt", 0o100644, s4_id));
        files.push(make_added(b"d_target.txt", 0o100644, dt_id));

        detect_renames_with_odb(
            &odb,
            &mut files,
            &[],
            &RenameOptions::default(),
            false,
            &DiffOptions::default(),
        )
        .unwrap();

        let renames: Vec<_> = files
            .iter()
            .filter(|f| f.status == DiffStatus::Renamed)
            .collect();
        assert_eq!(renames.len(), 4);
        assert!(files.iter().any(|f| {
            f.status == DiffStatus::Deleted && f.old_path.as_deref() == Some(b"s4.txt".as_slice())
        }));
        assert!(files.iter().any(|f| {
            f.status == DiffStatus::Added
                && f.new_path.as_deref() == Some(b"d_target.txt".as_slice())
        }));

        // Verify `MAX_SCORE = 60_000` raw score precision distinguishes two candidates that
        // both truncate to the same integer percentage (e.g. 50% vs 50%, where one has a
        // slightly higher raw score in `0..=60_000`).
        let dst_data: Vec<u8> = (0..200)
            .flat_map(|i| format!("row_{:04}_payload_line\n", i).into_bytes())
            .collect();
        let src_lo_data: Vec<u8> = (0..100)
            .flat_map(|i| format!("row_{:04}_payload_line\n", i).into_bytes())
            .chain((100..200).flat_map(|i| format!("lo_diff_{:04}_changed\n", i).into_bytes()))
            .collect();
        let src_hi_data: Vec<u8> = (0..101)
            .flat_map(|i| format!("row_{:04}_payload_line\n", i).into_bytes())
            .chain((101..200).flat_map(|i| format!("hi_diff_{:04}_changed\n", i).into_bytes()))
            .collect();
        // Both truncate to 50% (`100/200 = 50.0%` vs `101/200 = 50.5%`), but raw `MAX_SCORE`
        // gives `30_000` vs `30_300`, so `z_src_hi.txt` MUST beat `a_src_lo.txt` despite
        // coming later alphabetically.
        assert_eq!(similarity_score(&src_lo_data, &dst_data), 50);
        assert_eq!(similarity_score(&src_hi_data, &dst_data), 50);

        let dst_id = odb.write(ObjectKind::Blob, &dst_data).unwrap();
        let lo_id = odb.write(ObjectKind::Blob, &src_lo_data).unwrap();
        let hi_id = odb.write(ObjectKind::Blob, &src_hi_data).unwrap();
        let mut prec_files = vec![
            make_deleted(b"a_src_lo.txt", 0o100644, lo_id),
            make_deleted(b"z_src_hi.txt", 0o100644, hi_id),
            make_added(b"dest.txt", 0o100644, dst_id),
        ];
        detect_renames_with_odb(
            &odb,
            &mut prec_files,
            &[],
            &RenameOptions::default(),
            false,
            &DiffOptions::default(),
        )
        .unwrap();
        let ren = prec_files
            .iter()
            .find(|f| f.status == DiffStatus::Renamed)
            .unwrap();
        assert_eq!(ren.old_path.as_deref(), Some(b"z_src_hi.txt".as_slice()));
        assert_eq!(ren.new_path.as_deref(), Some(b"dest.txt".as_slice()));
        assert_eq!(ren.similarity, Some(50));

        let _ = fs::remove_dir_all(&dir);
    }
}
