//! Diff engines (Myers, Minimal, Patience, Histogram) and tree/blob diffing.

use crate::error::{Error, Result};
use crate::indexview::IndexView;
use crate::rename::{detect_renames_with_odb, RenameOptions, UnmodifiedSource};
use rgit_object::{compare_tree_names, FileMode, ObjectId, ObjectKind, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::Pathspec;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

/// Which diff algorithm to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffAlgorithm {
    /// Classic Myers O(ND).
    Myers,
    /// Patience diff (unique-line anchors).
    Patience,
    /// Histogram diff (lowest-occurrence anchors).
    Histogram,
    /// Myers with the minimal-variant cost model.
    Minimal,
}

/// How a path changed between two trees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffStatus {
    /// Added.
    Added,
    /// Deleted.
    Deleted,
    /// Modified in place.
    Modified,
    /// Renamed.
    Renamed,
    /// Copied.
    Copied,
    /// Type changed (file <-> symlink <-> gitlink).
    TypeChanged,
    /// Unmerged (index conflict stage present).
    Unmerged,
}

/// Kind of a single diff line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineKind {
    /// Context line.
    Context,
    /// Removed line.
    Removed,
    /// Added line.
    Added,
}

/// One line inside a hunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line {
    /// Line kind.
    pub kind: LineKind,
    /// Line content without the trailing newline.
    pub content: Vec<u8>,
}

/// One hunk of a unified diff.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hunk {
    /// 1-based start line in the old file.
    pub old_start: usize,
    /// Number of old-file lines covered.
    pub old_count: usize,
    /// 1-based start line in the new file.
    pub new_start: usize,
    /// Number of new-file lines covered.
    pub new_count: usize,
    /// Optional `@@ ... @@ <function context>` suffix.
    pub funcname: Option<String>,
    /// Hunk lines in order.
    pub lines: Vec<Line>,
}

/// One changed path between two trees (or a tree and the index/worktree).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiffFile {
    /// Path in the old side (`None` for additions).
    pub old_path: Option<Vec<u8>>,
    /// Path in the new side (`None` for deletions).
    pub new_path: Option<Vec<u8>>,
    /// Old mode (`None` when absent).
    pub old_mode: Option<u32>,
    /// New mode (`None` when absent).
    pub new_mode: Option<u32>,
    /// Old blob id (`None` when absent).
    pub old_id: Option<ObjectId>,
    /// New blob id (`None` when absent).
    pub new_id: Option<ObjectId>,
    /// Change status.
    pub status: DiffStatus,
    /// Similarity percentage for renames/copies.
    pub similarity: Option<u8>,
    /// Hunks; empty when the file is binary or when hunk generation was suppressed.
    pub hunks: Vec<Hunk>,
    /// True when either side is binary.
    pub binary: bool,
}

/// Diff configuration.
#[derive(Clone, Debug)]
pub struct DiffOptions {
    /// Algorithm selection.
    pub algorithm: DiffAlgorithm,
    /// Number of context lines (`-U<n>`).
    pub context: usize,
    /// Extra context between hunks (`--inter-hunk-context`).
    pub inter_hunk_context: usize,
    /// Emit function context in hunk headers (`-p --function-context` / funcname detection).
    pub function_context: bool,
    /// Treat all files as text (`-a`).
    pub text: bool,
    /// Ignore whitespace changes (`-w` / `--ignore-all-space`).
    pub ignore_all_space: bool,
    /// Ignore whitespace amount (`-b`).
    pub ignore_space_change: bool,
    /// Ignore blank lines (`--ignore-blank-lines`).
    pub ignore_blank_lines: bool,
    /// Ignore case (`-i`).
    pub ignore_case: bool,
    /// Detect renames (`-M`).
    pub detect_renames: bool,
    /// Detect copies (`-C`).
    pub detect_copies: bool,
    /// Rename similarity threshold (percentage).
    pub rename_threshold: u8,
    /// Copy similarity threshold (percentage).
    pub copy_threshold: u8,
    /// Restrict output to matching paths.
    pub pathspec: Option<Pathspec>,
    /// Report unmerged entries instead of failing.
    pub include_unmerged: bool,
}

impl Default for DiffOptions {
    fn default() -> Self {
        DiffOptions {
            algorithm: DiffAlgorithm::Myers,
            context: 3,
            inter_hunk_context: 0,
            function_context: false,
            text: false,
            ignore_all_space: false,
            ignore_space_change: false,
            ignore_blank_lines: false,
            ignore_case: false,
            detect_renames: false,
            detect_copies: false,
            rename_threshold: 50,
            copy_threshold: 50,
            pathspec: None,
            include_unmerged: false,
        }
    }
}

// ---------------------------------------------------------------------------
// Binary detection
// ---------------------------------------------------------------------------

/// Git's `FIRST_FEW_BYTES` threshold for NUL-byte binary detection (8000 bytes).
const BINARY_SNIFF_LEN: usize = 8000;

/// Returns `true` when `data` contains a NUL byte (`0x00`) within its first 8000 bytes,
/// matching Git's `buffer_is_binary` heuristic. A NUL byte at offset 8000 (the 8001st byte)
/// does NOT mark the buffer as binary.
pub fn is_binary_blob(data: &[u8]) -> bool {
    let check_len = data.len().min(BINARY_SNIFF_LEN);
    data[..check_len].contains(&0)
}

// ---------------------------------------------------------------------------
// Internal line representation & comparison key interning
// ---------------------------------------------------------------------------

/// A single raw line sliced from an input blob.
#[derive(Clone, Copy, Debug)]
struct RawLine<'a> {
    /// Raw line bytes including trailing `b'\n'` when present.
    raw: &'a [u8],
    /// Line bytes excluding trailing `b'\n'` (used for `Line.content`).
    content: &'a [u8],
    /// Whether this line ended with `b'\n'`.
    has_nl: bool,
}

/// Splits a blob into raw lines on `b'\n'`.
/// Empty blob -> empty Vec.
fn split_lines(data: &[u8]) -> Vec<RawLine<'_>> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0;
    for (i, &b) in data.iter().enumerate() {
        if b == b'\n' {
            out.push(RawLine {
                raw: &data[start..=i],
                content: &data[start..i],
                has_nl: true,
            });
            start = i + 1;
        }
    }
    if start < data.len() {
        out.push(RawLine {
            raw: &data[start..],
            content: &data[start..],
            has_nl: false,
        });
    }
    out
}

#[inline]
fn is_xdl_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

/// Builds the canonical comparison key for a line under `options`, matching Git's xdiff
/// (`xdl_hash_record_with_whitespace` / `xdl_recmatch`) plus `-i` (`ignore_case`).
fn canonical_line_key(line: &RawLine<'_>, options: &DiffOptions) -> Vec<u8> {
    let mut key = Vec::with_capacity(line.raw.len());
    if options.ignore_all_space {
        for &b in line.raw {
            if !is_xdl_space(b) {
                key.push(if options.ignore_case {
                    b.to_ascii_lowercase()
                } else {
                    b
                });
            }
        }
    } else if options.ignore_space_change {
        // Git xdiff XDF_IGNORE_WHITESPACE_CHANGE:
        // Collapse runs of horizontal/CR/LF whitespace (`' '`, `'\t'`, `'\r'`, `'\n'`) to a
        // single space, EXCEPT trailing whitespace at end of line is ignored (including `\n`).
        // Leading whitespace is preserved as a single space so 0 vs >=1 leading spaces stay
        // distinct, while 1 vs 2 leading spaces or `\t` vs `' '` match.
        let bytes = line.raw;
        let mut i = 0;
        let len = bytes.len();
        while i < len {
            if is_xdl_space(bytes[i]) {
                while i < len && is_xdl_space(bytes[i]) {
                    i += 1;
                }
                if i < len {
                    key.push(b' ');
                }
            } else {
                let b = bytes[i];
                key.push(if options.ignore_case {
                    b.to_ascii_lowercase()
                } else {
                    b
                });
                i += 1;
            }
        }
    } else if options.ignore_case {
        // Default whitespace sensitivity (including trailing newline distinction),
        // with ASCII case folding.
        for &b in line.raw {
            key.push(b.to_ascii_lowercase());
        }
    } else {
        key.extend_from_slice(line.raw);
    }
    key
}

/// Returns whether a line is considered blank for `--ignore-blank-lines` (`xdl_blankline`).
/// Matches Git's `is_blank_line`: when `-w` or `-b` is set, whitespace-only lines are blank;
/// otherwise only genuinely empty lines (length 0 after stripping `\n`, i.e. raw is `""` or `"\n"`)
/// are blank.
fn is_blank_line_for_ignore(line: &RawLine<'_>, options: &DiffOptions) -> bool {
    if options.ignore_all_space || options.ignore_space_change {
        line.raw.iter().all(|&b| is_xdl_space(b))
    } else {
        line.content.is_empty()
    }
}

/// Interns lines from both files into compact integer IDs so all diff algorithms operate
/// on `&[u32]` slices with O(1) equality comparisons.
struct PreparedFiles<'a> {
    old_lines: Vec<RawLine<'a>>,
    new_lines: Vec<RawLine<'a>>,
    old_ids: Vec<u32>,
    new_ids: Vec<u32>,
    num_unique_ids: usize,
}

impl<'a> PreparedFiles<'a> {
    fn prepare(old: &'a [u8], new: &'a [u8], options: &DiffOptions) -> Self {
        let old_lines = split_lines(old);
        let new_lines = split_lines(new);

        let mut table: HashMap<Vec<u8>, u32> =
            HashMap::with_capacity(old_lines.len() + new_lines.len());
        let mut next_id: u32 = 0;

        let mut old_ids = Vec::with_capacity(old_lines.len());
        for l in &old_lines {
            let key = canonical_line_key(l, options);
            let id = *table.entry(key).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
            old_ids.push(id);
        }

        let mut new_ids = Vec::with_capacity(new_lines.len());
        for l in &new_lines {
            let key = canonical_line_key(l, options);
            let id = *table.entry(key).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
            new_ids.push(id);
        }

        PreparedFiles {
            old_lines,
            new_lines,
            old_ids,
            new_ids,
            num_unique_ids: next_id as usize,
        }
    }
}

// ---------------------------------------------------------------------------
// Core diff state: boolean change arrays (`old_changed`, `new_changed`)
// ---------------------------------------------------------------------------

/// Runs the selected diff algorithm and returns `(old_changed, new_changed)` marking
/// removed lines in `old` and added lines in `new`.
fn compute_changes(
    old_ids: &[u32],
    new_ids: &[u32],
    num_ids: usize,
    algorithm: DiffAlgorithm,
) -> (Vec<bool>, Vec<bool>) {
    let mut old_changed = vec![false; old_ids.len()];
    let mut new_changed = vec![false; new_ids.len()];

    if old_ids.is_empty() {
        new_changed.fill(true);
        return (old_changed, new_changed);
    }
    if new_ids.is_empty() {
        old_changed.fill(true);
        return (old_changed, new_changed);
    }

    match algorithm {
        DiffAlgorithm::Myers => {
            myers_diff(
                old_ids,
                new_ids,
                0,
                old_ids.len(),
                0,
                new_ids.len(),
                false,
                &mut old_changed,
                &mut new_changed,
            );
        }
        DiffAlgorithm::Minimal => {
            myers_diff(
                old_ids,
                new_ids,
                0,
                old_ids.len(),
                0,
                new_ids.len(),
                true,
                &mut old_changed,
                &mut new_changed,
            );
        }
        DiffAlgorithm::Patience => {
            patience_diff(
                old_ids,
                new_ids,
                0,
                old_ids.len(),
                0,
                new_ids.len(),
                &mut old_changed,
                &mut new_changed,
            );
        }
        DiffAlgorithm::Histogram => {
            histogram_diff(
                old_ids,
                new_ids,
                num_ids,
                0,
                old_ids.len(),
                0,
                new_ids.len(),
                &mut old_changed,
                &mut new_changed,
            );
        }
    }

    (old_changed, new_changed)
}

// ---------------------------------------------------------------------------
// 1 & 2. Myers & Minimal (linear-space divide-and-conquer, Git xdiffi.c style)
// ---------------------------------------------------------------------------

const XDL_SNAKE_CNT: usize = 20;
const XDL_HEUR_MIN_COST: usize = 256;
const XDL_K_HEUR: usize = 4;

struct MyersSplit {
    i1: usize,
    i2: usize,
    min_lo: bool,
    min_hi: bool,
}

fn xdl_bogosqrt(mut n: usize) -> usize {
    let mut i = 1usize;
    while n > 0 {
        i <<= 1;
        n >>= 2;
    }
    i
}

/// Computes `XDL_MAX_COST_MIN`-clamped heuristic cost cap matching Git's `xdl_recs_cmp`:
/// `mxcost = max(xdl_bogosqrt(n1 + n2), XDL_MAX_COST_MIN)` (computed ONCE at top-level).
fn myers_cost_limit(n: usize, m: usize) -> usize {
    let total = n.saturating_add(m);
    xdl_bogosqrt(total).max(XDL_HEUR_MIN_COST)
}

/// Runs Git's `xdl_cleanup_records` (`xdiff/xprepare.c`) on one file's trimmed subrange
/// `[dstart..dend]` against the whole-subrange occurrence counts of the opposite file:
/// - Records with 0 occurrences in the opposite file are definitely discarded (`1`).
/// - Records with `>= mxcost` (`xdl_bogosqrt(nrec_full)`) occurrences in the opposite file are
///   provisionally discardable (`2`).
/// - All other records are kept (`0`).
/// - For each provisional (`2`) record, Git checks the surrounding non-zero run within a radius
///   of `XDL_CLEANUP_RADIUS = 100` records on each side (using the unmodified initial `rdis`
///   classifications): if there is at least one definite (`1`) record on both the left and right
///   sides (so leading/trailing provisional runs are preserved) and `nm / 4 > nreff` (where `nm`
///   is total non-zero records in the clamped `[i - 100 ..= i + 100]` run window and `nreff` is
///   provisional `2` records in that window), the record is promoted to discarded (`1`);
///   otherwise it is kept (`0`).
fn xdl_cleanup_side(
    ids: &[u32],
    dstart: usize,
    dend: usize,
    other_counts: &HashMap<u32, usize>,
    nrec_full: usize,
    changed: &mut [bool],
) -> (Vec<u32>, Vec<usize>) {
    const XDL_CLEANUP_RADIUS: usize = 100;
    let mxcost = xdl_bogosqrt(nrec_full);
    let len = dend.saturating_sub(dstart);
    let mut rdis: Vec<u8> = vec![0; len];

    for (rel, &id) in ids[dstart..dend].iter().enumerate() {
        let cnt = other_counts.get(&id).copied().unwrap_or(0);
        if cnt == 0 {
            rdis[rel] = 1;
        } else if cnt >= mxcost {
            rdis[rel] = 2;
        }
    }

    // Resolve provisional (2) entries using a read-only snapshot of the initial `rdis`
    // classifications (matching `xdiff/xprepare.c` `xdl_cleanup_records`).
    let orig = rdis.clone();
    for i in 0..len {
        if orig[i] != 2 {
            continue;
        }
        // Scan left up to XDL_CLEANUP_RADIUS while within the same non-zero run.
        let mut nm = 1usize;
        let mut nreff = 1usize;
        let mut has_one_left = false;
        let mut j = i;
        let mut steps = 0usize;
        while j > 0 && steps < XDL_CLEANUP_RADIUS {
            j -= 1;
            let v = orig[j];
            if v == 0 {
                break;
            }
            nm += 1;
            if v == 2 {
                nreff += 1;
            } else {
                has_one_left = true;
            }
            steps += 1;
        }
        if !has_one_left {
            rdis[i] = 0;
            continue;
        }
        // Scan right up to XDL_CLEANUP_RADIUS while within the same non-zero run.
        let mut has_one_right = false;
        let mut j = i + 1;
        let mut steps = 0usize;
        while j < len && steps < XDL_CLEANUP_RADIUS {
            let v = orig[j];
            if v == 0 {
                break;
            }
            nm += 1;
            if v == 2 {
                nreff += 1;
            } else {
                has_one_right = true;
            }
            j += 1;
            steps += 1;
        }
        if has_one_right && nm / 4 > nreff {
            rdis[i] = 1;
        } else {
            rdis[i] = 0;
        }
    }

    let mut comp = Vec::with_capacity(len);
    let mut map = Vec::with_capacity(len);
    for (rel, &flag) in rdis.iter().enumerate() {
        let orig_idx = dstart + rel;
        if flag == 0 {
            comp.push(ids[orig_idx]);
            map.push(orig_idx);
        } else {
            changed[orig_idx] = true;
        }
    }
    (comp, map)
}

/// Finds the middle snake of `a[off1..lim1]` vs `b[off2..lim2]` using bidirectional Myers.
/// Mirrors Git's `xdl_split` in `xdiff/xdiffi.c`.
#[allow(clippy::too_many_arguments)]
fn myers_find_split(
    a: &[u32],
    b: &[u32],
    off1: usize,
    lim1: usize,
    off2: usize,
    lim2: usize,
    minimal: bool,
    max_cost: usize,
    kvdf: &mut [isize],
    kvdb: &mut [isize],
    v_offset: isize,
) -> MyersSplit {
    let dmin = off1 as isize - lim2 as isize;
    let dmax = lim1 as isize - off2 as isize;
    let fmid = off1 as isize - off2 as isize;
    let bmid = lim1 as isize - lim2 as isize;
    let odd = ((fmid - bmid) & 1) != 0;

    let mut fmin = fmid;
    let mut fmax = fmid;
    let mut bmin = bmid;
    let mut bmax = bmid;

    let idx = |d: isize| -> usize { (d + v_offset) as usize };

    kvdf[idx(fmid)] = off1 as isize;
    kvdb[idx(bmid)] = lim1 as isize;

    let mut ec: usize = 1;

    loop {
        let mut got_snake = false;

        // Forward step
        if fmin > dmin {
            fmin -= 1;
            kvdf[idx(fmin - 1)] = -1;
        } else {
            fmin += 1;
        }
        if fmax < dmax {
            fmax += 1;
            kvdf[idx(fmax + 1)] = -1;
        } else {
            fmax -= 1;
        }

        let mut d = fmax;
        while d >= fmin {
            let mut i1 = if kvdf[idx(d - 1)] >= kvdf[idx(d + 1)] {
                kvdf[idx(d - 1)] + 1
            } else {
                kvdf[idx(d + 1)]
            };
            let prev1 = i1;
            let mut i2 = i1 - d;

            while (i1 as usize) < lim1
                && (i2 as usize) < lim2
                && a[i1 as usize] == b[i2 as usize]
            {
                i1 += 1;
                i2 += 1;
            }
            if (i1 - prev1) as usize > XDL_SNAKE_CNT {
                got_snake = true;
            }
            kvdf[idx(d)] = i1;

            if odd && bmin <= d && d <= bmax && kvdb[idx(d)] <= i1 {
                return MyersSplit {
                    i1: i1 as usize,
                    i2: i2 as usize,
                    min_lo: true,
                    min_hi: true,
                };
            }
            d -= 2;
        }

        // Backward step
        if bmin > dmin {
            bmin -= 1;
            kvdb[idx(bmin - 1)] = isize::MAX;
        } else {
            bmin += 1;
        }
        if bmax < dmax {
            bmax += 1;
            kvdb[idx(bmax + 1)] = isize::MAX;
        } else {
            bmax -= 1;
        }

        let mut d = bmax;
        while d >= bmin {
            let mut i1 = if kvdb[idx(d - 1)] < kvdb[idx(d + 1)] {
                kvdb[idx(d - 1)]
            } else {
                kvdb[idx(d + 1)] - 1
            };
            let prev1 = i1;
            let mut i2 = i1 - d;

            while i1 > off1 as isize
                && i2 > off2 as isize
                && a[(i1 - 1) as usize] == b[(i2 - 1) as usize]
            {
                i1 -= 1;
                i2 -= 1;
            }
            if (prev1 - i1) as usize > XDL_SNAKE_CNT {
                got_snake = true;
            }
            kvdb[idx(d)] = i1;

            if !odd && fmin <= d && d <= fmax && i1 <= kvdf[idx(d)] {
                return MyersSplit {
                    i1: i1 as usize,
                    i2: i2 as usize,
                    min_lo: true,
                    min_hi: true,
                };
            }
            d -= 2;
        }

        if minimal {
            ec += 1;
            continue;
        }

        // Non-minimal heuristic cutoffs (matching Git's `xdl_split`):
        // 1. If we saw a long snake and exceeded heuristic cost, pick the best diagonal.
        if got_snake && ec > XDL_HEUR_MIN_COST {
            let mut best: isize = 0;
            let mut best_d = fmax;
            let mut d = fmax;
            while d >= fmin {
                let dd = if d > fmid { d - fmid } else { fmid - d };
                let i1 = kvdf[idx(d)];
                let i2 = i1 - d;
                let v = (i1 - off1 as isize) + (i2 - off2 as isize) - dd;
                if v > (XDL_K_HEUR as isize) * (ec as isize)
                    && v > best
                    && off1 as isize + XDL_SNAKE_CNT as isize <= i1
                    && i1 < lim1 as isize
                    && off2 as isize + XDL_SNAKE_CNT as isize <= i2
                    && i2 < lim2 as isize
                {
                    let mut k = 1usize;
                    while k <= XDL_SNAKE_CNT
                        && a[(i1 as usize) - k] == b[(i2 as usize) - k]
                    {
                        k += 1;
                    }
                    if k > XDL_SNAKE_CNT {
                        best = v;
                        best_d = d;
                    }
                }
                d -= 2;
            }
            if best > 0 {
                let i1 = kvdf[idx(best_d)];
                let i2 = i1 - best_d;
                return MyersSplit {
                    i1: i1 as usize,
                    i2: i2 as usize,
                    min_lo: true,
                    min_hi: false,
                };
            }

            let mut best: isize = 0;
            let mut best_d = bmax;
            let mut d = bmax;
            while d >= bmin {
                let dd = if d > bmid { d - bmid } else { bmid - d };
                let i1 = kvdb[idx(d)];
                let i2 = i1 - d;
                let v = (lim1 as isize - i1) + (lim2 as isize - i2) - dd;
                if v > (XDL_K_HEUR as isize) * (ec as isize)
                    && v > best
                    && (off1 as isize) < i1
                    && i1 <= lim1 as isize - XDL_SNAKE_CNT as isize
                    && (off2 as isize) < i2
                    && i2 <= lim2 as isize - XDL_SNAKE_CNT as isize
                {
                    let mut k = 0usize;
                    while k < XDL_SNAKE_CNT && a[(i1 as usize) + k] == b[(i2 as usize) + k] {
                        k += 1;
                    }
                    if k == XDL_SNAKE_CNT {
                        best = v;
                        best_d = d;
                    }
                }
                d -= 2;
            }
            if best > 0 {
                let i1 = kvdb[idx(best_d)];
                let i2 = i1 - best_d;
                return MyersSplit {
                    i1: i1 as usize,
                    i2: i2 as usize,
                    min_lo: false,
                    min_hi: true,
                };
            }
        }

        // 2. Hard heuristic cost cap: split at furthest reaching point.
        if ec >= max_cost {
            let mut fbest: isize = -1;
            let mut fbest1: isize = -1;
            let mut d = fmax;
            while d >= fmin {
                let mut i1 = kvdf[idx(d)].min(lim1 as isize);
                let mut i2 = i1 - d;
                if lim2 as isize <= i2 {
                    i1 = lim2 as isize + d;
                    i2 = lim2 as isize;
                }
                if fbest < i1 + i2 {
                    fbest = i1 + i2;
                    fbest1 = i1;
                }
                d -= 2;
            }

            let mut bbest: isize = isize::MAX;
            let mut bbest1: isize = isize::MAX;
            let mut d = bmax;
            while d >= bmin {
                let mut i1 = kvdb[idx(d)].max(off1 as isize);
                let mut i2 = i1 - d;
                if i2 < off2 as isize {
                    i1 = off2 as isize + d;
                    i2 = off2 as isize;
                }
                if i1 + i2 < bbest {
                    bbest = i1 + i2;
                    bbest1 = i1;
                }
                d -= 2;
            }

            if (lim1 + lim2) as isize - bbest < fbest - (off1 + off2) as isize {
                return MyersSplit {
                    i1: fbest1 as usize,
                    i2: (fbest - fbest1) as usize,
                    min_lo: true,
                    min_hi: false,
                };
            } else {
                return MyersSplit {
                    i1: bbest1 as usize,
                    i2: (bbest - bbest1) as usize,
                    min_lo: false,
                    min_hi: true,
                };
            }
        }

        ec += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn myers_recurse(
    a: &[u32],
    b: &[u32],
    mut off1: usize,
    mut lim1: usize,
    mut off2: usize,
    mut lim2: usize,
    minimal: bool,
    max_cost: usize,
    kvdf: &mut [isize],
    kvdb: &mut [isize],
    v_offset: isize,
    old_changed: &mut [bool],
    new_changed: &mut [bool],
) {
    // Strip common prefix and suffix.
    while off1 < lim1 && off2 < lim2 && a[off1] == b[off2] {
        off1 += 1;
        off2 += 1;
    }
    while off1 < lim1 && off2 < lim2 && a[lim1 - 1] == b[lim2 - 1] {
        lim1 -= 1;
        lim2 -= 1;
    }

    if off1 == lim1 {
        for flag in &mut new_changed[off2..lim2] {
            *flag = true;
        }
        return;
    }
    if off2 == lim2 {
        for flag in &mut old_changed[off1..lim1] {
            *flag = true;
        }
        return;
    }

    let split = myers_find_split(
        a, b, off1, lim1, off2, lim2, minimal, max_cost, kvdf, kvdb, v_offset,
    );

    myers_recurse(
        a,
        b,
        off1,
        split.i1,
        off2,
        split.i2,
        minimal || split.min_lo,
        max_cost,
        kvdf,
        kvdb,
        v_offset,
        old_changed,
        new_changed,
    );
    myers_recurse(
        a,
        b,
        split.i1,
        lim1,
        split.i2,
        lim2,
        minimal || split.min_hi,
        max_cost,
        kvdf,
        kvdb,
        v_offset,
        old_changed,
        new_changed,
    );
}

/// Top-level Myers / Minimal diff entry point over subranges `a[off1..lim1]` and `b[off2..lim2]`.
///
/// Mirrors Git's `xdl_prepare_ctx` + `xdl_optimize_ctxs` + `xdl_recs_cmp`:
/// before running Myers, lines in `a[off1..lim1]` that do not appear anywhere in `b[off2..lim2]`
/// (and vice versa) are stripped out into compact index maps and marked changed immediately,
/// just as Git's `xdl_cleanup_records` removes non-common lines from the Myers input!
/// This both speeds up Myers dramatically on real-world files AND makes tie-breaking in
/// divide-and-conquer Myers match Git 2.39.5 byte-for-byte.
#[allow(clippy::too_many_arguments)]
fn myers_diff(
    a: &[u32],
    b: &[u32],
    off1: usize,
    lim1: usize,
    off2: usize,
    lim2: usize,
    minimal: bool,
    old_changed: &mut [bool],
    new_changed: &mut [bool],
) {
    // Top-level Myers / Minimal diff entry point over subranges `a[off1..lim1]` and `b[off2..lim2]`.
    // When `cleanup` is true (default Myers/Minimal), strips lines absent from the other side
    // (`xdl_cleanup_records`). When `cleanup` is false (Patience fallback), runs Myers directly
    // on the subrange just like Git's `fall_back_to_classic_diff` -> `xdl_recs_cmp`.
    myers_diff_inner(
        a,
        b,
        off1,
        lim1,
        off2,
        lim2,
        minimal,
        true,
        old_changed,
        new_changed,
    );
}

#[allow(clippy::too_many_arguments)]
fn myers_diff_inner(
    a: &[u32],
    b: &[u32],
    off1: usize,
    lim1: usize,
    off2: usize,
    lim2: usize,
    minimal: bool,
    cleanup: bool,
    old_changed: &mut [bool],
    new_changed: &mut [bool],
) {
    if off1 == lim1 {
        for flag in &mut new_changed[off2..lim2] {
            *flag = true;
        }
        return;
    }
    if off2 == lim2 {
        for flag in &mut old_changed[off1..lim1] {
            *flag = true;
        }
        return;
    }

    if !cleanup {
        let mut s1 = off1;
        let mut e1 = lim1;
        let mut s2 = off2;
        let mut e2 = lim2;
        while s1 < e1 && s2 < e2 && a[s1] == b[s2] {
            s1 += 1;
            s2 += 1;
        }
        while s1 < e1 && s2 < e2 && a[e1 - 1] == b[e2 - 1] {
            e1 -= 1;
            e2 -= 1;
        }
        if s1 == e1 {
            for flag in &mut new_changed[s2..e2] {
                *flag = true;
            }
            return;
        }
        if s2 == e2 {
            for flag in &mut old_changed[s1..e1] {
                *flag = true;
            }
            return;
        }
        let dmin = s1 as isize - e2 as isize;
        let dmax = e1 as isize - s2 as isize;
        let v_offset = -dmin + 2;
        let buf_len = (dmax - dmin + 5) as usize;
        let mut kvdf = vec![0isize; buf_len];
        let mut kvdb = vec![0isize; buf_len];
        let max_cost = myers_cost_limit(e1 - s1, e2 - s2);
        myers_recurse(
            a,
            b,
            s1,
            e1,
            s2,
            e2,
            minimal,
            max_cost,
            &mut kvdf,
            &mut kvdb,
            v_offset,
            old_changed,
            new_changed,
        );
        return;
    }

    // Mirrors Git's `xdl_prepare_env` -> `xdl_trim_ends` + `xdl_cleanup_records`:
    // 1. Count occurrences across the full subrange `[off1..lim1]` / `[off2..lim2]` (just as
    //    `xdl_classify_record` counts whole-file occurrences before trimming).
    let nrec1 = lim1 - off1;
    let nrec2 = lim2 - off2;
    let mut counts_a: HashMap<u32, usize> = HashMap::with_capacity(nrec1);
    for &id in &a[off1..lim1] {
        *counts_a.entry(id).or_insert(0) += 1;
    }
    let mut counts_b: HashMap<u32, usize> = HashMap::with_capacity(nrec2);
    for &id in &b[off2..lim2] {
        *counts_b.entry(id).or_insert(0) += 1;
    }

    // 2. Trim common prefix and suffix (`xdl_trim_ends`) to obtain `[dstart..dend]`.
    let mut s1 = off1;
    let mut e1 = lim1;
    let mut s2 = off2;
    let mut e2 = lim2;
    while s1 < e1 && s2 < e2 && a[s1] == b[s2] {
        s1 += 1;
        s2 += 1;
    }
    while s1 < e1 && s2 < e2 && a[e1 - 1] == b[e2 - 1] {
        e1 -= 1;
        e2 -= 1;
    }
    if s1 == e1 {
        for flag in &mut new_changed[s2..e2] {
            *flag = true;
        }
        return;
    }
    if s2 == e2 {
        for flag in &mut old_changed[s1..e1] {
            *flag = true;
        }
        return;
    }

    // 3. Compact `[s1..e1]` and `[s2..e2]` via `xdl_cleanup_records`, stripping both lines
    //    absent from the other side and high-frequency provisional lines embedded in dense
    //    change runs.
    let (comp_a, map_a) = xdl_cleanup_side(a, s1, e1, &counts_b, nrec1, old_changed);
    let (comp_b, map_b) = xdl_cleanup_side(b, s2, e2, &counts_a, nrec2, new_changed);

    if comp_a.is_empty() {
        for &idx in &map_b {
            new_changed[idx] = true;
        }
        return;
    }
    if comp_b.is_empty() {
        for &idx in &map_a {
            old_changed[idx] = true;
        }
        return;
    }

    let n1 = comp_a.len();
    let n2 = comp_b.len();
    let mut comp_old_changed = vec![false; n1];
    let mut comp_new_changed = vec![false; n2];

    // Diagonals range from `-n2 - 1` to `n1 + 1`.
    let dmin = -(n2 as isize);
    let dmax = n1 as isize;
    let v_offset = -dmin + 2;
    let buf_len = (dmax - dmin + 5) as usize;
    let mut kvdf = vec![0isize; buf_len];
    let mut kvdb = vec![0isize; buf_len];
    let max_cost = myers_cost_limit(n1, n2);

    myers_recurse(
        &comp_a,
        &comp_b,
        0,
        n1,
        0,
        n2,
        minimal,
        max_cost,
        &mut kvdf,
        &mut kvdb,
        v_offset,
        &mut comp_old_changed,
        &mut comp_new_changed,
    );

    for (c_idx, &changed) in comp_old_changed.iter().enumerate() {
        if changed {
            old_changed[map_a[c_idx]] = true;
        }
    }
    for (c_idx, &changed) in comp_new_changed.iter().enumerate() {
        if changed {
            new_changed[map_b[c_idx]] = true;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Patience diff (Git xpatience.c)
// ---------------------------------------------------------------------------

/// Matches lines appearing exactly once in both `a[off1..lim1]` and `b[off2..lim2]`,
/// computes their longest common increasing subsequence (patience sorting), expands matches
/// greedily into adjacent identical lines, and recurses on gaps (falling back to Myers when
/// no unique common lines exist).
///
/// Mirrors Git's `xdiff/xpatience.c`: unique-line anchors are ONLY scanned on the full
/// subrange WITHOUT stripping matching prefix/suffix first, except inside recursive gaps
/// where `patience_diff` first checks for anchors on the given subrange (if none exist,
/// falls back to Myers on that exact subrange).
#[allow(clippy::too_many_arguments)]
fn patience_diff(
    a: &[u32],
    b: &[u32],
    off1: usize,
    lim1: usize,
    off2: usize,
    lim2: usize,
    old_changed: &mut [bool],
    new_changed: &mut [bool],
) {
    if off1 == lim1 {
        for flag in &mut new_changed[off2..lim2] {
            *flag = true;
        }
        return;
    }
    if off2 == lim2 {
        for flag in &mut old_changed[off1..lim1] {
            *flag = true;
        }
        return;
    }

    // Count occurrences in a[off1..lim1] and b[off2..lim2].
    // Store `(count_a, pos_a, count_b, pos_b)`.
    let mut map: HashMap<u32, (u32, usize, u32, usize)> = HashMap::with_capacity(lim1 - off1);
    for (idx, &id) in a[off1..lim1].iter().enumerate() {
        let entry = map.entry(id).or_insert((0, 0, 0, 0));
        if entry.0 == 0 {
            entry.1 = off1 + idx;
        }
        entry.0 = entry.0.saturating_add(1);
    }
    for (idx, &id) in b[off2..lim2].iter().enumerate() {
        if let Some(entry) = map.get_mut(&id) {
            if entry.0 == 1 {
                if entry.2 == 0 {
                    entry.3 = off2 + idx;
                }
                entry.2 = entry.2.saturating_add(1);
            }
        }
    }

    // Collect unique common pairs `(pos_a, pos_b)` in order of `pos_a`.
    let mut common: Vec<(usize, usize)> = Vec::new();
    for (idx, &id) in a[off1..lim1].iter().enumerate() {
        if let Some(&(ca, _, cb, pos_b)) = map.get(&id) {
            if ca == 1 && cb == 1 {
                common.push((off1 + idx, pos_b));
            }
        }
    }

    if common.is_empty() {
        // No unique common lines -> fall back to Myers with cleanup (Git's
        // `fall_back_to_classic_diff` invokes `xdl_do_diff` on the subrange, which runs
        // `xdl_prepare_env` -> `xdl_cleanup_records`, AND runs `xdl_change_compact` on that
        // subrange!). Using `myers_diff` with `cleanup=true` matches `xdl_cleanup_records`.
        myers_diff_inner(
            a,
            b,
            off1,
            lim1,
            off2,
            lim2,
            false,
            true,
            old_changed,
            new_changed,
        );
        return;
    }

    // Compute longest increasing subsequence on `pos_b` using patience sorting.
    let n = common.len();
    let mut seq: Vec<usize> = Vec::with_capacity(n); // indices into `common`
    let mut prev: Vec<Option<usize>> = vec![None; n];

    for i in 0..n {
        let b_pos = common[i].1;
        // Binary search for first element in `seq` with `common[seq[mid]].1 >= b_pos`.
        let mut lo = 0usize;
        let mut hi = seq.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if common[seq[mid]].1 < b_pos {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo > 0 {
            prev[i] = Some(seq[lo - 1]);
        }
        if lo == seq.len() {
            seq.push(i);
        } else {
            seq[lo] = i;
        }
    }

    // Reconstruct the LIS in forward order.
    let mut anchors: Vec<(usize, usize)> = Vec::with_capacity(seq.len());
    let mut cur = seq.last().copied();
    while let Some(idx) = cur {
        anchors.push(common[idx]);
        cur = prev[idx];
    }
    anchors.reverse();

    // Walk anchors, expanding each anchor forward and backward into matching neighbours
    // (mirrors Git's `walk_common_sequence` in `xdiff/xpatience.c`) and recursing on gaps.
    let mut cur1 = off1;
    let mut cur2 = off2;

    for (mut match1, mut match2) in anchors {
        if match1 < cur1 || match2 < cur2 {
            continue;
        }
        // Expand backward as far as lines match within [cur1, cur2].
        while match1 > cur1 && match2 > cur2 && a[match1 - 1] == b[match2 - 1] {
            match1 -= 1;
            match2 -= 1;
        }

        // Recurse on the gap before this anchor.
        if cur1 < match1 || cur2 < match2 {
            patience_diff(
                a,
                b,
                cur1,
                match1,
                cur2,
                match2,
                old_changed,
                new_changed,
            );
        }

        // Advance past the anchor and any matching lines immediately following it.
        cur1 = match1 + 1;
        cur2 = match2 + 1;
        while cur1 < lim1 && cur2 < lim2 && a[cur1] == b[cur2] {
            cur1 += 1;
            cur2 += 1;
        }
    }

    // Recurse on trailing gap.
    if cur1 < lim1 || cur2 < lim2 {
        patience_diff(a, b, cur1, lim1, cur2, lim2, old_changed, new_changed);
    }
}

// ---------------------------------------------------------------------------
// 4. Histogram diff (Git xhistogram.c)
// ---------------------------------------------------------------------------

/// Git's `MAX_CHAIN_LEN`: lines occurring more than 64 times in the old region are ignored
/// as LCS anchor candidates; if all common lines exceed this cap, fall back to Myers.
const HISTOGRAM_MAX_CHAIN_LEN: usize = 64;

#[derive(Clone, Copy)]
struct HistRegion {
    begin1: usize,
    end1: usize,
    begin2: usize,
    end2: usize,
}

/// Scans `a[off1..lim1]` and `b[off2..lim2]` to find the longest common contiguous region
/// containing the lowest-occurrence common line (up to `HISTOGRAM_MAX_CHAIN_LEN`), matching
/// Git's `find_lcs` / `scanA` / `try_lcs` in `xdiff/xhistogram.c`.
#[allow(clippy::too_many_arguments)]
fn histogram_find_lcs(
    a: &[u32],
    b: &[u32],
    off1: usize,
    lim1: usize,
    off2: usize,
    lim2: usize,
    head: &mut [usize],
    next_occ: &mut [usize],
    counts: &mut [usize],
    touched: &mut Vec<usize>,
) -> Option<Option<HistRegion>> {
    // Returns:
    // - `None` if all common lines exceeded MAX_CHAIN_LEN (caller should fall back to Myers)
    // - `Some(None)` if there are NO common lines at all
    // - `Some(Some(region))` with the best anchor region

    const NONE: usize = usize::MAX;
    let count1 = lim1 - off1;

    // Populate occurrence chains in reverse so walking `head -> next_occ` visits positions
    // in ascending order (just like `scanA` in `xhistogram.c`).
    touched.clear();
    for pos in (off1..lim1).rev() {
        let id = a[pos] as usize;
        let rel = pos - off1;
        if counts[id] == 0 {
            touched.push(id);
            head[id] = NONE;
        }
        let c = counts[id] + 1;
        counts[id] = c;
        if c <= HISTOGRAM_MAX_CHAIN_LEN {
            next_occ[rel] = head[id];
            head[id] = pos;
        }
    }

    let mut has_common = false;
    let mut best_region: Option<HistRegion> = None;
    let mut best_cnt: usize = HISTOGRAM_MAX_CHAIN_LEN + 1;
    let mut best_len: usize = 0;

    let mut b_ptr = off2;
    while b_ptr < lim2 {
        let id = b[b_ptr] as usize;
        let rec_cnt = counts[id];
        if rec_cnt == 0 {
            b_ptr += 1;
            continue;
        }

        // Common line found (even if count > MAX_CHAIN_LEN).
        if rec_cnt > HISTOGRAM_MAX_CHAIN_LEN {
            has_common = true;
            b_ptr += 1;
            continue;
        }

        if rec_cnt > best_cnt {
            // Still marks has_common if we haven't found any region yet, though best_cnt
            // starts at MAX_CHAIN_LEN + 1 so this branch only triggers after a region was found.
            b_ptr += 1;
            continue;
        }

        has_common = true;
        let mut b_next = b_ptr + 1;
        let mut a_pos = head[id];

        while a_pos != NONE {
            let mut as_pos = a_pos;
            let mut bs_pos = b_ptr;
            let mut ae_pos = a_pos + 1;
            let mut be_pos = b_ptr + 1;
            let mut rc = rec_cnt;

            while as_pos > off1 && bs_pos > off2 && a[as_pos - 1] == b[bs_pos - 1] {
                as_pos -= 1;
                bs_pos -= 1;
                let c = counts[a[as_pos] as usize];
                if c < rc {
                    rc = c;
                }
            }
            while ae_pos < lim1 && be_pos < lim2 && a[ae_pos] == b[be_pos] {
                let c = counts[a[ae_pos] as usize];
                if c < rc {
                    rc = c;
                }
                ae_pos += 1;
                be_pos += 1;
            }

            if b_next < be_pos {
                b_next = be_pos;
            }

            let reg_len = ae_pos - as_pos;
            // Git's `try_lcs` selection rule: prefer longer region, or strictly lower
            // minimum occurrence count `rc < best_cnt`.
            if reg_len > best_len || rc < best_cnt {
                best_region = Some(HistRegion {
                    begin1: as_pos,
                    end1: ae_pos,
                    begin2: bs_pos,
                    end2: be_pos,
                });
                best_len = reg_len;
                best_cnt = rc;
            }

            // Skip any occurrences in `a` already covered by `[as_pos, ae_pos)`.
            loop {
                let rel = a_pos - off1;
                debug_assert!(rel < count1);
                a_pos = next_occ[rel];
                if a_pos == NONE || a_pos >= ae_pos {
                    break;
                }
            }
        }

        b_ptr = b_next;
    }

    // Clean up sparse arrays in O(touched).
    for &id in touched.iter() {
        counts[id] = 0;
        head[id] = NONE;
    }

    if let Some(reg) = best_region {
        Some(Some(reg))
    } else if has_common {
        // Common lines exist, but all exceeded HISTOGRAM_MAX_CHAIN_LEN -> fall back to Myers.
        None
    } else {
        // Disjoint slices.
        Some(None)
    }
}

#[allow(clippy::too_many_arguments)]
fn histogram_recurse(
    a: &[u32],
    b: &[u32],
    mut off1: usize,
    lim1: usize,
    mut off2: usize,
    lim2: usize,
    head: &mut [usize],
    next_occ: &mut [usize],
    counts: &mut [usize],
    touched: &mut Vec<usize>,
    old_changed: &mut [bool],
    new_changed: &mut [bool],
) {
    loop {
        if off1 == lim1 {
            for flag in &mut new_changed[off2..lim2] {
                *flag = true;
            }
            return;
        }
        if off2 == lim2 {
            for flag in &mut old_changed[off1..lim1] {
                *flag = true;
            }
            return;
        }

        match histogram_find_lcs(
            a, b, off1, lim1, off2, lim2, head, next_occ, counts, touched,
        ) {
            None => {
                // Too many collisions (> 64): fall back to Myers on this region
                // (`xdl_fall_back_diff` -> `xdl_do_diff` runs `xdl_cleanup_records`).
                myers_diff_inner(
                    a,
                    b,
                    off1,
                    lim1,
                    off2,
                    lim2,
                    false,
                    true,
                    old_changed,
                    new_changed,
                );
                return;
            }
            Some(None) => {
                // Completely disjoint: mark everything changed.
                for flag in &mut old_changed[off1..lim1] {
                    *flag = true;
                }
                for flag in &mut new_changed[off2..lim2] {
                    *flag = true;
                }
                return;
            }
            Some(Some(reg)) => {
                // Recurse on prefix `[off1..reg.begin1]` vs `[off2..reg.begin2]`,
                // then tail-iterate on suffix `[reg.end1..lim1]` vs `[reg.end2..lim2]`.
                histogram_recurse(
                    a,
                    b,
                    off1,
                    reg.begin1,
                    off2,
                    reg.begin2,
                    head,
                    next_occ,
                    counts,
                    touched,
                    old_changed,
                    new_changed,
                );
                off1 = reg.end1;
                off2 = reg.end2;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn histogram_diff(
    a: &[u32],
    b: &[u32],
    num_ids: usize,
    off1: usize,
    lim1: usize,
    off2: usize,
    lim2: usize,
    old_changed: &mut [bool],
    new_changed: &mut [bool],
) {
    let mut head = vec![usize::MAX; num_ids];
    let mut next_occ = vec![usize::MAX; lim1 - off1];
    let mut counts = vec![0usize; num_ids];
    let mut touched = Vec::with_capacity((lim1 - off1).min(num_ids));

    histogram_recurse(
        a,
        b,
        off1,
        lim1,
        off2,
        lim2,
        &mut head,
        &mut next_occ,
        &mut counts,
        &mut touched,
        old_changed,
        new_changed,
    );
}

// ---------------------------------------------------------------------------
// Post-pass: xdl_change_compact + Git's indent heuristic (xdl_recs_shift)
// ---------------------------------------------------------------------------

// Constants from Git's `xdiff/xdiffi.c` (Michael Haggerty's indent heuristic):
const START_OF_FILE_PENALTY: i32 = 1;
const END_OF_FILE_PENALTY: i32 = 21;
const TOTAL_BLANK_WEIGHT: i32 = -30;
const POST_BLANK_WEIGHT: i32 = 6;
const RELATIVE_INDENT_PENALTY: i32 = -4;
const RELATIVE_INDENT_WITH_BLANK_PENALTY: i32 = 10;
const RELATIVE_OUTDENT_PENALTY: i32 = 24;
const RELATIVE_OUTDENT_WITH_BLANK_PENALTY: i32 = 17;
const RELATIVE_DEDENT_PENALTY: i32 = 23;
const RELATIVE_DEDENT_WITH_BLANK_PENALTY: i32 = 17;
const MAX_BLANKS: i32 = 20;
const MAX_INDENT: i32 = 200;

struct SplitMeasurement {
    end_of_file: bool,
    indent: i32,
    pre_blank: i32,
    pre_indent: i32,
    post_blank: i32,
    post_indent: i32,
}

#[derive(Clone, Copy)]
struct SplitScore {
    effective_indent: i32,
    penalty: i32,
}

/// Returns the indentation level of `line`, or `-1` if the line is blank (all spaces/tabs/CR).
/// Mirrors Git's `get_indent` in `xdiff/xdiffi.c` (tabs advance to next multiple of 8).
fn get_indent(line: &RawLine<'_>) -> i32 {
    let mut ret: i32 = 0;
    for &b in line.content {
        if b == b' ' {
            ret += 1;
        } else if b == b'\t' {
            ret += 8 - (ret % 8);
        } else if b == b'\r' {
            // Trailing CR before LF does not count as non-blank in Git's indent check.
            continue;
        } else {
            return ret.min(MAX_INDENT);
        }
    }
    -1
}

/// Measures characteristics of a potential hunk split point right before line `split` in `lines`.
/// Mirrors Git's `measure_split` in `xdiff/xdiffi.c`.
fn measure_split(lines: &[RawLine<'_>], split: usize) -> SplitMeasurement {
    let nrec = lines.len();
    let end_of_file = split >= nrec;
    let indent = if end_of_file {
        -1
    } else {
        get_indent(&lines[split])
    };

    // Scan backwards from `split - 1` counting blank lines until the first non-blank line.
    // Note: Git's `measure_split` runs this backward scan even when `split >= nrec` (EOF),
    // so trailing blank lines at EOF contribute to `pre_blank` / `pre_indent`.
    let mut pre_blank = 0i32;
    let mut pre_indent = -1i32;
    let mut i = split.min(nrec);
    while i > 0 {
        i -= 1;
        pre_indent = get_indent(&lines[i]);
        if pre_indent != -1 {
            break;
        }
        pre_blank += 1;
        if pre_blank == MAX_BLANKS {
            pre_indent = 0;
            break;
        }
    }

    // Scan forwards from `split + 1` counting blank lines after `lines[split]`.
    let mut post_blank = 0i32;
    let mut post_indent = -1i32;
    let mut j = split + 1;
    while j < nrec {
        post_indent = get_indent(&lines[j]);
        if post_indent != -1 {
            break;
        }
        post_blank += 1;
        if post_blank == MAX_BLANKS {
            post_indent = 0;
            break;
        }
        j += 1;
    }

    SplitMeasurement {
        end_of_file,
        indent,
        pre_blank,
        pre_indent,
        post_blank,
        post_indent,
    }
}

/// Adds the heuristic score of a single split boundary into `score`.
/// Mirrors Git's `score_add_split` in `xdiff/xdiffi.c`.
fn score_add_split(m: &SplitMeasurement, score: &mut SplitScore) {
    if m.pre_indent == -1 && m.pre_blank == 0 {
        score.penalty += START_OF_FILE_PENALTY;
    }
    if m.end_of_file {
        score.penalty += END_OF_FILE_PENALTY;
    }

    let post_blank = if m.indent == -1 {
        1 + m.post_blank
    } else {
        0
    };
    let total_blank = m.pre_blank + post_blank;

    score.penalty += TOTAL_BLANK_WEIGHT * total_blank;
    score.penalty += POST_BLANK_WEIGHT * post_blank;

    let indent = if m.indent != -1 {
        m.indent
    } else {
        m.post_indent
    };

    let any_blanks = total_blank != 0;

    // Effective indent & relative-indent penalties (exact match to Git's `score_add_split`
    // in `xdiff/xdiffi.c`):
    // `indent` is the indent of the line after the split (or `post_indent` if blank).
    // `effective_indent` is always `indent` except when `indent == -1`, where it's `-1`.
    // Wait: let's check all 4 cases:
    //   1. `indent == -1`: effective_indent = -1
    //   2. `m.pre_indent == -1`: effective_indent = indent
    //   3. `indent > m.pre_indent`: indent increased -> penalty RELATIVE_INDENT[_WITH_BLANK],
    //      effective_indent = indent (a split inside an indented block has the higher indent!)
    //   4. `indent == m.pre_indent`: effective_indent = indent
    //   5. `indent < m.pre_indent`: outdent or dedent -> penalty RELATIVE_OUTDENT/DEDENT,
    //      effective_indent = indent
    let effective_indent = if indent == -1 {
        -1
    } else if m.pre_indent == -1 {
        indent
    } else if indent > m.pre_indent {
        score.penalty += if any_blanks {
            RELATIVE_INDENT_WITH_BLANK_PENALTY
        } else {
            RELATIVE_INDENT_PENALTY
        };
        indent
    } else if indent == m.pre_indent {
        indent
    } else {
        if m.post_indent != -1 && m.post_indent > indent {
            score.penalty += if any_blanks {
                RELATIVE_OUTDENT_WITH_BLANK_PENALTY
            } else {
                RELATIVE_OUTDENT_PENALTY
            };
        } else {
            score.penalty += if any_blanks {
                RELATIVE_DEDENT_WITH_BLANK_PENALTY
            } else {
                RELATIVE_DEDENT_PENALTY
            };
        }
        indent
    };

    score.effective_indent += effective_indent;
}

/// Compares two split scores; returns `< 0` if `s1` is better (lower) than `s2`.
/// Mirrors Git's `score_cmp`.
fn score_cmp(s1: SplitScore, s2: SplitScore) -> i32 {
    let cmp_indents = (s1.effective_indent > s2.effective_indent) as i32
        - (s1.effective_indent < s2.effective_indent) as i32;
    60 * cmp_indents + (s1.penalty - s2.penalty)
}

/// One contiguous group of changed lines in one file, mirrored from `struct xdlgroup`.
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

    /// Advances to the next change group across one unchanged line (matching Git's
    /// `group_next` in `xdiff/xdiffi.c`).
    ///
    /// Note: empty groups (`start == end`) exist at every unchanged line boundary so that
    /// `g` and `go` stay in strict 1-to-1 lockstep across all unchanged lines!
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

    /// Moves to the previous change group across one unchanged line (matching Git's
    /// `group_previous` in `xdiff/xdiffi.c`).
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

    /// Slides the group up by one line if the line before `start` equals the line before `end`.
    /// When sliding up causes `g` to collide with a preceding changed line, absorbs the whole
    /// preceding group (matching Git's `group_slide_up`).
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

    /// Slides the group down by one line if the line at `end` equals the line at `start`.
    /// When sliding down causes `g` to collide with a following changed line, absorbs the whole
    /// following group (matching Git's `group_slide_down`).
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

/// Runs Git's `xdl_change_compact` + indent heuristic on one side (`ids`, `lines`, `changed`)
/// against the other side (`other_changed`).
///
/// Mirrors `xdl_change_compact` in `xdiff/xdiffi.c`:
/// 1. Slides each change group as far up and then as far down as possible, coalescing adjacent
///    groups whenever they collide (eliminating spurious intervening context lines).
/// 2. When a pure insertion/deletion group (`go.start == go.end`) can slide over a range of
///    equivalent positions (`earliest_end..=end`), evaluates Git's indent heuristic across all
///    candidate positions (up to 100 lines) and shifts the group to the lowest-scoring split.
fn compact_changes(
    ids: &[u32],
    lines: &[RawLine<'_>],
    changed: &mut [bool],
    other_changed: &[bool],
) {
    let mut g = ChangeGroup::first(changed);
    let mut go = ChangeGroup::first(other_changed);

    loop {
        if g.end != g.start {
            let mut end_matching_other: Option<usize>;
            let mut earliest_end: usize;

            loop {
                let mut groupsize = g.end - g.start;
                end_matching_other = None;

                // 1. Slide up as far as possible, merging with any preceding group we collide with.
                while g.slide_up(ids, changed) {
                    go.previous(other_changed);
                    if g.end - g.start != groupsize {
                        groupsize = g.end - g.start;
                    }
                }

                earliest_end = g.end;

                // 2. Slide down as far as possible, merging with any following group we collide with.
                // Check `go` BEFORE each slide_down AND after the final position!
                // Wait: in Git `xdiff/xdiffi.c`:
                //   end_matching_other = -1;
                //   do {
                //       if (go.end != go.start) end_matching_other = g.end;
                //   } while (!group_slide_down(...) && ...);
                //   Wait: if `g` slides down and merges with a later group (`g.end - g.start != groupsize`),
                //   we loop around and re-run step 1.
                //   Notice when `g.slide_down` succeeds, `go.next` advances `go`, and the NEXT
                //   iteration checks `if go.start != go.end`!
                //   Wait: what if `g` ALREADY had `go.start != go.end` at `earliest_end`?
                //   Our loop checks `if go.start != go.end` at `earliest_end` too!
                loop {
                    if go.start != go.end {
                        end_matching_other = Some(g.end);
                    }
                    if !g.slide_down(ids, changed) {
                        break;
                    }
                    go.next(other_changed);
                }

                // If coalescing grew the group, repeat from step 1.
                if g.end - g.start == groupsize {
                    break;
                }
            }

            // Check `end_matching_other` BEFORE sliding down as well as at each step, and note
            // that `g` starts at the top (earliest_end).
            if g.end == earliest_end {
                // Group cannot slide at all.
            } else if let Some(target_end) = end_matching_other {
                // Slide back up to align with the LAST (lowest) position where `go` was
                // non-empty, matching Git's `xdl_change_compact` (`end_matching_other`).
                while g.end > target_end {
                    if !g.slide_up(ids, changed) {
                        break;
                    }
                    go.previous(other_changed);
                }
            } else {
                // Pure insertion or pure deletion that can slide across `[earliest_end..=g.end]`.
                // Apply Git's indent heuristic (`xdl_recs_shift` inside `xdl_change_compact`):
                // Git checks `if (end - earliest_end > 100) start_end = end - 100;` and iterates
                // `cand_end` in `start_end..=end`, comparing with `score_cmp(score, best_score) <= 0`.
                let mut end = g.end;
                let mut start_end = earliest_end;
                if end - start_end > 100 {
                    start_end = end - 100;
                }
                let group_size = g.end - g.start;

                let mut best_shift: Option<usize> = None;
                let mut best_score = SplitScore {
                    effective_indent: 0,
                    penalty: 0,
                };

                for cand_end in start_end..=end {
                    let cand_start = cand_end - group_size;
                    let mut score = SplitScore {
                        effective_indent: 0,
                        penalty: 0,
                    };
                    let m_top = measure_split(lines, cand_start);
                    score_add_split(&m_top, &mut score);
                    let m_bot = measure_split(lines, cand_end);
                    score_add_split(&m_bot, &mut score);

                    if best_shift.is_none() || score_cmp(score, best_score) <= 0 {
                        best_score = score;
                        best_shift = Some(cand_end);
                    }
                }

                if let Some(target_end) = best_shift {
                    while end > target_end {
                        if !g.slide_up(ids, changed) {
                            break;
                        }
                        go.previous(other_changed);
                        end -= 1;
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

// ---------------------------------------------------------------------------
// Change script extraction, --ignore-blank-lines, funcname, -W, hunk building
// ---------------------------------------------------------------------------

/// One atomic change span in the edit script (0-based half-open intervals in old & new).
#[derive(Clone, Copy, Debug)]
struct Change {
    i1: usize,
    chg1: usize,
    i2: usize,
    chg2: usize,
    ignore: bool,
}

/// Builds the list of change spans from `(old_changed, new_changed)`, matching `xdl_build_script`.
fn build_change_script(
    old_changed: &[bool],
    new_changed: &[bool],
    old_lines: &[RawLine<'_>],
    new_lines: &[RawLine<'_>],
    options: &DiffOptions,
) -> Vec<Change> {
    let mut changes = Vec::new();
    let n1 = old_changed.len();
    let n2 = new_changed.len();
    let mut i1 = 0usize;
    let mut i2 = 0usize;

    while i1 < n1 || i2 < n2 {
        if (i1 < n1 && old_changed[i1]) || (i2 < n2 && new_changed[i2]) {
            let s1 = i1;
            let s2 = i2;
            while i1 < n1 && old_changed[i1] {
                i1 += 1;
            }
            while i2 < n2 && new_changed[i2] {
                i2 += 1;
            }
            let chg1 = i1 - s1;
            let chg2 = i2 - s2;
            let ignore = if options.ignore_blank_lines {
                old_lines[s1..s1 + chg1]
                    .iter()
                    .all(|l| is_blank_line_for_ignore(l, options))
                    && new_lines[s2..s2 + chg2]
                        .iter()
                        .all(|l| is_blank_line_for_ignore(l, options))
            } else {
                false
            };
            changes.push(Change {
                i1: s1,
                chg1,
                i2: s2,
                chg2,
                ignore,
            });
        } else {
            i1 += 1;
            i2 += 1;
        }
    }
    changes
}

/// Default Git funcname matcher (no custom gitattributes driver):
/// Matches lines starting with ASCII letter, `_`, or `$` (`isalpha(c) || c == '_' || c == '$'`),
/// matching `xdl_get_rec` / default `def_ff` in `xdiff/xemit.c`.
fn is_funcname_line(line: &RawLine<'_>) -> bool {
    match line.content.first().copied() {
        Some(b) => b.is_ascii_alphabetic() || b == b'_' || b == b'$',
        None => false,
    }
}

/// Formats a funcname line for `@@ ... @@ <funcname>`:
/// trims trailing ASCII whitespace (`' '`, `'\t'`, `'\r'`, `'\n'`) and caps at 80 bytes
/// (matching Git's `MAX_FUNCNAME_LEN` / `xdl_emit_hunk_hdr` truncation).
fn format_funcname(line: &RawLine<'_>) -> Option<String> {
    let mut end = line.content.len();
    while end > 0 && is_xdl_space(line.content[end - 1]) {
        end -= 1;
    }
    let slice = &line.content[..end.min(80)];
    if slice.is_empty() {
        return None;
    }
    // Git's default `def_ff` stops at the first non-UTF-8 byte or handles raw bytes.
    // Specifically, in C `git diff` on macOS, `xdl_emit_hunk_hdr` trims invalid UTF-8 / stops
    // if `utf8_width` fails or copies up to valid prefix — wait: let's match Git 2.39.5's
    // observed behavior on `b"func_\xff_name()"` -> `"func_"`, i.e., valid UTF-8 prefix,
    // trimmed of trailing whitespace!
    let valid_end = match std::str::from_utf8(slice) {
        Ok(_) => slice.len(),
        Err(e) => e.valid_up_to(),
    };
    let mut valid_slice = &slice[..valid_end];
    while let Some(&last) = valid_slice.last() {
        if is_xdl_space(last) {
            valid_slice = &valid_slice[..valid_slice.len() - 1];
        } else {
            break;
        }
    }
    if valid_slice.is_empty() {
        None
    } else {
        Some(String::from_utf8_lossy(valid_slice).into_owned())
    }
}

/// Finds the nearest preceding funcname line strictly before 0-based `start_idx` in `old_lines`.
fn find_funcname_before(old_lines: &[RawLine<'_>], start_idx: usize) -> Option<String> {
    let mut i = start_idx;
    while i > 0 {
        i -= 1;
        if is_funcname_line(&old_lines[i]) {
            return format_funcname(&old_lines[i]);
        }
    }
    None
}

/// Checks whether a line is completely blank (spaces/tabs/CR only) for `-W` function-context
/// comment/header inclusion (`is_empty_rec` in `xdiff/xemit.c`).
fn is_empty_rec(line: &RawLine<'_>) -> bool {
    line.content.iter().all(|&b| is_xdl_space(b))
}

/// Checks whether a hunk `[first_chg..=last_chg]` is an insertion of one or more complete
/// functions at EOF (`is_func_empty` in Git's `xdiff/xemit.c`):
/// - The change must be a pure insertion (`chg1 == 0`) at EOF (`i1 == old_lines.len()`), and
/// - At least one inserted line in `new_lines` matches `is_funcname_line`.
fn is_func_insertion_at_eof(
    changes: &[Change],
    first_chg: usize,
    last_chg: usize,
    old_lines: &[RawLine<'_>],
    new_lines: &[RawLine<'_>],
) -> bool {
    let first = &changes[first_chg];
    let last = &changes[last_chg];
    let chg1_total = (last.i1 + last.chg1) - first.i1;
    if chg1_total != 0 || first.i1 < old_lines.len() {
        return false;
    }
    let s2 = first.i2;
    let e2 = last.i2 + last.chg2;
    new_lines[s2..e2].iter().any(is_funcname_line)
}

/// Computes the `-W` (`--function-context`) start line in `old_lines` for a hunk starting at
/// change boundary `first_i1` (0-based), bounded below by `pre_limit`, mirroring Git's
/// `get_func_line` + comment pre-scan in `xdiff/xemit.c`:
/// 1. Walk backwards from `first_i1` until hitting a funcname line (or `pre_limit`).
///    - If `first_i1 < n1` and `old_lines[first_i1]` is already a funcname line, step 1
///      terminates immediately at `first_i1` (never jumping into the preceding function).
///    - If `first_i1 == n1` (pure insertion at EOF), starts scanning from `n1 - 1`.
/// 2. If step 1 landed on a funcname line, walk backwards over any contiguous non-blank,
///    non-funcname lines immediately preceding it (doc comments / attributes attached to that
///    function), stopping at a blank line, another funcname line, or `pre_limit`.
fn expand_func_start(
    old_lines: &[RawLine<'_>],
    first_i1: usize,
    pre_limit: usize,
) -> usize {
    if old_lines.is_empty() || first_i1 <= pre_limit {
        return first_i1;
    }
    let mut s = first_i1.min(old_lines.len());
    if s == old_lines.len() {
        s -= 1;
    }
    while s > pre_limit && !is_funcname_line(&old_lines[s]) {
        s -= 1;
    }
    if is_funcname_line(&old_lines[s]) {
        while s > pre_limit
            && !is_empty_rec(&old_lines[s - 1])
            && !is_funcname_line(&old_lines[s - 1])
        {
            s -= 1;
        }
    }
    s
}

/// Computes the `-W` (`--function-context`) exclusive end line in `old_lines` for a hunk
/// ending at `last_end1` (0-based exclusive), mirroring Git's `xdl_emit_diff`
/// (`XDF_FUNCTION_CONTEXT`) in `xdiff/xemit.c`:
/// 1. Scan forward from `last_end1` while `!is_funcname_line(&old_lines[e])`.
/// 2. If we stopped at a subsequent funcname line (`e < n1`), trim any immediately preceding
///    blank lines back down to `last_end1`. If we reached EOF (`e == n1`), keep all trailing
///    lines including blank lines at EOF.
fn expand_func_end(old_lines: &[RawLine<'_>], last_end1: usize) -> usize {
    let n1 = old_lines.len();
    if last_end1 >= n1 {
        return n1;
    }
    let mut e = last_end1;
    while e < n1 && !is_funcname_line(&old_lines[e]) {
        e += 1;
    }
    if e < n1 {
        while e > last_end1 && is_empty_rec(&old_lines[e - 1]) {
            e -= 1;
        }
    }
    e
}

/// Groups non-ignored changes into unified diff hunks, matching Git 2.39.5's `xdl_get_hunk`
/// and `xdl_emit_diff` in `xdiff/xemit.c` (including `-U<n>`, `--inter-hunk-context`,
/// `--ignore-blank-lines`, `-W` `--function-context`, and unified `@@` coordinates).
fn build_hunks(
    changes: &[Change],
    old_lines: &[RawLine<'_>],
    new_lines: &[RawLine<'_>],
    options: &DiffOptions,
) -> Vec<Hunk> {
    let n1 = old_lines.len();
    let n2 = new_lines.len();
    let ctx = options.context;
    let ihc = options.inter_hunk_context;

    struct HunkRange {
        first_chg: usize,
        last_chg: usize,
        s1: usize,
        e1: usize,
        s2: usize,
        e2: usize,
    }

    /// Recomputes `s2`/`e2` (and absorbs any ignored changes strictly inside `[s1..fc.i1]`
    /// and `[lc_end1..e1]`) so `(s1, s2)` lies on the unchanged diagonal before `first_chg`
    /// and `(e1, e2)` lies on the unchanged diagonal after `last_chg`.
    fn align_hunk_coords(
        r: &mut HunkRange,
        changes: &[Change],
        min_fc: usize,
        max_lc: usize,
        n2: usize,
    ) {
        while r.first_chg > min_fc {
            let prev = &changes[r.first_chg - 1];
            if prev.i1 > r.s1 || (prev.i1 == r.s1 && prev.chg1 > 0) {
                r.first_chg -= 1;
            } else {
                break;
            }
        }
        while r.last_chg < max_lc
            && changes[r.last_chg + 1].i1 + changes[r.last_chg + 1].chg1 <= r.e1
        {
            r.last_chg += 1;
        }

        let fc = &changes[r.first_chg];
        let lead = fc.i1.saturating_sub(r.s1).min(fc.i2);
        r.s1 = fc.i1 - lead;
        r.s2 = fc.i2 - lead;

        let lc = &changes[r.last_chg];
        let lc_end1 = lc.i1 + lc.chg1;
        let lc_end2 = lc.i2 + lc.chg2;
        let trail = r.e1.saturating_sub(lc_end1).min(n2 - lc_end2);
        r.e1 = lc_end1 + trail;
        r.e2 = lc_end2 + trail;
    }

    // Phase A + B: Build base hunks via Git's `xdl_get_hunk` algorithm.
    //
    // In Git 2.39.5 (`xdiff/xemit.c`), `xdl_emit_diff` processes hunks sequentially starting
    // from `cur_chg = 0`:
    //   1. Call `xdl_get_hunk(cur_chg, ctx, ihc)` to get the next non-ignored hunk `[fc..=lc]`,
    //      absorbing ignored changes strictly inside leading/trailing `< ctx` context and
    //      merging adjacent non-ignored changes separated by `<= 2*ctx + ihc` in both old and
    //      new coordinates.
    //   2. Compute standard `-U<n>` bounds `[s1..e1]` and `[s2..e2]`.
    //   3. If `--function-context` (`-W`) is enabled:
    //      - Expand `s1` backwards via `expand_func_start` (bounded by `prev_e1`), unless this
    //        hunk is a standalone EOF function insertion (`is_func_insertion_at_eof`).
    //        Also absorb any preceding ignored changes now inside `[s1..fc.i1]`.
    //      - Loop expanding `e1` forwards from `changes[lc]` via `expand_func_end` (unioned
    //        with `lc_end1 + ctx`), and while the immediately following change `next = changes[lc + 1]`
    //        (whether ignored or non-ignored!) has `min(next.i1 - ctx, expand_func_start(next.i1, e1)) <= e1`:
    //          advance `lc += 1` and re-expand `e1`!
    //        (Notice: advancing `lc` one `Change` at a time — WITHOUT re-applying `ihc` — matches
    //        Git's `xdl_emit_diff` exactly, including `W_fuzz_45`, `W_fuzz_76`, `W_fuzz_99`, and
    //        `-W --ignore-blank-lines` interactions!)
    //   4. Advance `cur_chg = lc + 1` and repeat.

    /// Runs `xdl_get_hunk` starting at `start_idx` (which may point at ignored changes),
    /// returning `Some((first_chg, last_chg))` for the next hunk or `None` if only ignored
    /// changes remain.
    fn next_base_hunk(
        changes: &[Change],
        start_idx: usize,
        ctx: usize,
        ihc: usize,
        n1: usize,
        n2: usize,
    ) -> Option<(usize, usize)> {
        // 1. Find the first non-ignored change at or after `start_idx`.
        let mut idx = start_idx;
        while idx < changes.len() && changes[idx].ignore {
            idx += 1;
        }
        if idx >= changes.len() {
            return None;
        }

        // Helper: absorb preceding ignored changes strictly within `< ctx` (down to `min_fc`).
        let absorb_pre = |mut fc: usize, min_fc: usize| -> usize {
            while fc > min_fc && changes[fc - 1].ignore {
                let prev = &changes[fc - 1];
                let gap = changes[fc].i1 - (prev.i1 + prev.chg1);
                if gap < ctx {
                    fc -= 1;
                } else {
                    break;
                }
            }
            fc
        };

        // Helper: absorb following ignored changes strictly within `< ctx`.
        let absorb_post = |mut lc: usize| -> usize {
            while lc + 1 < changes.len() && changes[lc + 1].ignore {
                let next = &changes[lc + 1];
                let gap = next.i1 - (changes[lc].i1 + changes[lc].chg1);
                if gap < ctx {
                    lc += 1;
                } else {
                    break;
                }
            }
            lc
        };

        let fc = absorb_pre(idx, start_idx);
        let mut lc = absorb_post(idx);

        // Compute trailing context edge `(e1, e2)` of the current hunk and merge any subsequent
        // non-ignored hunk whose leading context edge `(next_s1, next_s2)` satisfies
        // `next_s1 <= e1 + ihc && next_s2 <= e2 + ihc`.
        loop {
            let lc_end1 = changes[lc].i1 + changes[lc].chg1;
            let lc_end2 = changes[lc].i2 + changes[lc].chg2;
            let trail = ((lc_end1 + ctx).min(n1) - lc_end1).min((lc_end2 + ctx).min(n2) - lc_end2);
            let e1 = lc_end1 + trail;
            let e2 = lc_end2 + trail;

            let mut next_idx = lc + 1;
            while next_idx < changes.len() && changes[next_idx].ignore {
                next_idx += 1;
            }
            if next_idx >= changes.len() {
                break;
            }
            let next_fc = absorb_pre(next_idx, lc + 1);
            let next_i1 = changes[next_fc].i1;
            let next_i2 = changes[next_fc].i2;
            let lead = (next_i1 - next_i1.saturating_sub(ctx))
                .min(next_i2 - next_i2.saturating_sub(ctx));
            let next_s1 = next_i1 - lead;
            let next_s2 = next_i2 - lead;

            if next_s1 <= e1.saturating_add(ihc) && next_s2 <= e2.saturating_add(ihc) {
                lc = absorb_post(next_idx);
            } else {
                break;
            }
        }

        Some((fc, lc))
    }

    let mut ranges: Vec<HunkRange> = Vec::new();
    let mut scan_idx = 0usize;
    while let Some((fc, mut lc)) = next_base_hunk(changes, scan_idx, ctx, ihc, n1, n2) {
        let prev_e1 = ranges.last().map_or(0, |p| p.e1);
        let min_fc = scan_idx;

        let fc_c = &changes[fc];
        let lead = (fc_c.i1 - fc_c.i1.saturating_sub(ctx))
            .min(fc_c.i2 - fc_c.i2.saturating_sub(ctx));
        let mut s1 = fc_c.i1 - lead;
        let lc_c = &changes[lc];
        let lc_end1 = lc_c.i1 + lc_c.chg1;
        let lc_end2 = lc_c.i2 + lc_c.chg2;
        let trail = ((lc_end1 + ctx).min(n1) - lc_end1).min((lc_end2 + ctx).min(n2) - lc_end2);
        let mut e1 = lc_end1 + trail;

        let mut cur = HunkRange {
            first_chg: fc,
            last_chg: lc,
            s1,
            e1,
            s2: fc_c.i2 - lead,
            e2: lc_end2 + trail,
        };

        if options.function_context {
            // 1. Expand `s1` backwards unless this hunk is a standalone EOF function insertion.
            if !is_func_insertion_at_eof(changes, cur.first_chg, cur.last_chg, old_lines, new_lines)
            {
                let first_i1 = changes[cur.first_chg].i1;
                let func_s1 = expand_func_start(old_lines, first_i1, prev_e1);
                if func_s1 < s1 {
                    s1 = func_s1;
                }
            }
            cur.s1 = s1;

            // 2. Expand `e1` forwards from `changes[lc]` and merge subsequent `Change`s one by
            //    one (including ignored changes!) whenever their `-U<n>` or `-W` pre-context
            //    touches or overlaps `e1`.
            loop {
                let end1 = changes[lc].i1 + changes[lc].chg1;
                let func_e1 = expand_func_end(old_lines, end1);
                let u_e1 = (end1 + ctx).min(n1);
                e1 = e1.max(func_e1).max(u_e1);

                if lc + 1 < changes.len() {
                    let next = &changes[lc + 1];
                    let next_u_s1 = next.i1.saturating_sub(ctx);
                    let next_func_s1 = expand_func_start(old_lines, next.i1, e1);
                    if next_u_s1.min(next_func_s1) <= e1 {
                        lc += 1;
                        continue;
                    }
                }
                break;
            }
            cur.last_chg = lc;
            cur.e1 = e1;

            // Align `(s1, s2, e1, e2)` and absorb any ignored changes that now lie within
            // `[cur.s1..cur.first_chg]` (and never cross past `lc` on the right).
            align_hunk_coords(&mut cur, changes, min_fc, lc, n2);
        }

        scan_idx = cur.last_chg + 1;
        ranges.push(cur);
    }

    if ranges.is_empty() {
        return Vec::new();
    }

    // Step 4: Emit `Hunk` structs with exact 1-based coordinates, funcname header, and lines.
    let mut hunks = Vec::with_capacity(ranges.len());
    for r in ranges {
        let old_count = r.e1 - r.s1;
        let new_count = r.e2 - r.s2;
        // Git unified diff 1-based start coordinate convention (`xdl_emit_hunk_hdr`):
        // When count == 0, start is the 0-based index (so inserting before line 1 -> `0,0`,
        // inserting after line k -> `k,0`). When count > 0, start is `s + 1`.
        let old_start = if old_count == 0 { r.s1 } else { r.s1 + 1 };
        let new_start = if new_count == 0 { r.s2 } else { r.s2 + 1 };

        let funcname = find_funcname_before(old_lines, r.s1);

        let mut lines = Vec::with_capacity(old_count + new_count);
        let mut cur1 = r.s1;
        let mut cur2 = r.s2;

        for chg in &changes[r.first_chg..=r.last_chg] {
            // Emit unchanged context lines before `chg` (using `new_lines` content to match
            // Git's `xdl_emit_diff` behavior when `-w`/`-b`/`-i` match differing raw text).
            while cur1 < chg.i1 {
                lines.push(Line {
                    kind: LineKind::Context,
                    content: new_lines[cur2].content.to_vec(),
                });
                cur1 += 1;
                cur2 += 1;
            }
            // Emit removed lines from `old_lines`.
            for k in 0..chg.chg1 {
                lines.push(Line {
                    kind: LineKind::Removed,
                    content: old_lines[chg.i1 + k].content.to_vec(),
                });
            }
            // Emit added lines from `new_lines`.
            for k in 0..chg.chg2 {
                lines.push(Line {
                    kind: LineKind::Added,
                    content: new_lines[chg.i2 + k].content.to_vec(),
                });
            }
            cur1 = chg.i1 + chg.chg1;
            cur2 = chg.i2 + chg.chg2;
        }

        // Emit trailing context lines up to `r.e1`.
        while cur1 < r.e1 {
            lines.push(Line {
                kind: LineKind::Context,
                content: new_lines[cur2].content.to_vec(),
            });
            cur1 += 1;
            cur2 += 1;
        }

        hunks.push(Hunk {
            old_start,
            old_count,
            new_start,
            new_count,
            funcname,
            lines,
        });
    }

    hunks
}

/// Diffs two blob payloads into hunks.
///
/// - When `!options.text` and either `old` or `new` is binary (`is_binary_blob`), returns an
///   empty `Vec<Hunk>` (callers check `is_binary_blob` to distinguish binary files from
///   identical text files).
/// - Supports `Myers`, `Minimal`, `Patience`, and `Histogram` algorithms, post-diff
///   compaction & indent heuristic shifting, `-U<n>`, `--inter-hunk-context`,
///   `--function-context` (`-W`), `-w`, `-b`, `--ignore-blank-lines`, `-i`, `-a`,
///   missing trailing newlines, and arbitrary non-UTF-8 byte slices.
pub fn diff_blobs(old: &[u8], new: &[u8], options: &DiffOptions) -> Result<Vec<Hunk>> {
    if old == new {
        return Ok(Vec::new());
    }
    if !options.text && (is_binary_blob(old) || is_binary_blob(new)) {
        return Ok(Vec::new());
    }

    let prepared = PreparedFiles::prepare(old, new, options);
    let (mut old_changed, mut new_changed) = compute_changes(
        &prepared.old_ids,
        &prepared.new_ids,
        prepared.num_unique_ids,
        options.algorithm,
    );

    // Post-edit compaction + indent heuristic on both sides, matching Git's `xdl_do_diff`:
    // compact old side against new side, then new side against old side.
    compact_changes(
        &prepared.old_ids,
        &prepared.old_lines,
        &mut old_changed,
        &new_changed,
    );
    compact_changes(
        &prepared.new_ids,
        &prepared.new_lines,
        &mut new_changed,
        &old_changed,
    );

    let changes = build_change_script(
        &old_changed,
        &new_changed,
        &prepared.old_lines,
        &prepared.new_lines,
        options,
    );

    Ok(build_hunks(
        &changes,
        &prepared.old_lines,
        &prepared.new_lines,
        options,
    ))
}

// ---------------------------------------------------------------------------
// Tree & Index diffing (zero worktree I/O, O(1) identical subtree skipping)
// ---------------------------------------------------------------------------

/// Mode file-type bitmask matching POSIX/Git `S_IFMT` (`100xxx` regular, `120000` symlink,
/// `160000` gitlink).
#[inline]
fn file_type_bits(mode: u32) -> u32 {
    mode & 0o170000
}

#[inline]
fn is_gitlink_mode(mode: Option<u32>) -> bool {
    mode == Some(FileMode::Gitlink.to_octal())
}

/// Reads and parses a tree object from `odb` (returns an empty `Tree` when `id` is `None`).
fn load_tree(odb: &Odb, id: Option<&ObjectId>) -> Result<Tree> {
    let Some(oid) = id else {
        return Ok(Tree::new());
    };
    let obj = odb
        .read(oid)?
        .ok_or_else(|| Error::Other(format!("missing tree object {}", oid)))?;
    if obj.kind() != ObjectKind::Tree {
        return Err(Error::Other(format!(
            "expected tree object {}, got {:?}",
            oid,
            obj.kind()
        )));
    }
    Ok(Tree::parse(obj.data())?)
}

/// Reads the content bytes represented by a tree/index entry for diffing:
/// - For `160000` gitlinks, synthesizes `"Subproject commit <40-hex>\n"` without touching the ODB.
/// - For blobs/symlinks, reads the blob payload from `odb`.
fn load_entry_payload(odb: &Odb, mode: u32, id: &ObjectId) -> Result<Vec<u8>> {
    if mode == FileMode::Gitlink.to_octal() {
        return Ok(format!("Subproject commit {}\n", id.to_hex()).into_bytes());
    }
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

fn join_tree_path(prefix: &[u8], name: &[u8]) -> Vec<u8> {
    if prefix.is_empty() {
        name.to_vec()
    } else {
        let mut out = Vec::with_capacity(prefix.len() + 1 + name.len());
        out.extend_from_slice(prefix);
        out.push(b'/');
        out.extend_from_slice(name);
        out
    }
}

#[inline]
fn pathspec_matches_file(options: &DiffOptions, path: &[u8]) -> bool {
    match &options.pathspec {
        Some(ps) => ps.matches(path, false),
        None => true,
    }
}

#[inline]
fn pathspec_matches_dir_prefix(options: &DiffOptions, dir_path: &[u8]) -> bool {
    match &options.pathspec {
        Some(ps) => ps.matches_prefix(dir_path),
        None => true,
    }
}

/// Builds a `DiffFile` for an added entry (`None -> Some((mode, id))`).
fn build_added_file(
    odb: &Odb,
    path: Vec<u8>,
    new_mode: u32,
    new_id: ObjectId,
    options: &DiffOptions,
) -> Result<DiffFile> {
    let new_bytes = load_entry_payload(odb, new_mode, &new_id)?;
    let binary = !options.text && !is_gitlink_mode(Some(new_mode)) && is_binary_blob(&new_bytes);
    let hunks = if binary {
        Vec::new()
    } else {
        diff_blobs(b"", &new_bytes, options)?
    };
    Ok(DiffFile {
        old_path: None,
        new_path: Some(path),
        old_mode: None,
        new_mode: Some(new_mode),
        old_id: None,
        new_id: Some(new_id),
        status: DiffStatus::Added,
        similarity: None,
        hunks,
        binary,
    })
}

/// Builds a `DiffFile` for a deleted entry (`Some((mode, id)) -> None`).
fn build_deleted_file(
    odb: &Odb,
    path: Vec<u8>,
    old_mode: u32,
    old_id: ObjectId,
    options: &DiffOptions,
) -> Result<DiffFile> {
    let old_bytes = load_entry_payload(odb, old_mode, &old_id)?;
    let binary = !options.text && !is_gitlink_mode(Some(old_mode)) && is_binary_blob(&old_bytes);
    let hunks = if binary {
        Vec::new()
    } else {
        diff_blobs(&old_bytes, b"", options)?
    };
    Ok(DiffFile {
        old_path: Some(path),
        new_path: None,
        old_mode: Some(old_mode),
        new_mode: None,
        old_id: Some(old_id),
        new_id: None,
        status: DiffStatus::Deleted,
        similarity: None,
        hunks,
        binary,
    })
}

/// Builds a `DiffFile` for a modified or type-changed entry (`Some((old_mode, old_id)) -> Some((new_mode, new_id))`).
fn build_modified_file(
    odb: &Odb,
    path: Vec<u8>,
    old_mode: u32,
    old_id: ObjectId,
    new_mode: u32,
    new_id: ObjectId,
    options: &DiffOptions,
) -> Result<DiffFile> {
    let is_typechange = file_type_bits(old_mode) != file_type_bits(new_mode);
    let status = if is_typechange {
        DiffStatus::TypeChanged
    } else {
        DiffStatus::Modified
    };

    if old_id == new_id && !is_typechange {
        // Pure mode change (e.g. `100644` -> `100755`): check binary flag without computing hunks.
        let binary = if options.text || is_gitlink_mode(Some(old_mode)) {
            false
        } else {
            let bytes = load_entry_payload(odb, old_mode, &old_id)?;
            is_binary_blob(&bytes)
        };
        return Ok(DiffFile {
            old_path: Some(path.clone()),
            new_path: Some(path),
            old_mode: Some(old_mode),
            new_mode: Some(new_mode),
            old_id: Some(old_id),
            new_id: Some(new_id),
            status,
            similarity: None,
            hunks: Vec::new(),
            binary,
        });
    }

    let old_bytes = load_entry_payload(odb, old_mode, &old_id)?;
    let new_bytes = load_entry_payload(odb, new_mode, &new_id)?;
    let old_bin = !options.text && !is_gitlink_mode(Some(old_mode)) && is_binary_blob(&old_bytes);
    let new_bin = !options.text && !is_gitlink_mode(Some(new_mode)) && is_binary_blob(&new_bytes);
    let binary = old_bin || new_bin;
    let hunks = if binary {
        Vec::new()
    } else {
        diff_blobs(&old_bytes, &new_bytes, options)?
    };

    Ok(DiffFile {
        old_path: Some(path.clone()),
        new_path: Some(path),
        old_mode: Some(old_mode),
        new_mode: Some(new_mode),
        old_id: Some(old_id),
        new_id: Some(new_id),
        status,
        similarity: None,
        hunks,
        binary,
    })
}

/// Recursively emits every leaf inside a tree as Added (`is_add = true`) or Deleted (`is_add = false`),
/// pruning subtrees with `Pathspec::matches_prefix`.
fn walk_single_tree(
    odb: &Odb,
    tree_id: &ObjectId,
    prefix: &[u8],
    is_add: bool,
    options: &DiffOptions,
    out: &mut Vec<DiffFile>,
) -> Result<()> {
    let tree = load_tree(odb, Some(tree_id))?;
    for entry in tree.entries() {
        let path = join_tree_path(prefix, entry.name());
        if entry.mode().is_tree() {
            if pathspec_matches_dir_prefix(options, &path) {
                walk_single_tree(odb, entry.id(), &path, is_add, options, out)?;
            }
        } else if pathspec_matches_file(options, &path) {
            if is_add {
                out.push(build_added_file(
                    odb,
                    path,
                    entry.mode().to_octal(),
                    *entry.id(),
                    options,
                )?);
            } else {
                out.push(build_deleted_file(
                    odb,
                    path,
                    entry.mode().to_octal(),
                    *entry.id(),
                    options,
                )?);
            }
        }
    }
    Ok(())
}

/// Recursively collects unmodified leaf entries from a tree (used only when `--find-copies-harder`
/// is explicitly requested).
fn collect_unmodified_subtree(
    odb: &Odb,
    tree_id: &ObjectId,
    prefix: &[u8],
    options: &DiffOptions,
    out: &mut Vec<UnmodifiedSource>,
) -> Result<()> {
    let tree = load_tree(odb, Some(tree_id))?;
    for entry in tree.entries() {
        let path = join_tree_path(prefix, entry.name());
        if entry.mode().is_tree() {
            if pathspec_matches_dir_prefix(options, &path) {
                collect_unmodified_subtree(odb, entry.id(), &path, options, out)?;
            }
        } else if pathspec_matches_file(options, &path) {
            out.push(UnmodifiedSource {
                path,
                mode: entry.mode().to_octal(),
                id: *entry.id(),
            });
        }
    }
    Ok(())
}

/// Parallel sorted merge-walk over two Git trees:
/// - Skips identical subtree OIDs in O(1) without reading the subtree object (unless
///   `unmodified_out` is `Some` for `--find-copies-harder`).
/// - Prunes subtrees that cannot match `options.pathspec` via `Pathspec::matches_prefix`.
/// - Handles file <-> directory replacements cleanly (emitting Deleted for the file and Added
///   for the subtree's leaves, or vice versa).
/// - Never touches the worktree and passively handles `160000` gitlinks.
fn walk_tree_pair(
    odb: &Odb,
    old_id: Option<&ObjectId>,
    new_id: Option<&ObjectId>,
    prefix: &[u8],
    options: &DiffOptions,
    out: &mut Vec<DiffFile>,
    mut unmodified_out: Option<&mut Vec<UnmodifiedSource>>,
) -> Result<()> {
    // O(1) identical subtree skip!
    if old_id == new_id {
        if let (Some(id), Some(unmod)) = (old_id, unmodified_out.as_deref_mut()) {
            collect_unmodified_subtree(odb, id, prefix, options, unmod)?;
        }
        return Ok(());
    }

    let old_tree = load_tree(odb, old_id)?;
    let new_tree = load_tree(odb, new_id)?;
    let old_entries = old_tree.entries();
    let new_entries = new_tree.entries();

    let mut i = 0usize;
    let mut j = 0usize;

    while i < old_entries.len() || j < new_entries.len() {
        let ord = match (old_entries.get(i), new_entries.get(j)) {
            (Some(oe), Some(ne)) => compare_tree_names(
                oe.name(),
                oe.mode().is_tree(),
                ne.name(),
                ne.mode().is_tree(),
            ),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => break,
        };

        match ord {
            Ordering::Less => {
                let oe = &old_entries[i];
                i += 1;
                let path = join_tree_path(prefix, oe.name());
                if oe.mode().is_tree() {
                    if pathspec_matches_dir_prefix(options, &path) {
                        walk_single_tree(odb, oe.id(), &path, false, options, out)?;
                    }
                } else if pathspec_matches_file(options, &path) {
                    out.push(build_deleted_file(
                        odb,
                        path,
                        oe.mode().to_octal(),
                        *oe.id(),
                        options,
                    )?);
                }
            }
            Ordering::Greater => {
                let ne = &new_entries[j];
                j += 1;
                let path = join_tree_path(prefix, ne.name());
                if ne.mode().is_tree() {
                    if pathspec_matches_dir_prefix(options, &path) {
                        walk_single_tree(odb, ne.id(), &path, true, options, out)?;
                    }
                } else if pathspec_matches_file(options, &path) {
                    out.push(build_added_file(
                        odb,
                        path,
                        ne.mode().to_octal(),
                        *ne.id(),
                        options,
                    )?);
                }
            }
            Ordering::Equal => {
                let oe = &old_entries[i];
                let ne = &new_entries[j];
                i += 1;
                j += 1;
                let path = join_tree_path(prefix, oe.name());
                if oe.mode().is_tree() && ne.mode().is_tree() {
                    if oe.id() == ne.id() {
                        // O(1) identical subtree skip — do NOT read subtree object from ODB!
                        if let Some(unmod) = unmodified_out.as_deref_mut() {
                            if pathspec_matches_dir_prefix(options, &path) {
                                collect_unmodified_subtree(odb, oe.id(), &path, options, unmod)?;
                            }
                        }
                    } else if pathspec_matches_dir_prefix(options, &path) {
                        walk_tree_pair(
                            odb,
                            Some(oe.id()),
                            Some(ne.id()),
                            &path,
                            options,
                            out,
                            unmodified_out.as_deref_mut(),
                        )?;
                    }
                } else {
                    // Same name, both non-trees (file, symlink, or gitlink).
                    if oe.mode() == ne.mode() && oe.id() == ne.id() {
                        if let Some(unmod) = unmodified_out.as_deref_mut() {
                            if pathspec_matches_file(options, &path) {
                                unmod.push(UnmodifiedSource {
                                    path,
                                    mode: oe.mode().to_octal(),
                                    id: *oe.id(),
                                });
                            }
                        }
                    } else if pathspec_matches_file(options, &path) {
                        out.push(build_modified_file(
                            odb,
                            path,
                            oe.mode().to_octal(),
                            *oe.id(),
                            ne.mode().to_octal(),
                            *ne.id(),
                            options,
                        )?);
                    }
                }
            }
        }
    }

    Ok(())
}

/// Diffs two trees (either side may be `None` for "empty tree").
///
/// Must read only object-database data: a tree-to-tree diff must never touch the worktree.
/// Skips identical subtree OIDs in O(1), prunes subtrees via `Pathspec::matches_prefix`,
/// passively handles `160000` gitlinks, and runs rename/copy detection when
/// `options.detect_renames || options.detect_copies`.
pub fn diff_trees(
    odb: &Odb,
    old: Option<&ObjectId>,
    new: Option<&ObjectId>,
    options: &DiffOptions,
) -> Result<Vec<DiffFile>> {
    diff_trees_with_rename_options(odb, old, new, options, None)
}

/// Extended variant of [`diff_trees`] allowing callers to supply explicit [`RenameOptions`]
/// (including `find_copies_harder` and `max_candidates`).
pub fn diff_trees_with_rename_options(
    odb: &Odb,
    old: Option<&ObjectId>,
    new: Option<&ObjectId>,
    options: &DiffOptions,
    rename_options: Option<&RenameOptions>,
) -> Result<Vec<DiffFile>> {
    let mut files = Vec::new();
    let collect_unmod = options.detect_copies
        && rename_options.map_or(false, |ro| ro.find_copies_harder);
    let mut unmodified = Vec::new();

    walk_tree_pair(
        odb,
        old,
        new,
        b"",
        options,
        &mut files,
        if collect_unmod {
            Some(&mut unmodified)
        } else {
            None
        },
    )?;

    if options.detect_renames || options.detect_copies {
        let ro = match rename_options {
            Some(r) => r.clone(),
            None => RenameOptions {
                rename_threshold: options.rename_threshold,
                copy_threshold: options.copy_threshold,
                find_copies_harder: false,
                max_candidates: 1000,
            },
        };
        detect_renames_with_odb(
            odb,
            &mut files,
            &unmodified,
            &ro,
            options.detect_copies,
            options,
        )?;
    }

    Ok(files)
}

/// Flattens a Git tree into `(path -> (mode, id))`, pruning subtrees with `Pathspec::matches_prefix`.
fn flatten_tree_for_index(
    odb: &Odb,
    tree_id: &ObjectId,
    prefix: &[u8],
    options: &DiffOptions,
    out: &mut BTreeMap<Vec<u8>, (u32, ObjectId)>,
) -> Result<()> {
    let tree = load_tree(odb, Some(tree_id))?;
    for entry in tree.entries() {
        let path = join_tree_path(prefix, entry.name());
        if entry.mode().is_tree() {
            if pathspec_matches_dir_prefix(options, &path) {
                flatten_tree_for_index(odb, entry.id(), &path, options, out)?;
            }
        } else if pathspec_matches_file(options, &path) {
            out.insert(path, (entry.mode().to_octal(), *entry.id()));
        }
    }
    Ok(())
}

/// Diffs a tree (or empty tree when `tree` is `None`) against a read-only [`IndexView`]
/// (analogous to `git diff --cached` / `git diff-index --cached`).
///
/// - When an index path has non-zero conflict stage entries (stages 1/2/3):
///   - If `options.include_unmerged` is `true`, emits a [`DiffStatus::Unmerged`] entry
///     (preserving the tree-side mode/OID when present, matching `git diff-index --cached`).
///   - If `options.include_unmerged` is `false`, returns [`Error::BadInput`] describing the
///     unmerged path.
/// - Never touches the worktree or mutates the index.
pub fn diff_tree_to_index(
    odb: &Odb,
    tree: Option<&ObjectId>,
    index: &dyn IndexView,
    options: &DiffOptions,
) -> Result<Vec<DiffFile>> {
    // 1. Collect tree entries matching pathspec.
    let mut tree_entries: BTreeMap<Vec<u8>, (u32, ObjectId)> = BTreeMap::new();
    if let Some(tid) = tree {
        flatten_tree_for_index(odb, tid, b"", options, &mut tree_entries)?;
    }

    // 2. Group index entries by path (stage 0 vs unmerged conflict stages > 0).
    enum IndexPathState {
        Merged(u32, ObjectId),
        Unmerged,
    }
    let mut index_entries: BTreeMap<Vec<u8>, IndexPathState> = BTreeMap::new();
    for entry in index.iter() {
        if !pathspec_matches_file(options, entry.path) {
            continue;
        }
        let path_vec = entry.path.to_vec();
        if entry.stage > 0 {
            index_entries.insert(path_vec, IndexPathState::Unmerged);
        } else {
            // Only store stage 0 if no conflict stage already marked this path unmerged.
            index_entries
                .entry(path_vec)
                .or_insert(IndexPathState::Merged(entry.mode, *entry.id));
        }
    }

    // 3. Sorted merge over `tree_entries` and `index_entries`.
    let mut files = Vec::new();
    let mut tree_iter = tree_entries.into_iter().peekable();
    let mut idx_iter = index_entries.into_iter().peekable();

    loop {
        let ord = match (tree_iter.peek(), idx_iter.peek()) {
            (Some((tp, _)), Some((ip, _))) => tp.cmp(ip),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => break,
        };

        match ord {
            Ordering::Less => {
                let (path, (old_mode, old_id)) = tree_iter.next().unwrap();
                files.push(build_deleted_file(odb, path, old_mode, old_id, options)?);
            }
            Ordering::Greater => {
                let (path, state) = idx_iter.next().unwrap();
                match state {
                    IndexPathState::Merged(new_mode, new_id) => {
                        files.push(build_added_file(odb, path, new_mode, new_id, options)?);
                    }
                    IndexPathState::Unmerged => {
                        if !options.include_unmerged {
                            return Err(Error::BadInput(format!(
                                "unmerged path: {}",
                                String::from_utf8_lossy(&path)
                            )));
                        }
                        files.push(DiffFile {
                            old_path: Some(path.clone()),
                            new_path: Some(path),
                            old_mode: None,
                            new_mode: None,
                            old_id: None,
                            new_id: None,
                            status: DiffStatus::Unmerged,
                            similarity: None,
                            hunks: Vec::new(),
                            binary: false,
                        });
                    }
                }
            }
            Ordering::Equal => {
                let (path, (old_mode, old_id)) = tree_iter.next().unwrap();
                let (_, state) = idx_iter.next().unwrap();
                match state {
                    IndexPathState::Merged(new_mode, new_id) => {
                        if old_mode != new_mode || old_id != new_id {
                            files.push(build_modified_file(
                                odb, path, old_mode, old_id, new_mode, new_id, options,
                            )?);
                        }
                    }
                    IndexPathState::Unmerged => {
                        if !options.include_unmerged {
                            return Err(Error::BadInput(format!(
                                "unmerged path: {}",
                                String::from_utf8_lossy(&path)
                            )));
                        }
                        files.push(DiffFile {
                            old_path: Some(path.clone()),
                            new_path: Some(path),
                            old_mode: Some(old_mode),
                            new_mode: None,
                            old_id: Some(old_id),
                            new_id: None,
                            status: DiffStatus::Unmerged,
                            similarity: None,
                            hunks: Vec::new(),
                            binary: false,
                        });
                    }
                }
            }
        }
    }

    if options.detect_renames || options.detect_copies {
        let ro = RenameOptions {
            rename_threshold: options.rename_threshold,
            copy_threshold: options.copy_threshold,
            find_copies_harder: false,
            max_candidates: 1000,
        };
        detect_renames_with_odb(odb, &mut files, &[], &ro, options.detect_copies, options)?;
    }

    Ok(files)
}

// ---------------------------------------------------------------------------
// Upstream-compatible Diff Formatters (unified, stat, shortstat, numstat, raw)
// ---------------------------------------------------------------------------

/// Default abbreviated OID length in Git diff headers (`--raw` / `index a..b`).
const DEFAULT_ABBREV: usize = 7;

/// Formats a path with Git C-style quoting (`quote_c_style`) when it contains control
/// characters, double quotes, backslashes, or non-ASCII bytes (>= 0x80).
fn quote_path_git(path: &[u8]) -> String {
    let needs_quote = path
        .iter()
        .any(|&b| b < 0x20 || b == b'"' || b == b'\\' || b >= 0x7f);
    if !needs_quote {
        return String::from_utf8_lossy(path).into_owned();
    }
    let mut out = String::with_capacity(path.len() + 2);
    out.push('"');
    for &b in path {
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x07 => out.push_str("\\a"),
            0x08 => out.push_str("\\b"),
            0x0c => out.push_str("\\f"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x0b => out.push_str("\\v"),
            c if c < 0x20 || c >= 0x7f => {
                out.push_str(&format!("\\{:03o}", c));
            }
            c => out.push(c as char),
        }
    }
    out.push('"');
    out
}

/// Formats a prefixed path (`a/<path>` or `b/<path>`) using Git C-style quoting when needed.
fn format_ab_path(prefix: char, path: &[u8]) -> String {
    let mut full = Vec::with_capacity(path.len() + 2);
    full.push(prefix as u8);
    full.push(b'/');
    full.extend_from_slice(path);
    quote_path_git(&full)
}

/// Formats a `---` or `+++` header path; appends a trailing `\t` if the unquoted path contains
/// a space (matching Git 2.39.5 `emit_diff_symbol` / `DIFF_SYMBOL_HEADER`).
fn format_header_path(prefix: char, path: &[u8]) -> String {
    let mut full = Vec::with_capacity(path.len() + 2);
    full.push(prefix as u8);
    full.push(b'/');
    full.extend_from_slice(path);
    let quoted = quote_path_git(&full);
    if !quoted.starts_with('"') && full.contains(&b' ') {
        format!("{}\t", quoted)
    } else {
        quoted
    }
}

/// Formats an abbreviated hex OID (all zeros when `None`).
fn format_abbrev_oid(id: Option<&ObjectId>, abbrev: usize) -> String {
    match id {
        Some(oid) => {
            let hex = oid.to_hex();
            let n = abbrev.min(hex.len());
            hex[..n].to_string()
        }
        None => "0".repeat(abbrev.min(40)),
    }
}

/// Formats a rename/copy path pair using Git's `{old => new}` shared directory prefix/suffix
/// compression (`pprint_rename` in `diff.c`).
pub fn format_rename_path(old_path: &[u8], new_path: &[u8]) -> String {
    let a = quote_path_git(old_path);
    let b = quote_path_git(new_path);
    // When either path requires C-style quoting, Git emits `"old" => "new"` without `{...}`
    // brace compression.
    if a.starts_with('"') || b.starts_with('"') {
        return format!("{} => {}", a, b);
    }
    let ab = a.as_bytes();
    let bb = b.as_bytes();

    // Find longest common prefix ending at a `/` boundary.
    let mut pfx_end = 0usize;
    let mut i = 0usize;
    while i < ab.len() && i < bb.len() && ab[i] == bb[i] {
        if ab[i] == b'/' {
            pfx_end = i + 1;
        }
        i += 1;
    }

    // Find longest common suffix starting at a `/` boundary (without overlapping prefix).
    // First handle the case where one remainder is a whole-component suffix of the other
    // (preceded by a `/` in the longer remainder) when a non-empty common directory prefix
    // exists (`pfx_end > 0`), e.g.:
    //   `Lib/test/test_importlib/data03/namespace/resource1.txt` ->
    //   `Lib/test/test_importlib/resources/data03/namespace/resource1.txt`
    // yields `Lib/test/test_importlib/{ => resources}/data03/namespace/resource1.txt`,
    // and `Lib/tkinter/test/test_ttk/test_widgets.py` -> `Lib/test/test_ttk/test_widgets.py`
    // yields `Lib/{tkinter => }/test/test_ttk/test_widgets.py`.
    // Note: when `pfx_end == 0` (e.g. `a.c` -> `sub/a.c`), Git emits `a.c => sub/a.c` (no
    // empty-side brace compression at the root).
    let a_rem = &ab[pfx_end..];
    let b_rem = &bb[pfx_end..];
    if pfx_end > 0 {
        if a_rem.len() > b_rem.len()
            && a_rem.ends_with(b_rem)
            && a_rem[a_rem.len() - b_rem.len() - 1] == b'/'
        {
            let mid_a = &a_rem[..a_rem.len() - b_rem.len() - 1];
            return format!(
                "{}{{{} => }}/{}",
                &a[..pfx_end],
                String::from_utf8_lossy(mid_a),
                String::from_utf8_lossy(b_rem)
            );
        }
        if b_rem.len() > a_rem.len()
            && b_rem.ends_with(a_rem)
            && b_rem[b_rem.len() - a_rem.len() - 1] == b'/'
        {
            let mid_b = &b_rem[..b_rem.len() - a_rem.len() - 1];
            return format!(
                "{}{{ => {}}}/{}",
                &a[..pfx_end],
                String::from_utf8_lossy(mid_b),
                String::from_utf8_lossy(a_rem)
            );
        }
    }

    let mut sfx_len = 0usize;
    let mut k = 0usize;
    while k < a_rem.len() && k < b_rem.len() && a_rem[a_rem.len() - 1 - k] == b_rem[b_rem.len() - 1 - k]
    {
        if a_rem[a_rem.len() - 1 - k] == b'/' {
            sfx_len = k + 1; // includes the leading '/' of the suffix
        }
        k += 1;
    }

    if pfx_end == 0 && sfx_len == 0 {
        return format!("{} => {}", a, b);
    }

    let mid_a = &a_rem[..a_rem.len() - sfx_len];
    let mid_b = &b_rem[..b_rem.len() - sfx_len];
    let suffix = &a_rem[a_rem.len() - sfx_len..];

    format!(
        "{}{{{} => {}}}{}",
        &a[..pfx_end],
        String::from_utf8_lossy(mid_a),
        String::from_utf8_lossy(mid_b),
        String::from_utf8_lossy(suffix)
    )
}

/// Display path for `--stat` / `--numstat` (handles renames/copies via `{old => new}`).
fn format_display_path(f: &DiffFile) -> String {
    match f.status {
        DiffStatus::Renamed | DiffStatus::Copied => {
            let old = f.old_path.as_deref().unwrap_or(b"");
            let new = f.new_path.as_deref().unwrap_or(b"");
            format_rename_path(old, new)
        }
        _ => {
            let p = f
                .new_path
                .as_deref()
                .or(f.old_path.as_deref())
                .unwrap_or(b"");
            quote_path_git(p)
        }
    }
}

/// Counts `(insertions, deletions)` across a `DiffFile`'s hunks.
fn count_hunk_lines(f: &DiffFile) -> (usize, usize) {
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

/// Reads the trailing-newline status for the last line of each side from `odb`, if available,
/// so `format_unified` can emit `\ No newline at end of file` accurately.
fn side_line_meta(odb: Option<&Odb>, mode: Option<u32>, id: Option<&ObjectId>) -> Option<(usize, bool)> {
    let (Some(odb), Some(mode), Some(id)) = (odb, mode, id) else {
        return None;
    };
    let bytes = load_entry_payload(odb, mode, id).ok()?;
    let lines = split_lines(&bytes);
    let last_has_nl = lines.last().map_or(true, |l| l.has_nl);
    Some((lines.len(), last_has_nl))
}

/// Emits formatted hunk text (including `@@ ... @@` headers and `\ No newline at end of file`)
/// into `out`.
fn write_hunks_bytes(
    out: &mut Vec<u8>,
    hunks: &[Hunk],
    old_meta: Option<(usize, bool)>,
    new_meta: Option<(usize, bool)>,
) {
    for h in hunks {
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
        if let Some(ref f) = h.funcname {
            out.push(b' ');
            out.extend_from_slice(f.as_bytes());
        }
        out.push(b'\n');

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
                    out.push(b' ');
                    out.extend_from_slice(&l.content);
                    out.push(b'\n');
                    old_idx += 1;
                    new_idx += 1;
                    if let Some((n_new, last_has_nl)) = new_meta {
                        if new_idx == n_new && !last_has_nl {
                            out.extend_from_slice(b"\\ No newline at end of file\n");
                        }
                    }
                }
                LineKind::Removed => {
                    out.push(b'-');
                    out.extend_from_slice(&l.content);
                    out.push(b'\n');
                    old_idx += 1;
                    if let Some((n_old, last_has_nl)) = old_meta {
                        if old_idx == n_old && !last_has_nl {
                            out.extend_from_slice(b"\\ No newline at end of file\n");
                        }
                    }
                }
                LineKind::Added => {
                    out.push(b'+');
                    out.extend_from_slice(&l.content);
                    out.push(b'\n');
                    new_idx += 1;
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

/// Formats `files` as a Git unified patch (`git diff -p`), matching Git 2.39.5 byte-for-byte
/// across regular modifications, additions, deletions, renames, copies, mode-only changes,
/// type changes (emitted as delete + create pair), binary files, unmerged paths, and
/// `\ No newline at end of file`.
///
/// Pass `odb = Some(odb)` to resolve trailing-newline markers and typechange split hunks
/// directly from blob payloads; pass `None` when formatting purely in-memory `DiffFile` values.
pub fn format_unified(files: &[DiffFile], odb: Option<&Odb>) -> Vec<u8> {
    format_unified_with_abbrev(files, odb, DEFAULT_ABBREV)
}

/// Like [`format_unified`] with a configurable OID abbreviation length (`--abbrev`).
pub fn format_unified_with_abbrev(
    files: &[DiffFile],
    odb: Option<&Odb>,
    abbrev: usize,
) -> Vec<u8> {
    let mut out = Vec::new();
    let default_opts = DiffOptions::default();

    for f in files {
        match f.status {
            DiffStatus::Unmerged => {
                let p = f
                    .old_path
                    .as_deref()
                    .or(f.new_path.as_deref())
                    .unwrap_or(b"");
                out.extend_from_slice(b"* Unmerged path ");
                out.extend_from_slice(quote_path_git(p).as_bytes());
                out.push(b'\n');
            }
            DiffStatus::TypeChanged => {
                // Git 2.39.5 splits a typechange into two patch sections: a delete of the old
                // type followed by a create of the new type.
                let path = f
                    .new_path
                    .as_deref()
                    .or(f.old_path.as_deref())
                    .unwrap_or(b"");
                let a_path = format_ab_path('a', path);
                let b_path = format_ab_path('b', path);

                // Part 1: Deleted old side
                out.extend_from_slice(format!("diff --git {} {}\n", a_path, b_path).as_bytes());
                if let Some(om) = f.old_mode {
                    out.extend_from_slice(format!("deleted file mode {:06o}\n", om).as_bytes());
                }
                let old_hex = format_abbrev_oid(f.old_id.as_ref(), abbrev);
                let zero_hex = format_abbrev_oid(None, abbrev);
                out.extend_from_slice(format!("index {}..{}\n", old_hex, zero_hex).as_bytes());

                if let (Some(odb), Some(om), Some(oid)) = (odb, f.old_mode, f.old_id.as_ref()) {
                    if let Ok(old_bytes) = load_entry_payload(odb, om, oid) {
                        let old_bin = !is_gitlink_mode(Some(om)) && is_binary_blob(&old_bytes);
                        if old_bin {
                            out.extend_from_slice(
                                format!("Binary files {} and /dev/null differ\n", a_path)
                                    .as_bytes(),
                            );
                        } else if !old_bytes.is_empty() {
                            out.extend_from_slice(
                                format!("--- {}\n+++ /dev/null\n", format_header_path('a', path))
                                    .as_bytes(),
                            );
                            if let Ok(del_hunks) = diff_blobs(&old_bytes, b"", &default_opts) {
                                let lines = split_lines(&old_bytes);
                                let meta = Some((lines.len(), lines.last().map_or(true, |l| l.has_nl)));
                                write_hunks_bytes(&mut out, &del_hunks, meta, Some((0, true)));
                            }
                        }
                    }
                } else if f.binary {
                    out.extend_from_slice(
                        format!("Binary files {} and /dev/null differ\n", a_path).as_bytes(),
                    );
                }

                // Part 2: New side
                out.extend_from_slice(format!("diff --git {} {}\n", a_path, b_path).as_bytes());
                if let Some(nm) = f.new_mode {
                    out.extend_from_slice(format!("new file mode {:06o}\n", nm).as_bytes());
                }
                let new_hex = format_abbrev_oid(f.new_id.as_ref(), abbrev);
                out.extend_from_slice(format!("index {}..{}\n", zero_hex, new_hex).as_bytes());

                if let (Some(odb), Some(nm), Some(nid)) = (odb, f.new_mode, f.new_id.as_ref()) {
                    if let Ok(new_bytes) = load_entry_payload(odb, nm, nid) {
                        let new_bin = !is_gitlink_mode(Some(nm)) && is_binary_blob(&new_bytes);
                        if new_bin {
                            out.extend_from_slice(
                                format!("Binary files /dev/null and {} differ\n", b_path)
                                    .as_bytes(),
                            );
                        } else if !new_bytes.is_empty() {
                            out.extend_from_slice(
                                format!("--- /dev/null\n+++ {}\n", format_header_path('b', path))
                                    .as_bytes(),
                            );
                            if let Ok(add_hunks) = diff_blobs(b"", &new_bytes, &default_opts) {
                                let lines = split_lines(&new_bytes);
                                let meta = Some((lines.len(), lines.last().map_or(true, |l| l.has_nl)));
                                write_hunks_bytes(&mut out, &add_hunks, Some((0, true)), meta);
                            }
                        }
                    }
                } else if f.binary {
                    out.extend_from_slice(
                        format!("Binary files /dev/null and {} differ\n", b_path).as_bytes(),
                    );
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
                let a_path = format_ab_path('a', old_p);
                let b_path = format_ab_path('b', new_p);

                out.extend_from_slice(format!("diff --git {} {}\n", a_path, b_path).as_bytes());

                match f.status {
                    DiffStatus::Added => {
                        if let Some(nm) = f.new_mode {
                            out.extend_from_slice(format!("new file mode {:06o}\n", nm).as_bytes());
                        }
                    }
                    DiffStatus::Deleted => {
                        if let Some(om) = f.old_mode {
                            out.extend_from_slice(
                                format!("deleted file mode {:06o}\n", om).as_bytes(),
                            );
                        }
                    }
                    DiffStatus::Modified => {
                        if let (Some(om), Some(nm)) = (f.old_mode, f.new_mode) {
                            if om != nm {
                                out.extend_from_slice(format!("old mode {:06o}\n", om).as_bytes());
                                out.extend_from_slice(format!("new mode {:06o}\n", nm).as_bytes());
                            }
                        }
                    }
                    DiffStatus::Renamed => {
                        if let (Some(om), Some(nm)) = (f.old_mode, f.new_mode) {
                            if om != nm {
                                out.extend_from_slice(format!("old mode {:06o}\n", om).as_bytes());
                                out.extend_from_slice(format!("new mode {:06o}\n", nm).as_bytes());
                            }
                        }
                        if let Some(sim) = f.similarity {
                            out.extend_from_slice(format!("similarity index {}%\n", sim).as_bytes());
                        }
                        out.extend_from_slice(
                            format!("rename from {}\n", quote_path_git(old_p)).as_bytes(),
                        );
                        out.extend_from_slice(
                            format!("rename to {}\n", quote_path_git(new_p)).as_bytes(),
                        );
                    }
                    DiffStatus::Copied => {
                        if let (Some(om), Some(nm)) = (f.old_mode, f.new_mode) {
                            if om != nm {
                                out.extend_from_slice(format!("old mode {:06o}\n", om).as_bytes());
                                out.extend_from_slice(format!("new mode {:06o}\n", nm).as_bytes());
                            }
                        }
                        if let Some(sim) = f.similarity {
                            out.extend_from_slice(format!("similarity index {}%\n", sim).as_bytes());
                        }
                        out.extend_from_slice(
                            format!("copy from {}\n", quote_path_git(old_p)).as_bytes(),
                        );
                        out.extend_from_slice(
                            format!("copy to {}\n", quote_path_git(new_p)).as_bytes(),
                        );
                    }
                    DiffStatus::TypeChanged | DiffStatus::Unmerged => unreachable!(),
                }

                // Emit `index <old>..<new>[ <mode>]` unless OIDs are identical (pure mode change
                // or exact 100% rename/copy).
                let ids_differ = f.old_id != f.new_id;
                if ids_differ {
                    let old_hex = format_abbrev_oid(f.old_id.as_ref(), abbrev);
                    let new_hex = format_abbrev_oid(f.new_id.as_ref(), abbrev);
                    let same_mode = match (f.status, f.old_mode, f.new_mode) {
                        (DiffStatus::Added, _, _) | (DiffStatus::Deleted, _, _) => None,
                        (_, Some(om), Some(nm)) if om == nm => Some(om),
                        _ => None,
                    };
                    if let Some(m) = same_mode {
                        out.extend_from_slice(
                            format!("index {}..{} {:06o}\n", old_hex, new_hex, m).as_bytes(),
                        );
                    } else {
                        out.extend_from_slice(
                            format!("index {}..{}\n", old_hex, new_hex).as_bytes(),
                        );
                    }
                }

                if f.binary {
                    if ids_differ {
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
                        out.extend_from_slice(
                            format!("Binary files {} and {} differ\n", left, right).as_bytes(),
                        );
                    }
                } else if !f.hunks.is_empty() {
                    let left_hdr = if f.status == DiffStatus::Added {
                        "/dev/null".to_string()
                    } else {
                        format_header_path('a', old_p)
                    };
                    let right_hdr = if f.status == DiffStatus::Deleted {
                        "/dev/null".to_string()
                    } else {
                        format_header_path('b', new_p)
                    };
                    out.extend_from_slice(
                        format!("--- {}\n+++ {}\n", left_hdr, right_hdr).as_bytes(),
                    );

                    let old_meta = side_line_meta(odb, f.old_mode, f.old_id.as_ref());
                    let new_meta = side_line_meta(odb, f.new_mode, f.new_id.as_ref());
                    write_hunks_bytes(&mut out, &f.hunks, old_meta, new_meta);
                }
            }
        }
    }

    out
}

/// Formats the `--shortstat` summary line (e.g. ` 2 files changed, 5 insertions(+), 1 deletion(-)\n`),
/// matching Git 2.39.5 singular/plural grammar and empty-diff suppression.
pub fn format_shortstat(files: &[DiffFile]) -> String {
    if files.is_empty() {
        return String::new();
    }

    let mut changed = 0usize;
    let mut insertions = 0usize;
    let mut deletions = 0usize;

    for f in files {
        if f.status == DiffStatus::Unmerged {
            continue;
        }
        changed += 1;
        if !f.binary {
            let (ins, del) = count_hunk_lines(f);
            insertions += ins;
            deletions += del;
        }
    }

    format_shortstat_counts(changed, insertions, deletions)
}

fn format_shortstat_counts(changed: usize, insertions: usize, deletions: usize) -> String {
    let mut out = String::new();
    if changed == 1 {
        out.push_str(" 1 file changed");
    } else {
        out.push_str(&format!(" {} files changed", changed));
    }

    if changed > 0 && insertions == 0 && deletions == 0 {
        out.push_str(", 0 insertions(+), 0 deletions(-)");
    } else {
        if insertions > 0 {
            if insertions == 1 {
                out.push_str(", 1 insertion(+)");
            } else {
                out.push_str(&format!(", {} insertions(+)", insertions));
            }
        }
        if deletions > 0 {
            if deletions == 1 {
                out.push_str(", 1 deletion(-)");
            } else {
                out.push_str(&format!(", {} deletions(-)", deletions));
            }
        }
    }
    out.push('\n');
    out
}

/// Formats `--numstat` (`<ins>\t<del>\t<path>\n`, or `-\t-\t<path>\n` for binary files),
/// matching Git 2.39.5.
pub fn format_numstat(files: &[DiffFile]) -> String {
    let mut out = String::new();
    for f in files {
        let disp = format_display_path(f);
        if f.binary {
            out.push_str(&format!("-\t-\t{}\n", disp));
        } else if f.status == DiffStatus::Unmerged {
            out.push_str(&format!("0\t0\t{}\n", disp));
        } else {
            let (ins, del) = count_hunk_lines(f);
            out.push_str(&format!("{}\t{}\t{}\n", ins, del, disp));
        }
    }
    out
}

/// Formats `--raw` (`:<oldmode> <newmode> <oldid> <newid> <STATUS>\t<path>[\t<newpath>]\n`),
/// matching Git 2.39.5 default 7-char abbreviation.
pub fn format_raw(files: &[DiffFile]) -> String {
    format_raw_with_abbrev(files, DEFAULT_ABBREV)
}

/// Like [`format_raw`] with a configurable OID abbreviation length (pass `40` for `--abbrev=40`
/// / `--no-abbrev`).
pub fn format_raw_with_abbrev(files: &[DiffFile], abbrev: usize) -> String {
    let mut out = String::new();
    for f in files {
        let old_mode = f.old_mode.unwrap_or(0);
        let new_mode = f.new_mode.unwrap_or(0);
        let old_hex = format_abbrev_oid(f.old_id.as_ref(), abbrev);
        let new_hex = format_abbrev_oid(f.new_id.as_ref(), abbrev);

        match f.status {
            DiffStatus::Renamed => {
                let sim = f.similarity.unwrap_or(100);
                let old_p = quote_path_git(f.old_path.as_deref().unwrap_or(b""));
                let new_p = quote_path_git(f.new_path.as_deref().unwrap_or(b""));
                out.push_str(&format!(
                    ":{:06o} {:06o} {} {} R{:03}\t{}\t{}\n",
                    old_mode, new_mode, old_hex, new_hex, sim, old_p, new_p
                ));
            }
            DiffStatus::Copied => {
                let sim = f.similarity.unwrap_or(100);
                let old_p = quote_path_git(f.old_path.as_deref().unwrap_or(b""));
                let new_p = quote_path_git(f.new_path.as_deref().unwrap_or(b""));
                out.push_str(&format!(
                    ":{:06o} {:06o} {} {} C{:03}\t{}\t{}\n",
                    old_mode, new_mode, old_hex, new_hex, sim, old_p, new_p
                ));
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
                let p = f
                    .new_path
                    .as_deref()
                    .or(f.old_path.as_deref())
                    .unwrap_or(b"");
                out.push_str(&format!(
                    ":{:06o} {:06o} {} {} {}\t{}\n",
                    old_mode,
                    new_mode,
                    old_hex,
                    new_hex,
                    code,
                    quote_path_git(p)
                ));
            }
        }
    }
    out
}

/// Scales `it` linearly into `[1..=width]` (or `0` when `it == 0`), matching Git's `scale_linear`.
#[inline]
fn scale_linear(it: usize, width: usize, max_change: usize) -> usize {
    if it == 0 {
        return 0;
    }
    if max_change == 0 || width == 0 {
        return 0;
    }
    1 + (it * (width - 1)) / max_change
}

/// Truncates a display path from the left to fit within `max_width` columns with a `...` prefix,
/// preferring a `/` component boundary when possible (matching Git's `show_stats` in `diff.c`).
fn truncate_stat_name(name: &str, max_width: usize) -> String {
    if name.len() <= max_width {
        return name.to_string();
    }
    if max_width <= 3 {
        return ".".repeat(max_width);
    }
    let tail_budget = max_width - 3;
    let start = name.len() - tail_budget;
    let tail = &name[start..];
    // Prefer starting at the first `/` inside `tail` so we don't chop mid-directory name.
    if let Some(slash) = tail.find('/') {
        let after_slash = &tail[slash..];
        if after_slash.len() > 1 {
            return format!("...{}", after_slash);
        }
    }
    format!("...{}", tail)
}

/// Reads the byte length of one side of a binary diff entry via `odb.read_header` (avoiding
/// full blob inflation when possible).
fn binary_side_size(odb: Option<&Odb>, mode: Option<u32>, id: Option<&ObjectId>) -> Option<u64> {
    let Some(id) = id else {
        return Some(0);
    };
    if is_gitlink_mode(mode) {
        return Some(format!("Subproject commit {}\n", id.to_hex()).len() as u64);
    }
    let odb = odb?;
    odb.read_header(id).ok().flatten().map(|(_, sz)| sz)
}

/// Formats `--stat` (default 80-column layout) including `{old => new}` rename compression,
/// proportional `+++---` bar scaling, `Bin X -> Y bytes` (or `Bin` for identical-OID binary
/// renames/mode changes), and the trailing `--shortstat` summary line, matching Git 2.39.5.
pub fn format_stat(files: &[DiffFile], odb: Option<&Odb>) -> String {
    format_stat_width(files, odb, 80)
}

/// Like [`format_stat`] with a custom total column width (e.g. `80`, `100`).
pub fn format_stat_width(files: &[DiffFile], odb: Option<&Odb>, width: usize) -> String {
    if files.is_empty() {
        return String::new();
    }

    struct StatRow {
        name: String,
        status: DiffStatus,
        binary: bool,
        same_id: bool,
        ins: usize,
        del: usize,
        old_size: Option<u64>,
        new_size: Option<u64>,
    }

    let mut rows = Vec::with_capacity(files.len());
    let mut max_name_len = 0usize;
    let mut max_change = 0usize;
    let mut has_binary = false;
    let mut total_changed = 0usize;
    let mut total_ins = 0usize;
    let mut total_del = 0usize;

    for f in files {
        let name = format_display_path(f);
        max_name_len = max_name_len.max(name.len());

        if f.status == DiffStatus::Unmerged {
            rows.push(StatRow {
                name,
                status: f.status,
                binary: false,
                same_id: false,
                ins: 0,
                del: 0,
                old_size: None,
                new_size: None,
            });
            continue;
        }

        total_changed += 1;
        if f.binary {
            has_binary = true;
            let same_id = f.old_id == f.new_id;
            let old_size = if same_id {
                None
            } else {
                binary_side_size(odb, f.old_mode, f.old_id.as_ref())
            };
            let new_size = if same_id {
                None
            } else {
                binary_side_size(odb, f.new_mode, f.new_id.as_ref())
            };
            rows.push(StatRow {
                name,
                status: f.status,
                binary: true,
                same_id,
                ins: 0,
                del: 0,
                old_size,
                new_size,
            });
        } else {
            let (ins, del) = count_hunk_lines(f);
            total_ins += ins;
            total_del += del;
            max_change = max_change.max(ins + del);
            rows.push(StatRow {
                name,
                status: f.status,
                binary: false,
                same_id: f.old_id == f.new_id,
                ins,
                del,
                old_size: None,
                new_size: None,
            });
        }
    }

    let mut number_width = max_change.to_string().len();
    if has_binary && number_width < 3 {
        number_width = 3;
    }

    // Effective max_change used by Git's `show_stats` layout when binary files are present:
    // Git reserves `max(max_change, max_binary_stat_len)` (here `"Bin X -> Y bytes"` width minus
    // `number_width + 1`) so long filenames truncate to leave room for the binary size string.
    let mut graph_max_change = max_change;
    for r in &rows {
        if r.binary && !r.same_id {
            if let (Some(os), Some(ns)) = (r.old_size, r.new_size) {
                let bin_str_len = format!("Bin {} -> {} bytes", os, ns).len();
                let needed_graph = bin_str_len.saturating_sub(number_width + 1);
                graph_max_change = graph_max_change.max(needed_graph);
            }
        }
    }

    // Compute `name_width` and `graph_width` matching Git 2.39.5 `show_stats` (`diff.c`):
    // Overhead is `" "` (1) + `" | "` (3) + `number_width` + `" "` (1) = `number_width + 5`,
    // and Git keeps lines within `width - 1` visible columns (so `avail = width - number_width - 6`).
    let (name_width, graph_width) = if graph_max_change == 0 {
        let max_name = width.saturating_sub(number_width + 5).max(1);
        (max_name_len.min(max_name), 0usize)
    } else {
        let avail = width.saturating_sub(number_width + 6).max(2);
        let name_cap = width - (width * 3) / 8;
        if max_name_len + graph_max_change <= avail {
            (max_name_len, max_change)
        } else {
            let nw = if max_name_len <= name_cap {
                max_name_len
            } else {
                let min_graph = graph_max_change.min(avail.saturating_sub(name_cap));
                max_name_len.min(avail.saturating_sub(min_graph).max(1))
            };
            let gw = max_change.min(avail.saturating_sub(nw));
            (nw, gw)
        }
    };

    let mut out = String::new();
    for r in &rows {
        let disp = truncate_stat_name(&r.name, name_width);
        let pad = name_width.saturating_sub(disp.len());
        out.push(' ');
        out.push_str(&disp);
        for _ in 0..pad {
            out.push(' ');
        }
        out.push_str(" | ");

        if r.status == DiffStatus::Unmerged {
            out.push_str("Unmerged\n");
            continue;
        }

        if r.binary {
            // Git's `show_stats` prints `%*s` with `number_width` for `"Bin"`
            // (so `"Bin"` is right-aligned within `number_width`, e.g. `"  Bin"` when
            // `number_width == 5`).
            let bin_pad = number_width.saturating_sub(3);
            for _ in 0..bin_pad {
                out.push(' ');
            }
            if r.same_id {
                out.push_str("Bin\n");
            } else if let (Some(os), Some(ns)) = (r.old_size, r.new_size) {
                out.push_str(&format!("Bin {} -> {} bytes\n", os, ns));
            } else {
                out.push_str("Bin\n");
            }
            continue;
        }

        let total = r.ins + r.del;
        out.push_str(&format!("{:>width$}", total, width = number_width));
        if total > 0 && graph_width > 0 {
            out.push(' ');
            let (plus, minus) = if max_change <= graph_width {
                (r.ins, r.del)
            } else {
                // Match Git 2.39.5 `show_stats` (`diff.c`):
                // Compute scaled total `t`, then scale `add` and `del` independently:
                //   if (add && !add_c) add_c = 1;
                //   if (del && !del_c) del_c = 1;
                // Wait — in Git's `scale_linear`, `add_c = 1 + (add * (width - 1)) / max`,
                // and when `add_c + del_c > total_c` Git shrinks the larger of `(add, del)`
                // (specifically `if (add < del) del_c = total_c - add_c; else add_c = total_c - del_c;`
                // after `scale_linear` computes `total_c` on `total`!). When `add == del`,
                // `scale_linear(add)` rounds DOWN for `add`, so `add_c` gets the smaller half
                // and `del_c = total_c - add_c` gets the larger half!
                let mut t = scale_linear(total, graph_width, max_change);
                if t < 2 && r.ins > 0 && r.del > 0 {
                    t = 2;
                }
                if r.ins < r.del {
                    let a = scale_linear(r.ins, graph_width, max_change);
                    (a, t.saturating_sub(a))
                } else if r.ins > r.del {
                    let d = scale_linear(r.del, graph_width, max_change);
                    (t.saturating_sub(d), d)
                } else {
                    // `r.ins == r.del`: Git's `scale_linear(ins)` gives `1 + (ins*(w-1))/max`;
                    // when `t` is odd, `ins` gets `t / 2` and `del` gets `t - t / 2` (matching
                    // Git 2.39.5: `27/27` over 35 -> `17+ 18-`, `55/55` over 21 -> `10+ 11-`).
                    let a = t / 2;
                    (a, t - a)
                }
            };
            for _ in 0..plus {
                out.push('+');
            }
            for _ in 0..minus {
                out.push('-');
            }
        }
        out.push('\n');
    }

    out.push_str(&format_shortstat_counts(total_changed, total_ins, total_del));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Formats hunks into unified diff hunk text (without file headers) for crisp assertions
    /// against upstream Git 2.39.5 output.
    fn format_hunks_for_test(hunks: &[Hunk], old: &[u8], new: &[u8]) -> String {
        let old_lines = split_lines(old);
        let new_lines = split_lines(new);
        let mut out = String::new();

        for h in hunks {
            out.push_str("@@ -");
            if h.old_count == 1 {
                out.push_str(&format!("{}", h.old_start));
            } else {
                out.push_str(&format!("{},{}", h.old_start, h.old_count));
            }
            out.push_str(" +");
            if h.new_count == 1 {
                out.push_str(&format!("{}", h.new_start));
            } else {
                out.push_str(&format!("{},{}", h.new_start, h.new_count));
            }
            out.push_str(" @@");
            if let Some(ref f) = h.funcname {
                out.push(' ');
                out.push_str(f);
            }
            out.push('\n');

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
                let prefix = match l.kind {
                    LineKind::Context => ' ',
                    LineKind::Removed => '-',
                    LineKind::Added => '+',
                };
                out.push(prefix);
                out.push_str(&String::from_utf8_lossy(&l.content));
                out.push('\n');

                match l.kind {
                    LineKind::Context => {
                        let no_nl = !new_lines[new_idx].has_nl;
                        old_idx += 1;
                        new_idx += 1;
                        if no_nl {
                            out.push_str("\\ No newline at end of file\n");
                        }
                    }
                    LineKind::Removed => {
                        let no_nl = !old_lines[old_idx].has_nl;
                        old_idx += 1;
                        if no_nl {
                            out.push_str("\\ No newline at end of file\n");
                        }
                    }
                    LineKind::Added => {
                        let no_nl = !new_lines[new_idx].has_nl;
                        new_idx += 1;
                        if no_nl {
                            out.push_str("\\ No newline at end of file\n");
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn defaults_match_upstream() {
        let o = DiffOptions::default();
        assert_eq!(o.context, 3);
        assert_eq!(o.algorithm, DiffAlgorithm::Myers);
        assert!(!o.detect_renames);
        assert_eq!(o.rename_threshold, 50);
    }

    #[test]
    fn hunk_shape_is_constructible() {
        let h = Hunk {
            old_start: 1,
            old_count: 1,
            new_start: 1,
            new_count: 1,
            funcname: None,
            lines: vec![Line {
                kind: LineKind::Context,
                content: b"x".to_vec(),
            }],
        };
        assert_eq!(h.lines.len(), 1);
    }

    // -----------------------------------------------------------------------
    // 1. Binary detection & -a (text)
    // -----------------------------------------------------------------------

    #[test]
    fn binary_detection_boundary_7999_vs_8000() {
        assert!(!is_binary_blob(b""));
        assert!(!is_binary_blob(b"hello world\n"));
        assert!(is_binary_blob(b"\x00"));

        let mut at_7999 = vec![b'a'; 8002];
        at_7999[7999] = 0;
        assert!(is_binary_blob(&at_7999));

        let mut at_8000 = vec![b'a'; 8002];
        at_8000[8000] = 0;
        assert!(!is_binary_blob(&at_8000));

        // diff_blobs suppresses hunks for binary blobs unless options.text is true.
        let old = b"a\x00b\n";
        let new = b"a\x00c\n";
        let hunks_bin = diff_blobs(old, new, &DiffOptions::default()).unwrap();
        assert!(hunks_bin.is_empty());

        let mut opts = DiffOptions::default();
        opts.text = true;
        let hunks_txt = diff_blobs(old, new, &opts).unwrap();
        assert_eq!(hunks_txt.len(), 1);
        assert_eq!(hunks_txt[0].old_start, 1);
        assert_eq!(hunks_txt[0].old_count, 1);
        assert_eq!(hunks_txt[0].new_start, 1);
        assert_eq!(hunks_txt[0].new_count, 1);
        assert_eq!(hunks_txt[0].lines[0].content, b"a\x00b");
        assert_eq!(hunks_txt[0].lines[1].content, b"a\x00c");
    }

    // -----------------------------------------------------------------------
    // 2. Algorithms: Myers, Minimal, Patience, Histogram divergences
    // -----------------------------------------------------------------------

    #[test]
    fn patience_and_histogram_diverge_from_myers_on_unique_anchor() {
        // Verified byte-for-byte against `git 2.39.5 diff --no-index --diff-algorithm=...`.
        let old = b"{\n}\n\n{\n}\n\nUNIQUE\n";
        let new = b"UNIQUE\n{\n}\n\n{\n}\n";

        let expected_myers = "\
@@ -1,7 +1,6 @@
+UNIQUE
 {
 }
 
 {
 }
-
-UNIQUE
";
        let expected_patience_hist = "\
@@ -1,7 +1,6 @@
-{
-}
-
-{
-}
-
 UNIQUE
+{
+}
+
+{
+}
";

        for alg in [DiffAlgorithm::Myers, DiffAlgorithm::Minimal] {
            let mut opts = DiffOptions::default();
            opts.algorithm = alg;
            let hunks = diff_blobs(old, new, &opts).unwrap();
            assert_eq!(
                format_hunks_for_test(&hunks, old, new),
                expected_myers,
                "algorithm {:?}",
                alg
            );
        }

        for alg in [DiffAlgorithm::Patience, DiffAlgorithm::Histogram] {
            let mut opts = DiffOptions::default();
            opts.algorithm = alg;
            let hunks = diff_blobs(old, new, &opts).unwrap();
            assert_eq!(
                format_hunks_for_test(&hunks, old, new),
                expected_patience_hist,
                "algorithm {:?}",
                alg
            );
        }
    }

    #[test]
    fn histogram_diverges_from_patience_when_no_unique_common_lines() {
        // Every line appears >= 2 times on both sides, so Patience has NO unique anchors and
        // falls back to Myers, whereas Histogram picks the lowest-frequency anchor block
        // (`foo();`/`bar();` appearing 2x vs `{`/`}` appearing 4x) and aligns the whole block.
        // Verified byte-for-byte against `git 2.39.5 diff --no-index --diff-algorithm=...`.
        let old = b"{\n    foo();\n    bar();\n}\n{\n    foo();\n    bar();\n}\n{\n    alpha();\n    beta();\n}\n{\n    alpha();\n    beta();\n}\n";
        let new = b"{\n    alpha();\n    beta();\n}\n{\n    foo();\n    bar();\n}\n{\n    foo();\n    bar();\n}\n{\n    alpha();\n    beta();\n}\n";

        let expected_myers_patience = "\
@@ -1,14 +1,14 @@
 {
-    foo();
-    bar();
+    alpha();
+    beta();
 }
 {
     foo();
     bar();
 }
 {
-    alpha();
-    beta();
+    foo();
+    bar();
 }
 {
     alpha();
";
        let expected_histogram = "\
@@ -1,3 +1,7 @@
+{
+    alpha();
+    beta();
+}
 {
     foo();
     bar();
@@ -10,7 +14,3 @@
     alpha();
     beta();
 }
-{
-    alpha();
-    beta();
-}
";

        for alg in [
            DiffAlgorithm::Myers,
            DiffAlgorithm::Minimal,
            DiffAlgorithm::Patience,
        ] {
            let mut opts = DiffOptions::default();
            opts.algorithm = alg;
            let hunks = diff_blobs(old, new, &opts).unwrap();
            assert_eq!(
                format_hunks_for_test(&hunks, old, new),
                expected_myers_patience,
                "algorithm {:?}",
                alg
            );
        }

        let mut opts = DiffOptions::default();
        opts.algorithm = DiffAlgorithm::Histogram;
        let hunks = diff_blobs(old, new, &opts).unwrap();
        assert_eq!(
            format_hunks_for_test(&hunks, old, new),
            expected_histogram,
            "algorithm Histogram"
        );
    }

    // -----------------------------------------------------------------------
    // 3. Compaction & indent heuristic shifting
    // -----------------------------------------------------------------------

    #[test]
    fn indent_heuristic_shifts_ambiguous_block_insertion() {
        // Without indent heuristic, compaction pushes the inserted block down past `int g() {`,
        // splitting the next function's header. With Git's indent heuristic, the hunk lands
        // cleanly at the blank-line / zero-indent boundary before `int g() {`.
        // Verified byte-for-byte against `git 2.39.5 diff --no-index`.
        let old = b"int f() {\n    a();\n    return 0;\n}\n\nint g() {\n    b();\n    return 0;\n}\n";
        let new = b"int f() {\n    a();\n    return 0;\n}\n\nint g() {\n    x();\n    return 0;\n}\n\nint g() {\n    b();\n    return 0;\n}\n";

        let expected = "\
@@ -3,6 +3,11 @@ int f() {
     return 0;
 }
 
+int g() {
+    x();
+    return 0;
+}
+
 int g() {
     b();
     return 0;
";
        let hunks = diff_blobs(old, new, &DiffOptions::default()).unwrap();
        assert_eq!(format_hunks_for_test(&hunks, old, new), expected);

        // Second indent-heuristic case: unindented section heading followed by indented body.
        let old2 = b"# Section 1\n    body 1\n\n# Section 2\n    body 2\n";
        let new2 = b"# Section 1\n    body 1\n\n# Section 2\n    body 1.5\n\n# Section 2\n    body 2\n";
        let expected2 = "\
@@ -1,5 +1,8 @@
 # Section 1
     body 1
 
+# Section 2
+    body 1.5
+
 # Section 2
     body 2
";
        let hunks2 = diff_blobs(old2, new2, &DiffOptions::default()).unwrap();
        assert_eq!(format_hunks_for_test(&hunks2, old2, new2), expected2);
    }

    // -----------------------------------------------------------------------
    // 4. Context coordinates (-U0, -U3, empty files, --inter-hunk-context)
    // -----------------------------------------------------------------------

    #[test]
    fn context_zero_and_empty_file_coordinates() {
        let mut u0 = DiffOptions::default();
        u0.context = 0;

        // Empty -> 1 line: @@ -0,0 +1 @@
        let h = diff_blobs(b"", b"a\n", &u0).unwrap();
        assert_eq!(format_hunks_for_test(&h, b"", b"a\n"), "@@ -0,0 +1 @@\n+a\n");
        assert_eq!((h[0].old_start, h[0].old_count, h[0].new_start, h[0].new_count), (0, 0, 1, 1));

        // 1 line -> empty: @@ -1 +0,0 @@
        let h = diff_blobs(b"a\n", b"", &u0).unwrap();
        assert_eq!(format_hunks_for_test(&h, b"a\n", b""), "@@ -1 +0,0 @@\n-a\n");
        assert_eq!((h[0].old_start, h[0].old_count, h[0].new_start, h[0].new_count), (1, 1, 0, 0));

        // Insert at top: @@ -0,0 +1 @@
        let h = diff_blobs(b"a\nb\n", b"x\na\nb\n", &u0).unwrap();
        assert_eq!(
            format_hunks_for_test(&h, b"a\nb\n", b"x\na\nb\n"),
            "@@ -0,0 +1 @@\n+x\n"
        );

        // Insert after line 1: @@ -1,0 +2 @@ a
        let h = diff_blobs(b"a\nb\n", b"a\nx\nb\n", &u0).unwrap();
        assert_eq!(
            format_hunks_for_test(&h, b"a\nb\n", b"a\nx\nb\n"),
            "@@ -1,0 +2 @@ a\n+x\n"
        );

        // Insert at bottom: @@ -2,0 +3 @@ b
        let h = diff_blobs(b"a\nb\n", b"a\nb\nx\n", &u0).unwrap();
        assert_eq!(
            format_hunks_for_test(&h, b"a\nb\n", b"a\nb\nx\n"),
            "@@ -2,0 +3 @@ b\n+x\n"
        );

        // Delete at top: @@ -1 +0,0 @@
        let h = diff_blobs(b"x\na\nb\n", b"a\nb\n", &u0).unwrap();
        assert_eq!(
            format_hunks_for_test(&h, b"x\na\nb\n", b"a\nb\n"),
            "@@ -1 +0,0 @@\n-x\n"
        );

        // Delete line 2: @@ -2 +1,0 @@ a
        let h = diff_blobs(b"a\nx\nb\n", b"a\nb\n", &u0).unwrap();
        assert_eq!(
            format_hunks_for_test(&h, b"a\nx\nb\n", b"a\nb\n"),
            "@@ -2 +1,0 @@ a\n-x\n"
        );

        // Delete at bottom: @@ -3 +2,0 @@ b
        let h = diff_blobs(b"a\nb\nx\n", b"a\nb\n", &u0).unwrap();
        assert_eq!(
            format_hunks_for_test(&h, b"a\nb\nx\n", b"a\nb\n"),
            "@@ -3 +2,0 @@ b\n-x\n"
        );

        // -U3 empty -> 1 and identical / both empty
        let u3 = DiffOptions::default();
        let h = diff_blobs(b"", b"a\n", &u3).unwrap();
        assert_eq!(format_hunks_for_test(&h, b"", b"a\n"), "@@ -0,0 +1 @@\n+a\n");
        assert!(diff_blobs(b"", b"", &u3).unwrap().is_empty());
        assert!(diff_blobs(b"a\n", b"a\n", &u3).unwrap().is_empty());
    }

    #[test]
    fn inter_hunk_context_boundary_merges_at_exact_threshold() {
        // 6 unchanged lines between line 1 and line 8.
        let old = b"l1\nl2\nl3\nl4\nl5\nl6\nl7\nl8\n";
        let new = b"L1\nl2\nl3\nl4\nl5\nl6\nl7\nL8\n";

        // With -U1: 2 lines covered by context -> 4 uncovered lines remain.
        // ihc=3 -> 2 hunks; ihc=4 -> 1 merged hunk.
        let mut opts = DiffOptions::default();
        opts.context = 1;
        opts.inter_hunk_context = 3;
        assert_eq!(diff_blobs(old, new, &opts).unwrap().len(), 2);

        opts.inter_hunk_context = 4;
        let merged = diff_blobs(old, new, &opts).unwrap();
        assert_eq!(merged.len(), 1);
        assert_eq!((merged[0].old_start, merged[0].old_count), (1, 8));
        assert_eq!((merged[0].new_start, merged[0].new_count), (1, 8));

        // With -U0: 6 uncovered lines -> ihc=5 gives 2 hunks, ihc=6 gives 1 hunk.
        opts.context = 0;
        opts.inter_hunk_context = 5;
        assert_eq!(diff_blobs(old, new, &opts).unwrap().len(), 2);
        opts.inter_hunk_context = 6;
        assert_eq!(diff_blobs(old, new, &opts).unwrap().len(), 1);

        // With -U3: 6 unchanged lines <= 2*3, already 1 hunk at ihc=0.
        opts.context = 3;
        opts.inter_hunk_context = 0;
        assert_eq!(diff_blobs(old, new, &opts).unwrap().len(), 1);
    }

    // -----------------------------------------------------------------------
    // 5. Funcname header & --function-context (-W)
    // -----------------------------------------------------------------------

    #[test]
    fn funcname_header_and_function_context_expansion() {
        let old = b"\
int foo(int x) {
    int a = 1;
    int b = 2;
    int c = 3;
    int d = 4;
    int e = 5;
    return a + b + c + d + e;
}

int bar(int y) {
    int p = 1;
    int q = 2;
    int r = 3;
    int s = 4;
    return p + q + r + s;
}
";
        let new_foo = old.to_vec();
        let new_foo = String::from_utf8(new_foo)
            .unwrap()
            .replace("int e = 5;", "int e = 55;")
            .into_bytes();

        // Standard -U3: funcname is `int foo(int x) {`.
        let h_std = diff_blobs(old, &new_foo, &DiffOptions::default()).unwrap();
        assert_eq!(h_std.len(), 1);
        assert_eq!(h_std[0].funcname.as_deref(), Some("int foo(int x) {"));
        assert_eq!((h_std[0].old_start, h_std[0].old_count), (3, 7));

        // -W with -U0 expands to exact function boundaries (lines 1..=8).
        let mut opts_w0 = DiffOptions::default();
        opts_w0.function_context = true;
        opts_w0.context = 0;
        let h_w0 = diff_blobs(old, &new_foo, &opts_w0).unwrap();
        assert_eq!(h_w0.len(), 1);
        assert_eq!(h_w0[0].funcname, None);
        assert_eq!((h_w0[0].old_start, h_w0[0].old_count), (1, 8));
        assert_eq!((h_w0[0].new_start, h_w0[0].new_count), (1, 8));

        // -W with default context on second function: funcname is `int foo(int x) {`,
        // hunk starts at line 10 (`int bar(int y) {`) and covers 7 lines.
        let new_bar = String::from_utf8(old.to_vec())
            .unwrap()
            .replace("int s = 4;", "int s = 44;")
            .into_bytes();
        let mut opts_w = DiffOptions::default();
        opts_w.function_context = true;
        let h_bar = diff_blobs(old, &new_bar, &opts_w).unwrap();
        assert_eq!(h_bar.len(), 1);
        assert_eq!(h_bar[0].funcname.as_deref(), Some("int foo(int x) {"));
        assert_eq!((h_bar[0].old_start, h_bar[0].old_count), (10, 7));

        // -W merges two distant edits within the same function into one hunk.
        let old_two = b"int big() {\n    l1;\n    l2;\n    l3;\n    l4;\n    l5;\n    l6;\n    l7;\n    l8;\n    l9;\n    l10;\n}\n";
        let new_two = b"int big() {\n    L1;\n    l2;\n    l3;\n    l4;\n    l5;\n    l6;\n    l7;\n    l8;\n    l9;\n    L10;\n}\n";
        let mut opts_u1 = DiffOptions::default();
        opts_u1.context = 1;
        assert_eq!(diff_blobs(old_two, new_two, &opts_u1).unwrap().len(), 2);
        opts_u1.function_context = true;
        let h_merged = diff_blobs(old_two, new_two, &opts_u1).unwrap();
        assert_eq!(h_merged.len(), 1);
        assert_eq!((h_merged[0].old_start, h_merged[0].old_count), (1, 12));

        // Funcname trimming & 80-byte cap & leading char rules (`_`, `$`, alpha; not digit/punct/space).
        let long_hdr = format!("{}\n    1\n    2\n    3\n    4\n    5\n", "a".repeat(85));
        let long_new = long_hdr.replace("5", "55");
        let h_long = diff_blobs(long_hdr.as_bytes(), long_new.as_bytes(), &DiffOptions::default()).unwrap();
        assert_eq!(h_long[0].funcname.as_deref(), Some("a".repeat(80).as_str()));

        let non_func = b"1digit()\n    1\n    2\n    3\n    4\n    5\n";
        let non_func_new = b"1digit()\n    1\n    2\n    3\n    4\n    55\n";
        let h_nf = diff_blobs(non_func, non_func_new, &DiffOptions::default()).unwrap();
        assert_eq!(h_nf[0].funcname, None);

        let dollar_func = b"$sym()   \t\r\n    1\n    2\n    3\n    4\n    5\n";
        let dollar_new = b"$sym()   \t\r\n    1\n    2\n    3\n    4\n    55\n";
        let h_dol = diff_blobs(dollar_func, dollar_new, &DiffOptions::default()).unwrap();
        assert_eq!(h_dol[0].funcname.as_deref(), Some("$sym()"));
    }

    // -----------------------------------------------------------------------
    // 6. Whitespace (-w, -b), --ignore-blank-lines, -i, trailing NL, non-UTF-8
    // -----------------------------------------------------------------------

    #[test]
    fn whitespace_ignore_all_and_ignore_space_change() {
        let mut w_opts = DiffOptions::default();
        w_opts.ignore_all_space = true;

        assert!(diff_blobs(b"foo\n", b" f o o \n", &w_opts).unwrap().is_empty());
        assert!(diff_blobs(b"\n", b"   \n", &w_opts).unwrap().is_empty());
        assert!(diff_blobs(b"foo\r\n", b"foo\n", &w_opts).unwrap().is_empty());
        assert!(diff_blobs(b"a\n", b"a", &w_opts).unwrap().is_empty());
        // Blank line insertion still diffs under -w alone.
        assert_eq!(diff_blobs(b"a\n\nb\n", b"a\nb\n", &w_opts).unwrap().len(), 1);
        // Context lines under -w take new-side spelling (matching Git).
        let h = diff_blobs(b"foo bar\nx\n", b"foobar\ny\n", &w_opts).unwrap();
        assert_eq!(h[0].lines[0].content, b"foobar");

        let mut b_opts = DiffOptions::default();
        b_opts.ignore_space_change = true;

        // 0 vs 1 leading space DIFFERS under -b!
        let h_lead = diff_blobs(b"foo\n", b" foo\n", &b_opts).unwrap();
        assert_eq!(h_lead.len(), 1);
        // 1 vs 2 leading spaces and tab vs space MATCH under -b!
        assert!(diff_blobs(b" foo\n", b"  foo\n", &b_opts).unwrap().is_empty());
        assert!(diff_blobs(b" foo\n", b"\tfoo\n", &b_opts).unwrap().is_empty());
        // Internal run collapse and trailing whitespace strip MATCH under -b.
        assert!(diff_blobs(b"a  b\n", b"a\tb\n", &b_opts).unwrap().is_empty());
        assert!(diff_blobs(b"foo \n", b"foo\n", &b_opts).unwrap().is_empty());
        assert!(diff_blobs(b"foo\r\n", b"foo\n", &b_opts).unwrap().is_empty());
        assert!(diff_blobs(b"a\n", b"a", &b_opts).unwrap().is_empty());
    }

    #[test]
    fn ignore_blank_lines_blank_only_and_mixed() {
        let mut opts = DiffOptions::default();
        opts.ignore_blank_lines = true;

        // Blank-only addition/deletion is completely suppressed.
        assert!(diff_blobs(b"a\nb\n", b"a\n\nb\n", &opts).unwrap().is_empty());
        assert!(diff_blobs(b"a\n\nb\n", b"a\nb\n", &opts).unwrap().is_empty());

        // Whitespace-only line is NOT blank without -w/-b.
        assert_eq!(diff_blobs(b"a\nb\n", b"a\n   \nb\n", &opts).unwrap().len(), 1);
        let mut opts_w = opts.clone();
        opts_w.ignore_all_space = true;
        assert!(diff_blobs(b"a\nb\n", b"a\n   \nb\n", &opts_w).unwrap().is_empty());

        // Mixed: blank line inside a real change hunk is retained.
        let old_m = b"a\nb\nc\n";
        let new_m = b"a\n\nB\nc\n";
        let h_m = diff_blobs(old_m, new_m, &opts).unwrap();
        assert_eq!(
            format_hunks_for_test(&h_m, old_m, new_m),
            "@@ -1,3 +1,4 @@\n a\n-b\n+\n+B\n c\n"
        );

        // Mixed separate: blank line far from real change is suppressed, real change kept with
        // shifted new_start coordinate.
        let old_s = b"a\nb\nc\nd\ne\nf\ng\nh\ni\nj\n";
        let new_s = b"a\n\nb\nc\nd\ne\nf\ng\nh\ni\nJ\n";
        let h_s = diff_blobs(old_s, new_s, &opts).unwrap();
        assert_eq!(
            format_hunks_for_test(&h_s, old_s, new_s),
            "@@ -7,4 +8,4 @@ f\n g\n h\n i\n-j\n+J\n"
        );

        // Mixed within context window (< ctx): blank line absorbed into real change's hunk.
        let old_c = b"x\na\nb\nc\nd\n";
        let new_c = b"x\na\n\nb\nc\nD\n";
        let h_c = diff_blobs(old_c, new_c, &opts).unwrap();
        assert_eq!(
            format_hunks_for_test(&h_c, old_c, new_c),
            "@@ -1,5 +1,6 @@\n x\n a\n+\n b\n c\n-d\n+D\n"
        );

        // Blank line exactly `ctx` lines (3) before real change: NOT absorbed.
        let old_c3 = b"x\na\nb\nc\nd\ne\n";
        let new_c3 = b"x\na\n\nb\nc\nd\nE\n";
        let h_c3 = diff_blobs(old_c3, new_c3, &opts).unwrap();
        assert_eq!(
            format_hunks_for_test(&h_c3, old_c3, new_c3),
            "@@ -3,4 +4,4 @@ a\n b\n c\n d\n-e\n+E\n"
        );
    }

    #[test]
    fn ignore_case_missing_trailing_newline_and_non_utf8() {
        // -i (ignore_case)
        let mut i_opts = DiffOptions::default();
        i_opts.ignore_case = true;
        assert!(diff_blobs(b"Hello\nWorld\n", b"hello\nWORLD\n", &i_opts)
            .unwrap()
            .is_empty());
        assert_eq!(
            diff_blobs(b"Hello\nWorld\n", b"hello\nWORLD\n", &DiffOptions::default())
                .unwrap()
                .len(),
            1
        );

        // Missing trailing newline: `a\n` vs `a` differs in default mode.
        let h_nl = diff_blobs(b"a\n", b"a", &DiffOptions::default()).unwrap();
        assert_eq!(
            format_hunks_for_test(&h_nl, b"a\n", b"a"),
            "@@ -1 +1 @@\n-a\n+a\n\\ No newline at end of file\n"
        );
        // Both missing trailing newline with identical content -> no diff.
        assert!(diff_blobs(b"a", b"a", &DiffOptions::default()).unwrap().is_empty());
        // Context line lacking trailing newline preserved accurately.
        let h_ctx_nl = diff_blobs(b"x\na", b"y\na", &DiffOptions::default()).unwrap();
        assert_eq!(
            format_hunks_for_test(&h_ctx_nl, b"x\na", b"y\na"),
            "@@ -1,2 +1,2 @@\n-x\n+y\n a\n\\ No newline at end of file\n"
        );

        // Arbitrary non-UTF-8 bytes (no NUL) preserved verbatim without lossy corruption.
        let old_raw = b"hdr_\xff_ok\n\x80\xfe\xff\nkeep_\xaa\n";
        let new_raw = b"hdr_\xff_ok\n\x80\xfd\xff\nkeep_\xaa\n";
        let h_raw = diff_blobs(old_raw, new_raw, &DiffOptions::default()).unwrap();
        assert_eq!(h_raw.len(), 1);
        assert_eq!(h_raw[0].lines[0].content, b"hdr_\xff_ok");
        assert_eq!(h_raw[0].lines[1].content, b"\x80\xfe\xff");
        assert_eq!(h_raw[0].lines[2].content, b"\x80\xfd\xff");
        assert_eq!(h_raw[0].lines[3].content, b"keep_\xaa");
    }

    // -----------------------------------------------------------------------
    // 7. Verifier regression tests (-W, --ignore-blank-lines, Patience fallback,
    //    EOF trailing-blank indent heuristic)
    // -----------------------------------------------------------------------

    #[test]
    fn function_context_header_comment_eof_and_pure_insertions() {
        let old_3c = concat!(
            "int f1() {\n    a();\n    b();\n    c();\n    d();\n    e();\n}\n\n",
            "// comment for f2\nint f2() {\n    m1();\n    m2();\n    m3();\n    m4();\n    m5();\n}\n\n",
            "// comment for f3\nint f3() {\n    x();\n    y();\n    z();\n    w();\n    v();\n}\n",
        );
        let mut opts_w = DiffOptions::default();
        opts_w.function_context = true;

        // Editing a function header must NOT pull in the preceding function (`f1`).
        let new_hdr = old_3c.replace("int f2() {", "int f2(int z) {");
        let h_hdr = diff_blobs(old_3c.as_bytes(), new_hdr.as_bytes(), &opts_w).unwrap();
        assert_eq!(
            format_hunks_for_test(&h_hdr, old_3c.as_bytes(), new_hdr.as_bytes()),
            concat!(
                "@@ -7,12 +7,12 @@ int f1() {\n",
                " }\n \n // comment for f2\n",
                "-int f2() {\n+int f2(int z) {\n",
                "     m1();\n     m2();\n     m3();\n     m4();\n     m5();\n }\n \n // comment for f3\n",
            )
        );

        // Editing a comment above `f2` must NOT pull in the entire body of `f2`.
        let new_cmt = old_3c.replace("// comment for f2", "// updated comment for f2");
        let h_cmt = diff_blobs(old_3c.as_bytes(), new_cmt.as_bytes(), &opts_w).unwrap();
        assert_eq!(
            format_hunks_for_test(&h_cmt, old_3c.as_bytes(), new_cmt.as_bytes()),
            concat!(
                "@@ -1,12 +1,12 @@\n",
                " int f1() {\n     a();\n     b();\n     c();\n     d();\n     e();\n }\n \n",
                "-// comment for f2\n+// updated comment for f2\n",
                " int f2() {\n     m1();\n     m2();\n",
            )
        );

        // -W -U0 with trailing blank lines at EOF retains the trailing blanks in the hunk.
        let mut opts_w0 = DiffOptions::default();
        opts_w0.function_context = true;
        opts_w0.context = 0;
        let old_eof = b"int f1() {\n    a();\n}\n\n\n";
        let new_eof = b"int f1() {\n    b();\n}\n\n\n";
        let h_eof = diff_blobs(old_eof, new_eof, &opts_w0).unwrap();
        assert_eq!(
            format_hunks_for_test(&h_eof, old_eof, new_eof),
            "@@ -1,5 +1,5 @@\n int f1() {\n-    a();\n+    b();\n }\n \n \n"
        );

        // -W -U0 pure insertion of a function after a blank separator keeps `0`-count coordinates
        // without absorbing the preceding function body.
        let old_ins = b"func_1() {\n    a();\n}\n\nfunc_2() {\n    b();\n}\n";
        let new_ins_mid =
            b"func_1() {\n    a();\n}\n\nfunc_mid() {\n    m();\n}\nfunc_2() {\n    b();\n}\n";
        let h_mid = diff_blobs(old_ins, new_ins_mid, &opts_w0).unwrap();
        assert_eq!(
            format_hunks_for_test(&h_mid, old_ins, new_ins_mid),
            "@@ -4,0 +5,3 @@ func_1() {\n+func_mid() {\n+    m();\n+}\n"
        );

        // -W -U0 pure insertion of a new function at EOF keeps `0`-count coordinates.
        let new_ins_eof =
            b"func_1() {\n    a();\n}\n\nfunc_2() {\n    b();\n}\nfunc_3() {\n    c();\n}\n";
        let h_ins_eof = diff_blobs(old_ins, new_ins_eof, &opts_w0).unwrap();
        assert_eq!(
            format_hunks_for_test(&h_ins_eof, old_ins, new_ins_eof),
            "@@ -7,0 +8,3 @@ func_2() {\n+func_3() {\n+    c();\n+}\n"
        );

        // -W -U0 with --ignore-blank-lines does not absorb an ignored blank insertion before `s1`.
        let mut opts_w0_ibl = opts_w0.clone();
        opts_w0_ibl.ignore_blank_lines = true;
        let old_ibl = b"func_0() {\n    a();\n}\n";
        let new_ibl = b"\nfunc_0() {\n    A();\n}\n";
        let h_ibl = diff_blobs(old_ibl, new_ibl, &opts_w0_ibl).unwrap();
        assert_eq!(
            format_hunks_for_test(&h_ibl, old_ibl, new_ibl),
            "@@ -1,3 +2,3 @@\n func_0() {\n-    a();\n+    A();\n }\n"
        );
    }

    #[test]
    fn ignore_blank_lines_hunk_grouping_and_inter_hunk_context() {
        // Case 1: ignored blank deletion inside context bridges two edits into one merged hunk.
        let mut opts_u2 = DiffOptions::default();
        opts_u2.ignore_blank_lines = true;
        opts_u2.context = 2;
        let old1 = b"a\n1\n\n2\n3\n4\nb\n";
        let new1 = b"A\n1\n2\n3\n4\nB\n";
        let h1 = diff_blobs(old1, new1, &opts_u2).unwrap();
        assert_eq!(
            format_hunks_for_test(&h1, old1, new1),
            "@@ -1,7 +1,6 @@\n-a\n+A\n 1\n-\n 2\n 3\n 4\n-b\n+B\n"
        );

        // Case 2: ignored blank insertion at distance >= ctx stays separate (two non-overlapping hunks).
        let old2 = b"a\n1\n2\n3\n4\nb\n";
        let new2 = b"A\n1\n2\n\n3\n4\nB\n";
        let h2 = diff_blobs(old2, new2, &opts_u2).unwrap();
        assert_eq!(
            format_hunks_for_test(&h2, old2, new2),
            "@@ -1,3 +1,3 @@\n-a\n+A\n 1\n 2\n@@ -4,3 +5,3 @@ a\n 3\n 4\n-b\n+B\n"
        );

        // Case 3: ignored blank insertion with -U1 --inter-hunk-context=3 exceeds new-side gap,
        // keeping the two hunks separate (matching Git's `xdl_get_hunk`).
        let mut opts_ihc = DiffOptions::default();
        opts_ihc.ignore_blank_lines = true;
        opts_ihc.context = 1;
        opts_ihc.inter_hunk_context = 3;
        let old3 = b"a\n1\n2\n3\n4\n5\nb\n";
        let new3 = b"A\n1\n2\n\n3\n4\n5\nB\n";
        let h3 = diff_blobs(old3, new3, &opts_ihc).unwrap();
        assert_eq!(
            format_hunks_for_test(&h3, old3, new3),
            "@@ -1,2 +1,2 @@\n-a\n+A\n 1\n@@ -6,2 +7,2 @@ a\n 5\n-b\n+B\n"
        );
    }

    #[test]
    fn patience_fallback_matches_git_myers_when_no_unique_common_lines() {
        // Seed 138: 82 old lines vs 4 new lines where every line in `new` repeats in `old`.
        // Patience falls back to classic Myers and must match Git 2.39.5 byte-for-byte.
        let old = concat!(
            "    indent1\n    indent1\nfunc_138() {\n    indent1\ngamma\n}\nfunc_138() {\n",
            "    indent2\n    indent1\n  alpha  \n    indent1\n{\n    \n\tindent1\n",
            "        deep\n  alpha  \nALPHA\nuniq_138_a\n    indent2\nALPHA\nbeta\nALPHA\n",
            "{\n\tindent1\n  alpha  \nfunc_138() {\nbeta\nalpha\nuniq_138_a\n{\n  alpha  \n",
            "        deep\ngamma\nalpha\nuniq_138_b\ngamma\n    indent1\nuniq_138_a\n",
            "uniq_138_b\nuniq_138_a\nalpha\n}\n\tindent1\nuniq_138_b\n    \nalpha\n{\n\n",
            "uniq_138_a\nbeta\n  alpha  \n  alpha  \n    indent1\nuniq_138_a\nuniq_138_b\n",
            "beta\n  alpha  \n    indent1\nfunc_138() {\n    indent2\n  alpha  \nuniq_138_a\n",
            "}\ngamma\n\n    indent2\n\nALPHA\n  alpha  \nuniq_138_b\nbeta\n        deep\n",
            "gamma\nfunc_138() {\nuniq_138_b\nalpha\nuniq_138_b\n\tindent1\n\nuniq_138_b\n",
            "alpha\nfunc_138() {\n",
        );
        let new = "\n    indent2\n  alpha  \nfunc_138() {\n";

        let mut opts_p = DiffOptions::default();
        opts_p.algorithm = DiffAlgorithm::Patience;
        opts_p.context = 0;

        let mut opts_m = DiffOptions::default();
        opts_m.algorithm = DiffAlgorithm::Myers;
        opts_m.context = 0;

        let hp = diff_blobs(old.as_bytes(), new.as_bytes(), &opts_p).unwrap();
        let hm = diff_blobs(old.as_bytes(), new.as_bytes(), &opts_m).unwrap();
        assert_eq!(hp, hm);
        assert_eq!(hp.len(), 3);
        assert_eq!(
            (hp[0].old_start, hp[0].old_count, hp[0].new_start, hp[0].new_count, hp[0].funcname.as_deref()),
            (1, 47, 0, 0, None)
        );
        assert_eq!(
            (hp[1].old_start, hp[1].old_count, hp[1].new_start, hp[1].new_count, hp[1].funcname.as_deref()),
            (49, 11, 1, 0, Some("alpha"))
        );
        assert_eq!(
            (hp[2].old_start, hp[2].old_count, hp[2].new_start, hp[2].new_count, hp[2].funcname.as_deref()),
            (62, 20, 3, 0, Some("func_138() {"))
        );
    }

    #[test]
    fn indent_heuristic_eof_trailing_blank_under_ignore_all_space() {
        let mut opts = DiffOptions::default();
        opts.ignore_all_space = true;
        let old = b"}\n\n";
        let new = b"}\n\n    \n";
        let h = diff_blobs(old, new, &opts).unwrap();
        assert_eq!(
            format_hunks_for_test(&h, old, new),
            "@@ -1,2 +1,3 @@\n }\n \n+    \n"
        );
    }

    // -----------------------------------------------------------------------
    // Tree & Index diffing + Upstream-compatible Diff Formatters
    // -----------------------------------------------------------------------

    use crate::indexview::IndexEntryView;
    use rgit_object::{FileMode, TreeEntry};
    use rgit_refs_config::pathspec::{Pathspec, PathspecOptions};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_odb(label: &str) -> (PathBuf, Odb) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "rgit_diff_tree_test_{}_{}_{}",
            label,
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        let odb = Odb::open(&dir).unwrap();
        (dir, odb)
    }

    fn write_blob(odb: &Odb, data: &[u8]) -> ObjectId {
        odb.write(ObjectKind::Blob, data).unwrap()
    }

    fn write_tree(odb: &Odb, entries: Vec<(FileMode, &[u8], ObjectId)>) -> ObjectId {
        let mut tree = Tree::new();
        for (mode, name, id) in entries {
            tree.insert(TreeEntry::new(mode, name.to_vec(), id));
        }
        let raw = tree.serialize();
        odb.write(ObjectKind::Tree, &raw).unwrap()
    }

    struct MockIndexEntry {
        path: Vec<u8>,
        id: ObjectId,
        mode: u32,
        stage: u8,
    }

    struct MockIndex {
        entries: Vec<MockIndexEntry>,
    }

    impl MockIndex {
        fn view(e: &MockIndexEntry) -> IndexEntryView<'_> {
            IndexEntryView {
                path: &e.path,
                stage: e.stage,
                mode: e.mode,
                id: &e.id,
                size: 0,
                assume_unchanged: false,
                skip_worktree: false,
            }
        }
    }

    impl IndexView for MockIndex {
        fn len(&self) -> usize {
            self.entries.len()
        }

        fn entry(&self, n: usize) -> Option<IndexEntryView<'_>> {
            self.entries.get(n).map(Self::view)
        }

        fn find(&self, path: &[u8], stage: u8) -> Option<IndexEntryView<'_>> {
            self.entries
                .iter()
                .find(|e| e.path == path && e.stage == stage)
                .map(Self::view)
        }

        fn has_conflicts(&self) -> bool {
            self.entries.iter().any(|e| e.stage > 0)
        }
    }

    #[test]
    fn diff_trees_nested_dirs_mode_typechange_gitlink_and_o1_subtree_skip() {
        let (dir, odb) = temp_odb("o1_skip");

        let keep_blob = write_blob(&odb, b"untouched\n");
        let unchanged_sub = write_tree(&odb, vec![(FileMode::Regular, b"keep.txt", keep_blob)]);

        // Intentionally point both old and new trees at a NON-EXISTENT subtree OID to prove
        // O(1) identical-subtree skipping NEVER reads unchanged subtree objects from the ODB!
        let phantom_subtree_oid = ObjectId::from_bytes([0x42; 20]);

        let mod_old = write_blob(&odb, b"alpha\nbeta\n");
        let mod_new = write_blob(&odb, b"alpha\nBETA\ngamma\n");
        let mode_blob = write_blob(&odb, b"#!/bin/sh\necho ok\n");
        let file_to_link_old = write_blob(&odb, b"line1\nline2\n");
        let file_to_link_new = write_blob(&odb, b"dest_target");
        let del_blob = write_blob(&odb, b"bye\n");
        let add_blob = write_blob(&odb, b"hello\n");

        let gl_keep = ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap();
        let gl_chg_new = ObjectId::from_hex("2222222222222222222222222222222222222222").unwrap();

        let sub_old = write_tree(
            &odb,
            vec![
                (FileMode::Regular, b"edit.txt", mod_old),
                (FileMode::Regular, b"script.sh", mode_blob),
                (FileMode::Regular, b"gone.txt", del_blob),
            ],
        );
        let sub_new = write_tree(
            &odb,
            vec![
                (FileMode::Regular, b"edit.txt", mod_new),
                (FileMode::Executable, b"script.sh", mode_blob),
                (FileMode::Regular, b"fresh.txt", add_blob),
            ],
        );

        let root_old = write_tree(
            &odb,
            vec![
                (FileMode::Tree, b"nested", sub_old),
                (FileMode::Tree, b"phantom_unchanged", phantom_subtree_oid),
                (FileMode::Tree, b"unchanged", unchanged_sub),
                (FileMode::Regular, b"kind_flip", file_to_link_old),
                (FileMode::Gitlink, b"submod_keep", gl_keep),
                (FileMode::Gitlink, b"submod_chg", gl_keep),
            ],
        );
        let root_new = write_tree(
            &odb,
            vec![
                (FileMode::Tree, b"nested", sub_new),
                (FileMode::Tree, b"phantom_unchanged", phantom_subtree_oid),
                (FileMode::Tree, b"unchanged", unchanged_sub),
                (FileMode::Symlink, b"kind_flip", file_to_link_new),
                (FileMode::Gitlink, b"submod_keep", gl_keep),
                (FileMode::Gitlink, b"submod_chg", gl_chg_new),
            ],
        );

        // Full tree diff succeeds despite `phantom_unchanged` not existing in ODB!
        let files = diff_trees(&odb, Some(&root_old), Some(&root_new), &DiffOptions::default())
            .expect("identical phantom subtree must be skipped in O(1) without ODB read");

        let by_path: BTreeMap<&[u8], &DiffFile> = files
            .iter()
            .map(|f| {
                (
                    f.new_path.as_deref().or(f.old_path.as_deref()).unwrap(),
                    f,
                )
            })
            .collect();
        assert_eq!(by_path.len(), 6);

        // Typechange: regular file -> symlink
        let tc = by_path[b"kind_flip".as_slice()];
        assert_eq!(tc.status, DiffStatus::TypeChanged);
        assert_eq!(tc.old_mode, Some(0o100644));
        assert_eq!(tc.new_mode, Some(0o120000));

        // Nested modify, add, delete, and mode-only change (100644 -> 100755)
        assert_eq!(by_path[b"nested/edit.txt".as_slice()].status, DiffStatus::Modified);
        assert_eq!(by_path[b"nested/fresh.txt".as_slice()].status, DiffStatus::Added);
        assert_eq!(by_path[b"nested/gone.txt".as_slice()].status, DiffStatus::Deleted);
        let mode_f = by_path[b"nested/script.sh".as_slice()];
        assert_eq!(mode_f.status, DiffStatus::Modified);
        assert_eq!(mode_f.old_mode, Some(0o100644));
        assert_eq!(mode_f.new_mode, Some(0o100755));
        assert!(mode_f.hunks.is_empty());

        // Passive gitlink (unchanged submod_keep skipped; changed submod_chg emitted without ODB read)
        assert!(!by_path.contains_key(b"submod_keep".as_slice()));
        let gl = by_path[b"submod_chg".as_slice()];
        assert_eq!(gl.status, DiffStatus::Modified);
        assert_eq!(gl.old_mode, Some(0o160000));
        assert_eq!(gl.new_mode, Some(0o160000));
        assert_eq!(gl.hunks.len(), 1);

        // Pathspec pruning: also prove a DIFFERENT phantom subtree in a pruned branch is NOT read!
        let phantom_other_old = ObjectId::from_bytes([0x99; 20]);
        let phantom_other_new = ObjectId::from_bytes([0x88; 20]);
        let pruned_old = write_tree(
            &odb,
            vec![
                (FileMode::Tree, b"nested", sub_old),
                (FileMode::Tree, b"pruned_dir", phantom_other_old),
            ],
        );
        let pruned_new = write_tree(
            &odb,
            vec![
                (FileMode::Tree, b"nested", sub_new),
                (FileMode::Tree, b"pruned_dir", phantom_other_new),
            ],
        );
        let mut ps_opts = DiffOptions::default();
        ps_opts.pathspec = Some(
            Pathspec::parse(
                &["nested/script.sh".to_string()],
                &PathspecOptions::default(),
                Path::new(""),
            )
            .unwrap(),
        );
        let pruned = diff_trees(&odb, Some(&pruned_old), Some(&pruned_new), &ps_opts)
            .expect("pruned_dir must be skipped by Pathspec::matches_prefix without reading ODB");
        assert_eq!(pruned.len(), 1);
        assert_eq!(
            pruned[0].new_path.as_deref(),
            Some(b"nested/script.sh".as_slice())
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn diff_tree_to_index_handles_stages_and_include_unmerged() {
        let (dir, odb) = temp_odb("tree_to_index");

        let keep_id = write_blob(&odb, b"same\n");
        let mod_old = write_blob(&odb, b"1\n2\n");
        let mod_new = write_blob(&odb, b"1\n2\n3\n");
        let del_id = write_blob(&odb, b"removed\n");
        let add_id = write_blob(&odb, b"staged_new\n");
        let conf_head = write_blob(&odb, b"ours\n");
        let conf_base = write_blob(&odb, b"base\n");
        let conf_theirs = write_blob(&odb, b"theirs\n");

        let tree_id = write_tree(
            &odb,
            vec![
                (FileMode::Regular, b"a_conflict.txt", conf_head),
                (FileMode::Regular, b"b_mod.txt", mod_old),
                (FileMode::Regular, b"c_del.txt", del_id),
                (FileMode::Regular, b"d_keep.txt", keep_id),
            ],
        );

        let idx = MockIndex {
            entries: vec![
                MockIndexEntry {
                    path: b"a_conflict.txt".to_vec(),
                    id: conf_base,
                    mode: 0o100644,
                    stage: 1,
                },
                MockIndexEntry {
                    path: b"a_conflict.txt".to_vec(),
                    id: conf_head,
                    mode: 0o100644,
                    stage: 2,
                },
                MockIndexEntry {
                    path: b"a_conflict.txt".to_vec(),
                    id: conf_theirs,
                    mode: 0o100644,
                    stage: 3,
                },
                MockIndexEntry {
                    path: b"b_mod.txt".to_vec(),
                    id: mod_new,
                    mode: 0o100644,
                    stage: 0,
                },
                MockIndexEntry {
                    path: b"d_keep.txt".to_vec(),
                    id: keep_id,
                    mode: 0o100644,
                    stage: 0,
                },
                MockIndexEntry {
                    path: b"e_add.txt".to_vec(),
                    id: add_id,
                    mode: 0o100644,
                    stage: 0,
                },
            ],
        };

        // include_unmerged = false -> returns Error::BadInput
        let mut opts_err = DiffOptions::default();
        opts_err.include_unmerged = false;
        let err = diff_tree_to_index(&odb, Some(&tree_id), &idx, &opts_err).unwrap_err();
        assert!(matches!(err, Error::BadInput(_)));

        // include_unmerged = true -> emits Unmerged, Modified, Deleted, Added (and omits unchanged d_keep)
        let mut opts_ok = DiffOptions::default();
        opts_ok.include_unmerged = true;
        let files = diff_tree_to_index(&odb, Some(&tree_id), &idx, &opts_ok).unwrap();
        assert_eq!(files.len(), 4);

        assert_eq!(files[0].status, DiffStatus::Unmerged);
        assert_eq!(
            files[0].old_path.as_deref(),
            Some(b"a_conflict.txt".as_slice())
        );
        assert_eq!(files[0].old_mode, Some(0o100644));
        assert_eq!(files[0].old_id, Some(conf_head));
        assert_eq!(files[0].new_mode, None);
        assert_eq!(files[0].new_id, None);

        assert_eq!(files[1].status, DiffStatus::Modified);
        assert_eq!(files[1].new_path.as_deref(), Some(b"b_mod.txt".as_slice()));
        assert_eq!(files[2].status, DiffStatus::Deleted);
        assert_eq!(files[2].old_path.as_deref(), Some(b"c_del.txt".as_slice()));
        assert_eq!(files[3].status, DiffStatus::Added);
        assert_eq!(files[3].new_path.as_deref(), Some(b"e_add.txt".as_slice()));

        // Verify unmerged formatting against Git 2.39.5:
        let raw_line = format_raw(&files[..1]);
        assert_eq!(
            raw_line,
            format!(
                ":100644 000000 {} 0000000 U\ta_conflict.txt\n",
                &conf_head.to_hex()[..7]
            )
        );
        assert_eq!(
            String::from_utf8(format_unified(&files[..1], Some(&odb))).unwrap(),
            "* Unmerged path a_conflict.txt\n"
        );
        assert_eq!(format_numstat(&files[..1]), "0\t0\ta_conflict.txt\n");
        assert_eq!(format_shortstat(&files[..1]), " 0 files changed\n");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn format_rename_path_matches_git_2_39_5() {
        let cases = [
            ("a.c", "sub/a.c", "a.c => sub/a.c"),
            ("sub/b.c", "b.c", "sub/b.c => b.c"),
            ("p/b/f.txt", "p/f.txt", "p/{b => }/f.txt"),
            ("q/f.txt", "q/b/f.txt", "q/{ => b}/f.txt"),
            ("a/b/c/d.txt", "a/x/c/d.txt", "a/{b => x}/c/d.txt"),
            ("a/b/c/e.txt", "a/b/c/f.txt", "a/b/c/{e.txt => f.txt}"),
            ("foo/bar.txt", "baz/bar.txt", "{foo => baz}/bar.txt"),
            ("dir1/sub/x.txt", "dir2/sub/x.txt", "{dir1 => dir2}/sub/x.txt"),
            ("a/b/x.txt", "a/c/d/x.txt", "a/{b => c/d}/x.txt"),
            (
                "same_prefix_a/f.txt",
                "same_prefix_b/f.txt",
                "{same_prefix_a => same_prefix_b}/f.txt",
            ),
            (
                "has space/old.txt",
                "has space/new.txt",
                "has space/{old.txt => new.txt}",
            ),
            (
                "has\"q/old.txt",
                "has\"q/new.txt",
                "\"has\\\"q/old.txt\" => \"has\\\"q/new.txt\"",
            ),
            // Empty-side brace compression with multi-component common suffix:
            (
                "Lib/test/test_importlib/data03/namespace/resource1.txt",
                "Lib/test/test_importlib/resources/data03/namespace/resource1.txt",
                "Lib/test/test_importlib/{ => resources}/data03/namespace/resource1.txt",
            ),
            (
                "Modules/_sha3/clinic/sha3module.c.h",
                "Modules/clinic/sha3module.c.h",
                "Modules/{_sha3 => }/clinic/sha3module.c.h",
            ),
            (
                "Lib/tkinter/test/test_ttk/test_widgets.py",
                "Lib/test/test_ttk/test_widgets.py",
                "Lib/{tkinter => }/test/test_ttk/test_widgets.py",
            ),
        ];
        for (old, new, expected) in cases {
            assert_eq!(
                format_rename_path(old.as_bytes(), new.as_bytes()),
                expected,
                "mismatch for {} -> {}",
                old,
                new
            );
        }
    }

    #[test]
    fn formatters_match_git_2_39_5_byte_for_byte() {
        let (dir, odb) = temp_odb("formatters");

        // 1. Regular modification with missing trailing newline
        let no_nl_old = write_blob(&odb, b"a\nb\nc");
        let no_nl_new = write_blob(&odb, b"a\nb\nC");
        // 2. Mode-only change (`100644` -> `100755`)
        let mode_blob = write_blob(&odb, b"hello\n");
        // 3. Binary modification
        let bin_old = write_blob(&odb, b"\x00\x01\x02");
        let bin_new = write_blob(&odb, b"\x00\x01\x02\x03\x04");
        // 4. Exact rename across dirs
        let ren_blob = write_blob(&odb, b"rename body 1\nrename body 2\n");
        // 5. Type change: regular file -> symlink
        let tc_old = write_blob(&odb, b"line1\nline2\n");
        let tc_new = write_blob(&odb, b"newdest");

        let t1_sub = write_tree(&odb, vec![(FileMode::Regular, b"old.txt", ren_blob)]);
        let t2_sub = write_tree(&odb, vec![(FileMode::Regular, b"new.txt", ren_blob)]);

        let t1 = write_tree(
            &odb,
            vec![
                (FileMode::Regular, b"b.bin", bin_old),
                (FileMode::Regular, b"mode.sh", mode_blob),
                (FileMode::Regular, b"no_nl.txt", no_nl_old),
                (FileMode::Tree, b"sub", t1_sub),
                (FileMode::Regular, b"tc", tc_old),
            ],
        );
        let t2 = write_tree(
            &odb,
            vec![
                (FileMode::Regular, b"b.bin", bin_new),
                (FileMode::Executable, b"mode.sh", mode_blob),
                (FileMode::Regular, b"no_nl.txt", no_nl_new),
                (FileMode::Tree, b"sub", t2_sub),
                (FileMode::Symlink, b"tc", tc_new),
            ],
        );

        let mut opts = DiffOptions::default();
        opts.detect_renames = true;
        let files = diff_trees(&odb, Some(&t1), Some(&t2), &opts).unwrap();

        // --raw
        let expected_raw = format!(
            concat!(
                ":100644 100644 {bo} {bn} M\tb.bin\n",
                ":100644 100755 {mb} {mb} M\tmode.sh\n",
                ":100644 100644 {no} {nn} M\tno_nl.txt\n",
                ":100644 100644 {rb} {rb} R100\tsub/old.txt\tsub/new.txt\n",
                ":100644 120000 {to} {tn} T\ttc\n",
            ),
            bo = &bin_old.to_hex()[..7],
            bn = &bin_new.to_hex()[..7],
            mb = &mode_blob.to_hex()[..7],
            no = &no_nl_old.to_hex()[..7],
            nn = &no_nl_new.to_hex()[..7],
            rb = &ren_blob.to_hex()[..7],
            to = &tc_old.to_hex()[..7],
            tn = &tc_new.to_hex()[..7],
        );
        assert_eq!(format_raw(&files), expected_raw);

        // --numstat
        let expected_numstat = concat!(
            "-\t-\tb.bin\n",
            "0\t0\tmode.sh\n",
            "1\t1\tno_nl.txt\n",
            "0\t0\tsub/{old.txt => new.txt}\n",
            "1\t2\ttc\n",
        );
        assert_eq!(format_numstat(&files), expected_numstat);

        // --shortstat
        assert_eq!(
            format_shortstat(&files),
            " 5 files changed, 2 insertions(+), 3 deletions(-)\n"
        );

        // --stat (80 cols)
        let expected_stat = concat!(
            " b.bin                    | Bin 3 -> 5 bytes\n",
            " mode.sh                  |   0\n",
            " no_nl.txt                |   2 +-\n",
            " sub/{old.txt => new.txt} |   0\n",
            " tc                       |   3 +--\n",
            " 5 files changed, 2 insertions(+), 3 deletions(-)\n",
        );
        assert_eq!(format_stat(&files, Some(&odb)), expected_stat);

        // -p (unified)
        let expected_unified = format!(
            concat!(
                "diff --git a/b.bin b/b.bin\n",
                "index {bo}..{bn} 100644\n",
                "Binary files a/b.bin and b/b.bin differ\n",
                "diff --git a/mode.sh b/mode.sh\n",
                "old mode 100644\n",
                "new mode 100755\n",
                "diff --git a/no_nl.txt b/no_nl.txt\n",
                "index {no}..{nn} 100644\n",
                "--- a/no_nl.txt\n",
                "+++ b/no_nl.txt\n",
                "@@ -1,3 +1,3 @@\n",
                " a\n",
                " b\n",
                "-c\n",
                "\\ No newline at end of file\n",
                "+C\n",
                "\\ No newline at end of file\n",
                "diff --git a/sub/old.txt b/sub/new.txt\n",
                "similarity index 100%\n",
                "rename from sub/old.txt\n",
                "rename to sub/new.txt\n",
                "diff --git a/tc b/tc\n",
                "deleted file mode 100644\n",
                "index {to}..0000000\n",
                "--- a/tc\n",
                "+++ /dev/null\n",
                "@@ -1,2 +0,0 @@\n",
                "-line1\n",
                "-line2\n",
                "diff --git a/tc b/tc\n",
                "new file mode 120000\n",
                "index 0000000..{tn}\n",
                "--- /dev/null\n",
                "+++ b/tc\n",
                "@@ -0,0 +1 @@\n",
                "+newdest\n",
                "\\ No newline at end of file\n",
            ),
            bo = &bin_old.to_hex()[..7],
            bn = &bin_new.to_hex()[..7],
            no = &no_nl_old.to_hex()[..7],
            nn = &no_nl_new.to_hex()[..7],
            to = &tc_old.to_hex()[..7],
            tn = &tc_new.to_hex()[..7],
        );
        let got_unified = String::from_utf8(format_unified(&files, Some(&odb))).unwrap();
        assert_eq!(got_unified, expected_unified);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn xdl_cleanup_provisional_high_freq_lines_matches_git() {
        // High-frequency blank lines embedded in a dense run of unique changes
        // (`>= 4` unique lines per blank) are provisionally discarded by LibXDiff's
        // `xdl_cleanup_records` (`XDL_CLEANUP_RADIUS = 100`), merging the change across
        // the blank line, whereas sparse changes (`< 4` unique lines per blank) keep the
        // blank line as matched context.
        let mut old = String::new();
        let mut new = String::new();
        // Establish >= 64 common blank lines so `""` exceeds `mlim = xdl_bogosqrt(nrec)`
        // and is classified as provisional (`2`).
        for i in 0..80 {
            old.push_str(&format!("common_{}\n\n", i));
            new.push_str(&format!("common_{}\n\n", i));
        }
        // Dense change region: 4 unique old lines + 1 blank + 4 unique old lines (nm = 9,
        // nreff = 1 => nm / 4 = 2 > 1 -> blank is discarded and re-added).
        old.push_str("H_DENSE\nA1\nA2\nA3\nA4\n\nA5\nA6\nA7\nA8\nT_DENSE\n");
        new.push_str("H_DENSE\nB1\n\nB2\nT_DENSE\n");
        // Sparse change region: 1 unique old line + 1 blank + 1 unique old line (nm = 3,
        // nreff = 1 => nm / 4 = 0 <= 1 -> blank is kept as matched context).
        old.push_str("H_SPARSE\nX1\n\nX2\nT_SPARSE\n");
        new.push_str("H_SPARSE\nY1\n\nY2\nT_SPARSE\n");

        let opts = DiffOptions {
            algorithm: DiffAlgorithm::Minimal,
            context: 0,
            ..DiffOptions::default()
        };
        let hunks = diff_blobs(old.as_bytes(), new.as_bytes(), &opts).unwrap();

        // Dense region should be a single hunk deleting the blank and re-adding it
        // (9 deletions, 3 insertions), while sparse region keeps its blank as context
        // (2 separate 1-del/1-ins hunks).
        assert_eq!(hunks.len(), 3);
        let dense_del = hunks[0]
            .lines
            .iter()
            .filter(|l| l.kind == LineKind::Removed)
            .count();
        let dense_ins = hunks[0]
            .lines
            .iter()
            .filter(|l| l.kind == LineKind::Added)
            .count();
        assert_eq!((dense_del, dense_ins), (9, 3));
        assert_eq!(hunks[1].lines.len(), 2);
        assert_eq!(hunks[2].lines.len(), 2);
    }

    #[test]
    fn stat_aligns_bin_column_to_number_width() {
        let (dir, odb) = temp_odb("stat_bin_pad");
        let bin_old = odb.write(ObjectKind::Blob, b"\x00\x01").unwrap();
        let bin_new = odb.write(ObjectKind::Blob, b"\x00\x01\x02\x03").unwrap();
        let big_old = (0..1000).map(|i| format!("old_{}\n", i)).collect::<String>();
        let big_new = (0..1000).map(|i| format!("new_{}\n", i)).collect::<String>();
        let big_old_id = odb.write(ObjectKind::Blob, big_old.as_bytes()).unwrap();
        let big_new_id = odb.write(ObjectKind::Blob, big_new.as_bytes()).unwrap();
        let big_hunks = diff_blobs(big_old.as_bytes(), big_new.as_bytes(), &DiffOptions::default()).unwrap();

        // `max_change = 2000` -> `number_width = 4`, so `"Bin"` must be padded by 1 leading space.
        let files = vec![
            DiffFile {
                old_path: Some(b"a.bin".to_vec()),
                new_path: Some(b"a.bin".to_vec()),
                old_mode: Some(0o100644),
                new_mode: Some(0o100644),
                old_id: Some(bin_old),
                new_id: Some(bin_new),
                status: DiffStatus::Modified,
                similarity: None,
                hunks: Vec::new(),
                binary: true,
            },
            DiffFile {
                old_path: Some(b"big.txt".to_vec()),
                new_path: Some(b"big.txt".to_vec()),
                old_mode: Some(0o100644),
                new_mode: Some(0o100644),
                old_id: Some(big_old_id),
                new_id: Some(big_new_id),
                status: DiffStatus::Modified,
                similarity: None,
                hunks: big_hunks,
                binary: false,
            },
        ];

        let stat = format_stat_width(&files, Some(&odb), 80);
        let first_line = stat.lines().next().unwrap();
        assert_eq!(first_line, " a.bin   |  Bin 2 -> 4 bytes");

        let _ = fs::remove_dir_all(&dir);
    }
}
