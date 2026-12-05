//! Diff engines (Myers, Minimal, Patience, Histogram) and tree/blob diffing.

use crate::error::{Error, Result};
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;
use rgit_refs_config::Pathspec;
use std::collections::HashMap;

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

fn myers_cost_limit(n: usize, m: usize) -> usize {
    // Same sqrt-based heuristic cost cap as Git's `xdl_bogosqrt` + `XDL_MAX_COST_MIN`.
    let total = n.saturating_add(m);
    let mut s = 1usize;
    let mut v = total;
    while v > 1 {
        s <<= 1;
        v >>= 2;
    }
    let c = s.saturating_mul(2);
    c.max(XDL_HEUR_MIN_COST)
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

    let max_cost = myers_cost_limit(lim1 - off1, lim2 - off2);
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
        a, b, off1, lim1, off2, lim2, minimal, kvdf, kvdb, v_offset,
    );

    myers_recurse(
        a,
        b,
        off1,
        split.i1,
        off2,
        split.i2,
        minimal || split.min_lo,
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
        myers_recurse(
            a,
            b,
            s1,
            e1,
            s2,
            e2,
            minimal,
            &mut kvdf,
            &mut kvdb,
            v_offset,
            old_changed,
            new_changed,
        );
        return;
    }

    // Compact away lines that do not occur on the other side (`xdl_cleanup_records`).
    // Crucially, Git runs `xdl_prepare_env` -> `xdl_cleanup_records` over the full subrange
    // `[off1..lim1]` x `[off2..lim2]` BEFORE `xdl_recs_cmp` strips common prefix/suffix.
    // Preserving that exact order ensures `comp_a`/`comp_b` match Git's `dstart`/`dend`
    // and tie-breaking in divide-and-conquer Myers (including Patience/Histogram fallback).
    let mut in_b: HashMap<u32, ()> = HashMap::with_capacity(lim2 - off2);
    for &id in &b[off2..lim2] {
        in_b.insert(id, ());
    }
    let mut in_a: HashMap<u32, ()> = HashMap::with_capacity(lim1 - off1);
    for &id in &a[off1..lim1] {
        if in_b.contains_key(&id) {
            in_a.insert(id, ());
        }
    }

    let mut comp_a: Vec<u32> = Vec::with_capacity(lim1 - off1);
    let mut map_a: Vec<usize> = Vec::with_capacity(lim1 - off1);
    for idx in off1..lim1 {
        if in_a.contains_key(&a[idx]) {
            comp_a.push(a[idx]);
            map_a.push(idx);
        } else {
            old_changed[idx] = true;
        }
    }

    let mut comp_b: Vec<u32> = Vec::with_capacity(lim2 - off2);
    let mut map_b: Vec<usize> = Vec::with_capacity(lim2 - off2);
    for idx in off2..lim2 {
        if in_a.contains_key(&b[idx]) {
            comp_b.push(b[idx]);
            map_b.push(idx);
        } else {
            new_changed[idx] = true;
        }
    }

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

    myers_recurse(
        &comp_a,
        &comp_b,
        0,
        n1,
        0,
        n2,
        minimal,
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

/// Diffs two trees (either side may be `None` for "empty tree").
///
/// Must read only object-database data: a tree-to-tree diff must never touch the worktree.
pub fn diff_trees(
    _odb: &Odb,
    _old: Option<&ObjectId>,
    _new: Option<&ObjectId>,
    _options: &DiffOptions,
) -> Result<Vec<DiffFile>> {
    Err(Error::Unimplemented("diff_trees"))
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
}
