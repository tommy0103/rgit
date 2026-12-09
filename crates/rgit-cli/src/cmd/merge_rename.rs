//! Merge rename option parsing, config precedence, similarity/limit enforcement, and
//! empty-blob / `merge-recursive` rename-conflict normalization.
//!
//! Deep-module boundary reused by `cmd/merge_ort.rs`, `cmd/merge_tree.rs`, `cmd/merge.rs`,
//! and `cmd/sequencer.rs`:
//! - Exact Git 2.39.5 config precedence: `merge.renames` > `diff.renames` and
//!   `merge.renameLimit` > `diff.renameLimit`.
//! - Exact `-X` / `merge-recursive` rename option parsing (`no-renames`, `find-renames`,
//!   `find-renames=<N>[%]`, `rename-threshold=<N>[%]`) with last-wins semantics, clamping
//!   `>100%` to `100%`, and rejecting negative or non-numeric values (`-25`, `+50`, `0xf`, `50%%`).
//! - O(changed paths) per-side rename candidate analysis enforcing `renameLimit`
//!   (`remaining_deleted * remaining_added > limit * limit` -> skip inexact renames while
//!   preserving exact renames) and excluding 0-byte empty blobs (`e69de29...`) from rename
//!   detection.
//! - Post-merge fixups for mixed empty-blob merges and `git merge-recursive` `rename/delete`
//!   index staging (omitting stage 1 to match upstream `merge-recursive.c`).

use crate::cli_util::CliError;
use crate::cmd::merge::{flatten_tree_leaves, write_tree_from_leaves};
use rgit_index_worktree::{EntryFlags, IndexEntry, StatData};
use rgit_merge_rebase::conflict::{format_modify_delete_conflict, AUTOMATIC_MERGE_FAILED_MSG};
use rgit_merge_rebase::{ConflictKind, ConflictPath, MergeResult, MergeStatus};
use rgit_object::{FileMode, ObjectId, ObjectKind, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::Config;
use rgit_revwalk_diff::{detect_renames_with_odb, DiffFile, DiffOptions, DiffStatus, RenameOptions};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Canonical SHA-1 of the 0-byte empty blob (`blob 0\0`).
pub const EMPTY_BLOB_HEX: &str = "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391";

/// Default merge rename similarity threshold percentage (50%).
pub const DEFAULT_RENAME_THRESHOLD: u8 = 50;

/// Default inexact rename matrix side cap when neither `merge.renameLimit` nor
/// `diff.renameLimit` is configured (matches Git 2.39.5's `diff.renameLimit` default).
pub const DEFAULT_MERGE_RENAME_LIMIT: usize = 1000;

/// Effective limit when `merge.renameLimit` / `diff.renameLimit` is configured to `<= 0`.
pub const UNLIMITED_RENAME_LIMIT: usize = 32_767;

/// Internal threshold passed to `rgit_merge_rebase::MergeOptions` / `RenameOptions` to force
/// exact-OID-only rename matching (`min_score = 101 * 60_000 / 100 > MAX_SCORE = 60_000`),
/// skipping Pass 2 inexact scoring while preserving Pass 1 exact OID matching.
pub const EXACT_ONLY_INTERNAL_THRESHOLD: u8 = 101;

/// Returns the canonical `ObjectId` of the 0-byte empty blob.
pub fn empty_blob_oid() -> ObjectId {
    ObjectId::from_hex(EMPTY_BLOB_HEX).expect("valid empty blob oid")
}

/// Resolved merge rename detection configuration combining repository config
/// (`merge.renames` > `diff.renames`, `merge.renameLimit` > `diff.renameLimit`) and
/// `-X` / `merge-recursive` strategy options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MergeRenameConfig {
    /// Whether rename detection is enabled (`merge.renames` / `diff.renames` / `-Xno-renames`).
    pub detect_renames: bool,
    /// Similarity threshold percentage (`0..=100`, default `50`).
    pub rename_threshold: u8,
    /// Inexact rename matrix limit (`merge.renameLimit` > `diff.renameLimit`).
    pub rename_limit: usize,
    /// Whether `merge.renames` or `diff.renames` was explicitly present in config.
    pub renames_explicit: bool,
    /// Whether `merge.renameLimit` or `diff.renameLimit` was explicitly present in config.
    pub rename_limit_explicit: bool,
}

impl Default for MergeRenameConfig {
    fn default() -> Self {
        MergeRenameConfig {
            detect_renames: true,
            rename_threshold: DEFAULT_RENAME_THRESHOLD,
            rename_limit: DEFAULT_MERGE_RENAME_LIMIT,
            renames_explicit: false,
            rename_limit_explicit: false,
        }
    }
}

impl MergeRenameConfig {
    /// Loads rename defaults from repository config honoring Git 2.39.5 precedence:
    /// - `merge.renames` overrides `diff.renames` (default: `true`).
    /// - `merge.renameLimit` overrides `diff.renameLimit` (default: `1000`, `<= 0` -> `32767`).
    pub fn from_config(config: &Config) -> Self {
        let mut cfg = MergeRenameConfig::default();

        if let Some(raw_opt) = config
            .get_raw("merge.renames")
            .or_else(|| config.get_raw("diff.renames"))
        {
            cfg.renames_explicit = true;
            match raw_opt {
                None => {
                    // Bare implicit-true key (`[merge]\n\trenames`).
                    cfg.detect_renames = true;
                }
                Some(raw) => {
                    let lower = raw.trim().to_ascii_lowercase();
                    if matches!(lower.as_str(), "" | "false" | "no" | "off" | "0") {
                        cfg.detect_renames = false;
                    } else if matches!(
                        lower.as_str(),
                        "true" | "yes" | "on" | "1" | "copies" | "copy"
                    ) {
                        cfg.detect_renames = true;
                    }
                }
            }
        }

        if let Some(Ok(n)) = config
            .get_int("merge.renamelimit")
            .or_else(|| config.get_int("diff.renamelimit"))
        {
            cfg.rename_limit_explicit = true;
            cfg.rename_limit = if n <= 0 {
                UNLIMITED_RENAME_LIMIT
            } else {
                n as usize
            };
        }

        cfg
    }

    /// Applies one `-X` / `merge-recursive` strategy option token with last-wins semantics.
    ///
    /// Returns:
    /// - `Ok(true)` if `opt` was a recognized rename option and applied cleanly.
    /// - `Ok(false)` if `opt` is not a rename option (caller should dispatch other `-X` options).
    /// - `Err(CliError)` if `opt` is a malformed rename threshold (e.g. `-25`, `0xf`, `50%%`).
    pub fn apply_strategy_option(&mut self, opt: &str) -> Result<bool, CliError> {
        match opt {
            "no-renames" => {
                self.detect_renames = false;
                Ok(true)
            }
            "find-renames" => {
                self.detect_renames = true;
                self.rename_threshold = DEFAULT_RENAME_THRESHOLD;
                Ok(true)
            }
            s if s.starts_with("find-renames=") => {
                let raw = &s["find-renames=".len()..];
                let pct = parse_rename_threshold(raw)?;
                self.detect_renames = true;
                self.rename_threshold = pct;
                Ok(true)
            }
            s if s.starts_with("rename-threshold=") => {
                let raw = &s["rename-threshold=".len()..];
                let pct = parse_rename_threshold(raw)?;
                self.detect_renames = true;
                self.rename_threshold = pct;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Returns the internal threshold to pass to `rgit_merge_rebase` / `rgit_revwalk_diff`,
    /// mapping `0` to [`DEFAULT_RENAME_THRESHOLD`] (matching Git's `diffcore_rename_extended`
    /// where `0` resets to `DEFAULT_RENAME_SCORE`) and `100%` to [`EXACT_ONLY_INTERNAL_THRESHOLD`]
    /// so exact-only mode never performs fuzzy Pass-2 pairing.
    pub fn effective_internal_threshold(&self) -> u8 {
        if self.rename_threshold == 0 {
            DEFAULT_RENAME_THRESHOLD
        } else if self.rename_threshold >= 100 {
            EXACT_ONLY_INTERNAL_THRESHOLD
        } else {
            self.rename_threshold
        }
    }

    /// Returns `true` when config or CLI options differ from `rgit_merge_rebase`'s built-in
    /// default (`detect_renames=true`, `threshold=50`, `rename_limit=1000`).
    pub fn has_non_default_behavior(&self) -> bool {
        !self.detect_renames
            || self.rename_threshold != DEFAULT_RENAME_THRESHOLD
            || self.rename_limit != DEFAULT_MERGE_RENAME_LIMIT
    }
}

/// Parses a merge rename threshold argument (`<N>[%]`) matching Git 2.39.5's `diff_opt_parse`
/// / `opt_arg` semantics:
/// - Empty string (`""`) resets to the default (`50`).
/// - Rejects negative numbers (`-25`), leading `+` (`+50`), hex (`0xf`), double `%` (`50%%`),
///   or non-digits.
/// - With trailing `%`: parses integer percentage (plus optional `.digits` fractional tail,
///   truncated toward zero; nonzero values `< 1%` such as `0.5%` clamp up to `1%` so they are
///   distinct from literal `0%`) and clamps values `> 100` to `100`.
/// - Without trailing `%`: interprets digits as a decimal fraction `0.<digits>` (`"5"` -> `50`,
///   `"05"` -> `5`, `"75"` -> `75`, `"100"` -> `10`, `"005"` -> `1`), clamped to `100`.
pub fn parse_rename_threshold(raw: &str) -> Result<u8, CliError> {
    if raw.is_empty() {
        return Ok(DEFAULT_RENAME_THRESHOLD);
    }

    let bytes = raw.as_bytes();
    if !bytes[0].is_ascii_digit() {
        return Err(CliError::fatal(format!(
            "cannot parse rename threshold '{}'",
            raw
        )));
    }

    if let Some(body) = raw.strip_suffix('%') {
        if body.is_empty() {
            return Err(CliError::fatal(format!(
                "cannot parse rename threshold '{}'",
                raw
            )));
        }
        let (int_part, frac_part) = match body.split_once('.') {
            Some((i, f)) => (i, Some(f)),
            None => (body, None),
        };
        if int_part.is_empty() || !int_part.bytes().all(|b| b.is_ascii_digit()) {
            return Err(CliError::fatal(format!(
                "cannot parse rename threshold '{}'",
                raw
            )));
        }
        if let Some(frac) = frac_part {
            if !frac.bytes().all(|b| b.is_ascii_digit()) {
                return Err(CliError::fatal(format!(
                    "cannot parse rename threshold '{}'",
                    raw
                )));
            }
        }
        // Saturate above 100 to prevent overflow on huge digit strings like "99999999999999%".
        let mut val: u32 = 0;
        for &b in int_part.as_bytes() {
            val = val.saturating_mul(10).saturating_add((b - b'0') as u32);
            if val >= 100 {
                return Ok(100);
            }
        }
        if val == 0 {
            if let Some(frac) = frac_part {
                if frac.bytes().any(|b| b != b'0') {
                    return Ok(1);
                }
            }
        }
        return Ok(val as u8);
    }

    // Without trailing `%`: must be all ASCII digits (Git's fractional `0.<digits>` convention).
    if !bytes.iter().all(|b| b.is_ascii_digit()) {
        return Err(CliError::fatal(format!(
            "cannot parse rename threshold '{}'",
            raw
        )));
    }
    let pct = match bytes.len() {
        1 => (bytes[0] - b'0') * 10,
        _ => (bytes[0] - b'0') * 10 + (bytes[1] - b'0'),
    };
    if pct == 0 && bytes.iter().any(|&b| b != b'0') {
        return Ok(1);
    }
    Ok(pct.min(100))
}

/// Pre-merge rename execution plan computed over `(base_tree, ours_tree, theirs_tree)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergeRenamePlan {
    /// Effective `detect_renames` passed to `rgit_merge_rebase::MergeOptions`.
    pub effective_detect_renames: bool,
    /// Effective `rename_threshold` passed to `rgit_merge_rebase::MergeOptions`.
    pub effective_rename_threshold: u8,
    /// Whether inexact rename detection exceeded `cfg.rename_limit` on at least one side.
    pub inexact_limit_exceeded: bool,
    /// Minimum `merge.renameLimit` required when `inexact_limit_exceeded` is `true`.
    pub needed_rename_limit: usize,
    /// Whether at least one side deleted a 0-byte empty blob and added a 0-byte empty blob.
    pub has_empty_blob_rename_hazard: bool,
    /// Whether neither side has any non-empty `(deleted, added)` rename candidates.
    pub only_empty_blob_candidates: bool,
}

impl Default for MergeRenamePlan {
    fn default() -> Self {
        MergeRenamePlan {
            effective_detect_renames: true,
            effective_rename_threshold: DEFAULT_RENAME_THRESHOLD,
            inexact_limit_exceeded: false,
            needed_rename_limit: 0,
            has_empty_blob_rename_hazard: false,
            only_empty_blob_candidates: false,
        }
    }
}

/// O(changed paths) recursive tree leaf differ that skips identical subtree OIDs.
pub(crate) fn diff_tree_leaves_changed(
    odb: &Odb,
    old_tree: Option<&ObjectId>,
    new_tree: Option<&ObjectId>,
    prefix: &[u8],
    deleted: &mut Vec<(Vec<u8>, FileMode, ObjectId)>,
    added: &mut Vec<(Vec<u8>, FileMode, ObjectId)>,
) -> Result<(), CliError> {
    if old_tree == new_tree {
        return Ok(());
    }

    let old_map = read_tree_entry_map(odb, old_tree)?;
    let new_map = read_tree_entry_map(odb, new_tree)?;

    let mut all_names: BTreeSet<&[u8]> = BTreeSet::new();
    for k in old_map.keys() {
        all_names.insert(k.as_slice());
    }
    for k in new_map.keys() {
        all_names.insert(k.as_slice());
    }

    for name in all_names {
        let mut path = Vec::with_capacity(prefix.len() + 1 + name.len());
        if !prefix.is_empty() {
            path.extend_from_slice(prefix);
            path.push(b'/');
        }
        path.extend_from_slice(name);

        match (old_map.get(name), new_map.get(name)) {
            (Some(&(FileMode::Tree, oid1)), Some(&(FileMode::Tree, oid2))) => {
                if oid1 != oid2 {
                    diff_tree_leaves_changed(
                        odb,
                        Some(&oid1),
                        Some(&oid2),
                        &path,
                        deleted,
                        added,
                    )?;
                }
            }
            (Some(&(FileMode::Tree, oid1)), None) => {
                diff_tree_leaves_changed(odb, Some(&oid1), None, &path, deleted, added)?;
            }
            (None, Some(&(FileMode::Tree, oid2))) => {
                diff_tree_leaves_changed(odb, None, Some(&oid2), &path, deleted, added)?;
            }
            (Some(&(FileMode::Tree, oid1)), Some(&(m2, oid2))) => {
                diff_tree_leaves_changed(odb, Some(&oid1), None, &path, deleted, added)?;
                added.push((path, m2, oid2));
            }
            (Some(&(m1, oid1)), Some(&(FileMode::Tree, oid2))) => {
                deleted.push((path.clone(), m1, oid1));
                diff_tree_leaves_changed(odb, None, Some(&oid2), &path, deleted, added)?;
            }
            (Some(&(m1, oid1)), None) => {
                deleted.push((path, m1, oid1));
            }
            (None, Some(&(m2, oid2))) => {
                added.push((path, m2, oid2));
            }
            (Some(_), Some(_)) | (None, None) => {}
        }
    }
    Ok(())
}

fn read_tree_entry_map(
    odb: &Odb,
    tree_id: Option<&ObjectId>,
) -> Result<BTreeMap<Vec<u8>, (FileMode, ObjectId)>, CliError> {
    let mut map = BTreeMap::new();
    let Some(tid) = tree_id else {
        return Ok(map);
    };
    let Some(obj) = odb.read(tid)? else {
        return Ok(map);
    };
    if obj.kind() != ObjectKind::Tree {
        return Ok(map);
    }
    let tree = Tree::parse(obj.data())?;
    for entry in tree.entries() {
        map.insert(entry.name().to_vec(), (entry.mode(), *entry.id()));
    }
    Ok(map)
}

#[inline]
fn mode_category(mode: FileMode) -> u32 {
    mode.to_octal() & 0o170000
}

#[derive(Default)]
struct SideRenameAnalysis {
    empty_hazard: bool,
    has_non_empty_candidates: bool,
    inexact_limit_exceeded: bool,
    needed_limit: usize,
}

fn analyze_side_renames(
    deleted: &[(Vec<u8>, FileMode, ObjectId)],
    added: &[(Vec<u8>, FileMode, ObjectId)],
    rename_limit: usize,
    empty_oid: ObjectId,
) -> SideRenameAnalysis {
    if deleted.is_empty() || added.is_empty() {
        return SideRenameAnalysis::default();
    }

    let mut del_empty = false;
    let mut add_empty = false;
    let mut del_non_empty: Vec<(FileMode, ObjectId)> = Vec::new();
    let mut add_non_empty: Vec<(FileMode, ObjectId)> = Vec::new();

    for &(_, mode, oid) in deleted {
        if mode == FileMode::Gitlink {
            continue;
        }
        if oid == empty_oid {
            del_empty = true;
        } else {
            del_non_empty.push((mode, oid));
        }
    }
    for &(_, mode, oid) in added {
        if mode == FileMode::Gitlink {
            continue;
        }
        if oid == empty_oid {
            add_empty = true;
        } else {
            add_non_empty.push((mode, oid));
        }
    }

    let empty_hazard = del_empty && add_empty;
    let has_non_empty_candidates = !del_non_empty.is_empty() && !add_non_empty.is_empty();
    if !has_non_empty_candidates {
        return SideRenameAnalysis {
            empty_hazard,
            has_non_empty_candidates: false,
            inexact_limit_exceeded: false,
            needed_limit: 0,
        };
    }

    // Subtract exact OID + mode-category matches (exact matching is O(N), never capped by
    // `renameLimit`, matching Git's `diffcore_rename_extended`).
    let mut del_counts: HashMap<(ObjectId, u32), usize> = HashMap::new();
    for &(mode, oid) in &del_non_empty {
        *del_counts.entry((oid, mode_category(mode))).or_insert(0) += 1;
    }

    let mut exact_matches: usize = 0;
    for &(mode, oid) in &add_non_empty {
        let key = (oid, mode_category(mode));
        if let Some(cnt) = del_counts.get_mut(&key) {
            if *cnt > 0 {
                *cnt -= 1;
                exact_matches += 1;
            }
        }
    }

    let rem_del = del_non_empty.len() - exact_matches;
    let rem_add = add_non_empty.len() - exact_matches;

    let mut inexact_limit_exceeded = false;
    let mut needed_limit = 0usize;
    if rem_del > 0 && rem_add > 0 {
        let area = (rem_del as u128) * (rem_add as u128);
        let cap = (rename_limit as u128) * (rename_limit as u128);
        if area > cap {
            inexact_limit_exceeded = true;
            needed_limit = isqrt_ceil_u128(area);
        }
    }

    SideRenameAnalysis {
        empty_hazard,
        has_non_empty_candidates,
        inexact_limit_exceeded,
        needed_limit,
    }
}

fn isqrt_ceil_u128(n: u128) -> usize {
    if n == 0 {
        return 0;
    }
    let mut x = (n as f64).sqrt() as u128;
    while x.saturating_mul(x) < n {
        x += 1;
    }
    while x > 0 && (x - 1).saturating_mul(x - 1) >= n {
        x -= 1;
    }
    x.min(usize::MAX as u128) as usize
}

/// Computes the effective rename plan for a 3-way tree merge, enforcing:
/// - `cfg.detect_renames` and `cfg.rename_threshold` (`100%` -> exact-only),
/// - `cfg.rename_limit` on remaining inexact pairs (`rem_del * rem_add > limit * limit` ->
///   skip inexact detection while preserving exact renames),
/// - Empty-blob non-rename invariant (never follow renames of 0-byte empty blobs).
pub fn plan_merge_renames(
    odb: &Odb,
    base_tree: Option<&ObjectId>,
    ours_tree: &ObjectId,
    theirs_tree: &ObjectId,
    cfg: &MergeRenameConfig,
) -> Result<MergeRenamePlan, CliError> {
    let base_thresh = cfg.effective_internal_threshold();
    if !cfg.detect_renames {
        return Ok(MergeRenamePlan {
            effective_detect_renames: false,
            effective_rename_threshold: base_thresh,
            ..MergeRenamePlan::default()
        });
    }
    let Some(bt) = base_tree else {
        return Ok(MergeRenamePlan {
            effective_detect_renames: true,
            effective_rename_threshold: base_thresh,
            ..MergeRenamePlan::default()
        });
    };
    if bt == ours_tree && bt == theirs_tree {
        return Ok(MergeRenamePlan {
            effective_detect_renames: true,
            effective_rename_threshold: base_thresh,
            ..MergeRenamePlan::default()
        });
    }

    let empty_oid = empty_blob_oid();

    let mut ours_del = Vec::new();
    let mut ours_add = Vec::new();
    diff_tree_leaves_changed(odb, Some(bt), Some(ours_tree), b"", &mut ours_del, &mut ours_add)?;

    let mut theirs_del = Vec::new();
    let mut theirs_add = Vec::new();
    diff_tree_leaves_changed(
        odb,
        Some(bt),
        Some(theirs_tree),
        b"",
        &mut theirs_del,
        &mut theirs_add,
    )?;

    let o = analyze_side_renames(&ours_del, &ours_add, cfg.rename_limit, empty_oid);
    let t = analyze_side_renames(&theirs_del, &theirs_add, cfg.rename_limit, empty_oid);

    let has_empty_blob_rename_hazard = o.empty_hazard || t.empty_hazard;
    let any_non_empty = o.has_non_empty_candidates || t.has_non_empty_candidates;
    let only_empty_blob_candidates = has_empty_blob_rename_hazard && !any_non_empty;
    let inexact_limit_exceeded = o.inexact_limit_exceeded || t.inexact_limit_exceeded;
    let needed_rename_limit = o.needed_limit.max(t.needed_limit);

    let (effective_detect_renames, effective_rename_threshold) = if only_empty_blob_candidates {
        // Pure empty-blob delete+add with no non-empty rename candidates: disabling rename
        // detection is 100% exact and prevents false empty-blob renames (`t6402` #46).
        (false, base_thresh)
    } else if inexact_limit_exceeded {
        // Inexact matrix exceeded `renameLimit`: keep exact OID matching, skip inexact Pass 2.
        (true, EXACT_ONLY_INTERNAL_THRESHOLD)
    } else {
        (true, base_thresh)
    };

    Ok(MergeRenamePlan {
        effective_detect_renames,
        effective_rename_threshold,
        inexact_limit_exceeded,
        needed_rename_limit,
        has_empty_blob_rename_hazard,
        only_empty_blob_candidates,
    })
}

/// Runs per-side rename detection using `MergeRenameConfig`, excluding 0-byte empty blobs and
/// honoring `rename_limit` + `100%` exact-only threshold. Reused by `plan_directory_renames`.
pub fn detect_side_renames_with_config(
    odb: &Odb,
    deleted: &[(Vec<u8>, FileMode, ObjectId)],
    added: &[(Vec<u8>, FileMode, ObjectId)],
    cfg: &MergeRenameConfig,
) -> Result<(HashMap<Vec<u8>, Vec<u8>>, HashMap<Vec<u8>, Vec<u8>>), CliError> {
    if !cfg.detect_renames || deleted.is_empty() || added.is_empty() {
        return Ok((HashMap::new(), HashMap::new()));
    }
    let empty_oid = empty_blob_oid();
    let mut files = Vec::with_capacity(deleted.len() + added.len());
    let mut has_del = false;
    let mut has_add = false;

    for (path, mode, oid) in deleted {
        if *oid == empty_oid && *mode != FileMode::Gitlink {
            continue;
        }
        has_del = true;
        files.push(DiffFile {
            old_path: Some(path.clone()),
            new_path: None,
            old_mode: Some(mode.to_octal()),
            new_mode: None,
            old_id: Some(*oid),
            new_id: None,
            status: DiffStatus::Deleted,
            similarity: None,
            hunks: Vec::new(),
            binary: false,
        });
    }
    if !has_del {
        return Ok((HashMap::new(), HashMap::new()));
    }
    for (path, mode, oid) in added {
        if *oid == empty_oid && *mode != FileMode::Gitlink {
            continue;
        }
        has_add = true;
        files.push(DiffFile {
            old_path: None,
            new_path: Some(path.clone()),
            old_mode: None,
            new_mode: Some(mode.to_octal()),
            old_id: None,
            new_id: Some(*oid),
            status: DiffStatus::Added,
            similarity: None,
            hunks: Vec::new(),
            binary: false,
        });
    }
    if !has_add {
        return Ok((HashMap::new(), HashMap::new()));
    }

    let eff_thresh = cfg.effective_internal_threshold();
    let rename_opts = RenameOptions {
        rename_threshold: eff_thresh,
        copy_threshold: eff_thresh,
        find_copies_harder: false,
        max_candidates: cfg.rename_limit,
    };
    detect_renames_with_odb(
        odb,
        &mut files,
        &[],
        &rename_opts,
        false,
        &DiffOptions::default(),
    )?;

    let mut by_src = HashMap::new();
    let mut by_dst = HashMap::new();
    for f in files {
        if f.status == DiffStatus::Renamed {
            if let (Some(src), Some(dst)) = (f.old_path, f.new_path) {
                by_src.insert(src.clone(), dst.clone());
                by_dst.insert(dst, src);
            }
        }
    }
    Ok((by_src, by_dst))
}

/// Fixes mixed merges containing BOTH empty-blob delete+add pairs AND real non-empty renames:
/// if `rgit_merge_rebase` falsely paired a deleted 0-byte `base` file `src` with an added 0-byte
/// file `dst` on one side and merged the opposite side's modification of `src` into `dst`, undo
/// that false pairing by restoring `src` as a `modify/delete` conflict and keeping `dst` clean
/// at stage 0 with its 0-byte empty blob.
#[allow(clippy::too_many_arguments)]
pub fn fix_mixed_empty_blob_renames(
    odb: &Odb,
    base_tree: &ObjectId,
    ours_tree: &ObjectId,
    theirs_tree: &ObjectId,
    ours_label: &str,
    theirs_label: &str,
    result: &mut MergeResult,
) -> Result<(), CliError> {
    let Some(res_tree_oid) = result.tree else {
        return Ok(());
    };
    let empty_oid = empty_blob_oid();
    let base_leaves = flatten_tree_leaves(odb, base_tree)?;
    let ours_leaves = flatten_tree_leaves(odb, ours_tree)?;
    let theirs_leaves = flatten_tree_leaves(odb, theirs_tree)?;
    let mut result_leaves = flatten_tree_leaves(odb, &res_tree_oid)?;
    let mut tree_dirty = false;

    for (src, &(b_mode, b_oid)) in &base_leaves {
        if b_oid != empty_oid || b_mode == FileMode::Gitlink {
            continue;
        }
        let in_ours = ours_leaves.get(src).copied();
        let in_theirs = theirs_leaves.get(src).copied();

        // Check for empty file deleted on side A and modified on side B.
        let (mod_side_is_ours, mod_leaf, del_leaves, other_leaves, del_label, mod_label) =
            match (in_ours, in_theirs) {
                (None, Some(tl)) if tl != (b_mode, b_oid) => (
                    false,
                    tl,
                    &ours_leaves,
                    &theirs_leaves,
                    ours_label,
                    theirs_label,
                ),
                (Some(ol), None) if ol != (b_mode, b_oid) => (
                    true,
                    ol,
                    &theirs_leaves,
                    &ours_leaves,
                    theirs_label,
                    ours_label,
                ),
                _ => continue,
            };

        // If `src` is already properly recorded as a conflict, nothing to undo.
        if result.index.get(src, 1).is_some()
            || result.index.get(src, 2).is_some()
            || result.index.get(src, 3).is_some()
        {
            continue;
        }

        // Look for an added 0-byte path `dst` on the deleting side whose result leaf was
        // falsely overwritten with `mod_leaf`.
        let stolen_dst = del_leaves
            .iter()
            .find(|(dst, &(dm, doid))| {
                doid == empty_oid
                    && dm != FileMode::Gitlink
                    && !base_leaves.contains_key(*dst)
                    && !other_leaves.contains_key(*dst)
                    && result_leaves.get(*dst) == Some(&mod_leaf)
            })
            .map(|(dst, &dleaf)| (dst.clone(), dleaf));

        let Some((dst, (d_mode, d_oid))) = stolen_dst else {
            continue;
        };

        // Restore `dst` to its clean stage-0 empty blob.
        result.index.remove(&dst, None);
        result.index.insert(IndexEntry::new(
            StatData::default(),
            d_mode.to_octal(),
            d_oid,
            0,
            dst.clone(),
            EntryFlags::default(),
        ));
        result_leaves.insert(dst.clone(), (d_mode, d_oid));
        result.conflicts.retain(|c| c.path != dst);

        // Record `src` as a modify/delete conflict.
        let kept_stage = if mod_side_is_ours { 2u8 } else { 3u8 };
        result.index.remove(src, None);
        result.index.insert(IndexEntry::new(
            StatData::default(),
            b_mode.to_octal(),
            b_oid,
            1,
            src.clone(),
            EntryFlags::default(),
        ));
        result.index.insert(IndexEntry::new(
            StatData::default(),
            mod_leaf.0.to_octal(),
            mod_leaf.1,
            kept_stage,
            src.clone(),
            EntryFlags::default(),
        ));
        result_leaves.insert(src.clone(), mod_leaf);

        let (ours_opt, theirs_opt) = if mod_side_is_ours {
            (Some((mod_leaf.1, mod_leaf.0.to_octal())), None)
        } else {
            (None, Some((mod_leaf.1, mod_leaf.0.to_octal())))
        };
        let msg = format_modify_delete_conflict(src, del_label, mod_label);
        result.conflicts.push(ConflictPath::modify_delete(
            src.clone(),
            (b_oid, b_mode.to_octal()),
            ours_opt,
            theirs_opt,
            del_label,
            mod_label,
        ));
        result.messages.push(msg);
        if !result
            .messages
            .iter()
            .any(|m| m == AUTOMATIC_MERGE_FAILED_MSG)
        {
            result
                .messages
                .push(AUTOMATIC_MERGE_FAILED_MSG.to_string());
        }
        result.status = MergeStatus::Conflicts;
        tree_dirty = true;
    }

    if tree_dirty {
        result.tree = Some(write_tree_from_leaves(odb, &result_leaves)?);
    }

    Ok(())
}

/// Normalizes `rename/delete` index stages for `git merge-recursive` (`cmd/merge_tree.rs`) to
/// match upstream Git 2.39.5 `merge-recursive.c`: unlike `merge-ort` (which records stage 1 +
/// stage 2/3), `merge-recursive` omits stage 1 and records ONLY stage 2 (ours) or stage 3
/// (theirs) for `rename/delete` conflicts (`t6434`).
pub fn normalize_merge_recursive_rename_delete(result: &mut MergeResult) {
    for cp in &result.conflicts {
        if cp.kind != ConflictKind::RenameDelete {
            continue;
        }
        let has_s1 = result.index.get(&cp.path, 1).is_some();
        let has_s2 = result.index.get(&cp.path, 2).is_some();
        let has_s3 = result.index.get(&cp.path, 3).is_some();
        if has_s1 && (has_s2 ^ has_s3) {
            result.index.remove(&cp.path, Some(1));
        }
    }
}

/// Normalizes `file/directory` displaced index entries for `git merge-recursive`
/// (`cmd/merge_tree.rs`) to match upstream Git 2.39.5 `merge-recursive.c`: while the working
/// tree keeps the displaced file `<orig>~<branch>` (via `result.tree`) so it does not collide
/// with directory `<orig>/` on disk, the index records the unmerged stages (1/2/3) under the
/// original path `<orig>` alongside `<orig>/<child>` (`t6430` #18/#20/#22/#24).
pub fn normalize_merge_recursive_df_conflicts(result: &mut MergeResult) {
    let mut pairs: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    for cp in &result.conflicts {
        if cp.kind != ConflictKind::DirectoryFile {
            continue;
        }
        let Some(rest) = cp
            .message
            .strip_prefix("CONFLICT (file/directory): directory in the way of ")
        else {
            continue;
        };
        let Some((before_moving, disp_part)) = rest.rsplit_once("; moving it to ") else {
            continue;
        };
        let Some(disp_str) = disp_part.strip_suffix(" instead.") else {
            continue;
        };
        if disp_str.as_bytes() != cp.path.as_slice() {
            continue;
        }
        let Some((orig_str, _branch)) = before_moving.rsplit_once(" from ") else {
            continue;
        };
        let orig_bytes = orig_str.as_bytes();
        if disp_str.as_bytes().starts_with(orig_bytes)
            && disp_str.as_bytes().get(orig_bytes.len()) == Some(&b'~')
        {
            pairs.push((orig_bytes.to_vec(), cp.path.clone()));
        }
    }

    for (orig_path, disp_path) in pairs {
        if result.index.get(&orig_path, 0).is_some() {
            continue;
        }
        let mut moved = Vec::new();
        for stage in 1..=3u8 {
            if let Some(e) = result.index.get(&disp_path, stage).cloned() {
                moved.push(e);
            }
        }
        if moved.is_empty() {
            continue;
        }
        for stage in 1..=3u8 {
            result.index.remove(&disp_path, Some(stage));
        }
        for e in moved {
            result.index.insert(IndexEntry::new(
                StatData::default(),
                e.mode(),
                *e.id(),
                e.stage(),
                orig_path.clone(),
                *e.flags(),
            ));
        }
    }
}

/// Parses a `CONFLICT (rename/delete): <src> renamed to <dst> in <side>, but deleted in <other>.`
/// diagnostic into `(src, dst, side, other)`.
fn parse_rename_delete_msg(msg: &str) -> Option<(&str, &str, &str, &str)> {
    let rest = msg.strip_prefix("CONFLICT (rename/delete): ")?;
    let (lhs, other_part) = rest.rsplit_once(", but deleted in ")?;
    let other = other_part.strip_suffix('.')?;
    let (paths_part, side) = lhs.rsplit_once(" in ")?;
    let (src, dst) = paths_part.rsplit_once(" renamed to ")?;
    Some((src, dst, side, other))
}

/// Collapses two-sided `rename/delete` collisions targeting the same destination path
/// (`ours` renamed `src_o -> dst` while `theirs` deleted `src_o`, and `theirs` renamed
/// `src_t -> dst` while `ours` deleted `src_t`) into upstream `merge-recursive`'s
/// `CONFLICT (rename/rename)` (2-to-1) diagnostic (`t6430` #36).
pub fn normalize_merge_recursive_rename_rename_2to1(
    result: &mut MergeResult,
    ours_label: &str,
    theirs_label: &str,
) {
    // Map destination -> (ours_src, theirs_src) across rename/delete messages.
    let mut by_dest: BTreeMap<String, (Option<String>, Option<String>)> = BTreeMap::new();
    for msg in &result.messages {
        if let Some((src, dst, side, _other)) = parse_rename_delete_msg(msg) {
            let entry = by_dest.entry(dst.to_string()).or_default();
            if side == ours_label && entry.0.is_none() {
                entry.0 = Some(src.to_string());
            } else if side == theirs_label && entry.1.is_none() {
                entry.1 = Some(src.to_string());
            }
        }
    }

    let colliding: BTreeMap<String, (String, String)> = by_dest
        .into_iter()
        .filter_map(|(dst, (o, t))| match (o, t) {
            (Some(so), Some(st)) => Some((dst, (so, st))),
            _ => None,
        })
        .collect();

    if colliding.is_empty() {
        return;
    }

    let mut emitted: BTreeSet<String> = BTreeSet::new();
    let mut new_messages: Vec<String> = Vec::with_capacity(result.messages.len());
    for msg in &result.messages {
        if let Some((_src, dst, _side, _other)) = parse_rename_delete_msg(msg) {
            if let Some((src_o, src_t)) = colliding.get(dst) {
                if emitted.insert(dst.to_string()) {
                    new_messages.push(format!(
                        "CONFLICT (rename/rename): Rename {}->{} in {}. Rename {}->{} in {}",
                        src_o, dst, ours_label, src_t, dst, theirs_label
                    ));
                }
                continue;
            }
        }
        if let Some(dst) = msg.strip_prefix("CONFLICT (add/add): Merge conflict in ") {
            if colliding.contains_key(dst) {
                continue;
            }
        }
        new_messages.push(msg.clone());
    }
    result.messages = new_messages;

    // Update `result.conflicts` to record `RenameRename` for each colliding destination.
    for (dst, (src_o, src_t)) in &colliding {
        let dst_bytes = dst.as_bytes();
        let ours_entry = result.index.get(dst_bytes, 2).cloned();
        let theirs_entry = result.index.get(dst_bytes, 3).cloned();
        result.conflicts.retain(|c| {
            !(c.path.as_slice() == dst_bytes
                && matches!(c.kind, ConflictKind::RenameDelete | ConflictKind::AddAdd))
        });
        if let (Some(oe), Some(te)) = (ours_entry, theirs_entry) {
            result.conflicts.push(ConflictPath::rename_rename_2to1(
                src_o.as_bytes(),
                src_t.as_bytes(),
                dst_bytes.to_vec(),
                (*oe.id(), oe.mode()),
                (*te.id(), te.mode()),
                ours_label,
                theirs_label,
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_index_worktree::Index;
    use rgit_refs_config::Config;

    #[test]
    fn parse_rename_threshold_valid_and_clamped() {
        assert_eq!(parse_rename_threshold("").unwrap(), 50);
        assert_eq!(parse_rename_threshold("0%").unwrap(), 0);
        assert_eq!(parse_rename_threshold("0.0%").unwrap(), 0);
        assert_eq!(parse_rename_threshold("0.5%").unwrap(), 1);
        assert_eq!(parse_rename_threshold("025%").unwrap(), 25);
        assert_eq!(parse_rename_threshold("50%").unwrap(), 50);
        assert_eq!(parse_rename_threshold("50.5%").unwrap(), 50);
        assert_eq!(parse_rename_threshold("075%").unwrap(), 75);
        assert_eq!(parse_rename_threshold("100%").unwrap(), 100);
        assert_eq!(parse_rename_threshold("200%").unwrap(), 100);
        assert_eq!(parse_rename_threshold("300%").unwrap(), 100);
        assert_eq!(parse_rename_threshold("99999999999999999999%").unwrap(), 100);
        assert_eq!(parse_rename_threshold("5").unwrap(), 50);
        assert_eq!(parse_rename_threshold("05").unwrap(), 5);
        assert_eq!(parse_rename_threshold("005").unwrap(), 1);
        assert_eq!(parse_rename_threshold("50").unwrap(), 50);
        assert_eq!(parse_rename_threshold("75").unwrap(), 75);
        assert_eq!(parse_rename_threshold("100").unwrap(), 10);
        assert_eq!(parse_rename_threshold("0").unwrap(), 0);
    }

    #[test]
    fn parse_rename_threshold_rejects_invalid() {
        for bad in ["-25", "-25%", "+50", "+50%", "0xf", "50%%", "%", "abc", ".5%", " 50%"] {
            assert!(
                parse_rename_threshold(bad).is_err(),
                "expected '{}' to be rejected",
                bad
            );
        }
    }

    #[test]
    fn config_precedence_merge_over_diff() {
        let mut cfg = Config::new();
        cfg.add_command_override("diff.renames", Some("false"));
        cfg.add_command_override("diff.renamelimit", Some("4"));
        let r1 = MergeRenameConfig::from_config(&cfg);
        assert!(!r1.detect_renames);
        assert_eq!(r1.rename_limit, 4);

        cfg.add_command_override("merge.renames", Some("true"));
        cfg.add_command_override("merge.renamelimit", Some("5"));
        let r2 = MergeRenameConfig::from_config(&cfg);
        assert!(r2.detect_renames);
        assert_eq!(r2.rename_limit, 5);

        cfg.add_command_override("merge.renamelimit", Some("0"));
        let r3 = MergeRenameConfig::from_config(&cfg);
        assert_eq!(r3.rename_limit, UNLIMITED_RENAME_LIMIT);

        // Bare implicit-true `merge.renames` overrides `diff.renames = false`, and `k` suffix works.
        let mut cfg2 = Config::new();
        cfg2.add_command_override("diff.renames", Some("false"));
        cfg2.add_command_override("merge.renames", None);
        cfg2.add_command_override("merge.renamelimit", Some("2k"));
        let r4 = MergeRenameConfig::from_config(&cfg2);
        assert!(r4.detect_renames);
        assert_eq!(r4.rename_limit, 2048);
    }

    #[test]
    fn strategy_options_last_wins_and_reset() {
        let mut cfg = MergeRenameConfig::default();
        assert!(cfg.apply_strategy_option("find-renames=25%").unwrap());
        assert_eq!(cfg.rename_threshold, 25);
        assert!(cfg.detect_renames);

        assert!(cfg.apply_strategy_option("find-renames").unwrap());
        assert_eq!(cfg.rename_threshold, 50);
        assert!(cfg.detect_renames);

        assert!(cfg.apply_strategy_option("find-renames=0%").unwrap());
        assert_eq!(cfg.rename_threshold, 0);
        assert_eq!(cfg.effective_internal_threshold(), DEFAULT_RENAME_THRESHOLD);

        assert!(cfg.apply_strategy_option("no-renames").unwrap());
        assert!(!cfg.detect_renames);

        assert!(cfg.apply_strategy_option("rename-threshold=75%").unwrap());
        assert!(cfg.detect_renames);
        assert_eq!(cfg.rename_threshold, 75);

        assert!(cfg.apply_strategy_option("find-renames=200%").unwrap());
        assert_eq!(cfg.rename_threshold, 100);
        assert_eq!(cfg.effective_internal_threshold(), EXACT_ONLY_INTERNAL_THRESHOLD);

        assert!(!cfg.apply_strategy_option("ours").unwrap());
        assert!(cfg.apply_strategy_option("find-renames=-25").is_err());
        assert!(cfg.apply_strategy_option("rename-threshold=0xf").is_err());
    }

    #[test]
    fn analyze_side_enforces_rename_limit_and_skips_empty_blobs() {
        let empty = empty_blob_oid();
        let make_oid = |v: u8| ObjectId::from_bytes([v; 20]);

        // 4 deleted + 4 added (non-exact) with limit 4 -> within limit (16 <= 16).
        let del4: Vec<_> = (1..=4)
            .map(|i| (format!("d{}", i).into_bytes(), FileMode::Regular, make_oid(i)))
            .collect();
        let add4: Vec<_> = (11..=14)
            .map(|i| (format!("a{}", i).into_bytes(), FileMode::Regular, make_oid(i)))
            .collect();
        let a_ok = analyze_side_renames(&del4, &add4, 4, empty);
        assert!(!a_ok.inexact_limit_exceeded);

        // 5 deleted + 5 added (non-exact) with limit 4 -> exceeds limit (25 > 16).
        let mut del5 = del4.clone();
        del5.push((b"d5".to_vec(), FileMode::Regular, make_oid(5)));
        let mut add5 = add4.clone();
        add5.push((b"a15".to_vec(), FileMode::Regular, make_oid(15)));
        let a_over = analyze_side_renames(&del5, &add5, 4, empty);
        assert!(a_over.inexact_limit_exceeded);
        assert_eq!(a_over.needed_limit, 5);

        // Exact OID matches are subtracted before checking renameLimit.
        let exact_del: Vec<_> = (1..=10)
            .map(|i| (format!("d{}", i).into_bytes(), FileMode::Regular, make_oid(i)))
            .collect();
        let exact_add: Vec<_> = (1..=10)
            .map(|i| (format!("a{}", i).into_bytes(), FileMode::Regular, make_oid(i)))
            .collect();
        let a_exact = analyze_side_renames(&exact_del, &exact_add, 1, empty);
        assert!(!a_exact.inexact_limit_exceeded);

        // Pure 0-byte empty blob delete + add sets empty_hazard and has no non-empty candidates.
        let e_del = vec![(b"empty1".to_vec(), FileMode::Regular, empty)];
        let e_add = vec![(b"empty2".to_vec(), FileMode::Regular, empty)];
        let a_empty = analyze_side_renames(&e_del, &e_add, 1000, empty);
        assert!(a_empty.empty_hazard);
        assert!(!a_empty.has_non_empty_candidates);
    }

    #[test]
    fn normalize_merge_recursive_strips_stage1_only_for_rename_delete() {
        let oid1 = ObjectId::from_bytes([1u8; 20]);
        let oid2 = ObjectId::from_bytes([2u8; 20]);
        let mut idx = Index::new();
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            oid1,
            1,
            b"0-new".to_vec(),
            EntryFlags::default(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            oid2,
            2,
            b"0-new".to_vec(),
            EntryFlags::default(),
        ));
        // Unrelated modify/delete must keep stage 1.
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            oid1,
            1,
            b"md".to_vec(),
            EntryFlags::default(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            oid2,
            2,
            b"md".to_vec(),
            EntryFlags::default(),
        ));

        let mut res = MergeResult {
            status: MergeStatus::Conflicts,
            tree: None,
            index: idx,
            conflicts: vec![
                ConflictPath::rename_delete(
                    b"0-old",
                    b"0-new".to_vec(),
                    (oid1, FileMode::Regular.to_octal()),
                    Some((oid2, FileMode::Regular.to_octal())),
                    None,
                    "HEAD",
                    "main",
                ),
                ConflictPath::modify_delete(
                    b"md".to_vec(),
                    (oid1, FileMode::Regular.to_octal()),
                    Some((oid2, FileMode::Regular.to_octal())),
                    None,
                    "main",
                    "HEAD",
                ),
            ],
            messages: Vec::new(),
        };

        normalize_merge_recursive_rename_delete(&mut res);
        assert!(res.index.get(b"0-new", 1).is_none());
        assert!(res.index.get(b"0-new", 2).is_some());
        assert!(res.index.get(b"md", 1).is_some());
        assert!(res.index.get(b"md", 2).is_some());
    }

    #[test]
    fn normalize_merge_recursive_df_conflicts_moves_displaced_stages_to_original_path() {
        let oid0 = ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap();
        let oid1 = ObjectId::from_hex("2222222222222222222222222222222222222222").unwrap();
        let oid4 = ObjectId::from_hex("3333333333333333333333333333333333333333").unwrap();
        let mut idx = Index::new();
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            oid4,
            0,
            b"a/c".to_vec(),
            EntryFlags::default(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            oid0,
            1,
            b"a~HEAD".to_vec(),
            EntryFlags::default(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            oid1,
            2,
            b"a~HEAD".to_vec(),
            EntryFlags::default(),
        ));

        let mut res = MergeResult {
            status: MergeStatus::Conflicts,
            tree: None,
            index: idx,
            conflicts: vec![ConflictPath::file_directory(
                b"a",
                b"a~HEAD".to_vec(),
                Some((oid0, 0o100644)),
                Some((oid1, 0o100644)),
                None,
                "HEAD",
            )],
            messages: Vec::new(),
        };

        normalize_merge_recursive_df_conflicts(&mut res);
        assert!(res.index.get(b"a~HEAD", 1).is_none());
        assert!(res.index.get(b"a~HEAD", 2).is_none());
        assert_eq!(res.index.get(b"a", 1).map(|e| *e.id()), Some(oid0));
        assert_eq!(res.index.get(b"a", 2).map(|e| *e.id()), Some(oid1));
        assert_eq!(res.index.get(b"a/c", 0).map(|e| *e.id()), Some(oid4));
    }

    #[test]
    fn normalize_merge_recursive_rename_rename_2to1_collapses_dual_rename_delete() {
        let oid1 = ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap();
        let oid2 = ObjectId::from_hex("2222222222222222222222222222222222222222").unwrap();
        let mut idx = Index::new();
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            oid1,
            2,
            b"a".to_vec(),
            EntryFlags::default(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            oid2,
            3,
            b"a".to_vec(),
            EntryFlags::default(),
        ));

        let mut res = MergeResult {
            status: MergeStatus::Conflicts,
            tree: None,
            index: idx,
            conflicts: vec![
                ConflictPath::rename_delete(
                    b"e",
                    b"a".to_vec(),
                    (oid1, 0o100644),
                    Some((oid1, 0o100644)),
                    None,
                    "c1",
                    "c3",
                ),
                ConflictPath::rename_delete(
                    b"a~tmp",
                    b"a".to_vec(),
                    (oid2, 0o100644),
                    None,
                    Some((oid2, 0o100644)),
                    "c3",
                    "c1",
                ),
                ConflictPath::add_add(b"a".to_vec(), (oid1, 0o100644), (oid2, 0o100644)),
            ],
            messages: vec![
                "CONFLICT (rename/delete): a~tmp renamed to a in c3, but deleted in c1.".to_string(),
                "CONFLICT (rename/delete): e renamed to a in c1, but deleted in c3.".to_string(),
                "Auto-merging a".to_string(),
                "CONFLICT (add/add): Merge conflict in a".to_string(),
            ],
        };

        normalize_merge_recursive_rename_rename_2to1(&mut res, "c1", "c3");
        assert!(res
            .messages
            .iter()
            .any(|m| m == "CONFLICT (rename/rename): Rename e->a in c1. Rename a~tmp->a in c3"));
        assert!(!res.messages.iter().any(|m| m.contains("rename/delete")));
        assert!(!res.messages.iter().any(|m| m.contains("add/add")));
        assert!(res.conflicts.iter().any(|c| c.kind == ConflictKind::RenameRename));
    }
}
