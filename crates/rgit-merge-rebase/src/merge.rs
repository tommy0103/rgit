//! The three-way `ort` tree & commit merge engine.
//!
//! Hidden invariants:
//! - Multiple merge bases (criss-cross histories) are folded recursively oldest-to-newest into a
//!   virtual merge base (`call_depth > 0`), disabling `-Xours`/`-Xtheirs`, incrementing conflict
//!   marker size by `+2` per depth, using `Temporary merge branch 1` / `Temporary merge branch 2`
//!   inner labels, and setting the outer `diff3` base label to `merged common ancestors`.
//! - Every merged result tree (clean or conflicted `AUTO_MERGE` tree) is free of directory/file
//!   collisions and written to `Odb`; the accompanying `Index` carries exact stages `0`/`1`/`2`/`3`
//!   and displaced `<path>~<branch>` entries matching upstream Git 2.39.5.
//! - Low-level blob merging and upstream conflict formatting are delegated to `crate::conflict`.

mod rename;
mod worktree;

pub use worktree::{
    abort_merge, apply_merge_to_worktree, clear_merge_state, is_merge_in_progress,
    write_merge_state, MergeState,
};

use self::rename::{build_merge_work_plan, format_path_label, MergeEntry, MergeWorkPlan};
use crate::conflict::{
    displaced_path, format_auto_merging, format_automatic_merge_failed, format_binary_warning,
    format_distinct_types_conflict, format_file_directory_conflict, format_modify_delete_conflict,
    format_rename_delete_conflict, format_submodule_conflict, merge_blobs,
    resolve_blob_merge_attrs, BlobMergeOptions, ConflictKind, ConflictPath, ConflictStyle,
    MergeFavor, DEFAULT_CONFLICT_MARKER_SIZE,
};
use crate::error::{Error, Result};
use rgit_index_worktree::{EntryFlags, Index, IndexEntry, StatData};
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tree, TreeEntry};
use rgit_odb_pack::Odb;
use rgit_refs_config::AttributeStack;
use rgit_revwalk_diff::{independent, is_ancestor, merge_base_all, merge_bases_many, peel};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Canonical SHA-1 of the empty Git tree (`tree 0\0`).
const EMPTY_TREE_HEX: &str = "4b825dc642cb6eb9a060e54bf8d69288fbee4904";

/// Inner virtual merge-base label for side 1 (matches upstream Git `merge-ort.c`).
const VIRTUAL_OURS_LABEL: &str = "Temporary merge branch 1";

/// Inner virtual merge-base label for side 2 (matches upstream Git `merge-ort.c`).
const VIRTUAL_THEIRS_LABEL: &str = "Temporary merge branch 2";

/// Outer `diff3` base label when merging against a synthesized virtual merge base.
const MERGED_COMMON_ANCESTORS_LABEL: &str = "merged common ancestors";

/// Merge configuration.
#[derive(Clone, Debug)]
pub struct MergeOptions {
    /// Emit `diff3`-style conflict markers including the base (`conflict=diff3`).
    pub diff3: bool,
    /// Emit both `ours` and `theirs` labels in markers.
    pub marker_size: usize,
    /// Detect renames (`merge.renames`).
    pub detect_renames: bool,
    /// Rename similarity threshold.
    pub rename_threshold: u8,
    /// Allow merging unrelated histories (`--allow-unrelated-histories`).
    pub allow_unrelated: bool,
    /// Strategy name requested on the command line (`ort`, `recursive`, `resolve`, `ours`).
    pub strategy: String,
    /// `ours` strategy shortcut.
    pub favor_ours: bool,
    /// `theirs` strategy shortcut.
    pub favor_theirs: bool,
    /// Ignore whitespace when merging (`-Xignore-space-change`).
    pub ignore_whitespace: bool,
    /// Use the `ours`/`theirs` driver for attributes-driven merges.
    pub attribute_drivers: bool,
    /// Output label for the "ours" side in conflict markers.
    pub ours_label: String,
    /// Output label for the "theirs" side in conflict markers.
    pub theirs_label: String,
}

impl Default for MergeOptions {
    fn default() -> Self {
        MergeOptions {
            diff3: false,
            marker_size: DEFAULT_CONFLICT_MARKER_SIZE,
            detect_renames: true,
            rename_threshold: 50,
            allow_unrelated: false,
            strategy: "ort".to_string(),
            favor_ours: false,
            favor_theirs: false,
            ignore_whitespace: false,
            attribute_drivers: true,
            ours_label: "ours".to_string(),
            theirs_label: "theirs".to_string(),
        }
    }
}

/// Outcome classification of a merge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeStatus {
    /// The other side is already an ancestor: nothing to do.
    UpToDate,
    /// The other side is a descendant: fast-forward possible.
    FastForward,
    /// A real three-way merge produced a clean tree.
    Clean,
    /// A three-way merge produced conflicts.
    Conflicts,
    /// Histories are unrelated and `--allow-unrelated-histories` was not given.
    Unrelated,
}

/// Result of merging.
#[derive(Clone, Debug)]
pub struct MergeResult {
    /// Classification.
    pub status: MergeStatus,
    /// Resulting tree id, when a merge was performed.
    pub tree: Option<ObjectId>,
    /// Index reflecting the merge result (including conflict stages).
    pub index: Index,
    /// Conflicted paths (empty for a clean merge).
    pub conflicts: Vec<ConflictPath>,
    /// Messages to print (in order), matching upstream wording.
    pub messages: Vec<String>,
}

// ---------------------------------------------------------------------------
// Internal representations
// ---------------------------------------------------------------------------

/// A single non-tree leaf entry inside a flattened Git tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TreeLeaf {
    pub(super) mode: FileMode,
    pub(super) oid: ObjectId,
}

impl TreeLeaf {
    #[inline]
    pub(super) fn as_stage_tuple(self) -> (ObjectId, u32) {
        (self.oid, self.mode.to_octal())
    }
}

/// Broad file-type category used for distinct-type detection (`100644`/`100755` share `Regular`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FileType {
    Regular,
    Symlink,
    Gitlink,
}

#[inline]
pub(super) fn file_type(mode: FileMode) -> FileType {
    match mode {
        FileMode::Regular | FileMode::Executable => FileType::Regular,
        FileMode::Symlink => FileType::Symlink,
        FileMode::Gitlink => FileType::Gitlink,
        FileMode::Tree => unreachable!("flattened trees contain only leaf entries"),
    }
}

/// Which side contributed a file (used for D/F displacement and modify/delete attribution).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MergeSideTag {
    Ours,
    Theirs,
}

/// Result of merging two regular/executable blobs (`100644`/`100755`) via `merge_blobs`.
#[derive(Clone, Copy, Debug)]
pub(super) struct RegularMergeOutcome {
    pub(super) result_leaf: TreeLeaf,
    pub(super) clean: bool,
    pub(super) binary: bool,
    pub(super) ran_blob_merge: bool,
}

/// Context carried through recursive virtual merge-base synthesis.
#[derive(Clone, Debug)]
pub(super) struct MergeContext {
    pub(super) call_depth: usize,
    pub(super) ours_label: String,
    pub(super) theirs_label: String,
    pub(super) base_label: String,
}

impl MergeContext {
    fn outer(options: &MergeOptions, base_label: String) -> Self {
        MergeContext {
            call_depth: 0,
            ours_label: options.ours_label.clone(),
            theirs_label: options.theirs_label.clone(),
            base_label,
        }
    }

    fn inner(call_depth: usize, base_label: String) -> Self {
        MergeContext {
            call_depth,
            ours_label: VIRTUAL_OURS_LABEL.to_string(),
            theirs_label: VIRTUAL_THEIRS_LABEL.to_string(),
            base_label,
        }
    }

    #[inline]
    pub(super) fn is_virtual(&self) -> bool {
        self.call_depth > 0
    }

    #[inline]
    pub(super) fn label_for(&self, side: MergeSideTag) -> &str {
        match side {
            MergeSideTag::Ours => &self.ours_label,
            MergeSideTag::Theirs => &self.theirs_label,
        }
    }

    #[inline]
    pub(super) fn other_label_for(&self, side: MergeSideTag) -> &str {
        match side {
            MergeSideTag::Ours => &self.theirs_label,
            MergeSideTag::Theirs => &self.ours_label,
        }
    }
}

/// Represents either a real commit or an in-memory virtual merge base during recursive folding.
#[derive(Clone, Debug)]
struct MergeSide {
    tree: ObjectId,
    /// Real commit tips whose ancestor union equals this side's ancestor set.
    tips: Vec<ObjectId>,
    /// Label used when this side acts as a `diff3` merge base.
    base_label: String,
}

impl MergeSide {
    fn from_commit(odb: &Odb, id: &ObjectId) -> Result<(ObjectId, Self)> {
        let (cid, commit) = peel_to_commit(odb, id)?;
        let side = MergeSide {
            tree: *commit.tree(),
            tips: vec![cid],
            base_label: short_oid(&cid),
        };
        Ok((cid, side))
    }
}

/// Placement strategy for a distinct-types (`TypeChange`) conflict, matching Git 2.39.5
/// `merge-ort`:
/// - When one side is `Regular` and the other is non-regular (`Symlink`/`Gitlink`), the
///   non-regular side stays at `<path>` and the `Regular` side is displaced to `<path>~<branch>`.
/// - When neither side is `Regular` (`Symlink` vs `Gitlink`), both sides are displaced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TypeChangeLayout {
    KeepOursDisplaceTheirs,
    KeepTheirsDisplaceOurs,
    DisplaceBoth,
}

/// Formats `CONFLICT (distinct types): <path> had different types on each side; renamed both of them so each can be recorded somewhere.`
fn format_distinct_types_both_conflict(path: &[u8]) -> String {
    format!(
        "CONFLICT (distinct types): {} had different types on each side; renamed both of them so each can be recorded somewhere.",
        String::from_utf8_lossy(path)
    )
}

/// Outcome of resolving a single path prior to Directory/File collision resolution.
#[derive(Clone, Debug)]
enum PathResolution {
    /// Path does not exist in the merged result.
    Deleted,
    /// Path merged cleanly at `leaf`.
    Clean {
        leaf: TreeLeaf,
        /// Present when only one side introduced/renamed this file (used if a D/F collision occurs).
        single_side: Option<MergeSideTag>,
        /// True when a 3-way blob merge ran (emits `Auto-merging <final_path>`).
        ran_blob_merge: bool,
    },
    /// Content or binary conflict (stages 1/2/3).
    ContentConflict {
        result_leaf: TreeLeaf,
        base: Option<TreeLeaf>,
        ours: TreeLeaf,
        theirs: TreeLeaf,
        ran_blob_merge: bool,
        binary_conflict: bool,
        rename_paths: Option<(Vec<u8>, Vec<u8>, Vec<u8>)>,
        df_side: Option<MergeSideTag>,
    },
    /// Add/Add conflict (stages 2/3, no stage 1), including mode-only Add/Add conflicts.
    AddAddConflict {
        result_leaf: TreeLeaf,
        ours: TreeLeaf,
        theirs: TreeLeaf,
        ran_blob_merge: bool,
        binary_conflict: bool,
    },
    /// Modify/Delete conflict (stage 1 + stage 2 or 3).
    ModifyDeleteConflict {
        base: TreeLeaf,
        kept_leaf: TreeLeaf,
        kept_side: MergeSideTag,
    },
    /// Rename/Delete conflict (stage 1 + stage 2 or 3 at renamed destination, plus optional
    /// modify/delete notice when content/mode was also modified).
    RenameDeleteConflict {
        old_path: Vec<u8>,
        base: TreeLeaf,
        kept_leaf: TreeLeaf,
        kept_side: MergeSideTag,
    },
    /// Standalone destination of a 1-to-2 `Rename/Rename` conflict (stage 2 or 3, no stage 1).
    RenameRenameDest {
        side: MergeSideTag,
        leaf: TreeLeaf,
    },
    /// Distinct file types (e.g., regular file vs symlink, gitlink vs file, symlink vs gitlink).
    TypeChangeConflict {
        base: Option<TreeLeaf>,
        ours: TreeLeaf,
        theirs: TreeLeaf,
        layout: TypeChangeLayout,
    },
    /// Submodule (`160000`) conflict (stages 1/2/3).
    SubmoduleConflict {
        base: Option<TreeLeaf>,
        ours: TreeLeaf,
        theirs: TreeLeaf,
    },
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Computes merge bases for `a` and `b`, returning all lowest common ancestors (multiple entries
/// indicate a criss-cross history; empty indicates unrelated histories).
pub fn find_merge_bases(odb: &Odb, a: &ObjectId, b: &ObjectId) -> Result<Vec<ObjectId>> {
    Ok(merge_base_all(odb, a, b)?)
}

/// Merges two trees with an explicit base (`None` base means "empty tree").
pub fn merge_trees(
    odb: &Odb,
    base: Option<&ObjectId>,
    ours: &ObjectId,
    theirs: &ObjectId,
    options: &MergeOptions,
) -> Result<MergeResult> {
    validate_strategy(&options.strategy)?;

    if options.strategy == "ours" {
        let leaves = flatten_tree(odb, ours)?;
        return Ok(MergeResult {
            status: MergeStatus::Clean,
            tree: Some(*ours),
            index: index_from_leaves(&leaves),
            conflicts: Vec::new(),
            messages: vec!["Merge made by the 'ours' strategy.".to_string()],
        });
    }
    if options.strategy == "theirs" {
        let leaves = flatten_tree(odb, theirs)?;
        return Ok(MergeResult {
            status: MergeStatus::Clean,
            tree: Some(*theirs),
            index: index_from_leaves(&leaves),
            conflicts: Vec::new(),
            messages: vec!["Merge made by the 'theirs' strategy.".to_string()],
        });
    }

    let base_label = base.map(short_oid).unwrap_or_default();
    let ctx = MergeContext::outer(options, base_label);
    merge_trees_internal(odb, base, ours, theirs, options, &ctx)
}

/// Merges two commits, computing bases (synthesizing recursive virtual merge bases on criss-cross
/// histories), detecting up-to-date/fast-forward/unrelated cases, and building the result tree and
/// index.
pub fn merge_commits(
    odb: &Odb,
    ours: &ObjectId,
    theirs: &ObjectId,
    options: &MergeOptions,
) -> Result<MergeResult> {
    validate_strategy(&options.strategy)?;

    let (ours_cid, ours_side) = MergeSide::from_commit(odb, ours)?;
    let (theirs_cid, theirs_side) = MergeSide::from_commit(odb, theirs)?;

    // Identical commits are immediately up to date.
    if ours_cid == theirs_cid {
        let leaves = flatten_tree(odb, &ours_side.tree)?;
        return Ok(MergeResult {
            status: MergeStatus::UpToDate,
            tree: Some(ours_side.tree),
            index: index_from_leaves(&leaves),
            conflicts: Vec::new(),
            messages: vec!["Already up to date.".to_string()],
        });
    }

    let bases = find_merge_bases(odb, &ours_cid, &theirs_cid)?;

    // `theirs` is already an ancestor of `ours` -> UpToDate.
    if bases.len() == 1 && bases[0] == theirs_cid {
        let leaves = flatten_tree(odb, &ours_side.tree)?;
        return Ok(MergeResult {
            status: MergeStatus::UpToDate,
            tree: Some(ours_side.tree),
            index: index_from_leaves(&leaves),
            conflicts: Vec::new(),
            messages: vec!["Already up to date.".to_string()],
        });
    }

    // Unrelated histories guard (unless `--allow-unrelated-histories`).
    if bases.is_empty() && !options.allow_unrelated {
        return Ok(MergeResult {
            status: MergeStatus::Unrelated,
            tree: None,
            index: Index::new(),
            conflicts: Vec::new(),
            messages: vec!["refusing to merge unrelated histories".to_string()],
        });
    }

    // `-s ours` / `-s theirs` short-circuit before fast-forward.
    if options.strategy == "ours" {
        let leaves = flatten_tree(odb, &ours_side.tree)?;
        return Ok(MergeResult {
            status: MergeStatus::Clean,
            tree: Some(ours_side.tree),
            index: index_from_leaves(&leaves),
            conflicts: Vec::new(),
            messages: vec!["Merge made by the 'ours' strategy.".to_string()],
        });
    }
    if options.strategy == "theirs" {
        let leaves = flatten_tree(odb, &theirs_side.tree)?;
        return Ok(MergeResult {
            status: MergeStatus::Clean,
            tree: Some(theirs_side.tree),
            index: index_from_leaves(&leaves),
            conflicts: Vec::new(),
            messages: vec!["Merge made by the 'theirs' strategy.".to_string()],
        });
    }

    // `ours` is an ancestor of `theirs` -> FastForward.
    if bases.len() == 1 && bases[0] == ours_cid {
        let leaves = flatten_tree(odb, &theirs_side.tree)?;
        return Ok(MergeResult {
            status: MergeStatus::FastForward,
            tree: Some(theirs_side.tree),
            index: index_from_leaves(&leaves),
            conflicts: Vec::new(),
            messages: vec!["Fast-forward".to_string()],
        });
    }

    let (base_tree, base_label) = resolve_base_for_merge(odb, bases, options, 0)?;
    let ctx = MergeContext::outer(options, base_label);
    merge_trees_internal(
        odb,
        base_tree.as_ref(),
        &ours_side.tree,
        &theirs_side.tree,
        options,
        &ctx,
    )
}

// ---------------------------------------------------------------------------
// Recursive virtual merge-base synthesis
// ---------------------------------------------------------------------------

fn validate_strategy(strategy: &str) -> Result<()> {
    match strategy {
        "" | "ort" | "recursive" | "resolve" | "ours" | "theirs" => Ok(()),
        other => Err(Error::Refused(format!("unknown merge strategy '{}'", other))),
    }
}

/// Resolves the merge base tree and `diff3` base label from a list of LCA commits.
///
/// When `bases.len() > 1` (and strategy is not `"resolve"`), folds the bases oldest-to-newest
/// using recursive `ort` tree merges at `call_depth + 1`.
fn resolve_base_for_merge(
    odb: &Odb,
    bases: Vec<ObjectId>,
    options: &MergeOptions,
    call_depth: usize,
) -> Result<(Option<ObjectId>, String)> {
    match bases.len() {
        0 => Ok((None, String::new())),
        1 => {
            let (_, side) = MergeSide::from_commit(odb, &bases[0])?;
            Ok((Some(side.tree), side.base_label))
        }
        _ => {
            if options.strategy == "resolve" && call_depth == 0 {
                let (_, side) = MergeSide::from_commit(odb, &bases[0])?;
                return Ok((Some(side.tree), side.base_label));
            }
            // Fold oldest-to-newest (matching upstream `reverse_commit_list` in `merge-ort.c`).
            let mut ordered = bases;
            ordered.reverse();
            let (_, mut acc) = MergeSide::from_commit(odb, &ordered[0])?;

            for next_id in &ordered[1..] {
                let (_, next_side) = MergeSide::from_commit(odb, next_id)?;
                let virtual_tree =
                    merge_sides_for_virtual_base(odb, &acc, &next_side, options, call_depth + 1)?;
                acc.tree = virtual_tree;
                acc.tips.push(*next_id);
                acc.base_label = MERGED_COMMON_ANCESTORS_LABEL.to_string();
            }

            Ok((Some(acc.tree), MERGED_COMMON_ANCESTORS_LABEL.to_string()))
        }
    }
}

/// Performs one recursive virtual merge-base merge at `call_depth >= 1`.
fn merge_sides_for_virtual_base(
    odb: &Odb,
    a: &MergeSide,
    b: &MergeSide,
    options: &MergeOptions,
    call_depth: usize,
) -> Result<ObjectId> {
    if a.tree == b.tree {
        return Ok(a.tree);
    }

    let inner_bases = find_bases_between_sides(odb, a, b)?;
    let (base_tree, base_label) = resolve_base_for_merge(odb, inner_bases, options, call_depth)?;
    let ctx = MergeContext::inner(call_depth, base_label);
    let result = merge_trees_internal(odb, base_tree.as_ref(), &a.tree, &b.tree, options, &ctx)?;
    result
        .tree
        .ok_or_else(|| Error::Other("virtual merge base produced no tree".to_string()))
}

/// Computes all best common ancestors between two [`MergeSide`]s (each carrying one or more commit
/// ancestry tips).
fn find_bases_between_sides(odb: &Odb, a: &MergeSide, b: &MergeSide) -> Result<Vec<ObjectId>> {
    if a.tips.is_empty() || b.tips.is_empty() {
        return Ok(Vec::new());
    }
    if b.tips.len() == 1 {
        return Ok(merge_bases_many(odb, &b.tips[0], &a.tips)?);
    }
    if a.tips.len() == 1 {
        return Ok(merge_bases_many(odb, &a.tips[0], &b.tips)?);
    }
    let mut combined = Vec::new();
    for tip in &b.tips {
        combined.extend(merge_bases_many(odb, tip, &a.tips)?);
    }
    if combined.len() <= 1 {
        return Ok(combined);
    }
    Ok(independent(odb, &combined)?)
}

// ---------------------------------------------------------------------------
// Core three-way tree merge pipeline
// ---------------------------------------------------------------------------

fn merge_trees_internal(
    odb: &Odb,
    base: Option<&ObjectId>,
    ours: &ObjectId,
    theirs: &ObjectId,
    options: &MergeOptions,
    ctx: &MergeContext,
) -> Result<MergeResult> {
    // Trivial tree-level fast paths (no blob reads needed).
    if ours == theirs {
        let leaves = flatten_tree(odb, ours)?;
        return Ok(MergeResult {
            status: MergeStatus::Clean,
            tree: Some(*ours),
            index: index_from_leaves(&leaves),
            conflicts: Vec::new(),
            messages: Vec::new(),
        });
    }
    if base == Some(ours) {
        let leaves = flatten_tree(odb, theirs)?;
        return Ok(MergeResult {
            status: MergeStatus::Clean,
            tree: Some(*theirs),
            index: index_from_leaves(&leaves),
            conflicts: Vec::new(),
            messages: Vec::new(),
        });
    }
    if base == Some(theirs) {
        let leaves = flatten_tree(odb, ours)?;
        return Ok(MergeResult {
            status: MergeStatus::Clean,
            tree: Some(*ours),
            index: index_from_leaves(&leaves),
            conflicts: Vec::new(),
            messages: Vec::new(),
        });
    }

    // Phase 1: flatten all three trees.
    let base_leaves = match base {
        Some(id) => flatten_tree(odb, id)?,
        None => BTreeMap::new(),
    };
    let ours_leaves = flatten_tree(odb, ours)?;
    let theirs_leaves = flatten_tree(odb, theirs)?;

    // Phase 2: load `.gitattributes` from `ours` tree when enabled.
    let attrs = if options.attribute_drivers {
        load_attributes_from_tree(odb, &ours_leaves)?
    } else {
        AttributeStack::new()
    };

    // Phase 3: detect renames (when enabled) and build the unified rename-aware work plan.
    let plan = build_merge_work_plan(
        odb,
        &base_leaves,
        &ours_leaves,
        &theirs_leaves,
        options,
        ctx,
        &attrs,
    )?;

    // Phase 4: resolve each target path independently.
    let mut resolutions: BTreeMap<Vec<u8>, PathResolution> = BTreeMap::new();
    for (path, entry) in plan.entries {
        let res = resolve_merge_entry(odb, &path, entry, options, ctx, &attrs)?;
        if !matches!(res, PathResolution::Deleted) {
            resolutions.insert(path, res);
        }
    }

    // Phase 5: resolve Directory/File collisions and materialize result leaves, index, conflicts,
    // and upstream-formatted messages.
    let pre_plan = MergeWorkPlan {
        entries: BTreeMap::new(),
        pre_stage1: plan.pre_stage1,
        pre_conflicts: plan.pre_conflicts,
        path_messages: plan.path_messages,
        force_conflict_status: plan.force_conflict_status,
    };
    let (result_leaves, index, conflicts, mut messages) =
        materialize_resolutions(resolutions, pre_plan, ctx);

    let has_conflicts = !conflicts.is_empty() || plan.force_conflict_status;
    if has_conflicts && !ctx.is_virtual() {
        messages.push(format_automatic_merge_failed());
    }

    // Phase 6: write the merged tree (clean tree or conflicted `AUTO_MERGE` tree) to `Odb`.
    let tree_oid = write_tree_from_leaves(odb, &result_leaves)?;

    Ok(MergeResult {
        status: if has_conflicts {
            MergeStatus::Conflicts
        } else {
            MergeStatus::Clean
        },
        tree: Some(tree_oid),
        index,
        conflicts,
        messages,
    })
}

/// Resolves one prepared [`MergeEntry`] from the rename-aware work plan (non-D/F cases).
fn resolve_merge_entry(
    odb: &Odb,
    path: &[u8],
    entry: MergeEntry,
    options: &MergeOptions,
    ctx: &MergeContext,
    attrs: &AttributeStack,
) -> Result<PathResolution> {
    match entry {
        MergeEntry::RenameRenameDest { side, leaf } => {
            Ok(PathResolution::RenameRenameDest { side, leaf })
        }
        MergeEntry::RenameDelete {
            old_path,
            base,
            kept_leaf,
            kept_side,
        } => Ok(PathResolution::RenameDeleteConflict {
            old_path,
            base,
            kept_leaf,
            kept_side,
        }),
        MergeEntry::ForceModifyDelete {
            base,
            kept_leaf,
            kept_side,
        } => Ok(PathResolution::ModifyDeleteConflict {
            base,
            kept_leaf,
            kept_side,
        }),
        MergeEntry::Standard {
            base: b,
            ours: o,
            theirs: t,
            rename_paths,
            renamed_side,
        } => resolve_standard_entry(odb, path, b, o, t, rename_paths, renamed_side, options, ctx, attrs),
    }
}

/// Resolves a standard 3-way `(base, ours, theirs)` entry (including 1-sided renames, identical
/// 2-sided renames, and Add/Add or Rename/Add collisions).
#[allow(clippy::too_many_arguments)]
fn resolve_standard_entry(
    odb: &Odb,
    path: &[u8],
    b: Option<TreeLeaf>,
    o: Option<TreeLeaf>,
    t: Option<TreeLeaf>,
    rename_paths: Option<(Vec<u8>, Vec<u8>, Vec<u8>)>,
    renamed_side: Option<MergeSideTag>,
    options: &MergeOptions,
    ctx: &MergeContext,
    attrs: &AttributeStack,
) -> Result<PathResolution> {
    // Case 1: both deleted.
    if o.is_none() && t.is_none() {
        return Ok(PathResolution::Deleted);
    }

    // Case 2: identical on both sides (convergent or untouched).
    if o == t {
        return Ok(PathResolution::Clean {
            leaf: o.expect("both Some"),
            single_side: renamed_side,
            ran_blob_merge: false,
        });
    }

    // Case 3: ours unchanged from base -> take theirs.
    if b == o {
        return Ok(match t {
            Some(tl) => PathResolution::Clean {
                leaf: tl,
                single_side: renamed_side.or_else(|| {
                    if o.is_none() {
                        Some(MergeSideTag::Theirs)
                    } else {
                        None
                    }
                }),
                ran_blob_merge: false,
            },
            None => PathResolution::Deleted,
        });
    }

    // Case 4: theirs unchanged from base -> take ours.
    if b == t {
        return Ok(match o {
            Some(ol) => PathResolution::Clean {
                leaf: ol,
                single_side: renamed_side.or_else(|| {
                    if t.is_none() {
                        Some(MergeSideTag::Ours)
                    } else {
                        None
                    }
                }),
                ran_blob_merge: false,
            },
            None => PathResolution::Deleted,
        });
    }

    // Case 5: one side deleted, the other modified (base must be Some).
    match (o, t) {
        (Some(ol), None) => {
            let bl = b.expect("b must be Some when o!=b and t==None!=b");
            Ok(PathResolution::ModifyDeleteConflict {
                base: bl,
                kept_leaf: ol,
                kept_side: MergeSideTag::Ours,
            })
        }
        (None, Some(tl)) => {
            let bl = b.expect("b must be Some when t!=b and o==None!=b");
            Ok(PathResolution::ModifyDeleteConflict {
                base: bl,
                kept_leaf: tl,
                kept_side: MergeSideTag::Theirs,
            })
        }
        (None, None) => unreachable!(),
        (Some(ol), Some(tl)) => resolve_both_present(
            odb,
            path,
            b,
            ol,
            tl,
            rename_paths,
            renamed_side,
            options,
            ctx,
            attrs,
        ),
    }
}

/// Resolves a path present on both `ours` and `theirs` where `ol != tl`, `b != Some(ol)`, and
/// `b != Some(tl)`.
#[allow(clippy::too_many_arguments)]
fn resolve_both_present(
    odb: &Odb,
    path: &[u8],
    b: Option<TreeLeaf>,
    ol: TreeLeaf,
    tl: TreeLeaf,
    rename_paths: Option<(Vec<u8>, Vec<u8>, Vec<u8>)>,
    renamed_side: Option<MergeSideTag>,
    options: &MergeOptions,
    ctx: &MergeContext,
    attrs: &AttributeStack,
) -> Result<PathResolution> {
    let o_type = file_type(ol.mode);
    let t_type = file_type(tl.mode);

    // Subcase 6a: distinct types (file vs symlink, gitlink vs file, symlink vs gitlink).
    if o_type != t_type {
        let layout = match (o_type, t_type) {
            (FileType::Regular, _) => TypeChangeLayout::KeepTheirsDisplaceOurs,
            (_, FileType::Regular) => TypeChangeLayout::KeepOursDisplaceTheirs,
            _ => TypeChangeLayout::DisplaceBoth,
        };
        return Ok(PathResolution::TypeChangeConflict {
            base: b,
            ours: ol,
            theirs: tl,
            layout,
        });
    }

    // Subcase 6b: submodule gitlink (`160000`).
    if o_type == FileType::Gitlink {
        return resolve_submodule(odb, b, ol, tl, renamed_side);
    }

    // Subcase 6c: symlink (`120000`).
    if o_type == FileType::Symlink {
        if ctx.is_virtual() {
            return Ok(match b {
                Some(bl) => PathResolution::ContentConflict {
                    result_leaf: bl,
                    base: Some(bl),
                    ours: ol,
                    theirs: tl,
                    ran_blob_merge: false,
                    binary_conflict: false,
                    rename_paths: None,
                    df_side: renamed_side,
                },
                None => PathResolution::Deleted,
            });
        }
        if options.favor_ours {
            return Ok(PathResolution::Clean {
                leaf: ol,
                single_side: renamed_side,
                ran_blob_merge: false,
            });
        }
        if options.favor_theirs {
            return Ok(PathResolution::Clean {
                leaf: tl,
                single_side: renamed_side,
                ran_blob_merge: false,
            });
        }
        return Ok(match b {
            Some(_) => PathResolution::ContentConflict {
                result_leaf: ol,
                base: b,
                ours: ol,
                theirs: tl,
                ran_blob_merge: false,
                binary_conflict: false,
                rename_paths: None,
                df_side: renamed_side,
            },
            None => PathResolution::AddAddConflict {
                result_leaf: ol,
                ours: ol,
                theirs: tl,
                ran_blob_merge: false,
                binary_conflict: false,
            },
        });
    }

    // Subcase 6d: both regular/executable files (`100644` / `100755`).
    let label_paths_ref = rename_paths
        .as_ref()
        .map(|(op, bp, tp)| (op.as_slice(), bp.as_slice(), tp.as_slice()));
    let outcome = merge_regular_leaf_pair(
        odb,
        path,
        b,
        ol,
        tl,
        options,
        ctx,
        attrs,
        label_paths_ref,
        0,
    )?;

    if outcome.clean {
        Ok(PathResolution::Clean {
            leaf: outcome.result_leaf,
            single_side: renamed_side,
            ran_blob_merge: outcome.ran_blob_merge,
        })
    } else if b.is_none() {
        Ok(PathResolution::AddAddConflict {
            result_leaf: outcome.result_leaf,
            ours: ol,
            theirs: tl,
            ran_blob_merge: outcome.ran_blob_merge,
            binary_conflict: outcome.binary,
        })
    } else {
        Ok(PathResolution::ContentConflict {
            result_leaf: outcome.result_leaf,
            base: b,
            ours: ol,
            theirs: tl,
            ran_blob_merge: outcome.ran_blob_merge,
            binary_conflict: outcome.binary,
            rename_paths,
            df_side: renamed_side,
        })
    }
}

/// Resolves a `160000` gitlink entry (fast-forward if commits exist in `odb`, else conflict).
fn resolve_submodule(
    odb: &Odb,
    b: Option<TreeLeaf>,
    ol: TreeLeaf,
    tl: TreeLeaf,
    renamed_side: Option<MergeSideTag>,
) -> Result<PathResolution> {
    if commit_exists_in_odb(odb, &ol.oid)? && commit_exists_in_odb(odb, &tl.oid)? {
        if is_ancestor(odb, &ol.oid, &tl.oid)? {
            let base_ok = match b {
                None => true,
                Some(bl) if bl.oid == ol.oid => true,
                Some(bl) => {
                    !commit_exists_in_odb(odb, &bl.oid)? || is_ancestor(odb, &bl.oid, &ol.oid)?
                }
            };
            if base_ok {
                return Ok(PathResolution::Clean {
                    leaf: tl,
                    single_side: renamed_side,
                    ran_blob_merge: false,
                });
            }
        } else if is_ancestor(odb, &tl.oid, &ol.oid)? {
            let base_ok = match b {
                None => true,
                Some(bl) if bl.oid == tl.oid => true,
                Some(bl) => {
                    !commit_exists_in_odb(odb, &bl.oid)? || is_ancestor(odb, &bl.oid, &tl.oid)?
                }
            };
            if base_ok {
                return Ok(PathResolution::Clean {
                    leaf: ol,
                    single_side: renamed_side,
                    ran_blob_merge: false,
                });
            }
        }
    }

    Ok(PathResolution::SubmoduleConflict {
        base: b,
        ours: ol,
        theirs: tl,
    })
}

/// Merges two regular/executable files (`100644`/`100755`), resolving both executable mode and
/// blob content via `crate::conflict::merge_blobs`.
///
/// Shared between standard per-path resolution and rename pre-merges (`merge/rename.rs`).
#[allow(clippy::too_many_arguments)]
pub(super) fn merge_regular_leaf_pair(
    odb: &Odb,
    attr_path: &[u8],
    b: Option<TreeLeaf>,
    ol: TreeLeaf,
    tl: TreeLeaf,
    options: &MergeOptions,
    ctx: &MergeContext,
    attrs: &AttributeStack,
    label_paths: Option<(&[u8], &[u8], &[u8])>,
    extra_marker_size: usize,
) -> Result<RegularMergeOutcome> {
    let base_reg_mode = b.and_then(|bl| {
        if file_type(bl.mode) == FileType::Regular {
            Some(bl.mode)
        } else {
            None
        }
    });

    let (merged_mode, mode_conflict) = if ol.mode == tl.mode {
        (ol.mode, false)
    } else if base_reg_mode == Some(ol.mode) {
        (tl.mode, false)
    } else if base_reg_mode == Some(tl.mode) {
        (ol.mode, false)
    } else {
        (ol.mode, true)
    };

    // Content identical, only mode differed.
    if ol.oid == tl.oid {
        return Ok(RegularMergeOutcome {
            result_leaf: TreeLeaf {
                mode: merged_mode,
                oid: ol.oid,
            },
            clean: !mode_conflict,
            binary: false,
            ran_blob_merge: false,
        });
    }

    // One side changed only mode and the other changed only content.
    if let Some(bl) = b {
        if file_type(bl.mode) == FileType::Regular {
            if bl.oid == ol.oid && !mode_conflict {
                return Ok(RegularMergeOutcome {
                    result_leaf: TreeLeaf {
                        mode: merged_mode,
                        oid: tl.oid,
                    },
                    clean: true,
                    binary: false,
                    ran_blob_merge: false,
                });
            }
            if bl.oid == tl.oid && !mode_conflict {
                return Ok(RegularMergeOutcome {
                    result_leaf: TreeLeaf {
                        mode: merged_mode,
                        oid: ol.oid,
                    },
                    clean: true,
                    binary: false,
                    ran_blob_merge: false,
                });
            }
        }
    }

    // Both sides changed content (or Add/Add with differing content) -> 3-way blob merge.
    let base_bytes = match b {
        Some(bl) if file_type(bl.mode) == FileType::Regular => read_blob_bytes(odb, &bl.oid)?,
        _ => Vec::new(),
    };
    let ours_bytes = read_blob_bytes(odb, &ol.oid)?;
    let theirs_bytes = read_blob_bytes(odb, &tl.oid)?;

    let blob_opts = build_blob_merge_options(
        attr_path,
        options,
        ctx,
        attrs,
        label_paths,
        extra_marker_size,
    );
    let merged = merge_blobs(&base_bytes, &ours_bytes, &theirs_bytes, &blob_opts)?;

    // During recursive virtual merge-base synthesis (`call_depth > 0`), Git's `ll_binary_merge`
    // retains the base blob (`orig`) rather than `ours` on a binary conflict so an outer branch
    // matching `ours` does not silently compare equal to the virtual base.
    if ctx.is_virtual() && merged.binary && !merged.is_clean() {
        let oid = match b {
            Some(bl) if file_type(bl.mode) == FileType::Regular => bl.oid,
            _ => odb.write(ObjectKind::Blob, &[])?,
        };
        return Ok(RegularMergeOutcome {
            result_leaf: TreeLeaf {
                mode: merged_mode,
                oid,
            },
            clean: false,
            binary: true,
            ran_blob_merge: true,
        });
    }

    let merged_oid = if merged.content == ours_bytes {
        ol.oid
    } else if merged.content == theirs_bytes {
        tl.oid
    } else {
        odb.write(ObjectKind::Blob, &merged.content)?
    };

    Ok(RegularMergeOutcome {
        result_leaf: TreeLeaf {
            mode: merged_mode,
            oid: merged_oid,
        },
        clean: merged.is_clean() && !mode_conflict,
        binary: merged.binary,
        ran_blob_merge: true,
    })
}

fn build_blob_merge_options(
    path: &[u8],
    options: &MergeOptions,
    ctx: &MergeContext,
    attrs: &AttributeStack,
    label_paths: Option<(&[u8], &[u8], &[u8])>,
    extra_marker_size: usize,
) -> BlobMergeOptions {
    let base_marker_size = if options.marker_size == 0 {
        DEFAULT_CONFLICT_MARKER_SIZE
    } else {
        options.marker_size
    };

    let favor = if ctx.is_virtual() {
        // Never apply `-Xours`/`-Xtheirs` when synthesizing virtual merge bases.
        MergeFavor::None
    } else if options.favor_ours {
        MergeFavor::Ours
    } else if options.favor_theirs {
        MergeFavor::Theirs
    } else {
        MergeFavor::None
    };

    let (ours_label, base_label, theirs_label) = match label_paths {
        Some((op, bp, tp)) => (
            format_path_label(&ctx.ours_label, op),
            format_path_label(&ctx.base_label, bp),
            format_path_label(&ctx.theirs_label, tp),
        ),
        None => (
            ctx.ours_label.clone(),
            ctx.base_label.clone(),
            ctx.theirs_label.clone(),
        ),
    };

    let mut blob_opts = BlobMergeOptions {
        style: if options.diff3 {
            ConflictStyle::Diff3
        } else {
            ConflictStyle::Merge
        },
        favor,
        marker_size: base_marker_size,
        ignore_space_change: options.ignore_whitespace,
        ..BlobMergeOptions::default()
    }
    .with_labels(ours_label, base_label, theirs_label);

    if options.attribute_drivers {
        let attr_cfg = resolve_blob_merge_attrs(attrs, path);
        blob_opts = blob_opts.with_attrs(attr_cfg);
    }

    // Increase conflict marker width by +2 per virtual merge-base recursion depth, plus any
    // caller-requested bump (e.g. +1 for 1-to-2 or rename-involved-in-collision pre-merges).
    let delta = extra_marker_size.saturating_add(2 * ctx.call_depth);
    if delta > 0 {
        blob_opts.marker_size = blob_opts.marker_size.saturating_add(delta);
    }

    blob_opts
}

// ---------------------------------------------------------------------------
// Phase 5: D/F collision detection & index/tree/message materialization
// ---------------------------------------------------------------------------

fn materialize_resolutions(
    resolutions: BTreeMap<Vec<u8>, PathResolution>,
    pre_plan: MergeWorkPlan,
    ctx: &MergeContext,
) -> (
    BTreeMap<Vec<u8>, TreeLeaf>,
    Index,
    Vec<ConflictPath>,
    Vec<String>,
) {
    // Collect every surviving file path and every directory prefix implied by surviving paths.
    let mut occupied_files: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut occupied_dirs: BTreeSet<Vec<u8>> = BTreeSet::new();
    for path in resolutions.keys() {
        occupied_files.insert(path.clone());
        insert_parent_dirs(path, &mut occupied_dirs);
    }

    let mut result_leaves: BTreeMap<Vec<u8>, TreeLeaf> = BTreeMap::new();
    let mut index = Index::new();
    let mut conflicts: Vec<ConflictPath> = pre_plan.pre_conflicts;
    let mut path_messages: BTreeMap<Vec<u8>, Vec<String>> = pre_plan.path_messages;

    for (old_path, base_leaf) in pre_plan.pre_stage1 {
        insert_stage(&mut index, &old_path, base_leaf, 1);
    }

    let push_msg = |map: &mut BTreeMap<Vec<u8>, Vec<String>>, key: &[u8], msg: String| {
        map.entry(key.to_vec()).or_default().push(msg);
    };

    for (path, res) in resolutions {
        let is_dir_blocked = occupied_dirs.contains(&path);
        match res {
            PathResolution::Deleted => {}

            PathResolution::Clean {
                leaf,
                single_side,
                ran_blob_merge,
            } => {
                if is_dir_blocked {
                    let side = single_side.unwrap_or(MergeSideTag::Ours);
                    let branch_label = ctx.label_for(side);
                    let disp = unique_displaced_path(
                        &path,
                        branch_label,
                        &mut occupied_files,
                        &mut occupied_dirs,
                    );
                    let (ours_opt, theirs_opt) = match side {
                        MergeSideTag::Ours => (Some(leaf.as_stage_tuple()), None),
                        MergeSideTag::Theirs => (None, Some(leaf.as_stage_tuple())),
                    };
                    let cp = ConflictPath::file_directory(
                        &path,
                        disp.clone(),
                        None,
                        ours_opt,
                        theirs_opt,
                        branch_label,
                    );
                    if !ctx.is_virtual() {
                        push_msg(&mut path_messages, &path, cp.message.clone());
                        if ran_blob_merge {
                            push_msg(&mut path_messages, &disp, format_auto_merging(&disp));
                        }
                    }
                    let stage = match side {
                        MergeSideTag::Ours => 2,
                        MergeSideTag::Theirs => 3,
                    };
                    insert_stage(&mut index, &disp, leaf, stage);
                    result_leaves.insert(disp, leaf);
                    conflicts.push(cp);
                } else {
                    if !ctx.is_virtual() && ran_blob_merge {
                        push_msg(&mut path_messages, &path, format_auto_merging(&path));
                    }
                    insert_stage(&mut index, &path, leaf, 0);
                    result_leaves.insert(path, leaf);
                }
            }

            PathResolution::ContentConflict {
                result_leaf,
                base,
                ours,
                theirs,
                ran_blob_merge,
                binary_conflict,
                rename_paths,
                df_side,
            } => {
                let target_path = if is_dir_blocked {
                    let side = df_side.unwrap_or(MergeSideTag::Ours);
                    let branch_label = ctx.label_for(side);
                    let disp = unique_displaced_path(
                        &path,
                        branch_label,
                        &mut occupied_files,
                        &mut occupied_dirs,
                    );
                    if !ctx.is_virtual() {
                        push_msg(
                            &mut path_messages,
                            &path,
                            format_file_directory_conflict(&path, branch_label, &disp),
                        );
                    }
                    disp
                } else {
                    path.clone()
                };

                if !ctx.is_virtual() && ran_blob_merge {
                    if binary_conflict {
                        let (o_lbl, t_lbl) = match &rename_paths {
                            Some((op, _, tp)) => (
                                format_path_label(&ctx.ours_label, op),
                                format_path_label(&ctx.theirs_label, tp),
                            ),
                            None => (ctx.ours_label.clone(), ctx.theirs_label.clone()),
                        };
                        push_msg(
                            &mut path_messages,
                            &target_path,
                            format_binary_warning(&target_path, &o_lbl, &t_lbl),
                        );
                    }
                    push_msg(
                        &mut path_messages,
                        &target_path,
                        format_auto_merging(&target_path),
                    );
                }
                let cp = ConflictPath::content(
                    target_path.clone(),
                    base.map(TreeLeaf::as_stage_tuple),
                    Some(ours.as_stage_tuple()),
                    Some(theirs.as_stage_tuple()),
                );
                if !ctx.is_virtual() {
                    push_msg(&mut path_messages, &target_path, cp.message.clone());
                }
                if let Some(bl) = base {
                    insert_stage(&mut index, &target_path, bl, 1);
                }
                insert_stage(&mut index, &target_path, ours, 2);
                insert_stage(&mut index, &target_path, theirs, 3);
                result_leaves.insert(target_path, result_leaf);
                conflicts.push(cp);
            }

            PathResolution::AddAddConflict {
                result_leaf,
                ours,
                theirs,
                ran_blob_merge,
                binary_conflict,
            } => {
                if !ctx.is_virtual() && ran_blob_merge {
                    if binary_conflict {
                        push_msg(
                            &mut path_messages,
                            &path,
                            format_binary_warning(&path, &ctx.ours_label, &ctx.theirs_label),
                        );
                    }
                    push_msg(&mut path_messages, &path, format_auto_merging(&path));
                }
                let cp = ConflictPath::add_add(
                    path.clone(),
                    ours.as_stage_tuple(),
                    theirs.as_stage_tuple(),
                );
                if !ctx.is_virtual() {
                    push_msg(&mut path_messages, &path, cp.message.clone());
                }
                insert_stage(&mut index, &path, ours, 2);
                insert_stage(&mut index, &path, theirs, 3);
                result_leaves.insert(path, result_leaf);
                conflicts.push(cp);
            }

            PathResolution::ModifyDeleteConflict {
                base,
                kept_leaf,
                kept_side,
            } => {
                let mod_branch = ctx.label_for(kept_side);
                let del_branch = ctx.other_label_for(kept_side);
                let (ours_opt, theirs_opt, kept_stage) = match kept_side {
                    MergeSideTag::Ours => (Some(kept_leaf.as_stage_tuple()), None, 2u8),
                    MergeSideTag::Theirs => (None, Some(kept_leaf.as_stage_tuple()), 3u8),
                };
                // During recursive virtual merge-base synthesis (`call_depth > 0`), retain `base`
                // rather than `kept_leaf` in the virtual base tree so an outer branch matching
                // `kept_leaf` does not compare equal to the virtual base and silently drop the
                // conflict.
                let tree_leaf = if ctx.is_virtual() { base } else { kept_leaf };

                if is_dir_blocked {
                    let disp = unique_displaced_path(
                        &path,
                        mod_branch,
                        &mut occupied_files,
                        &mut occupied_dirs,
                    );
                    let df_msg = format_file_directory_conflict(&path, mod_branch, &disp);
                    let md_msg = format_modify_delete_conflict(&disp, del_branch, mod_branch);
                    if !ctx.is_virtual() {
                        push_msg(&mut path_messages, &path, df_msg);
                        push_msg(&mut path_messages, &disp, md_msg);
                    }
                    insert_stage(&mut index, &disp, base, 1);
                    insert_stage(&mut index, &disp, kept_leaf, kept_stage);
                    result_leaves.insert(disp.clone(), tree_leaf);
                    conflicts.push(ConflictPath::file_directory(
                        &path,
                        disp,
                        Some(base.as_stage_tuple()),
                        ours_opt,
                        theirs_opt,
                        mod_branch,
                    ));
                } else {
                    let cp = ConflictPath::modify_delete(
                        path.clone(),
                        base.as_stage_tuple(),
                        ours_opt,
                        theirs_opt,
                        del_branch,
                        mod_branch,
                    );
                    if !ctx.is_virtual() {
                        push_msg(&mut path_messages, &path, cp.message.clone());
                    }
                    insert_stage(&mut index, &path, base, 1);
                    insert_stage(&mut index, &path, kept_leaf, kept_stage);
                    result_leaves.insert(path, tree_leaf);
                    conflicts.push(cp);
                }
            }

            PathResolution::RenameDeleteConflict {
                old_path,
                base,
                kept_leaf,
                kept_side,
            } => {
                let ren_branch = ctx.label_for(kept_side);
                let del_branch = ctx.other_label_for(kept_side);
                let (ours_opt, theirs_opt, kept_stage) = match kept_side {
                    MergeSideTag::Ours => (Some(kept_leaf.as_stage_tuple()), None, 2u8),
                    MergeSideTag::Theirs => (None, Some(kept_leaf.as_stage_tuple()), 3u8),
                };
                let was_modified = kept_leaf != base;
                let tree_leaf = if ctx.is_virtual() { base } else { kept_leaf };

                let rd_msg = format_rename_delete_conflict(&old_path, &path, ren_branch, del_branch);
                if !ctx.is_virtual() {
                    push_msg(&mut path_messages, &path, rd_msg);
                }

                if is_dir_blocked {
                    let disp = unique_displaced_path(
                        &path,
                        ren_branch,
                        &mut occupied_files,
                        &mut occupied_dirs,
                    );
                    if !ctx.is_virtual() {
                        push_msg(
                            &mut path_messages,
                            &path,
                            format_file_directory_conflict(&path, ren_branch, &disp),
                        );
                        if was_modified {
                            push_msg(
                                &mut path_messages,
                                &disp,
                                format_modify_delete_conflict(&disp, del_branch, ren_branch),
                            );
                        }
                    }
                    insert_stage(&mut index, &disp, base, 1);
                    insert_stage(&mut index, &disp, kept_leaf, kept_stage);
                    result_leaves.insert(disp.clone(), tree_leaf);
                    conflicts.push(ConflictPath::rename_delete(
                        &old_path,
                        disp,
                        base.as_stage_tuple(),
                        ours_opt,
                        theirs_opt,
                        ren_branch,
                        del_branch,
                    ));
                } else {
                    if !ctx.is_virtual() && was_modified {
                        push_msg(
                            &mut path_messages,
                            &path,
                            format_modify_delete_conflict(&path, del_branch, ren_branch),
                        );
                    }
                    insert_stage(&mut index, &path, base, 1);
                    insert_stage(&mut index, &path, kept_leaf, kept_stage);
                    result_leaves.insert(path.clone(), tree_leaf);
                    conflicts.push(ConflictPath::rename_delete(
                        &old_path,
                        path,
                        base.as_stage_tuple(),
                        ours_opt,
                        theirs_opt,
                        ren_branch,
                        del_branch,
                    ));
                }
            }

            PathResolution::RenameRenameDest { side, leaf } => {
                let stage = match side {
                    MergeSideTag::Ours => 2u8,
                    MergeSideTag::Theirs => 3u8,
                };
                if is_dir_blocked {
                    let branch_label = ctx.label_for(side);
                    let disp = unique_displaced_path(
                        &path,
                        branch_label,
                        &mut occupied_files,
                        &mut occupied_dirs,
                    );
                    let (ours_opt, theirs_opt) = match side {
                        MergeSideTag::Ours => (Some(leaf.as_stage_tuple()), None),
                        MergeSideTag::Theirs => (None, Some(leaf.as_stage_tuple())),
                    };
                    let cp = ConflictPath::file_directory(
                        &path,
                        disp.clone(),
                        None,
                        ours_opt,
                        theirs_opt,
                        branch_label,
                    );
                    if !ctx.is_virtual() {
                        push_msg(&mut path_messages, &path, cp.message.clone());
                    }
                    insert_stage(&mut index, &disp, leaf, stage);
                    result_leaves.insert(disp, leaf);
                    conflicts.push(cp);
                } else {
                    insert_stage(&mut index, &path, leaf, stage);
                    result_leaves.insert(path, leaf);
                }
            }

            PathResolution::TypeChangeConflict {
                base,
                ours,
                theirs,
                layout,
            } => {
                let ours_type = file_type(ours.mode);
                let theirs_type = file_type(theirs.mode);
                let base_type = base.map(|bl| file_type(bl.mode));

                if ctx.is_virtual() {
                    let msg = match layout {
                        TypeChangeLayout::DisplaceBoth => {
                            format_distinct_types_both_conflict(&path)
                        }
                        _ => format_distinct_types_conflict(&path),
                    };
                    let cp_base = base.and_then(|bl| {
                        let bt = file_type(bl.mode);
                        if bt == ours_type || bt == theirs_type {
                            Some(bl.as_stage_tuple())
                        } else {
                            None
                        }
                    });
                    let cp = ConflictPath::new(path.clone(), ConflictKind::TypeChange, msg)
                        .with_base(cp_base.map(|(id, _)| id), cp_base.map(|(_, m)| m))
                        .with_ours(Some(ours.oid), Some(ours.mode.to_octal()))
                        .with_theirs(Some(theirs.oid), Some(theirs.mode.to_octal()));
                    if let Some(bl) = base {
                        result_leaves.insert(path, bl);
                    }
                    conflicts.push(cp);
                    continue;
                }

                let (ours_path, theirs_path, msg) = match layout {
                    TypeChangeLayout::KeepOursDisplaceTheirs => {
                        let disp = unique_displaced_path(
                            &path,
                            &ctx.theirs_label,
                            &mut occupied_files,
                            &mut occupied_dirs,
                        );
                        (path.clone(), disp, format_distinct_types_conflict(&path))
                    }
                    TypeChangeLayout::KeepTheirsDisplaceOurs => {
                        let disp = unique_displaced_path(
                            &path,
                            &ctx.ours_label,
                            &mut occupied_files,
                            &mut occupied_dirs,
                        );
                        (disp, path.clone(), format_distinct_types_conflict(&path))
                    }
                    TypeChangeLayout::DisplaceBoth => {
                        let disp_ours = unique_displaced_path(
                            &path,
                            &ctx.ours_label,
                            &mut occupied_files,
                            &mut occupied_dirs,
                        );
                        let disp_theirs = unique_displaced_path(
                            &path,
                            &ctx.theirs_label,
                            &mut occupied_files,
                            &mut occupied_dirs,
                        );
                        (
                            disp_ours,
                            disp_theirs,
                            format_distinct_types_both_conflict(&path),
                        )
                    }
                };

                let cp_base = base.and_then(|bl| {
                    let bt = file_type(bl.mode);
                    if bt == ours_type || bt == theirs_type {
                        Some(bl.as_stage_tuple())
                    } else {
                        None
                    }
                });
                let cp = ConflictPath::new(path.clone(), ConflictKind::TypeChange, msg.clone())
                    .with_base(cp_base.map(|(id, _)| id), cp_base.map(|(_, m)| m))
                    .with_ours(Some(ours.oid), Some(ours.mode.to_octal()))
                    .with_theirs(Some(theirs.oid), Some(theirs.mode.to_octal()));

                push_msg(&mut path_messages, &path, msg);

                // Stage 1 (`base`) is placed ONLY alongside the side sharing `base`'s `FileType`.
                if let Some(bl) = base {
                    if base_type == Some(ours_type) {
                        insert_stage(&mut index, &ours_path, bl, 1);
                    } else if base_type == Some(theirs_type) {
                        insert_stage(&mut index, &theirs_path, bl, 1);
                    }
                }
                insert_stage(&mut index, &ours_path, ours, 2);
                insert_stage(&mut index, &theirs_path, theirs, 3);
                result_leaves.insert(ours_path, ours);
                result_leaves.insert(theirs_path, theirs);
                conflicts.push(cp);
            }

            PathResolution::SubmoduleConflict { base, ours, theirs } => {
                let cp = ConflictPath::submodule(
                    path.clone(),
                    base.map(|bl| bl.oid),
                    Some(ours.oid),
                    Some(theirs.oid),
                );
                if !ctx.is_virtual() {
                    push_msg(&mut path_messages, &path, format_submodule_conflict(&path));
                }
                if let Some(bl) = base {
                    insert_stage(&mut index, &path, bl, 1);
                }
                insert_stage(&mut index, &path, ours, 2);
                insert_stage(&mut index, &path, theirs, 3);
                if ctx.is_virtual() {
                    if let Some(bl) = base {
                        result_leaves.insert(path, bl);
                    }
                } else {
                    result_leaves.insert(path, ours);
                }
                conflicts.push(cp);
            }
        }
    }

    let messages: Vec<String> = if ctx.is_virtual() {
        Vec::new()
    } else {
        path_messages.into_values().flatten().collect()
    };

    (result_leaves, index, conflicts, messages)
}

fn insert_parent_dirs(path: &[u8], dirs: &mut BTreeSet<Vec<u8>>) {
    for (idx, &b) in path.iter().enumerate() {
        if b == b'/' && idx > 0 {
            dirs.insert(path[..idx].to_vec());
        }
    }
}

fn unique_displaced_path(
    path: &[u8],
    branch_label: &str,
    occupied_files: &mut BTreeSet<Vec<u8>>,
    occupied_dirs: &mut BTreeSet<Vec<u8>>,
) -> Vec<u8> {
    let first = displaced_path(path, branch_label, None);
    if !occupied_files.contains(&first) && !occupied_dirs.contains(&first) {
        occupied_files.insert(first.clone());
        insert_parent_dirs(&first, occupied_dirs);
        return first;
    }
    let mut idx = 0usize;
    loop {
        let cand = displaced_path(path, branch_label, Some(idx));
        if !occupied_files.contains(&cand) && !occupied_dirs.contains(&cand) {
            occupied_files.insert(cand.clone());
            insert_parent_dirs(&cand, occupied_dirs);
            return cand;
        }
        idx += 1;
    }
}

fn insert_stage(index: &mut Index, path: &[u8], leaf: TreeLeaf, stage: u8) {
    index.insert(IndexEntry::new(
        StatData::default(),
        leaf.mode.to_octal(),
        leaf.oid,
        stage,
        path.to_vec(),
        EntryFlags::new(),
    ));
}

pub(super) fn index_from_leaves(leaves: &BTreeMap<Vec<u8>, TreeLeaf>) -> Index {
    let mut index = Index::new();
    for (path, &leaf) in leaves {
        insert_stage(&mut index, path, leaf, 0);
    }
    index
}

// ---------------------------------------------------------------------------
// ODB, Tree, Commit, and `.gitattributes` helpers
// ---------------------------------------------------------------------------

fn short_oid(id: &ObjectId) -> String {
    id.to_hex()[..7].to_string()
}

pub(super) fn peel_to_commit(odb: &Odb, id: &ObjectId) -> Result<(ObjectId, Commit)> {
    let cid = peel(odb, id, ObjectKind::Commit)?
        .ok_or_else(|| Error::Other(format!("object {} is not a commit", id.to_hex())))?;
    let obj = odb
        .read(&cid)?
        .ok_or_else(|| Error::Other(format!("missing commit object {}", cid.to_hex())))?;
    if obj.kind() != ObjectKind::Commit {
        return Err(Error::Other(format!(
            "expected commit object, got {:?} for {}",
            obj.kind(),
            cid.to_hex()
        )));
    }
    let commit = Commit::parse(obj.data())?;
    Ok((cid, commit))
}

fn commit_exists_in_odb(odb: &Odb, id: &ObjectId) -> Result<bool> {
    if !odb.exists(id)? {
        return Ok(false);
    }
    match odb.read_header(id)? {
        Some((ObjectKind::Commit, _)) => Ok(true),
        _ => Ok(false),
    }
}

fn read_tree_object(odb: &Odb, id: &ObjectId) -> Result<Tree> {
    match odb.read(id)? {
        Some(obj) => {
            if obj.kind() != ObjectKind::Tree {
                return Err(Error::Other(format!(
                    "expected tree object, got {:?} for {}",
                    obj.kind(),
                    id.to_hex()
                )));
            }
            Ok(Tree::parse(obj.data())?)
        }
        None => {
            if id.to_hex() == EMPTY_TREE_HEX {
                Ok(Tree::new())
            } else {
                Err(Error::Other(format!("missing tree object {}", id.to_hex())))
            }
        }
    }
}

pub(super) fn read_blob_bytes(odb: &Odb, id: &ObjectId) -> Result<Vec<u8>> {
    let obj = odb
        .read(id)?
        .ok_or_else(|| Error::Other(format!("missing blob object {}", id.to_hex())))?;
    if obj.kind() != ObjectKind::Blob {
        return Err(Error::Other(format!(
            "expected blob object, got {:?} for {}",
            obj.kind(),
            id.to_hex()
        )));
    }
    Ok(obj.into_data())
}

pub(super) fn flatten_tree(odb: &Odb, tree_id: &ObjectId) -> Result<BTreeMap<Vec<u8>, TreeLeaf>> {
    let mut leaves = BTreeMap::new();
    let mut prefix = Vec::new();
    flatten_tree_rec(odb, tree_id, &mut prefix, &mut leaves)?;
    Ok(leaves)
}

fn flatten_tree_rec(
    odb: &Odb,
    tree_id: &ObjectId,
    prefix: &mut Vec<u8>,
    out: &mut BTreeMap<Vec<u8>, TreeLeaf>,
) -> Result<()> {
    let tree = read_tree_object(odb, tree_id)?;
    let base_len = prefix.len();
    for entry in tree.entries() {
        prefix.truncate(base_len);
        if base_len > 0 {
            prefix.push(b'/');
        }
        prefix.extend_from_slice(entry.name());
        if entry.mode().is_tree() {
            flatten_tree_rec(odb, entry.id(), prefix, out)?;
        } else {
            out.insert(
                prefix.clone(),
                TreeLeaf {
                    mode: entry.mode(),
                    oid: *entry.id(),
                },
            );
        }
    }
    prefix.truncate(base_len);
    Ok(())
}

/// Loads `.gitattributes` blobs from the `ours` tree into an [`AttributeStack`], ordering root
/// `.gitattributes` before nested directory `.gitattributes` files.
fn load_attributes_from_tree(
    odb: &Odb,
    ours_leaves: &BTreeMap<Vec<u8>, TreeLeaf>,
) -> Result<AttributeStack> {
    let mut attr_paths: Vec<(usize, &[u8], ObjectId)> = Vec::new();
    for (path, leaf) in ours_leaves {
        if file_type(leaf.mode) != FileType::Regular {
            continue;
        }
        let is_attr_file = path.as_slice() == b".gitattributes"
            || path.ends_with(b"/.gitattributes");
        if is_attr_file {
            let depth = path.iter().filter(|&&b| b == b'/').count();
            attr_paths.push((depth, path.as_slice(), leaf.oid));
        }
    }
    attr_paths.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));

    let mut stack = AttributeStack::new();
    for (_, path, oid) in attr_paths {
        let bytes = read_blob_bytes(odb, &oid)?;
        let text = String::from_utf8_lossy(&bytes);
        let dir = match path.iter().rposition(|&b| b == b'/') {
            Some(pos) => String::from_utf8_lossy(&path[..pos]).into_owned(),
            None => String::new(),
        };
        stack.add_rules(Path::new(&dir), &text);
    }
    Ok(stack)
}

#[derive(Default)]
struct TreeBuilderNode {
    files: Vec<(Vec<u8>, TreeLeaf)>,
    subdirs: BTreeMap<Vec<u8>, TreeBuilderNode>,
}

fn write_tree_from_leaves(odb: &Odb, leaves: &BTreeMap<Vec<u8>, TreeLeaf>) -> Result<ObjectId> {
    let mut root = TreeBuilderNode::default();
    for (path, &leaf) in leaves {
        let mut components = path.split(|&b| b == b'/').peekable();
        let mut node = &mut root;
        while let Some(comp) = components.next() {
            if components.peek().is_none() {
                node.files.push((comp.to_vec(), leaf));
            } else {
                node = node.subdirs.entry(comp.to_vec()).or_default();
            }
        }
    }
    write_tree_node(odb, &root)
}

fn write_tree_node(odb: &Odb, node: &TreeBuilderNode) -> Result<ObjectId> {
    let mut tree = Tree::new();
    for (name, leaf) in &node.files {
        tree.insert(TreeEntry::new(leaf.mode, name.clone(), leaf.oid));
    }
    for (dir_name, child) in &node.subdirs {
        let sub_oid = write_tree_node(odb, child)?;
        tree.insert(TreeEntry::new(FileMode::Tree, dir_name.clone(), sub_oid));
    }
    let bytes = tree.serialize();
    Ok(odb.write(ObjectKind::Tree, &bytes)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conflict::AUTOMATIC_MERGE_FAILED_MSG;
    use rgit_object::{Signature, Tag, Timestamp};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestRepo {
        root: PathBuf,
        odb: Odb,
        next_time: i64,
    }

    impl TestRepo {
        fn new(label: &str) -> Self {
            let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "rgit_merge_test_{}_{}_{}",
                label,
                std::process::id(),
                n
            ));
            let _ = std::fs::remove_dir_all(&root);
            let objects = root.join("objects");
            std::fs::create_dir_all(&objects).expect("create objects dir");
            let odb = Odb::open(&objects).expect("open odb");
            TestRepo {
                root,
                odb,
                next_time: 1_700_000_000,
            }
        }

        fn write_blob(&self, data: &[u8]) -> ObjectId {
            self.odb.write(ObjectKind::Blob, data).expect("write blob")
        }

        fn read_blob(&self, id: &ObjectId) -> Vec<u8> {
            read_blob_bytes(&self.odb, id).expect("read blob")
        }

        /// Builds a tree from `(path, mode, oid)` triples.
        fn write_tree_entries(&self, entries: &[(&str, FileMode, ObjectId)]) -> ObjectId {
            let mut leaves = BTreeMap::new();
            for &(path, mode, oid) in entries {
                leaves.insert(path.as_bytes().to_vec(), TreeLeaf { mode, oid });
            }
            write_tree_from_leaves(&self.odb, &leaves).expect("write tree")
        }

        /// Convenience helper for regular `100644` blobs.
        fn write_text_tree(&self, files: &[(&str, &[u8])]) -> ObjectId {
            let mut entries = Vec::with_capacity(files.len());
            for &(path, data) in files {
                entries.push((path, FileMode::Regular, self.write_blob(data)));
            }
            self.write_tree_entries(&entries)
        }

        fn write_commit(&mut self, tree: ObjectId, parents: Vec<ObjectId>, msg: &str) -> ObjectId {
            self.next_time += 60;
            let sig = Signature::new(
                "Tester",
                "tester@example.com",
                Timestamp::new(self.next_time, 0),
            );
            let commit = Commit::new(tree, parents, sig.clone(), sig, Vec::new(), msg);
            self.odb
                .write(ObjectKind::Commit, &commit.serialize())
                .expect("write commit")
        }

        fn write_tag(&mut self, target: ObjectId, name: &str) -> ObjectId {
            self.next_time += 10;
            let sig = Signature::new(
                "Tester",
                "tester@example.com",
                Timestamp::new(self.next_time, 0),
            );
            let tag = Tag::new(target, ObjectKind::Commit, name, Some(sig), "tag\n");
            self.odb
                .write(ObjectKind::Tag, &tag.serialize())
                .expect("write tag")
        }

        fn tree_file(&self, tree_id: &ObjectId, path: &str) -> Option<(FileMode, ObjectId)> {
            let leaves = flatten_tree(&self.odb, tree_id).expect("flatten");
            leaves.get(path.as_bytes()).map(|l| (l.mode, l.oid))
        }
    }

    impl Drop for TestRepo {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    fn stages_for(index: &Index, path: &str) -> Vec<(u8, u32, ObjectId)> {
        index
            .entries()
            .iter()
            .filter(|e| e.path() == path.as_bytes())
            .map(|e| (e.stage(), e.mode(), *e.id()))
            .collect()
    }

    fn opts_head_side() -> MergeOptions {
        MergeOptions {
            ours_label: "HEAD".to_string(),
            theirs_label: "side".to_string(),
            ..MergeOptions::default()
        }
    }

    #[test]
    fn default_strategy_is_ort() {
        let o = MergeOptions::default();
        assert_eq!(o.strategy, "ort");
        assert_eq!(o.marker_size, 7);
        assert!(o.detect_renames);
        assert!(!o.diff3);
    }

    #[test]
    fn clean_three_way_tree_and_commit_merge_matches_index_write_tree() {
        let mut repo = TestRepo::new("clean_3way");
        let base_t = repo.write_text_tree(&[
            ("a.txt", b"1\n2\n3\n4\n5\n"),
            ("keep.txt", b"same\n"),
            ("del_ours.txt", b"bye1\n"),
            ("del_theirs.txt", b"bye2\n"),
            ("chmod.sh", b"echo base\n"),
        ]);
        let ours_t = repo.write_tree_entries(&[
            ("a.txt", FileMode::Regular, repo.write_blob(b"1-ours\n2\n3\n4\n5\n")),
            ("keep.txt", FileMode::Regular, repo.write_blob(b"same\n")),
            ("del_theirs.txt", FileMode::Regular, repo.write_blob(b"bye2\n")),
            ("add_ours.txt", FileMode::Regular, repo.write_blob(b"added by ours\n")),
            ("chmod.sh", FileMode::Executable, repo.write_blob(b"echo base\n")),
        ]);
        let theirs_t = repo.write_tree_entries(&[
            ("a.txt", FileMode::Regular, repo.write_blob(b"1\n2\n3\n4\n5-theirs\n")),
            ("keep.txt", FileMode::Regular, repo.write_blob(b"same\n")),
            ("del_ours.txt", FileMode::Regular, repo.write_blob(b"bye1\n")),
            ("add_theirs.txt", FileMode::Regular, repo.write_blob(b"added by theirs\n")),
            ("chmod.sh", FileMode::Regular, repo.write_blob(b"echo theirs\n")),
        ]);

        let c_base = repo.write_commit(base_t, vec![], "base");
        let c_ours = repo.write_commit(ours_t, vec![c_base], "ours");
        let c_theirs = repo.write_commit(theirs_t, vec![c_base], "theirs");

        assert_eq!(
            find_merge_bases(&repo.odb, &c_ours, &c_theirs).unwrap(),
            vec![c_base]
        );

        let res = merge_commits(&repo.odb, &c_ours, &c_theirs, &opts_head_side()).unwrap();
        assert_eq!(res.status, MergeStatus::Clean);
        assert!(res.conflicts.is_empty());
        assert!(!res.index.has_conflicts());
        assert_eq!(res.messages, vec!["Auto-merging a.txt"]);

        let tree_id = res.tree.expect("clean tree");
        let idx_tree = res.index.write_tree(&repo.odb).unwrap();
        assert_eq!(tree_id, idx_tree, "written tree must equal index.write_tree");

        let (m, oid) = repo.tree_file(&tree_id, "a.txt").unwrap();
        assert_eq!(m, FileMode::Regular);
        assert_eq!(repo.read_blob(&oid), b"1-ours\n2\n3\n4\n5-theirs\n");
        assert!(repo.tree_file(&tree_id, "del_ours.txt").is_none());
        assert!(repo.tree_file(&tree_id, "del_theirs.txt").is_none());
        assert!(repo.tree_file(&tree_id, "add_ours.txt").is_some());
        assert!(repo.tree_file(&tree_id, "add_theirs.txt").is_some());

        // Mode-only change on ours + content-only change on theirs merge cleanly.
        let (cm, coid) = repo.tree_file(&tree_id, "chmod.sh").unwrap();
        assert_eq!(cm, FileMode::Executable);
        assert_eq!(repo.read_blob(&coid), b"echo theirs\n");
    }

    #[test]
    fn fast_forward_up_to_date_unrelated_and_tag_peeling() {
        let mut repo = TestRepo::new("ff_uptodate_unrel");
        let t1 = repo.write_text_tree(&[("f.txt", b"v1\n")]);
        let t2 = repo.write_text_tree(&[("f.txt", b"v2\n")]);
        let t_other = repo.write_text_tree(&[("g.txt", b"other\n")]);

        let c1 = repo.write_commit(t1, vec![], "c1");
        let c2 = repo.write_commit(t2, vec![c1], "c2");
        let c_unrel = repo.write_commit(t_other, vec![], "unrelated");
        let tag_c2 = repo.write_tag(c2, "v2");

        // Up-to-date: identical commit & ancestor.
        let r_same = merge_commits(&repo.odb, &c2, &c2, &opts_head_side()).unwrap();
        assert_eq!(r_same.status, MergeStatus::UpToDate);
        assert_eq!(r_same.tree, Some(t2));
        assert_eq!(r_same.messages, vec!["Already up to date."]);

        let r_anc = merge_commits(&repo.odb, &c2, &c1, &opts_head_side()).unwrap();
        assert_eq!(r_anc.status, MergeStatus::UpToDate);
        assert_eq!(r_anc.tree, Some(t2));

        // Fast-forward (also peeling annotated tag).
        let r_ff = merge_commits(&repo.odb, &c1, &tag_c2, &opts_head_side()).unwrap();
        assert_eq!(r_ff.status, MergeStatus::FastForward);
        assert_eq!(r_ff.tree, Some(t2));
        assert_eq!(stages_for(&r_ff.index, "f.txt").len(), 1);
        assert_eq!(stages_for(&r_ff.index, "f.txt")[0].0, 0);

        // Unrelated histories refused by default.
        let r_unrel = merge_commits(&repo.odb, &c1, &c_unrel, &opts_head_side()).unwrap();
        assert_eq!(r_unrel.status, MergeStatus::Unrelated);
        assert!(r_unrel.tree.is_none());

        // Allowed with allow_unrelated = true.
        let mut opts = opts_head_side();
        opts.allow_unrelated = true;
        let r_allow = merge_commits(&repo.odb, &c1, &c_unrel, &opts).unwrap();
        assert_eq!(r_allow.status, MergeStatus::Clean);
        let tree = r_allow.tree.unwrap();
        assert!(repo.tree_file(&tree, "f.txt").is_some());
        assert!(repo.tree_file(&tree, "g.txt").is_some());
    }

    #[test]
    fn ours_theirs_strategies_and_favor_options() {
        let mut repo = TestRepo::new("strategies");
        let base_t = repo.write_text_tree(&[("f.txt", b"base\n")]);
        let ours_t = repo.write_text_tree(&[("f.txt", b"ours\n"), ("o.txt", b"o\n")]);
        let theirs_t = repo.write_text_tree(&[("f.txt", b"theirs\n"), ("t.txt", b"t\n")]);

        let c_base = repo.write_commit(base_t, vec![], "base");
        let c_ours = repo.write_commit(ours_t, vec![c_base], "ours");
        let c_theirs = repo.write_commit(theirs_t, vec![c_base], "theirs");

        // `-s ours` keeps entire ours tree (even ignoring non-conflicting t.txt).
        let mut o_ours = opts_head_side();
        o_ours.strategy = "ours".to_string();
        let r_ours = merge_commits(&repo.odb, &c_ours, &c_theirs, &o_ours).unwrap();
        assert_eq!(r_ours.status, MergeStatus::Clean);
        assert_eq!(r_ours.tree, Some(ours_t));
        assert!(repo.tree_file(&r_ours.tree.unwrap(), "t.txt").is_none());

        // `-s ours` also does NOT fast-forward when ours is ancestor of theirs.
        let c_child = repo.write_commit(theirs_t, vec![c_ours], "child");
        let r_ours_ff = merge_commits(&repo.odb, &c_ours, &c_child, &o_ours).unwrap();
        assert_eq!(r_ours_ff.status, MergeStatus::Clean);
        assert_eq!(r_ours_ff.tree, Some(ours_t));

        // `-s theirs` keeps entire theirs tree.
        let mut o_theirs = opts_head_side();
        o_theirs.strategy = "theirs".to_string();
        let r_theirs = merge_commits(&repo.odb, &c_ours, &c_theirs, &o_theirs).unwrap();
        assert_eq!(r_theirs.status, MergeStatus::Clean);
        assert_eq!(r_theirs.tree, Some(theirs_t));

        // `-Xours` merges both o.txt and t.txt, resolving f.txt in favor of ours.
        let mut x_ours = opts_head_side();
        x_ours.favor_ours = true;
        let r_xo = merge_commits(&repo.odb, &c_ours, &c_theirs, &x_ours).unwrap();
        assert_eq!(r_xo.status, MergeStatus::Clean);
        let t_xo = r_xo.tree.unwrap();
        assert!(repo.tree_file(&t_xo, "o.txt").is_some());
        assert!(repo.tree_file(&t_xo, "t.txt").is_some());
        assert_eq!(
            repo.read_blob(&repo.tree_file(&t_xo, "f.txt").unwrap().1),
            b"ours\n"
        );

        // `-Xtheirs` merges both o.txt and t.txt, resolving f.txt in favor of theirs.
        let mut x_theirs = opts_head_side();
        x_theirs.favor_theirs = true;
        let r_xt = merge_commits(&repo.odb, &c_ours, &c_theirs, &x_theirs).unwrap();
        assert_eq!(r_xt.status, MergeStatus::Clean);
        let t_xt = r_xt.tree.unwrap();
        assert!(repo.tree_file(&t_xt, "o.txt").is_some());
        assert!(repo.tree_file(&t_xt, "t.txt").is_some());
        assert_eq!(
            repo.read_blob(&repo.tree_file(&t_xt, "f.txt").unwrap().1),
            b"theirs\n"
        );
    }

    #[test]
    fn criss_cross_depth_1_virtual_base_markers_and_favor_disabled_inner() {
        let mut repo = TestRepo::new("crisscross_d1");
        let t_root = repo.write_text_tree(&[("f.txt", b"root\n")]);
        let t_b1 = repo.write_text_tree(&[("f.txt", b"b1\n")]);
        let t_b2 = repo.write_text_tree(&[("f.txt", b"b2\n")]);
        let t_m1 = repo.write_text_tree(&[("f.txt", b"m1\n")]);
        let t_m2 = repo.write_text_tree(&[("f.txt", b"m2\n")]);

        let c_root = repo.write_commit(t_root, vec![], "root");
        let c_b1 = repo.write_commit(t_b1, vec![c_root], "b1");
        let c_b2 = repo.write_commit(t_b2, vec![c_root], "b2");
        let c_m1 = repo.write_commit(t_m1, vec![c_b1, c_b2], "m1");
        let c_m2 = repo.write_commit(t_m2, vec![c_b2, c_b1], "m2");

        let bases = find_merge_bases(&repo.odb, &c_m1, &c_m2).unwrap();
        assert_eq!(bases.len(), 2);

        // Diff3 outer merge exposes the 9-char virtual merge base inside stage 1 and `|||||||`.
        let mut opts = opts_head_side();
        opts.diff3 = true;
        let res = merge_commits(&repo.odb, &c_m1, &c_m2, &opts).unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        assert_eq!(res.conflicts.len(), 1);
        assert_eq!(res.conflicts[0].kind, ConflictKind::Content);

        let stages = stages_for(&res.index, "f.txt");
        assert_eq!(stages.len(), 3);
        let stage1_bytes = repo.read_blob(&stages[0].2);
        let stage1_str = String::from_utf8(stage1_bytes).unwrap();
        assert!(
            stage1_str.contains("<<<<<<<<< Temporary merge branch 1\n"),
            "stage 1 must use 9-char markers & Temporary merge branch 1: {}",
            stage1_str
        );
        assert!(
            stage1_str.contains(&format!("||||||||| {}\n", short_oid(&c_root))),
            "stage 1 diff3 base label must be root short oid: {}",
            stage1_str
        );
        assert!(stage1_str.contains("=========\n"));
        assert!(stage1_str.contains(">>>>>>>>> Temporary merge branch 2\n"));

        let merged_oid = repo.tree_file(&res.tree.unwrap(), "f.txt").unwrap().1;
        let merged_str = String::from_utf8(repo.read_blob(&merged_oid)).unwrap();
        assert!(merged_str.starts_with("<<<<<<< HEAD\nm1\n||||||| merged common ancestors\n"));
        assert!(merged_str.contains("<<<<<<<<< Temporary merge branch 1\n"));
        assert!(merged_str.ends_with("=======\nm2\n>>>>>>> side\n"));

        // Verify `favor_ours` is disabled during inner virtual merge:
        // If M1 kept B1 ("b1\n") and M2 changed to "m2\n", an inner merge that wrongly applied
        // `favor_ours` would produce base="b1\n", making M1==base and letting M2 win!
        // With inner favor disabled, virtual base has conflict markers, so outer `favor_ours`
        // resolves cleanly in favor of M1 ("b1\n").
        let c_m1_b1 = repo.write_commit(t_b1, vec![c_b1, c_b2], "m1 kept b1");
        let mut favor_opts = opts_head_side();
        favor_opts.favor_ours = true;
        let r_favor = merge_commits(&repo.odb, &c_m1_b1, &c_m2, &favor_opts).unwrap();
        assert_eq!(r_favor.status, MergeStatus::Clean);
        let fav_oid = repo.tree_file(&r_favor.tree.unwrap(), "f.txt").unwrap().1;
        assert_eq!(repo.read_blob(&fav_oid), b"b1\n");
    }

    #[test]
    fn criss_cross_depth_2_nested_virtual_base_marker_sizes_7_9_11() {
        let mut repo = TestRepo::new("crisscross_d2");
        let t_r = repo.write_text_tree(&[("f.txt", b"root\n")]);
        let t_b1 = repo.write_text_tree(&[("f.txt", b"b1\n")]);
        let t_b2 = repo.write_text_tree(&[("f.txt", b"b2\n")]);
        let t_c1 = repo.write_text_tree(&[("f.txt", b"c1\n")]);
        let t_c2 = repo.write_text_tree(&[("f.txt", b"c2\n")]);
        let t_m1 = repo.write_text_tree(&[("f.txt", b"m1\n")]);
        let t_m2 = repo.write_text_tree(&[("f.txt", b"m2\n")]);

        let c_r = repo.write_commit(t_r, vec![], "root");
        let c_b1 = repo.write_commit(t_b1, vec![c_r], "b1");
        let c_b2 = repo.write_commit(t_b2, vec![c_r], "b2");
        let c_c1 = repo.write_commit(t_c1, vec![c_b1, c_b2], "c1");
        let c_c2 = repo.write_commit(t_c2, vec![c_b2, c_b1], "c2");
        let c_m1 = repo.write_commit(t_m1, vec![c_c1, c_c2], "m1");
        let c_m2 = repo.write_commit(t_m2, vec![c_c2, c_c1], "m2");

        let mut opts = opts_head_side();
        opts.diff3 = true;
        let res = merge_commits(&repo.odb, &c_m1, &c_m2, &opts).unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);

        let stages = stages_for(&res.index, "f.txt");
        let stage1_str = String::from_utf8(repo.read_blob(&stages[0].2)).unwrap();

        // Depth 1 (9 chars) wrapping Depth 2 (11 chars), matching Git 2.39.5 spec.
        assert!(stage1_str.contains("<<<<<<<<< Temporary merge branch 1\n"));
        assert!(stage1_str.contains("||||||||| merged common ancestors\n"));
        assert!(stage1_str.contains("<<<<<<<<<<< Temporary merge branch 1\n"));
        assert!(stage1_str.contains(&format!("||||||||||| {}\n", short_oid(&c_r))));
        assert!(stage1_str.contains("===========\n"));
        assert!(stage1_str.contains(">>>>>>>>>>> Temporary merge branch 2\n"));
        assert!(stage1_str.contains("=========\n"));
        assert!(stage1_str.contains(">>>>>>>>> Temporary merge branch 2\n"));

        // Outer merged blob uses 7 chars wrapping depth 1 (9) wrapping depth 2 (11).
        let merged_oid = repo.tree_file(&res.tree.unwrap(), "f.txt").unwrap().1;
        let merged_str = String::from_utf8(repo.read_blob(&merged_oid)).unwrap();
        assert!(merged_str.starts_with("<<<<<<< HEAD\nm1\n||||||| merged common ancestors\n"));
        assert!(merged_str.contains(&stage1_str));
        assert!(merged_str.ends_with("=======\nm2\n>>>>>>> side\n"));
    }

    #[test]
    fn content_and_binary_conflicts_stages_and_messages() {
        let repo = TestRepo::new("content_binary");
        let b_txt = repo.write_blob(b"line1\nbase\nline3\n");
        let o_txt = repo.write_blob(b"line1\nours\nline3\n");
        let t_txt = repo.write_blob(b"line1\ntheirs\nline3\n");

        let b_bin = repo.write_blob(b"\x00base");
        let o_bin = repo.write_blob(b"\x00ours");
        let t_bin = repo.write_blob(b"\x00theirs");

        let base_t = repo.write_tree_entries(&[
            ("a.txt", FileMode::Regular, b_txt),
            ("b.bin", FileMode::Regular, b_bin),
        ]);
        let ours_t = repo.write_tree_entries(&[
            ("a.txt", FileMode::Regular, o_txt),
            ("b.bin", FileMode::Regular, o_bin),
        ]);
        let theirs_t = repo.write_tree_entries(&[
            ("a.txt", FileMode::Regular, t_txt),
            ("b.bin", FileMode::Regular, t_bin),
        ]);

        let res = merge_trees(&repo.odb, Some(&base_t), &ours_t, &theirs_t, &opts_head_side())
            .unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        assert_eq!(res.conflicts.len(), 2);
        assert_eq!(
            res.messages,
            vec![
                "Auto-merging a.txt",
                "CONFLICT (content): Merge conflict in a.txt",
                "warning: Cannot merge binary files: b.bin (HEAD vs. side)",
                "Auto-merging b.bin",
                "CONFLICT (content): Merge conflict in b.bin",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );

        assert_eq!(
            stages_for(&res.index, "a.txt"),
            vec![
                (1, 0o100644, b_txt),
                (2, 0o100644, o_txt),
                (3, 0o100644, t_txt),
            ]
        );
        assert_eq!(
            stages_for(&res.index, "b.bin"),
            vec![
                (1, 0o100644, b_bin),
                (2, 0o100644, o_bin),
                (3, 0o100644, t_bin),
            ]
        );

        let tree = res.tree.unwrap();
        let a_merged = repo.read_blob(&repo.tree_file(&tree, "a.txt").unwrap().1);
        assert_eq!(
            a_merged,
            b"line1\n<<<<<<< HEAD\nours\n=======\ntheirs\n>>>>>>> side\nline3\n"
        );
        // Binary conflict keeps ours in result tree.
        assert_eq!(repo.tree_file(&tree, "b.bin").unwrap().1, o_bin);

        // `-Xtheirs` resolves binary cleanly to theirs.
        let mut xt = opts_head_side();
        xt.favor_theirs = true;
        let r_xt = merge_trees(&repo.odb, Some(&base_t), &ours_t, &theirs_t, &xt).unwrap();
        assert_eq!(r_xt.status, MergeStatus::Clean);
        assert_eq!(repo.tree_file(&r_xt.tree.unwrap(), "b.bin").unwrap().1, t_bin);
    }

    #[test]
    fn add_add_content_and_mode_conflicts() {
        let repo = TestRepo::new("add_add");
        let base_t = repo.write_text_tree(&[("init.txt", b"init\n")]);

        let o_c = repo.write_blob(b"ours add\n");
        let t_c = repo.write_blob(b"theirs add\n");
        let same_m = repo.write_blob(b"identical\n");

        let ours_t = repo.write_tree_entries(&[
            ("init.txt", FileMode::Regular, repo.write_blob(b"init\n")),
            ("both.txt", FileMode::Regular, o_c),
            ("mode_only.sh", FileMode::Regular, same_m),
        ]);
        let theirs_t = repo.write_tree_entries(&[
            ("init.txt", FileMode::Regular, repo.write_blob(b"init\n")),
            ("both.txt", FileMode::Regular, t_c),
            ("mode_only.sh", FileMode::Executable, same_m),
        ]);

        let res = merge_trees(&repo.odb, Some(&base_t), &ours_t, &theirs_t, &opts_head_side())
            .unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        assert_eq!(res.conflicts.len(), 2);
        assert_eq!(res.conflicts[0].kind, ConflictKind::AddAdd);
        assert_eq!(res.conflicts[1].kind, ConflictKind::AddAdd);

        // Mode-only Add/Add emits no `Auto-merging` line (matches Git 2.39.5).
        assert_eq!(
            res.messages,
            vec![
                "Auto-merging both.txt",
                "CONFLICT (add/add): Merge conflict in both.txt",
                "CONFLICT (add/add): Merge conflict in mode_only.sh",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );

        assert_eq!(
            stages_for(&res.index, "both.txt"),
            vec![(2, 0o100644, o_c), (3, 0o100644, t_c)]
        );
        assert_eq!(
            stages_for(&res.index, "mode_only.sh"),
            vec![(2, 0o100644, same_m), (3, 0o100755, same_m)]
        );
    }

    #[test]
    fn modify_delete_conflicts_both_directions() {
        let repo = TestRepo::new("modify_delete");
        let b1 = repo.write_blob(b"base1\n");
        let b2 = repo.write_blob(b"base2\n");
        let o1 = repo.write_blob(b"ours mod1\n");
        let t2 = repo.write_blob(b"theirs mod2\n");

        let base_t = repo.write_tree_entries(&[
            ("m_ours.txt", FileMode::Regular, b1),
            ("m_theirs.txt", FileMode::Regular, b2),
        ]);
        let ours_t = repo.write_tree_entries(&[("m_ours.txt", FileMode::Regular, o1)]);
        let theirs_t = repo.write_tree_entries(&[("m_theirs.txt", FileMode::Regular, t2)]);

        let res = merge_trees(&repo.odb, Some(&base_t), &ours_t, &theirs_t, &opts_head_side())
            .unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        assert_eq!(res.conflicts.len(), 2);
        assert_eq!(
            res.messages,
            vec![
                "CONFLICT (modify/delete): m_ours.txt deleted in side and modified in HEAD.  Version HEAD of m_ours.txt left in tree.",
                "CONFLICT (modify/delete): m_theirs.txt deleted in HEAD and modified in side.  Version side of m_theirs.txt left in tree.",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        assert_eq!(
            stages_for(&res.index, "m_ours.txt"),
            vec![(1, 0o100644, b1), (2, 0o100644, o1)]
        );
        assert_eq!(
            stages_for(&res.index, "m_theirs.txt"),
            vec![(1, 0o100644, b2), (3, 0o100644, t2)]
        );
        let tree = res.tree.unwrap();
        assert_eq!(repo.tree_file(&tree, "m_ours.txt").unwrap().1, o1);
        assert_eq!(repo.tree_file(&tree, "m_theirs.txt").unwrap().1, t2);
    }

    #[test]
    fn directory_file_conflicts_displacement_collision_and_clean_resolution() {
        let repo = TestRepo::new("df_conflicts");
        let b_mod = repo.write_blob(b"base f\n");
        let o_mod = repo.write_blob(b"ours mod f\n");
        let o_add = repo.write_blob(b"ours added g\n");
        let dir_a = repo.write_blob(b"in dir f\n");
        let dir_b = repo.write_blob(b"in dir g\n");
        let b_clean = repo.write_blob(b"unchanged\n");
        let dir_c = repo.write_blob(b"clean dir\n");
        let existing_disp = repo.write_blob(b"preexisting\n");

        let base_t = repo.write_tree_entries(&[
            ("f", FileMode::Regular, b_mod),
            ("clean_df", FileMode::Regular, b_clean),
            ("g~feat_x", FileMode::Regular, existing_disp),
        ]);
        let ours_t = repo.write_tree_entries(&[
            ("f", FileMode::Regular, o_mod),
            ("g", FileMode::Regular, o_add),
            ("clean_df", FileMode::Regular, b_clean),
            ("g~feat_x", FileMode::Regular, existing_disp),
        ]);
        let theirs_t = repo.write_tree_entries(&[
            ("f/a", FileMode::Regular, dir_a),
            ("g/sub/b", FileMode::Regular, dir_b),
            ("clean_df/x", FileMode::Regular, dir_c),
            ("g~feat_x", FileMode::Regular, existing_disp),
        ]);

        let opts = MergeOptions {
            ours_label: "feat/x".to_string(),
            theirs_label: "side".to_string(),
            ..MergeOptions::default()
        };
        let res = merge_trees(&repo.odb, Some(&base_t), &ours_t, &theirs_t, &opts).unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        assert_eq!(res.conflicts.len(), 2);

        // `clean_df` was unmodified on ours and replaced by `clean_df/x` on theirs -> clean!
        assert_eq!(
            stages_for(&res.index, "clean_df/x"),
            vec![(0, 0o100644, dir_c)]
        );
        assert!(stages_for(&res.index, "clean_df").is_empty());

        // `f` modified in ours vs `f/a` in theirs -> displaced to `f~feat_x` with stages 1 & 2.
        assert_eq!(stages_for(&res.index, "f/a"), vec![(0, 0o100644, dir_a)]);
        assert!(stages_for(&res.index, "f").is_empty());
        assert_eq!(
            stages_for(&res.index, "f~feat_x"),
            vec![(1, 0o100644, b_mod), (2, 0o100644, o_mod)]
        );

        // `g` added in ours vs `g/sub/b` in theirs; `g~feat_x` already exists -> `g~feat_x_0`!
        assert_eq!(
            stages_for(&res.index, "g/sub/b"),
            vec![(0, 0o100644, dir_b)]
        );
        assert!(stages_for(&res.index, "g").is_empty());
        assert_eq!(
            stages_for(&res.index, "g~feat_x_0"),
            vec![(2, 0o100644, o_add)]
        );

        assert_eq!(
            res.messages,
            vec![
                "CONFLICT (file/directory): directory in the way of f from feat/x; moving it to f~feat_x instead.",
                "CONFLICT (modify/delete): f~feat_x deleted in side and modified in feat/x.  Version feat/x of f~feat_x left in tree.",
                "CONFLICT (file/directory): directory in the way of g from feat/x; moving it to g~feat_x_0 instead.",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );

        // Result tree written to ODB has zero D/F collisions.
        let tree = res.tree.unwrap();
        assert!(repo.tree_file(&tree, "f/a").is_some());
        assert!(repo.tree_file(&tree, "f~feat_x").is_some());
        assert!(repo.tree_file(&tree, "g/sub/b").is_some());
        assert!(repo.tree_file(&tree, "g~feat_x_0").is_some());
    }

    #[test]
    fn type_change_and_symlink_conflicts() {
        let repo = TestRepo::new("type_change");
        let b_file = repo.write_blob(b"base\n");
        let o_file = repo.write_blob(b"ours mod\n");
        let t_sym = repo.write_blob(b"target_link");
        let b_sym = repo.write_blob(b"old_link");
        let o_sym = repo.write_blob(b"ours_link");
        let gitlink_oid = ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap();

        let base_t = repo.write_tree_entries(&[
            ("f", FileMode::Regular, b_file),
            ("s", FileMode::Symlink, b_sym),
        ]);
        let ours_t = repo.write_tree_entries(&[
            ("f", FileMode::Regular, o_file),
            ("s", FileMode::Symlink, o_sym),
            ("gl", FileMode::Regular, o_file),
        ]);
        let theirs_t = repo.write_tree_entries(&[
            ("f", FileMode::Symlink, t_sym),
            ("s", FileMode::Symlink, t_sym),
            ("gl", FileMode::Gitlink, gitlink_oid),
        ]);

        let res = merge_trees(&repo.odb, Some(&base_t), &ours_t, &theirs_t, &opts_head_side())
            .unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        assert_eq!(res.conflicts.len(), 3);
        assert_eq!(res.conflicts[0].kind, ConflictKind::TypeChange);
        assert_eq!(res.conflicts[1].kind, ConflictKind::TypeChange);
        assert_eq!(res.conflicts[2].kind, ConflictKind::Content);

        assert_eq!(
            res.messages,
            vec![
                "CONFLICT (distinct types): f had different types on each side; renamed one of them so each can be recorded somewhere.",
                "CONFLICT (distinct types): gl had different types on each side; renamed one of them so each can be recorded somewhere.",
                "CONFLICT (content): Merge conflict in s",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );

        // `f`: base matched ours (Regular), so theirs (Symlink) stays at `f` (stage 3) and ours
        // moves to `f~HEAD` (stages 1 & 2) — exact Git 2.39.5 `merge-ort` layout!
        assert_eq!(stages_for(&res.index, "f"), vec![(3, 0o120000, t_sym)]);
        assert_eq!(
            stages_for(&res.index, "f~HEAD"),
            vec![(1, 0o100644, b_file), (2, 0o100644, o_file)]
        );

        // `gl`: Add/Add Regular vs Gitlink -> Gitlink at `gl` (stage 3), file at `gl~HEAD` (stage 2).
        assert_eq!(
            stages_for(&res.index, "gl"),
            vec![(3, 0o160000, gitlink_oid)]
        );
        assert_eq!(
            stages_for(&res.index, "gl~HEAD"),
            vec![(2, 0o100644, o_file)]
        );

        // `s`: Symlink vs Symlink -> stages 1/2/3 at `s`, ours kept in result tree.
        assert_eq!(
            stages_for(&res.index, "s"),
            vec![
                (1, 0o120000, b_sym),
                (2, 0o120000, o_sym),
                (3, 0o120000, t_sym),
            ]
        );
        assert_eq!(repo.tree_file(&res.tree.unwrap(), "s").unwrap().1, o_sym);
    }

    #[test]
    fn submodule_fast_forward_and_conflict() {
        let mut repo = TestRepo::new("submodule");
        let empty_t = repo.write_text_tree(&[]);
        let sub_base = repo.write_commit(empty_t, vec![], "sub0");
        let sub_ff1 = repo.write_commit(empty_t, vec![sub_base], "sub1");
        let sub_ff2 = repo.write_commit(empty_t, vec![sub_ff1], "sub2");
        let sub_div_a = repo.write_commit(empty_t, vec![sub_base], "subA");
        let sub_div_b = repo.write_commit(empty_t, vec![sub_base], "subB");

        let base_t = repo.write_tree_entries(&[
            ("sub_ff", FileMode::Gitlink, sub_base),
            ("sub_conf", FileMode::Gitlink, sub_base),
        ]);
        let ours_t = repo.write_tree_entries(&[
            ("sub_ff", FileMode::Gitlink, sub_ff1),
            ("sub_conf", FileMode::Gitlink, sub_div_a),
        ]);
        let theirs_t = repo.write_tree_entries(&[
            ("sub_ff", FileMode::Gitlink, sub_ff2),
            ("sub_conf", FileMode::Gitlink, sub_div_b),
        ]);

        let res = merge_trees(&repo.odb, Some(&base_t), &ours_t, &theirs_t, &opts_head_side())
            .unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        assert_eq!(res.conflicts.len(), 1);
        assert_eq!(res.conflicts[0].kind, ConflictKind::Submodule);
        assert_eq!(
            res.messages,
            vec![
                "CONFLICT (submodule): Merge conflict in sub_conf",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );

        // `sub_ff` fast-forwarded cleanly to `sub_ff2`.
        assert_eq!(
            stages_for(&res.index, "sub_ff"),
            vec![(0, 0o160000, sub_ff2)]
        );
        // `sub_conf` has stages 1/2/3 with mode 0o160000.
        assert_eq!(
            stages_for(&res.index, "sub_conf"),
            vec![
                (1, 0o160000, sub_base),
                (2, 0o160000, sub_div_a),
                (3, 0o160000, sub_div_b),
            ]
        );
    }

    #[test]
    fn gitattributes_merge_drivers_and_custom_marker_size() {
        let repo = TestRepo::new("gitattributes");
        let attr_root = b"*.union merge=union\n*.ours merge=ours\n*.bin binary\n*.wide conflict-marker-size=12\n";
        let attr_sub = b"*.txt merge=union\n";

        let base_t = repo.write_text_tree(&[
            (".gitattributes", attr_root),
            ("sub/.gitattributes", attr_sub),
            ("a.union", b"base\n"),
            ("b.ours", b"base\n"),
            ("c.bin", b"ascii base\n"),
            ("d.wide", b"base\n"),
            ("sub/e.txt", b"base\n"),
        ]);
        let ours_t = repo.write_text_tree(&[
            (".gitattributes", attr_root),
            ("sub/.gitattributes", attr_sub),
            ("a.union", b"ours\n"),
            ("b.ours", b"ours\n"),
            ("c.bin", b"ascii ours\n"),
            ("d.wide", b"ours\n"),
            ("sub/e.txt", b"ours\n"),
        ]);
        let theirs_t = repo.write_text_tree(&[
            (".gitattributes", attr_root),
            ("sub/.gitattributes", attr_sub),
            ("a.union", b"theirs\n"),
            ("b.ours", b"theirs\n"),
            ("c.bin", b"ascii theirs\n"),
            ("d.wide", b"theirs\n"),
            ("sub/e.txt", b"theirs\n"),
        ]);

        let res = merge_trees(&repo.odb, Some(&base_t), &ours_t, &theirs_t, &opts_head_side())
            .unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        let tree = res.tree.unwrap();

        // `merge=union` (root & nested sub/.gitattributes) merged cleanly keeping both lines.
        assert_eq!(
            repo.read_blob(&repo.tree_file(&tree, "a.union").unwrap().1),
            b"ours\ntheirs\n"
        );
        assert_eq!(
            repo.read_blob(&repo.tree_file(&tree, "sub/e.txt").unwrap().1),
            b"ours\ntheirs\n"
        );
        // `merge=ours` cleanly kept ours.
        assert_eq!(
            repo.read_blob(&repo.tree_file(&tree, "b.ours").unwrap().1),
            b"ours\n"
        );
        // `binary` attribute forced binary conflict even on ASCII content.
        assert!(res
            .messages
            .contains(&"warning: Cannot merge binary files: c.bin (HEAD vs. side)".to_string()));
        assert_eq!(stages_for(&res.index, "c.bin").len(), 3);

        // `conflict-marker-size=12` emitted 12-char markers.
        let wide_content = String::from_utf8(
            repo.read_blob(&repo.tree_file(&tree, "d.wide").unwrap().1),
        )
        .unwrap();
        assert!(wide_content.contains("<<<<<<<<<<<< HEAD\n"));
        assert!(wide_content.contains("============\n"));
        assert!(wide_content.contains(">>>>>>>>>>>> side\n"));
    }

    #[test]
    fn type_change_base_matches_theirs_displaces_theirs_and_keeps_ours() {
        let repo = TestRepo::new("type_base_theirs");
        let b_file = repo.write_blob(b"base\n");
        let t_file = repo.write_blob(b"theirs mod\n");
        let o_sym = repo.write_blob(b"ours_sym_target");

        let base_t = repo.write_tree_entries(&[("f", FileMode::Regular, b_file)]);
        let ours_t = repo.write_tree_entries(&[("f", FileMode::Symlink, o_sym)]);
        let theirs_t = repo.write_tree_entries(&[("f", FileMode::Regular, t_file)]);

        let res = merge_trees(&repo.odb, Some(&base_t), &ours_t, &theirs_t, &opts_head_side())
            .unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        assert_eq!(res.conflicts.len(), 1);
        assert_eq!(res.conflicts[0].kind, ConflictKind::TypeChange);

        // Matches verified Git 2.39.5: ours (symlink) stays at `f` (stage 2); theirs moves to
        // `f~side` alongside stage 1 base.
        assert_eq!(stages_for(&res.index, "f"), vec![(2, 0o120000, o_sym)]);
        assert_eq!(
            stages_for(&res.index, "f~side"),
            vec![(1, 0o100644, b_file), (3, 0o100644, t_file)]
        );
    }

    #[test]
    fn three_lca_criss_cross_resolve_strategy_and_ignore_whitespace() {
        let mut repo = TestRepo::new("three_lca_and_ws");
        let t_r = repo.write_text_tree(&[("f.txt", b"a  b\nc\n")]);
        let t_b1 = repo.write_text_tree(&[("f.txt", b"a  b\nb1\n")]);
        let t_b2 = repo.write_text_tree(&[("f.txt", b"a  b\nb2\n")]);
        let t_b3 = repo.write_text_tree(&[("f.txt", b"a  b\nb3\n")]);
        let t_m1 = repo.write_text_tree(&[("f.txt", b"a b\nm1\n")]);
        let t_m2 = repo.write_text_tree(&[("f.txt", b"a    b\nm2\n")]);

        let c_r = repo.write_commit(t_r, vec![], "r");
        let c_b1 = repo.write_commit(t_b1, vec![c_r], "b1");
        let c_b2 = repo.write_commit(t_b2, vec![c_r], "b2");
        let c_b3 = repo.write_commit(t_b3, vec![c_r], "b3");
        let c_m1 = repo.write_commit(t_m1, vec![c_b1, c_b2, c_b3], "m1");
        let c_m2 = repo.write_commit(t_m2, vec![c_b3, c_b2, c_b1], "m2");

        let bases = find_merge_bases(&repo.odb, &c_m1, &c_m2).unwrap();
        assert_eq!(bases.len(), 3);

        // `ort` folds all 3 LCAs into a virtual merge base.
        let mut ort_opts = opts_head_side();
        ort_opts.diff3 = true;
        let r_ort = merge_commits(&repo.odb, &c_m1, &c_m2, &ort_opts).unwrap();
        assert_eq!(r_ort.status, MergeStatus::Conflicts);
        let ort_blob = String::from_utf8(
            repo.read_blob(&repo.tree_file(&r_ort.tree.unwrap(), "f.txt").unwrap().1),
        )
        .unwrap();
        assert!(ort_blob.contains("||||||| merged common ancestors\n"));

        // `resolve` picks a single base without synthesizing a virtual merge base.
        let mut res_opts = opts_head_side();
        res_opts.strategy = "resolve".to_string();
        res_opts.diff3 = true;
        let r_res = merge_commits(&repo.odb, &c_m1, &c_m2, &res_opts).unwrap();
        assert_eq!(r_res.status, MergeStatus::Conflicts);
        let res_blob = String::from_utf8(
            repo.read_blob(&repo.tree_file(&r_res.tree.unwrap(), "f.txt").unwrap().1),
        )
        .unwrap();
        assert!(!res_blob.contains("merged common ancestors"));

        // `ignore_whitespace` cleanly resolves space-change vs edit on the same line.
        let ws_base = repo.write_text_tree(&[("w.txt", b"foo  bar\n")]);
        let ws_ours = repo.write_text_tree(&[("w.txt", b"foo bar\n")]);
        let ws_theirs = repo.write_text_tree(&[("w.txt", b"foo  bar baz\n")]);
        let mut ws_opts = opts_head_side();
        ws_opts.ignore_whitespace = true;
        let r_ws = merge_trees(&repo.odb, Some(&ws_base), &ws_ours, &ws_theirs, &ws_opts).unwrap();
        assert_eq!(r_ws.status, MergeStatus::Clean);
        assert_eq!(
            repo.read_blob(&repo.tree_file(&r_ws.tree.unwrap(), "w.txt").unwrap().1),
            b"foo  bar baz\n"
        );

        // Unknown strategy is refused cleanly.
        let mut bad = opts_head_side();
        bad.strategy = "bogus".to_string();
        assert!(matches!(
            merge_trees(&repo.odb, None, &ws_ours, &ws_theirs, &bad),
            Err(Error::Refused(_))
        ));
    }

    #[test]
    fn convergent_content_edit_with_single_side_mode_change_merges_cleanly() {
        let repo = TestRepo::new("convergent_mode");
        let b_v1 = repo.write_blob(b"v1\n");
        let b_v2 = repo.write_blob(b"v2\n");
        let b_sym = repo.write_blob(b"link-target");

        // base=(100644, v1), ours=(100644, v2), theirs=(100755, v2) -> clean 100755 v2.
        let base_t = repo.write_tree_entries(&[
            ("a.sh", FileMode::Regular, b_v1),
            ("b.sh", FileMode::Regular, b_v1),
        ]);
        let ours_t = repo.write_tree_entries(&[
            ("a.sh", FileMode::Regular, b_v2),
            ("b.sh", FileMode::Executable, b_v2),
        ]);
        let theirs_t = repo.write_tree_entries(&[
            ("a.sh", FileMode::Executable, b_v2),
            ("b.sh", FileMode::Regular, b_v2),
        ]);

        let res =
            merge_trees(&repo.odb, Some(&base_t), &ours_t, &theirs_t, &opts_head_side()).unwrap();
        assert_eq!(res.status, MergeStatus::Clean);
        assert!(res.conflicts.is_empty());
        assert!(res.messages.is_empty());
        assert_eq!(
            stages_for(&res.index, "a.sh"),
            vec![(0, 0o100755, b_v2)]
        );
        assert_eq!(
            stages_for(&res.index, "b.sh"),
            vec![(0, 0o100755, b_v2)]
        );
        let tree = res.tree.unwrap();
        assert_eq!(repo.tree_file(&tree, "a.sh"), Some((FileMode::Executable, b_v2)));
        assert_eq!(repo.tree_file(&tree, "b.sh"), Some((FileMode::Executable, b_v2)));

        // When base had a non-regular type (symlink), convergent content with differing regular
        // modes is still a genuine mode conflict (stages 1/2/3).
        let sym_base = repo.write_tree_entries(&[("c.sh", FileMode::Symlink, b_sym)]);
        let sym_ours = repo.write_tree_entries(&[("c.sh", FileMode::Regular, b_v2)]);
        let sym_theirs = repo.write_tree_entries(&[("c.sh", FileMode::Executable, b_v2)]);
        let r_sym =
            merge_trees(&repo.odb, Some(&sym_base), &sym_ours, &sym_theirs, &opts_head_side())
                .unwrap();
        assert_eq!(r_sym.status, MergeStatus::Conflicts);
        assert_eq!(
            stages_for(&r_sym.index, "c.sh"),
            vec![
                (1, 0o120000, b_sym),
                (2, 0o100644, b_v2),
                (3, 0o100755, b_v2),
            ]
        );
    }

    #[test]
    fn type_change_matrix_matches_git_2_39_5() {
        let repo = TestRepo::new("type_change_matrix");
        let b_reg = repo.write_blob(b"base-reg\n");
        let o_reg = repo.write_blob(b"ours-reg\n");
        let t_reg = repo.write_blob(b"theirs-reg\n");
        let b_sym = repo.write_blob(b"base-sym");
        let o_sym = repo.write_blob(b"ours-sym");
        let t_sym = repo.write_blob(b"theirs-sym");
        let gl_base = ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap();
        let gl_ours = ObjectId::from_hex("2222222222222222222222222222222222222222").unwrap();
        let gl_theirs = ObjectId::from_hex("3333333333333333333333333333333333333333").unwrap();

        // 1. base=None, non-regular ours (Symlink / Gitlink) vs regular theirs:
        //    non-regular ours stays at `<path>` (stage 2), regular theirs displaced to `<path>~side` (stage 3).
        let empty_t = repo.write_tree_entries(&[]);
        let ours_1 = repo.write_tree_entries(&[
            ("s", FileMode::Symlink, o_sym),
            ("g", FileMode::Gitlink, gl_ours),
        ]);
        let theirs_1 = repo.write_tree_entries(&[
            ("s", FileMode::Regular, t_reg),
            ("g", FileMode::Regular, t_reg),
        ]);
        let r1 = merge_trees(&repo.odb, Some(&empty_t), &ours_1, &theirs_1, &opts_head_side())
            .unwrap();
        assert_eq!(r1.status, MergeStatus::Conflicts);
        assert_eq!(stages_for(&r1.index, "s"), vec![(2, 0o120000, o_sym)]);
        assert_eq!(stages_for(&r1.index, "s~side"), vec![(3, 0o100644, t_reg)]);
        assert_eq!(stages_for(&r1.index, "g"), vec![(2, 0o160000, gl_ours)]);
        assert_eq!(stages_for(&r1.index, "g~side"), vec![(3, 0o100644, t_reg)]);

        // 2. base=Symlink:
        //    a) ours=Symlink(mod), theirs=Regular -> stages 1&2 at `a`, stage 3 at `a~side`.
        //    b) ours=Regular, theirs=Symlink(mod) -> stages 1&3 at `b`, stage 2 at `b~HEAD`.
        //    c) ours=Regular, theirs=Gitlink -> stage 3 at `c`, stage 2 at `c~HEAD`, NO stage 1!
        let base_2 = repo.write_tree_entries(&[
            ("a", FileMode::Symlink, b_sym),
            ("b", FileMode::Symlink, b_sym),
            ("c", FileMode::Symlink, b_sym),
        ]);
        let ours_2 = repo.write_tree_entries(&[
            ("a", FileMode::Symlink, o_sym),
            ("b", FileMode::Regular, o_reg),
            ("c", FileMode::Regular, o_reg),
        ]);
        let theirs_2 = repo.write_tree_entries(&[
            ("a", FileMode::Regular, t_reg),
            ("b", FileMode::Symlink, t_sym),
            ("c", FileMode::Gitlink, gl_theirs),
        ]);
        let r2 = merge_trees(&repo.odb, Some(&base_2), &ours_2, &theirs_2, &opts_head_side())
            .unwrap();
        assert_eq!(r2.status, MergeStatus::Conflicts);
        assert_eq!(
            stages_for(&r2.index, "a"),
            vec![(1, 0o120000, b_sym), (2, 0o120000, o_sym)]
        );
        assert_eq!(stages_for(&r2.index, "a~side"), vec![(3, 0o100644, t_reg)]);
        assert_eq!(
            stages_for(&r2.index, "b"),
            vec![(1, 0o120000, b_sym), (3, 0o120000, t_sym)]
        );
        assert_eq!(stages_for(&r2.index, "b~HEAD"), vec![(2, 0o100644, o_reg)]);
        assert_eq!(stages_for(&r2.index, "c"), vec![(3, 0o160000, gl_theirs)]);
        assert_eq!(stages_for(&r2.index, "c~HEAD"), vec![(2, 0o100644, o_reg)]);
        assert!(r2.conflicts[2].base.is_none());

        // 3. Neither side is Regular (Symlink vs Gitlink): displace BOTH sides and emit
        //    `renamed both of them so each can be recorded somewhere.`, placing stage 1 only
        //    alongside the side sharing base's type.
        let base_3 = repo.write_tree_entries(&[
            ("sg_sym", FileMode::Symlink, b_sym),
            ("sg_gl", FileMode::Gitlink, gl_base),
            ("sg_reg", FileMode::Regular, b_reg),
        ]);
        let ours_3 = repo.write_tree_entries(&[
            ("sg_none", FileMode::Symlink, o_sym),
            ("sg_sym", FileMode::Symlink, o_sym),
            ("sg_gl", FileMode::Symlink, o_sym),
            ("sg_reg", FileMode::Gitlink, gl_ours),
        ]);
        let theirs_3 = repo.write_tree_entries(&[
            ("sg_none", FileMode::Gitlink, gl_theirs),
            ("sg_sym", FileMode::Gitlink, gl_theirs),
            ("sg_gl", FileMode::Gitlink, gl_theirs),
            ("sg_reg", FileMode::Symlink, t_sym),
        ]);
        let r3 = merge_trees(&repo.odb, Some(&base_3), &ours_3, &theirs_3, &opts_head_side())
            .unwrap();
        assert_eq!(r3.status, MergeStatus::Conflicts);
        assert_eq!(r3.conflicts.len(), 4);
        assert_eq!(
            r3.messages,
            vec![
                "CONFLICT (distinct types): sg_gl had different types on each side; renamed both of them so each can be recorded somewhere.",
                "CONFLICT (distinct types): sg_none had different types on each side; renamed both of them so each can be recorded somewhere.",
                "CONFLICT (distinct types): sg_reg had different types on each side; renamed both of them so each can be recorded somewhere.",
                "CONFLICT (distinct types): sg_sym had different types on each side; renamed both of them so each can be recorded somewhere.",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        // None of the original paths exist in index or tree.
        for orig in ["sg_none", "sg_sym", "sg_gl", "sg_reg"] {
            assert!(stages_for(&r3.index, orig).is_empty());
        }
        // `sg_none`: base=None -> no stage 1.
        assert_eq!(
            stages_for(&r3.index, "sg_none~HEAD"),
            vec![(2, 0o120000, o_sym)]
        );
        assert_eq!(
            stages_for(&r3.index, "sg_none~side"),
            vec![(3, 0o160000, gl_theirs)]
        );
        // `sg_sym`: base=Symlink matches ours -> stage 1 alongside ours at `sg_sym~HEAD`.
        assert_eq!(
            stages_for(&r3.index, "sg_sym~HEAD"),
            vec![(1, 0o120000, b_sym), (2, 0o120000, o_sym)]
        );
        assert_eq!(
            stages_for(&r3.index, "sg_sym~side"),
            vec![(3, 0o160000, gl_theirs)]
        );
        // `sg_gl`: base=Gitlink matches theirs -> stage 1 alongside theirs at `sg_gl~side`.
        assert_eq!(
            stages_for(&r3.index, "sg_gl~HEAD"),
            vec![(2, 0o120000, o_sym)]
        );
        assert_eq!(
            stages_for(&r3.index, "sg_gl~side"),
            vec![(1, 0o160000, gl_base), (3, 0o160000, gl_theirs)]
        );
        // `sg_reg`: base=Regular matches neither -> stage 1 omitted.
        assert_eq!(
            stages_for(&r3.index, "sg_reg~HEAD"),
            vec![(2, 0o160000, gl_ours)]
        );
        assert_eq!(
            stages_for(&r3.index, "sg_reg~side"),
            vec![(3, 0o120000, t_sym)]
        );
    }

    #[test]
    fn criss_cross_binary_and_symlink_virtual_base_retains_ancestor() {
        let mut repo = TestRepo::new("crisscross_binary");
        let attr = repo.write_blob(b"*.dat merge=binary\n");
        let bin_root = repo.write_blob(b"\x00root");
        let bin_b1 = repo.write_blob(b"\x00b1");
        let bin_b2 = repo.write_blob(b"\x00b2");
        let bin_m2 = repo.write_blob(b"\x00m2");

        let dat_root = repo.write_blob(b"ascii root\n");
        let dat_b1 = repo.write_blob(b"ascii b1\n");
        let dat_b2 = repo.write_blob(b"ascii b2\n");
        let dat_m2 = repo.write_blob(b"ascii m2\n");

        let sym_root = repo.write_blob(b"sym-root");
        let sym_b1 = repo.write_blob(b"sym-b1");
        let sym_b2 = repo.write_blob(b"sym-b2");
        let sym_m2 = repo.write_blob(b"sym-m2");

        let t_root = repo.write_tree_entries(&[
            (".gitattributes", FileMode::Regular, attr),
            ("a.bin", FileMode::Regular, bin_root),
            ("b.dat", FileMode::Regular, dat_root),
            ("s", FileMode::Symlink, sym_root),
        ]);
        let t_b1 = repo.write_tree_entries(&[
            (".gitattributes", FileMode::Regular, attr),
            ("a.bin", FileMode::Regular, bin_b1),
            ("b.dat", FileMode::Regular, dat_b1),
            ("s", FileMode::Symlink, sym_b1),
        ]);
        let t_b2 = repo.write_tree_entries(&[
            (".gitattributes", FileMode::Regular, attr),
            ("a.bin", FileMode::Regular, bin_b2),
            ("b.dat", FileMode::Regular, dat_b2),
            ("s", FileMode::Symlink, sym_b2),
        ]);
        // M1 keeps B1's blobs/symlink; M2 introduces new blobs/symlink.
        let t_m2 = repo.write_tree_entries(&[
            (".gitattributes", FileMode::Regular, attr),
            ("a.bin", FileMode::Regular, bin_m2),
            ("b.dat", FileMode::Regular, dat_m2),
            ("s", FileMode::Symlink, sym_m2),
        ]);

        let c_root = repo.write_commit(t_root, vec![], "root");
        let c_b1 = repo.write_commit(t_b1, vec![c_root], "b1");
        let c_b2 = repo.write_commit(t_b2, vec![c_root], "b2");
        let c_m1 = repo.write_commit(t_b1, vec![c_b1, c_b2], "m1");
        let c_m2 = repo.write_commit(t_m2, vec![c_b2, c_b1], "m2");

        let res = merge_commits(&repo.odb, &c_m1, &c_m2, &opts_head_side()).unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        assert_eq!(res.conflicts.len(), 3);

        // Raw binary conflict: virtual base retained `bin_root` so outer merge reports stages
        // `1=root, 2=b1, 3=m2` instead of silently letting `m2` win.
        assert_eq!(
            stages_for(&res.index, "a.bin"),
            vec![
                (1, 0o100644, bin_root),
                (2, 0o100644, bin_b1),
                (3, 0o100644, bin_m2),
            ]
        );
        // `.gitattributes` `merge=binary` conflict also retained `dat_root`.
        assert_eq!(
            stages_for(&res.index, "b.dat"),
            vec![
                (1, 0o100644, dat_root),
                (2, 0o100644, dat_b1),
                (3, 0o100644, dat_m2),
            ]
        );
        // Symlink conflict also retained `sym_root`.
        assert_eq!(
            stages_for(&res.index, "s"),
            vec![
                (1, 0o120000, sym_root),
                (2, 0o120000, sym_b1),
                (3, 0o120000, sym_m2),
            ]
        );
        assert_eq!(
            res.messages,
            vec![
                "warning: Cannot merge binary files: a.bin (HEAD vs. side)",
                "Auto-merging a.bin",
                "CONFLICT (content): Merge conflict in a.bin",
                "warning: Cannot merge binary files: b.dat (HEAD vs. side)",
                "Auto-merging b.dat",
                "CONFLICT (content): Merge conflict in b.dat",
                "CONFLICT (content): Merge conflict in s",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );

        // Also check criss-cross binary Add/Add (`root` lacks the file): virtual base writes the
        // empty blob (`e69de29b...`) matching Git 2.39.5 `ll_binary_merge`.
        let empty_blob = repo.write_blob(b"");
        let te = repo.write_tree_entries(&[]);
        let tb1_add = repo.write_tree_entries(&[("z.bin", FileMode::Regular, bin_b1)]);
        let tb2_add = repo.write_tree_entries(&[("z.bin", FileMode::Regular, bin_b2)]);
        let tm2_add = repo.write_tree_entries(&[("z.bin", FileMode::Regular, bin_m2)]);
        let cr0 = repo.write_commit(te, vec![], "r0");
        let cb1_0 = repo.write_commit(tb1_add, vec![cr0], "b1_0");
        let cb2_0 = repo.write_commit(tb2_add, vec![cr0], "b2_0");
        let cm1_0 = repo.write_commit(tb1_add, vec![cb1_0, cb2_0], "m1_0");
        let cm2_0 = repo.write_commit(tm2_add, vec![cb2_0, cb1_0], "m2_0");
        let r0 = merge_commits(&repo.odb, &cm1_0, &cm2_0, &opts_head_side()).unwrap();
        assert_eq!(r0.status, MergeStatus::Conflicts);
        assert_eq!(
            stages_for(&r0.index, "z.bin"),
            vec![
                (1, 0o100644, empty_blob),
                (2, 0o100644, bin_b1),
                (3, 0o100644, bin_m2),
            ]
        );
    }

    #[test]
    fn criss_cross_modify_delete_virtual_base_retains_ancestor() {
        // Direction 1: m1 deleted `f`, m2 kept `b1`'s modification of `f`.
        // Direction 2: m1 kept `b1`'s modification of `f`, m2 deleted `f`.
        // In both directions the virtual merge base retains `root` (`f`), so the outer merge
        // reports CONFLICT (modify/delete) with stage 1 = root and stage 3/2 = b1.
        for m1_deleted in [true, false] {
            let mut repo = TestRepo::new(if m1_deleted {
                "cc_moddel_m1del"
            } else {
                "cc_moddel_m2del"
            });
            let br = repo.write_blob(b"root\n");
            let b1 = repo.write_blob(b"b1\n");
            let t_root = repo.write_tree_entries(&[("f", FileMode::Regular, br)]);
            let t_b1 = repo.write_tree_entries(&[("f", FileMode::Regular, b1)]);
            let t_empty = repo.write_tree_entries(&[]);

            let c_root = repo.write_commit(t_root, vec![], "root");
            let c_b1 = repo.write_commit(t_b1, vec![c_root], "b1");
            let c_b2 = repo.write_commit(t_empty, vec![c_root], "b2");
            let (c_m1, c_m2) = if m1_deleted {
                (
                    repo.write_commit(t_empty, vec![c_b1, c_b2], "m1"),
                    repo.write_commit(t_b1, vec![c_b2, c_b1], "m2"),
                )
            } else {
                (
                    repo.write_commit(t_b1, vec![c_b1, c_b2], "m1"),
                    repo.write_commit(t_empty, vec![c_b2, c_b1], "m2"),
                )
            };

            let res = merge_commits(&repo.odb, &c_m1, &c_m2, &opts_head_side()).unwrap();
            assert_eq!(res.status, MergeStatus::Conflicts);
            assert_eq!(res.conflicts.len(), 1);
            assert_eq!(res.conflicts[0].kind, ConflictKind::ModifyDelete);
            if m1_deleted {
                assert_eq!(
                    stages_for(&res.index, "f"),
                    vec![(1, 0o100644, br), (3, 0o100644, b1)]
                );
                assert_eq!(
                    res.messages,
                    vec![
                        "CONFLICT (modify/delete): f deleted in HEAD and modified in side.  Version side of f left in tree.",
                        AUTOMATIC_MERGE_FAILED_MSG,
                    ]
                );
            } else {
                assert_eq!(
                    stages_for(&res.index, "f"),
                    vec![(1, 0o100644, br), (2, 0o100644, b1)]
                );
                assert_eq!(
                    res.messages,
                    vec![
                        "CONFLICT (modify/delete): f deleted in side and modified in HEAD.  Version HEAD of f left in tree.",
                        AUTOMATIC_MERGE_FAILED_MSG,
                    ]
                );
            }
        }

        // D/F-blocked modify/delete in virtual merge base:
        // root has file `f`; b1 modifies `f`; b2 replaces `f` with `f/sub`;
        // m1 keeps `f=b1`, m2 modifies `f/sub=sub2`.
        let mut repo = TestRepo::new("cc_moddel_df");
        let br = repo.write_blob(b"root\n");
        let b1 = repo.write_blob(b"b1\n");
        let b_sub = repo.write_blob(b"sub\n");
        let b_sub2 = repo.write_blob(b"sub2\n");
        let t_root = repo.write_tree_entries(&[("f", FileMode::Regular, br)]);
        let t_b1 = repo.write_tree_entries(&[("f", FileMode::Regular, b1)]);
        let t_b2 = repo.write_tree_entries(&[("f/sub", FileMode::Regular, b_sub)]);
        let t_m2 = repo.write_tree_entries(&[("f/sub", FileMode::Regular, b_sub2)]);

        let c_root = repo.write_commit(t_root, vec![], "root");
        let c_b1 = repo.write_commit(t_b1, vec![c_root], "b1");
        let c_b2 = repo.write_commit(t_b2, vec![c_root], "b2");
        let c_m1 = repo.write_commit(t_b1, vec![c_b1, c_b2], "m1");
        let c_m2 = repo.write_commit(t_m2, vec![c_b2, c_b1], "m2");

        let res = merge_commits(&repo.odb, &c_m1, &c_m2, &opts_head_side()).unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        assert_eq!(
            stages_for(&res.index, "f/sub"),
            vec![(1, 0o100644, b_sub), (3, 0o100644, b_sub2)]
        );
        assert_eq!(stages_for(&res.index, "f~HEAD"), vec![(2, 0o100644, b1)]);
        assert_eq!(
            res.messages,
            vec![
                "CONFLICT (file/directory): directory in the way of f from HEAD; moving it to f~HEAD instead.",
                "CONFLICT (modify/delete): f/sub deleted in HEAD and modified in side.  Version side of f/sub left in tree.",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
    }

    #[test]
    fn criss_cross_type_change_virtual_base_retains_ancestor_or_omits() {
        // Test both with a root ancestor (`root = Regular("root\n")`) and without (`root = None`).
        for has_root in [true, false] {
            let mut repo = TestRepo::new(if has_root {
                "cc_typechange_with_root"
            } else {
                "cc_typechange_no_root"
            });
            let br = repo.write_blob(b"root\n");
            let b1 = repo.write_blob(b"b1\n");
            let sym_b2 = repo.write_blob(b"sym-b2");

            let t_root = if has_root {
                repo.write_tree_entries(&[("f", FileMode::Regular, br)])
            } else {
                repo.write_tree_entries(&[])
            };
            let t_b1 = repo.write_tree_entries(&[("f", FileMode::Regular, b1)]);
            let t_b2 = repo.write_tree_entries(&[("f", FileMode::Symlink, sym_b2)]);

            let c_root = repo.write_commit(t_root, vec![], "root");
            let c_b1 = repo.write_commit(t_b1, vec![c_root], "b1");
            let c_b2 = repo.write_commit(t_b2, vec![c_root], "b2");
            let c_m1 = repo.write_commit(t_b1, vec![c_b1, c_b2], "m1");
            let c_m2 = repo.write_commit(t_b2, vec![c_b2, c_b1], "m2");

            let res = merge_commits(&repo.odb, &c_m1, &c_m2, &opts_head_side()).unwrap();
            assert_eq!(res.status, MergeStatus::Conflicts);
            assert_eq!(res.conflicts.len(), 1);
            assert_eq!(res.conflicts[0].kind, ConflictKind::TypeChange);
            assert_eq!(
                stages_for(&res.index, "f"),
                vec![(3, 0o120000, sym_b2)]
            );
            if has_root {
                assert_eq!(
                    stages_for(&res.index, "f~HEAD"),
                    vec![(1, 0o100644, br), (2, 0o100644, b1)]
                );
            } else {
                assert_eq!(
                    stages_for(&res.index, "f~HEAD"),
                    vec![(2, 0o100644, b1)]
                );
            }
            assert_eq!(
                res.messages,
                vec![
                    "CONFLICT (distinct types): f had different types on each side; renamed one of them so each can be recorded somewhere.",
                    AUTOMATIC_MERGE_FAILED_MSG,
                ]
            );
        }

        // Also verify Symlink vs Gitlink in criss-cross with a Symlink root ancestor.
        let mut repo = TestRepo::new("cc_typechange_sym_gl");
        let sym_root = repo.write_blob(b"root-sym");
        let sym_b1 = repo.write_blob(b"b1-sym");
        let empty = repo.write_tree_entries(&[]);
        let gl_b2 = repo.write_commit(empty, vec![], "gl");

        let t_root = repo.write_tree_entries(&[("f", FileMode::Symlink, sym_root)]);
        let t_b1 = repo.write_tree_entries(&[("f", FileMode::Symlink, sym_b1)]);
        let t_b2 = repo.write_tree_entries(&[("f", FileMode::Gitlink, gl_b2)]);

        let c_root = repo.write_commit(t_root, vec![], "root");
        let c_b1 = repo.write_commit(t_b1, vec![c_root], "b1");
        let c_b2 = repo.write_commit(t_b2, vec![c_root], "b2");
        let c_m1 = repo.write_commit(t_b1, vec![c_b1, c_b2], "m1");
        let c_m2 = repo.write_commit(t_b2, vec![c_b2, c_b1], "m2");

        let res = merge_commits(&repo.odb, &c_m1, &c_m2, &opts_head_side()).unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        assert!(stages_for(&res.index, "f").is_empty());
        assert_eq!(
            stages_for(&res.index, "f~HEAD"),
            vec![(1, 0o120000, sym_root), (2, 0o120000, sym_b1)]
        );
        assert_eq!(
            stages_for(&res.index, "f~side"),
            vec![(3, 0o160000, gl_b2)]
        );
        assert_eq!(
            res.messages,
            vec![
                "CONFLICT (distinct types): f had different types on each side; renamed both of them so each can be recorded somewhere.",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
    }

    const REN_BASE: &[u8] = b"line1\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n";

    #[test]
    fn one_sided_rename_modify_clean_conflict_diff3_mode_and_binary() {
        // 1. Clean 1-sided rename + disjoint modify on the other side.
        let repo = TestRepo::new("ren_1sided_clean");
        let b_a = repo.write_blob(REN_BASE);
        let o_b = repo.write_blob(b"line1-main\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n");
        let t_a = repo.write_blob(b"line1\nline2\nline3\nline4\nline5\nline6\nline7\nline8-side\n");
        let t_base = repo.write_tree_entries(&[("a.txt", FileMode::Regular, b_a)]);
        let t_ours = repo.write_tree_entries(&[("b.txt", FileMode::Regular, o_b)]);
        let t_theirs = repo.write_tree_entries(&[("a.txt", FileMode::Regular, t_a)]);

        let res = merge_trees(&repo.odb, Some(&t_base), &t_ours, &t_theirs, &opts_head_side())
            .unwrap();
        assert_eq!(res.status, MergeStatus::Clean);
        assert!(res.conflicts.is_empty());
        assert_eq!(res.messages, vec!["Auto-merging b.txt"]);
        assert!(stages_for(&res.index, "a.txt").is_empty());
        let expected_oid =
            repo.write_blob(b"line1-main\nline2\nline3\nline4\nline5\nline6\nline7\nline8-side\n");
        assert_eq!(
            stages_for(&res.index, "b.txt"),
            vec![(0, 0o100644, expected_oid)]
        );
        assert_eq!(
            repo.tree_file(&res.tree.unwrap(), "b.txt"),
            Some((FileMode::Regular, expected_oid))
        );

        // 2. Conflicting 1-sided rename + modify (both standard & diff3 markers with `:path`).
        let mut repo2 = TestRepo::new("ren_1sided_conflict");
        let b_a = repo2.write_blob(REN_BASE);
        let o_b = repo2.write_blob(b"line1-main\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n");
        let t_a = repo2.write_blob(b"line1-side\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n");
        let t_base = repo2.write_tree_entries(&[("a.txt", FileMode::Regular, b_a)]);
        let t_ours = repo2.write_tree_entries(&[("b.txt", FileMode::Regular, o_b)]);
        let t_theirs = repo2.write_tree_entries(&[("a.txt", FileMode::Regular, t_a)]);
        let c_base = repo2.write_commit(t_base, vec![], "base");
        let c_ours = repo2.write_commit(t_ours, vec![c_base], "ours");
        let c_theirs = repo2.write_commit(t_theirs, vec![c_base], "theirs");

        let res_m = merge_commits(&repo2.odb, &c_ours, &c_theirs, &opts_head_side()).unwrap();
        assert_eq!(res_m.status, MergeStatus::Conflicts);
        assert_eq!(
            res_m.messages,
            vec![
                "Auto-merging b.txt",
                "CONFLICT (content): Merge conflict in b.txt",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        assert_eq!(
            stages_for(&res_m.index, "b.txt"),
            vec![(1, 0o100644, b_a), (2, 0o100644, o_b), (3, 0o100644, t_a)]
        );
        let (_, m_oid) = repo2.tree_file(&res_m.tree.unwrap(), "b.txt").unwrap();
        assert_eq!(
            String::from_utf8(repo2.read_blob(&m_oid)).unwrap(),
            "<<<<<<< HEAD:b.txt\nline1-main\n=======\nline1-side\n>>>>>>> side:a.txt\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n"
        );

        let mut d3_opts = opts_head_side();
        d3_opts.diff3 = true;
        let res_d3 = merge_commits(&repo2.odb, &c_ours, &c_theirs, &d3_opts).unwrap();
        let (_, d3_oid) = repo2.tree_file(&res_d3.tree.unwrap(), "b.txt").unwrap();
        let short_base = short_oid(&c_base);
        assert_eq!(
            String::from_utf8(repo2.read_blob(&d3_oid)).unwrap(),
            format!(
                "<<<<<<< HEAD:b.txt\nline1-main\n||||||| {}:a.txt\nline1\n=======\nline1-side\n>>>>>>> side:a.txt\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n",
                short_base
            )
        );

        // 3. 1-sided rename + executable mode change on the other side.
        let repo3 = TestRepo::new("ren_1sided_chmod");
        let blob = repo3.write_blob(REN_BASE);
        let tb = repo3.write_tree_entries(&[("a.sh", FileMode::Regular, blob)]);
        let to = repo3.write_tree_entries(&[("b.sh", FileMode::Regular, blob)]);
        let tt = repo3.write_tree_entries(&[("a.sh", FileMode::Executable, blob)]);
        let r3 = merge_trees(&repo3.odb, Some(&tb), &to, &tt, &opts_head_side()).unwrap();
        assert_eq!(r3.status, MergeStatus::Clean);
        assert_eq!(
            stages_for(&r3.index, "b.sh"),
            vec![(0, 0o100755, blob)]
        );

        // 4. 1-sided binary rename + conflict on the other side.
        let repo4 = TestRepo::new("ren_1sided_bin");
        let mut pfx = vec![0u8];
        for _ in 0..64 {
            pfx.extend_from_slice(b"0123456789abcdef");
        }
        let mut b_bytes = pfx.clone();
        b_bytes.extend_from_slice(b"BASE");
        let mut o_bytes = pfx.clone();
        o_bytes.extend_from_slice(b"MAIN");
        let mut t_bytes = pfx;
        t_bytes.extend_from_slice(b"SIDE");
        let bb = repo4.write_blob(&b_bytes);
        let bo = repo4.write_blob(&o_bytes);
        let bt = repo4.write_blob(&t_bytes);
        let tb = repo4.write_tree_entries(&[("a.bin", FileMode::Regular, bb)]);
        let to = repo4.write_tree_entries(&[("b.bin", FileMode::Regular, bo)]);
        let tt = repo4.write_tree_entries(&[("a.bin", FileMode::Regular, bt)]);
        let r4 = merge_trees(&repo4.odb, Some(&tb), &to, &tt, &opts_head_side()).unwrap();
        assert_eq!(r4.status, MergeStatus::Conflicts);
        assert_eq!(
            r4.messages,
            vec![
                "warning: Cannot merge binary files: b.bin (HEAD:b.bin vs. side:a.bin)",
                "Auto-merging b.bin",
                "CONFLICT (content): Merge conflict in b.bin",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        assert_eq!(
            stages_for(&r4.index, "b.bin"),
            vec![(1, 0o100644, bb), (2, 0o100644, bo), (3, 0o100644, bt)]
        );
    }

    #[test]
    fn identical_two_sided_rename_clean_and_conflict() {
        let mut repo = TestRepo::new("ident_2sided");
        let b_a = repo.write_blob(REN_BASE);
        let o_clean = repo.write_blob(b"line1-main\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n");
        let t_clean = repo.write_blob(b"line1\nline2\nline3\nline4\nline5\nline6\nline7\nline8-side\n");
        let t_conf = repo.write_blob(b"line1-side\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n");

        let tb = repo.write_tree_entries(&[("a.txt", FileMode::Regular, b_a)]);
        let to = repo.write_tree_entries(&[("b.txt", FileMode::Regular, o_clean)]);
        let tt_clean = repo.write_tree_entries(&[("b.txt", FileMode::Regular, t_clean)]);
        let tt_conf = repo.write_tree_entries(&[("b.txt", FileMode::Regular, t_conf)]);

        let r_clean = merge_trees(&repo.odb, Some(&tb), &to, &tt_clean, &opts_head_side()).unwrap();
        assert_eq!(r_clean.status, MergeStatus::Clean);
        assert_eq!(r_clean.messages, vec!["Auto-merging b.txt"]);
        let merged_clean_oid =
            repo.write_blob(b"line1-main\nline2\nline3\nline4\nline5\nline6\nline7\nline8-side\n");
        assert_eq!(
            stages_for(&r_clean.index, "b.txt"),
            vec![(0, 0o100644, merged_clean_oid)]
        );

        let c_base = repo.write_commit(tb, vec![], "base");
        let c_ours = repo.write_commit(to, vec![c_base], "ours");
        let c_theirs = repo.write_commit(tt_conf, vec![c_base], "theirs");
        let mut d3 = opts_head_side();
        d3.diff3 = true;
        let r_conf = merge_commits(&repo.odb, &c_ours, &c_theirs, &d3).unwrap();
        assert_eq!(r_conf.status, MergeStatus::Conflicts);
        assert_eq!(
            r_conf.messages,
            vec![
                "Auto-merging b.txt",
                "CONFLICT (content): Merge conflict in b.txt",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        let (_, conf_oid) = repo.tree_file(&r_conf.tree.unwrap(), "b.txt").unwrap();
        // Identical 2-sided rename uses plain `HEAD` / `<base>` / `side` labels (no `:path`).
        assert_eq!(
            String::from_utf8(repo.read_blob(&conf_oid)).unwrap(),
            format!(
                "<<<<<<< HEAD\nline1-main\n||||||| {}\nline1\n=======\nline1-side\n>>>>>>> side\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n",
                short_oid(&c_base)
            )
        );
    }

    #[test]
    fn rename_rename_1to2_clean_conflict_binary_and_add() {
        // 1. Both modified cleanly -> merged blob placed at both `b.txt` (stage 2) and `c.txt` (stage 3).
        let repo = TestRepo::new("renren_1to2_clean");
        let b_a = repo.write_blob(REN_BASE);
        let o_b = repo.write_blob(b"line1-main\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n");
        let t_c = repo.write_blob(b"line1\nline2\nline3\nline4\nline5\nline6\nline7\nline8-side\n");
        let tb = repo.write_tree_entries(&[("a.txt", FileMode::Regular, b_a)]);
        let to = repo.write_tree_entries(&[("b.txt", FileMode::Regular, o_b)]);
        let tt = repo.write_tree_entries(&[("c.txt", FileMode::Regular, t_c)]);
        let r1 = merge_trees(&repo.odb, Some(&tb), &to, &tt, &opts_head_side()).unwrap();
        assert_eq!(r1.status, MergeStatus::Conflicts);
        assert_eq!(
            r1.messages,
            vec![
                "Auto-merging a.txt",
                "CONFLICT (rename/rename): a.txt renamed to b.txt in HEAD and to c.txt in side.",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        let merged_oid =
            repo.write_blob(b"line1-main\nline2\nline3\nline4\nline5\nline6\nline7\nline8-side\n");
        assert_eq!(stages_for(&r1.index, "a.txt"), vec![(1, 0o100644, b_a)]);
        assert_eq!(stages_for(&r1.index, "b.txt"), vec![(2, 0o100644, merged_oid)]);
        assert_eq!(stages_for(&r1.index, "c.txt"), vec![(3, 0o100644, merged_oid)]);
        assert_eq!(repo.tree_file(&r1.tree.unwrap(), "a.txt"), None);
        assert_eq!(
            repo.tree_file(&r1.tree.unwrap(), "b.txt"),
            Some((FileMode::Regular, merged_oid))
        );
        assert_eq!(
            repo.tree_file(&r1.tree.unwrap(), "c.txt"),
            Some((FileMode::Regular, merged_oid))
        );

        // 2. Both modified conflictingly -> marker size +1 (8 chars) with `HEAD:b.txt` / `side:c.txt`.
        let mut repo2 = TestRepo::new("renren_1to2_conf");
        let b_a = repo2.write_blob(REN_BASE);
        let o_b = repo2.write_blob(b"line1-main\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n");
        let t_c = repo2.write_blob(b"line1-side\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n");
        let tb = repo2.write_tree_entries(&[("a.txt", FileMode::Regular, b_a)]);
        let to = repo2.write_tree_entries(&[("b.txt", FileMode::Regular, o_b)]);
        let tt = repo2.write_tree_entries(&[("c.txt", FileMode::Regular, t_c)]);
        let c_base = repo2.write_commit(tb, vec![], "base");
        let c_ours = repo2.write_commit(to, vec![c_base], "ours");
        let c_theirs = repo2.write_commit(tt, vec![c_base], "theirs");
        let mut d3 = opts_head_side();
        d3.diff3 = true;
        let r2 = merge_commits(&repo2.odb, &c_ours, &c_theirs, &d3).unwrap();
        assert_eq!(r2.status, MergeStatus::Conflicts);
        let (_, b_oid) = repo2.tree_file(&r2.tree.unwrap(), "b.txt").unwrap();
        let (_, c_oid) = repo2.tree_file(&r2.tree.unwrap(), "c.txt").unwrap();
        assert_eq!(b_oid, c_oid);
        assert_eq!(
            String::from_utf8(repo2.read_blob(&b_oid)).unwrap(),
            format!(
                "<<<<<<<< HEAD:b.txt\nline1-main\n|||||||| {}:a.txt\nline1\n========\nline1-side\n>>>>>>>> side:c.txt\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n",
                short_oid(&c_base)
            )
        );

        // 3. Binary 1-to-2 conflict -> warning + distinct blobs preserved at b.bin / c.bin.
        let repo3 = TestRepo::new("renren_1to2_bin");
        let mut pfx = vec![0u8];
        for _ in 0..64 {
            pfx.extend_from_slice(b"0123456789abcdef");
        }
        let mut bb_d = pfx.clone();
        bb_d.extend_from_slice(b"BASE");
        let mut bo_d = pfx.clone();
        bo_d.extend_from_slice(b"MAIN");
        let mut bt_d = pfx;
        bt_d.extend_from_slice(b"SIDE");
        let bb = repo3.write_blob(&bb_d);
        let bo = repo3.write_blob(&bo_d);
        let bt = repo3.write_blob(&bt_d);
        let tb = repo3.write_tree_entries(&[("a.bin", FileMode::Regular, bb)]);
        let to = repo3.write_tree_entries(&[("b.bin", FileMode::Regular, bo)]);
        let tt = repo3.write_tree_entries(&[("c.bin", FileMode::Regular, bt)]);
        let r3 = merge_trees(&repo3.odb, Some(&tb), &to, &tt, &opts_head_side()).unwrap();
        assert_eq!(
            r3.messages,
            vec![
                "warning: Cannot merge binary files: a.bin (HEAD:b.bin vs. side:c.bin)",
                "Auto-merging a.bin",
                "CONFLICT (rename/rename): a.bin renamed to b.bin in HEAD and to c.bin in side.",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        assert_eq!(stages_for(&r3.index, "a.bin"), vec![(1, 0o100644, bb)]);
        assert_eq!(stages_for(&r3.index, "b.bin"), vec![(2, 0o100644, bo)]);
        assert_eq!(stages_for(&r3.index, "c.bin"), vec![(3, 0o100644, bt)]);

        // 4. 1-to-2 + independent add at `b.txt` on theirs.
        let repo4 = TestRepo::new("renren_1to2_add");
        let b_a = repo4.write_blob(REN_BASE);
        let b_new = repo4.write_blob(b"added b\n");
        let tb = repo4.write_tree_entries(&[("a.txt", FileMode::Regular, b_a)]);
        let to = repo4.write_tree_entries(&[("b.txt", FileMode::Regular, b_a)]);
        let tt = repo4.write_tree_entries(&[
            ("b.txt", FileMode::Regular, b_new),
            ("c.txt", FileMode::Regular, b_a),
        ]);
        let r4 = merge_trees(&repo4.odb, Some(&tb), &to, &tt, &opts_head_side()).unwrap();
        assert_eq!(r4.status, MergeStatus::Conflicts);
        assert_eq!(
            r4.messages,
            vec![
                "CONFLICT (rename/rename): a.txt renamed to b.txt in HEAD and to c.txt in side.",
                "Auto-merging b.txt",
                "CONFLICT (add/add): Merge conflict in b.txt",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        assert_eq!(stages_for(&r4.index, "a.txt"), vec![(1, 0o100644, b_a)]);
        assert_eq!(
            stages_for(&r4.index, "b.txt"),
            vec![(2, 0o100644, b_a), (3, 0o100644, b_new)]
        );
        assert_eq!(stages_for(&r4.index, "c.txt"), vec![(3, 0o100644, b_a)]);
    }

    #[test]
    fn rename_rename_2to1_conflict_edits_and_identical() {
        // 1. Standard 2-to-1: ours `a -> x`, theirs `b -> x` -> add/add at `x.txt`.
        let repo = TestRepo::new("renren_2to1");
        let ba = repo.write_blob(b"A1\nA2\nA3\nA4\nA5\nA6\nA7\nA8\n");
        let bb = repo.write_blob(b"B1\nB2\nB3\nB4\nB5\nB6\nB7\nB8\n");
        let ba_side = repo.write_blob(b"A1\nA2\nA3\nA4\nA5\nA6\nA7\nA8-side\n");
        let bb_main = repo.write_blob(b"B1\nB2\nB3\nB4\nB5\nB6\nB7\nB8-main\n");

        let tb = repo.write_tree_entries(&[
            ("a.txt", FileMode::Regular, ba),
            ("b.txt", FileMode::Regular, bb),
        ]);
        let to = repo.write_tree_entries(&[
            ("b.txt", FileMode::Regular, bb_main),
            ("x.txt", FileMode::Regular, ba),
        ]);
        let tt = repo.write_tree_entries(&[
            ("a.txt", FileMode::Regular, ba_side),
            ("x.txt", FileMode::Regular, bb),
        ]);
        let res = merge_trees(&repo.odb, Some(&tb), &to, &tt, &opts_head_side()).unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        assert_eq!(
            res.messages,
            vec![
                "Auto-merging x.txt",
                "CONFLICT (add/add): Merge conflict in x.txt",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        assert!(stages_for(&res.index, "a.txt").is_empty());
        assert!(stages_for(&res.index, "b.txt").is_empty());
        // Other-side edits to `a.txt` and `b.txt` were carried into stages 2 and 3 of `x.txt`.
        assert_eq!(
            stages_for(&res.index, "x.txt"),
            vec![(2, 0o100644, ba_side), (3, 0o100644, bb_main)]
        );

        // 2. Identical-content 2-to-1 resolves cleanly to stage 0 at `x.txt`.
        let repo2 = TestRepo::new("renren_2to1_ident");
        let same = repo2.write_blob(b"SAME\nSAME\nSAME\n");
        let tb2 = repo2.write_tree_entries(&[
            ("a.txt", FileMode::Regular, same),
            ("b.txt", FileMode::Regular, same),
        ]);
        let to2 = repo2.write_tree_entries(&[
            ("b.txt", FileMode::Regular, same),
            ("x.txt", FileMode::Regular, same),
        ]);
        let tt2 = repo2.write_tree_entries(&[
            ("a.txt", FileMode::Regular, same),
            ("x.txt", FileMode::Regular, same),
        ]);
        let r2 = merge_trees(&repo2.odb, Some(&tb2), &to2, &tt2, &opts_head_side()).unwrap();
        assert_eq!(r2.status, MergeStatus::Clean);
        assert_eq!(stages_for(&r2.index, "x.txt"), vec![(0, 0o100644, same)]);
    }

    #[test]
    fn rename_delete_unmodified_modified_add_and_typechange_src() {
        // 1. Unmodified Rename/Delete (ours renames a->b, theirs deletes a).
        let repo = TestRepo::new("rendel_unmod");
        let ba = repo.write_blob(REN_BASE);
        let tb = repo.write_tree_entries(&[("a.txt", FileMode::Regular, ba)]);
        let to = repo.write_tree_entries(&[("b.txt", FileMode::Regular, ba)]);
        let tt = repo.write_tree_entries(&[]);
        let r1 = merge_trees(&repo.odb, Some(&tb), &to, &tt, &opts_head_side()).unwrap();
        assert_eq!(r1.status, MergeStatus::Conflicts);
        assert_eq!(
            r1.messages,
            vec![
                "CONFLICT (rename/delete): a.txt renamed to b.txt in HEAD, but deleted in side.",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        assert_eq!(
            stages_for(&r1.index, "b.txt"),
            vec![(1, 0o100644, ba), (2, 0o100644, ba)]
        );

        // 2. Modified Rename/Delete (theirs renames a->b + modifies, ours deletes a).
        let b_mod = repo.write_blob(b"line1-side\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n");
        let tt_mod = repo.write_tree_entries(&[("b.txt", FileMode::Regular, b_mod)]);
        let r2 = merge_trees(&repo.odb, Some(&tb), &tt, &tt_mod, &opts_head_side()).unwrap();
        assert_eq!(r2.status, MergeStatus::Conflicts);
        assert_eq!(
            r2.messages,
            vec![
                "CONFLICT (rename/delete): a.txt renamed to b.txt in side, but deleted in HEAD.",
                "CONFLICT (modify/delete): b.txt deleted in HEAD and modified in side.  Version side of b.txt left in tree.",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        assert_eq!(
            stages_for(&r2.index, "b.txt"),
            vec![(1, 0o100644, ba), (3, 0o100644, b_mod)]
        );

        // 3. Rename/Delete + Add at destination.
        let b_new = repo.write_blob(b"new b\n");
        let tt_add = repo.write_tree_entries(&[("b.txt", FileMode::Regular, b_new)]);
        let r3 = merge_trees(&repo.odb, Some(&tb), &to, &tt_add, &opts_head_side()).unwrap();
        assert_eq!(r3.status, MergeStatus::Conflicts);
        assert_eq!(
            r3.messages,
            vec![
                "CONFLICT (rename/delete): a.txt renamed to b.txt in HEAD, but deleted in side.",
                "Auto-merging b.txt",
                "CONFLICT (add/add): Merge conflict in b.txt",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        assert_eq!(
            stages_for(&r3.index, "b.txt"),
            vec![(2, 0o100644, ba), (3, 0o100644, b_new)]
        );

        // 4. Rename on ours (`a -> b`) while theirs replaces `a` with a symlink.
        let sym = repo.write_blob(b"some_target");
        let tt_sym = repo.write_tree_entries(&[("a.txt", FileMode::Symlink, sym)]);
        let r4 = merge_trees(&repo.odb, Some(&tb), &to, &tt_sym, &opts_head_side()).unwrap();
        assert_eq!(r4.status, MergeStatus::Conflicts);
        assert_eq!(
            r4.messages,
            vec![
                "CONFLICT (modify/delete): b.txt deleted in side and modified in HEAD.  Version HEAD of b.txt left in tree.",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        assert_eq!(stages_for(&r4.index, "a.txt"), vec![(0, 0o120000, sym)]);
        assert_eq!(
            stages_for(&r4.index, "b.txt"),
            vec![(1, 0o100644, ba), (2, 0o100644, ba)]
        );
    }

    #[test]
    fn rename_add_clean_conflict_and_nested_collision() {
        let repo = TestRepo::new("renadd");
        let ba = repo.write_blob(REN_BASE);
        let b_indep = repo.write_blob(b"indep b\n");
        let tb = repo.write_tree_entries(&[("a.txt", FileMode::Regular, ba)]);

        // 1. Rename/Add with identical content -> clean merge!
        let to = repo.write_tree_entries(&[("b.txt", FileMode::Regular, ba)]);
        let tt_same = repo.write_tree_entries(&[
            ("a.txt", FileMode::Regular, ba),
            ("b.txt", FileMode::Regular, ba),
        ]);
        let r_clean = merge_trees(&repo.odb, Some(&tb), &to, &tt_same, &opts_head_side()).unwrap();
        assert_eq!(r_clean.status, MergeStatus::Clean);
        assert_eq!(stages_for(&r_clean.index, "b.txt"), vec![(0, 0o100644, ba)]);

        // 2. Rename/Add with conflicting edits on `a.txt` -> nested markers (7 outer / 8 inner)
        //    + `CONFLICT (rename involved in collision)`.
        let o_mod = repo.write_blob(b"line1-main\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n");
        let t_mod = repo.write_blob(b"line1-side\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n");
        let to_mod = repo.write_tree_entries(&[("b.txt", FileMode::Regular, o_mod)]);
        let tt_mod = repo.write_tree_entries(&[
            ("a.txt", FileMode::Regular, t_mod),
            ("b.txt", FileMode::Regular, b_indep),
        ]);
        let r_nested =
            merge_trees(&repo.odb, Some(&tb), &to_mod, &tt_mod, &opts_head_side()).unwrap();
        assert_eq!(r_nested.status, MergeStatus::Conflicts);
        assert_eq!(
            r_nested.messages,
            vec![
                "Auto-merging a.txt",
                "CONFLICT (rename involved in collision): rename of a.txt -> b.txt has content conflicts AND collides with another path; this may result in nested conflict markers.",
                "Auto-merging b.txt",
                "CONFLICT (add/add): Merge conflict in b.txt",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        let (_, b_oid) = repo.tree_file(&r_nested.tree.unwrap(), "b.txt").unwrap();
        assert_eq!(
            String::from_utf8(repo.read_blob(&b_oid)).unwrap(),
            "<<<<<<< HEAD\n<<<<<<<< HEAD:b.txt\nline1-main\n========\nline1-side\n>>>>>>>> side:a.txt\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n=======\nindep b\n>>>>>>> side\n"
        );
    }

    #[test]
    fn rename_with_directory_file_collisions() {
        let repo = TestRepo::new("ren_df");
        let ba = repo.write_blob(REN_BASE);
        let sub = repo.write_blob(b"sub\n");
        let o_mod = repo.write_blob(b"line1-main\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n");
        let t_clean = repo.write_blob(b"line1\nline2\nline3\nline4\nline5\nline6\nline7\nline8-side\n");
        let t_conf = repo.write_blob(b"line1-side\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n");

        let tb = repo.write_tree_entries(&[("a.txt", FileMode::Regular, ba)]);
        let to = repo.write_tree_entries(&[("d", FileMode::Regular, o_mod)]);

        // 1. 1-sided rename + clean content merge + D/F.
        let tt1 = repo.write_tree_entries(&[
            ("a.txt", FileMode::Regular, t_clean),
            ("d/sub", FileMode::Regular, sub),
        ]);
        let r1 = merge_trees(&repo.odb, Some(&tb), &to, &tt1, &opts_head_side()).unwrap();
        assert_eq!(r1.status, MergeStatus::Conflicts);
        assert_eq!(
            r1.messages,
            vec![
                "CONFLICT (file/directory): directory in the way of d from HEAD; moving it to d~HEAD instead.",
                "Auto-merging d~HEAD",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        let merged_clean =
            repo.write_blob(b"line1-main\nline2\nline3\nline4\nline5\nline6\nline7\nline8-side\n");
        assert_eq!(stages_for(&r1.index, "d/sub"), vec![(0, 0o100644, sub)]);
        assert_eq!(
            stages_for(&r1.index, "d~HEAD"),
            vec![(2, 0o100644, merged_clean)]
        );

        // 2. 1-sided rename + conflicting content merge + D/F.
        let tt2 = repo.write_tree_entries(&[
            ("a.txt", FileMode::Regular, t_conf),
            ("d/sub", FileMode::Regular, sub),
        ]);
        let r2 = merge_trees(&repo.odb, Some(&tb), &to, &tt2, &opts_head_side()).unwrap();
        assert_eq!(r2.status, MergeStatus::Conflicts);
        assert_eq!(
            r2.messages,
            vec![
                "CONFLICT (file/directory): directory in the way of d from HEAD; moving it to d~HEAD instead.",
                "Auto-merging d~HEAD",
                "CONFLICT (content): Merge conflict in d~HEAD",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        assert_eq!(
            stages_for(&r2.index, "d~HEAD"),
            vec![(1, 0o100644, ba), (2, 0o100644, o_mod), (3, 0o100644, t_conf)]
        );

        // 3. Rename/Delete + modified + D/F.
        let tt3 = repo.write_tree_entries(&[("d/sub", FileMode::Regular, sub)]);
        let r3 = merge_trees(&repo.odb, Some(&tb), &to, &tt3, &opts_head_side()).unwrap();
        assert_eq!(r3.status, MergeStatus::Conflicts);
        assert_eq!(
            r3.messages,
            vec![
                "CONFLICT (rename/delete): a.txt renamed to d in HEAD, but deleted in side.",
                "CONFLICT (file/directory): directory in the way of d from HEAD; moving it to d~HEAD instead.",
                "CONFLICT (modify/delete): d~HEAD deleted in side and modified in HEAD.  Version HEAD of d~HEAD left in tree.",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        assert_eq!(
            stages_for(&r3.index, "d~HEAD"),
            vec![(1, 0o100644, ba), (2, 0o100644, o_mod)]
        );

        // 4. Rename/Rename 1-to-2 + D/F (`ours: a->d`, `theirs: a->c + d/sub`).
        let to4 = repo.write_tree_entries(&[("d", FileMode::Regular, ba)]);
        let tt4 = repo.write_tree_entries(&[
            ("c.txt", FileMode::Regular, ba),
            ("d/sub", FileMode::Regular, sub),
        ]);
        let r4 = merge_trees(&repo.odb, Some(&tb), &to4, &tt4, &opts_head_side()).unwrap();
        assert_eq!(
            r4.messages,
            vec![
                "CONFLICT (rename/rename): a.txt renamed to d in HEAD and to c.txt in side.",
                "CONFLICT (file/directory): directory in the way of d from HEAD; moving it to d~HEAD instead.",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        assert_eq!(stages_for(&r4.index, "a.txt"), vec![(1, 0o100644, ba)]);
        assert_eq!(stages_for(&r4.index, "c.txt"), vec![(3, 0o100644, ba)]);
        assert_eq!(stages_for(&r4.index, "d/sub"), vec![(0, 0o100644, sub)]);
        assert_eq!(stages_for(&r4.index, "d~HEAD"), vec![(2, 0o100644, ba)]);
    }

    #[test]
    fn detect_renames_false_and_threshold_respected() {
        let repo = TestRepo::new("no_renames_and_thresh");
        let ba = repo.write_blob(REN_BASE);
        let o_b = repo.write_blob(
            b"line1\nline2\nline3\nline4\nline5\nchanged6\nchanged7\nchanged8\n",
        );
        let t_a = repo.write_blob(b"line1-side\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n");

        let tb = repo.write_tree_entries(&[("a.txt", FileMode::Regular, ba)]);
        let to = repo.write_tree_entries(&[("b.txt", FileMode::Regular, o_b)]);
        let tt = repo.write_tree_entries(&[("a.txt", FileMode::Regular, t_a)]);

        // With `detect_renames = false`, `a.txt` is modify/delete and `b.txt` is a clean add.
        let mut opts_off = opts_head_side();
        opts_off.detect_renames = false;
        let r_off = merge_trees(&repo.odb, Some(&tb), &to, &tt, &opts_off).unwrap();
        assert_eq!(r_off.status, MergeStatus::Conflicts);
        assert_eq!(
            stages_for(&r_off.index, "a.txt"),
            vec![(1, 0o100644, ba), (3, 0o100644, t_a)]
        );
        assert_eq!(stages_for(&r_off.index, "b.txt"), vec![(0, 0o100644, o_b)]);

        // With `rename_threshold = 95`, ~62% similar rename is NOT detected.
        let mut opts_high = opts_head_side();
        opts_high.rename_threshold = 95;
        let r_high = merge_trees(&repo.odb, Some(&tb), &to, &tt, &opts_high).unwrap();
        assert_eq!(r_high.status, MergeStatus::Conflicts);
        assert_eq!(
            stages_for(&r_high.index, "a.txt"),
            vec![(1, 0o100644, ba), (3, 0o100644, t_a)]
        );

        // With default `rename_threshold = 50`, it IS detected and merges cleanly into `b.txt`.
        let r_def = merge_trees(&repo.odb, Some(&tb), &to, &tt, &opts_head_side()).unwrap();
        assert_eq!(r_def.status, MergeStatus::Clean);
        assert!(stages_for(&r_def.index, "a.txt").is_empty());
        let (_, b_oid) = repo.tree_file(&r_def.tree.unwrap(), "b.txt").unwrap();
        assert_eq!(
            repo.read_blob(&b_oid),
            b"line1-side\nline2\nline3\nline4\nline5\nchanged6\nchanged7\nchanged8\n"
        );
    }

    #[test]
    fn worktree_materialization_merge_state_and_abort_roundtrip() {
        use rgit_refs_config::{RefName, RefStore, RepoPaths};

        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let work_tree = std::env::temp_dir().join(format!(
            "rgit_merge_wt_test_{}_{}",
            std::process::id(),
            n
        ));
        let _ = std::fs::remove_dir_all(&work_tree);
        let git_dir = work_tree.join(".git");
        std::fs::create_dir_all(git_dir.join("objects")).unwrap();
        std::fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
        std::fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();

        let repo_paths = RepoPaths::from_git_dir(&git_dir, Some(work_tree.clone())).unwrap();
        let odb = Odb::open(&repo_paths.object_dir()).unwrap();
        let refs = RefStore::open(&repo_paths).unwrap();

        let write_blob = |d: &[u8]| odb.write(ObjectKind::Blob, d).unwrap();
        let write_tree = |entries: &[(&str, FileMode, ObjectId)]| {
            let mut leaves = BTreeMap::new();
            for &(p, m, oid) in entries {
                leaves.insert(p.as_bytes().to_vec(), TreeLeaf { mode: m, oid });
            }
            write_tree_from_leaves(&odb, &leaves).unwrap()
        };
        let mut ts = 1_700_000_000i64;
        let mut write_commit = |tree: ObjectId, parents: Vec<ObjectId>, msg: &str| {
            ts += 60;
            let sig = Signature::new("T", "t@e.com", Timestamp::new(ts, 0));
            let c = Commit::new(tree, parents, sig.clone(), sig, Vec::new(), msg);
            odb.write(ObjectKind::Commit, &c.serialize()).unwrap()
        };

        let f_base = write_blob(b"base\n");
        let f_ours = write_blob(b"ours\n");
        let f_theirs = write_blob(b"theirs\n");
        let keep_del = write_blob(b"to be deleted\n");
        let script = write_blob(b"#!/bin/sh\necho hi\n");
        let sym_target = write_blob(b"run.sh");
        let df_file = write_blob(b"df file\n");
        let df_sub = write_blob(b"df sub\n");

        let t_base = write_tree(&[
            ("f.txt", FileMode::Regular, f_base),
            ("old/gone.txt", FileMode::Regular, keep_del),
        ]);
        let t_ours = write_tree(&[
            ("f.txt", FileMode::Regular, f_ours),
            ("old/gone.txt", FileMode::Regular, keep_del),
            ("df", FileMode::Regular, df_file),
        ]);
        let t_theirs = write_tree(&[
            ("f.txt", FileMode::Regular, f_theirs),
            ("run.sh", FileMode::Executable, script),
            ("link", FileMode::Symlink, sym_target),
            ("df/sub.txt", FileMode::Regular, df_sub),
        ]);

        let c_base = write_commit(t_base, vec![], "base\n");
        let c_ours = write_commit(t_ours, vec![c_base], "ours\n");
        let c_theirs = write_commit(t_theirs, vec![c_base], "theirs\n");

        // Point `refs/heads/main` to `c_ours` and materialize initial HEAD worktree + index.
        refs.update(
            &RefName::new("refs/heads/main").unwrap(),
            &c_ours,
            None,
            None,
        )
        .unwrap();
        let mut init_res = MergeResult {
            status: MergeStatus::Clean,
            tree: Some(t_ours),
            index: index_from_leaves(&flatten_tree(&odb, &t_ours).unwrap()),
            conflicts: Vec::new(),
            messages: Vec::new(),
        };
        apply_merge_to_worktree(&repo_paths, &odb, &mut init_res).unwrap();

        // Plant an untracked file that must survive both merge and abort.
        std::fs::write(work_tree.join("untracked.txt"), b"keep me\n").unwrap();

        // Perform the conflicting merge and materialize to worktree + index + MERGE_* state.
        let mut res = merge_commits(&odb, &c_ours, &c_theirs, &opts_head_side()).unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        apply_merge_to_worktree(&repo_paths, &odb, &mut res).unwrap();

        // Verify worktree files, exec bit, symlink, removed subdir, displaced file, untracked file.
        assert_eq!(
            std::fs::read_to_string(work_tree.join("f.txt")).unwrap(),
            "<<<<<<< HEAD\nours\n=======\ntheirs\n>>>>>>> side\n"
        );
        assert_eq!(
            std::fs::read_to_string(work_tree.join("df~HEAD")).unwrap(),
            "df file\n"
        );
        assert_eq!(
            std::fs::read_to_string(work_tree.join("df/sub.txt")).unwrap(),
            "df sub\n"
        );
        assert!(!work_tree.join("old/gone.txt").exists());
        assert!(!work_tree.join("old").exists());
        assert_eq!(
            std::fs::read_to_string(work_tree.join("untracked.txt")).unwrap(),
            "keep me\n"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let run_mode = std::fs::symlink_metadata(work_tree.join("run.sh"))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(run_mode & 0o777, 0o755);
            let link_meta = std::fs::symlink_metadata(work_tree.join("link")).unwrap();
            assert!(link_meta.file_type().is_symlink());
            assert_eq!(
                std::fs::read_link(work_tree.join("link")).unwrap(),
                PathBuf::from("run.sh")
            );
        }

        // Verify `.git/index` persisted with stage-0 stats and conflict stages.
        let disk_index = Index::read(&repo_paths.index_path()).unwrap();
        assert!(disk_index.has_conflicts());
        assert!(!disk_index.get(b"run.sh", 0).unwrap().stat().is_zero());
        assert_eq!(stages_for(&disk_index, "df~HEAD"), vec![(2, 0o100644, df_file)]);
        assert_eq!(
            stages_for(&disk_index, "f.txt"),
            vec![
                (1, 0o100644, f_base),
                (2, 0o100644, f_ours),
                (3, 0o100644, f_theirs),
            ]
        );

        // Write `MERGE_*` + `ORIG_HEAD` + `AUTO_MERGE` state and verify exact file formats.
        assert!(!is_merge_in_progress(&repo_paths));
        let state = MergeState::from_merge_result(
            Some(c_ours),
            c_theirs,
            "Merge branch 'side'",
            true,
            &res,
        );
        write_merge_state(&repo_paths, &state).unwrap();
        assert!(is_merge_in_progress(&repo_paths));
        assert_eq!(
            std::fs::read_to_string(git_dir.join("MERGE_HEAD")).unwrap(),
            format!("{}\n", c_theirs.to_hex())
        );
        assert_eq!(std::fs::read(git_dir.join("MERGE_MODE")).unwrap(), b"no-ff");
        assert_eq!(
            std::fs::read_to_string(git_dir.join("MERGE_MSG")).unwrap(),
            "Merge branch 'side'\n\n# Conflicts:\n#\tdf~HEAD\n#\tf.txt\n"
        );
        assert_eq!(
            std::fs::read_to_string(git_dir.join("ORIG_HEAD")).unwrap(),
            format!("{}\n", c_ours.to_hex())
        );
        let auto_merge_hex = std::fs::read_to_string(git_dir.join("AUTO_MERGE")).unwrap();
        assert_eq!(auto_merge_hex, format!("{}\n", res.tree.unwrap().to_hex()));
        // Verify AUTO_MERGE tree in ODB contains conflicted `f.txt` and displaced `df~HEAD`.
        let am_leaves = flatten_tree(&odb, &ObjectId::from_hex(auto_merge_hex.trim()).unwrap())
            .unwrap();
        assert!(am_leaves.contains_key(b"f.txt".as_slice()));
        assert!(am_leaves.contains_key(b"df~HEAD".as_slice()));
        assert!(am_leaves.contains_key(b"df/sub.txt".as_slice()));

        // `clear_merge_state` removes `MERGE_*` and `AUTO_MERGE` while preserving `ORIG_HEAD`.
        clear_merge_state(&repo_paths).unwrap();
        assert!(!is_merge_in_progress(&repo_paths));
        assert!(!git_dir.join("MERGE_HEAD").exists());
        assert!(!git_dir.join("MERGE_MODE").exists());
        assert!(!git_dir.join("MERGE_MSG").exists());
        assert!(!git_dir.join("AUTO_MERGE").exists());
        assert!(git_dir.join("ORIG_HEAD").exists());

        // `abort_merge` refuses when `MERGE_HEAD` is missing.
        assert!(abort_merge(&repo_paths, &odb).is_err());

        // Re-write state (with `no_ff = false` -> empty MERGE_MODE) and run `abort_merge`.
        let mut state2 = state;
        state2.no_ff = false;
        write_merge_state(&repo_paths, &state2).unwrap();
        assert_eq!(std::fs::read(git_dir.join("MERGE_MODE")).unwrap(), b"");

        let restored = abort_merge(&repo_paths, &odb).unwrap();
        assert!(!is_merge_in_progress(&repo_paths));
        assert!(!restored.has_conflicts());
        assert!(git_dir.join("ORIG_HEAD").exists());
        assert_eq!(
            std::fs::read_to_string(work_tree.join("f.txt")).unwrap(),
            "ours\n"
        );
        assert_eq!(
            std::fs::read_to_string(work_tree.join("old/gone.txt")).unwrap(),
            "to be deleted\n"
        );
        assert_eq!(
            std::fs::read_to_string(work_tree.join("df")).unwrap(),
            "df file\n"
        );
        assert!(!work_tree.join("df~HEAD").exists());
        assert!(!work_tree.join("run.sh").exists());
        assert!(!work_tree.join("link").exists());
        assert_eq!(
            std::fs::read_to_string(work_tree.join("untracked.txt")).unwrap(),
            "keep me\n"
        );
        let disk_restored = Index::read(&repo_paths.index_path()).unwrap();
        assert!(!disk_restored.has_conflicts());
        assert_eq!(disk_restored.write_tree(&odb).unwrap(), t_ours);

        let _ = std::fs::remove_dir_all(&work_tree);
    }

    #[test]
    fn apply_merge_to_worktree_preserves_untouched_dirty_and_deleted_files() {
        use rgit_index_worktree::{status, IndexWriteOptions, StatData, StatusOptions, StatusState};
        use rgit_refs_config::{IgnoreStack, RefName, RefStore, RepoPaths};

        let unique = format!(
            "rgit-merge-dirty-preserve-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let work_tree = std::env::temp_dir().join(unique);
        let git_dir = work_tree.join(".git");
        std::fs::create_dir_all(git_dir.join("objects")).unwrap();
        std::fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
        std::fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();

        let repo_paths = RepoPaths::from_git_dir(&git_dir, Some(work_tree.clone())).unwrap();
        let odb = Odb::open(&repo_paths.object_dir()).unwrap();
        let refs = RefStore::open(&repo_paths).unwrap();

        let write_blob = |d: &[u8]| odb.write(ObjectKind::Blob, d).unwrap();
        let write_tree = |entries: &[(&str, FileMode, ObjectId)]| {
            let mut leaves = BTreeMap::new();
            for &(p, m, oid) in entries {
                leaves.insert(p.as_bytes().to_vec(), TreeLeaf { mode: m, oid });
            }
            write_tree_from_leaves(&odb, &leaves).unwrap()
        };
        let mut ts = 1_700_000_000i64;
        let mut write_commit = |tree: ObjectId, parents: Vec<ObjectId>, msg: &str| {
            ts += 60;
            let sig = Signature::new("T", "t@e.com", Timestamp::new(ts, 0));
            let c = Commit::new(tree, parents, sig.clone(), sig, Vec::new(), msg);
            odb.write(ObjectKind::Commit, &c.serialize()).unwrap()
        };

        let clean_blob = write_blob(b"clean\n");
        let notes_blob = write_blob(b"base notes\n");
        let racy_blob = write_blob(b"same size!\n");
        let deleted_blob = write_blob(b"will delete locally\n");
        let added_blob = write_blob(b"from side\n");

        let t_base = write_tree(&[
            ("clean.txt", FileMode::Regular, clean_blob),
            ("notes.txt", FileMode::Regular, notes_blob),
            ("racy.txt", FileMode::Regular, racy_blob),
            ("deleted.txt", FileMode::Regular, deleted_blob),
        ]);
        let t_side = write_tree(&[
            ("clean.txt", FileMode::Regular, clean_blob),
            ("notes.txt", FileMode::Regular, notes_blob),
            ("racy.txt", FileMode::Regular, racy_blob),
            ("deleted.txt", FileMode::Regular, deleted_blob),
            ("added.txt", FileMode::Regular, added_blob),
        ]);

        let c_base = write_commit(t_base, vec![], "base\n");
        let c_side = write_commit(t_side, vec![c_base], "side\n");

        refs.update(
            &RefName::new("refs/heads/main").unwrap(),
            &c_base,
            None,
            None,
        )
        .unwrap();

        // Materialize initial HEAD worktree + index.
        let mut init_res = MergeResult {
            status: MergeStatus::Clean,
            tree: Some(t_base),
            index: index_from_leaves(&flatten_tree(&odb, &t_base).unwrap()),
            conflicts: Vec::new(),
            messages: Vec::new(),
        };
        apply_merge_to_worktree(&repo_paths, &odb, &mut init_res).unwrap();

        // Locally modify `notes.txt`, delete `deleted.txt`, and simulate a racily-clean matching
        // stat on `racy.txt` (same-size content change whose cached stat matches on-disk metadata
        // while `is_entry_racy` is true).
        std::fs::write(work_tree.join("notes.txt"), b"precious local edit\n").unwrap();
        std::fs::remove_file(work_tree.join("deleted.txt")).unwrap();
        std::fs::write(work_tree.join("racy.txt"), b"SAME SIZE!\n").unwrap();
        {
            let mut disk_idx = Index::read(&repo_paths.index_path()).unwrap();
            let racy_meta = std::fs::symlink_metadata(work_tree.join("racy.txt")).unwrap();
            let racy_stat = StatData::from_metadata(&racy_meta);
            disk_idx.get_mut(b"racy.txt", 0).unwrap().set_stat(racy_stat);
            disk_idx
                .write_and_update_mtime(&repo_paths.index_path(), &IndexWriteOptions::default())
                .unwrap();
        }

        // Perform a clean (--no-ff / --no-commit style) 3-way merge that adds `added.txt` and
        // leaves `clean.txt`, `notes.txt`, `racy.txt`, and `deleted.txt` untouched.
        let mut res = merge_trees(&odb, Some(&t_base), &t_base, &t_side, &opts_head_side()).unwrap();
        assert_eq!(res.status, MergeStatus::Clean);
        apply_merge_to_worktree(&repo_paths, &odb, &mut res).unwrap();

        // Untouched locally modified / deleted files must NOT be overwritten or recreated.
        assert_eq!(
            std::fs::read_to_string(work_tree.join("notes.txt")).unwrap(),
            "precious local edit\n"
        );
        assert_eq!(
            std::fs::read_to_string(work_tree.join("racy.txt")).unwrap(),
            "SAME SIZE!\n"
        );
        assert!(!work_tree.join("deleted.txt").exists());
        assert_eq!(
            std::fs::read_to_string(work_tree.join("clean.txt")).unwrap(),
            "clean\n"
        );
        assert_eq!(
            std::fs::read_to_string(work_tree.join("added.txt")).unwrap(),
            "from side\n"
        );

        // `status` must still report `notes.txt`, `racy.txt`, and `deleted.txt` as dirty,
        // `added.txt` as staged-added, and `clean.txt` as clean.
        let mut idx = Index::read(&repo_paths.index_path()).unwrap();
        let report = status(
            &repo_paths,
            &odb,
            &refs,
            &mut idx,
            &IgnoreStack::new(),
            &StatusOptions::default(),
        )
        .unwrap();
        let by_path: BTreeMap<Vec<u8>, (StatusState, StatusState)> = report
            .entries
            .iter()
            .map(|e| (e.path.clone(), (e.index_state, e.worktree_state)))
            .collect();
        assert_eq!(
            by_path.get(b"notes.txt".as_slice()),
            Some(&(StatusState::Unmodified, StatusState::Modified))
        );
        assert_eq!(
            by_path.get(b"racy.txt".as_slice()),
            Some(&(StatusState::Unmodified, StatusState::Modified))
        );
        assert_eq!(
            by_path.get(b"deleted.txt".as_slice()),
            Some(&(StatusState::Unmodified, StatusState::Deleted))
        );
        assert_eq!(
            by_path.get(b"added.txt".as_slice()),
            Some(&(StatusState::Added, StatusState::Unmodified))
        );
        assert!(!by_path.contains_key(b"clean.txt".as_slice()));

        // Now write MERGE_* state (paused `--no-commit` merge) and abort: `added.txt` must be
        // removed while `notes.txt`, `racy.txt`, and `deleted.txt` preserve local worktree state.
        let state = MergeState::from_merge_result(
            Some(c_base),
            c_side,
            "Merge branch 'side'",
            true,
            &res,
        );
        write_merge_state(&repo_paths, &state).unwrap();
        let mut restored = abort_merge(&repo_paths, &odb).unwrap();
        assert!(!is_merge_in_progress(&repo_paths));
        assert!(git_dir.join("ORIG_HEAD").exists());
        assert!(!work_tree.join("added.txt").exists());
        assert_eq!(
            std::fs::read_to_string(work_tree.join("notes.txt")).unwrap(),
            "precious local edit\n"
        );
        assert_eq!(
            std::fs::read_to_string(work_tree.join("racy.txt")).unwrap(),
            "SAME SIZE!\n"
        );
        assert!(!work_tree.join("deleted.txt").exists());

        let report_after = status(
            &repo_paths,
            &odb,
            &refs,
            &mut restored,
            &IgnoreStack::new(),
            &StatusOptions::default(),
        )
        .unwrap();
        let after_by_path: BTreeMap<Vec<u8>, (StatusState, StatusState)> = report_after
            .entries
            .iter()
            .map(|e| (e.path.clone(), (e.index_state, e.worktree_state)))
            .collect();
        assert_eq!(
            after_by_path.get(b"notes.txt".as_slice()),
            Some(&(StatusState::Unmodified, StatusState::Modified))
        );
        assert_eq!(
            after_by_path.get(b"racy.txt".as_slice()),
            Some(&(StatusState::Unmodified, StatusState::Modified))
        );
        assert_eq!(
            after_by_path.get(b"deleted.txt".as_slice()),
            Some(&(StatusState::Unmodified, StatusState::Deleted))
        );
        assert!(!after_by_path.contains_key(b"added.txt".as_slice()));
        assert!(!after_by_path.contains_key(b"clean.txt".as_slice()));

        let _ = std::fs::remove_dir_all(&work_tree);
    }

    #[test]
    fn abort_merge_refuses_edited_merged_files_preserves_untouched_dirty_and_cleans_df_displaced() {
        use rgit_index_worktree::{status, IndexWriteOptions, StatusOptions, StatusState};
        use rgit_refs_config::{IgnoreStack, RefName, RefStore, RepoPaths};

        let unique = format!(
            "rgit-merge-abort-guards-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let work_tree = std::env::temp_dir().join(unique);
        let git_dir = work_tree.join(".git");
        std::fs::create_dir_all(git_dir.join("objects")).unwrap();
        std::fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
        std::fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();

        let repo_paths = RepoPaths::from_git_dir(&git_dir, Some(work_tree.clone())).unwrap();
        let odb = Odb::open(&repo_paths.object_dir()).unwrap();
        let refs = RefStore::open(&repo_paths).unwrap();

        let write_blob = |d: &[u8]| odb.write(ObjectKind::Blob, d).unwrap();
        let write_tree = |entries: &[(&str, FileMode, ObjectId)]| {
            let mut leaves = BTreeMap::new();
            for &(p, m, oid) in entries {
                leaves.insert(p.as_bytes().to_vec(), TreeLeaf { mode: m, oid });
            }
            write_tree_from_leaves(&odb, &leaves).unwrap()
        };
        let mut ts = 1_700_000_000i64;
        let mut write_commit = |tree: ObjectId, parents: Vec<ObjectId>, msg: &str| {
            ts += 60;
            let sig = Signature::new("T", "t@e.com", Timestamp::new(ts, 0));
            let c = Commit::new(tree, parents, sig.clone(), sig, Vec::new(), msg);
            odb.write(ObjectKind::Commit, &c.serialize()).unwrap()
        };

        let shared_base = write_blob(b"line1\nbase\nline3\n");
        let shared_ours = write_blob(b"line1\nours\nline3\n");
        let shared_theirs = write_blob(b"line1\ntheirs\nline3\n");
        let notes_base = write_blob(b"base notes\n");
        let mod_base = write_blob(b"base mod\n");
        let mod_theirs = write_blob(b"theirs mod\n");
        let del_base = write_blob(b"to be deleted by merge\n");
        let added_theirs = write_blob(b"added by side\n");
        let df_file = write_blob(b"df file\n");
        let df_sub = write_blob(b"df sub\n");

        let t_base = write_tree(&[
            ("shared.txt", FileMode::Regular, shared_base),
            ("notes.txt", FileMode::Regular, notes_base),
            ("mod.txt", FileMode::Regular, mod_base),
            ("del.txt", FileMode::Regular, del_base),
        ]);
        let t_ours = write_tree(&[
            ("shared.txt", FileMode::Regular, shared_ours),
            ("notes.txt", FileMode::Regular, notes_base),
            ("mod.txt", FileMode::Regular, mod_base),
            ("del.txt", FileMode::Regular, del_base),
            ("df", FileMode::Regular, df_file),
        ]);
        let t_theirs = write_tree(&[
            ("shared.txt", FileMode::Regular, shared_theirs),
            ("notes.txt", FileMode::Regular, notes_base),
            ("mod.txt", FileMode::Regular, mod_theirs),
            ("added.txt", FileMode::Regular, added_theirs),
            ("df/sub.txt", FileMode::Regular, df_sub),
        ]);

        let c_base = write_commit(t_base, vec![], "base\n");
        let c_ours = write_commit(t_ours, vec![c_base], "ours\n");
        let c_theirs = write_commit(t_theirs, vec![c_base], "theirs\n");

        refs.update(
            &RefName::new("refs/heads/main").unwrap(),
            &c_ours,
            None,
            None,
        )
        .unwrap();

        let mut init_res = MergeResult {
            status: MergeStatus::Clean,
            tree: Some(t_ours),
            index: index_from_leaves(&flatten_tree(&odb, &t_ours).unwrap()),
            conflicts: Vec::new(),
            messages: Vec::new(),
        };
        apply_merge_to_worktree(&repo_paths, &odb, &mut init_res).unwrap();

        // Plant a local edit on untouched `notes.txt` and an untracked file before merging.
        std::fs::write(work_tree.join("notes.txt"), b"precious local edit\n").unwrap();
        std::fs::write(work_tree.join("untracked.txt"), b"keep me\n").unwrap();

        // Run conflicting merge and materialize worktree + MERGE_* state.
        let mut res = merge_commits(&odb, &c_ours, &c_theirs, &opts_head_side()).unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        apply_merge_to_worktree(&repo_paths, &odb, &mut res).unwrap();
        let state = MergeState::from_merge_result(
            Some(c_ours),
            c_theirs,
            "Merge branch 'side'",
            false,
            &res,
        );
        write_merge_state(&repo_paths, &state).unwrap();

        // `apply_merge_to_worktree` must have preserved `notes.txt` while writing merge outputs.
        assert_eq!(
            std::fs::read_to_string(work_tree.join("notes.txt")).unwrap(),
            "precious local edit\n"
        );
        assert_eq!(
            std::fs::read_to_string(work_tree.join("added.txt")).unwrap(),
            "added by side\n"
        );
        assert_eq!(
            std::fs::read_to_string(work_tree.join("mod.txt")).unwrap(),
            "theirs mod\n"
        );
        assert!(!work_tree.join("del.txt").exists());
        assert_eq!(
            std::fs::read_to_string(work_tree.join("df~HEAD")).unwrap(),
            "df file\n"
        );
        assert_eq!(
            std::fs::read_to_string(work_tree.join("df/sub.txt")).unwrap(),
            "df sub\n"
        );

        // 1) User edits merge-added `added.txt` -> `abort_merge` MUST refuse without clobbering.
        std::fs::write(work_tree.join("added.txt"), b"user edited added\n").unwrap();
        assert!(abort_merge(&repo_paths, &odb).is_err());
        assert!(is_merge_in_progress(&repo_paths));
        assert!(git_dir.join("AUTO_MERGE").exists());
        assert_eq!(
            std::fs::read_to_string(work_tree.join("added.txt")).unwrap(),
            "user edited added\n"
        );
        assert_eq!(
            std::fs::read_to_string(work_tree.join("notes.txt")).unwrap(),
            "precious local edit\n"
        );
        // Restore `added.txt` to its merged content.
        std::fs::write(work_tree.join("added.txt"), b"added by side\n").unwrap();

        // 2) User edits merge-modified `mod.txt` -> `abort_merge` MUST refuse.
        std::fs::write(work_tree.join("mod.txt"), b"user edited mod\n").unwrap();
        assert!(abort_merge(&repo_paths, &odb).is_err());
        assert!(is_merge_in_progress(&repo_paths));
        assert_eq!(
            std::fs::read_to_string(work_tree.join("mod.txt")).unwrap(),
            "user edited mod\n"
        );
        std::fs::write(work_tree.join("mod.txt"), b"theirs mod\n").unwrap();

        // 3) User recreates merge-deleted `del.txt` as an untracked file -> `abort_merge` MUST refuse.
        std::fs::write(work_tree.join("del.txt"), b"untracked recreation\n").unwrap();
        assert!(abort_merge(&repo_paths, &odb).is_err());
        assert!(is_merge_in_progress(&repo_paths));
        assert_eq!(
            std::fs::read_to_string(work_tree.join("del.txt")).unwrap(),
            "untracked recreation\n"
        );
        std::fs::remove_file(work_tree.join("del.txt")).unwrap();

        // 4) Edit unmerged `shared.txt` (allowed by `git reset --merge`) AND drop displaced
        //    `df~HEAD` from the index (so only `AUTO_MERGE` still records it), then abort.
        std::fs::write(work_tree.join("shared.txt"), b"manual conflict edit\n").unwrap();
        {
            let mut idx = Index::read(&repo_paths.index_path()).unwrap();
            idx.remove(b"df~HEAD", None);
            idx.write_and_update_mtime(&repo_paths.index_path(), &IndexWriteOptions::default())
                .unwrap();
        }

        let mut restored = abort_merge(&repo_paths, &odb).unwrap();
        assert!(!is_merge_in_progress(&repo_paths));
        assert!(!restored.has_conflicts());
        assert!(!git_dir.join("AUTO_MERGE").exists());
        assert_eq!(
            std::fs::read_to_string(git_dir.join("ORIG_HEAD")).unwrap(),
            format!("{}\n", c_ours.to_hex())
        );

        // Untouched dirty `notes.txt` and untracked file survive; all merge-touched paths and
        // D/F displaced `df~HEAD` are cleanly restored/removed.
        assert_eq!(
            std::fs::read_to_string(work_tree.join("notes.txt")).unwrap(),
            "precious local edit\n"
        );
        assert_eq!(
            std::fs::read_to_string(work_tree.join("untracked.txt")).unwrap(),
            "keep me\n"
        );
        assert_eq!(
            std::fs::read_to_string(work_tree.join("shared.txt")).unwrap(),
            "line1\nours\nline3\n"
        );
        assert_eq!(
            std::fs::read_to_string(work_tree.join("mod.txt")).unwrap(),
            "base mod\n"
        );
        assert_eq!(
            std::fs::read_to_string(work_tree.join("del.txt")).unwrap(),
            "to be deleted by merge\n"
        );
        assert_eq!(
            std::fs::read_to_string(work_tree.join("df")).unwrap(),
            "df file\n"
        );
        assert!(!work_tree.join("added.txt").exists());
        assert!(!work_tree.join("df~HEAD").exists());
        assert!(!work_tree.join("df/sub.txt").exists());

        assert_eq!(restored.write_tree(&odb).unwrap(), t_ours);

        let report = status(
            &repo_paths,
            &odb,
            &refs,
            &mut restored,
            &IgnoreStack::new(),
            &StatusOptions {
                untracked: Some(1),
                ..StatusOptions::default()
            },
        )
        .unwrap();
        let by_path: BTreeMap<Vec<u8>, (StatusState, StatusState)> = report
            .entries
            .iter()
            .map(|e| (e.path.clone(), (e.index_state, e.worktree_state)))
            .collect();
        assert_eq!(
            by_path.get(b"notes.txt".as_slice()),
            Some(&(StatusState::Unmodified, StatusState::Modified))
        );
        assert_eq!(
            by_path.get(b"untracked.txt".as_slice()),
            Some(&(StatusState::Untracked, StatusState::Untracked))
        );
        assert_eq!(by_path.len(), 2);

        let _ = std::fs::remove_dir_all(&work_tree);
    }

    #[test]
    fn apply_merge_and_abort_preserve_untouched_dirty_after_mixed_reset_zeroed_stat() {
        use crate::reset::{reset, ResetKind, ResetOptions};
        use rgit_index_worktree::{
            add_paths, status, AddOptions, StatusOptions, StatusState,
        };
        use rgit_refs_config::{IgnoreStack, RefName, RefStore, RepoPaths};

        let unique = format!(
            "rgit-merge-t7611-mixed-reset-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let work_tree = std::env::temp_dir().join(unique);
        let git_dir = work_tree.join(".git");
        std::fs::create_dir_all(git_dir.join("objects")).unwrap();
        std::fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
        std::fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();

        let repo_paths = RepoPaths::from_git_dir(&git_dir, Some(work_tree.clone())).unwrap();
        let odb = Odb::open(&repo_paths.object_dir()).unwrap();
        let refs = RefStore::open(&repo_paths).unwrap();

        let write_blob = |d: &[u8]| odb.write(ObjectKind::Blob, d).unwrap();
        let write_tree = |entries: &[(&str, FileMode, ObjectId)]| {
            let mut leaves = BTreeMap::new();
            for &(p, m, oid) in entries {
                leaves.insert(p.as_bytes().to_vec(), TreeLeaf { mode: m, oid });
            }
            write_tree_from_leaves(&odb, &leaves).unwrap()
        };
        let mut ts = 1_700_000_000i64;
        let mut write_commit = |tree: ObjectId, parents: Vec<ObjectId>, msg: &str| {
            ts += 60;
            let sig = Signature::new("T", "t@e.com", Timestamp::new(ts, 0));
            let c = Commit::new(tree, parents, sig.clone(), sig, Vec::new(), msg);
            odb.write(ObjectKind::Commit, &c.serialize()).unwrap()
        };

        let foo_base = write_blob(b"foo\n");
        let bar_base = write_blob(b"bar\n");
        let baz_base = write_blob(b"baz\n");
        let baz_main = write_blob(b"bazz\n");
        let bar_clean = write_blob(b"bart\n");
        let bar_conf = write_blob(b"barf\n");
        let baz_conf = write_blob(b"bazf\n");

        let t_init = write_tree(&[
            ("foo", FileMode::Regular, foo_base),
            ("bar", FileMode::Regular, bar_base),
            ("baz", FileMode::Regular, baz_base),
        ]);
        let t_main = write_tree(&[
            ("foo", FileMode::Regular, foo_base),
            ("bar", FileMode::Regular, bar_base),
            ("baz", FileMode::Regular, baz_main),
        ]);
        let t_clean = write_tree(&[
            ("foo", FileMode::Regular, foo_base),
            ("bar", FileMode::Regular, bar_clean),
            ("baz", FileMode::Regular, baz_base),
        ]);
        let t_conf = write_tree(&[
            ("foo", FileMode::Regular, foo_base),
            ("bar", FileMode::Regular, bar_conf),
            ("baz", FileMode::Regular, baz_conf),
        ]);

        let c_init = write_commit(t_init, vec![], "initial\n");
        let c_main = write_commit(t_main, vec![c_init], "second\n");
        let c_clean = write_commit(t_clean, vec![c_init], "clean\n");
        let c_conf = write_commit(t_conf, vec![c_init], "conflict\n");

        refs.update(
            &RefName::new("refs/heads/main").unwrap(),
            &c_main,
            None,
            None,
        )
        .unwrap();

        // Initial checkout of `main`.
        let mut init_res = MergeResult {
            status: MergeStatus::Clean,
            tree: Some(t_main),
            index: index_from_leaves(&flatten_tree(&odb, &t_main).unwrap()),
            conflicts: Vec::new(),
            messages: Vec::new(),
        };
        apply_merge_to_worktree(&repo_paths, &odb, &mut init_res).unwrap();

        for (label, target_commit, expected_status) in [
            ("clean_branch", c_clean, MergeStatus::Clean),
            ("conflict_branch", c_conf, MergeStatus::Conflicts),
        ] {
            // Exact t7611 sequence: edit `foo`, stage it, then `reset --mixed HEAD` so `foo`
            // returns to HEAD's OID/mode with zeroed `StatData` while preserving the worktree edit.
            std::fs::write(work_tree.join("foo"), b"foo\nxyzzy\n").unwrap();
            let mut idx = Index::read(&repo_paths.index_path()).unwrap();
            add_paths(
                &repo_paths,
                &odb,
                &mut idx,
                &IgnoreStack::new(),
                &[std::path::PathBuf::from("foo")],
                &AddOptions::default(),
            )
            .unwrap();
            reset(
                &repo_paths,
                &odb,
                &refs,
                &mut idx,
                &ResetOptions {
                    kind: ResetKind::Mixed,
                    target: None,
                    pathspec: None,
                    record_orig_head: true,
                },
            )
            .unwrap();

            let disk_before = Index::read(&repo_paths.index_path()).unwrap();
            assert!(
                disk_before.get(b"foo", 0).unwrap().stat().is_zero(),
                "{label}: reset --mixed must leave zeroed stat on foo"
            );
            assert_eq!(
                std::fs::read_to_string(work_tree.join("foo")).unwrap(),
                "foo\nxyzzy\n"
            );

            // Run merge and materialize worktree + MERGE_* state.
            let mut res = merge_commits(
                &odb,
                &c_main,
                &target_commit,
                &MergeOptions {
                    ours_label: "HEAD".to_string(),
                    theirs_label: label.to_string(),
                    ..MergeOptions::default()
                },
            )
            .unwrap();
            assert_eq!(res.status, expected_status);
            apply_merge_to_worktree(&repo_paths, &odb, &mut res).unwrap();
            let state = MergeState::from_merge_result(
                Some(c_main),
                target_commit,
                format!("Merge branch '{label}'"),
                false,
                &res,
            );
            write_merge_state(&repo_paths, &state).unwrap();

            // Local edit on untouched `foo` must survive `apply_merge_to_worktree`.
            assert_eq!(
                std::fs::read_to_string(work_tree.join("foo")).unwrap(),
                "foo\nxyzzy\n",
                "{label}: apply_merge_to_worktree clobbered zeroed-stat dirty foo"
            );
            let mut during_idx = Index::read(&repo_paths.index_path()).unwrap();
            assert!(during_idx.get(b"foo", 0).unwrap().stat().is_zero());
            let during_report = status(
                &repo_paths,
                &odb,
                &refs,
                &mut during_idx,
                &IgnoreStack::new(),
                &StatusOptions::default(),
            )
            .unwrap();
            let foo_during = during_report
                .entries
                .iter()
                .find(|e| e.path == b"foo")
                .map(|e| (e.index_state, e.worktree_state));
            assert_eq!(
                foo_during,
                Some((StatusState::Unmodified, StatusState::Modified)),
                "{label}: foo must remain worktree-modified during paused merge"
            );

            // Abort merge: `foo` keeps local edit, while `bar` and `baz` restore to `main`.
            let mut restored = abort_merge(&repo_paths, &odb).unwrap();
            assert!(!is_merge_in_progress(&repo_paths));
            assert_eq!(
                std::fs::read_to_string(work_tree.join("foo")).unwrap(),
                "foo\nxyzzy\n",
                "{label}: abort_merge clobbered foo"
            );
            assert_eq!(
                std::fs::read_to_string(work_tree.join("bar")).unwrap(),
                "bar\n"
            );
            assert_eq!(
                std::fs::read_to_string(work_tree.join("baz")).unwrap(),
                "bazz\n"
            );

            let after_report = status(
                &repo_paths,
                &odb,
                &refs,
                &mut restored,
                &IgnoreStack::new(),
                &StatusOptions::default(),
            )
            .unwrap();
            let after_by_path: BTreeMap<Vec<u8>, (StatusState, StatusState)> = after_report
                .entries
                .iter()
                .map(|e| (e.path.clone(), (e.index_state, e.worktree_state)))
                .collect();
            assert_eq!(
                after_by_path.get(b"foo".as_slice()),
                Some(&(StatusState::Unmodified, StatusState::Modified))
            );
            assert_eq!(after_by_path.len(), 1);
        }

        let _ = std::fs::remove_dir_all(&work_tree);
    }

    #[test]
    fn apply_merge_to_worktree_consecutive_call_preserves_racy_zeroed_dirty_file() {
        use rgit_index_worktree::{
            status, IndexWriteOptions, StatData, StatusOptions, StatusState,
        };
        use rgit_refs_config::{IgnoreStack, RefName, RefStore, RepoPaths};

        let unique = format!(
            "rgit-merge-racy-second-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let work_tree = std::env::temp_dir().join(unique);
        let git_dir = work_tree.join(".git");
        std::fs::create_dir_all(git_dir.join("objects")).unwrap();
        std::fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
        std::fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();

        let repo_paths = RepoPaths::from_git_dir(&git_dir, Some(work_tree.clone())).unwrap();
        let odb = Odb::open(&repo_paths.object_dir()).unwrap();
        let refs = RefStore::open(&repo_paths).unwrap();

        let write_blob = |d: &[u8]| odb.write(ObjectKind::Blob, d).unwrap();
        let write_tree = |entries: &[(&str, FileMode, ObjectId)]| {
            let mut leaves = BTreeMap::new();
            for &(p, m, oid) in entries {
                leaves.insert(p.as_bytes().to_vec(), TreeLeaf { mode: m, oid });
            }
            write_tree_from_leaves(&odb, &leaves).unwrap()
        };
        let sig = Signature::new("T", "t@e.com", Timestamp::new(1_700_000_000, 0));

        let racy_blob = write_blob(b"same size!\n");
        let side1_blob = write_blob(b"from side1\n");
        let side2_blob = write_blob(b"from side2\n");

        let t_base = write_tree(&[("racy.txt", FileMode::Regular, racy_blob)]);
        let t_side1 = write_tree(&[
            ("racy.txt", FileMode::Regular, racy_blob),
            ("side1.txt", FileMode::Regular, side1_blob),
        ]);
        let t_side2 = write_tree(&[
            ("racy.txt", FileMode::Regular, racy_blob),
            ("side1.txt", FileMode::Regular, side1_blob),
            ("side2.txt", FileMode::Regular, side2_blob),
        ]);

        let c_base = odb
            .write(
                ObjectKind::Commit,
                &Commit::new(t_base, vec![], sig.clone(), sig, Vec::new(), "base\n").serialize(),
            )
            .unwrap();
        refs.update(
            &RefName::new("refs/heads/main").unwrap(),
            &c_base,
            None,
            None,
        )
        .unwrap();

        let mut init_res = MergeResult {
            status: MergeStatus::Clean,
            tree: Some(t_base),
            index: index_from_leaves(&flatten_tree(&odb, &t_base).unwrap()),
            conflicts: Vec::new(),
            messages: Vec::new(),
        };
        apply_merge_to_worktree(&repo_paths, &odb, &mut init_res).unwrap();

        // Write a same-size edit to `racy.txt` and write a non-smudged index whose mtime equals
        // `racy.txt`'s mtime, so `old_stat.matches(&cur_stat)` AND `old_index.is_entry_racy(...)`
        // are both true on the first `apply_merge_to_worktree`.
        std::fs::write(work_tree.join("racy.txt"), b"SAME SIZE!\n").unwrap();
        {
            let racy_meta = std::fs::symlink_metadata(work_tree.join("racy.txt")).unwrap();
            let mut fresh_idx = index_from_leaves(&flatten_tree(&odb, &t_base).unwrap());
            fresh_idx
                .get_mut(b"racy.txt", 0)
                .unwrap()
                .set_stat(StatData::from_metadata(&racy_meta));
            fresh_idx
                .write(&repo_paths.index_path(), &IndexWriteOptions::default())
                .unwrap();
            std::fs::OpenOptions::new()
                .write(true)
                .open(&repo_paths.index_path())
                .unwrap()
                .set_modified(racy_meta.modified().unwrap())
                .unwrap();
        }

        // First merge: preserves `racy.txt` on disk and zeros its racily-clean StatData.
        let mut res1 =
            merge_trees(&odb, Some(&t_base), &t_base, &t_side1, &opts_head_side()).unwrap();
        apply_merge_to_worktree(&repo_paths, &odb, &mut res1).unwrap();
        assert_eq!(
            std::fs::read_to_string(work_tree.join("racy.txt")).unwrap(),
            "SAME SIZE!\n"
        );
        let idx_after_first = Index::read(&repo_paths.index_path()).unwrap();
        assert!(
            idx_after_first.get(b"racy.txt", 0).unwrap().stat().is_zero(),
            "first apply_merge_to_worktree must zero racily-clean stat"
        );

        // Second merge while `racy.txt` has zeroed StatData: must STILL preserve `racy.txt`.
        let mut res2 =
            merge_trees(&odb, Some(&t_side1), &t_side1, &t_side2, &opts_head_side()).unwrap();
        apply_merge_to_worktree(&repo_paths, &odb, &mut res2).unwrap();
        assert_eq!(
            std::fs::read_to_string(work_tree.join("racy.txt")).unwrap(),
            "SAME SIZE!\n"
        );
        assert_eq!(
            std::fs::read_to_string(work_tree.join("side2.txt")).unwrap(),
            "from side2\n"
        );

        let mut idx_after_second = Index::read(&repo_paths.index_path()).unwrap();
        assert!(idx_after_second
            .get(b"racy.txt", 0)
            .unwrap()
            .stat()
            .is_zero());

        let report = status(
            &repo_paths,
            &odb,
            &refs,
            &mut idx_after_second,
            &IgnoreStack::new(),
            &StatusOptions::default(),
        )
        .unwrap();
        let racy_state = report
            .entries
            .iter()
            .find(|e| e.path == b"racy.txt")
            .map(|e| (e.index_state, e.worktree_state));
        assert_eq!(
            racy_state,
            Some((StatusState::Unmodified, StatusState::Modified))
        );

        let _ = std::fs::remove_dir_all(&work_tree);
    }
}
