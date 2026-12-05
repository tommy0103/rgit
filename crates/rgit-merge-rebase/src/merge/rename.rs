//! Rename detection and pairing for the `ort` three-way tree merge engine.
//!
//! Hidden invariants:
//! - Every detected rename `src -> dst` satisfies `src ∈ base \ side` and `dst ∈ side \ base`,
//!   so the sets of rename sources and rename destinations are strictly disjoint across both
//!   sides. Consequently, every destination path receives at most one `ours` contribution and
//!   at most one `theirs` contribution, guaranteeing acyclic, deterministic pairing.
//! - Content/mode merges performed before a rename collision (`RenameRename` 1-to-2,
//!   `RenameAdd`, `RenameRename` 2-to-1) bump conflict marker size by `+1` and qualify marker
//!   labels with `:<path>`, matching upstream Git 2.39.5 `merge-ort`.

use super::{
    file_type, merge_regular_leaf_pair, FileType, MergeContext, MergeOptions, MergeSideTag,
    TreeLeaf,
};
use crate::conflict::{
    format_auto_merging, format_binary_warning, format_rename_delete_conflict, ConflictPath,
};
use crate::error::Result;
use rgit_odb_pack::Odb;
use rgit_refs_config::AttributeStack;
use rgit_revwalk_diff::{
    detect_renames_with_odb, DiffFile, DiffOptions, DiffStatus, RenameOptions,
};
use std::collections::{BTreeMap, BTreeSet};

/// One target path's prepared merge task after rename detection and pairing.
#[derive(Clone, Debug)]
pub(super) enum MergeEntry {
    /// Standard 3-way resolution (covers untouched/modified/added/deleted paths, 1-sided
    /// rename+modify, identical 2-sided renames, and Add/Add / Rename+Add / 2-to-1 collisions).
    Standard {
        base: Option<TreeLeaf>,
        ours: Option<TreeLeaf>,
        theirs: Option<TreeLeaf>,
        /// Optional `(ours_path, base_path, theirs_path)` used to emit `<label>:<path>` markers
        /// and binary warnings on 1-sided rename conflicts.
        rename_paths: Option<(Vec<u8>, Vec<u8>, Vec<u8>)>,
        /// Which side renamed into this path (for D/F displacement attribution when clean or
        /// conflicted).
        renamed_side: Option<MergeSideTag>,
    },
    /// One side's standalone destination of a 1-to-2 `Rename/Rename` conflict (`ours -> dst_o`
    /// or `theirs -> dst_t`) when the opposite side has no entry at that destination.
    ///
    /// Emits stage 2 (if `Ours`) or stage 3 (if `Theirs`) with no stage 1 (stage 1 lives at the
    /// base source path), and participates in D/F collision displacement.
    RenameRenameDest {
        side: MergeSideTag,
        leaf: TreeLeaf,
    },
    /// Standalone `Rename/Delete` conflict (`old_path -> dst` on `kept_side`, deleted on the
    /// opposite side, with no entry from the opposite side at `dst`).
    RenameDelete {
        old_path: Vec<u8>,
        base: TreeLeaf,
        kept_leaf: TreeLeaf,
        kept_side: MergeSideTag,
    },
    /// Forced `Modify/Delete` conflict (used when a 1-sided rename's base source was replaced by
    /// a distinct `FileType` on the opposite side; conflicts even if content was unchanged).
    ForceModifyDelete {
        base: TreeLeaf,
        kept_leaf: TreeLeaf,
        kept_side: MergeSideTag,
    },
}

/// Complete rename-aware work plan handed from Phase 3 into Phase 4/5.
#[derive(Clone, Debug, Default)]
pub(super) struct MergeWorkPlan {
    /// Per-target-path merge tasks (sorted lexicographically by path).
    pub entries: BTreeMap<Vec<u8>, MergeEntry>,
    /// Stage-1-only index entries recorded at old base paths for 1-to-2 `Rename/Rename`.
    pub pre_stage1: Vec<(Vec<u8>, TreeLeaf)>,
    /// Rename-level conflicts already finalized during pairing (e.g. 1-to-2 `Rename/Rename`,
    /// or `Rename/Delete` that also collided with an addition at the destination).
    pub pre_conflicts: Vec<ConflictPath>,
    /// Per-path diagnostic messages keyed by path so final output follows `merge-ort` sorted
    /// path order.
    pub path_messages: BTreeMap<Vec<u8>, Vec<String>>,
    /// Set when an inner rename merge had conflicts even if subsequent outer pairing looked clean.
    pub force_conflict_status: bool,
}

impl MergeWorkPlan {
    fn push_msg(&mut self, path: &[u8], msg: String) {
        self.path_messages
            .entry(path.to_vec())
            .or_default()
            .push(msg);
    }
}

/// One side's resolved contribution arriving at a destination path `dst`.
#[derive(Clone, Debug)]
enum DestContrib {
    /// Direct non-rename addition (`dst ∈ side \ base`).
    DirectAdd(TreeLeaf),
    /// Destination half of a 1-to-2 `Rename/Rename` conflict.
    RenameRename1to2(TreeLeaf),
    /// Destination of a `Rename/Delete` conflict (where the other side deleted `src`).
    RenameDelete {
        old_path: Vec<u8>,
        base: TreeLeaf,
        leaf: TreeLeaf,
    },
    /// Destination of a 1-sided rename where the other side replaced `src` with a different
    /// `FileType` (treated as Modify/Delete at `dst`, or collided if other side also populated `dst`).
    RenameTypeDeleted {
        base: TreeLeaf,
        leaf: TreeLeaf,
    },
    /// Destination of a 1-sided rename where the other side kept `src` (same `FileType`).
    OneSidedRename {
        src_path: Vec<u8>,
        base: TreeLeaf,
        ren_leaf: TreeLeaf,
        other_leaf: TreeLeaf,
    },
}

/// Formats Git 2.39.5's nested-collision warning when a 1-sided rename with content conflicts
/// collides with another file at its destination.
fn format_rename_involved_in_collision(src: &[u8], dst: &[u8]) -> String {
    format!(
        "CONFLICT (rename involved in collision): rename of {} -> {} has content conflicts AND collides with another path; this may result in nested conflict markers.",
        String::from_utf8_lossy(src),
        String::from_utf8_lossy(dst)
    )
}

/// Builds the full rename-aware [`MergeWorkPlan`] from flattened `base`, `ours`, and `theirs` trees.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_merge_work_plan(
    odb: &Odb,
    base_leaves: &BTreeMap<Vec<u8>, TreeLeaf>,
    ours_leaves: &BTreeMap<Vec<u8>, TreeLeaf>,
    theirs_leaves: &BTreeMap<Vec<u8>, TreeLeaf>,
    options: &MergeOptions,
    ctx: &MergeContext,
    attrs: &AttributeStack,
) -> Result<MergeWorkPlan> {
    if !options.detect_renames || base_leaves.is_empty() {
        return Ok(build_plain_work_plan(base_leaves, ours_leaves, theirs_leaves));
    }

    let ours_renames = detect_side_renames(odb, base_leaves, ours_leaves, options)?;
    let theirs_renames = detect_side_renames(odb, base_leaves, theirs_leaves, options)?;

    if ours_renames.is_empty() && theirs_renames.is_empty() {
        return Ok(build_plain_work_plan(base_leaves, ours_leaves, theirs_leaves));
    }

    let mut plan = MergeWorkPlan::default();

    // Track paths consumed by rename pairing so they are not re-added in the plain pass.
    let mut consumed_base: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut consumed_ours: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut consumed_theirs: BTreeSet<Vec<u8>> = BTreeSet::new();

    // Per-destination slots for paths touched by at least one rename (each dst ∉ base).
    let mut dest_ours: BTreeMap<Vec<u8>, DestContrib> = BTreeMap::new();
    let mut dest_theirs: BTreeMap<Vec<u8>, DestContrib> = BTreeMap::new();

    // Collect all renamed base sources in deterministic sorted order.
    let mut all_sources: BTreeSet<Vec<u8>> = BTreeSet::new();
    for src in ours_renames.keys() {
        all_sources.insert(src.clone());
    }
    for src in theirs_renames.keys() {
        all_sources.insert(src.clone());
    }

    for src in all_sources {
        let base_leaf = base_leaves[&src];
        let o_dst = ours_renames.get(&src);
        let t_dst = theirs_renames.get(&src);

        match (o_dst, t_dst) {
            // ---------------------------------------------------------------
            // Case R1: Identical 2-sided rename (src -> dst on BOTH sides).
            // ---------------------------------------------------------------
            (Some(dst_o), Some(dst_t)) if dst_o == dst_t => {
                let dst = dst_o.clone();
                let o_leaf = ours_leaves[&dst];
                let t_leaf = theirs_leaves[&dst];
                consumed_base.insert(src);
                consumed_ours.insert(dst.clone());
                consumed_theirs.insert(dst.clone());
                plan.entries.insert(
                    dst,
                    MergeEntry::Standard {
                        base: Some(base_leaf),
                        ours: Some(o_leaf),
                        theirs: Some(t_leaf),
                        rename_paths: None,
                        renamed_side: None,
                    },
                );
            }

            // ---------------------------------------------------------------
            // Case R2: Rename/Rename (1-to-2): src -> dst_o (ours) and dst_t (theirs).
            // ---------------------------------------------------------------
            (Some(dst_o), Some(dst_t)) => {
                let dst_o = dst_o.clone();
                let dst_t = dst_t.clone();
                let o_leaf = ours_leaves[&dst_o];
                let t_leaf = theirs_leaves[&dst_t];

                consumed_base.insert(src.clone());
                consumed_ours.insert(dst_o.clone());
                consumed_theirs.insert(dst_t.clone());

                let (ours_out, theirs_out) = merge_1to2_content(
                    odb,
                    &src,
                    &dst_o,
                    &dst_t,
                    base_leaf,
                    o_leaf,
                    t_leaf,
                    options,
                    ctx,
                    attrs,
                    &mut plan,
                )?;

                let cp = ConflictPath::rename_rename_1to2(
                    src.clone(),
                    &dst_o,
                    &dst_t,
                    base_leaf.as_stage_tuple(),
                    ours_out.as_stage_tuple(),
                    theirs_out.as_stage_tuple(),
                    &ctx.ours_label,
                    &ctx.theirs_label,
                );
                if !ctx.is_virtual() {
                    plan.push_msg(&src, cp.message.clone());
                }
                plan.pre_stage1.push((src, base_leaf));
                plan.pre_conflicts.push(cp);

                dest_ours.insert(dst_o, DestContrib::RenameRename1to2(ours_out));
                dest_theirs.insert(dst_t, DestContrib::RenameRename1to2(theirs_out));
            }

            // ---------------------------------------------------------------
            // Case R3: 1-sided rename on `ours` (src -> dst_o).
            // ---------------------------------------------------------------
            (Some(dst_o), None) => {
                let dst = dst_o.clone();
                let o_leaf = ours_leaves[&dst];
                consumed_base.insert(src.clone());
                consumed_ours.insert(dst.clone());

                match theirs_leaves.get(&src).copied() {
                    None => {
                        // Theirs deleted `src` -> Rename/Delete.
                        dest_ours.insert(
                            dst,
                            DestContrib::RenameDelete {
                                old_path: src,
                                base: base_leaf,
                                leaf: o_leaf,
                            },
                        );
                    }
                    Some(t_src_leaf) if file_type(t_src_leaf.mode) != file_type(base_leaf.mode) => {
                        // Theirs replaced `src` with a different FileType: keep theirs' new type
                        // cleanly at `src` (base was consumed so `src` resolves as a clean add of
                        // `theirs[src]`), and treat ours' renamed file as deleted on theirs.
                        dest_ours.insert(
                            dst,
                            DestContrib::RenameTypeDeleted {
                                base: base_leaf,
                                leaf: o_leaf,
                            },
                        );
                    }
                    Some(t_src_leaf) => {
                        // Theirs kept `src` (possibly modified) -> 1-sided rename.
                        consumed_theirs.insert(src.clone());
                        dest_ours.insert(
                            dst,
                            DestContrib::OneSidedRename {
                                src_path: src,
                                base: base_leaf,
                                ren_leaf: o_leaf,
                                other_leaf: t_src_leaf,
                            },
                        );
                    }
                }
            }

            // ---------------------------------------------------------------
            // Case R3 (symmetric): 1-sided rename on `theirs` (src -> dst_t).
            // ---------------------------------------------------------------
            (None, Some(dst_t)) => {
                let dst = dst_t.clone();
                let t_leaf = theirs_leaves[&dst];
                consumed_base.insert(src.clone());
                consumed_theirs.insert(dst.clone());

                match ours_leaves.get(&src).copied() {
                    None => {
                        dest_theirs.insert(
                            dst,
                            DestContrib::RenameDelete {
                                old_path: src,
                                base: base_leaf,
                                leaf: t_leaf,
                            },
                        );
                    }
                    Some(o_src_leaf) if file_type(o_src_leaf.mode) != file_type(base_leaf.mode) => {
                        dest_theirs.insert(
                            dst,
                            DestContrib::RenameTypeDeleted {
                                base: base_leaf,
                                leaf: t_leaf,
                            },
                        );
                    }
                    Some(o_src_leaf) => {
                        consumed_ours.insert(src.clone());
                        dest_theirs.insert(
                            dst,
                            DestContrib::OneSidedRename {
                                src_path: src,
                                base: base_leaf,
                                ren_leaf: t_leaf,
                                other_leaf: o_src_leaf,
                            },
                        );
                    }
                }
            }

            (None, None) => unreachable!(),
        }
    }

    // Collect every destination path touched by a rename and check if the opposite side
    // independently added a file directly at that destination (Rename/Add or 1-to-2 + Add).
    let mut all_dests: BTreeSet<Vec<u8>> = BTreeSet::new();
    for dst in dest_ours.keys() {
        all_dests.insert(dst.clone());
    }
    for dst in dest_theirs.keys() {
        all_dests.insert(dst.clone());
    }

    for dst in &all_dests {
        if !dest_ours.contains_key(dst) {
            if let Some(&o_leaf) = ours_leaves.get(dst) {
                consumed_ours.insert(dst.clone());
                dest_ours.insert(dst.clone(), DestContrib::DirectAdd(o_leaf));
            }
        }
        if !dest_theirs.contains_key(dst) {
            if let Some(&t_leaf) = theirs_leaves.get(dst) {
                consumed_theirs.insert(dst.clone());
                dest_theirs.insert(dst.clone(), DestContrib::DirectAdd(t_leaf));
            }
        }
    }

    // Finalize each rename destination into a concrete `MergeEntry`.
    for dst in all_dests {
        let oc = dest_ours.remove(&dst);
        let tc = dest_theirs.remove(&dst);

        match (oc, tc) {
            // Single-side destination (no collision at `dst`).
            (Some(c), None) => {
                let entry = finalize_single_dest(dst.clone(), c, MergeSideTag::Ours);
                plan.entries.insert(dst, entry);
            }
            (None, Some(c)) => {
                let entry = finalize_single_dest(dst.clone(), c, MergeSideTag::Theirs);
                plan.entries.insert(dst, entry);
            }

            // Two-sided collision at `dst` (`RenameAdd`, `RenameRename` 2-to-1, 1-to-2 + Add,
            // or `RenameDelete` + Add/Rename).
            (Some(c_o), Some(c_t)) => {
                let ours_leaf = resolve_colliding_contrib(
                    odb,
                    &dst,
                    c_o,
                    MergeSideTag::Ours,
                    options,
                    ctx,
                    attrs,
                    &mut plan,
                )?;
                let theirs_leaf = resolve_colliding_contrib(
                    odb,
                    &dst,
                    c_t,
                    MergeSideTag::Theirs,
                    options,
                    ctx,
                    attrs,
                    &mut plan,
                )?;
                plan.entries.insert(
                    dst,
                    MergeEntry::Standard {
                        base: None,
                        ours: Some(ours_leaf),
                        theirs: Some(theirs_leaf),
                        rename_paths: None,
                        renamed_side: None,
                    },
                );
            }
            (None, None) => unreachable!(),
        }
    }

    // Populate remaining unconsumed paths from `base`, `ours`, `theirs`.
    let mut remaining: BTreeMap<Vec<u8>, (Option<TreeLeaf>, Option<TreeLeaf>, Option<TreeLeaf>)> =
        BTreeMap::new();
    for (p, &leaf) in base_leaves {
        if !consumed_base.contains(p) {
            remaining.entry(p.clone()).or_default().0 = Some(leaf);
        }
    }
    for (p, &leaf) in ours_leaves {
        if !consumed_ours.contains(p) {
            remaining.entry(p.clone()).or_default().1 = Some(leaf);
        }
    }
    for (p, &leaf) in theirs_leaves {
        if !consumed_theirs.contains(p) {
            remaining.entry(p.clone()).or_default().2 = Some(leaf);
        }
    }
    for (p, (b, o, t)) in remaining {
        plan.entries.insert(
            p,
            MergeEntry::Standard {
                base: b,
                ours: o,
                theirs: t,
                rename_paths: None,
                renamed_side: None,
            },
        );
    }

    Ok(plan)
}

fn build_plain_work_plan(
    base_leaves: &BTreeMap<Vec<u8>, TreeLeaf>,
    ours_leaves: &BTreeMap<Vec<u8>, TreeLeaf>,
    theirs_leaves: &BTreeMap<Vec<u8>, TreeLeaf>,
) -> MergeWorkPlan {
    let mut plan = MergeWorkPlan::default();
    let mut map: BTreeMap<Vec<u8>, (Option<TreeLeaf>, Option<TreeLeaf>, Option<TreeLeaf>)> =
        BTreeMap::new();
    for (p, &leaf) in base_leaves {
        map.entry(p.clone()).or_default().0 = Some(leaf);
    }
    for (p, &leaf) in ours_leaves {
        map.entry(p.clone()).or_default().1 = Some(leaf);
    }
    for (p, &leaf) in theirs_leaves {
        map.entry(p.clone()).or_default().2 = Some(leaf);
    }
    for (p, (b, o, t)) in map {
        plan.entries.insert(
            p,
            MergeEntry::Standard {
                base: b,
                ours: o,
                theirs: t,
                rename_paths: None,
                renamed_side: None,
            },
        );
    }
    plan
}

/// Runs `rgit_revwalk_diff::detect_renames_with_odb` on `base -> side` and returns the detected
/// `src_path -> dst_path` rename map.
fn detect_side_renames(
    odb: &Odb,
    base_leaves: &BTreeMap<Vec<u8>, TreeLeaf>,
    side_leaves: &BTreeMap<Vec<u8>, TreeLeaf>,
    options: &MergeOptions,
) -> Result<BTreeMap<Vec<u8>, Vec<u8>>> {
    let mut diff_files: Vec<DiffFile> = Vec::new();
    let mut has_deleted = false;
    let mut has_added = false;

    for (path, &leaf) in base_leaves {
        if !side_leaves.contains_key(path) {
            has_deleted = true;
            diff_files.push(DiffFile {
                old_path: Some(path.clone()),
                new_path: None,
                old_mode: Some(leaf.mode.to_octal()),
                new_mode: None,
                old_id: Some(leaf.oid),
                new_id: None,
                status: DiffStatus::Deleted,
                similarity: None,
                hunks: Vec::new(),
                binary: false,
            });
        }
    }

    if !has_deleted {
        return Ok(BTreeMap::new());
    }

    for (path, &leaf) in side_leaves {
        if !base_leaves.contains_key(path) {
            has_added = true;
            diff_files.push(DiffFile {
                old_path: None,
                new_path: Some(path.clone()),
                old_mode: None,
                new_mode: Some(leaf.mode.to_octal()),
                old_id: None,
                new_id: Some(leaf.oid),
                status: DiffStatus::Added,
                similarity: None,
                hunks: Vec::new(),
                binary: false,
            });
        }
    }

    if !has_added {
        return Ok(BTreeMap::new());
    }

    let rename_opts = RenameOptions {
        rename_threshold: options.rename_threshold,
        copy_threshold: options.rename_threshold,
        find_copies_harder: false,
        ..RenameOptions::default()
    };
    let diff_opts = DiffOptions::default();

    detect_renames_with_odb(odb, &mut diff_files, &[], &rename_opts, false, &diff_opts)?;

    let mut map = BTreeMap::new();
    for f in diff_files {
        if f.status == DiffStatus::Renamed {
            if let (Some(src), Some(dst)) = (f.old_path, f.new_path) {
                map.insert(src, dst);
            }
        }
    }
    Ok(map)
}

/// Converts a single-sided (non-colliding) destination contribution into a [`MergeEntry`].
fn finalize_single_dest(dst: Vec<u8>, contrib: DestContrib, side: MergeSideTag) -> MergeEntry {
    match contrib {
        DestContrib::DirectAdd(leaf) => match side {
            MergeSideTag::Ours => MergeEntry::Standard {
                base: None,
                ours: Some(leaf),
                theirs: None,
                rename_paths: None,
                renamed_side: None,
            },
            MergeSideTag::Theirs => MergeEntry::Standard {
                base: None,
                ours: None,
                theirs: Some(leaf),
                rename_paths: None,
                renamed_side: None,
            },
        },
        DestContrib::RenameRename1to2(leaf) => MergeEntry::RenameRenameDest { side, leaf },
        DestContrib::RenameDelete {
            old_path,
            base,
            leaf,
        } => MergeEntry::RenameDelete {
            old_path,
            base,
            kept_leaf: leaf,
            kept_side: side,
        },
        DestContrib::RenameTypeDeleted { base, leaf } => MergeEntry::ForceModifyDelete {
            base,
            kept_leaf: leaf,
            kept_side: side,
        },
        DestContrib::OneSidedRename {
            src_path,
            base,
            ren_leaf,
            other_leaf,
        } => match side {
            MergeSideTag::Ours => MergeEntry::Standard {
                base: Some(base),
                ours: Some(ren_leaf),
                theirs: Some(other_leaf),
                rename_paths: Some((dst, src_path.clone(), src_path)),
                renamed_side: Some(MergeSideTag::Ours),
            },
            MergeSideTag::Theirs => MergeEntry::Standard {
                base: Some(base),
                ours: Some(other_leaf),
                theirs: Some(ren_leaf),
                rename_paths: Some((src_path.clone(), src_path, dst)),
                renamed_side: Some(MergeSideTag::Theirs),
            },
        },
    }
}

/// Resolves one side's contribution when BOTH sides landed at the same destination `dst`.
#[allow(clippy::too_many_arguments)]
fn resolve_colliding_contrib(
    odb: &Odb,
    dst: &[u8],
    contrib: DestContrib,
    side: MergeSideTag,
    options: &MergeOptions,
    ctx: &MergeContext,
    attrs: &AttributeStack,
    plan: &mut MergeWorkPlan,
) -> Result<TreeLeaf> {
    match contrib {
        DestContrib::DirectAdd(leaf)
        | DestContrib::RenameRename1to2(leaf)
        | DestContrib::RenameTypeDeleted { leaf, .. } => Ok(leaf),

        DestContrib::RenameDelete {
            old_path,
            base,
            leaf,
        } => {
            let ren_label = ctx.label_for(side);
            let del_label = ctx.other_label_for(side);
            let (ours_opt, theirs_opt) = match side {
                MergeSideTag::Ours => (Some(leaf.as_stage_tuple()), None),
                MergeSideTag::Theirs => (None, Some(leaf.as_stage_tuple())),
            };
            let msg = format_rename_delete_conflict(&old_path, dst, ren_label, del_label);
            if !ctx.is_virtual() {
                plan.push_msg(dst, msg);
            }
            plan.pre_conflicts.push(ConflictPath::rename_delete(
                &old_path,
                dst.to_vec(),
                base.as_stage_tuple(),
                ours_opt,
                theirs_opt,
                ren_label,
                del_label,
            ));
            Ok(leaf)
        }

        DestContrib::OneSidedRename {
            src_path,
            base,
            ren_leaf,
            other_leaf,
        } => {
            // Fast paths when at most one side changed content/mode relative to `base`.
            if ren_leaf == base {
                return Ok(other_leaf);
            }
            if other_leaf == base || ren_leaf == other_leaf {
                return Ok(ren_leaf);
            }

            // Both sides modified the renamed file before it collided at `dst`: perform the
            // 3-way content merge first (marker_size + 1 so nested collision markers are distinct).
            let (o_leaf, t_leaf, o_path, t_path) = match side {
                MergeSideTag::Ours => (ren_leaf, other_leaf, dst, src_path.as_slice()),
                MergeSideTag::Theirs => (other_leaf, ren_leaf, src_path.as_slice(), dst),
            };

            let outcome = merge_regular_leaf_pair(
                odb,
                &src_path,
                Some(base),
                o_leaf,
                t_leaf,
                options,
                ctx,
                attrs,
                Some((o_path, src_path.as_slice(), t_path)),
                1,
            )?;

            if !ctx.is_virtual() {
                if outcome.ran_blob_merge {
                    if outcome.binary && !outcome.clean {
                        let o_lbl = format_path_label(&ctx.ours_label, o_path);
                        let t_lbl = format_path_label(&ctx.theirs_label, t_path);
                        plan.push_msg(&src_path, format_binary_warning(&src_path, &o_lbl, &t_lbl));
                    }
                    plan.push_msg(&src_path, format_auto_merging(&src_path));
                }
                if !outcome.clean {
                    plan.push_msg(dst, format_rename_involved_in_collision(&src_path, dst));
                    plan.force_conflict_status = true;
                }
            }

            Ok(outcome.result_leaf)
        }
    }
}

/// Merges content and mode for a 1-to-2 `Rename/Rename` conflict (`src -> dst_o` in ours,
/// `src -> dst_t` in theirs) before placing the merged result at both destinations.
///
/// Returns `(ours_out_leaf, theirs_out_leaf)` — identical for text/clean merges, and kept distinct
/// (`(ours, theirs)`) when an unresolvable binary conflict occurs, matching Git 2.39.5.
#[allow(clippy::too_many_arguments)]
fn merge_1to2_content(
    odb: &Odb,
    src: &[u8],
    dst_o: &[u8],
    dst_t: &[u8],
    base_leaf: TreeLeaf,
    ours_leaf: TreeLeaf,
    theirs_leaf: TreeLeaf,
    options: &MergeOptions,
    ctx: &MergeContext,
    attrs: &AttributeStack,
    plan: &mut MergeWorkPlan,
) -> Result<(TreeLeaf, TreeLeaf)> {
    if ours_leaf == base_leaf && theirs_leaf == base_leaf {
        return Ok((base_leaf, base_leaf));
    }
    if ours_leaf == base_leaf {
        return Ok((theirs_leaf, theirs_leaf));
    }
    if theirs_leaf == base_leaf || ours_leaf == theirs_leaf {
        return Ok((ours_leaf, ours_leaf));
    }

    // Non-regular types (symlinks / gitlinks) cannot be 3-way text-merged.
    if file_type(ours_leaf.mode) != FileType::Regular
        || file_type(theirs_leaf.mode) != FileType::Regular
    {
        return Ok((ours_leaf, theirs_leaf));
    }

    let outcome = merge_regular_leaf_pair(
        odb,
        src,
        Some(base_leaf),
        ours_leaf,
        theirs_leaf,
        options,
        ctx,
        attrs,
        Some((dst_o, src, dst_t)),
        1,
    )?;

    if !ctx.is_virtual() && outcome.ran_blob_merge {
        if outcome.binary && !outcome.clean {
            let o_lbl = format_path_label(&ctx.ours_label, dst_o);
            let t_lbl = format_path_label(&ctx.theirs_label, dst_t);
            plan.push_msg(src, format_binary_warning(src, &o_lbl, &t_lbl));
        }
        plan.push_msg(src, format_auto_merging(src));
    }

    if outcome.binary && !outcome.clean {
        // Unresolvable binary conflict inside 1-to-2 keeps each side's blob at its destination.
        Ok((ours_leaf, theirs_leaf))
    } else {
        Ok((outcome.result_leaf, outcome.result_leaf))
    }
}

/// Formats `<branch_label>:<path>` (or bare `<path>` if `branch_label` is empty).
pub(super) fn format_path_label(label: &str, path: &[u8]) -> String {
    let p = String::from_utf8_lossy(path);
    if label.is_empty() {
        p.into_owned()
    } else {
        format!("{}:{}", label, p)
    }
}
