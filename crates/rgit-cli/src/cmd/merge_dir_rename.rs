//! Git 2.39.5 `ort` directory-rename detection, relocation, and post-merge conflict engine.
//!
//! Deep-module boundary implementing upstream `merge-ort.c`'s directory-rename pipeline:
//! - On-demand directory activation (`compute_activated_dirs`): a directory `D` removed on
//!   side `R` (present in `base_tree`, absent in `side_R_tree`) is activated iff the opposite
//!   side adds or renames-to at least one path whose immediate parent directory is `D`.
//! - Majority/plurality voting with ancestor propagation and source-directory retention,
//!   recording `DirRenameOutcome::Renamed(dst)` or `DirRenameOutcome::SplitTie`.
//! - Split-tie conflict reporting (`CONFLICT (directory rename split)`) emitted once per
//!   tied directory only when an opposite-side path actually lands in it.
//! - Doubly and N-way transitive rename avoidance (`WARNING: Avoiding applying ...`) via
//!   exact-key lookup in the file-side's activated directory-rename map.
//! - Cross-side target collision suppression so mutually-renaming hierarchies with an
//!   overlapping add/add path meet cleanly at the shared target (`12l`).
//! - Same-side existing file/dir collision and N-to-1 collision detection emitting
//!   `CONFLICT (implicit dir rename): ...` while preserving stage-0 entries (`5a`, `9e`).
//! - Post-merge `Path updated:` info messages (`DirRenameMode::True`), `CONFLICT (file location)`
//!   diagnostics + stage promotion (`DirRenameMode::Conflict`), and `ort` conflict marker
//!   `:path` label rewriting for directory-renamed 2-to-1 `add/add` conflicts (`1d`, `7b`, `12l`).

use crate::cli_util::CliError;
use crate::cmd::merge::{flatten_tree_leaves, write_tree_from_leaves};
use crate::cmd::merge_ort::{
    is_regular_file_mode, parse_rename_delete_dst_old, read_blob_bytes_cli, CliMergeOpts,
};
use crate::cmd::merge_rename::{detect_side_renames_with_config, diff_tree_leaves_changed};
use rgit_index_worktree::{EntryFlags, IndexEntry, StatData};
use rgit_merge_rebase::conflict::{AUTOMATIC_MERGE_FAILED_MSG, DEFAULT_CONFLICT_MARKER_SIZE};
use rgit_merge_rebase::{ConflictKind, ConflictPath, MergeResult, MergeStatus};
use rgit_object::{FileMode, ObjectId, ObjectKind, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::Config;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Directory rename detection mode configured via `merge.directoryRenames`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DirRenameMode {
    /// Do not detect directory renames.
    False,
    /// Detect directory renames and mark newly added files in the old dir as conflicts (default).
    #[default]
    Conflict,
    /// Detect directory renames and transparently relocate newly added files.
    True,
}

impl DirRenameMode {
    /// Parses `merge.directoryRenames` from repository config.
    pub fn from_config(config: &Config) -> Self {
        match config.get("merge.directoryrenames") {
            Some(s) => match s.trim().to_ascii_lowercase().as_str() {
                "false" | "no" | "off" | "0" => DirRenameMode::False,
                "true" | "yes" | "on" | "1" => DirRenameMode::True,
                _ => DirRenameMode::Conflict,
            },
            None => DirRenameMode::Conflict,
        }
    }
}

/// Which side of a 3-way merge holds the file affected by a directory rename.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirRenameSide {
    /// Our side (`HEAD` / side 1).
    Ours,
    /// Their side (`MERGE_HEAD` / side 2).
    Theirs,
}

impl DirRenameSide {
    fn sort_rank(self) -> u8 {
        match self {
            DirRenameSide::Ours => 0,
            DirRenameSide::Theirs => 1,
        }
    }
}

/// Diagnostic emitted during directory-rename planning (split tie, doubly/N-way transitive
/// avoidance warning, or same-side / N-to-1 implicit directory rename collision).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirRenameDiagnostic {
    /// Path key used to interleave this message with path-sorted merge messages.
    pub sort_path: Vec<u8>,
    /// Upstream-formatted diagnostic message.
    pub message: String,
    /// Whether this diagnostic marks the merge as conflicted.
    pub is_conflict: bool,
}

/// One path relocated by directory-rename detection before running the 3-way `ort` merge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirRenameApplication {
    /// Side on which `old_dest` was added or renamed into a directory renamed by the opposite side.
    pub file_side: DirRenameSide,
    /// Original path in the base tree if `old_dest` arrived via rename on `file_side`, else `None`.
    pub orig_path: Option<Vec<u8>>,
    /// Path on `file_side` prior to directory-rename relocation.
    pub old_dest: Vec<u8>,
    /// Target path after applying the opposite side's directory rename.
    pub new_dest: Vec<u8>,
    /// Base leaf `(mode, oid)` at `orig_path` when `orig_path` is `Some`.
    pub base_leaf: Option<(FileMode, ObjectId)>,
    /// Leaf `(mode, oid)` at `old_dest` in `file_side`'s tree.
    pub file_side_leaf: (FileMode, ObjectId),
    /// Leaf `(mode, oid)` on the opposite side (resolved at `new_dest` in the adjusted opposite
    /// tree first, falling back to `orig_path` in the unadjusted opposite tree).
    pub other_side_leaf: Option<(FileMode, ObjectId)>,
}

/// Pre-merge directory-rename plan adjusting one or both side trees for `rgit_merge_rebase::merge_trees`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirRenamePlan {
    /// Ours tree with any relocated paths moved from `old_dest` to `new_dest`.
    pub adjusted_ours_tree: ObjectId,
    /// Theirs tree with any relocated paths moved from `old_dest` to `new_dest`.
    pub adjusted_theirs_tree: ObjectId,
    /// All applied relocations sorted by `(new_dest, file_side)` (`Ours` before `Theirs`).
    pub applications: Vec<DirRenameApplication>,
    /// Diagnostics produced during directory-rename inference and collision resolution.
    pub diagnostics: Vec<DirRenameDiagnostic>,
}

/// Per-directory inference outcome for an activated removed directory.
#[derive(Clone, Debug, PartialEq, Eq)]
enum DirRenameOutcome {
    /// Unique highest-vote destination directory (may be empty `b""` for repository root).
    Renamed(Vec<u8>),
    /// Multiple destination directories tied for the highest vote count.
    SplitTie,
}

/// Detects directory renames on `ours_tree` and `theirs_tree` relative to `base_tree` and
/// returns a [`DirRenamePlan`] relocating eligible files added or renamed into a renamed
/// directory on the opposite side, along with any split/avoidance/collision diagnostics.
/// Returns `Ok(None)` when disabled, inapplicable, or neither relocations nor diagnostics exist.
pub fn plan_directory_renames(
    odb: &Odb,
    base_tree: &ObjectId,
    ours_tree: &ObjectId,
    theirs_tree: &ObjectId,
    opts: &CliMergeOpts,
) -> Result<Option<DirRenamePlan>, CliError> {
    if !opts.detect_renames
        || opts.dir_rename_mode == DirRenameMode::False
        || matches!(opts.strategy.as_str(), "resolve" | "ours" | "theirs")
    {
        return Ok(None);
    }
    if base_tree == ours_tree || base_tree == theirs_tree || ours_tree == theirs_tree {
        return Ok(None);
    }

    let mut ours_del = Vec::new();
    let mut ours_add = Vec::new();
    diff_tree_leaves_changed(
        odb,
        Some(base_tree),
        Some(ours_tree),
        b"",
        &mut ours_del,
        &mut ours_add,
    )?;

    let mut theirs_del = Vec::new();
    let mut theirs_add = Vec::new();
    diff_tree_leaves_changed(
        odb,
        Some(base_tree),
        Some(theirs_tree),
        b"",
        &mut theirs_del,
        &mut theirs_add,
    )?;

    // Fast-skip guard: directory rename from side R affecting side O requires at least one
    // deleted file inside a subdirectory on R, at least one added file on R, and at least one
    // added file inside a subdirectory on O.
    let ours_may_rename_dir = ours_del.iter().any(|(p, _, _)| p.contains(&b'/'))
        && !ours_add.is_empty()
        && theirs_add.iter().any(|(p, _, _)| p.contains(&b'/'));
    let theirs_may_rename_dir = theirs_del.iter().any(|(p, _, _)| p.contains(&b'/'))
        && !theirs_add.is_empty()
        && ours_add.iter().any(|(p, _, _)| p.contains(&b'/'));

    if !ours_may_rename_dir && !theirs_may_rename_dir {
        return Ok(None);
    }

    // On-demand directory activation: only directories present in `base_tree`, absent in
    // `side_R_tree`, and directly containing at least one path added/renamed-to on the
    // opposite side are eligible for directory rename inference.
    let ours_activated = if ours_may_rename_dir {
        compute_activated_dirs(odb, base_tree, ours_tree, &theirs_add)?
    } else {
        BTreeSet::new()
    };
    let theirs_activated = if theirs_may_rename_dir {
        compute_activated_dirs(odb, base_tree, theirs_tree, &ours_add)?
    } else {
        BTreeSet::new()
    };

    if ours_activated.is_empty() && theirs_activated.is_empty() {
        return Ok(None);
    }

    let rcfg = opts.rename_config();
    let (ours_by_src, ours_by_dst) =
        detect_side_renames_with_config(odb, &ours_del, &ours_add, &rcfg)?;
    let (theirs_by_src, theirs_by_dst) =
        detect_side_renames_with_config(odb, &theirs_del, &theirs_add, &rcfg)?;

    let ours_dir_outcomes = infer_dir_renames(&ours_activated, &ours_by_src);
    let theirs_dir_outcomes = infer_dir_renames(&theirs_activated, &theirs_by_src);

    if ours_dir_outcomes.is_empty() && theirs_dir_outcomes.is_empty() {
        return Ok(None);
    }

    let mut diagnostics = Vec::new();

    let mut ours_candidates = collect_dir_rename_candidates(
        odb,
        base_tree,
        DirRenameSide::Ours,
        &theirs_dir_outcomes,
        &ours_dir_outcomes,
        &ours_add,
        &ours_by_dst,
        &mut diagnostics,
    )?;
    let mut theirs_candidates = collect_dir_rename_candidates(
        odb,
        base_tree,
        DirRenameSide::Theirs,
        &ours_dir_outcomes,
        &theirs_dir_outcomes,
        &theirs_add,
        &theirs_by_dst,
        &mut diagnostics,
    )?;

    if ours_candidates.is_empty() && theirs_candidates.is_empty() && diagnostics.is_empty() {
        return Ok(None);
    }

    let ours_leaves = if !ours_candidates.is_empty() {
        Some(flatten_tree_leaves(odb, ours_tree)?)
    } else {
        None
    };
    let theirs_leaves = if !theirs_candidates.is_empty() {
        Some(flatten_tree_leaves(odb, theirs_tree)?)
    } else {
        None
    };

    // Cross-side target collision suppression (`12l` both directions):
    // If one side has a same-side-valid relocation `p -> q` and the opposite side has a
    // candidate relocating `q -> r`, suppress `q -> r` so both sides meet at `q`.
    if !ours_candidates.is_empty() && !theirs_candidates.is_empty() {
        let ours_valid_targets =
            collect_same_side_valid_targets(ours_leaves.as_ref().unwrap(), &ours_candidates);
        let theirs_valid_targets =
            collect_same_side_valid_targets(theirs_leaves.as_ref().unwrap(), &theirs_candidates);
        ours_candidates.retain(|c| !theirs_valid_targets.contains(&c.old_dest));
        theirs_candidates.retain(|c| !ours_valid_targets.contains(&c.old_dest));
    }

    let (adjusted_ours_tree, mut accepted_ours) = match ours_leaves {
        Some(leaves) if !ours_candidates.is_empty() => {
            apply_relocations_to_tree(odb, ours_tree, leaves, ours_candidates, &mut diagnostics)?
        }
        _ => (*ours_tree, Vec::new()),
    };
    let (adjusted_theirs_tree, mut accepted_theirs) = match theirs_leaves {
        Some(leaves) if !theirs_candidates.is_empty() => apply_relocations_to_tree(
            odb,
            theirs_tree,
            leaves,
            theirs_candidates,
            &mut diagnostics,
        )?,
        _ => (*theirs_tree, Vec::new()),
    };

    // Resolve `other_side_leaf` using the adjusted opposite tree first (at `new_dest`, covering
    // 1-to-1 transitive convergence in `13c`/`13d`), falling back to `orig_path` in the
    // unadjusted opposite tree (covering single-side transitive renames like `13b`).
    for app in &mut accepted_ours {
        app.other_side_leaf = resolve_other_side_leaf(
            odb,
            &adjusted_theirs_tree,
            theirs_tree,
            &app.new_dest,
            app.orig_path.as_deref(),
        )?;
    }
    for app in &mut accepted_theirs {
        app.other_side_leaf = resolve_other_side_leaf(
            odb,
            &adjusted_ours_tree,
            ours_tree,
            &app.new_dest,
            app.orig_path.as_deref(),
        )?;
    }

    accepted_ours.extend(accepted_theirs);
    if accepted_ours.is_empty() && diagnostics.is_empty() {
        return Ok(None);
    }
    accepted_ours.sort_by(|a, b| {
        a.new_dest
            .cmp(&b.new_dest)
            .then_with(|| a.file_side.sort_rank().cmp(&b.file_side.sort_rank()))
            .then_with(|| a.old_dest.cmp(&b.old_dest))
    });
    diagnostics.sort_by(|a, b| {
        a.sort_path
            .cmp(&b.sort_path)
            .then_with(|| a.message.cmp(&b.message))
    });

    Ok(Some(DirRenamePlan {
        adjusted_ours_tree,
        adjusted_theirs_tree,
        applications: accepted_ours,
        diagnostics,
    }))
}

/// Applies post-merge diagnostics, `Path updated:` notices, `CONFLICT (file location)` stage
/// promotion, and `ort` 2-to-1 `add/add` conflict marker `:path` labels for a [`DirRenamePlan`].
pub fn apply_directory_rename_post_merge(
    odb: &Odb,
    plan: &DirRenamePlan,
    opts: &CliMergeOpts,
    result: &mut MergeResult,
) -> Result<(), CliError> {
    if opts.dir_rename_mode == DirRenameMode::False {
        return Ok(());
    }
    if plan.applications.is_empty() && plan.diagnostics.is_empty() {
        return Ok(());
    }

    let mut emitted_conflict = false;

    for diag in &plan.diagnostics {
        let sort_path_s = String::from_utf8_lossy(&diag.sort_path);
        insert_dir_rename_message(&mut result.messages, &sort_path_s, diag.message.clone());
        if diag.is_conflict {
            emitted_conflict = true;
        }
    }

    for app in &plan.applications {
        let (file_side_label, dir_side_label) = match app.file_side {
            DirRenameSide::Ours => (opts.ours_label.as_str(), opts.theirs_label.as_str()),
            DirRenameSide::Theirs => (opts.theirs_label.as_str(), opts.ours_label.as_str()),
        };
        let old_dest_s = String::from_utf8_lossy(&app.old_dest);
        let new_dest_s = String::from_utf8_lossy(&app.new_dest);

        match opts.dir_rename_mode {
            DirRenameMode::False => {}
            DirRenameMode::True => {
                let msg = match &app.orig_path {
                    Some(orig) => {
                        let orig_s = String::from_utf8_lossy(orig);
                        format!(
                            "Path updated: {} renamed to {} in {}, inside a directory that was renamed in {}; moving it to {}.",
                            orig_s, old_dest_s, file_side_label, dir_side_label, new_dest_s
                        )
                    }
                    None => format!(
                        "Path updated: {} added in {} inside a directory that was renamed in {}; moving it to {}.",
                        old_dest_s, file_side_label, dir_side_label, new_dest_s
                    ),
                };
                insert_dir_rename_message(&mut result.messages, &new_dest_s, msg);
            }
            DirRenameMode::Conflict => {
                let msg = match &app.orig_path {
                    Some(orig) => {
                        let orig_s = String::from_utf8_lossy(orig);
                        format!(
                            "CONFLICT (file location): {} renamed to {} in {}, inside a directory that was renamed in {}, suggesting it should perhaps be moved to {}.",
                            orig_s, old_dest_s, file_side_label, dir_side_label, new_dest_s
                        )
                    }
                    None => format!(
                        "CONFLICT (file location): {} added in {} inside a directory that was renamed in {}, suggesting it should perhaps be moved to {}.",
                        old_dest_s, file_side_label, dir_side_label, new_dest_s
                    ),
                };

                insert_dir_rename_message(&mut result.messages, &new_dest_s, msg.clone());
                emitted_conflict = true;

                // If `new_dest` merged cleanly as stage 0, promote it to unmerged conflict stages.
                // If it already has conflict stages (e.g., content conflict in `t4301` #7 or
                // dual relocation in `13d`) or was displaced (e.g., D/F `newdir/bar~B^0` in
                // `t4301` #15), leave its index stages intact.
                if result.index.get(&app.new_dest, 0).is_some() {
                    result.index.remove(&app.new_dest, None);
                    if let Some((b_mode, b_oid)) = app.base_leaf {
                        result.index.insert(IndexEntry::new(
                            StatData::default(),
                            b_mode.to_octal(),
                            b_oid,
                            1,
                            app.new_dest.clone(),
                            EntryFlags::default(),
                        ));
                    }
                    let (ours_leaf, theirs_leaf) = match app.file_side {
                        DirRenameSide::Ours => (Some(app.file_side_leaf), app.other_side_leaf),
                        DirRenameSide::Theirs => (app.other_side_leaf, Some(app.file_side_leaf)),
                    };
                    if let Some((o_mode, o_oid)) = ours_leaf {
                        result.index.insert(IndexEntry::new(
                            StatData::default(),
                            o_mode.to_octal(),
                            o_oid,
                            2,
                            app.new_dest.clone(),
                            EntryFlags::default(),
                        ));
                    }
                    if let Some((t_mode, t_oid)) = theirs_leaf {
                        result.index.insert(IndexEntry::new(
                            StatData::default(),
                            t_mode.to_octal(),
                            t_oid,
                            3,
                            app.new_dest.clone(),
                            EntryFlags::default(),
                        ));
                    }

                    let already_recorded = result.conflicts.iter().any(|c| c.path == app.new_dest);
                    if !already_recorded {
                        result.conflicts.push(ConflictPath {
                            path: app.new_dest.clone(),
                            kind: ConflictKind::Content,
                            base: app.base_leaf.map(|(_, id)| id),
                            ours: ours_leaf.map(|(_, id)| id),
                            theirs: theirs_leaf.map(|(_, id)| id),
                            base_mode: app.base_leaf.map(|(m, _)| m.to_octal()),
                            ours_mode: ours_leaf.map(|(m, _)| m.to_octal()),
                            theirs_mode: theirs_leaf.map(|(m, _)| m.to_octal()),
                            message: msg,
                        });
                    }
                }
            }
        }
    }

    rewrite_dir_rename_add_add_conflict_labels(odb, plan, opts, result)?;

    if emitted_conflict {
        result.status = MergeStatus::Conflicts;
        if result.messages.last().map(|s| s.as_str()) != Some(AUTOMATIC_MERGE_FAILED_MSG) {
            result.messages.push(AUTOMATIC_MERGE_FAILED_MSG.to_string());
        }
    }

    Ok(())
}

/// Rewrites `<<<<<<<` / `|||||||` / `>>>>>>>` conflict marker labels in `result.tree` for
/// directory-renamed 2-to-1 `add/add` conflicts (stage 2 & 3, no stage 1) to match upstream
/// `merge-ort.c` (`<ours_label>:<ours_pre_dir_path>` / `<theirs_label>:<theirs_pre_dir_path>`).
fn rewrite_dir_rename_add_add_conflict_labels(
    odb: &Odb,
    plan: &DirRenamePlan,
    opts: &CliMergeOpts,
    result: &mut MergeResult,
) -> Result<(), CliError> {
    if plan.applications.is_empty() {
        return Ok(());
    }
    let Some(tree_oid) = result.tree else {
        return Ok(());
    };

    let mut by_dest: BTreeMap<&[u8], (Option<&[u8]>, Option<&[u8]>)> = BTreeMap::new();
    for app in &plan.applications {
        let entry = by_dest.entry(app.new_dest.as_slice()).or_insert((None, None));
        match app.file_side {
            DirRenameSide::Ours => entry.0 = Some(app.old_dest.as_slice()),
            DirRenameSide::Theirs => entry.1 = Some(app.old_dest.as_slice()),
        }
    }

    let targets: Vec<(&[u8], &[u8], &[u8])> = by_dest
        .into_iter()
        .filter_map(|(dest, (ours_old, theirs_old))| {
            let is_add_add = result.index.get(dest, 1).is_none()
                && result.index.get(dest, 2).is_some()
                && result.index.get(dest, 3).is_some();
            if is_add_add {
                Some((dest, ours_old.unwrap_or(dest), theirs_old.unwrap_or(dest)))
            } else {
                None
            }
        })
        .collect();

    if targets.is_empty() {
        return Ok(());
    }

    let min_marker = if opts.marker_size == 0 {
        DEFAULT_CONFLICT_MARKER_SIZE
    } else {
        opts.marker_size
    };
    let mut leaves = flatten_tree_leaves(odb, &tree_oid)?;
    let mut dirty = false;

    for (dest, ours_pre, theirs_pre) in targets {
        let Some((mode, oid)) = leaves.get_mut(dest) else {
            continue;
        };
        if !is_regular_file_mode(*mode) {
            continue;
        }
        let data = read_blob_bytes_cli(odb, oid)?;
        let ours_pre_s = String::from_utf8_lossy(ours_pre);
        let theirs_pre_s = String::from_utf8_lossy(theirs_pre);
        if let Some(updated) = rewrite_add_add_marker_labels_in_blob(
            &data,
            min_marker,
            &opts.ours_label,
            &opts.theirs_label,
            &ours_pre_s,
            &theirs_pre_s,
        ) {
            *oid = odb.write(ObjectKind::Blob, &updated)?;
            dirty = true;
        }
    }

    if dirty {
        result.tree = Some(write_tree_from_leaves(odb, &leaves)?);
    }
    Ok(())
}

fn rewrite_add_add_marker_labels_in_blob(
    data: &[u8],
    min_marker: usize,
    ours_label: &str,
    theirs_label: &str,
    ours_path: &str,
    theirs_path: &str,
) -> Option<Vec<u8>> {
    let target_ours = format!("{}:{}", ours_label, ours_path);
    let target_theirs = format!("{}:{}", theirs_label, theirs_path);
    let ours_colon = format!("{}:", ours_label);
    let theirs_colon = format!("{}:", theirs_label);

    let mut out = Vec::with_capacity(data.len() + 64);
    let mut changed = false;
    let mut i = 0usize;

    while i < data.len() {
        let line_start = i;
        while i < data.len() && data[i] != b'\n' {
            i += 1;
        }
        let line_end = i;
        if i < data.len() && data[i] == b'\n' {
            i += 1;
        }
        let nl = &data[line_end..i];
        let (body, cr) = if line_end > line_start && data[line_end - 1] == b'\r' {
            (&data[line_start..line_end - 1], &b"\r"[..])
        } else {
            (&data[line_start..line_end], &b""[..])
        };

        let rewritten_label =
            if let Some((marker_len, rest)) = split_conflict_marker_line(body, b'<', min_marker) {
                if rest == ours_label || rest.starts_with(&ours_colon) {
                    Some((marker_len, b'<', target_ours.clone()))
                } else {
                    None
                }
            } else if let Some((marker_len, rest)) =
                split_conflict_marker_line(body, b'>', min_marker)
            {
                if rest == theirs_label || rest.starts_with(&theirs_colon) {
                    Some((marker_len, b'>', target_theirs.clone()))
                } else {
                    None
                }
            } else if let Some((marker_len, rest)) =
                split_conflict_marker_line(body, b'|', min_marker)
            {
                if !rest.is_empty() && !rest.contains(':') {
                    Some((marker_len, b'|', format!("{}:{}", rest, ours_path)))
                } else {
                    None
                }
            } else {
                None
            };

        if let Some((marker_len, ch, new_label)) = rewritten_label {
            let new_line_len = marker_len + 1 + new_label.len();
            if new_line_len != body.len()
                || &body[marker_len + 1..] != new_label.as_bytes()
            {
                changed = true;
            }
            out.extend(std::iter::repeat_n(ch, marker_len));
            out.push(b' ');
            out.extend_from_slice(new_label.as_bytes());
            out.extend_from_slice(cr);
            out.extend_from_slice(nl);
        } else {
            out.extend_from_slice(&data[line_start..i]);
        }
    }

    if changed {
        Some(out)
    } else {
        None
    }
}

fn split_conflict_marker_line(body: &[u8], ch: u8, min_marker: usize) -> Option<(usize, &str)> {
    let run = body.iter().take_while(|&&b| b == ch).count();
    if run < min_marker || body.get(run) != Some(&b' ') {
        return None;
    }
    let rest = std::str::from_utf8(&body[run + 1..]).ok()?;
    Some((run, rest))
}

fn resolve_other_side_leaf(
    odb: &Odb,
    adjusted_other_tree: &ObjectId,
    orig_other_tree: &ObjectId,
    new_dest: &[u8],
    orig_path: Option<&[u8]>,
) -> Result<Option<(FileMode, ObjectId)>, CliError> {
    if let Some(leaf) = tree_lookup_leaf(odb, adjusted_other_tree, new_dest)? {
        return Ok(Some(leaf));
    }
    match orig_path {
        Some(orig) => tree_lookup_leaf(odb, orig_other_tree, orig),
        None => Ok(None),
    }
}

fn is_dir_rename_message(msg: &str) -> bool {
    msg.starts_with("Path updated: ")
        || msg.starts_with("CONFLICT (file location): ")
        || msg.starts_with("CONFLICT (directory rename split): ")
        || msg.starts_with("CONFLICT (implicit dir rename): ")
        || msg.starts_with("WARNING: Avoiding applying ")
}

fn insert_dir_rename_message(messages: &mut Vec<String>, sort_path: &str, msg: String) {
    let limit = if messages.last().map(|s| s.as_str()) == Some(AUTOMATIC_MERGE_FAILED_MSG) {
        messages.len() - 1
    } else {
        messages.len()
    };
    let mut pos = limit;
    for (idx, existing) in messages[..limit].iter().enumerate() {
        if let Some(p) = message_primary_path(existing) {
            let cmp = p.as_bytes().cmp(sort_path.as_bytes());
            if cmp == std::cmp::Ordering::Greater
                || (cmp == std::cmp::Ordering::Equal && !is_dir_rename_message(existing))
            {
                pos = idx;
                break;
            }
        }
    }
    messages.insert(pos, msg);
}

fn message_primary_path(msg: &str) -> Option<&str> {
    if let Some(rest) = msg.strip_prefix("Auto-merging ") {
        return Some(rest);
    }
    if let Some(rest) = msg.strip_prefix("CONFLICT (content): Merge conflict in ") {
        return Some(rest);
    }
    if let Some(rest) = msg.strip_prefix("CONFLICT (add/add): Merge conflict in ") {
        return Some(rest);
    }
    if let Some((dst, _)) = parse_rename_delete_dst_old(msg) {
        return Some(dst);
    }
    if let Some(rest) = msg.strip_prefix("CONFLICT (file/directory): directory in the way of ") {
        return rest.split(" from ").next();
    }
    if let Some(rest) = msg.strip_prefix("CONFLICT (modify/delete): ") {
        return rest.split(" deleted in ").next();
    }
    if let Some(rest) = msg.strip_prefix("CONFLICT (distinct types): ") {
        return rest.split(" had different types on each side").next();
    }
    if let Some(rest) = msg.strip_prefix("CONFLICT (rename/rename): ") {
        return rest.split(" renamed to ").next();
    }
    if let Some(rest) = msg.strip_prefix("CONFLICT (file location): ") {
        return rest
            .rsplit_once("suggesting it should perhaps be moved to ")
            .and_then(|(_, s)| s.strip_suffix('.'));
    }
    if let Some(rest) = msg.strip_prefix("Path updated: ") {
        return rest
            .rsplit_once("; moving it to ")
            .and_then(|(_, s)| s.strip_suffix('.'));
    }
    if let Some(rest) =
        msg.strip_prefix("CONFLICT (directory rename split): Unclear where to rename ")
    {
        return rest.split(" to;").next();
    }
    if let Some(rest) =
        msg.strip_prefix("CONFLICT (implicit dir rename): Existing file/dir at ")
    {
        return rest.split(" in the way").next();
    }
    if let Some(rest) =
        msg.strip_prefix("CONFLICT (implicit dir rename): Cannot map more than one path to ")
    {
        return rest.split(';').next();
    }
    if let Some(rest) = msg.strip_prefix("WARNING: Avoiding applying ") {
        return rest
            .split_once(" rename to ")
            .and_then(|(_, tail)| tail.split(", because").next());
    }
    if let Some(rest) = msg.strip_prefix("CONFLICT (submodule): Merge conflict in ") {
        return Some(rest);
    }
    None
}

fn tree_has_dir(odb: &Odb, tree_id: &ObjectId, dir: &[u8]) -> Result<bool, CliError> {
    if dir.is_empty() {
        return Ok(true);
    }
    let mut cur = *tree_id;
    for comp in dir.split(|&b| b == b'/') {
        let Some(obj) = odb.read(&cur)? else {
            return Ok(false);
        };
        if obj.kind() != ObjectKind::Tree {
            return Ok(false);
        }
        let tree = Tree::parse(obj.data())?;
        let Some(ent) = tree
            .entries()
            .iter()
            .find(|e| e.name() == comp && e.mode() == FileMode::Tree)
        else {
            return Ok(false);
        };
        cur = *ent.id();
    }
    Ok(true)
}

fn tree_lookup_leaf(
    odb: &Odb,
    tree_id: &ObjectId,
    path: &[u8],
) -> Result<Option<(FileMode, ObjectId)>, CliError> {
    let comps: Vec<&[u8]> = path.split(|&b| b == b'/').collect();
    if comps.is_empty() {
        return Ok(None);
    }
    let mut cur = *tree_id;
    for (idx, comp) in comps.iter().enumerate() {
        let Some(obj) = odb.read(&cur)? else {
            return Ok(None);
        };
        if obj.kind() != ObjectKind::Tree {
            return Ok(None);
        }
        let tree = Tree::parse(obj.data())?;
        let Some(ent) = tree.entries().iter().find(|e| e.name() == *comp) else {
            return Ok(None);
        };
        if idx + 1 == comps.len() {
            if ent.mode() == FileMode::Tree {
                return Ok(None);
            }
            return Ok(Some((ent.mode(), *ent.id())));
        }
        if ent.mode() != FileMode::Tree {
            return Ok(None);
        }
        cur = *ent.id();
    }
    Ok(None)
}

fn parent_dir_bytes(path: &[u8]) -> &[u8] {
    match path.iter().rposition(|&b| b == b'/') {
        Some(pos) => &path[..pos],
        None => b"",
    }
}

fn last_component_bytes(path: &[u8]) -> &[u8] {
    match path.iter().rposition(|&b| b == b'/') {
        Some(pos) => &path[pos + 1..],
        None => path,
    }
}

/// Computes the set of removed directories on side `R` that are activated on-demand by paths
/// added or renamed-to on the opposite side.
fn compute_activated_dirs(
    odb: &Odb,
    base_tree: &ObjectId,
    side_r_tree: &ObjectId,
    opposite_added: &[(Vec<u8>, FileMode, ObjectId)],
) -> Result<BTreeSet<Vec<u8>>, CliError> {
    let mut seen: BTreeSet<&[u8]> = BTreeSet::new();
    let mut activated = BTreeSet::new();
    for (path, _, _) in opposite_added {
        let parent = parent_dir_bytes(path);
        if parent.is_empty() || !seen.insert(parent) {
            continue;
        }
        if tree_has_dir(odb, base_tree, parent)? && !tree_has_dir(odb, side_r_tree, parent)? {
            activated.insert(parent.to_vec());
        }
    }
    Ok(activated)
}

/// Votes on directory renames for each activated removed directory, returning either a unique
/// plurality winner (`Renamed`) or a tie (`SplitTie`).
fn infer_dir_renames(
    activated_dirs: &BTreeSet<Vec<u8>>,
    renames_by_src: &HashMap<Vec<u8>, Vec<u8>>,
) -> BTreeMap<Vec<u8>, DirRenameOutcome> {
    if activated_dirs.is_empty() {
        return BTreeMap::new();
    }
    let mut counts: BTreeMap<Vec<u8>, BTreeMap<Vec<u8>, usize>> = BTreeMap::new();
    for (src, dst) in renames_by_src {
        let mut s_dir = parent_dir_bytes(src);
        let mut d_dir = parent_dir_bytes(dst);
        loop {
            if s_dir.is_empty() || s_dir == d_dir {
                break;
            }
            if activated_dirs.contains(s_dir) {
                *counts
                    .entry(s_dir.to_vec())
                    .or_default()
                    .entry(d_dir.to_vec())
                    .or_default() += 1;
            }
            if !d_dir.is_empty() && last_component_bytes(s_dir) == last_component_bytes(d_dir) {
                s_dir = parent_dir_bytes(s_dir);
                d_dir = parent_dir_bytes(d_dir);
            } else {
                break;
            }
        }
    }

    let mut out = BTreeMap::new();
    for (src_dir, dst_counts) in counts {
        let mut best: Option<(&Vec<u8>, usize)> = None;
        let mut tied = false;
        for (dst_dir, &cnt) in &dst_counts {
            match best {
                None => best = Some((dst_dir, cnt)),
                Some((_, best_cnt)) if cnt > best_cnt => {
                    best = Some((dst_dir, cnt));
                    tied = false;
                }
                Some((_, best_cnt)) if cnt == best_cnt => {
                    tied = true;
                }
                _ => {}
            }
        }
        if tied {
            out.insert(src_dir, DirRenameOutcome::SplitTie);
        } else if let Some((best_dst, _)) = best {
            out.insert(src_dir, DirRenameOutcome::Renamed(best_dst.clone()));
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn collect_dir_rename_candidates(
    odb: &Odb,
    base_tree: &ObjectId,
    file_side: DirRenameSide,
    dir_renames_on_other: &BTreeMap<Vec<u8>, DirRenameOutcome>,
    dir_renames_on_file_side: &BTreeMap<Vec<u8>, DirRenameOutcome>,
    file_side_added: &[(Vec<u8>, FileMode, ObjectId)],
    file_side_renames_by_dst: &HashMap<Vec<u8>, Vec<u8>>,
    diagnostics: &mut Vec<DirRenameDiagnostic>,
) -> Result<Vec<DirRenameApplication>, CliError> {
    if dir_renames_on_other.is_empty() {
        return Ok(Vec::new());
    }
    let mut apps = Vec::new();
    let mut reported_splits: BTreeSet<Vec<u8>> = BTreeSet::new();

    for (old_dest, mode, oid) in file_side_added {
        // Find the deepest ancestor directory matching `dir_renames_on_other`.
        let mut cur = parent_dir_bytes(old_dest);
        let mut matched: Option<(&[u8], &DirRenameOutcome)> = None;
        while !cur.is_empty() {
            if let Some(outcome) = dir_renames_on_other.get(cur) {
                matched = Some((cur, outcome));
                break;
            }
            cur = parent_dir_bytes(cur);
        }
        let Some((old_dir, outcome)) = matched else {
            continue;
        };

        match outcome {
            DirRenameOutcome::SplitTie => {
                if reported_splits.insert(old_dir.to_vec()) {
                    let src_s = String::from_utf8_lossy(old_dir);
                    diagnostics.push(DirRenameDiagnostic {
                        sort_path: old_dir.to_vec(),
                        message: format!(
                            "CONFLICT (directory rename split): Unclear where to rename {} to; it was renamed to multiple other directories, with no destination getting a majority of the files.",
                            src_s
                        ),
                        is_conflict: true,
                    });
                }
                continue;
            }
            DirRenameOutcome::Renamed(new_dir) => {
                // Doubly / N-way transitive rename avoidance: exact key lookup on `new_dir`
                // in the file side's own activated directory-rename map (not ancestor match,
                // preserving `12b2` and `12l`).
                if matches!(
                    dir_renames_on_file_side.get(new_dir.as_slice()),
                    Some(DirRenameOutcome::Renamed(_))
                ) {
                    let old_dir_s = String::from_utf8_lossy(old_dir);
                    let new_dir_s = String::from_utf8_lossy(new_dir);
                    let old_dest_s = String::from_utf8_lossy(old_dest);
                    diagnostics.push(DirRenameDiagnostic {
                        sort_path: old_dest.clone(),
                        message: format!(
                            "WARNING: Avoiding applying {} -> {} rename to {}, because {} itself was renamed.",
                            old_dir_s, new_dir_s, old_dest_s, new_dir_s
                        ),
                        is_conflict: false,
                    });
                    continue;
                }

                let rel = &old_dest[old_dir.len() + 1..];
                let mut new_dest = Vec::with_capacity(new_dir.len() + 1 + rel.len());
                if !new_dir.is_empty() {
                    new_dest.extend_from_slice(new_dir);
                    new_dest.push(b'/');
                }
                new_dest.extend_from_slice(rel);
                if new_dest == *old_dest {
                    continue;
                }

                let orig_path = file_side_renames_by_dst.get(old_dest).cloned();
                let base_leaf = match &orig_path {
                    Some(orig) => tree_lookup_leaf(odb, base_tree, orig)?,
                    None => None,
                };

                apps.push(DirRenameApplication {
                    file_side,
                    orig_path,
                    old_dest: old_dest.clone(),
                    new_dest,
                    base_leaf,
                    file_side_leaf: (*mode, *oid),
                    other_side_leaf: None,
                });
            }
        }
    }
    Ok(apps)
}

fn collect_same_side_valid_targets(
    leaves: &BTreeMap<Vec<u8>, (FileMode, ObjectId)>,
    candidates: &[DirRenameApplication],
) -> BTreeSet<Vec<u8>> {
    let mut dest_counts: BTreeMap<&[u8], usize> = BTreeMap::new();
    for c in candidates {
        if leaves.contains_key(&c.old_dest) {
            *dest_counts.entry(c.new_dest.as_slice()).or_default() += 1;
        }
    }
    let mut valid = BTreeSet::new();
    for (dest, count) in dest_counts {
        if count == 1 && !path_collides_in_leaves(leaves, dest) {
            valid.insert(dest.to_vec());
        }
    }
    valid
}

fn path_collides_in_leaves(
    leaves: &BTreeMap<Vec<u8>, (FileMode, ObjectId)>,
    path: &[u8],
) -> bool {
    if leaves.contains_key(path) {
        return true;
    }
    // Check if `path` would sit as a file where a directory already exists.
    let mut dir_prefix = Vec::with_capacity(path.len() + 1);
    dir_prefix.extend_from_slice(path);
    dir_prefix.push(b'/');
    if let Some((next_key, _)) = leaves.range(dir_prefix.clone()..).next() {
        if next_key.starts_with(&dir_prefix) {
            return true;
        }
    }
    // Check if any ancestor prefix of `path` is already a leaf file.
    let mut anc = parent_dir_bytes(path);
    while !anc.is_empty() {
        if leaves.contains_key(anc) {
            return true;
        }
        anc = parent_dir_bytes(anc);
    }
    false
}

fn apply_relocations_to_tree(
    odb: &Odb,
    side_tree: &ObjectId,
    orig_leaves: BTreeMap<Vec<u8>, (FileMode, ObjectId)>,
    candidates: Vec<DirRenameApplication>,
    diagnostics: &mut Vec<DirRenameDiagnostic>,
) -> Result<(ObjectId, Vec<DirRenameApplication>), CliError> {
    if candidates.is_empty() {
        return Ok((*side_tree, Vec::new()));
    }

    let mut by_dest: BTreeMap<Vec<u8>, Vec<DirRenameApplication>> = BTreeMap::new();
    for app in candidates {
        if !orig_leaves.contains_key(&app.old_dest) {
            continue;
        }
        by_dest.entry(app.new_dest.clone()).or_default().push(app);
    }

    let mut leaves = orig_leaves.clone();
    let mut accepted = Vec::new();
    let mut accepted_targets: BTreeMap<Vec<u8>, (FileMode, ObjectId)> = BTreeMap::new();

    for (new_dest, mut group) in by_dest {
        group.sort_by(|a, b| a.old_dest.cmp(&b.old_dest));
        let dest_s = String::from_utf8_lossy(&new_dest).into_owned();
        let paths_joined = group
            .iter()
            .map(|a| String::from_utf8_lossy(&a.old_dest).into_owned())
            .collect::<Vec<_>>()
            .join(", ");

        if path_collides_in_leaves(&orig_leaves, &new_dest) {
            diagnostics.push(DirRenameDiagnostic {
                sort_path: new_dest,
                message: format!(
                    "CONFLICT (implicit dir rename): Existing file/dir at {} in the way of implicit directory rename(s) putting the following path(s) there: {}.",
                    dest_s, paths_joined
                ),
                is_conflict: true,
            });
            continue;
        }

        if group.len() > 1 {
            diagnostics.push(DirRenameDiagnostic {
                sort_path: new_dest,
                message: format!(
                    "CONFLICT (implicit dir rename): Cannot map more than one path to {}; implicit directory renames tried to put these paths there: {}",
                    dest_s, paths_joined
                ),
                is_conflict: true,
            });
            continue;
        }

        let app = group.into_iter().next().expect("non-empty group");
        if path_collides_in_leaves(&accepted_targets, &app.new_dest) {
            diagnostics.push(DirRenameDiagnostic {
                sort_path: new_dest,
                message: format!(
                    "CONFLICT (implicit dir rename): Existing file/dir at {} in the way of implicit directory rename(s) putting the following path(s) there: {}.",
                    dest_s, paths_joined
                ),
                is_conflict: true,
            });
            continue;
        }

        leaves.remove(&app.old_dest);
        leaves.insert(app.new_dest.clone(), app.file_side_leaf);
        accepted_targets.insert(app.new_dest.clone(), app.file_side_leaf);
        accepted.push(app);
    }

    if accepted.is_empty() {
        return Ok((*side_tree, accepted));
    }
    let new_tree = write_tree_from_leaves(odb, &leaves)?;
    Ok((new_tree, accepted))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::merge_ort::merge_commits_cli;
    use crate::repo::Repo;
    use std::fs;
    use std::path::PathBuf;

    struct TestDirRenameRepo {
        dir: PathBuf,
        repo: Repo,
    }

    impl TestDirRenameRepo {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "rgit_dir_rename_{}_{}_{}",
                name,
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            let _ = fs::remove_dir_all(&dir);
            let gd = dir.join(".git");
            fs::create_dir_all(gd.join("objects/pack")).unwrap();
            fs::create_dir_all(gd.join("refs/heads")).unwrap();
            fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
            fs::write(
                gd.join("config"),
                "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n",
            )
            .unwrap();
            let gopts = crate::global::GlobalOpts {
                git_dir: Some(gd),
                work_tree: Some(dir.clone()),
                ..crate::global::GlobalOpts::default()
            };
            let repo = Repo::open(&gopts).unwrap();
            TestDirRenameRepo { dir, repo }
        }

        fn mk_commit(&self, files: &[(&[u8], &[u8])], parents: &[ObjectId], ts: i64) -> ObjectId {
            let odb = self.repo.odb();
            let mut leaves = BTreeMap::new();
            for (p, body) in files {
                let oid = odb.write(ObjectKind::Blob, body).unwrap();
                leaves.insert(p.to_vec(), (FileMode::Regular, oid));
            }
            let tree = write_tree_from_leaves(odb, &leaves).unwrap();
            let sig = rgit_object::Signature::new(
                "Test",
                "test@example.com",
                rgit_object::Timestamp::new(ts, 0),
            );
            let c = rgit_object::Commit::new(
                tree,
                parents.to_vec(),
                sig.clone(),
                sig,
                Vec::new(),
                "msg\n".to_string(),
            );
            odb.write(ObjectKind::Commit, &c.serialize()).unwrap()
        }

        fn read_tree_blob(&self, tree_oid: &ObjectId, path: &[u8]) -> String {
            let (_, oid) = tree_lookup_leaf(self.repo.odb(), tree_oid, path)
                .unwrap()
                .expect("blob missing in tree");
            String::from_utf8(read_blob_bytes_cli(self.repo.odb(), &oid).unwrap()).unwrap()
        }
    }

    impl Drop for TestDirRenameRepo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn directory_rename_modes_true_conflict_and_false() {
        let env = TestDirRenameRepo::new("modes");
        let bq1 = b"1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n";
        let bq2 = b"1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n";
        let w = b"a\nb\nc\nd\ne\nf\ng\nh\ni\nj\nk\n";

        let base = env.mk_commit(&[(b"bq", bq1), (b"foo/whatever", w)], &[], 1_000);
        let side_a = env.mk_commit(&[(b"foo/bq", bq2), (b"foo/whatever", w)], &[base], 2_000);
        let side_b = env.mk_commit(&[(b"bq", bq1), (b"bar/whatever", w)], &[base], 2_100);

        // DirRenameMode::True -> clean relocation to bar/bq with `Path updated:` info message.
        let opts_true = CliMergeOpts {
            dir_rename_mode: DirRenameMode::True,
            ours_label: "A^0".to_string(),
            theirs_label: "B^0".to_string(),
            ..CliMergeOpts::default()
        };
        let r_true = merge_commits_cli(&env.repo, &side_a, &side_b, &opts_true).unwrap();
        assert_eq!(r_true.status, MergeStatus::Clean);
        assert!(r_true.index.get(b"bar/bq", 0).is_some());
        assert!(r_true.index.get(b"bar/whatever", 0).is_some());
        assert!(r_true.index.get(b"foo/bq", 0).is_none());
        assert!(r_true.messages.iter().any(|m| {
            m == "Path updated: bq renamed to foo/bq in A^0, inside a directory that was renamed in B^0; moving it to bar/bq."
        }));

        // DirRenameMode::Conflict -> emits CONFLICT (file location) and marks bar/bq unmerged.
        let opts_conflict = CliMergeOpts {
            dir_rename_mode: DirRenameMode::Conflict,
            ours_label: "A^0".to_string(),
            theirs_label: "B^0".to_string(),
            ..CliMergeOpts::default()
        };
        let r_conf = merge_commits_cli(&env.repo, &side_a, &side_b, &opts_conflict).unwrap();
        assert_eq!(r_conf.status, MergeStatus::Conflicts);
        assert!(r_conf.messages.iter().any(|m| {
            m == "CONFLICT (file location): bq renamed to foo/bq in A^0, inside a directory that was renamed in B^0, suggesting it should perhaps be moved to bar/bq."
        }));
        assert!(r_conf.index.get(b"bar/bq", 0).is_none());
        assert!(r_conf.index.get(b"bar/bq", 2).is_some());

        // DirRenameMode::False -> keeps foo/bq in foo/ without relocation.
        let opts_false = CliMergeOpts {
            dir_rename_mode: DirRenameMode::False,
            ours_label: "A^0".to_string(),
            theirs_label: "B^0".to_string(),
            ..CliMergeOpts::default()
        };
        let r_false = merge_commits_cli(&env.repo, &side_a, &side_b, &opts_false).unwrap();
        assert_eq!(r_false.status, MergeStatus::Clean);
        assert!(r_false.index.get(b"foo/bq", 0).is_some());
        assert!(r_false.index.get(b"bar/bq", 0).is_none());
        assert!(r_false.messages.is_empty());
    }

    #[test]
    fn directory_rename_four_stacked_conflict() {
        let env = TestDirRenameRepo::new("4stacked");
        let base = env.mk_commit(
            &[
                (b"foo", b"1\n2\n3\n4\n5\n"),
                (b"olddir/a", b"a\n"),
                (b"olddir/b", b"b\n"),
                (b"olddir/c", b"c\n"),
            ],
            &[],
            1_000,
        );
        let side_a = env.mk_commit(
            &[
                (b"newdir/a", b"a\n"),
                (b"newdir/b", b"b\n"),
                (b"newdir/c", b"c\n"),
                (b"newdir/bar/file", b""),
            ],
            &[base],
            2_000,
        );
        let side_b = env.mk_commit(
            &[
                (b"olddir/a", b"a\n"),
                (b"olddir/b", b"b\n"),
                (b"olddir/c", b"c\n"),
                (b"olddir/bar", b"1\n2\n3\n4\n5\n6\n"),
            ],
            &[base],
            2_100,
        );

        let opts = CliMergeOpts {
            dir_rename_mode: DirRenameMode::Conflict,
            ours_label: "A^0".to_string(),
            theirs_label: "B^0".to_string(),
            ..CliMergeOpts::default()
        };
        let res = merge_commits_cli(&env.repo, &side_a, &side_b, &opts).unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        assert_eq!(
            res.messages,
            vec![
                "CONFLICT (file location): foo renamed to olddir/bar in B^0, inside a directory that was renamed in A^0, suggesting it should perhaps be moved to newdir/bar.",
                "CONFLICT (rename/delete): foo renamed to newdir/bar in B^0, but deleted in A^0.",
                "CONFLICT (file/directory): directory in the way of newdir/bar from B^0; moving it to newdir/bar~B^0 instead.",
                "CONFLICT (modify/delete): newdir/bar~B^0 deleted in A^0 and modified in B^0.  Version B^0 of newdir/bar~B^0 left in tree.",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        assert!(res.index.get(b"newdir/bar~B^0", 1).is_some());
        assert!(res.index.get(b"newdir/bar~B^0", 3).is_some());
        assert!(res.index.get(b"newdir/bar", 0).is_none());
    }

    #[test]
    fn split_tie_conflicts_only_when_file_added_in_tied_dir() {
        let env = TestDirRenameRepo::new("split_tie");
        let base = env.mk_commit(&[(b"z/b", b"b\n"), (b"z/c", b"c\n")], &[], 1_000);
        let side_a = env.mk_commit(&[(b"y/b", b"b\n"), (b"w/c", b"c\n")], &[base], 2_000);
        let side_b_2a = env.mk_commit(
            &[(b"z/b", b"b\n"), (b"z/c", b"c\n"), (b"z/d", b"d\n")],
            &[base],
            2_100,
        );
        let side_b_2b = env.mk_commit(
            &[(b"z/b", b"b\n"), (b"z/c", b"c\n"), (b"x/d", b"d\n")],
            &[base],
            2_200,
        );

        let opts = CliMergeOpts {
            dir_rename_mode: DirRenameMode::True,
            ours_label: "HEAD".to_string(),
            theirs_label: "B^0".to_string(),
            ..CliMergeOpts::default()
        };

        // 2a: file added inside tied directory -> CONFLICT (directory rename split), stage 0 kept.
        let r2a = merge_commits_cli(&env.repo, &side_a, &side_b_2a, &opts).unwrap();
        assert_eq!(r2a.status, MergeStatus::Conflicts);
        assert!(r2a.messages.iter().any(|m| {
            m == "CONFLICT (directory rename split): Unclear where to rename z to; it was renamed to multiple other directories, with no destination getting a majority of the files."
        }));
        assert!(r2a.index.unmerged_paths().is_empty());
        assert!(r2a.index.get(b"z/d", 0).is_some());

        // 2b: file added outside tied directory -> clean merge, no split conflict.
        let r2b = merge_commits_cli(&env.repo, &side_a, &side_b_2b, &opts).unwrap();
        assert_eq!(r2b.status, MergeStatus::Clean);
        assert!(!r2b.messages.iter().any(|m| m.contains("directory rename split")));
        assert!(r2b.index.get(b"x/d", 0).is_some());
    }

    #[test]
    fn same_side_existing_and_n_to_1_implicit_dir_rename_conflicts() {
        let env = TestDirRenameRepo::new("implicit_conflicts");

        // 5a: same-side existing file `y/e` blocks `z/e -> y/e`, while `z/f -> y/f` succeeds.
        let base_5a = env.mk_commit(
            &[(b"z/b", b"b\n"), (b"z/c", b"c\n"), (b"y/d", b"d\n")],
            &[],
            1_000,
        );
        let a_5a = env.mk_commit(
            &[
                (b"z/b", b"b\n"),
                (b"z/c", b"c\n"),
                (b"y/d", b"d\n"),
                (b"z/e", b"e1\n"),
                (b"z/f", b"f\n"),
                (b"y/e", b"e2\n"),
            ],
            &[base_5a],
            2_000,
        );
        let b_5a = env.mk_commit(
            &[(b"y/b", b"b\n"), (b"y/c", b"c\n"), (b"y/d", b"d\n")],
            &[base_5a],
            2_100,
        );
        let opts = CliMergeOpts {
            dir_rename_mode: DirRenameMode::True,
            ours_label: "HEAD".to_string(),
            theirs_label: "B^0".to_string(),
            ..CliMergeOpts::default()
        };
        let r5a = merge_commits_cli(&env.repo, &a_5a, &b_5a, &opts).unwrap();
        assert_eq!(r5a.status, MergeStatus::Conflicts);
        assert!(r5a.messages.iter().any(|m| {
            m == "CONFLICT (implicit dir rename): Existing file/dir at y/e in the way of implicit directory rename(s) putting the following path(s) there: z/e."
        }));
        assert!(r5a.index.unmerged_paths().is_empty());
        assert!(r5a.index.get(b"z/e", 0).is_some());
        assert!(r5a.index.get(b"y/e", 0).is_some());
        assert!(r5a.index.get(b"y/f", 0).is_some());

        // 9e: N-to-1 same-side collision (`dir1/yo`, `dir2/yo`, `dir3/yo` -> `combined/yo`).
        let base_9e = env.mk_commit(
            &[
                (b"dir1/a", b"a\n"),
                (b"dir1/b", b"b\n"),
                (b"dir2/d", b"d\n"),
                (b"dir2/e", b"e\n"),
                (b"dir3/g", b"g\n"),
                (b"dir3/h", b"h\n"),
            ],
            &[],
            3_000,
        );
        let a_9e = env.mk_commit(
            &[
                (b"dir1/a", b"a\n"),
                (b"dir1/b", b"b\n"),
                (b"dir1/c", b"c\n"),
                (b"dir1/yo", b"yo\n"),
                (b"dir2/d", b"d\n"),
                (b"dir2/e", b"e\n"),
                (b"dir2/f", b"f\n"),
                (b"dir2/yo", b"yo\n"),
                (b"dir3/g", b"g\n"),
                (b"dir3/h", b"h\n"),
                (b"dir3/i", b"i\n"),
                (b"dir3/yo", b"yo\n"),
            ],
            &[base_9e],
            4_000,
        );
        let b_9e = env.mk_commit(
            &[
                (b"combined/a", b"a\n"),
                (b"combined/b", b"b\n"),
                (b"combined/d", b"d\n"),
                (b"combined/e", b"e\n"),
                (b"combined/g", b"g\n"),
                (b"combined/h", b"h\n"),
            ],
            &[base_9e],
            4_100,
        );
        let r9e = merge_commits_cli(&env.repo, &a_9e, &b_9e, &opts).unwrap();
        assert_eq!(r9e.status, MergeStatus::Conflicts);
        assert!(r9e.messages.iter().any(|m| {
            m == "CONFLICT (implicit dir rename): Cannot map more than one path to combined/yo; implicit directory renames tried to put these paths there: dir1/yo, dir2/yo, dir3/yo"
        }));
        assert!(r9e.index.unmerged_paths().is_empty());
        assert!(r9e.index.get(b"dir1/yo", 0).is_some());
        assert!(r9e.index.get(b"dir2/yo", 0).is_some());
        assert!(r9e.index.get(b"dir3/yo", 0).is_some());
        assert!(r9e.index.get(b"combined/c", 0).is_some());
        assert!(r9e.index.get(b"combined/f", 0).is_some());
        assert!(r9e.index.get(b"combined/i", 0).is_some());
    }

    #[test]
    fn doubly_and_n_way_transitive_rename_avoidance() {
        let env = TestDirRenameRepo::new("transitive_avoid");
        let opts = CliMergeOpts {
            dir_rename_mode: DirRenameMode::True,
            ours_label: "HEAD".to_string(),
            theirs_label: "B^0".to_string(),
            ..CliMergeOpts::default()
        };

        // 9c: A renames z->y and adds x/{f,g}; B renames x->z.
        let base_9c = env.mk_commit(
            &[
                (b"z/b", b"b\n"),
                (b"z/c", b"c\n"),
                (b"x/d", b"d\n"),
                (b"x/e", b"e\n"),
                (b"w/f", b"f\n"),
            ],
            &[],
            1_000,
        );
        let a_9c = env.mk_commit(
            &[
                (b"y/b", b"b\n"),
                (b"y/c", b"c\n"),
                (b"x/d", b"d\n"),
                (b"x/e", b"e\n"),
                (b"x/f", b"f\n"),
                (b"x/g", b"g\n"),
            ],
            &[base_9c],
            2_000,
        );
        let b_9c = env.mk_commit(
            &[
                (b"z/b", b"b\n"),
                (b"z/c", b"c\n"),
                (b"z/d", b"d\n"),
                (b"z/e", b"e\n"),
                (b"w/f", b"f\n"),
            ],
            &[base_9c],
            2_100,
        );
        let r9c = merge_commits_cli(&env.repo, &a_9c, &b_9c, &opts).unwrap();
        assert_eq!(r9c.status, MergeStatus::Clean);
        assert!(r9c.messages.iter().any(|m| {
            m == "WARNING: Avoiding applying x -> z rename to x/f, because z itself was renamed."
        }));
        assert!(r9c.messages.iter().any(|m| {
            m == "WARNING: Avoiding applying x -> z rename to x/g, because z itself was renamed."
        }));
        assert!(r9c.index.get(b"x/f", 0).is_some());
        assert!(r9c.index.get(b"x/g", 0).is_some());
        assert!(r9c.index.get(b"y/d", 0).is_some());
        assert!(r9c.index.get(b"y/e", 0).is_some());

        // 9d: N-way chain z->y->x->w->v->u; only v/d -> u/d relocates.
        let base_9d = env.mk_commit(
            &[
                (b"z/a", b"a\n"),
                (b"y/b", b"b\n"),
                (b"x/c", b"c\n"),
                (b"w/d", b"d\n"),
                (b"v/e", b"e\n"),
                (b"u/f", b"f\n"),
            ],
            &[],
            3_000,
        );
        let a_9d = env.mk_commit(
            &[
                (b"y/a", b"a\n"),
                (b"y/b", b"b\n"),
                (b"w/c", b"c\n"),
                (b"w/d", b"d\n"),
                (b"u/e", b"e\n"),
                (b"u/f", b"f\n"),
            ],
            &[base_9d],
            4_000,
        );
        let b_9d = env.mk_commit(
            &[
                (b"z/a", b"a\n"),
                (b"z/t", b"t\n"),
                (b"x/b", b"b\n"),
                (b"x/c", b"c\n"),
                (b"v/d", b"d\n"),
                (b"v/e", b"e\n"),
                (b"u/f", b"f\n"),
            ],
            &[base_9d],
            4_100,
        );
        let r9d = merge_commits_cli(&env.repo, &a_9d, &b_9d, &opts).unwrap();
        assert_eq!(r9d.status, MergeStatus::Clean);
        for expected in [
            "WARNING: Avoiding applying z -> y rename to z/t, because y itself was renamed.",
            "WARNING: Avoiding applying y -> x rename to y/a, because x itself was renamed.",
            "WARNING: Avoiding applying x -> w rename to x/b, because w itself was renamed.",
            "WARNING: Avoiding applying w -> v rename to w/c, because v itself was renamed.",
        ] {
            assert!(
                r9d.messages.iter().any(|m| m == expected),
                "missing warning `{}` in {:?}",
                expected,
                r9d.messages
            );
        }
        assert!(r9d.index.get(b"z/t", 0).is_some());
        assert!(r9d.index.get(b"u/d", 0).is_some());
        assert!(r9d.index.get(b"v/d", 0).is_none());
    }

    #[test]
    fn on_demand_activation_distinguishes_12b1_and_12b2() {
        let env = TestDirRenameRepo::new("12b");
        let opts = CliMergeOpts {
            dir_rename_mode: DirRenameMode::True,
            ours_label: "HEAD".to_string(),
            theirs_label: "B^0".to_string(),
            ..CliMergeOpts::default()
        };

        let base = env.mk_commit(
            &[
                (b"node1/leaf1", b"leaf1\n"),
                (b"node1/leaf2", b"leaf2\n"),
                (b"node2/leaf3", b"leaf3\n"),
                (b"node2/leaf4", b"leaf4\n"),
            ],
            &[],
            1_000,
        );

        // 12b1: no direct additions in node1/ or node2/ -> neither directory is activated.
        let a_12b1 = env.mk_commit(
            &[
                (b"node1/leaf1", b"leaf1\n"),
                (b"node1/leaf2", b"leaf2\n"),
                (b"node1/node2/leaf3", b"leaf3\n"),
                (b"node1/node2/leaf4", b"leaf4\n"),
            ],
            &[base],
            2_000,
        );
        let b_12b1 = env.mk_commit(
            &[
                (b"node2/node1/leaf1", b"leaf1\n"),
                (b"node2/node1/leaf2", b"leaf2\n"),
                (b"node2/leaf3", b"leaf3\n"),
                (b"node2/leaf4", b"leaf4\n"),
            ],
            &[base],
            2_100,
        );
        let r1 = merge_commits_cli(&env.repo, &a_12b1, &b_12b1, &opts).unwrap();
        assert_eq!(r1.status, MergeStatus::Clean);
        assert!(r1.index.get(b"node2/node1/leaf1", 0).is_some());
        assert!(r1.index.get(b"node1/node2/leaf3", 0).is_some());
        assert!(r1.index.get(b"node1/node2/node1/leaf1", 0).is_none());

        // 12b2: adding node1/leaf5 and node2/leaf6 activates both directory renames.
        let a_12b2 = env.mk_commit(
            &[
                (b"node1/leaf1", b"leaf1\n"),
                (b"node1/leaf2", b"leaf2\n"),
                (b"node1/leaf5", b"leaf5\n"),
                (b"node1/node2/leaf3", b"leaf3\n"),
                (b"node1/node2/leaf4", b"leaf4\n"),
            ],
            &[base],
            3_000,
        );
        let b_12b2 = env.mk_commit(
            &[
                (b"node2/node1/leaf1", b"leaf1\n"),
                (b"node2/node1/leaf2", b"leaf2\n"),
                (b"node2/leaf3", b"leaf3\n"),
                (b"node2/leaf4", b"leaf4\n"),
                (b"node2/leaf6", b"leaf6\n"),
            ],
            &[base],
            3_100,
        );
        let r2 = merge_commits_cli(&env.repo, &a_12b2, &b_12b2, &opts).unwrap();
        assert_eq!(r2.status, MergeStatus::Clean);
        assert!(r2.index.get(b"node1/node2/node1/leaf1", 0).is_some());
        assert!(r2.index.get(b"node2/node1/node2/leaf3", 0).is_some());
        assert!(r2.index.get(b"node2/node1/leaf5", 0).is_some());
        assert!(r2.index.get(b"node1/node2/leaf6", 0).is_some());
    }

    #[test]
    fn cross_side_target_collision_suppression_both_directions_12l() {
        let env = TestDirRenameRepo::new("12l");
        let base = env.mk_commit(
            &[(b"sub1/file", b"file\n"), (b"sub2/other", b"other\n")],
            &[],
            1_000,
        );
        let side_a = env.mk_commit(
            &[
                (b"sub3/file", b"file\n"),
                (b"sub2/other", b"other\n"),
                (b"sub2/new_add_add_file", b"conflicting\n"),
            ],
            &[base],
            2_000,
        );
        let side_b = env.mk_commit(
            &[
                (b"sub1/file", b"file\n"),
                (b"sub1/newfile", b"brand\n"),
                (b"sub1/sub2/other", b"other\n"),
                (b"sub1/sub2/new_add_add_file", b"dissimilar\n"),
            ],
            &[base],
            2_100,
        );

        // B into A
        let opts_ba = CliMergeOpts {
            dir_rename_mode: DirRenameMode::True,
            ours_label: "HEAD".to_string(),
            theirs_label: "B^0".to_string(),
            ..CliMergeOpts::default()
        };
        let r_ba = merge_commits_cli(&env.repo, &side_a, &side_b, &opts_ba).unwrap();
        assert_eq!(r_ba.status, MergeStatus::Conflicts);
        assert!(r_ba.index.get(b"sub3/file", 0).is_some());
        assert!(r_ba.index.get(b"sub3/newfile", 0).is_some());
        assert!(r_ba.index.get(b"sub3/sub2/other", 0).is_some());
        assert!(r_ba.index.get(b"sub1/sub2/new_add_add_file", 2).is_some());
        assert!(r_ba.index.get(b"sub1/sub2/new_add_add_file", 3).is_some());
        assert!(r_ba.index.get(b"sub3/sub2/new_add_add_file", 0).is_none());

        // A into B
        let opts_ab = CliMergeOpts {
            dir_rename_mode: DirRenameMode::True,
            ours_label: "HEAD".to_string(),
            theirs_label: "A^0".to_string(),
            ..CliMergeOpts::default()
        };
        let r_ab = merge_commits_cli(&env.repo, &side_b, &side_a, &opts_ab).unwrap();
        assert_eq!(r_ab.status, MergeStatus::Conflicts);
        assert!(r_ab.index.get(b"sub3/file", 0).is_some());
        assert!(r_ab.index.get(b"sub3/newfile", 0).is_some());
        assert!(r_ab.index.get(b"sub3/sub2/other", 0).is_some());
        assert!(r_ab.index.get(b"sub1/sub2/new_add_add_file", 2).is_some());
        assert!(r_ab.index.get(b"sub1/sub2/new_add_add_file", 3).is_some());
        let body = env.read_tree_blob(&r_ab.tree.unwrap(), b"sub1/sub2/new_add_add_file");
        assert!(body.contains("<<<<<<< HEAD:sub1/sub2/new_add_add_file\n"));
        assert!(body.contains(">>>>>>> A^0:sub2/new_add_add_file\n"));
    }

    #[test]
    fn transitive_1to2_and_1to1_relocations_7c_13c_13d() {
        let env = TestDirRenameRepo::new("transitive_1to2_1to1");
        let opts_true = CliMergeOpts {
            dir_rename_mode: DirRenameMode::True,
            ours_label: "HEAD".to_string(),
            theirs_label: "B^0".to_string(),
            ..CliMergeOpts::default()
        };
        let opts_conf = CliMergeOpts {
            dir_rename_mode: DirRenameMode::Conflict,
            ours_label: "HEAD".to_string(),
            theirs_label: "B^0".to_string(),
            ..CliMergeOpts::default()
        };

        // 7c: 1-to-2 rename where B's `x/d -> z/d` relocates to `y/d`.
        let base_7c = env.mk_commit(
            &[(b"z/b", b"b\n"), (b"z/c", b"c\n"), (b"x/d", b"d\n")],
            &[],
            1_000,
        );
        let a_7c = env.mk_commit(
            &[(b"y/b", b"b\n"), (b"y/c", b"c\n"), (b"w/d", b"d\n")],
            &[base_7c],
            2_000,
        );
        let b_7c = env.mk_commit(
            &[(b"z/b", b"b\n"), (b"z/c", b"c\n"), (b"z/d", b"d\n")],
            &[base_7c],
            2_100,
        );
        let r7c = merge_commits_cli(&env.repo, &a_7c, &b_7c, &opts_true).unwrap();
        assert_eq!(r7c.status, MergeStatus::Conflicts);
        assert!(r7c
            .messages
            .iter()
            .any(|m| m.contains("CONFLICT (rename/rename)") && m.contains("w/d") && m.contains("y/d")));
        assert!(r7c.index.get(b"x/d", 1).is_some());
        assert!(r7c.index.get(b"w/d", 2).is_some());
        assert!(r7c.index.get(b"y/d", 3).is_some());

        // 13c: 1-to-1 convergence (`x/d -> y/d` on A, `x/d -> z/d -> y/d` on B).
        let base_13c = env.mk_commit(
            &[
                (b"x/d", b"1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n"),
                (b"x/e", b"e\n"),
                (b"z/b", b"b\n"),
                (b"z/c", b"c\n"),
            ],
            &[],
            3_000,
        );
        let a_13c = env.mk_commit(
            &[
                (b"y/d", b"1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n"),
                (b"x/e", b"e\n"),
                (b"y/b", b"b\n"),
                (b"y/c", b"c\n"),
            ],
            &[base_13c],
            4_000,
        );
        let b_13c = env.mk_commit(
            &[
                (b"z/d", b"1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n"),
                (b"x/e", b"e\n"),
                (b"z/b", b"b\n"),
                (b"z/c", b"c\n"),
            ],
            &[base_13c],
            4_100,
        );
        let r13c_info = merge_commits_cli(&env.repo, &a_13c, &b_13c, &opts_true).unwrap();
        assert_eq!(r13c_info.status, MergeStatus::Clean);
        assert!(r13c_info.index.get(b"y/d", 0).is_some());
        assert!(r13c_info.messages.iter().any(|m| {
            m == "Path updated: x/d renamed to z/d in B^0, inside a directory that was renamed in HEAD; moving it to y/d."
        }));
        let r13c_conf = merge_commits_cli(&env.repo, &a_13c, &b_13c, &opts_conf).unwrap();
        assert_eq!(r13c_conf.status, MergeStatus::Conflicts);
        assert!(r13c_conf.index.get(b"y/d", 1).is_some());
        assert!(r13c_conf.index.get(b"y/d", 2).is_some());
        assert!(r13c_conf.index.get(b"y/d", 3).is_some());

        // 13d: dual transitive convergence (`a/y -> b/y -> d/y` on A, `a/y -> c/y -> d/y` on B).
        let base_13d = env.mk_commit(
            &[
                (b"a/z", b"z\n"),
                (b"a/y", b"y\n"),
                (b"b/x", b"x\n"),
                (b"c/w", b"w\n"),
            ],
            &[],
            5_000,
        );
        let a_13d = env.mk_commit(
            &[
                (b"a/z", b"z\n"),
                (b"b/y", b"y\n"),
                (b"b/x", b"x\n"),
                (b"d/w", b"w\n"),
            ],
            &[base_13d],
            6_000,
        );
        let b_13d = env.mk_commit(
            &[
                (b"a/z", b"z\n"),
                (b"d/x", b"x\n"),
                (b"c/y", b"y\n"),
                (b"c/w", b"w\n"),
            ],
            &[base_13d],
            6_100,
        );
        let r13d_conf = merge_commits_cli(&env.repo, &a_13d, &b_13d, &opts_conf).unwrap();
        assert_eq!(r13d_conf.status, MergeStatus::Conflicts);
        assert_eq!(
            r13d_conf.messages,
            vec![
                "CONFLICT (file location): a/y renamed to b/y in HEAD, inside a directory that was renamed in B^0, suggesting it should perhaps be moved to d/y.",
                "CONFLICT (file location): a/y renamed to c/y in B^0, inside a directory that was renamed in HEAD, suggesting it should perhaps be moved to d/y.",
                AUTOMATIC_MERGE_FAILED_MSG,
            ]
        );
        assert!(r13d_conf.index.get(b"d/y", 1).is_some());
        assert!(r13d_conf.index.get(b"d/y", 2).is_some());
        assert!(r13d_conf.index.get(b"d/y", 3).is_some());
    }

    #[test]
    fn ort_2to1_add_add_conflict_marker_labels_1d_and_7b() {
        let env = TestDirRenameRepo::new("ort_labels");
        let opts = CliMergeOpts {
            dir_rename_mode: DirRenameMode::True,
            ours_label: "HEAD".to_string(),
            theirs_label: "B^0".to_string(),
            ..CliMergeOpts::default()
        };

        // 1d: both sides relocate into `x/wham` (`y/wham` vs `z/wham`).
        let base_1d = env.mk_commit(
            &[
                (b"z/b", b"b\n"),
                (b"z/c", b"c\n"),
                (b"y/d", b"d\n"),
                (b"y/e", b"e\n"),
            ],
            &[],
            1_000,
        );
        let a_1d = env.mk_commit(
            &[
                (b"x/b", b"b\n"),
                (b"x/c", b"c\n"),
                (b"y/d", b"d\n"),
                (b"y/e", b"e\n"),
                (b"y/m", b"m\n"),
                (b"y/wham", b"wham1\n"),
            ],
            &[base_1d],
            2_000,
        );
        let b_1d = env.mk_commit(
            &[
                (b"z/b", b"b\n"),
                (b"z/c", b"c\n"),
                (b"x/d", b"d\n"),
                (b"x/e", b"e\n"),
                (b"z/n", b"n\n"),
                (b"z/wham", b"wham2\n"),
            ],
            &[base_1d],
            2_100,
        );
        let r1d = merge_commits_cli(&env.repo, &a_1d, &b_1d, &opts).unwrap();
        assert_eq!(r1d.status, MergeStatus::Conflicts);
        assert_eq!(
            env.read_tree_blob(&r1d.tree.unwrap(), b"x/wham"),
            "<<<<<<< HEAD:y/wham\nwham1\n=======\nwham2\n>>>>>>> B^0:z/wham\n"
        );

        // 7b: only theirs relocates (`w/d -> y/d` on A vs `x/d -> z/d -> y/d` on B).
        let base_7b = env.mk_commit(
            &[
                (b"z/b", b"b\n"),
                (b"z/c", b"c\n"),
                (b"x/d", b"d1\n"),
                (b"w/d", b"d2\n"),
            ],
            &[],
            3_000,
        );
        let a_7b = env.mk_commit(
            &[
                (b"y/b", b"b\n"),
                (b"y/c", b"c\n"),
                (b"x/d", b"d1\n"),
                (b"y/d", b"d2\n"),
            ],
            &[base_7b],
            4_000,
        );
        let b_7b = env.mk_commit(
            &[
                (b"z/b", b"b\n"),
                (b"z/c", b"c\n"),
                (b"z/d", b"d1\n"),
                (b"w/d", b"d2\n"),
            ],
            &[base_7b],
            4_100,
        );
        let r7b = merge_commits_cli(&env.repo, &a_7b, &b_7b, &opts).unwrap();
        assert_eq!(r7b.status, MergeStatus::Conflicts);
        assert_eq!(
            env.read_tree_blob(&r7b.tree.unwrap(), b"y/d"),
            "<<<<<<< HEAD:y/d\nd2\n=======\nd1\n>>>>>>> B^0:z/d\n"
        );
    }
}
