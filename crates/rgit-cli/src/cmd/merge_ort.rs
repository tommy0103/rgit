//! CLI-layer merge orchestration on top of `rgit_merge_rebase`.
//!
//! Deep-module boundary bridging upstream Git CLI merge semantics that extend beyond
//! `rgit_merge_rebase::MergeOptions`:
//! - Exact whitespace strategies (`-Xignore-space-change`, `-Xignore-all-space`,
//!   `-Xignore-space-at-eol`, `-Xignore-cr-at-eol`).
//! - Full `merge` / `diff3` / `zdiff3` conflict marker formatting, including `"empty tree"`
//!   base labels for unrelated histories, custom base label overrides (`rebase --merge` /
//!   `rebase --apply`), and preservation of renamed-file `:path` labels.
//! - Layered `.gitattributes` resolution (`core.attributesFile` / XDG default -> `ours` tree
//!   `.gitattributes` -> worktree `.gitattributes` -> `<common_dir>/info/attributes`) so
//!   `binary` / `-merge` / `merge=union` / `merge=ours` / `conflict-marker-size` apply
//!   consistently with `-Xours`/`-Xtheirs`.
//! - Composable directory-rename detection & application seam (`plan_directory_renames` /
//!   `apply_directory_rename_post_merge`) honoring `merge.directoryRenames` (`false` / `true` /
//!   `conflict`) and serving as the plug-in seam for `cmd/merge_dir_rename.rs`.
//! - Exact rename option parsing, config precedence (`merge.renames` > `diff.renames`,
//!   `merge.renameLimit` > `diff.renameLimit`), inexact `renameLimit` enforcement, and 0-byte
//!   empty-blob non-rename invariants delegated to `cmd/merge_rename.rs`, plus worktree mtime
//!   preservation for unchanged unmerged files in `apply_merge_to_worktree_cli`.

use crate::cli_util::{
    abbrev_oid, clean_crlf_for_checkin, core_ignorecase, peel_to_commit, CliError,
};
use crate::cmd::apply_ws::convert_git_to_worktree;
use crate::cmd::merge::{flatten_tree_leaves, read_commit, write_tree_from_leaves};
use crate::cmd::merge_rename::{
    detect_side_renames_with_config, diff_tree_leaves_changed, fix_mixed_empty_blob_renames,
    plan_merge_renames, MergeRenameConfig, MergeRenamePlan, DEFAULT_MERGE_RENAME_LIMIT,
    DEFAULT_RENAME_THRESHOLD, EMPTY_BLOB_HEX,
};
use crate::cmd::merge_subtree::{shift_trees_for_subtree, SubtreeOption};
use crate::repo::Repo;
use rgit_index_worktree::{EntryFlags, Index, IndexEntry, IndexWriteOptions, StatData};
use rgit_merge_rebase::conflict::{
    format_add_add_conflict, format_binary_warning, format_content_conflict,
    AUTOMATIC_MERGE_FAILED_MSG, DEFAULT_CONFLICT_MARKER_SIZE,
};
use rgit_merge_rebase::{
    apply_merge_to_worktree, merge_blobs, merge_commits, merge_trees, resolve_blob_merge_attrs,
    BlobMergeAttrs, BlobMergeOptions, BlobMergeResult, ConflictKind, ConflictPath, ConflictStyle,
    MergeDriver, MergeFavor, MergeOptions, MergeResult, MergeStatus,
};
use rgit_object::{compare_tree_names, hash_object, FileMode, ObjectId, ObjectKind, Tree, TreeEntry};
use rgit_odb_pack::Odb;
use rgit_refs_config::{AttributeStack, Config, IgnoreStack, MatchResult};
use rgit_revwalk_diff::DiffAlgorithm;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::ffi::OsStr;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Inner virtual merge-base label for side 1 (matches upstream Git `merge-ort.c`).
const VIRTUAL_OURS_LABEL: &str = "Temporary merge branch 1";

/// Inner virtual merge-base label for side 2 (matches upstream Git `merge-ort.c`).
const VIRTUAL_THEIRS_LABEL: &str = "Temporary merge branch 2";

/// Outer `diff3` base label when merging against a synthesized virtual merge base.
const MERGED_COMMON_ANCESTORS_LABEL: &str = "merged common ancestors";

/// Whitespace handling strategy requested via `-Xignore-*` or `merge-recursive --ignore-*`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WhitespaceStrategy {
    /// Compare whitespace literally.
    #[default]
    None,
    /// Ignore changes in the amount of whitespace (`-Xignore-space-change`).
    IgnoreSpaceChange,
    /// Ignore all whitespace when comparing lines (`-Xignore-all-space`).
    IgnoreAllSpace,
    /// Ignore whitespace changes only at end of line (`-Xignore-space-at-eol`).
    IgnoreSpaceAtEol,
    /// Ignore carriage-return differences at end of line (`-Xignore-cr-at-eol`).
    IgnoreCrAtEol,
}

/// Conflict marker presentation style configured via `merge.conflictstyle`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CliConflictStyle {
    /// Standard 2-way markers (`<<<<<<<` / `=======` / `>>>>>>>`).
    #[default]
    Merge,
    /// 3-way markers including full common ancestor (`|||||||`).
    Diff3,
    /// Zealous diff3: shrinks common ours/theirs prefix & suffix out of conflicts.
    ZDiff3,
}

impl CliConflictStyle {
    /// Parses `merge.conflictstyle` from repository config (defaults to [`CliConflictStyle::Merge`]).
    pub fn from_config(config: &Config) -> Self {
        match config.get("merge.conflictstyle") {
            Some(s) if s.trim().eq_ignore_ascii_case("diff3") => CliConflictStyle::Diff3,
            Some(s) if s.trim().eq_ignore_ascii_case("zdiff3") => CliConflictStyle::ZDiff3,
            _ => CliConflictStyle::Merge,
        }
    }

    /// Converts into `rgit_merge_rebase::ConflictStyle`.
    pub fn to_conflict_style(self) -> ConflictStyle {
        match self {
            CliConflictStyle::Merge => ConflictStyle::Merge,
            CliConflictStyle::Diff3 => ConflictStyle::Diff3,
            CliConflictStyle::ZDiff3 => ConflictStyle::ZDiff3,
        }
    }
}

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

/// Unified CLI merge configuration covering strategy options, conflict style, whitespace,
/// rename detection, `.gitattributes`, and marker labels.
#[derive(Clone, Debug)]
pub struct CliMergeOpts {
    /// Strategy name (`ort`, `recursive`, `resolve`, `ours`).
    pub strategy: String,
    /// Allow merging unrelated histories (`--allow-unrelated-histories`).
    pub allow_unrelated: bool,
    /// Conflict resolution favor (`-Xours`, `-Xtheirs`).
    pub favor: MergeFavor,
    /// Conflict marker style (`merge`, `diff3`, `zdiff3`).
    pub conflict_style: CliConflictStyle,
    /// Exact whitespace normalization strategy.
    pub whitespace: WhitespaceStrategy,
    /// Enable rename detection (`merge.renames` / `-Xno-renames` / `-Xfind-renames`).
    pub detect_renames: bool,
    /// Rename similarity percentage threshold (`0..=100`).
    pub rename_threshold: u8,
    /// Inexact rename matrix limit (`merge.renameLimit` > `diff.renameLimit`).
    pub rename_limit: usize,
    /// Directory rename detection policy (`merge.directoryRenames`).
    pub dir_rename_mode: DirRenameMode,
    /// Underlying diff algorithm (`-Xpatience`, `-Xdiff-algorithm=...`).
    pub diff_algorithm: DiffAlgorithm,
    /// Base conflict marker width (default `7`).
    pub marker_size: usize,
    /// Honor `.gitattributes` merge drivers and `conflict-marker-size`.
    pub attribute_drivers: bool,
    /// Renormalize CRLF/LF line endings of virtual merge inputs (`merge.renormalize` / `-Xrenormalize`).
    pub renormalize: bool,
    /// Subtree shifting policy (`-s subtree` / `-Xsubtree[=<prefix>]`).
    pub(crate) subtree: SubtreeOption,
    /// Label printed after `<<<<<<<`.
    pub ours_label: String,
    /// Label printed after `>>>>>>>`.
    pub theirs_label: String,
    /// Optional explicit override for the `|||||||` base label (e.g. `"constructed merge base"`).
    pub base_label_override: Option<String>,
}

impl Default for CliMergeOpts {
    fn default() -> Self {
        CliMergeOpts {
            strategy: "ort".to_string(),
            allow_unrelated: false,
            favor: MergeFavor::None,
            conflict_style: CliConflictStyle::Merge,
            whitespace: WhitespaceStrategy::None,
            detect_renames: true,
            rename_threshold: DEFAULT_RENAME_THRESHOLD,
            rename_limit: DEFAULT_MERGE_RENAME_LIMIT,
            dir_rename_mode: DirRenameMode::Conflict,
            diff_algorithm: DiffAlgorithm::Myers,
            marker_size: DEFAULT_CONFLICT_MARKER_SIZE,
            attribute_drivers: true,
            renormalize: false,
            subtree: SubtreeOption::None,
            ours_label: "ours".to_string(),
            theirs_label: "theirs".to_string(),
            base_label_override: None,
        }
    }
}

impl CliMergeOpts {
    /// Returns the resolved [`MergeRenameConfig`] view of this option set.
    pub fn rename_config(&self) -> MergeRenameConfig {
        MergeRenameConfig {
            detect_renames: self.detect_renames,
            rename_threshold: self.rename_threshold,
            rename_limit: self.rename_limit,
            renames_explicit: false,
            rename_limit_explicit: false,
        }
    }

    /// Converts into `rgit_merge_rebase::MergeOptions` for the underlying `ort` merge engine.
    ///
    /// Note: `ignore_whitespace` is only enabled for `IgnoreSpaceChange` because the library
    /// maps `ignore_whitespace: true` exclusively to `ignore_space_change`. Exact handling for
    /// `IgnoreAllSpace`, `IgnoreSpaceAtEol`, and `IgnoreCrAtEol` runs in `post_process_merge_result`.
    pub fn to_merge_options(&self) -> MergeOptions {
        let rcfg = self.rename_config();
        let lib_strategy = if self.strategy == "subtree" {
            "ort".to_string()
        } else {
            self.strategy.clone()
        };
        MergeOptions {
            diff3: matches!(
                self.conflict_style,
                CliConflictStyle::Diff3 | CliConflictStyle::ZDiff3
            ),
            marker_size: self.marker_size,
            detect_renames: rcfg.detect_renames,
            rename_threshold: rcfg.effective_internal_threshold(),
            allow_unrelated: self.allow_unrelated,
            strategy: lib_strategy,
            favor_ours: self.favor == MergeFavor::Ours,
            favor_theirs: self.favor == MergeFavor::Theirs,
            ignore_whitespace: self.whitespace == WhitespaceStrategy::IgnoreSpaceChange,
            attribute_drivers: self.attribute_drivers,
            ours_label: self.ours_label.clone(),
            theirs_label: self.theirs_label.clone(),
        }
    }

    /// Converts into `rgit_merge_rebase::MergeOptions` applying a precomputed [`MergeRenamePlan`].
    pub fn to_merge_options_with_plan(&self, plan: &MergeRenamePlan) -> MergeOptions {
        let mut opts = self.to_merge_options();
        opts.detect_renames = plan.effective_detect_renames;
        opts.rename_threshold = plan.effective_rename_threshold;
        opts
    }
}

/// Parses config defaults and `-X` strategy options into [`CliMergeOpts`].
pub fn parse_cli_merge_opts(
    config: &Config,
    strategy: &str,
    strategy_opts: &[String],
    allow_unrelated: bool,
    ours_label: &str,
    theirs_label: &str,
) -> Result<CliMergeOpts, CliError> {
    let mut rename_cfg = MergeRenameConfig::from_config(config);
    let default_renormalize = config
        .get_bool("merge.renormalize")
        .and_then(|r| r.ok())
        .unwrap_or(false);
    let mut opts = CliMergeOpts {
        strategy: strategy.to_string(),
        allow_unrelated,
        conflict_style: CliConflictStyle::from_config(config),
        dir_rename_mode: DirRenameMode::from_config(config),
        renormalize: default_renormalize,
        subtree: SubtreeOption::from_strategy_name(strategy),
        ours_label: ours_label.to_string(),
        theirs_label: theirs_label.to_string(),
        ..CliMergeOpts::default()
    };

    for opt in strategy_opts {
        if rename_cfg.apply_strategy_option(opt)? {
            continue;
        }
        if opts.subtree.apply_strategy_option(opt) {
            continue;
        }
        match opt.as_str() {
            "ours" => opts.favor = MergeFavor::Ours,
            "theirs" => opts.favor = MergeFavor::Theirs,
            "ignore-space-change" => opts.whitespace = WhitespaceStrategy::IgnoreSpaceChange,
            "ignore-all-space" => opts.whitespace = WhitespaceStrategy::IgnoreAllSpace,
            "ignore-space-at-eol" => opts.whitespace = WhitespaceStrategy::IgnoreSpaceAtEol,
            "ignore-cr-at-eol" => opts.whitespace = WhitespaceStrategy::IgnoreCrAtEol,
            "patience" => opts.diff_algorithm = DiffAlgorithm::Patience,
            "renormalize" => opts.renormalize = true,
            "no-renormalize" => opts.renormalize = false,
            s if s.starts_with("diff-algorithm=") => {
                let algo = &s["diff-algorithm=".len()..];
                opts.diff_algorithm = match algo {
                    "myers" | "default" => DiffAlgorithm::Myers,
                    "minimal" => DiffAlgorithm::Minimal,
                    "patience" => DiffAlgorithm::Patience,
                    "histogram" => DiffAlgorithm::Histogram,
                    other => {
                        return Err(CliError::fatal(format!(
                            "Unknown diff-algorithm '{}' in -X{}",
                            other, s
                        )));
                    }
                };
            }
            other => {
                return Err(CliError::fatal(format!(
                    "Unknown option for merge-ort: -X{}",
                    other
                )));
            }
        }
    }

    opts.detect_renames = rename_cfg.detect_renames;
    opts.rename_threshold = rename_cfg.rename_threshold;
    opts.rename_limit = rename_cfg.rename_limit;

    Ok(opts)
}

/// Loads layered `.gitattributes` matching upstream Git precedence (lowest to highest):
/// 1. `core.attributesFile` / XDG default global attributes
/// 2. `.gitattributes` blobs from `ours_tree` (when provided), shallowest first
/// 3. Root worktree `.gitattributes` (when repository has a working tree)
/// 4. `<common_dir>/info/attributes`
pub fn load_repo_merge_attrs(
    repo: &Repo,
    ours_tree: Option<&ObjectId>,
) -> Result<AttributeStack, CliError> {
    load_repo_merge_attrs_for_paths(repo, ours_tree, &[])
}

fn load_repo_merge_attrs_for_paths(
    repo: &Repo,
    ours_tree: Option<&ObjectId>,
    candidate_paths: &[&[u8]],
) -> Result<AttributeStack, CliError> {
    let mut stack = AttributeStack::new();
    let _ = stack.load_global(repo.config());

    // 2. `.gitattributes` from `ours_tree` (shallowest first, lexicographical tiebreak).
    if let Some(tree_oid) = ours_tree {
        if let Ok(leaves) = flatten_tree_leaves(repo.odb(), tree_oid) {
            let mut attr_entries: Vec<(usize, Vec<u8>, ObjectId)> = Vec::new();
            for (path, &(mode, oid)) in &leaves {
                if !is_regular_file_mode(mode) {
                    continue;
                }
                if path.as_slice() == b".gitattributes" || path.ends_with(b"/.gitattributes") {
                    let depth = path.iter().filter(|&&b| b == b'/').count();
                    attr_entries.push((depth, path.clone(), oid));
                }
            }
            attr_entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for (_, path, oid) in attr_entries {
                if let Ok(Some(obj)) = repo.odb().read(&oid) {
                    let text = String::from_utf8_lossy(obj.data());
                    let dir = match path.iter().rposition(|&b| b == b'/') {
                        Some(pos) => Path::new(OsStr::from_bytes(&path[..pos])),
                        None => Path::new(""),
                    };
                    stack.add_rules(dir, &text);
                }
            }
        }
    }

    // 3. Worktree `.gitattributes` at root + unique ancestor directories of candidate paths.
    if let Some(wt) = repo.paths().work_tree() {
        let mut dirs: BTreeSet<(usize, Vec<u8>)> = BTreeSet::new();
        dirs.insert((0, Vec::new()));
        for &p in candidate_paths {
            let mut slice = p;
            while let Some(pos) = slice.iter().rposition(|&b| b == b'/') {
                let dir = &slice[..pos];
                let depth = dir.iter().filter(|&&b| b == b'/').count() + 1;
                dirs.insert((depth, dir.to_vec()));
                slice = dir;
            }
        }
        for (_, dir_bytes) in dirs {
            let attr_fs = if dir_bytes.is_empty() {
                wt.join(".gitattributes")
            } else {
                wt.join(Path::new(OsStr::from_bytes(&dir_bytes)))
                    .join(".gitattributes")
            };
            if attr_fs.is_file() {
                let base = Path::new(OsStr::from_bytes(&dir_bytes));
                let _ = stack.add_file(base, &attr_fs);
            }
        }
    }

    // 4. `<common_dir>/info/attributes` (highest precedence).
    let _ = stack.add_info_attributes(repo.paths());

    Ok(stack)
}

/// Runs a 3-way blob merge honoring [`CliMergeOpts`] (exact whitespace strategy, `diff3`/`zdiff3`,
/// diff algorithm, layered `.gitattributes`, custom labels, and marker-size bumps).
#[allow(clippy::too_many_arguments)]
pub fn merge_blobs_cli(
    base: &[u8],
    ours: &[u8],
    theirs: &[u8],
    opts: &CliMergeOpts,
    attrs: Option<&AttributeStack>,
    path: &[u8],
    label_override: Option<(&str, &str, &str)>,
    extra_marker_size: usize,
) -> Result<BlobMergeResult, CliError> {
    let base_marker_size = if opts.marker_size == 0 {
        DEFAULT_CONFLICT_MARKER_SIZE
    } else {
        opts.marker_size
    };

    let (ours_lbl, base_lbl, theirs_lbl) = match label_override {
        Some((o, b, t)) => (o.to_string(), b.to_string(), t.to_string()),
        None => (
            opts.ours_label.clone(),
            opts.base_label_override.clone().unwrap_or_default(),
            opts.theirs_label.clone(),
        ),
    };

    let (ignore_space_change, ignore_all_space, ignore_space_at_eol) = match opts.whitespace {
        WhitespaceStrategy::None => (false, false, false),
        WhitespaceStrategy::IgnoreSpaceChange => (true, false, false),
        WhitespaceStrategy::IgnoreAllSpace => (false, true, false),
        WhitespaceStrategy::IgnoreSpaceAtEol => (false, false, true),
        WhitespaceStrategy::IgnoreCrAtEol => {
            let has_cr =
                base.contains(&b'\r') || ours.contains(&b'\r') || theirs.contains(&b'\r');
            (false, false, has_cr)
        }
    };

    let mut blob_opts = BlobMergeOptions {
        style: opts.conflict_style.to_conflict_style(),
        favor: opts.favor,
        driver: MergeDriver::Text,
        marker_size: base_marker_size,
        ours_label: ours_lbl,
        base_label: base_lbl,
        theirs_label: theirs_lbl,
        ignore_space_change,
        ignore_all_space,
        ignore_space_at_eol,
        algorithm: opts.diff_algorithm,
    };

    if opts.attribute_drivers {
        if let Some(stack) = attrs {
            let attr_cfg = resolve_blob_merge_attrs(stack, path);
            blob_opts = blob_opts.with_attrs(attr_cfg);
        }
    }

    if extra_marker_size > 0 {
        blob_opts.marker_size = blob_opts.marker_size.saturating_add(extra_marker_size);
    }

    Ok(merge_blobs(base, ours, theirs, &blob_opts)?)
}

/// Merges two commits using upstream-matching LCA discovery/ordering and recursive virtual
/// merge-base folding (`call_depth + 1`, `Temporary merge branch 1`/`2`, `+2` marker width,
/// `merged common ancestors` outer diff3 label), then applies CLI-layer post-processing for
/// `zdiff3`, `"empty tree"` / custom base labels, exact whitespace strategies, layered
/// worktree/info `.gitattributes`, and ignorecase/empty-file rename tie-breaking.
pub fn merge_commits_cli(
    repo: &Repo,
    ours_commit: &ObjectId,
    theirs_commit: &ObjectId,
    opts: &CliMergeOpts,
) -> Result<MergeResult, CliError> {
    let ours_cid = peel_to_commit(repo.odb(), ours_commit)?;
    let theirs_cid = peel_to_commit(repo.odb(), theirs_commit)?;
    let bases = find_merge_bases_upstream(repo.odb(), &ours_cid, &[theirs_cid])?;

    let ours_tree = *read_commit(repo.odb(), &ours_cid)?.tree();
    let theirs_tree = *read_commit(repo.odb(), &theirs_cid)?.tree();

    let is_trivial_or_unrelated_denied = ours_cid == theirs_cid
        || (bases.len() == 1 && (bases[0] == theirs_cid || bases[0] == ours_cid))
        || (bases.is_empty() && !opts.allow_unrelated);

    // Multi-LCA criss-cross merge, subtree shift (`-s subtree` / `-Xsubtree`), or EOL
    // renormalization (`merge.renormalize` / `-Xrenormalize`): resolve base tree, apply
    // subtree shifting and/or EOL renormalization, and run the full tree-merge pipeline.
    if !is_trivial_or_unrelated_denied
        && !matches!(opts.strategy.as_str(), "ours" | "theirs")
        && ((bases.len() > 1 && opts.strategy != "resolve")
            || opts.subtree.is_enabled()
            || opts.renormalize)
    {
        let (raw_base_tree, default_base_label) = match bases.len() {
            0 => (None, "empty tree".to_string()),
            1 => (
                Some(*read_commit(repo.odb(), &bases[0])?.tree()),
                abbrev_oid(repo.odb(), repo.config(), &bases[0], None),
            ),
            _ if opts.strategy == "resolve" => (
                Some(*read_commit(repo.odb(), &bases[0])?.tree()),
                abbrev_oid(repo.odb(), repo.config(), &bases[0], None),
            ),
            _ => {
                let mut vopts = opts.clone();
                vopts.subtree = SubtreeOption::None;
                let vtree = resolve_virtual_merge_base_upstream(repo, &bases, &vopts, 0)?;
                (Some(vtree), MERGED_COMMON_ANCESTORS_LABEL.to_string())
            }
        };

        let (shifted_base, shifted_theirs) = shift_trees_for_subtree(
            repo.odb(),
            raw_base_tree.as_ref(),
            &ours_tree,
            &theirs_tree,
            &opts.subtree,
        )?;

        let (eff_base, eff_ours_pre_dir, eff_theirs_pre_dir, renorm_map) = if opts.renormalize {
            let attrs = load_merged_tree_attrs(
                repo,
                shifted_base.as_ref(),
                &ours_tree,
                &shifted_theirs,
                false,
            )?;
            renormalize_trees_for_merge(
                repo.odb(),
                repo.config(),
                &attrs,
                shifted_base.as_ref(),
                &ours_tree,
                &shifted_theirs,
            )?
        } else {
            (
                shifted_base,
                ours_tree,
                shifted_theirs,
                RenormalizedBlobMap::default(),
            )
        };

        let mut res = run_three_way_merge_trees_pipeline(
            repo,
            eff_base.as_ref(),
            &eff_ours_pre_dir,
            &eff_theirs_pre_dir,
            &default_base_label,
            opts,
        )?;
        restore_renormalized_conflict_oids(&mut res, &renorm_map);
        return Ok(res);
    }

    // Single-LCA 3-way merge with directory-rename seam and rename-plan enforcement.
    if bases.len() == 1
        && bases[0] != ours_cid
        && bases[0] != theirs_cid
        && ours_cid != theirs_cid
        && !matches!(opts.strategy.as_str(), "resolve" | "ours" | "theirs")
    {
        let base_tree = *read_commit(repo.odb(), &bases[0])?.tree();
        if let Some(dir_plan) =
            plan_directory_renames(repo.odb(), &base_tree, &ours_tree, &theirs_tree, opts)?
        {
            let rename_plan = plan_merge_renames(
                repo.odb(),
                Some(&base_tree),
                &dir_plan.adjusted_ours_tree,
                &dir_plan.adjusted_theirs_tree,
                &opts.rename_config(),
            )?;
            let mut result = merge_trees(
                repo.odb(),
                Some(&base_tree),
                &dir_plan.adjusted_ours_tree,
                &dir_plan.adjusted_theirs_tree,
                &opts.to_merge_options_with_plan(&rename_plan),
            )?;
            if rename_plan.has_empty_blob_rename_hazard && !rename_plan.only_empty_blob_candidates {
                fix_mixed_empty_blob_renames(
                    repo.odb(),
                    &base_tree,
                    &dir_plan.adjusted_ours_tree,
                    &dir_plan.adjusted_theirs_tree,
                    &opts.ours_label,
                    &opts.theirs_label,
                    &mut result,
                )?;
            }
            let raw_base_prefix = short_oid_7(&base_tree);
            let default_base_label = abbrev_oid(repo.odb(), repo.config(), &bases[0], None);
            if opts.conflict_style != CliConflictStyle::Merge {
                let target_base_label = opts
                    .base_label_override
                    .as_deref()
                    .unwrap_or(&default_base_label);
                rewrite_base_label_in_merge_result(
                    repo.odb(),
                    &mut result,
                    &raw_base_prefix,
                    target_base_label,
                )?;
            }
            post_process_merge_result(
                repo,
                Stage0Base::Tree(base_tree),
                &dir_plan.adjusted_ours_tree,
                &dir_plan.adjusted_theirs_tree,
                &default_base_label,
                Some(&raw_base_prefix),
                opts,
                &mut result,
            )?;
            apply_directory_rename_post_merge(&dir_plan, opts, &mut result);
            return Ok(result);
        }
    }

    let single_base_tree = if bases.len() == 1
        && bases[0] != ours_cid
        && bases[0] != theirs_cid
        && ours_cid != theirs_cid
    {
        Some(*read_commit(repo.odb(), &bases[0])?.tree())
    } else {
        None
    };
    let rename_plan = if let Some(bt) = single_base_tree {
        plan_merge_renames(
            repo.odb(),
            Some(&bt),
            &ours_tree,
            &theirs_tree,
            &opts.rename_config(),
        )?
    } else {
        MergeRenamePlan {
            effective_detect_renames: opts.detect_renames,
            effective_rename_threshold: opts.rename_config().effective_internal_threshold(),
            ..MergeRenamePlan::default()
        }
    };

    let mut result = merge_commits(
        repo.odb(),
        &ours_cid,
        &theirs_cid,
        &opts.to_merge_options_with_plan(&rename_plan),
    )?;

    if matches!(
        result.status,
        MergeStatus::UpToDate | MergeStatus::FastForward | MergeStatus::Unrelated
    ) || result.tree.is_none()
    {
        return Ok(result);
    }

    if let Some(bt) = single_base_tree {
        if rename_plan.has_empty_blob_rename_hazard && !rename_plan.only_empty_blob_candidates {
            fix_mixed_empty_blob_renames(
                repo.odb(),
                &bt,
                &ours_tree,
                &theirs_tree,
                &opts.ours_label,
                &opts.theirs_label,
                &mut result,
            )?;
        }
    }

    let (stage0_base_tree, default_base_label) = match bases.len() {
        0 => (Stage0Base::Empty, "empty tree".to_string()),
        1 => {
            let bt = *read_commit(repo.odb(), &bases[0])?.tree();
            let short = abbrev_oid(repo.odb(), repo.config(), &bases[0], None);
            (Stage0Base::Tree(bt), short)
        }
        _ => (
            Stage0Base::VirtualUnavailable,
            MERGED_COMMON_ANCESTORS_LABEL.to_string(),
        ),
    };

    post_process_merge_result(
        repo,
        stage0_base_tree,
        &ours_tree,
        &theirs_tree,
        &default_base_label,
        None,
        opts,
        &mut result,
    )?;

    Ok(result)
}

fn run_three_way_merge_trees_pipeline(
    repo: &Repo,
    base_tree: Option<&ObjectId>,
    ours_tree: &ObjectId,
    theirs_tree: &ObjectId,
    default_base_label: &str,
    opts: &CliMergeOpts,
) -> Result<MergeResult, CliError> {
    let dir_plan = match base_tree {
        Some(bt) if !matches!(opts.strategy.as_str(), "resolve" | "ours" | "theirs") => {
            plan_directory_renames(repo.odb(), bt, ours_tree, theirs_tree, opts)?
        }
        _ => None,
    };
    let (eff_ours_tree, eff_theirs_tree) = match &dir_plan {
        Some(p) => (p.adjusted_ours_tree, p.adjusted_theirs_tree),
        None => (*ours_tree, *theirs_tree),
    };

    let rename_plan = plan_merge_renames(
        repo.odb(),
        base_tree,
        &eff_ours_tree,
        &eff_theirs_tree,
        &opts.rename_config(),
    )?;

    let mut result = merge_trees(
        repo.odb(),
        base_tree,
        &eff_ours_tree,
        &eff_theirs_tree,
        &opts.to_merge_options_with_plan(&rename_plan),
    )?;

    if matches!(
        result.status,
        MergeStatus::UpToDate | MergeStatus::FastForward | MergeStatus::Unrelated
    ) || result.tree.is_none()
    {
        return Ok(result);
    }

    if let Some(bt) = base_tree {
        if rename_plan.has_empty_blob_rename_hazard && !rename_plan.only_empty_blob_candidates {
            fix_mixed_empty_blob_renames(
                repo.odb(),
                bt,
                &eff_ours_tree,
                &eff_theirs_tree,
                &opts.ours_label,
                &opts.theirs_label,
                &mut result,
            )?;
        }
    }

    let raw_base_prefix = base_tree.map(short_oid_7);
    if opts.conflict_style != CliConflictStyle::Merge {
        if let Some(ref raw_pfx) = raw_base_prefix {
            let target_base_label = opts
                .base_label_override
                .as_deref()
                .unwrap_or(default_base_label);
            if target_base_label != raw_pfx {
                rewrite_base_label_in_merge_result(
                    repo.odb(),
                    &mut result,
                    raw_pfx,
                    target_base_label,
                )?;
            }
        }
    }

    let stage0_base = match base_tree {
        Some(bt) => Stage0Base::Tree(*bt),
        None => Stage0Base::Empty,
    };

    post_process_merge_result(
        repo,
        stage0_base,
        &eff_ours_tree,
        &eff_theirs_tree,
        default_base_label,
        raw_base_prefix.as_deref(),
        opts,
        &mut result,
    )?;

    if let Some(plan) = &dir_plan {
        apply_directory_rename_post_merge(plan, opts, &mut result);
    }

    Ok(result)
}

/// Merges two trees against an optional explicit base tree via `rgit_merge_rebase::merge_trees`,
/// then applies CLI-layer post-processing for subtree shifting, EOL renormalization, `zdiff3`,
/// `"empty tree"` / custom base labels, exact whitespace strategies, layered worktree/info
/// `.gitattributes`, directory renames, and ignorecase/empty-file rename tie-breaking.
pub fn merge_trees_cli(
    repo: &Repo,
    base_tree: Option<&ObjectId>,
    ours_tree: &ObjectId,
    theirs_tree: &ObjectId,
    opts: &CliMergeOpts,
) -> Result<MergeResult, CliError> {
    let default_base_label = match base_tree {
        Some(bt) => abbrev_oid(repo.odb(), repo.config(), bt, None),
        None => "empty tree".to_string(),
    };

    let (shifted_base, shifted_theirs) = shift_trees_for_subtree(
        repo.odb(),
        base_tree,
        ours_tree,
        theirs_tree,
        &opts.subtree,
    )?;

    let (eff_base, eff_ours_pre_dir, eff_theirs_pre_dir, renorm_map) = if opts.renormalize {
        let attrs = load_merged_tree_attrs(
            repo,
            shifted_base.as_ref(),
            ours_tree,
            &shifted_theirs,
            false,
        )?;
        renormalize_trees_for_merge(
            repo.odb(),
            repo.config(),
            &attrs,
            shifted_base.as_ref(),
            ours_tree,
            &shifted_theirs,
        )?
    } else {
        (
            shifted_base,
            *ours_tree,
            shifted_theirs,
            RenormalizedBlobMap::default(),
        )
    };

    let mut res = run_three_way_merge_trees_pipeline(
        repo,
        eff_base.as_ref(),
        &eff_ours_pre_dir,
        &eff_theirs_pre_dir,
        &default_base_label,
        opts,
    )?;
    restore_renormalized_conflict_oids(&mut res, &renorm_map);
    Ok(res)
}

/// Materializes `result` onto the working tree and updates `.git/index`, preserving exact target
/// casing on case-insensitive filesystems (APFS / `core.ignorecase=true`) when a merge replaces
/// an old-case path (e.g. `TestCase`) with a new-case path (e.g. `testcase`), and applying
/// checkout CRLF smudging (`core.eol`, `core.autocrlf`, `text`/`text=auto`/`eol=crlf`).
pub fn apply_merge_to_worktree_cli(repo: &Repo, result: &mut MergeResult) -> Result<(), CliError> {
    let ignorecase = core_ignorecase(repo.config());
    let work_tree = repo.paths().work_tree().map(|p| p.to_path_buf());
    let index_path = repo.index_path().to_path_buf();
    let uses_default_index = index_path == repo.paths().index_path();

    let old_index: Option<Index> = if work_tree.is_some() && result.tree.is_some() {
        Some(if index_path.exists() {
            Index::read(&index_path).unwrap_or_else(|_| Index::new())
        } else {
            Index::new()
        })
    } else {
        None
    };

    let mut case_colliding_targets: Vec<Vec<u8>> = Vec::new();
    let mut preserved_unmerged_mtimes: Vec<(PathBuf, SystemTime)> = Vec::new();
    if let (Some(wt), Some(tree_oid), Some(old_idx)) = (&work_tree, result.tree, &old_index) {
        if ignorecase || result.index.has_conflicts() {
            let target_leaves = flatten_tree_leaves(repo.odb(), &tree_oid)?;

            if ignorecase {
                let mut removed_lower: HashSet<Vec<u8>> = HashSet::new();
                for entry in old_idx.entries() {
                    if !target_leaves.contains_key(entry.path()) {
                        removed_lower.insert(entry.path().to_ascii_lowercase());
                    }
                }
                case_colliding_targets = target_leaves
                    .keys()
                    .filter(|p| removed_lower.contains(&p.to_ascii_lowercase()))
                    .cloned()
                    .collect();
            }

            // Preserve worktree mtime on unmerged paths (e.g. modify/delete where ours kept the
            // modified file, `t6402` #36) whose target leaf already matches `old_index` stage 0.
            if result.index.has_conflicts() {
                for (rel, &(mode, oid)) in &target_leaves {
                    if result.index.get(rel, 0).is_some() || !is_regular_file_mode(mode) {
                        continue;
                    }
                    let Some(old_entry) = old_idx.get(rel, 0) else {
                        continue;
                    };
                    if old_entry.mode() == mode.to_octal() && *old_entry.id() == oid {
                        let fs_path = wt.join(Path::new(OsStr::from_bytes(rel)));
                        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                            if meta.is_file() {
                                if let Ok(mtime) = meta.modified() {
                                    preserved_unmerged_mtimes.push((fs_path, mtime));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if uses_default_index {
        apply_merge_to_worktree(repo.paths(), repo.odb(), result)?;
    } else if let Some(ref wt) = work_tree {
        apply_merge_to_worktree_custom_index(
            wt,
            &index_path,
            repo.odb(),
            old_index.as_ref(),
            result,
        )?;
    } else {
        result
            .index
            .write_and_update_mtime(&index_path, &IndexWriteOptions::default())?;
    }

    for (fs_path, mtime) in preserved_unmerged_mtimes {
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if meta.is_file() {
                if let Ok(f) = fs::OpenOptions::new().write(true).open(&fs_path) {
                    let _ = f.set_modified(mtime);
                }
            }
        }
    }

    let mut index_dirty = false;
    if ignorecase && !case_colliding_targets.is_empty() {
        if let (Some(wt), Some(tree_oid)) = (&work_tree, result.tree) {
            let target_leaves = flatten_tree_leaves(repo.odb(), &tree_oid)?;

            for rel in &case_colliding_targets {
                let Some(&(mode, oid)) = target_leaves.get(rel) else {
                    continue;
                };
                let fs_path = wt.join(Path::new(OsStr::from_bytes(rel)));

                // If removing the old-case name on APFS deleted the same inode and
                // `apply_merge_to_worktree` skipped rewriting an "unchanged" stage-0 path,
                // rematerialize the target leaf cleanly now.
                if fs::symlink_metadata(&fs_path).is_err() {
                    materialize_leaf_cli(repo.odb(), &fs_path, mode, &oid)?;
                    index_dirty = true;
                } else {
                    // Ensure the exact on-disk directory entry casing matches `rel`.
                    ensure_exact_path_casing(wt, rel)?;
                }

                if let Some(entry) = result.index.get_mut(rel, 0) {
                    if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                        entry.set_stat(StatData::from_metadata(&meta));
                        index_dirty = true;
                    }
                }
            }
        }
    }

    if apply_crlf_smudge_after_merge(repo, old_index.as_ref(), result)? {
        index_dirty = true;
    }

    if index_dirty {
        result
            .index
            .write_and_update_mtime(&index_path, &IndexWriteOptions::default())?;
    }

    Ok(())
}

/// Materializes `result` onto `work_tree` and atomically writes `result.index` to a custom
/// `GIT_INDEX_FILE` path without reading or mutating `<git_dir>/index`.
fn apply_merge_to_worktree_custom_index(
    work_tree: &Path,
    index_path: &Path,
    odb: &Odb,
    old_index: Option<&Index>,
    result: &mut MergeResult,
) -> Result<(), CliError> {
    let tree_id = result.tree.ok_or_else(|| {
        CliError::fatal("cannot apply merge result without a tree")
    })?;
    let target_leaves = flatten_tree_leaves(odb, &tree_id)?;

    let empty_idx = Index::new();
    let old_idx = old_index.unwrap_or(&empty_idx);
    let mut old_stage0: BTreeMap<&[u8], &IndexEntry> = BTreeMap::new();
    let mut old_tracked_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    for entry in old_idx.entries() {
        old_tracked_paths.insert(entry.path().to_vec());
        if entry.stage() == 0 {
            old_stage0.insert(entry.path(), entry);
        }
    }

    // Step 1: Remove previously tracked paths absent from `target_leaves`, deepest first.
    let mut to_remove: Vec<Vec<u8>> = old_tracked_paths
        .into_iter()
        .filter(|p| !target_leaves.contains_key(p))
        .collect();
    to_remove.sort_by(|a, b| {
        let da = a.iter().filter(|&&c| c == b'/').count();
        let db = b.iter().filter(|&&c| c == b'/').count();
        db.cmp(&da).then_with(|| a.cmp(b))
    });

    for rel in &to_remove {
        let fs_path = work_tree.join(Path::new(OsStr::from_bytes(rel)));
        match fs::symlink_metadata(&fs_path) {
            Ok(meta) => {
                if meta.is_dir() {
                    let _ = fs::remove_dir(&fs_path);
                } else {
                    fs::remove_file(&fs_path)?;
                }
                let mut cur = fs_path.parent();
                while let Some(dir) = cur {
                    if dir == work_tree || !dir.starts_with(work_tree) {
                        break;
                    }
                    if fs::remove_dir(dir).is_err() {
                        break;
                    }
                    cur = dir.parent();
                }
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::NotFound
                    || e.kind() == std::io::ErrorKind::NotADirectory => {}
            Err(e) => return Err(CliError::from(e)),
        }
    }

    // Step 2: Materialize changed/new entries in `target_leaves` and collect `StatData` for
    // stage-0 entries; untouched stage-0 paths are preserved on disk (including missing files
    // in an empty `GIT_WORK_TREE`, matching `t6430` #28/#29).
    let mut updated_stats: BTreeMap<Vec<u8>, StatData> = BTreeMap::new();
    for (rel, &(mode, oid)) in &target_leaves {
        let fs_path = work_tree.join(Path::new(OsStr::from_bytes(rel)));
        let is_stage0_match = result
            .index
            .get(rel, 0)
            .is_some_and(|e| *e.id() == oid && e.mode() == mode.to_octal());

        if is_stage0_match {
            if let Some(&old_entry) = old_stage0.get(rel.as_slice()) {
                if *old_entry.id() == oid && old_entry.mode() == mode.to_octal() {
                    let old_stat = old_entry.stat();
                    let retained_stat = if old_stat.is_zero() {
                        StatData::default()
                    } else {
                        match fs::symlink_metadata(&fs_path) {
                            Ok(meta) => {
                                let cur_stat = StatData::from_metadata(&meta);
                                if old_stat.matches(&cur_stat) && old_idx.is_entry_racy(old_entry) {
                                    StatData::default()
                                } else {
                                    *old_stat
                                }
                            }
                            Err(_) => *old_stat,
                        }
                    };
                    updated_stats.insert(rel.clone(), retained_stat);
                    continue;
                }
            }
        }

        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if meta.is_dir() && mode != FileMode::Gitlink {
                let _ = fs::remove_dir(&fs_path);
            } else if !meta.is_dir() && mode == FileMode::Gitlink {
                fs::remove_file(&fs_path)?;
            } else if !meta.is_dir() {
                let _ = fs::remove_file(&fs_path);
            }
        }
        materialize_leaf_cli(odb, &fs_path, mode, &oid)?;

        if is_stage0_match {
            if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                updated_stats.insert(rel.clone(), StatData::from_metadata(&meta));
            }
        }
    }

    // Step 3: Populate stage-0 `StatData` and write the custom index atomically.
    for entry in result.index.entries_mut() {
        if entry.stage() == 0 {
            if let Some(stat) = updated_stats.get(entry.path()) {
                entry.set_stat(*stat);
            }
        }
    }

    result
        .index
        .write_and_update_mtime(index_path, &IndexWriteOptions::default())?;
    Ok(())
}

// ===========================================================================
// EOL/CRLF Renormalization (`merge.renormalize` / `-Xrenormalize`) & Smudging
// ===========================================================================

fn lookup_blob_in_tree(
    odb: &Odb,
    tree_oid: &ObjectId,
    dir: &[u8],
    file_name: &[u8],
) -> Result<Option<ObjectId>, CliError> {
    let mut cur = *tree_oid;
    if !dir.is_empty() {
        for comp in dir.split(|&b| b == b'/').filter(|c| !c.is_empty()) {
            let Some(obj) = odb.read(&cur)? else {
                return Ok(None);
            };
            if obj.kind() != ObjectKind::Tree {
                return Ok(None);
            }
            let tree = Tree::parse(obj.data())?;
            let Some(ent) = tree
                .entries()
                .iter()
                .find(|e| e.name() == comp && e.mode() == FileMode::Tree)
            else {
                return Ok(None);
            };
            cur = *ent.id();
        }
    }
    let Some(obj) = odb.read(&cur)? else {
        return Ok(None);
    };
    if obj.kind() != ObjectKind::Tree {
        return Ok(None);
    }
    let tree = Tree::parse(obj.data())?;
    let Some(ent) = tree
        .entries()
        .iter()
        .find(|e| e.name() == file_name && is_regular_file_mode(e.mode()))
    else {
        return Ok(None);
    };
    Ok(Some(*ent.id()))
}

fn collect_changed_ancestor_dirs(
    odb: &Odb,
    base_tree: Option<&ObjectId>,
    ours_tree: &ObjectId,
    theirs_tree: &ObjectId,
) -> Result<BTreeSet<(usize, Vec<u8>)>, CliError> {
    let mut dirs: BTreeSet<(usize, Vec<u8>)> = BTreeSet::new();
    dirs.insert((0, Vec::new()));

    fn walk(
        odb: &Odb,
        dir_prefix: &[u8],
        depth: usize,
        b_opt: Option<ObjectId>,
        o_opt: Option<ObjectId>,
        t_opt: Option<ObjectId>,
        dirs: &mut BTreeSet<(usize, Vec<u8>)>,
    ) -> Result<(), CliError> {
        if b_opt == o_opt || b_opt == t_opt || o_opt == t_opt {
            return Ok(());
        }
        let read_ents = |oid_opt: Option<ObjectId>| -> Result<Vec<TreeEntry>, CliError> {
            let Some(oid) = oid_opt else {
                return Ok(Vec::new());
            };
            let Some(obj) = odb.read(&oid)? else {
                return Ok(Vec::new());
            };
            if obj.kind() != ObjectKind::Tree {
                return Ok(Vec::new());
            }
            Ok(Tree::parse(obj.data())?.entries().to_vec())
        };
        let mut by_name: BTreeMap<
            Vec<u8>,
            (Option<TreeEntry>, Option<TreeEntry>, Option<TreeEntry>),
        > = BTreeMap::new();
        for e in read_ents(b_opt)? {
            let k = e.name().to_vec();
            by_name.entry(k).or_default().0 = Some(e);
        }
        for e in read_ents(o_opt)? {
            let k = e.name().to_vec();
            by_name.entry(k).or_default().1 = Some(e);
        }
        for e in read_ents(t_opt)? {
            let k = e.name().to_vec();
            by_name.entry(k).or_default().2 = Some(e);
        }

        for (name, (be, oe, te)) in by_name {
            let bk = be.as_ref().map(|e| (e.mode(), *e.id()));
            let ok = oe.as_ref().map(|e| (e.mode(), *e.id()));
            let tk = te.as_ref().map(|e| (e.mode(), *e.id()));
            if bk == ok || bk == tk || ok == tk {
                continue;
            }
            let b_sub = be
                .as_ref()
                .filter(|e| e.mode() == FileMode::Tree)
                .map(|e| *e.id());
            let o_sub = oe
                .as_ref()
                .filter(|e| e.mode() == FileMode::Tree)
                .map(|e| *e.id());
            let t_sub = te
                .as_ref()
                .filter(|e| e.mode() == FileMode::Tree)
                .map(|e| *e.id());
            if b_sub.is_some() || o_sub.is_some() || t_sub.is_some() {
                let mut child_dir = dir_prefix.to_vec();
                if !child_dir.is_empty() {
                    child_dir.push(b'/');
                }
                child_dir.extend_from_slice(&name);
                dirs.insert((depth + 1, child_dir.clone()));
                walk(odb, &child_dir, depth + 1, b_sub, o_sub, t_sub, dirs)?;
            }
        }
        Ok(())
    }

    walk(
        odb,
        b"",
        0,
        base_tree.copied(),
        Some(*ours_tree),
        Some(*theirs_tree),
        &mut dirs,
    )?;
    Ok(dirs)
}

/// Loads effective `.gitattributes` for a 3-way merge of `(base_tree, ours_tree, theirs_tree)`,
/// honoring global attributes -> merged `.gitattributes` from the three trees (including
/// `.gitattributes` added on `theirs`, e.g. `t6418` #4/#5) -> optional untracked/worktree
/// `.gitattributes` (for `checkout -m`, `t6418` #8) -> `<common_dir>/info/attributes`.
pub(crate) fn load_merged_tree_attrs(
    repo: &Repo,
    base_tree: Option<&ObjectId>,
    ours_tree: &ObjectId,
    theirs_tree: &ObjectId,
    include_worktree: bool,
) -> Result<AttributeStack, CliError> {
    let mut stack = AttributeStack::new();
    let _ = stack.load_global(repo.config());

    let dirs = collect_changed_ancestor_dirs(repo.odb(), base_tree, ours_tree, theirs_tree)?;

    for (_, dir_bytes) in &dirs {
        let b_oid = match base_tree {
            Some(bt) => lookup_blob_in_tree(repo.odb(), bt, dir_bytes, b".gitattributes")?,
            None => None,
        };
        let o_oid = lookup_blob_in_tree(repo.odb(), ours_tree, dir_bytes, b".gitattributes")?;
        let t_oid = lookup_blob_in_tree(repo.odb(), theirs_tree, dir_bytes, b".gitattributes")?;

        let merged_bytes: Option<Vec<u8>> = if o_oid == t_oid {
            match o_oid {
                Some(oid) => repo.odb().read(&oid)?.map(|o| o.data().to_vec()),
                None => None,
            }
        } else if o_oid == b_oid {
            match t_oid {
                Some(oid) => repo.odb().read(&oid)?.map(|o| o.data().to_vec()),
                None => None,
            }
        } else if t_oid == b_oid {
            match o_oid {
                Some(oid) => repo.odb().read(&oid)?.map(|o| o.data().to_vec()),
                None => None,
            }
        } else {
            match (o_oid, t_oid) {
                (Some(oo), Some(to)) => {
                    let b_bytes = match b_oid {
                        Some(bo) => repo
                            .odb()
                            .read(&bo)?
                            .map(|o| o.data().to_vec())
                            .unwrap_or_default(),
                        None => Vec::new(),
                    };
                    let o_bytes = repo
                        .odb()
                        .read(&oo)?
                        .map(|o| o.data().to_vec())
                        .unwrap_or_default();
                    let t_bytes = repo
                        .odb()
                        .read(&to)?
                        .map(|o| o.data().to_vec())
                        .unwrap_or_default();
                    let merged =
                        merge_blobs(&b_bytes, &o_bytes, &t_bytes, &BlobMergeOptions::default())?;
                    Some(merged.content)
                }
                (Some(oo), None) => repo.odb().read(&oo)?.map(|o| o.data().to_vec()),
                (None, Some(to)) => repo.odb().read(&to)?.map(|o| o.data().to_vec()),
                (None, None) => None,
            }
        };

        let base_path = Path::new(OsStr::from_bytes(dir_bytes));
        if let Some(bytes) = merged_bytes {
            let text = String::from_utf8_lossy(&bytes);
            stack.add_rules(base_path, &text);
        }

        if include_worktree {
            if let Some(wt) = repo.paths().work_tree() {
                let attr_fs = if dir_bytes.is_empty() {
                    wt.join(".gitattributes")
                } else {
                    wt.join(base_path).join(".gitattributes")
                };
                if attr_fs.is_file() {
                    let _ = stack.add_file(base_path, &attr_fs);
                }
            }
        }
    }

    let _ = stack.add_info_attributes(repo.paths());
    Ok(stack)
}

/// Maps synthetic renormalized blob OIDs back to their original pre-renormalization OIDs per
/// conflict stage (`1` = base, `2` = ours, `3` = theirs), so conflict index stages preserve the
/// original commit blob OIDs matching upstream `git ls-files -s`.
#[derive(Clone, Debug, Default)]
pub(crate) struct RenormalizedBlobMap {
    by_stage_path: HashMap<(u8, Vec<u8>, ObjectId), ObjectId>,
    by_stage_oid: HashMap<(u8, ObjectId), ObjectId>,
}

impl RenormalizedBlobMap {
    pub(crate) fn is_empty(&self) -> bool {
        self.by_stage_path.is_empty()
    }

    pub(crate) fn record(&mut self, stage: u8, path: &[u8], renorm_oid: ObjectId, orig_oid: ObjectId) {
        if renorm_oid != orig_oid {
            self.by_stage_path
                .insert((stage, path.to_vec(), renorm_oid), orig_oid);
            self.by_stage_oid
                .entry((stage, renorm_oid))
                .or_insert(orig_oid);
        }
    }

    pub(crate) fn lookup(&self, stage: u8, path: &[u8], oid: ObjectId) -> Option<ObjectId> {
        self.by_stage_path
            .get(&(stage, path.to_vec(), oid))
            .or_else(|| self.by_stage_oid.get(&(stage, oid)))
            .copied()
    }
}

/// Restores original un-renormalized commit blob OIDs in conflict index stages 1/2/3 and
/// `result.conflicts` after running a renormalized 3-way merge.
fn restore_renormalized_conflict_oids(result: &mut MergeResult, map: &RenormalizedBlobMap) {
    if map.is_empty() || (!result.index.has_conflicts() && result.conflicts.is_empty()) {
        return;
    }
    for entry in result.index.entries_mut() {
        let stage = entry.stage();
        if (1..=3).contains(&stage) {
            if let Some(orig) = map.lookup(stage, entry.path(), *entry.id()) {
                entry.set_id(orig);
            }
        }
    }
    for c in &mut result.conflicts {
        if let Some(boid) = c.base {
            if let Some(orig) = map.lookup(1, &c.path, boid) {
                c.base = Some(orig);
            }
        }
        if let Some(ooid) = c.ours {
            if let Some(orig) = map.lookup(2, &c.path, ooid) {
                c.ours = Some(orig);
            }
        }
        if let Some(toid) = c.theirs {
            if let Some(orig) = map.lookup(3, &c.path, toid) {
                c.theirs = Some(orig);
            }
        }
    }
}

/// Renormalizes regular-file blobs that changed on both sides (including modify/delete where
/// one side only normalized CRLF->LF under `text=auto` / `text` / `eol=*` / `core.autocrlf`)
/// in O(changed paths) without scanning untouched subtrees.
///
/// Returns `(renorm_base, renorm_ours, renorm_theirs, renorm_map)`.
pub(crate) fn renormalize_trees_for_merge(
    odb: &Odb,
    config: &Config,
    attrs: &AttributeStack,
    base_tree: Option<&ObjectId>,
    ours_tree: &ObjectId,
    theirs_tree: &ObjectId,
) -> Result<(Option<ObjectId>, ObjectId, ObjectId, RenormalizedBlobMap), CliError> {
    let mut renorm_map = RenormalizedBlobMap::default();
    if base_tree == Some(ours_tree)
        || base_tree == Some(theirs_tree)
        || ours_tree == theirs_tree
    {
        return Ok((base_tree.copied(), *ours_tree, *theirs_tree, renorm_map));
    }

    let (rb, ro, rt, _) = renormalize_dir_rec(
        odb,
        config,
        attrs,
        b"",
        base_tree.copied(),
        Some(*ours_tree),
        Some(*theirs_tree),
        &mut renorm_map,
    )?;
    Ok((
        rb,
        ro.unwrap_or(*ours_tree),
        rt.unwrap_or(*theirs_tree),
        renorm_map,
    ))
}

fn build_sorted_tree_oid(odb: &Odb, mut entries: Vec<TreeEntry>) -> Result<ObjectId, CliError> {
    entries.sort_by(|a, b| {
        compare_tree_names(
            a.name(),
            a.mode() == FileMode::Tree,
            b.name(),
            b.mode() == FileMode::Tree,
        )
    });
    let mut tree = Tree::new();
    for entry in entries {
        tree.insert(entry);
    }
    Ok(odb.write(ObjectKind::Tree, &tree.serialize())?)
}

fn renormalize_dir_rec(
    odb: &Odb,
    config: &Config,
    attrs: &AttributeStack,
    dir_prefix: &[u8],
    b_opt: Option<ObjectId>,
    o_opt: Option<ObjectId>,
    t_opt: Option<ObjectId>,
    renorm_map: &mut RenormalizedBlobMap,
) -> Result<(Option<ObjectId>, Option<ObjectId>, Option<ObjectId>, bool), CliError> {
    if b_opt == o_opt || b_opt == t_opt || o_opt == t_opt {
        return Ok((b_opt, o_opt, t_opt, false));
    }

    let read_ents = |oid_opt: Option<ObjectId>| -> Result<Vec<TreeEntry>, CliError> {
        let Some(oid) = oid_opt else {
            return Ok(Vec::new());
        };
        let Some(obj) = odb.read(&oid)? else {
            return Ok(Vec::new());
        };
        if obj.kind() != ObjectKind::Tree {
            return Ok(Vec::new());
        }
        Ok(Tree::parse(obj.data())?.entries().to_vec())
    };

    let mut by_name: BTreeMap<
        Vec<u8>,
        (Option<TreeEntry>, Option<TreeEntry>, Option<TreeEntry>),
    > = BTreeMap::new();
    for e in read_ents(b_opt)? {
        let k = e.name().to_vec();
        by_name.entry(k).or_default().0 = Some(e);
    }
    for e in read_ents(o_opt)? {
        let k = e.name().to_vec();
        by_name.entry(k).or_default().1 = Some(e);
    }
    for e in read_ents(t_opt)? {
        let k = e.name().to_vec();
        by_name.entry(k).or_default().2 = Some(e);
    }

    let mut b_entries: Vec<TreeEntry> = Vec::new();
    let mut o_entries: Vec<TreeEntry> = Vec::new();
    let mut t_entries: Vec<TreeEntry> = Vec::new();
    let mut b_dirty = false;
    let mut o_dirty = false;
    let mut t_dirty = false;

    for (name, (mut be, mut oe, mut te)) in by_name {
        let bk = be.as_ref().map(|e| (e.mode(), *e.id()));
        let ok = oe.as_ref().map(|e| (e.mode(), *e.id()));
        let tk = te.as_ref().map(|e| (e.mode(), *e.id()));

        if bk != ok && bk != tk && ok != tk {
            let mut rel = dir_prefix.to_vec();
            if !rel.is_empty() {
                rel.push(b'/');
            }
            rel.extend_from_slice(&name);

            let b_sub = be
                .as_ref()
                .filter(|e| e.mode() == FileMode::Tree)
                .map(|e| *e.id());
            let o_sub = oe
                .as_ref()
                .filter(|e| e.mode() == FileMode::Tree)
                .map(|e| *e.id());
            let t_sub = te
                .as_ref()
                .filter(|e| e.mode() == FileMode::Tree)
                .map(|e| *e.id());

            if b_sub.is_some() || o_sub.is_some() || t_sub.is_some() {
                let (nb, no, nt, sub_changed) = renormalize_dir_rec(
                    odb, config, attrs, &rel, b_sub, o_sub, t_sub, renorm_map,
                )?;
                if sub_changed {
                    if let (Some(ref mut e), Some(new_oid)) = (&mut be, nb) {
                        if e.mode() == FileMode::Tree && *e.id() != new_oid {
                            *e = TreeEntry::new(FileMode::Tree, e.name().to_vec(), new_oid);
                            b_dirty = true;
                        }
                    }
                    if let (Some(ref mut e), Some(new_oid)) = (&mut oe, no) {
                        if e.mode() == FileMode::Tree && *e.id() != new_oid {
                            *e = TreeEntry::new(FileMode::Tree, e.name().to_vec(), new_oid);
                            o_dirty = true;
                        }
                    }
                    if let (Some(ref mut e), Some(new_oid)) = (&mut te, nt) {
                        if e.mode() == FileMode::Tree && *e.id() != new_oid {
                            *e = TreeEntry::new(FileMode::Tree, e.name().to_vec(), new_oid);
                            t_dirty = true;
                        }
                    }
                }
            } else {
                let read_blob = |oid: &ObjectId| -> Result<Vec<u8>, CliError> {
                    let obj = odb
                        .read(oid)?
                        .ok_or_else(|| CliError::fatal(format!("missing blob {}", oid)))?;
                    Ok(obj.data().to_vec())
                };

                match (&mut be, &mut oe, &mut te) {
                    // 3-way or add/add regular file merge: renormalize all present regular sides.
                    (b_side, Some(o_ent), Some(t_ent))
                        if is_regular_file_mode(o_ent.mode())
                            && is_regular_file_mode(t_ent.mode()) =>
                    {
                        let o_raw = read_blob(o_ent.id())?;
                        let t_raw = read_blob(t_ent.id())?;
                        let o_clean = clean_crlf_for_checkin(config, Some(attrs), &rel, &o_raw);
                        let t_clean = clean_crlf_for_checkin(config, Some(attrs), &rel, &t_raw);
                        let b_clean = if let Some(b_ent) =
                            b_side.as_ref().filter(|e| is_regular_file_mode(e.mode()))
                        {
                            let b_raw = read_blob(b_ent.id())?;
                            clean_crlf_for_checkin(config, Some(attrs), &rel, &b_raw)
                        } else {
                            None
                        };

                        if let Some(norm) = b_clean {
                            if let Some(b_ent) = b_side.as_mut() {
                                let orig_oid = *b_ent.id();
                                let new_oid = odb.write(ObjectKind::Blob, &norm)?;
                                if new_oid != orig_oid {
                                    renorm_map.record(1, &rel, new_oid, orig_oid);
                                    *b_ent = TreeEntry::new(
                                        b_ent.mode(),
                                        b_ent.name().to_vec(),
                                        new_oid,
                                    );
                                    b_dirty = true;
                                }
                            }
                        }
                        if let Some(norm) = o_clean {
                            let orig_oid = *o_ent.id();
                            let new_oid = odb.write(ObjectKind::Blob, &norm)?;
                            if new_oid != orig_oid {
                                renorm_map.record(2, &rel, new_oid, orig_oid);
                                *o_ent = TreeEntry::new(
                                    o_ent.mode(),
                                    o_ent.name().to_vec(),
                                    new_oid,
                                );
                                o_dirty = true;
                            }
                        }
                        if let Some(norm) = t_clean {
                            let orig_oid = *t_ent.id();
                            let new_oid = odb.write(ObjectKind::Blob, &norm)?;
                            if new_oid != orig_oid {
                                renorm_map.record(3, &rel, new_oid, orig_oid);
                                *t_ent = TreeEntry::new(
                                    t_ent.mode(),
                                    t_ent.name().to_vec(),
                                    new_oid,
                                );
                                t_dirty = true;
                            }
                        }
                    }
                    // Delete/normalize on theirs (`t6418` #10): when ours only normalized CRLF->LF
                    // and kept the same mode, equalize base & ours so merge deletes cleanly.
                    (Some(b_ent), Some(o_ent), None)
                        if is_regular_file_mode(b_ent.mode())
                            && b_ent.mode() == o_ent.mode() =>
                    {
                        let b_raw = read_blob(b_ent.id())?;
                        let o_raw = read_blob(o_ent.id())?;
                        let b_clean = clean_crlf_for_checkin(config, Some(attrs), &rel, &b_raw);
                        let o_clean = clean_crlf_for_checkin(config, Some(attrs), &rel, &o_raw);
                        if b_clean.is_some() || o_clean.is_some() {
                            let b_norm = b_clean.as_deref().unwrap_or(&b_raw);
                            let o_norm = o_clean.as_deref().unwrap_or(&o_raw);
                            if b_norm == o_norm {
                                let shared_oid = if o_clean.is_none() {
                                    *o_ent.id()
                                } else if b_clean.is_none() {
                                    *b_ent.id()
                                } else {
                                    odb.write(ObjectKind::Blob, b_norm)?
                                };
                                if *b_ent.id() != shared_oid {
                                    *b_ent = TreeEntry::new(
                                        b_ent.mode(),
                                        b_ent.name().to_vec(),
                                        shared_oid,
                                    );
                                    b_dirty = true;
                                }
                                if *o_ent.id() != shared_oid {
                                    *o_ent = TreeEntry::new(
                                        o_ent.mode(),
                                        o_ent.name().to_vec(),
                                        shared_oid,
                                    );
                                    o_dirty = true;
                                }
                            }
                        }
                    }
                    // Symmetric delete/normalize on ours: theirs only normalized CRLF->LF.
                    (Some(b_ent), None, Some(t_ent))
                        if is_regular_file_mode(b_ent.mode())
                            && b_ent.mode() == t_ent.mode() =>
                    {
                        let b_raw = read_blob(b_ent.id())?;
                        let t_raw = read_blob(t_ent.id())?;
                        let b_clean = clean_crlf_for_checkin(config, Some(attrs), &rel, &b_raw);
                        let t_clean = clean_crlf_for_checkin(config, Some(attrs), &rel, &t_raw);
                        if b_clean.is_some() || t_clean.is_some() {
                            let b_norm = b_clean.as_deref().unwrap_or(&b_raw);
                            let t_norm = t_clean.as_deref().unwrap_or(&t_raw);
                            if b_norm == t_norm {
                                let shared_oid = if t_clean.is_none() {
                                    *t_ent.id()
                                } else if b_clean.is_none() {
                                    *b_ent.id()
                                } else {
                                    odb.write(ObjectKind::Blob, b_norm)?
                                };
                                if *b_ent.id() != shared_oid {
                                    *b_ent = TreeEntry::new(
                                        b_ent.mode(),
                                        b_ent.name().to_vec(),
                                        shared_oid,
                                    );
                                    b_dirty = true;
                                }
                                if *t_ent.id() != shared_oid {
                                    *t_ent = TreeEntry::new(
                                        t_ent.mode(),
                                        t_ent.name().to_vec(),
                                        shared_oid,
                                    );
                                    t_dirty = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if let Some(e) = be {
            b_entries.push(e);
        }
        if let Some(e) = oe {
            o_entries.push(e);
        }
        if let Some(e) = te {
            t_entries.push(e);
        }
    }

    let new_b = if b_dirty {
        Some(build_sorted_tree_oid(odb, b_entries)?)
    } else {
        b_opt
    };
    let new_o = if o_dirty {
        Some(build_sorted_tree_oid(odb, o_entries)?)
    } else {
        o_opt
    };
    let new_t = if t_dirty {
        Some(build_sorted_tree_oid(odb, t_entries)?)
    } else {
        t_opt
    };

    Ok((new_b, new_o, new_t, b_dirty || o_dirty || t_dirty))
}

/// Applies checkout CRLF smudging (`convert_git_to_worktree`) to stage-0 and conflicted regular
/// files written or updated by a merge, refreshing `StatData` on smudged stage-0 index entries.
///
/// Fast-paths immediately with `Ok(false)` when neither `core.autocrlf=true`, `core.eol=crlf`,
/// nor any `.gitattributes` file applies to the changed/conflicted paths.
fn apply_crlf_smudge_after_merge(
    repo: &Repo,
    old_index: Option<&Index>,
    result: &mut MergeResult,
) -> Result<bool, CliError> {
    let (Some(wt), Some(res_tree_oid)) = (repo.paths().work_tree(), result.tree) else {
        return Ok(false);
    };

    // `(rel_path, raw_mode, blob_oid, is_stage0)`
    let mut smudge_targets: Vec<(Vec<u8>, u32, ObjectId, bool)> = Vec::new();
    for entry in result.index.entries() {
        if entry.stage() != 0 || !is_regular_raw_mode(entry.mode()) {
            continue;
        }
        let unchanged = old_index
            .and_then(|oi| oi.get(entry.path(), 0))
            .is_some_and(|oe| oe.mode() == entry.mode() && oe.id() == entry.id());
        if !unchanged {
            smudge_targets.push((entry.path().to_vec(), entry.mode(), *entry.id(), true));
        }
    }
    if result.index.has_conflicts() || !result.conflicts.is_empty() {
        let target_leaves = flatten_tree_leaves(repo.odb(), &res_tree_oid)?;
        for (rel, &(mode, oid)) in &target_leaves {
            if result.index.get(rel, 0).is_some() || !is_regular_file_mode(mode) {
                continue;
            }
            smudge_targets.push((rel.clone(), mode.to_octal(), oid, false));
        }
    }
    if smudge_targets.is_empty() {
        return Ok(false);
    }

    let autocrlf_true = repo
        .config()
        .get("core.autocrlf")
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("true"));
    let core_eol_crlf = repo
        .config()
        .get("core.eol")
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("crlf"));

    // Collect ancestor directories of changed/conflicted files to check for `.gitattributes`
    // without scanning untouched subtrees.
    let mut dirs: BTreeSet<(usize, Vec<u8>)> = BTreeSet::new();
    dirs.insert((0, Vec::new()));
    for (rel, _, _, _) in &smudge_targets {
        let mut slice = rel.as_slice();
        while let Some(pos) = slice.iter().rposition(|&b| b == b'/') {
            let d = &slice[..pos];
            let depth = d.iter().filter(|&&b| b == b'/').count() + 1;
            dirs.insert((depth, d.to_vec()));
            slice = d;
        }
    }

    let mut stack = AttributeStack::new();
    let _ = stack.load_global(repo.config());
    let mut has_any_attrs = !stack.is_empty();
    for (_, dir_bytes) in &dirs {
        if let Some(attr_oid) =
            lookup_blob_in_tree(repo.odb(), &res_tree_oid, dir_bytes, b".gitattributes")?
        {
            if let Some(obj) = repo.odb().read(&attr_oid)? {
                let text = String::from_utf8_lossy(obj.data());
                let base_path = Path::new(OsStr::from_bytes(dir_bytes));
                stack.add_rules(base_path, &text);
                has_any_attrs = true;
            }
        }
    }
    let _ = stack.add_info_attributes(repo.paths());
    if !stack.is_empty() {
        has_any_attrs = true;
    }

    if !autocrlf_true && !core_eol_crlf && !has_any_attrs {
        return Ok(false);
    }

    let mut index_dirty = false;
    for (rel, mode, oid, is_stage0) in smudge_targets {
        let Some(obj) = repo.odb().read(&oid)? else {
            continue;
        };
        let raw = obj.data();
        let smudged = convert_git_to_worktree(repo.config(), Some(&stack), &rel, raw);
        if smudged == raw {
            continue;
        }
        let fs_path = wt.join(Path::new(OsStr::from_bytes(&rel)));
        if let Some(parent) = fs_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&fs_path, &smudged)?;
        let perm = if mode == 0o100755 { 0o755 } else { 0o644 };
        let _ = fs::set_permissions(&fs_path, fs::Permissions::from_mode(perm));
        if is_stage0 {
            if let Some(entry) = result.index.get_mut(&rel, 0) {
                if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                    entry.set_stat(StatData::from_metadata(&meta));
                    index_dirty = true;
                }
            }
        }
    }

    Ok(index_dirty)
}

// ===========================================================================
// Upstream-exact LCA discovery & recursive virtual merge-base synthesis
// ===========================================================================

const UPSTREAM_PARENT1: u8 = 1 << 0;
const UPSTREAM_PARENT2: u8 = 1 << 1;
const UPSTREAM_STALE: u8 = 1 << 2;
const UPSTREAM_RESULT: u8 = 1 << 3;

#[derive(Clone, Debug)]
struct UpstreamCommitMeta {
    parents: Vec<ObjectId>,
    commit_time: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UpstreamQueueEntry {
    commit_time: i64,
    seq: u64,
    id: ObjectId,
}

impl Ord for UpstreamQueueEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.commit_time
            .cmp(&other.commit_time)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for UpstreamQueueEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct UpstreamCommitCache<'a> {
    odb: &'a Odb,
    commits: HashMap<ObjectId, UpstreamCommitMeta>,
}

impl<'a> UpstreamCommitCache<'a> {
    fn new(odb: &'a Odb) -> Self {
        UpstreamCommitCache {
            odb,
            commits: HashMap::new(),
        }
    }

    fn load(&mut self, id: &ObjectId) -> Result<&UpstreamCommitMeta, CliError> {
        if !self.commits.contains_key(id) {
            let commit = read_commit(self.odb, id)?;
            self.commits.insert(
                *id,
                UpstreamCommitMeta {
                    parents: commit.parents().to_vec(),
                    commit_time: commit.committer().when().seconds(),
                },
            );
        }
        Ok(self.commits.get(id).expect("just inserted"))
    }

    fn commit_time(&self, id: &ObjectId) -> i64 {
        self.commits.get(id).map(|m| m.commit_time).unwrap_or(0)
    }
}

/// Computes all lowest common ancestors between `one` and `twos` matching upstream Git 2.39.5
/// `paint_down_to_common` / `get_merge_bases_many`:
/// - Commit-date descending priority queue with FIFO insertion-order tie-breaking (NO OID tie-break).
/// - Stable date-descending candidate ordering (`commit_list_insert_by_date` semantics) so equal-date
///   LCAs retain exact traversal discovery order (`t6404` #4: `F` vs `G` -> `[A, B, C]`).
/// - Redundant-ancestor filtering preserving the stable order of surviving maximal LCAs.
pub fn find_merge_bases_upstream(
    odb: &Odb,
    one: &ObjectId,
    twos: &[ObjectId],
) -> Result<Vec<ObjectId>, CliError> {
    if twos.is_empty() {
        return Ok(Vec::new());
    }
    let mut cache = UpstreamCommitCache::new(odb);
    find_merge_bases_upstream_cached(&mut cache, one, twos)
}

fn find_merge_bases_upstream_cached(
    cache: &mut UpstreamCommitCache<'_>,
    one: &ObjectId,
    twos: &[ObjectId],
) -> Result<Vec<ObjectId>, CliError> {
    let one_id = peel_to_commit(cache.odb, one)?;
    let mut two_ids: Vec<ObjectId> = Vec::with_capacity(twos.len());
    let mut seen_twos: HashSet<ObjectId> = HashSet::with_capacity(twos.len());
    for two in twos {
        let tid = peel_to_commit(cache.odb, two)?;
        if tid == one_id {
            return Ok(vec![one_id]);
        }
        if seen_twos.insert(tid) {
            two_ids.push(tid);
        }
    }

    let candidates = paint_down_to_common_upstream(cache, one_id, &two_ids)?;
    if candidates.len() <= 1 {
        return Ok(candidates);
    }
    remove_redundant_upstream(cache, &candidates)
}

fn paint_down_to_common_upstream(
    cache: &mut UpstreamCommitCache<'_>,
    one: ObjectId,
    twos: &[ObjectId],
) -> Result<Vec<ObjectId>, CliError> {
    let mut flags: HashMap<ObjectId, u8> = HashMap::new();
    let mut heap: BinaryHeap<UpstreamQueueEntry> = BinaryHeap::new();
    let mut seq: u64 = 0;

    let mut nonstale_in_queue: HashSet<ObjectId> = HashSet::new();
    let mut in_queue: HashSet<ObjectId> = HashSet::new();

    let one_time = cache.load(&one)?.commit_time;
    flags.insert(one, UPSTREAM_PARENT1);
    heap.push(UpstreamQueueEntry {
        commit_time: one_time,
        seq,
        id: one,
    });
    seq += 1;
    in_queue.insert(one);
    nonstale_in_queue.insert(one);

    for &two in twos {
        let two_time = cache.load(&two)?.commit_time;
        let entry_flags = flags.entry(two).or_insert(0);
        *entry_flags |= UPSTREAM_PARENT2;
        if in_queue.insert(two) {
            heap.push(UpstreamQueueEntry {
                commit_time: two_time,
                seq,
                id: two,
            });
            seq += 1;
        }
        if (*entry_flags & UPSTREAM_STALE) == 0 {
            nonstale_in_queue.insert(two);
        }
    }

    let mut result: Vec<ObjectId> = Vec::new();

    while !nonstale_in_queue.is_empty() {
        let Some(entry) = heap.pop() else {
            break;
        };
        let id = entry.id;
        in_queue.remove(&id);
        nonstale_in_queue.remove(&id);

        let cur_flags = *flags.get(&id).unwrap_or(&0);
        let mut mark = cur_flags & (UPSTREAM_PARENT1 | UPSTREAM_PARENT2 | UPSTREAM_STALE);

        if mark == (UPSTREAM_PARENT1 | UPSTREAM_PARENT2) {
            if (cur_flags & UPSTREAM_RESULT) == 0 {
                flags.insert(id, cur_flags | UPSTREAM_RESULT);
                result.push(id);
            }
            mark |= UPSTREAM_STALE;
        }

        let parents = cache.load(&id)?.parents.clone();
        for parent in parents {
            let p_flags = *flags.get(&parent).unwrap_or(&0);
            if (p_flags & mark) == mark {
                continue;
            }
            let new_flags = p_flags | mark;
            flags.insert(parent, new_flags);

            let p_time = cache.load(&parent)?.commit_time;
            if in_queue.insert(parent) {
                heap.push(UpstreamQueueEntry {
                    commit_time: p_time,
                    seq,
                    id: parent,
                });
                seq += 1;
            }
            if (new_flags & UPSTREAM_STALE) == 0 {
                nonstale_in_queue.insert(parent);
            } else {
                nonstale_in_queue.remove(&parent);
            }
        }
    }

    // Filter out any candidate later painted STALE and stable-sort descending by commit_time
    // (preserving exact discovery order on equal timestamps, matching `commit_list_insert_by_date`).
    let mut filtered: Vec<ObjectId> = result
        .into_iter()
        .filter(|id| (*flags.get(id).unwrap_or(&0) & UPSTREAM_STALE) == 0)
        .collect();
    filtered.sort_by(|a, b| cache.commit_time(b).cmp(&cache.commit_time(a)));
    Ok(filtered)
}

fn remove_redundant_upstream(
    cache: &mut UpstreamCommitCache<'_>,
    candidates: &[ObjectId],
) -> Result<Vec<ObjectId>, CliError> {
    let mut unique: Vec<ObjectId> = Vec::with_capacity(candidates.len());
    let mut seen: HashSet<ObjectId> = HashSet::with_capacity(candidates.len());
    for &id in candidates {
        if seen.insert(id) {
            cache.load(&id)?;
            unique.push(id);
        }
    }
    if unique.len() <= 1 {
        return Ok(unique);
    }

    // Stable sort descending by commit_time so discovery order is preserved on ties.
    unique.sort_by(|a, b| cache.commit_time(b).cmp(&cache.commit_time(a)));

    let mut redundant = vec![false; unique.len()];
    for i in 0..unique.len() {
        if redundant[i] {
            continue;
        }
        let others: Vec<ObjectId> = unique
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i && !redundant[j])
            .map(|(_, &id)| id)
            .collect();
        if others.is_empty() {
            continue;
        }
        let common = paint_down_to_common_upstream(cache, unique[i], &others)?;
        if common.contains(&unique[i]) {
            redundant[i] = true;
        }
    }

    Ok(unique
        .into_iter()
        .enumerate()
        .filter(|&(i, _)| !redundant[i])
        .map(|(_, id)| id)
        .collect())
}

#[derive(Clone, Debug)]
struct VirtualMergeSide {
    tree: ObjectId,
    tips: Vec<ObjectId>,
}

impl VirtualMergeSide {
    fn from_commit(odb: &Odb, id: &ObjectId) -> Result<Self, CliError> {
        let cid = peel_to_commit(odb, id)?;
        let commit = read_commit(odb, &cid)?;
        Ok(VirtualMergeSide {
            tree: *commit.tree(),
            tips: vec![cid],
        })
    }
}

/// Folds multiple LCA commits oldest-to-newest into a single virtual merge-base tree
/// matching upstream Git 2.39.5 `merge-ort.c` (`reverse_commit_list`, `call_depth + 1`,
/// `Temporary merge branch 1` / `Temporary merge branch 2`, `+2` marker width per depth,
/// `-Xours`/`-Xtheirs` disabled, `diff3` disabled, and base retention on virtual conflicts).
fn resolve_virtual_merge_base_upstream(
    repo: &Repo,
    bases: &[ObjectId],
    opts: &CliMergeOpts,
    call_depth: usize,
) -> Result<ObjectId, CliError> {
    let mut ordered: Vec<ObjectId> = bases.to_vec();
    ordered.reverse();
    let mut acc = VirtualMergeSide::from_commit(repo.odb(), &ordered[0])?;

    for next_id in &ordered[1..] {
        let next_side = VirtualMergeSide::from_commit(repo.odb(), next_id)?;
        let virtual_tree =
            merge_sides_for_virtual_base_cli(repo, &acc, &next_side, opts, call_depth + 1)?;
        acc.tree = virtual_tree;
        acc.tips.push(*next_id);
    }

    Ok(acc.tree)
}

fn merge_sides_for_virtual_base_cli(
    repo: &Repo,
    a: &VirtualMergeSide,
    b: &VirtualMergeSide,
    opts: &CliMergeOpts,
    call_depth: usize,
) -> Result<ObjectId, CliError> {
    if a.tree == b.tree {
        return Ok(a.tree);
    }

    let inner_bases = find_bases_between_sides_upstream(repo.odb(), a, b)?;
    let (base_tree, base_label): (Option<ObjectId>, String) = match inner_bases.len() {
        0 => (None, String::new()),
        1 => (
            Some(*read_commit(repo.odb(), &inner_bases[0])?.tree()),
            abbrev_oid(repo.odb(), repo.config(), &inner_bases[0], None),
        ),
        _ => (
            Some(resolve_virtual_merge_base_upstream(
                repo,
                &inner_bases,
                opts,
                call_depth,
            )?),
            MERGED_COMMON_ANCESTORS_LABEL.to_string(),
        ),
    };

    let base_ms = if opts.marker_size == 0 {
        DEFAULT_CONFLICT_MARKER_SIZE
    } else {
        opts.marker_size
    };
    let rename_plan = plan_merge_renames(
        repo.odb(),
        base_tree.as_ref(),
        &a.tree,
        &b.tree,
        &opts.rename_config(),
    )?;
    let inner_opts = MergeOptions {
        diff3: opts.conflict_style != CliConflictStyle::Merge,
        marker_size: base_ms.saturating_add(2 * call_depth),
        detect_renames: rename_plan.effective_detect_renames,
        rename_threshold: rename_plan.effective_rename_threshold,
        allow_unrelated: true,
        strategy: "ort".to_string(),
        favor_ours: false,
        favor_theirs: false,
        ignore_whitespace: opts.whitespace == WhitespaceStrategy::IgnoreSpaceChange,
        attribute_drivers: opts.attribute_drivers,
        ours_label: VIRTUAL_OURS_LABEL.to_string(),
        theirs_label: VIRTUAL_THEIRS_LABEL.to_string(),
    };

    let res = merge_trees(
        repo.odb(),
        base_tree.as_ref(),
        &a.tree,
        &b.tree,
        &inner_opts,
    )?;
    let tree_oid = res
        .tree
        .ok_or_else(|| CliError::fatal("virtual merge base produced no tree"))?;
    let mut sanitized = sanitize_virtual_base_tree(repo.odb(), &tree_oid, &res)?;
    if inner_opts.diff3 && !base_label.is_empty() {
        if let Some(bt) = base_tree {
            let raw_prefix = short_oid_7(&bt);
            sanitized = rewrite_base_label_in_tree_conflicts(
                repo.odb(),
                &sanitized,
                &res.conflicts,
                &raw_prefix,
                &base_label,
            )?;
        }
    }
    Ok(sanitized)
}

fn rewrite_conflict_base_label_in_blob(
    blob: &[u8],
    raw_prefix: &str,
    new_label: &str,
) -> Option<Vec<u8>> {
    if raw_prefix.is_empty() || raw_prefix == new_label {
        return None;
    }
    let prefix_bytes = raw_prefix.as_bytes();
    let new_bytes = new_label.as_bytes();
    let mut out = Vec::with_capacity(blob.len());
    let mut changed = false;
    let mut pos = 0usize;

    while pos < blob.len() {
        let line_end = blob[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|i| pos + i + 1)
            .unwrap_or(blob.len());
        let line = &blob[pos..line_end];
        let content_end = if line.ends_with(b"\r\n") {
            line.len() - 2
        } else if line.ends_with(b"\n") {
            line.len() - 1
        } else {
            line.len()
        };
        let body = &line[..content_end];
        let n_pipes = body.iter().take_while(|&&b| b == b'|').count();
        if n_pipes >= DEFAULT_CONFLICT_MARKER_SIZE
            && body.len() > n_pipes
            && body[n_pipes] == b' '
            && body[n_pipes + 1..].starts_with(prefix_bytes)
        {
            let after_prefix = &body[n_pipes + 1 + prefix_bytes.len()..];
            if after_prefix.is_empty() || after_prefix[0] == b':' {
                out.extend_from_slice(&body[..n_pipes + 1]);
                out.extend_from_slice(new_bytes);
                out.extend_from_slice(after_prefix);
                out.extend_from_slice(&line[content_end..]);
                changed = true;
                pos = line_end;
                continue;
            }
        }
        out.extend_from_slice(line);
        pos = line_end;
    }

    changed.then_some(out)
}

fn rewrite_base_label_in_tree_conflicts(
    odb: &Odb,
    tree_oid: &ObjectId,
    conflicts: &[ConflictPath],
    raw_prefix: &str,
    new_label: &str,
) -> Result<ObjectId, CliError> {
    if conflicts.is_empty() || raw_prefix.is_empty() || raw_prefix == new_label {
        return Ok(*tree_oid);
    }
    let mut leaves = flatten_tree_leaves(odb, tree_oid)?;
    let mut dirty = false;
    for cp in conflicts {
        if let Some((mode, oid)) = leaves.get_mut(&cp.path) {
            if !is_regular_file_mode(*mode) {
                continue;
            }
            let data = read_blob_bytes_cli(odb, oid)?;
            if let Some(updated) = rewrite_conflict_base_label_in_blob(&data, raw_prefix, new_label)
            {
                *oid = odb.write(ObjectKind::Blob, &updated)?;
                dirty = true;
            }
        }
    }
    if dirty {
        write_tree_from_leaves(odb, &leaves)
    } else {
        Ok(*tree_oid)
    }
}

fn rewrite_base_label_in_merge_result(
    odb: &Odb,
    result: &mut MergeResult,
    raw_prefix: &str,
    new_label: &str,
) -> Result<(), CliError> {
    if raw_prefix.is_empty() || raw_prefix == new_label {
        return Ok(());
    }
    if let Some(tree_oid) = result.tree {
        let updated_tree = rewrite_base_label_in_tree_conflicts(
            odb,
            &tree_oid,
            &result.conflicts,
            raw_prefix,
            new_label,
        )?;
        result.tree = Some(updated_tree);
    }

    let unmerged = result.index.unmerged_paths();
    for path in &unmerged {
        for stage in [2u8, 3u8] {
            let Some(entry) = result.index.get_mut(path, stage) else {
                continue;
            };
            if !is_regular_raw_mode(entry.mode()) {
                continue;
            }
            let old_oid = *entry.id();
            let data = read_blob_bytes_cli(odb, &old_oid)?;
            if let Some(updated) = rewrite_conflict_base_label_in_blob(&data, raw_prefix, new_label)
            {
                let new_oid = odb.write(ObjectKind::Blob, &updated)?;
                entry.set_id(new_oid);
                for cp in &mut result.conflicts {
                    if cp.path == *path {
                        if stage == 2 && cp.ours == Some(old_oid) {
                            cp.ours = Some(new_oid);
                        } else if stage == 3 && cp.theirs == Some(old_oid) {
                            cp.theirs = Some(new_oid);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn find_bases_between_sides_upstream(
    odb: &Odb,
    a: &VirtualMergeSide,
    b: &VirtualMergeSide,
) -> Result<Vec<ObjectId>, CliError> {
    if a.tips.is_empty() || b.tips.is_empty() {
        return Ok(Vec::new());
    }
    if b.tips.len() == 1 {
        return find_merge_bases_upstream(odb, &b.tips[0], &a.tips);
    }
    if a.tips.len() == 1 {
        return find_merge_bases_upstream(odb, &a.tips[0], &b.tips);
    }
    let mut cache = UpstreamCommitCache::new(odb);
    let mut combined = Vec::new();
    for tip in &b.tips {
        combined.extend(find_merge_bases_upstream_cached(&mut cache, tip, &a.tips)?);
    }
    if combined.len() <= 1 {
        return Ok(combined);
    }
    remove_redundant_upstream(&mut cache, &combined)
}

/// Applies upstream Git's `call_depth > 0` virtual-base tree retention rules to a tree produced
/// by `rgit_merge_rebase::merge_trees` (retaining base leaf or omitting path on binary, symlink,
/// submodule, modify/delete, rename/delete, and distinct-type conflicts).
fn sanitize_virtual_base_tree(
    odb: &Odb,
    tree_oid: &ObjectId,
    res: &MergeResult,
) -> Result<ObjectId, CliError> {
    if res.conflicts.is_empty() {
        return Ok(*tree_oid);
    }

    let mut leaves = flatten_tree_leaves(odb, tree_oid)?;
    let mut dirty = false;

    for cp in &res.conflicts {
        match cp.kind {
            ConflictKind::Content | ConflictKind::AddAdd => {
                let is_symlink = cp.ours_mode == Some(FileMode::Symlink.to_octal())
                    || cp.theirs_mode == Some(FileMode::Symlink.to_octal());
                if is_symlink {
                    if let (Some(boid), Some(bmode)) = (cp.base, cp.base_mode) {
                        let entry = (file_mode_from_raw(bmode), boid);
                        if leaves.get(&cp.path) != Some(&entry) {
                            leaves.insert(cp.path.clone(), entry);
                            dirty = true;
                        }
                    } else if leaves.remove(&cp.path).is_some() {
                        dirty = true;
                    }
                } else {
                    let bin_prefix = format!(
                        "warning: Cannot merge binary files: {} (",
                        String::from_utf8_lossy(&cp.path)
                    );
                    if res.messages.iter().any(|m| m.starts_with(&bin_prefix)) {
                        let (mode, oid) = match (cp.base, cp.base_mode) {
                            (Some(boid), Some(bmode)) if is_regular_raw_mode(bmode) => {
                                (file_mode_from_raw(bmode), boid)
                            }
                            _ => {
                                let m = cp
                                    .ours_mode
                                    .or(cp.theirs_mode)
                                    .map(file_mode_from_raw)
                                    .unwrap_or(FileMode::Regular);
                                (m, odb.write(ObjectKind::Blob, &[])?)
                            }
                        };
                        if leaves.get(&cp.path) != Some(&(mode, oid)) {
                            leaves.insert(cp.path.clone(), (mode, oid));
                            dirty = true;
                        }
                    }
                }
            }
            ConflictKind::ModifyDelete | ConflictKind::RenameDelete => {
                if let (Some(boid), Some(bmode)) = (cp.base, cp.base_mode) {
                    let entry = (file_mode_from_raw(bmode), boid);
                    if leaves.get(&cp.path) != Some(&entry) {
                        leaves.insert(cp.path.clone(), entry);
                        dirty = true;
                    }
                }
            }
            ConflictKind::Submodule => {
                if let (Some(boid), Some(bmode)) = (cp.base, cp.base_mode) {
                    let entry = (file_mode_from_raw(bmode), boid);
                    if leaves.get(&cp.path) != Some(&entry) {
                        leaves.insert(cp.path.clone(), entry);
                        dirty = true;
                    }
                } else if leaves.remove(&cp.path).is_some() {
                    dirty = true;
                }
            }
            ConflictKind::TypeChange => {
                let mut disp_prefix = cp.path.clone();
                disp_prefix.push(b'~');
                let to_drop: Vec<Vec<u8>> = leaves
                    .keys()
                    .filter(|k| k.as_slice() == cp.path.as_slice() || k.starts_with(&disp_prefix))
                    .cloned()
                    .collect();
                for k in to_drop {
                    leaves.remove(&k);
                    dirty = true;
                }
                if let (Some(boid), Some(bmode)) = (cp.base, cp.base_mode) {
                    leaves.insert(cp.path.clone(), (file_mode_from_raw(bmode), boid));
                    dirty = true;
                }
            }
            ConflictKind::DirectoryFile => {
                if cp.ours.is_none() || cp.theirs.is_none() {
                    if let (Some(boid), Some(bmode)) = (cp.base, cp.base_mode) {
                        let entry = (file_mode_from_raw(bmode), boid);
                        if leaves.get(&cp.path) != Some(&entry) {
                            leaves.insert(cp.path.clone(), entry);
                            dirty = true;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if dirty {
        write_tree_from_leaves(odb, &leaves)
    } else {
        Ok(*tree_oid)
    }
}

fn short_oid_7(id: &ObjectId) -> String {
    let hex = id.to_hex();
    hex[..7.min(hex.len())].to_string()
}

fn file_mode_from_raw(mode: u32) -> FileMode {
    FileMode::from_octal(mode).unwrap_or(FileMode::Regular)
}

fn materialize_leaf_cli(
    odb: &Odb,
    fs_path: &Path,
    mode: FileMode,
    oid: &ObjectId,
) -> Result<(), CliError> {
    if let Some(parent) = fs_path.parent() {
        fs::create_dir_all(parent)?;
    }
    match mode {
        FileMode::Gitlink => {
            fs::create_dir_all(fs_path)?;
        }
        FileMode::Symlink => {
            let target = read_blob_bytes_cli(odb, oid)?;
            let _ = fs::remove_file(fs_path);
            std::os::unix::fs::symlink(Path::new(OsStr::from_bytes(&target)), fs_path)?;
        }
        FileMode::Regular | FileMode::Executable => {
            let data = read_blob_bytes_cli(odb, oid)?;
            fs::write(fs_path, &data)?;
            let perm = if mode == FileMode::Executable {
                0o755
            } else {
                0o644
            };
            let _ = fs::set_permissions(fs_path, fs::Permissions::from_mode(perm));
        }
        FileMode::Tree => {}
    }
    Ok(())
}

fn ensure_exact_path_casing(wt: &Path, rel: &[u8]) -> Result<(), CliError> {
    let mut cur = wt.to_path_buf();
    for comp in rel.split(|&b| b == b'/') {
        if comp.is_empty() {
            continue;
        }
        let target_os = OsStr::from_bytes(comp);
        if let Ok(rd) = fs::read_dir(&cur) {
            for ent in rd.flatten() {
                let name = ent.file_name();
                if name.as_os_str() == target_os {
                    break;
                }
                if name.as_bytes().eq_ignore_ascii_case(comp) {
                    let from = cur.join(&name);
                    let to = cur.join(target_os);
                    let _ = fs::rename(&from, &to);
                    break;
                }
            }
        }
        cur.push(target_os);
    }
    Ok(())
}

/// Reformats conflicted worktree files (and `.git/AUTO_MERGE` if present) after a
/// `rebase --merge` conflict stop when `merge.conflictstyle` is `diff3` or `zdiff3`,
/// injecting the upstream Git base label `"parent of <short-oid> (<subject>)"`.
pub fn reformat_rebase_merge_conflicts(
    repo: &Repo,
    stopped_commit: &ObjectId,
    style: CliConflictStyle,
) -> Result<(), CliError> {
    if style == CliConflictStyle::Merge {
        return Ok(());
    }
    let work_tree = match repo.paths().work_tree() {
        Some(wt) => wt,
        None => return Ok(()),
    };

    let commit = read_commit(repo.odb(), stopped_commit)?;
    let short = abbrev_oid(repo.odb(), repo.config(), stopped_commit, None);
    let subject = commit.subject();
    let default_ours = "HEAD".to_string();
    let default_base = format!("parent of {} ({})", short, subject);
    let default_theirs = format!("{} ({})", short, subject);

    let index = repo.index()?;
    let unmerged = index.unmerged_paths();
    if unmerged.is_empty() {
        return Ok(());
    }

    let candidate_slices: Vec<&[u8]> = unmerged.iter().map(Vec::as_slice).collect();
    let attrs = load_repo_merge_attrs_for_paths(repo, None, &candidate_slices)?;

    let cli_opts = CliMergeOpts {
        conflict_style: style,
        ours_label: default_ours.clone(),
        theirs_label: default_theirs.clone(),
        base_label_override: Some(default_base.clone()),
        ..CliMergeOpts::default()
    };

    let auto_merge_path = repo.paths().git_dir().join("AUTO_MERGE");
    let mut auto_leaves: Option<BTreeMap<Vec<u8>, (FileMode, ObjectId)>> =
        fs::read_to_string(&auto_merge_path)
            .ok()
            .and_then(|s| ObjectId::from_hex(s.trim()).ok())
            .and_then(|oid| flatten_tree_leaves(repo.odb(), &oid).ok());
    let mut auto_dirty = false;

    for path in &unmerged {
        let s1 = index.get(path, 1);
        let s2 = index.get(path, 2);
        let s3 = index.get(path, 3);
        let (Some(e2), Some(e3)) = (s2, s3) else {
            continue;
        };
        if !is_regular_raw_mode(e2.mode()) || !is_regular_raw_mode(e3.mode()) {
            continue;
        }
        if let Some(e1) = s1 {
            if !is_regular_raw_mode(e1.mode()) {
                continue;
            }
        }
        if e2.id() == e3.id() {
            continue;
        }

        let base_bytes = match s1 {
            Some(e1) => read_blob_bytes_cli(repo.odb(), e1.id())?,
            None => Vec::new(),
        };
        let ours_bytes = read_blob_bytes_cli(repo.odb(), e2.id())?;
        let theirs_bytes = read_blob_bytes_cli(repo.odb(), e3.id())?;

        let fs_path = work_tree.join(Path::new(OsStr::from_bytes(path)));
        let extracted = fs::read(&fs_path)
            .ok()
            .and_then(|b| extract_conflict_labels(&b));

        let eff_ours = extracted
            .as_ref()
            .map(|e| e.ours_label.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&default_ours);
        let eff_theirs = extracted
            .as_ref()
            .map(|e| e.theirs_label.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&default_theirs);
        let eff_base = default_base.as_str();

        let merged = merge_blobs_cli(
            &base_bytes,
            &ours_bytes,
            &theirs_bytes,
            &cli_opts,
            Some(&attrs),
            path,
            Some((eff_ours, eff_base, eff_theirs)),
            0,
        )?;

        if !merged.binary && fs_path.is_file() {
            fs::write(&fs_path, &merged.content)?;
            if let Some(ref mut leaves) = auto_leaves {
                if let Some((mode, oid)) = leaves.get_mut(path) {
                    let new_oid = repo.odb().write(ObjectKind::Blob, &merged.content)?;
                    let _ = mode;
                    *oid = new_oid;
                    auto_dirty = true;
                }
            }
        }
    }

    if auto_dirty {
        if let Some(ref leaves) = auto_leaves {
            if let Ok(new_auto) = write_tree_from_leaves(repo.odb(), leaves) {
                let _ = fs::write(&auto_merge_path, format!("{}\n", new_auto.to_hex()));
            }
        }
    }

    Ok(())
}

// ===========================================================================
// Internal post-processing helpers
// ===========================================================================

enum Stage0Base {
    Empty,
    Tree(ObjectId),
    VirtualUnavailable,
}

#[derive(Clone, Debug)]
struct ExtractedConflictLabels {
    ours_label: String,
    base_label: String,
    theirs_label: String,
    marker_size: usize,
}

fn extract_conflict_labels(blob: &[u8]) -> Option<ExtractedConflictLabels> {
    let mut ours_label: Option<String> = None;
    let mut base_label: Option<String> = None;
    let mut theirs_label: Option<String> = None;
    let mut marker_size: usize = 0;
    let mut seen_sep = false;

    for raw_line in blob.split(|&b| b == b'\n') {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if ours_label.is_none() {
            let n = line.iter().take_while(|&&b| b == b'<').count();
            if n >= DEFAULT_CONFLICT_MARKER_SIZE && (n == line.len() || line[n] == b' ') {
                marker_size = n;
                let rest = if n < line.len() { &line[n + 1..] } else { b"" };
                ours_label = Some(String::from_utf8_lossy(rest).into_owned());
            }
        } else if theirs_label.is_none() {
            if !seen_sep && base_label.is_none() {
                let n = line.iter().take_while(|&&b| b == b'|').count();
                if n == marker_size && (n == line.len() || line[n] == b' ') {
                    let rest = if n < line.len() { &line[n + 1..] } else { b"" };
                    base_label = Some(String::from_utf8_lossy(rest).into_owned());
                    continue;
                }
            }
            if !seen_sep {
                let n = line.iter().take_while(|&&b| b == b'=').count();
                if n == marker_size && n == line.len() {
                    seen_sep = true;
                    continue;
                }
            }
            let n = line.iter().take_while(|&&b| b == b'>').count();
            if n == marker_size && (n == line.len() || line[n] == b' ') {
                let rest = if n < line.len() { &line[n + 1..] } else { b"" };
                theirs_label = Some(String::from_utf8_lossy(rest).into_owned());
                break;
            }
        }
    }

    Some(ExtractedConflictLabels {
        ours_label: ours_label?,
        base_label: base_label.unwrap_or_default(),
        theirs_label: theirs_label?,
        marker_size,
    })
}

fn post_process_merge_result(
    repo: &Repo,
    stage0_base: Stage0Base,
    ours_tree: &ObjectId,
    theirs_tree: &ObjectId,
    default_base_label: &str,
    replace_base_label_prefix: Option<&str>,
    opts: &CliMergeOpts,
    result: &mut MergeResult,
) -> Result<(), CliError> {
    if result.tree.is_none() {
        return Ok(());
    }

    // Match upstream `merge-ort.c` sorted `old_path` ordering for 2-to-1 rename/delete pairs
    // colliding at the same destination (e.g., `t4301` #13: `bar` before `foo` for `baz`).
    sort_adjacent_rename_delete_messages(&mut result.messages);

    // Repair false exact/empty-file and ignorecase rename conflicts (e.g., `t6419` #2 where
    // `TestCase` vs `testcase` vs `foo` share the 0-byte empty blob or case-insensitive match).
    if opts.detect_renames
        && (!result.conflicts.is_empty() || result.index.has_conflicts())
        && !matches!(stage0_base, Stage0Base::VirtualUnavailable)
    {
        fix_empty_and_ignorecase_rename_conflicts(
            repo,
            &stage0_base,
            ours_tree,
            theirs_tree,
            result,
        )?;
    }

    let Some(res_tree_oid) = result.tree else {
        return Ok(());
    };

    let needs_exact_whitespace = matches!(
        opts.whitespace,
        WhitespaceStrategy::IgnoreAllSpace
            | WhitespaceStrategy::IgnoreSpaceAtEol
            | WhitespaceStrategy::IgnoreCrAtEol
    );
    let needs_non_default_algo = opts.diff_algorithm != DiffAlgorithm::Myers;
    let needs_style_or_label_rewrite = opts.conflict_style == CliConflictStyle::ZDiff3
        || (opts.conflict_style != CliConflictStyle::Merge
            && (opts.base_label_override.is_some()
                || default_base_label == "empty tree"
                || replace_base_label_prefix.is_some()));

    let has_conflicts = !result.conflicts.is_empty() || result.index.has_conflicts();

    // Quick path check for whether any non-tree `.gitattributes` might apply.
    let has_external_attrs_hint = opts.attribute_drivers && has_possible_external_attrs(repo);

    if !has_conflicts
        && !needs_exact_whitespace
        && !needs_non_default_algo
        && !has_external_attrs_hint
    {
        return Ok(());
    }

    let mut result_leaves = flatten_tree_leaves(repo.odb(), &res_tree_oid)?;

    // Gather conflicted content/add-add regular-file paths from `result.index`.
    let mut conflicted_candidates: Vec<Vec<u8>> = Vec::new();
    if has_conflicts {
        for path in result.index.unmerged_paths() {
            if !result_leaves
                .get(&path)
                .is_some_and(|(m, _)| is_regular_file_mode(*m))
            {
                continue;
            }
            let (Some(e2), Some(e3)) = (result.index.get(&path, 2), result.index.get(&path, 3))
            else {
                continue;
            };
            if !is_regular_raw_mode(e2.mode()) || !is_regular_raw_mode(e3.mode()) {
                continue;
            }
            if let Some(e1) = result.index.get(&path, 1) {
                if !is_regular_raw_mode(e1.mode()) {
                    continue;
                }
            }
            if e2.id() != e3.id() {
                conflicted_candidates.push(path);
            }
        }
    }

    // Gather stage-0 regular-file paths where both sides modified differently from base.
    struct Stage0Candidate {
        path: Vec<u8>,
        base: Option<(FileMode, ObjectId)>,
        ours: (FileMode, ObjectId),
        theirs: (FileMode, ObjectId),
        result_mode: FileMode,
    }
    let mut stage0_candidates: Vec<Stage0Candidate> = Vec::new();
    if (needs_exact_whitespace || needs_non_default_algo || opts.attribute_drivers)
        && !matches!(stage0_base, Stage0Base::VirtualUnavailable)
    {
        let ours_leaves = flatten_tree_leaves(repo.odb(), ours_tree)?;
        let theirs_leaves = flatten_tree_leaves(repo.odb(), theirs_tree)?;
        let base_leaves = match stage0_base {
            Stage0Base::Empty => BTreeMap::new(),
            Stage0Base::Tree(bt) => flatten_tree_leaves(repo.odb(), &bt)?,
            Stage0Base::VirtualUnavailable => unreachable!(),
        };

        for (path, &(o_mode, o_oid)) in &ours_leaves {
            if !is_regular_file_mode(o_mode) {
                continue;
            }
            let Some(&(t_mode, t_oid)) = theirs_leaves.get(path) else {
                continue;
            };
            if !is_regular_file_mode(t_mode) || o_oid == t_oid {
                continue;
            }
            let base_entry = base_leaves.get(path).copied();
            if let Some((b_mode, b_oid)) = base_entry {
                if !is_regular_file_mode(b_mode) || b_oid == o_oid || b_oid == t_oid {
                    continue;
                }
            }
            // Must currently be a stage-0 regular file in `result.index` and `result_leaves`.
            if result.index.get(path, 0).is_none() {
                continue;
            }
            let Some(&(res_mode, _)) = result_leaves.get(path) else {
                continue;
            };
            if !is_regular_file_mode(res_mode) {
                continue;
            }
            stage0_candidates.push(Stage0Candidate {
                path: path.clone(),
                base: base_entry,
                ours: (o_mode, o_oid),
                theirs: (t_mode, t_oid),
                result_mode: res_mode,
            });
        }
    }

    if conflicted_candidates.is_empty() && stage0_candidates.is_empty() {
        return Ok(());
    }

    let mut all_paths: Vec<&[u8]> =
        Vec::with_capacity(conflicted_candidates.len() + stage0_candidates.len());
    for p in &conflicted_candidates {
        all_paths.push(p.as_slice());
    }
    for c in &stage0_candidates {
        all_paths.push(c.path.as_slice());
    }

    let attrs = if opts.attribute_drivers {
        load_repo_merge_attrs_for_paths(repo, Some(ours_tree), &all_paths)?
    } else {
        AttributeStack::new()
    };

    let base_ms = if opts.marker_size == 0 {
        DEFAULT_CONFLICT_MARKER_SIZE
    } else {
        opts.marker_size
    };

    let mut tree_dirty = false;
    let mut resolved_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut newly_conflicted = false;

    // 1. Re-merge conflicted regular files when needed.
    for path in &conflicted_candidates {
        let attr_cfg = if opts.attribute_drivers {
            resolve_blob_merge_attrs(&attrs, path)
        } else {
            BlobMergeAttrs::default()
        };
        let has_non_default_attr =
            attr_cfg.driver != MergeDriver::Text || attr_cfg.marker_size.is_some();

        if !needs_style_or_label_rewrite
            && !needs_exact_whitespace
            && !needs_non_default_algo
            && !has_non_default_attr
        {
            continue;
        }

        let s1 = result.index.get(path, 1).cloned();
        let Some(e2) = result.index.get(path, 2).cloned() else {
            continue;
        };
        let Some(e3) = result.index.get(path, 3).cloned() else {
            continue;
        };
        let &(res_mode, existing_oid) = result_leaves
            .get(path)
            .expect("checked in conflicted_candidates");

        let base_bytes = match &s1 {
            Some(e1) => read_blob_bytes_cli(repo.odb(), e1.id())?,
            None => Vec::new(),
        };
        let ours_bytes = read_blob_bytes_cli(repo.odb(), e2.id())?;
        let theirs_bytes = read_blob_bytes_cli(repo.odb(), e3.id())?;

        let existing_bytes = read_blob_bytes_cli(repo.odb(), &existing_oid)?;
        let extracted = extract_conflict_labels(&existing_bytes);

        let (eff_ours, eff_base, eff_theirs, extra_ms) =
            resolve_effective_labels_and_marker_bump(
                extracted.as_ref(),
                opts,
                default_base_label,
                replace_base_label_prefix,
                base_ms,
                attr_cfg.marker_size,
            );

        let merged = merge_blobs_cli(
            &base_bytes,
            &ours_bytes,
            &theirs_bytes,
            opts,
            Some(&attrs),
            path,
            Some((&eff_ours, &eff_base, &eff_theirs)),
            extra_ms,
        )?;

        let new_oid = repo.odb().write(ObjectKind::Blob, &merged.content)?;
        if new_oid != existing_oid {
            result_leaves.insert(path.clone(), (res_mode, new_oid));
            tree_dirty = true;
        }

        // Transition conflict -> clean if content merged cleanly and there is no AddAdd mode conflict.
        let mode_conflict = s1.is_none() && e2.mode() != e3.mode();
        if merged.is_clean() && !mode_conflict {
            result.index.remove(path, None);
            result.index.insert(IndexEntry::new(
                StatData::default(),
                res_mode.to_octal(),
                new_oid,
                0,
                path.clone(),
                EntryFlags::default(),
            ));
            resolved_paths.insert(path.clone());
        }
    }

    // 2. Re-merge stage-0 3-way regular files when exact whitespace, diff algorithm, or
    // non-default `.gitattributes` driver applies.
    for cand in &stage0_candidates {
        let attr_cfg = if opts.attribute_drivers {
            resolve_blob_merge_attrs(&attrs, &cand.path)
        } else {
            BlobMergeAttrs::default()
        };
        let has_non_default_driver = attr_cfg.driver != MergeDriver::Text;

        if !needs_exact_whitespace && !needs_non_default_algo && !has_non_default_driver {
            continue;
        }

        let base_bytes = match cand.base {
            Some((_, boid)) => read_blob_bytes_cli(repo.odb(), &boid)?,
            None => Vec::new(),
        };
        let ours_bytes = read_blob_bytes_cli(repo.odb(), &cand.ours.1)?;
        let theirs_bytes = read_blob_bytes_cli(repo.odb(), &cand.theirs.1)?;

        let eff_base = opts
            .base_label_override
            .as_deref()
            .unwrap_or(default_base_label);

        let merged = merge_blobs_cli(
            &base_bytes,
            &ours_bytes,
            &theirs_bytes,
            opts,
            Some(&attrs),
            &cand.path,
            Some((&opts.ours_label, eff_base, &opts.theirs_label)),
            0,
        )?;

        let new_oid = repo.odb().write(ObjectKind::Blob, &merged.content)?;
        let old_oid = result_leaves.get(&cand.path).map(|(_, id)| *id);
        if old_oid != Some(new_oid) {
            result_leaves.insert(cand.path.clone(), (cand.result_mode, new_oid));
            tree_dirty = true;
        }

        if merged.is_clean() {
            if let Some(entry) = result.index.get_mut(&cand.path, 0) {
                entry.set_id(new_oid);
            }
        } else {
            // Transition clean -> conflict.
            result.index.remove(&cand.path, None);
            if let Some((b_mode, b_oid)) = cand.base {
                result.index.insert(IndexEntry::new(
                    StatData::default(),
                    b_mode.to_octal(),
                    b_oid,
                    1,
                    cand.path.clone(),
                    EntryFlags::default(),
                ));
            }
            result.index.insert(IndexEntry::new(
                StatData::default(),
                cand.ours.0.to_octal(),
                cand.ours.1,
                2,
                cand.path.clone(),
                EntryFlags::default(),
            ));
            result.index.insert(IndexEntry::new(
                StatData::default(),
                cand.theirs.0.to_octal(),
                cand.theirs.1,
                3,
                cand.path.clone(),
                EntryFlags::default(),
            ));

            let cp = match cand.base {
                Some((bm, bo)) => ConflictPath::content(
                    cand.path.clone(),
                    Some((bo, bm.to_octal())),
                    Some((cand.ours.1, cand.ours.0.to_octal())),
                    Some((cand.theirs.1, cand.theirs.0.to_octal())),
                ),
                None => ConflictPath::add_add(
                    cand.path.clone(),
                    (cand.ours.1, cand.ours.0.to_octal()),
                    (cand.theirs.1, cand.theirs.0.to_octal()),
                ),
            };
            let conflict_msg = cp.message.clone();
            result.conflicts.push(cp);

            if merged.binary {
                result.messages.push(format_binary_warning(
                    &cand.path,
                    &opts.ours_label,
                    &opts.theirs_label,
                ));
            }
            result.messages.push(conflict_msg);
            newly_conflicted = true;
        }
    }

    if !resolved_paths.is_empty() {
        result.conflicts.retain(|c| {
            !(matches!(c.kind, ConflictKind::Content | ConflictKind::AddAdd)
                && resolved_paths.contains(&c.path))
        });

        let mut drop_msgs: BTreeSet<String> = BTreeSet::new();
        let mut drop_binary_prefixes: Vec<String> = Vec::new();
        for p in &resolved_paths {
            drop_msgs.insert(format_content_conflict(p));
            drop_msgs.insert(format_add_add_conflict(p));
            drop_binary_prefixes.push(format!(
                "warning: Cannot merge binary files: {} (",
                String::from_utf8_lossy(p)
            ));
        }
        result.messages.retain(|m| {
            !drop_msgs.contains(m) && !drop_binary_prefixes.iter().any(|pref| m.starts_with(pref))
        });

        if result.conflicts.is_empty() && !result.index.has_conflicts() {
            result.status = MergeStatus::Clean;
            result
                .messages
                .retain(|m| m != AUTOMATIC_MERGE_FAILED_MSG);
        }
    }

    if newly_conflicted {
        result.status = MergeStatus::Conflicts;
        result
            .messages
            .retain(|m| m != AUTOMATIC_MERGE_FAILED_MSG);
        result.messages.push(AUTOMATIC_MERGE_FAILED_MSG.to_string());
    }

    if tree_dirty {
        result.tree = Some(write_tree_from_leaves(repo.odb(), &result_leaves)?);
    }

    Ok(())
}

fn resolve_effective_labels_and_marker_bump(
    extracted: Option<&ExtractedConflictLabels>,
    opts: &CliMergeOpts,
    default_base_label: &str,
    replace_base_label_prefix: Option<&str>,
    base_ms: usize,
    attr_marker_size: Option<usize>,
) -> (String, String, String, usize) {
    let eff_ours = extracted
        .map(|e| e.ours_label.clone())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| opts.ours_label.clone());

    let eff_theirs = extracted
        .map(|e| e.theirs_label.clone())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| opts.theirs_label.clone());

    let eff_base = match (&opts.base_label_override, extracted) {
        (Some(ov), Some(ext)) => {
            if let Some(old_pref) = replace_base_label_prefix {
                if ext.base_label == old_pref {
                    ov.clone()
                } else if ext.base_label.starts_with(old_pref)
                    && ext.base_label[old_pref.len()..].starts_with(':')
                {
                    format!("{}{}", ov, &ext.base_label[old_pref.len()..])
                } else if ext.base_label.starts_with(':') {
                    format!("{}{}", ov, ext.base_label)
                } else {
                    ov.clone()
                }
            } else if !default_base_label.is_empty()
                && ext.base_label.starts_with(default_base_label)
                && ext.base_label[default_base_label.len()..].starts_with(':')
            {
                format!("{}{}", ov, &ext.base_label[default_base_label.len()..])
            } else if ext.base_label.starts_with(':') {
                format!("{}{}", ov, ext.base_label)
            } else {
                ov.clone()
            }
        }
        (Some(ov), None) => ov.clone(),
        (None, Some(ext)) => {
            if let Some(old_pref) = replace_base_label_prefix {
                if ext.base_label == old_pref || ext.base_label.is_empty() {
                    default_base_label.to_string()
                } else if ext.base_label.starts_with(old_pref)
                    && ext.base_label[old_pref.len()..].starts_with(':')
                {
                    format!("{}{}", default_base_label, &ext.base_label[old_pref.len()..])
                } else if ext.base_label.starts_with(':') && !default_base_label.is_empty() {
                    format!("{}{}", default_base_label, ext.base_label)
                } else {
                    ext.base_label.clone()
                }
            } else if ext.base_label.is_empty() {
                default_base_label.to_string()
            } else if ext.base_label.starts_with(':') && !default_base_label.is_empty() {
                format!("{}{}", default_base_label, ext.base_label)
            } else {
                ext.base_label.clone()
            }
        }
        (None, None) => default_base_label.to_string(),
    };

    let extra_ms = if attr_marker_size.is_some() {
        0
    } else {
        extracted
            .map(|e| e.marker_size.saturating_sub(base_ms))
            .unwrap_or(0)
    };

    (eff_ours, eff_base, eff_theirs, extra_ms)
}

/// Resolves false `RenameRename` / `RenameDelete` conflicts caused by exact matching of
/// 0-byte empty blobs (`e69de29...`) or arbitrary alphabetical tie-breaking on
/// `core.ignorecase=true` (`TestCase -> foo` instead of `TestCase -> testcase`, `t6419` #2).
fn fix_empty_and_ignorecase_rename_conflicts(
    repo: &Repo,
    stage0_base: &Stage0Base,
    ours_tree: &ObjectId,
    theirs_tree: &ObjectId,
    result: &mut MergeResult,
) -> Result<(), CliError> {
    let has_rename_conflict = result.conflicts.iter().any(|c| {
        matches!(
            c.kind,
            ConflictKind::RenameRename | ConflictKind::RenameDelete
        )
    });
    if !has_rename_conflict {
        return Ok(());
    }

    let Some(res_tree_oid) = result.tree else {
        return Ok(());
    };

    let empty_blob = ObjectId::from_hex(EMPTY_BLOB_HEX).expect("valid empty blob oid");
    let ignorecase = core_ignorecase(repo.config());

    let base_leaves = match stage0_base {
        Stage0Base::Empty => BTreeMap::new(),
        Stage0Base::Tree(bt) => flatten_tree_leaves(repo.odb(), bt)?,
        Stage0Base::VirtualUnavailable => return Ok(()),
    };
    let ours_leaves = flatten_tree_leaves(repo.odb(), ours_tree)?;
    let theirs_leaves = flatten_tree_leaves(repo.odb(), theirs_tree)?;
    let mut result_leaves = flatten_tree_leaves(repo.odb(), &res_tree_oid)?;

    let mut drop_conflict_indices: BTreeSet<usize> = BTreeSet::new();
    let mut drop_messages: BTreeSet<String> = BTreeSet::new();
    let mut tree_dirty = false;

    for (idx, cp) in result.conflicts.iter().enumerate() {
        if cp.kind == ConflictKind::RenameRename {
            let src = &cp.path;
            let Some(&(b_mode, b_oid)) = base_leaves.get(src) else {
                continue;
            };
            if ours_leaves.contains_key(src) || theirs_leaves.contains_key(src) {
                continue;
            }

            let is_empty_blob = b_oid == empty_blob;
            let (ours_added, theirs_added) = (
                exact_added_candidates(&base_leaves, &ours_leaves, b_oid),
                exact_added_candidates(&base_leaves, &theirs_leaves, b_oid),
            );

            // Preferred target matching `src` by case-insensitive path or basename.
            let best_ours = best_case_insensitive_match(src, &ours_added);
            let best_theirs = best_case_insensitive_match(src, &theirs_added);
            let case_same_dest = ignorecase
                && best_ours.is_some()
                && best_ours == best_theirs;

            if !is_empty_blob && !case_same_dest {
                continue;
            }

            // Collect all unmerged single-side destination entries created by this 1to2 split.
            let mut single_side_dests: Vec<(Vec<u8>, FileMode, ObjectId)> = Vec::new();
            for cand in ours_added.iter().chain(theirs_added.iter()) {
                let in_o = ours_leaves.get(cand).copied();
                let in_t = theirs_leaves.get(cand).copied();
                match (in_o, in_t) {
                    (Some((om, ooid)), None) => {
                        if result.index.get(cand, 2).is_some() && result.index.get(cand, 0).is_none() {
                            single_side_dests.push((cand.clone(), om, ooid));
                        }
                    }
                    (None, Some((tm, toid))) => {
                        if result.index.get(cand, 3).is_some() && result.index.get(cand, 0).is_none() {
                            single_side_dests.push((cand.clone(), tm, toid));
                        }
                    }
                    (Some((om, ooid)), Some((tm, toid))) if om == tm && ooid == toid => {
                        if result.index.get(cand, 0).is_none() {
                            single_side_dests.push((cand.clone(), om, ooid));
                        }
                    }
                    _ => {}
                }
            }

            // Verify there are no remaining unresolved collisions on the shared destination.
            let shared_dest_clean = best_ours
                .as_ref()
                .map(|d| {
                    matches!(
                        (ours_leaves.get(d), theirs_leaves.get(d)),
                        (Some(o), Some(t)) if o == t
                    )
                })
                .unwrap_or(is_empty_blob);
            if !shared_dest_clean {
                continue;
            }

            // Clean up stage 1 at `src` and promote the falsely-unmerged added paths to stage 0.
            let _ = b_mode;
            result.index.remove(src, None);
            if result_leaves.remove(src).is_some() {
                tree_dirty = true;
            }
            for (dest, dmode, doid) in single_side_dests {
                result.index.remove(&dest, None);
                result.index.insert(IndexEntry::new(
                    StatData::default(),
                    dmode.to_octal(),
                    doid,
                    0,
                    dest.clone(),
                    EntryFlags::default(),
                ));
                if result_leaves.get(&dest) != Some(&(dmode, doid)) {
                    result_leaves.insert(dest, (dmode, doid));
                    tree_dirty = true;
                }
            }
            drop_conflict_indices.insert(idx);
            drop_messages.insert(cp.message.clone());
        } else if cp.kind == ConflictKind::RenameDelete {
            // Upstream Git never detects renames of 0-byte empty blobs; if `base` was empty and
            // deleted on one side while added on the other, keep the added file cleanly at stage 0.
            if cp.base.is_some_and(|boid| boid == empty_blob) {
                let dst = &cp.path;
                let kept = match (ours_leaves.get(dst).copied(), theirs_leaves.get(dst).copied()) {
                    (Some(leaf), None) | (None, Some(leaf)) => Some(leaf),
                    (Some(o), Some(t)) if o == t => Some(o),
                    _ => None,
                };
                if let Some((kmode, koid)) = kept {
                    result.index.remove(dst, None);
                    result.index.insert(IndexEntry::new(
                        StatData::default(),
                        kmode.to_octal(),
                        koid,
                        0,
                        dst.clone(),
                        EntryFlags::default(),
                    ));
                    if result_leaves.get(dst) != Some(&(kmode, koid)) {
                        result_leaves.insert(dst.clone(), (kmode, koid));
                        tree_dirty = true;
                    }
                    drop_conflict_indices.insert(idx);
                    drop_messages.insert(cp.message.clone());
                }
            }
        }
    }

    if !drop_conflict_indices.is_empty() {
        let mut new_conflicts = Vec::with_capacity(result.conflicts.len());
        for (i, c) in result.conflicts.drain(..).enumerate() {
            if !drop_conflict_indices.contains(&i) {
                new_conflicts.push(c);
            }
        }
        result.conflicts = new_conflicts;
        result.messages.retain(|m| !drop_messages.contains(m));

        if result.conflicts.is_empty() && !result.index.has_conflicts() {
            result.status = MergeStatus::Clean;
            result
                .messages
                .retain(|m| m != AUTOMATIC_MERGE_FAILED_MSG);
        }
    }

    if tree_dirty {
        result.tree = Some(write_tree_from_leaves(repo.odb(), &result_leaves)?);
    }

    Ok(())
}

fn exact_added_candidates(
    base_leaves: &BTreeMap<Vec<u8>, (FileMode, ObjectId)>,
    side_leaves: &BTreeMap<Vec<u8>, (FileMode, ObjectId)>,
    target_oid: ObjectId,
) -> Vec<Vec<u8>> {
    side_leaves
        .iter()
        .filter(|(p, &(_, oid))| oid == target_oid && !base_leaves.contains_key(*p))
        .map(|(p, _)| p.clone())
        .collect()
}

fn best_case_insensitive_match(src: &[u8], candidates: &[Vec<u8>]) -> Option<Vec<u8>> {
    // Tier 1: exact case-insensitive full-path match (`TestCase` -> `testcase`).
    if let Some(hit) = candidates.iter().find(|c| c.eq_ignore_ascii_case(src)) {
        return Some(hit.clone());
    }
    let (src_dir, src_base) = split_dir_basename(src);
    // Tier 2: same parent directory (case-insensitive) + case-insensitive basename match.
    if let Some(hit) = candidates.iter().find(|c| {
        let (cd, cb) = split_dir_basename(c);
        cd.eq_ignore_ascii_case(src_dir) && cb.eq_ignore_ascii_case(src_base)
    }) {
        return Some(hit.clone());
    }
    // Tier 3: case-insensitive basename match anywhere.
    candidates
        .iter()
        .find(|c| split_dir_basename(c).1.eq_ignore_ascii_case(src_base))
        .cloned()
}

fn split_dir_basename(path: &[u8]) -> (&[u8], &[u8]) {
    match path.iter().rposition(|&b| b == b'/') {
        Some(pos) => (&path[..pos], &path[pos + 1..]),
        None => (b"", path),
    }
}

fn has_possible_external_attrs(repo: &Repo) -> bool {
    if repo.paths().common_dir().join("info/attributes").is_file() {
        return true;
    }
    if let Some(wt) = repo.paths().work_tree() {
        if wt.join(".gitattributes").is_file() {
            return true;
        }
    }
    if let Some(p) = repo.config().get_path("core.attributesfile") {
        if !p.as_os_str().is_empty() && p.is_file() {
            return true;
        }
    }
    // Check XDG default global attributes if configured via XDG_CONFIG_HOME or HOME.
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.is_empty() && Path::new(&xdg).join("git/attributes").is_file() {
            return true;
        }
    } else if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() && Path::new(&home).join(".config/git/attributes").is_file() {
            return true;
        }
    }
    false
}

fn read_blob_bytes_cli(odb: &Odb, oid: &ObjectId) -> Result<Vec<u8>, CliError> {
    let obj = odb
        .read(oid)?
        .ok_or_else(|| CliError::fatal(format!("missing object {}", oid.to_hex())))?;
    Ok(obj.data().to_vec())
}

#[inline]
fn is_regular_file_mode(mode: FileMode) -> bool {
    matches!(mode, FileMode::Regular | FileMode::Executable)
}

#[inline]
fn is_regular_raw_mode(mode: u32) -> bool {
    mode == FileMode::Regular.to_octal() || mode == FileMode::Executable.to_octal()
}

/// Validates that transitioning the working tree from `old_tree` (`HEAD`) to `new_tree` during a
/// merge will not clobber local staged/unstaged changes or untracked working tree files.
///
/// Collects both `dirty_overwritten` (staged vs `HEAD` and unstaged vs index on paths touched by
/// the merge) and `untracked_overwritten` in one pass, then formats upstream Git's `\t`-indented
/// multi-section porcelain diagnostic followed by `Aborting` (and
/// `Merge with strategy <strat> failed.` when `strategy_failed` is `Some(strat)`).
///
/// When `require_clean_index` is `true` (non-fast-forward 3-way/octopus merges), any staged
/// difference between `index` and `old_tree` is included in `dirty_overwritten` so local staged
/// edits and untracked overwrites are batched together instead of aborting early.
pub fn ensure_merge_worktree_safe(
    repo: &Repo,
    index: &Index,
    old_tree: &ObjectId,
    new_tree: &ObjectId,
    overwrite_ignore: bool,
    require_clean_index: bool,
    strategy_failed: Option<&str>,
) -> Result<(), CliError> {
    let wt = repo.work_tree()?;
    let old_leaves = flatten_tree_leaves(repo.odb(), old_tree)?;
    let new_leaves = flatten_tree_leaves(repo.odb(), new_tree)?;
    let base_ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;
    let ignorecase = core_ignorecase(repo.config());
    let file_mode = repo
        .config()
        .get_bool("core.filemode")
        .and_then(|r| r.ok())
        .unwrap_or(true);

    let mut stage0: HashMap<&[u8], &IndexEntry> = HashMap::new();
    let mut stage0_lower: HashMap<Vec<u8>, &IndexEntry> = HashMap::new();
    for e in index.entries() {
        if e.stage() == 0 {
            stage0.insert(e.path(), e);
            if ignorecase {
                stage0_lower.insert(e.path().to_ascii_lowercase(), e);
            }
        }
    }

    let mut dirty_overwritten: BTreeSet<String> = BTreeSet::new();
    let mut untracked_overwritten: BTreeSet<String> = BTreeSet::new();

    if require_clean_index {
        for (path, &(old_mode, old_oid)) in &old_leaves {
            match stage0.get(path.as_slice()) {
                Some(&e) if e.mode() == old_mode.to_octal() && *e.id() == old_oid => {}
                _ => {
                    dirty_overwritten.insert(String::from_utf8_lossy(path).into_owned());
                }
            }
        }
        for (&path, _) in &stage0 {
            if !old_leaves.contains_key(path) {
                dirty_overwritten.insert(String::from_utf8_lossy(path).into_owned());
            }
        }
    }

    for (path, &(new_mode, new_oid)) in &new_leaves {
        let old_leaf = old_leaves.get(path).copied();
        if old_leaf == Some((new_mode, new_oid)) {
            continue;
        }

        // Check leading directory components first so symlinks are never followed into another dir.
        let mut leading_blocked = false;
        for (idx, &b) in path.iter().enumerate() {
            if b != b'/' {
                continue;
            }
            let prefix = &path[..idx];
            let lead_fs = wt.join(OsStr::from_bytes(prefix));
            match fs::symlink_metadata(&lead_fs) {
                Ok(meta) if !meta.is_dir() => {
                    leading_blocked = true;
                    let tracked_lead = stage0.contains_key(prefix)
                        || (ignorecase && stage0_lower.contains_key(&prefix.to_ascii_lowercase()));
                    if !tracked_lead {
                        let is_ign = is_wt_path_ignored(wt, prefix, false, &base_ignore);
                        if !(overwrite_ignore && is_ign) {
                            untracked_overwritten
                                .insert(String::from_utf8_lossy(prefix).into_owned());
                        }
                    }
                    break;
                }
                Err(_) => {
                    leading_blocked = true;
                    break;
                }
                Ok(_) => {}
            }
        }

        let fs_path = wt.join(OsStr::from_bytes(path));
        if let Some(&idx_entry) = stage0.get(path.as_slice()) {
            let idx_pair = (idx_entry.mode(), *idx_entry.id());
            let matches_old = old_leaf.map(|(m, id)| (m.to_octal(), id)) == Some(idx_pair);
            let matches_new = (new_mode.to_octal(), new_oid) == idx_pair;
            if !matches_old && !matches_new {
                dirty_overwritten.insert(String::from_utf8_lossy(path).into_owned());
                continue;
            }
            if !leading_blocked
                && is_merge_entry_dirty_in_wt(index, idx_entry, &fs_path, file_mode)
            {
                dirty_overwritten.insert(String::from_utf8_lossy(path).into_owned());
            }
        } else if old_leaf.is_some() {
            // Staged deletion on a path modified by the merge.
            dirty_overwritten.insert(String::from_utf8_lossy(path).into_owned());
        } else if leading_blocked
            || (ignorecase && stage0_lower.contains_key(&path.to_ascii_lowercase()))
        {
            // Blocked by a leading symlink/missing dir, or a case-colliding tracked stage-0 entry
            // (`camelcase` -> `CamelCase`); do not follow symlinks or treat as untracked.
            continue;
        } else if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if !meta.is_dir() {
                let is_ign = is_wt_path_ignored(wt, path, false, &base_ignore);
                if !(overwrite_ignore && is_ign) {
                    untracked_overwritten.insert(String::from_utf8_lossy(path).into_owned());
                }
            } else {
                collect_untracked_under_dir(
                    wt,
                    &fs_path,
                    &stage0,
                    if ignorecase { Some(&stage0_lower) } else { None },
                    &base_ignore,
                    overwrite_ignore,
                    &mut untracked_overwritten,
                );
            }
        }
    }

    // Check files deleted in `new_tree` that have local staged or unstaged modifications.
    for (path, &(old_mode, old_oid)) in &old_leaves {
        if new_leaves.contains_key(path) {
            continue;
        }
        if let Some(&idx_entry) = stage0.get(path.as_slice()) {
            if (old_mode.to_octal(), old_oid) != (idx_entry.mode(), *idx_entry.id()) {
                dirty_overwritten.insert(String::from_utf8_lossy(path).into_owned());
                continue;
            }
            let fs_path = wt.join(OsStr::from_bytes(path));
            if is_merge_entry_dirty_in_wt(index, idx_entry, &fs_path, file_mode) {
                dirty_overwritten.insert(String::from_utf8_lossy(path).into_owned());
            }
        }
    }

    if !dirty_overwritten.is_empty() || !untracked_overwritten.is_empty() {
        let mut msg = String::new();
        if !dirty_overwritten.is_empty() {
            msg.push_str(
                "error: Your local changes to the following files would be overwritten by merge:\n",
            );
            for p in &dirty_overwritten {
                msg.push('\t');
                msg.push_str(p);
                msg.push('\n');
            }
            msg.push_str("Please commit your changes or stash them before you merge.\n");
        }
        if !untracked_overwritten.is_empty() {
            msg.push_str(
                "error: The following untracked working tree files would be overwritten by merge:\n",
            );
            for p in &untracked_overwritten {
                msg.push('\t');
                msg.push_str(p);
                msg.push('\n');
            }
            msg.push_str("Please move or remove them before you merge.\n");
        }
        msg.push_str("Aborting");
        let code = if let Some(strat) = strategy_failed {
            msg.push('\n');
            msg.push_str(&format!("Merge with strategy {} failed.", strat));
            2
        } else {
            1
        };
        return Err(CliError::new(code, msg));
    }
    Ok(())
}

fn is_wt_path_ignored(wt: &Path, rel_path: &[u8], is_dir: bool, base: &IgnoreStack) -> bool {
    let mut stack = base.clone();
    let root_gi = wt.join(".gitignore");
    if root_gi.is_file() {
        let _ = stack.add_file(Path::new(""), &root_gi);
    }
    for (i, &b) in rel_path.iter().enumerate() {
        if b == b'/' {
            let anc = &rel_path[..i];
            let gi = wt.join(OsStr::from_bytes(anc)).join(".gitignore");
            if gi.is_file() {
                let _ = stack.add_file(Path::new(OsStr::from_bytes(anc)), &gi);
            }
        }
    }
    stack.check_with_parents(rel_path, is_dir) == MatchResult::Ignored
}

fn is_merge_entry_dirty_in_wt(
    index: &Index,
    idx_entry: &IndexEntry,
    fs_path: &Path,
    file_mode: bool,
) -> bool {
    if idx_entry.flags().skip_worktree() || idx_entry.flags().assume_unchanged() {
        return false;
    }
    let Ok(meta) = fs::symlink_metadata(fs_path) else {
        return false;
    };
    if idx_entry.mode() == 0o160000 {
        return !meta.is_dir();
    }
    if meta.is_dir() {
        return false;
    }
    if meta.file_type().is_symlink() {
        if idx_entry.mode() != 0o120000 {
            return true;
        }
    } else if meta.is_file() {
        if (idx_entry.mode() & 0o170000) != 0o100000 {
            return true;
        }
        if file_mode {
            let disk_mode = if (meta.permissions().mode() & 0o111) != 0 {
                0o100755u32
            } else {
                0o100644u32
            };
            if disk_mode != idx_entry.mode() {
                return true;
            }
        }
    } else {
        return true;
    }
    let st = StatData::from_metadata(&meta);
    let stat_matches = !idx_entry.stat().is_zero()
        && idx_entry.stat().matches(&st)
        && !index.is_entry_racy(idx_entry);
    if stat_matches {
        return false;
    }
    if meta.file_type().is_symlink() {
        fs::read_link(fs_path)
            .map(|t| hash_object(ObjectKind::Blob, t.as_os_str().as_bytes()) != *idx_entry.id())
            .unwrap_or(true)
    } else {
        fs::read(fs_path)
            .map(|bytes| hash_object(ObjectKind::Blob, &bytes) != *idx_entry.id())
            .unwrap_or(true)
    }
}

fn collect_untracked_under_dir(
    wt: &Path,
    dir: &Path,
    stage0: &HashMap<&[u8], &IndexEntry>,
    stage0_lower: Option<&HashMap<Vec<u8>, &IndexEntry>>,
    base_ignore: &IgnoreStack,
    overwrite_ignore: bool,
    out: &mut BTreeSet<String>,
) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.is_dir() {
            if p.file_name().and_then(|n| n.to_str()) == Some(".git") {
                continue;
            }
            collect_untracked_under_dir(
                wt,
                &p,
                stage0,
                stage0_lower,
                base_ignore,
                overwrite_ignore,
                out,
            );
        } else if let Ok(rel) = p.strip_prefix(wt) {
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            let is_tracked = stage0.contains_key(rel_str.as_bytes())
                || stage0_lower
                    .is_some_and(|m| m.contains_key(&rel_str.as_bytes().to_ascii_lowercase()));
            if !is_tracked {
                let is_ign = is_wt_path_ignored(wt, rel_str.as_bytes(), false, base_ignore);
                if !(overwrite_ignore && is_ign) {
                    out.insert(rel_str);
                }
            }
        }
    }
}

// ===========================================================================
// Composable directory-rename seam (`merge.directoryRenames`) & message ordering
// ===========================================================================

/// Which side of a 3-way merge introduced a file affected by a directory rename.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirRenameSide {
    /// Our side (`HEAD` / side 1).
    Ours,
    /// Their side (`MERGE_HEAD` / side 2).
    Theirs,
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
    /// Leaf `(mode, oid)` at `orig_path` in the opposite side's tree, if present.
    pub other_side_leaf: Option<(FileMode, ObjectId)>,
}

/// Pre-merge directory-rename plan adjusting one or both side trees for `rgit_merge_rebase::merge_trees`.
///
/// Serves as the composable plug-in seam for `cmd/merge_dir_rename.rs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirRenamePlan {
    /// Ours tree with any relocated paths moved from `old_dest` to `new_dest`.
    pub adjusted_ours_tree: ObjectId,
    /// Theirs tree with any relocated paths moved from `old_dest` to `new_dest`.
    pub adjusted_theirs_tree: ObjectId,
    /// All applied relocations sorted lexicographically by `new_dest`.
    pub applications: Vec<DirRenameApplication>,
}

/// Detects directory renames on `ours_tree` and `theirs_tree` relative to `base_tree` and
/// returns a [`DirRenamePlan`] relocating files added or renamed into a renamed directory on the
/// opposite side. Returns `Ok(None)` when disabled, inapplicable, or no paths are relocated.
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

    let rcfg = opts.rename_config();
    let (ours_by_src, ours_by_dst) =
        detect_side_renames_with_config(odb, &ours_del, &ours_add, &rcfg)?;
    let (theirs_by_src, theirs_by_dst) =
        detect_side_renames_with_config(odb, &theirs_del, &theirs_add, &rcfg)?;

    let ours_dir_renames = if ours_may_rename_dir {
        infer_dir_renames(odb, ours_tree, &ours_by_src)?
    } else {
        BTreeMap::new()
    };
    let theirs_dir_renames = if theirs_may_rename_dir {
        infer_dir_renames(odb, theirs_tree, &theirs_by_src)?
    } else {
        BTreeMap::new()
    };

    if ours_dir_renames.is_empty() && theirs_dir_renames.is_empty() {
        return Ok(None);
    }

    let theirs_candidates = collect_dir_rename_candidates(
        odb,
        base_tree,
        ours_tree,
        DirRenameSide::Theirs,
        &ours_dir_renames,
        &ours_by_src,
        &theirs_add,
        &theirs_by_dst,
    )?;
    let ours_candidates = collect_dir_rename_candidates(
        odb,
        base_tree,
        theirs_tree,
        DirRenameSide::Ours,
        &theirs_dir_renames,
        &theirs_by_src,
        &ours_add,
        &ours_by_dst,
    )?;

    if theirs_candidates.is_empty() && ours_candidates.is_empty() {
        return Ok(None);
    }

    let (adjusted_ours_tree, mut accepted_ours) =
        apply_relocations_to_tree(odb, ours_tree, ours_candidates)?;
    let (adjusted_theirs_tree, accepted_theirs) =
        apply_relocations_to_tree(odb, theirs_tree, theirs_candidates)?;

    accepted_ours.extend(accepted_theirs);
    if accepted_ours.is_empty() {
        return Ok(None);
    }
    accepted_ours.sort_by(|a, b| a.new_dest.cmp(&b.new_dest));

    Ok(Some(DirRenamePlan {
        adjusted_ours_tree,
        adjusted_theirs_tree,
        applications: accepted_ours,
    }))
}

/// Applies post-merge diagnostics and conflict promotion for a [`DirRenamePlan`].
///
/// - Under [`DirRenameMode::True`], relocated paths remain clean (unless another conflict occurred).
/// - Under [`DirRenameMode::Conflict`], emits `CONFLICT (file location): ...` in path-sorted order
///   and promotes clean stage-0 relocated entries to unmerged conflict stages while keeping
///   already-conflicted or displaced entries intact.
pub fn apply_directory_rename_post_merge(
    plan: &DirRenamePlan,
    opts: &CliMergeOpts,
    result: &mut MergeResult,
) {
    if opts.dir_rename_mode != DirRenameMode::Conflict || plan.applications.is_empty() {
        return;
    }

    let mut emitted_conflict = false;
    for app in &plan.applications {
        let (file_side_label, dir_side_label) = match app.file_side {
            DirRenameSide::Ours => (opts.ours_label.as_str(), opts.theirs_label.as_str()),
            DirRenameSide::Theirs => (opts.theirs_label.as_str(), opts.ours_label.as_str()),
        };
        let old_dest_s = String::from_utf8_lossy(&app.old_dest);
        let new_dest_s = String::from_utf8_lossy(&app.new_dest);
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
        // If it already has conflict stages (e.g., content conflict in `t4301` #7) or was
        // displaced (e.g., D/F `newdir/bar~B^0` in `t4301` #15), leave its index stages intact.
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

    if emitted_conflict {
        result.status = MergeStatus::Conflicts;
        if result.messages.last().map(|s| s.as_str()) != Some(AUTOMATIC_MERGE_FAILED_MSG) {
            result.messages.push(AUTOMATIC_MERGE_FAILED_MSG.to_string());
        }
    }
}

/// Sorts consecutive `CONFLICT (rename/delete): <old> renamed to <dst> ...` runs targeting the
/// same `<dst>` lexicographically by `<old>`, matching upstream `merge-ort.c` (`t4301` #13).
pub(crate) fn sort_adjacent_rename_delete_messages(messages: &mut [String]) {
    let mut i = 0;
    while i < messages.len() {
        let Some((dst_i, _)) = parse_rename_delete_dst_old(&messages[i]) else {
            i += 1;
            continue;
        };
        let dst_owned = dst_i.to_string();
        let mut j = i + 1;
        while j < messages.len() {
            match parse_rename_delete_dst_old(&messages[j]) {
                Some((dst_j, _)) if dst_j == dst_owned => j += 1,
                _ => break,
            }
        }
        if j - i > 1 {
            messages[i..j].sort_by(|a, b| {
                let oa = parse_rename_delete_dst_old(a).map(|(_, o)| o).unwrap_or("");
                let ob = parse_rename_delete_dst_old(b).map(|(_, o)| o).unwrap_or("");
                oa.cmp(ob)
            });
        }
        i = j;
    }
}

fn parse_rename_delete_dst_old(msg: &str) -> Option<(&str, &str)> {
    let rest = msg.strip_prefix("CONFLICT (rename/delete): ")?;
    let (old, after_old) = rest.split_once(" renamed to ")?;
    let (before_del, _) = after_old.rsplit_once(", but deleted in ")?;
    let (dst, _) = before_del.rsplit_once(" in ")?;
    Some((dst, old))
}

fn insert_dir_rename_message(messages: &mut Vec<String>, new_dest: &str, msg: String) {
    let limit = if messages.last().map(|s| s.as_str()) == Some(AUTOMATIC_MERGE_FAILED_MSG) {
        messages.len() - 1
    } else {
        messages.len()
    };
    let mut pos = limit;
    for (idx, existing) in messages[..limit].iter().enumerate() {
        if let Some(p) = message_primary_path(existing) {
            if p.as_bytes() >= new_dest.as_bytes() {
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

fn infer_dir_renames(
    odb: &Odb,
    side_tree: &ObjectId,
    renames_by_src: &HashMap<Vec<u8>, Vec<u8>>,
) -> Result<BTreeMap<Vec<u8>, Vec<u8>>, CliError> {
    let mut counts: BTreeMap<Vec<u8>, BTreeMap<Vec<u8>, usize>> = BTreeMap::new();
    for (src, dst) in renames_by_src {
        let mut s_dir = parent_dir_bytes(src);
        let mut d_dir = parent_dir_bytes(dst);
        loop {
            if s_dir.is_empty() || s_dir == d_dir {
                break;
            }
            *counts
                .entry(s_dir.to_vec())
                .or_default()
                .entry(d_dir.to_vec())
                .or_default() += 1;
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
        if tree_has_dir(odb, side_tree, &src_dir)? {
            continue;
        }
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
        if !tied {
            if let Some((best_dst, _)) = best {
                out.insert(src_dir, best_dst.clone());
            }
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn collect_dir_rename_candidates(
    odb: &Odb,
    base_tree: &ObjectId,
    dir_rename_side_tree: &ObjectId,
    file_side: DirRenameSide,
    dir_renames_on_other: &BTreeMap<Vec<u8>, Vec<u8>>,
    other_renames_by_src: &HashMap<Vec<u8>, Vec<u8>>,
    file_side_added: &[(Vec<u8>, FileMode, ObjectId)],
    file_side_renames_by_dst: &HashMap<Vec<u8>, Vec<u8>>,
) -> Result<Vec<DirRenameApplication>, CliError> {
    if dir_renames_on_other.is_empty() {
        return Ok(Vec::new());
    }
    let mut apps = Vec::new();
    for (old_dest, mode, oid) in file_side_added {
        let orig_path = file_side_renames_by_dst.get(old_dest).cloned();
        if let Some(orig) = &orig_path {
            // If `orig` was also renamed on the opposite side, that's a 1-to-2 rename conflict,
            // not a directory rename relocation.
            if other_renames_by_src.contains_key(orig) {
                continue;
            }
        }

        // Find the deepest ancestor directory matching `dir_renames_on_other`.
        let mut cur = parent_dir_bytes(old_dest);
        let mut matched: Option<(&[u8], &[u8])> = None;
        while !cur.is_empty() {
            if let Some(new_dir) = dir_renames_on_other.get(cur) {
                matched = Some((cur, new_dir.as_slice()));
                break;
            }
            cur = parent_dir_bytes(cur);
        }
        let Some((old_dir, new_dir)) = matched else {
            continue;
        };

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

        let base_leaf = match &orig_path {
            Some(orig) => tree_lookup_leaf(odb, base_tree, orig)?,
            None => None,
        };
        let other_side_leaf = match &orig_path {
            Some(orig) => tree_lookup_leaf(odb, dir_rename_side_tree, orig)?,
            None => None,
        };

        apps.push(DirRenameApplication {
            file_side,
            orig_path,
            old_dest: old_dest.clone(),
            new_dest,
            base_leaf,
            file_side_leaf: (*mode, *oid),
            other_side_leaf,
        });
    }
    Ok(apps)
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
    candidates: Vec<DirRenameApplication>,
) -> Result<(ObjectId, Vec<DirRenameApplication>), CliError> {
    if candidates.is_empty() {
        return Ok((*side_tree, Vec::new()));
    }
    let mut leaves = flatten_tree_leaves(odb, side_tree)?;
    let mut accepted = Vec::new();
    for app in candidates {
        if !leaves.contains_key(&app.old_dest) {
            continue;
        }
        if path_collides_in_leaves(&leaves, &app.new_dest) {
            continue;
        }
        leaves.remove(&app.old_dest);
        leaves.insert(app.new_dest.clone(), app.file_side_leaf);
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

    #[test]
    fn zdiff3_matches_t6427_basic_and_evil() {
        let opts = CliMergeOpts {
            conflict_style: CliConflictStyle::ZDiff3,
            ours_label: "HEAD".to_string(),
            theirs_label: "right^0".to_string(),
            base_label_override: Some("abc1234".to_string()),
            ..CliMergeOpts::default()
        };

        // basic
        let res = merge_blobs_cli(
            b"1\n2\n3\n4\n5\n6\n7\n8\n9\n",
            b"1\n2\n3\n4\nA\nB\nC\nD\nE\n7\n8\n9\n",
            b"1\n2\n3\n4\nA\nX\nC\nY\nE\n7\n8\n9\n",
            &opts,
            None,
            b"basic",
            None,
            0,
        )
        .unwrap();
        assert_eq!(res.conflicts, 1);
        assert_eq!(
            String::from_utf8_lossy(&res.content),
            "1\n2\n3\n4\nA\n<<<<<<< HEAD\nB\nC\nD\n||||||| abc1234\n5\n6\n=======\nX\nC\nY\n>>>>>>> right^0\nE\n7\n8\n9\n"
        );

        // evil
        let res_evil = merge_blobs_cli(
            b"1\n2\n3\n4\n5\n6\n7\n8\n9\n",
            b"1\n2\n3\n4\nX\nA\nB\nC\n7\n8\n9\n",
            b"1\n2\n3\n4\nY\nA\nB\nC\nB\nC\n7\n8\n9\n",
            &opts,
            None,
            b"evil",
            None,
            0,
        )
        .unwrap();
        assert_eq!(res_evil.conflicts, 1);
        assert_eq!(
            String::from_utf8_lossy(&res_evil.content),
            "1\n2\n3\n4\n<<<<<<< HEAD\nX\nA\n||||||| abc1234\n5\n6\n=======\nY\nA\nB\nC\n>>>>>>> right^0\nB\nC\n7\n8\n9\n"
        );
    }

    #[test]
    fn whitespace_strategies_exact_all_space_and_space_at_eol() {
        // IgnoreAllSpace drops their new space in favor of ours (`t6432` #9).
        let opts_all = CliMergeOpts {
            whitespace: WhitespaceStrategy::IgnoreAllSpace,
            ours_label: "HEAD".to_string(),
            theirs_label: "remote".to_string(),
            ..CliMergeOpts::default()
        };
        let base = b"but as concerning justice\nline2\n";
        let ours = b"but as concerning justice\nline2 ours\n";
        let theirs = b"but as con cerning justice\nline2\n";
        let r = merge_blobs_cli(base, ours, theirs, &opts_all, None, b"text.txt", None, 0).unwrap();
        assert_eq!(r.conflicts, 0);
        assert_eq!(
            String::from_utf8_lossy(&r.content),
            "but as concerning justice\nline2 ours\n"
        );

        // IgnoreSpaceAtEol still conflicts on internal whitespace/punctuation differences (`t6432` #11).
        let opts_eol = CliMergeOpts {
            whitespace: WhitespaceStrategy::IgnoreSpaceAtEol,
            ours_label: "HEAD".to_string(),
            theirs_label: "remote".to_string(),
            ..CliMergeOpts::default()
        };
        let b2 = b"is not in his right mind, ought I to give them back to him?  No one\n";
        let o2 = b"is not in his right mind; ought I to give them back to him?  No one\r\n";
        let t2 = b"is not in his right mind, ought I to give them back to him? No one\n";
        let r2 = merge_blobs_cli(b2, o2, t2, &opts_eol, None, b"text.txt", None, 0).unwrap();
        assert_eq!(r2.conflicts, 1);
        assert_eq!(
            String::from_utf8_lossy(&r2.content),
            "<<<<<<< HEAD\nis not in his right mind; ought I to give them back to him?  No one\r\n=======\nis not in his right mind, ought I to give them back to him? No one\n>>>>>>> remote\n"
        );
    }

    #[test]
    fn binary_attr_with_favor_ours_theirs_selects_whole_blob() {
        let mut attrs = AttributeStack::new();
        attrs.add_rules(Path::new(""), "file binary\n");

        let base = b"1\n2\n3\n9\n";
        let ours = b"one\n2\n3\nnine\n";
        let theirs = b"1\n2\n3\nnueve\n";

        let opts_theirs = CliMergeOpts {
            favor: MergeFavor::Theirs,
            ..CliMergeOpts::default()
        };
        let rt = merge_blobs_cli(base, ours, theirs, &opts_theirs, Some(&attrs), b"file", None, 0)
            .unwrap();
        assert_eq!(rt.conflicts, 0);
        assert!(rt.binary);
        assert_eq!(rt.content, theirs);

        let opts_ours = CliMergeOpts {
            favor: MergeFavor::Ours,
            ..CliMergeOpts::default()
        };
        let ro = merge_blobs_cli(base, ours, theirs, &opts_ours, Some(&attrs), b"file", None, 0)
            .unwrap();
        assert_eq!(ro.conflicts, 0);
        assert!(ro.binary);
        assert_eq!(ro.content, ours);
    }

    #[test]
    fn extract_conflict_labels_preserves_renamed_paths_and_empty_base() {
        let renamed = b"1\n<<<<<<< HEAD:content\n7\n||||||| abc1234:content\n\n=======\nsix\n>>>>>>> R^0:renamed\n";
        let ext = extract_conflict_labels(renamed).unwrap();
        assert_eq!(ext.ours_label, "HEAD:content");
        assert_eq!(ext.base_label, "abc1234:content");
        assert_eq!(ext.theirs_label, "R^0:renamed");
        assert_eq!(ext.marker_size, 7);

        let unrelated = b"<<<<<<< HEAD\nA\n|||||||\n=======\nB\n>>>>>>> R^0\n";
        let ext2 = extract_conflict_labels(unrelated).unwrap();
        assert_eq!(ext2.ours_label, "HEAD");
        assert_eq!(ext2.base_label, "");
        assert_eq!(ext2.theirs_label, "R^0");
        assert_eq!(ext2.marker_size, 7);
    }

    #[test]
    fn ensure_merge_worktree_safe_batches_dirty_and_untracked_ff_and_non_ff() {
        let dir = std::env::temp_dir().join(format!(
            "rgit_merge_ort_safe_{}_{}",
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
        fs::create_dir_all(gd.join("refs/tags")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            gd.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n\
             [user]\n\tname = Test User\n\temail = test@example.com\n",
        )
        .unwrap();
        let opts = crate::global::GlobalOpts {
            git_dir: Some(gd),
            work_tree: Some(dir.clone()),
            ..crate::global::GlobalOpts::default()
        };
        let v = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();

        fs::write(dir.join("one"), b"one\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["one"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-q", "-m", "first"])).unwrap(),
            0
        );

        assert_eq!(
            crate::cmd::checkout::cmd_checkout(&opts, &v(&["-q", "-b", "branch"])).unwrap(),
            0
        );
        for name in ["two", "three", "four", "five"] {
            fs::write(dir.join(name), format!("{}\n", name)).unwrap();
        }
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["two", "three", "four", "five"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-q", "-m", "second"])).unwrap(),
            0
        );

        assert_eq!(
            crate::cmd::checkout::cmd_checkout(&opts, &v(&["-q", "main"])).unwrap(),
            0
        );
        for name in ["two", "three", "four", "five"] {
            fs::write(dir.join(name), b"other\n").unwrap();
        }
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["two", "three", "four"])).unwrap(),
            0
        );

        let repo = Repo::open(&opts).unwrap();
        let idx = repo.index().unwrap();
        let head_oid = repo.refs().resolve("HEAD").unwrap().unwrap();
        let branch_oid = repo.refs().resolve("refs/heads/branch").unwrap().unwrap();
        let head_tree = *read_commit(repo.odb(), &head_oid).unwrap().tree();
        let branch_tree = *read_commit(repo.odb(), &branch_oid).unwrap().tree();

        // Fast-forward combined dirty + untracked diagnostic (`t6439` #3).
        let err_ff = ensure_merge_worktree_safe(
            &repo,
            &idx,
            &head_tree,
            &branch_tree,
            true,
            false,
            None,
        )
        .unwrap_err();
        assert_eq!(err_ff.code, 1);
        assert_eq!(
            err_ff.message,
            "error: Your local changes to the following files would be overwritten by merge:\n\
             \tfour\n\
             \tthree\n\
             \ttwo\n\
             Please commit your changes or stash them before you merge.\n\
             error: The following untracked working tree files would be overwritten by merge:\n\
             \tfive\n\
             Please move or remove them before you merge.\n\
             Aborting"
        );

        // Non-FF adds `Merge with strategy ort failed.` (`t6439` #2).
        let err_non_ff = ensure_merge_worktree_safe(
            &repo,
            &idx,
            &head_tree,
            &branch_tree,
            true,
            true,
            Some("ort"),
        )
        .unwrap_err();
        assert_eq!(err_non_ff.code, 2);
        assert!(err_non_ff
            .message
            .ends_with("\nAborting\nMerge with strategy ort failed."));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn upstream_lca_equal_date_and_nested_diff3_virtual_base_folding() {
        let dir = std::env::temp_dir().join(format!(
            "rgit_merge_ort_lca_{}_{}",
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
        fs::create_dir_all(gd.join("refs/tags")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            gd.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n",
        )
        .unwrap();
        let opts = crate::global::GlobalOpts {
            git_dir: Some(gd),
            work_tree: Some(dir.clone()),
            ..crate::global::GlobalOpts::default()
        };
        let repo = Repo::open(&opts).unwrap();
        let odb = repo.odb();

        let mk_commit = |content: &[u8], parents: &[ObjectId], ts: i64, msg: &str| -> ObjectId {
            let blob = odb.write(ObjectKind::Blob, content).unwrap();
            let mut leaves = BTreeMap::new();
            leaves.insert(b"file".to_vec(), (FileMode::Regular, blob));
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
                format!("{}\n", msg),
            );
            odb.write(ObjectKind::Commit, &c.serialize()).unwrap()
        };

        // 3 equal-timestamp LCAs A, B, C under criss-cross F(parents: A, B, C) and G(parents: C, B, A).
        let root = mk_commit(b"base\n", &[], 1_000, "root");
        let a = mk_commit(b"from A\n", &[root], 2_000, "A");
        let b = mk_commit(b"from B\n", &[root], 2_000, "B");
        let c = mk_commit(b"from C\n", &[root], 2_000, "C");
        let f = mk_commit(b"from F\n", &[a, b, c], 3_000, "F");
        let g = mk_commit(b"from G\n", &[c, b, a], 3_000, "G");

        // Upstream `paint_down_to_common` preserves FIFO discovery order `[A, B, C]` on equal dates.
        let lcas = find_merge_bases_upstream(odb, &f, &[g]).unwrap();
        assert_eq!(lcas, vec![a, b, c]);

        // Swapping timestamps reverses LCA ordering (`t6416` #7).
        let b_older = mk_commit(b"from B\n", &[root], 1_500, "B-old");
        let c_newer = mk_commit(b"from C\n", &[root], 2_500, "C-new");
        let f2 = mk_commit(b"from F2\n", &[b_older, c_newer], 3_000, "F2");
        let g2 = mk_commit(b"from G2\n", &[c_newer, b_older], 3_000, "G2");
        let lcas_ts = find_merge_bases_upstream(odb, &f2, &[g2]).unwrap();
        assert_eq!(lcas_ts, vec![c_newer, b_older]);

        // Nested 2-level criss-cross with `diff3` (`t6416` #40): stage-1 carries both 9-char
        // `merged common ancestors` and 11-char `<short(root)>` markers.
        let l1 = mk_commit(b"ctx1\nctx2\nleft\n", &[root], 2_100, "L1");
        let r1 = mk_commit(b"ctx1\nctx2\nright\n", &[root], 2_100, "R1");
        let l2 = mk_commit(b"ctx1\nctx2\nleft\n", &[l1, r1], 2_200, "L2");
        let r2 = mk_commit(b"ctx1\nctx2\nright\n", &[r1, l1], 2_200, "R2");
        let l3 = mk_commit(b"ctx1\nctx2\nleft\n", &[l2, r2], 2_300, "L3");
        let r3 = mk_commit(b"ctx1\nctx2\nright\n", &[r2, l2], 2_300, "R3");

        let cli_opts = CliMergeOpts {
            conflict_style: CliConflictStyle::Diff3,
            ours_label: "HEAD".to_string(),
            theirs_label: "R3^0".to_string(),
            ..CliMergeOpts::default()
        };
        let res = merge_commits_cli(&repo, &l3, &r3, &cli_opts).unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        let s1 = res.index.get(b"file", 1).expect("stage 1 must exist");
        let s1_blob = read_blob_bytes_cli(odb, s1.id()).unwrap();
        let s1_text = String::from_utf8(s1_blob).unwrap();
        let root_short = abbrev_oid(odb, repo.config(), &root, None);
        assert!(
            s1_text.contains("<<<<<<<<< Temporary merge branch 1\n"),
            "missing 9-char virtual marker: {s1_text}"
        );
        assert!(
            s1_text.contains("||||||||| merged common ancestors\n"),
            "missing 9-char diff3 merged common ancestors label: {s1_text}"
        );
        assert!(
            s1_text.contains(&format!("||||||||||| {}\n", root_short)),
            "missing 11-char diff3 root short oid label: {s1_text}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_blob_ignorecase_rename_and_case_preserving_checkout() {
        let dir = std::env::temp_dir().join(format!(
            "rgit_merge_ort_icase_{}_{}",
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
        fs::create_dir_all(gd.join("refs/tags")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            gd.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n\tignorecase = true\n\
             [user]\n\tname = Test User\n\temail = test@example.com\n",
        )
        .unwrap();
        let opts = crate::global::GlobalOpts {
            git_dir: Some(gd),
            work_tree: Some(dir.clone()),
            ..crate::global::GlobalOpts::default()
        };
        let repo = Repo::open(&opts).unwrap();
        let odb = repo.odb();

        let empty_blob = odb.write(ObjectKind::Blob, b"").unwrap();
        let mk_commit = |paths: &[&[u8]], parents: &[ObjectId], ts: i64, msg: &str| -> ObjectId {
            let mut leaves = BTreeMap::new();
            for p in paths {
                leaves.insert(p.to_vec(), (FileMode::Regular, empty_blob));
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
                format!("{}\n", msg),
            );
            odb.write(ObjectKind::Commit, &c.serialize()).unwrap()
        };

        // Base has 0-byte `TestCase`; ours has `TestCase` + 0-byte `foo`; theirs renames `TestCase -> testcase`.
        let base = mk_commit(&[b"TestCase"], &[], 1_000, "base");
        let ours = mk_commit(&[b"TestCase", b"foo"], &[base], 2_000, "ours");
        let theirs = mk_commit(&[b"testcase"], &[base], 2_100, "theirs");

        // Materialize ours into worktree + index before merging theirs.
        let mut idx = Index::new();
        for p in [b"TestCase".as_slice(), b"foo".as_slice()] {
            fs::write(dir.join(OsStr::from_bytes(p)), b"").unwrap();
            idx.insert(IndexEntry::new(
                StatData::default(),
                FileMode::Regular.to_octal(),
                empty_blob,
                0,
                p.to_vec(),
                EntryFlags::default(),
            ));
        }
        idx.write_and_update_mtime(&repo.paths().index_path(), &IndexWriteOptions::default())
            .unwrap();

        let cli_opts = CliMergeOpts {
            ours_label: "HEAD".to_string(),
            theirs_label: "theirs".to_string(),
            ..CliMergeOpts::default()
        };
        let mut res = merge_commits_cli(&repo, &ours, &theirs, &cli_opts).unwrap();
        assert_eq!(res.status, MergeStatus::Clean);
        assert!(res.conflicts.is_empty());
        assert!(res.index.get(b"testcase", 0).is_some());
        assert!(res.index.get(b"foo", 0).is_some());
        assert!(res.index.get(b"TestCase", 0).is_none());

        apply_merge_to_worktree_cli(&repo, &mut res).unwrap();

        // Exact directory entry names on disk must preserve lowercase `testcase` alongside `foo`.
        let mut names: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n != ".git")
            .collect();
        names.sort();
        assert_eq!(names, vec!["foo".to_string(), "testcase".to_string()]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn directory_rename_modes_true_conflict_and_false() {
        let dir = std::env::temp_dir().join(format!(
            "rgit_dir_rename_modes_{}_{}",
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
        let odb = repo.odb();

        let mk_commit = |files: &[(&[u8], &[u8])], parents: &[ObjectId], ts: i64| -> ObjectId {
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
        };

        let bq1 = b"1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n";
        let bq2 = b"1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n";
        let w = b"a\nb\nc\nd\ne\nf\ng\nh\ni\nj\nk\n";

        let base = mk_commit(&[(b"bq", bq1), (b"foo/whatever", w)], &[], 1_000);
        let side_a = mk_commit(&[(b"foo/bq", bq2), (b"foo/whatever", w)], &[base], 2_000);
        let side_b = mk_commit(&[(b"bq", bq1), (b"bar/whatever", w)], &[base], 2_100);

        // DirRenameMode::True -> clean relocation to bar/bq.
        let opts_true = CliMergeOpts {
            dir_rename_mode: DirRenameMode::True,
            ours_label: "A^0".to_string(),
            theirs_label: "B^0".to_string(),
            ..CliMergeOpts::default()
        };
        let r_true = merge_commits_cli(&repo, &side_a, &side_b, &opts_true).unwrap();
        assert_eq!(r_true.status, MergeStatus::Clean);
        assert!(r_true.index.get(b"bar/bq", 0).is_some());
        assert!(r_true.index.get(b"bar/whatever", 0).is_some());
        assert!(r_true.index.get(b"foo/bq", 0).is_none());

        // DirRenameMode::Conflict -> emits CONFLICT (file location) and marks bar/bq unmerged.
        let opts_conflict = CliMergeOpts {
            dir_rename_mode: DirRenameMode::Conflict,
            ours_label: "A^0".to_string(),
            theirs_label: "B^0".to_string(),
            ..CliMergeOpts::default()
        };
        let r_conf = merge_commits_cli(&repo, &side_a, &side_b, &opts_conflict).unwrap();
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
        let r_false = merge_commits_cli(&repo, &side_a, &side_b, &opts_false).unwrap();
        assert_eq!(r_false.status, MergeStatus::Clean);
        assert!(r_false.index.get(b"foo/bq", 0).is_some());
        assert!(r_false.index.get(b"bar/bq", 0).is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn directory_rename_four_stacked_conflict() {
        let dir = std::env::temp_dir().join(format!(
            "rgit_dir_rename_4stacked_{}_{}",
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
        let odb = repo.odb();

        let mk_commit = |files: &[(&[u8], &[u8])], parents: &[ObjectId], ts: i64| -> ObjectId {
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
        };

        let base = mk_commit(
            &[
                (b"foo", b"1\n2\n3\n4\n5\n"),
                (b"olddir/a", b"a\n"),
                (b"olddir/b", b"b\n"),
                (b"olddir/c", b"c\n"),
            ],
            &[],
            1_000,
        );
        let side_a = mk_commit(
            &[
                (b"newdir/a", b"a\n"),
                (b"newdir/b", b"b\n"),
                (b"newdir/c", b"c\n"),
                (b"newdir/bar/file", b""),
            ],
            &[base],
            2_000,
        );
        let side_b = mk_commit(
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
        let res = merge_commits_cli(&repo, &side_a, &side_b, &opts).unwrap();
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

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sort_adjacent_rename_delete_messages_orders_by_old_path() {
        let mut msgs = vec![
            "CONFLICT (rename/delete): foo renamed to baz in A^0, but deleted in B^0.".to_string(),
            "CONFLICT (rename/delete): bar renamed to baz in B^0, but deleted in A^0.".to_string(),
            "Auto-merging baz".to_string(),
            "CONFLICT (add/add): Merge conflict in baz".to_string(),
        ];
        sort_adjacent_rename_delete_messages(&mut msgs);
        assert_eq!(
            msgs[0],
            "CONFLICT (rename/delete): bar renamed to baz in B^0, but deleted in A^0."
        );
        assert_eq!(
            msgs[1],
            "CONFLICT (rename/delete): foo renamed to baz in A^0, but deleted in B^0."
        );
    }

    #[test]
    fn parse_cli_merge_opts_renormalize_and_subtree_precedence() {
        let cfg = Config::parse("[merge]\n\trenormalize = true\n").unwrap();
        let o1 = parse_cli_merge_opts(&cfg, "subtree", &[], false, "HEAD", "side").unwrap();
        assert!(o1.renormalize);
        assert_eq!(o1.subtree, SubtreeOption::Auto);
        assert_eq!(o1.to_merge_options().strategy, "ort");

        let o2 = parse_cli_merge_opts(
            &cfg,
            "ort",
            &[
                "no-renormalize".to_string(),
                "subtree=git-gui2/".to_string(),
            ],
            false,
            "HEAD",
            "side",
        )
        .unwrap();
        assert!(!o2.renormalize);
        assert_eq!(o2.subtree, SubtreeOption::Explicit("git-gui2".to_string()));

        let cfg_off = Config::new();
        let o3 = parse_cli_merge_opts(
            &cfg_off,
            "ort",
            &["renormalize".to_string(), "subtree".to_string()],
            false,
            "HEAD",
            "side",
        )
        .unwrap();
        assert!(o3.renormalize);
        assert_eq!(o3.subtree, SubtreeOption::Auto);

        assert!(parse_cli_merge_opts(
            &cfg_off,
            "ort",
            &["subtree-unknown".to_string()],
            false,
            "HEAD",
            "side",
        )
        .is_err());
    }

    #[test]
    fn eol_renormalize_text_auto_crlf_smudge_and_delete_normalize() {
        let dir = std::env::temp_dir().join(format!(
            "rgit-merge-ort-renorm-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let gd = dir.join(".git");
        fs::create_dir_all(gd.join("objects/pack")).unwrap();
        fs::create_dir_all(gd.join("refs/heads")).unwrap();
        fs::create_dir_all(gd.join("refs/tags")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            gd.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n\tautocrlf = false\n\teol = crlf\n[merge]\n\trenormalize = true\n",
        )
        .unwrap();
        let gopts = crate::global::GlobalOpts {
            git_dir: Some(gd),
            work_tree: Some(dir.clone()),
            ..crate::global::GlobalOpts::default()
        };
        let repo = Repo::open(&gopts).unwrap();
        let odb = repo.odb();

        let mk_commit = |files: &[(&[u8], &[u8])], parents: &[ObjectId], ts: i64| -> ObjectId {
            let mut leaves = BTreeMap::new();
            for &(path, data) in files {
                let blob = odb.write(ObjectKind::Blob, data).unwrap();
                leaves.insert(path.to_vec(), (FileMode::Regular, blob));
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
                "commit\n".to_string(),
            );
            odb.write(ObjectKind::Commit, &c.serialize()).unwrap()
        };

        // `base`: CRLF file without `.gitattributes`.
        let base = mk_commit(&[(b"file", b"first line\r\n")], &[], 1_000);
        // `ours_b`: still CRLF, no `.gitattributes`, added CRLF line.
        let ours_b = mk_commit(&[(b"file", b"first line\r\nsame line\r\n")], &[base], 2_000);
        // `theirs_a`: added `.gitattributes` (`* text=auto`) and normalized to LF + same line.
        let theirs_a = mk_commit(
            &[
                (b".gitattributes", b"* text=auto\n"),
                (b"file", b"first line\nsame line\n"),
            ],
            &[base],
            2_100,
        );

        let merge_opts =
            parse_cli_merge_opts(repo.config(), "ort", &[], false, "HEAD", "a").unwrap();
        let mut res = merge_commits_cli(&repo, &ours_b, &theirs_a, &merge_opts).unwrap();
        assert_eq!(res.status, MergeStatus::Clean);
        let merged_tree = res.tree.unwrap();
        let leaves = flatten_tree_leaves(odb, &merged_tree).unwrap();
        let file_oid = leaves.get(b"file".as_slice()).unwrap().1;
        // ODB stores canonical LF bytes.
        assert_eq!(
            odb.read(&file_oid).unwrap().unwrap().data(),
            b"first line\nsame line\n"
        );
        // Worktree gets smudged to CRLF under `core.eol=crlf` + `* text=auto` (`t6418` #5).
        apply_merge_to_worktree_cli(&repo, &mut res).unwrap();
        assert_eq!(
            fs::read(dir.join("file")).unwrap(),
            b"first line\r\nsame line\r\n"
        );

        // Delete/normalize (`t6418` #10): one side only normalized CRLF->LF, other deleted.
        let norm_only = mk_commit(
            &[
                (b".gitattributes", b"* text=auto\n"),
                (b"file", b"first line\n"),
            ],
            &[base],
            3_000,
        );
        let deleted = mk_commit(&[], &[base], 3_100);
        let del_res = merge_commits_cli(&repo, &norm_only, &deleted, &merge_opts).unwrap();
        assert_eq!(del_res.status, MergeStatus::Clean);
        let del_leaves = flatten_tree_leaves(odb, &del_res.tree.unwrap()).unwrap();
        assert!(!del_leaves.contains_key(b"file".as_slice()));

        // Without `merge.renormalize`, CRLF vs LF conflicts cleanly.
        let no_renorm = parse_cli_merge_opts(
            repo.config(),
            "ort",
            &["no-renormalize".to_string()],
            false,
            "HEAD",
            "a",
        )
        .unwrap();
        let conflict_res = merge_commits_cli(&repo, &ours_b, &theirs_a, &no_renorm).unwrap();
        assert_eq!(conflict_res.status, MergeStatus::Conflicts);

        // Renormalized conflict under `core.eol=crlf` + `* text=auto`:
        // 1) Index stages 1/2/3 preserve original un-renormalized commit blob OIDs.
        // 2) Conflicted worktree file is CRLF-smudged (including conflict markers).
        let base_orig_oid = odb.write(ObjectKind::Blob, b"first line\r\n").unwrap();
        let ours_conflict_oid = odb
            .write(ObjectKind::Blob, b"first line\r\nmain line\r\n")
            .unwrap();
        let theirs_conflict_oid = odb
            .write(ObjectKind::Blob, b"first line\nside line\n")
            .unwrap();
        let ours_c = mk_commit(&[(b"file", b"first line\r\nmain line\r\n")], &[base], 4_000);
        let theirs_c = mk_commit(
            &[
                (b".gitattributes", b"* text=auto\n"),
                (b"file", b"first line\nside line\n"),
            ],
            &[base],
            4_100,
        );
        let renorm_opts = parse_cli_merge_opts(
            repo.config(),
            "ort",
            &["renormalize".to_string()],
            false,
            "HEAD",
            "side",
        )
        .unwrap();
        let mut renorm_conflict =
            merge_commits_cli(&repo, &ours_c, &theirs_c, &renorm_opts).unwrap();
        assert_eq!(renorm_conflict.status, MergeStatus::Conflicts);
        assert_eq!(
            renorm_conflict.index.get(b"file", 1).map(|e| *e.id()),
            Some(base_orig_oid)
        );
        assert_eq!(
            renorm_conflict.index.get(b"file", 2).map(|e| *e.id()),
            Some(ours_conflict_oid)
        );
        assert_eq!(
            renorm_conflict.index.get(b"file", 3).map(|e| *e.id()),
            Some(theirs_conflict_oid)
        );
        apply_merge_to_worktree_cli(&repo, &mut renorm_conflict).unwrap();
        assert_eq!(
            fs::read(dir.join("file")).unwrap(),
            b"first line\r\n<<<<<<< HEAD\r\nmain line\r\n=======\r\nside line\r\n>>>>>>> side\r\n"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn subtree_unrelated_histories_with_subtree_only_ours_conflicts_cleanly() {
        let dir = std::env::temp_dir().join(format!(
            "rgit-merge-ort-subtree-empty-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let gd = dir.join(".git");
        fs::create_dir_all(gd.join("objects/pack")).unwrap();
        fs::create_dir_all(gd.join("refs/heads")).unwrap();
        fs::create_dir_all(gd.join("refs/tags")).unwrap();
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
        let odb = repo.odb();

        let mk_commit = |files: &[(&[u8], &[u8])], ts: i64| -> ObjectId {
            let mut leaves = BTreeMap::new();
            for &(path, data) in files {
                let blob = odb.write(ObjectKind::Blob, data).unwrap();
                leaves.insert(path.to_vec(), (FileMode::Regular, blob));
            }
            let tree = write_tree_from_leaves(odb, &leaves).unwrap();
            let sig = rgit_object::Signature::new(
                "Test",
                "test@example.com",
                rgit_object::Timestamp::new(ts, 0),
            );
            let c = rgit_object::Commit::new(
                tree,
                Vec::new(),
                sig.clone(),
                sig,
                Vec::new(),
                "commit\n".to_string(),
            );
            odb.write(ObjectKind::Commit, &c.serialize()).unwrap()
        };

        let main_c = mk_commit(&[(b"sub/foo.txt", b"v1\n")], 1_000);
        let side_c = mk_commit(&[(b"foo.txt", b"v2\n")], 2_000);

        for (strat, xopts) in [
            ("subtree", Vec::new()),
            ("ort", vec!["subtree=sub".to_string()]),
        ] {
            let opts =
                parse_cli_merge_opts(repo.config(), strat, &xopts, true, "HEAD", "side").unwrap();
            let res = merge_commits_cli(&repo, &main_c, &side_c, &opts).unwrap();
            assert_eq!(res.status, MergeStatus::Conflicts);
            assert!(res.index.get(b"sub/foo.txt", 1).is_none());
            assert!(res.index.get(b"sub/foo.txt", 2).is_some());
            assert!(res.index.get(b"sub/foo.txt", 3).is_some());
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn binary_file_with_union_attribute_fails_with_warning() {
        let dir = std::env::temp_dir().join(format!(
            "rgit_merge_ort_bin_union_{}_{}",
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
        fs::create_dir_all(gd.join("refs/tags")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/bin-side\n").unwrap();
        fs::write(gd.join("config"), "[core]\n\trepositoryformatversion = 0\n").unwrap();

        let gopts = crate::global::GlobalOpts {
            git_dir: Some(gd),
            work_tree: Some(dir.clone()),
            ..crate::global::GlobalOpts::default()
        };
        let repo = Repo::open(&gopts).unwrap();
        let odb = repo.odb();

        let mk_commit = |files: &[(&[u8], &[u8])], parents: &[ObjectId], ts: i64| -> ObjectId {
            let mut leaves = BTreeMap::new();
            for &(path, data) in files {
                let blob = odb.write(ObjectKind::Blob, data).unwrap();
                leaves.insert(path.to_vec(), (FileMode::Regular, blob));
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
                "commit\n".to_string(),
            );
            odb.write(ObjectKind::Commit, &c.serialize()).unwrap()
        };

        let base = mk_commit(
            &[
                (b".gitattributes", b"bin.txt merge=union\n"),
                (b"bin.txt", b"base\0"),
            ],
            &[],
            1_000,
        );
        let bin_main = mk_commit(
            &[
                (b".gitattributes", b"bin.txt merge=union\n"),
                (b"bin.txt", b"one\0"),
            ],
            &[base],
            2_000,
        );
        let bin_side = mk_commit(
            &[
                (b".gitattributes", b"bin.txt merge=union\n"),
                (b"bin.txt", b"two\0"),
            ],
            &[base],
            2_100,
        );

        let opts =
            parse_cli_merge_opts(repo.config(), "ort", &[], false, "HEAD", "bin-main").unwrap();
        let res = merge_commits_cli(&repo, &bin_side, &bin_main, &opts).unwrap();
        assert_eq!(res.status, MergeStatus::Conflicts);
        assert!(res.messages.iter().any(|m| {
            m == "warning: Cannot merge binary files: bin.txt (HEAD vs. bin-main)"
        }));

        let _ = fs::remove_dir_all(&dir);
    }
}
