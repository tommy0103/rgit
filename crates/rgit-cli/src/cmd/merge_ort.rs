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

use crate::cli_util::{abbrev_oid, core_ignorecase, CliError};
use crate::cmd::merge::{flatten_tree_leaves, read_commit, write_tree_from_leaves};
use crate::repo::Repo;
use rgit_index_worktree::{EntryFlags, Index, IndexEntry, StatData};
use rgit_merge_rebase::conflict::{
    format_add_add_conflict, format_binary_warning, format_content_conflict,
    AUTOMATIC_MERGE_FAILED_MSG, DEFAULT_CONFLICT_MARKER_SIZE,
};
use rgit_merge_rebase::{
    find_merge_bases, merge_blobs, merge_commits, merge_trees, resolve_blob_merge_attrs,
    BlobMergeAttrs, BlobMergeOptions, BlobMergeResult, ConflictKind, ConflictPath, ConflictStyle,
    MergeDriver, MergeFavor, MergeOptions, MergeResult, MergeStatus,
};
use rgit_object::{hash_object, FileMode, ObjectId, ObjectKind};
use rgit_odb_pack::Odb;
use rgit_refs_config::{AttributeStack, Config, IgnoreStack, MatchResult};
use rgit_revwalk_diff::DiffAlgorithm;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::OsStr;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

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
    /// Directory rename detection policy (`merge.directoryRenames`).
    pub dir_rename_mode: DirRenameMode,
    /// Underlying diff algorithm (`-Xpatience`, `-Xdiff-algorithm=...`).
    pub diff_algorithm: DiffAlgorithm,
    /// Base conflict marker width (default `7`).
    pub marker_size: usize,
    /// Honor `.gitattributes` merge drivers and `conflict-marker-size`.
    pub attribute_drivers: bool,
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
            rename_threshold: 50,
            dir_rename_mode: DirRenameMode::Conflict,
            diff_algorithm: DiffAlgorithm::Myers,
            marker_size: DEFAULT_CONFLICT_MARKER_SIZE,
            attribute_drivers: true,
            ours_label: "ours".to_string(),
            theirs_label: "theirs".to_string(),
            base_label_override: None,
        }
    }
}

impl CliMergeOpts {
    /// Converts into `rgit_merge_rebase::MergeOptions` for the underlying `ort` merge engine.
    ///
    /// Note: `ignore_whitespace` is only enabled for `IgnoreSpaceChange` because the library
    /// maps `ignore_whitespace: true` exclusively to `ignore_space_change`. Exact handling for
    /// `IgnoreAllSpace`, `IgnoreSpaceAtEol`, and `IgnoreCrAtEol` runs in `post_process_merge_result`.
    pub fn to_merge_options(&self) -> MergeOptions {
        MergeOptions {
            diff3: matches!(
                self.conflict_style,
                CliConflictStyle::Diff3 | CliConflictStyle::ZDiff3
            ),
            marker_size: self.marker_size,
            detect_renames: self.detect_renames,
            rename_threshold: self.rename_threshold,
            allow_unrelated: self.allow_unrelated,
            strategy: self.strategy.clone(),
            favor_ours: self.favor == MergeFavor::Ours,
            favor_theirs: self.favor == MergeFavor::Theirs,
            ignore_whitespace: self.whitespace == WhitespaceStrategy::IgnoreSpaceChange,
            attribute_drivers: self.attribute_drivers,
            ours_label: self.ours_label.clone(),
            theirs_label: self.theirs_label.clone(),
        }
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
    let mut opts = CliMergeOpts {
        strategy: strategy.to_string(),
        allow_unrelated,
        conflict_style: CliConflictStyle::from_config(config),
        dir_rename_mode: DirRenameMode::from_config(config),
        ours_label: ours_label.to_string(),
        theirs_label: theirs_label.to_string(),
        ..CliMergeOpts::default()
    };

    if let Some(ren) = config
        .get("merge.renames")
        .or_else(|| config.get("diff.renames"))
    {
        let lower = ren.trim().to_ascii_lowercase();
        if matches!(lower.as_str(), "false" | "no" | "off" | "0") {
            opts.detect_renames = false;
        } else if matches!(
            lower.as_str(),
            "true" | "yes" | "on" | "1" | "copies" | "copy"
        ) {
            opts.detect_renames = true;
        }
    }

    for opt in strategy_opts {
        match opt.as_str() {
            "ours" => opts.favor = MergeFavor::Ours,
            "theirs" => opts.favor = MergeFavor::Theirs,
            "ignore-space-change" => opts.whitespace = WhitespaceStrategy::IgnoreSpaceChange,
            "ignore-all-space" => opts.whitespace = WhitespaceStrategy::IgnoreAllSpace,
            "ignore-space-at-eol" => opts.whitespace = WhitespaceStrategy::IgnoreSpaceAtEol,
            "ignore-cr-at-eol" => opts.whitespace = WhitespaceStrategy::IgnoreCrAtEol,
            "no-renames" => opts.detect_renames = false,
            "find-renames" => {
                opts.detect_renames = true;
                opts.rename_threshold = 50;
            }
            "patience" => opts.diff_algorithm = DiffAlgorithm::Patience,
            "renormalize" | "no-renormalize" => {}
            s if s.starts_with("find-renames=") => {
                let pct = s["find-renames=".len()..].trim_end_matches('%');
                let n = pct
                    .parse::<u8>()
                    .map_err(|_| CliError::fatal(format!("invalid rename threshold '{}'", s)))?;
                opts.detect_renames = true;
                opts.rename_threshold = n.min(100);
            }
            s if s.starts_with("rename-threshold=") => {
                let pct = s["rename-threshold=".len()..].trim_end_matches('%');
                let n = pct
                    .parse::<u8>()
                    .map_err(|_| CliError::fatal(format!("invalid rename threshold '{}'", s)))?;
                opts.detect_renames = true;
                opts.rename_threshold = n.min(100);
            }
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
            s if s.starts_with("subtree") => {}
            other => {
                return Err(CliError::fatal(format!(
                    "Unknown option for merge-ort: -X{}",
                    other
                )));
            }
        }
    }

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

/// Merges two commits via `rgit_merge_rebase::merge_commits`, then applies CLI-layer
/// post-processing for `zdiff3`, `"empty tree"` / custom base labels, exact whitespace
/// strategies, and layered worktree/info `.gitattributes`.
pub fn merge_commits_cli(
    repo: &Repo,
    ours_commit: &ObjectId,
    theirs_commit: &ObjectId,
    opts: &CliMergeOpts,
) -> Result<MergeResult, CliError> {
    let bases = find_merge_bases(repo.odb(), ours_commit, theirs_commit)?;
    let mut result = merge_commits(repo.odb(), ours_commit, theirs_commit, &opts.to_merge_options())?;

    if matches!(
        result.status,
        MergeStatus::UpToDate | MergeStatus::FastForward | MergeStatus::Unrelated
    ) || result.tree.is_none()
    {
        return Ok(result);
    }

    let ours_tree = *read_commit(repo.odb(), ours_commit)?.tree();
    let theirs_tree = *read_commit(repo.odb(), theirs_commit)?.tree();

    let (stage0_base_tree, default_base_label) = match bases.len() {
        0 => (Stage0Base::Empty, "empty tree".to_string()),
        1 => {
            let bt = *read_commit(repo.odb(), &bases[0])?.tree();
            let short = abbrev_oid(repo.odb(), repo.config(), &bases[0], None);
            (Stage0Base::Tree(bt), short)
        }
        _ => (
            Stage0Base::VirtualUnavailable,
            "merged common ancestors".to_string(),
        ),
    };

    post_process_merge_result(
        repo,
        stage0_base_tree,
        &ours_tree,
        &theirs_tree,
        &default_base_label,
        opts,
        &mut result,
    )?;

    Ok(result)
}

/// Merges two trees against an optional explicit base tree via `rgit_merge_rebase::merge_trees`,
/// then applies CLI-layer post-processing for `zdiff3`, `"empty tree"` / custom base labels,
/// exact whitespace strategies, and layered worktree/info `.gitattributes`.
pub fn merge_trees_cli(
    repo: &Repo,
    base_tree: Option<&ObjectId>,
    ours_tree: &ObjectId,
    theirs_tree: &ObjectId,
    opts: &CliMergeOpts,
) -> Result<MergeResult, CliError> {
    let mut result = merge_trees(
        repo.odb(),
        base_tree,
        ours_tree,
        theirs_tree,
        &opts.to_merge_options(),
    )?;

    if matches!(
        result.status,
        MergeStatus::UpToDate | MergeStatus::FastForward | MergeStatus::Unrelated
    ) || result.tree.is_none()
    {
        return Ok(result);
    }

    let (stage0_base, default_base_label) = match base_tree {
        Some(bt) => (
            Stage0Base::Tree(*bt),
            abbrev_oid(repo.odb(), repo.config(), bt, None),
        ),
        None => (Stage0Base::Empty, "empty tree".to_string()),
    };

    post_process_merge_result(
        repo,
        stage0_base,
        ours_tree,
        theirs_tree,
        &default_base_label,
        opts,
        &mut result,
    )?;

    Ok(result)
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
    opts: &CliMergeOpts,
    result: &mut MergeResult,
) -> Result<(), CliError> {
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
            && (opts.base_label_override.is_some() || default_base_label == "empty tree"));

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
            if !default_base_label.is_empty()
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
            if ext.base_label.is_empty() {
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
}
