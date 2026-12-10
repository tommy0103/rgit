//! Three-way blob merge engine, `.gitattributes` merge-driver resolution, conflict
//! representation, and upstream Git 2.39.5 conflict message formatters.

use crate::error::Result;
use rgit_object::ObjectId;
use rgit_refs_config::{AttributeStack, AttributeValue};
use rgit_revwalk_diff::{diff_blobs, is_binary_blob, DiffAlgorithm, DiffOptions, Hunk};

/// Default number of conflict marker characters (`<<<<<<<`, `|||||||`, `=======`, `>>>>>>>`).
pub const DEFAULT_CONFLICT_MARKER_SIZE: usize = 7;

/// Standard Git summary line emitted whenever any conflict occurs during a merge.
pub const AUTOMATIC_MERGE_FAILED_MSG: &str =
    "Automatic merge failed; fix conflicts and then commit the result.";

/// Why a path conflicted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConflictKind {
    /// Both sides changed the same region differently.
    Content,
    /// Both sides added the same path with different content.
    AddAdd,
    /// One side modified a path the other side deleted.
    ModifyDelete,
    /// Both sides renamed the same path differently.
    RenameRename,
    /// One side renamed a path the other side deleted.
    RenameDelete,
    /// A path became a directory on one side and a file on the other.
    DirectoryFile,
    /// Symlink/file or gitlink/file type change.
    TypeChange,
    /// Submodule gitlink changed on both sides.
    Submodule,
}

/// One conflicted path, ready to be written into the index as stages 1/2/3.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConflictPath {
    /// Repository-relative path.
    pub path: Vec<u8>,
    /// Why it conflicted.
    pub kind: ConflictKind,
    /// Base blob id (stage 1), when applicable.
    pub base: Option<rgit_object::ObjectId>,
    /// Ours blob id (stage 2), when applicable.
    pub ours: Option<rgit_object::ObjectId>,
    /// Theirs blob id (stage 3), when applicable.
    pub theirs: Option<rgit_object::ObjectId>,
    /// Base mode (stage 1).
    pub base_mode: Option<u32>,
    /// Ours mode (stage 2).
    pub ours_mode: Option<u32>,
    /// Theirs mode (stage 3).
    pub theirs_mode: Option<u32>,
    /// Human-readable description, as printed by upstream.
    pub message: String,
}

impl ConflictPath {
    /// Constructs a new [`ConflictPath`] with no stages populated yet.
    pub fn new(path: impl Into<Vec<u8>>, kind: ConflictKind, message: impl Into<String>) -> Self {
        ConflictPath {
            path: path.into(),
            kind,
            base: None,
            ours: None,
            theirs: None,
            base_mode: None,
            ours_mode: None,
            theirs_mode: None,
            message: message.into(),
        }
    }

    /// Populates stage 1 (base) oid and mode.
    pub fn with_base(mut self, oid: Option<ObjectId>, mode: Option<u32>) -> Self {
        self.base = oid;
        self.base_mode = mode;
        self
    }

    /// Populates stage 2 (ours) oid and mode.
    pub fn with_ours(mut self, oid: Option<ObjectId>, mode: Option<u32>) -> Self {
        self.ours = oid;
        self.ours_mode = mode;
        self
    }

    /// Populates stage 3 (theirs) oid and mode.
    pub fn with_theirs(mut self, oid: Option<ObjectId>, mode: Option<u32>) -> Self {
        self.theirs = oid;
        self.theirs_mode = mode;
        self
    }

    /// Returns a lossy UTF-8 display string for `self.path`.
    pub fn path_display(&self) -> String {
        String::from_utf8_lossy(&self.path).into_owned()
    }

    /// Constructs a `content` conflict with standard upstream wording.
    pub fn content(
        path: impl Into<Vec<u8>>,
        base: Option<(ObjectId, u32)>,
        ours: Option<(ObjectId, u32)>,
        theirs: Option<(ObjectId, u32)>,
    ) -> Self {
        let path_vec = path.into();
        let msg = format_content_conflict(&path_vec);
        Self::new(path_vec, ConflictKind::Content, msg)
            .with_base(base.map(|(id, _)| id), base.map(|(_, m)| m))
            .with_ours(ours.map(|(id, _)| id), ours.map(|(_, m)| m))
            .with_theirs(theirs.map(|(id, _)| id), theirs.map(|(_, m)| m))
    }

    /// Constructs an `add/add` conflict (stages 2 and 3, no stage 1).
    pub fn add_add(
        path: impl Into<Vec<u8>>,
        ours: (ObjectId, u32),
        theirs: (ObjectId, u32),
    ) -> Self {
        let path_vec = path.into();
        let msg = format_add_add_conflict(&path_vec);
        Self::new(path_vec, ConflictKind::AddAdd, msg)
            .with_ours(Some(ours.0), Some(ours.1))
            .with_theirs(Some(theirs.0), Some(theirs.1))
    }

    /// Constructs a `modify/delete` conflict.
    pub fn modify_delete(
        path: impl Into<Vec<u8>>,
        base: (ObjectId, u32),
        ours: Option<(ObjectId, u32)>,
        theirs: Option<(ObjectId, u32)>,
        deleted_in: &str,
        modified_in: &str,
    ) -> Self {
        let path_vec = path.into();
        let msg = format_modify_delete_conflict(&path_vec, deleted_in, modified_in);
        Self::new(path_vec, ConflictKind::ModifyDelete, msg)
            .with_base(Some(base.0), Some(base.1))
            .with_ours(ours.map(|(id, _)| id), ours.map(|(_, m)| m))
            .with_theirs(theirs.map(|(id, _)| id), theirs.map(|(_, m)| m))
    }

    /// Constructs a `rename/delete` conflict (recorded at `new_path`).
    pub fn rename_delete(
        old_path: &[u8],
        new_path: impl Into<Vec<u8>>,
        base: (ObjectId, u32),
        ours: Option<(ObjectId, u32)>,
        theirs: Option<(ObjectId, u32)>,
        renamed_in: &str,
        deleted_in: &str,
    ) -> Self {
        let new_vec = new_path.into();
        let msg = format_rename_delete_conflict(old_path, &new_vec, renamed_in, deleted_in);
        Self::new(new_vec, ConflictKind::RenameDelete, msg)
            .with_base(Some(base.0), Some(base.1))
            .with_ours(ours.map(|(id, _)| id), ours.map(|(_, m)| m))
            .with_theirs(theirs.map(|(id, _)| id), theirs.map(|(_, m)| m))
    }

    /// Constructs a `rename/rename` (1-to-2) conflict.
    #[allow(clippy::too_many_arguments)]
    pub fn rename_rename_1to2(
        base_path: impl Into<Vec<u8>>,
        ours_path: &[u8],
        theirs_path: &[u8],
        base: (ObjectId, u32),
        ours: (ObjectId, u32),
        theirs: (ObjectId, u32),
        ours_label: &str,
        theirs_label: &str,
    ) -> Self {
        let base_vec = base_path.into();
        let msg = format_rename_rename_1to2_conflict(
            &base_vec,
            ours_path,
            ours_label,
            theirs_path,
            theirs_label,
        );
        Self::new(base_vec, ConflictKind::RenameRename, msg)
            .with_base(Some(base.0), Some(base.1))
            .with_ours(Some(ours.0), Some(ours.1))
            .with_theirs(Some(theirs.0), Some(theirs.1))
    }

    /// Constructs a `rename/rename` (2-to-1) conflict.
    #[allow(clippy::too_many_arguments)]
    pub fn rename_rename_2to1(
        ours_base_path: &[u8],
        theirs_base_path: &[u8],
        target_path: impl Into<Vec<u8>>,
        ours: (ObjectId, u32),
        theirs: (ObjectId, u32),
        ours_label: &str,
        theirs_label: &str,
    ) -> Self {
        let target_vec = target_path.into();
        let msg = format_rename_rename_2to1_conflict(
            ours_base_path,
            theirs_base_path,
            &target_vec,
            ours_label,
            theirs_label,
        );
        Self::new(target_vec, ConflictKind::RenameRename, msg)
            .with_ours(Some(ours.0), Some(ours.1))
            .with_theirs(Some(theirs.0), Some(theirs.1))
    }

    /// Constructs a `file/directory` conflict (recording the displaced path).
    pub fn file_directory(
        original_path: &[u8],
        displaced_path: impl Into<Vec<u8>>,
        base: Option<(ObjectId, u32)>,
        ours: Option<(ObjectId, u32)>,
        theirs: Option<(ObjectId, u32)>,
        file_branch: &str,
    ) -> Self {
        let disp_vec = displaced_path.into();
        let msg = format_file_directory_conflict(original_path, file_branch, &disp_vec);
        Self::new(disp_vec, ConflictKind::DirectoryFile, msg)
            .with_base(base.map(|(id, _)| id), base.map(|(_, m)| m))
            .with_ours(ours.map(|(id, _)| id), ours.map(|(_, m)| m))
            .with_theirs(theirs.map(|(id, _)| id), theirs.map(|(_, m)| m))
    }

    /// Constructs a `distinct types` conflict (file vs symlink, gitlink vs file, etc.).
    pub fn type_change(
        path: impl Into<Vec<u8>>,
        base: Option<(ObjectId, u32)>,
        ours: Option<(ObjectId, u32)>,
        theirs: Option<(ObjectId, u32)>,
    ) -> Self {
        let path_vec = path.into();
        let msg = format_distinct_types_conflict(&path_vec);
        Self::new(path_vec, ConflictKind::TypeChange, msg)
            .with_base(base.map(|(id, _)| id), base.map(|(_, m)| m))
            .with_ours(ours.map(|(id, _)| id), ours.map(|(_, m)| m))
            .with_theirs(theirs.map(|(id, _)| id), theirs.map(|(_, m)| m))
    }

    /// Constructs a `submodule` (`160000` gitlink) conflict.
    pub fn submodule(
        path: impl Into<Vec<u8>>,
        base: Option<ObjectId>,
        ours: Option<ObjectId>,
        theirs: Option<ObjectId>,
    ) -> Self {
        let path_vec = path.into();
        let msg = format_submodule_conflict(&path_vec);
        let mode = rgit_object::FileMode::Gitlink.to_octal();
        Self::new(path_vec, ConflictKind::Submodule, msg)
            .with_base(base, base.map(|_| mode))
            .with_ours(ours, ours.map(|_| mode))
            .with_theirs(theirs, theirs.map(|_| mode))
    }
}

// ---------------------------------------------------------------------------
// Upstream Git 2.39.5 conflict & merge message formatters
// ---------------------------------------------------------------------------

#[inline]
fn path_str(path: &[u8]) -> std::borrow::Cow<'_, str> {
    String::from_utf8_lossy(path)
}

/// Formats `Auto-merging <path>`.
pub fn format_auto_merging(path: &[u8]) -> String {
    format!("Auto-merging {}", path_str(path))
}

/// Formats `warning: Cannot merge binary files: <path> (<ours_label> vs. <theirs_label>)`.
pub fn format_binary_warning(path: &[u8], ours_label: &str, theirs_label: &str) -> String {
    format!(
        "warning: Cannot merge binary files: {} ({} vs. {})",
        path_str(path),
        ours_label,
        theirs_label
    )
}

/// Formats `CONFLICT (content): Merge conflict in <path>`.
pub fn format_content_conflict(path: &[u8]) -> String {
    format!("CONFLICT (content): Merge conflict in {}", path_str(path))
}

/// Formats `CONFLICT (add/add): Merge conflict in <path>`.
pub fn format_add_add_conflict(path: &[u8]) -> String {
    format!("CONFLICT (add/add): Merge conflict in {}", path_str(path))
}

/// Formats `CONFLICT (modify/delete): <path> deleted in <deleted_in> and modified in <modified_in>.  Version <modified_in> of <path> left in tree.`
///
/// Note the exact double space before `Version` matching upstream Git 2.39.5.
pub fn format_modify_delete_conflict(path: &[u8], deleted_in: &str, modified_in: &str) -> String {
    let p = path_str(path);
    format!(
        "CONFLICT (modify/delete): {} deleted in {} and modified in {}.  Version {} of {} left in tree.",
        p, deleted_in, modified_in, modified_in, p
    )
}

/// Formats `CONFLICT (rename/delete): <old> renamed to <new> in <renamed_in>, but deleted in <deleted_in>.`
pub fn format_rename_delete_conflict(
    old_path: &[u8],
    new_path: &[u8],
    renamed_in: &str,
    deleted_in: &str,
) -> String {
    format!(
        "CONFLICT (rename/delete): {} renamed to {} in {}, but deleted in {}.",
        path_str(old_path),
        path_str(new_path),
        renamed_in,
        deleted_in
    )
}

/// Formats `CONFLICT (rename/rename): <base> renamed to <ours> in <ours_label> and to <theirs> in <theirs_label>.`
pub fn format_rename_rename_1to2_conflict(
    base_path: &[u8],
    ours_path: &[u8],
    ours_label: &str,
    theirs_path: &[u8],
    theirs_label: &str,
) -> String {
    format!(
        "CONFLICT (rename/rename): {} renamed to {} in {} and to {} in {}.",
        path_str(base_path),
        path_str(ours_path),
        ours_label,
        path_str(theirs_path),
        theirs_label
    )
}

/// Formats `CONFLICT (rename/rename): <ours_base> renamed to <target> in <ours_label>, and <theirs_base> renamed to <target> in <theirs_label>.`
pub fn format_rename_rename_2to1_conflict(
    ours_base_path: &[u8],
    theirs_base_path: &[u8],
    target_path: &[u8],
    ours_label: &str,
    theirs_label: &str,
) -> String {
    let target = path_str(target_path);
    format!(
        "CONFLICT (rename/rename): {} renamed to {} in {}, and {} renamed to {} in {}.",
        path_str(ours_base_path),
        target,
        ours_label,
        path_str(theirs_base_path),
        target,
        theirs_label
    )
}

/// Formats `CONFLICT (file/directory): directory in the way of <path> from <file_branch>; moving it to <displaced> instead.`
pub fn format_file_directory_conflict(
    path: &[u8],
    file_branch: &str,
    displaced_path: &[u8],
) -> String {
    format!(
        "CONFLICT (file/directory): directory in the way of {} from {}; moving it to {} instead.",
        path_str(path),
        file_branch,
        path_str(displaced_path)
    )
}

/// Formats `CONFLICT (distinct types): <path> had different types on each side; renamed one of them so each can be recorded somewhere.`
pub fn format_distinct_types_conflict(path: &[u8]) -> String {
    format!(
        "CONFLICT (distinct types): {} had different types on each side; renamed one of them so each can be recorded somewhere.",
        path_str(path)
    )
}

/// Formats `CONFLICT (submodule): Merge conflict in <path>`.
pub fn format_submodule_conflict(path: &[u8]) -> String {
    format!(
        "CONFLICT (submodule): Merge conflict in {}",
        path_str(path)
    )
}

/// Returns `Automatic merge failed; fix conflicts and then commit the result.`.
pub fn format_automatic_merge_failed() -> String {
    AUTOMATIC_MERGE_FAILED_MSG.to_string()
}

/// Sanitizes a branch/ref label for use in a displaced D/F or distinct-types filename
/// (`<path>~<label>`), replacing `/` with `_`.
pub fn sanitize_branch_label(label: &str) -> String {
    label.replace('/', "_")
}

/// Computes the displaced path `<path>~<sanitized_branch>` (appending `_<n>` when `collision_index`
/// is `Some(n)`).
pub fn displaced_path(path: &[u8], branch_label: &str, collision_index: Option<usize>) -> Vec<u8> {
    let sanitized = sanitize_branch_label(branch_label);
    let mut out = Vec::with_capacity(path.len() + 1 + sanitized.len() + 8);
    out.extend_from_slice(path);
    out.push(b'~');
    out.extend_from_slice(sanitized.as_bytes());
    if let Some(n) = collision_index {
        out.push(b'_');
        out.extend_from_slice(n.to_string().as_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// 3-way blob merge types & .gitattributes resolution
// ---------------------------------------------------------------------------

/// Conflict marker presentation style (`merge.conflictStyle`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ConflictStyle {
    /// Standard 2-way markers (`<<<<<<<` / `=======` / `>>>>>>>`) with zealous conflict shrinking.
    #[default]
    Merge,
    /// 3-way markers including full base (`<<<<<<<` / `|||||||` / `=======` / `>>>>>>>`).
    Diff3,
    /// Zealous diff3: shrinks common ours/theirs prefix & suffix out of the conflict hunk while
    /// preserving the full original base lines inside `|||||||`.
    ZDiff3,
}

/// How to automatically resolve conflicting hunks (`-Xours`, `-Xtheirs`, `union`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MergeFavor {
    /// Emit conflict markers on overlapping changes.
    #[default]
    None,
    /// Prefer ours on conflicts (`-Xours`).
    Ours,
    /// Prefer theirs on conflicts (`-Xtheirs`).
    Theirs,
    /// Include both ours and theirs lines on conflicts without markers (`merge=union`).
    Union,
}

/// Built-in low-level blob merge driver selected from `.gitattributes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MergeDriver {
    /// Standard 3-way line-based text merge (with NUL-byte binary sniffing).
    #[default]
    Text,
    /// Treat as binary regardless of content (`merge=binary`, `-merge`, `binary`).
    Binary,
    /// Line-based 3-way merge that resolves conflicts by keeping both sides (`merge=union`).
    Union,
    /// Always keep ours cleanly (`merge=ours`).
    Ours,
}

/// Resolved `.gitattributes` merge settings for a single path.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct BlobMergeAttrs {
    /// Effective in-process merge driver for this path.
    ///
    /// Custom driver names (`merge=<name>`) collapse to [`MergeDriver::Text`]; the raw name is
    /// preserved in [`Self::custom_driver`] so the CLI can execute a configured
    /// `merge.<name>.driver` instead of silently using the text merge.
    pub driver: MergeDriver,
    /// Custom `conflict-marker-size=<n>` if explicitly configured and valid (> 0).
    pub marker_size: Option<usize>,
    /// Raw value of the `merge` attribute when it is a concrete driver name.
    ///
    /// This includes the built-in names (`binary`, `union`, `ours`, `text`) because repository
    /// config may override `union`/`ours` with an external `merge.<name>.driver`. It is `None`
    /// for an unset attribute (`merge`/`-merge`) and for the `binary` macro fallback.
    pub custom_driver: Option<String>,
}

/// Resolves `.gitattributes` merge driver and `conflict-marker-size` for `path`.
///
/// Precedence matches upstream `gitattributes(5)` / `ll-merge.c`:
/// - `merge` attribute:
///   - `Unset` (`-merge`, including expansion of the built-in `binary` macro) -> [`MergeDriver::Binary`]
///   - `Value("binary")` -> [`MergeDriver::Binary`]
///   - `Value("union")` -> [`MergeDriver::Union`]
///   - `Value("ours")` -> [`MergeDriver::Ours`]
///   - `Value("text")` or `Set` -> [`MergeDriver::Text`]
/// - If `merge` is `Unspecified`, fall back to `binary`: `Set` -> [`MergeDriver::Binary`].
/// - `conflict-marker-size=<n>`: positive integer parsed into `marker_size`.
/// - Any concrete `merge=<name>` is also preserved verbatim in [`BlobMergeAttrs::custom_driver`]
///   so the CLI can resolve `merge.<name>.driver` without parsing `.gitattributes` again.
pub fn resolve_blob_merge_attrs(attrs: &AttributeStack, path: &[u8]) -> BlobMergeAttrs {
    let (driver, custom_driver) = match attrs.get(path, "merge") {
        AttributeValue::Unset => (MergeDriver::Binary, None),
        AttributeValue::Value(v) => {
            let driver = match v.as_str() {
                "binary" => MergeDriver::Binary,
                "union" => MergeDriver::Union,
                "ours" => MergeDriver::Ours,
                "text" => MergeDriver::Text,
                _ => MergeDriver::Text,
            };
            (driver, Some(v))
        }
        AttributeValue::Set => (MergeDriver::Text, None),
        AttributeValue::Unspecified => match attrs.get(path, "binary") {
            AttributeValue::Set => (MergeDriver::Binary, None),
            _ => (MergeDriver::Text, None),
        },
    };

    let marker_size = match attrs.get(path, "conflict-marker-size") {
        AttributeValue::Value(v) => v.trim().parse::<usize>().ok().filter(|&n| n > 0),
        _ => None,
    };

    BlobMergeAttrs {
        driver,
        marker_size,
        custom_driver,
    }
}

/// Configuration for [`merge_blobs`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlobMergeOptions {
    /// Marker style (`merge`, `diff3`, `zdiff3`).
    pub style: ConflictStyle,
    /// Automatic conflict resolution favor (`-Xours`, `-Xtheirs`, `union`).
    pub favor: MergeFavor,
    /// Effective merge driver (`text`, `binary`, `union`, `ours`).
    pub driver: MergeDriver,
    /// Number of conflict marker characters (default `7`; `0` falls back to `7`).
    pub marker_size: usize,
    /// Label printed after `<<<<<<<` (empty omits the trailing space and label).
    pub ours_label: String,
    /// Label printed after `|||||||` in `diff3`/`zdiff3` styles.
    pub base_label: String,
    /// Label printed after `>>>>>>>`.
    pub theirs_label: String,
    /// Ignore changes in amount of whitespace (`-Xignore-space-change`).
    pub ignore_space_change: bool,
    /// Ignore all whitespace (`-Xignore-all-space`).
    pub ignore_all_space: bool,
    /// Ignore whitespace at end of line (`-Xignore-space-at-eol`).
    pub ignore_space_at_eol: bool,
    /// Underlying diff algorithm (default `Myers`, matching Git's xdiff).
    pub algorithm: DiffAlgorithm,
}

impl Default for BlobMergeOptions {
    fn default() -> Self {
        BlobMergeOptions {
            style: ConflictStyle::Merge,
            favor: MergeFavor::None,
            driver: MergeDriver::Text,
            marker_size: DEFAULT_CONFLICT_MARKER_SIZE,
            ours_label: String::new(),
            base_label: String::new(),
            theirs_label: String::new(),
            ignore_space_change: false,
            ignore_all_space: false,
            ignore_space_at_eol: false,
            algorithm: DiffAlgorithm::Myers,
        }
    }
}

impl BlobMergeOptions {
    /// Applies `.gitattributes` merge settings onto this options struct.
    pub fn with_attrs(mut self, attrs: BlobMergeAttrs) -> Self {
        self.driver = attrs.driver;
        if let Some(size) = attrs.marker_size {
            self.marker_size = size;
        }
        self
    }

    /// Sets the `ours`, `base`, and `theirs` conflict marker labels.
    pub fn with_labels(
        mut self,
        ours: impl Into<String>,
        base: impl Into<String>,
        theirs: impl Into<String>,
    ) -> Self {
        self.ours_label = ours.into();
        self.base_label = base.into();
        self.theirs_label = theirs.into();
        self
    }

    #[inline]
    fn effective_marker_size(&self) -> usize {
        if self.marker_size == 0 {
            DEFAULT_CONFLICT_MARKER_SIZE
        } else {
            self.marker_size
        }
    }

    #[inline]
    fn effective_favor(&self) -> MergeFavor {
        match self.driver {
            MergeDriver::Union => MergeFavor::Union,
            _ => self.favor,
        }
    }
}

/// Output of [`merge_blobs`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlobMergeResult {
    /// Merged byte content (containing conflict markers when `conflicts > 0` for text files,
    /// or the kept side for binary files).
    pub content: Vec<u8>,
    /// Number of unresolved conflict hunks (`0` means clean merge).
    pub conflicts: usize,
    /// `true` when the merge followed the binary path (due to NUL bytes or `MergeDriver::Binary`).
    pub binary: bool,
}

impl BlobMergeResult {
    /// Returns `true` when the merge completed with zero conflicts.
    pub fn is_clean(&self) -> bool {
        self.conflicts == 0
    }
}

// ---------------------------------------------------------------------------
// Internal line slicing, whitespace normalization, and xdl_merge alignment
// ---------------------------------------------------------------------------

/// A single raw line slice retaining its original trailing `\n` (when present).
#[derive(Clone, Copy, Debug)]
struct RawLine<'a> {
    raw: &'a [u8],
}

fn split_raw_lines(data: &[u8]) -> Vec<RawLine<'_>> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut start = 0;
    for (i, &b) in data.iter().enumerate() {
        if b == b'\n' {
            lines.push(RawLine {
                raw: &data[start..=i],
            });
            start = i + 1;
        }
    }
    if start < data.len() {
        lines.push(RawLine {
            raw: &data[start..],
        });
    }
    lines
}

#[inline]
fn is_xdl_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

/// Compares two raw lines for equality under the configured whitespace-ignore flags,
/// matching Git's `xdl_recmatch`.
fn lines_equal(a: RawLine<'_>, b: RawLine<'_>, options: &BlobMergeOptions) -> bool {
    if a.raw == b.raw {
        return true;
    }
    if options.ignore_all_space {
        let mut ia = a.raw.iter().copied().filter(|&c| !is_xdl_space(c));
        let mut ib = b.raw.iter().copied().filter(|&c| !is_xdl_space(c));
        loop {
            match (ia.next(), ib.next()) {
                (Some(x), Some(y)) if x == y => continue,
                (None, None) => return true,
                _ => return false,
            }
        }
    } else if options.ignore_space_change {
        canonical_space_change(a.raw) == canonical_space_change(b.raw)
    } else if options.ignore_space_at_eol {
        strip_eol_space(a.raw) == strip_eol_space(b.raw)
    } else {
        false
    }
}

fn slices_equal(a: &[RawLine<'_>], b: &[RawLine<'_>], options: &BlobMergeOptions) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(&la, &lb)| lines_equal(la, lb, options))
}

fn canonical_space_change(bytes: &[u8]) -> Vec<u8> {
    let mut key = Vec::with_capacity(bytes.len());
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
            key.push(bytes[i]);
            i += 1;
        }
    }
    key
}

fn strip_eol_space(bytes: &[u8]) -> &[u8] {
    let mut end = bytes.len();
    while end > 0 && is_xdl_space(bytes[end - 1]) {
        end -= 1;
    }
    &bytes[..end]
}

/// Builds a 1-to-1 line-count-preserving buffer with trailing EOL whitespace stripped and
/// normalized `\n` terminators so `diff_blobs` can evaluate `ignore_space_at_eol`.
fn normalize_for_eol_diff(lines: &[RawLine<'_>]) -> Vec<u8> {
    let total: usize = lines.iter().map(|l| l.raw.len() + 1).sum();
    let mut out = Vec::with_capacity(total);
    for l in lines {
        out.extend_from_slice(strip_eol_space(l.raw));
        out.push(b'\n');
    }
    out
}

/// One 0-based edit hunk mapping `base[base_start..base_end]` to `side[side_start..side_end]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Edit {
    base_start: usize,
    base_end: usize,
    side_start: usize,
    side_end: usize,
}

fn hunks_to_edits(hunks: &[Hunk]) -> Vec<Edit> {
    hunks
        .iter()
        .map(|h| {
            let base_start = if h.old_count == 0 {
                h.old_start
            } else {
                h.old_start - 1
            };
            let side_start = if h.new_count == 0 {
                h.new_start
            } else {
                h.new_start - 1
            };
            Edit {
                base_start,
                base_end: base_start + h.old_count,
                side_start,
                side_end: side_start + h.new_count,
            }
        })
        .collect()
}

fn compute_side_edits(
    base: &[u8],
    side: &[u8],
    base_lines: &[RawLine<'_>],
    side_lines: &[RawLine<'_>],
    options: &BlobMergeOptions,
) -> Result<Vec<Edit>> {
    if base == side {
        return Ok(Vec::new());
    }

    let mut diff_opts = DiffOptions {
        algorithm: options.algorithm,
        context: 0,
        text: true,
        ignore_all_space: options.ignore_all_space,
        ignore_space_change: options.ignore_space_change,
        ..DiffOptions::default()
    };

    let hunks = if options.ignore_space_at_eol
        && !options.ignore_all_space
        && !options.ignore_space_change
    {
        diff_opts.ignore_all_space = false;
        diff_opts.ignore_space_change = false;
        let norm_base = normalize_for_eol_diff(base_lines);
        let norm_side = normalize_for_eol_diff(side_lines);
        diff_blobs(&norm_base, &norm_side, &diff_opts)?
    } else {
        diff_blobs(base, side, &diff_opts)?
    };

    Ok(hunks_to_edits(&hunks))
}

/// Returns `true` when at least one line in `slice` contains an ASCII alphanumeric byte
/// (matching Git's `lines_contain_alnum` in `xdiff/xmerge.c`).
fn lines_contain_alnum(slice: &[RawLine<'_>]) -> bool {
    slice
        .iter()
        .any(|line| line.raw.iter().any(|b| b.is_ascii_alphanumeric()))
}

/// Emits a slice of raw lines verbatim into `out`.
#[inline]
fn emit_lines(out: &mut Vec<u8>, lines: &[RawLine<'_>]) {
    for l in lines {
        out.extend_from_slice(l.raw);
    }
}

/// Ensures `out` ends with `\n` if non-empty (so the next conflict marker starts at column 0).
#[inline]
fn ensure_newline_before_marker(out: &mut Vec<u8>) {
    if let Some(&last) = out.last() {
        if last != b'\n' {
            out.push(b'\n');
        }
    }
}

/// Emits one marker line: `<marker_char * size>` followed by ` <label>\n` if `label` is non-empty,
/// or `\n` if `label` is empty.
fn emit_marker_line(out: &mut Vec<u8>, ch: u8, size: usize, label: &str) {
    out.reserve(size + label.len() + 2);
    for _ in 0..size {
        out.push(ch);
    }
    if !label.is_empty() {
        out.push(b' ');
        out.extend_from_slice(label.as_bytes());
    }
    out.push(b'\n');
}

/// Emits one conflict hunk (after any zealous shrinking/splitting) into `out`.
fn emit_conflict_block(
    out: &mut Vec<u8>,
    base_slice: &[RawLine<'_>],
    ours_slice: &[RawLine<'_>],
    theirs_slice: &[RawLine<'_>],
    options: &BlobMergeOptions,
    favor: MergeFavor,
) -> usize {
    match favor {
        MergeFavor::Ours => {
            emit_lines(out, ours_slice);
            return 0;
        }
        MergeFavor::Theirs => {
            emit_lines(out, theirs_slice);
            return 0;
        }
        MergeFavor::Union => {
            emit_lines(out, ours_slice);
            if !ours_slice.is_empty() {
                ensure_newline_before_marker(out);
            }
            emit_lines(out, theirs_slice);
            return 0;
        }
        MergeFavor::None => {}
    }

    let size = options.effective_marker_size();
    ensure_newline_before_marker(out);
    emit_marker_line(out, b'<', size, &options.ours_label);
    emit_lines(out, ours_slice);
    ensure_newline_before_marker(out);

    if matches!(options.style, ConflictStyle::Diff3 | ConflictStyle::ZDiff3) {
        emit_marker_line(out, b'|', size, &options.base_label);
        emit_lines(out, base_slice);
        ensure_newline_before_marker(out);
    }

    emit_marker_line(out, b'=', size, "");
    emit_lines(out, theirs_slice);
    ensure_newline_before_marker(out);
    emit_marker_line(out, b'>', size, &options.theirs_label);
    1
}

/// Computes `(prefix_len, suffix_len)` of lines shared by BOTH `ours` and `theirs` without
/// overlapping (`prefix_len + suffix_len <= min(ours.len(), theirs.len())`).
fn common_prefix_suffix(
    ours: &[RawLine<'_>],
    theirs: &[RawLine<'_>],
    options: &BlobMergeOptions,
) -> (usize, usize) {
    let min_len = ours.len().min(theirs.len());
    let mut prefix = 0;
    while prefix < min_len && lines_equal(ours[prefix], theirs[prefix], options) {
        prefix += 1;
    }
    let mut suffix = 0;
    while prefix + suffix < min_len
        && lines_equal(
            ours[ours.len() - 1 - suffix],
            theirs[theirs.len() - 1 - suffix],
            options,
        )
    {
        suffix += 1;
    }
    (prefix, suffix)
}

/// A contiguous region in the 3-way merge stream, partitioning `base`, `ours`, and `theirs`.
#[derive(Clone, Copy, Debug)]
enum MergeRegion {
    /// A cleanly resolved region.
    Clean {
        base_start: usize,
        base_end: usize,
        ours_start: usize,
        ours_end: usize,
        theirs_start: usize,
        theirs_end: usize,
        /// `true` emits `ours[ours_start..ours_end]`; `false` emits `theirs[theirs_start..theirs_end]`.
        use_ours: bool,
        /// `true` when both sides match here (unchanged or convergent); only `both_match` regions
        /// may be absorbed between two adjacent conflicts by `simplify_non_conflicts`.
        both_match: bool,
    },
    /// An unresolved conflict region covering `base[base_start..base_end]`,
    /// `ours[ours_start..ours_end]`, and `theirs[theirs_start..theirs_end]`.
    Conflict {
        base_start: usize,
        base_end: usize,
        ours_start: usize,
        ours_end: usize,
        theirs_start: usize,
        theirs_end: usize,
    },
}

/// Pass 2: refines each `Conflict` region according to `options.style`:
/// - `Diff3`: unchanged.
/// - `ZDiff3`: shrinks common ours/theirs prefix & suffix out while preserving full `base`.
/// - `Merge`: diffs `ours` vs `theirs` inside each conflict (`xdl_refine_conflicts`) so common
///   prefix, interior, and suffix lines become `Clean { both_match: true }` regions.
fn refine_regions(
    regions: Vec<MergeRegion>,
    ours_lines: &[RawLine<'_>],
    theirs_lines: &[RawLine<'_>],
    options: &BlobMergeOptions,
) -> Result<Vec<MergeRegion>> {
    if options.style == ConflictStyle::Diff3 {
        return Ok(regions);
    }

    let mut refined = Vec::with_capacity(regions.len());
    for reg in regions {
        let MergeRegion::Conflict {
            base_start,
            base_end,
            ours_start,
            ours_end,
            theirs_start,
            theirs_end,
        } = reg
        else {
            refined.push(reg);
            continue;
        };

        let ours_slice = &ours_lines[ours_start..ours_end];
        let theirs_slice = &theirs_lines[theirs_start..theirs_end];

        if options.style == ConflictStyle::ZDiff3 {
            let (prefix, suffix) = common_prefix_suffix(ours_slice, theirs_slice, options);
            if prefix > 0 {
                refined.push(MergeRegion::Clean {
                    base_start,
                    base_end: base_start,
                    ours_start,
                    ours_end: ours_start + prefix,
                    theirs_start,
                    theirs_end: theirs_start + prefix,
                    use_ours: true,
                    both_match: true,
                });
            }
            refined.push(MergeRegion::Conflict {
                base_start,
                base_end,
                ours_start: ours_start + prefix,
                ours_end: ours_end - suffix,
                theirs_start: theirs_start + prefix,
                theirs_end: theirs_end - suffix,
            });
            if suffix > 0 {
                refined.push(MergeRegion::Clean {
                    base_start: base_end,
                    base_end,
                    ours_start: ours_end - suffix,
                    ours_end,
                    theirs_start: theirs_end - suffix,
                    theirs_end,
                    use_ours: true,
                    both_match: true,
                });
            }
            continue;
        }

        // Standard `ConflictStyle::Merge`: diff `ours_slice` vs `theirs_slice` (`context: 0`)
        // to split into alternating matching (`Clean { both_match: true }`) and differing
        // (`Conflict`) sub-regions.
        let ours_buf = concat_raw_lines(ours_slice);
        let theirs_buf = concat_raw_lines(theirs_slice);
        let sub_edits = compute_side_edits(&ours_buf, &theirs_buf, ours_slice, theirs_slice, options)?;

        if sub_edits.is_empty() {
            refined.push(MergeRegion::Clean {
                base_start,
                base_end,
                ours_start,
                ours_end,
                theirs_start,
                theirs_end,
                use_ours: true,
                both_match: true,
            });
            continue;
        }

        let mut cur_o = 0usize;
        let mut cur_t = 0usize;
        for e in sub_edits {
            if e.base_start > cur_o {
                let common = e.base_start - cur_o;
                refined.push(MergeRegion::Clean {
                    base_start,
                    base_end: base_start,
                    ours_start: ours_start + cur_o,
                    ours_end: ours_start + cur_o + common,
                    theirs_start: theirs_start + cur_t,
                    theirs_end: theirs_start + cur_t + common,
                    use_ours: true,
                    both_match: true,
                });
            }
            refined.push(MergeRegion::Conflict {
                base_start,
                base_end,
                ours_start: ours_start + e.base_start,
                ours_end: ours_start + e.base_end,
                theirs_start: theirs_start + e.side_start,
                theirs_end: theirs_start + e.side_end,
            });
            cur_o = e.base_end;
            cur_t = e.side_end;
        }
        if cur_o < ours_slice.len() {
            let tail = ours_slice.len() - cur_o;
            refined.push(MergeRegion::Clean {
                base_start: base_end,
                base_end,
                ours_start: ours_start + cur_o,
                ours_end: ours_start + cur_o + tail,
                theirs_start: theirs_start + cur_t,
                theirs_end: theirs_start + cur_t + tail,
                use_ours: true,
                both_match: true,
            });
        }
    }

    Ok(refined)
}

/// Pass 3 (`ConflictStyle::Merge` only): mirrors Git's `xdl_simplify_non_conflicts`.
///
/// Adjacent `Clean { both_match: true }` regions are first coalesced, and any `Clean { both_match: true }`
/// region strictly between two `Conflict` regions is absorbed into a single combined `Conflict`
/// when it has fewer than 4 lines OR contains no ASCII alphanumeric characters.
fn simplify_non_conflicts(
    regions: Vec<MergeRegion>,
    ours_lines: &[RawLine<'_>],
) -> Vec<MergeRegion> {
    // First coalesce consecutive `Clean { both_match: true }` spans.
    let mut coalesced: Vec<MergeRegion> = Vec::with_capacity(regions.len());
    for reg in regions {
        if let (
            Some(MergeRegion::Clean {
                base_end: prev_be,
                ours_end: prev_oe,
                theirs_end: prev_te,
                both_match: true,
                ..
            }),
            MergeRegion::Clean {
                base_end,
                ours_end,
                theirs_end,
                both_match: true,
                ..
            },
        ) = (coalesced.last_mut(), reg)
        {
            *prev_be = base_end;
            *prev_oe = ours_end;
            *prev_te = theirs_end;
        } else {
            coalesced.push(reg);
        }
    }

    // Absorb trivial matching spans between consecutive conflicts.
    let mut out: Vec<MergeRegion> = Vec::with_capacity(coalesced.len());
    let mut i = 0;
    while i < coalesced.len() {
        let cur = coalesced[i];
        if let MergeRegion::Conflict {
            base_end: cur_be,
            ours_end: cur_oe,
            theirs_end: cur_te,
            ..
        } = cur
        {
            // Check if the previous two entries in `out` are `[Conflict, Clean(both_match)]`
            // where the middle clean span should be absorbed.
            let should_absorb = if out.len() >= 2 {
                match (out[out.len() - 2], out[out.len() - 1]) {
                    (
                        MergeRegion::Conflict { .. },
                        MergeRegion::Clean {
                            ours_start: mo_s,
                            ours_end: mo_e,
                            both_match: true,
                            ..
                        },
                    ) => {
                        let span_len = mo_e - mo_s;
                        span_len < 4 || !lines_contain_alnum(&ours_lines[mo_s..mo_e])
                    }
                    _ => false,
                }
            } else {
                false
            };

            if should_absorb {
                out.pop(); // drop absorbed middle Clean
                if let Some(MergeRegion::Conflict {
                    base_end,
                    ours_end,
                    theirs_end,
                    ..
                }) = out.last_mut()
                {
                    *base_end = cur_be;
                    *ours_end = cur_oe;
                    *theirs_end = cur_te;
                }
                i += 1;
                continue;
            }

            // Also merge directly adjacent conflicts (if any).
            if let Some(MergeRegion::Conflict {
                base_end,
                ours_end,
                theirs_end,
                ..
            }) = out.last_mut()
            {
                *base_end = cur_be;
                *ours_end = cur_oe;
                *theirs_end = cur_te;
                i += 1;
                continue;
            }
        }
        out.push(cur);
        i += 1;
    }

    out
}

fn concat_raw_lines(lines: &[RawLine<'_>]) -> Vec<u8> {
    let total: usize = lines.iter().map(|l| l.raw.len()).sum();
    let mut out = Vec::with_capacity(total);
    for l in lines {
        out.extend_from_slice(l.raw);
    }
    out
}

/// Performs a 3-way blob merge of `ours` and `theirs` against common ancestor `base`.
///
/// Mirrors Git 2.39.5's `ll_merge` / `xdl_merge`:
/// - Handles `MergeDriver::Ours`, `MergeDriver::Binary`, `MergeDriver::Union`, and
///   `MergeDriver::Text`.
/// - Detects binary payloads via `rgit_revwalk_diff::is_binary_blob` (NUL in first 8000 bytes).
/// - Aligns `base -> ours` and `base -> theirs` via `rgit_revwalk_diff::diff_blobs` (`context: 0`).
/// - Cleanly merges disjoint edits and identical/convergent edits.
/// - Emits byte-exact `Merge`, `Diff3`, and `ZDiff3` conflict markers with configurable
///   `marker_size` and labels.
/// - Preserves missing trailing newlines on clean merges and ensures markers always begin on
///   column 0 on conflicted merges.
/// - Supports `-Xours`, `-Xtheirs`, `union`, and whitespace-ignore flags (`ignore_space_change`,
///   `ignore_all_space`, `ignore_space_at_eol`).
pub fn merge_blobs(
    base: &[u8],
    ours: &[u8],
    theirs: &[u8],
    options: &BlobMergeOptions,
) -> Result<BlobMergeResult> {
    // `merge=ours` driver keeps ours cleanly unconditionally.
    if options.driver == MergeDriver::Ours {
        return Ok(BlobMergeResult {
            content: ours.to_vec(),
            conflicts: 0,
            binary: false,
        });
    }

    // Binary check: explicit `merge=binary` / `-merge` / `binary`, OR NUL byte in any input.
    let is_binary = options.driver == MergeDriver::Binary
        || is_binary_blob(base)
        || is_binary_blob(ours)
        || is_binary_blob(theirs);

    if is_binary {
        if ours == theirs || base == theirs {
            return Ok(BlobMergeResult {
                content: ours.to_vec(),
                conflicts: 0,
                binary: true,
            });
        }
        if base == ours {
            return Ok(BlobMergeResult {
                content: theirs.to_vec(),
                conflicts: 0,
                binary: true,
            });
        }
        return match options.favor {
            MergeFavor::Ours => Ok(BlobMergeResult {
                content: ours.to_vec(),
                conflicts: 0,
                binary: true,
            }),
            MergeFavor::Theirs => Ok(BlobMergeResult {
                content: theirs.to_vec(),
                conflicts: 0,
                binary: true,
            }),
            MergeFavor::None | MergeFavor::Union => Ok(BlobMergeResult {
                content: ours.to_vec(),
                conflicts: 1,
                binary: true,
            }),
        };
    }

    // Fast paths for byte-identical inputs.
    if ours == theirs || base == theirs {
        return Ok(BlobMergeResult {
            content: ours.to_vec(),
            conflicts: 0,
            binary: false,
        });
    }
    if base == ours {
        return Ok(BlobMergeResult {
            content: theirs.to_vec(),
            conflicts: 0,
            binary: false,
        });
    }

    let base_lines = split_raw_lines(base);
    let ours_lines = split_raw_lines(ours);
    let theirs_lines = split_raw_lines(theirs);

    let edits_ours = compute_side_edits(base, ours, &base_lines, &ours_lines, options)?;
    let edits_theirs = compute_side_edits(base, theirs, &base_lines, &theirs_lines, options)?;

    // Mirror Git's `xdl_merge` early-outs when one side has no non-ignored edits from base.
    if edits_ours.is_empty() {
        return Ok(BlobMergeResult {
            content: theirs.to_vec(),
            conflicts: 0,
            binary: false,
        });
    }
    if edits_theirs.is_empty() {
        return Ok(BlobMergeResult {
            content: ours.to_vec(),
            conflicts: 0,
            binary: false,
        });
    }

    // Pass 1: align `edits_ours` and `edits_theirs` into contiguous `MergeRegion`s.
    let mut regions: Vec<MergeRegion> =
        Vec::with_capacity((edits_ours.len() + edits_theirs.len()) * 2 + 1);

    let mut cur_b = 0usize;
    let mut cur_o = 0usize;
    let mut cur_t = 0usize;
    let mut oi = 0usize;
    let mut ti = 0usize;

    while oi < edits_ours.len() || ti < edits_theirs.len() {
        let pick_ours = match (edits_ours.get(oi), edits_theirs.get(ti)) {
            (Some(eo), Some(et)) => eo.base_start <= et.base_start,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => unreachable!(),
        };

        let mut b_start = if pick_ours {
            edits_ours[oi].base_start
        } else {
            edits_theirs[ti].base_start
        };
        let mut b_end = if pick_ours {
            edits_ours[oi].base_end
        } else {
            edits_theirs[ti].base_end
        };

        let oi_start = oi;
        let ti_start = ti;
        if pick_ours {
            oi += 1;
        } else {
            ti += 1;
        }

        // Expand region to absorb overlapping or touching (`next.base_start <= b_end`) edits.
        loop {
            let mut extended = false;
            while oi < edits_ours.len() && edits_ours[oi].base_start <= b_end {
                if edits_ours[oi].base_end > b_end {
                    b_end = edits_ours[oi].base_end;
                }
                if edits_ours[oi].base_start < b_start {
                    b_start = edits_ours[oi].base_start;
                }
                oi += 1;
                extended = true;
            }
            while ti < edits_theirs.len() && edits_theirs[ti].base_start <= b_end {
                if edits_theirs[ti].base_end > b_end {
                    b_end = edits_theirs[ti].base_end;
                }
                if edits_theirs[ti].base_start < b_start {
                    b_start = edits_theirs[ti].base_start;
                }
                ti += 1;
                extended = true;
            }
            if !extended {
                break;
            }
        }

        // Unchanged span strictly before `b_start`.
        let unchanged = b_start - cur_b;
        if unchanged > 0 {
            regions.push(MergeRegion::Clean {
                base_start: cur_b,
                base_end: b_start,
                ours_start: cur_o,
                ours_end: cur_o + unchanged,
                theirs_start: cur_t,
                theirs_end: cur_t + unchanged,
                use_ours: true,
                both_match: true,
            });
            cur_o += unchanged;
            cur_t += unchanged;
        }

        let has_ours = oi > oi_start;
        let has_theirs = ti > ti_start;

        let o_start = cur_o;
        let o_end = if has_ours {
            let last = edits_ours[oi - 1];
            last.side_end + (b_end - last.base_end)
        } else {
            o_start + (b_end - b_start)
        };

        let t_start = cur_t;
        let t_end = if has_theirs {
            let last = edits_theirs[ti - 1];
            last.side_end + (b_end - last.base_end)
        } else {
            t_start + (b_end - b_start)
        };

        match (has_ours, has_theirs) {
            (true, false) => regions.push(MergeRegion::Clean {
                base_start: b_start,
                base_end: b_end,
                ours_start: o_start,
                ours_end: o_end,
                theirs_start: t_start,
                theirs_end: t_end,
                use_ours: true,
                both_match: false,
            }),
            (false, true) => regions.push(MergeRegion::Clean {
                base_start: b_start,
                base_end: b_end,
                ours_start: o_start,
                ours_end: o_end,
                theirs_start: t_start,
                theirs_end: t_end,
                use_ours: false,
                both_match: false,
            }),
            (true, true) => {
                if slices_equal(
                    &ours_lines[o_start..o_end],
                    &theirs_lines[t_start..t_end],
                    options,
                ) {
                    regions.push(MergeRegion::Clean {
                        base_start: b_start,
                        base_end: b_end,
                        ours_start: o_start,
                        ours_end: o_end,
                        theirs_start: t_start,
                        theirs_end: t_end,
                        use_ours: true,
                        both_match: true,
                    });
                } else {
                    regions.push(MergeRegion::Conflict {
                        base_start: b_start,
                        base_end: b_end,
                        ours_start: o_start,
                        ours_end: o_end,
                        theirs_start: t_start,
                        theirs_end: t_end,
                    });
                }
            }
            (false, false) => unreachable!(),
        }

        cur_b = b_end;
        cur_o = o_end;
        cur_t = t_end;
    }

    // Trailing unchanged lines.
    if cur_o < ours_lines.len() {
        regions.push(MergeRegion::Clean {
            base_start: cur_b,
            base_end: base_lines.len(),
            ours_start: cur_o,
            ours_end: ours_lines.len(),
            theirs_start: cur_t,
            theirs_end: theirs_lines.len(),
            use_ours: true,
            both_match: true,
        });
    }

    // Pass 2: refine conflict regions (`ZDiff3` prefix/suffix shrinking; `Merge` zealous diff).
    let mut regions = refine_regions(regions, &ours_lines, &theirs_lines, options)?;

    // Pass 3: coalesce closely spaced conflicts (`ConflictStyle::Merge` only).
    if options.style == ConflictStyle::Merge {
        regions = simplify_non_conflicts(regions, &ours_lines);
    }

    // Pass 4: materialize output bytes and count unresolved conflict blocks.
    let favor = options.effective_favor();
    let mut out = Vec::with_capacity(ours.len().max(theirs.len()) + 64);
    let mut total_conflicts = 0usize;

    for reg in regions {
        match reg {
            MergeRegion::Clean {
                ours_start,
                ours_end,
                theirs_start,
                theirs_end,
                use_ours,
                ..
            } => {
                if use_ours {
                    emit_lines(&mut out, &ours_lines[ours_start..ours_end]);
                } else {
                    emit_lines(&mut out, &theirs_lines[theirs_start..theirs_end]);
                }
            }
            MergeRegion::Conflict {
                base_start,
                base_end,
                ours_start,
                ours_end,
                theirs_start,
                theirs_end,
            } => {
                total_conflicts += emit_conflict_block(
                    &mut out,
                    &base_lines[base_start..base_end],
                    &ours_lines[ours_start..ours_end],
                    &theirs_lines[theirs_start..theirs_end],
                    options,
                    favor,
                );
            }
        }
    }

    Ok(BlobMergeResult {
        content: out,
        conflicts: total_conflicts,
        binary: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn std_opts() -> BlobMergeOptions {
        BlobMergeOptions::default().with_labels("HEAD", "base", "other")
    }

    #[test]
    fn clean_disjoint_edits() {
        let base = b"a\nb\nc\nd\ne\n";
        let ours = b"A\nb\nc\nd\ne\n";
        let theirs = b"a\nb\nc\nd\nE\n";
        let res = merge_blobs(base, ours, theirs, &std_opts()).unwrap();
        assert!(res.is_clean());
        assert!(!res.binary);
        assert_eq!(res.content, b"A\nb\nc\nd\nE\n");
    }

    #[test]
    fn clean_convergent_edits() {
        let base = b"a\nb\nc\n";
        let ours = b"a\nX\nc\n";
        let theirs = b"a\nX\nc\n";
        let res = merge_blobs(base, ours, theirs, &std_opts()).unwrap();
        assert!(res.is_clean());
        assert_eq!(res.content, b"a\nX\nc\n");

        // Convergent edit in one region + disjoint edits in other regions.
        let base2 = b"1\n2\n3\n4\n5\n";
        let ours2 = b"1\n2\nX\n4\n5O\n";
        let theirs2 = b"1T\n2\nX\n4\n5\n";
        let res2 = merge_blobs(base2, ours2, theirs2, &std_opts()).unwrap();
        assert!(res2.is_clean());
        assert_eq!(res2.content, b"1T\n2\nX\n4\n5O\n");

        // Edit directly adjacent to a convergent edit conflicts on the non-convergent line
        // while zealous shrinking keeps the convergent line outside the conflict markers
        // (verified against Git 2.39.5 `git merge-file`).
        let base3 = b"1\n2\n3\n4\n5\n";
        let ours3 = b"1\nX\n3\n4\n5O\n";
        let theirs3 = b"1T\nX\n3\n4\n5\n";
        let res3 = merge_blobs(base3, ours3, theirs3, &std_opts()).unwrap();
        assert_eq!(res3.conflicts, 1);
        assert_eq!(
            res3.content,
            b"<<<<<<< HEAD\n1\n=======\n1T\n>>>>>>> other\nX\n3\n4\n5O\n"
        );
    }

    #[test]
    fn overlapping_and_adjacent_conflicts_standard_markers() {
        // Adjacent edits (line 2 vs line 3) conflict in Git xdl_merge.
        let base = b"a\nb\nc\nd\n";
        let ours = b"a\nB\nc\nd\n";
        let theirs = b"a\nb\nC\nd\n";
        let res = merge_blobs(base, ours, theirs, &std_opts()).unwrap();
        assert_eq!(res.conflicts, 1);
        assert_eq!(
            res.content,
            b"a\n<<<<<<< HEAD\nB\nc\n=======\nb\nC\n>>>>>>> other\nd\n"
        );

        // Same-point insertion conflict.
        let res2 = merge_blobs(b"a\nb\n", b"a\nX\nb\n", b"a\nY\nb\n", &std_opts()).unwrap();
        assert_eq!(res2.conflicts, 1);
        assert_eq!(
            res2.content,
            b"a\n<<<<<<< HEAD\nX\n=======\nY\n>>>>>>> other\nb\n"
        );

        // Delete adjacent to insertion conflicts.
        let res3 = merge_blobs(b"a\nb\nc\n", b"a\nc\n", b"a\nb\nX\nc\n", &std_opts()).unwrap();
        assert_eq!(res3.conflicts, 1);
        assert_eq!(
            res3.content,
            b"a\n<<<<<<< HEAD\n=======\nb\nX\n>>>>>>> other\nc\n"
        );
    }

    #[test]
    fn diff3_and_zdiff3_markers_match_git_2_39_5() {
        let base = b"a\nb\nc\nd\ne\n";
        let ours = b"a\nb\nc2\nd1\ne\n";
        let theirs = b"a\nb\nc2\nd2\ne\n";

        // Standard (Merge) shrinks common `c2` out.
        let r_std = merge_blobs(base, ours, theirs, &std_opts()).unwrap();
        assert_eq!(r_std.conflicts, 1);
        assert_eq!(
            r_std.content,
            b"a\nb\nc2\n<<<<<<< HEAD\nd1\n=======\nd2\n>>>>>>> other\ne\n"
        );

        // Diff3 keeps full hunk inside conflict markers.
        let mut opts_d3 = std_opts();
        opts_d3.style = ConflictStyle::Diff3;
        let r_d3 = merge_blobs(base, ours, theirs, &opts_d3).unwrap();
        assert_eq!(r_d3.conflicts, 1);
        assert_eq!(
            r_d3.content,
            b"a\nb\n<<<<<<< HEAD\nc2\nd1\n||||||| base\nc\nd\n=======\nc2\nd2\n>>>>>>> other\ne\n"
        );

        // ZDiff3 shrinks common prefix/suffix (`c2`) out while keeping full base (`c\nd\n`).
        let mut opts_zd3 = std_opts();
        opts_zd3.style = ConflictStyle::ZDiff3;
        let r_zd3 = merge_blobs(base, ours, theirs, &opts_zd3).unwrap();
        assert_eq!(r_zd3.conflicts, 1);
        assert_eq!(
            r_zd3.content,
            b"a\nb\nc2\n<<<<<<< HEAD\nd1\n||||||| base\nc\nd\n=======\nd2\n>>>>>>> other\ne\n"
        );

        // Common prefix AND suffix with ZDiff3.
        let r_ps = merge_blobs(
            b"a\nb\nc\nd\ne\nf\n",
            b"a\nX\nC1\nY\nf\n",
            b"a\nX\nC2\nY\nf\n",
            &opts_zd3,
        )
        .unwrap();
        assert_eq!(r_ps.conflicts, 1);
        assert_eq!(
            r_ps.content,
            b"a\nX\n<<<<<<< HEAD\nC1\n||||||| base\nb\nc\nd\ne\n=======\nC2\n>>>>>>> other\nY\nf\n"
        );

        // Prefix/suffix overlap (`X` vs `X\nX`): prefix takes `X`, leaving empty vs `X`.
        let r_ov = merge_blobs(b"a\nb\nc\n", b"a\nX\nc\n", b"a\nX\nX\nc\n", &opts_zd3).unwrap();
        assert_eq!(r_ov.conflicts, 1);
        assert_eq!(
            r_ov.content,
            b"a\nX\n<<<<<<< HEAD\n||||||| base\nb\n=======\nX\n>>>>>>> other\nc\n"
        );
    }

    #[test]
    fn zealous_interior_split_threshold() {
        // 3 common interior lines stay in one conflict.
        let r3 = merge_blobs(
            b"a\n1\n2\n3\n4\n5\nb\n",
            b"a\nO1\nM1\nM2\nM3\nO2\nb\n",
            b"a\nT1\nM1\nM2\nM3\nT2\nb\n",
            &std_opts(),
        )
        .unwrap();
        assert_eq!(r3.conflicts, 1);
        assert_eq!(
            r3.content,
            b"a\n<<<<<<< HEAD\nO1\nM1\nM2\nM3\nO2\n=======\nT1\nM1\nM2\nM3\nT2\n>>>>>>> other\nb\n"
        );

        // 4 common interior alphanumeric lines split into two conflicts in Merge style...
        let r4 = merge_blobs(
            b"a\n1\n2\n3\n4\n5\n6\nb\n",
            b"a\nO1\nM1\nM2\nM3\nM4\nO2\nb\n",
            b"a\nT1\nM1\nM2\nM3\nM4\nT2\nb\n",
            &std_opts(),
        )
        .unwrap();
        assert_eq!(r4.conflicts, 2);
        assert_eq!(
            r4.content,
            b"a\n<<<<<<< HEAD\nO1\n=======\nT1\n>>>>>>> other\nM1\nM2\nM3\nM4\n<<<<<<< HEAD\nO2\n=======\nT2\n>>>>>>> other\nb\n"
        );

        // ...but 4 blank lines (no alphanumeric) do NOT split.
        let r4_blank = merge_blobs(
            b"a\n1\n2\n3\n4\n5\n6\nb\n",
            b"a\nO1\n\n\n\n\nO2\nb\n",
            b"a\nT1\n\n\n\n\nT2\nb\n",
            &std_opts(),
        )
        .unwrap();
        assert_eq!(r4_blank.conflicts, 1);

        // ...and ZDiff3 does NOT split on interior matches.
        let mut opts_zd3 = std_opts();
        opts_zd3.style = ConflictStyle::ZDiff3;
        let r4_zd3 = merge_blobs(
            b"a\n1\n2\n3\n4\n5\n6\nb\n",
            b"a\nO1\nM1\nM2\nM3\nM4\nO2\nb\n",
            b"a\nT1\nM1\nM2\nM3\nM4\nT2\nb\n",
            &opts_zd3,
        )
        .unwrap();
        assert_eq!(r4_zd3.conflicts, 1);
    }

    #[test]
    fn custom_marker_size_and_empty_labels() {
        let mut opts = std_opts();
        opts.marker_size = 9;
        opts.ours_label = "Temporary merge branch 1".to_string();
        opts.theirs_label = "Temporary merge branch 2".to_string();
        let res = merge_blobs(b"a\n", b"b\n", b"c\n", &opts).unwrap();
        assert_eq!(res.conflicts, 1);
        assert_eq!(
            res.content,
            b"<<<<<<<<< Temporary merge branch 1\nb\n=========\nc\n>>>>>>>>> Temporary merge branch 2\n"
        );

        // Empty labels omit trailing space cleanly.
        let mut bare = BlobMergeOptions::default();
        bare.style = ConflictStyle::Diff3;
        let res_bare = merge_blobs(b"a\n", b"b\n", b"c\n", &bare).unwrap();
        assert_eq!(res_bare.conflicts, 1);
        assert_eq!(
            res_bare.content,
            b"<<<<<<<\nb\n|||||||\na\n=======\nc\n>>>>>>>\n"
        );
    }

    #[test]
    fn favor_ours_theirs_union_and_ours_driver() {
        let base = b"a\nb\nc\nd\n";
        let ours = b"a\nB1\nc\nd\n";
        let theirs = b"a\nB2\nc\nd\n";

        let mut o_ours = std_opts();
        o_ours.favor = MergeFavor::Ours;
        let r_ours = merge_blobs(base, ours, theirs, &o_ours).unwrap();
        assert!(r_ours.is_clean());
        assert_eq!(r_ours.content, b"a\nB1\nc\nd\n");

        let mut o_theirs = std_opts();
        o_theirs.favor = MergeFavor::Theirs;
        let r_theirs = merge_blobs(base, ours, theirs, &o_theirs).unwrap();
        assert!(r_theirs.is_clean());
        assert_eq!(r_theirs.content, b"a\nB2\nc\nd\n");

        let mut o_union = std_opts();
        o_union.favor = MergeFavor::Union;
        let r_union = merge_blobs(base, ours, theirs, &o_union).unwrap();
        assert!(r_union.is_clean());
        assert_eq!(r_union.content, b"a\nB1\nB2\nc\nd\n");

        // Union driver overrides MergeFavor::Ours just like Git's merge=union.
        let mut o_union_drv = std_opts();
        o_union_drv.driver = MergeDriver::Union;
        o_union_drv.favor = MergeFavor::Ours;
        let r_union_drv = merge_blobs(base, ours, theirs, &o_union_drv).unwrap();
        assert!(r_union_drv.is_clean());
        assert_eq!(r_union_drv.content, b"a\nB1\nB2\nc\nd\n");

        // `merge=ours` driver keeps ours even on disjoint edits.
        let mut o_ours_drv = std_opts();
        o_ours_drv.driver = MergeDriver::Ours;
        let r_ours_drv = merge_blobs(b"a\nb\nc\n", b"A\nb\nc\n", b"a\nb\nC\n", &o_ours_drv).unwrap();
        assert!(r_ours_drv.is_clean());
        assert_eq!(r_ours_drv.content, b"A\nb\nc\n");
    }

    #[test]
    fn binary_detection_and_binary_driver() {
        // NUL byte triggers binary path.
        let r_bin = merge_blobs(b"a\0b\n", b"a\0ours\n", b"a\0theirs\n", &std_opts()).unwrap();
        assert!(r_bin.binary);
        assert_eq!(r_bin.conflicts, 1);
        assert_eq!(r_bin.content, b"a\0ours\n");

        // Binary with -Xours / -Xtheirs resolves cleanly.
        let mut o_theirs = std_opts();
        o_theirs.favor = MergeFavor::Theirs;
        let r_bt = merge_blobs(b"a\0b\n", b"a\0ours\n", b"a\0theirs\n", &o_theirs).unwrap();
        assert!(r_bt.binary);
        assert!(r_bt.is_clean());
        assert_eq!(r_bt.content, b"a\0theirs\n");

        let mut o_ours = std_opts();
        o_ours.favor = MergeFavor::Ours;
        let r_bo = merge_blobs(b"a\0b\n", b"a\0ours\n", b"a\0theirs\n", &o_ours).unwrap();
        assert!(r_bo.binary);
        assert!(r_bo.is_clean());
        assert_eq!(r_bo.content, b"a\0ours\n");

        // Binary fast-path when only one side changed or both changed identically.
        let r_one = merge_blobs(b"a\0b\n", b"a\0b\n", b"a\0theirs\n", &std_opts()).unwrap();
        assert!(r_one.binary);
        assert!(r_one.is_clean());
        assert_eq!(r_one.content, b"a\0theirs\n");

        // Explicit `MergeDriver::Binary` on plain text refuses to 3-way merge disjoint edits.
        let mut o_bin_drv = std_opts();
        o_bin_drv.driver = MergeDriver::Binary;
        let r_drv = merge_blobs(b"a\nb\nc\n", b"A\nb\nc\n", b"a\nb\nC\n", &o_bin_drv).unwrap();
        assert!(r_drv.binary);
        assert_eq!(r_drv.conflicts, 1);
        assert_eq!(r_drv.content, b"A\nb\nc\n");

        // NUL file with `merge=union` still fails as binary (matching Git 2.39.5).
        let mut o_union_nul = std_opts();
        o_union_nul.driver = MergeDriver::Union;
        let r_un = merge_blobs(b"a\0b\n", b"a\0ours\n", b"a\0theirs\n", &o_union_nul).unwrap();
        assert!(r_un.binary);
        assert_eq!(r_un.conflicts, 1);
        assert_eq!(r_un.content, b"a\0ours\n");
    }

    #[test]
    fn whitespace_ignore_flags() {
        // ignore_space_change: ours changes content, theirs changes internal spacing only.
        let mut o_b = std_opts();
        o_b.ignore_space_change = true;
        let r_b = merge_blobs(b"a b\n", b"a b!\n", b"a   b\n", &o_b).unwrap();
        assert!(r_b.is_clean());
        assert_eq!(r_b.content, b"a b!\n");

        // ignore_space_change: ours changes spacing only, theirs changes content.
        let r_b2 = merge_blobs(b"a b\n", b"a   b\n", b"a  b!\n", &o_b).unwrap();
        assert!(r_b2.is_clean());
        assert_eq!(r_b2.content, b"a  b!\n");

        // ignore_all_space: removes spaces vs adds spaces.
        let mut o_w = std_opts();
        o_w.ignore_all_space = true;
        let r_w = merge_blobs(b"ab\nc\n", b"a b\nc\n", b"ab\nC\n", &o_w).unwrap();
        assert!(r_w.is_clean());
        assert_eq!(r_w.content, b"ab\nC\n");

        // ignore_space_at_eol: ignores trailing spaces/CR but NOT internal space changes.
        let mut o_eol = std_opts();
        o_eol.ignore_space_at_eol = true;
        let r_eol_ok = merge_blobs(b"a \n", b"a!\n", b"a   \n", &o_eol).unwrap();
        assert!(r_eol_ok.is_clean());
        assert_eq!(r_eol_ok.content, b"a!\n");

        let r_eol_crlf = merge_blobs(b"a\r\nb\n", b"a\nb\n", b"a\r\nB\n", &o_eol).unwrap();
        assert!(r_eol_crlf.is_clean());
        assert_eq!(r_eol_crlf.content, b"a\r\nB\n");

        let r_eol_internal = merge_blobs(b"a b\n", b"a b!\n", b"a   b\n", &o_eol).unwrap();
        assert_eq!(r_eol_internal.conflicts, 1);

        // Convergent edits differing only in whitespace under ignore_space_change resolve cleanly.
        let r_conv = merge_blobs(b"a\nb\nc\n", b"a\nx  y\nc\n", b"a\nx y\nc\n", &o_b).unwrap();
        assert!(r_conv.is_clean());
        assert_eq!(r_conv.content, b"a\nx  y\nc\n");
    }

    #[test]
    fn missing_trailing_newlines_and_empty_files() {
        // Non-adjacent clean merge preserves missing trailing newline.
        let r_clean = merge_blobs(b"a\nb\nc", b"A\nb\nc", b"a\nb\nC", &std_opts()).unwrap();
        assert!(r_clean.is_clean());
        assert_eq!(r_clean.content, b"A\nb\nC");

        // Clean merge where theirs adds trailing newline.
        let r_addnl = merge_blobs(b"a\nb\nc", b"A\nb\nc", b"a\nb\nc\n", &std_opts()).unwrap();
        assert!(r_addnl.is_clean());
        assert_eq!(r_addnl.content, b"A\nb\nc\n");

        // Conflict on lines lacking trailing newline inserts `\n` before markers.
        let mut opts_d3 = std_opts();
        opts_d3.style = ConflictStyle::Diff3;
        let r_conf = merge_blobs(b"a\nb", b"a\nB1", b"a\nB2", &opts_d3).unwrap();
        assert_eq!(r_conf.conflicts, 1);
        assert_eq!(
            r_conf.content,
            b"a\n<<<<<<< HEAD\nB1\n||||||| base\nb\n=======\nB2\n>>>>>>> other\n"
        );

        // Union with missing trailing newline inserts separator `\n` between ours and theirs,
        // preserving theirs' missing trailing newline.
        let mut opts_u = std_opts();
        opts_u.favor = MergeFavor::Union;
        let r_u = merge_blobs(b"a\nb", b"a\nB1", b"a\nB2", &opts_u).unwrap();
        assert!(r_u.is_clean());
        assert_eq!(r_u.content, b"a\nB1\nB2");

        // Empty file combinations.
        assert_eq!(
            merge_blobs(b"", b"", b"", &std_opts()).unwrap().content,
            b""
        );
        assert_eq!(
            merge_blobs(b"", b"a\n", b"", &std_opts()).unwrap().content,
            b"a\n"
        );
        assert_eq!(
            merge_blobs(b"", b"", b"b\n", &std_opts()).unwrap().content,
            b"b\n"
        );
        let r_addadd = merge_blobs(b"", b"a\n", b"b\n", &std_opts()).unwrap();
        assert_eq!(r_addadd.conflicts, 1);
        assert_eq!(
            r_addadd.content,
            b"<<<<<<< HEAD\na\n=======\nb\n>>>>>>> other\n"
        );
        assert_eq!(
            merge_blobs(b"a\nb\n", b"", b"", &std_opts())
                .unwrap()
                .content,
            b""
        );
        let r_del_mod = merge_blobs(b"a\nb\n", b"", b"a\nB\n", &std_opts()).unwrap();
        assert_eq!(r_del_mod.conflicts, 1);
        assert_eq!(
            r_del_mod.content,
            b"<<<<<<< HEAD\n=======\na\nB\n>>>>>>> other\n"
        );
    }

    #[test]
    fn gitattributes_merge_resolution() {
        let mut stack = AttributeStack::new();
        stack.add_rules(
            Path::new(""),
            "\
*.bin binary
*.dat -merge
*.img merge=binary
*.log merge=union
*.lock merge=ours
*.txt merge=text conflict-marker-size=10
override.bin merge=text
badsize.txt conflict-marker-size=0
nonnum.txt conflict-marker-size=abc
",
        );

        let a_bin = resolve_blob_merge_attrs(&stack, b"foo.bin");
        assert_eq!(a_bin.driver, MergeDriver::Binary);
        assert_eq!(a_bin.marker_size, None);

        let a_dat = resolve_blob_merge_attrs(&stack, b"a/b/foo.dat");
        assert_eq!(a_dat.driver, MergeDriver::Binary);

        let a_img = resolve_blob_merge_attrs(&stack, b"pic.img");
        assert_eq!(a_img.driver, MergeDriver::Binary);

        let a_log = resolve_blob_merge_attrs(&stack, b"app.log");
        assert_eq!(a_log.driver, MergeDriver::Union);

        let a_lock = resolve_blob_merge_attrs(&stack, b"Cargo.lock");
        assert_eq!(a_lock.driver, MergeDriver::Ours);

        let a_txt = resolve_blob_merge_attrs(&stack, b"notes.txt");
        assert_eq!(a_txt.driver, MergeDriver::Text);
        assert_eq!(a_txt.marker_size, Some(10));

        // Later rule `override.bin merge=text` overrides `*.bin binary`.
        let a_ovr = resolve_blob_merge_attrs(&stack, b"override.bin");
        assert_eq!(a_ovr.driver, MergeDriver::Text);

        // Invalid conflict-marker-size values are ignored safely.
        assert_eq!(
            resolve_blob_merge_attrs(&stack, b"badsize.txt").marker_size,
            None
        );
        assert_eq!(
            resolve_blob_merge_attrs(&stack, b"nonnum.txt").marker_size,
            None
        );

        // Unmatched path defaults to Text + None.
        let a_def = resolve_blob_merge_attrs(&stack, b"plain.rs");
        assert_eq!(a_def.driver, MergeDriver::Text);
        assert_eq!(a_def.marker_size, None);

        // Integration with BlobMergeOptions::with_attrs.
        let opts = std_opts().with_attrs(a_txt);
        let r = merge_blobs(b"a\n", b"b\n", b"c\n", &opts).unwrap();
        assert_eq!(
            r.content,
            b"<<<<<<<<<< HEAD\nb\n==========\nc\n>>>>>>>>>> other\n"
        );
    }

    #[test]
    fn upstream_conflict_message_formatters_and_constructors() {
        assert_eq!(format_auto_merging(b"dir/file.txt"), "Auto-merging dir/file.txt");
        assert_eq!(
            format_binary_warning(b"img.png", "HEAD", "side"),
            "warning: Cannot merge binary files: img.png (HEAD vs. side)"
        );
        assert_eq!(
            format_content_conflict(b"src/lib.rs"),
            "CONFLICT (content): Merge conflict in src/lib.rs"
        );
        assert_eq!(
            format_add_add_conflict(b"p"),
            "CONFLICT (add/add): Merge conflict in p"
        );
        assert_eq!(
            format_modify_delete_conflict(b"f", "side", "HEAD"),
            "CONFLICT (modify/delete): f deleted in side and modified in HEAD.  Version HEAD of f left in tree."
        );
        assert_eq!(
            format_rename_delete_conflict(b"old", b"new", "HEAD", "side"),
            "CONFLICT (rename/delete): old renamed to new in HEAD, but deleted in side."
        );
        assert_eq!(
            format_rename_rename_1to2_conflict(b"a", b"b", "HEAD", b"c", "side"),
            "CONFLICT (rename/rename): a renamed to b in HEAD and to c in side."
        );
        assert_eq!(
            format_rename_rename_2to1_conflict(b"a", b"b", b"x", "HEAD", "side"),
            "CONFLICT (rename/rename): a renamed to x in HEAD, and b renamed to x in side."
        );
        assert_eq!(
            format_file_directory_conflict(b"p", "HEAD", b"p~HEAD"),
            "CONFLICT (file/directory): directory in the way of p from HEAD; moving it to p~HEAD instead."
        );
        assert_eq!(
            format_distinct_types_conflict(b"p"),
            "CONFLICT (distinct types): p had different types on each side; renamed one of them so each can be recorded somewhere."
        );
        assert_eq!(
            format_submodule_conflict(b"sub"),
            "CONFLICT (submodule): Merge conflict in sub"
        );
        assert_eq!(
            format_automatic_merge_failed(),
            "Automatic merge failed; fix conflicts and then commit the result."
        );

        assert_eq!(sanitize_branch_label("feature/foo"), "feature_foo");
        assert_eq!(displaced_path(b"p", "feature/foo", None), b"p~feature_foo");
        assert_eq!(
            displaced_path(b"p", "HEAD", Some(0)),
            b"p~HEAD_0"
        );

        // Verify ConflictPath helper constructors preserve stages & kinds.
        let id1 = ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap();
        let id2 = ObjectId::from_hex("2222222222222222222222222222222222222222").unwrap();
        let id3 = ObjectId::from_hex("3333333333333333333333333333333333333333").unwrap();

        let c_content = ConflictPath::content(
            b"f",
            Some((id1, 0o100644)),
            Some((id2, 0o100644)),
            Some((id3, 0o100644)),
        );
        assert_eq!(c_content.kind, ConflictKind::Content);
        assert_eq!(c_content.base, Some(id1));
        assert_eq!(c_content.ours, Some(id2));
        assert_eq!(c_content.theirs, Some(id3));
        assert_eq!(c_content.message, "CONFLICT (content): Merge conflict in f");

        let c_sub = ConflictPath::submodule(b"sub", Some(id1), Some(id2), Some(id3));
        assert_eq!(c_sub.kind, ConflictKind::Submodule);
        assert_eq!(c_sub.base_mode, Some(0o160000));
        assert_eq!(c_sub.ours_mode, Some(0o160000));
        assert_eq!(c_sub.theirs_mode, Some(0o160000));

        let err = crate::error::Error::from_conflicts(&[c_content, c_sub]);
        assert!(err.is_conflicts());
        assert_eq!(err.to_string(), "conflict in f, sub");
    }

    #[test]
    fn conflict_coalescing_and_non_utf8_edge_cases() {
        // Two conflicts separated by 3 unchanged lines coalesce in Merge style,
        // stay separate in Diff3 and ZDiff3, and stay separate when 4+ unchanged lines separate them.
        let base3 = b"1\n2\nu1\nu2\nu3\n6\n7\n";
        let ours3 = b"1\n2O\nu1\nu2\nu3\n6O\n7\n";
        let theirs3 = b"1\n2T\nu1\nu2\nu3\n6T\n7\n";
        let r_std = merge_blobs(base3, ours3, theirs3, &std_opts()).unwrap();
        assert_eq!(r_std.conflicts, 1);
        assert_eq!(
            r_std.content,
            b"1\n<<<<<<< HEAD\n2O\nu1\nu2\nu3\n6O\n=======\n2T\nu1\nu2\nu3\n6T\n>>>>>>> other\n7\n"
        );

        let mut opts_zd3 = std_opts();
        opts_zd3.style = ConflictStyle::ZDiff3;
        let r_zd3 = merge_blobs(base3, ours3, theirs3, &opts_zd3).unwrap();
        assert_eq!(r_zd3.conflicts, 2);

        let base4 = b"1\n2\nu1\nu2\nu3\nu4\n6\n7\n";
        let ours4 = b"1\n2O\nu1\nu2\nu3\nu4\n6O\n7\n";
        let theirs4 = b"1\n2T\nu1\nu2\nu3\nu4\n6T\n7\n";
        let r_std4 = merge_blobs(base4, ours4, theirs4, &std_opts()).unwrap();
        assert_eq!(r_std4.conflicts, 2);

        // Two conflicts separated by a clean 1-sided edit never coalesce.
        let r_clean_mid = merge_blobs(
            b"1\n2\nu1\n4\nu2\n6\n7\n",
            b"1\n2O\nu1\n4O\nu2\n6O\n7\n",
            b"1\n2T\nu1\n4\nu2\n6T\n7\n",
            &std_opts(),
        )
        .unwrap();
        assert_eq!(r_clean_mid.conflicts, 2);

        // Shifted 4-line common interior splits cleanly into two conflicts.
        let r_shift = merge_blobs(
            b"a\n1\n2\n3\n4\n5\nb\n",
            b"a\nO1\nM1\nM2\nM3\nM4\nb\n",
            b"a\nM1\nM2\nM3\nM4\nT2\nb\n",
            &std_opts(),
        )
        .unwrap();
        assert_eq!(r_shift.conflicts, 2);
        assert_eq!(
            r_shift.content,
            b"a\n<<<<<<< HEAD\nO1\n=======\n>>>>>>> other\nM1\nM2\nM3\nM4\n<<<<<<< HEAD\n=======\nT2\n>>>>>>> other\nb\n"
        );

        // Union when theirs is empty and ours lacks trailing newline appends `\n` (matching Git 2.39.5).
        let mut opts_u = std_opts();
        opts_u.favor = MergeFavor::Union;
        let r_u = merge_blobs(b"f\n", b"y\nd", b"", &opts_u).unwrap();
        assert!(r_u.is_clean());
        assert_eq!(r_u.content, b"y\nd\n");

        // Arbitrary non-UTF-8 bytes without NUL merge as text faithfully.
        let r_bytes = merge_blobs(
            b"a\n\xff\xfe\nc\n",
            b"a\n\x80\x81\nc\n",
            b"a\n\x82\x83\nc\n",
            &std_opts(),
        )
        .unwrap();
        assert_eq!(r_bytes.conflicts, 1);
        assert!(!r_bytes.binary);
        assert_eq!(
            r_bytes.content,
            b"a\n<<<<<<< HEAD\n\x80\x81\n=======\n\x82\x83\n>>>>>>> other\nc\n"
        );
    }
}
