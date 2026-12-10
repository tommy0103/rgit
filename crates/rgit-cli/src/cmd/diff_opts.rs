//! Diff CLI option types, flag/config parsers, side-channel blob store (`DiffExtra`),
//! and non-rename diffcore transforms (`-R`, `--relative`, `--diff-filter`, `-O`, binary attrs).

use crate::cli_util::CliError;
use crate::repo::Repo;
use rgit_object::{hash_object, ObjectId, ObjectKind};
use rgit_odb_pack::Odb;
use rgit_refs_config::{AttributeStack, AttributeValue, Config, Pathspec};
use rgit_revwalk_diff::{
    DiffAlgorithm, DiffFile, DiffOptions, DiffStatus, LineKind, RenameOptions,
};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Public CLI option types
// ---------------------------------------------------------------------------

/// Word-diff rendering mode (`--word-diff[=<mode>]` / `--color-words`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WordDiffMode {
    /// Highlight changed words using ANSI color codes (`--word-diff=color` / `--color-words`).
    Color,
    /// Delimit changed words with `[-...-]` and `{+...+}` (`--word-diff=plain` / `--word-diff`).
    Plain,
    /// Machine-readable line-per-token format (`--word-diff=porcelain`).
    Porcelain,
    /// Disable word diff (`--word-diff=none`).
    None,
}

/// Break-rewrite thresholds (`-B[<n>][/<m>]` / `--break-rewrites`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BreakRewriteOpts {
    /// Minimum dissimilarity percentage to keep a broken pair split when unmatched (default 60).
    pub merge_threshold: u8,
    /// Minimum dissimilarity percentage to break a modification into delete+add (default 50).
    pub break_threshold: u8,
}

impl Default for BreakRewriteOpts {
    fn default() -> Self {
        BreakRewriteOpts {
            merge_threshold: 60,
            break_threshold: 50,
        }
    }
}

/// Ordered dirstat CLI operation recorded during option parsing so `apply_config` can apply
/// `diff.dirstat` defaults first and replay explicit CLI overrides in exact command-line order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DirstatCliOp {
    Enable,
    SetCumulative,
    SetFiles,
    Params(String),
}

/// Options for `--dirstat` / `-X` / `--cumulative` / `--dirstat-by-file`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirstatOpts {
    /// Count changes in subdirectories recursively (`cumulative`).
    pub cumulative: bool,
    /// Count changed files rather than changed lines/bytes (`files`).
    pub by_files: bool,
    /// Count changed lines rather than changed bytes (`lines`).
    pub by_lines: bool,
    /// Threshold in permille (default `30` = `3.0%`).
    pub permille: u32,
}

impl Default for DirstatOpts {
    fn default() -> Self {
        DirstatOpts {
            cumulative: false,
            by_files: false,
            by_lines: false,
            permille: 30,
        }
    }
}

/// Merge diff display mode controlled by `-m`, `-c`, `--cc`, `--remerge-diff`,
/// `--diff-merges=<mode>`, `--no-diff-merges`, and `log.diffMerges`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffMergesMode {
    /// Disable merge diffs (`--no-diff-merges` / `--diff-merges=off` / `--diff-merges=none`).
    Off,
    /// Enable default merge diff mode (`-m` / `--diff-merges=on` / `--diff-merges=m`),
    /// resolving to `log.diffMerges` if configured or `Separate` otherwise.
    Default,
    /// Separate per-parent diffs (`--diff-merges=separate`).
    Separate,
    /// Single diff against first parent (`--diff-merges=first-parent` / `--diff-merges=1`).
    FirstParent,
    /// Combined merge diff (`-c` / `--diff-merges=combined` / `--diff-merges=c`).
    Combined,
    /// Dense combined merge diff (`--cc` / `--diff-merges=dense-combined` / `--diff-merges=cc`).
    DenseCombined,
    /// Remerge diff (`--remerge-diff` / `--diff-merges=remerge` / `--diff-merges=r`).
    Remerge,
}

/// Parses a `--diff-merges=<val>` CLI value or `log.diffMerges` config value.
/// Returns exit-code 128 (`CliError::fatal`) on invalid values.
pub fn parse_diff_merges_value(val: &str, is_config: bool) -> Result<DiffMergesMode, CliError> {
    match val.trim() {
        "off" | "none" => Ok(DiffMergesMode::Off),
        "on" | "m" if !is_config => Ok(DiffMergesMode::Default),
        "separate" => Ok(DiffMergesMode::Separate),
        "first-parent" | "1" => Ok(DiffMergesMode::FirstParent),
        "combined" | "c" => Ok(DiffMergesMode::Combined),
        "dense-combined" | "cc" => Ok(DiffMergesMode::DenseCombined),
        "remerge" | "r" => Ok(DiffMergesMode::Remerge),
        other => {
            if is_config {
                Err(CliError::fatal(format!(
                    "invalid value for 'log.diffmerges': '{}'",
                    other
                )))
            } else {
                Err(CliError::fatal(format!(
                    "invalid value for --diff-merges: {}",
                    other
                )))
            }
        }
    }
}

/// Layout tuning for `--stat` / `--compact-summary`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StatOpts {
    /// Total output width (`--stat=<width>` / `--stat-width=<n>`).
    pub width: Option<usize>,
    /// Maximum filename column width (`--stat-name-width=<n>`).
    pub name_width: Option<usize>,
    /// Maximum graph bar width (`--stat-graph-width=<n>`).
    pub graph_width: Option<usize>,
    /// Maximum file lines displayed before `...` summary (`--stat-count=<n>`).
    pub count: Option<usize>,
    /// Show concise creation/deletion/mode/rename summary inside `--stat` (`--compact-summary`).
    pub compact_summary: bool,
}

/// Parsed CLI options shared across `diff`, `diff-tree`, `diff-index`, `diff-files`, `log`,
/// `show`, and `format-patch`.
#[derive(Clone, Debug)]
pub struct DiffCliOpts {
    /// Emit unified patch output (`-p` / `-u` / `--patch`).
    pub patch: bool,
    /// Suppress patch output (`-s` / `--no-patch`).
    pub no_patch: bool,
    /// Emit `--raw` format.
    pub raw: bool,
    /// Emit `--stat` format.
    pub stat: bool,
    /// Emit `--numstat` format.
    pub numstat: bool,
    /// Emit `--shortstat` format.
    pub shortstat: bool,
    /// Emit `--summary` format.
    pub summary: bool,
    /// Emit `--name-only` format.
    pub name_only: bool,
    /// Emit `--name-status` format.
    pub name_status: bool,
    /// NUL-terminate path outputs (`-z`).
    pub nul_terminated: bool,
    /// Number of unified context lines (`-U<n>`).
    pub context: usize,
    /// Extra context between hunks (`--inter-hunk-context=<n>`).
    pub inter_hunk_context: usize,
    /// Function context (`-W` / `--function-context`).
    pub function_context: bool,
    /// Diff algorithm (`--patience`, `--histogram`, `--minimal`, `--diff-algorithm=...`).
    pub algorithm: DiffAlgorithm,
    /// Treat binary files as text (`-a` / `--text`).
    pub text: bool,
    /// Omit preimage body for deleted files and broken rewrites (`-D` / `--irreversible-delete`).
    pub irreversible_delete: bool,
    /// Ignore all whitespace (`-w`).
    pub ignore_all_space: bool,
    /// Ignore whitespace amount changes (`-b`).
    pub ignore_space_change: bool,
    /// Ignore blank line changes (`--ignore-blank-lines`).
    pub ignore_blank_lines: bool,
    /// Ignore changes whose all lines match any of these POSIX ERE patterns (`-I<regex>` /
    /// `--ignore-matching-lines=<regex>`).
    pub ignore_matching_lines: Vec<String>,
    /// Detect renames (`-M[<n>]` / `--find-renames`).
    pub detect_renames: Option<u8>,
    /// Detect copies (`-C[<n>]` / `--find-copies`).
    pub detect_copies: Option<u8>,
    /// Explicitly disable rename detection (`--no-renames`).
    pub no_renames: bool,
    /// Reverse diff direction (`-R`).
    pub reverse: bool,
    /// Show full 40-char blob object ids (`--full-index`).
    pub full_index: bool,
    /// Explicit abbreviation length (`--abbrev[=<n>]`).
    pub abbrev: Option<usize>,
    /// Source path prefix (default `"a/"`, or `""` with `--no-prefix`).
    pub src_prefix: String,
    /// Destination path prefix (default `"b/"`, or `""` with `--no-prefix`).
    pub dst_prefix: String,
    /// Filter by status letters (`--diff-filter=...`).
    pub diff_filter: Option<String>,
    /// Exit with `1` if differences exist (`--exit-code` / `--quiet`).
    pub exit_code: bool,
    /// Suppress all output and imply `--exit-code` (`--quiet`).
    pub quiet: bool,
    /// Recurse into subtrees (`-r`, used by `diff-tree`).
    pub recursive: bool,
    /// Show root commit creation diff (`--root` / `--no-root`).
    pub root: bool,
    /// Whether `--root` or `--no-root` was explicitly passed on the CLI.
    pub root_explicit: bool,
    /// Combined merge diff (`-c` / `--cc` / `-m` / `--first-parent`).
    pub first_parent_or_combined: Option<String>,
    /// Last explicit merge-diff mode (`--diff-merges`, `--no-diff-merges`, `-m`, `-c`, `--cc`,
    /// `--remerge-diff`, `--no-remerge-diff`).
    pub diff_merges_mode: Option<DiffMergesMode>,
    /// True when an explicit non-off `--diff-merges=<mode>` requested merge diffs even if no
    /// diff output format flag (`-p`, `--stat`, `--raw`, ...) was passed.
    pub diff_merges_implies_patch: bool,

    // Extended options:
    /// True if any output format flag was explicitly passed on the CLI.
    pub any_format_explicit: bool,
    /// Check for whitespace errors (`--check`).
    pub check: bool,
    /// Dirstat options (`--dirstat`, `-X`, `--cumulative`, `--dirstat-by-file`).
    pub dirstat: Option<DirstatOpts>,
    /// Ordered CLI dirstat operations replayed on top of `diff.dirstat` config in `apply_config`.
    pub(crate) dirstat_cli_ops: Vec<DirstatCliOp>,
    /// Stat layout tuning.
    pub stat_opts: StatOpts,
    /// Emit `GIT binary patch` (`--binary`).
    pub binary: bool,
    /// Explicitly disable OID abbreviation (`--no-abbrev`).
    pub no_abbrev: bool,
    /// Ignore whitespace at end of line (`--ignore-space-at-eol`).
    pub ignore_space_at_eol: bool,
    /// Ignore carriage return at end of line (`--ignore-cr-at-eol`).
    pub ignore_cr_at_eol: bool,
    /// Consider unmodified files as copy sources (`--find-copies-harder` / `-CC`).
    pub find_copies_harder: bool,
    /// Break complete rewrites into delete+add pairs (`-B`).
    pub break_rewrites: Option<BreakRewriteOpts>,
    /// Rename candidate matrix cap (`-l<n>`).
    pub rename_limit: Option<usize>,
    /// Word diff mode (`--word-diff` / `--color-words`).
    pub word_diff: Option<WordDiffMode>,
    /// Custom word-diff regex (`--word-diff-regex=<pat>`).
    pub word_diff_regex: Option<String>,
    /// Anchored lines (`--anchored=<text>`).
    pub anchored: Vec<String>,
    /// Indent heuristic (`--indent-heuristic` / `--no-indent-heuristic`).
    pub indent_heuristic: bool,
    /// Whether `--indent-heuristic` or `--no-indent-heuristic` was set explicitly.
    pub indent_heuristic_explicit: bool,
    /// Whitespace error highlight setting (`--ws-error-highlight=<kind>`).
    pub ws_error_highlight: Option<String>,
    /// Relative path filtering (`--relative[=<path>]`).
    pub relative: Option<Option<String>>,
    /// Explicitly disable relative path filtering (`--no-relative`).
    pub no_relative: bool,
    /// Whether prefix was explicitly overridden (`--src-prefix`, `--dst-prefix`, `--no-prefix`, `--default-prefix`).
    pub prefix_explicit: bool,
    /// Pickaxe string/regex count diff (`-S<str>`).
    pub pickaxe_s: Option<String>,
    /// Pickaxe diff line regex (`-G<regex>`).
    pub pickaxe_g: Option<String>,
    /// Treat `-S` argument as extended regex (`--pickaxe-regex`).
    pub pickaxe_regex: bool,
    /// Show entire changeset when `-S`/`-G`/`--find-object` matches any file (`--pickaxe-all`).
    pub pickaxe_all: bool,
    /// Case-insensitive matching for `-S` / `-G` (`-i` / `--regexp-ignore-case`).
    pub pickaxe_ignore_case: bool,
    /// Whether `diff.<driver>.textconv` filters are enabled (`--textconv` default; `--no-textconv` disables).
    pub allow_textconv: bool,
    /// Filter to changes touching specific object id (`--find-object=<oid>`).
    pub find_object: Option<String>,
    /// Reorder diff output according to glob file (`-O<orderfile>`).
    pub order_file: Option<String>,
    /// Rotate or skip diff output to start at the given path (`--rotate-to=<file>` / `--skip-to=<file>`).
    pub rotate_to: Option<String>,
    /// When true, `--skip-to` drops paths before `rotate_to`; when false, `--rotate-to` wraps them to the end.
    pub skip_instead_of_rotate: bool,
    /// When true (`diff*`), missing `rotate_to` path is a fatal error; when false (`log`/`show`/`format-patch`),
    /// rotates/skips to the first path lexically `>= rotate_to` (`t4056`).
    pub rotate_to_strict: bool,
    /// Show tree entries even when recursing (`-t`, implies `-r`).
    pub show_trees: bool,
    /// Suppress commit id header in `diff-tree` (`--no-commit-id`).
    pub no_commit_id: bool,
    /// Show commit header even when diff is empty (`--always`).
    pub always: bool,
    /// Read commits/tree pairs from stdin (`--stdin`).
    pub stdin: bool,
    /// Show all parent paths in combined diff (`--combined-all-paths`).
    pub combined_all_paths: bool,
    /// Remerge-diff mode (`--remerge-diff` / `--no-remerge-diff`).
    pub remerge_diff: Option<bool>,
    /// Diff against merge base (`--merge-base`).
    pub merge_base: bool,
    /// Compare index (`--cached` / `--staged`).
    pub cached: bool,
    /// Compare arbitrary filesystem paths (`--no-index`).
    pub no_index: bool,
    /// Prefix every output line (`--line-prefix=<prefix>`).
    pub line_prefix: String,
    /// Redirect diff output to file (`--output=<file>`).
    pub output_file: Option<String>,
    /// Commit header format in `diff-tree` (`--pretty`, `--format`, `--oneline`, `-v`).
    pub pretty: Option<String>,
    /// Stage selector for `diff-files` (`-0`, `-1`/`--base`, `-2`/`--ours`, `-3`/`--theirs`).
    pub stage_filter: Option<u8>,
    /// Remain silent on nonexistent files in `diff-files` (`-q`).
    pub diff_files_quiet: bool,
    /// `-m` flag (in `diff-tree`: show merge diffs per parent; in `diff-index`: match missing).
    pub flag_m: bool,
    /// Treat files missing from the working tree as matching the index (`diff-index -m`).
    pub match_missing: bool,
    /// Explicit notes setting for commit headers (`--notes[=<ref>]` -> `Some(Some(ref))`,
    /// `--no-notes` -> `Some(None)`, unspecified -> `None`).
    pub notes: Option<Option<String>>,
    /// Explicit commit OID abbreviation toggle (`--abbrev-commit` / `--no-abbrev-commit`).
    pub abbrev_commit: Option<bool>,
    /// Treat intent-to-add entries as invisible in index (`--ita-invisible-in-index`).
    pub ita_invisible_in_index: bool,
    /// Explicit `--context` / `-U` flag set on CLI.
    pub context_explicit: bool,
    /// Explicit `--inter-hunk-context` set on CLI.
    pub inter_hunk_context_explicit: bool,
    /// Explicit diff algorithm set on CLI.
    pub algorithm_explicit: bool,
    /// Emit ANSI color (`--color=always`).
    pub color: bool,
    /// Moved-line coloring mode (`--color-moved[=<mode>]`).
    pub color_moved: Option<String>,
    /// Moved-line whitespace mode (`--color-moved-ws=<modes>`).
    pub color_moved_ws: Option<String>,
    /// Quote non-ASCII bytes (`core.quotePath`, default `true`).
    pub quote_non_ascii: bool,
    /// Honour executable bit (`core.fileMode`, default `true`).
    pub file_mode: bool,
    /// Honour inode change time (`core.trustctime`, default `true`).
    pub trust_ctime: bool,
    /// Plumbing default flag (40-char OIDs, `--raw` default, no default renames).
    pub plumbing: bool,
    /// Suppress leading space on empty context lines (`diff.suppressBlankEmpty`).
    pub suppress_blank_empty: bool,
    /// Ignore submodules mode (`--ignore-submodules[=<when>]`).
    pub ignore_submodules: Option<String>,
}

impl Default for DiffCliOpts {
    fn default() -> Self {
        DiffCliOpts {
            patch: false,
            no_patch: false,
            raw: false,
            stat: false,
            numstat: false,
            shortstat: false,
            summary: false,
            name_only: false,
            name_status: false,
            nul_terminated: false,
            context: 3,
            inter_hunk_context: 0,
            function_context: false,
            algorithm: DiffAlgorithm::Myers,
            text: false,
            irreversible_delete: false,
            ignore_all_space: false,
            ignore_space_change: false,
            ignore_blank_lines: false,
            ignore_matching_lines: Vec::new(),
            detect_renames: None,
            detect_copies: None,
            no_renames: false,
            reverse: false,
            full_index: false,
            abbrev: None,
            src_prefix: "a/".to_string(),
            dst_prefix: "b/".to_string(),
            diff_filter: None,
            exit_code: false,
            quiet: false,
            recursive: false,
            root: false,
            root_explicit: false,
            first_parent_or_combined: None,
            diff_merges_mode: None,
            diff_merges_implies_patch: false,
            any_format_explicit: false,
            check: false,
            dirstat: None,
            dirstat_cli_ops: Vec::new(),
            stat_opts: StatOpts::default(),
            binary: false,
            no_abbrev: false,
            ignore_space_at_eol: false,
            ignore_cr_at_eol: false,
            find_copies_harder: false,
            break_rewrites: None,
            rename_limit: None,
            word_diff: None,
            word_diff_regex: None,
            anchored: Vec::new(),
            indent_heuristic: true,
            indent_heuristic_explicit: false,
            ws_error_highlight: None,
            relative: None,
            no_relative: false,
            prefix_explicit: false,
            pickaxe_s: None,
            pickaxe_g: None,
            pickaxe_regex: false,
            pickaxe_all: false,
            pickaxe_ignore_case: false,
            allow_textconv: true,
            find_object: None,
            order_file: None,
            rotate_to: None,
            skip_instead_of_rotate: false,
            rotate_to_strict: true,
            show_trees: false,
            no_commit_id: false,
            always: false,
            stdin: false,
            combined_all_paths: false,
            remerge_diff: None,
            merge_base: false,
            cached: false,
            no_index: false,
            line_prefix: String::new(),
            output_file: None,
            pretty: None,
            stage_filter: None,
            diff_files_quiet: false,
            flag_m: false,
            match_missing: false,
            notes: None,
            abbrev_commit: None,
            ita_invisible_in_index: false,
            context_explicit: false,
            inter_hunk_context_explicit: false,
            algorithm_explicit: false,
            color: false,
            color_moved: None,
            color_moved_ws: None,
            quote_non_ascii: true,
            file_mode: true,
            trust_ctime: true,
            plumbing: false,
            suppress_blank_empty: false,
            ignore_submodules: None,
        }
    }
}

impl DiffCliOpts {
    /// Applies a merge-diff mode with last-flag-wins precedence.
    pub fn apply_diff_merges_mode(&mut self, mode: DiffMergesMode, implies_patch: bool) {
        self.diff_merges_mode = Some(mode);
        if implies_patch {
            self.diff_merges_implies_patch = true;
        } else if mode == DiffMergesMode::Off {
            self.diff_merges_implies_patch = false;
        }
        match mode {
            DiffMergesMode::Off => {
                self.first_parent_or_combined = None;
                self.remerge_diff = Some(false);
            }
            DiffMergesMode::Default | DiffMergesMode::Separate => {
                self.first_parent_or_combined = Some("m".to_string());
                self.remerge_diff = None;
            }
            DiffMergesMode::FirstParent => {
                self.first_parent_or_combined = Some("first-parent".to_string());
                self.remerge_diff = None;
            }
            DiffMergesMode::Combined => {
                self.first_parent_or_combined = Some("c".to_string());
                self.remerge_diff = None;
            }
            DiffMergesMode::DenseCombined => {
                self.first_parent_or_combined = Some("cc".to_string());
                self.remerge_diff = None;
            }
            DiffMergesMode::Remerge => {
                self.remerge_diff = Some(true);
            }
        }
    }

    /// Converts CLI flags into the core [`DiffOptions`] accepted by `rgit-revwalk-diff`.
    pub fn to_diff_options(&self, pathspec: Option<Pathspec>) -> DiffOptions {
        let detect_renames = !self.no_renames && self.detect_renames.is_some();
        let detect_copies = !self.no_renames && self.detect_copies.is_some();
        DiffOptions {
            algorithm: self.algorithm,
            context: self.context,
            inter_hunk_context: self.inter_hunk_context,
            function_context: self.function_context,
            text: self.text,
            ignore_all_space: self.ignore_all_space,
            ignore_space_change: self.ignore_space_change,
            ignore_blank_lines: self.ignore_blank_lines,
            ignore_case: false,
            detect_renames,
            detect_copies,
            rename_threshold: self.detect_renames.unwrap_or(50),
            copy_threshold: self.detect_copies.unwrap_or(50),
            pathspec,
            include_unmerged: true,
        }
    }

    /// Builds [`RenameOptions`] honouring `-M`, `-C`, `--find-copies-harder`, and `-l` /
    /// `diff.renameLimit`.
    pub fn to_rename_options(&self) -> RenameOptions {
        RenameOptions {
            rename_threshold: self.detect_renames.unwrap_or(50),
            copy_threshold: self.detect_copies.unwrap_or(50),
            find_copies_harder: self.find_copies_harder,
            max_candidates: self.rename_limit.unwrap_or(1000),
        }
    }

    /// Applies layered Git configuration (`diff.*`, `core.quotePath`, `core.fileMode`) without
    /// overriding explicit CLI flags.
    pub fn apply_config(&mut self, config: &Config, is_porcelain: bool) -> Result<(), CliError> {
        self.plumbing = !is_porcelain;
        self.quote_non_ascii = config
            .get_bool("core.quotepath")
            .and_then(|r| r.ok())
            .unwrap_or(true);
        self.file_mode = config
            .get_bool("core.filemode")
            .and_then(|r| r.ok())
            .unwrap_or(true);
        self.trust_ctime = config
            .get_bool("core.trustctime")
            .and_then(|r| r.ok())
            .unwrap_or(true);
        self.suppress_blank_empty = config
            .get_bool("diff.suppressblankempty")
            .or_else(|| config.get_bool("diff.suppress-blank-empty"))
            .and_then(|r| r.ok())
            .unwrap_or(false);

        if is_porcelain {
            // Porcelain defaults to diff.renames = true (50%) unless overridden on CLI or config.
            if !self.no_renames
                && self.detect_renames.is_none()
                && self.detect_copies.is_none()
            {
                match config.get("diff.renames").map(|s| s.trim().to_ascii_lowercase()) {
                    Some(ref v) if v == "false" || v == "no" || v == "0" || v == "off" => {}
                    Some(ref v) if v == "copies" || v == "copy" => {
                        self.detect_renames = Some(50);
                        self.detect_copies = Some(50);
                    }
                    _ => {
                        self.detect_renames = Some(50);
                    }
                }
            }

            if !self.context_explicit {
                if let Some(v) = config.get("diff.context") {
                    match v.trim().parse::<i64>() {
                        Ok(n) if n >= 0 => self.context = n as usize,
                        Ok(_) => {
                            return Err(CliError::fatal(format!(
                                "bad config variable 'diff.context': negative value '{}'",
                                v
                            )));
                        }
                        Err(_) => {
                            return Err(CliError::fatal(format!(
                                "bad numeric config value '{}' for 'diff.context': invalid unit",
                                v
                            )));
                        }
                    }
                }
            }
            if !self.inter_hunk_context_explicit {
                if let Some(v) = config.get("diff.interhunkcontext") {
                    match v.trim().parse::<i64>() {
                        Ok(n) if n >= 0 => self.inter_hunk_context = n as usize,
                        Ok(_) => {
                            return Err(CliError::fatal(format!(
                                "bad config variable 'diff.interhunkcontext': negative value '{}'",
                                v
                            )));
                        }
                        Err(_) => {
                            return Err(CliError::fatal(format!(
                                "bad numeric config value '{}' for 'diff.interhunkcontext': invalid unit",
                                v
                            )));
                        }
                    }
                }
            }
            if !self.algorithm_explicit {
                if let Some(v) = config.get("diff.algorithm") {
                    if let Ok(algo) = parse_diff_algorithm(v.trim()) {
                        self.algorithm = algo;
                    }
                }
            }
            if !self.prefix_explicit {
                if config
                    .get_bool("diff.noprefix")
                    .and_then(|r| r.ok())
                    .unwrap_or(false)
                {
                    self.src_prefix.clear();
                    self.dst_prefix.clear();
                }
            }
            if self.order_file.is_none() {
                if let Some(v) = config.get("diff.orderfile") {
                    if !v.is_empty() {
                        self.order_file = Some(v);
                    }
                }
            }
            if !self.no_relative && self.relative.is_none() {
                if config
                    .get_bool("diff.relative")
                    .and_then(|r| r.ok())
                    .unwrap_or(false)
                {
                    self.relative = Some(None);
                }
            }
            if self.stat_opts.graph_width.is_none() {
                if let Some(v) = config.get("diff.statgraphwidth") {
                    if let Ok(n) = v.trim().parse::<usize>() {
                        self.stat_opts.graph_width = Some(n);
                    }
                }
            }
            if self.ws_error_highlight.is_none() {
                if let Some(v) = config.get("diff.wserrorhighlight") {
                    self.ws_error_highlight = Some(v);
                }
            }
        }

        if !self.indent_heuristic_explicit {
            if let Some(Ok(b)) = config.get_bool("diff.indentheuristic") {
                self.indent_heuristic = b;
            }
        }

        if let Some(cfg_dirstat) = config.get("diff.dirstat") {
            let (base_ds, warnings) = parse_dirstat_params_collect(&cfg_dirstat, DirstatOpts::default());
            if !warnings.is_empty() {
                eprintln!(
                    "warning: Found errors in 'diff.dirstat' config variable:\n{}",
                    warnings.join("\n")
                );
            }
            if self.dirstat.is_some() {
                let mut merged = base_ds;
                for op in &self.dirstat_cli_ops {
                    match op {
                        DirstatCliOp::Enable => {}
                        DirstatCliOp::SetCumulative => merged.cumulative = true,
                        DirstatCliOp::SetFiles => {
                            merged.by_files = true;
                            merged.by_lines = false;
                        }
                        DirstatCliOp::Params(raw) => {
                            let (next, _) = parse_dirstat_params_collect(raw, merged);
                            merged = next;
                        }
                    }
                }
                self.dirstat = Some(merged);
            }
        }

        if self.rename_limit.is_none() {
            if let Some(v) = config.get("diff.renamelimit") {
                if let Ok(n) = v.trim().parse::<usize>() {
                    self.rename_limit = Some(if n == 0 { 32767 } else { n });
                }
            }
        }
        Ok(())
    }

    /// Applies `diff.mnemonicPrefix` prefixes when porcelain and no explicit prefix flag was set.
    pub(crate) fn apply_mnemonic_prefix(&mut self, config: &Config, src_char: &str, dst_char: &str) {
        if self.prefix_explicit || self.plumbing {
            return;
        }
        if config
            .get_bool("diff.noprefix")
            .and_then(|r| r.ok())
            .unwrap_or(false)
        {
            return;
        }
        if config
            .get_bool("diff.mnemonicprefix")
            .and_then(|r| r.ok())
            .unwrap_or(false)
        {
            self.src_prefix = format!("{}/", src_char);
            self.dst_prefix = format!("{}/", dst_char);
        }
    }

    /// Returns whether any output format (other than `-s`) is enabled after applying defaults.
    pub(crate) fn has_any_output_format(&self) -> bool {
        self.patch
            || self.raw
            || self.stat
            || self.numstat
            || self.shortstat
            || self.summary
            || self.name_only
            || self.name_status
            || self.dirstat.is_some()
            || self.check
    }

    /// Resolves effective output format flags, applying the porcelain (`-p`) or plumbing
    /// (`--raw`) default if the user did not explicitly specify any format.
    pub(crate) fn effective_formats(&self, default_patch: bool) -> (bool, bool) {
        if self.any_format_explicit {
            let show_patch = self.patch && !self.no_patch;
            (show_patch, self.raw)
        } else if default_patch {
            (!self.no_patch, false)
        } else {
            (false, !self.no_patch)
        }
    }

    /// Returns whether any whitespace-ignoring diff flag is active (`-w`, `-b`,
    /// `--ignore-space-at-eol`, `--ignore-cr-at-eol`, `--ignore-blank-lines`).
    pub(crate) fn has_whitespace_ignore(&self) -> bool {
        self.ignore_all_space
            || self.ignore_space_change
            || self.ignore_space_at_eol
            || self.ignore_cr_at_eol
            || self.ignore_blank_lines
    }

    /// Returns whether any hunk-ignoring diff flag is active (whitespace/blank-line ignore
    /// flags or `-I<regex>` / `--ignore-matching-lines`).
    pub(crate) fn has_hunk_ignore(&self) -> bool {
        self.has_whitespace_ignore() || !self.ignore_matching_lines.is_empty()
    }

    /// Returns whether blob hunks must be computed for the requested formats and exit-code checks.
    pub(crate) fn needs_hunks(&self, default_patch: bool) -> bool {
        let (show_patch, _) = self.effective_formats(default_patch);
        show_patch
            || self.stat
            || self.numstat
            || self.shortstat
            || self.dirstat.is_some()
            || self.check
            || self.pickaxe_g.is_some()
            || (self.has_hunk_ignore() && (self.quiet || self.exit_code))
    }
}

// ---------------------------------------------------------------------------
// Option parsing (`parse_diff_opt` & `parse_diff_cli_opts`)
// ---------------------------------------------------------------------------

fn parse_diff_algorithm(name: &str) -> Result<DiffAlgorithm, CliError> {
    match name {
        "default" | "myers" => Ok(DiffAlgorithm::Myers),
        "minimal" => Ok(DiffAlgorithm::Minimal),
        "patience" => Ok(DiffAlgorithm::Patience),
        "histogram" => Ok(DiffAlgorithm::Histogram),
        other => Err(CliError::usage(format!(
            "option diff-algorithm accepts \"myers\", \"minimal\", \"patience\" and \"histogram\", not '{}'",
            other
        ))),
    }
}

/// Parses a Git similarity score specification (e.g. `"50"`, `"50%"`, `"05"`, `"100%"`, `"5"`).
///
/// Mirrors Git's `opt_arg` / `parse_rename_score`:
/// - `"50%"` -> 50
/// - `"5"` (1 digit without `%`) -> 50; `"05"` -> 5; `"50"` -> 50; `"100"` -> 100.
fn parse_similarity_score(raw: &str, default: u8) -> Result<u8, CliError> {
    let s = raw.trim();
    if s.is_empty() {
        return Ok(default);
    }
    if let Some(pct_str) = s.strip_suffix('%') {
        let v: u32 = pct_str
            .parse()
            .map_err(|_| CliError::usage(format!("invalid score '{}'", raw)))?;
        if v > 100 {
            return Err(CliError::usage(format!("invalid score '{}'", raw)));
        }
        return Ok(v as u8);
    }
    // Without trailing `%`, Git treats digits as a decimal fraction `.NNN` (unless "100").
    if !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(CliError::usage(format!("invalid score '{}'", raw)));
    }
    if s == "100" {
        return Ok(100);
    }
    let val: u32 = s
        .parse()
        .map_err(|_| CliError::usage(format!("invalid score '{}'", raw)))?;
    let pct = match s.len() {
        1 => val * 10,
        2 => val,
        _ => {
            let mut denom = 1u64;
            for _ in 0..(s.len() - 2) {
                denom = denom.saturating_mul(10);
            }
            ((val as u64) / denom) as u32
        }
    };
    Ok(pct.min(100) as u8)
}

fn parse_break_rewrite_spec(raw: &str) -> Result<BreakRewriteOpts, CliError> {
    if raw.is_empty() {
        return Ok(BreakRewriteOpts::default());
    }
    let mut out = BreakRewriteOpts::default();
    if let Some((left, right)) = raw.split_once('/') {
        if !left.is_empty() {
            out.merge_threshold = parse_similarity_score(left, 60)?;
        }
        if !right.is_empty() {
            out.break_threshold = parse_similarity_score(right, 50)?;
        }
    } else {
        out.merge_threshold = parse_similarity_score(raw, 60)?;
    }
    Ok(out)
}

/// Parses comma-separated `--dirstat` / `-X` / `diff.dirstat` parameters starting from `base`,
/// applying every valid parameter left-to-right and collecting human-readable error lines for
/// all unrecognized or malformed parameters (matching Git 2.39.5's `parse_dirstat_params`).
pub(crate) fn parse_dirstat_params_collect(raw: &str, base: DirstatOpts) -> (DirstatOpts, Vec<String>) {
    let mut ds = base;
    let mut errors = Vec::new();
    if raw.is_empty() {
        return (ds, errors);
    }
    for tok in raw.split(',') {
        match tok {
            "cumulative" => ds.cumulative = true,
            "noncumulative" => ds.cumulative = false,
            "files" => {
                ds.by_files = true;
                ds.by_lines = false;
            }
            "lines" => {
                ds.by_lines = true;
                ds.by_files = false;
            }
            "changes" => {
                ds.by_files = false;
                ds.by_lines = false;
            }
            other => {
                let bytes = other.as_bytes();
                if !bytes.is_empty() && bytes[0].is_ascii_digit() {
                    let mut i = 0;
                    let mut whole: u64 = 0;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        whole = whole
                            .saturating_mul(10)
                            .saturating_add((bytes[i] - b'0') as u64);
                        i += 1;
                    }
                    let mut permille = whole.saturating_mul(10);
                    if i < bytes.len() && bytes[i] == b'.' {
                        i += 1;
                        if i < bytes.len() && bytes[i].is_ascii_digit() {
                            permille = permille.saturating_add((bytes[i] - b'0') as u64);
                            i += 1;
                            while i < bytes.len() && bytes[i].is_ascii_digit() {
                                i += 1;
                            }
                        }
                    }
                    if i != bytes.len() {
                        errors.push(format!(
                            "  Failed to parse dirstat cut-off percentage '{}'",
                            other
                        ));
                    } else {
                        ds.permille = permille.min(u32::MAX as u64) as u32;
                    }
                } else {
                    errors.push(format!("  Unknown dirstat parameter '{}'", other));
                }
            }
        }
    }
    (ds, errors)
}

/// Strictly parses CLI `--dirstat=<params>` / `-X<params>`, failing loudly with all unrecognized
/// parameters listed and mentioning `--dirstat`.
fn parse_dirstat_cli_params(raw: &str, base: DirstatOpts) -> Result<DirstatOpts, CliError> {
    let (ds, errors) = parse_dirstat_params_collect(raw, base);
    if !errors.is_empty() {
        return Err(CliError::fatal(format!(
            "Failed to parse --dirstat/-X option parameter:\n{}",
            errors.join("\n")
        )));
    }
    Ok(ds)
}

fn parse_stat_spec(raw: &str, opts: &mut StatOpts) -> Result<(), CliError> {
    let parts: Vec<&str> = raw.split(',').collect();
    if let Some(&w) = parts.first() {
        if !w.is_empty() {
            opts.width = Some(
                w.parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid --stat width '{}'", w)))?,
            );
        }
    }
    if let Some(&nw) = parts.get(1) {
        if !nw.is_empty() {
            opts.name_width = Some(
                nw.parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid --stat name width '{}'", nw)))?,
            );
        }
    }
    if let Some(&cnt) = parts.get(2) {
        if !cnt.is_empty() {
            opts.count = Some(
                cnt.parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid --stat count '{}'", cnt)))?,
            );
        }
    }
    Ok(())
}

fn parse_usize_opt(flag: &str, val: &str) -> Result<usize, CliError> {
    val.parse::<usize>()
        .map_err(|_| CliError::usage(format!("option `{}` expects a numerical value, got '{}'", flag, val)))
}

fn take_next_arg<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str, CliError> {
    if *idx + 1 >= args.len() {
        if let Some(ch) = flag
            .strip_prefix('-')
            .filter(|s| s.len() == 1 && !s.starts_with('-'))
        {
            return Err(CliError::usage(format!("switch `{}' requires a value", ch)));
        }
        return Err(CliError::usage(format!("option `{}` requires a value", flag)));
    }
    *idx += 1;
    Ok(args[*idx].as_str())
}

/// Attempts to parse one diff CLI option at `args[*idx]`, advancing `*idx` and returning
/// `Ok(true)` if consumed or `Ok(false)` if not a recognized diff flag.
pub fn parse_diff_opt(
    args: &[String],
    idx: &mut usize,
    opts: &mut DiffCliOpts,
) -> Result<bool, CliError> {
    if *idx >= args.len() {
        return Ok(false);
    }
    let arg = args[*idx].as_str();
    if arg == "--" || arg == "-" || !arg.starts_with('-') {
        return Ok(false);
    }

    // Long options (`--...`)
    if arg.starts_with("--") {
        match arg {
            "--cached" | "--staged" => {
                opts.cached = true;
            }
            "--no-index" => {
                opts.no_index = true;
            }
            "--patch" => {
                opts.patch = true;
                opts.no_patch = false;
                opts.any_format_explicit = true;
            }
            "--no-patch" => {
                opts.patch = false;
                opts.no_patch = true;
                opts.any_format_explicit = true;
            }
            "--raw" => {
                opts.raw = true;
                opts.any_format_explicit = true;
            }
            "--patch-with-raw" => {
                opts.raw = true;
                opts.patch = true;
                opts.no_patch = false;
                opts.any_format_explicit = true;
            }
            "--patch-with-stat" => {
                opts.stat = true;
                opts.patch = true;
                opts.no_patch = false;
                opts.any_format_explicit = true;
            }
            "--stat" => {
                opts.stat = true;
                opts.any_format_explicit = true;
            }
            "--compact-summary" => {
                opts.stat = true;
                opts.stat_opts.compact_summary = true;
                opts.any_format_explicit = true;
            }
            "--numstat" => {
                opts.numstat = true;
                opts.any_format_explicit = true;
            }
            "--shortstat" => {
                opts.shortstat = true;
                opts.any_format_explicit = true;
            }
            "--summary" => {
                opts.summary = true;
                opts.any_format_explicit = true;
            }
            "--name-only" => {
                opts.name_only = true;
                opts.any_format_explicit = true;
            }
            "--name-status" => {
                opts.name_status = true;
                opts.any_format_explicit = true;
            }
            "--dirstat" => {
                if opts.dirstat.is_none() {
                    opts.dirstat = Some(DirstatOpts::default());
                }
                opts.dirstat_cli_ops.push(DirstatCliOp::Enable);
                opts.any_format_explicit = true;
            }
            "--cumulative" => {
                let mut ds = opts.dirstat.unwrap_or_default();
                ds.cumulative = true;
                opts.dirstat = Some(ds);
                opts.dirstat_cli_ops.push(DirstatCliOp::SetCumulative);
                opts.any_format_explicit = true;
            }
            "--dirstat-by-file" => {
                let mut ds = opts.dirstat.unwrap_or_default();
                ds.by_files = true;
                ds.by_lines = false;
                opts.dirstat = Some(ds);
                opts.dirstat_cli_ops.push(DirstatCliOp::SetFiles);
                opts.any_format_explicit = true;
            }
            "--check" => {
                opts.check = true;
                opts.any_format_explicit = true;
            }
            "--exit-code" => {
                opts.exit_code = true;
            }
            "--quiet" => {
                opts.quiet = true;
                opts.exit_code = true;
            }
            "--unified" => {
                opts.context = 3;
                opts.context_explicit = true;
                opts.patch = true;
                opts.no_patch = false;
                opts.any_format_explicit = true;
            }
            "--function-context" => {
                opts.function_context = true;
            }
            "--patience" => {
                opts.algorithm = DiffAlgorithm::Patience;
                opts.algorithm_explicit = true;
                opts.anchored.clear();
            }
            "--histogram" => {
                opts.algorithm = DiffAlgorithm::Histogram;
                opts.algorithm_explicit = true;
                opts.anchored.clear();
            }
            "--minimal" => {
                opts.algorithm = DiffAlgorithm::Minimal;
                opts.algorithm_explicit = true;
                opts.anchored.clear();
            }
            "--myers" => {
                opts.algorithm = DiffAlgorithm::Myers;
                opts.algorithm_explicit = true;
                opts.anchored.clear();
            }
            "--indent-heuristic" => {
                opts.indent_heuristic = true;
                opts.indent_heuristic_explicit = true;
            }
            "--no-indent-heuristic" => {
                opts.indent_heuristic = false;
                opts.indent_heuristic_explicit = true;
            }
            "--text" => {
                opts.text = true;
            }
            "--irreversible-delete" => {
                opts.irreversible_delete = true;
            }
            "--ignore-all-space" => {
                opts.ignore_all_space = true;
            }
            "--ignore-space-change" => {
                opts.ignore_space_change = true;
            }
            "--ignore-space-at-eol" => {
                opts.ignore_space_at_eol = true;
            }
            "--ignore-blank-lines" => {
                opts.ignore_blank_lines = true;
            }
            "--ignore-cr-at-eol" => {
                opts.ignore_cr_at_eol = true;
            }
            "--find-renames" => {
                opts.no_renames = false;
                opts.detect_renames = Some(50);
            }
            "--no-renames" => {
                opts.no_renames = true;
                opts.detect_renames = None;
                opts.detect_copies = None;
            }
            "--find-copies" => {
                opts.no_renames = false;
                if opts.detect_copies.is_some() {
                    opts.find_copies_harder = true;
                }
                opts.detect_copies = Some(50);
                if opts.detect_renames.is_none() {
                    opts.detect_renames = Some(50);
                }
            }
            "--find-copies-harder" => {
                opts.no_renames = false;
                opts.find_copies_harder = true;
                if opts.detect_copies.is_none() {
                    opts.detect_copies = Some(50);
                }
                if opts.detect_renames.is_none() {
                    opts.detect_renames = Some(50);
                }
            }
            "--break-rewrites" => {
                opts.break_rewrites = Some(BreakRewriteOpts::default());
            }
            "--binary" => {
                opts.binary = true;
                opts.full_index = true;
                opts.patch = true;
                opts.no_patch = false;
                opts.any_format_explicit = true;
            }
            "--full-index" => {
                opts.full_index = true;
            }
            "--abbrev" => {
                opts.no_abbrev = false;
                opts.abbrev = Some(7);
            }
            "--no-abbrev" => {
                opts.no_abbrev = true;
                opts.abbrev = Some(40);
            }
            "--relative" => {
                opts.no_relative = false;
                opts.relative = Some(None);
            }
            "--no-relative" => {
                opts.no_relative = true;
                opts.relative = None;
            }
            "--no-prefix" => {
                opts.src_prefix.clear();
                opts.dst_prefix.clear();
                opts.prefix_explicit = true;
            }
            "--default-prefix" => {
                opts.src_prefix = "a/".to_string();
                opts.dst_prefix = "b/".to_string();
                opts.prefix_explicit = true;
            }
            "--word-diff" => {
                opts.word_diff = Some(WordDiffMode::Plain);
            }
            "--color-words" => {
                opts.word_diff = Some(WordDiffMode::Color);
                opts.color = true;
            }
            "--color" => {
                opts.color = true;
            }
            "--no-color" => {
                opts.color = false;
            }
            "--color-moved" => {
                opts.color_moved = Some("default".to_string());
            }
            "--no-color-moved" => {
                opts.color_moved = None;
            }
            "--no-color-moved-ws" => {
                opts.color_moved_ws = None;
            }
            "--pickaxe-regex" => {
                opts.pickaxe_regex = true;
            }
            "--pickaxe-all" => {
                opts.pickaxe_all = true;
            }
            "--root" => {
                opts.root = true;
                opts.root_explicit = true;
            }
            "--no-root" => {
                opts.root = false;
                opts.root_explicit = true;
            }
            "--no-commit-id" => {
                opts.no_commit_id = true;
            }
            "--always" => {
                opts.always = true;
            }
            "--stdin" => {
                opts.stdin = true;
            }
            "--cc" => {
                opts.apply_diff_merges_mode(DiffMergesMode::DenseCombined, false);
            }
            "--combined-all-paths" => {
                opts.combined_all_paths = true;
            }
            "--first-parent" => {
                opts.apply_diff_merges_mode(DiffMergesMode::FirstParent, false);
            }
            "--remerge-diff" => {
                opts.apply_diff_merges_mode(DiffMergesMode::Remerge, false);
            }
            "--no-remerge-diff" => {
                opts.apply_diff_merges_mode(DiffMergesMode::Off, false);
            }
            "--no-diff-merges" => {
                opts.apply_diff_merges_mode(DiffMergesMode::Off, false);
            }
            "--merge-base" => {
                opts.merge_base = true;
            }
            "--oneline" => {
                opts.pretty = Some("oneline".to_string());
            }
            "--pretty" => {
                opts.pretty = Some("medium".to_string());
            }
            "--notes" => {
                opts.notes = Some(Some(String::new()));
            }
            "--no-notes" => {
                opts.notes = Some(None);
            }
            "--abbrev-commit" => {
                opts.abbrev_commit = Some(true);
            }
            "--no-abbrev-commit" => {
                opts.abbrev_commit = Some(false);
            }
            "--base" => {
                opts.stage_filter = Some(1);
            }
            "--ours" => {
                opts.stage_filter = Some(2);
            }
            "--theirs" => {
                opts.stage_filter = Some(3);
            }
            "--ita-invisible-in-index" => {
                opts.ita_invisible_in_index = true;
            }
            "--ita-visible-in-index" => {
                opts.ita_invisible_in_index = false;
            }
            "--ignore-submodules" => {
                opts.ignore_submodules = Some("all".to_string());
            }
            "--textconv" => {
                opts.allow_textconv = true;
            }
            "--no-textconv" => {
                opts.allow_textconv = false;
            }
            "--ext-diff" | "--no-ext-diff" | "--no-renames-copy" => {}
            _ => {
                if let Some(val) = arg.strip_prefix("--unified=") {
                    opts.context = parse_usize_opt("--unified", val)?;
                    opts.context_explicit = true;
                    opts.patch = true;
                    opts.no_patch = false;
                    opts.any_format_explicit = true;
                } else if arg == "--inter-hunk-context" {
                    let val = take_next_arg(args, idx, "--inter-hunk-context")?;
                    opts.inter_hunk_context = parse_usize_opt("--inter-hunk-context", val)?;
                    opts.inter_hunk_context_explicit = true;
                } else if let Some(val) = arg.strip_prefix("--inter-hunk-context=") {
                    opts.inter_hunk_context = parse_usize_opt("--inter-hunk-context", val)?;
                    opts.inter_hunk_context_explicit = true;
                } else if let Some(val) = arg.strip_prefix("--diff-merges=") {
                    let mode = parse_diff_merges_value(val, false)?;
                    opts.apply_diff_merges_mode(mode, mode != DiffMergesMode::Off);
                } else if arg == "--diff-algorithm" {
                    let val = take_next_arg(args, idx, "--diff-algorithm")?;
                    opts.algorithm = parse_diff_algorithm(val)?;
                    opts.algorithm_explicit = true;
                    opts.anchored.clear();
                } else if let Some(val) = arg.strip_prefix("--diff-algorithm=") {
                    opts.algorithm = parse_diff_algorithm(val)?;
                    opts.algorithm_explicit = true;
                    opts.anchored.clear();
                } else if arg == "--anchored" {
                    let val = take_next_arg(args, idx, "--anchored")?;
                    opts.anchored.push(val.to_string());
                    opts.algorithm_explicit = true;
                } else if let Some(val) = arg.strip_prefix("--anchored=") {
                    opts.anchored.push(val.to_string());
                    opts.algorithm_explicit = true;
                } else if let Some(val) = arg.strip_prefix("--find-renames=") {
                    opts.no_renames = false;
                    opts.detect_renames = Some(parse_similarity_score(val, 50)?);
                } else if let Some(val) = arg.strip_prefix("--find-copies=") {
                    opts.no_renames = false;
                    opts.detect_copies = Some(parse_similarity_score(val, 50)?);
                    if opts.detect_renames.is_none() {
                        opts.detect_renames = opts.detect_copies;
                    }
                } else if let Some(val) = arg.strip_prefix("--break-rewrites=") {
                    opts.break_rewrites = Some(parse_break_rewrite_spec(val)?);
                } else if let Some(val) = arg.strip_prefix("--stat=") {
                    opts.stat = true;
                    opts.any_format_explicit = true;
                    parse_stat_spec(val, &mut opts.stat_opts)?;
                } else if let Some(val) = arg.strip_prefix("--stat-width=") {
                    opts.stat = true;
                    opts.any_format_explicit = true;
                    opts.stat_opts.width = Some(parse_usize_opt("--stat-width", val)?);
                } else if let Some(val) = arg.strip_prefix("--stat-name-width=") {
                    opts.stat = true;
                    opts.any_format_explicit = true;
                    opts.stat_opts.name_width = Some(parse_usize_opt("--stat-name-width", val)?);
                } else if let Some(val) = arg.strip_prefix("--stat-graph-width=") {
                    opts.stat = true;
                    opts.any_format_explicit = true;
                    opts.stat_opts.graph_width = Some(parse_usize_opt("--stat-graph-width", val)?);
                } else if let Some(val) = arg.strip_prefix("--stat-count=") {
                    opts.stat = true;
                    opts.any_format_explicit = true;
                    opts.stat_opts.count = Some(parse_usize_opt("--stat-count", val)?);
                } else if let Some(val) = arg.strip_prefix("--dirstat=") {
                    let base = opts.dirstat.unwrap_or_default();
                    opts.dirstat = Some(parse_dirstat_cli_params(val, base)?);
                    opts.dirstat_cli_ops.push(DirstatCliOp::Params(val.to_string()));
                    opts.any_format_explicit = true;
                } else if let Some(val) = arg.strip_prefix("--dirstat-by-file=") {
                    let mut base = opts.dirstat.unwrap_or_default();
                    base.by_files = true;
                    base.by_lines = false;
                    opts.dirstat = Some(parse_dirstat_cli_params(val, base)?);
                    opts.dirstat_cli_ops.push(DirstatCliOp::SetFiles);
                    opts.dirstat_cli_ops.push(DirstatCliOp::Params(val.to_string()));
                    opts.any_format_explicit = true;
                } else if let Some(val) = arg.strip_prefix("--abbrev=") {
                    let n = parse_usize_opt("--abbrev", val)?;
                    opts.no_abbrev = n == 0 || n >= 40;
                    opts.abbrev = Some(if n == 0 { 40 } else { n.clamp(4, 40) });
                } else if let Some(val) = arg.strip_prefix("--relative=") {
                    opts.no_relative = false;
                    opts.relative = Some(Some(val.to_string()));
                } else if let Some(val) = arg.strip_prefix("--src-prefix=") {
                    opts.src_prefix = val.to_string();
                    opts.prefix_explicit = true;
                } else if let Some(val) = arg.strip_prefix("--dst-prefix=") {
                    opts.dst_prefix = val.to_string();
                    opts.prefix_explicit = true;
                } else if arg == "--diff-filter" {
                    let val = take_next_arg(args, idx, "--diff-filter")?;
                    opts.diff_filter = Some(val.to_string());
                } else if let Some(val) = arg.strip_prefix("--diff-filter=") {
                    opts.diff_filter = Some(val.to_string());
                } else if let Some(val) = arg.strip_prefix("--word-diff=") {
                    let mode = match val {
                        "color" => WordDiffMode::Color,
                        "plain" => WordDiffMode::Plain,
                        "porcelain" => WordDiffMode::Porcelain,
                        "none" => WordDiffMode::None,
                        other => {
                            return Err(CliError::usage(format!(
                                "bad argument to --word-diff: '{}'",
                                other
                            )))
                        }
                    };
                    if mode == WordDiffMode::Color {
                        opts.color = true;
                    }
                    opts.word_diff = Some(mode);
                } else if arg == "--word-diff-regex" {
                    let val = take_next_arg(args, idx, "--word-diff-regex")?;
                    opts.word_diff_regex = Some(val.to_string());
                    if opts.word_diff.is_none() || opts.word_diff == Some(WordDiffMode::None) {
                        opts.word_diff = Some(WordDiffMode::Plain);
                    }
                } else if let Some(val) = arg.strip_prefix("--word-diff-regex=") {
                    opts.word_diff_regex = Some(val.to_string());
                    if opts.word_diff.is_none() || opts.word_diff == Some(WordDiffMode::None) {
                        opts.word_diff = Some(WordDiffMode::Plain);
                    }
                } else if let Some(val) = arg.strip_prefix("--color-words=") {
                    opts.word_diff = Some(WordDiffMode::Color);
                    opts.color = true;
                    opts.word_diff_regex = Some(val.to_string());
                } else if let Some(val) = arg.strip_prefix("--color=") {
                    opts.color = matches!(val, "always" | "true" | "yes");
                } else if let Some(val) = arg.strip_prefix("--color-moved=") {
                    match val {
                        "no" => opts.color_moved = None,
                        "default" | "plain" | "blocks" | "zebra" | "dimmed-zebra"
                        | "dimmed_zebra" => {
                            opts.color_moved = Some(val.to_string());
                        }
                        other => {
                            return Err(CliError::fatal(format!(
                                "invalid mode '{}' in --color-moved",
                                other
                            )));
                        }
                    }
                } else if let Some(val) = arg.strip_prefix("--color-moved-ws=") {
                    if val == "no" {
                        opts.color_moved_ws = None;
                    } else {
                        for part in val.split(',') {
                            match part {
                                "no"
                                | "ignore-space-at-eol"
                                | "ignore-space-change"
                                | "ignore-all-space"
                                | "allow-indentation-change" => {}
                                other => {
                                    return Err(CliError::fatal(format!(
                                        "invalid mode '{}' in --color-moved-ws",
                                        other
                                    )));
                                }
                            }
                        }
                        opts.color_moved_ws = Some(val.to_string());
                    }
                } else if let Some(val) = arg.strip_prefix("--ws-error-highlight=") {
                    opts.ws_error_highlight = Some(val.to_string());
                } else if arg == "--find-object" {
                    let val = take_next_arg(args, idx, "--find-object")?;
                    opts.find_object = Some(val.to_string());
                } else if let Some(val) = arg.strip_prefix("--find-object=") {
                    opts.find_object = Some(val.to_string());
                } else if arg == "--rotate-to" {
                    let val = take_next_arg(args, idx, "--rotate-to")?;
                    opts.rotate_to = Some(val.to_string());
                    opts.skip_instead_of_rotate = false;
                } else if let Some(val) = arg.strip_prefix("--rotate-to=") {
                    opts.rotate_to = Some(val.to_string());
                    opts.skip_instead_of_rotate = false;
                } else if arg == "--skip-to" {
                    let val = take_next_arg(args, idx, "--skip-to")?;
                    opts.rotate_to = Some(val.to_string());
                    opts.skip_instead_of_rotate = true;
                } else if let Some(val) = arg.strip_prefix("--skip-to=") {
                    opts.rotate_to = Some(val.to_string());
                    opts.skip_instead_of_rotate = true;
                } else if let Some(val) = arg.strip_prefix("--line-prefix=") {
                    opts.line_prefix = val.to_string();
                } else if arg == "--output" {
                    let val = take_next_arg(args, idx, "--output")?;
                    opts.output_file = Some(val.to_string());
                } else if let Some(val) = arg.strip_prefix("--output=") {
                    opts.output_file = Some(val.to_string());
                } else if arg == "--ignore-matching-lines" {
                    let val = take_next_arg(args, idx, "--ignore-matching-lines")?;
                    crate::cmd::diff_userdiff::PosixRegex::compile(val.as_bytes(), true, false)
                        .map_err(|e| {
                            CliError::usage(format!("invalid regex given to -I: '{}': {}", val, e))
                        })?;
                    opts.ignore_matching_lines.push(val.to_string());
                } else if let Some(val) = arg.strip_prefix("--ignore-matching-lines=") {
                    crate::cmd::diff_userdiff::PosixRegex::compile(val.as_bytes(), true, false)
                        .map_err(|e| {
                            CliError::usage(format!("invalid regex given to -I: '{}': {}", val, e))
                        })?;
                    opts.ignore_matching_lines.push(val.to_string());
                } else if let Some(val) = arg.strip_prefix("--notes=") {
                    opts.notes = Some(Some(val.to_string()));
                } else if let Some(val) = arg.strip_prefix("--pretty=") {
                    opts.pretty = Some(val.to_string());
                } else if let Some(val) = arg.strip_prefix("--format=") {
                    opts.pretty = Some(val.to_string());
                } else if let Some(val) = arg.strip_prefix("--ignore-submodules=") {
                    opts.ignore_submodules = Some(val.to_string());
                } else if arg.starts_with("--submodule=") || arg == "--submodule" {
                    // Accepted passively.
                } else {
                    return Ok(false);
                }
            }
        }
        *idx += 1;
        return Ok(true);
    }

    // Short options (`-x`, `-U3`, `-M50%`, `-rt`, `-CC`, `-D`, etc.)
    let chars: Vec<char> = arg[1..].chars().collect();
    if chars.is_empty() {
        return Ok(false);
    }

    // First check whether the first character is a recognized short diff flag.
    if !is_short_diff_flag(chars[0]) {
        return Ok(false);
    }

    let mut ci = 0;
    while ci < chars.len() {
        let ch = chars[ci];
        let rest: String = chars[ci + 1..].iter().collect();
        match ch {
            'p' | 'u' => {
                opts.patch = true;
                opts.no_patch = false;
                opts.any_format_explicit = true;
                ci += 1;
            }
            's' => {
                opts.patch = false;
                opts.no_patch = true;
                opts.any_format_explicit = true;
                ci += 1;
            }
            'r' => {
                opts.recursive = true;
                ci += 1;
            }
            't' => {
                opts.show_trees = true;
                opts.recursive = true;
                ci += 1;
            }
            'R' => {
                opts.reverse = true;
                ci += 1;
            }
            'z' => {
                opts.nul_terminated = true;
                ci += 1;
            }
            'a' => {
                opts.text = true;
                ci += 1;
            }
            'D' => {
                opts.irreversible_delete = true;
                ci += 1;
            }
            'w' => {
                opts.ignore_all_space = true;
                ci += 1;
            }
            'b' => {
                opts.ignore_space_change = true;
                ci += 1;
            }
            'W' => {
                opts.function_context = true;
                ci += 1;
            }
            'c' => {
                opts.apply_diff_merges_mode(DiffMergesMode::Combined, false);
                ci += 1;
            }
            'm' => {
                opts.flag_m = true;
                opts.apply_diff_merges_mode(DiffMergesMode::Default, false);
                ci += 1;
            }
            'v' => {
                if opts.pretty.is_none() {
                    opts.pretty = Some("medium".to_string());
                }
                ci += 1;
            }
            'q' => {
                opts.diff_files_quiet = true;
                ci += 1;
            }
            '0' => {
                opts.stage_filter = Some(0);
                ci += 1;
            }
            '1' => {
                opts.stage_filter = Some(1);
                ci += 1;
            }
            '2' => {
                opts.stage_filter = Some(2);
                ci += 1;
            }
            '3' => {
                opts.stage_filter = Some(3);
                ci += 1;
            }
            'U' => {
                if !rest.is_empty() {
                    opts.context = parse_usize_opt("-U", &rest)?;
                } else {
                    opts.context = 3;
                }
                opts.context_explicit = true;
                opts.patch = true;
                opts.no_patch = false;
                opts.any_format_explicit = true;
                break;
            }
            'I' => {
                let val_str = if !rest.is_empty() {
                    rest
                } else {
                    take_next_arg(args, idx, "-I")?.to_string()
                };
                crate::cmd::diff_userdiff::PosixRegex::compile(val_str.as_bytes(), true, false)
                    .map_err(|e| {
                        CliError::usage(format!("invalid regex given to -I: '{}': {}", val_str, e))
                    })?;
                opts.ignore_matching_lines.push(val_str);
                break;
            }
            'M' => {
                opts.no_renames = false;
                if rest.is_empty() {
                    opts.detect_renames = Some(50);
                    ci += 1;
                } else if rest.chars().next().map_or(false, |c| c.is_ascii_digit() || c == '%') {
                    opts.detect_renames = Some(parse_similarity_score(&rest, 50)?);
                    break;
                } else {
                    opts.detect_renames = Some(50);
                    ci += 1;
                }
            }
            'C' => {
                opts.no_renames = false;
                if opts.detect_copies.is_some() {
                    opts.find_copies_harder = true;
                }
                if rest.is_empty() {
                    opts.detect_copies = Some(50);
                    if opts.detect_renames.is_none() {
                        opts.detect_renames = Some(50);
                    }
                    ci += 1;
                } else if rest.chars().next().map_or(false, |c| c.is_ascii_digit() || c == '%') {
                    let score = parse_similarity_score(&rest, 50)?;
                    opts.detect_copies = Some(score);
                    if opts.detect_renames.is_none() {
                        opts.detect_renames = Some(score);
                    }
                    break;
                } else {
                    opts.detect_copies = Some(50);
                    if opts.detect_renames.is_none() {
                        opts.detect_renames = Some(50);
                    }
                    ci += 1;
                }
            }
            'B' => {
                if rest.is_empty() {
                    opts.break_rewrites = Some(BreakRewriteOpts::default());
                    ci += 1;
                } else if rest
                    .chars()
                    .next()
                    .map_or(false, |c| c.is_ascii_digit() || c == '/' || c == '%')
                {
                    opts.break_rewrites = Some(parse_break_rewrite_spec(&rest)?);
                    break;
                } else {
                    opts.break_rewrites = Some(BreakRewriteOpts::default());
                    ci += 1;
                }
            }
            'S' => {
                let val_str = if !rest.is_empty() {
                    rest
                } else {
                    take_next_arg(args, idx, "-S")?.to_string()
                };
                opts.pickaxe_s = Some(val_str);
                break;
            }
            'G' => {
                let val_str = if !rest.is_empty() {
                    rest
                } else {
                    take_next_arg(args, idx, "-G")?.to_string()
                };
                opts.pickaxe_g = Some(val_str);
                break;
            }
            'O' => {
                let val_str = if !rest.is_empty() {
                    rest
                } else {
                    take_next_arg(args, idx, "-O")?.to_string()
                };
                opts.order_file = Some(val_str);
                break;
            }
            'X' => {
                if rest.is_empty() {
                    if opts.dirstat.is_none() {
                        opts.dirstat = Some(DirstatOpts::default());
                    }
                    opts.dirstat_cli_ops.push(DirstatCliOp::Enable);
                    opts.any_format_explicit = true;
                    ci += 1;
                } else {
                    let base = opts.dirstat.unwrap_or_default();
                    opts.dirstat = Some(parse_dirstat_cli_params(&rest, base)?);
                    opts.dirstat_cli_ops.push(DirstatCliOp::Params(rest));
                    opts.any_format_explicit = true;
                    break;
                }
            }
            'l' => {
                let val_str = if !rest.is_empty() {
                    rest
                } else {
                    take_next_arg(args, idx, "-l")?.to_string()
                };
                let n = parse_usize_opt("-l", &val_str)?;
                opts.rename_limit = Some(if n == 0 { 32767 } else { n });
                break;
            }
            other => {
                return Err(CliError::usage(format!("invalid option: -{}", other)));
            }
        }
    }

    *idx += 1;
    Ok(true)
}

fn is_short_diff_flag(c: char) -> bool {
    matches!(
        c,
        'p' | 'u'
            | 's'
            | 'r'
            | 't'
            | 'R'
            | 'z'
            | 'a'
            | 'D'
            | 'w'
            | 'b'
            | 'W'
            | 'c'
            | 'm'
            | 'v'
            | 'q'
            | '0'
            | '1'
            | '2'
            | '3'
            | 'U'
            | 'I'
            | 'M'
            | 'C'
            | 'B'
            | 'S'
            | 'G'
            | 'O'
            | 'X'
            | 'l'
    )
}

/// Parses diff CLI options from `args`, returning `(opts, remaining_args)`.
///
/// Stops parsing options at `--` (preserving `--` and any subsequent pathspec arguments in
/// `remaining_args` so callers can distinguish revision operands from pathspecs).
pub fn parse_diff_cli_opts(args: &[String]) -> Result<(DiffCliOpts, Vec<String>), CliError> {
    let mut opts = DiffCliOpts::default();
    let mut rem = Vec::new();
    let mut i = 0;
    let mut after_dd = false;

    while i < args.len() {
        if after_dd {
            rem.push(args[i].clone());
            i += 1;
            continue;
        }
        if args[i] == "--" {
            after_dd = true;
            rem.push(args[i].clone());
            i += 1;
            continue;
        }
        if parse_diff_opt(args, &mut i, &mut opts)? {
            continue;
        }
        if args[i].starts_with('-') && args[i] != "-" {
            return Err(CliError::usage(format!("unrecognized argument: {}", args[i])));
        }
        rem.push(args[i].clone());
        i += 1;
    }

    Ok((opts, rem))
}

// ---------------------------------------------------------------------------
// Extra blob store & mode helpers
// ---------------------------------------------------------------------------

/// How the new side of an external diff is stored:
/// - `Worktree`: the path is a real file under the worktree.
/// - `Odb`: the content must be materialized from the object database to a temporary file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExternalNewSide {
    Worktree,
    Odb,
}

/// Process context for Git's `GIT_EXTERNAL_DIFF` / `diff.external` extension program.
#[derive(Clone, Debug)]
pub(crate) struct ExternalDiffContext {
    /// Repository top (or git dir for a bare repo), used as the child's working directory.
    pub(crate) cwd: PathBuf,
    /// Value exported as `GIT_PREFIX` (the caller's repository-relative prefix).
    pub(crate) prefix: String,
    /// True for `--no-index` diffs: both files are literal filesystem paths and hashes are null.
    pub(crate) no_index: bool,
    /// Where the new side lives.
    pub(crate) new_side: ExternalNewSide,
    /// Active `--relative[=<dir>]` prefix, used to reconstruct repo-relative worktree paths.
    pub(crate) relative_prefix: String,
}

/// Side-channel storage for blobs that live in the working tree or `--no-index` paths rather
/// than the repository ODB, plus the set of paths whose worktree side is dirty (so `--raw`
/// emits an all-zero destination OID while `-p` emits the real blob OID).
#[derive(Clone, Debug, Default)]
pub(crate) struct DiffExtra {
    /// Blobs keyed by their Git blob ObjectId.
    pub(crate) blobs: HashMap<ObjectId, Vec<u8>>,
    /// Paths whose new side is a dirty worktree file (`--raw` prints zero dst OID).
    pub(crate) dirty_worktree_new: HashSet<Vec<u8>>,
    /// True for `--no-index` diffs (`--raw` prints zero old and new OIDs while `-p` prints real OIDs).
    pub(crate) no_index: bool,
    /// Paths that were broken by `-B` (`rewrite` in `--summary` / `B` in `--diff-filter`).
    pub(crate) broken_rewrites: HashMap<Vec<u8>, u8>,
    /// Optional `.gitattributes` stack. Loaded for worktree/index diffs, and for tree-to-tree
    /// diffs ONLY when patch, `--check`, or combined-patch formatting is active (never for
    /// `--shortstat`/`--stat`/`--raw`/`--name-only`, strictly preserving 0-byte worktree reads).
    pub(crate) attrs: Option<AttributeStack>,
    /// Pre-rendered combined `--cc`/`--combined` patches for unmerged index entries in `git diff`.
    pub(crate) unmerged_combined: HashMap<Vec<u8>, Vec<u8>>,
    /// Extra `remerge CONFLICT ...` header lines emitted by `--remerge-diff` keyed by
    /// `old_path.or(new_path)` (printed after `diff --git` + rename/copy lines and before
    /// `index`/`---`/`+++`).
    pub(crate) remerge_headers: HashMap<Vec<u8>, Vec<String>>,
    /// External-diff process context. `Some` only for diff-family commands that should honor
    /// `GIT_EXTERNAL_DIFF` / `diff.external` (worktree, index, and `--no-index` diffs).
    pub(crate) external_diff: Option<ExternalDiffContext>,
}

/// Loads `.gitattributes` for a worktree repository (global + root `.gitattributes` +
/// `<common_dir>/info/attributes`). For tree-to-tree diffs, callers MUST invoke this ONLY when
/// patch, `--check`, or combined-patch formatting is active (never for `--shortstat`/`--stat`/
/// `--raw`/`--name-only`), preserving 0-byte worktree reads.
pub(crate) fn load_worktree_attrs(repo: &Repo) -> Option<AttributeStack> {
    let mut stack = AttributeStack::new();
    let _ = stack.load_global(repo.config());
    if let Ok(wt) = repo.work_tree() {
        let root_attr = wt.join(".gitattributes");
        if root_attr.is_file() {
            let _ = stack.add_file(Path::new(""), &root_attr);
        }
    }
    let _ = stack.add_info_attributes(repo.paths());
    Some(stack)
}

impl DiffExtra {
    pub(crate) fn insert_blob(&mut self, data: Vec<u8>) -> ObjectId {
        let id = hash_object(ObjectKind::Blob, &data);
        self.blobs.entry(id).or_insert(data);
        id
    }

    pub(crate) fn read_payload(
        &self,
        odb: Option<&Odb>,
        mode: Option<u32>,
        id: Option<&ObjectId>,
    ) -> Option<Vec<u8>> {
        let oid = id?;
        if let Some(m) = mode {
            if (m & 0o170000) == 0o160000 {
                return Some(format!("Subproject commit {}\n", oid.to_hex()).into_bytes());
            }
            if (m & 0o170000) == 0o040000 {
                return Some(Vec::new());
            }
        }
        if let Some(bytes) = self.blobs.get(oid) {
            return Some(bytes.clone());
        }
        let odb = odb?;
        let obj = odb.read(oid).ok().flatten()?;
        if obj.kind() == ObjectKind::Blob {
            Some(obj.into_data())
        } else {
            None
        }
    }

    /// Reads the blob payload when `need_hunks` is true, returning a fatal error if an expected
    /// blob OID (such as a bogus all-zero SHA-1 in a corrupt tree) cannot be read from the ODB.
    pub(crate) fn require_payload(
        &self,
        odb: Option<&Odb>,
        mode: Option<u32>,
        id: Option<&ObjectId>,
    ) -> Result<Vec<u8>, CliError> {
        let Some(oid) = id else {
            return Ok(Vec::new());
        };
        if let Some(m) = mode {
            if (m & 0o170000) == 0o160000 {
                return Ok(format!("Subproject commit {}\n", oid.to_hex()).into_bytes());
            }
            if (m & 0o170000) == 0o040000 {
                return Ok(Vec::new());
            }
        }
        if let Some(bytes) = self.blobs.get(oid) {
            return Ok(bytes.clone());
        }
        let odb = odb.ok_or_else(|| CliError::fatal(format!("unable to read {}", oid)))?;
        let obj = odb
            .read(oid)?
            .ok_or_else(|| CliError::fatal(format!("unable to read {}", oid)))?;
        if obj.kind() == ObjectKind::Blob {
            Ok(obj.into_data())
        } else {
            Err(CliError::fatal(format!("object {} is not a blob", oid)))
        }
    }

    pub(crate) fn payload_size(
        &self,
        odb: Option<&Odb>,
        mode: Option<u32>,
        id: Option<&ObjectId>,
    ) -> Option<u64> {
        let oid = id?;
        if let Some(m) = mode {
            if (m & 0o170000) == 0o160000 {
                return Some(format!("Subproject commit {}\n", oid.to_hex()).len() as u64);
            }
        }
        if let Some(bytes) = self.blobs.get(oid) {
            return Some(bytes.len() as u64);
        }
        let odb = odb?;
        odb.read_header(oid).ok().flatten().map(|(_, sz)| sz)
    }
}

/// Checks if a file mode represents a gitlink (`160000`).
#[inline]
pub(crate) fn is_gitlink_mode(mode: Option<u32>) -> bool {
    mode.map_or(false, |m| (m & 0o170000) == 0o160000)
}

/// Checks if a file mode represents a tree/directory (`040000`).
#[inline]
pub(crate) fn is_tree_mode(mode: Option<u32>) -> bool {
    mode.map_or(false, |m| (m & 0o170000) == 0o040000)
}

/// Checks if a file mode represents a symlink (`120000`).
#[inline]
pub(crate) fn is_symlink_mode(mode: Option<u32>) -> bool {
    mode.map_or(false, |m| (m & 0o170000) == 0o120000)
}

// ---------------------------------------------------------------------------
// Non-rename diffcore transforms
// ---------------------------------------------------------------------------

/// Evaluates `.gitattributes` `diff` / `binary` and `diff.<driver>.binary` config for a single
/// regular-file `path`. Returns `Some(true)` if forced binary, `Some(false)` if forced text, or
/// `None` if unspecified.
pub(crate) fn path_binary_attribute(
    attrs: &AttributeStack,
    config: Option<&Config>,
    path: &[u8],
) -> Option<bool> {
    if path.is_empty() {
        return None;
    }
    match attrs.get(path, "diff") {
        AttributeValue::Unset => Some(true),
        AttributeValue::Set => Some(false),
        AttributeValue::Value(driver) => {
            let key = format!("diff.{}.binary", driver);
            config
                .and_then(|c| c.get_bool(&key))
                .and_then(|r| r.ok())
        }
        AttributeValue::Unspecified => match attrs.get(path, "binary") {
            AttributeValue::Set => Some(true),
            _ => None,
        },
    }
}

/// Applies `.gitattributes` `diff` / `binary` and `diff.<driver>.binary` config overrides to
/// regular files. Symlinks (`120000`), gitlinks (`160000`), trees (`040000`), and `-a`/`--text`
/// diffs never consult userdiff binary config by path (see `t4011.8`).
pub(crate) fn apply_binary_attributes(
    files: &mut [DiffFile],
    extra: &DiffExtra,
    config: Option<&Config>,
    opts: &DiffCliOpts,
) {
    if opts.text {
        return;
    }
    let Some(attrs) = extra.attrs.as_ref() else {
        return;
    };
    for f in files.iter_mut() {
        // Symlinks, gitlinks, trees, and unmerged entries do NOT respect userdiff binary config.
        if f.status == DiffStatus::Unmerged
            || is_symlink_mode(f.old_mode)
            || is_symlink_mode(f.new_mode)
            || is_gitlink_mode(f.old_mode)
            || is_gitlink_mode(f.new_mode)
            || is_tree_mode(f.old_mode)
            || is_tree_mode(f.new_mode)
        {
            continue;
        }
        let path = f
            .new_path
            .as_deref()
            .or(f.old_path.as_deref())
            .unwrap_or(b"");
        if let Some(is_bin) = path_binary_attribute(attrs, config, path) {
            f.binary = is_bin;
            if is_bin {
                f.hunks.clear();
            }
        }
    }
}

/// Reverses every diff entry and hunk (`-R`).
pub(crate) fn apply_reverse(files: &mut [DiffFile]) {
    for f in files.iter_mut() {
        std::mem::swap(&mut f.old_path, &mut f.new_path);
        std::mem::swap(&mut f.old_mode, &mut f.new_mode);
        std::mem::swap(&mut f.old_id, &mut f.new_id);
        f.status = match f.status {
            DiffStatus::Added => DiffStatus::Deleted,
            DiffStatus::Deleted => DiffStatus::Added,
            other => other,
        };
        for h in &mut f.hunks {
            std::mem::swap(&mut h.old_start, &mut h.new_start);
            std::mem::swap(&mut h.old_count, &mut h.new_count);
            for l in &mut h.lines {
                l.kind = match l.kind {
                    LineKind::Added => LineKind::Removed,
                    LineKind::Removed => LineKind::Added,
                    LineKind::Context => LineKind::Context,
                };
            }
            // Re-order contiguous `+`/`-` runs so `-` always precedes `+` in unified hunks.
            let mut i = 0;
            while i < h.lines.len() {
                if h.lines[i].kind == LineKind::Context {
                    i += 1;
                    continue;
                }
                let start = i;
                while i < h.lines.len() && h.lines[i].kind != LineKind::Context {
                    i += 1;
                }
                let mut rems = Vec::new();
                let mut adds = Vec::new();
                for l in h.lines[start..i].iter().cloned() {
                    if l.kind == LineKind::Removed {
                        rems.push(l);
                    } else {
                        adds.push(l);
                    }
                }
                for (slot, item) in h.lines[start..i].iter_mut().zip(rems.into_iter().chain(adds)) {
                    *slot = item;
                }
            }
        }
    }
}

/// Strips a `--relative` prefix from `path`, matching upstream Git's `relative_path` behavior:
/// - If `rel_prefix` ends with `/` (e.g. from `--relative` in `subdir/` or `--relative=subdir/`),
///   requires exact prefix match and strips `rel_prefix`.
/// - If `rel_prefix` does NOT end with `/` (e.g. `--relative=sub` or `--relative=subdir`),
///   matches `path.starts_with(rel_prefix)` and strips `rel_prefix` plus at most one optional `/`,
///   so `--relative=sub` turns `subdir/file2` into `dir/file2` while `--relative=subdir` turns
///   `subdir/file2` into `file2` (`t4045`).
pub(crate) fn strip_relative_prefix(path: &[u8], rel_prefix: &[u8]) -> Option<Vec<u8>> {
    if rel_prefix.is_empty() {
        return Some(path.to_vec());
    }
    if !path.starts_with(rel_prefix) {
        return None;
    }
    let rest = &path[rel_prefix.len()..];
    let rest = if !rel_prefix.ends_with(b"/") {
        rest.strip_prefix(b"/").unwrap_or(rest)
    } else {
        rest
    };
    if rest.is_empty() {
        return None;
    }
    Some(rest.to_vec())
}

/// Filters and strips leading directory prefix for `--relative[=<dir>]`.
pub(crate) fn apply_relative_filter(files: &mut Vec<DiffFile>, rel_prefix: &str) {
    let pb = rel_prefix.as_bytes();
    if pb.is_empty() {
        return;
    }
    files.retain_mut(|f| {
        let old_stripped = f
            .old_path
            .as_deref()
            .and_then(|p| strip_relative_prefix(p, pb));
        let new_stripped = f
            .new_path
            .as_deref()
            .and_then(|p| strip_relative_prefix(p, pb));
        // For renames/copies across the relative boundary, only keep if destination is inside.
        let primary_ok = match f.status {
            DiffStatus::Deleted => old_stripped.is_some(),
            _ => new_stripped.is_some(),
        };
        if !primary_ok {
            return false;
        }
        if let Some(s) = old_stripped {
            f.old_path = Some(s);
        }
        if let Some(s) = new_stripped {
            f.new_path = Some(s);
        }
        true
    });
}

/// Returns the single-letter `--diff-filter` status code for `f`.
pub(crate) fn status_filter_char(f: &DiffFile, broken_rewrites: &HashMap<Vec<u8>, u8>) -> char {
    if let Some(p) = f.new_path.as_deref().or(f.old_path.as_deref()) {
        if broken_rewrites.contains_key(p) {
            return 'B';
        }
    }
    match f.status {
        DiffStatus::Added => 'A',
        DiffStatus::Copied => 'C',
        DiffStatus::Deleted => 'D',
        DiffStatus::Modified => 'M',
        DiffStatus::Renamed => 'R',
        DiffStatus::TypeChanged => 'T',
        DiffStatus::Unmerged => 'U',
    }
}

/// Parses `--diff-filter=<spec>` into `(includes, excludes, all_or_none)`.
fn parse_diff_filter_spec(spec: &str) -> Result<(HashSet<char>, HashSet<char>, bool), CliError> {
    let mut includes = HashSet::new();
    let mut excludes = HashSet::new();
    let mut all_or_none = false;

    for ch in spec.chars() {
        match ch {
            '*' => all_or_none = true,
            'A' | 'C' | 'D' | 'M' | 'R' | 'T' | 'U' | 'X' | 'B' => {
                includes.insert(ch);
            }
            'a' | 'c' | 'd' | 'm' | 'r' | 't' | 'u' | 'x' | 'b' => {
                excludes.insert(ch.to_ascii_uppercase());
            }
            other => {
                return Err(CliError::usage(format!(
                    "invalid --diff-filter character '{}'",
                    other
                )));
            }
        }
    }
    Ok((includes, excludes, all_or_none))
}

/// Returns `true` if status letter `code` (e.g. `'U'`) is permitted by `--diff-filter=<spec>`.
pub(crate) fn diff_filter_allows_status(spec: &str, code: char) -> Result<bool, CliError> {
    let (includes, excludes, _) = parse_diff_filter_spec(spec)?;
    let inc_ok = includes.is_empty() || includes.contains(&code);
    let exc_ok = !excludes.contains(&code);
    Ok(inc_ok && exc_ok)
}

/// Filters `files` according to `--diff-filter=<spec>`.
pub(crate) fn apply_diff_filter(
    files: &mut Vec<DiffFile>,
    spec: &str,
    broken_rewrites: &HashMap<Vec<u8>, u8>,
) -> Result<(), CliError> {
    let (includes, excludes, all_or_none) = parse_diff_filter_spec(spec)?;

    let matches = |f: &DiffFile| -> bool {
        let code = status_filter_char(f, broken_rewrites);
        let inc_ok = if includes.is_empty() {
            true
        } else {
            includes.contains(&code)
        };
        let exc_ok = !excludes.contains(&code);
        inc_ok && exc_ok
    };

    if all_or_none {
        if !files.iter().any(matches) {
            files.clear();
        }
    } else {
        files.retain(matches);
    }
    Ok(())
}

fn load_order_file_patterns(order_path: &str) -> Result<Vec<String>, CliError> {
    let content = fs::read_to_string(order_path).map_err(|e| {
        CliError::fatal(format!("cannot read order file '{}': {}", order_path, e))
    })?;
    Ok(content
        .lines()
        .map(|l| l.trim_end_matches('\r'))
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(String::from)
        .collect())
}

fn order_bucket_for(patterns: &[String], path: &[u8]) -> usize {
    let s = String::from_utf8_lossy(path);
    for (i, pat) in patterns.iter().enumerate() {
        if order_pattern_matches(pat, s.as_ref()) {
            return i;
        }
    }
    patterns.len()
}

/// Reorders `files` according to an `-O<orderfile>` pattern file.
pub(crate) fn apply_order_file(files: &mut [DiffFile], order_path: &str) -> Result<(), CliError> {
    let patterns = load_order_file_patterns(order_path)?;
    if patterns.is_empty() {
        return Ok(());
    }
    files.sort_by_key(|f| {
        let p = f
            .new_path
            .as_deref()
            .or(f.old_path.as_deref())
            .unwrap_or(b"");
        order_bucket_for(&patterns, p)
    });
    Ok(())
}

/// Reorders a list of raw paths according to an `-O<orderfile>` pattern file (used by combined diff).
pub(crate) fn order_paths_by_file(
    paths: &mut [Vec<u8>],
    order_path: &str,
) -> Result<(), CliError> {
    let patterns = load_order_file_patterns(order_path)?;
    if patterns.is_empty() {
        return Ok(());
    }
    paths.sort_by_key(|p| order_bucket_for(&patterns, p));
    Ok(())
}

/// Applies `--rotate-to=<target>` or `--skip-to=<target>` to `files` (mirroring `diffcore-rotate.c`).
pub(crate) fn apply_rotate_to(
    files: &mut Vec<DiffFile>,
    target: &str,
    skip: bool,
    strict: bool,
) -> Result<(), CliError> {
    if files.is_empty() {
        return Ok(());
    }
    let tb = target.as_bytes();
    let mut found_idx: Option<usize> = None;
    for (i, f) in files.iter().enumerate() {
        let p = f
            .new_path
            .as_deref()
            .or(f.old_path.as_deref())
            .unwrap_or(b"");
        match p.cmp(tb) {
            std::cmp::Ordering::Equal => {
                found_idx = Some(i);
                break;
            }
            std::cmp::Ordering::Greater if !strict => {
                found_idx = Some(i);
                break;
            }
            _ => {}
        }
    }
    match found_idx {
        Some(idx) => {
            if skip {
                files.drain(0..idx);
            } else {
                files.rotate_left(idx);
            }
            Ok(())
        }
        None => {
            if strict {
                Err(CliError::fatal(format!(
                    "No such path '{}' in the diff",
                    target
                )))
            } else {
                if skip {
                    files.clear();
                }
                Ok(())
            }
        }
    }
}

/// Applies `--rotate-to=<target>` or `--skip-to=<target>` to raw paths (used by combined diff).
pub(crate) fn apply_rotate_paths(
    paths: &mut Vec<Vec<u8>>,
    target: &str,
    skip: bool,
    strict: bool,
) -> Result<(), CliError> {
    if paths.is_empty() {
        return Ok(());
    }
    let tb = target.as_bytes();
    let mut found_idx: Option<usize> = None;
    for (i, p) in paths.iter().enumerate() {
        match p.as_slice().cmp(tb) {
            std::cmp::Ordering::Equal => {
                found_idx = Some(i);
                break;
            }
            std::cmp::Ordering::Greater if !strict => {
                found_idx = Some(i);
                break;
            }
            _ => {}
        }
    }
    match found_idx {
        Some(idx) => {
            if skip {
                paths.drain(0..idx);
            } else {
                paths.rotate_left(idx);
            }
            Ok(())
        }
        None => {
            if strict {
                Err(CliError::fatal(format!(
                    "No such path '{}' in the diff",
                    target
                )))
            } else {
                if skip {
                    paths.clear();
                }
                Ok(())
            }
        }
    }
}

/// Matches an `-O<orderfile>` glob pattern against `path` (supports `*`, `?`, `[...]` and prefix
/// directory matching, matching Git's `match_order` in `diffcore-order.c`).
fn order_pattern_matches(pattern: &str, path: &str) -> bool {
    if fnmatch_simple(pattern.as_bytes(), path.as_bytes()) {
        return true;
    }
    // Git's `diffcore-order.c` also matches parent directory prefixes of `path` against `pattern`.
    let mut cur = path;
    while let Some(slash) = cur.rfind('/') {
        cur = &cur[..slash];
        if fnmatch_simple(pattern.as_bytes(), cur.as_bytes()) {
            return true;
        }
    }
    false
}

fn fnmatch_simple(pat: &[u8], text: &[u8]) -> bool {
    let (mut pi, mut ti) = (0, 0);
    let (mut star_p, mut star_t) = (None, 0);
    while ti < text.len() {
        if pi < pat.len() && pat[pi] == b'*' {
            star_p = Some(pi);
            star_t = ti;
            pi += 1;
        } else if pi < pat.len() && (pat[pi] == b'?' || pat[pi] == text[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == b'[' {
            if let Some((matched, next_pi)) = match_char_class(pat, pi, text[ti]) {
                if matched {
                    pi = next_pi;
                    ti += 1;
                    continue;
                }
            }
            if let Some(sp) = star_p {
                star_t += 1;
                ti = star_t;
                pi = sp + 1;
            } else {
                return false;
            }
        } else if let Some(sp) = star_p {
            star_t += 1;
            ti = star_t;
            pi = sp + 1;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == b'*' {
        pi += 1;
    }
    pi == pat.len()
}

fn match_char_class(pat: &[u8], start: usize, ch: u8) -> Option<(bool, usize)> {
    let mut i = start + 1;
    if i >= pat.len() {
        return None;
    }
    let negate = pat[i] == b'!' || pat[i] == b'^';
    if negate {
        i += 1;
    }
    let mut matched = false;
    let first = i;
    while i < pat.len() {
        if pat[i] == b']' && i > first {
            return Some((if negate { !matched } else { matched }, i + 1));
        }
        if i + 2 < pat.len() && pat[i + 1] == b'-' && pat[i + 2] != b']' {
            if ch >= pat[i] && ch <= pat[i + 2] {
                matched = true;
            }
            i += 3;
        } else {
            if ch == pat[i] {
                matched = true;
            }
            i += 1;
        }
    }
    None
}
