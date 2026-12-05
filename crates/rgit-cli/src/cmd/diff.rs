//! Diff subcommands (`diff`, `diff-tree`, `diff-index`, `diff-files`) and shared diff CLI
//! option parsing / rendering hooks consumed by `cmd::rev` (`log`, `show`, `format-patch`).

use crate::cli_util::CliError;
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_object::ObjectId;
use rgit_refs_config::Pathspec;
use rgit_revwalk_diff::{DiffAlgorithm, DiffOptions};
use std::io::Write;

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
    /// Ignore all whitespace (`-w`).
    pub ignore_all_space: bool,
    /// Ignore whitespace amount changes (`-b`).
    pub ignore_space_change: bool,
    /// Ignore blank line changes (`--ignore-blank-lines`).
    pub ignore_blank_lines: bool,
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
    /// Show root commit creation diff (`--root`).
    pub root: bool,
    /// Combined merge diff (`-c` / `--cc` / `-m`).
    pub first_parent_or_combined: Option<String>,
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
            ignore_all_space: false,
            ignore_space_change: false,
            ignore_blank_lines: false,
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
            first_parent_or_combined: None,
        }
    }
}

impl DiffCliOpts {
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
            include_unmerged: false,
        }
    }
}

/// Attempts to parse one diff CLI option at `args[*idx]`, advancing `*idx` and returning
/// `Ok(true)` if consumed or `Ok(false)` if not a recognized diff flag.
pub fn parse_diff_opt(
    _args: &[String],
    _idx: &mut usize,
    _opts: &mut DiffCliOpts,
) -> Result<bool, CliError> {
    Ok(false)
}

/// Parses diff CLI options from `args`, returning `(opts, remaining_args)`.
pub fn parse_diff_cli_opts(args: &[String]) -> Result<(DiffCliOpts, Vec<String>), CliError> {
    Ok((DiffCliOpts::default(), args.to_vec()))
}

/// Renders a tree-to-tree diff into `out`, returning `Ok(true)` if any difference was found.
pub fn render_tree_diff(
    _repo: &Repo,
    _old_tree: Option<&ObjectId>,
    _new_tree: Option<&ObjectId>,
    _pathspec: Option<&Pathspec>,
    _opts: &DiffCliOpts,
    _out: &mut dyn Write,
) -> Result<bool, CliError> {
    Err(CliError::new(
        129,
        "fatal: 'diff' renderer is not implemented yet",
    ))
}

/// Renders a commit diff (against its parent(s)) into `out`, returning `Ok(true)` if any
/// difference was found.
pub fn render_commit_diff(
    _repo: &Repo,
    _commit_id: &ObjectId,
    _pathspec: Option<&Pathspec>,
    _opts: &DiffCliOpts,
    _out: &mut dyn Write,
) -> Result<bool, CliError> {
    Err(CliError::new(
        129,
        "fatal: 'diff' renderer is not implemented yet",
    ))
}

/// Dispatches diff family subcommands.
pub fn run(_opts: &GlobalOpts, command: &str, _args: &[String]) -> Result<i32, CliError> {
    Err(CliError::new(
        129,
        format!("fatal: '{}' is not implemented yet", command),
    ))
}
